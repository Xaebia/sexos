#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fast, zero-dependency static security/OOM/allocator audit CLI for SexOS Rust code.

Automates detection of 8 proven SexOS defect classes across `crates/` and `servers/`:
  SEXSEC001 (P0): UNBOUNDED_ZLIB              - decompress_to_vec[_zlib]( without cap
  SEXSEC002 (P0): DEV_SECRET_LITERAL          - hardcoded dev/fallback secret literals
  SEXSEC003 (P0): UNBOUNDED_ACCEPT_SPAWN      - thread::spawn inside .incoming()/.accept() loop
  SEXSEC004 (P1): UTF8_TAIL_SPLIT_AT          - .split_at(x.len() - k / saturating_sub) w/o char boundary
  SEXSEC005 (P1): UNBOUNDED_WITH_CAPACITY     - Vec::with_capacity(<wire> as usize) without .min(
  SEXSEC006 (P1): NOOP_DEALLOC_OR_UNINIT_HEAP - empty GlobalAlloc::dealloc or un-init LockedHeap::empty()
  SEXSEC007 (P1): WILDCARD_CORS_HEADER        - Access-Control-Allow-Origin: * in servers/**
  SEXSEC008 (P1): UNBOUNDED_READ_LINE_HTTP    - .read_line( in HTTP request parsers (servers/**) w/o bounds

Pure Python 3.11-3.15 stdlib (zero external dependencies).
Exit codes:
  0 = pass (no findings >= --fail-on), or `rules` succeeded
  1 = findings detected with severity >= --fail-on
  2 = usage, IO, git, or invalid argument error
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
import json
import multiprocessing
import os
import re
import signal
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
DEFAULT_TIMEOUT_S = 20.0
MAX_WORKERS = 8

SEVERITY_RANK: dict[str, int] = {
    "P0": 2,
    "P1": 1,
    "NONE": 0,
}

SKIP_DIR_NAMES = frozenset({
    ".git",
    "target",
    ".worktrees",
    "node_modules",
    "__pycache__",
})


class AuditError(Exception):
    """Operational, usage, or IO error mapped to exit code 2."""


@dataclass(frozen=True, slots=True)
class RuleSpec:
    """Metadata for a built-in static security audit rule."""

    id: str
    name: str
    severity: str
    scope: str
    rationale: str
    fix: str


@dataclass(frozen=True, slots=True)
class Finding:
    """Single deterministic static audit finding."""

    rule_id: str
    rule_name: str
    severity: str
    file: str
    line: int
    snippet: str
    message: str
    fix: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "rule_name": self.rule_name,
            "severity": self.severity,
            "file": self.file,
            "line": self.line,
            "snippet": self.snippet,
            "message": self.message,
            "fix": self.fix,
        }


RULES: tuple[RuleSpec, ...] = (
    RuleSpec(
        id="SEXSEC001",
        name="UNBOUNDED_ZLIB",
        severity="P0",
        scope="all",
        rationale=(
            "Calling `decompress_to_vec` or `decompress_to_vec_zlib` without an explicit "
            "output size cap allows a tiny compressed payload (zip/zlib bomb) to exhaust memory."
        ),
        fix="Use `decompress_to_vec_zlib_with_limit(data, MAX_BYTES)` / `decompress_to_vec_with_limit` or a capped streaming decoder.",
    ),
    RuleSpec(
        id="SEXSEC002",
        name="DEV_SECRET_LITERAL",
        severity="P0",
        scope="all",
        rationale=(
            "Hardcoded dev/fallback secrets (`rotate-me`, `dev-secret`, `local-debrid-key`, "
            "`change-me`, or fallback secret literals in `unwrap_or` / `const` / `default()`) "
            "leak signing/auth keys into production binaries."
        ),
        fix="Load secrets from environment/keychain/vault and fail closed (return Err / exit) when unset.",
    ),
    RuleSpec(
        id="SEXSEC003",
        name="UNBOUNDED_ACCEPT_SPAWN",
        severity="P0",
        scope="all",
        rationale=(
            "Spawning an OS thread (`thread::spawn`) per accepted socket inside `.incoming()` / "
            "`.accept()` without a concurrency limit or worker pool enables trivial thread/FD exhaustion DoS."
        ),
        fix="Gate connections with an `AtomicUsize` / `Semaphore` permit cap or dispatch onto a bounded worker pool.",
    ),
    RuleSpec(
        id="SEXSEC004",
        name="UTF8_TAIL_SPLIT_AT",
        severity="P1",
        scope="all",
        rationale=(
            "Byte-offset slicing via `.split_at(s.len() - k)` or `.split_at(s.len().saturating_sub(k))` "
            "without checking `is_char_boundary` panics on multi-byte UTF-8 input (e.g., `sex-calendar`)."
        ),
        fix="Validate `s.is_char_boundary(idx)` (or slice via `.char_indices()` / `.rsplit_once()`) before calling `.split_at(idx)`.",
    ),
    RuleSpec(
        id="SEXSEC005",
        name="UNBOUNDED_WITH_CAPACITY",
        severity="P1",
        scope="all",
        rationale=(
            "`Vec::with_capacity(<wire_int> as usize)` driven by untrusted counts/lengths (`count`, `len`, "
            "`n`, `num_*`, `entries`, `size`) without `.min(...)` causes immediate OOM panics on malformed headers."
        ),
        fix="Cap pre-allocation with `.min(MAX_ITEMS)` (e.g., `Vec::with_capacity((count as usize).min(MAX_CAP))`) or grow incrementally.",
    ),
    RuleSpec(
        id="SEXSEC006",
        name="NOOP_DEALLOC_OR_UNINIT_HEAP",
        severity="P1",
        scope="all",
        rationale=(
            "An empty/no-op `GlobalAlloc::dealloc` silently leaks every freed allocation until OOM, "
            "and a `LockedHeap::empty()` global allocator without `.init(...)` fails every heap allocation."
        ),
        fix="Implement real reclamation in `GlobalAlloc::dealloc` and call `ALLOCATOR.lock().init(ptr, size)` before allocating.",
    ),
    RuleSpec(
        id="SEXSEC007",
        name="WILDCARD_CORS_HEADER",
        severity="P1",
        scope="servers/**",
        rationale=(
            "Returning `Access-Control-Allow-Origin: *` from a SexOS server lets arbitrary web origins "
            "read local daemon responses across the browser boundary."
        ),
        fix="Restrict CORS to an explicit allowlist of trusted origins or omit CORS headers for non-browser endpoints.",
    ),
    RuleSpec(
        id="SEXSEC008",
        name="UNBOUNDED_READ_LINE_HTTP",
        severity="P1",
        scope="servers/**",
        rationale=(
            "Calling `BufRead::read_line` directly on an HTTP socket inside request/header parsing "
            "allows a peer to send an unbounded line without `\\n` and exhaust server memory."
        ),
        fix="Wrap the reader with `.take(MAX_LINE_BYTES)` or read via a bounded line/header helper.",
    ),
)

RULE_MAP: dict[str, RuleSpec] = {r.id: r for r in RULES}


# ---------------------------------------------------------------------------
# Fast Byte Prefilter
# ---------------------------------------------------------------------------

_DEV_LITERALS_LOWER = (b"rotate-me", b"dev-secret", b"local-debrid-key", b"change-me")
_SECRET_WORDS_LOWER = (
    b"secret",
    b"password",
    b"passwd",
    b"passphrase",
    b"api_key",
    b"auth_key",
    b"signing_key",
    b"private_key",
    b"jwt_secret",
    b"hmac_key",
    b"auth_token",
    b"debrid_key",
    b"credential",
)
_CONST_SECRET_WORDS = (
    b"SECRET",
    b"PASSWORD",
    b"PASSWD",
    b"PASSPHRASE",
    b"API_KEY",
    b"AUTH_KEY",
    b"SIGNING_KEY",
    b"PRIVATE_KEY",
    b"JWT_KEY",
    b"HMAC_KEY",
)


_FIELD_COLON_PREFIXES = (
    b"api_key:",
    b"secret:",
    b"shared_secret:",
    b"turn_shared_secret:",
    b"guest_pass_secret:",
    b"signing_key:",
    b"jwt_secret:",
    b"hmac_secret:",
    b"private_key:",
    b"auth_token:",
    b"password:",
    b"passwd:",
    b"passphrase:",
    b"api_key :",
    b"secret :",
    b"password :",
)


_AS_USIZE_BYTES_RE = re.compile(rb"\bas\s+usize\b")


def _has_with_capacity_as_usize(raw_bytes: bytes) -> bool:
    """Check if `as usize` appears within 260 bytes after any `Vec::with_capacity(`."""
    idx = raw_bytes.find(b"Vec::with_capacity")
    while idx != -1:
        window = raw_bytes[idx : idx + 260]
        if _AS_USIZE_BYTES_RE.search(window):
            return True
        idx = raw_bytes.find(b"Vec::with_capacity", idx + 18)
    return False


def _needs_scan(raw_bytes: bytes, is_servers: bool, active_rules: set[str]) -> bool:
    """C-speed fastsearch byte prefilter before decoding/lexing."""
    if "SEXSEC001" in active_rules and b"decompress_to_vec" in raw_bytes:
        return True
    if "SEXSEC004" in active_rules and b"split_at" in raw_bytes and b"len" in raw_bytes:
        return True
    if "SEXSEC005" in active_rules and b"Vec::with_capacity" in raw_bytes and _has_with_capacity_as_usize(raw_bytes):
        return True
    if "SEXSEC006" in active_rules and (b"GlobalAlloc" in raw_bytes or b"LockedHeap::empty" in raw_bytes):
        return True
    if "SEXSEC003" in active_rules and b"thread::spawn" in raw_bytes and (b"incoming" in raw_bytes or b"accept" in raw_bytes):
        return True
    if is_servers:
        if "SEXSEC008" in active_rules and b"read_line" in raw_bytes:
            return True
        if "SEXSEC007" in active_rules and (b"Allow-Origin" in raw_bytes or b"allow-origin" in raw_bytes or b"ALLOW-ORIGIN" in raw_bytes):
            return True
    if "SEXSEC002" in active_rules and b'"' in raw_bytes:
        if b"const " in raw_bytes and (b"SECRET" in raw_bytes or b"PASS" in raw_bytes or b"_KEY" in raw_bytes):
            if any(k in raw_bytes for k in _CONST_SECRET_WORDS):
                return True
        low = raw_bytes.lower()
        if any(k in low for k in _DEV_LITERALS_LOWER):
            return True
        if any(k in low for k in _FIELD_COLON_PREFIXES):
            return True
        if b"unwrap_or" in low and any(k in low for k in _SECRET_WORDS_LOWER):
            return True
    return False


# ---------------------------------------------------------------------------
# Fast Rust Lexical Masking & Suppression Parsing
# ---------------------------------------------------------------------------

# Detect raw-string openers `(?:b|c)?r(#*)"` BEFORE normal `"..."` so raw strings
# ending in `\` (e.g. `r"http://x\"`, `r#"// fake\"#`) never trigger backslash-escape
# skipping and swallow subsequent code.
_RUST_LEX_FAST_RE = re.compile(
    r"(?P<lc>//[^\n]*)"
    r"|(?P<bc>/\*)"
    r"|(?P<raw_start>\b(?:[bc])?r(?P<raw_hashes>#*)\")"
    r"|(?P<str>\"[^\"\\]*(?:\\.[^\"\\]*)*\")"
    r"|(?P<chr>'(?:\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F_]+\}|[^'\n])|[^'\\\n])')",
    re.DOTALL,
)

_SUPPRESS_RE = re.compile(
    r"sex-audit\s*:\s*allow\(\s*(SEXSEC\d{3})\s*\)\s*:\s*(.+?)(?=(?:\s*[;|,]?\s*sex-audit\s*:)|$)"
)

_CFG_OPEN_RE = re.compile(r"#\s*(!?)\s*\[\s*cfg\s*\(")
_NOT_OPEN_RE = re.compile(r"\bnot\s*\(")
_HAS_TEST_TOKEN_RE = re.compile(r"\btest\b")


def _blank_preserving_newlines(segment: str) -> str:
    """Replace non-newline characters with spaces to keep 1:1 offsets and line numbers."""
    if "\n" not in segment:
        return " " * len(segment)
    return "\n".join(" " * len(part) for part in segment.split("\n"))


def _find_block_comment_end(text: str, start_after_open: int) -> int:
    """Find closing index (exclusive) for a potentially nested Rust /* ... */ block comment."""
    depth = 1
    idx = start_after_open
    n = len(text)
    while idx < n and depth > 0:
        nxt_open = text.find("/*", idx)
        nxt_close = text.find("*/", idx)
        if nxt_close == -1:
            return n
        if nxt_open != -1 and nxt_open < nxt_close:
            depth += 1
            idx = nxt_open + 2
        else:
            depth -= 1
            idx = nxt_close + 2
    return idx


def _extract_suppressions_from_comment(
    comment_text: str,
    start_line: int,
    suppressions: dict[int, dict[str, str]],
) -> None:
    """Parse one or more `sex-audit: allow(SEXSECNNN): <reason>` directives per line."""
    for offset, raw_line in enumerate(comment_text.splitlines()):
        cleaned = raw_line.rstrip()
        if cleaned.endswith("*/"):
            cleaned = cleaned[:-2].rstrip()
        for m in _SUPPRESS_RE.finditer(cleaned):
            rule_id = m.group(1)
            reason = m.group(2).strip(" \t*/;|,")
            if reason:
                line_no = start_line + offset
                suppressions.setdefault(line_no, {})[rule_id] = reason


def _is_ident_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _lex_rust_views(text: str) -> tuple[str, str, dict[int, dict[str, str]]]:
    """Return (code_only, code_with_strings, suppressions) preserving exact 1:1 line numbers."""
    only_parts: list[str] = []
    with_str_parts: list[str] = []
    suppressions: dict[int, dict[str, str]] = {}

    pos = 0
    line_no = 1
    n = len(text)

    for m in _RUST_LEX_FAST_RE.finditer(text):
        m_start, m_end = m.span()
        if m_start < pos:
            continue

        kind = m.lastgroup
        if kind == "lc":
            if m_start > pos:
                gap = text[pos:m_start]
                only_parts.append(gap)
                with_str_parts.append(gap)
                line_no += gap.count("\n")
            seg = text[m_start:m_end]
            if "sex-audit" in seg:
                _extract_suppressions_from_comment(seg, line_no, suppressions)
            blank = _blank_preserving_newlines(seg)
            only_parts.append(blank)
            with_str_parts.append(blank)
            pos = m_end
        elif kind == "bc":
            if m_start > pos:
                gap = text[pos:m_start]
                only_parts.append(gap)
                with_str_parts.append(gap)
                line_no += gap.count("\n")
            end_idx = _find_block_comment_end(text, m_start + 2)
            seg = text[m_start:end_idx]
            if "sex-audit" in seg:
                _extract_suppressions_from_comment(seg, line_no, suppressions)
            blank = _blank_preserving_newlines(seg)
            only_parts.append(blank)
            with_str_parts.append(blank)
            line_no += seg.count("\n")
            pos = end_idx
        elif kind == "raw_start":
            hashes = m.group("raw_hashes") or ""
            closing_pat = '"' + hashes
            close_pos = text.find(closing_pat, m_end)
            end_idx = n if close_pos == -1 else close_pos + len(closing_pat)
            if m_start > pos:
                gap = text[pos:m_start]
                only_parts.append(gap)
                with_str_parts.append(gap)
                line_no += gap.count("\n")
            seg = text[m_start:end_idx]
            only_parts.append(_blank_preserving_newlines(seg))
            with_str_parts.append(seg)
            line_no += seg.count("\n")
            pos = end_idx
        elif kind == "str":
            tok_start = m_start
            if m_start - 1 >= pos and text[m_start - 1] in ("b", "c"):
                if m_start - 1 == 0 or not _is_ident_char(text[m_start - 2]):
                    tok_start = m_start - 1
            if tok_start > pos:
                gap = text[pos:tok_start]
                only_parts.append(gap)
                with_str_parts.append(gap)
                line_no += gap.count("\n")
            seg = text[tok_start:m_end]
            only_parts.append(_blank_preserving_newlines(seg))
            with_str_parts.append(seg)
            line_no += seg.count("\n")
            pos = m_end
        else:
            # char literal (with optional `b` prefix)
            tok_start = m_start
            if m_start - 1 >= pos and text[m_start - 1] == "b":
                if m_start - 1 == 0 or not _is_ident_char(text[m_start - 2]):
                    tok_start = m_start - 1
            if tok_start > pos:
                gap = text[pos:tok_start]
                only_parts.append(gap)
                with_str_parts.append(gap)
                line_no += gap.count("\n")
            seg = text[tok_start:m_end]
            only_parts.append(_blank_preserving_newlines(seg))
            with_str_parts.append(seg)
            line_no += seg.count("\n")
            pos = m_end

    if pos < n:
        tail = text[pos:]
        only_parts.append(tail)
        with_str_parts.append(tail)

    return "".join(only_parts), "".join(with_str_parts), suppressions


def _is_cfg_test_expr(expr: str) -> bool:
    """Return True if a #[cfg(...)] expression enables test-only compilation (balanced not(...) handling)."""
    if "test" not in expr:
        return False
    # Strip balanced `not(...)` sub-expressions so nested `not(any(all(...), test))` is ignored.
    out: list[str] = []
    pos = 0
    n = len(expr)
    while pos < n:
        nm = _NOT_OPEN_RE.search(expr, pos)
        if nm is None:
            out.append(expr[pos:])
            break
        out.append(expr[pos : nm.start()])
        pos = _find_matching_paren(expr, nm.end() - 1)
    return bool(_HAS_TEST_TOKEN_RE.search("".join(out)))


def _find_matching_brace(code_only: str, open_idx: int) -> int:
    """Find matching `}` index (inclusive + 1) starting at `{` in code_only."""
    depth = 0
    idx = open_idx
    n = len(code_only)
    while idx < n:
        ch = code_only[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return idx + 1
        idx += 1
    return n


def _find_matching_paren(code_only: str, open_idx: int) -> int:
    """Find matching `)` index (inclusive + 1) starting at `(` in code_only."""
    depth = 0
    idx = open_idx
    n = len(code_only)
    while idx < n:
        ch = code_only[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return idx + 1
        idx += 1
    return n


def _strip_cfg_test_spans(code_only: str, code_with_strings: str) -> tuple[str, str]:
    """Blank out `#[cfg(test)]` items and `#![cfg(test)]` files in both views."""
    if "cfg" not in code_only:
        return code_only, code_with_strings

    spans: list[tuple[int, int]] = []
    n = len(code_only)
    pos = 0

    while pos < n:
        m = _CFG_OPEN_RE.search(code_only, pos)
        if m is None:
            break
        bang = m.group(1)
        paren_end = _find_matching_paren(code_only, m.end() - 1)
        expr = code_only[m.end() : max(m.end(), paren_end - 1)]
        idx = paren_end
        while idx < n and code_only[idx].isspace():
            idx += 1
        if idx >= n or code_only[idx] != "]":
            pos = paren_end
            continue
        attr_end = idx + 1

        if not _is_cfg_test_expr(expr):
            pos = attr_end
            continue

        if bang == "!":
            return _blank_preserving_newlines(code_only), _blank_preserving_newlines(code_with_strings)

        start = m.start()
        idx = attr_end
        while idx < n:
            while idx < n and code_only[idx].isspace():
                idx += 1
            if idx + 1 < n and code_only[idx] == "#" and code_only[idx + 1] == "[":
                b_depth = 0
                while idx < n:
                    if code_only[idx] == "[":
                        b_depth += 1
                    elif code_only[idx] == "]":
                        b_depth -= 1
                        if b_depth == 0:
                            idx += 1
                            break
                    idx += 1
                continue
            break

        paren_depth = 0
        bracket_depth = 0
        end = idx
        while end < n:
            ch = code_only[end]
            if ch == "(":
                paren_depth += 1
            elif ch == ")":
                paren_depth = max(0, paren_depth - 1)
            elif ch == "[":
                bracket_depth += 1
            elif ch == "]":
                bracket_depth = max(0, bracket_depth - 1)
            elif paren_depth == 0 and bracket_depth == 0:
                if ch == "{":
                    end = _find_matching_brace(code_only, end)
                    break
                if ch == ";":
                    end += 1
                    break
            end += 1

        spans.append((start, end))
        pos = end

    if not spans:
        return code_only, code_with_strings

    out_only: list[str] = []
    out_str: list[str] = []
    cur = 0
    for s, e in spans:
        if s > cur:
            out_only.append(code_only[cur:s])
            out_str.append(code_with_strings[cur:s])
        out_only.append(_blank_preserving_newlines(code_only[s:e]))
        out_str.append(_blank_preserving_newlines(code_with_strings[s:e]))
        cur = e
    if cur < n:
        out_only.append(code_only[cur:])
        out_str.append(code_with_strings[cur:])
    return "".join(out_only), "".join(out_str)


# ---------------------------------------------------------------------------
# Rule Scanners
# ---------------------------------------------------------------------------

_R1_ZLIB_RE = re.compile(r"\b(decompress_to_vec_zlib|decompress_to_vec)\s*(?:::<[^>]+>\s*)?\(")
_FN_DEF_PREFIX_RE = re.compile(r"\bfn\s+$")

_R2_DEV_TOKEN_RE = re.compile(
    r"\"[^\"\n]*(?:rotate-me|dev-secret|local-debrid-key|change-me)[^\"\n]*\"",
    re.IGNORECASE,
)
_R2_CONST_SECRET_RE = re.compile(
    r"\bconst\s+([A-Z0-9_]*?(?:SECRET|PASSWORD|PASSWD|PASSPHRASE|API_KEY|AUTH_KEY|"
    r"SIGNING_KEY|PRIVATE_KEY|JWT_KEY|HMAC_KEY)[A-Z0-9_]*)\s*:\s*[^=]+=\s*\"([^\"\n]{6,})\""
)
_R2_CONST_NONSECRET_SUFFIX_RE = re.compile(
    r"(?:_HEADER|_ENV|_VAR|_NAME|_PREFIX|_SUFFIX|_DOMAIN|_LABEL|_PATH|_URL|_DIR|_FILE|_TOPIC|_KIND)$"
)
_R2_FIELD_SECRET_RE = re.compile(
    r"\b((?:default_)?(?:api_key|secret|shared_secret|turn_shared_secret|guest_pass_secret|"
    r"signing_key|jwt_secret|hmac_secret|private_key|auth_token|password|passwd|passphrase))\s*:\s*"
    r"(?:String::from\s*\(\s*)?\"([^\"\n]{4,})\""
)
_R2_UNWRAP_OR_RE = re.compile(
    r"\.(?:unwrap_or|unwrap_or_else)\s*\(\s*(?:\|\s*[^|]*\|\s*)?(?:String::from\s*\(\s*)?\"([^\"\n]{4,})\""
)
_R2_SECRET_IDENT_RE = re.compile(
    r"\b(?:[A-Za-z0-9_]*_)?(?:secret|password|passwd|passphrase|api_key|auth_key|signing_key|"
    r"private_key|jwt_secret|hmac_key|debrid_key|credential)(?:_[A-Za-z0-9_]+)?\b",
    re.IGNORECASE,
)

_R3_ACCEPT_OR_INCOMING_RE = re.compile(r"\.\s*(incoming|accept)\s*\(")
_R3_LOOP_HEADER_RE = re.compile(r"\b(for|while|loop)\b")
_R3_SPAWN_RE = re.compile(r"(?:\bstd::)?\bthread::spawn\s*\(")
_R3_LIMITER_RE = re.compile(
    r"\b(?:Semaphore|acquire_owned|try_acquire|ThreadPool|WorkerPool|rayon|"
    r"pool\.execute|pool\.spawn|permit)\b",
    re.IGNORECASE,
)
_R3_ATOMIC_DECL_RE = re.compile(r"\bAtomic(?:Usize|U32|U64|I32|I64)\b")
_R3_ATOMIC_CAP_RE = re.compile(
    r"\b(?:MAX_[A-Z0-9_]+|limit|max_conns|max_connections|max_workers|max_clients|conn_limit)\b"
    r"|>=|<=|compare_exchange"
)
_R3_ATOMIC_RELEASE_RE = re.compile(r"\.\s*fetch_sub\s*\(|\bimpl\s+Drop\s+for\b")

_R4_SPLIT_AT_RE = re.compile(
    r"\.split_at(?:_mut)?\s*\(\s*([A-Za-z_][A-Za-z0-9_.]*)\.len\s*\(\s*\)\s*"
    r"(?:-\s*[^)]+|\.\s*saturating_sub\s*\([^)]+\))\s*\)"
)
_R4_CHAR_BOUNDARY_RE = re.compile(r"\bis_char_boundary\s*\(")

_R5_WITH_CAP_RE = re.compile(r"\bVec::with_capacity\s*\(")
_R5_AS_USIZE_RE = re.compile(r"\bas\s+usize\b")
_R5_WIRE_IDENT_RE = re.compile(
    r"\b((?:[A-Za-z_][A-Za-z0-9_]*)?(?:count|len|entries|size)|num_[A-Za-z0-9_]+|n)\b"
)
_R5_MIN_CAP_RE = re.compile(r"\.min\s*\(")

_R6_GLOBAL_ALLOC_IMPL_RE = re.compile(r"\bimpl\b[^{;]*\bGlobalAlloc\b[^{;]*\{")
_R6_DEALLOC_FN_RE = re.compile(r"\bfn\s+dealloc\s*\([^)]*\)\s*(?:->\s*[^{]+)?\{")
_R6_LOCKED_HEAP_STATIC_RE = re.compile(
    r"\bstatic\s+(?:mut\s+)?([A-Z0-9_]+)\s*:\s*[^=;]*\bLockedHeap\b[^=]*=\s*[^;]*\bLockedHeap::empty\s*\(\s*\)\s*;"
)
_R6_DOT_INIT_RE = re.compile(r"\.\s*init\s*\(")

_R7_CORS_INLINE_RE = re.compile(r"Access-Control-Allow-Origin\s*:\s*\*", re.IGNORECASE)
_R7_CORS_PAIR_RE = re.compile(
    r"(?:\(\s*|,\s*)(?:String::from\s*\(\s*)?\"Access-Control-Allow-Origin\"(?:\s*\))?"
    r"\s*,\s*(?:String::from\s*\(\s*)?\"\*\"(?:\s*\))?\s*\)",
    re.IGNORECASE,
)

_R8_FN_DEF_RE = re.compile(
    r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^>]*>)?\s*\([^)]*\)\s*(?:->\s*[^{]+)?\{"
)
_R8_READ_LINE_RE = re.compile(r"\.\s*read_line\s*\(")
_R8_HTTP_FN_NAME_RE = re.compile(r"(?:http|request|header|parse_req|read_req)", re.IGNORECASE)
_R8_HTTP_CONTEXT_RE = re.compile(r"\b(?:HttpRequest|request_line|req_line|Content-Length)\b", re.IGNORECASE)
_R8_BOUNDED_TAKE_RE = re.compile(r"\.\s*take\s*\(")


def _line_of(text: str, idx: int) -> int:
    return text.count("\n", 0, idx) + 1


def _line_snippet(lines: list[str], line_no: int, max_len: int = 160) -> str:
    if 1 <= line_no <= len(lines):
        s = lines[line_no - 1].strip()
        if len(s) > max_len:
            return s[: max_len - 3] + "..."
        return s
    return ""


def _is_servers_path(rel_posix: str) -> bool:
    parts = rel_posix.split("/")
    return "servers" in parts[:-1]


def _is_tests_path(rel_posix: str) -> bool:
    parts = rel_posix.split("/")
    return "tests" in parts[:-1]


def _scan_r1_unbounded_zlib(
    rel_posix: str,
    lines: list[str],
    code_only: str,
) -> list[Finding]:
    rule = RULE_MAP["SEXSEC001"]
    out: list[Finding] = []
    for m in _R1_ZLIB_RE.finditer(code_only):
        prefix = code_only[max(0, m.start() - 16) : m.start()]
        if _FN_DEF_PREFIX_RE.search(prefix):
            continue
        ln = _line_of(code_only, m.start())
        out.append(
            Finding(
                rule_id=rule.id,
                rule_name=rule.name,
                severity=rule.severity,
                file=rel_posix,
                line=ln,
                snippet=_line_snippet(lines, ln),
                message=f"Unbounded `{m.group(1)}(...)` inflate call without `_with_limit` cap",
                fix=rule.fix,
            )
        )
    return out


def _scan_r2_dev_secret_literal(
    rel_posix: str,
    lines: list[str],
    code_with_strings: str,
) -> list[Finding]:
    rule = RULE_MAP["SEXSEC002"]
    out: list[Finding] = []
    seen_lines: set[int] = set()

    def add(ln: int, msg: str) -> None:
        if ln in seen_lines:
            return
        seen_lines.add(ln)
        out.append(
            Finding(
                rule_id=rule.id,
                rule_name=rule.name,
                severity=rule.severity,
                file=rel_posix,
                line=ln,
                snippet=_line_snippet(lines, ln),
                message=msg,
                fix=rule.fix,
            )
        )

    cws_low = code_with_strings.lower()
    if any(k in cws_low for k in ("rotate-me", "dev-secret", "local-debrid-key", "change-me")):
        for m in _R2_DEV_TOKEN_RE.finditer(code_with_strings):
            ln = _line_of(code_with_strings, m.start())
            add(ln, "Hardcoded dev/placeholder secret literal (`rotate-me` / `dev-secret` / `local-debrid-key` / `change-me`)")

    if "const " in code_with_strings:
        for m in _R2_CONST_SECRET_RE.finditer(code_with_strings):
            ident = m.group(1)
            if _R2_CONST_NONSECRET_SUFFIX_RE.search(ident):
                continue
            ln = _line_of(code_with_strings, m.start())
            add(ln, f"Hardcoded secret constant `{ident}`")

    if ":" in code_with_strings and any(k in cws_low for k in ("secret", "key", "token", "pass")):
        for m in _R2_FIELD_SECRET_RE.finditer(code_with_strings):
            field = m.group(1)
            ln = _line_of(code_with_strings, m.start())
            add(ln, f"Hardcoded fallback secret literal in `{field}`")

    if "unwrap_or" in code_with_strings:
        for m in _R2_UNWRAP_OR_RE.finditer(code_with_strings):
            ctx_start = max(0, m.start() - 180)
            ctx = code_with_strings[ctx_start : m.start()]
            boundary = max(ctx.rfind(";"), ctx.rfind("{"), ctx.rfind("}"), ctx.rfind("=>"))
            if boundary != -1:
                shift = 2 if ctx[boundary : boundary + 2] == "=>" else 1
                ctx = ctx[boundary + shift :]
            if _R2_SECRET_IDENT_RE.search(ctx):
                ln = _line_of(code_with_strings, m.start())
                add(ln, "Hardcoded secret fallback literal in `unwrap_or` / `unwrap_or_else`")

    return out


def _find_enclosing_loop_span(code_only: str, call_pos: int) -> tuple[int, int] | None:
    """Locate the `{...}` span of the loop enclosing or immediately driven by `.incoming()`/`.accept()`."""
    stmt_start = max(
        code_only.rfind(";", 0, call_pos),
        code_only.rfind("{", 0, call_pos),
        code_only.rfind("}", 0, call_pos),
    ) + 1
    header_slice = code_only[stmt_start:call_pos]
    hdr_m = _R3_LOOP_HEADER_RE.search(header_slice)
    if hdr_m and hdr_m.group(1) in ("for", "while"):
        p_depth = 0
        b_depth = 0
        idx = call_pos
        n = len(code_only)
        while idx < n:
            ch = code_only[idx]
            if ch == "(":
                p_depth += 1
            elif ch == ")":
                p_depth = max(0, p_depth - 1)
            elif ch == "[":
                b_depth += 1
            elif ch == "]":
                b_depth = max(0, b_depth - 1)
            elif ch == "{" and p_depth == 0 and b_depth == 0:
                end = _find_matching_brace(code_only, idx)
                return (stmt_start + hdr_m.start(), end)
            elif ch == ";" and p_depth == 0 and b_depth == 0:
                break
            idx += 1

    balance = 0
    idx = call_pos - 1
    while idx >= 0:
        ch = code_only[idx]
        if ch == "}":
            balance += 1
        elif ch == "{":
            if balance == 0:
                prev_boundary = max(
                    code_only.rfind(";", 0, idx),
                    code_only.rfind("{", 0, idx),
                    code_only.rfind("}", 0, idx),
                ) + 1
                hdr = code_only[prev_boundary:idx]
                if re.match(r"^\s*(?:(?:'[A-Za-z_][A-Za-z0-9_]*\s*:\s*)?(?:loop|while|for))\b", hdr):
                    end = _find_matching_brace(code_only, idx)
                    return (prev_boundary, end)
            else:
                balance -= 1
        idx -= 1
    return None


def _scan_r3_unbounded_accept_spawn(
    rel_posix: str,
    lines: list[str],
    code_only: str,
) -> list[Finding]:
    rule = RULE_MAP["SEXSEC003"]
    out: list[Finding] = []
    seen_spawn_lines: set[int] = set()

    for m in _R3_ACCEPT_OR_INCOMING_RE.finditer(code_only):
        loop_span = _find_enclosing_loop_span(code_only, m.start())
        if loop_span is None:
            continue
        l_start, l_end = loop_span
        loop_body = code_only[l_start:l_end]
        spawns = list(_R3_SPAWN_RE.finditer(loop_body))
        if not spawns:
            continue

        pre_ctx = code_only[max(0, l_start - 1500) : l_start]
        if _R3_LIMITER_RE.search(loop_body) or _R3_LIMITER_RE.search(pre_ctx):
            continue
        has_atomic_cap = (
            (_R3_ATOMIC_DECL_RE.search(pre_ctx) or _R3_ATOMIC_DECL_RE.search(loop_body))
            and _R3_ATOMIC_CAP_RE.search(loop_body)
            and (_R3_ATOMIC_RELEASE_RE.search(loop_body) or _R3_ATOMIC_RELEASE_RE.search(code_only))
        )
        if has_atomic_cap:
            continue

        for sp in spawns:
            ln = _line_of(code_only, l_start + sp.start())
            if ln in seen_spawn_lines:
                continue
            seen_spawn_lines.add(ln)
            out.append(
                Finding(
                    rule_id=rule.id,
                    rule_name=rule.name,
                    severity=rule.severity,
                    file=rel_posix,
                    line=ln,
                    snippet=_line_snippet(lines, ln),
                    message=f"Unbounded `thread::spawn` inside `.{m.group(1)}()` loop without concurrency cap or pool",
                    fix=rule.fix,
                )
            )
    return out


def _scan_r4_utf8_tail_split_at(
    rel_posix: str,
    lines: list[str],
    code_only: str,
) -> list[Finding]:
    rule = RULE_MAP["SEXSEC004"]
    out: list[Finding] = []
    for m in _R4_SPLIT_AT_RE.finditer(code_only):
        win_start = max(0, m.start() - 1200)
        win_end = min(len(code_only), m.end() + 120)
        if _R4_CHAR_BOUNDARY_RE.search(code_only[win_start:win_end]):
            continue
        ln = _line_of(code_only, m.start())
        out.append(
            Finding(
                rule_id=rule.id,
                rule_name=rule.name,
                severity=rule.severity,
                file=rel_posix,
                line=ln,
                snippet=_line_snippet(lines, ln),
                message=f"`.split_at({m.group(1)}.len() - ...)` without `is_char_boundary` guard risks UTF-8 panic",
                fix=rule.fix,
            )
        )
    return out


def _scan_r5_unbounded_with_capacity(
    rel_posix: str,
    lines: list[str],
    code_only: str,
) -> list[Finding]:
    rule = RULE_MAP["SEXSEC005"]
    out: list[Finding] = []
    for m in _R5_WITH_CAP_RE.finditer(code_only):
        open_paren = m.end() - 1
        close_end = _find_matching_paren(code_only, open_paren)
        arg = code_only[open_paren + 1 : max(open_paren + 1, close_end - 1)]
        if not _R5_AS_USIZE_RE.search(arg):
            continue
        stmt_end = code_only.find(";", close_end)
        nl_end = code_only.find("\n", close_end)
        if stmt_end == -1 or (nl_end != -1 and stmt_end - close_end > 200):
            stmt_end = nl_end if nl_end != -1 else len(code_only)
        stmt_tail = code_only[close_end:stmt_end]
        if _R5_MIN_CAP_RE.search(arg) or _R5_MIN_CAP_RE.search(stmt_tail):
            continue

        arg_no_cast = _R5_AS_USIZE_RE.sub("", arg)
        matched_wire_ident: str | None = None
        for im in _R5_WIRE_IDENT_RE.finditer(arg_no_cast):
            ident = im.group(1)
            if ident in ("usize", "isize") or ident.isupper():
                continue
            matched_wire_ident = ident
            break
        if matched_wire_ident is None:
            continue

        ln = _line_of(code_only, m.start())
        out.append(
            Finding(
                rule_id=rule.id,
                rule_name=rule.name,
                severity=rule.severity,
                file=rel_posix,
                line=ln,
                snippet=_line_snippet(lines, ln),
                message=f"`Vec::with_capacity({matched_wire_ident} ... as usize)` without `.min(...)` cap",
                fix=rule.fix,
            )
        )
    return out


def _find_crate_has_heap_init(file_path: Path, static_name: str) -> bool:
    """Check sibling `.rs` files in the same crate for `<static_name> ... .init(`."""
    cur = file_path.parent
    crate_root: Path | None = None
    for _ in range(6):
        if (cur / "Cargo.toml").is_file():
            crate_root = cur
            break
        if cur.parent == cur:
            break
        cur = cur.parent
    if crate_root is None:
        return False

    src_dir = crate_root / "src"
    search_root = src_dir if src_dir.is_dir() else crate_root
    ident_pat = re.compile(rf"\b{re.escape(static_name)}\b")
    for root, dirs, files in os.walk(search_root, followlinks=False):
        dirs[:] = [d for d in dirs if d not in SKIP_DIR_NAMES and d != "tests"]
        for fname in files:
            if not fname.endswith(".rs"):
                continue
            p = Path(root) / fname
            if p == file_path:
                continue
            try:
                raw = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if ".init(" not in raw and "init(" not in raw:
                continue
            co, _, _ = _lex_rust_views(raw)
            if ident_pat.search(co) and _R6_DOT_INIT_RE.search(co):
                return True
    return False


def _scan_r6_alloc_and_heap(
    file_path: Path,
    rel_posix: str,
    lines: list[str],
    code_only: str,
) -> list[Finding]:
    rule = RULE_MAP["SEXSEC006"]
    out: list[Finding] = []

    for impl_m in _R6_GLOBAL_ALLOC_IMPL_RE.finditer(code_only):
        brace_open = impl_m.end() - 1
        brace_end = _find_matching_brace(code_only, brace_open)
        impl_body = code_only[brace_open:brace_end]
        for fn_m in _R6_DEALLOC_FN_RE.finditer(impl_body):
            fn_brace_open = fn_m.end() - 1
            fn_brace_end = _find_matching_brace(impl_body, fn_brace_open)
            body = impl_body[fn_brace_open + 1 : max(fn_brace_open + 1, fn_brace_end - 1)]
            stripped = re.sub(
                r"\blet\s+_\s*=\s*(?![^;]*[A-Za-z0-9_]\s*\()[^;]*;|[\s;]+|\(\)|return\b",
                "",
                body,
            )
            if stripped == "":
                ln = _line_of(code_only, brace_open + fn_m.start())
                out.append(
                    Finding(
                        rule_id=rule.id,
                        rule_name=rule.name,
                        severity=rule.severity,
                        file=rel_posix,
                        line=ln,
                        snippet=_line_snippet(lines, ln),
                        message="Empty/no-op `GlobalAlloc::dealloc` leaks all freed allocations",
                        fix=rule.fix,
                    )
                )

    for lh_m in _R6_LOCKED_HEAP_STATIC_RE.finditer(code_only):
        static_name = lh_m.group(1)
        has_local_init = bool(_R6_DOT_INIT_RE.search(code_only))
        if not has_local_init and not _find_crate_has_heap_init(file_path, static_name):
            ln = _line_of(code_only, lh_m.start())
            out.append(
                Finding(
                    rule_id=rule.id,
                    rule_name=rule.name,
                    severity=rule.severity,
                    file=rel_posix,
                    line=ln,
                    snippet=_line_snippet(lines, ln),
                    message=f"`static {static_name}: LockedHeap = LockedHeap::empty()` has no `.init(...)` call in file/crate",
                    fix=rule.fix,
                )
            )

    return out


def _scan_r7_wildcard_cors(
    rel_posix: str,
    lines: list[str],
    code_with_strings: str,
) -> list[Finding]:
    if not _is_servers_path(rel_posix):
        return []
    rule = RULE_MAP["SEXSEC007"]
    out: list[Finding] = []
    seen_lines: set[int] = set()

    for pat in (_R7_CORS_INLINE_RE, _R7_CORS_PAIR_RE):
        for m in pat.finditer(code_with_strings):
            ln = _line_of(code_with_strings, m.start())
            if ln in seen_lines:
                continue
            seen_lines.add(ln)
            out.append(
                Finding(
                    rule_id=rule.id,
                    rule_name=rule.name,
                    severity=rule.severity,
                    file=rel_posix,
                    line=ln,
                    snippet=_line_snippet(lines, ln),
                    message="Wildcard `Access-Control-Allow-Origin: *` header in `servers/**`",
                    fix=rule.fix,
                )
            )
    return out


def _scan_r8_unbounded_read_line_http(
    rel_posix: str,
    lines: list[str],
    code_only: str,
) -> list[Finding]:
    if not _is_servers_path(rel_posix):
        return []
    rule = RULE_MAP["SEXSEC008"]
    out: list[Finding] = []
    seen_lines: set[int] = set()

    for fn_m in _R8_FN_DEF_RE.finditer(code_only):
        fn_name = fn_m.group(1)
        brace_open = fn_m.end() - 1
        brace_end = _find_matching_brace(code_only, brace_open)
        fn_sig_and_body = code_only[fn_m.start() : brace_end]
        if not _R8_READ_LINE_RE.search(fn_sig_and_body):
            continue
        is_http_parser = bool(
            _R8_HTTP_FN_NAME_RE.search(fn_name) or _R8_HTTP_CONTEXT_RE.search(fn_sig_and_body)
        )
        if not is_http_parser:
            continue
        if _R8_BOUNDED_TAKE_RE.search(fn_sig_and_body):
            continue

        for rl_m in _R8_READ_LINE_RE.finditer(fn_sig_and_body):
            ln = _line_of(code_only, fn_m.start() + rl_m.start())
            if ln in seen_lines:
                continue
            seen_lines.add(ln)
            out.append(
                Finding(
                    rule_id=rule.id,
                    rule_name=rule.name,
                    severity=rule.severity,
                    file=rel_posix,
                    line=ln,
                    snippet=_line_snippet(lines, ln),
                    message=f"Unbounded `.read_line(...)` inside HTTP parser `{fn_name}` without `.take(...)` bound",
                    fix=rule.fix,
                )
            )
    return out


def _is_suppressed(
    finding_line: int,
    rule_id: str,
    suppressions: dict[int, dict[str, str]],
) -> bool:
    """Allow suppression on the same line OR immediately preceding line, requiring non-empty reason."""
    for ln in (finding_line, finding_line - 1):
        allowed = suppressions.get(ln)
        if allowed and rule_id in allowed and allowed[rule_id].strip():
            return True
    return False


def scan_file(
    file_path: Path,
    rel_posix: str,
    active_rules: set[str],
    include_tests: bool,
) -> tuple[list[Finding], int]:
    """Scan a single Rust source file and return (findings, suppressed_count)."""
    try:
        with open(file_path, "rb") as fh:
            raw_bytes = fh.read()
    except OSError as exc:
        raise AuditError(f"failed to read {file_path}: {exc}") from exc

    is_servers = _is_servers_path(rel_posix)
    if not _needs_scan(raw_bytes, is_servers, active_rules):
        return [], 0

    raw_text = raw_bytes.decode("utf-8", errors="replace")
    code_only, code_with_strings, suppressions = _lex_rust_views(raw_text)
    if not include_tests:
        code_only, code_with_strings = _strip_cfg_test_spans(code_only, code_with_strings)

    lines_cache: list[str] | None = None

    def get_lines() -> list[str]:
        nonlocal lines_cache
        if lines_cache is None:
            lines_cache = raw_text.splitlines()
        return lines_cache

    raw_findings: list[Finding] = []

    if "SEXSEC001" in active_rules and "decompress_to_vec" in code_only:
        raw_findings.extend(_scan_r1_unbounded_zlib(rel_posix, get_lines(), code_only))

    if "SEXSEC002" in active_rules and '"' in code_with_strings:
        cws_low = code_with_strings.lower()
        if (
            "const " in code_with_strings
            or "unwrap_or" in code_with_strings
            or "rotate-me" in cws_low
            or "dev-secret" in cws_low
            or "local-debrid-key" in cws_low
            or "change-me" in cws_low
            or (":" in code_with_strings and any(k in cws_low for k in ("secret", "key", "token", "pass")))
        ):
            raw_findings.extend(_scan_r2_dev_secret_literal(rel_posix, get_lines(), code_with_strings))

    if "SEXSEC003" in active_rules and "spawn" in code_only and ("incoming" in code_only or "accept" in code_only):
        raw_findings.extend(_scan_r3_unbounded_accept_spawn(rel_posix, get_lines(), code_only))

    if "SEXSEC004" in active_rules and "split_at" in code_only:
        raw_findings.extend(_scan_r4_utf8_tail_split_at(rel_posix, get_lines(), code_only))

    if "SEXSEC005" in active_rules and "with_capacity" in code_only:
        raw_findings.extend(_scan_r5_unbounded_with_capacity(rel_posix, get_lines(), code_only))

    if "SEXSEC006" in active_rules and ("GlobalAlloc" in code_only or "LockedHeap" in code_only):
        raw_findings.extend(_scan_r6_alloc_and_heap(file_path, rel_posix, get_lines(), code_only))

    if "SEXSEC007" in active_rules and is_servers and "access-control-allow-origin" in code_with_strings.lower():
        raw_findings.extend(_scan_r7_wildcard_cors(rel_posix, get_lines(), code_with_strings))

    if "SEXSEC008" in active_rules and is_servers and "read_line" in code_only:
        raw_findings.extend(_scan_r8_unbounded_read_line_http(rel_posix, get_lines(), code_only))

    kept: list[Finding] = []
    suppressed = 0
    for f in raw_findings:
        if _is_suppressed(f.line, f.rule_id, suppressions):
            suppressed += 1
        else:
            kept.append(f)

    return kept, suppressed


# ---------------------------------------------------------------------------
# Path Discovery & Git Integration
# ---------------------------------------------------------------------------


def _run_git(cmd: list[str], cwd: Path, timeout: float = DEFAULT_TIMEOUT_S) -> tuple[int, bytes, str]:
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
            start_new_session=True,
        )
    except OSError as exc:
        raise AuditError(f"failed to execute {cmd[0]}: {exc}") from exc

    try:
        out_b, err_b = proc.communicate(timeout=timeout)
        return proc.returncode, out_b, err_b.decode("utf-8", errors="replace")
    except subprocess.TimeoutExpired as exc:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()
        try:
            proc.communicate(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2.0)
        raise AuditError(f"git command timed out after {timeout:g}s: {' '.join(cmd)}") from exc


def _resolve_repo_root(repo_root_arg: Path | None) -> Path:
    if repo_root_arg is not None:
        resolved = repo_root_arg.resolve()
        if not resolved.is_dir():
            raise AuditError(f"--repo-root does not exist or is not a directory: {repo_root_arg}")
        return resolved

    cwd = Path.cwd().resolve()
    try:
        rc, out_b, _ = _run_git(["git", "rev-parse", "--show-toplevel"], cwd=cwd, timeout=5.0)
    except AuditError:
        return cwd
    if rc == 0:
        top = out_b.decode("utf-8", errors="replace").strip()
        if top:
            return Path(top).resolve()
    return cwd


def _to_rel_posix(path: Path, repo_root_resolved: Path) -> str:
    try:
        return path.relative_to(repo_root_resolved).as_posix()
    except ValueError:
        try:
            return path.resolve().relative_to(repo_root_resolved).as_posix()
        except ValueError:
            return path.as_posix()


def _walk_rust_files(root_dir: Path, base_rel: str, include_tests: bool) -> list[tuple[Path, str]]:
    """Fast recursive os.scandir walk avoiding per-file Path.resolve() syscalls."""
    found: list[tuple[Path, str]] = []
    prefix = "" if base_rel in ("", ".") else base_rel.rstrip("/")
    stack: list[tuple[str, str]] = [(str(root_dir), prefix)]

    while stack:
        cur_dir, cur_rel = stack.pop()
        try:
            with os.scandir(cur_dir) as it:
                for entry in it:
                    name = entry.name
                    try:
                        is_dir = entry.is_dir(follow_symlinks=False)
                    except OSError:
                        continue
                    if is_dir:
                        if name in SKIP_DIR_NAMES:
                            continue
                        if not include_tests and name == "tests":
                            continue
                        next_rel = f"{cur_rel}/{name}" if cur_rel else name
                        stack.append((entry.path, next_rel))
                    elif name.endswith(".rs"):
                        try:
                            if entry.is_file(follow_symlinks=False):
                                rel_posix = f"{cur_rel}/{name}" if cur_rel else name
                                found.append((Path(entry.path), rel_posix))
                        except OSError:
                            continue
        except OSError as exc:
            raise AuditError(f"failed to scan directory {cur_dir}: {exc}") from exc

    return found


def _git_changed_rust_files(repo_root: Path, ref: str) -> list[Path]:
    """Collect changed/added/untracked `.rs` files against `<ref>`."""
    rc, _, err = _run_git(["git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"], cwd=repo_root)
    if rc != 0:
        raise AuditError(f"invalid --changed-against ref {ref!r}: {err.strip() or 'not found'}")

    rc_diff, out_diff, err_diff = _run_git(
        ["git", "diff", "-z", "--name-only", "--diff-filter=ACMRTUXB", ref, "--"],
        cwd=repo_root,
    )
    if rc_diff != 0:
        raise AuditError(f"git diff against {ref!r} failed: {err_diff.strip()}")

    rc_untracked, out_untracked, err_untracked = _run_git(
        ["git", "ls-files", "-z", "--others", "--exclude-standard"],
        cwd=repo_root,
    )
    if rc_untracked != 0:
        raise AuditError(f"git ls-files failed: {err_untracked.strip()}")

    rel_paths: set[str] = set()
    for raw_b in (out_diff, out_untracked):
        for item in raw_b.split(b"\x00"):
            if not item:
                continue
            s = item.decode("utf-8", errors="replace")
            if s.endswith(".rs"):
                rel_paths.add(s)

    repo_resolved = repo_root.resolve()
    files: list[Path] = []
    for rel in sorted(rel_paths):
        raw_p = repo_resolved / rel
        if raw_p.is_symlink():
            continue
        p = raw_p.resolve()
        if not p.is_relative_to(repo_resolved):
            continue
        if p.is_file():
            files.append(p)
    return files


def _collect_target_files(
    repo_root: Path,
    raw_paths: list[str],
    changed_against: str | None,
    include_tests: bool,
) -> list[tuple[Path, str]]:
    """Resolve candidate `.rs` files and deterministic repo-relative POSIX paths."""
    repo_resolved = repo_root.resolve()
    dedup: dict[str, Path] = {}

    if changed_against is not None:
        changed = _git_changed_rust_files(repo_resolved, changed_against)
        if raw_paths:
            prefixes: list[Path] = []
            for rp in raw_paths:
                p = Path(rp)
                abs_p = p.resolve() if p.is_absolute() else (repo_resolved / p).resolve()
                if not abs_p.exists():
                    raise AuditError(f"path does not exist: {rp}")
                prefixes.append(abs_p)
            selected = [
                cf for cf in changed
                if any(cf == pref or pref in cf.parents for pref in prefixes)
            ]
        else:
            selected = changed
        for p in selected:
            rel_posix = _to_rel_posix(p, repo_resolved)
            if not include_tests and _is_tests_path(rel_posix):
                continue
            dedup[rel_posix] = p
    else:
        if raw_paths:
            targets = [Path(rp) for rp in raw_paths]
        else:
            default_dirs = [d for d in ("crates", "servers") if (repo_resolved / d).is_dir()]
            targets = [Path(d) for d in default_dirs] if default_dirs else [Path(".")]

        for tp in targets:
            abs_p = tp.resolve() if tp.is_absolute() else (repo_resolved / tp).resolve()
            if not abs_p.exists():
                raise AuditError(f"path does not exist: {tp}")
            st = abs_p.stat()
            if stat.S_ISDIR(st.st_mode):
                base_rel = _to_rel_posix(abs_p, repo_resolved)
                for fp, rel_posix in _walk_rust_files(abs_p, base_rel, include_tests=include_tests):
                    if not include_tests and _is_tests_path(rel_posix):
                        continue
                    dedup[rel_posix] = fp
            elif stat.S_ISREG(st.st_mode):
                if abs_p.suffix == ".rs":
                    rel_posix = _to_rel_posix(abs_p, repo_resolved)
                    if not include_tests and _is_tests_path(rel_posix):
                        continue
                    dedup[rel_posix] = abs_p
            else:
                raise AuditError(f"unsupported path type: {tp}")

    return sorted(((p, rel) for rel, p in dedup.items()), key=lambda item: item[1])


# ---------------------------------------------------------------------------
# Public Orchestration & CLI
# ---------------------------------------------------------------------------


def parse_rule_filter(raw_rules: list[str] | None) -> set[str]:
    if not raw_rules:
        return set(RULE_MAP.keys())
    selected: set[str] = set()
    for chunk in raw_rules:
        for tok in chunk.split(","):
            rid = tok.strip().upper()
            if not rid:
                continue
            if rid not in RULE_MAP:
                valid = ", ".join(RULE_MAP.keys())
                raise AuditError(f"unknown rule ID {rid!r} (valid rules: {valid})")
            selected.add(rid)
    if not selected:
        raise AuditError("empty --rules filter")
    return selected


def _scan_chunk_for_fork(
    args: tuple[list[tuple[Path, str]], set[str], bool],
) -> tuple[list[tuple[str, str, str, str, int, str, str, str]], int]:
    """Top-level worker returning plain tuples so fork pools need no module re-import."""
    chunk, active_rules, include_tests = args
    rows: list[tuple[str, str, str, str, int, str, str, str]] = []
    sup_total = 0
    for fp, rel in chunk:
        fs, sup = scan_file(fp, rel, active_rules, include_tests)
        sup_total += sup
        for f in fs:
            rows.append((f.rule_id, f.rule_name, f.severity, f.file, f.line, f.snippet, f.message, f.fix))
    return rows, sup_total


def run_scan(
    *,
    repo_root: Path,
    paths: list[str] | None = None,
    changed_against: str | None = None,
    severity: str = "ALL",
    fail_on: str = "P1",
    include_tests: bool = False,
    rules: list[str] | None = None,
) -> tuple[dict[str, Any], int]:
    t0 = time.perf_counter()

    sev_filter = severity.upper()
    if sev_filter not in ("P0", "P1", "ALL"):
        raise AuditError(f"invalid --severity {severity!r}: expected P0, P1, or ALL")

    fail_on_norm = fail_on.upper()
    if fail_on_norm not in ("P0", "P1", "NONE"):
        raise AuditError(f"invalid --fail-on {fail_on!r}: expected P0, P1, or NONE")

    active_rules = parse_rule_filter(rules)
    target_files = _collect_target_files(
        repo_root=repo_root,
        raw_paths=paths or [],
        changed_against=changed_against,
        include_tests=include_tests,
    )

    all_findings: list[Finding] = []
    suppressed_count = 0

    if len(target_files) <= 32:
        for fp, rel in target_files:
            fs, sup = scan_file(fp, rel, active_rules, include_tests)
            all_findings.extend(fs)
            suppressed_count += sup
    else:
        workers = min(MAX_WORKERS, max(1, os.cpu_count() or 4))
        used_fork = False
        if (
            len(target_files) >= 256
            and workers > 1
            and sys.platform in ("darwin", "linux")
            and hasattr(os, "fork")
            and threading.active_count() == 1
        ):
            try:
                ctx = multiprocessing.get_context("fork")
                chunks = [target_files[i::workers] for i in range(workers)]
                with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
                    for rows, sup in pool.map(
                        _scan_chunk_for_fork,
                        [(c, active_rules, include_tests) for c in chunks],
                    ):
                        suppressed_count += sup
                        for row in rows:
                            all_findings.append(Finding(*row))
                used_fork = True
            except (OSError, RuntimeError, ValueError):
                all_findings.clear()
                suppressed_count = 0
                used_fork = False

        if not used_fork:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for fs, sup in pool.map(
                    lambda item: scan_file(item[0], item[1], active_rules, include_tests),
                    target_files,
                    chunksize=32,
                ):
                    all_findings.extend(fs)
                    suppressed_count += sup

    if sev_filter != "ALL":
        all_findings = [f for f in all_findings if f.severity == sev_filter]

    all_findings.sort(key=lambda f: (f.file, f.line, f.rule_id))

    p0_count = sum(1 for f in all_findings if f.severity == "P0")
    p1_count = sum(1 for f in all_findings if f.severity == "P1")
    by_rule: dict[str, int] = {}
    for f in all_findings:
        by_rule[f.rule_id] = by_rule.get(f.rule_id, 0) + 1

    fail_rank = SEVERITY_RANK[fail_on_norm]
    should_fail = (
        fail_rank > 0
        and any(SEVERITY_RANK[f.severity] >= fail_rank for f in all_findings)
    )
    exit_code = 1 if should_fail else 0

    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    payload: dict[str, Any] = {
        "version": SCHEMA_VERSION,
        "scanned_files": len(target_files),
        "duration_ms": duration_ms,
        "counts": {
            "total": len(all_findings),
            "P0": p0_count,
            "P1": p1_count,
            "suppressed": suppressed_count,
            "by_rule": by_rule,
        },
        "findings": [f.to_dict() for f in all_findings],
    }
    return payload, exit_code


def format_scan_human(report: dict[str, Any]) -> str:
    counts = report["counts"]
    lines = [
        (
            f"sex_security_audit: scanned {report['scanned_files']} files in "
            f"{report['duration_ms']:.1f}ms | findings: {counts['total']} "
            f"(P0={counts['P0']}, P1={counts['P1']}, suppressed={counts['suppressed']})"
        )
    ]
    for f in report["findings"]:
        lines.append(
            f"  [{f['severity']}] {f['rule_id']} ({f['rule_name']}) "
            f"{f['file']}:{f['line']} — {f['message']}"
        )
        if f["snippet"]:
            lines.append(f"      > {f['snippet']}")
    return "\n".join(lines)


def format_rules_human() -> str:
    lines = [f"Built-in SexOS Security Audit Rules ({len(RULES)}):"]
    for r in RULES:
        lines.append(f"  {r.id} [{r.severity}] {r.name} (scope: {r.scope})")
        lines.append(f"    Rationale: {r.rationale}")
        lines.append(f"    Fix:       {r.fix}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sex_security_audit.py",
        description="Fast static security/OOM/allocator audit CLI for SexOS Rust code.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", help="Scan Rust files for SexOS security/OOM/allocator defects.")
    p_scan.add_argument(
        "--paths",
        nargs="+",
        action="extend",
        default=[],
        help="Files or directories to scan (default: crates/ and servers/ if present, else .).",
    )
    p_scan.add_argument(
        "--changed-against",
        default=None,
        help="Only scan `.rs` files changed or untracked relative to git <REF>.",
    )
    p_scan.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Repository root directory (default: git top-level of cwd, or cwd).",
    )
    p_scan.add_argument(
        "--severity",
        default="ALL",
        type=str.upper,
        choices=("P0", "P1", "ALL"),
        help="Filter reported findings by severity (default: ALL).",
    )
    p_scan.add_argument(
        "--fail-on",
        default="P1",
        type=str.upper,
        choices=("P0", "P1", "NONE"),
        help="Exit 1 when any reported finding has severity >= threshold (default: P1).",
    )
    p_scan.add_argument(
        "--include-tests",
        action="store_true",
        help="Include `#[cfg(test)]` blocks and `tests/` paths (excluded by default).",
    )
    p_scan.add_argument(
        "--rules",
        action="append",
        default=[],
        help="Comma-separated (or repeatable) list of rule IDs to run (e.g. SEXSEC001,SEXSEC002).",
    )
    p_scan.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit strict JSON report.",
    )

    p_rules = sub.add_parser("rules", help="List all built-in audit rules.")
    p_rules.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit built-in rules as JSON.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    try:
        if args.command == "rules":
            if args.json_output:
                payload = {
                    "version": SCHEMA_VERSION,
                    "rules": [
                        {
                            "id": r.id,
                            "name": r.name,
                            "severity": r.severity,
                            "scope": r.scope,
                            "rationale": r.rationale,
                            "fix": r.fix,
                        }
                        for r in RULES
                    ],
                }
                print(json.dumps(payload, indent=2, allow_nan=False))
            else:
                print(format_rules_human())
            return 0

        if args.command == "scan":
            repo_root = _resolve_repo_root(args.repo_root)
            report, exit_code = run_scan(
                repo_root=repo_root,
                paths=args.paths,
                changed_against=args.changed_against,
                severity=args.severity,
                fail_on=args.fail_on,
                include_tests=args.include_tests,
                rules=args.rules,
            )
            if args.json_output:
                print(json.dumps(report, indent=2, allow_nan=False))
            else:
                print(format_scan_human(report))
            return exit_code

        raise AuditError(f"unknown command: {args.command}")
    except AuditError as exc:
        if getattr(args, "json_output", False):
            err_payload = {
                "version": SCHEMA_VERSION,
                "error": str(exc),
            }
            print(json.dumps(err_payload, indent=2, allow_nan=False))
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
