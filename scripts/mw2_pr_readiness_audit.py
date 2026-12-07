#!/usr/bin/env python3
"""Megawave 2 standalone #![no_std] SexOS crate & PR readiness auditor.

Pure-Python stdlib CI & local auditor that verifies standalone `#![no_std]`
SexOS crates before opening a PR onto `origin/master`.

Checks performed per crate:
1. `Cargo.toml` exists and declares zero forbidden external dependencies
   (reports all declared dependencies).
2. `src/lib.rs` declares `no_std` (`#![no_std]` or
   `#![cfg_attr(not(test), no_std)]`) and `#![forbid(unsafe_code)]`.
3. Zero floating-point types (`f32`/`f64`) in non-test source code
   (`+soft-float` safety check).
4. Canonical SexOS terminology check: zero forbidden UI terms (`sudo`,
   `uid 0`, `hotwire`, `inject`) in non-comment, non-test string literals.
5. Optional `--run-rustc`: compiles the crate as `#![no_std]` lib with
   `rustc --edition=<ed> --crate-type=lib -D warnings` and compiles + runs
   unit tests with `rustc --edition=<ed> --test -D warnings`, reporting exact
   pass/fail/ignored counts.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable, Sequence

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]


FORBIDDEN_UI_TERMS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sudo", re.compile(r"\bsudo\b", re.IGNORECASE)),
    ("uid 0", re.compile(r"\buid\s+0\b", re.IGNORECASE)),
    ("hotwire", re.compile(r"\bhotwire\b", re.IGNORECASE)),
    ("inject", re.compile(r"\binject\b", re.IGNORECASE)),
)

NO_STD_ATTR_RE = re.compile(
    r"#!\s*\[\s*(?:no_std|cfg_attr\s*\(\s*not\s*\(\s*test\s*\)\s*,\s*no_std\s*\))\s*\]"
)
FORBID_UNSAFE_ATTR_RE = re.compile(
    r"#!\s*\[\s*forbid\s*\(\s*unsafe_code\s*\)\s*\]"
)

FLOAT_TYPE_RE = re.compile(r"\b(f32|f64)\b")
FLOAT_SUFFIX_RE = re.compile(
    r"\b\d[\d_]*(?:\.[\d_]+)?(?:[eE][+-]?[\d_]+)?_?(f32|f64)\b"
)

TEST_ATTR_RE = re.compile(
    r"^\s*(?:test|cfg\s*\(\s*(?:test|all\s*\(\s*test\b[^)]*\))\s*\))\s*$"
)
RUST_TEST_SUMMARY_RE = re.compile(
    r"test result:\s+(?P<status>\w+)\.\s+"
    r"(?P<passed>\d+)\s+passed;\s+"
    r"(?P<failed>\d+)\s+failed;\s+"
    r"(?P<ignored>\d+)\s+ignored;"
)


@dataclasses.dataclass(frozen=True)
class Finding:
    """A single violation discovered during an audit check."""

    check: str
    file: str
    line: int
    message: str
    snippet: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "check": self.check,
            "file": self.file,
            "line": self.line,
            "message": self.message,
            "snippet": self.snippet,
        }


@dataclasses.dataclass
class RustcCheckResult:
    """Outcome of running rustc lib + test builds and executing tests."""

    enabled: bool = False
    edition: str = "2021"
    lib_ok: bool | None = None
    lib_stderr: str = ""
    test_compile_ok: bool | None = None
    test_compile_stderr: str = ""
    test_run_ok: bool | None = None
    tests_passed: int = 0
    tests_failed: int = 0
    tests_ignored: int = 0
    test_output: str = ""

    @property
    def passed(self) -> bool:
        if not self.enabled:
            return True
        return bool(
            self.lib_ok
            and self.test_compile_ok
            and self.test_run_ok
            and self.tests_failed == 0
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "edition": self.edition,
            "lib_ok": self.lib_ok,
            "lib_stderr": self.lib_stderr,
            "test_compile_ok": self.test_compile_ok,
            "test_compile_stderr": self.test_compile_stderr,
            "test_run_ok": self.test_run_ok,
            "tests_passed": self.tests_passed,
            "tests_failed": self.tests_failed,
            "tests_ignored": self.tests_ignored,
            "passed": self.passed,
        }


@dataclasses.dataclass
class CrateAuditResult:
    """Complete audit report for a single crate."""

    crate_path: str
    crate_name: str
    cargo_toml_ok: bool
    dependencies: list[str]
    external_dependencies: list[str]
    has_no_std: bool
    has_forbid_unsafe: bool
    float_findings: list[Finding]
    terminology_findings: list[Finding]
    other_findings: list[Finding]
    rustc: RustcCheckResult

    @property
    def passed(self) -> bool:
        return (
            self.cargo_toml_ok
            and len(self.external_dependencies) == 0
            and self.has_no_std
            and self.has_forbid_unsafe
            and len(self.float_findings) == 0
            and len(self.terminology_findings) == 0
            and len(self.other_findings) == 0
            and self.rustc.passed
        )

    @property
    def all_findings(self) -> list[Finding]:
        return [
            *self.other_findings,
            *self.float_findings,
            *self.terminology_findings,
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "crate_path": self.crate_path,
            "crate_name": self.crate_name,
            "passed": self.passed,
            "cargo_toml_ok": self.cargo_toml_ok,
            "dependencies": self.dependencies,
            "external_dependencies": self.external_dependencies,
            "has_no_std": self.has_no_std,
            "has_forbid_unsafe": self.has_forbid_unsafe,
            "float_findings": [f.to_dict() for f in self.float_findings],
            "terminology_findings": [
                f.to_dict() for f in self.terminology_findings
            ],
            "other_findings": [f.to_dict() for f in self.other_findings],
            "rustc": self.rustc.to_dict(),
        }


@dataclasses.dataclass(frozen=True)
class StringLiteral:
    """A string literal extracted from non-comment, non-test Rust code."""

    line: int
    content: str
    raw: str


@dataclasses.dataclass(frozen=True)
class ScannedRustSource:
    """Result of lexing a Rust file to separate code, strings, and test blocks."""

    non_test_code_no_strings: str
    non_test_strings: list[StringLiteral]
    full_code_no_comments: str


def _parse_toml_fallback(text: str) -> dict[str, Any]:
    """Minimal Cargo.toml parser fallback if tomllib is unavailable."""
    data: dict[str, Any] = {}
    section: dict[str, Any] = data
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            sec_name = line[1:-1].strip()
            cur = data
            for part in sec_name.split("."):
                cur = cur.setdefault(part.strip().strip('"'), {})
            section = cur
            continue
        if "=" in line:
            key, val = line.split("=", 1)
            key = key.strip().strip('"')
            val = val.strip()
            if val.startswith('"') and val.endswith('"'):
                section[key] = val[1:-1]
            elif val.startswith("{") and val.endswith("}"):
                inner: dict[str, Any] = {}
                for item in val[1:-1].split(","):
                    if "=" in item:
                        ik, iv = item.split("=", 1)
                        inner[ik.strip()] = iv.strip().strip('"')
                section[key] = inner
            else:
                section[key] = val
    return data


def load_cargo_toml(cargo_toml_path: Path) -> dict[str, Any]:
    """Load and parse a Cargo.toml file using stdlib tomllib."""
    raw = cargo_toml_path.read_text(encoding="utf-8")
    if tomllib is not None:
        return tomllib.loads(raw)
    return _parse_toml_fallback(raw)


def inspect_dependencies(
    manifest: dict[str, Any],
    *,
    allow_deps: Iterable[str] = (),
    forbid_all_deps: bool = False,
) -> tuple[list[str], list[str]]:
    """Return (all_declared_deps, forbidden_external_deps) from Cargo.toml.

    Checks `[dependencies]`, `[build-dependencies]`, and any
    `[target.<cfg>.dependencies]` / `[target.<cfg>.build-dependencies]`.
    `[dev-dependencies]` are intentionally excluded because standalone crates
    often keep test-only fixtures or harness crates there.

    A dependency is considered external unless it specifies a local `path`
    (unless `forbid_all_deps=True`, in which case even path deps are flagged
    unless explicitly listed in `allow_deps`).
    """
    allowed = {d.strip() for d in allow_deps if d.strip()}
    all_deps: list[str] = []
    forbidden: list[str] = []

    dep_tables: list[dict[str, Any]] = []
    for key in ("dependencies", "build-dependencies"):
        tbl = manifest.get(key)
        if isinstance(tbl, dict):
            dep_tables.append(tbl)

    targets = manifest.get("target")
    if isinstance(targets, dict):
        for target_cfg in targets.values():
            if isinstance(target_cfg, dict):
                for key in ("dependencies", "build-dependencies"):
                    tbl = target_cfg.get(key)
                    if isinstance(tbl, dict):
                        dep_tables.append(tbl)

    seen_all: set[str] = set()
    seen_forbidden: set[str] = set()
    for tbl in dep_tables:
        for dep_name, spec in tbl.items():
            if dep_name not in seen_all:
                all_deps.append(dep_name)
                seen_all.add(dep_name)
            if dep_name in allowed:
                continue
            is_local_path = isinstance(spec, dict) and "path" in spec
            if forbid_all_deps or not is_local_path:
                if dep_name not in seen_forbidden:
                    forbidden.append(dep_name)
                    seen_forbidden.add(dep_name)

    return all_deps, forbidden


def _match_raw_string(src: str, idx: int) -> tuple[int, str, str] | None:
    """If src[idx:] begins a Rust raw string (r#\"...\"#, br#\"...\"#, cr#\"...\"#),
    return (end_idx, inner_content, raw_literal). Otherwise return None.
    """
    n = len(src)
    j = idx
    if src[j] in ("b", "c") and j + 1 < n and src[j + 1] == "r":
        j += 2
    elif src[j] == "r":
        j += 1
    else:
        return None

    hashes = 0
    while j < n and src[j] == "#":
        hashes += 1
        j += 1
    if j >= n or src[j] != '"':
        return None

    content_start = j + 1
    closing = '"' + ("#" * hashes)
    end_pos = src.find(closing, content_start)
    if end_pos == -1:
        end_idx = n
        return end_idx, src[content_start:end_idx], src[idx:end_idx]
    end_idx = end_pos + len(closing)
    return end_idx, src[content_start:end_pos], src[idx:end_idx]


def _match_quoted_string(src: str, idx: int) -> tuple[int, str, str] | None:
    """If src[idx:] begins a regular/byte/c string (\"...\", b\"...\", c\"...\"),
    return (end_idx, inner_content, raw_literal).
    """
    n = len(src)
    j = idx
    if src[j] in ("b", "c") and j + 1 < n and src[j + 1] == '"':
        j += 1
    elif src[j] != '"':
        return None

    content_start = j + 1
    k = content_start
    while k < n:
        ch = src[k]
        if ch == "\\":
            k += 2
            continue
        if ch == '"':
            return k + 1, src[content_start:k], src[idx : k + 1]
        k += 1
    return n, src[content_start:n], src[idx:n]


def _match_char_literal(src: str, idx: int) -> int | None:
    """If src[idx:] begins a Rust char/byte-char literal ('a', '\\'', b'\"'),
    return end_idx. Lifetimes like 'a or 'static return None.
    """
    n = len(src)
    j = idx
    if src[j] == "b" and j + 1 < n and src[j + 1] == "'":
        j += 1
    elif src[j] != "'":
        return None

    if j + 1 >= n:
        return None
    if src[j + 1] == "\\":
        # Escaped char: '\'', '\n', '\x7f', '\u{1234}'
        k = j + 2
        while k < n and src[k] != "'" and src[k] != "\n":
            k += 1
        if k < n and src[k] == "'":
            return k + 1
        return None
    if j + 2 < n and src[j + 2] == "'" and src[j + 1] != "\n":
        return j + 3
    return None


def _match_outer_attribute(src: str, idx: int) -> tuple[int, str] | None:
    """If src[idx:] begins an outer attribute `#[...]`, return (end_idx, inner)."""
    n = len(src)
    if idx + 1 >= n or src[idx] != "#" or src[idx + 1] != "[":
        return None
    depth = 1
    k = idx + 2
    while k < n and depth > 0:
        ch = src[k]
        if ch == '"':
            res = _match_quoted_string(src, k)
            k = res[0] if res else k + 1
            continue
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        k += 1
    if depth == 0:
        return k, src[idx + 2 : k - 1]
    return None


def scan_rust_source(source: str) -> ScannedRustSource:
    """Lex Rust source, preserving line numbers while stripping comments,
    string contents (captured separately), and `#[cfg(test)]` / `#[test]` items.
    """
    n = len(source)
    i = 0
    line = 1

    code_no_strings: list[str] = []
    full_no_comments: list[str] = []
    non_test_strings: list[StringLiteral] = []

    # State for skipping `#[cfg(test)]` / `#[test]` annotated items:
    # - pending_test_item: saw #[cfg(test)] or #[test], waiting for item `{` or `;`
    # - skipping_test_brace_depth: >0 while inside the test item's `{ ... }`
    pending_test_item = False
    skipping_test_brace_depth = 0

    def emit_spaces_preserving_newlines(chunk: str, target: list[str]) -> None:
        for ch in chunk:
            target.append("\n" if ch == "\n" else " ")

    while i < n:
        ch = source[i]
        in_test = skipping_test_brace_depth > 0

        # Line comment // ...
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            end = source.find("\n", i)
            if end == -1:
                end = n
            chunk = source[i:end]
            emit_spaces_preserving_newlines(chunk, code_no_strings)
            emit_spaces_preserving_newlines(chunk, full_no_comments)
            i = end
            continue

        # Block comment /* ... */ (supports Rust nested block comments)
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            depth = 1
            k = i + 2
            while k < n and depth > 0:
                if source[k] == "/" and k + 1 < n and source[k + 1] == "*":
                    depth += 1
                    k += 2
                elif source[k] == "*" and k + 1 < n and source[k + 1] == "/":
                    depth -= 1
                    k += 2
                else:
                    k += 1
            chunk = source[i:k]
            line += chunk.count("\n")
            emit_spaces_preserving_newlines(chunk, code_no_strings)
            emit_spaces_preserving_newlines(chunk, full_no_comments)
            i = k
            continue

        # Raw string literal: r#"..."#, br#"..."#, cr#"..."#
        raw_match = _match_raw_string(source, i)
        if raw_match is not None:
            end_idx, content, raw_lit = raw_match
            start_line = line
            line += raw_lit.count("\n")
            if not in_test and not pending_test_item:
                non_test_strings.append(
                    StringLiteral(line=start_line, content=content, raw=raw_lit)
                )
            emit_spaces_preserving_newlines(raw_lit, code_no_strings)
            full_no_comments.append(raw_lit)
            i = end_idx
            continue

        # Regular / byte / c string literal: "...", b"...", c"..."
        str_match = _match_quoted_string(source, i)
        if str_match is not None:
            end_idx, content, raw_lit = str_match
            start_line = line
            line += raw_lit.count("\n")
            if not in_test and not pending_test_item:
                non_test_strings.append(
                    StringLiteral(line=start_line, content=content, raw=raw_lit)
                )
            emit_spaces_preserving_newlines(raw_lit, code_no_strings)
            full_no_comments.append(raw_lit)
            i = end_idx
            continue

        # Char literal: 'a', '\'', b'"'
        char_end = _match_char_literal(source, i)
        if char_end is not None:
            chunk = source[i:char_end]
            line += chunk.count("\n")
            emit_spaces_preserving_newlines(chunk, code_no_strings)
            full_no_comments.append(chunk)
            i = char_end
            continue

        # Outer attribute #[...] (do not match inner attribute #![...])
        if ch == "#" and i + 1 < n and source[i + 1] == "[":
            attr_match = _match_outer_attribute(source, i)
            if attr_match is not None:
                end_idx, inner = attr_match
                chunk = source[i:end_idx]
                line += chunk.count("\n")
                full_no_comments.append(chunk)
                if not in_test and TEST_ATTR_RE.match(inner):
                    pending_test_item = True
                if in_test or pending_test_item:
                    emit_spaces_preserving_newlines(chunk, code_no_strings)
                else:
                    code_no_strings.append(chunk)
                i = end_idx
                continue

        # Track braces/semicolons for skipping #[cfg(test)] / #[test] items
        if pending_test_item:
            if ch == "{":
                pending_test_item = False
                skipping_test_brace_depth = 1
            elif ch == ";":
                pending_test_item = False
            emit_spaces_preserving_newlines(ch, code_no_strings)
            full_no_comments.append(ch)
            if ch == "\n":
                line += 1
            i += 1
            continue

        if in_test:
            if ch == "{":
                skipping_test_brace_depth += 1
            elif ch == "}":
                skipping_test_brace_depth -= 1
            emit_spaces_preserving_newlines(ch, code_no_strings)
            full_no_comments.append(ch)
            if ch == "\n":
                line += 1
            i += 1
            continue

        # Normal non-test code character
        code_no_strings.append(ch)
        full_no_comments.append(ch)
        if ch == "\n":
            line += 1
        i += 1

    return ScannedRustSource(
        non_test_code_no_strings="".join(code_no_strings),
        non_test_strings=non_test_strings,
        full_code_no_comments="".join(full_no_comments),
    )


def check_lib_attributes(lib_source: str) -> tuple[bool, bool]:
    """Return (has_no_std, has_forbid_unsafe) from `src/lib.rs`."""
    scanned = scan_rust_source(lib_source)
    code = scanned.full_code_no_comments
    has_no_std = bool(NO_STD_ATTR_RE.search(code))
    has_forbid_unsafe = bool(FORBID_UNSAFE_ATTR_RE.search(code))
    return has_no_std, has_forbid_unsafe


def find_float_violations(
    rel_file: str,
    source: str,
    scanned: ScannedRustSource,
) -> list[Finding]:
    """Detect `f32`/`f64` types or float literal suffixes in non-test code."""
    findings: list[Finding] = []
    orig_lines = source.splitlines()
    code_lines = scanned.non_test_code_no_strings.splitlines()

    for idx, code_line in enumerate(code_lines, start=1):
        matches: list[str] = []
        for m in FLOAT_TYPE_RE.finditer(code_line):
            matches.append(m.group(1))
        for m in FLOAT_SUFFIX_RE.finditer(code_line):
            matches.append(m.group(0))
        if matches:
            snippet = orig_lines[idx - 1].strip() if idx - 1 < len(orig_lines) else ""
            unique_tokens = ", ".join(dict.fromkeys(matches))
            findings.append(
                Finding(
                    check="no_float",
                    file=rel_file,
                    line=idx,
                    message=f"Forbidden floating-point usage in non-test code ({unique_tokens})",
                    snippet=snippet,
                )
            )
    return findings


def find_terminology_violations(
    rel_file: str,
    scanned: ScannedRustSource,
) -> list[Finding]:
    """Detect forbidden UI terms in non-comment, non-test string literals."""
    findings: list[Finding] = []
    for lit in scanned.non_test_strings:
        for term, pattern in FORBIDDEN_UI_TERMS:
            if pattern.search(lit.content):
                snippet = lit.raw.replace("\n", "\\n")
                if len(snippet) > 100:
                    snippet = snippet[:97] + "..."
                findings.append(
                    Finding(
                        check="terminology",
                        file=rel_file,
                        line=lit.line,
                        message=f"Forbidden UI term {term!r} in user string literal",
                        snippet=snippet,
                    )
                )
    return findings


def run_rustc_checks(
    crate_dir: Path,
    crate_name: str,
    edition: str,
    *,
    rustc_bin: str = "rustc",
    timeout_secs: int = 60,
) -> RustcCheckResult:
    """Compile crate as `#![no_std]` lib and compile+run `--test` with `-D warnings`."""
    result = RustcCheckResult(enabled=True, edition=edition)
    lib_rs = crate_dir / "src" / "lib.rs"
    rust_ident = re.sub(r"[^a-zA-Z0-9_]", "_", crate_name) or "crate_under_audit"

    with tempfile.TemporaryDirectory(prefix="mw2_rustc_audit_") as tmpdir:
        rlib_out = Path(tmpdir) / f"lib{rust_ident}.rlib"
        test_bin = Path(tmpdir) / f"{rust_ident}_tests"

        # 1. #![no_std] library compile check
        lib_cmd = [
            rustc_bin,
            f"--edition={edition}",
            "--crate-type=lib",
            "-D",
            "warnings",
            "--crate-name",
            rust_ident,
            str(lib_rs),
            "-o",
            str(rlib_out),
        ]
        try:
            lib_proc = subprocess.run(
                lib_cmd,
                capture_output=True,
                text=True,
                timeout=timeout_secs,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            result.lib_ok = False
            result.lib_stderr = str(exc)
            result.test_compile_ok = False
            result.test_run_ok = False
            return result

        result.lib_ok = lib_proc.returncode == 0
        result.lib_stderr = lib_proc.stderr.strip()

        # 2. --test compile check
        test_compile_cmd = [
            rustc_bin,
            f"--edition={edition}",
            "--test",
            "-D",
            "warnings",
            "--crate-name",
            rust_ident,
            str(lib_rs),
            "-o",
            str(test_bin),
        ]
        try:
            tc_proc = subprocess.run(
                test_compile_cmd,
                capture_output=True,
                text=True,
                timeout=timeout_secs,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            result.test_compile_ok = False
            result.test_compile_stderr = str(exc)
            result.test_run_ok = False
            return result

        result.test_compile_ok = tc_proc.returncode == 0
        result.test_compile_stderr = tc_proc.stderr.strip()

        if not result.test_compile_ok:
            result.test_run_ok = False
            return result

        # 3. Execute compiled test binary
        try:
            run_proc = subprocess.run(
                [str(test_bin)],
                capture_output=True,
                text=True,
                timeout=timeout_secs,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            result.test_run_ok = False
            result.test_output = str(exc)
            return result

        combined_output = (run_proc.stdout + "\n" + run_proc.stderr).strip()
        result.test_output = combined_output
        result.test_run_ok = run_proc.returncode == 0

        summary_match = RUST_TEST_SUMMARY_RE.search(combined_output)
        if summary_match:
            result.tests_passed = int(summary_match.group("passed"))
            result.tests_failed = int(summary_match.group("failed"))
            result.tests_ignored = int(summary_match.group("ignored"))

    return result


def audit_crate(
    crate_path: Path | str,
    *,
    run_rustc: bool = False,
    rustc_bin: str = "rustc",
    allow_deps: Iterable[str] = (),
    forbid_all_deps: bool = False,
) -> CrateAuditResult:
    """Run all readiness checks on a single standalone SexOS crate."""
    path = Path(crate_path)
    crate_name = path.name
    other_findings: list[Finding] = []
    float_findings: list[Finding] = []
    terminology_findings: list[Finding] = []

    cargo_toml_path = path / "Cargo.toml"
    lib_rs_path = path / "src" / "lib.rs"

    cargo_toml_ok = False
    dependencies: list[str] = []
    external_dependencies: list[str] = []
    edition = "2021"

    if not path.is_dir():
        other_findings.append(
            Finding(
                check="crate_path",
                file=str(path),
                line=0,
                message="Crate directory does not exist",
            )
        )
        return CrateAuditResult(
            crate_path=str(path),
            crate_name=crate_name,
            cargo_toml_ok=False,
            dependencies=[],
            external_dependencies=[],
            has_no_std=False,
            has_forbid_unsafe=False,
            float_findings=[],
            terminology_findings=[],
            other_findings=other_findings,
            rustc=RustcCheckResult(enabled=run_rustc),
        )

    if not cargo_toml_path.is_file():
        other_findings.append(
            Finding(
                check="cargo_toml",
                file="Cargo.toml",
                line=0,
                message="Missing Cargo.toml",
            )
        )
    else:
        try:
            manifest = load_cargo_toml(cargo_toml_path)
            cargo_toml_ok = True
            pkg = manifest.get("package")
            if isinstance(pkg, dict):
                if isinstance(pkg.get("name"), str) and pkg["name"]:
                    crate_name = pkg["name"]
                if isinstance(pkg.get("edition"), str) and pkg["edition"]:
                    edition = pkg["edition"]
            dependencies, external_dependencies = inspect_dependencies(
                manifest,
                allow_deps=allow_deps,
                forbid_all_deps=forbid_all_deps,
            )
            if external_dependencies:
                other_findings.append(
                    Finding(
                        check="dependencies",
                        file="Cargo.toml",
                        line=0,
                        message=(
                            "Forbidden external dependencies declared: "
                            + ", ".join(external_dependencies)
                        ),
                    )
                )
        except Exception as exc:
            other_findings.append(
                Finding(
                    check="cargo_toml",
                    file="Cargo.toml",
                    line=0,
                    message=f"Failed to parse Cargo.toml: {exc}",
                )
            )

    has_no_std = False
    has_forbid_unsafe = False

    if not lib_rs_path.is_file():
        other_findings.append(
            Finding(
                check="lib_rs",
                file="src/lib.rs",
                line=0,
                message="Missing src/lib.rs",
            )
        )
    else:
        lib_text = lib_rs_path.read_text(encoding="utf-8")
        has_no_std, has_forbid_unsafe = check_lib_attributes(lib_text)
        if not has_no_std:
            other_findings.append(
                Finding(
                    check="no_std",
                    file="src/lib.rs",
                    line=1,
                    message=(
                        "Missing #![no_std] or "
                        "#![cfg_attr(not(test), no_std)] in src/lib.rs"
                    ),
                )
            )
        if not has_forbid_unsafe:
            other_findings.append(
                Finding(
                    check="forbid_unsafe",
                    file="src/lib.rs",
                    line=1,
                    message="Missing #![forbid(unsafe_code)] in src/lib.rs",
                )
            )

    src_dir = path / "src"
    if src_dir.is_dir():
        rs_files = sorted(src_dir.rglob("*.rs"))
        for rs_file in rs_files:
            rel_file = rs_file.relative_to(path).as_posix()
            text = rs_file.read_text(encoding="utf-8")
            scanned = scan_rust_source(text)
            float_findings.extend(find_float_violations(rel_file, text, scanned))
            terminology_findings.extend(
                find_terminology_violations(rel_file, scanned)
            )

    rustc_res = RustcCheckResult(enabled=False, edition=edition)
    if run_rustc and lib_rs_path.is_file():
        rustc_res = run_rustc_checks(
            path,
            crate_name,
            edition,
            rustc_bin=rustc_bin,
        )
        if not rustc_res.lib_ok:
            other_findings.append(
                Finding(
                    check="rustc_lib",
                    file="src/lib.rs",
                    line=0,
                    message=(
                        "rustc --crate-type=lib -D warnings failed"
                        + (
                            f": {rustc_res.lib_stderr.splitlines()[0]}"
                            if rustc_res.lib_stderr
                            else ""
                        )
                    ),
                )
            )
        if not rustc_res.test_compile_ok:
            other_findings.append(
                Finding(
                    check="rustc_test_compile",
                    file="src/lib.rs",
                    line=0,
                    message=(
                        "rustc --test -D warnings failed"
                        + (
                            f": {rustc_res.test_compile_stderr.splitlines()[0]}"
                            if rustc_res.test_compile_stderr
                            else ""
                        )
                    ),
                )
            )
        elif not rustc_res.test_run_ok or rustc_res.tests_failed > 0:
            other_findings.append(
                Finding(
                    check="rustc_test_run",
                    file="src/lib.rs",
                    line=0,
                    message=(
                        f"rustc unit tests failed "
                        f"({rustc_res.tests_passed} passed, "
                        f"{rustc_res.tests_failed} failed)"
                    ),
                )
            )

    return CrateAuditResult(
        crate_path=str(path),
        crate_name=crate_name,
        cargo_toml_ok=cargo_toml_ok,
        dependencies=dependencies,
        external_dependencies=external_dependencies,
        has_no_std=has_no_std,
        has_forbid_unsafe=has_forbid_unsafe,
        float_findings=float_findings,
        terminology_findings=terminology_findings,
        other_findings=other_findings,
        rustc=rustc_res,
    )


def format_markdown(results: Sequence[CrateAuditResult]) -> str:
    """Render concise Markdown summary of crate audit results."""
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    failed = total - passed
    overall = "PASS" if failed == 0 else "FAIL"

    lines: list[str] = [
        f"## MW2 PR Readiness Audit: {overall} ({passed}/{total} crates clean)",
        "",
        "| Crate | Cargo/Deps | `no_std` | `forbid(unsafe)` | No Floats | Terminology | rustc | Status |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for r in results:
        if not r.cargo_toml_ok:
            deps_cell = "FAIL (Cargo.toml)"
        elif r.external_dependencies:
            deps_cell = f"FAIL ({', '.join(r.external_dependencies)})"
        elif r.dependencies:
            deps_cell = f"PASS (local: {', '.join(r.dependencies)})"
        else:
            deps_cell = "PASS (0 deps)"

        no_std_cell = "PASS" if r.has_no_std else "FAIL"
        unsafe_cell = "PASS" if r.has_forbid_unsafe else "FAIL"
        float_cell = (
            "PASS"
            if not r.float_findings
            else f"FAIL ({len(r.float_findings)})"
        )
        term_cell = (
            "PASS"
            if not r.terminology_findings
            else f"FAIL ({len(r.terminology_findings)})"
        )

        if not r.rustc.enabled:
            rustc_cell = "skipped"
        elif r.rustc.passed:
            rustc_cell = (
                f"PASS (lib ok; {r.rustc.tests_passed} passed, "
                f"{r.rustc.tests_failed} failed)"
            )
        else:
            rustc_cell = (
                f"FAIL (lib={'ok' if r.rustc.lib_ok else 'fail'}; "
                f"{r.rustc.tests_passed} passed, {r.rustc.tests_failed} failed)"
            )

        status_cell = "PASS" if r.passed else "FAIL"
        lines.append(
            f"| `{r.crate_name}` | {deps_cell} | {no_std_cell} | {unsafe_cell} "
            f"| {float_cell} | {term_cell} | {rustc_cell} | **{status_cell}** |"
        )

    findings_present = any(r.all_findings for r in results)
    if findings_present:
        lines.append("")
        lines.append("### Findings")
        for r in results:
            if not r.all_findings:
                continue
            lines.append(f"- **`{r.crate_name}`** (`{r.crate_path}`):")
            for f in r.all_findings:
                loc = f"{f.file}:{f.line}" if f.line > 0 else f.file
                snip = f" — `{f.snippet}`" if f.snippet else ""
                lines.append(f"  - [{f.check}] `{loc}`: {f.message}{snip}")

    return "\n".join(lines) + "\n"


def format_json(results: Sequence[CrateAuditResult]) -> str:
    """Render JSON summary of crate audit results."""
    payload = {
        "passed": all(r.passed for r in results),
        "total_crates": len(results),
        "passed_crates": sum(1 for r in results if r.passed),
        "failed_crates": sum(1 for r in results if not r.passed),
        "crates": [r.to_dict() for r in results],
    }
    return json.dumps(payload, indent=2) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Audit standalone #![no_std] SexOS crates for MW2 PR readiness."
        )
    )
    parser.add_argument(
        "crates",
        nargs="+",
        help="One or more crate directories to audit (e.g. crates/sex-dgpu-policy).",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Output report format (default: markdown).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Shorthand for --format json.",
    )
    parser.add_argument(
        "--run-rustc",
        action="store_true",
        help=(
            "Compile crate with `rustc --edition=<ed> --crate-type=lib -D warnings` "
            "and compile+run unit tests with `rustc --edition=<ed> --test -D warnings`."
        ),
    )
    parser.add_argument(
        "--rustc-bin",
        default=os.environ.get("RUSTC", "rustc"),
        help="Path to rustc executable (default: rustc or $RUSTC).",
    )
    parser.add_argument(
        "--allow-dep",
        action="append",
        default=[],
        help="Allow a specific dependency name (may be passed multiple times).",
    )
    parser.add_argument(
        "--forbid-all-deps",
        action="store_true",
        help="Flag even local path dependencies unless explicitly allowed.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    out_format = "json" if args.json else args.format

    results = [
        audit_crate(
            crate_path,
            run_rustc=args.run_rustc,
            rustc_bin=args.rustc_bin,
            allow_deps=args.allow_dep,
            forbid_all_deps=args.forbid_all_deps,
        )
        for crate_path in args.crates
    ]

    if out_format == "json":
        sys.stdout.write(format_json(results))
    else:
        sys.stdout.write(format_markdown(results))

    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
