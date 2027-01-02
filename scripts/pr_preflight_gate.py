#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fast, zero-dependency pre-PR verification gate for SexOS branches.

Usage:
  python3 scripts/pr_preflight_gate.py [--repo PATH] [--base origin/master]
                                       [--json] [--allow-dirty] [--full]

Checks:
  1. clean_worktree   Working tree has no uncommitted changes (unless --allow-dirty).
  2. commit_identity  Author and committer match xirtus noreply across base..HEAD.
  3. ai_attribution   No attribution trailers, phrases, or agent tokens in commit
                      messages or added diff lines across base..HEAD.
  4. spdx_headers     Valid SPDX-License-Identifier (GPL-3.0-only or
                      GPL-2.0-or-later OR MIT) within first 3 lines of every newly
                      added .rs/.py/.sh/.c/.h file.
  5. self_wait_pins   Delegates to scripts/self_wait_pin.py check when present.
  6. abi_inputs       Validates spec/abi_inputs.d/*.sha256 shards (and ABI_INPUTS
                      parity when scripts/entrypoint_build.sh is present), plus
                      scripts/check_abi_freeze.py when ABI-freeze paths change
                      or --full is passed.
  7. forbidden_paths  Rejects tracked target/ artifacts and legacy
                      spec/abi_inputs.sha256 tracking or churn.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
EXPECTED_AUTHOR_NAME = "xirtus"
EXPECTED_AUTHOR_EMAIL = "8495145+xirtus@users.noreply.github.com"
EXPECTED_IDENTITY = f"{EXPECTED_AUTHOR_NAME} <{EXPECTED_AUTHOR_EMAIL}>"

SPDX_EXTENSIONS = frozenset({".rs", ".py", ".sh", ".c", ".h"})
ALLOWED_SPDX = frozenset({"GPL-3.0-only", "GPL-2.0-or-later OR MIT"})
SPDX_RE = re.compile(
    r"^\s*(?://!|//|/\*!|/\*|\*|#)\s*SPDX-License-Identifier:\s*(.+?)\s*(?:\*/)?\s*$"
)

ABI_SHARD_LINE_RE = re.compile(r"^([0-9a-f]{64})  ([^\s]+)$")
ABI_FREEZE_PREFIXES = (
    "kernel/src/syscalls/",
    "crates/sex-pdx/",
    "docs/abi/",
    "spec/abi_inputs.d/",
)
ABI_FREEZE_FILES = frozenset({"scripts/check_abi_freeze.py"})
LEGACY_ABI_FILE = "spec/abi_inputs.sha256"

DIFF_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
MAX_DETAILS = 20


def _join(*parts: str) -> str:
    return "".join(parts)


# Patterns are assembled from short fragments so this file contains no literal
# attribution trailers, vendor names, or model identifiers in its own diff.
_ATTRIBUTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "trailer",
        re.compile(
            _join(r"\bco", "-", "auth", "ored", "-", "by", r"\s*:"),
            re.IGNORECASE,
        ),
    ),
    (
        "generated_phrase",
        re.compile(
            _join(
                r"\b(?:gen",
                "erated",
                r"\s+(?:wi",
                "th|by)",
                r"\s+(?:an?\s+)?(?:a\.?i\.?|l\.?l\.?m\.?|bo",
                "t)",
                r"|auth",
                "ored",
                r"\s+by\s+(?:an?\s+)?(?:a\.?i\.?|l\.?l\.?m\.?)",
                r"|a\.?i\.?[-\s]+gen",
                "erated",
                r"|l\.?l\.?m\.?[-\s]+gen",
                "erated",
                r"|a\.?i\.?[-\s]+ass",
                r"isted)\b",
            ),
            re.IGNORECASE,
        ),
    ),
    (
        "agent_token",
        re.compile(
            r"\b(?:"
            + "|".join(
                (
                    _join("cl", "au", "de"),
                    _join("an", "th", "ro", "pi", "c"),
                    _join("op", "en", "ai"),
                    _join("ch", "at", "gp", "t"),
                    _join("co", "pi", "lo", "t"),
                    _join("ge", "mi", "ni"),
                    _join("de", "ep", "se", "ek"),
                    _join("wi", "nd", "su", "rf"),
                    _join("cu", "rs", "or", "ai"),
                    _join("an", "ti", "gr", "av", "it", "y"),
                    _join("co", "de", "x"),
                    _join("ai", "de", "r"),
                    _join("gp", "t-?", r"[345o]"),
                )
            )
            + r")\b",
            re.IGNORECASE,
        ),
    ),
)


def _redact(token: str) -> str:
    if len(token) <= 2:
        return "*" * len(token)
    return f"{token[0]}***{token[-1]}"


def _find_attribution(line: str) -> tuple[str, str] | None:
    for rule_name, pattern in _ATTRIBUTION_RULES:
        m = pattern.search(line)
        if m:
            return rule_name, _redact(m.group(0).strip())
    return None


def _cap_details(items: list[str]) -> list[str]:
    if len(items) <= MAX_DETAILS:
        return items
    return items[:MAX_DETAILS] + [f"... ({len(items) - MAX_DETAILS} more)"]


def _make_check(
    name: str,
    status: str,
    message: str,
    started: float,
    details: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "status": status,
        "message": message,
        "elapsed_ms": round((time.monotonic() - started) * 1000.0, 2),
        "details": _cap_details(details or []),
    }


def _git_bytes(repo: Path, *args: str, input_bytes: bytes | None = None) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        input=input_bytes,
        capture_output=True,
        check=False,
    )


def _git_text(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    res = _git_bytes(repo, *args)
    return subprocess.CompletedProcess(
        res.args,
        res.returncode,
        res.stdout.decode("utf-8", errors="replace"),
        res.stderr.decode("utf-8", errors="replace"),
    )


def _check_clean_worktree(repo: Path, allow_dirty: bool) -> dict[str, Any]:
    t0 = time.monotonic()
    res = _git_bytes(repo, "status", "--porcelain=v1", "-z")
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        return _make_check("clean_worktree", "fail", f"git status failed: {err}", t0)
    entries = [e.decode("utf-8", errors="replace") for e in res.stdout.split(b"\0") if e]
    if not entries:
        return _make_check("clean_worktree", "pass", "working tree is clean", t0)
    if allow_dirty:
        return _make_check(
            "clean_worktree",
            "skipped",
            f"{len(entries)} uncommitted change(s) allowed via --allow-dirty",
            t0,
            entries,
        )
    return _make_check(
        "clean_worktree",
        "fail",
        f"working tree is dirty ({len(entries)} entry/entries)",
        t0,
        entries,
    )


def _parse_diff_line_path(raw: str) -> str:
    if raw.startswith("b/"):
        raw = raw[2:]
    return raw.rstrip("\t")


def _parse_diff_git_b_path(header: str) -> str:
    # Format: "diff --git a/<p1> b/<p2>"
    body = header[len("diff --git "):]
    if body.startswith("a/"):
        idx = body.find(" b/")
        if idx != -1:
            return body[idx + 3 :]
    return body


def _collect_commits_and_identity(
    repo: Path,
    rev_range: str,
    base_label: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.monotonic()
    res = _git_text(
        repo,
        "log",
        "--format=%H%x1f%an%x1f%ae%x1f%cn%x1f%ce%x1f%B%x1e",
        rev_range,
    )
    if res.returncode != 0:
        err = f"git log failed: {res.stderr.strip()}"
        return (
            _make_check("commit_identity", "fail", err, t0),
            _make_check("ai_attribution", "fail", err, t0),
        )
    records = [r.lstrip("\n") for r in res.stdout.split("\x1e") if r.strip("\n")]
    if not records:
        return (
            _make_check("commit_identity", "pass", f"no commits in {base_label}..HEAD", t0),
            _make_check("ai_attribution", "pass", "no commits to scan", t0),
        )
    bad_id: list[str] = []
    attr_findings: list[str] = []
    for rec in records:
        fields = rec.split("\x1f", 5)
        if len(fields) != 6:
            bad_id.append(f"malformed log record: {rec!r}")
            continue
        sha, an, ae, cn, ce, body = fields
        short = sha[:12]
        if an != EXPECTED_AUTHOR_NAME or ae != EXPECTED_AUTHOR_EMAIL:
            bad_id.append(f"{short}: author is '{an} <{ae}>' (expected '{EXPECTED_IDENTITY}')")
        if cn != EXPECTED_AUTHOR_NAME or ce != EXPECTED_AUTHOR_EMAIL:
            bad_id.append(f"{short}: committer is '{cn} <{ce}>' (expected '{EXPECTED_IDENTITY}')")
        for lineno, line in enumerate(body.splitlines(), start=1):
            hit = _find_attribution(line)
            if hit:
                rule_name, redacted = hit
                attr_findings.append(f"commit {short} line {lineno}: {rule_name} ({redacted})")

    if bad_id:
        id_check = _make_check(
            "commit_identity",
            "fail",
            f"{len(bad_id)} author/committer mismatch(es) across {len(records)} commit(s)",
            t0,
            bad_id,
        )
    else:
        id_check = _make_check(
            "commit_identity",
            "pass",
            f"{len(records)} commit(s) match {EXPECTED_IDENTITY} (author & committer)",
            t0,
        )
    attr_meta = {
        "commit_count": len(records),
        "findings": attr_findings,
        "started": t0,
    }
    return id_check, attr_meta


def _scan_diff(
    repo: Path,
    rev_range: str,
) -> tuple[list[str], list[str], list[str], str | None, float]:
    """Single git diff pass returning (attr_findings, added_files, changed_paths, error, started)."""
    t0 = time.monotonic()
    res = _git_text(
        repo,
        "-c",
        "core.quotepath=false",
        "diff",
        "--no-color",
        "--no-ext-diff",
        "-U0",
        "--diff-filter=ACMRT",
        rev_range,
    )
    if res.returncode != 0:
        return [], [], [], f"git diff failed: {res.stderr.strip()}", t0

    attr_findings: list[str] = []
    added_files: list[str] = []
    changed_paths: list[str] = []
    seen_changed: set[str] = set()
    seen_added: set[str] = set()

    cur_file = "<unknown>"
    cur_line = 0
    in_hunk = False
    file_is_new = False
    file_recorded = False
    header_fallback: str | None = None

    def _record_current(path: str) -> None:
        nonlocal file_recorded
        if not path or path == "/dev/null":
            return
        if path not in seen_changed:
            seen_changed.add(path)
            changed_paths.append(path)
        if file_is_new and path not in seen_added:
            seen_added.add(path)
            added_files.append(path)
        file_recorded = True

    def _flush_pending() -> None:
        if header_fallback and not file_recorded:
            _record_current(header_fallback)

    for raw_line in res.stdout.splitlines():
        if raw_line.startswith("diff --git "):
            _flush_pending()
            header_fallback = _parse_diff_git_b_path(raw_line)
            cur_file = header_fallback
            cur_line = 0
            in_hunk = False
            file_is_new = False
            file_recorded = False
            continue
        if not in_hunk:
            if raw_line.startswith("new file mode "):
                file_is_new = True
                continue
            if raw_line.startswith("rename to "):
                header_fallback = raw_line[len("rename to "):]
                cur_file = header_fallback
                continue
            if raw_line.startswith("copy to "):
                header_fallback = raw_line[len("copy to "):]
                cur_file = header_fallback
                continue
            if raw_line.startswith("+++ "):
                target = raw_line[4:]
                if target == "/dev/null":
                    cur_file = "/dev/null"
                else:
                    cur_file = _parse_diff_line_path(target)
                    _record_current(cur_file)
                continue
            if raw_line.startswith("Binary files "):
                # Format: "Binary files <old> and <new> differ"
                if header_fallback:
                    _record_current(header_fallback)
                continue
        if raw_line.startswith("@@ "):
            m = DIFF_HUNK_RE.match(raw_line)
            cur_line = int(m.group(1)) if m else 0
            in_hunk = True
            continue
        if in_hunk and raw_line.startswith("+") and cur_file != "/dev/null":
            hit = _find_attribution(raw_line[1:])
            if hit:
                rule_name, redacted = hit
                attr_findings.append(f"{cur_file}:{cur_line}: {rule_name} ({redacted})")
            cur_line += 1

    _flush_pending()
    return attr_findings, added_files, changed_paths, None, t0


def _build_attribution_check(
    commit_meta: dict[str, Any],
    diff_findings: list[str],
    diff_error: str | None,
    base_label: str,
) -> dict[str, Any]:
    if commit_meta.get("status") in ("pass", "fail"):
        return commit_meta
    t0 = commit_meta["started"]
    if diff_error is not None:
        return _make_check("ai_attribution", "fail", diff_error, t0)
    findings = commit_meta["findings"] + diff_findings
    commit_count = commit_meta["commit_count"]
    if findings:
        return _make_check(
            "ai_attribution",
            "fail",
            f"{len(findings)} attribution match(es) in {base_label}..HEAD",
            t0,
            findings,
        )
    return _make_check(
        "ai_attribution",
        "pass",
        f"zero attribution matches across {commit_count} commit(s) and added diff lines",
        t0,
    )


def _read_head_blobs(repo: Path, rel_paths: list[str]) -> dict[str, bytes]:
    if not rel_paths:
        return {}
    req = "".join(f"HEAD:{p}\n" for p in rel_paths).encode("utf-8")
    res = _git_bytes(repo, "cat-file", "--batch", input_bytes=req)
    if res.returncode != 0:
        raise RuntimeError(res.stderr.decode("utf-8", errors="replace").strip())
    data = res.stdout
    out: dict[str, bytes] = {}
    pos = 0
    for p in rel_paths:
        nl = data.find(b"\n", pos)
        if nl == -1:
            raise RuntimeError(f"truncated git cat-file header for {p}")
        header = data[pos:nl].decode("utf-8", errors="replace")
        pos = nl + 1
        parts = header.split()
        if len(parts) >= 2 and parts[1] == "missing":
            continue
        if len(parts) != 3:
            raise RuntimeError(f"unexpected git cat-file header for {p}: {header!r}")
        size = int(parts[2])
        blob = data[pos : pos + size]
        pos += size
        if pos < len(data) and data[pos : pos + 1] == b"\n":
            pos += 1
        out[p] = blob
    return out


def _check_spdx_headers(
    repo: Path,
    added_files: list[str],
    diff_error: str | None,
    use_worktree: bool,
) -> dict[str, Any]:
    t0 = time.monotonic()
    if diff_error is not None:
        return _make_check("spdx_headers", "fail", diff_error, t0)
    checked = [p for p in added_files if Path(p).suffix in SPDX_EXTENSIONS]
    if not checked:
        return _make_check(
            "spdx_headers",
            "pass",
            "no newly added .rs/.py/.sh/.c/.h files",
            t0,
        )
    blobs: dict[str, bytes] = {}
    need_git: list[str] = []
    if use_worktree:
        for p in checked:
            fp = repo / p
            if fp.is_file() and not fp.is_symlink():
                try:
                    with fp.open("rb") as fh:
                        blobs[p] = fh.read()
                except OSError:
                    need_git.append(p)
            else:
                need_git.append(p)
    else:
        need_git = checked

    if need_git:
        try:
            blobs.update(_read_head_blobs(repo, need_git))
        except RuntimeError as exc:
            return _make_check("spdx_headers", "fail", f"could not read added blobs: {exc}", t0)

    bad: list[str] = []
    for p in checked:
        raw = blobs.get(p)
        if raw is None:
            bad.append(f"{p}: missing blob in HEAD")
            continue
        text = raw.decode("utf-8", errors="replace")
        lines = text.splitlines()
        found_value: str | None = None
        found_line = 0
        for idx, line in enumerate(lines[:3], start=1):
            m = SPDX_RE.match(line)
            if m:
                found_value = m.group(1).strip()
                found_line = idx
                break
        if found_value is None:
            late = next(
                (idx for idx, line in enumerate(lines[3:], start=4) if SPDX_RE.match(line)),
                None,
            )
            if late is not None:
                bad.append(f"{p}: SPDX-License-Identifier on line {late} (must be within first 3 lines)")
            else:
                bad.append(f"{p}: missing SPDX-License-Identifier in first 3 lines")
        elif found_value not in ALLOWED_SPDX:
            bad.append(
                f"{p}:{found_line}: unsupported SPDX identifier '{found_value}' "
                f"(allowed: GPL-3.0-only, GPL-2.0-or-later OR MIT)"
            )
    if bad:
        return _make_check(
            "spdx_headers",
            "fail",
            f"{len(bad)}/{len(checked)} newly added file(s) failed SPDX check",
            t0,
            bad,
        )
    return _make_check(
        "spdx_headers",
        "pass",
        f"{len(checked)} newly added file(s) have valid SPDX header",
        t0,
    )


def _check_self_wait_pins(repo: Path) -> dict[str, Any]:
    t0 = time.monotonic()
    pin_script = repo / "scripts" / "self_wait_pin.py"
    if not pin_script.is_file():
        return _make_check(
            "self_wait_pins",
            "skipped",
            "scripts/self_wait_pin.py not present",
            t0,
        )
    try:
        res = subprocess.run(
            [sys.executable, str(pin_script), "check"],
            cwd=str(repo),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return _make_check(
            "self_wait_pins",
            "fail",
            "scripts/self_wait_pin.py check timed out after 15s",
            t0,
        )
    lines = [ln.strip() for ln in (res.stdout + "\n" + res.stderr).splitlines() if ln.strip()]
    if res.returncode == 0:
        msg = lines[0] if lines else "all self-wait pins match"
        return _make_check("self_wait_pins", "pass", msg, t0)
    return _make_check(
        "self_wait_pins",
        "fail",
        f"scripts/self_wait_pin.py check exited {res.returncode}",
        t0,
        lines,
    )


def _parse_entrypoint_abi_inputs(entrypoint: Path) -> list[str] | None:
    text = entrypoint.read_text(encoding="utf-8", errors="replace")
    in_block = False
    inputs: list[str] = []
    for line in text.splitlines():
        if not in_block:
            if line.startswith("ABI_INPUTS=("):
                in_block = True
            continue
        if line.startswith(")"):
            return inputs
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            inputs.append(stripped)
    return None


def _abi_freeze_relevant(changed_paths: list[str]) -> bool:
    for p in changed_paths:
        if p in ABI_FREEZE_FILES or p.startswith(ABI_FREEZE_PREFIXES):
            return True
    return False


def _check_abi_inputs(
    repo: Path,
    changed_paths: list[str],
    full: bool,
) -> dict[str, Any]:
    t0 = time.monotonic()
    abi_dir = repo / "spec" / "abi_inputs.d"
    freeze_script = repo / "scripts" / "check_abi_freeze.py"
    freeze_snapshot = repo / "docs" / "abi" / "SYSCALL_ABI_V1_SNAPSHOT.json"
    has_abi_dir = abi_dir.is_dir()
    has_freeze = freeze_script.is_file() and freeze_snapshot.is_file()

    if not has_abi_dir and not has_freeze:
        return _make_check(
            "abi_inputs",
            "skipped",
            "no spec/abi_inputs.d or scripts/check_abi_freeze.py present",
            t0,
        )

    errors: list[str] = []
    notes: list[str] = []

    if has_abi_dir:
        shards = sorted(abi_dir.glob("*.sha256"))
        if not shards:
            errors.append("no *.sha256 shards in spec/abi_inputs.d")
        else:
            shard_targets: set[str] = set()
            for shard in shards:
                if not shard.is_file():
                    errors.append(f"non-file shard: spec/abi_inputs.d/{shard.name}")
                    continue
                raw = shard.read_bytes()
                if not raw.endswith(b"\n"):
                    errors.append(f"spec/abi_inputs.d/{shard.name}: missing trailing newline")
                    continue
                lines = raw.decode("utf-8", errors="replace").splitlines()
                if len(lines) != 1:
                    errors.append(
                        f"spec/abi_inputs.d/{shard.name}: expected 1 line, got {len(lines)}"
                    )
                    continue
                m = ABI_SHARD_LINE_RE.match(lines[0])
                if not m:
                    errors.append(f"spec/abi_inputs.d/{shard.name}: malformed line")
                    continue
                expected_digest, rel_path = m.group(1), m.group(2)
                if rel_path.startswith("/") or ".." in Path(rel_path).parts:
                    errors.append(f"spec/abi_inputs.d/{shard.name}: unsafe path '{rel_path}'")
                    continue
                expected_name = rel_path.replace("/", "__") + ".sha256"
                if shard.name != expected_name:
                    errors.append(
                        f"spec/abi_inputs.d/{shard.name}: expected filename '{expected_name}'"
                    )
                    continue
                target = repo / rel_path
                if not target.is_file():
                    errors.append(
                        f"spec/abi_inputs.d/{shard.name}: missing target '{rel_path}'"
                    )
                    continue
                actual_digest = hashlib.sha256(target.read_bytes()).hexdigest()
                if actual_digest != expected_digest:
                    errors.append(
                        f"spec/abi_inputs.d/{shard.name}: sha256 mismatch for '{rel_path}'"
                    )
                    continue
                shard_targets.add(rel_path)

            entrypoint = repo / "scripts" / "entrypoint_build.sh"
            if entrypoint.is_file():
                declared = _parse_entrypoint_abi_inputs(entrypoint)
                if declared is not None:
                    declared_set = set(declared)
                    if declared_set != shard_targets:
                        missing = sorted(declared_set - shard_targets)
                        extra = sorted(shard_targets - declared_set)
                        for p in missing:
                            errors.append(f"ABI_INPUTS entry missing shard: {p}")
                        for p in extra:
                            errors.append(f"orphan shard not in ABI_INPUTS: {p}")
            notes.append(f"{len(shards)} shard(s)")

    if has_freeze and (full or _abi_freeze_relevant(changed_paths)):
        try:
            res = subprocess.run(
                [sys.executable, str(freeze_script), "--json"],
                cwd=str(repo),
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if res.returncode != 0:
                try:
                    report = json.loads(res.stdout)
                    for v in report.get("violations", []):
                        errors.append(f"abi_freeze [{v.get('kind', '?')}]: {v.get('message', '')}")
                except json.JSONDecodeError:
                    detail = (res.stdout + "\n" + res.stderr).strip()
                    errors.append(f"scripts/check_abi_freeze.py exited {res.returncode}: {detail}")
            else:
                notes.append("abi_freeze ok")
        except subprocess.TimeoutExpired:
            errors.append("scripts/check_abi_freeze.py timed out after 15s")
    elif has_freeze:
        notes.append("abi_freeze skipped (no ABI paths changed)")

    if errors:
        return _make_check(
            "abi_inputs",
            "fail",
            f"{len(errors)} ABI validation error(s)",
            t0,
            errors,
        )
    return _make_check("abi_inputs", "pass", ", ".join(notes) + " valid", t0)


def _build_forbidden_paths_check(
    ls_res: subprocess.CompletedProcess[bytes],
    changed_paths: list[str],
    diff_error: str | None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    if ls_res.returncode != 0:
        err = ls_res.stderr.decode("utf-8", errors="replace").strip()
        return _make_check("forbidden_paths", "fail", f"git ls-files failed: {err}", t0)
    if diff_error is not None:
        return _make_check("forbidden_paths", "fail", diff_error, t0)

    tracked = [p.decode("utf-8", errors="replace") for p in ls_res.stdout.split(b"\0") if p]
    bad: list[str] = []
    for p in tracked:
        parts = p.split("/")
        if "target" in parts[:-1]:
            bad.append(f"tracked target/ artifact: {p}")
        elif p == LEGACY_ABI_FILE:
            bad.append(f"tracked legacy single-file manifest: {p}")
    if (
        LEGACY_ABI_FILE in changed_paths
        and f"tracked legacy single-file manifest: {LEGACY_ABI_FILE}" not in bad
    ):
        bad.append(f"diff modifies legacy single-file manifest: {LEGACY_ABI_FILE}")

    if bad:
        return _make_check(
            "forbidden_paths",
            "fail",
            f"{len(bad)} forbidden tracked/modified path(s)",
            t0,
            bad,
        )
    return _make_check(
        "forbidden_paths",
        "pass",
        f"no tracked target/ or {LEGACY_ABI_FILE} across {len(tracked)} tracked file(s)",
        t0,
    )


def run_preflight(
    repo_arg: Path,
    base: str,
    allow_dirty: bool = False,
    full: bool = False,
) -> dict[str, Any]:
    total_t0 = time.monotonic()

    rp_res = _git_text(repo_arg, "rev-parse", "--show-toplevel", "HEAD")
    if rp_res.returncode != 0:
        err = rp_res.stderr.strip()
        if "not a git repository" in err.lower():
            raise RuntimeError(f"not a git repository: {repo_arg}")
        raise RuntimeError(f"cannot resolve repository/HEAD in {repo_arg}: {err}")
    rp_lines = [ln.strip() for ln in rp_res.stdout.splitlines() if ln.strip()]
    if len(rp_lines) < 2:
        raise RuntimeError(f"unexpected rev-parse output in {repo_arg}: {rp_res.stdout!r}")
    repo = Path(rp_lines[0])
    head_sha = rp_lines[1]

    mb_res = _git_text(repo, "merge-base", base, head_sha)
    if mb_res.returncode != 0:
        raise RuntimeError(f"cannot resolve merge-base for '{base}' and HEAD: {mb_res.stderr.strip()}")
    merge_base = mb_res.stdout.strip()
    has_commits = merge_base != head_sha
    rev_range = f"{merge_base}..HEAD"

    # Fan out independent git calls and the optional self-wait hook in parallel.
    results: dict[str, Any] = {}
    threads: list[threading.Thread] = []

    def _spawn(key: str, fn: Any, *args: Any) -> None:
        def _target() -> None:
            results[key] = fn(*args)

        t = threading.Thread(target=_target, daemon=True)
        t.start()
        threads.append(t)

    _spawn("clean", _check_clean_worktree, repo, allow_dirty)
    _spawn("pin", _check_self_wait_pins, repo)
    _spawn("ls", _git_bytes, repo, "ls-files", "-z")
    if has_commits:
        _spawn("commits", _collect_commits_and_identity, repo, rev_range, base)
        _spawn("diff", _scan_diff, repo, rev_range)

    for t in threads:
        t.join()

    clean_check = results["clean"]
    pin_check = results["pin"]
    ls_res = results["ls"]

    if has_commits:
        identity_check, attr_meta = results["commits"]
        diff_findings, added_files, changed_paths, diff_error, _ = results["diff"]
        attr_check = _build_attribution_check(attr_meta, diff_findings, diff_error, base)
        spdx_check = _check_spdx_headers(
            repo,
            added_files,
            diff_error,
            use_worktree=clean_check["status"] == "pass",
        )
    else:
        t_empty = time.monotonic()
        identity_check = _make_check("commit_identity", "pass", f"no commits in {base}..HEAD", t_empty)
        attr_check = _make_check("ai_attribution", "pass", f"no commits in {base}..HEAD", t_empty)
        spdx_check = _make_check("spdx_headers", "pass", "no newly added .rs/.py/.sh/.c/.h files", t_empty)
        changed_paths = []
        diff_error = None

    abi_check = _check_abi_inputs(repo, changed_paths, full=full)
    forbidden_check = _build_forbidden_paths_check(ls_res, changed_paths, diff_error)

    checks = [
        clean_check,
        identity_check,
        attr_check,
        spdx_check,
        pin_check,
        abi_check,
        forbidden_check,
    ]
    passed = sum(1 for c in checks if c["status"] == "pass")
    failed = sum(1 for c in checks if c["status"] == "fail")
    skipped = sum(1 for c in checks if c["status"] == "skipped")

    return {
        "schema_version": SCHEMA_VERSION,
        "ok": failed == 0,
        "repo": str(repo),
        "base": base,
        "merge_base": merge_base,
        "head": head_sha,
        "elapsed_ms": round((time.monotonic() - total_t0) * 1000.0, 2),
        "summary": {
            "passed": passed,
            "failed": failed,
            "skipped": skipped,
            "total": len(checks),
        },
        "checks": checks,
    }


def _format_human(report: dict[str, Any]) -> str:
    s = report["summary"]
    verdict = "PASS" if report["ok"] else "FAIL"
    lines = [
        f"pr-preflight: {verdict} "
        f"({s['passed']} passed, {s['failed']} failed, {s['skipped']} skipped, "
        f"{report['elapsed_ms']:.1f} ms)"
    ]
    labels = {"pass": "PASS", "fail": "FAIL", "skipped": "SKIP"}
    for chk in report["checks"]:
        tag = labels.get(chk["status"], chk["status"].upper())
        lines.append(f"  [{tag}] {chk['name']}: {chk['message']} ({chk['elapsed_ms']:.1f} ms)")
        for detail in chk["details"]:
            lines.append(f"    - {detail}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fast zero-dependency pre-PR verification gate for SexOS branches."
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path("."),
        help="Path inside the git repository to verify (default: current directory).",
    )
    parser.add_argument(
        "--base",
        default="origin/master",
        help="Base git ref to compare HEAD against (default: origin/master).",
    )
    parser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Emit structured JSON report.",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Skip failing on uncommitted working tree changes.",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Always run scripts/check_abi_freeze.py when present, even if no ABI paths changed.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = run_preflight(
            repo_arg=args.repo,
            base=args.base,
            allow_dirty=args.allow_dirty,
            full=args.full,
        )
    except RuntimeError as exc:
        if args.json_output:
            print(json.dumps({"schema_version": SCHEMA_VERSION, "ok": False, "error": str(exc)}))
        else:
            print(f"pr-preflight: ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json_output:
        print(json.dumps(report, indent=2))
    else:
        print(_format_human(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
