#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""PR Overlap Radar & Lossless Worktree GC Auditor.

Fast, fail-closed CLI companion to `scripts/pre_mq_gate.py` and
`scripts/x17/verify_mw_stack.py` for multi-agent fleets:

  1. `check-paths`: Check candidate paths (or `--paths-file` / `--diff-base`)
     against open GitHub PRs (`gh pr list` + paginated `gh api` fallback for
     PRs with >=100 files, or offline `--prs-json`). Classifies PRs into
     `active` vs `stale` / `draft` / `stale_draft` and matches directory prefixes
     on path-segment boundaries (no `lstrip("./")` dotfile bug, no sibling
     prefix false positives like `crates/sex-image-foo` vs `crates/sex-image/`).
  2. `worktrees`: Lossless `worktree-hygiene.md` GC auditor (DRY-RUN by default).
     Parses `git worktree list --porcelain` and classifies linked worktrees into
     `SAFE_TO_PRUNE` vs `KEEP` with exact reasons. With `--apply`, removes ONLY
     `SAFE_TO_PRUNE` worktrees via `git worktree remove` (NEVER `--force`)
     followed by `git worktree prune`.

Pure Python 3 stdlib (zero external dependencies).
Exit codes:
  0 = strictly disjoint (or only stale/draft warnings with `--allow-stale`), or
      worktrees audit/apply succeeded
  1 = active PR conflict (or stale/draft conflict without `--allow-stale`), or
      worktrees `--apply` encountered a removal failure
  2 = invalid input, missing repo/gh, timeout, or malformed JSON
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
import posixpath
import re
import shutil
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
DEFAULT_STALE_HOURS = 72.0
DEFAULT_MIN_AGE_MIN = 30.0
DEFAULT_TIMEOUT_S = 30.0
DEFAULT_PR_LIMIT = 1000
GH_FILES_GRAPHQL_CAP = 100
GH_REST_FILES_CAP = 3000
MAX_INPUT_BYTES = 64 * 1024 * 1024
MAX_WORKERS = 8

PROTECTED_WORKTREE_NAMES = frozenset({"perf-streamtube-4k60-zero-drop"})

_GITHUB_URL_RE = re.compile(
    r"^(?:git@github\.com:|ssh://git@github\.com/|https://github\.com/)"
    r"([^/\s]+)/([^/\s]+?)(?:\.git)?/?$"
)
_REPO_SLUG_RE = re.compile(
    r"^[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?/(?!\.{1,2}$)[A-Za-z0-9_.-]+$"
)
_HEX_OID_RE = re.compile(r"^(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})$")
_C_ESCAPE_MAP = {
    "a": "\a",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "v": "\v",
    "\\": "\\",
    '"': '"',
}


class RadarError(Exception):
    """Fail-closed operational or input error mapped to exit code 2."""


@dataclass(frozen=True)
class NormalizedPath:
    """Normalized repository-relative path with directory boundary flag."""

    raw: str
    posix: str
    segments: tuple[str, ...]
    is_dir: bool


@dataclass(frozen=True)
class PrFileRef:
    """A path touched by a pull request (including previous rename path)."""

    raw: str
    norm: NormalizedPath
    is_rename_previous: bool = False


@dataclass(frozen=True)
class PullRequestRecord:
    """Validated open pull request record."""

    number: int
    title: str
    is_draft: bool
    updated_at_raw: str | None
    updated_at: datetime | None
    head_ref: str
    files: tuple[PrFileRef, ...]
    raw_file_count: int
    files_paginated: bool


@dataclass(frozen=True)
class WorktreeRecord:
    """Parsed entry from `git worktree list --porcelain`."""

    path: str
    head: str | None
    branch: str | None
    bare: bool
    detached: bool
    locked: bool
    lock_reason: str | None
    prunable: bool
    prunable_reason: str | None
    is_main: bool


def _require_int_not_bool(value: Any, field: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RadarError(f"invalid {field}: expected integer, got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise RadarError(f"invalid {field}: {value} < {min_value}")
    return value


def _require_finite_float(
    value: Any,
    field: str,
    *,
    min_value: float = 0.0,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RadarError(f"invalid {field}: expected number, got {type(value).__name__}")
    num = float(value)
    if not math.isfinite(num):
        raise RadarError(f"invalid {field}: {value!r}")
    if num == 0.0:
        num = 0.0
    if strictly_positive:
        if num <= 0.0:
            raise RadarError(f"invalid {field}: must be > 0, got {value!r}")
    elif num < min_value:
        raise RadarError(f"invalid {field}: {value!r}")
    return num


def _reject_nan_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant not allowed: {token}")


def _parse_finite_json_float(raw: str) -> float:
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"non-finite JSON float overflow: {raw!r}")
    return val


def _json_loads_strict(text: str, source: str) -> Any:
    try:
        return json.loads(
            text,
            parse_constant=_reject_nan_constant,
            parse_float=_parse_finite_json_float,
        )
    except (json.JSONDecodeError, ValueError) as exc:
        raise RadarError(f"malformed JSON from {source}: {exc}") from exc


def _json_dumps_strict(data: Any) -> str:
    return json.dumps(data, indent=2, allow_nan=False)


def _decode_json_pages(raw_text: str, source: str) -> list[Any]:
    """Decode either one JSON array or concatenated paginated JSON arrays."""
    decoder = json.JSONDecoder(
        parse_constant=_reject_nan_constant,
        parse_float=_parse_finite_json_float,
    )
    idx = 0
    length = len(raw_text)
    items: list[Any] = []
    parsed_any = False

    while idx < length:
        while idx < length and raw_text[idx].isspace():
            idx += 1
        if idx >= length:
            break
        try:
            obj, next_idx = decoder.raw_decode(raw_text, idx)
        except (json.JSONDecodeError, ValueError) as exc:
            raise RadarError(f"malformed JSON from {source}: {exc}") from exc
        parsed_any = True
        if not isinstance(obj, list):
            raise RadarError(f"invalid JSON from {source}: expected array page, got {type(obj).__name__}")
        items.extend(obj)
        idx = next_idx

    if not parsed_any:
        raise RadarError(f"empty JSON response from {source}")
    return items


def _parse_iso_timestamp(raw: Any, field: str) -> datetime:
    if not isinstance(raw, str) or not raw.strip():
        raise RadarError(f"invalid {field}: expected non-empty ISO-8601 string")
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as exc:
        raise RadarError(f"invalid {field} timestamp {raw!r}: {exc}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _tail(text: str, limit: int = 3) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return " | ".join(lines[-limit:]) if lines else ""


def _run_proc_bytes(
    cmd: list[str],
    cwd: Path,
    timeout: float = DEFAULT_TIMEOUT_S,
    env: dict[str, str] | None = None,
) -> tuple[int, bytes, bytes]:
    """Run subprocess in a new session with shell=False and process-group timeout cleanup."""
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            shell=False,
            start_new_session=True,
        )
    except OSError as exc:
        raise RadarError(f"failed to execute {cmd[0]}: {exc}") from exc

    try:
        stdout_b, stderr_b = proc.communicate(timeout=timeout)
        return proc.returncode, stdout_b, stderr_b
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
        raise RadarError(f"command timed out after {timeout:g}s: {' '.join(cmd)}") from exc


def _run(
    cmd: list[str],
    cwd: Path,
    timeout: float = DEFAULT_TIMEOUT_S,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    """Run subprocess safely returning decoded UTF-8 strings."""
    rc, out_b, err_b = _run_proc_bytes(cmd, cwd, timeout=timeout, env=env)
    return (
        rc,
        out_b.decode("utf-8", errors="replace"),
        err_b.decode("utf-8", errors="replace"),
    )


def _run_bytes(
    cmd: list[str],
    cwd: Path,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> tuple[int, bytes, str]:
    """Run subprocess returning raw stdout bytes for NUL-delimited parsing."""
    rc, out_b, err_b = _run_proc_bytes(cmd, cwd, timeout=timeout)
    return rc, out_b, err_b.decode("utf-8", errors="replace")


def _read_regular_text_file(path: Path, label: str) -> str:
    """Safely open regular file with O_NOFOLLOW + fstat S_ISREG (rejecting symlinks/FIFOs)."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise RadarError(f"cannot access {label} {path}: {exc}") from exc

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RadarError(f"{label} is not a regular file: {path}")
        if st.st_size > MAX_INPUT_BYTES:
            raise RadarError(f"{label} exceeds max size ({st.st_size} > {MAX_INPUT_BYTES} bytes): {path}")
        with os.fdopen(fd, "rb") as fh:
            fd = -1  # owned by fh now
            raw_bytes = fh.read(MAX_INPUT_BYTES + 1)
    except OSError as exc:
        raise RadarError(f"cannot read {label} {path}: {exc}") from exc
    finally:
        if fd >= 0:
            os.close(fd)

    if len(raw_bytes) > MAX_INPUT_BYTES:
        raise RadarError(f"{label} exceeds max size ({len(raw_bytes)} > {MAX_INPUT_BYTES} bytes): {path}")
    try:
        return raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RadarError(f"cannot decode {label} {path} as UTF-8: {exc}") from exc


def _resolve_repo_root(repo_root_arg: Path | None) -> Path:
    """Resolve working root; prefer explicit --repo-root, else git toplevel of cwd, else cwd."""
    if repo_root_arg is not None:
        if not repo_root_arg.exists():
            raise RadarError(f"--repo-root does not exist: {repo_root_arg}")
        if not repo_root_arg.is_dir():
            raise RadarError(f"--repo-root is not a directory: {repo_root_arg}")
        return repo_root_arg
    cwd = Path.cwd()
    if shutil.which("git") is not None:
        try:
            rc, out, _ = _run(["git", "rev-parse", "--show-toplevel"], cwd, timeout=5.0)
            if rc == 0 and out.strip():
                return Path(out.strip())
        except RadarError:
            pass
    return cwd


def parse_github_slug(remote_url: str) -> str | None:
    """Parse `owner/repo` from a GitHub SSH or HTTPS remote URL."""
    m = _GITHUB_URL_RE.match(remote_url.strip())
    if not m:
        return None
    slug = f"{m.group(1)}/{m.group(2)}"
    return slug if _REPO_SLUG_RE.fullmatch(slug) else None


def resolve_github_repo(repo_root: Path, repo_arg: str | None, timeout: float) -> str:
    """Resolve and validate `owner/repo` from `--repo` or `git remote get-url origin`."""
    if repo_arg is not None:
        slug = repo_arg.strip()
        if not _REPO_SLUG_RE.fullmatch(slug):
            raise RadarError(f"invalid --repo slug {repo_arg!r}; expected owner/repo")
        return slug

    if shutil.which("git") is None:
        raise RadarError("git not found in PATH; pass --repo owner/repo")
    rc, out, err = _run(["git", "remote", "get-url", "origin"], repo_root, timeout=timeout)
    if rc != 0:
        raise RadarError(
            f"cannot read origin remote in {repo_root}: {_tail(err) or f'exit {rc}'}; pass --repo owner/repo"
        )
    slug = parse_github_slug(out)
    if slug is None:
        raise RadarError(f"origin remote is not a GitHub URL: {out.strip()!r}; pass --repo owner/repo")
    return slug


def _ensure_no_symlink_escape(repo_root: Path, rel_segments: tuple[str, ...]) -> None:
    """Verify existing prefixes and target under `repo_root` do not escape via symlink."""
    try:
        repo_real = repo_root.resolve()
    except (OSError, RuntimeError) as exc:
        raise RadarError(f"cannot resolve repository root {repo_root}: {exc}") from exc
    cur = repo_root
    for seg in rel_segments:
        cur = cur / seg
        try:
            st = os.lstat(cur)
        except FileNotFoundError:
            break
        except OSError as exc:
            raise RadarError(f"cannot inspect path {cur}: {exc}") from exc
        if stat.S_ISLNK(st.st_mode):
            try:
                resolved = cur.resolve()
            except (OSError, RuntimeError) as exc:
                raise RadarError(f"cannot resolve symlink {cur}: {exc}") from exc
            if not resolved.is_relative_to(repo_real):
                raise RadarError(f"symlink escapes repository root: {cur} -> {resolved}")


def normalize_repo_path(
    raw: str,
    *,
    repo_root: Path | None = None,
    check_disk: bool = False,
) -> NormalizedPath:
    """Normalize a repo-relative (or contained absolute) path safely.

    Avoids the `.lstrip('./')` dotfile bug, rejects Windows drive/UNC prefixes,
    normalizes `\\` -> `/`, detects `..` traversal escapes, checks symlinks when
    `check_disk=True`, and tracks directory boundary state.
    """
    if not isinstance(raw, str):
        raise RadarError(f"invalid path type: expected str, got {type(raw).__name__}")
    if not raw or not raw.strip():
        raise RadarError("empty path is not allowed")
    if "\x00" in raw or "\n" in raw or "\r" in raw:
        raise RadarError(f"control character in path: {raw!r}")
    if raw.startswith("\\\\"):
        raise RadarError(f"UNC network path is not allowed: {raw!r}")
    if len(raw) >= 2 and raw[0].isalpha() and raw[1] == ":":
        raise RadarError(f"Windows drive path is not allowed: {raw!r}")

    work = raw.replace("\\", "/")
    had_trailing_slash = work.endswith("/")
    raw_parts = [p for p in work.split("/") if p != ""]
    ends_with_dot_dir = bool(raw_parts and raw_parts[-1] in {".", ".."})

    if work.startswith("/"):
        if repo_root is None:
            raise RadarError(f"absolute path requires --repo-root: {raw!r}")
        try:
            repo_real = repo_root.resolve()
        except (OSError, RuntimeError) as exc:
            raise RadarError(f"cannot resolve repository root {repo_root}: {exc}") from exc
        # Collapse leading multiple slashes before posixpath.normpath (POSIX `//` quirk).
        collapsed = "/" + work.lstrip("/")
        lex_abs = posixpath.normpath(collapsed)
        cand = Path(lex_abs)
        if check_disk:
            try:
                cand_real = cand.resolve()
            except (OSError, RuntimeError) as exc:
                raise RadarError(f"cannot resolve path {raw!r}: {exc}") from exc
            if not cand_real.is_relative_to(repo_real):
                raise RadarError(f"path escapes repository root {repo_real}: {raw!r}")
            rel_posix = cand_real.relative_to(repo_real).as_posix()
        else:
            repo_lex = Path(posixpath.normpath(str(repo_root)))
            rel_posix_opt: str | None = None
            for root_cand in (repo_lex, repo_real):
                try:
                    rel_posix_opt = Path(lex_abs).relative_to(root_cand).as_posix()
                    break
                except ValueError:
                    continue
            if rel_posix_opt is None:
                raise RadarError(f"path is outside repository root {repo_real}: {raw!r}")
            rel_posix = rel_posix_opt
    else:
        while work.startswith("./"):
            work = work[2:]
        segments_out: list[str] = []
        for part in work.split("/"):
            if part == "" or part == ".":
                continue
            if part == "..":
                if not segments_out:
                    raise RadarError(f"path escapes repository root: {raw!r}")
                segments_out.pop()
            else:
                segments_out.append(part)
        rel_posix = "/".join(segments_out) if segments_out else "."

    segs = () if rel_posix == "." else tuple(rel_posix.split("/"))
    is_dir = had_trailing_slash or ends_with_dot_dir or rel_posix == "."

    if check_disk and repo_root is not None:
        _ensure_no_symlink_escape(repo_root, segs)
        if not is_dir and segs:
            disk_path = repo_root.joinpath(*segs)
            try:
                st = os.lstat(disk_path)
            except FileNotFoundError:
                st = None
            except OSError as exc:
                raise RadarError(f"cannot inspect path {disk_path}: {exc}") from exc
            if st is not None:
                if stat.S_ISLNK(st.st_mode):
                    try:
                        resolved = disk_path.resolve()
                        repo_real = repo_root.resolve()
                    except (OSError, RuntimeError) as exc:
                        raise RadarError(f"cannot resolve symlink {disk_path}: {exc}") from exc
                    if not resolved.is_relative_to(repo_real):
                        raise RadarError(f"symlink escapes repository root: {disk_path} -> {resolved}")
                elif stat.S_ISDIR(st.st_mode):
                    is_dir = True

    return NormalizedPath(raw=raw, posix=rel_posix, segments=segs, is_dir=is_dir)


def paths_overlap(query: NormalizedPath, pr_path: NormalizedPath) -> str | None:
    """Return match kind if `query` and `pr_path` overlap on segment boundaries, else None."""
    if query.segments == pr_path.segments:
        return "exact"
    q_len = len(query.segments)
    p_len = len(pr_path.segments)
    if query.is_dir and q_len < p_len and pr_path.segments[:q_len] == query.segments:
        return "query_dir_prefix"
    if pr_path.is_dir and p_len < q_len and query.segments[:p_len] == pr_path.segments:
        return "pr_dir_prefix"
    return None


def _paths_from_file(paths_file: Path, repo_root: Path) -> list[NormalizedPath]:
    if str(paths_file) == "-":
        content = sys.stdin.read()
    else:
        content = _read_regular_text_file(paths_file, "--paths-file")
    out: list[NormalizedPath] = []
    for line in content.splitlines():
        cleaned = line.rstrip("\r\n")
        if not cleaned.strip():
            continue
        out.append(normalize_repo_path(cleaned, repo_root=repo_root, check_disk=True))
    return out


def _paths_from_diff_base(repo_root: Path, diff_base: str, timeout: float) -> list[NormalizedPath]:
    if shutil.which("git") is None:
        raise RadarError("git not found in PATH for --diff-base")
    if not diff_base or not diff_base.strip() or diff_base.startswith("-"):
        raise RadarError(f"invalid --diff-base ref: {diff_base!r}")

    rc, base_out, err = _run(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{diff_base}^{{commit}}"],
        repo_root,
        timeout=timeout,
    )
    if rc != 0:
        raise RadarError(f"cannot resolve --diff-base {diff_base!r}: {_tail(err) or f'exit {rc}'}")
    base_oid = base_out.strip()

    rc, mb_out, err = _run(
        ["git", "merge-base", "--", base_oid, "HEAD"],
        repo_root,
        timeout=timeout,
    )
    if rc != 0 or not mb_out.strip():
        raise RadarError(
            f"no common ancestor between {diff_base!r} and HEAD: {_tail(err) or f'exit {rc}'}"
        )
    merge_base = mb_out.strip()

    rc, raw_bytes, err = _run_bytes(
        ["git", "-c", "core.quotepath=false", "diff", "-M", "--name-status", "-z", merge_base],
        repo_root,
        timeout=timeout,
    )
    if rc != 0:
        raise RadarError(f"git diff failed for --diff-base {diff_base!r}: {_tail(err) or f'exit {rc}'}")

    tokens = [tok.decode("utf-8", errors="surrogateescape") for tok in raw_bytes.split(b"\x00")]
    # Drop final empty sentinel after trailing NUL.
    if tokens and tokens[-1] == "":
        tokens.pop()

    out: list[NormalizedPath] = []
    i = 0
    while i < len(tokens):
        status = tokens[i]
        i += 1
        if not status:
            continue
        code = status[0]
        if code == "R":
            if i + 1 >= len(tokens):
                raise RadarError("truncated rename record from git diff --name-status -z")
            old_path, new_path = tokens[i], tokens[i + 1]
            i += 2
            out.append(normalize_repo_path(old_path, repo_root=repo_root, check_disk=False))
            out.append(normalize_repo_path(new_path, repo_root=repo_root, check_disk=True))
        elif code == "C":
            if i + 1 >= len(tokens):
                raise RadarError("truncated copy record from git diff --name-status -z")
            _old_path, new_path = tokens[i], tokens[i + 1]
            i += 2
            out.append(normalize_repo_path(new_path, repo_root=repo_root, check_disk=True))
        else:
            if i >= len(tokens):
                raise RadarError("truncated diff record from git diff --name-status -z")
            path_str = tokens[i]
            i += 1
            out.append(normalize_repo_path(path_str, repo_root=repo_root, check_disk=(code != "D")))
    return out


def _dedupe_normalized_paths(items: list[NormalizedPath]) -> list[NormalizedPath]:
    seen: dict[tuple[tuple[str, ...], bool], NormalizedPath] = {}
    for item in items:
        key = (item.segments, item.is_dir)
        if key not in seen:
            seen[key] = item
    # If the exact same segments appear as both dir and non-dir, keep dir (stricter).
    merged: dict[tuple[str, ...], NormalizedPath] = {}
    for item in seen.values():
        prev = merged.get(item.segments)
        if prev is None or (item.is_dir and not prev.is_dir):
            merged[item.segments] = item
    return list(merged.values())


def _parse_pr_files(raw_files: Any, pr_num: int) -> tuple[PrFileRef, ...]:
    if not isinstance(raw_files, list):
        raise RadarError(f"PR #{pr_num}: 'files' must be a list")
    refs: list[PrFileRef] = []
    seen: set[tuple[tuple[str, ...], bool, bool]] = set()
    for entry in raw_files:
        if isinstance(entry, str):
            norm = normalize_repo_path(entry, check_disk=False)
            key = (norm.segments, norm.is_dir, False)
            if key not in seen:
                seen.add(key)
                refs.append(PrFileRef(raw=entry, norm=norm, is_rename_previous=False))
            continue
        if not isinstance(entry, dict):
            raise RadarError(f"PR #{pr_num}: file entry must be string or object")

        raw_path = entry.get("path") if "path" in entry else entry.get("filename")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise RadarError(f"PR #{pr_num}: file entry missing non-empty path/filename")
        norm = normalize_repo_path(raw_path, check_disk=False)
        key = (norm.segments, norm.is_dir, False)
        if key not in seen:
            seen.add(key)
            refs.append(PrFileRef(raw=raw_path, norm=norm, is_rename_previous=False))

        for prev_key in ("previous_filename", "previousPath", "old_path"):
            if prev_key in entry and entry[prev_key] is not None:
                prev_raw = entry[prev_key]
                if not isinstance(prev_raw, str) or not prev_raw.strip():
                    raise RadarError(f"PR #{pr_num}: {prev_key} must be non-empty string")
                prev_norm = normalize_repo_path(prev_raw, check_disk=False)
                p_key = (prev_norm.segments, prev_norm.is_dir, True)
                if p_key not in seen:
                    seen.add(p_key)
                    refs.append(PrFileRef(raw=prev_raw, norm=prev_norm, is_rename_previous=True))

    return tuple(refs)


def parse_prs_payload(payload: Any, *, source: str) -> list[PullRequestRecord]:
    """Validate and normalize PR records from `gh pr list` or offline `--prs-json`."""
    if isinstance(payload, dict):
        if "prs" in payload:
            items = payload["prs"]
        elif "pull_requests" in payload:
            items = payload["pull_requests"]
        else:
            raise RadarError(f"invalid PR JSON object from {source}: missing 'prs' or 'pull_requests'")
    elif isinstance(payload, list):
        items = payload
    else:
        raise RadarError(f"invalid PR JSON from {source}: expected list or object")

    if not isinstance(items, list):
        raise RadarError(f"invalid PR JSON from {source}: PR list must be an array")

    records: list[PullRequestRecord] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise RadarError(f"PR entry #{idx} in {source} must be an object")
        num = _require_int_not_bool(item.get("number"), f"prs[{idx}].number", min_value=1)
        title = item.get("title")
        if not isinstance(title, str):
            raise RadarError(f"PR #{num}: title must be a string")

        raw_draft = item.get("isDraft", False)
        if not isinstance(raw_draft, bool):
            raise RadarError(f"PR #{num}: isDraft must be a boolean")

        raw_updated = item.get("updatedAt")
        if raw_updated is not None:
            updated_dt = _parse_iso_timestamp(raw_updated, f"PR #{num}.updatedAt")
            updated_str: str | None = str(raw_updated)
        else:
            updated_dt = None
            updated_str = None

        raw_head_ref = item.get("headRefName", "")
        if raw_head_ref is None:
            raw_head_ref = ""
        if not isinstance(raw_head_ref, str):
            raise RadarError(f"PR #{num}: headRefName must be a string")

        raw_files = item.get("files")
        parsed_files = _parse_pr_files(raw_files, num)

        raw_paginated = item.get("files_paginated", False)
        if not isinstance(raw_paginated, bool):
            raise RadarError(f"PR #{num}: files_paginated must be a boolean")

        records.append(
            PullRequestRecord(
                number=num,
                title=title,
                is_draft=raw_draft,
                updated_at_raw=updated_str,
                updated_at=updated_dt,
                head_ref=raw_head_ref,
                files=parsed_files,
                raw_file_count=len(raw_files),
                files_paginated=raw_paginated,
            )
        )
    return records


def _fetch_paginated_pr_files(
    repo_slug: str,
    pr_num: int,
    repo_root: Path,
    timeout: float,
) -> list[Any]:
    rc, out, err = _run(
        [
            "gh",
            "api",
            f"repos/{repo_slug}/pulls/{pr_num}/files?per_page=100",
            "--paginate",
        ],
        repo_root,
        timeout=timeout,
    )
    if rc != 0:
        raise RadarError(
            f"gh api pagination failed for PR #{pr_num}: {_tail(err) or _tail(out) or f'exit {rc}'}"
        )
    return _decode_json_pages(out, f"gh api pulls/{pr_num}/files")


def load_live_prs(
    repo_root: Path,
    repo_slug: str,
    *,
    limit: int,
    timeout: float,
) -> tuple[list[PullRequestRecord], list[str]]:
    """Fetch open PRs via `gh pr list`, paginating any PR with >=100 files via `gh api`."""
    if shutil.which("gh") is None:
        raise RadarError("gh CLI not found in PATH (use --prs-json for offline mode)")

    rc, out, err = _run(
        [
            "gh",
            "pr",
            "list",
            "-R",
            repo_slug,
            "--state",
            "open",
            "--limit",
            str(limit),
            "--json",
            "number,title,isDraft,updatedAt,headRefName,files",
        ],
        repo_root,
        timeout=timeout,
    )
    if rc != 0:
        raise RadarError(
            f"gh pr list failed for {repo_slug}: {_tail(err) or _tail(out) or f'exit {rc}'}"
        )

    payload = _json_loads_strict(out, "gh pr list")
    records = parse_prs_payload(payload, source="gh pr list")
    warnings: list[str] = []

    if len(records) >= limit:
        warnings.append(
            f"gh pr list returned {len(records)} PRs (reached --limit {limit}); "
            "additional open PRs may exist — re-run with higher --limit"
        )

    to_paginate = [r for r in records if r.raw_file_count >= GH_FILES_GRAPHQL_CAP]
    if to_paginate:
        paginated_by_pr: dict[int, tuple[tuple[PrFileRef, ...], int]] = {}
        with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(to_paginate))) as pool:
            futures = {
                pool.submit(_fetch_paginated_pr_files, repo_slug, r.number, repo_root, timeout): r.number
                for r in to_paginate
            }
            for fut, pr_num in futures.items():
                raw_rest_files = fut.result()
                parsed_rest = _parse_pr_files(raw_rest_files, pr_num)
                paginated_by_pr[pr_num] = (parsed_rest, len(raw_rest_files))

        updated_records: list[PullRequestRecord] = []
        for r in records:
            if r.number in paginated_by_pr:
                full_files, rest_count = paginated_by_pr[r.number]
                if rest_count >= GH_REST_FILES_CAP:
                    warnings.append(
                        f"PR #{r.number} has {rest_count} files (at GitHub REST {GH_REST_FILES_CAP}-file cap)"
                    )
                updated_records.append(
                    PullRequestRecord(
                        number=r.number,
                        title=r.title,
                        is_draft=r.is_draft,
                        updated_at_raw=r.updated_at_raw,
                        updated_at=r.updated_at,
                        head_ref=r.head_ref,
                        files=full_files,
                        raw_file_count=rest_count,
                        files_paginated=True,
                    )
                )
            else:
                updated_records.append(r)
        records = updated_records

    return records, warnings


def classify_pr(
    pr: PullRequestRecord,
    *,
    now: datetime,
    stale_hours: float,
) -> tuple[str, bool, float | None]:
    """Classify PR into ('active'|'draft'|'stale'|'stale_draft', is_stale, age_hours)."""
    if pr.updated_at is None:
        age_hours: float | None = None
        is_stale = False
    else:
        delta_h = (now - pr.updated_at).total_seconds() / 3600.0
        age_hours = max(0.0, round(delta_h, 2))
        is_stale = delta_h > stale_hours

    if pr.is_draft:
        classification = "stale_draft" if is_stale else "draft"
    else:
        classification = "stale" if is_stale else "active"
    return classification, is_stale, age_hours


def run_check_paths(
    *,
    repo_root: Path,
    raw_paths: list[str],
    paths_file: Path | None = None,
    diff_base: str | None = None,
    prs_json: Path | None = None,
    repo_arg: str | None = None,
    stale_hours: float = DEFAULT_STALE_HOURS,
    allow_stale: bool = False,
    exclude_prs: set[int] | None = None,
    limit: int = DEFAULT_PR_LIMIT,
    timeout: float = DEFAULT_TIMEOUT_S,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Execute `check-paths` analysis and return schema-versioned report."""
    stale_hours = _require_finite_float(
        stale_hours, "--stale-hours", strictly_positive=True
    )
    limit = _require_int_not_bool(limit, "--limit", min_value=1)
    timeout = _require_finite_float(timeout, "--timeout", min_value=0.1)
    excluded = exclude_prs or set()

    if not raw_paths and paths_file is None and diff_base is None:
        raise RadarError("check-paths requires at least one path, --paths-file, or --diff-base")

    collected: list[NormalizedPath] = [
        normalize_repo_path(p, repo_root=repo_root, check_disk=True) for p in raw_paths
    ]
    if paths_file is not None:
        collected.extend(_paths_from_file(paths_file, repo_root))
    if diff_base is not None:
        collected.extend(_paths_from_diff_base(repo_root, diff_base, timeout))

    queries = _dedupe_normalized_paths(collected)

    warnings: list[str] = []
    if not queries:
        warnings.append("no query paths resolved (0 paths checked)")
    if prs_json is not None:
        raw_text = _read_regular_text_file(prs_json, "--prs-json")
        payload = _json_loads_strict(raw_text, str(prs_json))
        prs = parse_prs_payload(payload, source=str(prs_json))
        source = "prs_json"
        repo_slug: str | None = None
        for pr in prs:
            if pr.raw_file_count >= GH_FILES_GRAPHQL_CAP and not pr.files_paginated:
                warnings.append(
                    f"PR #{pr.number} lists {pr.raw_file_count} file(s) (>={GH_FILES_GRAPHQL_CAP}) "
                    "in offline JSON without files_paginated=true; GraphQL caps files at 100"
                )
    else:
        repo_slug = resolve_github_repo(repo_root, repo_arg, timeout)
        prs, live_warnings = load_live_prs(repo_root, repo_slug, limit=limit, timeout=timeout)
        warnings.extend(live_warnings)
        source = "gh"

    checked_at = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    counts = {"active": 0, "draft": 0, "stale": 0, "stale_draft": 0}
    paginated_prs: list[int] = []
    overlaps: list[dict[str, Any]] = []

    for pr in prs:
        if pr.number in excluded:
            continue
        if pr.files_paginated:
            paginated_prs.append(pr.number)

        classification, is_stale, age_hours = classify_pr(
            pr, now=checked_at, stale_hours=stale_hours
        )
        counts[classification] += 1

        matched: list[dict[str, Any]] = []
        seen_match: set[tuple[str, str, str]] = set()
        for q in queries:
            for pf in pr.files:
                kind = paths_overlap(q, pf.norm)
                if kind is not None:
                    match_kind = "rename_previous" if (kind == "exact" and pf.is_rename_previous) else kind
                    dedupe_key = (q.posix + ("/" if q.is_dir and q.posix != "." else ""), pf.norm.posix, match_kind)
                    if dedupe_key not in seen_match:
                        seen_match.add(dedupe_key)
                        matched.append(
                            {
                                "query": dedupe_key[0],
                                "pr_path": pf.norm.posix,
                                "match_type": match_kind,
                                "rename_previous": pf.is_rename_previous,
                            }
                        )

        if matched:
            is_active = classification == "active"
            blocking = is_active or not allow_stale
            overlaps.append(
                {
                    "pr": pr.number,
                    "title": pr.title,
                    "head_ref": pr.head_ref,
                    "classification": classification,
                    "is_active": is_active,
                    "is_draft": pr.is_draft,
                    "is_stale": is_stale,
                    "updated_at": pr.updated_at_raw,
                    "age_hours": age_hours,
                    "blocking": blocking,
                    "paginated": pr.files_paginated,
                    "file_count": len(pr.files),
                    "overlapping_paths": matched,
                }
            )

    overlaps.sort(key=lambda o: (not o["blocking"], not o["is_active"], o["pr"]))
    blocking_overlaps = [o for o in overlaps if o["blocking"]]
    warning_overlaps = [o for o in overlaps if not o["blocking"]]

    for w in warning_overlaps:
        path_preview = ", ".join(m["pr_path"] for m in w["overlapping_paths"][:5])
        if len(w["overlapping_paths"]) > 5:
            path_preview += f", +{len(w['overlapping_paths']) - 5} more"
        age_txt = f"{w['age_hours']:.1f}h" if w["age_hours"] is not None else "unknown age"
        warnings.append(
            f"PR #{w['pr']} [{w['classification']}, {age_txt}]: {w['title']} ({path_preview})"
        )

    if blocking_overlaps:
        status = "CONFLICT"
        exit_code = 1
        ok = False
    elif warning_overlaps:
        status = "WARN_STALE_ONLY"
        exit_code = 0
        ok = True
    else:
        status = "DISJOINT"
        exit_code = 0
        ok = True

    return {
        "schema_version": SCHEMA_VERSION,
        "command": "check-paths",
        "ok": ok,
        "status": status,
        "exit_code": exit_code,
        "repo_root": str(repo_root.resolve()),
        "repo_slug": repo_slug,
        "source": source,
        "allow_stale": allow_stale,
        "stale_hours": stale_hours,
        "checked_at": checked_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "query_paths": [
            q.posix + ("/" if q.is_dir and q.posix != "." else "") for q in queries
        ],
        "summary": {
            "open_prs_scanned": sum(counts.values()),
            "active_prs": counts["active"],
            "draft_prs": counts["draft"],
            "stale_prs": counts["stale"],
            "stale_draft_prs": counts["stale_draft"],
            "paginated_prs": sorted(paginated_prs),
            "overlaps_total": len(overlaps),
            "overlaps_blocking": len(blocking_overlaps),
            "overlaps_active": sum(1 for o in overlaps if o["is_active"]),
            "overlaps_stale_or_draft": sum(1 for o in overlaps if not o["is_active"]),
            "blocking_prs": [o["pr"] for o in blocking_overlaps],
            "warning_prs": [o["pr"] for o in warning_overlaps],
        },
        "warnings": warnings,
        "overlaps": overlaps,
    }


def format_check_paths_human(report: dict[str, Any]) -> str:
    lines: list[str] = []
    s = report["summary"]
    lines.append(
        f"PR OVERLAP RADAR: {report['status']} "
        f"(scanned={s['open_prs_scanned']} active={s['active_prs']} "
        f"draft={s['draft_prs']} stale={s['stale_prs']} stale_draft={s['stale_draft_prs']})"
    )
    lines.append(f"Queries ({len(report['query_paths'])}): {', '.join(report['query_paths']) or '(none)'}")

    for ov in report["overlaps"]:
        tag = "BLOCK" if ov["blocking"] else "WARN "
        age_txt = f"{ov['age_hours']:.1f}h" if ov["age_hours"] is not None else "age?"
        lines.append(
            f"  {tag} PR #{ov['pr']} [{ov['classification']}, {age_txt}] {ov['title']}"
        )
        for m in ov["overlapping_paths"]:
            extra = f" <- query {m['query']}" if m["query"] != m["pr_path"] else ""
            lines.append(f"        - {m['pr_path']} ({m['match_type']}){extra}")

    for warn in report["warnings"]:
        lines.append(f"WARN: {warn}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Worktree GC Auditor (`worktrees`)
# ---------------------------------------------------------------------------


def _unquote_git_cstr(value: str) -> str:
    if not (len(value) >= 2 and value.startswith('"') and value.endswith('"')):
        return value
    inner = value[1:-1]
    out: list[str] = []
    i = 0
    n = len(inner)
    while i < n:
        ch = inner[i]
        if ch != "\\" or i + 1 >= n:
            out.append(ch)
            i += 1
            continue
        nxt = inner[i + 1]
        if nxt in _C_ESCAPE_MAP:
            out.append(_C_ESCAPE_MAP[nxt])
            i += 2
        elif nxt in "01234567":
            oct_digits = inner[i + 1 : i + 4]
            if len(oct_digits) == 3 and all(c in "01234567" for c in oct_digits):
                raw_bytes = bytearray([int(oct_digits, 8)])
                i += 4
                while (
                    i + 3 < n
                    and inner[i] == "\\"
                    and all(c in "01234567" for c in inner[i + 1 : i + 4])
                ):
                    raw_bytes.append(int(inner[i + 1 : i + 4], 8))
                    i += 4
                out.append(raw_bytes.decode("utf-8", errors="replace"))
            else:
                out.append(nxt)
                i += 2
        else:
            out.append(nxt)
            i += 2
    return "".join(out)


def parse_worktree_porcelain(stdout: str) -> list[WorktreeRecord]:
    """Parse `git worktree list --porcelain` (supports -z, spaces, locked, detached, bare, prunable)."""
    use_z = "\x00" in stdout
    if use_z:
        raw_blocks = [b for b in stdout.split("\x00\x00") if b.strip("\x00\r\n ")]
        split_lines = lambda blk: [ln for ln in blk.split("\x00") if ln != ""]
    else:
        raw_blocks = [b for b in re.split(r"\r?\n\r?\n", stdout.strip("\r\n")) if b.strip("\r\n")]
        split_lines = lambda blk: [ln for ln in blk.splitlines() if ln != ""]

    unquote = (lambda s: s) if use_z else _unquote_git_cstr

    records: list[WorktreeRecord] = []
    for idx, block in enumerate(raw_blocks):
        lines = split_lines(block)
        if not lines:
            continue
        path: str | None = None
        head: str | None = None
        branch: str | None = None
        bare = False
        detached = False
        locked = False
        lock_reason: str | None = None
        prunable = False
        prunable_reason: str | None = None

        for line in lines:
            if line.startswith("worktree "):
                raw_p = line[len("worktree ") :]
                path = unquote(raw_p)
            elif line.startswith("HEAD "):
                head = line[len("HEAD ") :].strip()
            elif line.startswith("branch "):
                branch = line[len("branch ") :].strip()
            elif line == "bare":
                bare = True
            elif line == "detached":
                detached = True
            elif line == "locked":
                locked = True
                lock_reason = None
            elif line.startswith("locked "):
                locked = True
                lock_reason = unquote(line[len("locked ") :])
            elif line == "prunable":
                prunable = True
                prunable_reason = None
            elif line.startswith("prunable "):
                prunable = True
                prunable_reason = unquote(line[len("prunable ") :])

        if path is None:
            raise RadarError(f"malformed git worktree porcelain block #{idx}: missing 'worktree ' line")

        records.append(
            WorktreeRecord(
                path=path,
                head=head,
                branch=branch,
                bare=bare,
                detached=detached,
                locked=locked,
                lock_reason=lock_reason,
                prunable=prunable,
                prunable_reason=prunable_reason,
                is_main=(idx == 0),
            )
        )
    return records


def _is_protected_worktree(
    wt_path: Path,
    wt_resolved: Path,
    extra_protected: set[str],
) -> str | None:
    for name in PROTECTED_WORKTREE_NAMES:
        if wt_path.name == name or name in wt_path.parts or name in wt_resolved.parts:
            return f"protected worktree ({name})"

    ffmpeg_env = os.environ.get("SEXOS_FFMPEG", "").strip()
    if ffmpeg_env:
        try:
            ffmpeg_real = Path(ffmpeg_env).resolve()
            if ffmpeg_real.is_relative_to(wt_resolved):
                return "protected worktree (SEXOS_FFMPEG)"
        except (OSError, RuntimeError) as exc:
            return f"protected check failed safely (SEXOS_FFMPEG): {exc}"

    for rule in extra_protected:
        if wt_path.name == rule or str(wt_path) == rule or str(wt_resolved) == rule:
            return f"protected worktree ({rule})"
        try:
            if Path(rule).resolve() == wt_resolved:
                return f"protected worktree ({rule})"
        except (OSError, RuntimeError) as exc:
            return f"protected check failed safely ({rule}): {exc}"
    return None


_GIT_IN_PROGRESS_MARKERS = (
    "BISECT_LOG",
    "MERGE_HEAD",
    "REBASE_HEAD",
    "rebase-merge",
    "rebase-apply",
    "CHERRY_PICK_HEAD",
    "REVERT_HEAD",
)


def _worktree_newest_mtime(
    wt_path: Path,
    cutoff_epoch: float | None,
) -> tuple[float, bool]:
    """Return (newest_mtime, tripped_cutoff) across worktree entries without following symlinks."""
    newest = os.lstat(wt_path).st_mtime
    if cutoff_epoch is not None and newest > cutoff_epoch:
        return newest, True

    stack = [str(wt_path)]
    while stack:
        current = stack.pop()
        with os.scandir(current) as it:
            for entry in it:
                st = entry.stat(follow_symlinks=False)
                if st.st_mtime > newest:
                    newest = st.st_mtime
                    if cutoff_epoch is not None and newest > cutoff_epoch:
                        return newest, True
                if entry.is_dir(follow_symlinks=False):
                    stack.append(entry.path)
    return newest, False


def _audit_single_worktree(
    wt: WorktreeRecord,
    *,
    repo_root_resolved: Path,
    cwd_resolved: Path | None,
    extra_protected: set[str],
    min_age_min: float,
    now_epoch: float,
    timeout: float,
) -> dict[str, Any]:
    wt_path = Path(wt.path)
    try:
        wt_lstat = os.lstat(wt_path)
    except OSError:
        wt_lstat = None

    try:
        wt_resolved = wt_path.resolve()
    except OSError:
        wt_resolved = wt_path

    def make_entry(
        status: str,
        reason: str,
        *,
        clean: bool | None = None,
        remote_refs: list[str] | None = None,
        age_minutes: float | None = None,
    ) -> dict[str, Any]:
        return {
            "path": wt.path,
            "resolved_path": str(wt_resolved),
            "branch": wt.branch,
            "head": wt.head,
            "is_main": wt.is_main,
            "bare": wt.bare,
            "detached": wt.detached,
            "locked": wt.locked,
            "lock_reason": wt.lock_reason,
            "prunable": wt.prunable,
            "prunable_reason": wt.prunable_reason,
            "clean": clean,
            "remote_refs": remote_refs if remote_refs is not None else [],
            "age_minutes": age_minutes,
            "status": status,
            "reason": reason,
        }

    if wt.bare:
        return make_entry("KEEP", "bare repository")
    if wt.is_main:
        return make_entry("KEEP", "main checkout")
    if wt_resolved == repo_root_resolved:
        return make_entry("KEEP", "current --repo-root worktree")
    if cwd_resolved is not None and cwd_resolved.is_relative_to(wt_resolved):
        return make_entry("KEEP", "active current working directory")

    protected_reason = _is_protected_worktree(wt_path, wt_resolved, extra_protected)
    if protected_reason is not None:
        return make_entry("KEEP", protected_reason)

    if wt.locked:
        reason = f"locked ({wt.lock_reason})" if wt.lock_reason else "locked"
        return make_entry("KEEP", reason)

    if wt.prunable:
        reason = f"prunable ({wt.prunable_reason})" if wt.prunable_reason else "prunable worktree"
        return make_entry("KEEP", reason)

    if wt_lstat is None:
        return make_entry("KEEP", "missing worktree directory")
    if stat.S_ISLNK(wt_lstat.st_mode):
        return make_entry("KEEP", "symlinked worktree path")
    if not stat.S_ISDIR(wt_lstat.st_mode):
        return make_entry("KEEP", "worktree path is not a directory")

    # Clean check (`git -C <wt> status --porcelain`), overriding status.showUntrackedFiles=no.
    rc, status_out, status_err = _run(
        [
            "git",
            "-c",
            "core.quotepath=false",
            "-c",
            "status.showUntrackedFiles=normal",
            "status",
            "--porcelain",
            "--untracked-files=normal",
        ],
        wt_path,
        timeout=timeout,
    )
    if rc != 0:
        return make_entry("KEEP", f"git status failed: {_tail(status_err) or f'exit {rc}'}", clean=False)
    dirty_lines = [ln for ln in status_out.splitlines() if ln]
    if dirty_lines:
        return make_entry(
            "KEEP",
            f"dirty working tree ({len(dirty_lines)} change(s))",
            clean=False,
        )

    # Check gitdir for active multi-step operations (bisect/merge/rebase/cherry-pick/revert).
    rc_gd, gd_out, gd_err = _run(["git", "rev-parse", "--git-dir"], wt_path, timeout=timeout)
    if rc_gd != 0 or not gd_out.strip():
        return make_entry(
            "KEEP",
            f"git-dir check failed: {_tail(gd_err) or f'exit {rc_gd}'}",
            clean=True,
        )
    gd_cand = Path(gd_out.strip())
    gd_path = gd_cand if gd_cand.is_absolute() else (wt_path / gd_cand)
    for marker in _GIT_IN_PROGRESS_MARKERS:
        marker_path = gd_path / marker
        try:
            os.lstat(marker_path)
            return make_entry("KEEP", f"git operation in progress ({marker})", clean=True)
        except FileNotFoundError:
            continue
        except OSError as exc:
            return make_entry("KEEP", f"git-dir marker check error ({marker}): {exc}", clean=True)

    # Verify HEAD resolves and is reachable from a real remote branch ref.
    rc, head_out, head_err = _run(
        ["git", "rev-parse", "--verify", "--end-of-options", "HEAD^{commit}"],
        wt_path,
        timeout=timeout,
    )
    if rc != 0 or not _HEX_OID_RE.fullmatch(head_out.strip()):
        return make_entry(
            "KEEP",
            f"unresolved HEAD ({_tail(head_err) or f'exit {rc}'})",
            clean=True,
        )
    head_oid = head_out.strip()

    rc, refs_out, refs_err = _run(
        [
            "git",
            "for-each-ref",
            "--format=%(refname:short)\t%(symref)",
            f"--contains={head_oid}",
            "refs/remotes",
        ],
        wt_path,
        timeout=timeout,
    )
    if rc != 0:
        return make_entry(
            "KEEP",
            f"remote reachability check failed: {_tail(refs_err) or f'exit {rc}'}",
            clean=True,
        )
    remote_refs = []
    for line in refs_out.splitlines():
        if not line.strip():
            continue
        short_ref, _, symref = line.partition("\t")
        if not symref.strip() and short_ref.strip():
            remote_refs.append(short_ref.strip())
    if not remote_refs:
        return make_entry(
            "KEEP",
            "unpushed HEAD (not reachable from any remote ref)",
            clean=True,
            remote_refs=[],
        )

    cutoff_epoch = now_epoch - (min_age_min * 60.0) if min_age_min > 0 else None
    try:
        newest_mtime, tripped = _worktree_newest_mtime(wt_path, cutoff_epoch)
    except OSError as exc:
        return make_entry(
            "KEEP",
            f"mtime inspection error: {exc}",
            clean=True,
            remote_refs=remote_refs,
        )

    age_min = max(0.0, round((now_epoch - newest_mtime) / 60.0, 2))
    if tripped or age_min < min_age_min:
        return make_entry(
            "KEEP",
            f"active recently ({age_min:.1f}m ago < {min_age_min:g}m)",
            clean=True,
            remote_refs=remote_refs,
            age_minutes=age_min,
        )

    return make_entry(
        "SAFE_TO_PRUNE",
        f"clean, pushed ({remote_refs[0]}), idle {age_min:.1f}m >= {min_age_min:g}m",
        clean=True,
        remote_refs=remote_refs,
        age_minutes=age_min,
    )


def run_worktrees(
    *,
    repo_root: Path,
    min_age_min: float = DEFAULT_MIN_AGE_MIN,
    apply: bool = False,
    protect: list[str] | None = None,
    timeout: float = DEFAULT_TIMEOUT_S,
    now_epoch: float | None = None,
) -> dict[str, Any]:
    """Audit (and optionally remove via `--apply`) lossless GC-eligible linked worktrees."""
    min_age_min = _require_finite_float(min_age_min, "--min-age-min", min_value=0.0)
    timeout = _require_finite_float(timeout, "--timeout", min_value=0.1)

    if shutil.which("git") is None:
        raise RadarError("git not found in PATH")

    rc, top_out, top_err = _run(["git", "rev-parse", "--show-toplevel"], repo_root, timeout=timeout)
    if rc == 0 and top_out.strip():
        repo_top_resolved = Path(top_out.strip()).resolve()
    else:
        rc_bare, bare_out, bare_err = _run(
            ["git", "rev-parse", "--is-bare-repository"], repo_root, timeout=timeout
        )
        if rc_bare == 0 and bare_out.strip() == "true":
            repo_top_resolved = repo_root.resolve()
        else:
            raise RadarError(
                f"not inside a git repository: {repo_root} ({_tail(top_err) or _tail(bare_err) or f'exit {rc}'})"
            )

    try:
        cwd_resolved: Path | None = Path.cwd().resolve()
    except OSError:
        cwd_resolved = None

    rc, wt_raw, wt_err = _run_bytes(
        ["git", "-c", "core.quotepath=false", "worktree", "list", "--porcelain", "-z"],
        repo_top_resolved,
        timeout=timeout,
    )
    if rc != 0:
        raise RadarError(f"git worktree list failed: {_tail(wt_err) or f'exit {rc}'}")
    wt_out = wt_raw.decode("utf-8", errors="surrogateescape")

    records = parse_worktree_porcelain(wt_out)
    extra_protected = {p for p in (protect or []) if p.strip()}
    effective_now = now_epoch if now_epoch is not None else time.time()

    with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, max(1, len(records)))) as pool:
        results = list(
            pool.map(
                lambda wt: _audit_single_worktree(
                    wt,
                    repo_root_resolved=repo_top_resolved,
                    cwd_resolved=cwd_resolved,
                    extra_protected=extra_protected,
                    min_age_min=min_age_min,
                    now_epoch=effective_now,
                    timeout=timeout,
                ),
                records,
            )
        )

    safe_entries = [r for r in results if r["status"] == "SAFE_TO_PRUNE"]
    removed: list[dict[str, Any]] = []
    removal_failures: list[dict[str, Any]] = []
    pruned_metadata = False
    prune_error: str | None = None

    if apply:
        for entry in safe_entries:
            # Re-verify invariants before calling `git worktree remove` (never --force).
            if entry["is_main"] or entry["bare"] or entry["locked"] or entry["prunable"]:
                removal_failures.append({"path": entry["path"], "error": "refused invariant guard"})
                continue
            rc, rm_out, rm_err = _run(
                [
                    "git",
                    "-c",
                    "status.showUntrackedFiles=normal",
                    "worktree",
                    "remove",
                    "--",
                    entry["path"],
                ],
                repo_top_resolved,
                timeout=timeout,
            )
            if rc == 0:
                removed.append({"path": entry["path"], "resolved_path": entry["resolved_path"]})
            else:
                removal_failures.append(
                    {
                        "path": entry["path"],
                        "error": _tail(rm_err) or _tail(rm_out) or f"exit {rc}",
                    }
                )

        rc, pr_out, pr_err = _run(["git", "worktree", "prune"], repo_top_resolved, timeout=timeout)
        if rc == 0:
            pruned_metadata = True
        else:
            prune_error = _tail(pr_err) or _tail(pr_out) or f"exit {rc}"

    exit_code = 1 if (removal_failures or prune_error is not None) else 0
    ok = exit_code == 0

    return {
        "schema_version": SCHEMA_VERSION,
        "command": "worktrees",
        "ok": ok,
        "mode": "apply" if apply else "dry-run",
        "exit_code": exit_code,
        "repo_root": str(repo_top_resolved),
        "min_age_min": min_age_min,
        "summary": {
            "total": len(results),
            "safe_to_prune": len(safe_entries),
            "keep": len(results) - len(safe_entries),
            "removed": len(removed),
            "removal_failures": len(removal_failures),
            "pruned_metadata": pruned_metadata,
        },
        "worktrees": results,
        "removed": removed,
        "removal_failures": removal_failures,
        "prune_error": prune_error,
    }


def format_worktrees_human(report: dict[str, Any]) -> str:
    s = report["summary"]
    lines = [
        f"WORKTREE HYGIENE AUDIT ({report['mode']}): "
        f"total={s['total']} safe_to_prune={s['safe_to_prune']} keep={s['keep']} "
        f"min_age={report['min_age_min']:g}m"
    ]
    for wt in report["worktrees"]:
        age_str = f"{wt['age_minutes']:.1f}m" if wt["age_minutes"] is not None else "-"
        branch_str = wt["branch"] or ("detached" if wt["detached"] else ("bare" if wt["bare"] else "-"))
        lines.append(
            f"  {wt['status']:<13}  {age_str:>7}  {wt['path']}  ({branch_str})  -> {wt['reason']}"
        )
    if report["mode"] == "apply":
        lines.append(
            f"APPLIED: removed={s['removed']} failures={s['removal_failures']} "
            f"git_worktree_prune={'ok' if s['pruned_metadata'] else 'FAILED'}"
        )
        for fail in report["removal_failures"]:
            lines.append(f"  REMOVE FAIL: {fail['path']}: {fail['error']}")
        if report["prune_error"]:
            lines.append(f"  PRUNE FAIL: {report['prune_error']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _positive_int(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected positive integer, got {raw!r}") from exc
    if val <= 0:
        raise argparse.ArgumentTypeError(f"expected positive integer, got {raw!r}")
    return val


def _non_negative_float(raw: str) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected number, got {raw!r}") from exc
    if not math.isfinite(val) or val < 0.0:
        raise argparse.ArgumentTypeError(f"expected finite non-negative number, got {raw!r}")
    return 0.0 if val == 0.0 else val


def _positive_float(raw: str) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected positive number, got {raw!r}") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise argparse.ArgumentTypeError(f"expected finite positive number, got {raw!r}")
    return val


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pr_overlap_radar.py",
        description=(
            "Fast, fail-closed PR overlap radar and lossless worktree GC auditor "
            "for multi-agent fleets."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser(
        "check-paths",
        help="Check candidate paths against open GitHub PRs or offline --prs-json.",
    )
    p_check.add_argument(
        "paths",
        nargs="*",
        help="Candidate file or directory paths (trailing '/' denotes directory prefix).",
    )
    p_check.add_argument(
        "--paths-file",
        type=Path,
        default=None,
        help="File containing candidate paths (one per line; '-' for stdin).",
    )
    p_check.add_argument(
        "--diff-base",
        default=None,
        help="Derive candidate paths from `git diff -M --name-status` against merge-base with <ref>.",
    )
    p_check.add_argument(
        "--prs-json",
        type=Path,
        default=None,
        help="Load open PRs from an offline JSON file instead of invoking `gh`.",
    )
    p_check.add_argument(
        "--repo",
        default=None,
        help="GitHub owner/repo slug (default: inferred from `origin` remote).",
    )
    p_check.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Repository root directory (default: git top-level of cwd, or cwd).",
    )
    p_check.add_argument(
        "--stale-hours",
        type=_positive_float,
        default=DEFAULT_STALE_HOURS,
        help=f"Hours since updatedAt before a PR is marked stale (> 0; default: {DEFAULT_STALE_HOURS:g}).",
    )
    p_check.add_argument(
        "--allow-stale",
        action="store_true",
        help="Exit 0 when overlaps are only with stale or draft PRs (still warns).",
    )
    p_check.add_argument(
        "--exclude-pr",
        type=_positive_int,
        action="append",
        default=[],
        help="PR number to exclude from overlap checks (repeatable).",
    )
    p_check.add_argument(
        "--limit",
        type=_positive_int,
        default=DEFAULT_PR_LIMIT,
        help=f"Maximum open PRs to fetch from `gh pr list` (default: {DEFAULT_PR_LIMIT}).",
    )
    p_check.add_argument(
        "--timeout",
        type=_positive_float,
        default=DEFAULT_TIMEOUT_S,
        help=f"Subprocess timeout in seconds (default: {DEFAULT_TIMEOUT_S:g}).",
    )
    p_check.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit strict schema-versioned JSON output.",
    )

    p_wt = sub.add_parser(
        "worktrees",
        help="Lossless worktree-hygiene.md GC auditor (DRY-RUN by default).",
    )
    p_wt.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Repository root directory (default: git top-level of cwd, or cwd).",
    )
    p_wt.add_argument(
        "--min-age-min",
        type=_non_negative_float,
        default=DEFAULT_MIN_AGE_MIN,
        help=f"Minimum mtime idle age in minutes before pruning (default: {DEFAULT_MIN_AGE_MIN:g}).",
    )
    p_wt.add_argument(
        "--apply",
        action="store_true",
        help="Remove SAFE_TO_PRUNE worktrees via `git worktree remove` (no --force) and prune.",
    )
    p_wt.add_argument(
        "--protect",
        action="append",
        default=[],
        help="Additional worktree name or path to always keep (repeatable).",
    )
    p_wt.add_argument(
        "--timeout",
        type=_positive_float,
        default=DEFAULT_TIMEOUT_S,
        help=f"Subprocess timeout in seconds (default: {DEFAULT_TIMEOUT_S:g}).",
    )
    p_wt.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit strict schema-versioned JSON output.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        repo_root = _resolve_repo_root(args.repo_root)
        if args.command == "check-paths":
            report = run_check_paths(
                repo_root=repo_root,
                raw_paths=args.paths,
                paths_file=args.paths_file,
                diff_base=args.diff_base,
                prs_json=args.prs_json,
                repo_arg=args.repo,
                stale_hours=args.stale_hours,
                allow_stale=args.allow_stale,
                exclude_prs=set(args.exclude_pr),
                limit=args.limit,
                timeout=args.timeout,
            )
            if args.json_output:
                print(_json_dumps_strict(report))
            else:
                print(format_check_paths_human(report))
            return int(report["exit_code"])

        if args.command == "worktrees":
            report = run_worktrees(
                repo_root=repo_root,
                min_age_min=args.min_age_min,
                apply=args.apply,
                protect=args.protect,
                timeout=args.timeout,
            )
            if args.json_output:
                print(_json_dumps_strict(report))
            else:
                print(format_worktrees_human(report))
            return int(report["exit_code"])

        raise RadarError(f"unknown command: {args.command}")
    except RadarError as exc:
        if getattr(args, "json_output", False):
            err_payload = {
                "schema_version": SCHEMA_VERSION,
                "command": getattr(args, "command", None),
                "ok": False,
                "status": "ERROR",
                "exit_code": 2,
                "error": str(exc),
            }
            print(_json_dumps_strict(err_payload))
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
