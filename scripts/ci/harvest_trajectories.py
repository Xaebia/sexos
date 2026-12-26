#!/usr/bin/env python3
"""harvest_trajectories.py — Vericoding & CoT-Proxy trajectory dataset harvester.

Turns verified git commits, JSON/JSONL offline fixtures, and structured markdown
notes (`KINTSUGI_RECEIPT`, `GAP_LEDGER`, trajectory notes) into clean, scrubbed,
deterministic, deduplicated JSONL episodes grounded in CoT-Proxy
(arXiv:2611.33148) and Vericoding (2025-2026).

Zero external dependencies (Python 3 stdlib only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "soma.cot_proxy_harvest/1.0"
DEFAULT_MAX_COMMITS = 100
HARD_MAX_COMMITS = 500
DEFAULT_GIT_TIMEOUT_S = 30

KINTSUGI_KEYS = (
    "CRACK",
    "INVARIANT",
    "PUTTY_REJECTED",
    "GOLD_SEAM",
    "TWINS_CHECKED",
    "VERIFIER",
    "CLASS_PREVENTED",
)

# Order matters: full private-key blocks are redacted before standalone headers.
_SCRUB_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
    (
        re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
        "[REDACTED_PRIVATE_KEY]",
    ),
    (
        re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{10,}\b"),
        "[REDACTED_GH_TOKEN]",
    ),
    (
        re.compile(r"\bgithub_pat_[A-Za-z0-9_]{10,}\b"),
        "[REDACTED_GH_TOKEN]",
    ),
    (
        re.compile(r"\bAIza[0-9A-Za-z\-_]{10,}\b"),
        "[REDACTED_API_KEY]",
    ),
    (
        re.compile(r"\bAKIA[0-9A-Z]{12,}\b"),
        "[REDACTED_AWS_KEY]",
    ),
    (
        re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}\b"),
        "[REDACTED_API_KEY]",
    ),
    (
        re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    (
        re.compile(r"/Users/(?!<user>(?:/|$|[\s\"'`,;:)\]]))[^/\s\"'`,;:)\]]+/"),
        "/Users/<user>/",
    ),
    (
        re.compile(r"/home/(?!<user>(?:/|$|[\s\"'`,;:)\]]))[^/\s\"'`,;:)\]]+/"),
        "/home/<user>/",
    ),
    (
        re.compile(r"/Users/(?!<user>(?:/|$|[\s\"'`,;:)\]]))[^/\s\"'`,;:)\]]+(?=$|[\s\"'`,;:)\]])"),
        "/Users/<user>",
    ),
    (
        re.compile(r"/home/(?!<user>(?:/|$|[\s\"'`,;:)\]]))[^/\s\"'`,;:)\]]+(?=$|[\s\"'`,;:)\]])"),
        "/home/<user>",
    ),
)

_KINTSUGI_LINE_RE = re.compile(
    r"^\s*(?:[-*]\s+)?(?:\*\*)?(" + "|".join(KINTSUGI_KEYS) + r")(?:\*\*)?\s*:\s*(.+?)\s*$"
)
_EXPLICIT_FAIL_RE = re.compile(
    r"(?i)(?:verifier_passed\s*[:=]\s*false|\"passed\"\s*:\s*false|\bpassed\s*[:=]\s*false\b"
    r"|\bunverified\b|\buntested\b|\[skip[- ]ci\]|\[wip\]|\bwip\s*:)"
)
_POSITIVE_VERIFIER_LINE_RE = re.compile(
    r"(?i)^\s*(?:[-*]\s+)?(?:\*\*)?(?:verified|verifier|verification|gate|tests?)(?:\*\*)?\s*:\s*(.+)$"
)
_PASS_TOKEN_RE = re.compile(r"(?i)\b(?:pass|passed|passing|ok|green|true|verified)\b")
_FAIL_TOKEN_RE = re.compile(r"(?i)\b(?:fail|failed|failing|error|false)\b")
_TEST_COUNT_PASS_RE = re.compile(
    r"(?i)\b(?:\d+\s+passed|\d+/\d+\s+(?:pass|passed|ok)|all\s+tests?\s+pass(?:ed|ing)?)\b"
)
_TEST_COUNT_NONZERO_FAIL_RE = re.compile(r"(?i)\b[1-9]\d*\s+failed\b")
_REPAIRED_RE = re.compile(
    r"(?i)\b(?:fix|fixed|fixes|bugfix|hotfix|repair|repaired|kintsugi|regression)\b"
    r"|repaired\s*[:=]\s*true"
)
_GAP_LEDGER_COUNTS_RE = re.compile(
    r"(?i)\bP0\s*=\s*(\d+)\b.*\bP1\s*=\s*(\d+)\b.*\bP2\s*=\s*(\d+)\b"
)


class HarvestError(RuntimeError):
    """Domain error raised on invalid input, malformed schema, or subprocess failure."""


class _ArgumentParser(argparse.ArgumentParser):
    """ArgumentParser matching repo CI convention: exit 1 on CLI usage errors."""

    def error(self, message: str) -> None:  # type: ignore[override]
        sys.stderr.write(f"error: {message}\n")
        raise SystemExit(1)


def _require_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise HarvestError(f"field '{name}' must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise HarvestError(f"field '{name}' must be >= {minimum}, got {value}")
    return value


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise HarvestError(f"field '{name}' must be a boolean, got {type(value).__name__}")
    return value


def _require_str(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise HarvestError(f"field '{name}' must be a string, got {type(value).__name__}")
    return value


def _require_str_list(value: Any, name: str) -> list[str]:
    if not isinstance(value, list):
        raise HarvestError(f"field '{name}' must be a list of strings, got {type(value).__name__}")
    out: list[str] = []
    for i, item in enumerate(value):
        if not isinstance(item, str):
            raise HarvestError(
                f"field '{name}[{i}]' must be a string, got {type(item).__name__}"
            )
        out.append(item)
    return out


def scrub_text(text: str) -> tuple[str, int]:
    """Redact private keys, tokens, API keys, emails, and local home paths."""
    redactions = 0
    cleaned = text
    for pattern, replacement in _SCRUB_RULES:
        cleaned, count = pattern.subn(replacement, cleaned)
        redactions += count
    return cleaned, redactions


def scrub_value(value: Any) -> tuple[Any, int]:
    """Recursively scrub all strings inside JSON-like structures."""
    if isinstance(value, str):
        return scrub_text(value)
    if isinstance(value, list):
        total = 0
        out = []
        for item in value:
            cleaned, count = scrub_value(item)
            out.append(cleaned)
            total += count
        return out, total
    if isinstance(value, dict):
        total = 0
        out_dict = {}
        for k, v in value.items():
            ck, kc = scrub_text(k) if isinstance(k, str) else (k, 0)
            cv, vc = scrub_value(v)
            out_dict[ck] = cv
            total += kc + vc
        return out_dict, total
    return value, 0


def parse_kintsugi_receipt(text: str) -> dict[str, str]:
    """Extract structured KINTSUGI_RECEIPT key/value fields from freeform text."""
    fields: dict[str, str] = {}
    for line in text.splitlines():
        match = _KINTSUGI_LINE_RE.match(line)
        if match:
            fields[match.group(1)] = match.group(2).strip()
    return fields


def detect_verifier_passed(text: str, kintsugi: dict[str, str]) -> bool:
    """Apply strict Vericoding verification detection."""
    if _EXPLICIT_FAIL_RE.search(text):
        return False

    verifier_line = kintsugi.get("VERIFIER")
    if verifier_line:
        after_match = re.search(r"(?i)\bAFTER\s*:\s*([^|]+)", verifier_line)
        target = after_match.group(1) if after_match else verifier_line
        if _FAIL_TOKEN_RE.search(target) and not _PASS_TOKEN_RE.search(target):
            return False
        if _PASS_TOKEN_RE.search(target):
            return True

    for line in text.splitlines():
        match = _POSITIVE_VERIFIER_LINE_RE.match(line)
        if not match:
            continue
        rhs = match.group(1)
        if _TEST_COUNT_NONZERO_FAIL_RE.search(rhs):
            return False
        if _PASS_TOKEN_RE.search(rhs) and not (
            _FAIL_TOKEN_RE.search(rhs) and "0 fail" not in rhs.lower()
        ):
            return True

    if _TEST_COUNT_NONZERO_FAIL_RE.search(text):
        return False
    if _TEST_COUNT_PASS_RE.search(text):
        return True

    return False


def detect_repaired(subject: str, body: str, kintsugi: dict[str, str]) -> bool:
    if kintsugi:
        return True
    combined = f"{subject}\n{body}"
    return bool(_REPAIRED_RE.search(combined))


def compute_episode_id(body: dict[str, Any]) -> str:
    """Compute deterministic SHA-256 over canonical JSON of scrubbed episode content."""
    canonical_payload = {
        "source": body["source"],
        "task_summary": body["task_summary"],
        "reasoning_summary": body["reasoning_summary"],
        "files_touched": body["files_touched"],
        "diff_stats": body["diff_stats"],
        "verifier_passed": body["verifier_passed"],
        "repaired": body["repaired"],
        "kintsugi_fields": body["kintsugi_fields"],
    }
    encoded = json.dumps(
        canonical_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def normalize_and_scrub_episode(raw: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Validate, scrub PII/secrets, normalize, and hash a single raw episode dict."""
    if not isinstance(raw, dict):
        raise HarvestError(f"episode must be a JSON object, got {type(raw).__name__}")

    # Support existing soma.frontier_trajectory/0.1 records cleanly.
    if raw.get("schema") == "soma.frontier_trajectory/0.1":
        verifier_obj = raw.get("verifier")
        if not isinstance(verifier_obj, dict):
            raise HarvestError("frontier trajectory 'verifier' must be an object")
        turns = raw.get("turns", [])
        if not isinstance(turns, list):
            raise HarvestError("frontier trajectory 'turns' must be a list")
        reasoning_parts = [
            t.get("reasoning_summary", "").strip()
            for t in turns
            if isinstance(t, dict) and isinstance(t.get("reasoning_summary"), str)
        ]
        raw = {
            "source": f"frontier:{raw.get('id', 'unknown')}",
            "task_summary": raw.get("task", ""),
            "reasoning_summary": "\n".join(p for p in reasoning_parts if p),
            "files_touched": raw.get("files_touched", []),
            "diff_stats": raw.get(
                "diff_stats", {"files_changed": 0, "insertions": 0, "deletions": 0}
            ),
            "verifier_passed": verifier_obj.get("passed", False),
            "repaired": verifier_obj.get("repaired", False),
            "kintsugi_fields": raw.get("kintsugi_fields", {}),
        }

    source = _require_str(raw.get("source", ""), "source")
    task_summary = _require_str(raw.get("task_summary", ""), "task_summary")
    reasoning_summary = _require_str(raw.get("reasoning_summary", ""), "reasoning_summary")
    files_touched = _require_str_list(raw.get("files_touched", []), "files_touched")

    diff_stats_raw = raw.get("diff_stats", {})
    if not isinstance(diff_stats_raw, dict):
        raise HarvestError(
            f"field 'diff_stats' must be an object, got {type(diff_stats_raw).__name__}"
        )
    files_changed = _require_int(
        diff_stats_raw.get("files_changed", len(set(files_touched))),
        "diff_stats.files_changed",
    )
    insertions = _require_int(diff_stats_raw.get("insertions", 0), "diff_stats.insertions")
    deletions = _require_int(diff_stats_raw.get("deletions", 0), "diff_stats.deletions")

    verifier_passed = _require_bool(raw.get("verifier_passed", False), "verifier_passed")
    repaired = _require_bool(raw.get("repaired", False), "repaired")

    kintsugi_raw = raw.get("kintsugi_fields", {})
    if not isinstance(kintsugi_raw, dict):
        raise HarvestError(
            f"field 'kintsugi_fields' must be an object, got {type(kintsugi_raw).__name__}"
        )
    kintsugi_fields: dict[str, str] = {}
    for k, v in kintsugi_raw.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise HarvestError("field 'kintsugi_fields' must map strings to strings")
        kintsugi_fields[k] = v

    # Scrub BEFORE hashing or emitting so secrets never leak into IDs or JSONL.
    redactions = 0
    source, c = scrub_text(source)
    redactions += c
    task_summary, c = scrub_text(task_summary)
    redactions += c
    reasoning_summary, c = scrub_text(reasoning_summary)
    redactions += c
    scrubbed_files: list[str] = []
    for path in files_touched:
        cp, c = scrub_text(path)
        scrubbed_files.append(cp)
        redactions += c
    scrubbed_files = sorted(set(scrubbed_files))
    kintsugi_scrubbed, c = scrub_value(kintsugi_fields)
    redactions += c

    body: dict[str, Any] = {
        "source": source,
        "task_summary": task_summary.strip(),
        "reasoning_summary": reasoning_summary.strip(),
        "files_touched": scrubbed_files,
        "diff_stats": {
            "files_changed": files_changed,
            "insertions": insertions,
            "deletions": deletions,
        },
        "verifier_passed": verifier_passed,
        "repaired": repaired,
        "kintsugi_fields": kintsugi_scrubbed,
    }
    episode = {"episode_id": compute_episode_id(body), **body}
    return episode, redactions


def validate_max_commits(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise HarvestError("--max-commits must be an integer")
    if value < 1 or value > HARD_MAX_COMMITS:
        raise HarvestError(f"--max-commits must be between 1 and {HARD_MAX_COMMITS}, got {value}")
    return value


def harvest_git_range(
    git_range: str,
    *,
    repo: Path,
    max_commits: int = DEFAULT_MAX_COMMITS,
    timeout_s: int = DEFAULT_GIT_TIMEOUT_S,
) -> list[dict[str, Any]]:
    """Harvest commit trajectories from a git range with strict DoS and timeout caps."""
    if not git_range or git_range.startswith("-"):
        raise HarvestError(f"invalid --git-range value: {git_range!r}")
    max_commits = validate_max_commits(max_commits)
    timeout_s = _require_int(timeout_s, "timeout_s", minimum=1)

    cmd = [
        "git",
        "-C",
        str(repo),
        "log",
        f"-n{max_commits}",
        "--no-merges",
        "--numstat",
        "--format=%x1e%H%x1f%s%x1f%b%x1d",
        git_range,
    ]
    try:
        proc = subprocess.run(
            cmd,
            shell=False,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise HarvestError(f"git log timed out after {timeout_s}s") from exc
    except OSError as exc:
        raise HarvestError(f"failed to execute git: {exc}") from exc

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise HarvestError(f"git log failed (exit {proc.returncode}): {detail}")

    episodes: list[dict[str, Any]] = []
    for record in proc.stdout.split("\x1e"):
        if not record.strip():
            continue
        header, _, numstat_block = record.partition("\x1d")
        parts = header.split("\x1f", 2)
        if len(parts) < 3:
            continue
        commit_sha, subject, body = parts[0].strip(), parts[1].strip(), parts[2].strip()
        if not commit_sha:
            continue

        files_touched: list[str] = []
        insertions = 0
        deletions = 0
        for line in numstat_block.splitlines():
            line = line.strip()
            if not line:
                continue
            cols = line.split("\t", 2)
            if len(cols) != 3:
                continue
            ins_s, del_s, rel_path = cols
            if ins_s.isdigit():
                insertions += int(ins_s)
            if del_s.isdigit():
                deletions += int(del_s)
            files_touched.append(rel_path)

        kintsugi = parse_kintsugi_receipt(body)
        full_text = f"{subject}\n{body}"
        verifier_passed = detect_verifier_passed(full_text, kintsugi)
        repaired = detect_repaired(subject, body, kintsugi)

        episodes.append(
            {
                "source": f"git:{commit_sha[:12]}",
                "task_summary": subject,
                "reasoning_summary": body or subject,
                "files_touched": sorted(set(files_touched)),
                "diff_stats": {
                    "files_changed": len(set(files_touched)),
                    "insertions": insertions,
                    "deletions": deletions,
                },
                "verifier_passed": verifier_passed,
                "repaired": repaired,
                "kintsugi_fields": kintsugi,
            }
        )
    return episodes


def harvest_json_file(path: Path) -> list[dict[str, Any]]:
    """Load offline fixture records from a JSON array, JSON object, or JSONL file."""
    if not path.is_file():
        raise HarvestError(f"JSON input file not found: {path}")
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        return []

    records: list[Any]
    if path.suffix.lower() == ".jsonl":
        records = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise HarvestError(f"malformed JSONL at {path}:{lineno}: {exc}") from exc
    else:
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise HarvestError(f"malformed JSON in {path}: {exc}") from exc
        if isinstance(parsed, list):
            records = parsed
        elif isinstance(parsed, dict):
            records = [parsed]
        else:
            raise HarvestError(
                f"JSON input must be an object or array, got {type(parsed).__name__}"
            )

    out: list[dict[str, Any]] = []
    for idx, item in enumerate(records):
        if not isinstance(item, dict):
            raise HarvestError(
                f"JSON entry [{idx}] in {path} must be an object, got {type(item).__name__}"
            )
        out.append(item)
    return out


def _extract_markdown_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            title = stripped.lstrip("#").strip()
            if title:
                return title
    return fallback


def _extract_gap_ledger_fields(text: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    counts_match = _GAP_LEDGER_COUNTS_RE.search(text)
    if counts_match:
        fields["GAP_P0"] = counts_match.group(1)
        fields["GAP_P1"] = counts_match.group(2)
        fields["GAP_P2"] = counts_match.group(3)
    return fields


def harvest_markdown_dir(directory: Path) -> list[dict[str, Any]]:
    """Parse structured KINTSUGI_RECEIPT, GAP_LEDGER, and trajectory markdown notes."""
    if not directory.is_dir():
        raise HarvestError(f"markdown directory not found: {directory}")

    episodes: list[dict[str, Any]] = []
    for md_path in sorted(directory.rglob("*.md")):
        if not md_path.is_file():
            continue
        text = md_path.read_text(encoding="utf-8", errors="replace")
        if not text.strip():
            continue
        rel = md_path.relative_to(directory).as_posix()
        title = _extract_markdown_title(text, md_path.stem)
        kintsugi = parse_kintsugi_receipt(text)

        is_gap_ledger = "GAP_LEDGER" in md_path.name.upper() or "GAP_LEDGER" in title.upper()
        if is_gap_ledger:
            gap_fields = _extract_gap_ledger_fields(text)
            kintsugi = {**gap_fields, **kintsugi}
            p0 = gap_fields.get("GAP_P0")
            verifier_passed = (p0 == "0") if p0 is not None else detect_verifier_passed(text, kintsugi)
        else:
            verifier_passed = detect_verifier_passed(text, kintsugi)

        repaired = detect_repaired(title, text, kintsugi)
        episodes.append(
            {
                "source": f"markdown:{rel}",
                "task_summary": title,
                "reasoning_summary": text.strip()[:4000],
                "files_touched": [rel],
                "diff_stats": {"files_changed": 1, "insertions": 0, "deletions": 0},
                "verifier_passed": verifier_passed,
                "repaired": repaired,
                "kintsugi_fields": kintsugi,
            }
        )
    return episodes


def _load_existing_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise HarvestError(f"corrupt JSONL in existing output {path}:{lineno}: {exc}") from exc
            if isinstance(obj, dict) and isinstance(obj.get("episode_id"), str):
                ids.add(obj["episode_id"])
    return ids


def _write_jsonl(path: Path, episodes: list[dict[str, Any]], *, append: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with path.open(mode, encoding="utf-8") as fh:
        for ep in episodes:
            fh.write(json.dumps(ep, sort_keys=True, ensure_ascii=True) + "\n")


def run_harvest(
    raw_episodes: list[dict[str, Any]],
    *,
    out_path: Path | None = None,
    quarantine_path: Path | None = None,
    append: bool = False,
    require_verified: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    seen_ids: set[str] = _load_existing_ids(out_path) if (append and out_path is not None) else set()
    emitted: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    skipped_unverified = 0
    skipped_duplicates = 0
    total_redactions = 0

    for raw in raw_episodes:
        episode, redactions = normalize_and_scrub_episode(raw)
        total_redactions += redactions
        if require_verified and not episode["verifier_passed"]:
            skipped_unverified += 1
            quarantined.append(episode)
            continue
        eid = episode["episode_id"]
        if eid in seen_ids:
            skipped_duplicates += 1
            continue
        seen_ids.add(eid)
        emitted.append(episode)

    if out_path is not None:
        _write_jsonl(out_path, emitted, append=append)
    if quarantine_path is not None and quarantined:
        _write_jsonl(quarantine_path, quarantined, append=append)

    stats: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "total_seen": len(raw_episodes),
        "emitted": len(emitted),
        "skipped_unverified": skipped_unverified,
        "skipped_duplicates": skipped_duplicates,
        "redactions_applied": total_redactions,
        "repaired_count": sum(1 for ep in emitted if ep["repaired"]),
        "kintsugi_count": sum(1 for ep in emitted if ep["kintsugi_fields"]),
        "require_verified": require_verified,
        "append": append,
        "out": str(out_path) if out_path is not None else None,
    }
    return emitted, stats


def build_parser() -> _ArgumentParser:
    parser = _ArgumentParser(
        prog="harvest_trajectories.py",
        description="Harvest verified, PII-scrubbed CoT-Proxy trajectory episodes into JSONL.",
    )
    parser.add_argument("--git-range", help="Git commit range to harvest (e.g. HEAD~10..HEAD).")
    parser.add_argument("--repo", default=".", help="Git repository root for --git-range (default: .).")
    parser.add_argument(
        "--max-commits",
        type=int,
        default=DEFAULT_MAX_COMMITS,
        help=f"Maximum commits to inspect (1..{HARD_MAX_COMMITS}, default: {DEFAULT_MAX_COMMITS}).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_GIT_TIMEOUT_S,
        help=f"Subprocess timeout in seconds for git log (default: {DEFAULT_GIT_TIMEOUT_S}).",
    )
    parser.add_argument("--from-json", help="Offline JSON or JSONL fixture file path.")
    parser.add_argument(
        "--markdown-dir",
        help="Directory of markdown notes (KINTSUGI_RECEIPT / GAP_LEDGER / trajectory notes).",
    )
    parser.add_argument("--out", help="Output JSONL path for accepted episodes.")
    parser.add_argument("--quarantine", help="Optional JSONL path for skipped unverified episodes.")
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to --out while deduplicating against existing episode_id entries.",
    )
    verifier_group = parser.add_mutually_exclusive_group()
    verifier_group.add_argument(
        "--require-verified",
        dest="require_verified",
        action="store_true",
        default=True,
        help="Emit only verified episodes (default: enabled).",
    )
    verifier_group.add_argument(
        "--no-require-verified",
        dest="require_verified",
        action="store_false",
        help="Allow unverified episodes into output.",
    )
    parser.add_argument("--stats", action="store_true", help="Print human-readable summary stats.")
    parser.add_argument("--json", action="store_true", help="Print summary stats as JSON.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not (args.git_range or args.from_json or args.markdown_dir):
        parser.error("at least one of --git-range, --from-json, or --markdown-dir is required")

    try:
        raw_episodes: list[dict[str, Any]] = []
        if args.git_range:
            raw_episodes.extend(
                harvest_git_range(
                    args.git_range,
                    repo=Path(args.repo),
                    max_commits=args.max_commits,
                    timeout_s=args.timeout,
                )
            )
        if args.from_json:
            raw_episodes.extend(harvest_json_file(Path(args.from_json)))
        if args.markdown_dir:
            raw_episodes.extend(harvest_markdown_dir(Path(args.markdown_dir)))

        out_path = Path(args.out) if args.out else None
        quarantine_path = Path(args.quarantine) if args.quarantine else None
        _, stats = run_harvest(
            raw_episodes,
            out_path=out_path,
            quarantine_path=quarantine_path,
            append=args.append,
            require_verified=args.require_verified,
        )
    except HarvestError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1

    if args.json:
        print(json.dumps(stats, sort_keys=True))
    elif args.stats or out_path is None:
        print(
            f"harvest_trajectories: seen={stats['total_seen']} emitted={stats['emitted']} "
            f"skipped_unverified={stats['skipped_unverified']} "
            f"skipped_duplicates={stats['skipped_duplicates']} "
            f"redactions={stats['redactions_applied']} "
            f"repaired={stats['repaired_count']} kintsugi={stats['kintsugi_count']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
