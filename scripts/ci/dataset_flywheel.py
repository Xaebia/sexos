#!/usr/bin/env python3
"""dataset_flywheel.py — CoT-Proxy & Vericoding Dataset Flywheel CLI.

Zero-dependency Python 3 stdlib pipeline that:
1. Ingests one or more JSONL trajectory/proof-pair files.
2. Validates schema (with opt-in structural adaptation for
   `soma.frontier_trajectory/0.1` records), filters by license allowlist,
   and rejects unverified records by default (`--include-failed` for DPO).
3. Scrubs PII & secrets BEFORE computing canonical SHA-256 content hashes
   for exact deduplication (so secrets never leak into hashes or outputs).
4. Scores record quality deterministically in `[0.0, 1.0]`.
5. Performs deterministic, hash-based stratified `train`/`val`/`test`
   splitting by `domain` and writes `train.jsonl`, `val.jsonl`,
   `test.jsonl`, and `manifest.json`.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

MANIFEST_SCHEMA = "sexos.dataset_flywheel.manifest/1"
SOMA_SCHEMA = "soma.frontier_trajectory/0.1"

DEFAULT_ALLOWED_LICENSES = (
    "0BSD",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "CC-BY-4.0",
    "CC0-1.0",
    "ISC",
    "MIT",
    "MIT-0",
    "MPL-2.0",
    "Unlicense",
    "Zlib",
)

REJECTION_KEYS = (
    "invalid_utf8",
    "malformed_json",
    "schema_invalid",
    "disallowed_license",
    "verifier_failed",
    "below_min_quality",
    "duplicate",
)

SCRUB_KEYS = (
    "private_key",
    "api_token",
    "email",
    "home_path",
    "ipv4",
)

TRIVIAL_OBSERVATIONS = frozenset(
    {"", "ok", "done", "pass", "passed", "none", "n/a", "na", "null", "true", "false"}
)

SPLIT_NAMES = ("train", "val", "test")

# Ordered from highest specificity / multi-line blocks to narrower scalar tokens.
_PRIVATE_KEY_CLOSED_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----.*?"
    r"-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----",
    re.DOTALL,
)
_PRIVATE_KEY_OPEN_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----.*",
    re.DOTALL,
)

_API_TOKEN_PATTERNS = (
    re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{12,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{16,}\b"),
    re.compile(r"\b(?:AKIA|ASIA|AROA|AIDA)[0-9A-Z]{16}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"),
    re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"),
    re.compile(r"\bglpat-[0-9A-Za-z_-]{16,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"),
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_HOME_PATH_RE = re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+")
_IPV4_RE = re.compile(
    r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
    r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?![\d.])"
)


def scrub_text(text: str, counts: collections.Counter[str] | None = None) -> str:
    """Scrub PII and secrets from text; optionally increment per-category counts."""
    if not text:
        return text

    def _apply(pattern: re.Pattern[str], repl: str, category: str, value: str) -> str:
        new_value, n = pattern.subn(repl, value)
        if n and counts is not None:
            counts[category] += n
        return new_value

    out = text
    out = _apply(_PRIVATE_KEY_CLOSED_RE, "[REDACTED_PRIVATE_KEY]", "private_key", out)
    out = _apply(_PRIVATE_KEY_OPEN_RE, "[REDACTED_PRIVATE_KEY]", "private_key", out)
    for pat in _API_TOKEN_PATTERNS:
        out = _apply(pat, "[REDACTED_TOKEN]", "api_token", out)
    out = _apply(_EMAIL_RE, "[REDACTED_EMAIL]", "email", out)
    out = _apply(_HOME_PATH_RE, "[REDACTED_HOME]", "home_path", out)
    out = _apply(_IPV4_RE, "[REDACTED_IP]", "ipv4", out)
    return out


def scrub_value(value: Any, counts: collections.Counter[str] | None = None) -> Any:
    """Recursively scrub all strings and dictionary keys inside a JSON value."""
    if isinstance(value, str):
        return scrub_text(value, counts)
    if isinstance(value, list):
        return [scrub_value(item, counts) for item in value]
    if isinstance(value, dict):
        return {
            (scrub_text(k, counts) if isinstance(k, str) else k): scrub_value(v, counts)
            for k, v in value.items()
        }
    return value


def _is_nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def adapt_soma_record(record: dict[str, Any]) -> dict[str, Any]:
    """Adapt `soma.frontier_trajectory/0.1` records to canonical flywheel shape."""
    if record.get("schema") != SOMA_SCHEMA:
        return record

    adapted = dict(record)
    if "episode_id" not in adapted and _is_nonempty_str(adapted.get("id")):
        adapted["episode_id"] = adapted["id"]

    turns = adapted.get("turns")
    if isinstance(turns, list):
        if "actions" not in adapted:
            adapted["actions"] = turns
        if "reasoning_summary" not in adapted:
            summaries = [
                t["reasoning_summary"].strip()
                for t in turns
                if isinstance(t, dict) and _is_nonempty_str(t.get("reasoning_summary"))
            ]
            if summaries:
                adapted["reasoning_summary"] = " ".join(summaries)

    verifier = adapted.get("verifier")
    if isinstance(verifier, dict) and "command" not in verifier and _is_nonempty_str(verifier.get("gate")):
        new_verifier = dict(verifier)
        new_verifier["command"] = verifier["gate"]
        adapted["verifier"] = new_verifier

    return adapted


def validate_record(record: dict[str, Any]) -> str | None:
    """Return None if valid, otherwise a short error description."""
    if not _is_nonempty_str(record.get("episode_id")):
        return "missing or empty episode_id"
    if not _is_nonempty_str(record.get("task")):
        return "missing or empty task"
    if not _is_nonempty_str(record.get("reasoning_summary")):
        return "missing or empty reasoning_summary"
    actions = record.get("actions")
    if not isinstance(actions, list) or len(actions) == 0:
        return "missing or empty actions list"
    verifier = record.get("verifier")
    if not isinstance(verifier, dict):
        return "missing or non-object verifier"
    if not _is_nonempty_str(verifier.get("command")):
        return "missing or empty verifier.command"
    if not isinstance(verifier.get("passed"), bool):
        return "verifier.passed must be a boolean"
    if "domain" in record and record["domain"] is not None and not isinstance(record["domain"], str):
        return "domain must be a string"
    return None


def license_allowed(record: dict[str, Any], allowed_lower: frozenset[str]) -> bool:
    """Optional license field: omitted/None is allowed; explicit values must match allowlist."""
    if "license" not in record or record["license"] is None:
        return True
    lic = record["license"]
    if not isinstance(lic, str):
        return False
    norm = lic.strip().lower()
    if not norm:
        return False
    return norm in allowed_lower


def compute_content_hash(scrubbed_record: dict[str, Any]) -> str:
    """Compute canonical SHA-256 content hash over scrubbed record content."""
    payload = {
        "domain": scrubbed_record["domain"],
        "task": scrubbed_record["task"],
        "reasoning_summary": scrubbed_record["reasoning_summary"],
        "actions": scrubbed_record["actions"],
        "verifier": scrubbed_record["verifier"],
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _has_repaired(record: dict[str, Any]) -> bool:
    if record.get("repaired") is True:
        return True
    verifier = record.get("verifier")
    if isinstance(verifier, dict) and verifier.get("repaired") is True:
        return True
    for action in record.get("actions", ()):
        if isinstance(action, dict) and action.get("repaired") is True:
            return True
    return False


def compute_quality_score(record: dict[str, Any]) -> float:
    """Deterministic quality score in [0.0, 1.0].

    Weights:
    - verifier pass:            0.35
    - repaired error/test:      0.25
    - concise reasoning:        0.20
    - real tool observations:   0.20
    """
    score = 0.0

    # 1. Verifier pass (0.35)
    if record["verifier"]["passed"] is True:
        score += 0.35

    # 2. Repaired compiler/test error (0.25)
    if _has_repaired(record):
        score += 0.25

    # 3. Concise reasoning (0.20)
    words = len(record["reasoning_summary"].strip().split())
    if 12 <= words <= 180:
        score += 0.20
    elif 180 < words <= 320:
        score += 0.12
    elif 5 <= words < 12:
        score += 0.10
    elif 320 < words <= 600:
        score += 0.06
    else:
        score += 0.02

    # 4. Real tool observations (0.20)
    real_obs = 0
    non_trivial_str_actions = 0
    for action in record["actions"]:
        if isinstance(action, dict):
            obs = action.get("observation")
            if isinstance(obs, str):
                obs_clean = obs.strip()
                if len(obs_clean) >= 10 and obs_clean.lower() not in TRIVIAL_OBSERVATIONS:
                    real_obs += 1
        elif isinstance(action, str) and len(action.strip()) >= 10:
            non_trivial_str_actions += 1

    if real_obs >= 2:
        score += 0.20
    elif real_obs == 1:
        score += 0.14
    elif non_trivial_str_actions > 0:
        score += 0.06

    return round(max(0.0, min(1.0, score)), 4)


def parse_ratios(raw: str) -> tuple[float, float, float]:
    """Parse ratios such as '80/10/10', '0.8,0.1,0.1', or '80,10,10' into normalized floats."""
    parts = [p.strip() for p in re.split(r"[/,]", raw.strip()) if p.strip()]
    if len(parts) != 3:
        raise ValueError(f"ratios must have exactly 3 values (train/val/test), got {raw!r}")
    vals = []
    for part in parts:
        v = float(part)
        if not math.isfinite(v) or v < 0.0:
            raise ValueError(f"ratio values must be finite and non-negative, got {part!r}")
        vals.append(v)
    total = sum(vals)
    if total <= 0.0:
        raise ValueError("ratios must sum to a positive value")
    return (vals[0] / total, vals[1] / total, vals[2] / total)


def _allocate_quotas(count: int, ratios: tuple[float, float, float]) -> dict[str, int]:
    """Largest-remainder quota allocation honoring zero ratios strictly."""
    raw = [count * r for r in ratios]
    floors = [int(math.floor(x)) for x in raw]
    remainder = count - sum(floors)
    order = sorted(
        range(len(SPLIT_NAMES)),
        key=lambda i: (-(raw[i] - floors[i]), -ratios[i], i),
    )
    for i in order:
        if remainder == 0:
            break
        if ratios[i] <= 0.0:
            continue
        floors[i] += 1
        remainder -= 1
    return {SPLIT_NAMES[i]: floors[i] for i in range(len(SPLIT_NAMES))}


def stratified_split(
    records: list[dict[str, Any]],
    ratios: tuple[float, float, float],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, int]]]:
    """Deterministic hash-based stratified split grouped by `domain`."""
    by_domain: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for rec in records:
        by_domain[rec["domain"]].append(rec)

    splits: dict[str, list[dict[str, Any]]] = {name: [] for name in SPLIT_NAMES}
    domain_stats: dict[str, dict[str, int]] = {}

    for domain in sorted(by_domain):
        ranked = sorted(
            by_domain[domain],
            key=lambda r: (
                hashlib.sha256(f"split:{domain}:{r['content_hash']}".encode("utf-8")).hexdigest(),
                r["content_hash"],
            ),
        )
        quotas = _allocate_quotas(len(ranked), ratios)
        domain_stats[domain] = {"total": len(ranked), **quotas}

        idx = 0
        for name in SPLIT_NAMES:
            take = quotas[name]
            for rec in ranked[idx : idx + take]:
                out_rec = dict(rec)
                out_rec["split"] = name
                splits[name].append(out_rec)
            idx += take

    # Sort each split by content_hash for byte-for-byte reproducibility regardless of input order.
    for name in SPLIT_NAMES:
        splits[name].sort(key=lambda r: r["content_hash"])

    return splits, domain_stats


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run_flywheel(
    input_paths: list[Path],
    output_dir: Path,
    *,
    include_failed: bool = False,
    allowed_licenses: tuple[str, ...] = DEFAULT_ALLOWED_LICENSES,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    min_quality: float = 0.0,
) -> dict[str, Any]:
    """Execute the full Dataset Flywheel pipeline and return the manifest dict."""
    allowed_lower = frozenset(lic.strip().lower() for lic in allowed_licenses if lic.strip())
    rejection_counts: dict[str, int] = {k: 0 for k in REJECTION_KEYS}
    scrub_counts: collections.Counter[str] = collections.Counter()

    input_meta: list[dict[str, Any]] = []
    seen_hashes: dict[str, dict[str, Any]] = {}
    total_lines_read = 0

    for path in input_paths:
        raw_bytes = path.read_bytes()
        input_meta.append(
            {
                "path": scrub_text(str(path)),
                "sha256": _sha256_bytes(raw_bytes),
                "bytes": len(raw_bytes),
            }
        )

        for raw_line in raw_bytes.splitlines():
            if not raw_line.strip():
                continue
            total_lines_read += 1

            try:
                line = raw_line.decode("utf-8")
            except UnicodeDecodeError:
                rejection_counts["invalid_utf8"] += 1
                continue

            try:
                obj = json.loads(line)
            except (json.JSONDecodeError, ValueError):
                rejection_counts["malformed_json"] += 1
                continue

            if not isinstance(obj, dict):
                rejection_counts["malformed_json"] += 1
                continue

            normalized = adapt_soma_record(obj)
            err = validate_record(normalized)
            if err is not None:
                rejection_counts["schema_invalid"] += 1
                continue

            if not license_allowed(normalized, allowed_lower):
                rejection_counts["disallowed_license"] += 1
                continue

            if not include_failed and normalized["verifier"]["passed"] is not True:
                rejection_counts["verifier_failed"] += 1
                continue

            # Pre-hash PII & secret scrubbing across every key and value.
            scrubbed = scrub_value(normalized, scrub_counts)
            domain_raw = scrubbed.get("domain")
            scrubbed["domain"] = domain_raw.strip() if isinstance(domain_raw, str) and domain_raw.strip() else "general"

            content_hash = compute_content_hash(scrubbed)
            if content_hash in seen_hashes:
                rejection_counts["duplicate"] += 1
                continue

            quality_score = compute_quality_score(scrubbed)
            if quality_score < min_quality:
                rejection_counts["below_min_quality"] += 1
                continue

            scrubbed["content_hash"] = content_hash
            scrubbed["quality_score"] = quality_score
            seen_hashes[content_hash] = scrubbed

    accepted_records = list(seen_hashes.values())
    splits, domain_stats = stratified_split(accepted_records, ratios)

    output_dir.mkdir(parents=True, exist_ok=True)
    files_meta: dict[str, dict[str, Any]] = {}
    for name in SPLIT_NAMES:
        filename = f"{name}.jsonl"
        lines = [
            json.dumps(rec, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            for rec in splits[name]
        ]
        payload = ("\n".join(lines) + "\n").encode("utf-8") if lines else b""
        (output_dir / filename).write_bytes(payload)
        files_meta[filename] = {
            "sha256": _sha256_bytes(payload),
            "bytes": len(payload),
            "records": len(splits[name]),
        }

    scores = [rec["quality_score"] for rec in accepted_records]
    quality_summary = {
        "min": round(min(scores), 4) if scores else 0.0,
        "max": round(max(scores), 4) if scores else 0.0,
        "mean": round(sum(scores) / len(scores), 4) if scores else 0.0,
    }

    pii_summary = {k: int(scrub_counts.get(k, 0)) for k in SCRUB_KEYS}
    pii_summary["total"] = sum(pii_summary.values())

    input_meta.sort(key=lambda item: (item["sha256"], item["path"]))

    manifest: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "inputs": input_meta,
        "options": {
            "include_failed": bool(include_failed),
            "ratios": {
                "train": round(ratios[0], 6),
                "val": round(ratios[1], 6),
                "test": round(ratios[2], 6),
            },
            "allowed_licenses": sorted(allowed_licenses),
            "min_quality": round(float(min_quality), 4),
        },
        "counts": {
            "total_lines_read": total_lines_read,
            "accepted": len(accepted_records),
            "rejected": sum(rejection_counts.values()),
            "duplicates_removed": rejection_counts["duplicate"],
            "splits": {name: len(splits[name]) for name in SPLIT_NAMES},
        },
        "domains": domain_stats,
        "quality": quality_summary,
        "rejection_reasons": rejection_counts,
        "pii_scrub_counts": pii_summary,
        "files": files_meta,
    }

    manifest_bytes = (json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    (output_dir / "manifest.json").write_bytes(manifest_bytes)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dataset_flywheel.py",
        description="CoT-Proxy & Vericoding Dataset Flywheel (stdlib-only).",
    )
    parser.add_argument(
        "--input",
        dest="inputs",
        nargs="+",
        required=True,
        help="One or more input JSONL trajectory/proof-pair files.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to write train.jsonl, val.jsonl, test.jsonl, and manifest.json.",
    )
    parser.add_argument(
        "--include-failed",
        action="store_true",
        help="Include verifier.passed=false records (e.g. for DPO/negative-pair mining).",
    )
    parser.add_argument(
        "--allowed-licenses",
        nargs="+",
        default=list(DEFAULT_ALLOWED_LICENSES),
        help="Allowed license identifiers (case-insensitive).",
    )
    parser.add_argument(
        "--ratios",
        default="80/10/10",
        help="Stratified train/val/test ratios (e.g. '80/10/10' or '0.8,0.1,0.1').",
    )
    parser.add_argument(
        "--min-quality",
        type=float,
        default=0.0,
        help="Minimum quality score in [0.0, 1.0] to accept a record.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the manifest JSON to stdout.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        ratios = parse_ratios(args.ratios)
    except ValueError as exc:
        parser.error(str(exc))

    if not math.isfinite(args.min_quality) or not (0.0 <= args.min_quality <= 1.0):
        parser.error("--min-quality must be between 0.0 and 1.0")

    input_paths = [Path(p) for p in args.inputs]
    for path in input_paths:
        if not path.is_file():
            print(f"error: input file not found: {path}", file=sys.stderr)
            return 2

    manifest = run_flywheel(
        input_paths=input_paths,
        output_dir=Path(args.output_dir),
        include_failed=args.include_failed,
        allowed_licenses=tuple(args.allowed_licenses),
        ratios=ratios,
        min_quality=args.min_quality,
    )

    if args.json:
        print(json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=False))
    else:
        c = manifest["counts"]
        s = c["splits"]
        print(
            f"dataset_flywheel: read={c['total_lines_read']} accepted={c['accepted']} "
            f"rejected={c['rejected']} dedup={c['duplicates_removed']} "
            f"splits={s['train']}/{s['val']}/{s['test']} "
            f"scrubbed={manifest['pii_scrub_counts']['total']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
