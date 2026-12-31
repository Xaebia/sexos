#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fail-closed numeric performance regression gate for Alienware x17 R1 baselines.

Replaces permissive regex matching (e.g. `\\d+` in mw5-n14-speed-race.toml) with
strict numeric ceilings/floors anchored to docs/perf/x17/baseline_budgets.json.

Modes:
  --history PATH            Validate the latest entry in an x17 history.jsonl file.
  --serial-log PATH         Parse and validate a live mw5-n14-speed-race serial log.
  --compare-baseline PATH   Optional JSONL/JSON baseline file for side-by-side deltas.
  --budgets PATH            Budget specification JSON (default: docs/perf/x17/baseline_budgets.json).
  --json                    Emit machine-readable JSON summary on stdout.

Exit codes:
  0  All required metrics present, zero forbid hits, all observed metrics within budget.
  1  One or more budget violations, missing required metrics, or forbid hits.
  2  Input file, JSON/JSONL syntax, or budget schema error.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUDGETS = REPO_ROOT / "docs" / "perf" / "x17" / "baseline_budgets.json"

_SWEEP_LINE_PREFIX = r"^\s*(?:\[spindle\.sweep\.line\]\s*)?"

PERF_BOOT_OUTPUT_RE = re.compile(
    r"(?:(?:^|\s)kernel_to_desktop_ms=\d+|\bscore boot\b[^\n]*?\b(?:firmware_ms|kernel_to_desktop_ms)=\d+)"
)
PERF_SWEEP_OUTPUT_RE = re.compile(
    r"(?:\b(?:null_sys|pdx102)\s+p50=\s*\d+|\[spindle\.sweep\.(?:sched|ipc)\])"
)

FORBID_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("score boot unknown", re.compile(r"score boot unknown\b")),
    ("score idle unknown", re.compile(r"score idle unknown\b")),
    ("kernel page fault", re.compile(r"KERNEL PAGE FAULT")),
    ("panic", re.compile(r"(?i)panic")),
    ("pdx102 timeout/refused", re.compile(r"pdx102\s+Files PING timed out or refused")),
    ("pdx102 skipped", re.compile(r"pdx102\s+skipped\b")),
)

SCORE_BOOT_RE = re.compile(
    r"score boot\b[^\n]*?\bkernel_to_desktop_ms=(?P<kernel_to_desktop_ms>\d+)"
    r"(?:[^\n]*?\btsc_mhz=(?P<tsc_mhz>\d+))?"
)
SCORE_MEM_RE = re.compile(r"score mem\b[^\n]*?\bfree_mib=(?P<free_mib>\d+(?:\.\d+)?)")
SCORE_IDLE_RE = re.compile(r"score idle\b[^\n]*?\bpct_x10=(?P<pct_x10>\d+)")
SCORE_LAUNCH_JOT_RE = re.compile(r"score launch\s+name=jot\s+us=(?P<us>\d+)")
SWEEP_DISK_RE = re.compile(
    rf"{_SWEEP_LINE_PREFIX}whole\s+\d+\s+KiB\s+in\s+\d+ms\s*->\s*(?P<kib_s>\d+)\s+KiB/s",
    re.M,
)
ZEBRA_READ_RE = re.compile(r"\[zebra\]\s+read\s+\S+:\s+(?P<mib>\d+)\s+MiB\s+in\s+(?P<sec>[\d.]+)\s+s")
SWEEP_SAVE_RE = re.compile(rf"{_SWEEP_LINE_PREFIX}save\s+(?P<us>\d+)\s*/\s*\d+", re.M)

SWEEP_P50_LABELS: tuple[tuple[str, str], ...] = (
    ("null_syscall_ns", "null_sys"),
    ("yield_ns", "sys_yield"),
    ("ipc_roundtrip_ns", "pdx102"),
)


class GateInputError(ValueError):
    """Raised when input files or budget definitions are unreadable or malformed."""


def has_perf_markers(text: str) -> bool:
    """Return True only when text contains both boot score output and sweep benchmark output."""
    return (
        PERF_BOOT_OUTPUT_RE.search(text) is not None
        and PERF_SWEEP_OUTPUT_RE.search(text) is not None
    )


def _is_valid_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _require_non_negative_float(value: Any, *, field: str) -> float:
    if not _is_valid_number(value):
        raise GateInputError(f"Expected finite number for {field}, got {value!r}")
    num = float(value)
    if num < 0.0:
        raise GateInputError(f"Expected non-negative number for {field}, got {num}")
    return num


def load_budgets(path: Path) -> dict[str, Any]:
    """Load and strictly validate baseline_budgets.json."""
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise GateInputError(f"Cannot read budgets file {path}: {exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise GateInputError(f"Invalid JSON in budgets file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise GateInputError(f"Budgets root must be a JSON object: {path}")
    metrics = data.get("metrics")
    if not isinstance(metrics, dict) or not metrics:
        raise GateInputError(f"Budgets file {path} must contain a non-empty 'metrics' object")

    validated: dict[str, dict[str, Any]] = {}
    for key, spec in metrics.items():
        if not isinstance(key, str) or not key.strip():
            raise GateInputError(f"Invalid metric key in budgets file: {key!r}")
        if not isinstance(spec, dict):
            raise GateInputError(f"Budget spec for {key} must be an object")
        direction = spec.get("direction")
        if direction not in ("lower_is_better", "higher_is_better"):
            raise GateInputError(
                f"Metric {key} has invalid direction {direction!r} "
                f"(expected 'lower_is_better' or 'higher_is_better')"
            )
        baseline = _require_non_negative_float(spec.get("baseline"), field=f"{key}.baseline")
        if direction == "lower_is_better":
            if "max" not in spec:
                raise GateInputError(f"Metric {key} (lower_is_better) requires 'max'")
            limit = _require_non_negative_float(spec.get("max"), field=f"{key}.max")
            op = "<="
        else:
            if "min" not in spec:
                raise GateInputError(f"Metric {key} (higher_is_better) requires 'min'")
            limit = _require_non_negative_float(spec.get("min"), field=f"{key}.min")
            op = ">="
        unit = spec.get("unit")
        if not isinstance(unit, str) or not unit:
            raise GateInputError(f"Metric {key} requires non-empty string 'unit'")
        validated[key] = {
            "unit": unit,
            "direction": direction,
            "baseline": baseline,
            "limit": limit,
            "op": op,
            "source": spec.get("source", "metrics"),
            "required_in_history": bool(spec.get("required_in_history", False)),
            "required_in_serial": bool(spec.get("required_in_serial", False)),
            "description": str(spec.get("description", "")),
        }

    return {
        "schema_version": data.get("schema_version", 1),
        "baseline_image": str(data.get("baseline_image", "unknown")),
        "baseline_when": str(data.get("baseline_when", "")),
        "metrics": validated,
    }


def _extract_entry_metrics(entry: dict[str, Any], *, origin: str) -> tuple[dict[str, float], list[str]]:
    """Extract numeric metrics from a history.jsonl entry's `metrics` and `extra` maps."""
    if not isinstance(entry, dict):
        raise GateInputError(f"History entry in {origin} must be a JSON object")
    values: dict[str, float] = {}
    invalid_fields: list[str] = []

    for section_name in ("metrics", "extra"):
        section = entry.get(section_name)
        if section is None:
            continue
        if not isinstance(section, dict):
            raise GateInputError(f"History entry '{section_name}' in {origin} must be a JSON object")
        for key, raw_val in section.items():
            if section_name == "extra" and key in values:
                continue
            if isinstance(raw_val, str) and section_name == "extra":
                # Non-numeric metadata such as bobbinsuite_passed="53/53" is allowed in extra.
                continue
            if _is_valid_number(raw_val) and float(raw_val) >= 0.0:
                values[key] = float(raw_val)
            else:
                invalid_fields.append(f"{section_name}.{key}={raw_val!r}")
    return values, invalid_fields


def load_latest_jsonl_entry(path: Path) -> dict[str, Any]:
    """Read the last non-empty JSON object from a JSONL (or single-object JSON) file."""
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise GateInputError(f"Cannot read file {path}: {exc}") from exc
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if not lines:
        raise GateInputError(f"File {path} is empty")

    # Support either JSONL (one JSON object per line) or pretty-printed single JSON object.
    try:
        parsed = json.loads(lines[-1])
    except json.JSONDecodeError:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise GateInputError(f"Invalid JSON/JSONL in {path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise GateInputError(f"Expected JSON object in {path}, got {type(parsed).__name__}")
    return parsed


def _parse_sweep_p50_ns(text: str, label: str, tsc_mhz: int | None) -> tuple[float | None, str | None]:
    """Parse a sweep sched/ipc p50 line into nanoseconds.

    Supports:
      1. Live Spindle output: `null_sys   p50=   175 (   76ns) ...` -> 76.0 ns
         (if `(0ns)` appears with non-zero cycles, falls back to cycles/tsc_mhz or fails closed)
      2. Explicit ns format:  `pdx102 p50=2075ns` -> 2075.0 ns
      3. Compact format:      `pdx102 p50=2075` (matches mw5-n14-speed-race.toml) -> 2075.0 ns
    """
    pattern = re.compile(
        rf"{_SWEEP_LINE_PREFIX}{re.escape(label)}\s+p50=\s*(?P<p50>\d+(?:\.\d+)?)"
        rf"(?:\s*(?P<unit>ns)|\s*\(\s*(?P<paren_ns>\d+(?:\.\d+)?)\s*ns\s*\))?",
        re.M,
    )
    matches = list(pattern.finditer(text))
    if not matches:
        return None, None
    m = matches[-1]
    p50_val = float(m.group("p50"))
    paren_ns = m.group("paren_ns")
    if paren_ns is not None:
        ns_val = float(paren_ns)
        if p50_val <= 0.0 and ns_val <= 0.0:
            return None, f"{label} reported dead zero counter p50={p50_val:g} ({ns_val:g}ns)"
        if ns_val == 0.0 and p50_val > 0.0:
            if tsc_mhz and tsc_mhz > 0:
                return round((p50_val * 1000.0) / float(tsc_mhz), 2), None
            return None, f"{label} reported uncalibrated 0ns with p50={p50_val:g} cycles and no tsc_mhz"
        return ns_val, None
    if p50_val <= 0.0:
        return None, f"{label} reported dead zero counter p50={p50_val:g}"
    return p50_val, None


def parse_serial_log(path: Path) -> tuple[dict[str, float], list[str], dict[str, Any]]:
    """Parse an x17 mw5-n14-speed-race serial log into observed metrics and forbid hits."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise GateInputError(f"Cannot read serial log {path}: {exc}") from exc

    observed: dict[str, float] = {}
    forbid_hits: list[str] = []
    meta: dict[str, Any] = {"path": str(path)}

    for label, rx in FORBID_PATTERNS:
        m = rx.search(text)
        if m:
            forbid_hits.append(f"forbidden pattern matched ({label}): {m.group(0)!r}")

    tsc_mhz: int | None = None
    boot_matches = list(SCORE_BOOT_RE.finditer(text))
    if boot_matches:
        bm = boot_matches[-1]
        observed["boot_os_ms"] = float(int(bm.group("kernel_to_desktop_ms")))
        if bm.group("tsc_mhz") is not None:
            tsc_mhz = int(bm.group("tsc_mhz"))
            meta["tsc_mhz"] = tsc_mhz

    for metric_key, label in SWEEP_P50_LABELS:
        val, err = _parse_sweep_p50_ns(text, label, tsc_mhz)
        if err:
            forbid_hits.append(err)
        elif val is not None:
            observed[metric_key] = val

    mem_matches = list(SCORE_MEM_RE.finditer(text))
    if mem_matches:
        observed["free_mib"] = float(mem_matches[-1].group("free_mib"))

    idle_matches = list(SCORE_IDLE_RE.finditer(text))
    if idle_matches:
        observed["idle_pct"] = round(int(idle_matches[-1].group("pct_x10")) / 10.0, 2)

    # Optional bonus metrics if present in an extended serial capture:
    launches = [int(m.group("us")) / 1000.0 for m in SCORE_LAUNCH_JOT_RE.finditer(text)]
    if launches:
        observed["launch_editor_ms"] = round(statistics.median(launches), 2)

    disk_matches = list(SWEEP_DISK_RE.finditer(text))
    if disk_matches:
        observed["disk_read_shared_mib_s"] = round(int(disk_matches[-1].group("kib_s")) / 1024.0, 2)

    zebra_matches = list(ZEBRA_READ_RE.finditer(text))
    if zebra_matches:
        zm = zebra_matches[-1]
        sec = float(zm.group("sec"))
        if sec > 0.0:
            observed["disk_read_mib_s"] = round(int(zm.group("mib")) / sec, 2)

    save_matches = list(SWEEP_SAVE_RE.finditer(text))
    if save_matches:
        observed["small_save_us"] = float(int(save_matches[-1].group("us")))

    return observed, forbid_hits, meta


def _pct_delta(value: float, reference: float) -> float | None:
    if reference == 0.0:
        return None
    return round(((value - reference) / reference) * 100.0, 2)


def evaluate(
    budgets: dict[str, Any],
    observed: dict[str, float],
    *,
    mode: str,
    source: str,
    subject: dict[str, Any] | None = None,
    forbid_hits: list[str] | None = None,
    invalid_fields: list[str] | None = None,
    compare_values: dict[str, float] | None = None,
    compare_subject: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate observed metrics against budget specs (fail-closed)."""
    req_flag = "required_in_history" if mode == "history" else "required_in_serial"
    results: list[dict[str, Any]] = []
    failures: list[str] = []
    invalid_map = set(invalid_fields or [])

    for hit in forbid_hits or []:
        failures.append(hit)

    for key, spec in budgets["metrics"].items():
        required = spec[req_flag]
        present = key in observed
        if not required and not present:
            continue

        baseline = spec["baseline"]
        limit = spec["limit"]
        op = spec["op"]
        unit = spec["unit"]

        row: dict[str, Any] = {
            "key": key,
            "unit": unit,
            "direction": spec["direction"],
            "required": required,
            "baseline": baseline,
            "op": op,
            "budget": limit,
            "value": None,
            "delta_vs_baseline": None,
            "delta_vs_baseline_pct": None,
            "status": "PASS",
        }

        if not present:
            row["status"] = "MISSING"
            reason = f"{key}: MISSING (required in {mode} mode; budget {op} {limit:g} {unit})"
            bad_matches = [item for item in invalid_map if item.endswith(f".{key}=") or f".{key}=" in item]
            if bad_matches:
                reason += f" [invalid input: {', '.join(bad_matches)}]"
            failures.append(reason)
        else:
            val = observed[key]
            row["value"] = val
            row["delta_vs_baseline"] = round(val - baseline, 4)
            row["delta_vs_baseline_pct"] = _pct_delta(val, baseline)
            ok = (val <= limit) if op == "<=" else (val >= limit)
            if not ok:
                row["status"] = "FAIL"
                failures.append(
                    f"{key}: {val:g} {unit} violates budget {op} {limit:g} {unit} "
                    f"(baseline {baseline:g} {unit})"
                )

        if compare_values is not None and key in compare_values:
            cval = compare_values[key]
            row["compare_value"] = cval
            if present:
                row["delta_vs_compare"] = round(observed[key] - cval, 4)
                row["delta_vs_compare_pct"] = _pct_delta(observed[key], cval)

        results.append(row)

    # Also fail closed if any budgeted metric appeared in invalid_fields even when optional.
    for item in sorted(invalid_map):
        field_key = item.split("=", 1)[0].split(".", 1)[-1]
        if field_key in budgets["metrics"] and field_key not in observed:
            msg = f"{field_key}: invalid non-numeric value ({item})"
            if not any(f.startswith(f"{field_key}:") for f in failures):
                failures.append(msg)

    passed_count = sum(1 for r in results if r["status"] == "PASS")
    failed_count = sum(1 for r in results if r["status"] == "FAIL")
    missing_count = sum(1 for r in results if r["status"] == "MISSING")
    status = "PASS" if not failures else "FAIL"

    summary: dict[str, Any] = {
        "status": status,
        "mode": mode,
        "source": source,
        "baseline_image": budgets["baseline_image"],
        "subject": subject or {},
        "checked_count": len(results),
        "passed_count": passed_count,
        "failed_count": failed_count,
        "missing_count": missing_count,
        "forbid_hits": list(forbid_hits or []),
        "failures": failures,
        "results": results,
    }
    if compare_subject is not None:
        summary["compare"] = compare_subject
    return summary


def _fmt_num(val: float | None) -> str:
    if val is None:
        return "-"
    if float(val).is_integer():
        return f"{int(val)}"
    return f"{val:.2f}".rstrip("0").rstrip(".")


def _fmt_pct(pct: float | None) -> str:
    if pct is None:
        return "-"
    return f"{pct:+.1f}%"


def format_table(summary: dict[str, Any]) -> str:
    """Render a crisp ASCII PASS/FAIL summary table."""
    has_compare = "compare" in summary
    lines: list[str] = []
    subj = summary.get("subject", {})
    subj_label = subj.get("image") or summary["source"]
    when = subj.get("when")
    header = (
        f"x17 perf gate [{summary['mode']}]: {summary['status']}  "
        f"(subject={subj_label}"
        + (f", when={when}" if when else "")
        + f", baseline={summary['baseline_image']})"
    )
    lines.append(header)
    if has_compare:
        comp = summary["compare"]
        lines.append(
            f"compare baseline: {comp.get('image') or comp.get('source', 'unknown')}"
            + (f" ({comp['when']})" if comp.get("when") else "")
        )

    headers = ["Metric", "Observed", "Baseline", "Budget", "vs Base"]
    if has_compare:
        headers.extend(["Compare", "vs Comp"])
    headers.append("Status")

    rows: list[list[str]] = []
    for r in summary["results"]:
        unit = r["unit"]
        obs = f"{_fmt_num(r['value'])} {unit}" if r["value"] is not None else "MISSING"
        base = f"{_fmt_num(r['baseline'])} {unit}"
        bud = f"{r['op']} {_fmt_num(r['budget'])} {unit}"
        delta_base = _fmt_pct(r["delta_vs_baseline_pct"])
        row = [r["key"], obs, base, bud, delta_base]
        if has_compare:
            cval = r.get("compare_value")
            row.append(f"{_fmt_num(cval)} {unit}" if cval is not None else "-")
            row.append(_fmt_pct(r.get("delta_vs_compare_pct")))
        row.append(r["status"])
        rows.append(row)

    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt_row(cols: list[str]) -> str:
        parts = [cols[0].ljust(widths[0])]
        for i in range(1, len(cols) - 1):
            parts.append(cols[i].rjust(widths[i]))
        parts.append(cols[-1].ljust(widths[-1]))
        return "  ".join(parts)

    lines.append(fmt_row(headers))
    lines.append("  ".join("-" * w for w in widths))
    for row in rows:
        lines.append(fmt_row(row))

    lines.append(
        f"Summary: {summary['status']} "
        f"({summary['passed_count']} passed, {summary['failed_count']} failed, "
        f"{summary['missing_count']} missing, {len(summary['forbid_hits'])} forbid)"
    )
    if summary["failures"]:
        lines.append("Failures:")
        for fail in summary["failures"]:
            lines.append(f"  - {fail}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Enforce fail-closed Alienware x17 R1 numeric performance budgets.",
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--history",
        type=Path,
        help="Validate latest entry of an x17 history.jsonl file.",
    )
    src.add_argument(
        "--serial-log",
        type=Path,
        help="Parse and validate a live mw5-n14-speed-race serial log.",
    )
    p.add_argument(
        "--budgets",
        type=Path,
        default=DEFAULT_BUDGETS,
        help=f"Path to baseline budgets JSON (default: {DEFAULT_BUDGETS}).",
    )
    p.add_argument(
        "--compare-baseline",
        type=Path,
        default=None,
        help="Optional JSONL/JSON file whose latest entry is compared for delta output.",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Print JSON summary instead of the human-readable table.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        budgets = load_budgets(args.budgets)

        compare_values: dict[str, float] | None = None
        compare_subject: dict[str, Any] | None = None
        if args.compare_baseline is not None:
            comp_entry = load_latest_jsonl_entry(args.compare_baseline)
            compare_values, _ = _extract_entry_metrics(comp_entry, origin=str(args.compare_baseline))
            compare_subject = {
                "source": str(args.compare_baseline),
                "image": comp_entry.get("image"),
                "when": comp_entry.get("when"),
            }

        if args.history is not None:
            entry = load_latest_jsonl_entry(args.history)
            observed, invalid_fields = _extract_entry_metrics(entry, origin=str(args.history))
            summary = evaluate(
                budgets,
                observed,
                mode="history",
                source=str(args.history),
                subject={"image": entry.get("image"), "when": entry.get("when")},
                invalid_fields=invalid_fields,
                compare_values=compare_values,
                compare_subject=compare_subject,
            )
        else:
            observed, forbid_hits, meta = parse_serial_log(args.serial_log)
            summary = evaluate(
                budgets,
                observed,
                mode="serial-log",
                source=str(args.serial_log),
                subject=meta,
                forbid_hits=forbid_hits,
                compare_values=compare_values,
                compare_subject=compare_subject,
            )
    except GateInputError as exc:
        if args.json:
            print(json.dumps({"status": "ERROR", "error": str(exc)}, indent=2))
        else:
            print(f"x17 perf gate ERROR: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(format_table(summary))
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
