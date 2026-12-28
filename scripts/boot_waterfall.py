#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Parse SexOS serial boot logs into a sorted critical-path waterfall.

Supports:
1. Timestamped serial logs (e.g. ``[123.4ms] ...`` or ``123.4 ...`` prefixes,
   or QEMU ``boot-times.json`` produced by ``scripts/boot_time_gate.py``).
2. Untimestamped serial logs containing ``[boot.kernel.cost]`` /
   ``[boot.kernel.cost.more]`` cycle counters (converting cycles to ms when
   ``--tsc-hz`` or ``--span-ms`` is supplied).
3. Optional baseline comparison (``--baseline``) printing BEFORE -> AFTER
   deltas for every bucket and milestone.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

MILESTONES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("kernel_entry", re.compile(r"\[boot\.kernel_entry\] tsc=")),
    ("cores_online", re.compile(r"\[smp\.online\] cores=")),
    ("services_handed_over", re.compile(r"init: Ready for Scheduler\.")),
    ("display_ready", re.compile(r"\[sexdisplay\.ready\]")),
    ("shell_ready", re.compile(r"\[silk-shell\.ready\]")),
    ("input_ready", re.compile(r"\[sexinput\.ready\]")),
    ("acpi_ready", re.compile(r"\[sexacpi\.ready\]")),
    ("bell_ready", re.compile(r"\[sexbell\.ready\]")),
    ("usb_ready", re.compile(r"\[sexusb\.ready\]")),
    ("usb_enumerated", re.compile(r"\[sexusb\.disks\.route\]")),
    ("drive_storage_up", re.compile(r"\[sexdrive\.boot\.storage\]")),
    ("drive_probed", re.compile(r"\[sexdrive\.boot\.probed\]")),
    ("drive_frame", re.compile(r"\[sexdrive\.boot\.frame\]")),
    ("drive_serving", re.compile(r"\[sexdrive\.boot\.serving\]")),
    ("files_ready", re.compile(r"\[sexfiles\.ready\]")),
    ("boot_program_done", re.compile(r"\[app\.private\.retired\] target=41 ")),
    ("desktop_ready", re.compile(r"\[linen\.fast_paint\] sid=200[^\n]*reason=remote_ready")),
)

# Buckets that are candidates to optimize or move off the desktop critical path
# after checking pre-seal ordering (e.g. unzeroed pool reserve vs. grant ordering).
REVIEW_BEFORE_DEFER = frozenset({"records", "zero", "dgpu", "capture", "revive"})

_TS_PREFIX_RE = re.compile(
    r"^\s*(?:\[\s*(?P<br_num>\d+(?:\.\d+)?)\s*(?P<br_unit>ms|s|us)?\s*\]|(?P<bare_num>\d+(?:\.\d+)?)\s*(?P<bare_unit>ms|s))\s+"
)
_KV_RE = re.compile(r"([a-z_]+)=(\d+)")
_RECORDS_RE = re.compile(
    r"\[boot\.records\]\s+capacity=(\d+)\s+pool_bytes=(\d+)\s+blocks=(\d+)\s+free_bytes=(\d+)"
)


def _to_ms(value: str, unit: str | None) -> float:
    num = float(value)
    if unit == "s":
        return num * 1000.0
    if unit == "us":
        return num / 1000.0
    return num


def parse_timestamp_prefix(line: str) -> tuple[float | None, str]:
    m = _TS_PREFIX_RE.match(line)
    if not m:
        return None, line
    if m.group("br_num") is not None:
        return _to_ms(m.group("br_num"), m.group("br_unit") or "ms"), line[m.end():]
    return _to_ms(m.group("bare_num"), m.group("bare_unit")), line[m.end():]


def parse_boot_log(text: str, tsc_hz: float | None = None, span_ms: float | None = None) -> dict:
    cost_fields: dict[str, int] = {}
    milestones_ms: dict[str, float] = {}
    records: dict[str, int] | None = None
    lines_seen = 0

    for raw_line in text.splitlines():
        lines_seen += 1
        ts_ms, line = parse_timestamp_prefix(raw_line)
        if "[boot.kernel.cost" in line:
            for k, v in _KV_RE.findall(line):
                cost_fields[k] = int(v)
        if records is None:
            rm = _RECORDS_RE.search(line)
            if rm:
                records = {
                    "capacity": int(rm.group(1)),
                    "pool_bytes": int(rm.group(2)),
                    "blocks": int(rm.group(3)),
                    "free_bytes": int(rm.group(4)),
                }
        if ts_ms is not None:
            for name, pat in MILESTONES:
                if name not in milestones_ms and pat.search(line):
                    milestones_ms[name] = round(ts_ms, 3)

    window_cycles = cost_fields.get("window_cycles", 0)
    shootdowns = cost_fields.get("shootdowns")
    if span_ms is None and "cores_online" in milestones_ms and "services_handed_over" in milestones_ms:
        span_ms = max(0.0, milestones_ms["services_handed_over"] - milestones_ms["cores_online"])

    buckets: list[dict] = []
    for k, cycles in cost_fields.items():
        if not k.endswith("_cycles") or k == "window_cycles":
            continue
        name = k[: -len("_cycles")]
        units = cost_fields.get(f"{name}_units", 0)
        if tsc_hz and tsc_hz > 0:
            ms: float | None = round((cycles / tsc_hz) * 1000.0, 3)
        elif span_ms is not None and window_cycles > 0:
            ms = round(cycles * span_ms / window_cycles, 3)
        else:
            ms = None
        share_pct = round((cycles * 100.0) / window_cycles, 2) if window_cycles > 0 else 0.0
        buckets.append(
            {
                "name": name,
                "cycles": cycles,
                "units": units,
                "ms": ms,
                "share_pct": share_pct,
                "review_hint": name in REVIEW_BEFORE_DEFER,
            }
        )
    buckets.sort(key=lambda b: (-b["cycles"], b["name"]))

    ordered_ms = sorted(milestones_ms.items(), key=lambda kv: (kv[1], kv[0]))
    gaps: list[dict] = []
    for i in range(len(ordered_ms) - 1):
        (a_name, a_ms), (b_name, b_ms) = ordered_ms[i], ordered_ms[i + 1]
        delta = round(b_ms - a_ms, 3)
        if delta > 0:
            gaps.append({"from": a_name, "to": b_name, "delta_ms": delta})
    gaps.sort(key=lambda g: (-g["delta_ms"], g["from"], g["to"]))

    return {
        "lines_seen": lines_seen,
        "window_cycles": window_cycles,
        "shootdowns": shootdowns,
        "span_ms": round(span_ms, 3) if span_ms is not None else None,
        "records": records,
        "buckets": buckets,
        "milestones_ms": dict(ordered_ms),
        "largest_gaps": gaps[:10],
    }


def _validate_report(data: object, path: Path) -> dict:
    if not isinstance(data, dict):
        raise ValueError(f"invalid report JSON in {path}: expected object")
    required = ("window_cycles", "buckets", "milestones_ms", "largest_gaps")
    for key in required:
        if key not in data:
            raise ValueError(f"invalid report JSON in {path}: missing '{key}'")
    if not isinstance(data["buckets"], list) or not isinstance(data["milestones_ms"], dict) or not isinstance(data["largest_gaps"], list):
        raise ValueError(f"invalid report JSON in {path}: malformed field types")
    data.setdefault("lines_seen", 0)
    data.setdefault("shootdowns", None)
    data.setdefault("span_ms", None)
    data.setdefault("records", None)
    return data


def load_input(path: Path, tsc_hz: float | None = None, span_ms: float | None = None) -> dict:
    raw = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix == ".json":
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON in {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"invalid JSON in {path}: expected top-level object")
        if "report" in data and isinstance(data["report"], dict):
            return _validate_report(data["report"], path)
        if "buckets" in data or "milestones_ms" in data:
            return _validate_report(data, path)
        med = data.get("median_ms")
        if isinstance(med, dict):
            ordered = sorted(
                (
                    (k, float(v))
                    for k, v in med.items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
                ),
                key=lambda kv: (kv[1], kv[0]),
            )
            gaps = [
                {"from": ordered[i][0], "to": ordered[i + 1][0], "delta_ms": round(ordered[i + 1][1] - ordered[i][1], 3)}
                for i in range(len(ordered) - 1)
                if ordered[i + 1][1] > ordered[i][1]
            ]
            gaps.sort(key=lambda g: (-g["delta_ms"], g["from"], g["to"]))
            return {
                "lines_seen": 0,
                "window_cycles": 0,
                "shootdowns": None,
                "span_ms": None,
                "records": None,
                "buckets": [],
                "milestones_ms": dict(ordered),
                "largest_gaps": gaps[:10],
            }
        raise ValueError(f"unrecognized JSON schema in {path}")
    return parse_boot_log(raw, tsc_hz=tsc_hz, span_ms=span_ms)


def compare_reports(before: dict, after: dict) -> dict:
    b_map = {b["name"]: b for b in before.get("buckets", [])}
    a_map = {b["name"]: b for b in after.get("buckets", [])}
    bucket_deltas = []
    for name in sorted(set(b_map) | set(a_map)):
        bc = b_map.get(name, {}).get("cycles", 0)
        ac = a_map.get(name, {}).get("cycles", 0)
        bm = b_map.get(name, {}).get("ms")
        am = a_map.get(name, {}).get("ms")
        entry = {
            "name": name,
            "before_cycles": bc,
            "after_cycles": ac,
            "delta_cycles": ac - bc,
        }
        if bm is not None and am is not None:
            entry["before_ms"] = bm
            entry["after_ms"] = am
            entry["delta_ms"] = round(am - bm, 3)
        bucket_deltas.append(entry)
    bucket_deltas.sort(key=lambda d: (d["delta_cycles"], d["name"]))

    m_before = before.get("milestones_ms", {})
    m_after = after.get("milestones_ms", {})
    milestone_deltas = []
    for name in sorted(set(m_before) & set(m_after)):
        milestone_deltas.append(
            {
                "name": name,
                "before_ms": m_before[name],
                "after_ms": m_after[name],
                "delta_ms": round(m_after[name] - m_before[name], 3),
            }
        )
    milestone_deltas.sort(key=lambda d: (d["delta_ms"], d["name"]))
    return {"buckets": bucket_deltas, "milestones": milestone_deltas}


def render_markdown(report: dict, delta: dict | None = None) -> str:
    out = ["### Boot Critical-Path Waterfall"]
    if report["window_cycles"] or report["shootdowns"] is not None:
        span = f"{report['span_ms']:.1f} ms" if report["span_ms"] is not None else "n/a"
        out.append(
            f"- `window_cycles={report['window_cycles']}` · `span={span}` · `shootdowns={report['shootdowns']}`"
        )
    if report.get("records"):
        r = report["records"]
        out.append(
            f"- `records`: capacity={r['capacity']} pool={r['pool_bytes'] // (1024 * 1024)} MiB blocks={r['blocks']}"
        )
    if report["buckets"]:
        out.append("")
        out.append("| Bucket | Cycles | Share | Est. ms | Units | Candidate |")
        out.append("| --- | ---: | ---: | ---: | ---: | --- |")
        for b in report["buckets"]:
            ms_s = f"{b['ms']:.2f}" if b["ms"] is not None else "—"
            hint = "review_before_defer" if b.get("review_hint") else "critical_path"
            out.append(f"| `{b['name']}` | {b['cycles']:,} | {b['share_pct']:.1f}% | {ms_s} | {b['units']:,} | {hint} |")
    if report["largest_gaps"]:
        out.append("")
        out.append("| Milestone Gap | Delta (ms) |")
        out.append("| --- | ---: |")
        for g in report["largest_gaps"]:
            out.append(f"| `{g['from']}` -> `{g['to']}` | {g['delta_ms']:.2f} |")
    if delta:
        out.append("")
        out.append("### Delta vs Baseline (after - before)")
        if delta["buckets"]:
            out.append("| Bucket | Before cycles | After cycles | Delta cycles | Delta (ms) |")
            out.append("| --- | ---: | ---: | ---: | ---: |")
            for d in delta["buckets"]:
                if d["delta_cycles"] != 0:
                    dms = f"{d['delta_ms']:+.2f}" if "delta_ms" in d else "—"
                    out.append(
                        f"| `{d['name']}` | {d['before_cycles']:,} | {d['after_cycles']:,} | {d['delta_cycles']:+,} | {dms} |"
                    )
        if delta["milestones"]:
            out.append("| Milestone | Before (ms) | After (ms) | Delta (ms) |")
            out.append("| --- | ---: | ---: | ---: |")
            for d in delta["milestones"]:
                out.append(
                    f"| `{d['name']}` | {d['before_ms']:.2f} | {d['after_ms']:.2f} | {d['delta_ms']:+.2f} |"
                )
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze SexOS serial boot logs into a critical-path waterfall.")
    parser.add_argument("log", type=Path, help="Serial boot log or boot-times.json path")
    parser.add_argument("--baseline", type=Path, help="Optional baseline log/JSON for BEFORE -> AFTER deltas")
    parser.add_argument("--tsc-hz", type=float, help="TSC frequency in Hz to convert cycle counts to ms")
    parser.add_argument("--span-ms", type=float, help="Override kernel init window duration in ms")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of Markdown")
    args = parser.parse_args(argv)

    if args.tsc_hz is not None and (not math.isfinite(args.tsc_hz) or args.tsc_hz <= 0):
        print("error: --tsc-hz must be a positive finite number", file=sys.stderr)
        return 2
    if args.span_ms is not None and (not math.isfinite(args.span_ms) or args.span_ms < 0):
        print("error: --span-ms must be a non-negative finite number", file=sys.stderr)
        return 2

    if not args.log.is_file():
        print(f"error: log file not found: {args.log}", file=sys.stderr)
        return 2
    if args.baseline is not None and not args.baseline.is_file():
        print(f"error: baseline file not found: {args.baseline}", file=sys.stderr)
        return 2

    try:
        report = load_input(args.log, tsc_hz=args.tsc_hz, span_ms=args.span_ms)
        delta = None
        if args.baseline is not None:
            base = load_input(args.baseline, tsc_hz=args.tsc_hz, span_ms=args.span_ms)
            delta = compare_reports(base, report)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        payload = {"report": report}
        if delta is not None:
            payload["delta"] = delta
        print(json.dumps(payload, indent=2))
    else:
        print(render_markdown(report, delta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
