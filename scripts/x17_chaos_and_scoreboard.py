#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Alienware x17 R1 Tether Scoreboard & "Kill-a-Driver" Live Proof Runner.

Parses live x17 Tether boot/scoreboard/restart telemetry logs (from `--log`,
a live Tether command via `--tether-cmd`, or deterministic `--mock-log` for CI),
evaluates the 6 core SexOS scoreboard rows against both SexOS M1/1.0 targets and
an optional Linux baseline, and gates the "Kill-a-Driver" Microkernel Chaos Proof
across `sexgpu-nv`, `sexdisplay`, `sexnet`, `sexbell`, `sexfiles`, and `silk-shell`.

Emits a clean Markdown + JSON receipt ready to paste/commit into
`docs/perf/SCOREBOARD.md`.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any


CHAOS_SERVICES: tuple[str, ...] = (
    "sexgpu-nv",
    "sexdisplay",
    "sexnet",
    "sexbell",
    "sexfiles",
    "silk-shell",
)

CHAOS_RECOVERY_SLA_MS: float = 500.0


@dataclasses.dataclass(frozen=True)
class MetricSpec:
    key: str
    label: str
    unit: str
    better: str  # "lower" or "higher"
    m1_target: float
    v1_target: float
    linux_key: str
    how: str


CORE_METRICS: tuple[MetricSpec, ...] = (
    MetricSpec(
        key="os_boot_ms",
        label="Boot, OS part (no firmware)",
        unit="ms",
        better="lower",
        m1_target=6000.0,
        v1_target=2500.0,
        linux_key="boot_os_ms",
        how="kernel entry to first desktop frame vs kernel + initrd + userspace",
    ),
    MetricSpec(
        key="null_syscall_ns",
        label="Null syscall",
        unit="ns",
        better="lower",
        m1_target=150.0,
        v1_target=100.0,
        linux_key="null_syscall_ns",
        how="`sweep sched` null_sys p50 vs `getppid` p50",
    ),
    MetricSpec(
        key="ipc_roundtrip_ns",
        label="IPC round trip (other process)",
        unit="ns",
        better="lower",
        m1_target=2500.0,
        v1_target=1500.0,
        linux_key="ipc_roundtrip_ns",
        how="`sweep ipc` pdx102 (call + reply to Files) p50 vs pipe ping-pong p50",
    ),
    MetricSpec(
        key="direct_nvme_mib_s",
        label="Direct NVMe read, cold",
        unit="MiB/s",
        better="higher",
        m1_target=500.0,
        v1_target=1800.0,
        linux_key="disk_read_mib_s",
        how="`run zebra info` direct NVMe read vs Linux buffered read after drop_caches",
    ),
    MetricSpec(
        key="durable_small_save_us",
        label="Durable small save (4 KiB + sync)",
        unit="µs",
        better="lower",
        m1_target=1500.0,
        v1_target=800.0,
        linux_key="small_save_us",
        how="`sweep save` median vs Linux fsync file + dir median of 16",
    ),
    MetricSpec(
        key="desktop_frame_p50_us",
        label="Desktop frame time p50",
        unit="µs",
        better="lower",
        m1_target=8333.0,
        v1_target=4000.0,
        linux_key="frame_p50_us",
        how="Display `[display.frame.meter]` p50",
    ),
)

METRICS_BY_KEY: dict[str, MetricSpec] = {m.key: m for m in CORE_METRICS}

MOCK_TETHER_LOG = """SEXOS-TETHER 1
--- boot log head ---
[boot.kernel_entry] tsc=29350000000
[boot.desktop.shown] tsc=34188400000
--- end of boot log head ---
--- spindle ---
remote> score boot
score boot firmware_ms=4100 kernel_to_desktop_ms=2100 desktop_ms=6200 tsc_mhz=2304
remote> sweep sched
sweep sched (N=64, tsc~2304 MHz):
  null_sys   p50=   175 (   76ns) p95=   190 p99=   210 (   91ns) max=   340
  get_ticks  p50=   140 (   60ns) p95=   150 p99=   160 (   69ns) max=   220
  sys_yield  p50=  1154 (  501ns) p95=  1240 p99=  1380 (  599ns) max=  1900
remote> sweep ipc
  pdx102     p50=  3200 ( 1388ns) p95=  3500 p99=  3900 ( 1692ns) max=  5200
remote> run zebra info @/data/zebra/model2.gguf
[std.err] [zebra] read @/data/zebra/model2.gguf: 1925 MiB in 0.95 s
remote> sweep save /data
sweep save: 16 rounds in /data (microseconds, median / slowest):
  refused        18 /       32
  save          640 /     1120
remote> hw display.frame.meter
[display.frame.meter] frames=1200 last_ms=3 p50_us=3400 p50=3 p95=5 p99=7 max_ms=14 slow=0
remote> chaos run --all
[chaos.driver] service=sexgpu-nv recovery_ms=184 kernel_panics=0 leaked_leases=0 fail_closed_ok=1
[chaos.driver] service=sexdisplay recovery_ms=112 kernel_panics=0 leaked_leases=0 fail_closed_ok=1
[chaos.driver] service=sexnet recovery_ms=215 kernel_panics=0 leaked_leases=0 fail_closed_ok=1
[chaos.driver] service=sexbell recovery_ms=68 kernel_panics=0 leaked_leases=0 fail_closed_ok=1
[chaos.driver] service=sexfiles recovery_ms=240 kernel_panics=0 leaked_leases=0 fail_closed_ok=1
[chaos.driver] service=silk-shell recovery_ms=165 kernel_panics=0 leaked_leases=0 fail_closed_ok=1
"""

MOCK_LINUX_BASELINE: dict[str, Any] = {
    "os": "linux",
    "when": "2026-12-06",
    "facts": {"distro": "Ubuntu_25.10", "kernel": "6.17.0-5-generic"},
    "metrics": {
        "boot_os_ms": 11800.0,
        "null_syscall_ns": 82.0,
        "ipc_roundtrip_ns": 3900.0,
        "disk_read_mib_s": 1861.8,
        "small_save_us": 920.0,
        "frame_p50_us": 6200.0,
    },
}

_PANIC_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\[kernel\.panic\]", re.I),
    re.compile(r"\bKERNEL\s+PANIC\b", re.I),
    re.compile(r"\bBUG:\s*kernel\b", re.I),
    re.compile(r"^panic:\s+", re.I | re.M),
)


def _last_float(pattern: str, text: str) -> float | None:
    matches = re.findall(pattern, text, re.M)
    if not matches:
        return None
    val = matches[-1]
    if isinstance(val, tuple):
        val = val[0]
    try:
        return float(val)
    except ValueError:
        return None


def _parse_bool(raw: str) -> bool:
    return raw.strip().lower() in {"1", "true", "yes", "ok", "pass"}


def parse_tether_scoreboard_log(text: str) -> dict[str, float]:
    """Parse the 6 core x17 scoreboard metrics from a SexOS Tether log."""
    metrics: dict[str, float] = {}

    # 1. OS boot time (ms)
    boot = re.findall(
        r"score boot\b[^\n]*?\bkernel_to_desktop_ms=(\d+(?:\.\d+)?)",
        text,
    )
    if boot:
        metrics["os_boot_ms"] = float(boot[-1])

    # 2. Null syscall (ns)
    v = _last_float(r"^\s*null_sys\s+p50=\s*\d+\s*\(\s*(\d+(?:\.\d+)?)ns\)", text)
    if v is not None:
        metrics["null_syscall_ns"] = v

    # 3. Cross-process IPC round trip (ns)
    v = _last_float(r"^\s*pdx102\s+p50=\s*\d+\s*\(\s*(\d+(?:\.\d+)?)ns\)", text)
    if v is not None:
        metrics["ipc_roundtrip_ns"] = v

    # 4. Direct NVMe cold read (MiB/s)
    zebra = re.findall(r"\[zebra\] read \S+:\s*(\d+(?:\.\d+)?)\s*MiB in\s*([\d.]+)\s*s", text)
    if zebra:
        mib, sec = float(zebra[-1][0]), float(zebra[-1][1])
        if sec > 0:
            metrics["direct_nvme_mib_s"] = round(mib / sec, 1)

    # 5. Durable small save (µs)
    v = _last_float(r"^\s*save\s+(\d+(?:\.\d+)?)\s*/\s*\d+", text)
    if v is not None:
        metrics["durable_small_save_us"] = v

    # 6. Desktop frame time p50 (µs)
    v_us = _last_float(r"\[display\.frame\.meter\][^\n]*?\bp50_us=(\d+(?:\.\d+)?)", text)
    if v_us is not None:
        metrics["desktop_frame_p50_us"] = v_us
    else:
        v_ms = _last_float(r"\[display\.frame\.meter\][^\n]*?\bp50=(\d+(?:\.\d+)?)", text)
        if v_ms is not None:
            metrics["desktop_frame_p50_us"] = round(v_ms * 1000.0, 1)

    # Also allow explicit structured `[x17.score]` key=value lines to supply/override metrics.
    for line in re.findall(r"^\[x17\.score\]\s*(.*)$", text, re.M):
        for k, raw in re.findall(r"(\w+)=([\d.]+)", line):
            if k in METRICS_BY_KEY:
                metrics[k] = float(raw)
            elif k == "boot_os_ms":
                metrics["os_boot_ms"] = float(raw)
            elif k == "disk_read_mib_s":
                metrics["direct_nvme_mib_s"] = float(raw)
            elif k == "small_save_us":
                metrics["durable_small_save_us"] = float(raw)
            elif k == "frame_p50_ms":
                metrics["desktop_frame_p50_us"] = round(float(raw) * 1000.0, 1)

    return metrics


def parse_linux_log(text: str) -> dict[str, Any]:
    """Parse Linux baseline metrics from `x17_linux_bench.sh` log format."""
    metrics: dict[str, float] = {}
    total = _last_float(r"\[boot\]\s+total_ms=(\d+(?:\.\d+)?)", text)
    if total is not None:
        fw = (_last_float(r"\[boot\]\s+firmware_ms=(\d+(?:\.\d+)?)", text) or 0.0) + (
            _last_float(r"\[boot\]\s+loader_ms=(\d+(?:\.\d+)?)", text) or 0.0
        )
        metrics["boot_os_ms"] = total - fw

    v = _last_float(r"\[micro\]\s+name=null_syscall\s+p50_cyc=\d+\s+p50_ns=(\d+(?:\.\d+)?)", text)
    if v is not None:
        metrics["null_syscall_ns"] = v

    v = _last_float(r"\[micro\]\s+name=ipc_pipe\s+p50_cyc=\d+\s+p50_ns=(\d+(?:\.\d+)?)", text)
    if v is not None:
        metrics["ipc_roundtrip_ns"] = v

    v = _last_float(r"\[micro\]\s+name=disk_read\s+bytes=\d+\s+ms=\d+\s+mib_s_x10=(\d+(?:\.\d+)?)", text)
    if v is not None:
        metrics["disk_read_mib_s"] = round(v / 10.0, 1)

    v = _last_float(r"\[micro\]\s+name=small_save\s+p50_us=(\d+(?:\.\d+)?)", text)
    if v is not None:
        metrics["small_save_us"] = v

    v = _last_float(r"\[micro\]\s+name=frame_p50\s+[^\n]*?p50_us=(\d+(?:\.\d+)?)", text)
    if v is not None:
        metrics["frame_p50_us"] = v

    facts = {
        k: val
        for line in re.findall(r"^\[facts\]\s*(.*)$", text, re.M)
        for k, val in re.findall(r"(\w+)=(\S+)", line)
    }
    return {"os": "linux", "metrics": metrics, "facts": facts}


def load_linux_baseline(
    baseline_json: Path | None = None,
    linux_log: Path | None = None,
) -> dict[str, Any] | None:
    """Load Linux baseline from either JSON (scores.py format) or raw log."""
    if baseline_json is not None:
        raw = json.loads(baseline_json.read_text(encoding="utf-8"))
        metrics_in = raw.get("metrics", raw) if isinstance(raw, dict) else {}
        metrics: dict[str, float] = {}
        for k, val in metrics_in.items():
            if isinstance(val, (int, float)):
                metrics[k] = float(val)
        if "frame_p50_us" not in metrics and "frame_p50_ms" in metrics:
            metrics["frame_p50_us"] = round(metrics["frame_p50_ms"] * 1000.0, 1)
        return {
            "os": "linux",
            "when": raw.get("when", "unknown") if isinstance(raw, dict) else "unknown",
            "facts": raw.get("facts", {}) if isinstance(raw, dict) else {},
            "metrics": metrics,
        }
    if linux_log is not None:
        return parse_linux_log(linux_log.read_text(encoding="utf-8", errors="replace"))
    return None


def parse_chaos_log(text: str) -> dict[str, Any]:
    """Parse Kill-a-Driver chaos telemetry and detect any global kernel panics."""
    records: dict[str, dict[str, Any]] = {}
    for line in re.findall(r"^\[chaos\.driver\]\s*(.*)$", text, re.M):
        kv = dict(re.findall(r"([a-zA-Z0-9_]+)=([^\s]+)", line))
        svc = kv.get("service")
        if not svc:
            continue
        recovery_ms = float(kv["recovery_ms"]) if "recovery_ms" in kv else None
        panics_raw = kv.get("kernel_panics", kv.get("panics", "0"))
        kernel_panics = int(float(panics_raw))
        leaked_leases = int(float(kv.get("leaked_leases", "0")))
        fc_raw = kv.get("fail_closed_ok", kv.get("fail_closed", "0"))
        fail_closed_ok = _parse_bool(fc_raw)
        records[svc] = {
            "service": svc,
            "recovery_ms": recovery_ms,
            "kernel_panics": kernel_panics,
            "leaked_leases": leaked_leases,
            "fail_closed_ok": fail_closed_ok,
        }

    global_panics = sum(len(rx.findall(text)) for rx in _PANIC_PATTERNS)
    return {
        "services": records,
        "global_kernel_panics": global_panics,
    }


def compute_speedup(better: str, sexos_val: float | None, linux_val: float | None) -> float | None:
    """Compute SexOS-vs-Linux speedup ratio (>1.0 means SexOS is ahead)."""
    if sexos_val is None or linux_val is None or sexos_val <= 0 or linux_val <= 0:
        return None
    if better == "lower":
        return linux_val / sexos_val
    return sexos_val / linux_val


def meets_target(better: str, value: float | None, target: float) -> bool:
    if value is None:
        return False
    if better == "lower":
        return value <= target
    return value >= target


def evaluate_scoreboard(
    sexos_metrics: dict[str, float],
    linux_baseline: dict[str, Any] | None = None,
    gate_target: str = "m1",
) -> dict[str, Any]:
    """Evaluate all 6 core scoreboard rows against M1/1.0 targets and Linux baseline."""
    if gate_target not in {"m1", "1.0"}:
        raise ValueError(f"unsupported gate_target: {gate_target!r}")

    linux_metrics = (linux_baseline or {}).get("metrics", {})
    rows: list[dict[str, Any]] = []
    failures: list[str] = []
    ahead_count = 0
    compared_count = 0

    for spec in CORE_METRICS:
        s_val = sexos_metrics.get(spec.key)
        l_val = linux_metrics.get(spec.linux_key)
        if l_val is None and spec.key in linux_metrics:
            l_val = linux_metrics[spec.key]

        ratio = compute_speedup(spec.better, s_val, l_val)
        if ratio is not None:
            compared_count += 1
            if ratio >= 1.005:
                ahead_count += 1

        m1_ok = meets_target(spec.better, s_val, spec.m1_target)
        v1_ok = meets_target(spec.better, s_val, spec.v1_target)
        gated_ok = m1_ok if gate_target == "m1" else v1_ok

        reason: str | None = None
        if s_val is None:
            reason = "missing"
            failures.append(f"{spec.key}: missing measurement")
        elif not gated_ok:
            target_val = spec.m1_target if gate_target == "m1" else spec.v1_target
            op = "<=" if spec.better == "lower" else ">="
            reason = f"{gate_target}_target_miss"
            failures.append(
                f"{spec.key}: {s_val} {spec.unit} missed {gate_target} target ({op} {target_val} {spec.unit})"
            )

        rows.append(
            {
                "key": spec.key,
                "label": spec.label,
                "unit": spec.unit,
                "better": spec.better,
                "sexos": s_val,
                "linux": l_val,
                "speedup_ratio": round(ratio, 4) if ratio is not None else None,
                "m1_target": spec.m1_target,
                "v1_target": spec.v1_target,
                "m1_pass": m1_ok,
                "v1_pass": v1_ok,
                "gate_pass": gated_ok,
                "failure_reason": reason,
                "how": spec.how,
            }
        )

    return {
        "gate_target": gate_target,
        "passed": len(failures) == 0,
        "ahead_count": ahead_count,
        "compared_count": compared_count,
        "rows": rows,
        "failures": failures,
    }


def evaluate_chaos(
    parsed_chaos: dict[str, Any],
    sla_ms: float = CHAOS_RECOVERY_SLA_MS,
) -> dict[str, Any]:
    """Evaluate the Kill-a-Driver Microkernel Chaos Gate across all 6 services."""
    services_map: dict[str, dict[str, Any]] = parsed_chaos.get("services", {})
    global_panics = int(parsed_chaos.get("global_kernel_panics", 0))
    rows: list[dict[str, Any]] = []
    failures: list[str] = []

    if global_panics > 0:
        failures.append(f"global: detected {global_panics} kernel panic marker(s) in Tether log")

    for svc in CHAOS_SERVICES:
        rec = services_map.get(svc)
        if rec is None:
            failures.append(f"{svc}: missing chaos telemetry")
            rows.append(
                {
                    "service": svc,
                    "present": False,
                    "recovery_ms": None,
                    "sla_ms": sla_ms,
                    "kernel_panics": None,
                    "leaked_leases": None,
                    "fail_closed_ok": False,
                    "passed": False,
                    "reasons": ["missing"],
                }
            )
            continue

        reasons: list[str] = []
        recovery_ms = rec.get("recovery_ms")
        panics = int(rec.get("kernel_panics", 0))
        leaked = int(rec.get("leaked_leases", 0))
        fail_closed = bool(rec.get("fail_closed_ok", False))

        if panics != 0:
            reasons.append(f"kernel_panics={panics}")
        if recovery_ms is None or recovery_ms < 0 or recovery_ms > sla_ms:
            reasons.append(f"recovery_ms={recovery_ms} > {sla_ms}")
        if leaked != 0:
            reasons.append(f"leaked_leases={leaked}")
        if not fail_closed:
            reasons.append("fail_closed_ok=False")

        passed = len(reasons) == 0 and global_panics == 0
        if reasons:
            failures.append(f"{svc}: " + ", ".join(reasons))

        rows.append(
            {
                "service": svc,
                "present": True,
                "recovery_ms": recovery_ms,
                "sla_ms": sla_ms,
                "kernel_panics": panics,
                "leaked_leases": leaked,
                "fail_closed_ok": fail_closed,
                "passed": passed,
                "reasons": reasons,
            }
        )

    return {
        "sla_ms": sla_ms,
        "global_kernel_panics": global_panics,
        "passed": len(failures) == 0,
        "rows": rows,
        "failures": failures,
    }


def _fmt_num(val: float | None) -> str:
    if val is None:
        return "—"
    if float(val).is_integer():
        return f"{int(val):,}"
    return f"{val:,.2f}" if abs(val) < 10 else f"{val:,.1f}"


def _fmt_target(better: str, target: float) -> str:
    op = "≤" if better == "lower" else "≥"
    return f"{op} {_fmt_num(target)}"


def _fmt_ratio(ratio: float | None) -> str:
    if ratio is None:
        return "—"
    if ratio >= 1.005:
        return f"**{ratio:.2f}× ahead**"
    if ratio <= 0.995:
        return f"{1.0 / ratio:.2f}× behind"
    return "even"


def render_markdown(receipt: dict[str, Any]) -> str:
    """Render a clean Markdown receipt ready to paste/commit into docs/perf/SCOREBOARD.md."""
    sb = receipt["scoreboard"]
    ch = receipt["chaos"]
    overall = "PASS" if receipt["passed"] else "FAIL"
    linux_info = receipt.get("linux_baseline") or {}
    linux_facts = linux_info.get("facts") or {}
    linux_desc = (
        f"{linux_info.get('when', 'provided')} "
        f"({linux_facts.get('distro', '?').replace('_', ' ')}, kernel {linux_facts.get('kernel', '?')})"
        if linux_info
        else "not provided"
    )

    lines: list[str] = [
        "## Alienware x17 R1 Tether Scoreboard & Kill-a-Driver Proof",
        "",
        f"- **Verdict:** **{overall}** (Scoreboard `{sb['gate_target']}`: {'PASS' if sb['passed'] else 'FAIL'}, "
        f"Kill-a-Driver Chaos: {'PASS' if ch['passed'] else 'FAIL'})",
        f"- **Run timestamp:** `{receipt['when']}`",
        f"- **Image:** `{receipt['image']}`",
        f"- **Linux baseline:** {linux_desc}",
        "",
        "### Core 6-Row Scoreboard",
        "",
        "| Metric | SexOS | Linux | SexOS vs Linux | M1 Target | 1.0 Target | Status |",
        "|--------|------:|------:|---------------:|----------:|-----------:|--------|",
    ]

    for row in sb["rows"]:
        status = "PASS" if row["gate_pass"] else f"FAIL ({row['failure_reason']})"
        lines.append(
            f"| {row['label']} ({row['unit']}) | {_fmt_num(row['sexos'])} | {_fmt_num(row['linux'])} | "
            f"{_fmt_ratio(row['speedup_ratio'])} | {_fmt_target(row['better'], row['m1_target'])} | "
            f"{_fmt_target(row['better'], row['v1_target'])} | {status} |"
        )

    lines += [
        "",
        f"SexOS ahead on {sb['ahead_count']} of {sb['compared_count']} metrics measured on both.",
        "",
        "### Kill-a-Driver Microkernel Chaos Gate",
        "",
        f"Global kernel panics detected: **{ch['global_kernel_panics']}** (SLA: recovery ≤ {_fmt_num(ch['sla_ms'])} ms, "
        "0 kernel panics, 0 leaked leases, fail-closed verified).",
        "",
        "| Service | Recovery (ms) | Kernel Panics | Leaked Leases | Fail-Closed | Status |",
        "|---------|--------------:|--------------:|--------------:|-------------|--------|",
    ]

    for row in ch["rows"]:
        fc_str = "yes" if row["fail_closed_ok"] else "NO"
        status = "PASS" if row["passed"] else f"FAIL ({'; '.join(row['reasons'])})"
        lines.append(
            f"| `{row['service']}` | {_fmt_num(row['recovery_ms'])} | "
            f"{_fmt_num(row['kernel_panics'])} | {_fmt_num(row['leaked_leases'])} | "
            f"{fc_str} | {status} |"
        )

    all_failures = sb["failures"] + ch["failures"]
    if all_failures:
        lines += ["", "### Gate Failures", ""]
        lines += [f"- {item}" for item in all_failures]

    return "\n".join(lines) + "\n"


def run_tether_command(cmd: str, timeout_s: int = 180) -> str:
    """Execute a live Tether command and return combined stdout + stderr."""
    argv = shlex.split(cmd)
    if not argv:
        raise ValueError("--tether-cmd must not be empty")
    proc = subprocess.run(
        argv,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"tether command failed with exit {proc.returncode}: {proc.stderr.strip() or proc.stdout.strip()}"
        )
    return proc.stdout + ("\n" + proc.stderr if proc.stderr else "")


def build_receipt(
    log_text: str,
    *,
    linux_baseline: dict[str, Any] | None = None,
    gate_target: str = "m1",
    sla_ms: float = CHAOS_RECOVERY_SLA_MS,
    image: str = "x17-tether",
    when: str | None = None,
) -> dict[str, Any]:
    """Parse telemetry, evaluate scoreboard + chaos gates, and assemble receipt."""
    ts = when or datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    sexos_metrics = parse_tether_scoreboard_log(log_text)
    parsed_chaos = parse_chaos_log(log_text)
    scoreboard = evaluate_scoreboard(sexos_metrics, linux_baseline=linux_baseline, gate_target=gate_target)
    chaos = evaluate_chaos(parsed_chaos, sla_ms=sla_ms)
    return {
        "schema_version": 1,
        "hardware": "Alienware x17 R1",
        "when": ts,
        "image": image,
        "passed": bool(scoreboard["passed"] and chaos["passed"]),
        "linux_baseline": linux_baseline,
        "scoreboard": scoreboard,
        "chaos": chaos,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Alienware x17 R1 Tether Scoreboard & Kill-a-Driver Live Proof Runner"
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--log", type=Path, help="Path to a captured SexOS Tether telemetry log")
    src.add_argument("--tether-cmd", type=str, help="Live Tether command to execute (e.g. scripts/tether_host.py ...)")
    src.add_argument(
        "--mock-log",
        action="store_true",
        help="Use deterministic built-in x17 Tether + Linux baseline mock telemetry for CI",
    )

    parser.add_argument("--linux-baseline", type=Path, default=None, help="Path to Linux baseline JSON")
    parser.add_argument("--linux-log", type=Path, default=None, help="Path to raw x17_linux_bench.sh log")
    parser.add_argument("--gate-target", choices=("m1", "1.0"), default="m1", help="Target profile to enforce")
    parser.add_argument("--sla-ms", type=float, default=CHAOS_RECOVERY_SLA_MS, help="Kill-a-Driver recovery SLA in ms")
    parser.add_argument("--image", default="x17-tether", help="SexOS image label for receipt header")
    parser.add_argument("--when", default=None, help="Timestamp override for deterministic receipts")
    parser.add_argument("--tether-timeout", type=int, default=180, help="Timeout in seconds for --tether-cmd")
    parser.add_argument("--json-out", type=Path, default=None, help="Write structured JSON receipt to PATH")
    parser.add_argument("--md-out", type=Path, default=None, help="Write Markdown receipt to PATH")
    parser.add_argument("--quiet", action="store_true", help="Suppress Markdown receipt on stdout")

    args = parser.parse_args(argv)

    if args.mock_log:
        log_text = MOCK_TETHER_LOG
        linux_baseline = (
            load_linux_baseline(args.linux_baseline, args.linux_log)
            if (args.linux_baseline or args.linux_log)
            else MOCK_LINUX_BASELINE
        )
    elif args.log is not None:
        log_text = args.log.read_text(encoding="utf-8", errors="replace")
        linux_baseline = load_linux_baseline(args.linux_baseline, args.linux_log)
    else:
        log_text = run_tether_command(args.tether_cmd, timeout_s=args.tether_timeout)
        linux_baseline = load_linux_baseline(args.linux_baseline, args.linux_log)

    receipt = build_receipt(
        log_text,
        linux_baseline=linux_baseline,
        gate_target=args.gate_target,
        sla_ms=args.sla_ms,
        image=args.image,
        when=args.when,
    )
    markdown = render_markdown(receipt)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(markdown, encoding="utf-8")

    if not args.quiet:
        sys.stdout.write(markdown)

    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
