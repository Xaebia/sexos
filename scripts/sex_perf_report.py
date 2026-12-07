#!/usr/bin/env python3
"""Host-side `sex-perf` trace analyzer and visualizer for SexOS.

Parses compact `SXPT` v1 binary traces (produced by `crates/sex-perf-trace`) or
JSON trace dumps and emits:
  1. Folded flamegraph stacks (compatible with `flamegraph.pl` / `inferno`)
  2. ASCII/Markdown Boot Waterfall & Top Critical-Path Bottlenecks report
  3. Frame-budget breakdown vs 360 Hz (2,778 us) and 4K60 HDMI (16,667 us)

Pure Python standard library only.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import struct
import sys
from typing import Any, Sequence
import zlib

SXPT_MAGIC = b"SXPT"
SXPT_VERSION = 1
SXPT_FLAG_CRC32 = 0x0001
SXPT_HEADER_FMT = "<4sHHIQI"
SXPT_HEADER_LEN = struct.calcsize(SXPT_HEADER_FMT)  # 24 bytes
SXPT_TRAILER_FMT = "<I"
SXPT_TRAILER_LEN = struct.calcsize(SXPT_TRAILER_FMT)  # 4 bytes

BOOT_RECORD_FMT = "<IBBHQQ"  # 24 bytes
IPC_RECORD_FMT = "<IIHBQ"  # 19 bytes
FRAME_RECORD_FMT = "<QIIIIB"  # 25 bytes

TARGET_BOOT_US = 1_500_000
BASELINE_X17_BOOT_US = 5_207_000
TARGET_IPC_NS_MIN = 200
TARGET_IPC_NS_MAX = 400
BASELINE_X17_IPC_NS = 2_066
TARGET_FRAME_360HZ_US = 2_778
TARGET_FRAME_4K60_US = 16_667
BASELINE_X17_FRAME_US = 7_000

BOOT_PHASES = ("Init", "Probe", "FirmwareLoad", "Ready")
BOOT_PHASE_BY_NAME = {name: idx for idx, name in enumerate(BOOT_PHASES)}

SERVICE_NAMES = {
    1: "kernel",
    2: "sexdisplay",
    3: "silk-shell",
    4: "sexinput",
    5: "sexacpi",
    6: "sexbell",
    7: "sexusb",
    8: "sexdrive",
    9: "sexfiles",
    10: "boot-program",
    11: "linen-desktop",
}


class SxptFormatError(ValueError):
    """Raised when an SXPT v1 binary trace is malformed or fails CRC32."""


def service_name(service_id: int) -> str:
    return SERVICE_NAMES.get(service_id, f"svc-{service_id}")


def phase_name(phase: int) -> str:
    if 0 <= phase < len(BOOT_PHASES):
        return BOOT_PHASES[phase]
    raise SxptFormatError(f"invalid boot phase: {phase}")


@dataclass(frozen=True)
class BootSpan:
    service_id: int
    phase: int
    start_us: int
    end_us: int
    core_id: int
    critical_path: bool

    @property
    def duration_us(self) -> int:
        return max(0, self.end_us - self.start_us)


@dataclass(frozen=True)
class IpcSample:
    src_pd: int
    dst_pd: int
    op_code: int
    latency_ns: int
    fast_path: bool


@dataclass(frozen=True)
class FrameSample:
    frame_seq: int
    cpu_build_us: int
    upload_us: int
    gpu_exec_us: int
    flip_wait_us: int
    direct_scanout: bool

    @property
    def total_us(self) -> int:
        return (
            self.cpu_build_us
            + self.upload_us
            + self.gpu_exec_us
            + self.flip_wait_us
        )

    @property
    def meets_360hz(self) -> bool:
        return self.total_us <= TARGET_FRAME_360HZ_US

    @property
    def meets_4k60(self) -> bool:
        return self.total_us <= TARGET_FRAME_4K60_US


@dataclass
class TraceData:
    boot_spans: list[BootSpan] = field(default_factory=list)
    ipc_samples: list[IpcSample] = field(default_factory=list)
    frame_samples: list[FrameSample] = field(default_factory=list)
    dropped_count: int = 0


@dataclass(frozen=True)
class PercentileStats:
    count: int
    min: int
    p50: int
    p95: int
    p99: int
    max: int
    mean: int


@dataclass
class ServiceBootCost:
    service_id: int
    total_us: int
    critical_us: int
    earliest_start_us: int
    latest_end_us: int
    span_count: int
    on_critical_path: bool
    phase_us: list[int]


@dataclass
class BootWaterfallReport:
    boot_start_us: int
    first_desktop_pixels_us: int
    total_boot_us: int
    total_span_work_us: int
    critical_path_work_us: int
    critical_path_union_us: int
    non_critical_before_desktop_us: int
    potential_parallel_savings_us: int
    potential_deferral_savings_us: int
    potential_total_savings_us: int
    meets_target_1500ms: bool
    top_bottlenecks: list[ServiceBootCost]
    deferrable_services: list[ServiceBootCost]


def compute_percentiles(samples: Sequence[int]) -> PercentileStats | None:
    """Exact integer nearest-rank percentiles matching `crates/sex-perf-trace`."""
    if not samples:
        return None
    ordered = sorted(samples)
    n = len(ordered)

    def pick(p: int) -> int:
        rank = (p * n + 99) // 100
        idx = min(max(rank - 1, 0), n - 1)
        return ordered[idx]

    return PercentileStats(
        count=n,
        min=ordered[0],
        p50=pick(50),
        p95=pick(95),
        p99=pick(99),
        max=ordered[-1],
        mean=sum(ordered) // n,
    )


def _merged_interval_union_us(intervals: list[tuple[int, int]]) -> int:
    if not intervals:
        return 0
    ordered = sorted(intervals)
    total = 0
    cur_start, cur_end = ordered[0]
    for s, e in ordered[1:]:
        if s <= cur_end:
            if e > cur_end:
                cur_end = e
        else:
            total += max(0, cur_end - cur_start)
            cur_start, cur_end = s, e
    total += max(0, cur_end - cur_start)
    return total


def analyze_boot_waterfall(
    spans: Sequence[BootSpan], top_n: int = 5
) -> BootWaterfallReport:
    """Identifies top-N critical-path bottlenecks and estimates deferral/parallel savings."""
    if not spans:
        return BootWaterfallReport(
            boot_start_us=0,
            first_desktop_pixels_us=0,
            total_boot_us=0,
            total_span_work_us=0,
            critical_path_work_us=0,
            critical_path_union_us=0,
            non_critical_before_desktop_us=0,
            potential_parallel_savings_us=0,
            potential_deferral_savings_us=0,
            potential_total_savings_us=0,
            meets_target_1500ms=True,
            top_bottlenecks=[],
            deferrable_services=[],
        )

    boot_start_us = min(s.start_us for s in spans)
    max_all_end_us = max(s.end_us for s in spans)
    crit_spans = [s for s in spans if s.critical_path]
    first_desktop_pixels_us = (
        max(s.end_us for s in crit_spans) if crit_spans else max_all_end_us
    )
    total_boot_us = max(0, first_desktop_pixels_us - boot_start_us)
    total_span_work_us = sum(s.duration_us for s in spans)
    critical_path_work_us = sum(s.duration_us for s in crit_spans)
    crit_intervals = [(s.start_us, s.end_us) for s in crit_spans if s.end_us > s.start_us]
    critical_path_union_us = _merged_interval_union_us(crit_intervals)
    crit_cores = {s.core_id for s in crit_spans}

    by_service: dict[int, ServiceBootCost] = {}
    for s in spans:
        dur = s.duration_us
        entry = by_service.get(s.service_id)
        if entry is None:
            phases = [0, 0, 0, 0]
            phases[s.phase] = dur
            by_service[s.service_id] = ServiceBootCost(
                service_id=s.service_id,
                total_us=dur,
                critical_us=dur if s.critical_path else 0,
                earliest_start_us=s.start_us,
                latest_end_us=s.end_us,
                span_count=1,
                on_critical_path=s.critical_path,
                phase_us=phases,
            )
        else:
            entry.total_us += dur
            if s.critical_path:
                entry.critical_us += dur
                entry.on_critical_path = True
            entry.earliest_start_us = min(entry.earliest_start_us, s.start_us)
            entry.latest_end_us = max(entry.latest_end_us, s.end_us)
            entry.span_count += 1
            entry.phase_us[s.phase] += dur

    non_critical_before_desktop_us = 0
    same_core_non_crit: list[tuple[int, int]] = []
    for s in spans:
        if not s.critical_path and s.start_us < first_desktop_pixels_us:
            clipped_end = min(s.end_us, first_desktop_pixels_us)
            clipped_dur = max(0, clipped_end - s.start_us)
            non_critical_before_desktop_us += clipped_dur
            if clipped_dur > 0 and s.core_id in crit_cores:
                same_core_non_crit.append((s.start_us, clipped_end))

    potential_deferral_savings_us = _merged_interval_union_us(same_core_non_crit)

    crit_services = [svc for svc in by_service.values() if svc.on_critical_path]
    crit_services.sort(key=lambda c: (-c.critical_us, -c.total_us, c.service_id))
    longest_critical_service_us = crit_services[0].critical_us if crit_services else 0

    deferrable_services = [
        svc
        for svc in by_service.values()
        if not svc.on_critical_path and svc.earliest_start_us < first_desktop_pixels_us
    ]
    deferrable_services.sort(key=lambda c: (-c.total_us, c.service_id))

    potential_parallel_savings_us = max(
        0, critical_path_union_us - longest_critical_service_us
    )
    max_possible_savings = max(0, total_boot_us - longest_critical_service_us)
    potential_total_savings_us = min(
        potential_parallel_savings_us + potential_deferral_savings_us,
        max_possible_savings,
    )

    return BootWaterfallReport(
        boot_start_us=boot_start_us,
        first_desktop_pixels_us=first_desktop_pixels_us,
        total_boot_us=total_boot_us,
        total_span_work_us=total_span_work_us,
        critical_path_work_us=critical_path_work_us,
        critical_path_union_us=critical_path_union_us,
        non_critical_before_desktop_us=non_critical_before_desktop_us,
        potential_parallel_savings_us=potential_parallel_savings_us,
        potential_deferral_savings_us=potential_deferral_savings_us,
        potential_total_savings_us=potential_total_savings_us,
        meets_target_1500ms=total_boot_us <= TARGET_BOOT_US,
        top_bottlenecks=crit_services[:top_n],
        deferrable_services=deferrable_services,
    )


def encode_sxpt(trace: TraceData) -> bytes:
    """Encodes a TraceData object into SXPT v1 binary format with IEEE CRC32."""
    total_events = (
        len(trace.boot_spans) + len(trace.ipc_samples) + len(trace.frame_samples)
    )
    chunks = [
        struct.pack(
            SXPT_HEADER_FMT,
            SXPT_MAGIC,
            SXPT_VERSION,
            SXPT_FLAG_CRC32,
            total_events,
            trace.dropped_count,
            0,
        )
    ]
    for s in trace.boot_spans:
        chunks.append(b"\x01")
        chunks.append(
            struct.pack(
                BOOT_RECORD_FMT,
                s.service_id,
                s.phase,
                1 if s.critical_path else 0,
                s.core_id,
                s.start_us,
                s.end_us,
            )
        )
    for s in trace.ipc_samples:
        chunks.append(b"\x02")
        chunks.append(
            struct.pack(
                IPC_RECORD_FMT,
                s.src_pd,
                s.dst_pd,
                s.op_code,
                1 if s.fast_path else 0,
                s.latency_ns,
            )
        )
    for s in trace.frame_samples:
        chunks.append(b"\x03")
        chunks.append(
            struct.pack(
                FRAME_RECORD_FMT,
                s.frame_seq,
                s.cpu_build_us,
                s.upload_us,
                s.gpu_exec_us,
                s.flip_wait_us,
                1 if s.direct_scanout else 0,
            )
        )
    body = b"".join(chunks)
    crc = zlib.crc32(body) & 0xFFFFFFFF
    return body + struct.pack(SXPT_TRAILER_FMT, crc)


def parse_sxpt(data: bytes) -> TraceData:
    """Decodes and CRC32-verifies an SXPT v1 binary trace."""
    if len(data) < SXPT_HEADER_LEN + SXPT_TRAILER_LEN:
        raise SxptFormatError("trace too short for SXPT header + CRC32 trailer")

    magic, version, flags, event_count, dropped_count, _reserved = struct.unpack_from(
        SXPT_HEADER_FMT, data, 0
    )
    if magic != SXPT_MAGIC:
        raise SxptFormatError(f"bad SXPT magic: {magic!r}")
    if version != SXPT_VERSION:
        raise SxptFormatError(f"unsupported SXPT version: {version}")

    body_end = len(data) - SXPT_TRAILER_LEN
    if flags & SXPT_FLAG_CRC32:
        (expected_crc,) = struct.unpack_from(SXPT_TRAILER_FMT, data, body_end)
        actual_crc = zlib.crc32(data[:body_end]) & 0xFFFFFFFF
        if expected_crc != actual_crc:
            raise SxptFormatError(
                f"CRC32 mismatch: expected 0x{expected_crc:08x}, got 0x{actual_crc:08x}"
            )

    trace = TraceData(dropped_count=dropped_count)
    cursor = SXPT_HEADER_LEN
    boot_size = struct.calcsize(BOOT_RECORD_FMT)
    ipc_size = struct.calcsize(IPC_RECORD_FMT)
    frame_size = struct.calcsize(FRAME_RECORD_FMT)

    for _ in range(event_count):
        if cursor >= body_end:
            raise SxptFormatError("truncated SXPT record stream")
        tag = data[cursor]
        cursor += 1
        if tag == 1:
            if cursor + boot_size > body_end:
                raise SxptFormatError("truncated BootSpan record")
            svc, phase, crit, core, start_us, end_us = struct.unpack_from(
                BOOT_RECORD_FMT, data, cursor
            )
            cursor += boot_size
            phase_name(phase)  # validate range
            trace.boot_spans.append(
                BootSpan(svc, phase, start_us, end_us, core, bool(crit))
            )
        elif tag == 2:
            if cursor + ipc_size > body_end:
                raise SxptFormatError("truncated IpcSample record")
            src_pd, dst_pd, op_code, fast, latency_ns = struct.unpack_from(
                IPC_RECORD_FMT, data, cursor
            )
            cursor += ipc_size
            trace.ipc_samples.append(
                IpcSample(src_pd, dst_pd, op_code, latency_ns, bool(fast))
            )
        elif tag == 3:
            if cursor + frame_size > body_end:
                raise SxptFormatError("truncated FrameSample record")
            seq, cpu_u, up_u, gpu_u, flip_u, direct = struct.unpack_from(
                FRAME_RECORD_FMT, data, cursor
            )
            cursor += frame_size
            trace.frame_samples.append(
                FrameSample(seq, cpu_u, up_u, gpu_u, flip_u, bool(direct))
            )
        else:
            raise SxptFormatError(f"unknown SXPT event tag: {tag}")

    if cursor != body_end:
        raise SxptFormatError(f"unexpected trailing bytes: {body_end - cursor}")
    return trace


def parse_json_trace(payload: str | dict[str, Any]) -> TraceData:
    """Parses a JSON trace dump into TraceData."""
    obj = json.loads(payload) if isinstance(payload, str) else payload
    trace = TraceData(dropped_count=int(obj.get("dropped_count", 0)))

    for raw in obj.get("boot_spans", []):
        phase_raw = raw["phase"]
        if isinstance(phase_raw, str):
            if phase_raw not in BOOT_PHASE_BY_NAME:
                raise ValueError(f"unknown boot phase name: {phase_raw}")
            phase_val = BOOT_PHASE_BY_NAME[phase_raw]
        else:
            phase_val = int(phase_raw)
            phase_name(phase_val)
        trace.boot_spans.append(
            BootSpan(
                service_id=int(raw["service_id"]),
                phase=phase_val,
                start_us=int(raw["start_us"]),
                end_us=int(raw["end_us"]),
                core_id=int(raw.get("core_id", 0)),
                critical_path=bool(raw.get("critical_path", False)),
            )
        )

    for raw in obj.get("ipc_samples", []):
        trace.ipc_samples.append(
            IpcSample(
                src_pd=int(raw["src_pd"]),
                dst_pd=int(raw["dst_pd"]),
                op_code=int(raw["op_code"]),
                latency_ns=int(raw["latency_ns"]),
                fast_path=bool(raw.get("fast_path", False)),
            )
        )

    for raw in obj.get("frame_samples", []):
        trace.frame_samples.append(
            FrameSample(
                frame_seq=int(raw["frame_seq"]),
                cpu_build_us=int(raw["cpu_build_us"]),
                upload_us=int(raw["upload_us"]),
                gpu_exec_us=int(raw["gpu_exec_us"]),
                flip_wait_us=int(raw["flip_wait_us"]),
                direct_scanout=bool(raw.get("direct_scanout", False)),
            )
        )

    return trace


def load_trace(path: Path) -> TraceData:
    """Auto-detects SXPT v1 binary vs JSON trace file."""
    raw = path.read_bytes()
    if raw[:4] == SXPT_MAGIC:
        return parse_sxpt(raw)
    return parse_json_trace(raw.decode("utf-8"))


def emit_folded_flamegraph(trace: TraceData) -> str:
    """Emits `flamegraph.pl` / `inferno` folded stack lines."""
    stacks: dict[str, int] = {}

    def add(stack: str, weight: int) -> None:
        if weight > 0:
            stacks[stack] = stacks.get(stack, 0) + weight

    for s in trace.boot_spans:
        lane = "critical" if s.critical_path else "deferred"
        key = f"boot;{lane};{service_name(s.service_id)};{phase_name(s.phase)}"
        add(key, s.duration_us)

    for s in trace.ipc_samples:
        mode = "fast" if s.fast_path else "slow"
        key = f"ipc;{mode};pd{s.src_pd}->pd{s.dst_pd};op{s.op_code}"
        add(key, s.latency_ns)

    for s in trace.frame_samples:
        mode = "direct" if s.direct_scanout else "composited"
        add(f"frame;{mode};cpu_build", s.cpu_build_us)
        add(f"frame;{mode};upload", s.upload_us)
        add(f"frame;{mode};gpu_exec", s.gpu_exec_us)
        add(f"frame;{mode};flip_wait", s.flip_wait_us)

    return "\n".join(f"{stack} {weight}" for stack, weight in sorted(stacks.items()))


def _render_ascii_bar(
    start_us: int,
    end_us: int,
    origin_us: int,
    span_us: int,
    width: int,
    fill_char: str,
) -> str:
    if span_us <= 0 or width <= 0:
        return " " * max(width, 0)
    rel_start = max(0, start_us - origin_us)
    rel_end = max(rel_start, end_us - origin_us)
    col_start = min(width - 1, (rel_start * width) // span_us)
    col_end = min(width, max(col_start + 1, (rel_end * width + span_us - 1) // span_us))
    chars = [" "] * width
    for i in range(col_start, col_end):
        chars[i] = fill_char
    return "".join(chars)


def _fmt_ms(us: int) -> str:
    return f"{us / 1000.0:.2f} ms"


def emit_markdown_report(
    trace: TraceData, top_n: int = 5, bar_width: int = 40
) -> str:
    """Renders an ASCII/Markdown Boot Waterfall, IPC, and Frame-Budget report."""
    lines: list[str] = ["# SexOS `sex-perf` Trace Report", ""]
    if trace.dropped_count:
        lines.append(
            f"> Warning: ring buffer dropped **{trace.dropped_count}** oldest event(s)."
        )
        lines.append("")

    # 1. Boot Waterfall & Critical-Path Bottlenecks
    boot = analyze_boot_waterfall(trace.boot_spans, top_n=top_n)
    lines.append("## 1. Boot Waterfall & Critical-Path Bottlenecks")
    lines.append("")
    if not trace.boot_spans:
        lines.append("_No boot spans recorded._")
        lines.append("")
    else:
        status = "PASS" if boot.meets_target_1500ms else "OVER TARGET"
        projected_us = max(0, boot.total_boot_us - boot.potential_total_savings_us)
        lines.append(
            f"- **First desktop pixels:** `{_fmt_ms(boot.total_boot_us)}` "
            f"(target `< 1,500.00 ms`, x17 baseline `5,207.00 ms`) -> **{status}**"
        )
        lines.append(
            f"- **Critical-path union:** `{_fmt_ms(boot.critical_path_union_us)}` "
            f"| **Non-critical pre-desktop work:** `{_fmt_ms(boot.non_critical_before_desktop_us)}`"
        )
        lines.append(
            f"- **Estimated savings:** parallelization `{_fmt_ms(boot.potential_parallel_savings_us)}` "
            f"+ deferral `{_fmt_ms(boot.potential_deferral_savings_us)}` "
            f"= **`{_fmt_ms(boot.potential_total_savings_us)}`** "
            f"(projected boot: `{_fmt_ms(projected_us)}`)"
        )
        lines.append("")

        # ASCII Waterfall
        max_end = max(s.end_us for s in trace.boot_spans)
        timeline_span = max(1, max_end - boot.boot_start_us)
        lines.append("```text")
        lines.append(
            f"{'Service':<14} {'Phase':<12} {'Core':>4} {'Dur(ms)':>8} |{'Timeline (#=crit .=non-crit)':<{bar_width}}|"
        )
        lines.append("-" * (44 + bar_width))
        for s in sorted(trace.boot_spans, key=lambda x: (x.start_us, x.end_us)):
            ch = "#" if s.critical_path else "."
            bar = _render_ascii_bar(
                s.start_us, s.end_us, boot.boot_start_us, timeline_span, bar_width, ch
            )
            lines.append(
                f"{service_name(s.service_id):<14} {phase_name(s.phase):<12} "
                f"c{s.core_id:<3} {s.duration_us / 1000.0:>8.2f} |{bar}|"
            )
        lines.append("```")
        lines.append("")

        # Top-N Critical Bottlenecks table
        if boot.top_bottlenecks:
            lines.append(f"### Top {len(boot.top_bottlenecks)} Critical-Path Bottlenecks")
            lines.append("")
            lines.append(
                "| Rank | Service | Critical (ms) | Init | Probe | FirmwareLoad | Ready |"
            )
            lines.append("|---:|---|---:|---:|---:|---:|---:|")
            for idx, svc in enumerate(boot.top_bottlenecks, start=1):
                lines.append(
                    f"| {idx} | `{service_name(svc.service_id)}` | "
                    f"{svc.critical_us / 1000.0:.2f} | "
                    f"{svc.phase_us[0] / 1000.0:.2f} | "
                    f"{svc.phase_us[1] / 1000.0:.2f} | "
                    f"{svc.phase_us[2] / 1000.0:.2f} | "
                    f"{svc.phase_us[3] / 1000.0:.2f} |"
                )
            lines.append("")

    # 2. IPC Latency Summary
    lines.append("## 2. IPC Latency Summary")
    lines.append("")
    if not trace.ipc_samples:
        lines.append("_No IPC samples recorded._")
        lines.append("")
    else:
        ipc_stats = compute_percentiles([s.latency_ns for s in trace.ipc_samples])
        assert ipc_stats is not None
        fast_count = sum(1 for s in trace.ipc_samples if s.fast_path)
        within_400 = sum(1 for s in trace.ipc_samples if s.latency_ns <= TARGET_IPC_NS_MAX)
        ipc_status = "PASS" if ipc_stats.p50 <= TARGET_IPC_NS_MAX else "OVER TARGET"
        lines.append(
            f"- **Samples:** `{ipc_stats.count}` | **Fast-path:** `{fast_count}/{ipc_stats.count}` "
            f"| **<= 400 ns:** `{within_400}/{ipc_stats.count}` -> **{ipc_status}**"
        )
        lines.append(
            f"- **Percentiles (ns):** `p50={ipc_stats.p50}` | `p95={ipc_stats.p95}` "
            f"| `p99={ipc_stats.p99}` | `max={ipc_stats.max}` | `mean={ipc_stats.mean}` "
            f"(target `200-400 ns`, x17 baseline `{BASELINE_X17_IPC_NS} ns`)"
        )
        lines.append("")

    # 3. Frame-Budget Breakdown vs 360 Hz & 4K60 HDMI
    lines.append("## 3. Frame-Budget Breakdown (360 Hz vs 4K60 HDMI)")
    lines.append("")
    if not trace.frame_samples:
        lines.append("_No frame samples recorded._")
        lines.append("")
    else:
        n = len(trace.frame_samples)
        totals = [s.total_us for s in trace.frame_samples]
        fstats = compute_percentiles(totals)
        assert fstats is not None
        cpu_mean = sum(s.cpu_build_us for s in trace.frame_samples) // n
        upload_mean = sum(s.upload_us for s in trace.frame_samples) // n
        gpu_mean = sum(s.gpu_exec_us for s in trace.frame_samples) // n
        flip_mean = sum(s.flip_wait_us for s in trace.frame_samples) // n
        direct_cnt = sum(1 for s in trace.frame_samples if s.direct_scanout)
        ok_360 = sum(1 for s in trace.frame_samples if s.meets_360hz)
        ok_4k60 = sum(1 for s in trace.frame_samples if s.meets_4k60)

        headroom_360 = TARGET_FRAME_360HZ_US - fstats.p99
        headroom_4k60 = TARGET_FRAME_4K60_US - fstats.p99

        lines.append(
            f"- **Frames:** `{n}` | **Direct scanout:** `{direct_cnt}/{n}` "
            f"| **Totals (us):** `p50={fstats.p50}` `p95={fstats.p95}` "
            f"`p99={fstats.p99}` `max={fstats.max}` `mean={fstats.mean}`"
        )
        lines.append("")
        lines.append("| Stage | Mean (us) |")
        lines.append("|---|---:|")
        lines.append(f"| `cpu_build` | {cpu_mean} |")
        lines.append(f"| `upload` | {upload_mean} |")
        lines.append(f"| `gpu_exec` | {gpu_mean} |")
        lines.append(f"| `flip_wait` | {flip_mean} |")
        lines.append("")
        lines.append("| Target | Budget (us) | Within Budget | p99 Margin (us) | Status |")
        lines.append("|---|---:|---:|---:|---|")
        lines.append(
            f"| 360 Hz Panel | {TARGET_FRAME_360HZ_US:,} | {ok_360}/{n} | "
            f"{headroom_360:+,} | {'PASS' if headroom_360 >= 0 else 'MISS'} |"
        )
        lines.append(
            f"| 4K60 HDMI | {TARGET_FRAME_4K60_US:,} | {ok_4k60}/{n} | "
            f"{headroom_4k60:+,} | {'PASS' if headroom_4k60 >= 0 else 'MISS'} |"
        )
        lines.append("")

    return "\n".join(lines)


def build_json_summary(trace: TraceData, top_n: int = 5) -> dict[str, Any]:
    boot = analyze_boot_waterfall(trace.boot_spans, top_n=top_n)
    ipc = compute_percentiles([s.latency_ns for s in trace.ipc_samples])
    frames = compute_percentiles([s.total_us for s in trace.frame_samples])
    return {
        "dropped_count": trace.dropped_count,
        "boot": {
            "total_boot_us": boot.total_boot_us,
            "meets_target_1500ms": boot.meets_target_1500ms,
            "potential_parallel_savings_us": boot.potential_parallel_savings_us,
            "potential_deferral_savings_us": boot.potential_deferral_savings_us,
            "potential_total_savings_us": boot.potential_total_savings_us,
            "top_bottlenecks": [
                {
                    "service_id": c.service_id,
                    "service": service_name(c.service_id),
                    "critical_us": c.critical_us,
                    "phase_us": c.phase_us,
                }
                for c in boot.top_bottlenecks
            ],
        },
        "ipc_ns": ipc.__dict__ if ipc else None,
        "frame_us": frames.__dict__ if frames else None,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analyze SexOS SXPT v1 binary or JSON performance traces."
    )
    parser.add_argument("--input", required=True, type=Path, help="Input .sxpt or .json trace")
    parser.add_argument(
        "--format",
        choices=("markdown", "flamegraph", "json"),
        default="markdown",
        help="Output format (default: markdown)",
    )
    parser.add_argument("--top", type=int, default=5, help="Top-N boot bottlenecks (default: 5)")
    parser.add_argument("--output", type=Path, default=None, help="Optional output file path")
    args = parser.parse_args(argv)

    trace = load_trace(args.input)
    if args.format == "markdown":
        rendered = emit_markdown_report(trace, top_n=args.top)
    elif args.format == "flamegraph":
        rendered = emit_folded_flamegraph(trace)
    else:
        rendered = json.dumps(build_json_summary(trace, top_n=args.top), indent=2)

    if args.output is not None:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        sys.stdout.write(rendered + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
