#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""SexOS vs Linux Automated Benchmark Suite & Comparator.

Zero-dependency Python 3 microbenchmark runner and side-by-side comparator.

Usage:
  # Run standardized microbenchmarks on this Linux/macOS host:
  python3 scripts/bench_vs_linux.py --run-host --out-json linux.json

  # Compare live SexOS x17 tether logs against host (or a saved Linux JSON):
  python3 scripts/bench_vs_linux.py --tether-dir logs --linux linux.json --out-md report.md

  # Compare a saved SexOS report (JSON or serial/tether log with [sexbench.result] lines):
  python3 scripts/bench_vs_linux.py --sexos sexos.log --linux linux.json --out-md report.md --out-json report.json

  # Fast (<3s) CI self-test verifying all host microbenchmarks, parsers, and comparator math:
  python3 scripts/bench_vs_linux.py --self-test
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import mmap
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]

# Canonical benchmark catalog:
# key -> (label, unit, lower_is_better, sexos_aliases)
BENCHMARK_SPECS: Dict[str, Tuple[str, str, bool, Tuple[str, ...]]] = {
    "syscall_getpid_ns": (
        "Syscall round-trip (getpid/get_ticks)",
        "ns",
        True,
        ("syscall_ticks_ns", "null_syscall_ns", "syscall_getpid_ns"),
    ),
    "ipc_pipe_rt_ns": (
        "IPC round-trip (pipe / PDX)",
        "ns",
        True,
        ("ipc_roundtrip_ns", "ipc_pipe_rt_ns"),
    ),
    "mem_alloc_4k_ns": (
        "4 KiB page alloc/touch/free",
        "ns",
        True,
        ("mem_alloc_4k_ns",),
    ),
    "memcpy_1m_mb_s": (
        "1 MiB sequential memcpy",
        "MB/s",
        False,
        ("memcpy_1m_mb_s",),
    ),
    "seq_read_mb_s": (
        "Sequential file read",
        "MB/s",
        False,
        ("fs_seq_read_mb_s", "seq_read_mb_s", "disk_read_mib_s"),
    ),
    "fs_stat_us": (
        "Filesystem stat latency",
        "us",
        True,
        ("fs_stat_us",),
    ),
    "rand_4k_iops": (
        "Random 4 KiB read IOPS",
        "IOPS",
        False,
        ("rand_4k_iops",),
    ),
    "sha256_mb_s": (
        "SHA-256 throughput",
        "MB/s",
        False,
        ("sha256_mb_s",),
    ),
    "alpha_blend_1080p_us": (
        "1080p ARGB alpha blend",
        "us",
        True,
        ("alpha_blend_1080p_us",),
    ),
    "process_spawn_ms": (
        "Process spawn + exit",
        "ms",
        True,
        ("process_spawn_ms",),
    ),
}

_ALPHA_BLEND_C = r"""
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <time.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

int main(int argc, char **argv) {
    int frames = (argc > 1) ? atoi(argv[1]) : 4;
    if (frames < 1) frames = 1;
    const size_t n = 1920ULL * 1080ULL;
    uint32_t *dst = (uint32_t *)malloc(n * sizeof(uint32_t));
    uint32_t *src = (uint32_t *)malloc(n * sizeof(uint32_t));
    if (!dst || !src) return 1;
    for (size_t i = 0; i < n; i++) {
        dst[i] = 0xFF203040u;
        src[i] = 0x80C09060u;
    }
    uint64_t t0 = now_ns();
    for (int f = 0; f < frames; f++) {
        for (size_t i = 0; i < n; i++) {
            uint32_t s = src[i];
            uint32_t d = dst[i];
            uint32_t sa = s >> 24;
            uint32_t inv = 255u - sa;
            uint32_t r = (((s >> 16) & 0xFFu) * sa + ((d >> 16) & 0xFFu) * inv + 128u) >> 8;
            uint32_t g = (((s >> 8) & 0xFFu) * sa + ((d >> 8) & 0xFFu) * inv + 128u) >> 8;
            uint32_t b = ((s & 0xFFu) * sa + (d & 0xFFu) * inv + 128u) >> 8;
            dst[i] = 0xFF000000u | (r << 16) | (g << 8) | b;
        }
    }
    uint64_t dt = now_ns() - t0;
    volatile uint32_t sink = dst[n - 1];
    (void)sink;
    double us = (double)dt / 1000.0 / (double)frames;
    printf("%.2f\n", us);
    free(dst);
    free(src);
    return 0;
}
"""


# ---------------------------------------------------------------------------
# Host (Linux / macOS) Microbenchmarks
# ---------------------------------------------------------------------------

def bench_syscall_getpid_ns(iters: int) -> float:
    """Measure kernel syscall round-trip via os.getppid() (uncached in libc)."""
    getppid = os.getppid
    # Warm up
    for _ in range(min(500, iters)):
        getppid()
    t0 = time.perf_counter_ns()
    for _ in range(iters):
        getppid()
    dt = time.perf_counter_ns() - t0
    return round(dt / max(iters, 1), 2)


def bench_ipc_pipe_rt_ns(iters: int) -> float:
    """Measure cross-process bidirectional pipe ping-pong latency."""
    p2c_r, p2c_w = os.pipe()
    c2p_r, c2p_w = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(p2c_w)
        os.close(c2p_r)
        try:
            for _ in range(iters):
                b = os.read(p2c_r, 1)
                if not b:
                    break
                os.write(c2p_w, b)
        finally:
            os.close(p2c_r)
            os.close(c2p_w)
            os._exit(0)
    else:
        os.close(p2c_r)
        os.close(c2p_w)
        try:
            t0 = time.perf_counter_ns()
            for _ in range(iters):
                os.write(p2c_w, b"x")
                os.read(c2p_r, 1)
            dt = time.perf_counter_ns() - t0
        finally:
            os.close(p2c_w)
            os.close(c2p_r)
            os.waitpid(pid, 0)
        return round(dt / max(iters, 1), 2)


def bench_mem_alloc_4k_ns(iters: int) -> float:
    """Measure 4 KiB anonymous page mmap + touch + munmap latency."""
    t0 = time.perf_counter_ns()
    for i in range(iters):
        m = mmap.mmap(-1, 4096)
        m[0] = i & 0xFF
        m[4095] = (i >> 4) & 0xFF
        m.close()
    dt = time.perf_counter_ns() - t0
    return round(dt / max(iters, 1), 2)


def bench_memcpy_1m_mb_s(iters: int) -> float:
    """Measure 1 MiB sequential memory copy bandwidth."""
    size = 1024 * 1024
    src = bytearray(b"\x5a" * size)
    dst = bytearray(size)
    t0 = time.perf_counter_ns()
    for i in range(iters):
        src[0] = i & 0xFF
        dst[:] = src
    dt = max(time.perf_counter_ns() - t0, 1)
    total_bytes = iters * size
    return round((total_bytes / 1e6) / (dt / 1e9), 2)


def bench_fs_metrics(tmp_dir: Path, file_mb: int, rand_ops: int, stat_ops: int) -> Tuple[float, float, float]:
    """Measure sequential file read (MB/s), random 4 KiB read IOPS, and stat latency (us)."""
    path = tmp_dir / "bench_io.bin"
    chunk = os.urandom(1024 * 1024)
    total_bytes = file_mb * 1024 * 1024
    with path.open("wb") as f:
        for _ in range(file_mb):
            f.write(chunk)
        f.flush()
        os.fsync(f.fileno())

    # Sequential read
    t0 = time.perf_counter_ns()
    read_bytes = 0
    with path.open("rb") as f:
        while True:
            buf = f.read(1024 * 1024)
            if not buf:
                break
            read_bytes += len(buf)
    dt_seq = max(time.perf_counter_ns() - t0, 1)
    seq_read_mb_s = round((read_bytes / 1e6) / (dt_seq / 1e9), 2)

    # Random 4 KiB pread IOPS
    fd = os.open(str(path), os.O_RDONLY)
    try:
        max_block = max((total_bytes // 4096) - 1, 1)
        rng = random.Random(0x5E405)
        offsets = [rng.randint(0, max_block) * 4096 for _ in range(rand_ops)]
        t0 = time.perf_counter_ns()
        for off in offsets:
            os.pread(fd, 4096, off)
        dt_rand = max(time.perf_counter_ns() - t0, 1)
        rand_4k_iops = round(rand_ops / (dt_rand / 1e9), 2)
    finally:
        os.close(fd)

    # Stat latency
    path_str = str(path)
    t0 = time.perf_counter_ns()
    for _ in range(stat_ops):
        os.stat(path_str)
    dt_stat = time.perf_counter_ns() - t0
    fs_stat_us = round((dt_stat / 1000.0) / max(stat_ops, 1), 2)

    path.unlink(missing_ok=True)
    return seq_read_mb_s, rand_4k_iops, fs_stat_us


def bench_sha256_mb_s(size_mb: int) -> float:
    """Measure SHA-256 hashing throughput in MB/s."""
    block = b"\xA5" * (1024 * 1024)
    t0 = time.perf_counter_ns()
    h = hashlib.sha256()
    for _ in range(size_mb):
        h.update(block)
    _ = h.digest()
    dt = max(time.perf_counter_ns() - t0, 1)
    return round((size_mb * 1024 * 1024 / 1e6) / (dt / 1e9), 2)


def bench_alpha_blend_1080p_us(tmp_dir: Path, frames: int) -> float:
    """Measure 1920x1080 ARGB Porter-Duff src-over alpha-blend latency (us)."""
    cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
    if cc:
        c_src = tmp_dir / "alpha_blend.c"
        exe = tmp_dir / "alpha_blend"
        c_src.write_text(_ALPHA_BLEND_C)
        res = subprocess.run(
            [cc, "-O2", str(c_src), "-o", str(exe)],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0:
            run = subprocess.run([str(exe), str(frames)], capture_output=True, text=True)
            if run.returncode == 0:
                try:
                    return round(float(run.stdout.strip()), 2)
                except ValueError:
                    pass

    # Pure-Python fallback: measure a 1/64 slice and scale linearly so it stays fast
    slice_pixels = (1920 * 1080) // 64
    dst = [0xFF203040] * slice_pixels
    src = 0x80C09060
    sa = src >> 24
    inv = 255 - sa
    sr, sg, sb = (src >> 16) & 0xFF, (src >> 8) & 0xFF, src & 0xFF
    t0 = time.perf_counter_ns()
    for i in range(slice_pixels):
        d = dst[i]
        r = (sr * sa + ((d >> 16) & 0xFF) * inv + 128) >> 8
        g = (sg * sa + ((d >> 8) & 0xFF) * inv + 128) >> 8
        b = (sb * sa + (d & 0xFF) * inv + 128) >> 8
        dst[i] = 0xFF000000 | (r << 16) | (g << 8) | b
    dt_ns = time.perf_counter_ns() - t0
    return round((dt_ns * 64) / 1000.0, 2)


def bench_process_spawn_ms(iters: int) -> float:
    """Measure process spawn + exit round-trip latency in milliseconds."""
    true_bin = shutil.which("true") or "/usr/bin/true"
    cmd = [true_bin] if Path(true_bin).exists() else [sys.executable, "-c", "pass"]
    # Warm up
    subprocess.run(cmd, check=True)
    t0 = time.perf_counter_ns()
    for _ in range(iters):
        subprocess.run(cmd, check=True)
    dt = time.perf_counter_ns() - t0
    return round((dt / 1e6) / max(iters, 1), 3)


def run_host_benchmarks(fast: bool = False) -> Dict[str, Any]:
    """Execute the full standardized host benchmark suite and return a structured report."""
    with tempfile.TemporaryDirectory(prefix="sexbench_host_") as td:
        tmp_dir = Path(td)
        if fast:
            sys_iters = 5_000
            ipc_iters = 500
            alloc_iters = 256
            memcpy_iters = 16
            file_mb = 4
            rand_ops = 500
            stat_ops = 500
            sha_mb = 8
            blend_frames = 2
            spawn_iters = 10
        else:
            sys_iters = 100_000
            ipc_iters = 5_000
            alloc_iters = 2_048
            memcpy_iters = 64
            file_mb = 32
            rand_ops = 4_000
            stat_ops = 2_000
            sha_mb = 64
            blend_frames = 6
            spawn_iters = 50

        seq_read_mb_s, rand_4k_iops, fs_stat_us = bench_fs_metrics(
            tmp_dir, file_mb=file_mb, rand_ops=rand_ops, stat_ops=stat_ops
        )
        metrics: Dict[str, float] = {
            "syscall_getpid_ns": bench_syscall_getpid_ns(sys_iters),
            "ipc_pipe_rt_ns": bench_ipc_pipe_rt_ns(ipc_iters),
            "mem_alloc_4k_ns": bench_mem_alloc_4k_ns(alloc_iters),
            "memcpy_1m_mb_s": bench_memcpy_1m_mb_s(memcpy_iters),
            "seq_read_mb_s": seq_read_mb_s,
            "fs_stat_us": fs_stat_us,
            "rand_4k_iops": rand_4k_iops,
            "sha256_mb_s": bench_sha256_mb_s(sha_mb),
            "alpha_blend_1080p_us": bench_alpha_blend_1080p_us(tmp_dir, blend_frames),
            "process_spawn_ms": bench_process_spawn_ms(spawn_iters),
        }

    return {
        "os": platform.system().lower(),
        "release": platform.release(),
        "machine": platform.machine(),
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "mode": "fast" if fast else "full",
        "metrics": metrics,
    }


# ---------------------------------------------------------------------------
# SexOS Result Ingestion (JSON report, serial/tether log, or live tether)
# ---------------------------------------------------------------------------

_SEXBENCH_RESULT_RE = re.compile(r"\[sexbench\.result\]\s*(\{.*\})")
_SEXBENCH_SUMMARY_RE = re.compile(r"\[sexbench\.summary\]\s*(\{.*\})")


def parse_sexos_text(text: str) -> Dict[str, Any]:
    """Parse SexOS benchmark results from JSON text or serial/tether logs."""
    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            doc = json.loads(stripped)
            if isinstance(doc, dict):
                if "metrics" in doc and isinstance(doc["metrics"], dict):
                    return {
                        "os": doc.get("os", "sexos"),
                        "source": doc.get("source", "json"),
                        "metrics": {k: float(v) for k, v in doc["metrics"].items() if isinstance(v, (int, float))},
                    }
                # Flat JSON mapping metric -> value
                flat = {k: float(v) for k, v in doc.items() if isinstance(v, (int, float))}
                if flat:
                    return {"os": "sexos", "source": "json", "metrics": flat}
        except json.JSONDecodeError:
            pass

    metrics: Dict[str, float] = {}
    meta: Dict[str, Any] = {"os": "sexos", "source": "log"}

    for line in text.splitlines():
        m_res = _SEXBENCH_RESULT_RE.search(line)
        if m_res:
            try:
                obj = json.loads(m_res.group(1))
                name = obj.get("metric")
                val = obj.get("value")
                if isinstance(name, str) and isinstance(val, (int, float)):
                    metrics[name] = float(val)
            except json.JSONDecodeError:
                continue
        m_sum = _SEXBENCH_SUMMARY_RE.search(line)
        if m_sum:
            try:
                obj = json.loads(m_sum.group(1))
                if "tsc_khz" in obj:
                    meta["tsc_khz"] = obj["tsc_khz"]
                if isinstance(obj.get("metrics"), dict):
                    for k, v in obj["metrics"].items():
                        if isinstance(v, (int, float)) and k not in metrics:
                            metrics[k] = float(v)
            except json.JSONDecodeError:
                continue

    meta["metrics"] = metrics
    return meta


def load_sexos_from_file(path: Path) -> Dict[str, Any]:
    data = parse_sexos_text(path.read_text(encoding="utf-8", errors="replace"))
    data["source"] = str(path)
    return data


def find_tether_host_script(explicit: Optional[Path] = None) -> Optional[Path]:
    if explicit and explicit.exists():
        return explicit
    candidates = [
        ROOT / "sexwork" / "tether" / "tether_host.py",
        ROOT / "scripts" / "tether_host.py",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def load_sexos_from_tether(
    tether_dir: Path,
    tether_host: Optional[Path] = None,
    trigger: bool = False,
    wait_s: int = 30,
) -> Dict[str, Any]:
    """Ingest live SexOS results via tether_host.py --dir <logs> or its log directory."""
    script = find_tether_host_script(tether_host)
    if trigger and script is not None:
        cmd = [
            sys.executable,
            str(script),
            "--dir",
            str(tether_dir),
            "send",
            "run sexbench --once",
            "--wait",
            str(wait_s),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=wait_s + 30)
        parsed = parse_sexos_text(res.stdout)
        if parsed["metrics"]:
            parsed["source"] = f"tether:{tether_dir}"
            return parsed

    # Fall back to reading current.log or newest session-*.log in tether_dir
    if script is not None and not (tether_dir / "current.log").exists():
        tail = subprocess.run(
            [sys.executable, str(script), "--dir", str(tether_dir), "tail", "-n", "400"],
            capture_output=True,
            text=True,
        )
        if tail.returncode == 0:
            parsed = parse_sexos_text(tail.stdout)
            if parsed["metrics"]:
                parsed["source"] = f"tether-tail:{tether_dir}"
                return parsed

    current = tether_dir / "current.log"
    if current.exists():
        return load_sexos_from_file(current)
    logs = sorted(tether_dir.glob("session-*.log"))
    if logs:
        return load_sexos_from_file(logs[-1])
    raise FileNotFoundError(f"No tether logs found in {tether_dir}")


# ---------------------------------------------------------------------------
# Side-by-Side Comparison & Rendering (Markdown + JSON)
# ---------------------------------------------------------------------------

def format_speedup(sexos_val: float, linux_val: float, lower_is_better: bool) -> Tuple[Optional[float], str]:
    """Compute exact speedup ratio (>1.0 means SexOS is faster) and human label."""
    if sexos_val <= 0 or linux_val <= 0:
        return None, "n/a"
    ratio = (linux_val / sexos_val) if lower_is_better else (sexos_val / linux_val)
    if ratio >= 1.005:
        return round(ratio, 2), f"{ratio:.2f}× faster"
    if ratio <= 0.995:
        return round(ratio, 2), f"{1.0 / ratio:.2f}× slower"
    return 1.0, "1.00× (parity)"


def compare_reports(sexos_report: Dict[str, Any], linux_report: Dict[str, Any]) -> Dict[str, Any]:
    """Build a structured side-by-side comparison between SexOS and Linux/host metrics."""
    s_metrics: Dict[str, float] = sexos_report.get("metrics", {})
    l_metrics: Dict[str, float] = linux_report.get("metrics", {})
    rows: List[Dict[str, Any]] = []

    for key, (label, unit, lower_is_better, aliases) in BENCHMARK_SPECS.items():
        l_val = l_metrics.get(key)
        s_val = None
        s_key_used = None
        for alias in aliases:
            if alias in s_metrics:
                s_val = s_metrics[alias]
                s_key_used = alias
                break
        if l_val is None and s_val is None:
            continue
        ratio, verdict = (
            format_speedup(s_val, l_val, lower_is_better)
            if (s_val is not None and l_val is not None)
            else (None, "—")
        )
        rows.append(
            {
                "metric": key,
                "sexos_metric": s_key_used or key,
                "label": label,
                "unit": unit,
                "lower_is_better": lower_is_better,
                "sexos": s_val,
                "linux": l_val,
                "speedup_ratio": ratio,
                "verdict": verdict,
            }
        )

    return {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "sexos_meta": {k: v for k, v in sexos_report.items() if k != "metrics"},
        "linux_meta": {k: v for k, v in linux_report.items() if k != "metrics"},
        "rows": rows,
    }


def render_markdown(comparison: Dict[str, Any]) -> str:
    """Render a side-by-side SexOS vs Linux Markdown table."""
    lines = [
        "# SexOS vs Linux Benchmark Comparison",
        "",
        f"Generated: `{comparison['generated_utc']}`",
        "",
        "| Benchmark | Unit | Direction | SexOS | Linux / Host | SexOS vs Linux |",
        "| :--- | :---: | :---: | ---: | ---: | :---: |",
    ]
    for r in comparison["rows"]:
        direction = "lower ↓" if r["lower_is_better"] else "higher ↑"
        s_str = f"{r['sexos']:.2f}" if r["sexos"] is not None else "—"
        l_str = f"{r['linux']:.2f}" if r["linux"] is not None else "—"
        lines.append(
            f"| {r['label']} (`{r['metric']}`) | {r['unit']} | {direction} | {s_str} | {l_str} | **{r['verdict']}** |"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Fast (<3s) CI Self-Test
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    t0 = time.monotonic()
    host = run_host_benchmarks(fast=True)

    required_host_keys = [
        "ipc_pipe_rt_ns",
        "syscall_getpid_ns",
        "mem_alloc_4k_ns",
        "seq_read_mb_s",
        "rand_4k_iops",
        "sha256_mb_s",
        "alpha_blend_1080p_us",
        "process_spawn_ms",
    ]
    for k in required_host_keys:
        val = host["metrics"].get(k)
        assert isinstance(val, (int, float)) and val > 0, f"Invalid host metric {k}={val}"

    # Verify log parsing of [sexbench.result] + [sexbench.summary] lines
    synthetic_log = "\n".join(
        [
            '[sexbench.result] {"metric":"syscall_ticks_ns","value":120.00,"unit":"ns","ops":50000,"cycles_per_op":300,"lower_is_better":true}',
            '[sexbench.result] {"metric":"mem_alloc_4k_ns","value":450.00,"unit":"ns","ops":1024,"cycles_per_op":1125,"lower_is_better":true}',
            '[sexbench.result] {"metric":"memcpy_1m_mb_s","value":14200.00,"unit":"MB/s","ops":64,"cycles_per_op":180000,"lower_is_better":false}',
            '[sexbench.result] {"metric":"alpha_blend_1080p_us","value":1850.00,"unit":"us","ops":4,"cycles_per_op":4625000,"lower_is_better":true}',
            '[sexbench.result] {"metric":"sha256_mb_s","value":620.00,"unit":"MB/s","ops":8,"cycles_per_op":4000000,"lower_is_better":false}',
            '[sexbench.result] {"metric":"fs_seq_read_mb_s","value":2400.00,"unit":"MB/s","ops":1,"cycles_per_op":4160000,"lower_is_better":false}',
            '[sexbench.result] {"metric":"fs_stat_us","value":1.80,"unit":"us","ops":500,"cycles_per_op":4500,"lower_is_better":true}',
            '[sexbench.summary] {"os":"sexos","tsc_khz":2500000,"fs_ok":true,"metrics":{"syscall_ticks_ns":120.00}}',
        ]
    )
    parsed_log = parse_sexos_text(synthetic_log)
    assert len(parsed_log["metrics"]) == 7, f"Expected 7 parsed metrics, got {len(parsed_log['metrics'])}"
    assert parsed_log["metrics"]["syscall_ticks_ns"] == 120.0

    # Verify JSON report parsing
    parsed_json = parse_sexos_text(json.dumps({"os": "sexos", "metrics": {"syscall_ticks_ns": 100.0, "sha256_mb_s": 800.0}}))
    assert parsed_json["metrics"]["sha256_mb_s"] == 800.0

    # Verify exact speedup math
    r_fast, v_fast = format_speedup(100.0, 240.0, lower_is_better=True)
    assert r_fast == 2.4 and v_fast == "2.40× faster", (r_fast, v_fast)
    r_slow, v_slow = format_speedup(200.0, 100.0, lower_is_better=True)
    assert r_slow == 0.5 and v_slow == "2.00× slower", (r_slow, v_slow)
    r_hi, v_hi = format_speedup(2400.0, 1000.0, lower_is_better=False)
    assert r_hi == 2.4 and v_hi == "2.40× faster", (r_hi, v_hi)

    # Verify full comparison & rendering
    comp = compare_reports(parsed_log, host)
    md = render_markdown(comp)
    assert "| Benchmark |" in md and "syscall_getpid_ns" in md
    assert json.loads(json.dumps(comp))["rows"]

    elapsed = time.monotonic() - t0
    print(f"[bench_vs_linux] self-test PASS in {elapsed:.2f}s ({len(host['metrics'])} host metrics verified)")
    print(md)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(
        description="SexOS vs Linux automated microbenchmark runner & comparator."
    )
    p.add_argument("--self-test", action="store_true", help="Run fast (<3s) CI smoke verification")
    p.add_argument("--run-host", action="store_true", help="Run standardized microbenchmarks on this host")
    p.add_argument("--fast", action="store_true", help="Use reduced iteration counts for host benchmarks")
    p.add_argument("--linux", type=Path, help="Path to a saved Linux/host JSON benchmark report")
    p.add_argument("--sexos", type=Path, help="Path to a SexOS JSON report or serial/tether log")
    p.add_argument("--tether-dir", type=Path, help="Tether logs directory (for live x17 ingestion)")
    p.add_argument("--tether-host", type=Path, help="Optional explicit path to tether_host.py")
    p.add_argument("--trigger-sexbench", action="store_true", help="Send `run sexbench --once` over tether before parsing")
    p.add_argument("--out-md", type=Path, help="Write Markdown comparison table to this path")
    p.add_argument("--out-json", type=Path, help="Write JSON report/comparison to this path")
    args = p.parse_args(argv)

    if args.self_test:
        return run_self_test()

    linux_report: Optional[Dict[str, Any]] = None
    if args.linux:
        linux_report = json.loads(args.linux.read_text(encoding="utf-8"))
    elif args.run_host or (args.sexos is None and args.tether_dir is None):
        linux_report = run_host_benchmarks(fast=args.fast)

    sexos_report: Optional[Dict[str, Any]] = None
    if args.sexos:
        sexos_report = load_sexos_from_file(args.sexos)
    elif args.tether_dir:
        sexos_report = load_sexos_from_tether(
            args.tether_dir,
            tether_host=args.tether_host,
            trigger=args.trigger_sexbench,
        )

    if sexos_report is not None and linux_report is not None:
        comp = compare_reports(sexos_report, linux_report)
        md = render_markdown(comp)
        if args.out_md:
            args.out_md.write_text(md, encoding="utf-8")
        if args.out_json:
            args.out_json.write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")
        if not args.out_md:
            print(md)
        return 0

    single = sexos_report if sexos_report is not None else linux_report
    assert single is not None
    payload = json.dumps(single, indent=2) + "\n"
    if args.out_json:
        args.out_json.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
