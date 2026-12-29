#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Paired interleaved SOMA=OFF vs SOMA=ON A/B benchmark harness for x17.

Replays saved x17 Spindle logs (`--replay-json`) or drives a live tethered x17
(`--live-spindle`) in ABBA interleaved pairs (`OFF,ON` / `ON,OFF` alternating per
pair) to cancel linear thermal and drift bias, runs exact non-parametric paired
inference (two-sided exact Wilcoxon signed-rank test, exact binomial sign test,
and deterministic percentile bootstrap 95% CI), and evaluates hard kill gates
for Bets O1-O4.

Zero third-party dependencies (Python 3.11+ stdlib only).

Examples:
  python3 tools/bench/x17/soma_ab.py --replay-json run.json --out report.json --md report.md
  python3 tools/bench/x17/soma_ab.py --live-spindle --pairs 10 --out report.json --md report.md
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import random
import re
import statistics
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

DEFAULT_PAIRS = 10
DEFAULT_MIN_PAIRS = 6
DEFAULT_ALPHA = 0.05
DEFAULT_BOOTSTRAP_ITERS = 2000
DEFAULT_SEED = 0x504A0017

FORBID_PATTERNS = (
    re.compile(r"(?i)\bpanic\b"),
    re.compile(r"KERNEL PAGE FAULT"),
    re.compile(r"score boot unknown"),
    re.compile(r"score idle unknown"),
    re.compile(r"score launch name=\S+ (?:failed=|timeout_ms=)"),
)

# (key, label, unit, better)
METRICS: tuple[tuple[str, str, str, str], ...] = (
    ("boot_kernel_to_desktop_ms", "Boot (kernel->desktop)", "ms", "lower"),
    ("launch_jot_ms", "Launch jot", "ms", "lower"),
    ("null_sys_p50_tsc", "null_sys p50", "tsc", "lower"),
    ("sys_yield_p50_tsc", "sys_yield p50", "tsc", "lower"),
    ("ipc_pdx102_p50_tsc", "IPC pdx102 p50", "tsc", "lower"),
    ("frame_p50_ms", "Frame time p50", "ms", "lower"),
    ("frame_p99_ms", "Frame time p99", "ms", "lower"),
    ("idle_pct", "Cores idle", "%", "higher"),
    ("power_mw", "Battery power", "mW", "lower"),
    ("free_mib", "Free memory", "MiB", "higher"),
    ("zebra_tps", "Zebra throughput", "tok/s", "higher"),
    ("zebra_max_ctx_tokens", "Zebra max context", "tokens", "higher"),
)

# Optional gate-only metrics parsed from logs / replay JSON when present.
GATE_METRICS: tuple[tuple[str, str, str, str], ...] = (
    ("wasted_io_pct", "Prefetch wasted I/O", "%", "lower"),
    ("evals_accuracy_pct", "Evals accuracy", "%", "higher"),
)

ALL_METRICS = METRICS + GATE_METRICS
METRIC_BY_KEY = {m[0]: m for m in ALL_METRICS}

LIVE_COMMANDS_TEMPLATE: tuple[tuple[str, int], ...] = (
    ("score boot", 10),
    ("sweep sched", 20),
    ("sweep ipc", 20),
    ("score mem", 8),
    ("score idle", 15),
    ("hw display.frame.meter", 8),
    ("hw zebra.gpu", 8),
)


def _last_num(pattern: str, text: str, group: int = 1, cast=float) -> float | int | None:
    matches = re.findall(pattern, text, re.M)
    if not matches:
        return None
    raw = matches[-1]
    if isinstance(raw, tuple):
        raw = raw[group - 1]
    try:
        return cast(raw)
    except (TypeError, ValueError):
        return None


def detect_forbidden(text: str) -> list[str]:
    """Return list of matched panic/fault/error marker excerpts."""
    hits: list[str] = []
    for rx in FORBID_PATTERNS:
        for m in rx.finditer(text):
            excerpt = m.group(0).strip()
            if excerpt and excerpt not in hits:
                hits.append(excerpt)
    return hits


def parse_log(text: str) -> dict[str, float]:
    """Parse real SexOS x17 Spindle log lines into metric values."""
    out: dict[str, float] = {}

    boot = re.findall(
        r"score boot firmware_ms=\d+ kernel_to_desktop_ms=(\d+) desktop_ms=\d+",
        text,
    )
    if boot:
        out["boot_kernel_to_desktop_ms"] = float(boot[-1])

    launches_us = [int(v) / 1000.0 for v in re.findall(r"score launch name=jot us=(\d+)", text)]
    if launches_us:
        out["launch_jot_ms"] = float(statistics.median(launches_us))
    else:
        launches_ms = [float(v) for v in re.findall(r"score launch name=jot ms=(\d+(?:\.\d+)?)", text)]
        if launches_ms:
            out["launch_jot_ms"] = float(statistics.median(launches_ms))

    for key, label in (
        ("null_sys_p50_tsc", "null_sys"),
        ("sys_yield_p50_tsc", "sys_yield"),
        ("ipc_pdx102_p50_tsc", "pdx102"),
    ):
        v = _last_num(rf"^\s*{label}\s+p50=\s*(\d+)", text, cast=float)
        if v is not None:
            out[key] = float(v)

    p50 = _last_num(r"\[display\.frame\.meter\][^\n]*\bp50=(\d+(?:\.\d+)?)", text, cast=float)
    if p50 is None:
        p50 = _last_num(r"score frame[^\n]*\bp50_ms=(\d+(?:\.\d+)?)", text, cast=float)
    if p50 is not None:
        out["frame_p50_ms"] = float(p50)

    p99 = _last_num(r"\[display\.frame\.meter\][^\n]*\bp99=(\d+(?:\.\d+)?)", text, cast=float)
    if p99 is None:
        p99 = _last_num(r"score frame[^\n]*\bp99_ms=(\d+(?:\.\d+)?)", text, cast=float)
    if p99 is not None:
        out["frame_p99_ms"] = float(p99)

    idle_x10 = _last_num(r"score idle pct_x10=(\d+)", text, cast=float)
    if idle_x10 is not None:
        out["idle_pct"] = float(idle_x10) / 10.0

    # Only record battery power readings when actually running on battery (on_battery=1).
    power = re.findall(
        r"score power mw=(\d+) samples=\d+ remaining_mwh=\d+ on_battery=(\d)",
        text,
    )
    bat_power = [float(mw) for mw, on_bat in power if on_bat == "1"]
    if bat_power:
        out["power_mw"] = bat_power[-1]

    free = _last_num(r"score mem free_mib=(\d+)", text, cast=float)
    if free is not None:
        out["free_mib"] = float(free)

    # Zebra throughput: real `[zebra.gpu] rate` emitter first, then generic fallbacks.
    z_rates = re.findall(
        r"\[zebra\.gpu\] rate positions=(\d+) ms=(\d+) per_s=(\d+(?:\.\d+)?)",
        text,
    )
    if z_rates:
        out["zebra_tps"] = float(z_rates[-1][2])
    else:
        z_tps = _last_num(r"(?:\[zebra[^\]]*\][^\n]*\btps|zebra_tps)=(\d+(?:\.\d+)?)", text, cast=float)
        if z_tps is None:
            z_tps = _last_num(r"(\d+(?:\.\d+)?)\s+tok/s\b", text, cast=float)
        if z_tps is not None:
            out["zebra_tps"] = float(z_tps)

    # Zebra max context: real `[zebra.gpu] loaded ... ctx=N` first, then generic fallbacks.
    z_ctx = _last_num(r"\[zebra\.gpu\] loaded [^\n]*\bctx=(\d+)", text, cast=float)
    if z_ctx is None:
        z_ctx = _last_num(
            r"(?:\[zebra[^\]]*\][^\n]*\bmax_ctx(?:_tokens)?|zebra_max_ctx_tokens)=(\d+)",
            text,
            cast=float,
        )
    if z_ctx is not None:
        out["zebra_max_ctx_tokens"] = float(z_ctx)

    # Optional gate metrics for O1 and O4.
    wasted = _last_num(r"\bwasted_io_pct=(\d+(?:\.\d+)?)", text, cast=float)
    if wasted is None:
        w_x10 = _last_num(r"\[soma\.prefetch\][^\n]*\bwasted_pct_x10=(\d+)", text, cast=float)
        if w_x10 is not None:
            wasted = float(w_x10) / 10.0
    if wasted is not None:
        out["wasted_io_pct"] = float(wasted)

    acc = _last_num(r"\bevals_accuracy_pct=(\d+(?:\.\d+)?)", text, cast=float)
    if acc is None:
        a_x10 = _last_num(r"\[soma\.evals\][^\n]*\bacc(?:uracy)?_pct_x10=(\d+)", text, cast=float)
        if a_x10 is not None:
            acc = float(a_x10) / 10.0
    if acc is None:
        acc = _last_num(r"\[soma\.evals\][^\n]*\bacc(?:uracy)?=(\d+(?:\.\d+)?)", text, cast=float)
    if acc is not None:
        out["evals_accuracy_pct"] = float(acc)

    return out


def build_abba_schedule(pairs: int) -> list[dict[str, Any]]:
    """Build alternating AB/BA interleaved trial schedule to cancel linear drift."""
    if pairs < 1:
        raise ValueError("pairs must be >= 1")
    schedule: list[dict[str, Any]] = []
    idx = 0
    for p in range(pairs):
        if p % 2 == 0:
            order_label, arms = "AB", ("OFF", "ON")
        else:
            order_label, arms = "BA", ("ON", "OFF")
        for slot, arm in enumerate(arms):
            schedule.append(
                {
                    "pair": p,
                    "slot": slot,
                    "order": order_label,
                    "arm": arm,
                    "trial_index": idx,
                }
            )
            idx += 1
    return schedule


def _average_ranks(values: list[float]) -> tuple[list[float], list[int]]:
    """Compute 1-based average ranks for ties and return (ranks, tie_sizes)."""
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda kv: kv[1])
    ranks = [0.0] * n
    tie_sizes: list[int] = []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0
        count = j - i + 1
        if count > 1:
            tie_sizes.append(count)
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks, tie_sizes


def exact_sign_test(diffs: list[float]) -> dict[str, Any]:
    """Two-sided exact binomial sign test on paired differences (ON - OFF)."""
    n_pos = sum(1 for d in diffs if d > 0.0)
    n_neg = sum(1 for d in diffs if d < 0.0)
    n = n_pos + n_neg
    if n == 0:
        return {"n_pos": 0, "n_neg": 0, "n_nonzero": 0, "p_value": 1.0}
    k = min(n_pos, n_neg)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    p_value = min(1.0, (2.0 * tail) / (1 << n))
    return {"n_pos": n_pos, "n_neg": n_neg, "n_nonzero": n, "p_value": p_value}


def wilcoxon_signed_rank(diffs: list[float]) -> dict[str, Any]:
    """Two-sided paired Wilcoxon signed-rank test (exact DP for n<=20, normal approx above).

    Uses exact integer scaling (2 * average_rank) so ties are handled with zero
    approximation up to n=20.
    """
    nz = [d for d in diffs if math.isfinite(d) and d != 0.0]
    n = len(nz)
    if n == 0:
        return {
            "w_plus": 0.0,
            "w_minus": 0.0,
            "statistic": 0.0,
            "n_nonzero": 0,
            "p_value": 1.0,
            "method": "empty",
        }
    mags = [abs(d) for d in nz]
    ranks, tie_sizes = _average_ranks(mags)
    w_plus = sum(r for d, r in zip(nz, ranks) if d > 0.0)
    w_minus = sum(r for d, r in zip(nz, ranks) if d < 0.0)
    w_stat = min(w_plus, w_minus)

    if n <= 20:
        # Every average rank is an integer or half-integer, so 2 * rank is always exact integer.
        weights = [int(round(2.0 * r)) for r in ranks]
        total_w = sum(weights)
        target = int(round(2.0 * w_stat))
        dp = [0] * (total_w + 1)
        dp[0] = 1
        cur_max = 0
        for wt in weights:
            for s in range(cur_max, -1, -1):
                c = dp[s]
                if c:
                    dp[s + wt] += c
            cur_max += wt
        tail = sum(dp[: target + 1])
        p_value = min(1.0, (2.0 * tail) / (1 << n))
        method = "exact"
    else:
        mu = n * (n + 1) / 4.0
        tie_corr = sum(t * t * t - t for t in tie_sizes) / 48.0
        var = max(1e-12, (n * (n + 1) * (2 * n + 1)) / 24.0 - tie_corr)
        z = max(0.0, abs(w_stat - mu) - 0.5) / math.sqrt(var)
        p_value = min(1.0, math.erfc(z / math.sqrt(2.0)))
        method = "normal_approx"

    return {
        "w_plus": w_plus,
        "w_minus": w_minus,
        "statistic": w_stat,
        "n_nonzero": n,
        "p_value": p_value,
        "method": method,
    }


def _quantile(sorted_vals: list[float], q: float) -> float:
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def bootstrap_ci(
    values: list[float],
    iters: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_SEED,
    conf: float = 0.95,
) -> tuple[float | None, float | None]:
    """Deterministic percentile bootstrap CI on the median of paired values."""
    n = len(values)
    if n == 0:
        return (None, None)
    if n == 1:
        return (values[0], values[0])
    rng = random.Random(seed)
    boot: list[float] = []
    for _ in range(max(1, iters)):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        boot.append(float(statistics.median(sample)))
    boot.sort()
    tail = (1.0 - conf) / 2.0
    return (_quantile(boot, tail), _quantile(boot, 1.0 - tail))


def _coerce_arm(arm_data: Any) -> tuple[dict[str, float], list[str]]:
    """Convert a replay arm (raw log str, metrics dict, or {log, metrics}) to (metrics, forbids)."""
    if isinstance(arm_data, str):
        return parse_log(arm_data), detect_forbidden(arm_data)
    if isinstance(arm_data, dict):
        metrics: dict[str, float] = {}
        forbids: list[str] = []
        if isinstance(arm_data.get("log"), str):
            metrics.update(parse_log(arm_data["log"]))
            forbids.extend(detect_forbidden(arm_data["log"]))
        src = arm_data.get("metrics") if isinstance(arm_data.get("metrics"), dict) else arm_data
        for k, v in src.items():
            if k in ("log", "metrics", "forbids", "arm", "pair", "order", "slot"):
                continue
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                metrics[k] = float(v)
        return metrics, forbids
    raise ValueError(f"unsupported arm payload type: {type(arm_data).__name__}")


def load_replay_pairs(payload: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """Normalize replay JSON into paired [{'pair', 'off', 'on'}] records + forbidden hits."""
    pairs_out: list[dict[str, Any]] = []
    all_forbids: list[str] = []

    if isinstance(payload.get("pairs"), list):
        for idx, p in enumerate(payload["pairs"]):
            if not isinstance(p, dict) or "off" not in p or "on" not in p:
                raise ValueError(f"pairs[{idx}] must contain 'off' and 'on'")
            off_m, off_f = _coerce_arm(p["off"])
            on_m, on_f = _coerce_arm(p["on"])
            all_forbids.extend(off_f)
            all_forbids.extend(on_f)
            pairs_out.append(
                {
                    "pair": p.get("pair", idx),
                    "order": p.get("order", "AB" if idx % 2 == 0 else "BA"),
                    "off": off_m,
                    "on": on_m,
                }
            )
        return pairs_out, sorted(set(all_forbids))

    if isinstance(payload.get("trials"), list):
        grouped: dict[Any, dict[str, Any]] = {}
        for t in payload["trials"]:
            if not isinstance(t, dict) or "pair" not in t or "arm" not in t:
                raise ValueError("each trial must contain 'pair' and 'arm'")
            pid = t["pair"]
            arm = str(t["arm"]).upper()
            if arm not in ("OFF", "ON"):
                raise ValueError(f"trial arm must be OFF or ON, got {t['arm']!r}")
            m, f = _coerce_arm(t)
            all_forbids.extend(f)
            bucket = grouped.setdefault(pid, {"pair": pid, "order": t.get("order", "AB")})
            bucket[arm.lower()] = m
        for pid in sorted(grouped):
            b = grouped[pid]
            if "off" in b and "on" in b:
                pairs_out.append(b)
        return pairs_out, sorted(set(all_forbids))

    raise ValueError("replay JSON must contain a 'pairs' or 'trials' list")


def analyze_metric(
    key: str,
    pairs: list[dict[str, Any]],
    *,
    min_pairs: int = DEFAULT_MIN_PAIRS,
    alpha: float = DEFAULT_ALPHA,
    bootstrap_iters: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute paired statistics and verdict for a single metric."""
    _, label, unit, better = METRIC_BY_KEY[key]
    off_vals: list[float] = []
    on_vals: list[float] = []
    diffs: list[float] = []
    rel_pcts: list[float] = []
    for p in pairs:
        if key == "wasted_io_pct":
            # Stock SOMA=OFF emits no prefetch telemetry; evaluate ON-only samples when OFF is absent.
            if key not in p["on"]:
                continue
            nv = float(p["on"][key])
            if not math.isfinite(nv):
                continue
            ov = float(p["off"][key]) if key in p["off"] and math.isfinite(float(p["off"][key])) else 0.0
            off_vals.append(ov)
            on_vals.append(nv)
            diffs.append(nv - ov)
            continue
        if key not in p["off"] or key not in p["on"]:
            continue
        ov = float(p["off"][key])
        nv = float(p["on"][key])
        if not (math.isfinite(ov) and math.isfinite(nv)):
            continue
        off_vals.append(ov)
        on_vals.append(nv)
        diffs.append(nv - ov)
        if ov != 0.0:
            rel_pcts.append(((nv - ov) / abs(ov)) * 100.0)

    n_pairs = len(off_vals)
    if n_pairs == 0:
        return {
            "key": key,
            "label": label,
            "unit": unit,
            "better": better,
            "n_pairs": 0,
            "off_median": None,
            "on_median": None,
            "delta_pct": None,
            "ratio": None,
            "ci95_pct": [None, None],
            "sign_test": exact_sign_test([]),
            "wilcoxon": wilcoxon_signed_rank([]),
            "p_value": None,
            "verdict": "INCONCLUSIVE",
            "reason": "no paired samples",
        }

    off_med = float(statistics.median(off_vals))
    on_med = float(statistics.median(on_vals))
    delta_pct = (((on_med - off_med) / abs(off_med)) * 100.0) if off_med != 0.0 else None
    if off_med > 0.0 and on_med > 0.0:
        ratio = (off_med / on_med) if better == "lower" else (on_med / off_med)
    else:
        ratio = None

    ci_lo, ci_hi = bootstrap_ci(rel_pcts, iters=bootstrap_iters, seed=seed)
    sign_res = exact_sign_test(diffs)
    wx_res = wilcoxon_signed_rank(diffs)
    p_val = wx_res["p_value"]

    # Determine improvement sign of median change.
    if delta_pct is None:
        improved = False
        regressed = False
    elif better == "lower":
        improved = on_med < off_med
        regressed = on_med > off_med
    else:
        improved = on_med > off_med
        regressed = on_med < off_med

    if n_pairs < min_pairs:
        verdict = "INCONCLUSIVE"
        reason = f"underpowered (n={n_pairs} < min_pairs={min_pairs})"
    elif p_val <= alpha and improved:
        verdict = "WIN"
        reason = f"significant improvement (p={p_val:.4g})"
    elif p_val <= alpha and regressed:
        verdict = "KILL"
        reason = f"significant regression (p={p_val:.4g})"
    else:
        verdict = "INCONCLUSIVE"
        reason = f"not significant (p={p_val:.4g})"

    return {
        "key": key,
        "label": label,
        "unit": unit,
        "better": better,
        "n_pairs": n_pairs,
        "off_median": off_med,
        "on_median": on_med,
        "delta_pct": delta_pct,
        "ratio": ratio,
        "ci95_pct": [ci_lo, ci_hi],
        "sign_test": sign_res,
        "wilcoxon": wx_res,
        "p_value": p_val,
        "verdict": verdict,
        "reason": reason,
    }


def _combine_checks(checks: list[dict[str, Any]]) -> tuple[str, list[str]]:
    """Combine sub-check statuses into WIN / KILL / INCONCLUSIVE."""
    statuses = [c["status"] for c in checks]
    reasons = [f"{c['name']}: {c['detail']}" for c in checks if c["status"] != "PASS"]
    if "FAIL" in statuses:
        return "KILL", reasons
    if any(s in ("MISSING", "UNDERPOWERED", "INCONCLUSIVE") for s in statuses):
        return "INCONCLUSIVE", reasons
    return "WIN", ["all gates passed"]


def evaluate_gates(
    stats_by_key: dict[str, dict[str, Any]],
    *,
    min_pairs: int = DEFAULT_MIN_PAIRS,
    alpha: float = DEFAULT_ALPHA,
) -> dict[str, dict[str, Any]]:
    """Evaluate hard kill gates for Bets O1-O4."""

    def get(k: str) -> dict[str, Any]:
        return stats_by_key[k]

    def check_primary_min_ratio(name: str, key: str, target_ratio: float) -> dict[str, Any]:
        m = get(key)
        if m["n_pairs"] == 0 or m["ratio"] is None:
            return {"name": name, "status": "MISSING", "detail": f"missing {key}"}
        if m["n_pairs"] < min_pairs:
            return {"name": name, "status": "UNDERPOWERED", "detail": f"{key} n={m['n_pairs']}<{min_pairs}"}
        r = m["ratio"]
        p = m["p_value"]
        if r < target_ratio:
            return {"name": name, "status": "FAIL", "detail": f"{key} ratio {r:.2f}x < {target_ratio:.2f}x"}
        if p is None or p > alpha:
            return {"name": name, "status": "INCONCLUSIVE", "detail": f"{key} ratio {r:.2f}x but p={p:.4g}>{alpha}"}
        return {"name": name, "status": "PASS", "detail": f"{key} ratio {r:.2f}x (p={p:.4g})"}

    def check_primary_drop_pct(name: str, key: str, min_drop_pct: float) -> dict[str, Any]:
        m = get(key)
        if m["n_pairs"] == 0 or m["delta_pct"] is None:
            return {"name": name, "status": "MISSING", "detail": f"missing {key}"}
        if m["n_pairs"] < min_pairs:
            return {"name": name, "status": "UNDERPOWERED", "detail": f"{key} n={m['n_pairs']}<{min_pairs}"}
        drop = -m["delta_pct"]  # lower is better: positive drop = improvement
        p = m["p_value"]
        if drop < min_drop_pct:
            return {"name": name, "status": "FAIL", "detail": f"{key} drop {drop:.1f}% < {min_drop_pct:.1f}%"}
        if p is None or p > alpha:
            return {"name": name, "status": "INCONCLUSIVE", "detail": f"{key} drop {drop:.1f}% but p={p:.4g}>{alpha}"}
        return {"name": name, "status": "PASS", "detail": f"{key} drop {drop:.1f}% (p={p:.4g})"}

    def check_max_regression_pct(name: str, key: str, max_reg_pct: float) -> dict[str, Any]:
        m = get(key)
        if m["n_pairs"] == 0 or m["delta_pct"] is None:
            return {"name": name, "status": "MISSING", "detail": f"missing {key}"}
        if m["n_pairs"] < min_pairs:
            return {"name": name, "status": "UNDERPOWERED", "detail": f"{key} n={m['n_pairs']}<{min_pairs}"}
        # Positive `reg` means worse than OFF.
        reg = -m["delta_pct"] if m["better"] == "higher" else m["delta_pct"]
        if reg > max_reg_pct + 1e-9:
            return {"name": name, "status": "FAIL", "detail": f"{key} regressed {reg:.1f}% > {max_reg_pct:.1f}%"}
        return {"name": name, "status": "PASS", "detail": f"{key} regression {reg:.1f}% <= {max_reg_pct:.1f}%"}

    # O1: >= 1.25x launch/boot AND <= 10% wasted I/O AND mem delta <= 4 MiB
    o1_checks: list[dict[str, Any]] = []
    lb_candidates = [get("launch_jot_ms"), get("boot_kernel_to_desktop_ms")]
    lb_present = [m for m in lb_candidates if m["n_pairs"] > 0 and m["ratio"] is not None]
    if not lb_present:
        o1_checks.append({"name": "speedup>=1.25x", "status": "MISSING", "detail": "missing launch_jot_ms and boot_kernel_to_desktop_ms"})
    else:
        powered_lb = [m for m in lb_present if m["n_pairs"] >= min_pairs]
        if not powered_lb:
            best_lb = max(lb_present, key=lambda x: x["ratio"])
            o1_checks.append({"name": "speedup>=1.25x", "status": "UNDERPOWERED", "detail": f"{best_lb['key']} n={best_lb['n_pairs']}<{min_pairs}"})
        else:
            best_lb = max(powered_lb, key=lambda x: x["ratio"])
            if best_lb["ratio"] < 1.25:
                o1_checks.append({"name": "speedup>=1.25x", "status": "FAIL", "detail": f"best {best_lb['key']} ratio {best_lb['ratio']:.2f}x < 1.25x"})
            elif best_lb["p_value"] is None or best_lb["p_value"] > alpha:
                o1_checks.append({"name": "speedup>=1.25x", "status": "INCONCLUSIVE", "detail": f"{best_lb['key']} ratio {best_lb['ratio']:.2f}x but p={best_lb['p_value']:.4g}>{alpha}"})
            else:
                o1_checks.append({"name": "speedup>=1.25x", "status": "PASS", "detail": f"{best_lb['key']} ratio {best_lb['ratio']:.2f}x (p={best_lb['p_value']:.4g})"})

    wasted = get("wasted_io_pct")
    if wasted["n_pairs"] == 0 or wasted["on_median"] is None:
        o1_checks.append({"name": "wasted_io<=10%", "status": "MISSING", "detail": "missing wasted_io_pct"})
    elif wasted["n_pairs"] < min_pairs:
        o1_checks.append({"name": "wasted_io<=10%", "status": "UNDERPOWERED", "detail": f"wasted_io_pct n={wasted['n_pairs']}<{min_pairs}"})
    elif wasted["on_median"] > 10.0 + 1e-9:
        o1_checks.append({"name": "wasted_io<=10%", "status": "FAIL", "detail": f"wasted_io_pct ON median {wasted['on_median']:.1f}% > 10.0%"})
    else:
        o1_checks.append({"name": "wasted_io<=10%", "status": "PASS", "detail": f"wasted_io_pct ON median {wasted['on_median']:.1f}% <= 10.0%"})

    free_m = get("free_mib")
    if free_m["n_pairs"] == 0 or free_m["off_median"] is None or free_m["on_median"] is None:
        o1_checks.append({"name": "mem_delta<=4MiB", "status": "MISSING", "detail": "missing free_mib"})
    elif free_m["n_pairs"] < min_pairs:
        o1_checks.append({"name": "mem_delta<=4MiB", "status": "UNDERPOWERED", "detail": f"free_mib n={free_m['n_pairs']}<{min_pairs}"})
    else:
        mem_used_delta = free_m["off_median"] - free_m["on_median"]
        if mem_used_delta > 4.0 + 1e-9:
            o1_checks.append({"name": "mem_delta<=4MiB", "status": "FAIL", "detail": f"mem used delta +{mem_used_delta:.1f} MiB > 4.0 MiB"})
        else:
            o1_checks.append({"name": "mem_delta<=4MiB", "status": "PASS", "detail": f"mem used delta {mem_used_delta:+.1f} MiB <= 4.0 MiB"})

    # O2: p99 frame drop >= 20% AND zebra_tps regression <= 5% AND null_sys regression <= 3%
    o2_checks = [
        check_primary_drop_pct("frame_p99_drop>=20%", "frame_p99_ms", 20.0),
        check_max_regression_pct("zebra_tps_reg<=5%", "zebra_tps", 5.0),
        check_max_regression_pct("null_sys_reg<=3%", "null_sys_p50_tsc", 3.0),
    ]

    # O3: battery mW drop >= 5% AND idle_pct non-regression
    o3_checks = [
        check_primary_drop_pct("power_mw_drop>=5%", "power_mw", 5.0),
        check_max_regression_pct("idle_pct_nonreg", "idle_pct", 0.0),
    ]

    # O4: >= 2.0x max context AND evals accuracy drop <= 2% (percentage points)
    o4_checks = [
        check_primary_min_ratio("zebra_ctx>=2.0x", "zebra_max_ctx_tokens", 2.0),
    ]
    acc = get("evals_accuracy_pct")
    if acc["n_pairs"] == 0 or acc["off_median"] is None or acc["on_median"] is None:
        o4_checks.append({"name": "evals_drop<=2%", "status": "MISSING", "detail": "missing evals_accuracy_pct"})
    elif acc["n_pairs"] < min_pairs:
        o4_checks.append({"name": "evals_drop<=2%", "status": "UNDERPOWERED", "detail": f"evals_accuracy_pct n={acc['n_pairs']}<{min_pairs}"})
    else:
        acc_drop_pp = acc["off_median"] - acc["on_median"]
        if acc_drop_pp > 2.0 + 1e-9:
            o4_checks.append({"name": "evals_drop<=2%", "status": "FAIL", "detail": f"evals_accuracy_pct drop {acc_drop_pp:.2f}pp > 2.0pp"})
        else:
            o4_checks.append({"name": "evals_drop<=2%", "status": "PASS", "detail": f"evals_accuracy_pct drop {acc_drop_pp:.2f}pp <= 2.0pp"})

    gates: dict[str, dict[str, Any]] = {}
    for bet, title, checks in (
        ("O1", "Launch/Boot Prefetch", o1_checks),
        ("O2", "Frame Pacing / Compute", o2_checks),
        ("O3", "Battery Power Efficiency", o3_checks),
        ("O4", "Zebra Long Context", o4_checks),
    ):
        verdict, reasons = _combine_checks(checks)
        gates[bet] = {
            "bet": bet,
            "title": title,
            "verdict": verdict,
            "reasons": reasons,
            "checks": checks,
        }
    return gates


def evaluate_pairs(
    pairs: list[dict[str, Any]],
    *,
    min_pairs: int = DEFAULT_MIN_PAIRS,
    alpha: float = DEFAULT_ALPHA,
    bootstrap_iters: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_SEED,
    forbids: list[str] | None = None,
    source: str = "replay",
) -> dict[str, Any]:
    """Run full paired statistical analysis and O1-O4 gate scoring."""
    stats_by_key: dict[str, dict[str, Any]] = {}
    for i, (key, _, _, _) in enumerate(ALL_METRICS):
        stats_by_key[key] = analyze_metric(
            key,
            pairs,
            min_pairs=min_pairs,
            alpha=alpha,
            bootstrap_iters=bootstrap_iters,
            seed=seed + i,
        )

    gates = evaluate_gates(stats_by_key, min_pairs=min_pairs, alpha=alpha)
    forbid_hits = list(forbids or [])
    if forbid_hits:
        reason = f"forbidden fault markers detected: {', '.join(forbid_hits)}"
        for g in gates.values():
            g["verdict"] = "KILL"
            g["reasons"] = [reason, *g.get("reasons", [])]
    return {
        "schema": "sexos.soma_ab/1",
        "generated_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": source,
        "pairs_count": len(pairs),
        "config": {
            "min_pairs": min_pairs,
            "alpha": alpha,
            "bootstrap_iters": bootstrap_iters,
            "seed": seed,
            "schedule": "ABBA",
        },
        "panic_detected": bool(forbid_hits),
        "forbid_hits": forbid_hits,
        "metrics": [stats_by_key[k] for k, _, _, _ in METRICS],
        "gate_metrics": [stats_by_key[k] for k, _, _, _ in GATE_METRICS],
        "gates": gates,
    }


def _fmt_num(v: float | None) -> str:
    if v is None:
        return "—"
    if abs(v - round(v)) < 1e-9:
        return f"{int(round(v)):,}"
    if abs(v) < 10:
        return f"{v:,.2f}"
    return f"{v:,.1f}"


def _fmt_pct(v: float | None) -> str:
    if v is None:
        return "—"
    return f"{v:+.1f}%"


def _fmt_ci(ci: list[float | None]) -> str:
    lo, hi = ci
    if lo is None or hi is None:
        return "—"
    return f"[{lo:+.1f}%, {hi:+.1f}%]"


def _fmt_p(p: float | None) -> str:
    if p is None:
        return "—"
    if p < 0.001:
        return f"{p:.2e}"
    return f"{p:.4f}"


def render_markdown(report: dict[str, Any]) -> str:
    """Render a crisp Markdown scoreboard table and Bet O1-O4 gate summary."""
    lines = [
        "# Soma x17 Paired A/B Scoreboard (OFF vs ON)",
        "",
        f"- Pairs: **{report['pairs_count']}** (schedule: `{report['config']['schedule']}`, "
        f"min_pairs={report['config']['min_pairs']}, alpha={report['config']['alpha']}, "
        f"bootstrap={report['config']['bootstrap_iters']}, seed=`{report['config']['seed']}`)",
        f"- Source: `{report['source']}`",
    ]
    if report.get("panic_detected"):
        lines.append(f"- **WARNING — FORBIDDEN MARKERS DETECTED**: `{', '.join(report['forbid_hits'])}`")

    lines += [
        "",
        "| Metric | Unit | n | OFF median | ON median | delta % | 95% CI | p-value | Verdict |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for m in report["metrics"]:
        dir_arrow = "↓" if m["better"] == "lower" else "↑"
        lines.append(
            f"| {m['label']} ({dir_arrow}) | {m['unit']} | {m['n_pairs']} | "
            f"{_fmt_num(m['off_median'])} | {_fmt_num(m['on_median'])} | "
            f"{_fmt_pct(m['delta_pct'])} | {_fmt_ci(m['ci95_pct'])} | "
            f"{_fmt_p(m['p_value'])} | **{m['verdict']}** |"
        )

    present_gate_metrics = [m for m in report.get("gate_metrics", []) if m["n_pairs"] > 0]
    if present_gate_metrics:
        lines += ["", "## Auxiliary Gate Metrics", ""]
        lines += [
            "| Metric | Unit | n | OFF median | ON median | delta % | 95% CI | p-value | Verdict |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
        for m in present_gate_metrics:
            dir_arrow = "↓" if m["better"] == "lower" else "↑"
            lines.append(
                f"| {m['label']} ({dir_arrow}) | {m['unit']} | {m['n_pairs']} | "
                f"{_fmt_num(m['off_median'])} | {_fmt_num(m['on_median'])} | "
                f"{_fmt_pct(m['delta_pct'])} | {_fmt_ci(m['ci95_pct'])} | "
                f"{_fmt_p(m['p_value'])} | **{m['verdict']}** |"
            )

    lines += [
        "",
        "## Hard Kill Gates (Bets O1–O4)",
        "",
        "| Bet | Name | Verdict | Details |",
        "|---|---|---|---|",
    ]
    for bet in ("O1", "O2", "O3", "O4"):
        g = report["gates"][bet]
        detail = "; ".join(f"{c['name']}={c['status']} ({c['detail']})" for c in g["checks"])
        lines.append(f"| {bet} | {g['title']} | **{g['verdict']}** | {detail} |")
    return "\n".join(lines) + "\n"


def run_live_spindle(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[str]]:
    """Run ABBA paired interleaved trials over the live x17 Spindle tether.

    Never fabricates hardware output: exits cleanly with RuntimeError if the tether is down.
    """
    sys.path.insert(0, str(ROOT / "scripts/x17"))
    from run_checks import Tether, default_dir, default_host  # noqa: E402

    host = args.host or default_host()
    tdir = args.dir or default_dir()
    t = Tether(host, tdir, dry=False)
    if not t.connected():
        raise RuntimeError(
            "tether is down: start tether_host.py serve and `tether MAC` in Spindle on the x17"
        )

    def send(cmd: str, wait: int = 8) -> str:
        code, reply = t.run("send", cmd, "--wait", wait, timeout=wait + 60)
        if code != 0:
            raise RuntimeError(f"Spindle command failed ({code}): {cmd}: {reply.strip()}")
        return reply

    schedule = build_abba_schedule(args.pairs)
    grouped: dict[int, dict[str, Any]] = {}
    all_forbids: list[str] = []

    raw_log_path = args.out.with_suffix(".raw.log") if args.out else None
    raw_fh = raw_log_path.open("w", encoding="utf-8") if raw_log_path else None
    try:
        for slot in schedule:
            toggle_cmd = args.toggle_on_cmd if slot["arm"] == "ON" else args.toggle_off_cmd
            chunks: list[str] = []
            if toggle_cmd:
                chunks.append(f"remote> {toggle_cmd}\n{send(toggle_cmd, 15)}\n")
            for cmd, wait in LIVE_COMMANDS_TEMPLATE:
                chunks.append(f"remote> {cmd}\n{send(cmd, wait)}\n")
            if args.power_seconds > 0:
                pcmd = f"score power {args.power_seconds}"
                chunks.append(f"remote> {pcmd}\n{send(pcmd, args.power_seconds + 15)}\n")
            for _ in range(args.launches):
                lcmd = "score launch jot [jot.ready]"
                chunks.append(f"remote> {lcmd}\n{send(lcmd, 20)}\n")
                wins = send("silk windows", 6)
                frame = next(
                    (
                        m[1]
                        for line in wins.splitlines()
                        if "jot" in line.lower()
                        for m in [re.search(r"frame=(\d+)", line)]
                        if m
                    ),
                    None,
                )
                if frame:
                    send(f"silk close {frame}", 6)
            trial_text = "".join(chunks)
            if raw_fh:
                raw_fh.write(
                    f"=== pair={slot['pair']} order={slot['order']} arm={slot['arm']} "
                    f"trial_index={slot['trial_index']} ===\n{trial_text}\n"
                )
                raw_fh.flush()
            metrics = parse_log(trial_text)
            all_forbids.extend(detect_forbidden(trial_text))
            b = grouped.setdefault(slot["pair"], {"pair": slot["pair"], "order": slot["order"]})
            b[slot["arm"].lower()] = metrics
    finally:
        if raw_fh:
            raw_fh.close()

    pairs = [grouped[p] for p in sorted(grouped) if "off" in grouped[p] and "on" in grouped[p]]
    return pairs, sorted(set(all_forbids))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--replay-json",
        type=Path,
        help="Offline replay JSON containing paired logs or metrics (zero hardware required)",
    )
    mode.add_argument(
        "--live-spindle",
        action="store_true",
        help="Run ABBA interleaved trials over the live x17 Spindle tether",
    )
    p.add_argument("--pairs", type=int, default=DEFAULT_PAIRS, help=f"ABBA pairs to run (default {DEFAULT_PAIRS})")
    p.add_argument("--out", type=Path, help="Output path for strict JSON report")
    p.add_argument("--md", type=Path, help="Output path for Markdown scoreboard table")
    p.add_argument("--min-pairs", type=int, default=DEFAULT_MIN_PAIRS, help=f"Minimum pairs for non-INCONCLUSIVE verdict (default {DEFAULT_MIN_PAIRS})")
    p.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help=f"Significance threshold (default {DEFAULT_ALPHA})")
    p.add_argument("--bootstrap-iters", type=int, default=DEFAULT_BOOTSTRAP_ITERS, help=f"Bootstrap resamples (default {DEFAULT_BOOTSTRAP_ITERS})")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic bootstrap RNG seed")
    p.add_argument("--toggle-off-cmd", default="soma off", help="Spindle command to disable SOMA for live runs")
    p.add_argument("--toggle-on-cmd", default="soma on", help="Spindle command to enable SOMA for live runs")
    p.add_argument("--launches", type=int, default=5, help="jot launches per live arm (default 5)")
    p.add_argument("--power-seconds", type=int, default=30, help="Battery power window in seconds per live arm (default 30)")
    p.add_argument("--host", type=Path, default=None, help="Path to tether_host.py for --live-spindle")
    p.add_argument("--dir", type=Path, default=None, help="Tether log directory for --live-spindle")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.replay_json is not None:
        payload = json.loads(args.replay_json.read_text(encoding="utf-8"))
        pairs, forbids = load_replay_pairs(payload)
        source = f"replay:{args.replay_json}"
    else:
        try:
            pairs, forbids = run_live_spindle(args)
        except RuntimeError as exc:
            print(f"soma_ab: {exc}", file=sys.stderr)
            return 2
        source = "live-spindle"

    report = evaluate_pairs(
        pairs,
        min_pairs=args.min_pairs,
        alpha=args.alpha,
        bootstrap_iters=args.bootstrap_iters,
        seed=args.seed,
        forbids=forbids,
        source=source,
    )
    md = render_markdown(report)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.md is not None:
        args.md.parent.mkdir(parents=True, exist_ok=True)
        args.md.write_text(md, encoding="utf-8")
    if args.md is None:
        sys.stdout.write(md)
    if report.get("forbid_hits") or report.get("panic_detected"):
        print(f"soma_ab: FAIL — forbidden fault markers detected: {report.get('forbid_hits')}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
