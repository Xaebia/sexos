#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for tools/bench/x17/soma_ab.py and scripts/x17/checks/soma-ab.toml."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "bench" / "x17"))
import soma_ab  # noqa: E402

SAMPLE_LOG = """remote> score boot
score boot firmware_ms=4100 kernel_to_desktop_ms=1900 desktop_ms=6000 tsc_mhz=2304
remote> sweep sched
sweep sched (N=64, tsc~2304 MHz):
  null_sys   p50=   410 (  177ns) p95=   500 p99=   600 (  260ns) max=   900
  sys_yield  p50=   900 (  390ns) p95=  1000 p99=  1100 (  477ns) max=  2000
remote> sweep ipc
  pdx102     p50=  4600 ( 1996ns) p95=  5000 p99=  6000 ( 2604ns) max= 9000
remote> score launch jot [jot.ready]
score launch name=jot us=180000 ms=180
score launch name=jot us=120000 ms=120
score launch name=jot us=125000 ms=125
remote> hw display.frame.meter
[display.frame.meter] frames=640 hz=60 last_ms=3 p50=3 p95=5 p99=10 max_ms=20 slow=1
remote> score idle
score idle pct_x10=987 cores=16 over_ms=2000
remote> score mem
score mem free_mib=30000 kernel_heap_kib=9000 programs_mib=600 programs_peak_mib=700
remote> score power 30
score power mw=9000 samples=6 remaining_mwh=60000 on_battery=1
[score.power] idle_mw=9000 rapl_mw=3200 samples=6 bright=50 dgpu=off epp=balanced
remote> hw zebra.gpu
[zebra.gpu] loaded layers=28 weights_mib=1800 vram_mib=2100 pieces=4 ctx=4096 ms=900
[zebra.gpu] rate positions=128 ms=2000 per_s=64.0
"""


def _make_winning_pairs(n: int = 10) -> list[dict]:
    """Synthetic N paired samples where every Bet O1-O4 cleanly passes."""
    pairs = []
    for i in range(n):
        jitter = (i % 3) * 0.5
        pairs.append(
            {
                "pair": i,
                "off": {
                    "boot_kernel_to_desktop_ms": 2000.0 + jitter * 10,
                    "launch_jot_ms": 200.0 + jitter * 2,
                    "null_sys_p50_tsc": 400.0 + jitter,
                    "sys_yield_p50_tsc": 900.0 + jitter,
                    "ipc_pdx102_p50_tsc": 4500.0 + jitter * 5,
                    "frame_p50_ms": 4.0 + jitter * 0.1,
                    "frame_p99_ms": 12.0 + jitter * 0.2,
                    "idle_pct": 98.0 + jitter * 0.05,
                    "power_mw": 10000.0 + jitter * 50,
                    "free_mib": 30000.0 + jitter,
                    "zebra_tps": 60.0 + jitter * 0.2,
                    "zebra_max_ctx_tokens": 4096.0,
                    "wasted_io_pct": 5.0 + jitter * 0.1,
                    "evals_accuracy_pct": 85.0 + jitter * 0.1,
                },
                "on": {
                    "boot_kernel_to_desktop_ms": 1400.0 + jitter * 10,  # 1.43x
                    "launch_jot_ms": 140.0 + jitter * 2,  # 1.43x
                    "null_sys_p50_tsc": 405.0 + jitter,  # +1.25% (<=3%)
                    "sys_yield_p50_tsc": 880.0 + jitter,
                    "ipc_pdx102_p50_tsc": 4200.0 + jitter * 5,
                    "frame_p50_ms": 3.0 + jitter * 0.1,
                    "frame_p99_ms": 8.0 + jitter * 0.2,  # -33% (>=20% drop)
                    "idle_pct": 98.5 + jitter * 0.05,  # non-regression
                    "power_mw": 9000.0 + jitter * 50,  # -10% (>=5% drop)
                    "free_mib": 29998.0 + jitter,  # +2 MiB used (<=4 MiB)
                    "zebra_tps": 59.0 + jitter * 0.2,  # -1.7% (<=5%)
                    "zebra_max_ctx_tokens": 8192.0,  # 2.0x
                    "wasted_io_pct": 4.0 + jitter * 0.1,  # <=10%
                    "evals_accuracy_pct": 84.0 + jitter * 0.1,  # -1.0pp (<=2pp)
                },
            }
        )
    return pairs


class TestSomaAB(unittest.TestCase):
    def test_abba_schedule_symmetry(self):
        sched = soma_ab.build_abba_schedule(10)
        self.assertEqual(len(sched), 20)
        # Every pair contains OFF and ON exactly once.
        for p in range(10):
            pair_arms = [s["arm"] for s in sched if s["pair"] == p]
            self.assertEqual(set(pair_arms), {"OFF", "ON"})
            self.assertEqual(len(pair_arms), 2)
        # Alternating AB/BA order: OFF goes first 5 times, ON goes first 5 times.
        first_arms = [s["arm"] for s in sched if s["slot"] == 0]
        self.assertEqual(first_arms.count("OFF"), 5)
        self.assertEqual(first_arms.count("ON"), 5)
        # Exact linear-drift cancellation over even pair count.
        off_idx_sum = sum(s["trial_index"] for s in sched if s["arm"] == "OFF")
        on_idx_sum = sum(s["trial_index"] for s in sched if s["arm"] == "ON")
        self.assertEqual(off_idx_sum, on_idx_sum)

    def test_parse_real_x17_markers(self):
        m = soma_ab.parse_log(SAMPLE_LOG)
        self.assertEqual(m["boot_kernel_to_desktop_ms"], 1900.0)
        self.assertEqual(m["launch_jot_ms"], 125.0)
        self.assertEqual(m["null_sys_p50_tsc"], 410.0)
        self.assertEqual(m["sys_yield_p50_tsc"], 900.0)
        self.assertEqual(m["ipc_pdx102_p50_tsc"], 4600.0)
        self.assertEqual(m["frame_p50_ms"], 3.0)
        self.assertEqual(m["frame_p99_ms"], 10.0)
        self.assertEqual(m["idle_pct"], 98.7)
        self.assertEqual(m["power_mw"], 9000.0)
        self.assertEqual(m["free_mib"], 30000.0)
        self.assertEqual(m["zebra_tps"], 64.0)
        self.assertEqual(m["zebra_max_ctx_tokens"], 4096.0)
        self.assertEqual(soma_ab.detect_forbidden(SAMPLE_LOG), [])

    def test_parse_ignores_ac_power_and_detects_panic(self):
        log = (
            "score power mw=12000 samples=4 remaining_mwh=60000 on_battery=0\n"
            "KERNEL PAGE FAULT at 0xdeadbeef\n"
            "panic: boom\n"
        )
        m = soma_ab.parse_log(log)
        self.assertNotIn("power_mw", m)
        hits = soma_ab.detect_forbidden(log)
        self.assertIn("KERNEL PAGE FAULT", hits)
        self.assertIn("panic", hits)

    def test_exact_sign_test_and_wilcoxon_pvalues(self):
        # n=10, all negative -> exact two-sided p = 2 / 1024
        diffs = [-float(i) for i in range(1, 11)]
        st = soma_ab.exact_sign_test(diffs)
        self.assertAlmostEqual(st["p_value"], 2.0 / 1024.0, places=12)
        wx = soma_ab.wilcoxon_signed_rank(diffs)
        self.assertEqual(wx["method"], "exact")
        self.assertEqual(wx["statistic"], 0.0)
        self.assertAlmostEqual(wx["p_value"], 2.0 / 1024.0, places=12)

        # Classic critical value table check: n=10, W=8 -> p = 0.048828125 (< 0.05)
        # Put ranks 1 and 7 positive (W+ = 8), remaining negative.
        diffs_w8 = [1.0, -2.0, -3.0, -4.0, -5.0, -6.0, 7.0, -8.0, -9.0, -10.0]
        wx8 = soma_ab.wilcoxon_signed_rank(diffs_w8)
        self.assertEqual(wx8["statistic"], 8.0)
        self.assertAlmostEqual(wx8["p_value"], 0.048828125, places=12)

        # Ties handled via exact DP with integer scaling (2 * avg_rank).
        diffs_tied = [2.0] * 10
        wxt = soma_ab.wilcoxon_signed_rank(diffs_tied)
        self.assertEqual(wxt["method"], "exact")
        self.assertAlmostEqual(wxt["p_value"], 2.0 / 1024.0, places=12)

        # Underpowered n=3: best possible exact two-sided p = 2 / 8 = 0.25
        wx3 = soma_ab.wilcoxon_signed_rank([-1.0, -2.0, -3.0])
        self.assertAlmostEqual(wx3["p_value"], 0.25, places=12)

    def test_bootstrap_ci_is_deterministic(self):
        vals = [-20.0, -18.5, -21.0, -19.0, -22.5, -17.0, -20.5, -19.5]
        c1 = soma_ab.bootstrap_ci(vals, iters=500, seed=42)
        c2 = soma_ab.bootstrap_ci(vals, iters=500, seed=42)
        self.assertEqual(c1, c2)
        self.assertLess(c1[0], c1[1])

    def test_gates_all_win(self):
        report = soma_ab.evaluate_pairs(_make_winning_pairs(10))
        for bet in ("O1", "O2", "O3", "O4"):
            self.assertEqual(report["gates"][bet]["verdict"], "WIN", report["gates"][bet])

    def test_gates_kill_conditions(self):
        # O1 KILL: wasted I/O > 10%
        p = _make_winning_pairs(10)
        for row in p:
            row["on"]["wasted_io_pct"] = 15.0
        self.assertEqual(soma_ab.evaluate_pairs(p)["gates"]["O1"]["verdict"], "KILL")

        # O1 KILL: mem delta > 4 MiB
        p = _make_winning_pairs(10)
        for row in p:
            row["on"]["free_mib"] = row["off"]["free_mib"] - 8.0
        self.assertEqual(soma_ab.evaluate_pairs(p)["gates"]["O1"]["verdict"], "KILL")

        # O1 KILL: speedup < 1.25x
        p = _make_winning_pairs(10)
        for row in p:
            row["on"]["boot_kernel_to_desktop_ms"] = row["off"]["boot_kernel_to_desktop_ms"] * 0.9
            row["on"]["launch_jot_ms"] = row["off"]["launch_jot_ms"] * 0.9
        self.assertEqual(soma_ab.evaluate_pairs(p)["gates"]["O1"]["verdict"], "KILL")

        # O2 KILL: zebra_tps regression > 5%
        p = _make_winning_pairs(10)
        for row in p:
            row["on"]["zebra_tps"] = row["off"]["zebra_tps"] * 0.90
        self.assertEqual(soma_ab.evaluate_pairs(p)["gates"]["O2"]["verdict"], "KILL")

        # O2 KILL: null_sys regression > 3%
        p = _make_winning_pairs(10)
        for row in p:
            row["on"]["null_sys_p50_tsc"] = row["off"]["null_sys_p50_tsc"] * 1.05
        self.assertEqual(soma_ab.evaluate_pairs(p)["gates"]["O2"]["verdict"], "KILL")

        # O3 KILL: idle_pct regression
        p = _make_winning_pairs(10)
        for row in p:
            row["on"]["idle_pct"] = row["off"]["idle_pct"] - 0.5
        self.assertEqual(soma_ab.evaluate_pairs(p)["gates"]["O3"]["verdict"], "KILL")

        # O3 KILL: power drop < 5%
        p = _make_winning_pairs(10)
        for row in p:
            row["on"]["power_mw"] = row["off"]["power_mw"] * 0.98
        self.assertEqual(soma_ab.evaluate_pairs(p)["gates"]["O3"]["verdict"], "KILL")

        # O4 KILL: ctx < 2.0x
        p = _make_winning_pairs(10)
        for row in p:
            row["on"]["zebra_max_ctx_tokens"] = 6144.0
        self.assertEqual(soma_ab.evaluate_pairs(p)["gates"]["O4"]["verdict"], "KILL")

        # O4 KILL: evals accuracy drop > 2%
        p = _make_winning_pairs(10)
        for row in p:
            row["on"]["evals_accuracy_pct"] = row["off"]["evals_accuracy_pct"] - 3.5
        self.assertEqual(soma_ab.evaluate_pairs(p)["gates"]["O4"]["verdict"], "KILL")

    def test_underpowered_n3_is_inconclusive(self):
        report = soma_ab.evaluate_pairs(_make_winning_pairs(3))
        for bet in ("O1", "O2", "O3", "O4"):
            self.assertEqual(report["gates"][bet]["verdict"], "INCONCLUSIVE", report["gates"][bet])
        for m in report["metrics"]:
            self.assertEqual(m["verdict"], "INCONCLUSIVE")

    def test_missing_gate_metric_is_inconclusive(self):
        p = _make_winning_pairs(10)
        for row in p:
            del row["on"]["wasted_io_pct"]
            del row["on"]["evals_accuracy_pct"]
        report = soma_ab.evaluate_pairs(p)
        self.assertEqual(report["gates"]["O1"]["verdict"], "INCONCLUSIVE")
        self.assertEqual(report["gates"]["O4"]["verdict"], "INCONCLUSIVE")
        self.assertEqual(report["gates"]["O2"]["verdict"], "WIN")
        self.assertEqual(report["gates"]["O3"]["verdict"], "WIN")

    def test_cli_replay_json_roundtrip(self):
        pairs = _make_winning_pairs(10)
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            inp = t / "replay.json"
            out_json = t / "report.json"
            out_md = t / "report.md"
            inp.write_text(json.dumps({"pairs": pairs}), encoding="utf-8")
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools" / "bench" / "x17" / "soma_ab.py"),
                    "--replay-json",
                    str(inp),
                    "--out",
                    str(out_json),
                    "--md",
                    str(out_md),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(proc.returncode, 0)
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["pairs_count"], 10)
            self.assertEqual(rep["gates"]["O1"]["verdict"], "WIN")
            md = out_md.read_text(encoding="utf-8")
            self.assertIn("OFF median", md)
            self.assertIn("ON median", md)
            self.assertIn("95% CI", md)
            self.assertIn("p-value", md)
            self.assertIn("O1", md)
            self.assertIn("O4", md)

    def test_cli_replay_raw_logs_and_trials_format(self):
        trials = []
        for p in range(2):
            trials.append({"pair": p, "arm": "OFF", "order": "AB", "log": SAMPLE_LOG})
            trials.append({"pair": p, "arm": "ON", "order": "AB", "log": SAMPLE_LOG})
        pairs, forbids = soma_ab.load_replay_pairs({"trials": trials})
        self.assertEqual(len(pairs), 2)
        self.assertEqual(forbids, [])
        self.assertEqual(pairs[0]["off"]["zebra_tps"], 64.0)

    def test_soma_ab_check_toml_valid(self):
        path = ROOT / "scripts" / "x17" / "checks" / "soma-ab.toml"
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data["name"], "soma-ab")
        self.assertEqual(data["proof"], "P3")
        sends = [s["send"] for s in data["step"]]
        for needle in (
            "score boot",
            "sweep sched",
            "sweep ipc",
            "score mem",
            "score idle",
            "score power",
            "score launch jot",
            "display.frame.meter",
        ):
            self.assertTrue(any(needle in s for s in sends), f"missing step containing {needle!r}")
        for step in data["step"]:
            for rx in step.get("expect", []) + step.get("forbid", []):
                re.compile(rx)
            self.assertTrue(any("panic" in f.lower() for f in step.get("forbid", [])))


if __name__ == "__main__":
    unittest.main()
