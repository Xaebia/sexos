#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for scripts/x17_chaos_and_scoreboard.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import x17_chaos_and_scoreboard as x17  # noqa: E402


LINUX_RAW_LOG = """[facts] kernel=6.17.0-5-generic distro=Ubuntu_25.10
[boot] firmware_ms=4200
[boot] loader_ms=1000
[boot] total_ms=17000
[micro] name=null_syscall p50_cyc=190 p50_ns=82 p99_cyc=260 p99_ns=113
[micro] name=ipc_pipe p50_cyc=9000 p50_ns=3900 p99_cyc=18000 p99_ns=7800
[micro] name=disk_read bytes=2147483648 ms=1100 mib_s_x10=18618
[micro] name=small_save p50_us=920 max_us=1400
[micro] name=frame_p50 p50_us=6200
"""


class TestX17ChaosAndScoreboard(unittest.TestCase):
    def test_parse_tether_scoreboard_log(self):
        metrics = x17.parse_tether_scoreboard_log(x17.MOCK_TETHER_LOG)
        self.assertEqual(metrics["os_boot_ms"], 2100.0)
        self.assertEqual(metrics["null_syscall_ns"], 76.0)
        self.assertEqual(metrics["ipc_roundtrip_ns"], 1388.0)
        self.assertEqual(metrics["direct_nvme_mib_s"], 2026.3)
        self.assertEqual(metrics["durable_small_save_us"], 640.0)
        self.assertEqual(metrics["desktop_frame_p50_us"], 3400.0)

    def test_frame_meter_ms_fallback_converts_to_us(self):
        log = "[display.frame.meter] frames=640 last_ms=7 p50=7 p95=9 p99=12 max_ms=20 slow=0\n"
        metrics = x17.parse_tether_scoreboard_log(log)
        self.assertEqual(metrics["desktop_frame_p50_us"], 7000.0)

    def test_structured_x17_score_override(self):
        log = "[x17.score] os_boot_ms=1950 null_syscall_ns=71 direct_nvme_mib_s=2100.5\n"
        metrics = x17.parse_tether_scoreboard_log(log)
        self.assertEqual(metrics["os_boot_ms"], 1950.0)
        self.assertEqual(metrics["null_syscall_ns"], 71.0)
        self.assertEqual(metrics["direct_nvme_mib_s"], 2100.5)

    def test_parse_linux_log_and_json_baseline(self):
        parsed = x17.parse_linux_log(LINUX_RAW_LOG)
        self.assertEqual(parsed["metrics"]["boot_os_ms"], 11800.0)
        self.assertEqual(parsed["metrics"]["null_syscall_ns"], 82.0)
        self.assertEqual(parsed["metrics"]["ipc_roundtrip_ns"], 3900.0)
        self.assertEqual(parsed["metrics"]["disk_read_mib_s"], 1861.8)
        self.assertEqual(parsed["metrics"]["small_save_us"], 920.0)
        self.assertEqual(parsed["metrics"]["frame_p50_us"], 6200.0)
        self.assertEqual(parsed["facts"]["distro"], "Ubuntu_25.10")

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "linux.json"
            p.write_text(json.dumps({"when": "2026-12-06", "metrics": {"frame_p50_ms": 6.5}}), encoding="utf-8")
            loaded = x17.load_linux_baseline(baseline_json=p)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["metrics"]["frame_p50_us"], 6500.0)

    def test_speedup_math_lower_and_higher(self):
        # Lower-is-better: Linux 11800ms / SexOS 2100ms = 5.619x ahead
        r_low = x17.compute_speedup("lower", 2100.0, 11800.0)
        self.assertAlmostEqual(r_low, 11800.0 / 2100.0, places=5)
        # Higher-is-better: SexOS 2026.3 / Linux 1861.8 = 1.088x ahead
        r_high = x17.compute_speedup("higher", 2026.3, 1861.8)
        self.assertAlmostEqual(r_high, 2026.3 / 1861.8, places=5)
        # Behind case: SexOS slower on lower-is-better -> < 1.0
        r_behind = x17.compute_speedup("lower", 200.0, 100.0)
        self.assertAlmostEqual(r_behind, 0.5, places=5)
        # Missing or zero returns None
        self.assertIsNone(x17.compute_speedup("lower", None, 100.0))
        self.assertIsNone(x17.compute_speedup("lower", 0.0, 100.0))
        self.assertIsNone(x17.compute_speedup("higher", 100.0, 0.0))

    def test_scoreboard_m1_and_v1_target_gating(self):
        metrics = x17.parse_tether_scoreboard_log(x17.MOCK_TETHER_LOG)
        sb_m1 = x17.evaluate_scoreboard(metrics, linux_baseline=x17.MOCK_LINUX_BASELINE, gate_target="m1")
        self.assertTrue(sb_m1["passed"])
        self.assertEqual(sb_m1["ahead_count"], 6)
        self.assertEqual(sb_m1["compared_count"], 6)

        sb_v1 = x17.evaluate_scoreboard(metrics, linux_baseline=x17.MOCK_LINUX_BASELINE, gate_target="1.0")
        self.assertTrue(sb_v1["passed"])

        # Regress direct_nvme_mib_s to pass M1 (>=500) but miss 1.0 (>=1800)
        slower_nvme = dict(metrics, direct_nvme_mib_s=950.0)
        self.assertTrue(x17.evaluate_scoreboard(slower_nvme, gate_target="m1")["passed"])
        sb_v1_fail = x17.evaluate_scoreboard(slower_nvme, gate_target="1.0")
        self.assertFalse(sb_v1_fail["passed"])
        self.assertTrue(any("direct_nvme_mib_s" in f for f in sb_v1_fail["failures"]))

    def test_scoreboard_missing_metric_refusal(self):
        metrics = x17.parse_tether_scoreboard_log(x17.MOCK_TETHER_LOG)
        del metrics["durable_small_save_us"]
        sb = x17.evaluate_scoreboard(metrics, gate_target="m1")
        self.assertFalse(sb["passed"])
        self.assertTrue(any("durable_small_save_us" in f and "missing" in f for f in sb["failures"]))

    def test_chaos_gate_all_six_services_pass(self):
        parsed = x17.parse_chaos_log(x17.MOCK_TETHER_LOG)
        chaos = x17.evaluate_chaos(parsed)
        self.assertTrue(chaos["passed"])
        self.assertEqual(chaos["global_kernel_panics"], 0)
        self.assertEqual([r["service"] for r in chaos["rows"]], list(x17.CHAOS_SERVICES))
        self.assertTrue(all(r["passed"] for r in chaos["rows"]))

    def test_chaos_sla_breach_refusal(self):
        bad_log = x17.MOCK_TETHER_LOG.replace(
            "service=sexnet recovery_ms=215",
            "service=sexnet recovery_ms=501",
        )
        chaos = x17.evaluate_chaos(x17.parse_chaos_log(bad_log))
        self.assertFalse(chaos["passed"])
        self.assertTrue(any("sexnet" in f and "501" in f for f in chaos["failures"]))

    def test_chaos_per_service_kernel_panic_refusal(self):
        bad_log = x17.MOCK_TETHER_LOG.replace(
            "service=sexgpu-nv recovery_ms=184 kernel_panics=0",
            "service=sexgpu-nv recovery_ms=184 kernel_panics=1",
        )
        chaos = x17.evaluate_chaos(x17.parse_chaos_log(bad_log))
        self.assertFalse(chaos["passed"])
        self.assertTrue(any("sexgpu-nv" in f and "kernel_panics=1" in f for f in chaos["failures"]))

    def test_chaos_global_kernel_panic_marker_refusal(self):
        bad_log = x17.MOCK_TETHER_LOG + "\n[kernel.panic] double fault in ring 0\n"
        chaos = x17.evaluate_chaos(x17.parse_chaos_log(bad_log))
        self.assertFalse(chaos["passed"])
        self.assertGreaterEqual(chaos["global_kernel_panics"], 1)
        self.assertTrue(any("global:" in f for f in chaos["failures"]))

    def test_chaos_leaked_lease_refusal(self):
        bad_log = x17.MOCK_TETHER_LOG.replace(
            "service=sexfiles recovery_ms=240 kernel_panics=0 leaked_leases=0",
            "service=sexfiles recovery_ms=240 kernel_panics=0 leaked_leases=2",
        )
        chaos = x17.evaluate_chaos(x17.parse_chaos_log(bad_log))
        self.assertFalse(chaos["passed"])
        self.assertTrue(any("sexfiles" in f and "leaked_leases=2" in f for f in chaos["failures"]))

    def test_chaos_fail_closed_refusal(self):
        bad_log = x17.MOCK_TETHER_LOG.replace(
            "service=sexdisplay recovery_ms=112 kernel_panics=0 leaked_leases=0 fail_closed_ok=1",
            "service=sexdisplay recovery_ms=112 kernel_panics=0 leaked_leases=0 fail_closed_ok=0",
        )
        chaos = x17.evaluate_chaos(x17.parse_chaos_log(bad_log))
        self.assertFalse(chaos["passed"])
        self.assertTrue(any("sexdisplay" in f and "fail_closed_ok=False" in f for f in chaos["failures"]))

    def test_chaos_missing_service_refusal(self):
        lines = [ln for ln in x17.MOCK_TETHER_LOG.splitlines() if "service=silk-shell" not in ln]
        chaos = x17.evaluate_chaos(x17.parse_chaos_log("\n".join(lines)))
        self.assertFalse(chaos["passed"])
        self.assertTrue(any("silk-shell" in f and "missing" in f for f in chaos["failures"]))

    def test_cli_mock_log_json_out_and_markdown_rendering(self):
        with tempfile.TemporaryDirectory() as tmp:
            json_out = Path(tmp) / "receipt.json"
            md_out = Path(tmp) / "receipt.md"
            rc = x17.main(
                [
                    "--mock-log",
                    "--gate-target",
                    "1.0",
                    "--image",
                    "test/x17-420",
                    "--when",
                    "2026-12-07 04:00 UTC",
                    "--json-out",
                    str(json_out),
                    "--md-out",
                    str(md_out),
                    "--quiet",
                ]
            )
            self.assertEqual(rc, 0)
            receipt = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertTrue(receipt["passed"])
            self.assertEqual(receipt["hardware"], "Alienware x17 R1")
            self.assertEqual(receipt["image"], "test/x17-420")
            self.assertEqual(len(receipt["scoreboard"]["rows"]), 6)
            self.assertEqual(len(receipt["chaos"]["rows"]), 6)

            md = md_out.read_text(encoding="utf-8")
            self.assertIn("## Alienware x17 R1 Tether Scoreboard & Kill-a-Driver Proof", md)
            self.assertIn("**PASS**", md)
            self.assertIn("SexOS ahead on 6 of 6 metrics measured on both.", md)
            self.assertIn("**5.62× ahead**", md)
            for svc in x17.CHAOS_SERVICES:
                self.assertIn(f"| `{svc}` |", md)

    def test_cli_tether_cmd_execution_and_failure_exit_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_log_path = Path(tmp) / "bad.log"
            bad_log_path.write_text(
                x17.MOCK_TETHER_LOG.replace("service=sexbell recovery_ms=68", "service=sexbell recovery_ms=750"),
                encoding="utf-8",
            )
            cmd = f"{sys.executable} -c \"import pathlib,sys; print(pathlib.Path(sys.argv[1]).read_text())\" {bad_log_path}"
            json_out = Path(tmp) / "fail.json"
            rc = x17.main(["--tether-cmd", cmd, "--json-out", str(json_out), "--quiet"])
            self.assertEqual(rc, 1)
            receipt = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertFalse(receipt["passed"])
            self.assertFalse(receipt["chaos"]["passed"])
            self.assertTrue(receipt["scoreboard"]["passed"])


if __name__ == "__main__":
    unittest.main()
