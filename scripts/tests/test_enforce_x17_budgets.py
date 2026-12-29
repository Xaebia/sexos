#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for the fail-closed x17 numeric performance regression gate."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "perf" / "enforce_x17_budgets.py"
BUDGETS_PATH = REPO_ROOT / "docs" / "perf" / "x17" / "baseline_budgets.json"
HISTORY_PATH = REPO_ROOT / "docs" / "perf" / "x17" / "history.jsonl"

sys.path.insert(0, str(REPO_ROOT / "scripts" / "perf"))
import enforce_x17_budgets as gate  # noqa: E402


VALID_LIVE_SERIAL_LOG = """\
remote> score boot
score boot firmware_ms=4100 kernel_to_desktop_ms=894 desktop_ms=4994 tsc_mhz=2304
remote> sweep sched
sweep sched (N=64, tsc~2304 MHz):
  null_sys   p50=   175 (   76ns) p95=   200 p99=   240 (  104ns) max=   350
  get_ticks  p50=   140 (   60ns) p95=   160 p99=   180 (   78ns) max=   260
  sys_yield  p50=   908 (  394ns) p95=   980 p99=  1050 (  455ns) max=  1400
remote> sweep ipc
  pdx102     p50=  4780 ( 2075ns) p95=  5000 p99=  5400 ( 2343ns) max=  7100
remote> score mem
score mem free_mib=30257 kernel_heap_kib=4096 programs_mib=220 programs_peak_mib=300
remote> score idle
score idle pct_x10=932 cores=16 over_ms=2000
"""

VALID_COMPACT_SERIAL_LOG = """\
score boot firmware_ms=4100 kernel_to_desktop_ms=894 desktop_ms=4994 tsc_mhz=2304
null_sys p50=76
sys_yield p50=394
pdx102 p50=2075
score mem free_mib=30257 kernel_heap_kib=4096
score idle pct_x10=932 cores=16
"""


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _load_latest_history() -> dict:
    lines = [ln for ln in HISTORY_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return json.loads(lines[-1])


class TestEnforceX17Budgets(unittest.TestCase):
    def test_baseline_budgets_schema_and_anchor(self) -> None:
        raw = json.loads(BUDGETS_PATH.read_text(encoding="utf-8"))
        self.assertEqual(raw["baseline_image"], "test/x17-581-v637")
        budgets = gate.load_budgets(BUDGETS_PATH)
        m = budgets["metrics"]
        self.assertEqual(m["boot_os_ms"]["limit"], 1050.0)
        self.assertEqual(m["launch_editor_ms"]["limit"], 60.0)
        self.assertEqual(m["null_syscall_ns"]["limit"], 90.0)
        self.assertEqual(m["yield_ns"]["limit"], 450.0)
        self.assertEqual(m["ipc_roundtrip_ns"]["limit"], 2300.0)
        self.assertEqual(m["disk_read_mib_s"]["limit"], 750.0)
        self.assertEqual(m["disk_read_shared_mib_s"]["limit"], 520.0)
        self.assertEqual(m["small_save_us"]["limit"], 1900.0)
        self.assertEqual(m["idle_pct"]["limit"], 88.0)
        self.assertEqual(m["nvk_speed_alu_gflops_med"]["limit"], 10500.0)
        self.assertEqual(m["nvk_scene_fps"]["limit"], 1800.0)

    def test_live_history_latest_entry_passes(self) -> None:
        proc = _run_cli("--history", str(HISTORY_PATH))
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        self.assertIn("x17 perf gate [history]: PASS", proc.stdout)
        self.assertIn("test/x17-581-v637", proc.stdout)

        proc_json = _run_cli("--history", str(HISTORY_PATH), "--json")
        self.assertEqual(proc_json.returncode, 0, msg=proc_json.stdout + proc_json.stderr)
        payload = json.loads(proc_json.stdout)
        self.assertEqual(payload["status"], "PASS")
        self.assertEqual(payload["failed_count"], 0)
        self.assertEqual(payload["missing_count"], 0)
        self.assertEqual(payload["baseline_image"], "test/x17-581-v637")
        self.assertGreaterEqual(payload["checked_count"], 12)

    def test_synthetic_10x_regressions_fail_closed(self) -> None:
        base_entry = _load_latest_history()
        cases = [
            ("metrics", "ipc_roundtrip_ns", 20750.0),
            ("metrics", "boot_os_ms", 8940),
            ("metrics", "null_syscall_ns", 760.0),
            ("metrics", "disk_read_mib_s", 83.7),
            ("metrics", "yield_ns", 3940.0),
            ("metrics", "launch_editor_ms", 500.0),
            ("metrics", "disk_read_shared_mib_s", 59.75),
            ("metrics", "small_save_us", 16550.0),
            ("metrics", "idle_pct", 9.3),
            ("extra", "nvk_speed_alu_gflops_med", 1168),
            ("extra", "nvk_scene_fps", 206),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for section, key, regressed_val in cases:
                with self.subTest(metric=key, value=regressed_val):
                    entry = copy.deepcopy(base_entry)
                    entry[section][key] = regressed_val
                    path = Path(tmp) / f"reg_{key}.jsonl"
                    path.write_text(json.dumps(entry) + "\n", encoding="utf-8")

                    proc = _run_cli("--history", str(path), "--json")
                    self.assertEqual(proc.returncode, 1, msg=f"{key} should fail: {proc.stdout}")
                    payload = json.loads(proc.stdout)
                    self.assertEqual(payload["status"], "FAIL")
                    self.assertEqual(payload["failed_count"], 1)
                    self.assertTrue(
                        any(f.startswith(f"{key}:") for f in payload["failures"]),
                        msg=payload["failures"],
                    )

    def test_missing_required_history_metric_fails_closed(self) -> None:
        entry = _load_latest_history()
        del entry["metrics"]["ipc_roundtrip_ns"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "missing_ipc.jsonl"
            path.write_text(json.dumps(entry) + "\n", encoding="utf-8")
            proc = _run_cli("--history", str(path), "--json")
            self.assertEqual(proc.returncode, 1)
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["status"], "FAIL")
            self.assertEqual(payload["missing_count"], 1)
            self.assertTrue(any("ipc_roundtrip_ns: MISSING" in f for f in payload["failures"]))

    def test_invalid_non_numeric_metric_fails_closed(self) -> None:
        entry = _load_latest_history()
        entry["metrics"]["boot_os_ms"] = "not-a-number"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad_boot.jsonl"
            path.write_text(json.dumps(entry) + "\n", encoding="utf-8")
            proc = _run_cli("--history", str(path), "--json")
            self.assertEqual(proc.returncode, 1)
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["status"], "FAIL")
            self.assertEqual(payload["missing_count"], 1)

    def test_valid_live_and_compact_serial_transcripts_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for name, transcript in (
                ("live.log", VALID_LIVE_SERIAL_LOG),
                ("compact.log", VALID_COMPACT_SERIAL_LOG),
            ):
                with self.subTest(transcript=name):
                    path = Path(tmp) / name
                    path.write_text(transcript, encoding="utf-8")
                    proc = _run_cli("--serial-log", str(path), "--json")
                    self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
                    payload = json.loads(proc.stdout)
                    self.assertEqual(payload["status"], "PASS")
                    self.assertEqual(payload["passed_count"], 6)
                    self.assertEqual(payload["failed_count"], 0)
                    self.assertEqual(payload["missing_count"], 0)

    def test_degraded_pdx102_serial_log_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Bare compact format: pdx102 p50=9999
            compact_bad = VALID_COMPACT_SERIAL_LOG.replace("pdx102 p50=2075", "pdx102 p50=9999")
            p1 = Path(tmp) / "compact_bad.log"
            p1.write_text(compact_bad, encoding="utf-8")
            proc1 = _run_cli("--serial-log", str(p1), "--json")
            self.assertEqual(proc1.returncode, 1)
            payload1 = json.loads(proc1.stdout)
            self.assertEqual(payload1["status"], "FAIL")
            self.assertTrue(any("ipc_roundtrip_ns: 9999" in f for f in payload1["failures"]))

            # Live Spindle format with cycles + (9999ns)
            live_bad = VALID_LIVE_SERIAL_LOG.replace(
                "pdx102     p50=  4780 ( 2075ns)",
                "pdx102     p50= 23037 ( 9999ns)",
            )
            p2 = Path(tmp) / "live_bad.log"
            p2.write_text(live_bad, encoding="utf-8")
            proc2 = _run_cli("--serial-log", str(p2), "--json")
            self.assertEqual(proc2.returncode, 1)
            payload2 = json.loads(proc2.stdout)
            self.assertEqual(payload2["status"], "FAIL")
            self.assertTrue(any("ipc_roundtrip_ns: 9999" in f for f in payload2["failures"]))

    def test_missing_score_idle_fails_closed(self) -> None:
        without_idle = "\n".join(
            line for line in VALID_LIVE_SERIAL_LOG.splitlines() if "score idle" not in line
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "no_idle.log"
            path.write_text(without_idle + "\n", encoding="utf-8")
            proc = _run_cli("--serial-log", str(path), "--json")
            self.assertEqual(proc.returncode, 1)
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["status"], "FAIL")
            self.assertEqual(payload["missing_count"], 1)
            self.assertTrue(any("idle_pct: MISSING" in f for f in payload["failures"]))

    def test_uncalibrated_zero_ns_does_not_silently_pass(self) -> None:
        # 410 cycles at 2304 MHz is ~177.95 ns (> 90 ns ceiling) even if firmware prints (0ns).
        uncal = VALID_LIVE_SERIAL_LOG.replace(
            "null_sys   p50=   175 (   76ns)",
            "null_sys   p50=   410 (    0ns)",
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "uncal.log"
            path.write_text(uncal, encoding="utf-8")
            proc = _run_cli("--serial-log", str(path), "--json")
            self.assertEqual(proc.returncode, 1)
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["status"], "FAIL")
            self.assertTrue(any(f.startswith("null_syscall_ns:") for f in payload["failures"]))

    def test_forbid_pattern_in_serial_log_fails_closed(self) -> None:
        cases = [
            ("page_fault.log", "KERNEL PAGE FAULT at rip=0xffffffff80001234"),
            ("rust_panicked.log", "thread 'main' panicked at apps/spindle/src/main.rs:42:9"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for name, line in cases:
                with self.subTest(case=name):
                    path = Path(tmp) / name
                    path.write_text(VALID_LIVE_SERIAL_LOG + "\n" + line + "\n", encoding="utf-8")
                    proc = _run_cli("--serial-log", str(path), "--json")
                    self.assertEqual(proc.returncode, 1)
                    payload = json.loads(proc.stdout)
                    self.assertEqual(payload["status"], "FAIL")
                    self.assertEqual(len(payload["forbid_hits"]), 1)

    def test_dead_zero_counter_fails_closed(self) -> None:
        cases = [
            (
                "live_zero.log",
                VALID_LIVE_SERIAL_LOG.replace(
                    "null_sys   p50=   175 (   76ns)",
                    "null_sys   p50=     0 (    0ns)",
                ),
            ),
            (
                "compact_zero.log",
                VALID_COMPACT_SERIAL_LOG.replace("null_sys p50=76", "null_sys p50=0"),
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for name, transcript in cases:
                with self.subTest(case=name):
                    path = Path(tmp) / name
                    path.write_text(transcript, encoding="utf-8")
                    proc = _run_cli("--serial-log", str(path), "--json")
                    self.assertEqual(proc.returncode, 1)
                    payload = json.loads(proc.stdout)
                    self.assertEqual(payload["status"], "FAIL")
                    self.assertEqual(payload["missing_count"], 1)
                    self.assertTrue(
                        any("dead zero counter" in hit for hit in payload["forbid_hits"]),
                        msg=payload["forbid_hits"],
                    )

    def test_uncalibrated_zero_ns_without_tsc_mhz_fails_closed(self) -> None:
        no_tsc = VALID_LIVE_SERIAL_LOG.replace(" tsc_mhz=2304", "").replace(
            "null_sys   p50=   175 (   76ns)",
            "null_sys   p50=   410 (    0ns)",
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "uncal_no_tsc.log"
            path.write_text(no_tsc, encoding="utf-8")
            proc = _run_cli("--serial-log", str(path), "--json")
            self.assertEqual(proc.returncode, 1)
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["status"], "FAIL")
            self.assertTrue(
                any("no tsc_mhz" in hit for hit in payload["forbid_hits"]),
                msg=payload["forbid_hits"],
            )

    def test_gate_input_error_returns_exit_code_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "does_not_exist.jsonl"
            proc_missing = _run_cli("--history", str(missing), "--json")
            self.assertEqual(proc_missing.returncode, 2)
            self.assertEqual(json.loads(proc_missing.stdout)["status"], "ERROR")

            malformed = Path(tmp) / "bad.jsonl"
            malformed.write_text("{not valid json\n", encoding="utf-8")
            proc_bad = _run_cli("--history", str(malformed))
            self.assertEqual(proc_bad.returncode, 2)
            self.assertIn("x17 perf gate ERROR:", proc_bad.stderr)

    def test_compare_baseline_delta_printout(self) -> None:
        history_lines = [ln for ln in HISTORY_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
        older_entry = history_lines[0]  # test/x17-379
        with tempfile.TemporaryDirectory() as tmp:
            prev_path = Path(tmp) / "prev.jsonl"
            prev_path.write_text(older_entry + "\n", encoding="utf-8")

            proc_tbl = _run_cli("--history", str(HISTORY_PATH), "--compare-baseline", str(prev_path))
            self.assertEqual(proc_tbl.returncode, 0, msg=proc_tbl.stdout + proc_tbl.stderr)
            self.assertIn("compare baseline: test/x17-379", proc_tbl.stdout)
            self.assertIn("vs Comp", proc_tbl.stdout)

            proc_json = _run_cli(
                "--history", str(HISTORY_PATH), "--compare-baseline", str(prev_path), "--json"
            )
            self.assertEqual(proc_json.returncode, 0)
            payload = json.loads(proc_json.stdout)
            self.assertEqual(payload["compare"]["image"], "test/x17-379")
            boot_row = next(r for r in payload["results"] if r["key"] == "boot_os_ms")
            self.assertEqual(boot_row["compare_value"], 5207.0)
            self.assertLess(boot_row["delta_vs_compare_pct"], -80.0)


if __name__ == "__main__":
    unittest.main()
