#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for the fail-closed x17 numeric performance regression gate."""

from __future__ import annotations

import copy
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "perf" / "enforce_x17_budgets.py"
BUDGETS_PATH = REPO_ROOT / "docs" / "perf" / "x17" / "baseline_budgets.json"
HISTORY_PATH = REPO_ROOT / "docs" / "perf" / "x17" / "history.jsonl"
PRE_MQ_SCRIPT = REPO_ROOT / "scripts" / "pre_mq_gate.py"
RUN_CHECKS_SCRIPT = REPO_ROOT / "scripts" / "x17" / "run_checks.py"
SPEED_RACE_TOML = REPO_ROOT / "scripts" / "x17" / "checks" / "mw5-n14-speed-race.toml"
DRIVER_FUZZ_YML = REPO_ROOT / ".github" / "workflows" / "driver-fuzz.yml"

sys.path.insert(0, str(REPO_ROOT / "scripts" / "perf"))
import enforce_x17_budgets as gate  # noqa: E402


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_temp_repo(root: Path) -> str:
    root.mkdir(parents=True, exist_ok=True)
    _git(root, "init", "-b", "master")
    _git(root, "config", "user.name", "Test User")
    _git(root, "config", "user.email", "test@example.invalid")
    (root / "README.md").write_text("base\n", encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-m", "base")
    return _git(root, "rev-parse", "HEAD")


class _MockTether:
    def __init__(self, replies: dict[str, str], log_tail: str = "") -> None:
        self.replies = replies
        self.log_tail = log_tail
        self.dry = False

    def connected(self) -> bool:
        return True

    def log_size(self) -> int:
        return 0

    def log_since(self, _at: int) -> str:
        return self.log_tail

    def run(self, *args, timeout: int = 120) -> tuple[int, str]:
        if args[0] == "send":
            cmd = args[1]
            return 0, f"remote> {cmd}\n{self.replies.get(cmd, 'remote: unknown command.\n')}"
        return 0, "ok\n"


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

    def test_has_perf_markers_distinguishes_perf_and_bringup_logs(self) -> None:
        raw_prefixed = """\
score boot firmware_ms=4100 kernel_to_desktop_ms=894 desktop_ms=4994 tsc_mhz=2304
[spindle.sweep.line]   null_sys   p50=   175 (   76ns) p95=   200 p99=   240 (  104ns) max=   350
[spindle.sweep.line]   sys_yield  p50=   908 (  394ns) p95=   980 p99=  1050 (  455ns) max=  1400
[spindle.sweep.line]   pdx102     p50=  4780 ( 2075ns) p95=  5000 p99=  5400 ( 2343ns) max=  7100
score mem free_mib=30257 kernel_heap_kib=4096
score idle pct_x10=932 cores=16 over_ms=2000
"""
        self.assertTrue(gate.has_perf_markers(VALID_LIVE_SERIAL_LOG))
        self.assertTrue(gate.has_perf_markers(VALID_COMPACT_SERIAL_LOG))
        self.assertTrue(gate.has_perf_markers(raw_prefixed))
        self.assertTrue(
            gate.has_perf_markers(
                "kernel_to_desktop_ms=894\n[spindle.sweep.sched] null_sys_ns=76\n"
            )
        )
        # False positives that must stay skipped:
        self.assertFalse(
            gate.has_perf_markers(
                "Usage: sweep sched [N] | sweep ipc [N] | sweep nvme [PATH] | sweep all [PATH]\n"
            )
        )
        self.assertFalse(
            gate.has_perf_markers(
                "score boot firmware_ms=800 kernel_to_desktop_ms=1400 desktop_ms=2200 tsc_mhz=2304\n"
            )
        )
        self.assertFalse(
            gate.has_perf_markers("note: run score boot and sweep sched after reboot\n")
        )
        self.assertFalse(gate.has_perf_markers("underscore_score_boot_note\n"))
        sample_fixture = REPO_ROOT / "scripts" / "tests" / "fixtures" / "hw_report_x17_sample.txt"
        self.assertTrue(sample_fixture.is_file())
        self.assertFalse(gate.has_perf_markers(sample_fixture.read_text(encoding="utf-8")))

    def test_spindle_sweep_line_prefixed_serial_log_passes_and_fails_closed(self) -> None:
        raw_prefixed = """\
score boot firmware_ms=4100 kernel_to_desktop_ms=894 desktop_ms=4994 tsc_mhz=2304
[spindle.sweep.line]   null_sys   p50=   175 (   76ns) p95=   200 p99=   240 (  104ns) max=   350
[spindle.sweep.line]   sys_yield  p50=   908 (  394ns) p95=   980 p99=  1050 (  455ns) max=  1400
[spindle.sweep.line]   pdx102     p50=  4780 ( 2075ns) p95=  5000 p99=  5400 ( 2343ns) max=  7100
score mem free_mib=30257 kernel_heap_kib=4096
score idle pct_x10=932 cores=16 over_ms=2000
"""
        with tempfile.TemporaryDirectory() as tmp:
            ok_path = Path(tmp) / "prefixed_ok.log"
            ok_path.write_text(raw_prefixed, encoding="utf-8")
            proc_ok = _run_cli("--serial-log", str(ok_path), "--json")
            self.assertEqual(proc_ok.returncode, 0, msg=proc_ok.stdout + proc_ok.stderr)
            payload_ok = json.loads(proc_ok.stdout)
            self.assertEqual(payload_ok["status"], "PASS")
            self.assertEqual(payload_ok["passed_count"], 6)
            self.assertEqual(payload_ok["missing_count"], 0)
            by_key = {r["key"]: r["value"] for r in payload_ok["results"]}
            self.assertEqual(by_key["null_syscall_ns"], 76.0)
            self.assertEqual(by_key["yield_ns"], 394.0)
            self.assertEqual(by_key["ipc_roundtrip_ns"], 2075.0)

            bad_path = Path(tmp) / "prefixed_bad.log"
            bad_path.write_text(
                raw_prefixed.replace("pdx102     p50=  4780 ( 2075ns)", "pdx102     p50= 11520 ( 5000ns)"),
                encoding="utf-8",
            )
            proc_bad = _run_cli("--serial-log", str(bad_path), "--json")
            self.assertEqual(proc_bad.returncode, 1, msg=proc_bad.stdout + proc_bad.stderr)
            payload_bad = json.loads(proc_bad.stdout)
            self.assertEqual(payload_bad["status"], "FAIL")
            self.assertTrue(any("ipc_roundtrip_ns: 5000" in f for f in payload_bad["failures"]))

            # Bonus ^-anchored sweep disk/save lines also accept [spindle.sweep.line] prefix.
            ext_path = Path(tmp) / "prefixed_ext.log"
            ext_path.write_text(
                raw_prefixed
                + "[spindle.sweep.line]   whole 4096 KiB in 6ms -> 611840 KiB/s\n"
                + "[spindle.sweep.line]   save 1655 / 2000 us\n",
                encoding="utf-8",
            )
            obs, forbid_hits, _ = gate.parse_serial_log(ext_path)
            self.assertEqual(forbid_hits, [])
            self.assertEqual(obs["disk_read_shared_mib_s"], 597.5)
            self.assertEqual(obs["small_save_us"], 1655.0)

    def test_pre_mq_gate_registers_and_triggers_x17_budgets(self) -> None:
        pre_mq = _load_module("pre_mq_gate_x17_test", PRE_MQ_SCRIPT)
        trigger_hits = [
            "docs/perf/x17/history.jsonl",
            "docs/perf/x17/baseline_budgets.json",
            "scripts/perf/enforce_x17_budgets.py",
            "scripts/x17/checks/mw5-n14-speed-race.toml",
            "scripts/tests/test_enforce_x17_budgets.py",
            "hw-reports/x17r1/2026-12-29-1.txt",
        ]
        self.assertEqual(
            pre_mq.matches_path_patterns(trigger_hits, pre_mq.X17_BUDGET_TRIGGER_PATHS),
            sorted(trigger_hits),
        )
        self.assertEqual(
            pre_mq.matches_path_patterns(
                ["docs/perf/x17-notes.md", "hw-reports-old/a.txt", "crates/sex-web/src/chrome.rs"],
                pre_mq.X17_BUDGET_TRIGGER_PATHS,
            ),
            [],
        )

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            _init_temp_repo(repo)
            for rel in (
                "docs/perf/x17/baseline_budgets.json",
                "docs/perf/x17/history.jsonl",
                "scripts/perf/enforce_x17_budgets.py",
            ):
                dst = repo / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(REPO_ROOT / rel, dst)
            # Non-recursive smoke test file inside the temp repo.
            test_dst = repo / "scripts" / "tests" / "test_enforce_x17_budgets.py"
            test_dst.parent.mkdir(parents=True, exist_ok=True)
            test_dst.write_text(
                "import unittest\nclass Ok(unittest.TestCase):\n    def test_ok(self): self.assertTrue(True)\n",
                encoding="utf-8",
            )
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "seed x17 budget files")

            # Unrelated change -> SKIPPED.
            _git(repo, "checkout", "-B", "unrelated", "master")
            (repo / "unrelated.txt").write_text("hi\n", encoding="utf-8")
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "unrelated")
            skip_rep = pre_mq.run_gates(repo, base_ref="master", head_ref="unrelated")
            skip_chk = {c["name"]: c for c in skip_rep["checks"]}["x17_budgets"]
            self.assertEqual(skip_chk["status"], "SKIPPED")

            # Change to history.jsonl -> PASS.
            _git(repo, "checkout", "-B", "touch_history", "master")
            hist_path = repo / "docs" / "perf" / "x17" / "history.jsonl"
            hist_path.write_text(hist_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "touch history")
            pass_rep = pre_mq.run_gates(repo, base_ref="master", head_ref="touch_history")
            pass_chk = {c["name"]: c for c in pass_rep["checks"]}["x17_budgets"]
            self.assertEqual(pass_chk["status"], "PASS", msg=pass_chk)
            self.assertIn("budget(s) + unittest passed", pass_chk["summary"])

            # Change to mw5-n14-speed-race.toml -> triggers and catches regressed history.
            _git(repo, "checkout", "-B", "touch_toml", "master")
            toml_dst = repo / "scripts" / "x17" / "checks" / "mw5-n14-speed-race.toml"
            toml_dst.parent.mkdir(parents=True, exist_ok=True)
            toml_dst.write_text('name = "mw5-n14-speed-race"\n', encoding="utf-8")
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "touch mw5-n14-speed-race.toml")
            reg_entry = _load_latest_history()
            reg_entry["metrics"]["ipc_roundtrip_ns"] = 9999.0
            hist_path.write_text(json.dumps(reg_entry) + "\n", encoding="utf-8")
            fail_rep = pre_mq.run_gates(repo, base_ref="master", head_ref="touch_toml")
            fail_chk = {c["name"]: c for c in fail_rep["checks"]}["x17_budgets"]
            self.assertEqual(fail_chk["status"], "FAIL", msg=fail_chk)
            self.assertIn("ipc_roundtrip_ns", fail_chk["summary"])

            # Healthy history + failing unittest -> FAIL closed.
            shutil.copy2(HISTORY_PATH, hist_path)
            test_dst.write_text(
                "import unittest\nclass Bad(unittest.TestCase):\n    def test_bad(self): self.fail('boom')\n",
                encoding="utf-8",
            )
            ut_fail_rep = pre_mq.run_gates(repo, base_ref="master", head_ref="touch_toml")
            ut_fail_chk = {c["name"]: c for c in ut_fail_rep["checks"]}["x17_budgets"]
            self.assertEqual(ut_fail_chk["status"], "FAIL", msg=ut_fail_chk)
            self.assertIn("unittest failed", ut_fail_chk["summary"])

            # Contradictory exit 0 with status=FAIL JSON -> FAIL closed.
            (repo / "scripts" / "perf" / "enforce_x17_budgets.py").write_text(
                "import json\nprint(json.dumps({'status': 'FAIL', 'checked_count': 1, 'passed_count': 0, "
                "'failed_count': 1, 'missing_count': 0, 'forbid_hits': [], 'failures': ['ipc bad']}))\n",
                encoding="utf-8",
            )
            contra_rep = pre_mq.run_gates(repo, base_ref="master", head_ref="touch_toml")
            contra_chk = {c["name"]: c for c in contra_rep["checks"]}["x17_budgets"]
            self.assertEqual(contra_chk["status"], "FAIL", msg=contra_chk)
            self.assertIn("ipc bad", contra_chk["summary"])

            # passed_count != checked_count on exit 0 with status=PASS -> FAIL closed.
            (repo / "scripts" / "perf" / "enforce_x17_budgets.py").write_text(
                "import json\nprint(json.dumps({'status': 'PASS', 'checked_count': 6, 'passed_count': 5, "
                "'failed_count': 0, 'missing_count': 0, 'forbid_hits': [], 'failures': []}))\n",
                encoding="utf-8",
            )
            mismatch_rep = pre_mq.run_gates(repo, base_ref="master", head_ref="touch_toml")
            mismatch_chk = {c["name"]: c for c in mismatch_rep["checks"]}["x17_budgets"]
            self.assertEqual(mismatch_chk["status"], "FAIL", msg=mismatch_chk)

    def test_run_checks_mw5_n14_speed_race_enforces_numeric_budgets(self) -> None:
        run_checks = _load_module("x17_run_checks_budget_test", RUN_CHECKS_SCRIPT)
        toml_text = SPEED_RACE_TOML.read_text(encoding="utf-8")
        self.assertIn('budget_gate = "docs/perf/x17/baseline_budgets.json"', toml_text)

        healthy_replies = {
            "score boot": "score boot firmware_ms=4100 kernel_to_desktop_ms=894 desktop_ms=4994 tsc_mhz=2304\n",
            "sweep sched": (
                "  null_sys   p50=   175 (   76ns) p95=   200 p99=   240 (  104ns) max=   350\n"
                "  sys_yield  p50=   908 (  394ns) p95=   980 p99=  1050 (  455ns) max=  1400\n"
            ),
            "sweep ipc": "  pdx102     p50=  4780 ( 2075ns) p95=  5000 p99=  5400 ( 2343ns) max=  7100\n",
            "score mem": "score mem free_mib=30257 kernel_heap_kib=4096\n",
            "score idle": "score idle pct_x10=932 cores=16 over_ms=2000\n",
        }

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            ok_res = run_checks.run_check(_MockTether(healthy_replies), "mw5-n14-speed-race", toml_text, out)
            self.assertEqual(ok_res["result"], "pass", msg=ok_res)
            self.assertIn("x17 budget gate PASS", ok_res["detail"])

            regressed_cases = [
                (
                    "null_sys_500ns",
                    {**healthy_replies, "sweep sched": "null_sys p50=500ns\nsys_yield p50=394ns\n"},
                    "null_syscall_ns: 500",
                ),
                (
                    "boot_2500ms",
                    {
                        **healthy_replies,
                        "score boot": "score boot firmware_ms=4100 kernel_to_desktop_ms=2500 desktop_ms=6600 tsc_mhz=2304\n",
                    },
                    "boot_os_ms: 2500",
                ),
                (
                    "dead_zero_counter",
                    {**healthy_replies, "sweep sched": "null_sys p50=0\nsys_yield p50=394ns\n"},
                    "dead zero counter",
                ),
            ]
            for label, replies, expected in regressed_cases:
                with self.subTest(case=label):
                    res = run_checks.run_check(_MockTether(replies), "mw5-n14-speed-race", toml_text, out)
                    self.assertEqual(res["result"], "fail", msg=res)
                    self.assertIn(expected, res["detail"])

            # Async panic only in tether log_since() also fails closed.
            panic_res = run_checks.run_check(
                _MockTether(healthy_replies, log_tail="KERNEL PAGE FAULT at rip=0x10\n"),
                "mw5-n14-speed-race",
                toml_text,
                out,
            )
            self.assertEqual(panic_res["result"], "fail", msg=panic_res)
            self.assertIn("kernel page fault", panic_res["detail"])

            # Missing budget_gate file fails closed.
            bad_toml = toml_text.replace(
                "docs/perf/x17/baseline_budgets.json",
                "docs/perf/x17/does_not_exist.json",
            )
            miss_res = run_checks.run_check(_MockTether(healthy_replies), "mw5-n14-speed-race", bad_toml, out)
            self.assertEqual(miss_res["result"], "fail", msg=miss_res)
            self.assertIn("budget gate file not found", miss_res["detail"])

            # Strict JSON parsing rejects duplicate keys and NaN; passed_count != checked_count fails closed.
            with self.assertRaises(ValueError):
                run_checks._strict_json_loads('{"status": "PASS", "status": "FAIL"}')
            with self.assertRaises(ValueError):
                run_checks._strict_json_loads('{"status": "PASS", "val": NaN}')
            fake_root = out / "fake_repo"
            (fake_root / "scripts" / "perf").mkdir(parents=True)
            (fake_root / "docs" / "perf" / "x17").mkdir(parents=True)
            (fake_root / "docs" / "perf" / "x17" / "baseline_budgets.json").write_text("{}", encoding="utf-8")
            (fake_root / "scripts" / "perf" / "enforce_x17_budgets.py").write_text(
                "import json\nprint(json.dumps({'status': 'PASS', 'checked_count': 6, 'passed_count': 5, "
                "'failed_count': 0, 'missing_count': 0, 'forbid_hits': [], 'failures': []}))\n",
                encoding="utf-8",
            )
            old_root = run_checks.ROOT
            try:
                run_checks.ROOT = fake_root
                ok_mm, detail_mm = run_checks.run_budget_gate("docs/perf/x17/baseline_budgets.json", "x\n")
            finally:
                run_checks.ROOT = old_root
            self.assertFalse(ok_mm)
            self.assertIn("budget gate FAIL", detail_mm)

    def test_driver_fuzz_workflow_wires_x17_perf_budgets(self) -> None:
        raw = DRIVER_FUZZ_YML.read_text(encoding="utf-8")
        ruby = shutil.which("ruby")
        if ruby is not None:
            proc = subprocess.run(
                [
                    ruby,
                    "-ryaml",
                    "-rjson",
                    "-e",
                    "doc = YAML.load_file(ARGV[0]); puts JSON.generate(doc)",
                    str(DRIVER_FUZZ_YML),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            doc = json.loads(proc.stdout)
            for event in ("pull_request", "push"):
                paths = doc["on"][event]["paths"]
                self.assertIn("docs/perf/x17/**", paths, event)
                self.assertIn("scripts/perf/enforce_x17_budgets.py", paths, event)
                self.assertIn("scripts/tests/test_enforce_x17_budgets.py", paths, event)
            steps = doc["jobs"]["hw-report"]["steps"]
            budget_steps = [s for s in steps if s.get("name") == "Enforce x17 numeric perf budgets"]
            self.assertEqual(len(budget_steps), 1)
            run_body = budget_steps[0]["run"]
        else:
            self.assertEqual(raw.count("docs/perf/x17/**"), 2)
            self.assertEqual(raw.count("scripts/perf/enforce_x17_budgets.py"), 2)
            self.assertEqual(raw.count("scripts/tests/test_enforce_x17_budgets.py"), 3)
            run_body = raw
        self.assertIn("scripts/tests/test_enforce_x17_budgets.py", run_body)
        self.assertIn("--budgets docs/perf/x17/baseline_budgets.json --history docs/perf/x17/history.jsonl", run_body)
        self.assertIn("${GITHUB_STEP_SUMMARY:-/dev/null}", run_body)
        self.assertIn("gate.has_perf_markers", run_body)
        self.assertIn("--serial-log", run_body)
        self.assertIn("failed = []", run_body)
        self.assertIn("failing x17 perf reports:", run_body)

        # Replay the exact embedded hw-reports scan snippet against multiple failing + non-perf files.
        marker = "PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY'\n"
        self.assertIn(marker, run_body)
        py_snippet = run_body.split(marker, 1)[1].split("\nPY", 1)[0]
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            hw = troot / "hw-reports" / "x17r1"
            hw.mkdir(parents=True)
            shutil.copytree(REPO_ROOT / "scripts" / "perf", troot / "scripts" / "perf")
            (troot / "docs" / "perf" / "x17").mkdir(parents=True)
            shutil.copy2(BUDGETS_PATH, troot / "docs" / "perf" / "x17" / "baseline_budgets.json")
            (hw / "usage_only.txt").write_text(
                "Usage: sweep sched [N] | sweep ipc [N]\n", encoding="utf-8"
            )
            (hw / "p18_partial.txt").write_text(
                "score boot firmware_ms=800 kernel_to_desktop_ms=1400\n", encoding="utf-8"
            )
            (hw / "bad_one.txt").write_text(
                VALID_COMPACT_SERIAL_LOG.replace("pdx102 p50=2075", "pdx102 p50=9999"),
                encoding="utf-8",
            )
            (hw / "bad_two.txt").write_text(
                VALID_COMPACT_SERIAL_LOG.replace("kernel_to_desktop_ms=894", "kernel_to_desktop_ms=2500"),
                encoding="utf-8",
            )
            summary_path = troot / "step_summary.md"
            env = {**__import__("os").environ, "GITHUB_STEP_SUMMARY": str(summary_path)}
            replay = subprocess.run(
                [sys.executable, "-c", py_snippet],
                cwd=str(troot),
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(replay.returncode, 1, msg=replay.stdout + replay.stderr)
            self.assertIn("2 report(s) checked, 2 failed", replay.stdout)
            self.assertIn("skip non-perf report: hw-reports/x17r1/usage_only.txt", replay.stdout)
            self.assertIn("skip non-perf report: hw-reports/x17r1/p18_partial.txt", replay.stdout)
            self.assertIn("bad_one.txt", replay.stderr)
            self.assertIn("bad_two.txt", replay.stderr)
            summary_txt = summary_path.read_text(encoding="utf-8")
            self.assertIn("bad_one.txt", summary_txt)
            self.assertIn("bad_two.txt", summary_txt)


if __name__ == "__main__":
    unittest.main()
