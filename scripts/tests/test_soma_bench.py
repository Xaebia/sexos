#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for scripts/soma_bench.py and scripts/soma_qemu_gate.sh."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import platform
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
SOMA_BENCH_PY = SCRIPTS_DIR / "soma_bench.py"
SOMA_QEMU_GATE_SH = SCRIPTS_DIR / "soma_qemu_gate.sh"

sys.path.insert(0, str(SCRIPTS_DIR))
import soma_bench  # noqa: E402


def _make_report(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "host_arch": "arm64",
        "target_arch": "x86_64",
        "opt_level": "3",
        "black_box": True,
        "p50_ns": 100.0,
        "p99_ns": 250.0,
        "surprise_per_mj": 50.0,
        "turbo_kv_ratio": 4.0,
        "dma_coalesce_ratio": 8.0,
        "tinylfu_hit_pct": 92.0,
        "invariants_passed": True,
        "cross_crate_parity_ok": True,
        "turbo_kv_nan_inf_escapes": 0,
        "verifier_bypasses": 0,
        "torn_reads": 0,
    }
    base.update(overrides)
    return base


class SomaBenchCompareAndValidationTests(unittest.TestCase):
    def test_compare_reports_faster_and_ok(self) -> None:
        baseline = _make_report()
        current = _make_report(p50_ns=80.0, p99_ns=200.0, surprise_per_mj=60.0)
        res = soma_bench.compare_reports(baseline, current, max_regression_pct=15.0)
        self.assertTrue(res["passed"])
        self.assertEqual(res["regressed_metrics"], [])
        self.assertIn("geomean_speedup", res)
        self.assertGreater(res["geomean_speedup"], 1.0)
        by_key = {row["metric"]: row for row in res["rows"]}
        self.assertEqual(by_key["p50_ns"]["status"], "FASTER")
        self.assertEqual(by_key["turbo_kv_ratio"]["status"], "OK")

    def test_compare_reports_lower_is_better_regression(self) -> None:
        baseline = _make_report(p99_ns=200.0)
        current = _make_report(p99_ns=250.0)  # +25% > 15%
        res = soma_bench.compare_reports(baseline, current, max_regression_pct=15.0)
        self.assertFalse(res["passed"])
        self.assertEqual(res["regressed_metrics"], ["p99_ns"])
        row = next(r for r in res["rows"] if r["metric"] == "p99_ns")
        self.assertEqual(row["status"], "REGRESSION")
        self.assertAlmostEqual(row["delta_pct"], 25.0, places=3)

    def test_compare_reports_higher_is_better_regression(self) -> None:
        baseline = _make_report(tinylfu_hit_pct=90.0)
        current = _make_report(tinylfu_hit_pct=70.0)  # -22.22% > 15%
        res = soma_bench.compare_reports(baseline, current, max_regression_pct=15.0)
        self.assertFalse(res["passed"])
        self.assertEqual(res["regressed_metrics"], ["tinylfu_hit_pct"])

    def test_compare_reports_rejects_nan_inf_and_negative_threshold(self) -> None:
        baseline = _make_report()
        current = _make_report()
        for bad in (float("nan"), float("inf"), float("-inf"), -1.0):
            with self.assertRaises(soma_bench.BenchError):
                soma_bench.compare_reports(baseline, current, max_regression_pct=bad)

    def test_compare_reports_rejects_nan_inf_and_negative_metrics(self) -> None:
        baseline = _make_report()
        for bad_val in (float("nan"), float("inf"), float("-inf"), -0.5, True, "123", None):
            with self.assertRaises(soma_bench.BenchError):
                soma_bench.compare_reports(
                    baseline, _make_report(p50_ns=bad_val), max_regression_pct=15.0
                )
        for bad_base in (float("nan"), 0.0, -5.0):
            with self.assertRaises(soma_bench.BenchError):
                soma_bench.compare_reports(
                    _make_report(p50_ns=bad_base), _make_report(), max_regression_pct=15.0
                )

    def test_compare_reports_fails_on_safety_invariant(self) -> None:
        baseline = _make_report()
        current = _make_report(torn_reads=1, invariants_passed=False)
        res = soma_bench.compare_reports(baseline, current, max_regression_pct=15.0)
        self.assertFalse(res["passed"])
        self.assertEqual(res["regressed_metrics"], [])
        self.assertTrue(res.get("safety_failures"))

    def test_load_json_object_rejects_non_finite_constants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for token in ("NaN", "Infinity", "-Infinity"):
                path = Path(tmp) / f"bad_{token}.json"
                path.write_text(f'{{"p50_ns": {token}}}\n', encoding="utf-8")
                with self.assertRaises(soma_bench.BenchError):
                    soma_bench.load_json_object(path, "bad")

    def test_detect_release_opt_level_dynamic_and_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Default when no Cargo.toml specifies opt-level
            lvl, src = soma_bench.detect_release_opt_level(root, environ={})
            self.assertEqual(lvl, "3")
            self.assertEqual(src, "cargo release default")

            # Reads [profile.release] only, ignores [profile.release.package.*]
            (root / "Cargo.toml").write_text(
                '[profile.release.package.foo]\nopt-level = "z"\n\n'
                "[profile.release]\npanic = \"abort\"\n",
                encoding="utf-8",
            )
            lvl, _ = soma_bench.detect_release_opt_level(root, environ={})
            self.assertEqual(lvl, "3")

            # Reads explicit [profile.release] opt-level
            (root / "Cargo.toml").write_text(
                '[profile.release]\nopt-level = "s"\n', encoding="utf-8"
            )
            lvl, src = soma_bench.detect_release_opt_level(root, environ={})
            self.assertEqual(lvl, "s")
            self.assertIn("Cargo.toml", src)

            # Env override wins and rejects opt-level=0
            lvl, src = soma_bench.detect_release_opt_level(
                root, environ={"SOMA_BENCH_OPT_LEVEL": "3"}
            )
            self.assertEqual(lvl, "3")
            self.assertEqual(src, "SOMA_BENCH_OPT_LEVEL")
            with self.assertRaises(soma_bench.BenchError):
                soma_bench.detect_release_opt_level(
                    root, environ={"SOMA_BENCH_OPT_LEVEL": "0"}
                )

    def test_host_prototype_only_flag(self) -> None:
        self.assertTrue(soma_bench._is_host_prototype_only("arm64"))
        self.assertTrue(soma_bench._is_host_prototype_only("aarch64"))
        self.assertFalse(soma_bench._is_host_prototype_only("x86_64"))
        self.assertFalse(soma_bench._is_host_prototype_only("AMD64"))

    def test_extract_metrics_block_rejects_nan(self) -> None:
        metrics = soma_bench.extract_metrics_block(_make_report())
        self.assertEqual(len(metrics), len(soma_bench.METRIC_SPECS))
        for item in metrics.values():
            self.assertTrue(math.isfinite(item["value"]))
        with self.assertRaises(soma_bench.BenchError):
            soma_bench.extract_metrics_block(_make_report(dma_coalesce_ratio=float("nan")))

    def test_cli_rejects_bad_max_regression_pct_and_cleans_target(self) -> None:
        tmp_target = Path(tempfile.gettempdir()) / f"soma-bench-test-clean-{os.getpid()}"
        tmp_target.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env["SOMA_BENCH_TARGET_DIR"] = str(tmp_target)
        proc = subprocess.run(
            [sys.executable, str(SOMA_BENCH_PY), "--max-regression-pct", "-5", "--skip-e2e"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("--max-regression-pct", proc.stderr)
        # /tmp symlink-safe: soma_bench cleans /tmp/* targets on exit via finally.
        if soma_bench._is_safe_tmp_target(tmp_target):
            self.assertFalse(tmp_target.exists())

    def test_missing_e2e_skip_mode_json_schema_mocked_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_repo = Path(tmp) / "repo"
            for rel in (
                soma_bench.RUST_ABI_REL,
                soma_bench.C_HEADER_REL,
                soma_bench.KERNEL_ADVISORY_REL,
                *(rel for _, rel in soma_bench.REQUIRED_MIRROR_RELS),
            ):
                p = fake_repo / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("// fixture\n", encoding="utf-8")

            fake_gate = fake_repo / "soma-bench-gate"
            fake_gate.write_text("#!/bin/sh\n", encoding="utf-8")
            target_dir = Path("/tmp") / f"soma-bench-unit-{os.getpid()}"

            def fake_run(
                cmd: list[str], cwd: Path, env: dict[str, str] | None = None, timeout: int = 300
            ) -> subprocess.CompletedProcess[str]:
                self.assertIn("check-abi-parity", cmd)
                self.assertIn("--skip-missing-mirrors", cmd)
                out = json.dumps(
                    {
                        "passed": True,
                        "checked_sources": [
                            "rust-abi",
                            "c-header",
                            "kernel-advisory",
                            "extra-mirror:soma_router.rs",
                            "extra-mirror:abi.rs (re-exported from sex_soma_abi)",
                            "extra-mirror:jepa.rs (re-exported from sex_soma_abi)",
                        ],
                        "skipped_sources": [
                            "extra-mirror:soma_dvfs.rs (crates/sex-amd-pm/src/soma_dvfs.rs)"
                        ],
                        "mismatches": [],
                    }
                )
                return subprocess.CompletedProcess(cmd, 0, out, "")

            out_json = Path(tmp) / "result.json"
            with (
                mock.patch.dict(os.environ, {"SOMA_BENCH_TARGET_DIR": str(target_dir)}),
                mock.patch.object(soma_bench, "_build_binary", return_value=fake_gate),
                mock.patch.object(soma_bench, "_run_cmd", side_effect=fake_run),
            ):
                rc = soma_bench.main(
                    ["--repo", str(fake_repo), "--skip-e2e", "--json", "--out", str(out_json)]
                )

            self.assertEqual(rc, 0)
            self.assertFalse(target_dir.exists())
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema_version"], 1)
            self.assertTrue(payload["passed"])
            self.assertTrue(payload["ok"])
            self.assertFalse(payload["regression"])
            self.assertEqual(payload["abi_mismatches"], 0)
            self.assertEqual(payload["gates"]["e2e_mode"], "skipped")
            self.assertEqual(payload["opt_level"], "3")
            self.assertEqual(payload["environment"]["opt_level"], "3")
            self.assertEqual(
                payload["host_prototype_only"],
                platform.machine().lower() not in ("x86_64", "amd64"),
            )
            self.assertTrue(payload["environment"]["target_dir_cleaned"])
            self.assertEqual(len(payload["gates"]["abi_parity"]["skipped_sources"]), 1)

    def test_required_mirror_missing_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_repo = Path(tmp) / "repo"
            p = fake_repo / soma_bench.RUST_ABI_REL
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("// only rust abi\n", encoding="utf-8")
            with self.assertRaises(soma_bench.BenchError):
                soma_bench.run_abi_parity(fake_repo / "gate", fake_repo)

    def test_compare_reports_rejects_delta_pct_overflow(self) -> None:
        baseline = _make_report(p50_ns=1e-308)
        current = _make_report(p50_ns=1e308)
        with self.assertRaises(soma_bench.BenchError):
            soma_bench.compare_reports(baseline, current, max_regression_pct=15.0)

        with tempfile.TemporaryDirectory() as tmp:
            base_path = Path(tmp) / "base.json"
            curr_path = Path(tmp) / "curr.json"
            base_path.write_text(json.dumps(baseline), encoding="utf-8")
            curr_path.write_text(json.dumps(current), encoding="utf-8")
            target_dir = Path("/tmp") / f"soma-bench-overflow-{os.getpid()}"
            fake_gate = Path(tmp) / "gate"
            fake_gate.write_text("#!/bin/sh\n", encoding="utf-8")

            def fake_run(
                cmd: list[str], cwd: Path, env: dict[str, str] | None = None, timeout: int = 300
            ) -> subprocess.CompletedProcess[str]:
                if "check-abi-parity" in cmd:
                    return subprocess.CompletedProcess(
                        cmd,
                        0,
                        json.dumps(
                            {
                                "passed": True,
                                "checked_sources": ["rust-abi"],
                                "skipped_sources": [],
                                "mismatches": [],
                            }
                        ),
                        "",
                    )
                if "check-report" in cmd:
                    return subprocess.CompletedProcess(
                        cmd,
                        0,
                        json.dumps({"passed": True, "failures": [], "warnings": []}),
                        "",
                    )
                raise AssertionError(f"unexpected cmd: {cmd}")

            fake_repo = Path(tmp) / "repo"
            for rel in (
                soma_bench.RUST_ABI_REL,
                soma_bench.C_HEADER_REL,
                soma_bench.KERNEL_ADVISORY_REL,
                *(rel for _, rel in soma_bench.REQUIRED_MIRROR_RELS),
            ):
                p = fake_repo / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("// fixture\n", encoding="utf-8")

            with (
                mock.patch.dict(os.environ, {"SOMA_BENCH_TARGET_DIR": str(target_dir)}),
                mock.patch.object(soma_bench, "_build_binary", return_value=fake_gate),
                mock.patch.object(soma_bench, "_run_cmd", side_effect=fake_run),
            ):
                rc = soma_bench.main(
                    [
                        "--repo",
                        str(fake_repo),
                        "--from-json",
                        str(curr_path),
                        "--compare",
                        str(base_path),
                        "--json",
                    ]
                )
            self.assertEqual(rc, 2)

    def test_check_e2e_safety_invariants_rejects_missing_zero_keys(self) -> None:
        for key in soma_bench.SAFETY_ZERO_KEYS:
            report = _make_report()
            del report[key]
            failures = soma_bench.check_e2e_safety_invariants(report)
            self.assertTrue(failures, msg=f"expected failure when `{key}` is missing")
            self.assertTrue(any(key in f for f in failures), msg=failures)

    def test_load_json_object_rejects_oversized_file(self) -> None:
        self.assertEqual(soma_bench.MAX_JSON_BYTES, 16 * 1024 * 1024)
        with tempfile.TemporaryDirectory() as tmp:
            big = Path(tmp) / "oversized.json"
            with big.open("wb") as f:
                f.truncate(soma_bench.MAX_JSON_BYTES + 1)
            with self.assertRaises(soma_bench.BenchError):
                soma_bench.load_json_object(big, "oversized")

            # Also verify bounded read rejects files that grow past stat().st_size
            fake_stat = mock.MagicMock(st_size=10, st_mode=stat.S_IFREG | 0o644)
            with mock.patch.object(Path, "stat", return_value=fake_stat):
                with self.assertRaisesRegex(soma_bench.BenchError, r"> 16777216 bytes"):
                    soma_bench.load_json_object(big, "grown")

    def test_run_e2e_multi_unlinks_stale_outputs_before_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target_dir = Path(tmp)
            stale_warmup = target_dir / "wave2_e2e_warmup.json"
            stale_run0 = target_dir / "wave2_e2e_run_0.json"
            stale_warmup.write_text(json.dumps(_make_report()), encoding="utf-8")
            stale_run0.write_text(json.dumps(_make_report()), encoding="utf-8")

            observed_warmup_exists: list[bool] = []
            observed_run0_exists: list[bool] = []

            def fake_run(
                cmd: list[str], cwd: Path, env: dict[str, str] | None = None, timeout: int = 300
            ) -> subprocess.CompletedProcess[str]:
                out_path = Path(cmd[cmd.index("--out") + 1])
                if out_path == stale_warmup:
                    observed_warmup_exists.append(out_path.exists())
                elif out_path == stale_run0:
                    observed_run0_exists.append(out_path.exists())
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with mock.patch.object(soma_bench, "_run_cmd", side_effect=fake_run):
                with self.assertRaises(soma_bench.BenchError):
                    soma_bench._run_e2e_multi(
                        e2e_bin=target_dir / "soma-os-e2e",
                        repo_root=target_dir,
                        target_dir=target_dir,
                        env={},
                        runs=1,
                        warmup=1,
                    )

            self.assertEqual(observed_warmup_exists, [False])
            self.assertEqual(observed_run0_exists, [False])

    def test_no_stale_hardcoded_opt_level_2(self) -> None:
        src = SOMA_BENCH_PY.read_text(encoding="utf-8")
        self.assertNotIn('"opt_level": "2"', src)
        self.assertNotIn("'opt_level': '2'", src)


class SomaQemuGateTests(unittest.TestCase):
    def test_help_exits_0_and_lists_markers(self) -> None:
        self.assertTrue(os.access(SOMA_QEMU_GATE_SH, os.X_OK))
        proc = subprocess.run(
            [str(SOMA_QEMU_GATE_SH), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertIn("[kernel.spawn.soma] id=80", proc.stdout)
        self.assertIn("[boot.soma.advisory]", proc.stdout)
        self.assertIn("[soma.ready] pd=80", proc.stdout)
        self.assertIn("PANIC", proc.stdout)

    def test_bad_args_exit_2(self) -> None:
        cases = (
            ["--unknown-flag"],
            ["--timeout"],
            ["--timeout", "abc"],
            ["--timeout", "0"],
            ["--timeout", "-10"],
            ["--timeout=nope"],
        )
        for args in cases:
            proc = subprocess.run(
                [str(SOMA_QEMU_GATE_SH), *args],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 2, msg=f"args={args} stderr={proc.stderr}")

    def _run_gate_with_log(self, log_bytes: bytes) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scripts = root / "scripts"
            logs = root / "logs"
            scripts.mkdir()
            logs.mkdir()
            gate = scripts / "soma_qemu_gate.sh"
            shutil.copy2(SOMA_QEMU_GATE_SH, gate)
            gate.chmod(0o755)
            log_file = logs / "qemu-latest.log"
            log_file.write_bytes(log_bytes)
            harness = scripts / "qemu_harness.sh"
            harness.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
            harness.chmod(0o755)
            return subprocess.run(
                [str(gate), "--timeout", "5"],
                capture_output=True,
                text=True,
                check=False,
            )

    def test_valid_log_passes(self) -> None:
        log = (
            b"[kernel.spawn.soma] id=80\n"
            b"[boot.soma.advisory] ok\n"
            b"[soma.ready] pd=80 advisory_va=0xdeadbeef\n"
        )
        proc = self._run_gate_with_log(log)
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        self.assertIn("[soma.qemu.gate] PASS", proc.stdout)

    def test_anchored_pd_and_id_rejects_800(self) -> None:
        bad_id = (
            b"[kernel.spawn.soma] id=800\n"
            b"[boot.soma.advisory] ok\n"
            b"[soma.ready] pd=80 advisory_va=0x1000\n"
        )
        proc = self._run_gate_with_log(bad_id)
        self.assertNotEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)

        bad_pd = (
            b"[kernel.spawn.soma] id=80\n"
            b"[boot.soma.advisory] ok\n"
            b"[soma.ready] pd=800 advisory_va=0x1000\n"
        )
        proc = self._run_gate_with_log(bad_pd)
        self.assertNotEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)

    def test_second_soma_ready_line_zero_advisory_va_fails(self) -> None:
        log = (
            b"[kernel.spawn.soma] id=80\n"
            b"[boot.soma.advisory] ok\n"
            b"[soma.ready] pd=80 advisory_va=0x1000\n"
            b"[soma.ready] pd=80 advisory_va=0x0\n"
        )
        proc = self._run_gate_with_log(log)
        self.assertNotEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        self.assertIn("null", proc.stderr)

    def test_nul_bytes_in_serial_log_handled_as_text(self) -> None:
        good_with_nul = (
            b"\x00\x00[kernel.spawn.soma] id=80\x00\n"
            b"[boot.soma.advisory]\x00ok\n"
            b"[soma.ready] pd=80\x00advisory_va=0x1234\n"
        )
        proc = self._run_gate_with_log(good_with_nul)
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)

        bad_with_nul_panic = good_with_nul + b"\x00PANIC: boom\n"
        proc2 = self._run_gate_with_log(bad_with_nul_panic)
        self.assertNotEqual(proc2.returncode, 0, msg=proc2.stdout + proc2.stderr)
        self.assertIn("PANIC", proc2.stderr)

        null_va_split_by_nul = (
            b"[kernel.spawn.soma] id=80\n"
            b"[boot.soma.advisory] ok\n"
            b"[soma.ready] pd=80 advisory_va=0x0\x001\n"
        )
        proc3 = self._run_gate_with_log(null_va_split_by_nul)
        self.assertNotEqual(proc3.returncode, 0, msg=proc3.stdout + proc3.stderr)
        self.assertIn("null", proc3.stderr)


if __name__ == "__main__":
    unittest.main()
