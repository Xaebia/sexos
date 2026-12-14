#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for scripts/x9_zero_copy_bench_gate.py."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO / "scripts" / "x9_zero_copy_bench_gate.py"
SPEC = importlib.util.spec_from_file_location("x9_zero_copy_bench_gate", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
gate = importlib.util.module_from_spec(SPEC)
sys.modules["x9_zero_copy_bench_gate"] = gate
SPEC.loader.exec_module(gate)


def _create_minimal_core_repo(root: Path) -> None:
    """Copy the required present core modules into a temp workspace for isolated tests."""
    for spec in gate.REPO_MODULE_SPECS:
        if not spec.unmerged:
            src = REPO / spec.rel_path
            dst = root / spec.rel_path
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)


class X9ZeroCopyBenchGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="sexos-x9-gate-test-")
        self.addCleanup(self.tmp.cleanup)
        self.tmp_path = Path(self.tmp.name)

    def test_self_test_passes_and_skips_unmerged_crates_gracefully(self) -> None:
        report = gate.run_self_test(root=REPO)
        self.assertTrue(report["passed"])
        self.assertEqual(report["summary"]["failed_budgets"], 0)
        self.assertEqual(report["summary"]["hooks_failed"], 0)
        self.assertGreaterEqual(report["summary"]["hooks_passed"], 7)

    def test_inprocess_hooks_verify_all_x9_invariants(self) -> None:
        inproc = gate.run_inprocess_python_hooks()
        self.assertTrue(inproc["all_passed"])
        by_name = {h["name"]: h for h in inproc["hooks"]}
        self.assertLessEqual(by_name["wire_framing_codec"]["wire_footprint_raw_bytes"], 264.0)
        self.assertLessEqual(by_name["wire_framing_codec"]["wire_footprint_enc_bytes"], 330.0)
        self.assertLessEqual(by_name["sxui_wasm_compactness"]["sxui_wasm_footprint_bytes"], 2048.0)
        self.assertEqual(by_name["zero_copy_pku_arena"]["same_host_payload_copies"], 0.0)
        self.assertEqual(by_name["pku_wd0_invariant"]["tier0_syscall_traps"], 0.0)
        self.assertTrue(by_name["pku_wd0_invariant"]["wd0_enforced"])
        self.assertLessEqual(by_name["sxmg_cutover_sla"]["sxmg_live_cutover_ms"], 15.0)

    def test_budget_boundary_pass_and_fail_enforcement(self) -> None:
        passing_boundary = {
            "metrics": {
                "wire_footprint_raw_bytes": 264.0,
                "wire_footprint_enc_bytes": 330.0,
                "wire_cond_hit_raw_bytes": 224.0,
                "wire_lz4_4k_bytes": 512.0,
                "sxui_wasm_footprint_bytes": 2048.0,
                "framing_throughput_mops": 30.0,
                "tier0_pku_callgate_cycles": 84.0,
                "tier0_pku_callgate_ns": 28.0,
                "tier0_syscall_traps": 0.0,
                "same_host_rpc_p50_ns": 120.0,
                "same_host_payload_copies": 0.0,
                "zero_copy_4m_handoff_ns": 500.0,
                "sxmg_live_cutover_ms": 15.0,
            }
        }
        ok_report = gate.run_gate(root=REPO, external_payload=passing_boundary)
        self.assertTrue(ok_report["passed"], ok_report["budgets"])

        failing_cases = [
            ("wire_footprint_raw_bytes", 265.0),
            ("wire_footprint_enc_bytes", 331.0),
            ("wire_cond_hit_raw_bytes", 225.0),
            ("wire_lz4_4k_bytes", 513.0),
            ("sxui_wasm_footprint_bytes", 2049.0),
            ("framing_throughput_mops", 29.9),
            ("tier0_pku_callgate_cycles", 85.0),
            ("tier0_pku_callgate_ns", 29.0),
            ("tier0_syscall_traps", 1.0),
            ("same_host_rpc_p50_ns", 121.0),
            ("same_host_payload_copies", 1.0),
            ("zero_copy_4m_handoff_ns", 501.0),
            ("sxmg_live_cutover_ms", 15.1),
        ]
        for budget_id, bad_value in failing_cases:
            with self.subTest(budget_id=budget_id, bad_value=bad_value):
                rep = gate.run_gate(root=REPO, external_payload={"metrics": {budget_id: bad_value}})
                self.assertFalse(rep["passed"])
                failed = [b["id"] for b in rep["budgets"] if b["status"] == "fail"]
                self.assertIn(budget_id, failed)

    def test_regression_detection_and_tolerance(self) -> None:
        baseline = {
            "metrics": {
                "wire_footprint_raw_bytes": 180.0,
                "framing_throughput_mops": 40.0,
                "same_host_payload_copies": 0.0,
            }
        }
        # Within 20% tolerance -> pass
        within = {
            "metrics": {
                "wire_footprint_raw_bytes": 210.0,  # +16.67%
                "framing_throughput_mops": 33.0,    # -17.50%
                "same_host_payload_copies": 0.0,
            }
        }
        rep_ok = gate.run_gate(root=REPO, external_payload=within, baseline_payload=baseline, max_regression_pct=20.0)
        self.assertTrue(rep_ok["passed"])
        self.assertEqual(rep_ok["summary"]["regressions"], 0)

        # Exceeds 20% tolerance on both le and ge + exact invariant
        regressed = {
            "metrics": {
                "wire_footprint_raw_bytes": 225.0,  # +25%
                "framing_throughput_mops": 31.0,    # -22.5%
                "same_host_payload_copies": 1.0,    # eq violation
            }
        }
        rep_fail = gate.run_gate(root=REPO, external_payload=regressed, baseline_payload=baseline, max_regression_pct=20.0)
        self.assertFalse(rep_fail["passed"])
        reg_ids = {r["id"] for r in rep_fail["regressions"]}
        self.assertEqual(
            reg_ids,
            {"wire_footprint_raw_bytes", "framing_throughput_mops", "same_host_payload_copies"},
        )

    def test_x9_bench_json_ingestion(self) -> None:
        x9_bench_out = {
            "suite": "sex-x9-fast",
            "benchmarks": [
                {"bench_id": "framing_throughput", "x9_value": 34.93},
                {"bench_id": "wire_footprint", "x9_value": 240.0, "x9_cond_bytes": 192.0, "x9_lz4_4k_bytes": 462.0},
                {"bench_id": "same_host_rpc_latency", "x9_value": 92.0, "x9_p50_ns": 92.0},
                {"bench_id": "zero_copy_4m_handoff", "x9_value": 210.0, "x9_bytes_copied": 0},
                {"bench_id": "sxui_delta_vs_json", "x9_value": 112.0},
                {
                    "bench_id": "tier0_pku_callgate",
                    "modeled_hw_cycles": 84,
                    "modeled_hw_wrpkru_ns": 28,
                    "syscall_traps": 0,
                },
            ],
        }
        rep = gate.run_gate(root=REPO, external_payload=x9_bench_out)
        self.assertTrue(rep["passed"])
        by_id = {b["id"]: b for b in rep["budgets"]}
        self.assertEqual(by_id["framing_throughput_mops"]["source"], "x9_bench_json")
        self.assertEqual(by_id["wire_footprint_enc_bytes"]["metric_value"], 306.0)
        self.assertEqual(by_id["zero_copy_4m_handoff_ns"]["metric_value"], 210.0)

        # If x9-bench reports non-zero copy or >84 cycles, gate must fail
        bad_x9_bench = {
            "suite": "sex-x9-fast",
            "benchmarks": [
                {"bench_id": "zero_copy_4m_handoff", "x9_value": 210.0, "x9_bytes_copied": 4194304},
                {"bench_id": "tier0_pku_callgate", "modeled_hw_cycles": 120, "modeled_hw_wrpkru_ns": 40, "syscall_traps": 1},
            ],
        }
        rep_bad = gate.run_gate(root=REPO, external_payload=bad_x9_bench)
        self.assertFalse(rep_bad["passed"])
        failed = {b["id"] for b in rep_bad["budgets"] if b["status"] == "fail"}
        self.assertTrue(
            {"same_host_payload_copies", "tier0_pku_callgate_cycles", "tier0_pku_callgate_ns", "tier0_syscall_traps"} <= failed
        )

    def test_present_vs_unmerged_repo_hooks(self) -> None:
        synth = self.tmp_path / "repo"
        _create_minimal_core_repo(synth)

        # All core modules present, unmerged skipped -> pass
        rep_ok = gate.run_gate(root=synth, require_all_crates=False)
        self.assertTrue(rep_ok["passed"])
        self.assertGreater(rep_ok["summary"]["hooks_skipped"], 0)

        # Require all crates when unmerged are absent -> fail
        rep_req = gate.run_gate(root=synth, require_all_crates=True)
        self.assertFalse(rep_req["passed"])
        self.assertGreater(rep_req["summary"]["hooks_failed"], 0)

        # Add an unmerged crate with a broken invariant -> must fail strictly even without require_all_crates
        callgate = synth / "crates" / "sex-pku-callgate" / "src" / "lib.rs"
        callgate.parent.mkdir(parents=True, exist_ok=True)
        callgate.write_text("pub const NORMAL_ROUNDTRIP_CYCLES: u64 = 200;\n", encoding="utf-8")
        rep_tampered = gate.run_gate(root=synth, require_all_crates=False)
        self.assertFalse(rep_tampered["passed"])
        hook_map = {h["name"]: h for h in rep_tampered["repo_hooks"]}
        self.assertEqual(hook_map["sex-pku-callgate"]["status"], "fail")

        # Fix the unmerged crate invariants -> must pass strictly
        callgate.write_text(
            "pub const NORMAL_ROUNDTRIP_CYCLES: u64 = 84;\n// ENDBR64 + WRPKRU trampoline\n",
            encoding="utf-8",
        )
        rep_fixed = gate.run_gate(root=synth, require_all_crates=False)
        self.assertTrue(rep_fixed["passed"])
        hook_map_fixed = {h["name"]: h for h in rep_fixed["repo_hooks"]}
        self.assertEqual(hook_map_fixed["sex-pku-callgate"]["status"], "pass")

    def test_cli_json_markdown_files_and_exit_codes(self) -> None:
        out_json = self.tmp_path / "report.json"
        out_md = self.tmp_path / "report.md"

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = gate.main([
                "--self-test",
                "--json",
                "--out-json",
                str(out_json),
                "--out-md",
                str(out_md),
            ])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["passed"])
        self.assertEqual(json.loads(out_json.read_text(encoding="utf-8"))["summary"]["failed_budgets"], 0)
        md = out_md.read_text(encoding="utf-8")
        self.assertIn("# X9 Zero-Copy Benchmark & CI Proof Gate (PASS)", md)
        self.assertIn("`wire_footprint_raw_bytes`", md)

        # CLI --check-budgets --markdown with failing input must exit 1
        bad_in = self.tmp_path / "bad_input.json"
        bad_in.write_text(json.dumps({"metrics": {"sxmg_live_cutover_ms": 22.5}}), encoding="utf-8")
        md_buf = io.StringIO()
        with contextlib.redirect_stdout(md_buf):
            rc_fail = gate.main(["--check-budgets", "--markdown", "--input", str(bad_in)])
        self.assertEqual(rc_fail, 1)
        self.assertIn("# X9 Zero-Copy Benchmark & CI Proof Gate (FAIL)", md_buf.getvalue())
        self.assertIn("**FAIL**", md_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
