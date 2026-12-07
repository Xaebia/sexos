#!/usr/bin/env python3
"""Unit tests for scripts/classify_pr_tier.py."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import classify_pr_tier as cpt  # noqa: E402


class TestClassifyPrTier(unittest.TestCase):
    def test_fast_tier_docs_only(self) -> None:
        res = cpt.classify_paths(
            [
                "docs/ci/TWO_TIER_MERGE_QUEUE.md",
                "docs/ci/RUNNER_POOLS.md",
            ]
        )
        self.assertEqual(res.tier, cpt.TIER_FAST)
        self.assertEqual(res.required_jobs, ("changes",))
        self.assertLess(res.estimated_minutes, 10)
        self.assertFalse(res.needs_x17_or_replay)
        self.assertEqual(res.matched_paths_count, 2)

    def test_fast_tier_app_only(self) -> None:
        res = cpt.classify_paths(
            [
                "apps/abacus/src/main.rs",
                "apps/abacus/Cargo.toml",
                "apps/quil/src/editor.rs",
            ]
        )
        self.assertEqual(res.tier, cpt.TIER_FAST)
        self.assertEqual(res.required_jobs, ("changes", "host"))
        self.assertLess(res.estimated_minutes, 10)
        self.assertFalse(res.needs_x17_or_replay)

    def test_fast_tier_host_only_crates(self) -> None:
        res = cpt.classify_paths(
            [
                "crates/aftercare-core/src/lib.rs",
                "crates/batik-core/src/blend.rs",
                "crates/sex-arch-aarch64/src/lib.rs",
            ]
        )
        self.assertEqual(res.tier, cpt.TIER_FAST)
        self.assertEqual(res.required_jobs, ("changes", "host"))
        self.assertLess(res.estimated_minutes, 10)
        self.assertFalse(res.needs_x17_or_replay)

    def test_fast_tier_fuzz_seeds_a14_and_script_tests(self) -> None:
        res = cpt.classify_paths(
            [
                "fuzz/seeds/http/seed01.bin",
                "scripts/a14/sim_boot.py",
                "scripts/a14_host_sim.py",
                "scripts/tests/test_classify_pr_tier.py",
            ]
        )
        self.assertEqual(res.tier, cpt.TIER_FAST)
        self.assertEqual(res.required_jobs, ("changes", "host"))
        self.assertLess(res.estimated_minutes, 10)
        self.assertFalse(res.needs_x17_or_replay)

    def test_system_tier_kernel_and_servers(self) -> None:
        res_kernel = cpt.classify_paths(["kernel/src/sched/deadline.rs"])
        self.assertEqual(res_kernel.tier, cpt.TIER_SYSTEM)
        self.assertIn("image", res_kernel.required_jobs)
        self.assertIn("boot", res_kernel.required_jobs)
        self.assertIn("build", res_kernel.required_jobs)
        self.assertFalse(res_kernel.needs_x17_or_replay)

        res_server = cpt.classify_paths(["servers/silkbar/src/idle_wake.rs"])
        self.assertEqual(res_server.tier, cpt.TIER_SYSTEM)
        self.assertIn("image", res_server.required_jobs)
        self.assertFalse(res_server.needs_x17_or_replay)

    def test_system_tier_shared_crates_pdx_and_kernel_rules(self) -> None:
        for path in (
            "crates/sex-pdx/src/lib.rs",
            "crates/sex-kernel-rules/src/lib.rs",
            "crates/sex-iommu/src/table.rs",
        ):
            with self.subTest(path=path):
                res = cpt.classify_paths([path])
                self.assertEqual(res.tier, cpt.TIER_SYSTEM)
                self.assertFalse(res.needs_x17_or_replay)
                self.assertIn("image", res.required_jobs)

    def test_system_tier_cargo_manifest_lock_and_workflows(self) -> None:
        for path in (
            "Cargo.toml",
            "Cargo.lock",
            ".github/workflows/ci.yml",
            ".github/workflows/fork-gate-queue.yml",
            ".github/actions/setup/action.yml",
        ):
            with self.subTest(path=path):
                res = cpt.classify_paths([path])
                self.assertEqual(res.tier, cpt.TIER_SYSTEM)
                self.assertFalse(res.needs_x17_or_replay)
                self.assertIn("build", res.required_jobs)

    def test_system_tier_image_build_scripts(self) -> None:
        for path in (
            "scripts/ci_image_pack.sh",
            "scripts/master_runtime_gate.sh",
            "scripts/compose_edition.py",
            "scripts/build_iso.sh",
            "tools/sexbuild/src/main.rs",
        ):
            with self.subTest(path=path):
                res = cpt.classify_paths([path])
                self.assertEqual(res.tier, cpt.TIER_SYSTEM)
                self.assertIn("image", res.required_jobs)

    def test_x17_hardware_tier_live_hardware_paths(self) -> None:
        hw_paths = [
            "kernel/src/hal/apic.rs",
            "kernel/src/interrupts.rs",
            "servers/sexgpu-nv/src/gsp.rs",
            "servers/sexdisplay/src/kms.rs",
            "servers/sexacpi/src/ec.rs",
            "servers/sexnet/src/iwlwifi.rs",
        ]
        for path in hw_paths:
            with self.subTest(path=path):
                res = cpt.classify_paths([path])
                self.assertEqual(res.tier, cpt.TIER_X17_HARDWARE)
                self.assertTrue(res.needs_x17_or_replay)
                self.assertIn("image", res.required_jobs)
                self.assertIn("L13", res.reason)
                self.assertIn("x17-train", res.reason)

    def test_mixed_path_fail_closed_one_kernel_plus_ten_docs(self) -> None:
        paths = [f"docs/guide_{i}.md" for i in range(10)] + [
            "kernel/src/mm/page_table.rs"
        ]
        res = cpt.classify_paths(paths)
        self.assertEqual(res.tier, cpt.TIER_SYSTEM)
        self.assertFalse(res.needs_x17_or_replay)
        self.assertEqual(res.matched_paths_count, 11)
        self.assertEqual(res.escalating_paths, ("kernel/src/mm/page_table.rs",))

    def test_mixed_path_fail_closed_x17_dominates_system_and_fast(self) -> None:
        paths = [
            "docs/ci/RUNNER_POOLS.md",
            "apps/abacus/src/main.rs",
            "kernel/src/sched/core.rs",
            "servers/sexgpu-nv/src/rpc.rs",
        ]
        res = cpt.classify_paths(paths)
        self.assertEqual(res.tier, cpt.TIER_X17_HARDWARE)
        self.assertTrue(res.needs_x17_or_replay)
        self.assertEqual(res.escalating_paths, ("servers/sexgpu-nv/src/rpc.rs",))

    def test_unknown_path_and_empty_paths_fail_closed_default(self) -> None:
        res_unknown = cpt.classify_paths(["mystery_dir/unclassified_file.bin"])
        self.assertEqual(res_unknown.tier, cpt.TIER_SYSTEM)
        self.assertIn("fail-closed", res_unknown.reason)

        res_parent = cpt.classify_paths(["../escape.rs"])
        self.assertEqual(res_parent.tier, cpt.TIER_SYSTEM)
        self.assertIn("fail-closed", res_parent.reason)

        res_empty = cpt.classify_paths([])
        self.assertEqual(res_empty.tier, cpt.TIER_SYSTEM)
        self.assertEqual(res_empty.matched_paths_count, 0)
        self.assertIn("fail-closed", res_empty.reason)

    def test_deterministic_json_output_independent_of_input_order(self) -> None:
        paths_a = ["./docs/a.md", "apps/quil/src/lib.rs", "docs/a.md"]
        paths_b = ["apps/quil/src/lib.rs", "docs/a.md"]
        res_a = cpt.classify_paths(paths_a).to_dict()
        res_b = cpt.classify_paths(paths_b).to_dict()
        self.assertEqual(json.dumps(res_a), json.dumps(res_b))

    def test_github_output_format_and_file_append(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = os.path.join(tmpdir, "github_output.txt")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cpt.main(
                    [
                        "--format",
                        "github-output",
                        "--github-output",
                        out_file,
                        "servers/sexdisplay/src/main.rs",
                    ]
                )
            self.assertEqual(rc, 0)
            stdout_text = buf.getvalue()
            file_text = Path(out_file).read_text(encoding="utf-8")
            self.assertEqual(stdout_text, file_text)
            self.assertIn("tier=x17-hardware-tier\n", file_text)
            self.assertIn("needs_x17_or_replay=true\n", file_text)
            self.assertIn("required_jobs=", file_text)
            self.assertIn("estimated_minutes=", file_text)
            self.assertIn("reason=", file_text)

    def test_git_diff_mode_reads_real_commit_range(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            env = {
                **os.environ,
                "GIT_AUTHOR_NAME": "Test",
                "GIT_AUTHOR_EMAIL": "test@example.com",
                "GIT_COMMITTER_NAME": "Test",
                "GIT_COMMITTER_EMAIL": "test@example.com",
            }
            subprocess.run(["git", "init", "-q"], cwd=tmpdir, check=True, env=env)
            base_file = Path(tmpdir) / "docs" / "base.md"
            base_file.parent.mkdir(parents=True, exist_ok=True)
            base_file.write_text("base\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=tmpdir, check=True, env=env)
            subprocess.run(
                ["git", "commit", "-q", "-m", "base"], cwd=tmpdir, check=True, env=env
            )

            app_file = Path(tmpdir) / "apps" / "velvet" / "src" / "lib.rs"
            app_file.parent.mkdir(parents=True, exist_ok=True)
            app_file.write_text("// fast-tier change\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=tmpdir, check=True, env=env)
            subprocess.run(
                ["git", "commit", "-q", "-m", "app"], cwd=tmpdir, check=True, env=env
            )

            changed = cpt.get_git_diff_paths("HEAD~1..HEAD", cwd=tmpdir)
            self.assertEqual(changed, ["apps/velvet/src/lib.rs"])
            res = cpt.classify_paths(changed)
            self.assertEqual(res.tier, cpt.TIER_FAST)

    def test_simulate_queue_30_mixed_prs_proves_throughput_within_timeout(self) -> None:
        report = cpt.simulate_queue(
            total_prs=30,
            xaebia_slots=60,
            fork_slots=20,
            timeout_minutes=150,
        )
        single = report["single_tier"]
        two = report["two_tier"]

        # Single-tier hits the 150-min merge-queue timeout (#1198).
        self.assertFalse(single["within_timeout"])
        self.assertGreater(single["timed_out_batches"], 0)
        self.assertGreater(single["max_batch_minutes"], 150)

        # Two-tier completes all 30 PRs within 150 min and >= 30 PRs/day.
        self.assertEqual(two["completed_prs"], 30)
        self.assertEqual(two["timed_out_batches"], 0)
        self.assertTrue(two["within_timeout"])
        self.assertLessEqual(two["max_batch_minutes"], 150)
        self.assertLess(two["max_fast_batch_minutes"], 10)
        self.assertGreaterEqual(two["prs_per_day"], 30.0)
        self.assertTrue(two["meets_target_30_per_day"])
        self.assertTrue(report["comparison"]["timeouts_eliminated"])
        self.assertGreater(report["comparison"]["runner_job_minutes_saved_pct"], 50.0)

    def test_simulate_queue_cli_emits_valid_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cpt.main(["--simulate-queue", "--prs", "30"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["two_tier"]["meets_target_30_per_day"])
        self.assertTrue(parsed["two_tier"]["within_timeout"])


if __name__ == "__main__":
    unittest.main()
