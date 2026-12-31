#!/usr/bin/env python3
"""Unit tests for scripts/ci/pr_wave_planner.py."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
PLANNER_PATH = REPO_ROOT / "scripts" / "ci" / "pr_wave_planner.py"
sys.path.insert(0, str(REPO_ROOT / "scripts" / "ci"))

import pr_wave_planner as pwp  # noqa: E402


class TestPrSpecParsing(unittest.TestCase):
    def test_ranges_and_singletons(self) -> None:
        self.assertEqual(pwp.parse_pr_spec("1733..1736,1740"), [1733, 1734, 1735, 1736, 1740])
        self.assertEqual(pwp.parse_pr_spec("1750, 1749..1751"), [1749, 1750, 1751])

    def test_rejects_inverted_and_malformed(self) -> None:
        for bad in ["", "   ", "1740..1733", "abc", "1733..", "..1740", "0", "-5", "1..2..3", "1733,"]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    pwp.parse_pr_spec(bad)

    def test_rejects_unbounded_range_dos(self) -> None:
        with self.assertRaises(ValueError):
            pwp.parse_pr_spec("1..999999999")
        with self.assertRaises(ValueError):
            pwp.parse_pr_spec("1..300,301..600")
        self.assertEqual(len(pwp.parse_pr_spec("1..500")), 500)


class TestPathClassificationAndSafety(unittest.TestCase):
    def test_soft_vs_hard_classification(self) -> None:
        for soft in [
            "Cargo.lock",
            "spec/abi_inputs.d/crates__sex-pdx__src__lib.rs.sha256",
            "spec/abi_inputs.sha256",
            "scripts/self_wait_pins.d/acpi-1234.py",
            "spec/kernel_budget/2026-12-24-cut.toml",
            "spec/privileged_budget/2026-12-24-cut.toml",
        ]:
            self.assertTrue(pwp.is_soft_shared_file(soft), soft)

        for hard in [
            "kernel/src/hal/acpi.rs",
            "Cargo.toml",
            "scripts/ci/pr_wave_planner.py",
            "spec/kernel_budget_notes.md",
        ]:
            self.assertFalse(pwp.is_soft_shared_file(hard), hard)

    def test_path_traversal_and_weird_filenames(self) -> None:
        norm, bad = pwp.normalize_repo_path("../../etc/passwd")
        self.assertTrue(bad)
        self.assertNotIn("..", norm)
        self.assertEqual(norm, "etc/passwd")

        norm2, bad2 = pwp.normalize_repo_path("kernel/src//hal/\x00acpi.rs\n")
        self.assertTrue(bad2)
        self.assertEqual(norm2, "kernel/src/hal/acpi.rs")

        pr = pwp.pr_from_dict(
            {
                "number": 42,
                "title": "Weird paths",
                "files": ["../../kernel/src/a.rs", "./kernel/src/a.rs"],
            }
        )
        self.assertTrue(pr.suspicious_paths)
        self.assertEqual(pr.hard_files, ("kernel/src/a.rs",))


class TestWavePlanning(unittest.TestCase):
    def test_empty_pr_set(self) -> None:
        plan = pwp.plan_waves([], kernel_budget=29000, privileged_budget=39000)
        self.assertEqual(plan["summary"]["total_prs"], 0)
        self.assertEqual(plan["summary"]["wave_count"], 0)
        self.assertTrue(plan["summary"]["budget_ok"])
        self.assertEqual(plan["waves"], [])

    def test_soft_overlaps_do_not_split_waves_but_hard_do(self) -> None:
        prs = [
            pwp.pr_from_dict(
                {
                    "number": 10,
                    "title": "PR A",
                    "files": ["Cargo.lock", "spec/abi_inputs.d/crates__sex-pdx__src__lib.rs.sha256", "userspace/a.rs"],
                    "mergeable": "MERGEABLE",
                    "mergeStateStatus": "CLEAN",
                }
            ),
            pwp.pr_from_dict(
                {
                    "number": 11,
                    "title": "PR B",
                    "files": ["Cargo.lock", "spec/abi_inputs.d/crates__sex-pdx__src__lib.rs.sha256", "userspace/b.rs"],
                    "mergeable": "MERGEABLE",
                    "mergeStateStatus": "CLEAN",
                }
            ),
            pwp.pr_from_dict(
                {
                    "number": 12,
                    "title": "PR C",
                    "files": ["kernel/src/hal/acpi.rs", "Cargo.lock"],
                    "mergeable": "MERGEABLE",
                    "mergeStateStatus": "CLEAN",
                }
            ),
            pwp.pr_from_dict(
                {
                    "number": 13,
                    "title": "PR D",
                    "files": ["kernel/src/hal/acpi.rs"],
                    "mergeable": "MERGEABLE",
                    "mergeStateStatus": "CLEAN",
                }
            ),
        ]
        plan = pwp.plan_waves(prs)
        self.assertEqual(plan["summary"]["wave_count"], 2)
        self.assertEqual(plan["summary"]["hard_conflict_edges"], 1)
        self.assertEqual(plan["summary"]["soft_overlap_edges"], 3)

        # #10 and #11 only share soft files, so they belong together; #12 and #13 must be split.
        waves_sets = [set(w["prs"]) for w in plan["waves"]]
        self.assertTrue(any({10, 11}.issubset(ws) for ws in waves_sets))
        self.assertFalse(any({12, 13}.issubset(ws) for ws in waves_sets))

    def test_k4_conflict_graph_requires_four_waves(self) -> None:
        prs = [
            pwp.pr_from_dict(
                {
                    "number": 100 + i,
                    "title": f"Clique {i}",
                    "files": ["kernel/src/shared.rs"],
                    "mergeable": "MERGEABLE",
                    "mergeStateStatus": "CLEAN",
                }
            )
            for i in range(4)
        ]
        plan = pwp.plan_waves(prs)
        self.assertEqual(plan["summary"]["wave_count"], 4)
        self.assertEqual(plan["summary"]["hard_conflict_edges"], 6)
        self.assertTrue(all(w["pr_count"] == 1 for w in plan["waves"]))

    def test_triangle_conflict_graph_requires_three_waves(self) -> None:
        prs = [
            pwp.pr_from_dict({"number": 1, "files": ["a.rs", "b.rs"]}),
            pwp.pr_from_dict({"number": 2, "files": ["b.rs", "c.rs"]}),
            pwp.pr_from_dict({"number": 3, "files": ["a.rs", "c.rs"]}),
        ]
        plan = pwp.plan_waves(prs)
        self.assertEqual(plan["summary"]["wave_count"], 3)
        self.assertEqual(plan["summary"]["hard_conflict_edges"], 3)

    def test_shrinking_pr_ordered_before_growing_pr_avoids_breach(self) -> None:
        # Both inside same wave (disjoint files)
        prs_same = [
            pwp.pr_from_dict(
                {
                    "number": 1,
                    "title": "Grow +10",
                    "files": ["kernel/src/grow.rs"],
                    "kernel_loc_delta": 10,
                    "privileged_loc_delta": 10,
                }
            ),
            pwp.pr_from_dict(
                {
                    "number": 2,
                    "title": "Shrink -115",
                    "files": ["kernel/src/shrink.rs"],
                    "kernel_loc_delta": -115,
                    "privileged_loc_delta": -115,
                }
            ),
        ]
        plan_same = pwp.plan_waves(prs_same, kernel_budget=29039, privileged_budget=39459)
        self.assertEqual(plan_same["waves"][0]["prs"], [2, 1])
        self.assertTrue(plan_same["summary"]["budget_ok"])
        self.assertEqual(plan_same["budgets"]["kernel"]["peak_loc"], 29039)
        self.assertEqual(plan_same["budgets"]["kernel"]["ending_loc"], 29039 - 105)

        # Across two waves (conflicting file)
        prs_diff = [
            pwp.pr_from_dict(
                {
                    "number": 1,
                    "title": "Grow +10",
                    "files": ["kernel/src/same.rs"],
                    "kernel_loc_delta": 10,
                    "privileged_loc_delta": 10,
                }
            ),
            pwp.pr_from_dict(
                {
                    "number": 2,
                    "title": "Shrink -115",
                    "files": ["kernel/src/same.rs"],
                    "kernel_loc_delta": -115,
                    "privileged_loc_delta": -115,
                }
            ),
        ]
        plan_diff = pwp.plan_waves(prs_diff, kernel_budget=29039, privileged_budget=39459)
        self.assertEqual([w["prs"][0] for w in plan_diff["waves"]], [2, 1])
        self.assertTrue(plan_diff["summary"]["budget_ok"])

    def test_conflicting_pr_bucketing(self) -> None:
        prs = [
            pwp.pr_from_dict(
                {
                    "number": 50,
                    "title": "Dirty",
                    "files": ["kernel/src/hal/acpi.rs"],
                    "mergeable": "CONFLICTING",
                    "mergeStateStatus": "DIRTY",
                }
            ),
            pwp.pr_from_dict(
                {
                    "number": 51,
                    "title": "Clean",
                    "files": ["kernel/src/hal/acpi.rs"],
                    "mergeable": "MERGEABLE",
                    "mergeStateStatus": "CLEAN",
                }
            ),
        ]
        plan = pwp.plan_waves(prs)
        self.assertEqual(plan["summary"]["plannable_prs"], 1)
        self.assertEqual(plan["summary"]["needs_rebase_prs"], 1)
        self.assertEqual(plan["needs_rebase"][0]["number"], 50)
        self.assertEqual(plan["waves"][0]["prs"], [51])

    def test_parse_loc_deltas_from_diff(self) -> None:
        diff = "\n".join(
            [
                "diff --git a/kernel/src/a.rs b/kernel/src/a.rs",
                "--- a/kernel/src/a.rs",
                "+++ b/kernel/src/a.rs",
                "@@ -1,3 +1,2 @@",
                "-old1",
                "-old2",
                "+new1",
                "diff --git a/spec/privileged_budget/2026-12-24-cut.toml b/spec/privileged_budget/2026-12-24-cut.toml",
                "+++ b/spec/privileged_budget/2026-12-24-cut.toml",
                "@@ -0,0 +1,2 @@",
                "+change = -25",
                '+reason = "cut"',
            ]
        )
        k, p = pwp.parse_loc_deltas_from_diff(diff)
        self.assertEqual(k, -1)
        self.assertEqual(p, -25)

    def test_deleted_kernel_rs_counted_negative(self) -> None:
        diff = "\n".join(
            [
                "diff --git a/kernel/src/old_mod.rs b/kernel/src/old_mod.rs",
                "deleted file mode 100644",
                "--- a/kernel/src/old_mod.rs",
                "+++ /dev/null",
                "@@ -1,3 +0,0 @@",
                "-fn a() {}",
                "-fn b() {}",
                "-fn c() {}",
            ]
        )
        k, p = pwp.parse_loc_deltas_from_diff(diff)
        self.assertEqual(k, -3)
        self.assertEqual(p, -3)

    def test_non_rs_under_kernel_src_ignored_and_bool_rejected(self) -> None:
        diff = "\n".join(
            [
                "diff --git a/kernel/src/README.md b/kernel/src/README.md",
                "--- a/kernel/src/README.md",
                "+++ b/kernel/src/README.md",
                "@@ -0,0 +1,2 @@",
                "+# docs",
                "+more docs",
            ]
        )
        self.assertEqual(pwp.parse_loc_deltas_from_diff(diff), (0, 0))

        pr = pwp.pr_from_dict(
            {
                "number": 77,
                "files": [
                    {"path": "kernel/src/README.md", "additions": 100, "deletions": 0},
                    {"path": "kernel/src/real.rs", "additions": True, "deletions": 0},
                ],
                "kernel_loc_delta": True,
                "privileged_loc_delta": False,
            }
        )
        self.assertEqual(pr.kernel_loc_delta, 0)
        self.assertEqual(pr.privileged_loc_delta, 0)

    def test_malformed_json_entries_handled_cleanly(self) -> None:
        with self.assertRaises(ValueError):
            pwp.pr_from_dict(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            pwp.pr_from_dict({"number": None})
        with self.assertRaises(ValueError):
            pwp.pr_from_dict({"number": True})

        pr = pwp.pr_from_dict(
            {
                "number": 88,
                "files": [{"path": None}, {"path": 123}, None, "kernel/src/ok.rs"],
            }
        )
        self.assertEqual(pr.hard_files, ("kernel/src/ok.rs",))

    def test_gh_subprocess_timeout_converted_to_runtime_error(self) -> None:
        with mock.patch.object(
            pwp.subprocess,
            "run",
            side_effect=subprocess.TimeoutExpired(cmd=["gh", "pr", "view"], timeout=5),
        ) as mock_run:
            with self.assertRaisesRegex(RuntimeError, "timed out after 5s"):
                pwp._gh_run_json(["gh", "pr", "view"], timeout=5)
            self.assertEqual(mock_run.call_args.kwargs["timeout"], 5)

        with mock.patch.object(
            pwp.subprocess,
            "run",
            side_effect=[
                subprocess.CompletedProcess(["gh"], 0, stdout='{"number": 1}', stderr=""),
                subprocess.TimeoutExpired(cmd=["gh", "pr", "diff"], timeout=7),
            ],
        ):
            with self.assertRaisesRegex(RuntimeError, "timed out after 7s"):
                pwp.fetch_pr_view("Xaebia/sexos", 1, fetch_diff=True, timeout=7)

    def test_cli_strict_budget_exit_2_and_schema(self) -> None:
        payload = {
            "prs": [
                {
                    "number": 200,
                    "title": "Over budget",
                    "files": ["kernel/src/big.rs"],
                    "kernel_loc_delta": 50,
                    "privileged_loc_delta": 50,
                }
            ],
            "kernel_budget": 1000,
            "privileged_budget": 2000,
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump(payload, tf)
            tmp_path = pathlib.Path(tf.name)
        try:
            proc = subprocess.run(
                [sys.executable, str(PLANNER_PATH), "--from-json", str(tmp_path), "--json", "--strict-budget"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 2)
            out = json.loads(proc.stdout)
            self.assertEqual(out["schema_version"], 1)
            for key in ("summary", "budgets", "waves", "needs_rebase", "conflict_edges", "soft_overlaps", "hotspots", "warnings"):
                self.assertIn(key, out)
            self.assertFalse(out["summary"]["budget_ok"])
            self.assertTrue(out["summary"]["kernel_budget_breached"])

            # Non-strict mode exits 0 and renders Markdown
            proc_md = subprocess.run(
                [sys.executable, str(PLANNER_PATH), "--from-json", str(tmp_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_md.returncode, 0)
            self.assertIn("# PR Merge Wave Plan", proc_md.stdout)
            self.assertIn("BREACH", proc_md.stdout)
        finally:
            tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
