#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Unit and live git merge-tree tests for scripts/ci/pr_autoforge.py."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
AUTOFORGE_PATH = REPO_ROOT / "scripts" / "ci" / "pr_autoforge.py"
sys.path.insert(0, str(REPO_ROOT / "scripts" / "ci"))

import pr_autoforge as af  # noqa: E402
import pr_wave_planner as pwp  # noqa: E402


def _git(repo: pathlib.Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def _commit_files(
    repo: pathlib.Path,
    files: dict[str, str],
    message: str,
) -> str:
    for rel, content in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD").strip()


def _init_temp_repo(tmpdir: str) -> pathlib.Path:
    repo = pathlib.Path(tmpdir) / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "gc.auto", "0")
    _git(repo, "config", "core.fsmonitor", "false")
    _commit_files(
        repo,
        {
            "spec/abi_inputs.d/crates__sex-pdx__src__lib.rs.sha256": "aaaa  crates/sex-pdx/src/lib.rs\n",
            "Cargo.lock": "version = 4\nname = \"base\"\n",
            "scripts/self_wait_pins.d/acpi.py": "PINS = ['a']\n",
            "spec/kernel_budget/base.toml": "budget = 30046\n",
            "spec/privileged_budget/base.toml": "budget = 36000\n",
            "kernel/src/views.rs": "pub fn view_count() -> usize {\n    1\n}\n",
            "kernel/src/legacy.rs": "".join(f"// line {i}\n" for i in range(60)),
            "apps/demo/src/main.rs": "fn main() {}\n",
        },
        "base commit",
    )
    return repo


class TestCompositionAndConstants(unittest.TestCase):
    def test_reuses_pr_wave_planner_constants(self) -> None:
        self.assertIs(af.MECHANICAL_EXACT_FILES, pwp.SOFT_EXACT_FILES)
        self.assertIs(af.MECHANICAL_PREFIXES, pwp.SOFT_PREFIXES)
        for path in (
            "spec/abi_inputs.d/crates__sex-pdx__src__lib.rs.sha256",
            "spec/abi_inputs.sha256",
            "Cargo.lock",
            "scripts/self_wait_pins.d/acpi.py",
            "spec/kernel_budget/2026-12-24.toml",
            "spec/privileged_budget/2026-12-24.toml",
        ):
            self.assertTrue(af.is_mechanical_file(path), path)
        for path in (
            "kernel/src/views.rs",
            "Cargo.toml",
            "scripts/ci/pr_autoforge.py",
        ):
            self.assertFalse(af.is_mechanical_file(path), path)


class TestLiveGitMergeTreeClassifier(unittest.TestCase):
    _tmp: tempfile.TemporaryDirectory[str]
    repo: pathlib.Path

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.repo = _init_temp_repo(cls._tmp.name)

        # Branch 1: CLEAN (disjoint file edit while main advances elsewhere)
        _git(cls.repo, "checkout", "-b", "refs-pr-101")
        _commit_files(
            cls.repo,
            {"apps/demo/src/clean.rs": "pub fn clean() -> u32 { 7 }\n"},
            "clean feature",
        )

        # Branch 2: MECHANICAL_ONLY (conflicts on spec/abi_inputs.d/ shard + Cargo.lock)
        _git(cls.repo, "checkout", "main")
        _git(cls.repo, "checkout", "-b", "pr-102-mechanical")
        _commit_files(
            cls.repo,
            {
                "spec/abi_inputs.d/crates__sex-pdx__src__lib.rs.sha256": "bbbb  crates/sex-pdx/src/lib.rs\n",
                "Cargo.lock": "version = 4\nname = \"branch-102\"\n",
                "apps/demo/src/mech_feature.rs": "pub fn mech() {}\n",
            },
            "mechanical singleton edits",
        )

        # Branch 3: MECHANICAL_ONLY on pins & budget directories
        _git(cls.repo, "checkout", "main")
        _git(cls.repo, "checkout", "-b", "pr-103-budget-pins")
        _commit_files(
            cls.repo,
            {
                "scripts/self_wait_pins.d/acpi.py": "PINS = ['branch-pin']\n",
                "spec/kernel_budget/base.toml": "budget = 30010\n",
                "spec/privileged_budget/base.toml": "budget = 35990\n",
            },
            "pins and budget edits",
        )

        # Branch 4: CODE_CONFLICT on kernel/src/views.rs (+ mechanical Cargo.lock)
        _git(cls.repo, "checkout", "main")
        _git(cls.repo, "checkout", "-b", "pr-104-code-conflict")
        _commit_files(
            cls.repo,
            {
                "kernel/src/views.rs": "pub fn view_count() -> usize {\n    99\n}\n",
                "Cargo.lock": "version = 4\nname = \"branch-104\"\n",
            },
            "conflicting kernel views edit",
        )

        # Branch 5: kernel-to-crate rename donor (git mv kernel/src/legacy.rs -> crates/legacy/src/lib.rs)
        _git(cls.repo, "checkout", "main")
        _git(cls.repo, "checkout", "-b", "pr-105-kernel-move")
        (cls.repo / "crates" / "legacy" / "src").mkdir(parents=True, exist_ok=True)
        _git(cls.repo, "mv", "kernel/src/legacy.rs", "crates/legacy/src/lib.rs")
        _git(cls.repo, "commit", "-m", "move legacy.rs out of kernel into crate")

        # Branch 6: rename/delete conflict against main's edit to kernel/src/views.rs
        _git(cls.repo, "checkout", "main")
        _git(cls.repo, "checkout", "-b", "pr-106-rename-delete")
        _git(cls.repo, "rm", "kernel/src/views.rs")
        _git(cls.repo, "commit", "-m", "delete views.rs")

        # Advance main to create real merge conflicts on singletons + kernel/src/views.rs
        _git(cls.repo, "checkout", "main")
        _commit_files(
            cls.repo,
            {
                "spec/abi_inputs.d/crates__sex-pdx__src__lib.rs.sha256": "cccc  crates/sex-pdx/src/lib.rs\n",
                "Cargo.lock": "version = 4\nname = \"main-updated\"\n",
                "scripts/self_wait_pins.d/acpi.py": "PINS = ['main-pin']\n",
                "spec/kernel_budget/base.toml": "budget = 30040\n",
                "spec/privileged_budget/base.toml": "budget = 35995\n",
                "kernel/src/views.rs": "pub fn view_count() -> usize {\n    42\n}\n",
            },
            "advance main singletons and views.rs",
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_clean_classification(self) -> None:
        res = af.classify_conflict("main", "refs-pr-101", repo_root=self.repo)
        self.assertEqual(res.classification, af.CLASS_CLEAN)
        self.assertIsNotNone(res.tree_oid)
        self.assertEqual(res.conflicting_files, ())
        self.assertEqual(res.mechanical_conflicts, ())
        self.assertEqual(res.code_conflicts, ())

    def test_mechanical_only_abi_and_cargo_lock(self) -> None:
        res = af.classify_conflict("main", "pr-102-mechanical", repo_root=self.repo)
        self.assertEqual(res.classification, af.CLASS_MECHANICAL_ONLY)
        self.assertEqual(
            res.mechanical_conflicts,
            ("Cargo.lock", "spec/abi_inputs.d/crates__sex-pdx__src__lib.rs.sha256"),
        )
        self.assertEqual(res.code_conflicts, ())
        self.assertEqual(
            res.conflicting_files,
            ("Cargo.lock", "spec/abi_inputs.d/crates__sex-pdx__src__lib.rs.sha256"),
        )

    def test_mechanical_only_pins_and_budgets(self) -> None:
        res = af.classify_conflict("main", "pr-103-budget-pins", repo_root=self.repo)
        self.assertEqual(res.classification, af.CLASS_MECHANICAL_ONLY)
        self.assertEqual(
            res.mechanical_conflicts,
            (
                "scripts/self_wait_pins.d/acpi.py",
                "spec/kernel_budget/base.toml",
                "spec/privileged_budget/base.toml",
            ),
        )
        self.assertEqual(res.code_conflicts, ())

    def test_code_conflict_separates_code_from_mechanical(self) -> None:
        res = af.classify_conflict("main", "pr-104-code-conflict", repo_root=self.repo)
        self.assertEqual(res.classification, af.CLASS_CODE_CONFLICT)
        self.assertEqual(res.code_conflicts, ("kernel/src/views.rs",))
        self.assertEqual(res.mechanical_conflicts, ("Cargo.lock",))
        self.assertEqual(res.conflicting_files, ("Cargo.lock", "kernel/src/views.rs"))

    def test_invalid_or_unsafe_ref_rejected(self) -> None:
        with self.assertRaises(ValueError):
            af.classify_conflict("main", "--bad-flag", repo_root=self.repo)
        with self.assertRaises(RuntimeError):
            af.classify_conflict("main", "nonexistent-branch-xyz", repo_root=self.repo)

    def test_empty_diff_branch_equals_base(self) -> None:
        res = af.classify_conflict("main", "main", repo_root=self.repo)
        self.assertEqual(res.classification, af.CLASS_CLEAN)
        self.assertEqual(res.conflicting_files, ())
        touched, k_delta = af.git_diff_stats("main", "main", repo_root=self.repo)
        self.assertEqual(touched, ())
        self.assertEqual(k_delta, 0)

    def test_git_diff_stats_kernel_to_crate_move_counts_negative_donor_loc(self) -> None:
        """--no-renames preserves both old kernel/src path (-60 LOC) and new crate path."""
        touched, k_delta = af.git_diff_stats(
            "main", "pr-105-kernel-move", repo_root=self.repo
        )
        self.assertIn("kernel/src/legacy.rs", touched)
        self.assertIn("crates/legacy/src/lib.rs", touched)
        self.assertEqual(k_delta, -60)

    def test_rename_delete_conflict_classified_as_code_conflict(self) -> None:
        res = af.classify_conflict("main", "pr-106-rename-delete", repo_root=self.repo)
        self.assertEqual(res.classification, af.CLASS_CODE_CONFLICT)
        self.assertIn("kernel/src/views.rs", res.code_conflicts)
        self.assertEqual(res.mechanical_conflicts, ())

    def test_discover_local_refs_validates_prefix(self) -> None:
        with self.assertRaises(ValueError):
            af.discover_local_refs(self.repo, ref_prefix="--evil-flag")
        refs = af.discover_local_refs(
            self.repo, ref_prefix="refs/heads/", base_ref="refs/heads/main"
        )
        self.assertIn("refs/heads/refs-pr-101", refs)
        self.assertNotIn("refs/heads/main", refs)

    def test_live_cli_scan_over_local_refs(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(AUTOFORGE_PATH),
                "--live",
                "--repo-root",
                str(self.repo),
                "--base-ref",
                "main",
                "--refs",
                "refs-pr-101,pr-102-mechanical,pr-104-code-conflict",
                "--max-budget-slack",
                "20",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        plan = json.loads(proc.stdout)
        self.assertEqual(plan["summary"]["clean_count"], 1)
        self.assertEqual(plan["summary"]["mechanical_only_count"], 1)
        self.assertEqual(plan["summary"]["code_conflict_count"], 1)
        self.assertEqual(plan["summary"]["packed_count"], 2)
        self.assertEqual(len(plan["waves"]), 1)
        # Mechanical regeneration hooks triggered for ABI & Cargo.lock
        hooks = plan["waves"][0]["regeneration_hooks"]
        self.assertIn("bash scripts/update_abi_hashes.sh", hooks)
        self.assertIn("cargo generate-lockfile --offline", hooks)
        self.assertTrue(any("scripts/pre_mq_gate.py" in h for h in hooks))
        # Code conflict excluded from waves and reported with exact path
        self.assertEqual(len(plan["code_conflicts"]), 1)
        self.assertEqual(plan["code_conflicts"][0]["code_conflicts"], ["kernel/src/views.rs"])


class TestDonorFirstTopologicalPacking(unittest.TestCase):
    def test_donor_unlocks_consumer_and_overlap_moves_to_wave_2(self) -> None:
        """A +40 consumer that would bust +20 slack succeeds after a -50 donor,
        while a file-overlapping PR cleanly moves to Wave 2."""
        candidates = [
            {
                "number": 201,
                "title": "Add +40 kernel feature",
                "branch_ref": "feat/kernel-consumer",
                "touched_files": ["kernel/src/feature.rs", "spec/abi_inputs.d/crates__sex-pdx__src__lib.rs.sha256"],
                "kernel_loc_delta": 40,
                "classification": "CLEAN",
            },
            {
                "number": 202,
                "title": "Trim -50 legacy kernel lines",
                "branch_ref": "refactor/kernel-donor",
                "touched_files": ["kernel/src/legacy.rs", "Cargo.lock"],
                "kernel_loc_delta": -50,
                "classification": "MECHANICAL_ONLY",
                "mechanical_conflicts": ["Cargo.lock"],
            },
            {
                "number": 203,
                "title": "Follow-up touching legacy.rs (+15)",
                "branch_ref": "feat/overlap-wave2",
                "touched_files": ["kernel/src/legacy.rs"],
                "kernel_loc_delta": 15,
                "classification": "CLEAN",
            },
            {
                "number": 204,
                "title": "Broken code conflict PR",
                "branch_ref": "feat/code-conflict",
                "touched_files": ["kernel/src/views.rs"],
                "kernel_loc_delta": 5,
                "classification": "CODE_CONFLICT",
                "code_conflicts": ["kernel/src/views.rs"],
            },
        ]

        plan = af.pack_wave(candidates, max_budget_slack=20, base_ref="origin/master")

        self.assertEqual(plan["summary"]["wave_count"], 2)
        self.assertEqual(plan["summary"]["packed_count"], 3)
        self.assertEqual(plan["summary"]["budget_deferred_count"], 0)
        self.assertEqual(plan["summary"]["code_conflict_count"], 1)
        self.assertTrue(plan["summary"]["budget_safe"])

        # Wave 1: donor #202 (-50) MUST precede consumer #201 (+40)
        w1 = plan["waves"][0]
        self.assertEqual(w1["wave"], 1)
        self.assertEqual(w1["prs"], [202, 201])
        self.assertEqual(w1["steps"][0]["cumulative_kernel_loc_delta"], -50)
        self.assertEqual(w1["steps"][1]["cumulative_kernel_loc_delta"], -10)
        self.assertLessEqual(w1["peak_kernel_loc_delta"], 20)

        # Wave 2: overlapping PR #203 (+15) lands cleanly after Wave 1
        w2 = plan["waves"][1]
        self.assertEqual(w2["wave"], 2)
        self.assertEqual(w2["prs"], [203])
        self.assertEqual(w2["steps"][0]["cumulative_kernel_loc_delta"], 5)
        self.assertLessEqual(w2["peak_kernel_loc_delta"], 20)

        # Hooks in Wave 1 include ABI regen, Cargo.lock regen, kernel_size, and pre_mq_gate
        self.assertIn("bash scripts/update_abi_hashes.sh", w1["regeneration_hooks"])
        self.assertIn("cargo generate-lockfile --offline", w1["regeneration_hooks"])
        self.assertIn("python3 scripts/kernel_size.py", w1["regeneration_hooks"])
        self.assertIn(
            "python3 scripts/pre_mq_gate.py --base origin/master --head HEAD",
            w1["regeneration_hooks"],
        )

        # Merge sequence includes mechanical resolution for #202 and clean merge for #201
        seq_joined = "\n".join(w1["merge_sequence"])
        self.assertIn("git merge --no-ff --no-commit refactor/kernel-donor || true", seq_joined)
        self.assertIn("git checkout --ours -- Cargo.lock", seq_joined)
        self.assertIn("git merge --no-ff --no-edit feat/kernel-consumer", seq_joined)

        # Code conflict PR #204 is excluded from waves and listed with exact path
        self.assertEqual(len(plan["code_conflicts"]), 1)
        self.assertEqual(plan["code_conflicts"][0]["number"], 204)
        self.assertEqual(plan["code_conflicts"][0]["code_conflicts"], ["kernel/src/views.rs"])

    def test_consumer_without_donor_is_budget_deferred(self) -> None:
        candidates = [
            {
                "number": 301,
                "touched_files": ["kernel/src/big.rs"],
                "kernel_loc_delta": 40,
                "classification": "CLEAN",
            },
            {
                "number": 302,
                "touched_files": ["apps/shell/src/main.rs"],
                "kernel_loc_delta": 0,
                "classification": "CLEAN",
            },
        ]
        plan = af.pack_wave(candidates, max_budget_slack=20)
        self.assertEqual(plan["summary"]["wave_count"], 1)
        self.assertEqual(plan["waves"][0]["prs"], [302])
        self.assertEqual(len(plan["budget_deferred"]), 1)
        self.assertEqual(plan["budget_deferred"][0]["number"], 301)
        self.assertEqual(plan["budget_deferred"][0]["needed_donor_loc"], 20)

    def test_multi_wave_overlapping_donors_unlock_large_consumer(self) -> None:
        """Two overlapping -30 donors land in Wave 1 and Wave 2, unlocking a +75
        consumer in Wave 2 under +20 slack (-30 - 30 + 75 = +15 <= +20)."""
        candidates = [
            {
                "number": 401,
                "touched_files": ["kernel/src/shared.rs"],
                "kernel_loc_delta": -30,
                "classification": "CLEAN",
            },
            {
                "number": 402,
                "touched_files": ["kernel/src/shared.rs"],
                "kernel_loc_delta": -30,
                "classification": "CLEAN",
            },
            {
                "number": 403,
                "touched_files": ["kernel/src/new_subsys.rs"],
                "kernel_loc_delta": 75,
                "classification": "CLEAN",
            },
        ]
        plan = af.pack_wave(candidates, max_budget_slack=20)
        self.assertEqual(plan["summary"]["wave_count"], 2)
        self.assertEqual(plan["waves"][0]["prs"], [401])
        self.assertEqual(plan["waves"][1]["prs"], [402, 403])
        self.assertEqual(plan["waves"][1]["cumulative_kernel_loc_delta_after"], 15)
        self.assertEqual(plan["budget_deferred"], [])

    def test_mechanical_soft_overlap_packs_into_same_wave(self) -> None:
        """Two PRs overlapping ONLY on an ABI pin shard + Cargo.lock stay in Wave 1."""
        shard = "spec/abi_inputs.d/crates__sex-pdx__src__lib.rs.sha256"
        candidates = [
            {
                "number": 501,
                "touched_files": ["apps/a/src/lib.rs", shard, "Cargo.lock"],
                "kernel_loc_delta": 0,
                "classification": "MECHANICAL_ONLY",
                "mechanical_conflicts": [shard, "Cargo.lock"],
            },
            {
                "number": 502,
                "touched_files": ["apps/b/src/lib.rs", shard, "Cargo.lock"],
                "kernel_loc_delta": 0,
                "classification": "MECHANICAL_ONLY",
                "mechanical_conflicts": ["Cargo.lock"],
            },
        ]
        plan = af.pack_wave(candidates, max_budget_slack=10)
        self.assertEqual(plan["summary"]["wave_count"], 1)
        self.assertEqual(plan["waves"][0]["prs"], [501, 502])
        self.assertEqual(
            plan["waves"][0]["soft_overlaps"],
            {"Cargo.lock": [501, 502], shard: [501, 502]},
        )

    def test_same_wave_clean_clean_mechanical_overlap_resets_step2(self) -> None:
        """Two CLEAN PRs touching the same mechanical file stay in Wave 1, and Step 2
        emits --no-commit + --ours reset for the mechanical file touched in Step 1."""
        shard = "spec/abi_inputs.d/crates__sex-pdx__src__lib.rs.sha256"
        candidates = [
            {
                "number": 601,
                "branch_ref": "feat/clean-abi-1",
                "touched_files": ["apps/a/src/lib.rs", shard],
                "kernel_loc_delta": 0,
                "classification": "CLEAN",
            },
            {
                "number": 602,
                "branch_ref": "feat/clean-abi-2",
                "touched_files": ["apps/b/src/lib.rs", shard, "Cargo.lock"],
                "kernel_loc_delta": 0,
                "classification": "CLEAN",
            },
        ]
        plan = af.pack_wave(candidates, max_budget_slack=10)
        self.assertEqual(plan["summary"]["wave_count"], 1)
        w1 = plan["waves"][0]
        self.assertEqual(w1["prs"], [601, 602])

        # Step 1 has no prior mechanical overlap -> fast --no-edit merge
        st1 = w1["steps"][0]
        self.assertEqual(st1["wave_mechanical_overlaps"], [])
        self.assertEqual(len(st1["merge_commands"]), 1)
        self.assertIn("git merge --no-ff --no-edit feat/clean-abi-1", st1["merge_commands"][0])

        # Step 2 overlaps Step 1 on the ABI pin shard -> --no-commit + --ours reset
        st2 = w1["steps"][1]
        self.assertEqual(st2["wave_mechanical_overlaps"], [shard])
        st2_joined = "\n".join(st2["merge_commands"])
        self.assertIn("git merge --no-ff --no-commit feat/clean-abi-2 || true", st2_joined)
        self.assertIn(f"git checkout --ours -- {shard}", st2_joined)
        self.assertIn(f"git add -- {shard}", st2_joined)
        self.assertNotIn("git checkout --ours -- Cargo.lock", st2_joined)
        self.assertIn("git commit --no-edit", st2_joined)


class TestJsonAndManifestValidation(unittest.TestCase):
    def test_offline_cli_json_and_table_modes_and_manifest(self) -> None:
        payload = {
            "repo": "Xaebia/sexos",
            "base_ref": "origin/master",
            "max_budget_slack": 20,
            "prs": [
                {
                    "number": 801,
                    "title": "Kernel donor trim",
                    "branch_ref": "pr/801-donor",
                    "touched_files": ["kernel/src/old.rs", "spec/abi_inputs.d/crates__sex-pdx__src__lib.rs.sha256"],
                    "kernel_loc_delta": -50,
                    "classification": "MECHANICAL_ONLY",
                    "mechanical_conflicts": ["spec/abi_inputs.d/crates__sex-pdx__src__lib.rs.sha256"],
                },
                {
                    "number": 802,
                    "title": "Kernel consumer feature",
                    "branch_ref": "pr/802-consumer",
                    "touched_files": ["kernel/src/new.rs"],
                    "kernel_loc_delta": 40,
                    "classification": "CLEAN",
                },
                {
                    "number": 803,
                    "title": "Overlapping wave 2 consumer",
                    "branch_ref": "pr/803-overlap",
                    "touched_files": ["kernel/src/new.rs"],
                    "kernel_loc_delta": 10,
                    "classification": "CLEAN",
                },
            ],
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = pathlib.Path(tmpdir) / "candidates.json"
            in_path.write_text(json.dumps(payload), encoding="utf-8")

            # JSON output + --strict exits 0 when no code conflicts or budget deferrals
            json_proc = subprocess.run(
                [
                    sys.executable,
                    str(AUTOFORGE_PATH),
                    "--input-json",
                    str(in_path),
                    "--json",
                    "--strict",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(json_proc.returncode, 0, json_proc.stderr)
            plan = json.loads(json_proc.stdout)
            self.assertEqual(plan["schema_version"], 1)
            self.assertEqual(plan["schema"], af.SCHEMA_NAME)
            self.assertEqual(plan["waves"][0]["prs"], [801, 803])
            self.assertEqual(plan["waves"][1]["prs"], [802])

            # Combined Closes / Integrates manifest covers all 3 packed PRs in order
            manifest = plan["manifest"]
            self.assertEqual(manifest["pr_numbers"], [801, 803, 802])
            self.assertEqual(
                manifest["closes"],
                ["Closes #801", "Closes #803", "Closes #802"],
            )
            self.assertEqual(len(manifest["integrates"]), 3)
            self.assertIn("Integrates #801 [MECHANICAL_ONLY, kernel_loc_delta=-50]", manifest["commit_trailers"])
            self.assertIn("Closes #802", manifest["commit_trailers"])

            # Human table mode renders cleanly
            table_proc = subprocess.run(
                [
                    sys.executable,
                    str(AUTOFORGE_PATH),
                    "--input-json",
                    str(in_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(table_proc.returncode, 0, table_proc.stderr)
            out = table_proc.stdout
            self.assertIn("PR Autoforge Batch Plan (Xaebia/sexos @ origin/master)", out)
            self.assertIn("Wave 1", out)
            self.assertIn("Wave 2", out)
            self.assertIn("bash scripts/update_abi_hashes.sh", out)
            self.assertIn("python3 scripts/pre_mq_gate.py", out)
            self.assertIn("Closes #801", out)

    def test_strict_exits_2_on_code_conflict_or_budget_deferred(self) -> None:
        payload = [
            {
                "number": 901,
                "touched_files": ["kernel/src/views.rs"],
                "kernel_loc_delta": 10,
                "classification": "CODE_CONFLICT",
                "code_conflicts": ["kernel/src/views.rs"],
            }
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = pathlib.Path(tmpdir) / "conflict.json"
            in_path.write_text(json.dumps(payload), encoding="utf-8")
            proc = subprocess.run(
                [
                    sys.executable,
                    str(AUTOFORGE_PATH),
                    "--input-json",
                    str(in_path),
                    "--strict",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 2)


if __name__ == "__main__":
    unittest.main()
