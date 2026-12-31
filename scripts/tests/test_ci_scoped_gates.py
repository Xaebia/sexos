# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for `scripts/ci_scoped_gates.py`."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import ci_scoped_gates as planner  # noqa: E402


class TestMerkleTree(unittest.TestCase):
    """Canonical SHA-256 Merkle tree matches `crates/sex-build/src/cache.rs`."""

    def test_empty_merkle_root_uses_v1_domain(self) -> None:
        expected = hashlib.sha256(b"SEXBUILD-MERKLE-EMPTY-V1\0").digest()
        self.assertEqual(planner.compute_merkle_root([]), expected)

    def test_single_leaf_hash_format(self) -> None:
        digest = hashlib.sha256(b"hello sexos").digest()
        path = "apps/gossip/src/main.rs"
        expected = hashlib.sha256(
            b"SEXBUILD-MERKLE-LEAF-V1\0"
            + struct.pack("<Q", len(path.encode("utf-8")))
            + path.encode("utf-8")
            + digest
        ).digest()
        self.assertEqual(planner.compute_merkle_root([(path, digest)]), expected)

    def test_three_leaves_odd_node_duplication_and_order_invariance(self) -> None:
        d1 = hashlib.sha256(b"one").digest()
        d2 = hashlib.sha256(b"two").digest()
        d3 = hashlib.sha256(b"three").digest()
        entries = [("b.rs", d2), ("c.rs", d3), ("a.rs", d1)]

        root_a = planner.compute_merkle_root(entries)
        root_b = planner.compute_merkle_root(list(reversed(entries)))
        self.assertEqual(root_a, root_b)

        def leaf(p: str, d: bytes) -> bytes:
            pb = p.encode("utf-8")
            return hashlib.sha256(b"SEXBUILD-MERKLE-LEAF-V1\0" + struct.pack("<Q", len(pb)) + pb + d).digest()

        def node(left: bytes, right: bytes) -> bytes:
            return hashlib.sha256(b"SEXBUILD-MERKLE-NODE-V1\0" + left + right).digest()

        l0 = leaf("a.rs", d1)
        l1 = leaf("b.rs", d2)
        l2 = leaf("c.rs", d3)
        expected = node(node(l0, l1), node(l2, l2))
        self.assertEqual(root_a, expected)

    def test_invalid_digest_length_raises(self) -> None:
        with self.assertRaises(ValueError):
            planner.compute_merkle_root([("a.rs", b"too-short")])


class TestScopedGatePlanner(unittest.TestCase):
    """Gate selection, fail-safe fallback, organ union, and cache determinism."""

    def test_single_narrow_app_change_selects_minimal_gates(self) -> None:
        plan = planner.plan_gates(["apps/gossip/src/main.rs"], repo_root=ROOT)
        self.assertEqual(plan.scope, "scoped")
        self.assertFalse(plan.full_fallback)
        self.assertEqual(plan.fallback_reasons, ())
        self.assertEqual(plan.matched_organs, ("app:gossip",))
        self.assertEqual(plan.scoped_qemu_gates, ("reading",))
        self.assertEqual(plan.always_run_qemu_gates, planner.ALWAYS_RUN_QEMU_GATES)
        self.assertIn("reading", plan.required_gates)
        for skipped in ("web", "media", "editor", "places", "productivity", "devices", "crossdress-linux", "js-jit"):
            self.assertIn(skipped, plan.skipped_gates)
            self.assertIn(f",{skipped},", plan.skip_csv)
            self.assertNotIn(skipped, plan.required_gates)

    def test_single_app_with_ledger_fragment_stays_scoped(self) -> None:
        plan = planner.plan_gates(
            ["apps/gossip/src/main.rs", "docs/handoff/ledger/2026-12-11-example.md"],
            repo_root=ROOT,
        )
        self.assertEqual(plan.scope, "scoped")
        self.assertFalse(plan.full_fallback)
        self.assertEqual(plan.scoped_qemu_gates, ("reading",))

    def test_needle_app_selects_web_and_editor(self) -> None:
        plan = planner.plan_gates(["apps/needle/src/main.rs"], repo_root=ROOT)
        self.assertEqual(plan.scope, "scoped")
        self.assertFalse(plan.full_fallback)
        self.assertEqual(set(plan.scoped_qemu_gates), {"boot", "editor", "web"})
        self.assertIn("reading", plan.skipped_gates)
        self.assertIn("media", plan.skipped_gates)

    def test_boot_app_spindle_runs_all_scoped_gates(self) -> None:
        plan = planner.plan_gates(["apps/term/src/main.rs"], repo_root=ROOT)
        self.assertEqual(plan.scope, "scoped")
        self.assertFalse(plan.full_fallback)
        self.assertEqual(len(plan.scoped_qemu_gates), 20)
        self.assertIn("llvm-sexos", plan.skipped_gates)
        self.assertIn("native-rustc", plan.skipped_gates)

    def test_kernel_paths_force_full_fallback(self) -> None:
        for path in (
            "kernel/src/ipc.rs",
            "kernel/src/main.rs",
            "kernel-arm64/src/main.rs",
            "crates/sex-kernel-rules/src/paging_state.rs",
            "limine.cfg",
            "servers/sexinit/src/main.rs",
        ):
            with self.subTest(path=path):
                plan = planner.plan_gates([path], repo_root=ROOT)
                self.assertTrue(plan.full_fallback)
                self.assertEqual(plan.scope, "full")
                self.assertEqual(plan.fallback_reasons[0]["category"], "kernel")
                for gate in planner.DEFAULT_SCOPED_QEMU_GATES + planner.ALWAYS_RUN_QEMU_GATES:
                    self.assertIn(gate, plan.required_gates)

    def test_abi_paths_and_pinned_abi_inputs_force_full_fallback(self) -> None:
        for path in (
            "crates/sex-pdx/src/lib.rs",
            "crates/sex-std/src/lib.rs",
            "spec/abi_inputs.d/crates__sex-pdx__src__lib.rs.sha256",
            "spec/abi_inputs.sha256",
            "spec/pdx.sexspec",
            "sexos_contract.toml",
            # Pinned in spec/abi_inputs.d/ even though silkbar-model is in organ:desktop-shell:
            "crates/silkbar-model/src/civil_clock.rs",
        ):
            with self.subTest(path=path):
                plan = planner.plan_gates([path], repo_root=ROOT)
                self.assertTrue(plan.full_fallback)
                self.assertEqual(plan.scope, "full")
                self.assertEqual(plan.fallback_reasons[0]["category"], "abi")
                self.assertEqual(len(plan.scoped_qemu_gates), 20)

    def test_workflow_and_lockfile_paths_force_full_fallback(self) -> None:
        cases = (
            (".github/workflows/ci.yml", "workflow"),
            (".github/actions/setup/action.yml", "workflow"),
            ("scripts/ci_paths.conf", "workflow"),
            ("scripts/ci_scoped_gates.py", "workflow"),
            ("tools/sexbuild/src/main.rs", "workflow"),
            ("Cargo.lock", "lockfile"),
            ("Cargo.toml", "lockfile"),
            ("rust-toolchain.toml", "lockfile"),
            ("x86_64-sex-std.json", "lockfile"),
        )
        for path, expected_cat in cases:
            with self.subTest(path=path):
                plan = planner.plan_gates([path], repo_root=ROOT)
                self.assertTrue(plan.full_fallback)
                self.assertEqual(plan.scope, "full")
                self.assertEqual(plan.fallback_reasons[0]["category"], expected_cat)
                self.assertEqual(len(plan.scoped_qemu_gates), 20)

    def test_mixed_narrow_app_and_kernel_change_forces_full_fallback(self) -> None:
        plan = planner.plan_gates(
            ["apps/gossip/src/main.rs", "kernel/src/interrupts.rs"],
            repo_root=ROOT,
        )
        self.assertTrue(plan.full_fallback)
        self.assertEqual(plan.scope, "full")
        self.assertEqual(len(plan.scoped_qemu_gates), 20)
        self.assertIn("app:gossip", plan.matched_organs)

    def test_multi_organ_change_unions_required_gates_without_full_fallback(self) -> None:
        plan = planner.plan_gates(
            ["servers/sex-media-srv/src/main.rs", "crates/sex-js/src/lib.rs"],
            repo_root=ROOT,
        )
        self.assertFalse(plan.full_fallback)
        self.assertEqual(plan.scope, "scoped")
        self.assertEqual(plan.matched_organs, ("organ:media-audio", "organ:web-js"))
        expected_scoped = {
            "desktop",
            "documents-pictures",
            "js-jit",
            "media",
            "programs",
            "reading",
            "recording",
            "truth",
            "web",
        }
        self.assertEqual(set(plan.scoped_qemu_gates), expected_scoped)
        for skipped in ("crossdress-linux", "denim-double", "devices", "editor", "places", "productivity", "profiles"):
            self.assertIn(skipped, plan.skipped_gates)

    def test_organ_plus_app_change_unions_gates(self) -> None:
        plan = planner.plan_gates(
            ["crates/drag-vmm/src/lib.rs", "apps/gossip/src/main.rs"],
            repo_root=ROOT,
        )
        self.assertFalse(plan.full_fallback)
        self.assertEqual(plan.scope, "scoped")
        self.assertEqual(plan.matched_organs, ("app:gossip", "organ:virtualization"))
        self.assertEqual(set(plan.scoped_qemu_gates), {"crossdress-linux", "devices", "reading", "truth"})
        self.assertIn("web", plan.skipped_gates)
        self.assertIn("media", plan.skipped_gates)

    def test_unknown_paths_enforce_fail_safe_full_fallback(self) -> None:
        for path in (
            "unclassified_top_dir/foo.rs",
            "crates/brand-new-unknown-crate/src/lib.rs",
            "servers/mystery-daemon/src/main.rs",
            "scripts/unmapped_shared_helper.py",
        ):
            with self.subTest(path=path):
                plan = planner.plan_gates([path], repo_root=ROOT)
                self.assertTrue(plan.full_fallback)
                self.assertEqual(plan.scope, "full")
                self.assertEqual(plan.fallback_reasons[0]["category"], "unknown")
                self.assertEqual(len(plan.scoped_qemu_gates), 20)

    def test_empty_or_unreadable_diff_enforces_fail_safe_full_fallback(self) -> None:
        empty_plan = planner.plan_gates([], repo_root=ROOT)
        self.assertTrue(empty_plan.full_fallback)
        self.assertEqual(empty_plan.fallback_reasons[0]["category"], "empty_diff")

        unreadable_plan = planner.plan_gates(None, repo_root=ROOT)
        self.assertTrue(unreadable_plan.full_fallback)
        self.assertEqual(unreadable_plan.fallback_reasons[0]["category"], "diff_unreadable")

    def test_non_pr_events_always_force_full_suite_including_toolchains(self) -> None:
        for event in ("schedule", "workflow_dispatch", "push"):
            with self.subTest(event=event):
                plan = planner.plan_gates(["apps/gossip/src/main.rs"], repo_root=ROOT, event=event)
                self.assertTrue(plan.full_fallback)
                self.assertEqual(plan.scope, "full")
                self.assertIn("native-rustc", plan.required_gates)
                self.assertIn("native-cargo", plan.required_gates)
                self.assertIn("llvm-sexos", plan.required_gates)
                self.assertEqual(plan.skip_csv, ",")

    def test_selfbuild_patch_triggers_native_rustc_and_cargo_toolchain_gates(self) -> None:
        plan = planner.plan_gates(
            ["patches/cargo-sexos/0001-stub.patch"],
            repo_root=ROOT,
        )
        self.assertFalse(plan.full_fallback)
        self.assertEqual(plan.scope, "scoped")
        self.assertIn("native-cargo", plan.toolchain_gates)
        self.assertIn("native-rustc", plan.toolchain_gates)
        self.assertIn("native-cargo", plan.required_gates)
        self.assertIn("native-rustc", plan.required_gates)
        self.assertNotIn("llvm-sexos", plan.required_gates)

    def test_docs_only_change_needs_no_qemu_gates(self) -> None:
        plan = planner.plan_gates(
            ["docs/handoff/ledger/2026-12-11-pure-note.md"],
            repo_root=ROOT,
        )
        self.assertFalse(plan.full_fallback)
        self.assertEqual(plan.scope, "docs")
        self.assertEqual(plan.required_gates, ())
        self.assertEqual(plan.always_run_qemu_gates, ())

    def test_merkle_cache_key_is_deterministic_across_order_and_normalization(self) -> None:
        p1 = planner.plan_gates(
            ["./apps/gossip/src/main.rs", "servers/sex-media-srv/src/main.rs", "apps/gossip/src/main.rs"],
            repo_root=ROOT,
        )
        p2 = planner.plan_gates(
            ["servers/sex-media-srv/src/main.rs", "apps/gossip/src/main.rs"],
            repo_root=ROOT,
        )
        self.assertEqual(p1.merkle_cache_key, p2.merkle_cache_key)
        self.assertEqual(p1.merkle_digest, p2.merkle_digest)
        self.assertEqual(p1.anchor_merkle_root, p2.anchor_merkle_root)
        self.assertEqual(p1.changes_merkle_root, p2.changes_merkle_root)
        self.assertTrue(p1.merkle_cache_key.startswith("sexbuild-v1-scoped-"))

    def test_all_ci_paths_conf_signed_jobs_match_planner_defaults(self) -> None:
        conf = planner.load_ci_paths_conf(ROOT / "scripts/ci_paths.conf")
        self.assertEqual(set(conf.signed_jobs.keys()), set(planner.DEFAULT_SCOPED_QEMU_GATES))
        self.assertEqual(set(conf.plain_jobs.keys()), set(planner.DEFAULT_TOOLCHAIN_GATES))


class TestGitAndCliIntegration(unittest.TestCase):
    """End-to-end CLI tests with temporary git repos, `--base-ref`, `--json`, and `--explain`."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name)
        (self.repo / "scripts").mkdir(parents=True)
        shutil.copyfile(ROOT / "scripts/ci_paths.conf", self.repo / "scripts/ci_paths.conf")
        (self.repo / "spec/abi_inputs.d").mkdir(parents=True)
        (self.repo / "spec/abi_inputs.d/crates__silkbar-model__src__civil_clock.rs.sha256").write_text(
            "0" * 64 + "  crates/silkbar-model/src/civil_clock.rs\n",
            encoding="utf-8",
        )
        for rel, body in (
            ("Cargo.lock", "# lock v1\n"),
            ("rust-toolchain.toml", '[toolchain]\nchannel = "nightly-2026-07-22"\n'),
            ("apps/gossip/src/main.rs", "fn main() {}\n"),
            ("crates/sex-js/src/lib.rs", "pub fn eval() {}\n"),
            ("docs/NOTES.md", "notes\n"),
            ("docs/READ_BY_CODE.md", "fixture\n"),
            ("apps/web/src/lib.rs", 'const DOC: &str = include_str!("../../../docs/READ_BY_CODE.md");\n'),
        ):
            target = self.repo / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(body, encoding="utf-8")
        self._git("init", "-q")
        self._git("add", ".")
        self._git("-c", "user.name=test", "-c", "user.email=test@sexos", "commit", "-qm", "base")

    def _git(self, *args: str) -> str:
        return subprocess.run(
            ["git", *args],
            cwd=self.repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    def _commit_change(self, rel: str, content: str) -> None:
        p = self.repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        self._git("add", ".")
        self._git("-c", "user.name=test", "-c", "user.email=test@sexos", "commit", "-qm", f"edit {rel}")

    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(ROOT / "scripts/ci_scoped_gates.py"), "--repo-root", str(self.repo), *args],
            cwd=self.repo,
            check=True,
            capture_output=True,
            text=True,
        )

    def test_base_ref_json_and_merkle_key_changes_with_content(self) -> None:
        base_sha = self._git("rev-parse", "HEAD")
        self._commit_change("apps/gossip/src/main.rs", "fn main() { let _ = 1; }\n")

        res1 = self._run_cli("--base-ref", base_sha, "--json", "--explain")
        data1 = json.loads(res1.stdout)
        self.assertEqual(data1["scope"], "scoped")
        self.assertFalse(data1["full_fallback"])
        self.assertEqual(data1["scoped_qemu_gates"], ["reading"])
        self.assertIn("explain_lines", data1)
        self.assertTrue(any("apps/gossip/src/main.rs" in line for line in data1["explain_lines"]))

        # Modifying file content must deterministically change the Merkle cache key.
        self._commit_change("apps/gossip/src/main.rs", "fn main() { let _ = 2; }\n")
        res2 = self._run_cli("--base-ref", base_sha, "--json")
        data2 = json.loads(res2.stdout)
        self.assertEqual(data2["anchor_merkle_root"], data1["anchor_merkle_root"])
        self.assertNotEqual(data2["changes_merkle_root"], data1["changes_merkle_root"])
        self.assertNotEqual(data2["merkle_cache_key"], data1["merkle_cache_key"])

        # Modifying an anchor file changes anchor_merkle_root and triggers full fallback.
        self._commit_change("Cargo.lock", "# lock v2\n")
        res3 = self._run_cli("--base-ref", base_sha, "--json")
        data3 = json.loads(res3.stdout)
        self.assertTrue(data3["full_fallback"])
        self.assertNotEqual(data3["anchor_merkle_root"], data1["anchor_merkle_root"])

    def test_code_referenced_doc_triggers_full_fallback(self) -> None:
        res = self._run_cli("--files", "docs/READ_BY_CODE.md", "--json")
        data = json.loads(res.stdout)
        self.assertTrue(data["full_fallback"])
        self.assertEqual(data["fallback_reasons"][0]["category"], "code_referenced_doc")

        res_pure = self._run_cli("--files", "docs/NOTES.md", "--json")
        data_pure = json.loads(res_pure.stdout)
        self.assertFalse(data_pure["full_fallback"])
        self.assertEqual(data_pure["scope"], "docs")
        self.assertEqual(data_pure["required_gates"], [])

    def test_explain_text_mode_and_unreadable_base_ref(self) -> None:
        res = self._run_cli("--base-ref", "nonexistent-ref-xyz", "--explain")
        self.assertIn("Full fallback:     YES", res.stdout)
        self.assertIn("diff_unreadable", res.stdout)
        self.assertIn("Merkle cache key:", res.stdout)


class TestSelfhostRustcGateScript(unittest.TestCase):
    """Dry-run and argument validation tests for `scripts/selfhost_rustc_gate.sh`."""

    SCRIPT = ROOT / "scripts/selfhost_rustc_gate.sh"

    def test_bash_syntax_is_valid(self) -> None:
        subprocess.run(["bash", "-n", str(self.SCRIPT)], cwd=ROOT, check=True)

    def test_dry_run_json_emits_expected_1147_stages_and_deterministic_key(self) -> None:
        r1 = subprocess.run(
            ["bash", str(self.SCRIPT), "--dry-run", "--json"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        r2 = subprocess.run(
            ["bash", str(self.SCRIPT), "--dry-run", "--json"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        p1 = json.loads(r1.stdout)
        p2 = json.loads(r2.stdout)
        self.assertEqual(p1["mode"], "dry-run")
        self.assertEqual(p1["toolchain_cache_key"], p2["toolchain_cache_key"])
        self.assertTrue(p1["toolchain_cache_key"].startswith("selfhost-rustc-v1-"))
        stage_ids = [s["id"] for s in p1["stages"]]
        self.assertEqual(
            stage_ids,
            [
                "build-rustc",
                "rustc-version",
                "rustc-no-std",
                "build-cargo",
                "cargo-version",
                "cargo-build-no-std",
                "build-wild",
                "build-sexbuild",
                "stage-program-tree",
                "cargo-program-std",
            ],
        )

    def test_dry_run_reusing_prebuilt_toolchain_and_skipping_version_gates(self) -> None:
        res = subprocess.run(
            [
                "bash",
                str(self.SCRIPT),
                "--dry-run",
                "--json",
                "--rustc-bin",
                "/tmp/prebuilt/rustc",
                "--sysroot",
                "/tmp/prebuilt/stage1",
                "--cargo-bin",
                "/tmp/prebuilt/cargo",
                "--skip-version-gates",
                "--cores",
                "2",
            ],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        payload = json.loads(res.stdout)
        self.assertEqual(payload["guest"]["cores"], 2)
        stage_ids = [s["id"] for s in payload["stages"]]
        self.assertIn("reuse-rustc", stage_ids)
        self.assertIn("reuse-cargo", stage_ids)
        self.assertNotIn("rustc-version", stage_ids)
        self.assertNotIn("cargo-version", stage_ids)

    def test_rejects_mismatched_rustc_bin_without_sysroot(self) -> None:
        res = subprocess.run(
            ["bash", str(self.SCRIPT), "--dry-run", "--rustc-bin", "/tmp/rustc"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 2)
        self.assertIn("--sysroot", res.stderr)


if __name__ == "__main__":
    unittest.main()
