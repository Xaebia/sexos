#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for scripts/ci/preflight_guard.py."""

from __future__ import annotations

import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "ci" / "preflight_guard.py"

sys.path.insert(0, str(REPO_ROOT / "scripts" / "ci"))
import preflight_guard as pg  # noqa: E402


def write_file(root: Path, rel: str, content: str = "", executable: bool = False) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    if executable:
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def run_cli(*args: str) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = pg.main(list(args))
    return rc, out.getvalue(), err.getvalue()


class PreflightGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def init_git_repo(self) -> None:
        subprocess.run(["git", "init", "-q", "-b", "master"], cwd=self.root, check=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=self.root, check=True)
        subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=self.root, check=True)

    def commit_all(self, msg: str) -> None:
        subprocess.run(["git", "add", "-A"], cwd=self.root, check=True)
        subprocess.run(["git", "commit", "-qm", msg], cwd=self.root, check=True)

    def setup_standard_repo(self, virtual: bool = True) -> None:
        cargo = '[workspace]\nmembers = ["crates/alpha", "kernel"]\nexclude = ["crates/isolated"]\n'
        if not virtual:
            cargo += '\n[package]\nname = "rootpkg"\nversion = "0.1.0"\n'
        write_file(self.root, "Cargo.toml", cargo)
        write_file(
            self.root,
            "scripts/no_per_process_tables_gate.sh",
            "#!/usr/bin/env bash\necho ok\n",
            executable=True,
        )
        write_file(self.root, "scripts/kernel_size.py", "print('size ok')\n")
        write_file(self.root, "scripts/check_abi_freeze.py", "print('abi ok')\n")
        write_file(
            self.root,
            "scripts/tests/test_kernel_design_guardrails.py",
            "import unittest\nclass T(unittest.TestCase):\n    def test_ok(self): pass\n",
        )
        write_file(
            self.root,
            "crates/alpha/Cargo.toml",
            '[package]\nname = "sex-alpha"\nversion = "0.1.0"\n',
        )
        write_file(self.root, "crates/alpha/src/lib.rs", "pub fn f() {}\n")
        write_file(
            self.root,
            "crates/sex-soma/Cargo.toml",
            '[package]\nname = "sex-soma"\nversion = "0.1.0"\n\n[workspace]\n',
        )
        write_file(self.root, "crates/sex-soma/src/lib.rs", "pub fn s() {}\n")
        write_file(
            self.root,
            "crates/isolated/Cargo.toml",
            '[package]\nname = "isolated"\nversion = "0.1.0"\n',
        )
        write_file(self.root, "crates/isolated/src/lib.rs", "pub fn i() {}\n")

    def test_empty_files_list_produces_clean_empty_plan(self) -> None:
        self.setup_standard_repo()
        rc, out, err = run_cli(
            "--repo-root", str(self.root), "--files", "--dry-run", "--json"
        )
        self.assertEqual(rc, 0, err)
        data = json.loads(out)
        self.assertEqual(data["changed_files"], [])
        self.assertEqual(data["gates"], [])
        self.assertEqual(data["policy_findings"], [])
        self.assertTrue(data["summary"]["ok"])

    def test_rs_file_routes_to_no_per_process_tables_gate(self) -> None:
        self.setup_standard_repo()
        rc, out, _ = run_cli(
            "--repo-root", str(self.root), "--files", "servers/foo/src/main.rs", "--dry-run", "--json"
        )
        self.assertEqual(rc, 0)
        data = json.loads(out)
        ids = [g["id"] for g in data["gates"]]
        self.assertEqual(ids, ["no_per_process_tables_gate"])
        self.assertEqual(data["gates"][0]["command"], ["bash", "scripts/no_per_process_tables_gate.sh"])

    def test_kernel_src_routes_to_all_kernel_gates_and_static_gate(self) -> None:
        self.setup_standard_repo()
        rc, out, _ = run_cli(
            "--repo-root",
            str(self.root),
            "--files",
            "kernel/src/sched.rs",
            "kernel/src/ipc.rs",
            "--dry-run",
            "--json",
        )
        self.assertEqual(rc, 0)
        data = json.loads(out)
        self.assertEqual(
            [g["id"] for g in data["gates"]],
            [
                "no_per_process_tables_gate",
                "kernel_size",
                "abi_freeze",
                "kernel_design_guardrails",
            ],
        )
        # Deduplicated per gate with sorted reasons
        self.assertEqual(data["gates"][1]["reasons"], ["kernel/src/ipc.rs", "kernel/src/sched.rs"])

    def test_kernel_optional_scripts_omitted_when_absent(self) -> None:
        write_file(self.root, "Cargo.toml", "[workspace]\nmembers = []\n")
        write_file(
            self.root,
            "scripts/tests/test_kernel_design_guardrails.py",
            "import unittest\nclass T(unittest.TestCase):\n    def test_ok(self): pass\n",
        )
        rc, out, _ = run_cli(
            "--repo-root", str(self.root), "--files", "kernel/src/main.rs", "--dry-run", "--json"
        )
        self.assertEqual(rc, 0)
        data = json.loads(out)
        self.assertEqual([g["id"] for g in data["gates"]], ["kernel_design_guardrails"])
        self.assertTrue(any("no_per_process_tables_gate.sh" in w for w in data["warnings"]))

    def test_crate_workspace_member_and_standalone_routing(self) -> None:
        self.setup_standard_repo()
        rc, out, _ = run_cli(
            "--repo-root",
            str(self.root),
            "--files",
            "crates/alpha/src/lib.rs",
            "crates/sex-soma/src/lib.rs",
            "crates/isolated/src/lib.rs",
            "crates/no_manifest/src/lib.rs",
            "--dry-run",
            "--json",
        )
        self.assertEqual(rc, 0)
        data = json.loads(out)
        by_id = {g["id"]: g for g in data["gates"]}
        self.assertIn("cargo_check:alpha", by_id)
        self.assertIn("cargo_check:sex-soma", by_id)
        self.assertIn("cargo_check:isolated", by_id)
        self.assertNotIn("cargo_check:no_manifest", by_id)

        self.assertEqual(
            by_id["cargo_check:alpha"]["command"],
            ["cargo", "check", "-p", "sex-alpha", "--no-default-features"],
        )
        self.assertEqual(by_id["cargo_check:alpha"]["env"], {"RUSTFLAGS": "-D warnings"})
        self.assertEqual(
            by_id["cargo_check:sex-soma"]["command"],
            ["cargo", "check", "--manifest-path", "crates/sex-soma/Cargo.toml", "--no-default-features"],
        )
        self.assertEqual(
            by_id["cargo_check:isolated"]["command"],
            ["cargo", "check", "--manifest-path", "crates/isolated/Cargo.toml", "--no-default-features"],
        )

    def test_python_script_routes_py_compile_and_matching_unittest(self) -> None:
        self.setup_standard_repo()
        write_file(self.root, "scripts/ci/helper.py", "def add(a, b):\n    return a + b\n")
        write_file(
            self.root,
            "scripts/tests/test_helper.py",
            "import unittest\nclass HelperTest(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(2, 2)\n",
        )
        write_file(self.root, "scripts/no_test.py", "VALUE = 42\n")
        rc, out, _ = run_cli(
            "--repo-root",
            str(self.root),
            "--files",
            "scripts/ci/helper.py",
            "scripts/no_test.py",
            "scripts/tests/test_helper.py",
            "--run",
            "--json",
        )
        self.assertEqual(rc, 0, out)
        data = json.loads(out)
        self.assertEqual([g["id"] for g in data["gates"]], ["py_compile", "unittest:test_helper"])
        self.assertTrue(all(g["status"] == "pass" for g in data["gates"]))
        self.assertTrue(data["summary"]["ok"])

    def test_standalone_tests_rs_routed_only_for_virtual_workspace(self) -> None:
        self.setup_standard_repo(virtual=True)
        write_file(self.root, "tests/smoke_check.rs", "#[test] fn ok() {}\n")
        write_file(self.root, "tests/sub/nested.rs", "fn helper() {}\n")
        rc, out, _ = run_cli(
            "--repo-root",
            str(self.root),
            "--files",
            "tests/smoke_check.rs",
            "tests/sub/nested.rs",
            "--dry-run",
            "--json",
        )
        self.assertEqual(rc, 0)
        data = json.loads(out)
        ids = [g["id"] for g in data["gates"]]
        self.assertEqual(ids, ["no_per_process_tables_gate", "rustc_test:smoke_check"])
        self.assertEqual(
            data["gates"][1]["command"][:7],
            ["rustc", "-O", "-C", "overflow-checks=on", "-D", "warnings", "--test"],
        )

        # Non-virtual workspace must omit rustc_test
        self.setup_standard_repo(virtual=False)
        rc2, out2, _ = run_cli(
            "--repo-root", str(self.root), "--files", "tests/smoke_check.rs", "--dry-run", "--json"
        )
        self.assertEqual(rc2, 0)
        data2 = json.loads(out2)
        self.assertEqual([g["id"] for g in data2["gates"]], ["no_per_process_tables_gate"])

    def test_policy_flags_trajectories_and_strict_policy_fails(self) -> None:
        self.setup_standard_repo()
        rc, out, _ = run_cli(
            "--repo-root",
            str(self.root),
            "--files",
            "docs/trajectories/episodes.jsonl",
            "--dry-run",
            "--json",
        )
        self.assertEqual(rc, 0)
        data = json.loads(out)
        self.assertEqual(data["policy_findings"][0]["id"], "trajectories_in_pr")
        self.assertEqual(data["policy_findings"][0]["severity"], "warning")
        self.assertEqual(data["summary"]["policy_warnings"], 1)
        self.assertTrue(data["summary"]["ok"])

        rc_strict, out_strict, _ = run_cli(
            "--repo-root",
            str(self.root),
            "--files",
            "docs/trajectories/episodes.jsonl",
            "--dry-run",
            "--strict-policy",
            "--json",
        )
        self.assertEqual(rc_strict, 1)
        data_strict = json.loads(out_strict)
        self.assertEqual(data_strict["policy_findings"][0]["severity"], "error")
        self.assertFalse(data_strict["summary"]["ok"])

    def test_policy_kernel_budget_raise_lower_and_missing_reason(self) -> None:
        self.setup_standard_repo()
        write_file(
            self.root,
            "spec/kernel_budget/2026-12-25-lower.toml",
            'change = -120\nreason = "Moved helper to server"\n',
        )
        write_file(
            self.root,
            "spec/kernel_budget/2026-12-25-raise-ok.toml",
            'change = 40\nreason = "Hardware IRQ trampoline cannot be a server"\n',
        )
        write_file(
            self.root,
            "spec/kernel_budget/2026-12-25-raise-bare.toml",
            "change = 25\nreason = \"   \"\n",
        )
        rc, out, _ = run_cli(
            "--repo-root",
            str(self.root),
            "--files",
            "spec/kernel_budget/2026-12-25-lower.toml",
            "spec/kernel_budget/2026-12-25-raise-ok.toml",
            "spec/kernel_budget/2026-12-25-raise-bare.toml",
            "--dry-run",
            "--json",
        )
        self.assertEqual(rc, 1)
        findings = {f["path"]: f for f in json.loads(out)["policy_findings"]}
        self.assertEqual(findings["spec/kernel_budget/2026-12-25-lower.toml"]["severity"], "info")
        self.assertEqual(findings["spec/kernel_budget/2026-12-25-raise-ok.toml"]["severity"], "warning")
        self.assertEqual(findings["spec/kernel_budget/2026-12-25-raise-bare.toml"]["severity"], "error")
        self.assertEqual(
            findings["spec/kernel_budget/2026-12-25-raise-bare.toml"]["id"],
            "kernel_budget_raise_missing_reason",
        )

    def test_spaces_and_weird_chars_in_filenames_no_shell(self) -> None:
        self.setup_standard_repo()
        weird = "scripts/my weird $(touch pwned) file;name.py"
        write_file(self.root, weird, "X = 1\n")
        rc, out, _ = run_cli(
            "--repo-root", str(self.root), "--files", weird, "--run", "--json"
        )
        self.assertEqual(rc, 0, out)
        self.assertFalse((self.root / "pwned").exists())
        data = json.loads(out)
        self.assertEqual(data["changed_files"], [weird])
        self.assertEqual(data["gates"][0]["status"], "pass")

    def test_leading_dash_python_filename_compiles_safely(self) -> None:
        self.setup_standard_repo()
        dash_py = "scripts/-weird.py"
        write_file(self.root, dash_py, "Y = 2\n")
        rc, out, _ = run_cli(
            "--repo-root", str(self.root), "--files", dash_py, "--run", "--json"
        )
        self.assertEqual(rc, 0, out)
        data = json.loads(out)
        self.assertEqual(data["gates"][0]["status"], "pass")
        self.assertIn("scripts/-weird.py", data["gates"][0]["command"])
        self.assertEqual(pg.safe_py_compile_arg("-foo.py"), "./-foo.py")

    def test_run_fail_fast_skips_remaining_gates(self) -> None:
        self.setup_standard_repo()
        write_file(self.root, "scripts/no_per_process_tables_gate.sh", "#!/usr/bin/env bash\nexit 1\n", executable=True)
        rc, out, _ = run_cli(
            "--repo-root",
            str(self.root),
            "--files",
            "kernel/src/main.rs",
            "--run",
            "--fail-fast",
            "--json",
        )
        self.assertEqual(rc, 1)
        data = json.loads(out)
        statuses = [g["status"] for g in data["gates"]]
        self.assertEqual(statuses[0], "fail")
        self.assertTrue(all(s == "skipped" for s in statuses[1:]))
        self.assertEqual(data["summary"]["failed"], 1)
        self.assertEqual(data["summary"]["skipped"], len(statuses) - 1)

    def test_run_without_fail_fast_executes_all_gates(self) -> None:
        self.setup_standard_repo()
        write_file(self.root, "scripts/no_per_process_tables_gate.sh", "#!/usr/bin/env bash\nexit 1\n", executable=True)
        rc, out, _ = run_cli(
            "--repo-root",
            str(self.root),
            "--files",
            "kernel/src/main.rs",
            "--run",
            "--json",
        )
        self.assertEqual(rc, 1)
        data = json.loads(out)
        self.assertEqual(data["gates"][0]["status"], "fail")
        self.assertEqual(data["gates"][1]["status"], "pass")
        self.assertEqual(data["gates"][2]["status"], "pass")
        self.assertEqual(data["gates"][3]["status"], "pass")
        self.assertEqual(data["summary"]["passed"], 3)
        self.assertEqual(data["summary"]["failed"], 1)

    def test_run_timeout_is_captured_cleanly(self) -> None:
        self.setup_standard_repo()
        write_file(
            self.root,
            "scripts/no_per_process_tables_gate.sh",
            "#!/usr/bin/env bash\nsleep 5\n",
            executable=True,
        )
        rc, out, _ = run_cli(
            "--repo-root",
            str(self.root),
            "--files",
            "apps/demo/src/main.rs",
            "--run",
            "--timeout",
            "0.2",
            "--json",
        )
        self.assertEqual(rc, 1)
        data = json.loads(out)
        self.assertEqual(data["gates"][0]["status"], "timeout")
        self.assertEqual(data["gates"][0]["exit_code"], 124)
        self.assertIsInstance(data["gates"][0]["elapsed_ms"], (int, float))

    def test_missing_tool_handled_cleanly_without_traceback(self) -> None:
        self.setup_standard_repo()
        gate = pg.GateSpec(
            id="missing_bin",
            kind="custom",
            command=["definitely-not-a-real-sexos-tool-xyz"],
            reasons=["demo.rs"],
        )
        pg.execute_gates(self.root, [gate], timeout_s=5.0, fail_fast=False)
        self.assertEqual(gate.status, "missing_tool")
        self.assertEqual(gate.exit_code, 127)

    def test_invalid_cli_arguments_rejected_with_exit_2(self) -> None:
        self.setup_standard_repo()
        for bad_args in (
            ("--repo-root", str(self.root), "--files", "--timeout", "0"),
            ("--repo-root", str(self.root), "--files", "--timeout", "-1.5"),
            ("--repo-root", str(self.root), "--files", "--timeout", "nan"),
            ("--repo-root", str(self.root), "--files", "--output", ""),
            ("--repo-root", str(self.root), "--files", "--output", "   "),
            ("--repo-root", str(self.root), "--files", "--dry-run", "--run"),
            ("--repo-root", str(self.root / "nonexistent"), "--files"),
        ):
            rc, _, err = run_cli(*bad_args)
            self.assertEqual(rc, 2, f"expected exit 2 for {bad_args}, got {rc}")
            self.assertTrue(err.strip())

    def test_git_diff_discovery_and_nonzero_git_exit(self) -> None:
        self.init_git_repo()
        self.setup_standard_repo()
        self.commit_all("base")
        write_file(self.root, "scripts/new_tool.py", "print('hi')\n")
        self.commit_all("feature")

        rc, out, err = run_cli(
            "--repo-root", str(self.root), "--base", "HEAD~1", "--dry-run", "--json"
        )
        self.assertEqual(rc, 0, err)
        data = json.loads(out)
        self.assertEqual(data["source"], "git-diff")
        self.assertEqual(data["changed_files"], ["scripts/new_tool.py"])
        self.assertEqual([g["id"] for g in data["gates"]], ["py_compile"])

        rc_bad, out_bad, _ = run_cli(
            "--repo-root", str(self.root), "--base", "does-not-exist-ref", "--json"
        )
        self.assertEqual(rc_bad, 2)
        self.assertFalse(json.loads(out_bad)["ok"])

    def test_non_utf8_git_path_emits_strict_rfc8259_json(self) -> None:
        self.setup_standard_repo()
        fake_proc = subprocess.CompletedProcess(
            args=["git"],
            returncode=0,
            stdout=b"scripts/bad\xffname.py\x00kernel/src/weird\xfe.rs\x00",
            stderr=b"",
        )
        with mock.patch.object(pg.subprocess, "run", return_value=fake_proc):
            rc, out, err = run_cli(
                "--repo-root", str(self.root), "--base", "origin/master", "--dry-run", "--json"
            )
        self.assertEqual(rc, 0, err)
        # Strict JSON parse with allow_nan=False re-check and UTF-8 encode round-trip
        parsed = json.loads(out)
        encoded = json.dumps(parsed, allow_nan=False).encode("utf-8")
        self.assertTrue(len(encoded) > 0)
        self.assertTrue(any("non-UTF-8 path" in w for w in parsed["warnings"]))
        self.assertIn("no_per_process_tables_gate", [g["id"] for g in parsed["gates"]])
        self.assertIn("kernel_size", [g["id"] for g in parsed["gates"]])

    def test_output_flag_writes_file_and_rejects_nan_json(self) -> None:
        self.setup_standard_repo()
        out_file = self.root / "reports" / "preflight.json"
        rc, stdout_txt, err = run_cli(
            "--repo-root",
            str(self.root),
            "--files",
            "kernel/src/main.rs",
            "--dry-run",
            "--json",
            "--output",
            str(out_file),
        )
        self.assertEqual(rc, 0, err)
        self.assertTrue(out_file.is_file())
        self.assertEqual(out_file.read_text(encoding="utf-8"), stdout_txt)
        with self.assertRaises(ValueError):
            pg.render_json({"bad": float("nan")})

    def test_script_runs_on_real_sexos_repo_dry_run(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--repo-root",
                str(REPO_ROOT),
                "--files",
                "kernel/src/main.rs",
                "crates/sex-soma/src/lib.rs",
                "docs/trajectories/episodes.jsonl",
                "--dry-run",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        ids = [g["id"] for g in data["gates"]]
        self.assertIn("no_per_process_tables_gate", ids)
        self.assertIn("kernel_size", ids)
        self.assertIn("abi_freeze", ids)
        self.assertIn("kernel_design_guardrails", ids)
        self.assertIn("cargo_check:sex-soma", ids)
        soma = next(g for g in data["gates"] if g["id"] == "cargo_check:sex-soma")
        self.assertIn("--manifest-path", soma["command"])
        self.assertIn("crates/sex-soma/Cargo.toml", soma["command"])
        self.assertEqual(data["policy_findings"][0]["id"], "trajectories_in_pr")

    def test_rustc_test_run_uses_and_cleans_temp_binary_path(self) -> None:
        self.setup_standard_repo(virtual=True)
        write_file(self.root, "tests/smoke_check.rs", "#[test] fn ok() {}\n")
        seen_out: list[Path] = []

        def fake_run(argv, **kwargs):
            out_path = Path(argv[argv.index("-o") + 1])
            seen_out.append(out_path)
            out_path.write_bytes(b"bin")
            return subprocess.CompletedProcess(args=argv, returncode=0, stdout=b"ok\n", stderr=b"")

        gates = pg.plan_gates(
            self.root,
            [pg.ChangedEntry("tests/smoke_check.rs", "tests/smoke_check.rs")],
            [],
        )
        rustc_gates = [g for g in gates if g.kind == "rustc_test"]
        self.assertEqual(len(rustc_gates), 1)
        with mock.patch.object(pg.subprocess, "run", side_effect=fake_run):
            pg.execute_gates(self.root, rustc_gates, timeout_s=5.0, fail_fast=False)
        self.assertEqual(rustc_gates[0].status, "pass")
        self.assertEqual(len(seen_out), 1)
        self.assertFalse(seen_out[0].parent.exists())


if __name__ == "__main__":
    unittest.main()
