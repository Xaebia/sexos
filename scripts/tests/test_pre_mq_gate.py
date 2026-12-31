#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for scripts/pre_mq_gate.py."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

SCRIPT = Path(__file__).resolve().parent.parent / "pre_mq_gate.py"
sys.path.insert(0, str(SCRIPT.parent))
import pre_mq_gate as gate  # noqa: E402


def _strict_json_loads(text: str) -> Any:
    def reject_const(token: str) -> Any:
        raise ValueError(f"non-finite JSON constant: {token}")

    def no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, val in pairs:
            if key in out:
                raise ValueError(f"duplicate JSON key: {key!r}")
            out[key] = val
        return out

    return json.loads(text, parse_constant=reject_const, object_pairs_hook=no_dups)


def _write_exec(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_repo(root: Path, remote_url: str | None = None) -> str:
    root.mkdir(parents=True, exist_ok=True)
    _git(root, "init", "-b", "master")
    _git(root, "config", "user.name", "Test Bot")
    _git(root, "config", "user.email", "test@example.invalid")
    (root / "shared.rs").write_text("line1\nline2\nline3\n", encoding="utf-8")
    (root / "other.rs").write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
    (root / "src").mkdir()
    (root / "src" / "with space.rs").write_text("one\ntwo\n", encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-m", "base")
    if remote_url:
        _git(root, "remote", "add", "origin", remote_url)
    return _git(root, "rev-parse", "HEAD")


def _commit_file(repo: Path, branch: str, start_ref: str, files: dict[str, str], msg: str) -> str:
    _git(repo, "checkout", "-B", branch, start_ref)
    for rel, content in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", msg)
    return _git(repo, "rev-parse", "HEAD")


def _checks_by_name(report: dict) -> dict[str, dict]:
    return {c["name"]: c for c in report["checks"]}


class PreMqGateTests(unittest.TestCase):
    def test_kernel_size_pass_warn_fail_and_unparseable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "scripts" / "kernel_size.py"

            # Slack >= 10 -> PASS
            _write_exec(
                script,
                "print('kernel/src            28910  budget 28929')\n"
                "print('  sex-pdx                 484')\n"
                "print('kernel-mode code      39300  ceiling 39344')\n"
                "print('sex-pdx modules named    62')\n",
            )
            res = gate.check_kernel_size(root, slack_warn=10)
            self.assertEqual(res["status"], "PASS")
            self.assertEqual(res["details"]["kernel_src_slack"], 19)
            self.assertEqual(res["details"]["kernel_mode_slack"], 44)
            self.assertEqual(res["details"]["sex_pdx_modules"], 62)
            self.assertEqual(res["warnings"], [])

            # Low slack (< 10, >= 0) -> WARN with explicit message
            _write_exec(
                script,
                "print('kernel/src            28925  budget 28929')\n"
                "print('kernel-mode code      39340  ceiling 39344')\n"
                "print('sex-pdx modules named    62')\n",
            )
            res = gate.check_kernel_size(root, slack_warn=10)
            self.assertEqual(res["status"], "WARN")
            self.assertEqual(res["details"]["kernel_src_slack"], 4)
            self.assertEqual(res["details"]["kernel_mode_slack"], 4)
            self.assertEqual(len(res["warnings"]), 2)

            # Over budget -> FAIL
            _write_exec(
                script,
                "print('kernel/src            28930  budget 28929')\n"
                "print('kernel-mode code      39344  ceiling 39344')\n",
            )
            res = gate.check_kernel_size(root, slack_warn=10)
            self.assertEqual(res["status"], "FAIL")
            self.assertIn("over budget by 1", res["summary"])

            # Unparseable output -> FAIL
            _write_exec(script, "print('unexpected output')\n")
            res = gate.check_kernel_size(root, slack_warn=10)
            self.assertEqual(res["status"], "FAIL")
            self.assertIn("could not parse", res["summary"])

    def test_x17_pr_toml_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(gate.check_x17_pr_toml(root, None)["status"], "SKIPPED")
            self.assertEqual(gate.check_x17_pr_toml(root, 0)["status"], "FAIL")
            self.assertEqual(gate.check_x17_pr_toml(root, 9999)["status"], "FAIL")

            checks_dir = root / "scripts" / "x17" / "checks"
            checks_dir.mkdir(parents=True)
            (checks_dir / "pr-42.toml").write_text(
                'name = "pr-42"\nproof = "P3"\n[[step]]\nsend = "net"\nwait = 5\n',
                encoding="utf-8",
            )
            ok = gate.check_x17_pr_toml(root, 42)
            self.assertEqual(ok["status"], "PASS")
            self.assertEqual(ok["details"]["steps"], 1)
            self.assertEqual(ok["details"]["proof"], "P3")

            (checks_dir / "pr-43.toml").write_text('name = "unterminated\n', encoding="utf-8")
            bad = gate.check_x17_pr_toml(root, 43)
            self.assertEqual(bad["status"], "FAIL")
            self.assertIn("invalid TOML", bad["summary"])

            (checks_dir / "pr-44.toml").write_text("", encoding="utf-8")
            empty = gate.check_x17_pr_toml(root, 44)
            self.assertEqual(empty["status"], "FAIL")
            self.assertIn("empty TOML", empty["summary"])

    def test_missing_scripts_skip_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            _init_repo(repo)
            report = gate.run_gates(repo, base_ref="master", head_ref="master")
            by_name = _checks_by_name(report)
            self.assertTrue(report["ok"])
            self.assertEqual(report["status"], "PASS")
            for name in (
                "kernel_size",
                "abi_freeze",
                "self_wait_pin",
                "mesa_check_wire",
                "x17_pr_check",
                "tls_platform",
                "x17_budgets",
                "merge_queue",
                "pr_overlap",
            ):
                self.assertEqual(by_name[name]["status"], "SKIPPED", name)
            self.assertEqual(by_name["merge_base"]["status"], "PASS")

    def test_abi_self_wait_and_wire_pass_and_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            abi = root / "scripts" / "check_abi_freeze.py"
            snap = root / "docs" / "abi" / "SYSCALL_ABI_V1_SNAPSHOT.json"
            _write_exec(abi, "import sys; print('{\"ok\": true}')\n")
            # Missing snapshot -> SKIPPED
            self.assertEqual(gate.check_abi_freeze(root)["status"], "SKIPPED")

            snap.parent.mkdir(parents=True)
            snap.write_text("{}", encoding="utf-8")
            _write_exec(
                abi,
                "import json\n"
                "print(json.dumps({'ok': True, 'summary': {'syscalls': 58, 'pdx_opcodes': 26, 'repr_c_structs': 27, 'additions': 1}, 'violations': [], 'additions': [{}]}))\n",
            )
            res = gate.check_abi_freeze(root)
            self.assertEqual(res["status"], "PASS")
            self.assertIn("+1 additive", res["summary"])

            _write_exec(
                abi,
                "import json, sys\n"
                "print(json.dumps({'ok': False, 'violations': [{'message': 'syscall 5 removed'}]}))\n"
                "sys.exit(1)\n",
            )
            res = gate.check_abi_freeze(root)
            self.assertEqual(res["status"], "FAIL")
            self.assertIn("syscall 5 removed", res["summary"])

            swp = root / "scripts" / "self_wait_pin.py"
            _write_exec(swp, "print('every self-wait pin matches the tree')\n")
            self.assertEqual(gate.check_self_wait_pin(root)["status"], "PASS")
            _write_exec(swp, "import sys\nprint('stale timed pin: kernel/src/sched.rs')\nsys.exit(1)\n")
            res = gate.check_self_wait_pin(root)
            self.assertEqual(res["status"], "FAIL")
            self.assertIn("kernel/src/sched.rs", res["summary"])

            wire = root / "ports" / "mesa" / "check_wire.py"
            _write_exec(wire, "print('nvk_ring.rs == sexos_nvk_ring.h: 16 constants')\n")
            self.assertEqual(gate.check_mesa_wire(root)["status"], "PASS")
            _write_exec(wire, "import sys\nprint('nvk_ring.rs OP_EXEC mismatch')\nsys.exit(1)\n")
            res = gate.check_mesa_wire(root)
            self.assertEqual(res["status"], "FAIL")
            self.assertIn("OP_EXEC mismatch", res["summary"])

    def test_merge_base_clean_conflict_and_missing_ref(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            base = _init_repo(repo)
            _commit_file(repo, "clean", base, {"clean.rs": "ok\n"}, "clean change")
            ok_res, _, _ = gate.check_merge_base(repo, "master", "clean")
            self.assertEqual(ok_res["status"], "PASS")

            # Change master on shared.rs and a path containing a space.
            _commit_file(
                repo,
                "master",
                base,
                {"shared.rs": "master-line\nline2\nline3\n", "src/with space.rs": "master\ntwo\n"},
                "master edit",
            )
            _commit_file(
                repo,
                "conflict",
                base,
                {"shared.rs": "branch-line\nline2\nline3\n", "src/with space.rs": "branch\ntwo\n"},
                "branch edit",
            )
            bad_res, _, _ = gate.check_merge_base(repo, "master", "conflict")
            self.assertEqual(bad_res["status"], "CONFLICT")
            self.assertEqual(bad_res["details"]["files"], ["shared.rs", "src/with space.rs"])

            # Missing base ref -> FAIL
            miss_res, _, _ = gate.check_merge_base(repo, "refs/heads/does-not-exist", "conflict")
            self.assertEqual(miss_res["status"], "FAIL")
            self.assertIn("cannot resolve base", miss_res["summary"])

    def test_parse_github_slug_and_branch(self) -> None:
        self.assertEqual(gate.parse_github_slug("git@github.com:Xaebia/sexos.git"), ("Xaebia", "sexos"))
        self.assertEqual(gate.parse_github_slug("ssh://git@github.com/Xaebia/sexos"), ("Xaebia", "sexos"))
        self.assertEqual(gate.parse_github_slug("https://github.com/Xaebia/sexos.git"), ("Xaebia", "sexos"))
        self.assertIsNone(gate.parse_github_slug("root@zima:/srv/media/radicle/repos/sexos"))
        self.assertEqual(gate.branch_from_base_ref("origin/master"), "master")
        self.assertEqual(gate.branch_from_base_ref("refs/heads/main"), "main")
        self.assertEqual(gate.branch_from_base_ref("refs/remotes/origin/dev"), "dev")

    def test_mq_missing_gh_offline_empty_and_null(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            head = _init_repo(repo, remote_url="git@github.com:acme/demo.git")

            # Missing gh -> SKIPPED
            with mock.patch.object(gate.shutil, "which", side_effect=lambda name: None if name == "gh" else "/usr/bin/git"):
                res = gate.check_merge_queue(repo, "origin/master", head, enabled=True, pr=None)
            self.assertEqual(res["status"], "SKIPPED")
            self.assertIn("gh CLI not found", res["summary"])

            fake_bin = Path(tmp) / "bin"
            fake_gh = fake_bin / "gh"
            env_path = f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}"

            # Offline / failing gh -> SKIPPED
            _write_exec(fake_gh, "#!/usr/bin/env python3\nimport sys\nsys.stderr.write('error connecting to api.github.com\\n')\nsys.exit(1)\n")
            with mock.patch.dict(os.environ, {"PATH": env_path}):
                res = gate.check_merge_queue(repo, "origin/master", head, enabled=True, pr=None)
            self.assertEqual(res["status"], "SKIPPED")
            self.assertIn("api.github.com", res["summary"])

            # mergeQueue: null -> PASS
            _write_exec(
                fake_gh,
                "#!/usr/bin/env python3\nimport json\nprint(json.dumps({'data': {'repository': {'mergeQueue': None}}}))\n",
            )
            with mock.patch.dict(os.environ, {"PATH": env_path}):
                res = gate.check_merge_queue(repo, "origin/master", head, enabled=True, pr=None)
            self.assertEqual(res["status"], "PASS")
            self.assertIn("no active merge queue", res["summary"])

            # Empty mergeQueue -> PASS
            _write_exec(
                fake_gh,
                "#!/usr/bin/env python3\nimport json\nprint(json.dumps({'data': {'repository': {'mergeQueue': {'id': 'Q', 'entries': {'nodes': []}}}}}))\n",
            )
            with mock.patch.dict(os.environ, {"PATH": env_path}):
                res = gate.check_merge_queue(repo, "origin/master", head, enabled=True, pr=None)
            self.assertEqual(res["status"], "PASS")
            self.assertIn("empty", res["summary"])

    def test_mq_conflict_simulation_reports_exact_pr_files_and_self_skip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            base = _init_repo(repo, remote_url="https://github.com/acme/demo.git")
            # MQ entry 1 (PR #101) modifies shared.rs.
            mq1 = _commit_file(repo, "mq1", base, {"shared.rs": "mq1-line\nline2\nline3\n"}, "pr 101")
            # MQ entry 2 (PR #102) builds cumulatively on mq1 and also modifies other.rs.
            mq2 = _commit_file(repo, "mq2", mq1, {"other.rs": "mq2-alpha\nbeta\ngamma\n"}, "pr 102")
            # MQ entry 3 (PR #103) touches an unrelated file (clean).
            mq3 = _commit_file(repo, "mq3", base, {"unrelated.rs": "hi\n"}, "pr 103")
            # Our HEAD edits both shared.rs and other.rs.
            head = _commit_file(
                repo,
                "feature",
                base,
                {"shared.rs": "head-line\nline2\nline3\n", "other.rs": "head-alpha\nbeta\ngamma\n"},
                "feature",
            )

            payload = {
                "data": {
                    "repository": {
                        "mergeQueue": {
                            "id": "MQ_1",
                            "entries": {
                                "nodes": [
                                    {
                                        "position": 1,
                                        "state": "AWAITING_CHECKS",
                                        "headCommit": {"oid": mq1},
                                        "pullRequest": {"number": 101, "title": "Edit shared", "headRefOid": mq1},
                                    },
                                    {
                                        "position": 2,
                                        "state": "AWAITING_CHECKS",
                                        "headCommit": {"oid": mq2},
                                        "pullRequest": {"number": 102, "title": "Edit other", "headRefOid": mq2},
                                    },
                                    {
                                        "position": 3,
                                        "state": "AWAITING_CHECKS",
                                        "headCommit": {"oid": mq3},
                                        "pullRequest": {"number": 103, "title": "Unrelated", "headRefOid": mq3},
                                    },
                                    {
                                        "position": 4,
                                        "state": "QUEUED",
                                        "headCommit": {"oid": head},
                                        "pullRequest": {"number": 200, "title": "Self PR", "headRefOid": head},
                                    },
                                ]
                            },
                        }
                    }
                }
            }
            fake_bin = Path(tmp) / "bin"
            _write_exec(
                fake_bin / "gh",
                f"#!/usr/bin/env python3\nimport json\nprint(json.dumps({payload!r}))\n",
            )
            env_path = f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}"
            with mock.patch.dict(os.environ, {"PATH": env_path}):
                res = gate.check_merge_queue(repo, "origin/master", head, enabled=True, pr=200)

            self.assertEqual(res["status"], "CONFLICT")
            self.assertEqual(res["details"]["conflicting_prs"], [101, 102])
            self.assertEqual(res["details"]["conflicting_files"], ["other.rs", "shared.rs"])
            entries = {e["pr"]: e for e in res["details"]["entries"]}
            self.assertEqual(entries[101]["introduced_files"], ["shared.rs"])
            self.assertEqual(entries[102]["files"], ["other.rs", "shared.rs"])
            self.assertEqual(entries[102]["introduced_files"], ["other.rs"])
            self.assertEqual(entries[103]["status"], "PASS")
            self.assertEqual(entries[200]["ref_source"], "self")
            self.assertEqual(entries[200]["status"], "SKIPPED")

    def test_mq_unfetchable_commit_skips_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            head = _init_repo(repo, remote_url="https://github.com/acme/demo.git")
            bogus = "deadbeef" * 5
            payload = {
                "data": {
                    "repository": {
                        "mergeQueue": {
                            "id": "MQ_1",
                            "entries": {
                                "nodes": [
                                    {
                                        "position": 1,
                                        "state": "QUEUED",
                                        "headCommit": {"oid": bogus},
                                        "pullRequest": {"number": 555, "title": "Remote", "headRefOid": bogus},
                                    }
                                ]
                            },
                        }
                    }
                }
            }
            fake_bin = Path(tmp) / "bin"
            _write_exec(
                fake_bin / "gh",
                f"#!/usr/bin/env python3\nimport json\nprint(json.dumps({payload!r}))\n",
            )
            env_path = f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}"
            with (
                mock.patch.dict(os.environ, {"PATH": env_path}),
                mock.patch.object(gate, "_fetch_missing_commits"),
                mock.patch.object(gate, "_fetch_pr_head", return_value=None),
            ):
                res = gate.check_merge_queue(repo, "origin/master", head, enabled=True, pr=None)
            self.assertEqual(res["status"], "SKIPPED")
            self.assertTrue(res["warnings"])

    def test_p1_fetch_oid_injection_and_separator_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            head = _init_repo(repo, remote_url="https://github.com/acme/demo.git")
            valid_oid = "a" * 40
            valid_sha256 = "b" * 64
            malicious = "--upload-pack=/bin/echo_pwn_probe"

            with mock.patch.object(gate, "_run", return_value=(0, "", "", None)) as run_mock:
                # Only malicious/invalid OIDs -> git fetch is never even invoked.
                gate._fetch_missing_commits(repo, [malicious, "not-a-sha", "abc123", f"{valid_oid}\n"])
                run_mock.assert_not_called()

                # Valid OIDs alongside malicious input -> filtered + `--` separator inserted.
                gate._fetch_missing_commits(repo, [malicious, valid_oid, valid_sha256])
                run_mock.assert_called_once()
                cmd = run_mock.call_args.args[0]
                self.assertIn("--", cmd)
                sep = cmd.index("--")
                self.assertEqual(cmd[sep + 1 :], [valid_oid, valid_sha256])

                # _fetch_pr_head rejects bool/non-positive PRs and uses `--`.
                run_mock.reset_mock()
                self.assertIsNone(gate._fetch_pr_head(repo, True))  # type: ignore[arg-type]
                self.assertIsNone(gate._fetch_pr_head(repo, -1))
                run_mock.assert_not_called()

            # End-to-end via GraphQL MQ JSON: malicious headCommit.oid never reaches git fetch.
            payload = {
                "data": {
                    "repository": {
                        "mergeQueue": {
                            "id": "MQ_1",
                            "entries": {
                                "nodes": [
                                    {
                                        "position": 1,
                                        "state": "QUEUED",
                                        "headCommit": {"oid": malicious},
                                        "pullRequest": {"number": 77, "title": "Bad", "headRefOid": malicious},
                                    }
                                ]
                            },
                        }
                    }
                }
            }
            fake_bin = Path(tmp) / "bin"
            _write_exec(
                fake_bin / "gh",
                f"#!/usr/bin/env python3\nimport json\nprint(json.dumps({payload!r}))\n",
            )
            env_path = f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}"
            with (
                mock.patch.dict(os.environ, {"PATH": env_path}),
                mock.patch.object(gate, "_fetch_pr_head", return_value=None),
            ):
                res = gate.check_merge_queue(repo, "origin/master", head, enabled=True, pr=None)
            self.assertEqual(res["status"], "SKIPPED")
            self.assertIn("invalid or missing commit OID", res["details"]["entries"][0]["reason"])

    def test_p1_abi_freeze_malformed_json_shapes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            abi = root / "scripts" / "check_abi_freeze.py"
            snap = root / "docs" / "abi" / "SYSCALL_ABI_V1_SNAPSHOT.json"
            snap.parent.mkdir(parents=True)
            snap.write_text("{}", encoding="utf-8")

            cases = [
                (0, {"summary": "oops"}, "FAIL", "summary must be an object"),
                (1, {"violations": 42}, "FAIL", "exit 1"),
                (1, {"violations": ["boom"]}, "FAIL", "boom"),
                (1, {"violations": [None]}, "FAIL", "None"),
            ]
            for rc, payload, expected_status, expected_substr in cases:
                _write_exec(
                    abi,
                    f"import json, sys\nprint(json.dumps({payload!r}))\nsys.exit({rc})\n",
                )
                res = gate.check_abi_freeze(root)
                self.assertEqual(res["status"], expected_status, payload)
                self.assertIn(expected_substr, res["summary"], payload)

    def test_p1_mq_malformed_graphql_json_shapes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            head = _init_repo(repo, remote_url="https://github.com/acme/demo.git")
            fake_bin = Path(tmp) / "bin"
            env_path = f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}"

            cases = [
                ({"errors": ["boom"]}, "SKIPPED", "boom"),
                (["not", "a", "dict"], "SKIPPED", "expected object"),
                ({"data": {"repository": {"mergeQueue": "bad"}}}, "SKIPPED", "mergeQueue must be an object"),
                ({"data": {"repository": {"mergeQueue": {"entries": {"nodes": "bad"}}}}}, "SKIPPED", "entries.nodes must be a list"),
                ({"data": {"repository": {"mergeQueue": {"entries": {"nodes": [None]}}}}}, "SKIPPED", "malformed mergeQueue entries"),
                ({"data": {"repository": {"mergeQueue": {"entries": {"nodes": [{"position": True, "headCommit": "bad", "pullRequest": "bad"}]}}}}}, "SKIPPED", "invalid or missing commit OID"),
            ]
            for payload, expected_status, expected_substr in cases:
                _write_exec(
                    fake_bin / "gh",
                    f"#!/usr/bin/env python3\nimport json\nprint(json.dumps({payload!r}))\n",
                )
                with mock.patch.dict(os.environ, {"PATH": env_path}):
                    res = gate.check_merge_queue(repo, "origin/master", head, enabled=True, pr=None)
                self.assertEqual(res["status"], expected_status, payload)
                self.assertIn(expected_substr, res["summary"] if "entries" not in res["details"] or not res["details"]["entries"] else res["details"]["entries"][0].get("reason") or res["summary"], payload)

    def test_cli_json_human_and_no_hardcoded_paths(self) -> None:
        src = SCRIPT.read_text(encoding="utf-8")
        self.assertNotIn("/Users/", src)
        self.assertNotIn("/home/", src)

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            base = _init_repo(repo)
            _write_exec(
                repo / "scripts" / "kernel_size.py",
                "print('kernel/src            28925  budget 28929')\n"
                "print('kernel-mode code      39272  ceiling 39344')\n",
            )
            # Clean run with --json -> exit 0, WARN due to low slack
            proc = subprocess.run(
                [sys.executable, str(SCRIPT), "--repo-root", str(repo), "--base", "master", "--head", base, "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            data = _strict_json_loads(proc.stdout)
            self.assertTrue(data["ok"])
            self.assertEqual(data["status"], "WARN")
            self.assertIn("LOW SLACK", data["warnings"][0])

            # Conflict run with human table -> exit 1
            _commit_file(repo, "master", base, {"shared.rs": "a\nline2\nline3\n"}, "m")
            _commit_file(repo, "other", base, {"shared.rs": "b\nline2\nline3\n"}, "o")
            proc = subprocess.run(
                [sys.executable, str(SCRIPT), "--repo-root", str(repo), "--base", "master", "--head", "other"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("CONFLICT", proc.stdout)
            self.assertIn("shared.rs", proc.stdout)

    def test_bench_path_boundaries_and_normalization(self) -> None:
        hooks = {h["name"]: h["paths"] for h in gate.BENCH_HOOKS}
        hyperion = hooks["hyperion"]
        pixel_glyph = hooks["pixel_glyph"]

        # Dotfile leading dot preserved; ./ prefix normalized cleanly.
        self.assertEqual(gate.normalize_repo_path(".github/workflows/ci.yml"), ".github/workflows/ci.yml")
        self.assertEqual(gate.normalize_repo_path("./crates/sex-font/src/lib.rs"), "crates/sex-font/src/lib.rs")
        self.assertEqual(gate.normalize_repo_path(r"crates\sex-image\src\lib.rs"), "crates/sex-image/src/lib.rs")

        # Prefix boundary: crates/sex-image-foo MUST NOT match crates/sex-image/.
        self.assertEqual(gate.matches_bench_paths(["crates/sex-image-foo/src/lib.rs"], pixel_glyph), [])
        self.assertEqual(gate.matches_bench_paths(["crates/sex-image/src/lib.rs"], pixel_glyph), ["crates/sex-image/src/lib.rs"])

        # Exact file boundary: canvas.rs.bak does not trigger pixel_glyph, canvas.rs and svg.rs do.
        self.assertEqual(gate.matches_bench_paths(["crates/sex-web/src/canvas.rs.bak"], pixel_glyph), [])
        self.assertEqual(gate.matches_bench_paths(["crates/sex-web/src/canvas.rs.bak"], hyperion), ["crates/sex-web/src/canvas.rs.bak"])
        self.assertEqual(gate.matches_bench_paths(["crates/sex-web/src/chrome.rs"], pixel_glyph), [])
        self.assertEqual(gate.matches_bench_paths(["crates/sex-web/src/chrome.rs"], hyperion), ["crates/sex-web/src/chrome.rs"])
        for shared in (
            "crates/sex-web/src/canvas.rs",
            "crates/sex-web/src/svg.rs",
            "crates/sex-web/src/canvas/backend.rs",
        ):
            self.assertEqual(gate.matches_bench_paths([shared], hyperion), [shared])
            self.assertEqual(gate.matches_bench_paths([shared], pixel_glyph), [shared])

        # Real repo crate coverage (no phantom crates), including apps/web/ and baseline paths.
        self.assertEqual(
            gate.matches_bench_paths(
                [
                    "apps/web/index.html",
                    "crates/sex-html/src/layout.rs",
                    "crates/sex-js/src/fast_vm.rs",
                    "crates/sex-shields/src/lib.rs",
                    "docs/perf/hyperion_baseline.json",
                    "scripts/hyperion_bench.py",
                ],
                hyperion,
            ),
            [
                "apps/web/index.html",
                "crates/sex-html/src/layout.rs",
                "crates/sex-js/src/fast_vm.rs",
                "crates/sex-shields/src/lib.rs",
                "docs/perf/hyperion_baseline.json",
                "scripts/hyperion_bench.py",
            ],
        )
        self.assertEqual(gate.matches_bench_paths(["apps/web/index.html"], pixel_glyph), [])
        self.assertEqual(
            gate.matches_bench_paths(
                [
                    "./crates/sex-font/src/raster.rs",
                    "crates/sex-shape/src/bidi.rs",
                    "crates/sex-textedit/src/editor.rs",
                    "crates/sex-canvas/src/svg_raster.rs",
                    "docs/perf/pixel_glyph_baseline.json",
                    "scripts/pixel_glyph_bench.py",
                ],
                pixel_glyph,
            ),
            [
                "crates/sex-canvas/src/svg_raster.rs",
                "crates/sex-font/src/raster.rs",
                "crates/sex-shape/src/bidi.rs",
                "crates/sex-textedit/src/editor.rs",
                "docs/perf/pixel_glyph_baseline.json",
                "scripts/pixel_glyph_bench.py",
            ],
        )

    def test_default_mode_never_runs_benches_and_preserves_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            base = _init_repo(repo)
            marker = Path(tmp) / "bench_ran.marker"
            _write_exec(
                repo / "scripts" / "hyperion_bench.py",
                f"import pathlib, sys\npathlib.Path({str(marker)!r}).write_text('ran')\nsys.exit(1)\n",
            )
            _commit_file(repo, "feat", base, {"crates/sex-web/src/chrome.rs": "// edit\n"}, "touch web")

            t0 = time.monotonic()
            proc = subprocess.run(
                [sys.executable, str(SCRIPT), "--repo-root", str(repo), "--base", "master", "--head", "feat", "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
            elapsed = time.monotonic() - t0
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            self.assertLess(elapsed, 5.0)
            self.assertFalse(marker.exists(), "default mode must not execute bench scripts")
            data = _strict_json_loads(proc.stdout)
            self.assertEqual(
                [c["name"] for c in data["checks"]],
                [
                    "kernel_size",
                    "abi_freeze",
                    "self_wait_pin",
                    "mesa_check_wire",
                    "x17_pr_check",
                    "tls_platform",
                    "x17_budgets",
                    "merge_base",
                    "merge_queue",
                    "pr_overlap",
                ],
            )
            by_name = _checks_by_name(data)
            self.assertEqual(by_name["tls_platform"]["status"], "SKIPPED")
            self.assertEqual(by_name["pr_overlap"]["status"], "SKIPPED")

    def test_benches_skip_when_missing_script_or_non_matching_or_empty_diff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            base = _init_repo(repo)
            marker = Path(tmp) / "pixel_ran.marker"

            # Matching hyperion path with missing scripts/hyperion_bench.py -> graceful SKIP, exit 0.
            # Present failing scripts/pixel_glyph_bench.py with non-matching paths -> SKIP, never run.
            _commit_file(
                repo,
                "feat",
                base,
                {"crates/sex-html/src/layout.rs": "// layout\n", "crates/sex-image-foo/src/lib.rs": "// not image\n"},
                "touch html and decoy crate",
            )
            # Write the mock script after committing `feat` so the script itself is not in the diff.
            _write_exec(
                repo / "scripts" / "pixel_glyph_bench.py",
                f"import pathlib, sys\npathlib.Path({str(marker)!r}).write_text('ran')\nsys.exit(1)\n",
            )

            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--repo-root",
                    str(repo),
                    "--base",
                    "master",
                    "--head",
                    "feat",
                    "--run-benches",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            self.assertFalse(marker.exists())
            by_name = _checks_by_name(_strict_json_loads(proc.stdout))
            self.assertEqual(by_name["bench_hyperion"]["status"], "SKIPPED")
            self.assertEqual(by_name["bench_hyperion"]["details"]["reason"], "bench script not present")
            self.assertEqual(by_name["bench_pixel_glyph"]["status"], "SKIPPED")
            self.assertEqual(by_name["bench_pixel_glyph"]["details"]["reason"], "no matching changed paths")

            # Empty diff (base == head) -> both skipped, exit 0.
            report = gate.run_gates(repo, base_ref="master", head_ref="master", run_benches=True)
            self.assertTrue(report["ok"])
            by_name = _checks_by_name(report)
            self.assertEqual(by_name["bench_hyperion"]["status"], "SKIPPED")
            self.assertEqual(by_name["bench_pixel_glyph"]["status"], "SKIPPED")
            self.assertFalse(marker.exists())

    def test_benches_pass_fail_regression_timeout_and_json_out(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            base = _init_repo(repo)
            _commit_file(
                repo,
                "feat",
                base,
                {
                    "crates/sex-web/src/chrome.rs": "// web\n",
                    "crates/sex-image/src/lib.rs": "// img\n",
                },
                "touch web and image",
            )
            hyperion = repo / "scripts" / "hyperion_bench.py"
            pixel = repo / "scripts" / "pixel_glyph_bench.py"
            hyperion_base = repo / "docs" / "perf" / "hyperion_baseline.json"
            hyperion_base.parent.mkdir(parents=True, exist_ok=True)
            hyperion_base.write_text('{"schema_version": 1, "metrics": {}}\n', encoding="utf-8")

            # Verify #1770/#1796 CLI invocation: hyperion gets --json --compare <baseline>;
            # pixel_glyph (missing baseline) gets --json only and emits WARN with baseline_missing.
            hyperion_report = {
                "schema_version": 1,
                "tool": "hyperion_bench",
                "metrics": {
                    "html_parse_us": {
                        "unit": "us",
                        "direction": "lower_is_better",
                        "host_caveat": "host-arm64",
                        "iters": 7,
                        "min": 924.9,
                        "mean": 1169.4,
                        "p50": 1113.5,
                        "p99": 1410.2,
                        "samples": [1398.0, 1113.5],
                    }
                },
                "comparison": {
                    "passed": True,
                    "max_regression_pct": 10.0,
                    "regressed_metrics": [],
                    "geomean_speedup": 1.12,
                    "rows": [
                        {
                            "metric": "html_parse_us",
                            "label": "HTML parse",
                            "unit": "us",
                            "before_p50": 1247.0,
                            "after_p50": 1113.5,
                            "delta_pct": -10.7,
                            "speedup": 1.12,
                            "status": "FASTER",
                        }
                    ],
                },
            }
            args_log = Path(tmp) / "args.json"
            _write_exec(
                hyperion,
                f"import json, pathlib, sys\n"
                f"p = pathlib.Path({str(args_log)!r})\n"
                f"data = json.loads(p.read_text(), object_pairs_hook=dict) if p.exists() else {{}}\n"
                f"data['hyperion'] = sys.argv[1:]\n"
                f"p.write_text(json.dumps(data))\n"
                f"print(json.dumps({hyperion_report!r}))\n",
            )
            _write_exec(
                pixel,
                f"import json, pathlib, sys\n"
                f"p = pathlib.Path({str(args_log)!r})\n"
                f"data = json.loads(p.read_text(), object_pairs_hook=dict) if p.exists() else {{}}\n"
                f"data['pixel_glyph'] = sys.argv[1:]\n"
                f"p.write_text(json.dumps(data))\n"
                f"print(json.dumps({{'ok': True, 'regression': False, 'summary': 'glyph p50 1.2ms', 'metrics': {{'p50_ms': 1.2}}}}))\n",
            )
            bench_out = Path(tmp) / "out" / "benches.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--repo-root",
                    str(repo),
                    "--base",
                    "master",
                    "--head",
                    "feat",
                    "--run-benches",
                    "--bench-json-out",
                    str(bench_out),
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            recorded_args = _strict_json_loads(args_log.read_text(encoding="utf-8"))
            self.assertEqual(recorded_args["hyperion"], ["--json", "--compare", str(hyperion_base.resolve())])
            self.assertEqual(recorded_args["pixel_glyph"], ["--json"])
            by_name = _checks_by_name(_strict_json_loads(proc.stdout))
            self.assertEqual(by_name["bench_hyperion"]["status"], "PASS")
            self.assertTrue(by_name["bench_hyperion"]["details"]["baseline_used"])
            self.assertFalse(by_name["bench_hyperion"]["details"]["baseline_missing"])
            self.assertIn("geomean 1.12x", by_name["bench_hyperion"]["summary"])
            self.assertEqual(by_name["bench_pixel_glyph"]["status"], "WARN")
            self.assertTrue(by_name["bench_pixel_glyph"]["details"]["baseline_missing"])
            self.assertEqual(by_name["bench_pixel_glyph"]["summary"], "glyph p50 1.2ms")
            self.assertEqual(by_name["bench_core_perf"]["status"], "SKIPPED")
            self.assertTrue(bench_out.is_file())
            out_data = _strict_json_loads(bench_out.read_text(encoding="utf-8"))
            self.assertTrue(out_data["ok"])
            self.assertEqual(len(out_data["benches"]), 3)

            # Passing JSON with dict summary + non-zero exit fail-closed.
            _write_exec(
                hyperion,
                "import json\nprint(json.dumps({'ok': True, 'summary': {'fps': 120, 'p95_ms': 8.3}}))\n",
            )
            _write_exec(pixel, "import sys\nsys.stderr.write('regression -18%\\n')\nsys.exit(2)\n")
            proc = subprocess.run(
                [sys.executable, str(SCRIPT), "--repo-root", str(repo), "--base", "master", "--head", "feat", "--run-benches", "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 1)
            by_name = _checks_by_name(_strict_json_loads(proc.stdout))
            self.assertEqual(by_name["bench_hyperion"]["status"], "PASS")
            self.assertEqual(by_name["bench_pixel_glyph"]["status"], "FAIL")
            self.assertIn("regression -18%", by_name["bench_pixel_glyph"]["summary"])

            # Exit 0 but JSON signals regression / failure (#1770/#1796 comparison.passed + top-level verdicts).
            for payload, expected in (
                ("{'ok': False}", "ok=false"),
                ("{'passed': False}", "passed=false"),
                ("{'pass': False}", "pass=false"),
                ("{'error': 'harness boom'}", "harness boom"),
                ("{'regression': True}", "regression=true"),
                ("{'status': 'REGRESSION'}", "status=REGRESSION"),
                (
                    "{'comparison': {'passed': False, 'regressed_metrics': ['html_parse_us', 'query_us']}}",
                    "html_parse_us, query_us",
                ),
                (
                    "{'comparison': {'passed': True, 'regressed_metrics': ['html_parse_us']}}",
                    "contradiction",
                ),
                (
                    "{'comparison': {'passed': True, 'rows': [{'metric': 'query_us', 'status': 'REGRESSED'}]}}",
                    "contradiction",
                ),
                (
                    "{'comparison': {'passed': True, 'rows': [{'metric': 'layout_us', 'status': 'FAIL'}]}}",
                    "layout_us",
                ),
                (
                    "{'comparison': {'passed': True, 'rows': [{'metric': 'style_us', 'status': 'REGRESSION'}]}}",
                    "style_us",
                ),
            ):
                _write_exec(pixel, f"import json\nprint(json.dumps({payload}))\n")
                report = gate.run_gates(repo, base_ref="master", head_ref="feat", run_benches=True)
                self.assertFalse(report["ok"], payload)
                by_name = _checks_by_name(report)
                self.assertEqual(by_name["bench_pixel_glyph"]["status"], "FAIL", payload)
                self.assertIn(expected, by_name["bench_pixel_glyph"]["summary"], payload)

            # Timeout -> fail-closed AND kills orphan grandchildren in the process group (POSIX).
            grandchild_pid_file = Path(tmp) / "grandchild.pid"
            _write_exec(
                pixel,
                f"import pathlib, subprocess, sys, time\n"
                f"gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
                f"pathlib.Path({str(grandchild_pid_file)!r}).write_text(str(gc.pid))\n"
                f"time.sleep(30)\n",
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--repo-root",
                    str(repo),
                    "--base",
                    "master",
                    "--head",
                    "feat",
                    "--run-benches",
                    "--bench-timeout",
                    "0.4",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 1)
            by_name = _checks_by_name(_strict_json_loads(proc.stdout))
            self.assertEqual(by_name["bench_pixel_glyph"]["status"], "FAIL")
            self.assertIn("timed out", by_name["bench_pixel_glyph"]["summary"])
            if os.name == "posix" and grandchild_pid_file.is_file():
                gc_pid = int(grandchild_pid_file.read_text(encoding="utf-8").strip())
                dead = False
                for _ in range(20):
                    try:
                        os.kill(gc_pid, 0)
                    except ProcessLookupError:
                        dead = True
                        break
                    time.sleep(0.05)
                self.assertTrue(dead, f"orphan grandchild PID {gc_pid} survived timeout")

    def test_benches_reject_malformed_json_nan_and_bool_as_int(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            base = _init_repo(repo)
            _commit_file(repo, "feat", base, {"crates/sex-font/src/raster.rs": "// font\n"}, "touch font")
            pixel = repo / "scripts" / "pixel_glyph_bench.py"

            bad_outputs = [
                "",
                "compiling harness...\n{\"passed\": true}",
                "plain text instead of json",
                '{"ok": true,',
                '{"metrics": {"p50_ms": NaN}}',
                '{"p50_ms": Infinity}',
                '{"metrics": {"frame_ms": true}}',
                '{"metrics": {"frame_ms": null}}',
                '{"metrics": {"html_parse_us": {"p50": null}}}',
                '{"metrics": {"html_parse_us": {"p50": "slow"}}}',
                '{"metrics": {"html_parse_us": {"extra_str": "bad"}}}',
                '{"metrics": {"frame_ms": "oops"}}',
                '{"metrics": {"frame_ms": "NaN"}}',
                '{"metrics": {"unit": "us"}}',
                '{"metrics": {"html_parse_us": {"samples": [1.0, null]}}}',
                '{"frame_ms": false}',
                '{"ok": 1}',
                '{"passed": 1}',
                '{"pass": 1}',
                '{"regression": 0}',
                '{"comparison": "bad"}',
                '{"comparison": {"passed": 1}}',
                '{"comparison": {"geomean_speedup": true}}',
                '{"comparison": {"passed": true, "rows": [{"delta_pct": null}]}}',
                '{"ok": true, "summary": 123}',
                '[1, 2, 3]',
                'true',
                'NaN',
            ]
            for raw in bad_outputs:
                _write_exec(pixel, f"print({raw!r})\n")
                report = gate.run_gates(repo, base_ref="master", head_ref="feat", run_benches=True)
                self.assertFalse(report["ok"], repr(raw))
                by_name = _checks_by_name(report)
                self.assertEqual(by_name["bench_pixel_glyph"]["status"], "FAIL", repr(raw))
                self.assertIn("malformed bench JSON", by_name["bench_pixel_glyph"]["summary"], repr(raw))

    def test_benches_rename_out_and_broken_symlinks_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            base = _init_repo(repo)
            _commit_file(
                repo,
                "master",
                base,
                {"crates/sex-image/src/old.rs": "pub fn f() -> u32 { 1 }\n"},
                "add image file",
            )
            master = _git(repo, "rev-parse", "master")
            _git(repo, "checkout", "-B", "move_out", master)
            _git(repo, "mv", "crates/sex-image/src/old.rs", "moved_out.rs")
            _git(repo, "commit", "-m", "move file out of sex-image")

            # Verify --no-renames triggers pixel_glyph on the removed old path.
            _write_exec(
                repo / "scripts" / "pixel_glyph_bench.py",
                "import json\nprint(json.dumps({'passed': True}))\n",
            )
            report = gate.run_gates(repo, base_ref="master", head_ref="move_out", run_benches=True)
            by_name = _checks_by_name(report)
            self.assertEqual(by_name["bench_pixel_glyph"]["status"], "WARN")
            self.assertIn("crates/sex-image/src/old.rs", by_name["bench_pixel_glyph"]["details"]["matched_paths"])

            # Broken bench script symlink must FAIL closed (not silently SKIP).
            _commit_file(repo, "feat_web", master, {"apps/web/app.js": "// app\n"}, "touch apps/web")
            broken_script = repo / "scripts" / "hyperion_bench.py"
            broken_script.parent.mkdir(parents=True, exist_ok=True)
            broken_script.symlink_to(repo / "scripts" / "does_not_exist.py")
            report = gate.run_gates(repo, base_ref="master", head_ref="feat_web", run_benches=True)
            self.assertFalse(report["ok"])
            by_name = _checks_by_name(report)
            self.assertEqual(by_name["bench_hyperion"]["status"], "FAIL")
            self.assertIn("broken bench script symlink", by_name["bench_hyperion"]["summary"])

            # Valid script + broken baseline symlink must also FAIL closed.
            broken_script.unlink()
            _write_exec(broken_script, "import json\nprint(json.dumps({'passed': True}))\n")
            broken_base = repo / "docs" / "perf" / "hyperion_baseline.json"
            broken_base.parent.mkdir(parents=True, exist_ok=True)
            broken_base.symlink_to(repo / "docs" / "perf" / "missing_baseline.json")
            report = gate.run_gates(repo, base_ref="master", head_ref="feat_web", run_benches=True)
            self.assertFalse(report["ok"])
            by_name = _checks_by_name(report)
            self.assertEqual(by_name["bench_hyperion"]["status"], "FAIL")
            self.assertIn("broken baseline symlink", by_name["bench_hyperion"]["summary"])

    def test_benches_cli_arg_validation_and_unrelated_history_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            _init_repo(repo)
            _git(repo, "checkout", "--orphan", "orphan")
            _git(repo, "rm", "-rf", ".")
            (repo / "crates" / "sex-web" / "src").mkdir(parents=True)
            (repo / "crates" / "sex-web" / "src" / "chrome.rs").write_text("// orphan\n", encoding="utf-8")
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "orphan commit")

            report = gate.run_gates(repo, base_ref="master", head_ref="orphan", run_benches=True)
            self.assertFalse(report["ok"])
            by_name = _checks_by_name(report)
            self.assertEqual(by_name["bench_hyperion"]["status"], "FAIL")
            self.assertIn("git diff failed", by_name["bench_hyperion"]["summary"])

            # Invalid --bench-timeout values and --bench-json-out without --run-benches.
            for bad_args in (
                ["--run-benches", "--bench-timeout", "0"],
                ["--run-benches", "--bench-timeout", "-1"],
                ["--run-benches", "--bench-timeout", "nan"],
                ["--bench-json-out", str(Path(tmp) / "b.json")],
            ):
                proc = subprocess.run(
                    [sys.executable, str(SCRIPT), "--repo-root", str(repo), "--base", "master", "--head", "master", *bad_args],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 2, bad_args)

    def test_tls_path_triggering_hit_miss_pass_fail_and_boundaries(self) -> None:
        # Prefix boundary checks across required TLS/crypto paths.
        self.assertEqual(
            gate.matches_path_patterns(
                [
                    "crates/sex-tls-helper/Cargo.toml",
                    "crates/sex-http-client/src/lib.rs",
                    "crates/sex-web/src/chrome.rs",
                ],
                gate.TLS_TRIGGER_PATHS,
            ),
            [],
        )
        hit_paths = [
            "Cargo.toml",
            "Cargo.lock",
            "crates/sex-tls/Cargo.toml",
            "crates/kaleidoscope/Cargo.toml",
            "apps/kaleidoscope/Cargo.toml",
            "crates/sexnet/Cargo.toml",
            "servers/sexnet/Cargo.toml",
            "crates/sex-http/src/lib.rs",
            "crates/sex-trust-config/Cargo.toml",
            "sexos_build_spec.toml",
            "x86_64-sex.json",
        ]
        self.assertEqual(
            gate.matches_path_patterns(hit_paths, gate.TLS_TRIGGER_PATHS),
            sorted(hit_paths),
        )

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            base = _init_repo(repo)
            marker = Path(tmp) / "tls_ran.marker"

            # Create all feature branches BEFORE writing mock scripts (since _commit_file runs `git add .`).
            _commit_file(repo, "non_tls", base, {"crates/sex-web/src/chrome.rs": "// web\n"}, "non tls")
            hit_rels = [
                "crates/sex-tls/src/lib.rs",
                "crates/kaleidoscope/Cargo.toml",
                "crates/sexnet/Cargo.toml",
                "crates/sex-http/Cargo.toml",
                "Cargo.toml",
                "Cargo.lock",
            ]
            for idx, rel in enumerate(hit_rels):
                _commit_file(repo, f"tls_hit_{idx}", base, {rel: "# touched\n"}, f"touch {rel}")

            # Untouched TLS paths -> SKIPPED and script is never invoked.
            _write_exec(
                repo / "scripts" / "check_tls_platform.py",
                f"import json, pathlib, sys\n"
                f"pathlib.Path({str(marker)!r}).write_text('ran')\n"
                f"print(json.dumps({{'ok': True, 'errors': []}}))\n",
            )
            miss_report = gate.run_gates(repo, base_ref="master", head_ref="non_tls")
            self.assertTrue(miss_report["ok"])
            self.assertFalse(marker.exists(), "TLS checker must skip when no TLS paths touched")
            self.assertEqual(_checks_by_name(miss_report)["tls_platform"]["status"], "SKIPPED")

            # Hit on each trigger path category -> runs check_tls_platform.py with --root and PASSes.
            for idx, rel in enumerate(hit_rels):
                branch = f"tls_hit_{idx}"
                args_file = Path(tmp) / f"tls_args_{idx}.json"
                _write_exec(
                    repo / "scripts" / "check_tls_platform.py",
                    f"import json, pathlib, sys\n"
                    f"pathlib.Path({str(args_file)!r}).write_text(json.dumps(sys.argv[1:]))\n"
                    f"print(json.dumps({{'ok': True, 'errors': [], 'packages': {{'sex-tls': {{}}}}, 'graph_sha256': 'a' * 64}}))\n",
                )
                hit_report = gate.run_gates(repo, base_ref="master", head_ref=branch)
                self.assertTrue(hit_report["ok"], (rel, hit_report))
                tls_res = _checks_by_name(hit_report)["tls_platform"]
                self.assertEqual(tls_res["status"], "PASS", rel)
                self.assertIn(rel, tls_res["details"]["matched_paths"])
                self.assertIn("1 graph pkg(s)", tls_res["summary"])
                self.assertEqual(
                    _strict_json_loads(args_file.read_text(encoding="utf-8")),
                    ["--root", str(repo.resolve())],
                )

            # Policy violation (exit 1 + errors) -> FAIL closed.
            _write_exec(
                repo / "scripts" / "check_tls_platform.py",
                "import json, sys\n"
                "print(json.dumps({'ok': False, 'errors': ['OS provider in graph: libc']}))\n"
                "sys.exit(1)\n",
            )
            fail_report = gate.run_gates(repo, base_ref="master", head_ref="tls_hit_0")
            self.assertFalse(fail_report["ok"])
            tls_fail = _checks_by_name(fail_report)["tls_platform"]
            self.assertEqual(tls_fail["status"], "FAIL")
            self.assertIn("libc", tls_fail["summary"])

            # Contradictory exit 0 with ok=False or malformed/NaN/duplicate-key JSON -> FAIL closed.
            for body in (
                "import json\nprint(json.dumps({'ok': False, 'errors': ['bad dep']}))\n",
                "print('not json')\n",
                "print('{\"ok\": true, \"score\": NaN}')\n",
                "print('{\"ok\": true, \"ok\": false}')\n",
            ):
                _write_exec(repo / "scripts" / "check_tls_platform.py", body)
                bad = gate.run_gates(repo, base_ref="master", head_ref="tls_hit_0")
                self.assertFalse(bad["ok"], body)
                self.assertEqual(_checks_by_name(bad)["tls_platform"]["status"], "FAIL", body)

            # Broken symlink -> FAIL closed.
            tls_script = repo / "scripts" / "check_tls_platform.py"
            tls_script.unlink()
            tls_script.symlink_to(repo / "scripts" / "missing_tls.py")
            broken = gate.run_gates(repo, base_ref="master", head_ref="tls_hit_0")
            self.assertFalse(broken["ok"])
            self.assertEqual(_checks_by_name(broken)["tls_platform"]["status"], "FAIL")

            # Missing script when TLS manifest path (crates/sex-tls/Cargo.toml) is touched -> FAIL closed!
            tls_script.unlink()
            _commit_file(repo, "tls_manifest_hit", base, {"crates/sex-tls/Cargo.toml": "[package]\n"}, "touch tls manifest")
            missing_tls = gate.run_gates(repo, base_ref="master", head_ref="tls_manifest_hit")
            self.assertFalse(missing_tls["ok"])
            missing_res = _checks_by_name(missing_tls)["tls_platform"]
            self.assertEqual(missing_res["status"], "FAIL")
            self.assertIn("missing tls_platform script", missing_res["summary"])
            self.assertIn("crates/sex-tls/Cargo.toml", missing_res["details"]["matched_paths"])

    def test_overlap_pass_conflict_missing_base_and_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            base = _init_repo(repo)
            _commit_file(
                repo,
                "feat",
                base,
                {"crates/sex-web/src/chrome.rs": "// web\n", "other.rs": "changed\n"},
                "feat change",
            )
            alt_base = _commit_file(
                repo,
                "alt_base",
                base,
                {"crates/sex-web/src/chrome.rs": "// web\n"},
                "alt base already has chrome",
            )
            _commit_file(
                repo,
                "feat_stacked",
                alt_base,
                {"other.rs": "changed\n"},
                "stacked commit on alt_base",
            )

            # Missing script when --overlap is requested -> FAIL closed (even with empty diff).
            miss_report = gate.run_gates(repo, base_ref="master", head_ref="master", overlap=True)
            self.assertFalse(miss_report["ok"])
            self.assertEqual(_checks_by_name(miss_report)["pr_overlap"]["status"], "FAIL")
            self.assertIn("missing overlap script", _checks_by_name(miss_report)["pr_overlap"]["summary"])

            # Pass (DISJOINT): verify CLI args, --exclude-pr, stdin paths, and clear summary.
            radar = repo / "scripts" / "ci" / "pr_overlap_radar.py"
            capture_path = Path(tmp) / "overlap_call.json"
            disjoint_payload = {
                "schema_version": 1,
                "command": "check-paths",
                "ok": True,
                "status": "DISJOINT",
                "exit_code": 0,
                "summary": {"open_prs_scanned": 14, "overlaps_blocking": 0},
                "warnings": [],
                "overlaps": [],
            }
            _write_exec(
                radar,
                f"import json, pathlib, sys\n"
                f"stdin_data = sys.stdin.read()\n"
                f"pathlib.Path({str(capture_path)!r}).write_text(json.dumps({{'argv': sys.argv[1:], 'stdin': stdin_data}}))\n"
                f"print(json.dumps({disjoint_payload!r}))\n",
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--repo-root",
                    str(repo),
                    "--base",
                    "master",
                    "--head",
                    "feat",
                    "--pr",
                    "77",
                    "--overlap",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            # Create dummy pr-77.toml is omitted above, so x17_pr_check FAILS while pr_overlap PASSES.
            self.assertEqual(proc.returncode, 1)
            ov_check = _checks_by_name(_strict_json_loads(proc.stdout))["pr_overlap"]
            self.assertEqual(ov_check["status"], "PASS")
            self.assertIn("disjoint across 14 open PR(s) (2 path(s) checked)", ov_check["summary"])
            captured = _strict_json_loads(capture_path.read_text(encoding="utf-8"))
            self.assertEqual(captured["stdin"], "crates/sex-web/src/chrome.rs\nother.rs\n")
            self.assertIn("--exclude-pr", captured["argv"])
            self.assertIn("77", captured["argv"])
            self.assertIn("--paths-file", captured["argv"])
            self.assertIn("-", captured["argv"])

            # Without --pr, exit 0 on PASS.
            pass_report = gate.run_gates(repo, base_ref="master", head_ref="feat", overlap=True)
            self.assertTrue(pass_report["ok"])
            self.assertEqual(_checks_by_name(pass_report)["pr_overlap"]["status"], "PASS")

            # WARN_STALE_ONLY with ok=True -> WARN (and ok=True).
            warn_stale_payload = {
                "schema_version": 1,
                "command": "check-paths",
                "ok": True,
                "status": "WARN_STALE_ONLY",
                "exit_code": 0,
                "summary": {"open_prs_scanned": 3, "warning_prs": [901]},
                "warnings": ["PR #901 [stale, 96.0h]: Old PR"],
                "overlaps": [],
            }
            _write_exec(radar, f"import json\nprint(json.dumps({warn_stale_payload!r}))\n")
            warn_report = gate.run_gates(repo, base_ref="master", head_ref="feat", overlap=True)
            self.assertTrue(warn_report["ok"])
            self.assertEqual(warn_report["status"], "WARN")
            self.assertEqual(_checks_by_name(warn_report)["pr_overlap"]["status"], "WARN")
            self.assertIn("#901", _checks_by_name(warn_report)["pr_overlap"]["summary"])

            # Unexpected status (BOGUS) even with ok=True (or missing ok) -> FAIL closed!
            for bogus_payload in (
                {"ok": True, "status": "BOGUS", "overlaps": []},
                {"status": "DISJOINT", "overlaps": []},
            ):
                _write_exec(radar, f"import json\nprint(json.dumps({bogus_payload!r}))\n")
                bogus_report = gate.run_gates(repo, base_ref="master", head_ref="feat", overlap=True)
                self.assertFalse(bogus_report["ok"], bogus_payload)
                self.assertEqual(_checks_by_name(bogus_report)["pr_overlap"]["status"], "FAIL", bogus_payload)

            # Conflict (exit 1 + CONFLICT) -> CONFLICT status and clear human + JSON summary.
            conflict_payload = {
                "schema_version": 1,
                "command": "check-paths",
                "ok": False,
                "status": "CONFLICT",
                "exit_code": 1,
                "summary": {"open_prs_scanned": 5, "overlaps_blocking": 1, "blocking_prs": [1821]},
                "warnings": [],
                "overlaps": [
                    {
                        "pr": 1821,
                        "title": "Overlap PR",
                        "classification": "active",
                        "blocking": True,
                        "overlapping_paths": [{"pr_path": "crates/sex-web/src/chrome.rs", "match_type": "exact"}],
                    }
                ],
            }
            _write_exec(
                radar,
                f"import json, sys\nprint(json.dumps({conflict_payload!r}))\nsys.exit(1)\n",
            )
            proc_conflict = subprocess.run(
                [sys.executable, str(SCRIPT), "--repo-root", str(repo), "--base", "master", "--head", "feat", "--overlap"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_conflict.returncode, 1)
            self.assertIn("CONFLICT", proc_conflict.stdout)
            self.assertIn("PR #1821", proc_conflict.stdout)
            self.assertIn("crates/sex-web/src/chrome.rs", proc_conflict.stdout)

            # Radar exit 2 (gh offline/error) -> FAIL closed.
            _write_exec(
                radar,
                "import json, sys\nprint(json.dumps({'ok': False, 'status': 'ERROR', 'error': 'gh offline'}))\nsys.exit(2)\n",
            )
            err_report = gate.run_gates(repo, base_ref="master", head_ref="feat", overlap=True)
            self.assertFalse(err_report["ok"])
            self.assertEqual(_checks_by_name(err_report)["pr_overlap"]["status"], "FAIL")
            self.assertIn("gh offline", _checks_by_name(err_report)["pr_overlap"]["summary"])

            # --overlap-base overrides base ref cleanly (stacked PR only diffs other.rs).
            _write_exec(
                radar,
                f"import json, pathlib, sys\n"
                f"pathlib.Path({str(capture_path)!r}).write_text(sys.stdin.read())\n"
                f"print(json.dumps({disjoint_payload!r}))\n",
            )
            alt_report = gate.run_gates(
                repo, base_ref="master", head_ref="feat_stacked", overlap=True, overlap_base="alt_base"
            )
            self.assertTrue(alt_report["ok"])
            self.assertEqual(capture_path.read_text(encoding="utf-8"), "other.rs\n")

            # Unresolvable --overlap-base -> FAIL closed.
            bad_base = gate.run_gates(repo, base_ref="master", head_ref="feat", overlap=True, overlap_base="no-such-ref")
            self.assertFalse(bad_base["ok"])
            self.assertEqual(_checks_by_name(bad_base)["pr_overlap"]["status"], "FAIL")

            # --overlap-timeout kills hung process group cleanly -> FAIL closed.
            gc_pid_file = Path(tmp) / "overlap_gc.pid"
            _write_exec(
                radar,
                f"import pathlib, subprocess, sys, time\n"
                f"gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
                f"pathlib.Path({str(gc_pid_file)!r}).write_text(str(gc.pid))\n"
                f"time.sleep(30)\n",
            )
            proc_to = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--repo-root",
                    str(repo),
                    "--base",
                    "master",
                    "--head",
                    "feat",
                    "--overlap",
                    "--overlap-timeout",
                    "0.4",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_to.returncode, 1)
            self.assertIn("timed out", _checks_by_name(_strict_json_loads(proc_to.stdout))["pr_overlap"]["summary"])
            if os.name == "posix" and gc_pid_file.is_file():
                gc_pid = int(gc_pid_file.read_text(encoding="utf-8").strip())
                dead = False
                for _ in range(20):
                    try:
                        os.kill(gc_pid, 0)
                    except ProcessLookupError:
                        dead = True
                        break
                    time.sleep(0.05)
                self.assertTrue(dead, f"overlap grandchild PID {gc_pid} survived timeout")

            # Invalid CLI combos for --overlap-base / --overlap-timeout -> exit 2.
            for bad_args in (
                ["--overlap-base", "master"],
                ["--overlap", "--overlap-base", "-badref"],
                ["--overlap", "--overlap-timeout", "0"],
                ["--overlap", "--overlap-timeout", "nan"],
            ):
                p_bad = subprocess.run(
                    [sys.executable, str(SCRIPT), "--repo-root", str(repo), "--base", "master", "--head", "master", *bad_args],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(p_bad.returncode, 2, bad_args)

    def test_benches_allowlist_unknown_and_core_perf_optional(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            base = _init_repo(repo)
            _commit_file(
                repo,
                "feat",
                base,
                {
                    "crates/sex-web/src/chrome.rs": "// web\n",
                    "crates/sex-image/src/lib.rs": "// img\n",
                    "crates/moan-core/src/lib.rs": "// core perf\n",
                },
                "touch all bench domains",
            )

            # Create non-core_perf branch upfront so _commit_file doesn't touch scripts/.
            _commit_file(repo, "web_only", base, {"crates/sex-web/src/chrome.rs": "// web only\n"}, "web only")

            hyp_marker = Path(tmp) / "hyp.marker"
            pix_marker = Path(tmp) / "pix.marker"
            _write_exec(
                repo / "scripts" / "hyperion_bench.py",
                f"import json, pathlib\n"
                f"pathlib.Path({str(hyp_marker)!r}).write_text('ran')\n"
                f"print(json.dumps({{'ok': True, 'summary': 'hyperion ok'}}))\n",
            )
            _write_exec(
                repo / "scripts" / "pixel_glyph_bench.py",
                f"import json, pathlib\n"
                f"pathlib.Path({str(pix_marker)!r}).write_text('ran')\n"
                f"print(json.dumps({{'ok': True, 'summary': 'pixel ok'}}))\n",
            )

            # 1) --run-benches when core_perf_bench.py is ABSENT: hyperion+pixel run, core_perf SKIPS (never fails!).
            bench_out = Path(tmp) / "benches_all.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--repo-root",
                    str(repo),
                    "--base",
                    "master",
                    "--head",
                    "feat",
                    "--run-benches",
                    "--bench-json-out",
                    str(bench_out),
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            by_name = _checks_by_name(_strict_json_loads(proc.stdout))
            self.assertEqual(by_name["bench_hyperion"]["status"], "WARN")
            self.assertEqual(by_name["bench_pixel_glyph"]["status"], "WARN")
            self.assertEqual(by_name["bench_core_perf"]["status"], "SKIPPED")
            self.assertEqual(by_name["bench_core_perf"]["details"]["reason"], "bench script not present")
            self.assertTrue(hyp_marker.exists() and pix_marker.exists())
            hyp_marker.unlink()
            pix_marker.unlink()

            # 2) --benches hyperion: ONLY hyperion runs (pixel_glyph marker stays absent!).
            sel_out = Path(tmp) / "benches_hyp.json"
            proc_sel = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--repo-root",
                    str(repo),
                    "--base",
                    "master",
                    "--head",
                    "feat",
                    "--benches",
                    "hyperion",
                    "--bench-json-out",
                    str(sel_out),
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_sel.returncode, 0, proc_sel.stderr + proc_sel.stdout)
            self.assertTrue(hyp_marker.exists())
            self.assertFalse(pix_marker.exists(), "--benches hyperion must not run pixel_glyph")
            sel_data = _strict_json_loads(sel_out.read_text(encoding="utf-8"))
            self.assertEqual([b["name"] for b in sel_data["benches"]], ["bench_hyperion"])
            self.assertEqual(sel_data["selected_benches"], ["hyperion"])

            # 3) Explicit --benches core_perf when core_perf_bench.py is ABSENT -> FAIL closed!
            proc_req_missing = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--repo-root",
                    str(repo),
                    "--base",
                    "master",
                    "--head",
                    "feat",
                    "--benches",
                    "core_perf",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_req_missing.returncode, 1)
            cp_missing = _checks_by_name(_strict_json_loads(proc_req_missing.stdout))["bench_core_perf"]
            self.assertEqual(cp_missing["status"], "FAIL")
            self.assertEqual(cp_missing["details"]["reason"], "requested bench script not present")

            # 4) Unknown or empty --benches -> FAIL closed (exit 2 on CLI, ok=False in Python API).
            for bad_benches in ("unknown", "hyperion,bogus", "", "hyperion,", ",pixel_glyph"):
                proc_bad = subprocess.run(
                    [
                        sys.executable,
                        str(SCRIPT),
                        "--repo-root",
                        str(repo),
                        "--base",
                        "master",
                        "--head",
                        "feat",
                        "--benches",
                        bad_benches,
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc_bad.returncode, 2, repr(bad_benches))
            api_bad = gate.run_gates(repo, base_ref="master", head_ref="feat", benches=["bogus"], bench_json_out=sel_out)
            self.assertFalse(api_bad["ok"])
            self.assertEqual(_checks_by_name(api_bad)["benches"]["status"], "FAIL")

            # 5) Present scripts/core_perf_bench.py -> runs cleanly (--json without baseline -> PASS, with baseline -> --compare).
            cp_args = Path(tmp) / "cp_args.json"
            _write_exec(
                repo / "scripts" / "core_perf_bench.py",
                f"import json, pathlib, sys\n"
                f"pathlib.Path({str(cp_args)!r}).write_text(json.dumps(sys.argv[1:]))\n"
                f"print(json.dumps({{'ok': True, 'summary': 'core_perf geomean 1.4x', 'metrics': {{'ns': 42.0}}}}))\n",
            )
            proc_cp = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--repo-root",
                    str(repo),
                    "--base",
                    "master",
                    "--head",
                    "feat",
                    "--benches",
                    "hyperion,core_perf",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_cp.returncode, 0, proc_cp.stderr + proc_cp.stdout)
            by_cp = _checks_by_name(_strict_json_loads(proc_cp.stdout))
            self.assertEqual(by_cp["bench_core_perf"]["status"], "PASS")
            self.assertEqual(by_cp["bench_core_perf"]["summary"], "core_perf geomean 1.4x")
            self.assertEqual(_strict_json_loads(cp_args.read_text(encoding="utf-8")), ["--json"])

            # Repeated --benches flags and non-matching path with present core_perf_bench.py -> SKIPPED.
            proc_cp_rep = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--repo-root",
                    str(repo),
                    "--base",
                    "master",
                    "--head",
                    "web_only",
                    "--benches",
                    "hyperion",
                    "--benches",
                    "core_perf",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_cp_rep.returncode, 0, proc_cp_rep.stderr + proc_cp_rep.stdout)
            by_rep = _checks_by_name(_strict_json_loads(proc_cp_rep.stdout))
            self.assertEqual(by_rep["bench_hyperion"]["status"], "WARN")
            self.assertEqual(by_rep["bench_core_perf"]["status"], "SKIPPED")
            self.assertEqual(by_rep["bench_core_perf"]["details"]["reason"], "no matching changed paths")

            # With baseline present -> --compare is passed automatically.
            cp_base = repo / "docs" / "perf" / "core_perf_baseline.json"
            cp_base.parent.mkdir(parents=True, exist_ok=True)
            cp_base.write_text('{"schema_version": 1, "metrics": {}}\n', encoding="utf-8")
            cp_report = gate.run_gates(repo, base_ref="master", head_ref="feat", benches=["core_perf"])
            self.assertTrue(cp_report["ok"])
            self.assertEqual(_checks_by_name(cp_report)["bench_core_perf"]["status"], "PASS")
            self.assertEqual(
                _strict_json_loads(cp_args.read_text(encoding="utf-8")),
                ["--json", "--compare", str(cp_base.resolve())],
            )

    def test_strict_json_hygiene_and_no_shell_true(self) -> None:
        src = SCRIPT.read_text(encoding="utf-8")
        self.assertNotIn("shell=True", src)
        # Zero bare json.loads calls anywhere in pre_mq_gate.py (single strict helper only).
        self.assertEqual(src.count("json.loads("), 1)
        self.assertIn("object_pairs_hook=_no_duplicate_json_keys", src)
        self.assertIn("parse_constant=_reject_json_constant", src)

        parsed, err, _ = gate.validate_bench_json('{"ok": true, "ok": false}', require_json=True)
        self.assertIsNone(parsed)
        self.assertIsNotNone(err)
        self.assertIn("duplicate JSON key", err)


if __name__ == "__main__":
    unittest.main()
