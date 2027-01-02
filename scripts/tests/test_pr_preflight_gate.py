# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for scripts/pr_preflight_gate.py using temporary git repositories."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GATE = ROOT / "scripts" / "pr_preflight_gate.py"

EXPECTED_NAME = "xirtus"
EXPECTED_EMAIL = "8495145+xirtus@users.noreply.github.com"


def _join(*parts: str) -> str:
    return "".join(parts)


def _git(repo: Path, *args: str, env_extra: dict[str, str] | None = None) -> str:
    env = os.environ.copy()
    env.update(
        {
            "GIT_AUTHOR_NAME": EXPECTED_NAME,
            "GIT_AUTHOR_EMAIL": EXPECTED_EMAIL,
            "GIT_COMMITTER_NAME": EXPECTED_NAME,
            "GIT_COMMITTER_EMAIL": EXPECTED_EMAIL,
        }
    )
    if env_extra:
        env.update(env_extra)
    res = subprocess.run(
        ["git", "-C", str(repo), *args],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout


def _commit_file(
    repo: Path,
    rel: str,
    content: str,
    message: str,
    env_extra: dict[str, str] | None = None,
) -> str:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    _git(repo, "add", "--", rel)
    _git(repo, "commit", "-q", "-m", message, env_extra=env_extra)
    return _git(repo, "rev-parse", "HEAD").strip()


def _init_repo(tmp: str) -> Path:
    repo = Path(tmp)
    _git(repo, "init", "-q", "-b", "master")
    _commit_file(repo, "README.md", "seed\n", "init")
    _git(repo, "checkout", "-q", "-b", "feat/test")
    return repo


def _run_gate(repo: Path, *extra: str, base: str = "master") -> tuple[int, dict]:
    res = subprocess.run(
        [sys.executable, str(GATE), "--repo", str(repo), "--base", base, "--json", *extra],
        capture_output=True,
        text=True,
        check=False,
    )
    data = json.loads(res.stdout)
    return res.returncode, data


def _checks_by_name(data: dict) -> dict[str, dict]:
    return {c["name"]: c for c in data["checks"]}


class PrPreflightGateTest(unittest.TestCase):
    def test_clean_pass_json_schema_and_speed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = _init_repo(tmp)
            _commit_file(
                repo,
                "src/lib.rs",
                "// SPDX-License-Identifier: GPL-3.0-only\npub fn ok() -> u32 { 1 }\n",
                "feat: add lib",
            )
            t0 = time.monotonic()
            rc, data = _run_gate(repo)
            elapsed = time.monotonic() - t0

            self.assertEqual(rc, 0, data)
            self.assertTrue(data["ok"])
            self.assertEqual(data["schema_version"], 1)
            self.assertEqual(data["base"], "master")
            self.assertIn("merge_base", data)
            self.assertIn("head", data)
            self.assertIn("elapsed_ms", data)
            self.assertEqual(data["summary"]["failed"], 0)
            self.assertEqual(data["summary"]["total"], 7)
            checks = _checks_by_name(data)
            self.assertEqual(checks["clean_worktree"]["status"], "pass")
            self.assertEqual(checks["commit_identity"]["status"], "pass")
            self.assertEqual(checks["ai_attribution"]["status"], "pass")
            self.assertEqual(checks["spdx_headers"]["status"], "pass")
            self.assertEqual(checks["self_wait_pins"]["status"], "skipped")
            self.assertEqual(checks["abi_inputs"]["status"], "skipped")
            self.assertEqual(checks["forbidden_paths"]["status"], "pass")
            self.assertLess(data["elapsed_ms"], 250.0, f"internal elapsed {data['elapsed_ms']}ms")
            self.assertLess(elapsed, 0.75, f"subprocess wall took {elapsed:.3f}s on small repo")

    def test_human_output_pass_and_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = _init_repo(tmp)
            ok_res = subprocess.run(
                [sys.executable, str(GATE), "--repo", str(repo), "--base", "master"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ok_res.returncode, 0)
            self.assertIn("pr-preflight: PASS", ok_res.stdout)
            self.assertIn("[SKIP] self_wait_pins:", ok_res.stdout)

            (repo / "dirty.txt").write_text("x\n", encoding="utf-8")
            fail_res = subprocess.run(
                [sys.executable, str(GATE), "--repo", str(repo), "--base", "master"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(fail_res.returncode, 1)
            self.assertIn("pr-preflight: FAIL", fail_res.stdout)
            self.assertIn("[FAIL] clean_worktree:", fail_res.stdout)

    def test_dirty_tree_and_allow_dirty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = _init_repo(tmp)
            (repo / "untracked.txt").write_text("hi\n", encoding="utf-8")
            rc, data = _run_gate(repo)
            self.assertEqual(rc, 1)
            self.assertEqual(_checks_by_name(data)["clean_worktree"]["status"], "fail")

            rc2, data2 = _run_gate(repo, "--allow-dirty")
            self.assertEqual(rc2, 0, data2)
            self.assertEqual(_checks_by_name(data2)["clean_worktree"]["status"], "skipped")

    def test_wrong_author_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = _init_repo(tmp)
            _commit_file(
                repo,
                "notes.txt",
                "ok\n",
                "docs: add notes",
                env_extra={
                    "GIT_AUTHOR_NAME": "Someone Else",
                    "GIT_AUTHOR_EMAIL": "other@example.com",
                },
            )
            rc, data = _run_gate(repo)
            self.assertEqual(rc, 1)
            chk = _checks_by_name(data)["commit_identity"]
            self.assertEqual(chk["status"], "fail")
            self.assertTrue(any("author is" in d for d in chk["details"]), chk["details"])

    def test_wrong_committer_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = _init_repo(tmp)
            _commit_file(
                repo,
                "notes.txt",
                "ok\n",
                "docs: add notes",
                env_extra={
                    "GIT_COMMITTER_NAME": "Merge Bot",
                    "GIT_COMMITTER_EMAIL": "noreply@example.com",
                },
            )
            rc, data = _run_gate(repo)
            self.assertEqual(rc, 1)
            chk = _checks_by_name(data)["commit_identity"]
            self.assertEqual(chk["status"], "fail")
            self.assertTrue(any("committer is" in d for d in chk["details"]), chk["details"])

    def test_attribution_in_commit_message_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = _init_repo(tmp)
            trailer = _join("Co", "-", "Auth", "ored", "-", "By", ": Helper <h@example.com>")
            _commit_file(repo, "notes.txt", "clean\n", f"docs: update\n\n{trailer}")
            rc, data = _run_gate(repo)
            self.assertEqual(rc, 1)
            chk = _checks_by_name(data)["ai_attribution"]
            self.assertEqual(chk["status"], "fail")
            self.assertTrue(any("trailer" in d for d in chk["details"]), chk["details"])

    def test_attribution_in_diff_line_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = _init_repo(tmp)
            vendor = _join("cl", "au", "de")
            _commit_file(
                repo,
                "src/a.rs",
                f"// SPDX-License-Identifier: GPL-3.0-only\n// written with {vendor}\npub fn f() {{}}\n",
                "feat: add a",
            )
            rc, data = _run_gate(repo)
            self.assertEqual(rc, 1)
            chk = _checks_by_name(data)["ai_attribution"]
            self.assertEqual(chk["status"], "fail")
            self.assertTrue(any("agent_token" in d for d in chk["details"]), chk["details"])

    def test_generated_phrase_in_diff_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = _init_repo(tmp)
            phrase = _join("Gen", "erated", " ", "by", " ", "A", "I")
            _commit_file(
                repo,
                "notes.md",
                f"{phrase}\n",
                "docs: add note",
            )
            rc, data = _run_gate(repo)
            self.assertEqual(rc, 1)
            chk = _checks_by_name(data)["ai_attribution"]
            self.assertEqual(chk["status"], "fail")
            self.assertTrue(any("generated_phrase" in d for d in chk["details"]), chk["details"])

    def test_spdx_missing_invalid_and_late_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = _init_repo(tmp)
            _commit_file(repo, "a.rs", "pub fn missing() {}\n", "feat: missing")
            _commit_file(
                repo,
                "b.py",
                "#!/usr/bin/env python3\n# SPDX-License-Identifier: Apache-2.0\n",
                "feat: bad spdx",
            )
            _commit_file(
                repo,
                "c.sh",
                "#!/usr/bin/env bash\nset -euo pipefail\necho hi\n# SPDX-License-Identifier: GPL-3.0-only\n",
                "feat: late spdx",
            )
            rc, data = _run_gate(repo)
            self.assertEqual(rc, 1)
            chk = _checks_by_name(data)["spdx_headers"]
            self.assertEqual(chk["status"], "fail")
            joined = "\n".join(chk["details"])
            self.assertIn("a.rs", joined)
            self.assertIn("b.py", joined)
            self.assertIn("c.sh", joined)

    def test_spdx_valid_dual_and_shebang_line2_and_c_block(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = _init_repo(tmp)
            _commit_file(
                repo,
                "crates/sex-bt/src/lib.rs",
                "// SPDX-License-Identifier: GPL-2.0-or-later OR MIT\npub fn ok() {}\n",
                "feat: dual spdx",
            )
            _commit_file(
                repo,
                "scripts/tool.py",
                "#!/usr/bin/env python3\n# SPDX-License-Identifier: GPL-3.0-only\n",
                "feat: py spdx",
            )
            _commit_file(
                repo,
                "include/hdr.h",
                "/* SPDX-License-Identifier: GPL-2.0-or-later OR MIT */\nint x;\n",
                "feat: h spdx",
            )
            rc, data = _run_gate(repo)
            self.assertEqual(rc, 0, data)
            self.assertEqual(_checks_by_name(data)["spdx_headers"]["status"], "pass")

    def test_self_wait_pin_hook_pass_and_stale(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = _init_repo(tmp)
            _commit_file(
                repo,
                "scripts/self_wait_pin.py",
                "#!/usr/bin/env python3\n"
                "# SPDX-License-Identifier: GPL-3.0-only\n"
                "import sys\n"
                "print('every self-wait pin matches the tree')\n"
                "sys.exit(0)\n",
                "feat: add passing pin hook",
            )
            rc, data = _run_gate(repo)
            self.assertEqual(rc, 0, data)
            self.assertEqual(_checks_by_name(data)["self_wait_pins"]["status"], "pass")

            _commit_file(
                repo,
                "scripts/self_wait_pin.py",
                "#!/usr/bin/env python3\n"
                "# SPDX-License-Identifier: GPL-3.0-only\n"
                "import sys\n"
                "print('stale timed pin: servers/sexnet/src/main.rs')\n"
                "sys.exit(1)\n",
                "feat: simulate stale pin",
            )
            rc2, data2 = _run_gate(repo)
            self.assertEqual(rc2, 1)
            chk = _checks_by_name(data2)["self_wait_pins"]
            self.assertEqual(chk["status"], "fail")
            self.assertTrue(any("stale timed pin" in d for d in chk["details"]), chk["details"])

    def test_abi_inputs_shards_pass_and_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = _init_repo(tmp)
            target_content = "// SPDX-License-Identifier: GPL-3.0-only\npub const ABI: u32 = 1;\n"
            digest = hashlib.sha256(target_content.encode("utf-8")).hexdigest()
            _commit_file(repo, "crates/abi/lib.rs", target_content, "feat: abi source")
            _commit_file(
                repo,
                "spec/abi_inputs.d/crates__abi__lib.rs.sha256",
                f"{digest}  crates/abi/lib.rs\n",
                "feat: abi shard",
            )
            _commit_file(
                repo,
                "scripts/entrypoint_build.sh",
                "#!/usr/bin/env bash\n"
                "# SPDX-License-Identifier: GPL-3.0-only\n"
                "ABI_INPUTS=(\n"
                "  crates/abi/lib.rs\n"
                ")\n",
                "feat: entrypoint abi list",
            )
            rc, data = _run_gate(repo)
            self.assertEqual(rc, 0, data)
            self.assertEqual(_checks_by_name(data)["abi_inputs"]["status"], "pass")

            _commit_file(
                repo,
                "crates/abi/lib.rs",
                "// SPDX-License-Identifier: GPL-3.0-only\npub const ABI: u32 = 2;\n",
                "feat: break abi shard",
            )
            rc2, data2 = _run_gate(repo)
            self.assertEqual(rc2, 1)
            chk = _checks_by_name(data2)["abi_inputs"]
            self.assertEqual(chk["status"], "fail")
            self.assertTrue(any("sha256 mismatch" in d for d in chk["details"]), chk["details"])

    def test_forbidden_tracked_target_and_legacy_abi(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = _init_repo(tmp)
            _commit_file(repo, "crates/foo/target/debug/out.bin", "junk\n", "chore: oops target")
            _commit_file(repo, "spec/abi_inputs.sha256", "deadbeef  foo\n", "chore: oops legacy")
            rc, data = _run_gate(repo)
            self.assertEqual(rc, 1)
            chk = _checks_by_name(data)["forbidden_paths"]
            self.assertEqual(chk["status"], "fail")
            joined = "\n".join(chk["details"])
            self.assertIn("target/ artifact", joined)
            self.assertIn("spec/abi_inputs.sha256", joined)

    def test_spdx_empty_file_fails_and_path_with_spaces_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = _init_repo(tmp)
            _commit_file(repo, "empty.rs", "", "feat: empty rs")
            _commit_file(
                repo,
                "dir with space/ok file.rs",
                "// SPDX-License-Identifier: GPL-3.0-only\npub fn s() {}\n",
                "feat: spaced path",
            )
            rc, data = _run_gate(repo)
            self.assertEqual(rc, 1)
            chk = _checks_by_name(data)["spdx_headers"]
            self.assertEqual(chk["status"], "fail")
            self.assertEqual(len(chk["details"]), 1, chk["details"])
            self.assertIn("empty.rs", chk["details"][0])

    def test_abi_freeze_hook_and_entrypoint_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = _init_repo(tmp)
            _commit_file(
                repo,
                "docs/abi/SYSCALL_ABI_V1_SNAPSHOT.json",
                "{}\n",
                "feat: abi snapshot",
            )
            _commit_file(
                repo,
                "scripts/check_abi_freeze.py",
                "#!/usr/bin/env python3\n"
                "# SPDX-License-Identifier: GPL-3.0-only\n"
                "import json, sys\n"
                "print(json.dumps({'ok': False, 'violations': [{'kind': 'removed', 'message': 'sys_foo'}]}))\n"
                "sys.exit(1)\n",
                "feat: failing freeze hook",
            )
            rc, data = _run_gate(repo)
            self.assertEqual(rc, 1)
            chk = _checks_by_name(data)["abi_inputs"]
            self.assertEqual(chk["status"], "fail")
            self.assertTrue(any("sys_foo" in d for d in chk["details"]), chk["details"])

            _commit_file(
                repo,
                "scripts/check_abi_freeze.py",
                "#!/usr/bin/env python3\n"
                "# SPDX-License-Identifier: GPL-3.0-only\n"
                "import json, sys\n"
                "print(json.dumps({'ok': True, 'violations': []}))\n"
                "sys.exit(0)\n",
                "feat: passing freeze hook",
            )
            rc2, data2 = _run_gate(repo)
            self.assertEqual(rc2, 0, data2)
            self.assertEqual(_checks_by_name(data2)["abi_inputs"]["status"], "pass")

    def test_abi_inputs_entrypoint_missing_shard_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = _init_repo(tmp)
            content = "// SPDX-License-Identifier: GPL-3.0-only\npub const X: u32 = 1;\n"
            digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
            _commit_file(repo, "crates/abi/a.rs", content, "feat: a")
            _commit_file(repo, "crates/abi/b.rs", content, "feat: b")
            _commit_file(
                repo,
                "spec/abi_inputs.d/crates__abi__a.rs.sha256",
                f"{digest}  crates/abi/a.rs\n",
                "feat: shard a",
            )
            _commit_file(
                repo,
                "scripts/entrypoint_build.sh",
                "#!/usr/bin/env bash\n"
                "# SPDX-License-Identifier: GPL-3.0-only\n"
                "ABI_INPUTS=(\n"
                "  crates/abi/a.rs\n"
                "  crates/abi/b.rs\n"
                ")\n",
                "feat: list both",
            )
            rc, data = _run_gate(repo)
            self.assertEqual(rc, 1)
            chk = _checks_by_name(data)["abi_inputs"]
            self.assertEqual(chk["status"], "fail")
            self.assertTrue(any("crates/abi/b.rs" in d for d in chk["details"]), chk["details"])

    def test_unresolvable_base_returns_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = _init_repo(tmp)
            rc, data = _run_gate(repo, base="does-not-exist")
            self.assertEqual(rc, 1)
            self.assertFalse(data["ok"])
            self.assertIn("error", data)


if __name__ == "__main__":
    unittest.main()
