#!/usr/bin/env python3
"""Unit tests for scripts/ci/harvest_trajectories.py."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "ci" / "harvest_trajectories.py"
SPEC = importlib.util.spec_from_file_location("harvest_trajectories", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
ht = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ht)


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        shell=False,
    )
    return proc.stdout.strip()


class TestHarvestTrajectories(unittest.TestCase):
    def test_scrub_secrets_and_pii_idempotent(self) -> None:
        raw = (
            "Path /Users/alice/Projects/Sex/src/main.rs and /home/bob/work/a.py "
            "email alice@example.com gh=ghp_1234567890abcdef1234 "
            "pat=github_pat_1234567890_abcdefghij "
            "google=AIzaSyDummyKey1234567890 "
            "openai=sk-abcdef1234567890abcdef "
            "aws=AKIAIOSFODNN7EXAMPLE "
            "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----"
        )
        cleaned, count = ht.scrub_text(raw)
        self.assertGreaterEqual(count, 8)
        for forbidden in (
            "/Users/alice/",
            "/home/bob/",
            "alice@example.com",
            "ghp_1234567890abcdef1234",
            "github_pat_1234567890_abcdefghij",
            "AIzaSyDummyKey1234567890",
            "sk-abcdef1234567890abcdef",
            "AKIAIOSFODNN7EXAMPLE",
            "BEGIN RSA PRIVATE KEY",
        ):
            self.assertNotIn(forbidden, cleaned)
        self.assertIn("/Users/<user>/", cleaned)
        self.assertIn("/home/<user>/", cleaned)
        # Scrubbing must be strictly idempotent.
        cleaned2, count2 = ht.scrub_text(cleaned)
        self.assertEqual(cleaned2, cleaned)
        self.assertEqual(count2, 0)

    def test_episode_id_hashed_after_scrubbing(self) -> None:
        ep_a, red_a = ht.normalize_and_scrub_episode(
            {
                "source": "json:test",
                "task_summary": "Fix crash in /Users/alice/repo/a.rs",
                "reasoning_summary": "Contact alice@example.com",
                "files_touched": ["b.rs", "a.rs", "a.rs"],
                "diff_stats": {"files_changed": 2, "insertions": 5, "deletions": 1},
                "verifier_passed": True,
                "repaired": True,
            }
        )
        ep_b, red_b = ht.normalize_and_scrub_episode(
            {
                "source": "json:test",
                "task_summary": "Fix crash in /Users/bob/repo/a.rs",
                "reasoning_summary": "Contact bob@company.org",
                "files_touched": ["a.rs", "b.rs"],
                "diff_stats": {"files_changed": 2, "insertions": 5, "deletions": 1},
                "verifier_passed": True,
                "repaired": True,
            }
        )
        self.assertGreater(red_a, 0)
        self.assertGreater(red_b, 0)
        self.assertEqual(ep_a["episode_id"], ep_b["episode_id"])
        self.assertEqual(ep_a["files_touched"], ["a.rs", "b.rs"])

    def test_git_range_harvest_on_temp_repo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _git(repo, "init")
            _git(repo, "config", "user.email", "dev@example.com")
            _git(repo, "config", "user.name", "Dev")

            (repo / "lib.rs").write_text("pub fn f() -> u32 { 1 }\n", encoding="utf-8")
            _git(repo, "add", "lib.rs")
            _git(repo, "commit", "-m", "chore: initial baseline")

            (repo / "lib.rs").write_text("pub fn f() -> u32 { 42 }\n", encoding="utf-8")
            _git(repo, "add", "lib.rs")
            msg_verified = (
                "fix: repair answer calculation\n\n"
                "CRACK: returned 1 instead of 42\n"
                "GOLD_SEAM: lib.rs:1 — constant fixed\n"
                "VERIFIER: `cargo test` -> BEFORE: fail | AFTER: pass | VS_FLOOR: n/a\n"
                "CLASS_PREVENTED: unit test assert_eq!(f(), 42)\n"
            )
            _git(repo, "commit", "-m", msg_verified)

            (repo / "wip.rs").write_text("// wip\n", encoding="utf-8")
            _git(repo, "add", "wip.rs")
            _git(repo, "commit", "-m", "WIP: draft experiment without tests")

            raw = ht.harvest_git_range("HEAD~2..HEAD", repo=repo, max_commits=10)
            self.assertEqual(len(raw), 2)

            out_path = repo / "out.jsonl"
            quarantine_path = repo / "quarantine.jsonl"
            emitted, stats = ht.run_harvest(
                raw,
                out_path=out_path,
                quarantine_path=quarantine_path,
                require_verified=True,
            )
            self.assertEqual(stats["emitted"], 1)
            self.assertEqual(stats["skipped_unverified"], 1)
            self.assertEqual(stats["repaired_count"], 1)
            self.assertEqual(stats["kintsugi_count"], 1)
            self.assertEqual(emitted[0]["kintsugi_fields"]["CRACK"], "returned 1 instead of 42")
            self.assertTrue(quarantine_path.is_file())

    def test_markdown_kintsugi_and_gap_ledger_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            md_dir = Path(tmp)
            (md_dir / "receipt.md").write_text(
                "# Kintsugi Seam Fix\n\n"
                "CRACK: panic on empty slice\n"
                "INVARIANT: non-empty input required\n"
                "GOLD_SEAM: parser.rs:12 — checked get()\n"
                "VERIFIER: `cargo test` -> BEFORE: panic | AFTER: 12 passed | VS_FLOOR: n/a\n",
                encoding="utf-8",
            )
            (md_dir / "GAP_LEDGER.md").write_text(
                "# Adversarial GAP_LEDGER\n"
                "- **Counts:** **P0 = 0** | **P1 = 1** | **P2 = 2**\n",
                encoding="utf-8",
            )
            (md_dir / "unverified.md").write_text(
                "# Scratch Notes\n\nJust exploring ideas, untested.\n",
                encoding="utf-8",
            )
            raw = ht.harvest_markdown_dir(md_dir)
            self.assertEqual(len(raw), 3)
            emitted, stats = ht.run_harvest(raw, require_verified=True)
            self.assertEqual(stats["emitted"], 2)
            self.assertEqual(stats["skipped_unverified"], 1)
            sources = {ep["source"] for ep in emitted}
            self.assertEqual(sources, {"markdown:GAP_LEDGER.md", "markdown:receipt.md"})

    def test_require_verified_opt_out(self) -> None:
        raw = [
            {
                "source": "json:u",
                "task_summary": "unverified item",
                "reasoning_summary": "no tests run",
                "files_touched": [],
                "diff_stats": {"files_changed": 0, "insertions": 0, "deletions": 0},
                "verifier_passed": False,
                "repaired": False,
            }
        ]
        _, strict_stats = ht.run_harvest(raw, require_verified=True)
        self.assertEqual(strict_stats["emitted"], 0)
        self.assertEqual(strict_stats["skipped_unverified"], 1)

        emitted, loose_stats = ht.run_harvest(raw, require_verified=False)
        self.assertEqual(loose_stats["emitted"], 1)
        self.assertFalse(emitted[0]["verifier_passed"])

    def test_append_deduplicates_deterministically(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "episodes.jsonl"
            ep1 = {
                "source": "json:1",
                "task_summary": "Verified fix",
                "reasoning_summary": "Checked invariant",
                "files_touched": ["a.py"],
                "diff_stats": {"files_changed": 1, "insertions": 2, "deletions": 1},
                "verifier_passed": True,
                "repaired": True,
            }
            ep2 = {
                "source": "json:2",
                "task_summary": "Second verified fix",
                "reasoning_summary": "Added regression test",
                "files_touched": ["b.py"],
                "diff_stats": {"files_changed": 1, "insertions": 3, "deletions": 0},
                "verifier_passed": True,
                "repaired": True,
            }
            _, s1 = ht.run_harvest([ep1, ep1], out_path=out_path, append=False)
            self.assertEqual(s1["emitted"], 1)
            self.assertEqual(s1["skipped_duplicates"], 1)

            _, s2 = ht.run_harvest([ep1, ep2], out_path=out_path, append=True)
            self.assertEqual(s2["emitted"], 1)
            self.assertEqual(s2["skipped_duplicates"], 1)

            lines = [json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(lines), 2)
            self.assertEqual(len({ln["episode_id"] for ln in lines}), 2)

    def test_max_commits_dos_guard(self) -> None:
        for bad in (0, -5, 501, 10_000, True):
            with self.assertRaises(ht.HarvestError):
                ht.validate_max_commits(bad)  # type: ignore[arg-type]
        self.assertEqual(ht.validate_max_commits(500), 500)

    def test_git_timeout_handling(self) -> None:
        with mock.patch.object(
            ht.subprocess,
            "run",
            side_effect=subprocess.TimeoutExpired(cmd=["git"], timeout=30),
        ):
            with self.assertRaises(ht.HarvestError) as ctx:
                ht.harvest_git_range("HEAD~1..HEAD", repo=Path("."), max_commits=5, timeout_s=30)
            self.assertIn("timed out", str(ctx.exception))

    def test_malformed_json_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "null_entry.json"
            p.write_text("[null]", encoding="utf-8")
            with self.assertRaises(ht.HarvestError):
                ht.harvest_json_file(p)

            p_bool = Path(tmp) / "bool_int.json"
            p_bool.write_text(
                json.dumps(
                    [
                        {
                            "source": "json:bad",
                            "task_summary": "bad int",
                            "reasoning_summary": "bool masquerading as int",
                            "files_touched": [],
                            "diff_stats": {"files_changed": True, "insertions": 1, "deletions": 0},
                            "verifier_passed": True,
                            "repaired": False,
                        }
                    ]
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ht.HarvestError):
                ht.run_harvest(ht.harvest_json_file(p_bool))

    def test_cli_usage_error_exits_1(self) -> None:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as ctx:
                ht.main([])
        self.assertEqual(ctx.exception.code, 1)
        self.assertIn("error:", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
