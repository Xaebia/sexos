#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Tests for scripts/ci/pr_overlap_radar.py."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import math
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).resolve().parent.parent / "ci" / "pr_overlap_radar.py"
sys.path.insert(0, str(SCRIPT.parent))
import pr_overlap_radar as radar  # noqa: E402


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


def _set_tree_mtime(path: Path, epoch: float) -> None:
    """Recursively backdate mtime of files and directories without following symlinks."""
    for root, dirs, files in os.walk(path, topdown=False, followlinks=False):
        root_p = Path(root)
        for name in files:
            p = root_p / name
            os.utime(p, (epoch, epoch), follow_symlinks=False)
        for name in dirs:
            p = root_p / name
            os.utime(p, (epoch, epoch), follow_symlinks=False)
        os.utime(root_p, (epoch, epoch), follow_symlinks=False)


def _strict_json_loads(text: str) -> dict:
    def reject(tok: str) -> None:
        raise ValueError(f"forbidden constant {tok}")

    data = json.loads(text, parse_constant=reject)
    assert isinstance(data, dict)
    return data


def _run_cli(args: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=str(cwd) if cwd else None,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


class NormalizationAndMatchingTests(unittest.TestCase):
    def test_dotfile_no_lstrip_bug_and_dir_boundaries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "crates" / "sex-image" / "src").mkdir(parents=True)
            (root / "crates" / "sex-image" / "src" / "lib.rs").write_text("// img\n", encoding="utf-8")
            (root / "crates" / "sex-image-foo" / "src").mkdir(parents=True)
            (root / "crates" / "sex-image-foo" / "src" / "lib.rs").write_text("// foo\n", encoding="utf-8")
            (root / ".github" / "workflows").mkdir(parents=True)
            (root / ".github" / "workflows" / "ci.yml").write_text("name: ci\n", encoding="utf-8")

            # Dotfile preservation (classic lstrip("./") bug would turn .github into github)
            n1 = radar.normalize_repo_path("./.github/workflows/ci.yml", repo_root=root, check_disk=True)
            n2 = radar.normalize_repo_path(".github/workflows/ci.yml", repo_root=root, check_disk=True)
            n3 = radar.normalize_repo_path("././.env", repo_root=root, check_disk=False)
            self.assertEqual(n1.posix, ".github/workflows/ci.yml")
            self.assertEqual(n2.posix, ".github/workflows/ci.yml")
            self.assertEqual(n3.posix, ".env")
            self.assertEqual(radar.paths_overlap(n1, n2), "exact")

            # Directory prefix boundary: crates/sex-image/ must NOT match crates/sex-image-foo/src/lib.rs
            q_dir = radar.normalize_repo_path("crates/sex-image/", repo_root=root, check_disk=True)
            q_dir_no_slash = radar.normalize_repo_path("crates/sex-image", repo_root=root, check_disk=True)
            p_inside = radar.normalize_repo_path("crates/sex-image/src/lib.rs", check_disk=False)
            p_sibling = radar.normalize_repo_path("crates/sex-image-foo/src/lib.rs", check_disk=False)

            self.assertTrue(q_dir.is_dir)
            self.assertTrue(q_dir_no_slash.is_dir)
            self.assertEqual(radar.paths_overlap(q_dir, p_inside), "query_dir_prefix")
            self.assertEqual(radar.paths_overlap(q_dir_no_slash, p_inside), "query_dir_prefix")
            self.assertIsNone(radar.paths_overlap(q_dir, p_sibling))
            self.assertIsNone(radar.paths_overlap(q_dir_no_slash, p_sibling))

            # Reverse prefix: PR touches directory prefix of query file
            p_dir = radar.normalize_repo_path("crates/sex-image/", check_disk=False)
            q_file = radar.normalize_repo_path("crates/sex-image/src/lib.rs", repo_root=root, check_disk=True)
            self.assertEqual(radar.paths_overlap(q_file, p_dir), "pr_dir_prefix")

    def test_traversal_and_symlink_escape_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            outside = Path(tmp) / "outside"
            root.mkdir()
            outside.mkdir()
            (outside / "secret.txt").write_text("nope", encoding="utf-8")
            (root / "escape_link").symlink_to(outside)

            for bad in ("", "   ", "../outside/secret.txt", "a/../../etc/passwd", "/etc/passwd", "a\x00b"):
                with self.assertRaises(radar.RadarError, msg=bad):
                    radar.normalize_repo_path(bad, repo_root=root, check_disk=True)

            with self.assertRaises(radar.RadarError):
                radar.normalize_repo_path("escape_link/secret.txt", repo_root=root, check_disk=True)

            # Absolute path inside repo_root resolves safely to relative posix path
            (root / "crates").mkdir()
            abs_inside = str(root / "crates" / "new_file.rs")
            norm_abs = radar.normalize_repo_path(abs_inside, repo_root=root, check_disk=True)
            self.assertEqual(norm_abs.posix, "crates/new_file.rs")


class CheckPathsTests(unittest.TestCase):
    def test_stale_draft_active_classification_and_allow_stale(self) -> None:
        now = datetime(2026, 12, 24, 22, 0, 0, tzinfo=timezone.utc)
        prs_payload = [
            {
                "number": 101,
                "title": "Active PR touching net",
                "isDraft": False,
                "updatedAt": (now - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "headRefName": "feat/active-net",
                "files": [{"path": "crates/sex-net/src/tcp.rs"}],
            },
            {
                "number": 102,
                "title": "Stale non-draft PR touching image",
                "isDraft": False,
                "updatedAt": (now - timedelta(hours=96)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "headRefName": "feat/stale-img",
                "files": [{"path": "crates/sex-image/src/png.rs"}],
            },
            {
                "number": 103,
                "title": "Stale draft PR touching archive",
                "isDraft": True,
                "updatedAt": (now - timedelta(hours=120)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "headRefName": "wip/stale-draft",
                "files": [{"path": "crates/sex-archive/src/tar.rs"}],
            },
            {
                "number": 104,
                "title": "Recent draft PR touching usb",
                "isDraft": True,
                "updatedAt": (now - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "headRefName": "wip/fresh-draft",
                "files": [{"path": "crates/sex-usb/src/xhci.rs"}],
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prs_file = root / "prs.json"
            prs_file.write_text(json.dumps(prs_payload), encoding="utf-8")

            # 1. Strictly disjoint (also ensures crates/sex-image-foo does not hit #102)
            r_disjoint = radar.run_check_paths(
                repo_root=root,
                raw_paths=["crates/sex-image-foo/src/png.rs", ".github/workflows/ci.yml"],
                prs_json=prs_file,
                now=now,
            )
            self.assertEqual(r_disjoint["exit_code"], 0)
            self.assertEqual(r_disjoint["status"], "DISJOINT")
            self.assertEqual(r_disjoint["summary"]["active_prs"], 1)
            self.assertEqual(r_disjoint["summary"]["stale_prs"], 1)
            self.assertEqual(r_disjoint["summary"]["stale_draft_prs"], 1)
            self.assertEqual(r_disjoint["summary"]["draft_prs"], 1)

            # 2. Stale draft overlap WITHOUT --allow-stale -> blocking exit 1, but classified stale_draft (never active!)
            r_stale_strict = radar.run_check_paths(
                repo_root=root,
                raw_paths=["crates/sex-archive/src/tar.rs", "crates/sex-image/src/png.rs", "crates/sex-usb/src/xhci.rs"],
                prs_json=prs_file,
                allow_stale=False,
                now=now,
            )
            self.assertEqual(r_stale_strict["exit_code"], 1)
            self.assertEqual(r_stale_strict["status"], "CONFLICT")
            by_pr = {o["pr"]: o for o in r_stale_strict["overlaps"]}
            self.assertEqual(by_pr[102]["classification"], "stale")
            self.assertFalse(by_pr[102]["is_active"])
            self.assertEqual(by_pr[103]["classification"], "stale_draft")
            self.assertFalse(by_pr[103]["is_active"])
            self.assertEqual(by_pr[104]["classification"], "draft")
            self.assertFalse(by_pr[104]["is_active"])

            # 3. Same overlaps WITH --allow-stale -> exit 0, WARN_STALE_ONLY
            r_stale_ok = radar.run_check_paths(
                repo_root=root,
                raw_paths=["crates/sex-archive/src/tar.rs", "crates/sex-image/src/png.rs", "crates/sex-usb/src/xhci.rs"],
                prs_json=prs_file,
                allow_stale=True,
                now=now,
            )
            self.assertEqual(r_stale_ok["exit_code"], 0)
            self.assertEqual(r_stale_ok["status"], "WARN_STALE_ONLY")
            self.assertEqual(len(r_stale_ok["warnings"]), 3)

            # 4. Active PR conflict STILL blocks (exit 1) even with --allow-stale
            r_active = radar.run_check_paths(
                repo_root=root,
                raw_paths=["crates/sex-net/src/tcp.rs"],
                prs_json=prs_file,
                allow_stale=True,
                now=now,
            )
            self.assertEqual(r_active["exit_code"], 1)
            self.assertEqual(r_active["status"], "CONFLICT")
            self.assertEqual(r_active["summary"]["blocking_prs"], [101])

            # 5. --exclude-pr skips excluded PR cleanly
            r_excluded = radar.run_check_paths(
                repo_root=root,
                raw_paths=["crates/sex-net/src/tcp.rs"],
                prs_json=prs_file,
                exclude_prs={101},
                now=now,
            )
            self.assertEqual(r_excluded["exit_code"], 0)

    def test_renames_paths_file_and_diff_base(self) -> None:
        now = datetime(2026, 12, 24, 22, 0, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            _git(root, "init", "-b", "master")
            _git(root, "config", "user.name", "Test")
            _git(root, "config", "user.email", "test@example.invalid")
            (root / ".github").mkdir()
            (root / ".github" / "ci.yml").write_text("v1\n", encoding="utf-8")
            (root / "old_name.rs").write_text("fn old() {}\n", encoding="utf-8")
            (root / "with space.txt").write_text("hello\n", encoding="utf-8")
            _git(root, "add", ".")
            _git(root, "commit", "-m", "base")

            _git(root, "checkout", "-b", "feat/branch")
            _git(root, "mv", "old_name.rs", "new_name.rs")
            (root / ".github" / "ci.yml").write_text("v2\n", encoding="utf-8")
            _git(root, "add", ".")
            _git(root, "commit", "-m", "rename and edit dotfile")

            # Offline PR touching the *previous* filename of a rename
            prs_file = root / "prs.json"
            prs_file.write_text(
                json.dumps(
                    [
                        {
                            "number": 200,
                            "title": "Refactor old_name",
                            "isDraft": False,
                            "updatedAt": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                            "files": [
                                {
                                    "filename": "moved_elsewhere.rs",
                                    "status": "renamed",
                                    "previous_filename": "old_name.rs",
                                }
                            ],
                        }
                    ]
                ),
                encoding="utf-8",
            )

            res = radar.run_check_paths(
                repo_root=root,
                raw_paths=[],
                diff_base="master",
                prs_json=prs_file,
                now=now,
            )
            self.assertEqual(res["exit_code"], 1)
            self.assertIn(".github/ci.yml", res["query_paths"])
            self.assertIn("old_name.rs", res["query_paths"])
            self.assertIn("new_name.rs", res["query_paths"])
            self.assertEqual(res["overlaps"][0]["overlapping_paths"][0]["match_type"], "rename_previous")

            # --paths-file with spaces and blank lines
            paths_txt = root / "paths.txt"
            paths_txt.write_text("\n./with space.txt\n\n./.github/ci.yml\n", encoding="utf-8")
            res2 = radar.run_check_paths(
                repo_root=root,
                raw_paths=[],
                paths_file=paths_txt,
                prs_json=prs_file,
                now=now,
            )
            self.assertEqual(res2["exit_code"], 0)
            self.assertEqual(res2["query_paths"], ["with space.txt", ".github/ci.yml"])

    def test_offline_100_file_warning_and_live_gh_api_pagination(self) -> None:
        now = datetime(2026, 12, 24, 22, 0, 0, tzinfo=timezone.utc)
        now_iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")
        hundred_files = [{"path": f"dir/file_{i:03d}.rs"} for i in range(100)]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            _git(root, "init", "-b", "master")
            _git(root, "remote", "add", "origin", "https://github.com/acme/sexos.git")

            # 1. Offline >=100 files warning
            prs_file = root / "prs.json"
            prs_file.write_text(
                json.dumps(
                    [
                        {
                            "number": 300,
                            "title": "Big PR",
                            "isDraft": False,
                            "updatedAt": now_iso,
                            "files": hundred_files,
                        }
                    ]
                ),
                encoding="utf-8",
            )
            off_res = radar.run_check_paths(
                repo_root=root,
                raw_paths=["unrelated/file.rs"],
                prs_json=prs_file,
                now=now,
            )
            self.assertEqual(off_res["exit_code"], 0)
            self.assertTrue(any(">=100" in w and "#300" in w for w in off_res["warnings"]))

            # 2. Live mock `gh`: `gh pr list` caps at 100 files; `gh api --paginate` returns 105 files (two concatenated arrays)
            pr_list_payload = [
                {
                    "number": 300,
                    "title": "Big Live PR",
                    "isDraft": False,
                    "updatedAt": now_iso,
                    "headRefName": "feat/big",
                    "files": hundred_files,
                }
            ]
            page1 = [{"filename": f"dir/file_{i:03d}.rs", "status": "modified"} for i in range(100)]
            page2 = [
                {"filename": f"dir/file_{i:03d}.rs", "status": "modified"} for i in range(100, 104)
            ] + [
                {
                    "filename": "crates/page2_only/src/lib.rs",
                    "status": "renamed",
                    "previous_filename": "crates/page2_old.rs",
                }
            ]
            fake_bin = Path(tmp) / "bin"
            _write_exec(
                fake_bin / "gh",
                "#!/usr/bin/env python3\n"
                "import json, sys\n"
                "args = sys.argv[1:]\n"
                "if args[:2] == ['pr', 'list']:\n"
                f"    print(json.dumps({pr_list_payload!r}))\n"
                "elif args[0] == 'api' and 'pulls/300/files' in args[1] and '--paginate' in args:\n"
                f"    print(json.dumps({page1!r}) + '\\n' + json.dumps({page2!r}))\n"
                "else:\n"
                "    sys.stderr.write('unexpected gh call: ' + repr(args))\n"
                "    sys.exit(2)\n",
            )
            env = {**os.environ, "PATH": f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}"}
            proc = _run_cli(
                ["check-paths", "--repo-root", str(root), "--json", "crates/page2_old.rs"],
                cwd=root,
                env=env,
            )
            self.assertEqual(proc.returncode, 1, proc.stderr)
            data = _strict_json_loads(proc.stdout)
            self.assertEqual(data["summary"]["paginated_prs"], [300])
            self.assertEqual(data["overlaps"][0]["file_count"], 106)
            self.assertEqual(data["overlaps"][0]["overlapping_paths"][0]["match_type"], "rename_previous")

    def test_malformed_json_and_bool_as_int_exit_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_cases = [
                '[{"number": true, "title": "bad bool", "files": ["a.rs"]}]',
                '[{"number": 0, "title": "zero pr", "files": ["a.rs"]}]',
                '[{"number": 1, "title": "bad draft", "isDraft": 1, "files": ["a.rs"]}]',
                '[{"number": 1, "title": "bad date", "updatedAt": "not-a-date", "files": ["a.rs"]}]',
                '[{"number": 1, "title": "bad files", "files": "a.rs"}]',
                '[{"number": 1, "title": "bad traversal", "files": ["../evil.rs"]}]',
                '[{"number": 1, "title": "bad pag", "files": [], "files_paginated": 1}]',
                '[{"number": 1, "title": NaN, "files": []}]',
                "{not valid json",
            ]
            for idx, body in enumerate(bad_cases):
                p = root / f"bad_{idx}.json"
                p.write_text(body, encoding="utf-8")
                proc = _run_cli(
                    ["check-paths", "--repo-root", str(root), "--prs-json", str(p), "--json", "a.rs"]
                )
                self.assertEqual(proc.returncode, 2, f"case {idx}: {proc.stdout} {proc.stderr}")
                err_obj = _strict_json_loads(proc.stdout)
                self.assertEqual(err_obj["schema_version"], 1)
                self.assertFalse(err_obj["ok"])
                self.assertEqual(err_obj["exit_code"], 2)

            # No paths and no --paths-file / --diff-base -> exit 2
            ok_json = root / "ok.json"
            ok_json.write_text("[]", encoding="utf-8")
            proc_empty = _run_cli(["check-paths", "--repo-root", str(root), "--prs-json", str(ok_json)])
            self.assertEqual(proc_empty.returncode, 2)

            # gh failure -> exit 2
            fake_bin = root / "bin"
            _write_exec(fake_bin / "gh", "#!/usr/bin/env python3\nimport sys\nsys.exit(1)\n")
            env = {**os.environ, "PATH": f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}"}
            proc_gh_fail = _run_cli(
                ["check-paths", "--repo-root", str(root), "--repo", "acme/demo", "a.rs"],
                env=env,
            )
            self.assertEqual(proc_gh_fail.returncode, 2)


class WorktreeAuditTests(unittest.TestCase):
    def test_parse_worktree_porcelain_edge_cases(self) -> None:
        sample = (
            "worktree /tmp/repo bare\n"
            "bare\n\n"
            "worktree /tmp/wt with spaces\n"
            "HEAD " + ("a" * 40) + "\n"
            "branch refs/heads/feat/spaces\n\n"
            "worktree /tmp/wt-locked\n"
            "HEAD " + ("b" * 40) + "\n"
            "detached\n"
            "locked Agent A5 active on PR #1395\n\n"
            "worktree /tmp/wt-prunable\n"
            "HEAD " + ("c" * 40) + "\n"
            "detached\n"
            "prunable gitdir file points to non-existent location\n"
        )
        recs = radar.parse_worktree_porcelain(sample)
        self.assertEqual(len(recs), 4)
        self.assertTrue(recs[0].is_main)
        self.assertTrue(recs[0].bare)
        self.assertEqual(recs[0].path, "/tmp/repo bare")

        self.assertEqual(recs[1].path, "/tmp/wt with spaces")
        self.assertEqual(recs[1].branch, "refs/heads/feat/spaces")
        self.assertFalse(recs[1].is_main)

        self.assertTrue(recs[2].detached)
        self.assertTrue(recs[2].locked)
        self.assertEqual(recs[2].lock_reason, "Agent A5 active on PR #1395")

        self.assertTrue(recs[3].prunable)
        self.assertEqual(recs[3].prunable_reason, "gitdir file points to non-existent location")

    def test_real_repo_worktrees_dry_run_and_apply_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            remote = tmp_path / "remote.git"
            main_repo = tmp_path / "main-checkout"
            wts_dir = tmp_path / "wts"
            wts_dir.mkdir()

            _git(tmp_path, "init", "--bare", str(remote))
            _git(tmp_path, "clone", str(remote), str(main_repo))
            _git(main_repo, "config", "user.name", "Test")
            _git(main_repo, "config", "user.email", "test@example.invalid")
            _git(main_repo, "checkout", "-B", "master")
            (main_repo / "README.md").write_text("root\n", encoding="utf-8")
            _git(main_repo, "add", ".")
            _git(main_repo, "commit", "-m", "initial")
            _git(main_repo, "push", "-u", "origin", "master")
            master_oid = _git(main_repo, "rev-parse", "HEAD")

            # 1. SAFE_TO_PRUNE: pushed branch, clean, spaces in path, old mtime
            wt_safe_spaces = wts_dir / "wt clean old"
            _git(main_repo, "worktree", "add", "-b", "feat/pushed", str(wt_safe_spaces), "master")
            _git(wt_safe_spaces, "config", "user.name", "Test")
            _git(wt_safe_spaces, "config", "user.email", "test@example.invalid")
            (wt_safe_spaces / "pushed.txt").write_text("ok\n", encoding="utf-8")
            _git(wt_safe_spaces, "add", ".")
            _git(wt_safe_spaces, "commit", "-m", "pushed commit")
            _git(wt_safe_spaces, "push", "-u", "origin", "feat/pushed")

            # 2. SAFE_TO_PRUNE: detached at origin/master commit, clean, old mtime
            wt_detached = wts_dir / "wt-detached-pushed"
            _git(main_repo, "worktree", "add", "--detach", str(wt_detached), master_oid)

            # 3. KEEP: dirty (untracked file), pushed, old mtime
            wt_dirty = wts_dir / "wt-dirty"
            _git(main_repo, "worktree", "add", "--detach", str(wt_dirty), master_oid)
            (wt_dirty / "dirty.txt").write_text("uncommitted\n", encoding="utf-8")

            # 4. KEEP: unpushed local commit, clean, old mtime
            wt_unpushed = wts_dir / "wt-unpushed"
            _git(main_repo, "worktree", "add", "-b", "feat/unpushed", str(wt_unpushed), "master")
            _git(wt_unpushed, "config", "user.name", "Test")
            _git(wt_unpushed, "config", "user.email", "test@example.invalid")
            (wt_unpushed / "local.txt").write_text("local only\n", encoding="utf-8")
            _git(wt_unpushed, "add", ".")
            _git(wt_unpushed, "commit", "-m", "unpushed commit")

            # 5. KEEP: locked, clean, pushed, old mtime
            wt_locked = wts_dir / "wt-locked"
            _git(main_repo, "worktree", "add", "--detach", str(wt_locked), master_oid)
            _git(main_repo, "worktree", "lock", str(wt_locked), "--reason", "agent active")

            # 6. KEEP: recently modified (< 30m), clean, pushed
            wt_recent = wts_dir / "wt-recent"
            _git(main_repo, "worktree", "add", "--detach", str(wt_recent), master_oid)

            # 7. KEEP: protected name perf-streamtube-4k60-zero-drop, clean, pushed, old
            wt_protected = wts_dir / "perf-streamtube-4k60-zero-drop"
            _git(main_repo, "worktree", "add", "--detach", str(wt_protected), master_oid)

            # 8. KEEP (metadata prunable): deleted directory on disk
            wt_prunable = wts_dir / "wt-prunable"
            _git(main_repo, "worktree", "add", "--detach", str(wt_prunable), master_oid)
            shutil.rmtree(wt_prunable)

            # Add symlink inside wt_detached pointing to wt_recent (must NOT poison mtime via symlink follow!)
            (wt_detached / "link_to_recent").symlink_to(wt_recent)
            _git(wt_detached, "add", "link_to_recent")
            _git(wt_detached, "commit", "-m", "add internal symlink")
            _git(wt_detached, "push", "origin", "HEAD:refs/heads/feat/detached-pushed")

            # Backdate old worktrees by 90 minutes; keep wt_recent at current time
            old_epoch = time.time() - (90 * 60)
            for wt in (wt_safe_spaces, wt_detached, wt_dirty, wt_unpushed, wt_locked, wt_protected):
                _set_tree_mtime(wt, old_epoch)

            # Run DRY-RUN CLI (must NOT remove anything!)
            dry_proc = _run_cli(["worktrees", "--repo-root", str(main_repo), "--json"], cwd=tmp_path)
            self.assertEqual(dry_proc.returncode, 0, dry_proc.stderr)
            dry = _strict_json_loads(dry_proc.stdout)
            self.assertEqual(dry["schema_version"], 1)
            self.assertEqual(dry["mode"], "dry-run")
            self.assertEqual(dry["summary"]["safe_to_prune"], 2)

            by_name = {Path(w["path"]).name: w for w in dry["worktrees"]}
            self.assertEqual(by_name["main-checkout"]["status"], "KEEP")
            self.assertIn("main", by_name["main-checkout"]["reason"])
            self.assertEqual(by_name["wt clean old"]["status"], "SAFE_TO_PRUNE")
            self.assertEqual(by_name["wt-detached-pushed"]["status"], "SAFE_TO_PRUNE")
            self.assertEqual(by_name["wt-dirty"]["status"], "KEEP")
            self.assertIn("dirty", by_name["wt-dirty"]["reason"])
            self.assertEqual(by_name["wt-unpushed"]["status"], "KEEP")
            self.assertIn("unpushed", by_name["wt-unpushed"]["reason"])
            self.assertEqual(by_name["wt-locked"]["status"], "KEEP")
            self.assertIn("locked", by_name["wt-locked"]["reason"])
            self.assertEqual(by_name["wt-recent"]["status"], "KEEP")
            self.assertIn("active recently", by_name["wt-recent"]["reason"])
            self.assertEqual(by_name["perf-streamtube-4k60-zero-drop"]["status"], "KEEP")
            self.assertIn("protected", by_name["perf-streamtube-4k60-zero-drop"]["reason"])
            self.assertEqual(by_name["wt-prunable"]["status"], "KEEP")
            self.assertIn("prunable", by_name["wt-prunable"]["reason"])

            self.assertTrue(wt_safe_spaces.exists())
            self.assertTrue(wt_detached.exists())

            # Run --apply (must delete ONLY wt_safe_spaces & wt_detached, plus prune wt-prunable metadata)
            apply_proc = _run_cli(
                ["worktrees", "--repo-root", str(main_repo), "--apply", "--json"],
                cwd=tmp_path,
            )
            self.assertEqual(apply_proc.returncode, 0, apply_proc.stderr)
            applied = _strict_json_loads(apply_proc.stdout)
            self.assertEqual(applied["mode"], "apply")
            self.assertEqual(applied["summary"]["removed"], 2)
            self.assertEqual(applied["summary"]["removal_failures"], 0)
            self.assertTrue(applied["summary"]["pruned_metadata"])

            self.assertFalse(wt_safe_spaces.exists())
            self.assertFalse(wt_detached.exists())
            for kept in (main_repo, wt_dirty, wt_unpushed, wt_locked, wt_recent, wt_protected):
                self.assertTrue(kept.exists(), f"{kept} must remain intact")

            # Verify prunable metadata was cleaned up by `git worktree prune`
            post_list = _git(main_repo, "worktree", "list", "--porcelain")
            self.assertNotIn("wt-prunable", post_list)
            self.assertNotIn("wt clean old", post_list)


class CliHelpAndHygieneTests(unittest.TestCase):
    def test_help_and_no_hardcoded_home_paths(self) -> None:
        forbidden = ("/" + "Users/", "/" + "home/")
        for path in (SCRIPT, Path(__file__).resolve()):
            src = path.read_text(encoding="utf-8")
            for prefix in forbidden:
                self.assertNotIn(prefix, src)

        for cmd in (["--help"], ["check-paths", "--help"], ["worktrees", "--help"]):
            proc = _run_cli(cmd)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("usage:", proc.stdout.lower())

    def test_human_output_stdin_paths_and_apply_never_uses_force(self) -> None:
        now = datetime(2026, 12, 24, 22, 0, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            prs_file = root / "prs.json"
            prs_file.write_text(
                json.dumps(
                    [
                        {
                            "number": 901,
                            "title": "Exact PR title here",
                            "isDraft": False,
                            "updatedAt": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                            "files": [{"path": "crates/sex-net/src/lib.rs"}],
                        }
                    ]
                ),
                encoding="utf-8",
            )
            # Human output prints PR#, title, and overlapping paths on exit 1
            proc = _run_cli(
                ["check-paths", "--repo-root", str(root), "--prs-json", str(prs_file), "crates/sex-net/"]
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("#901", proc.stdout)
            self.assertIn("Exact PR title here", proc.stdout)
            self.assertIn("crates/sex-net/src/lib.rs", proc.stdout)

            # `--paths-file -` reads stdin cleanly
            proc_stdin = subprocess.run(
                [sys.executable, str(SCRIPT), "check-paths", "--repo-root", str(root), "--prs-json", str(prs_file), "--paths-file", "-"],
                input="scripts/ci/pr_overlap_radar.py\n",
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_stdin.returncode, 0, proc_stdin.stderr)
            self.assertIn("DISJOINT", proc_stdin.stdout)

    def test_worktrees_apply_never_passes_force_and_protects_cwd_worktree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            remote = tmp_path / "remote.git"
            main_repo = tmp_path / "main"
            _git(tmp_path, "init", "--bare", str(remote))
            _git(tmp_path, "clone", str(remote), str(main_repo))
            _git(main_repo, "config", "user.name", "Test")
            _git(main_repo, "config", "user.email", "test@example.invalid")
            _git(main_repo, "checkout", "-B", "master")
            (main_repo / "a.txt").write_text("a\n", encoding="utf-8")
            _git(main_repo, "add", ".")
            _git(main_repo, "commit", "-m", "init")
            _git(main_repo, "push", "-u", "origin", "master")
            oid = _git(main_repo, "rev-parse", "HEAD")

            wt = tmp_path / "wt-self"
            _git(main_repo, "worktree", "add", "--detach", str(wt), oid)
            old_epoch = time.time() - (90 * 60)
            _set_tree_mtime(wt, old_epoch)

            # Running inside wt protects wt itself from pruning
            proc = _run_cli(["worktrees", "--json"], cwd=wt)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            data = _strict_json_loads(proc.stdout)
            self.assertEqual(data["summary"]["safe_to_prune"], 0)
            by_name = {Path(w["path"]).name: w for w in data["worktrees"]}
            self.assertEqual(by_name["wt-self"]["status"], "KEEP")

            # Verify --apply does not pass -f/--force and surfaces exit 1 if remove fails
            seen_remove_cmds: list[list[str]] = []
            orig_run = radar._run

            def spy_run(cmd: list[str], cwd: Path, timeout: float = 30.0, env=None):
                if "worktree" in cmd and "remove" in cmd:
                    seen_remove_cmds.append(list(cmd))
                    return 1, "", "error: simulated concurrent dirty failure"
                return orig_run(cmd, cwd, timeout=timeout, env=env)

            with mock.patch.object(radar, "_run", side_effect=spy_run):
                res = radar.run_worktrees(repo_root=main_repo, min_age_min=30.0, apply=True)
            self.assertEqual(len(seen_remove_cmds), 1)
            self.assertIn("--", seen_remove_cmds[0])
            self.assertIn("status.showUntrackedFiles=normal", seen_remove_cmds[0])
            self.assertNotIn("-f", seen_remove_cmds[0])
            self.assertNotIn("--force", seen_remove_cmds[0])
            self.assertEqual(res["exit_code"], 1)
            self.assertEqual(res["summary"]["removal_failures"], 1)
            self.assertTrue(wt.exists())


class GapAuditorRegressionTests(unittest.TestCase):
    def test_p0_untracked_file_survives_when_show_untracked_files_no(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            remote = tmp_path / "remote.git"
            main_repo = tmp_path / "main"
            _git(tmp_path, "init", "--bare", str(remote))
            _git(tmp_path, "clone", str(remote), str(main_repo))
            _git(main_repo, "config", "user.name", "Test")
            _git(main_repo, "config", "user.email", "test@example.invalid")
            _git(main_repo, "checkout", "-B", "master")
            (main_repo / "base.txt").write_text("base\n", encoding="utf-8")
            _git(main_repo, "add", ".")
            _git(main_repo, "commit", "-m", "init")
            _git(main_repo, "push", "-u", "origin", "master")
            oid = _git(main_repo, "rev-parse", "HEAD")

            # Disable untracked file reporting in repo config (simulates global user gitconfig!)
            _git(main_repo, "config", "status.showUntrackedFiles", "no")

            wt_untracked = tmp_path / "wt-untracked"
            _git(main_repo, "worktree", "add", "--detach", str(wt_untracked), oid)
            precious = wt_untracked / "precious_untracked.rs"
            precious.write_text("fn precious() {}\n", encoding="utf-8")
            _set_tree_mtime(wt_untracked, time.time() - (90 * 60))

            proc = _run_cli(
                ["worktrees", "--repo-root", str(main_repo), "--apply", "--json"],
                cwd=tmp_path,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            data = _strict_json_loads(proc.stdout)
            by_name = {Path(w["path"]).name: w for w in data["worktrees"]}
            self.assertEqual(by_name["wt-untracked"]["status"], "KEEP")
            self.assertIn("dirty", by_name["wt-untracked"]["reason"])
            self.assertEqual(data["summary"]["removed"], 0)
            self.assertTrue(precious.is_file())
            self.assertEqual(precious.read_text(encoding="utf-8"), "fn precious() {}\n")

    def test_p1_stale_hours_positive_and_min_age_negative_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prs_file = root / "prs.json"
            prs_file.write_text("[]", encoding="utf-8")

            for bad in ("0", "-0.0", "-5", "nan", "inf"):
                proc = _run_cli(
                    ["check-paths", "--repo-root", str(root), "--prs-json", str(prs_file), "--stale-hours", bad, "a.rs"]
                )
                self.assertEqual(proc.returncode, 2, f"stale-hours={bad!r}")

            for bad_val in (0.0, -0.0, -1.0, float("nan"), float("inf")):
                with self.assertRaises(radar.RadarError):
                    radar.run_check_paths(
                        repo_root=root,
                        raw_paths=["a.rs"],
                        prs_json=prs_file,
                        stale_hours=bad_val,
                    )

            self.assertEqual(radar._non_negative_float("-0.0"), 0.0)
            self.assertFalse(math.copysign(1.0, radar._non_negative_float("-0.0")) < 0)

    def test_p1_path_backslashes_drive_dot_dirs_and_lexical_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            (root / "crates" / "sex-image" / "src").mkdir(parents=True)
            (root / "crates" / "sex-image" / "src" / "lib.rs").write_text("", encoding="utf-8")
            (root / "crates" / "sex-image-foo" / "src").mkdir(parents=True)

            # Backslashes normalized to POSIX
            bs = radar.normalize_repo_path(r"crates\sex-image\src\lib.rs", check_disk=False)
            self.assertEqual(bs.posix, "crates/sex-image/src/lib.rs")

            # Windows drive / UNC prefixes rejected
            for bad in (r"C:\foo\bar.rs", "C:/foo/bar.rs", r"\\server\share\file"):
                with self.assertRaises(radar.RadarError, msg=bad):
                    radar.normalize_repo_path(bad, repo_root=root, check_disk=False)

            # Final raw segment `.` or `..` marks is_dir=True even without check_disk
            dot_end = radar.normalize_repo_path("crates/sex-image/.", check_disk=False)
            dotdot_end = radar.normalize_repo_path("crates/sex-image/sub/..", check_disk=False)
            self.assertEqual(dot_end.posix, "crates/sex-image")
            self.assertTrue(dot_end.is_dir)
            self.assertEqual(dotdot_end.posix, "crates/sex-image")
            self.assertTrue(dotdot_end.is_dir)
            self.assertEqual(
                radar.paths_overlap(
                    dotdot_end,
                    radar.normalize_repo_path("crates/sex-image/src/lib.rs", check_disk=False),
                ),
                "query_dir_prefix",
            )
            self.assertIsNone(
                radar.paths_overlap(
                    dotdot_end,
                    radar.normalize_repo_path("crates/sex-image-foo/src/lib.rs", check_disk=False),
                )
            )

            # Lexical check_disk=False accepts symlinked repo_root alias (e.g. /tmp vs /private/tmp)
            alias = Path(tmp) / "repo_alias"
            alias.symlink_to(root)
            abs_via_real = str(root.resolve() / "crates" / "sex-image" / "src" / "lib.rs")
            abs_via_alias = str(alias / "crates" / "sex-image" / "src" / "lib.rs")
            self.assertEqual(
                radar.normalize_repo_path(abs_via_real, repo_root=alias, check_disk=False).posix,
                "crates/sex-image/src/lib.rs",
            )
            self.assertEqual(
                radar.normalize_repo_path(abs_via_alias, repo_root=alias, check_disk=False).posix,
                "crates/sex-image/src/lib.rs",
            )

            # OSError during Path.resolve() becomes RadarError (never unhandled traceback)
            with mock.patch.object(Path, "resolve", side_effect=OSError("eloop")):
                with self.assertRaises(radar.RadarError):
                    radar.normalize_repo_path("crates/sex-image/src/lib.rs", repo_root=root, check_disk=True)

    def test_p1_repo_slug_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for good in ("Xaebia/sexos", "Xaebia/.github", "a/b", "my-org/repo_1.rs"):
                self.assertEqual(radar.resolve_github_repo(root, good, timeout=5.0), good)
            for bad in ("-owner/repo", "owner-/repo", "owner/.", "owner/..", "./repo", "../repo", "bad", "a/b/c"):
                with self.assertRaises(radar.RadarError, msg=bad):
                    radar.resolve_github_repo(root, bad, timeout=5.0)

    def test_p2_in_progress_git_ops_symlink_input_overflow_float_and_timeout_killpg(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 1. Symlink rejected for --prs-json and --paths-file (O_NOFOLLOW)
            real_json = tmp_path / "real.json"
            real_json.write_text("[]", encoding="utf-8")
            link_json = tmp_path / "link.json"
            link_json.symlink_to(real_json)
            proc_sym = _run_cli(["check-paths", "--repo-root", str(tmp_path), "--prs-json", str(link_json), "--json", "a.rs"])
            self.assertEqual(proc_sym.returncode, 2)

            # 2. JSON float overflow 1e99999 rejected
            overflow_json = tmp_path / "overflow.json"
            overflow_json.write_text('[{"number": 1, "title": "x", "score": 1e99999, "files": []}]', encoding="utf-8")
            proc_ov = _run_cli(["check-paths", "--repo-root", str(tmp_path), "--prs-json", str(overflow_json), "--json", "a.rs"])
            self.assertEqual(proc_ov.returncode, 2)

            # 3. Timeout kills whole process group via os.killpg
            with mock.patch("pr_overlap_radar.os.killpg", wraps=os.killpg) as killpg_spy:
                with self.assertRaises(radar.RadarError):
                    radar._run([sys.executable, "-c", "import time; time.sleep(10)"], tmp_path, timeout=0.2)
                self.assertTrue(killpg_spy.called)

            # 4. -z porcelain parser preserves literal quotes and spaces
            z_payload = (
                "worktree /tmp/wt \"quoted\" path\x00"
                "HEAD " + ("d" * 40) + "\x00"
                "branch refs/heads/main\x00\x00"
            )
            parsed_z = radar.parse_worktree_porcelain(z_payload)
            self.assertEqual(parsed_z[0].path, '/tmp/wt "quoted" path')

            # 5. _is_protected_worktree fails closed on OSError
            with mock.patch.object(Path, "resolve", side_effect=OSError("bad resolve")):
                reason = radar._is_protected_worktree(tmp_path / "wt", tmp_path / "wt", {"extra"})
                self.assertIsNotNone(reason)
                self.assertIn("failed safely", reason)

            # 6. Clean pushed old worktree with BISECT_LOG / MERGE_HEAD / rebase-merge -> KEEP
            remote = tmp_path / "remote.git"
            main_repo = tmp_path / "main"
            _git(tmp_path, "init", "--bare", str(remote))
            _git(tmp_path, "clone", str(remote), str(main_repo))
            _git(main_repo, "config", "user.name", "Test")
            _git(main_repo, "config", "user.email", "test@example.invalid")
            _git(main_repo, "checkout", "-B", "master")
            (main_repo / "f.txt").write_text("1\n", encoding="utf-8")
            _git(main_repo, "add", ".")
            _git(main_repo, "commit", "-m", "init")
            _git(main_repo, "push", "-u", "origin", "master")
            oid = _git(main_repo, "rev-parse", "HEAD")

            wt_op = tmp_path / "wt-bisect"
            _git(main_repo, "worktree", "add", "--detach", str(wt_op), oid)
            _set_tree_mtime(wt_op, time.time() - (90 * 60))
            git_dir = Path(_git(wt_op, "rev-parse", "--git-dir"))
            (git_dir / "BISECT_LOG").write_text("git bisect start\n", encoding="utf-8")

            res_op = radar.run_worktrees(repo_root=main_repo, min_age_min=30.0, apply=False)
            by_name = {Path(w["path"]).name: w for w in res_op["worktrees"]}
            self.assertEqual(by_name["wt-bisect"]["status"], "KEEP")
            self.assertIn("BISECT_LOG", by_name["wt-bisect"]["reason"])


if __name__ == "__main__":
    unittest.main()
