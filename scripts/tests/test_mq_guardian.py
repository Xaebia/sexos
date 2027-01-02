#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Comprehensive unit tests for Merge-Queue Guardian (scripts/mq_guardian.py + workflow)."""

from __future__ import annotations

from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "mq-guardian.yml"

sys.path.insert(0, str(SCRIPTS_DIR))
import mq_guardian as mq  # noqa: E402


def _make_pr(
    number: int = 100,
    *,
    title: str = "test PR",
    is_draft: bool = False,
    base_ref_name: str = "master",
    head_ref_name: str = "feat/test",
    head_oid: str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    mergeable: str = "MERGEABLE",
    merge_state_status: str = "CLEAN",
    rollup_state: str | None = "SUCCESS",
    in_merge_queue: bool = False,
    auto_merge_enabled: bool = False,
    labels: tuple[str, ...] = (),
    comments: tuple[str, ...] = (),
    timeline_events: tuple[mq.TimelineEvent, ...] = (),
    failed_checks: tuple[mq.CheckRunFailure, ...] = (),
    changed_files: tuple[str, ...] = (),
) -> mq.PullRequest:
    return mq.PullRequest(
        id=f"PR_{number}",
        number=number,
        title=title,
        is_draft=is_draft,
        base_ref_name=base_ref_name,
        head_ref_name=head_ref_name,
        head_oid=head_oid,
        mergeable=mergeable,
        merge_state_status=merge_state_status,
        rollup_state=rollup_state,
        in_merge_queue=in_merge_queue,
        auto_merge_enabled=auto_merge_enabled,
        labels=labels,
        comments=comments,
        timeline_events=timeline_events,
        failed_checks=failed_checks,
        changed_files=changed_files,
    )


def _proc(returncode: int = 0, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=["gh"], returncode=returncode, stdout=stdout, stderr=stderr)


class WorkflowStructuralTests(unittest.TestCase):
    def setUp(self) -> None:
        self.text = WORKFLOW_PATH.read_text(encoding="utf-8")

    def test_yaml_structural_sanity_and_optional_pyyaml(self) -> None:
        # Enforce clean indentation, no tabs, and valid top-level GitHub Actions keys.
        self.assertNotIn("\t", self.text)
        lines = self.text.splitlines()
        top_keys = [line.split(":", 1)[0] for line in lines if line and not line[0].isspace() and not line.startswith("#") and ":" in line]
        self.assertEqual(top_keys, ["name", "on", "concurrency", "permissions", "jobs"])

        # Validate balanced indentation (multiples of 2 spaces outside block scalars).
        in_block_scalar = False
        block_indent = 0
        for lineno, line in enumerate(lines, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            indent = len(line) - len(line.lstrip(" "))
            if in_block_scalar:
                if indent > block_indent:
                    continue
                in_block_scalar = False
            self.assertEqual(indent % 2, 0, f"Odd indentation at line {lineno}: {line!r}")
            if stripped.endswith("|") or stripped.endswith(">"):
                in_block_scalar = True
                block_indent = indent

        # If PyYAML is available in the environment, parse the full workflow YAML too.
        try:
            import yaml  # type: ignore[import-not-found]
        except ImportError:
            yaml = None
        if yaml is not None:
            parsed = yaml.safe_load(self.text)
            self.assertIsInstance(parsed, dict)

    def test_workflow_permissions_cover_mq_mutations_and_checks(self) -> None:
        match = re.search(r"^permissions:\n((?:  [^\n]+\n)+)", self.text, re.MULTILINE)
        self.assertIsNotNone(match, "Missing permissions block")
        assert match is not None
        perms: dict[str, str] = {}
        for line in match.group(1).splitlines():
            key, val = [part.strip() for part in line.split(":", 1)]
            perms[key] = val

        self.assertEqual(perms.get("contents"), "write")
        self.assertEqual(perms.get("pull-requests"), "write")
        self.assertEqual(perms.get("actions"), "write")
        self.assertEqual(perms.get("checks"), "read")
        self.assertEqual(perms.get("statuses"), "read")

    def test_workflow_triggers_and_flake_state_wiring(self) -> None:
        self.assertIn("workflow_run:", self.text)
        self.assertIn("workflows: [Rust CI]", self.text)
        self.assertIn("types: [completed]", self.text)
        self.assertIn("schedule:", self.text)
        self.assertIn("workflow_dispatch:", self.text)
        self.assertIn("github.event.workflow_run.event == 'merge_group'", self.text)
        self.assertIn("persist-credentials: false", self.text)

        self.assertIn("actions/cache/restore@v4", self.text)
        self.assertIn("actions/cache/save@v4", self.text)
        self.assertIn("--flake-state-file", self.text)
        self.assertIn("--flake-report-json", self.text)
        self.assertIn("--flake-report-md", self.text)
        # Read-only dry-run must never publish cache state.
        self.assertIn('if [ "$DRY_RUN" != "1" ] && [ -s "$FLAKE_STATE_FILE" ]; then', self.text)
        self.assertIn("steps.guardian.outputs.state_ready == 'true'", self.text)
        self.assertIn("test_mq_guardian.py", self.text)
        self.assertIn("GH_REPO: ${{ github.repository }}", self.text)
        self.assertIn('--repo "$GH_REPO"', self.text)
        lines = self.text.splitlines()
        for idx, line in enumerate(lines):
            if line.strip() == "run: |":
                run_indent = len(line) - len(line.lstrip(" "))
                body_lines: list[str] = []
                for follow in lines[idx + 1:]:
                    if follow.strip() and (len(follow) - len(follow.lstrip(" "))) <= run_indent:
                        break
                    body_lines.append(follow)
                self.assertNotIn("${{ github.repository }}", "\n".join(body_lines))


class OpenPrsQueryAndPaginationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = mq.GuardianConfig(repo="Xaebia/sexos", base_branch="master", max_retries=2)

    def test_open_prs_query_fetches_files_and_paginates_contexts(self) -> None:
        self.assertIn("files(first: 100)", mq.OPEN_PRS_QUERY)
        self.assertIn("contexts(first: 100)", mq.OPEN_PRS_QUERY)
        self.assertIn("pageInfo { hasNextPage endCursor }", mq.OPEN_PRS_QUERY)

        client = mq.GitHubClient("Xaebia/sexos", sleep_fn=lambda _s: None)
        page1_resp = {
            "repository": {
                "pullRequests": {
                    "pageInfo": {"hasNextPage": False, "endCursor": None},
                    "nodes": [
                        {
                            "id": "PR_501",
                            "number": 501,
                            "title": "PR 501",
                            "isDraft": False,
                            "baseRefName": "master",
                            "headRefName": "feat/a",
                            "headRefOid": "1111111111111111111111111111111111111111",
                            "mergeable": "MERGEABLE",
                            "mergeStateStatus": "UNSTABLE",
                            "autoMergeRequest": None,
                            "mergeQueueEntry": None,
                            "labels": None,
                            "comments": None,
                            "files": {
                                "pageInfo": {"hasNextPage": True, "endCursor": "FCUR1"},
                                "nodes": [{"path": "crates/sex-usb/src/hub.rs"}],
                            },
                            "commits": {
                                "nodes": [
                                    {
                                        "commit": {
                                            "oid": "1111111111111111111111111111111111111111",
                                            "statusCheckRollup": {
                                                "state": "FAILURE",
                                                "contexts": {
                                                    "pageInfo": {"hasNextPage": True, "endCursor": "CCUR1"},
                                                    "nodes": [
                                                        {
                                                            "__typename": "CheckRun",
                                                            "name": "host-tests",
                                                            "conclusion": "SUCCESS",
                                                            "status": "COMPLETED",
                                                        }
                                                    ],
                                                },
                                            },
                                        }
                                    }
                                ]
                            },
                            "timelineItems": None,
                        },
                        {
                            "id": "PR_502",
                            "number": 502,
                            "title": "PR 502 overlapping",
                            "isDraft": False,
                            "baseRefName": "master",
                            "headRefName": "feat/b",
                            "headRefOid": "2222222222222222222222222222222222222222",
                            "mergeable": "MERGEABLE",
                            "mergeStateStatus": "UNSTABLE",
                            "autoMergeRequest": None,
                            "mergeQueueEntry": None,
                            "labels": {"nodes": []},
                            "comments": {"nodes": []},
                            "files": {
                                "pageInfo": {"hasNextPage": False, "endCursor": None},
                                "nodes": [{"path": "crates/sex-usb/src/storage.rs"}],
                            },
                            "commits": {
                                "nodes": [
                                    {
                                        "commit": {
                                            "oid": "2222222222222222222222222222222222222222",
                                            "statusCheckRollup": {
                                                "state": "FAILURE",
                                                "contexts": {
                                                    "pageInfo": {"hasNextPage": False, "endCursor": None},
                                                    "nodes": [
                                                        {
                                                            "__typename": "CheckRun",
                                                            "name": "usb_storage_gate",
                                                            "conclusion": "FAILURE",
                                                            "status": "COMPLETED",
                                                        }
                                                    ],
                                                },
                                            },
                                        }
                                    }
                                ]
                            },
                            "timelineItems": {"nodes": []},
                        },
                    ],
                }
            }
        }
        extra_files_resp = {
            "repository": {
                "pullRequest": {
                    "files": {
                        "pageInfo": {"hasNextPage": False, "endCursor": None},
                        "nodes": [{"path": "crates/sex-usb/src/storage.rs"}],
                    }
                }
            }
        }
        extra_contexts_resp = {
            "repository": {
                "pullRequest": {
                    "commits": {
                        "nodes": [
                            {
                                "commit": {
                                    "oid": "1111111111111111111111111111111111111111",
                                    "statusCheckRollup": {
                                        "contexts": {
                                            "pageInfo": {"hasNextPage": False, "endCursor": None},
                                            "nodes": [
                                                {
                                                    "__typename": "CheckRun",
                                                    "name": "usb_storage_gate",
                                                    "conclusion": "FAILURE",
                                                    "status": "COMPLETED",
                                                    "detailsUrl": "https://ci/run/501",
                                                    "completedAt": "2026-12-25T10:00:00Z",
                                                }
                                            ],
                                        }
                                    },
                                }
                            }
                        ]
                    }
                }
            }
        }

        calls: list[tuple[str, dict[str, object]]] = []

        def fake_graphql(query: str, variables: dict[str, object], **_kw: object) -> dict[str, object]:
            calls.append((query, dict(variables)))
            if "pullRequests(states: OPEN" in query:
                return page1_resp
            if "files(first: 100, after: $cursor)" in query:
                return extra_files_resp
            if "contexts(first: 100, after: $cursor)" in query:
                return extra_contexts_resp
            raise AssertionError(f"Unexpected query: {query}")

        with mock.patch.object(client, "graphql", side_effect=fake_graphql):
            prs = client.fetch_open_prs()

        self.assertEqual(len(prs), 2)
        self.assertEqual(prs[0].changed_files, ("crates/sex-usb/src/hub.rs", "crates/sex-usb/src/storage.rs"))
        self.assertEqual([c.gate_name for c in prs[0].failed_checks], ["usb_storage_gate"])
        self.assertEqual(len(calls), 3)

        # File overlap fetched via OPEN_PRS_QUERY deduplicates PR 501 and PR 502 into 1 lineage!
        report = mq.analyze_flake_telemetry(prs, self.cfg)
        self.assertEqual(len(report.gates), 1)
        self.assertEqual(report.gates[0].unrelated_pr_count, 1)

    def test_pagination_stops_on_repeated_empty_cursor_and_page_cap(self) -> None:
        client = mq.GitHubClient("Xaebia/sexos", sleep_fn=lambda _s: None)
        calls = 0

        def repeated_cursor_graphql(query: str, variables: dict[str, object], **_kw: object) -> dict[str, object]:
            nonlocal calls
            calls += 1
            if "pullRequests(states: OPEN" in query:
                return {
                    "repository": {
                        "pullRequests": {
                            "pageInfo": {"hasNextPage": True, "endCursor": "SAME_CUR"},
                            "nodes": [
                                {
                                    "id": f"PR_{calls}",
                                    "number": 600 + calls,
                                    "title": "PR",
                                    "isDraft": False,
                                    "baseRefName": "master",
                                    "headRefName": f"feat/{calls}",
                                    "headRefOid": "11111111",
                                    "mergeable": "MERGEABLE",
                                    "mergeStateStatus": "CLEAN",
                                    "files": {"pageInfo": {"hasNextPage": False}, "nodes": []},
                                    "commits": {"nodes": []},
                                    "timelineItems": {"nodes": []},
                                }
                            ],
                        }
                    }
                }
            raise AssertionError(f"Unexpected query: {query}")

        with mock.patch.object(client, "graphql", side_effect=repeated_cursor_graphql):
            prs = client.fetch_open_prs(max_pages=10)
        # Page 1 returns SAME_CUR -> Page 2 sees SAME_CUR -> stops immediately (2 calls).
        self.assertEqual(calls, 2)
        self.assertEqual(len(prs), 2)

        # Page cap respected when cursors keep advancing.
        cap_calls = 0

        def advancing_cursor_graphql(query: str, variables: dict[str, object], **_kw: object) -> dict[str, object]:
            nonlocal cap_calls
            cap_calls += 1
            if "pullRequests(states: OPEN" in query:
                return {
                    "repository": {
                        "pullRequests": {
                            "pageInfo": {"hasNextPage": True, "endCursor": f"CUR_{cap_calls}"},
                            "nodes": [],
                        }
                    }
                }
            if "files(first: 100" in query:
                return {
                    "repository": {
                        "pullRequest": {
                            "files": {
                                "pageInfo": {"hasNextPage": True, "endCursor": "FC_REPEAT"},
                                "nodes": [{"path": "a.rs"}],
                            }
                        }
                    }
                }
            if "contexts(first: 100" in query:
                return {
                    "repository": {
                        "pullRequest": {
                            "commits": {
                                "nodes": [
                                    {
                                        "commit": {
                                            "statusCheckRollup": {
                                                "contexts": {
                                                    "pageInfo": {"hasNextPage": True, "endCursor": ""},
                                                    "nodes": [{"__typename": "CheckRun", "name": "x", "conclusion": "FAILURE"}],
                                                }
                                            }
                                        }
                                    }
                                ]
                            }
                        }
                    }
                }
            raise AssertionError(f"Unexpected query: {query}")

        with mock.patch.object(client, "graphql", side_effect=advancing_cursor_graphql):
            client.fetch_open_prs(max_pages=3)
            self.assertEqual(cap_calls, 3)
            extra_files = client._fetch_pr_remaining_files(1, "FC_REPEAT")
            self.assertEqual(extra_files, ["a.rs"])
            extra_ctx = client._fetch_pr_remaining_context_nodes(1, "CC_START")
            self.assertEqual(len(extra_ctx), 1)

    def test_fetch_open_prs_skips_extra_pagination_for_draft_prs(self) -> None:
        client = mq.GitHubClient("Xaebia/sexos", sleep_fn=lambda _s: None)
        queries: list[str] = []

        def fake_graphql(query: str, _variables: dict[str, object], **_kw: object) -> dict[str, object]:
            queries.append(query)
            return {
                "repository": {
                    "pullRequests": {
                        "pageInfo": {"hasNextPage": False, "endCursor": None},
                        "nodes": [
                            {
                                "id": "PR_777",
                                "number": 777,
                                "title": "Draft big PR",
                                "isDraft": True,
                                "baseRefName": "master",
                                "headRefName": "wip/big",
                                "headRefOid": "77777777",
                                "mergeable": "MERGEABLE",
                                "mergeStateStatus": "CLEAN",
                                "files": {
                                    "pageInfo": {"hasNextPage": True, "endCursor": "FC1"},
                                    "nodes": [{"path": "a.rs"}],
                                },
                                "commits": {
                                    "nodes": [
                                        {
                                            "commit": {
                                                "oid": "77777777",
                                                "statusCheckRollup": {
                                                    "state": "FAILURE",
                                                    "contexts": {
                                                        "pageInfo": {"hasNextPage": True, "endCursor": "CC1"},
                                                        "nodes": [],
                                                    },
                                                },
                                            }
                                        }
                                    ]
                                },
                                "timelineItems": {"nodes": []},
                            }
                        ],
                    }
                }
            }

        with mock.patch.object(client, "graphql", side_effect=fake_graphql):
            prs = client.fetch_open_prs()
        self.assertEqual(len(prs), 1)
        self.assertTrue(prs[0].is_draft)
        self.assertEqual(len(queries), 1)


class MergeGroupJobsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = mq.GuardianConfig(repo="Xaebia/sexos", base_branch="master", max_retries=2)

    def test_fetch_merge_group_runs_populates_actual_failed_jobs_and_paginates(self) -> None:
        client = mq.GitHubClient("Xaebia/sexos", sleep_fn=lambda _s: None)
        runs_json = json.dumps([
            {
                "databaseId": 9001,
                "status": "completed",
                "conclusion": "failure",
                "name": "Rust CI",
                "url": "https://ci/runs/9001",
                "headSha": "aaaa1111aaaa1111",
                "headBranch": "gh-readonly-queue/master/pr-101-aaa",
                "createdAt": "2026-12-25T10:00:00Z",
            },
            {
                "databaseId": 9002,
                "status": "completed",
                "conclusion": "cancelled",
                "name": "Rust CI",
                "url": "https://ci/runs/9002",
                "headSha": "bbbb2222bbbb2222",
                "headBranch": "gh-readonly-queue/master/pr-102-bbb",
                "createdAt": "2026-12-25T10:01:00Z",
            },
            {
                "databaseId": 9003,
                "status": "completed",
                "conclusion": "timed_out",
                "name": "Rust CI",
                "url": "https://ci/runs/9003",
                "headSha": "cccc3333cccc3333",
                "headBranch": "gh-readonly-queue/master/pr-103-ccc",
                "createdAt": "2026-12-25T10:02:00Z",
            },
        ])

        page1_jobs = [{"name": f"job-{i}", "conclusion": "success"} for i in range(99)]
        page1_jobs.append({"name": "usb_storage_gate", "conclusion": "failure"})
        page2_jobs = [
            {"name": "build", "conclusion": "failure"},
            {"name": "Proof builds (views)", "conclusion": "failure"},
        ]

        rest_paths: list[str] = []

        def fake_rest(path: str) -> dict[str, object]:
            rest_paths.append(path)
            if "/9001/jobs?per_page=100&page=1" in path:
                return {"total_count": 102, "jobs": page1_jobs}
            if "/9001/jobs?per_page=100&page=2" in path:
                return {"total_count": 102, "jobs": page2_jobs}
            if "/9003/jobs?per_page=100&page=1" in path:
                return {"total_count": 1, "jobs": [{"name": "build", "conclusion": "timed_out"}]}
            raise AssertionError(f"Unexpected REST path: {path}")

        with (
            mock.patch.object(client, "_run_gh", return_value=runs_json),
            mock.patch.object(client, "rest_get_json", side_effect=fake_rest),
        ):
            runs = client.fetch_merge_group_runs(limit=50)

        self.assertEqual(len(runs), 3)
        # Aggregate 'build' excluded when specific failed gates exist; 'usb_storage_gate' + 'Proof builds (views)' kept.
        self.assertEqual(runs[0].failed_jobs, ("usb_storage_gate", "Proof builds (views)"))
        self.assertEqual(runs[1].failed_jobs, ())
        # When 'build' is the only failed job, it is retained.
        self.assertEqual(runs[2].failed_jobs, ("build",))
        # Cancelled run 9002 never triggered a REST job fetch.
        self.assertEqual(len(rest_paths), 3)

        report = mq.analyze_flake_telemetry([], self.cfg, mq_runs=runs)
        gate_names = {g.gate_name for g in report.gates}
        self.assertIn("usb_storage_gate", gate_names)
        self.assertIn("Proof builds (views)", gate_names)
        self.assertNotIn("Rust CI", gate_names)

    def test_fetch_merge_group_runs_falls_back_gracefully_on_job_lookup_error(self) -> None:
        client = mq.GitHubClient("Xaebia/sexos", sleep_fn=lambda _s: None)
        runs_json = json.dumps([
            {
                "databaseId": 9100,
                "status": "completed",
                "conclusion": "failure",
                "name": "Rust CI",
                "url": "https://ci/runs/9100",
                "headSha": "dddd4444dddd4444",
                "headBranch": "gh-readonly-queue/master/pr-104-ddd",
                "createdAt": "2026-12-25T10:00:00Z",
            },
        ])
        with (
            mock.patch.object(client, "_run_gh", return_value=runs_json),
            mock.patch.object(client, "rest_get_json", side_effect=RuntimeError("HTTP 403")),
        ):
            runs = client.fetch_merge_group_runs()

        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0].failed_jobs, ())
        # Failed job lookup with empty failed_jobs must NEVER fall back to run.name ("Rust CI").
        failures = mq.collect_gate_failures([], mq_runs=runs)
        self.assertEqual(failures, [])

    def test_fetch_merge_group_runs_short_circuits_on_403_and_429(self) -> None:
        for err_msg in ("HTTP 403 Forbidden", "HTTP 429 Too Many Requests"):
            client = mq.GitHubClient("Xaebia/sexos", sleep_fn=lambda _s: None)
            runs_json = json.dumps([
                {
                    "databaseId": 9201,
                    "status": "completed",
                    "conclusion": "failure",
                    "name": "Rust CI",
                    "headSha": "aaaa",
                    "headBranch": "gh-readonly-queue/master/pr-1-a",
                    "createdAt": "2026-12-25T10:00:00Z",
                },
                {
                    "databaseId": 9202,
                    "status": "completed",
                    "conclusion": "failure",
                    "name": "Rust CI",
                    "headSha": "bbbb",
                    "headBranch": "gh-readonly-queue/master/pr-2-b",
                    "createdAt": "2026-12-25T10:01:00Z",
                },
                {
                    "databaseId": 9203,
                    "status": "completed",
                    "conclusion": "failure",
                    "name": "Rust CI",
                    "headSha": "cccc",
                    "headBranch": "gh-readonly-queue/master/pr-3-c",
                    "createdAt": "2026-12-25T10:02:00Z",
                },
            ])
            rest_calls = 0

            def fake_rest(_path: str) -> dict[str, object]:
                nonlocal rest_calls
                rest_calls += 1
                raise RuntimeError(err_msg)

            with (
                mock.patch.object(client, "_run_gh", return_value=runs_json),
                mock.patch.object(client, "rest_get_json", side_effect=fake_rest),
            ):
                runs = client.fetch_merge_group_runs(limit=10)

            self.assertEqual(len(runs), 3)
            self.assertEqual(rest_calls, 1)
            self.assertEqual(mq.collect_gate_failures([], mq_runs=runs), [])


class UnknownRefreshAndDequeueGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = mq.GuardianConfig(
            repo="Xaebia/sexos",
            base_branch="master",
            max_retries=2,
            max_unknown_refreshes=2,
        )

    def test_resolve_unknown_prs_refreshes_evicted_pr_and_caps_budget(self) -> None:
        ev_old = mq.TimelineEvent("RemovedFromMergeQueueEvent", "2026-12-24T01:00:00Z", "failed_checks", "github-merge-queue")
        ev_mid = mq.TimelineEvent("RemovedFromMergeQueueEvent", "2026-12-25T01:00:00Z", "failed_checks", "github-merge-queue")
        ev_new = mq.TimelineEvent("RemovedFromMergeQueueEvent", "2026-12-25T09:00:00Z", "checks_timed_out", "github-merge-queue")

        pr_old = _make_pr(10, mergeable="UNKNOWN", merge_state_status="UNKNOWN", timeline_events=(ev_old,))
        pr_mid = _make_pr(11, mergeable="UNKNOWN", merge_state_status="UNKNOWN", timeline_events=(ev_mid,))
        pr_new = _make_pr(12, mergeable="UNKNOWN", merge_state_status="UNKNOWN", timeline_events=(ev_new,))
        pr_draft = _make_pr(13, is_draft=True, mergeable="UNKNOWN", merge_state_status="UNKNOWN", timeline_events=(ev_new,))

        refreshed_calls: list[int] = []

        class StubClient:
            def refresh_pr_merge_state(self, pr_number: int) -> dict[str, object]:
                refreshed_calls.append(pr_number)
                if pr_number == 12:
                    return {"mergeable": "MERGEABLE", "merge_state_status": "CLEAN", "rollup_state": "SUCCESS"}
                return {"mergeable": "CONFLICTING", "merge_state_status": "DIRTY", "rollup_state": "SUCCESS"}

        queue, open_prs = mq.resolve_unknown_prs(
            StubClient(),
            [],
            [pr_old, pr_mid, pr_new, pr_draft],
            self.cfg,
        )
        # Budget=2 refreshes newest evictions (12, 11) and skips draft (13) and oldest (10).
        self.assertEqual(refreshed_calls, [12, 11])

        plan = mq.plan_actions(queue, open_prs, set(), self.cfg)
        self.assertEqual([a.kind for a in plan.actions], ["reenqueue_evicted"])
        self.assertEqual(plan.actions[0].pr_number, 12)
        skipped_by_num = {s.pr_number: s.reason for s in plan.skipped}
        self.assertIn("conflicting (DIRTY/CONFLICTING)", skipped_by_num[11])
        self.assertIn("not CLEAN (state=UNKNOWN", skipped_by_num[10])

    def test_refresh_pr_merge_state_uses_typed_int_arg_and_polls_twice(self) -> None:
        sleeps: list[float] = []
        client = mq.GitHubClient("Xaebia/sexos", sleep_fn=sleeps.append)

        unknown_resp = json.dumps({
            "data": {
                "repository": {
                    "pullRequest": {
                        "id": "PR_77",
                        "isDraft": False,
                        "mergeable": "UNKNOWN",
                        "mergeStateStatus": "UNKNOWN",
                        "headRefOid": "deadbeef",
                        "mergeQueueEntry": None,
                        "commits": {"nodes": [{"commit": {"statusCheckRollup": {"state": "SUCCESS"}}}]},
                    }
                }
            }
        })
        clean_resp = json.dumps({
            "data": {
                "repository": {
                    "pullRequest": {
                        "id": "PR_77",
                        "isDraft": False,
                        "mergeable": "MERGEABLE",
                        "mergeStateStatus": "CLEAN",
                        "headRefOid": "deadbeef",
                        "mergeQueueEntry": None,
                        "commits": {"nodes": [{"commit": {"statusCheckRollup": {"state": "SUCCESS"}}}]},
                    }
                }
            }
        })

        seen_cmds: list[list[str]] = []

        def fake_subproc(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
            seen_cmds.append(cmd)
            return _proc(0, unknown_resp if len(seen_cmds) == 1 else clean_resp)

        with mock.patch("subprocess.run", side_effect=fake_subproc):
            res = client.refresh_pr_merge_state(77, max_polls=2, poll_delay=1.25)

        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res["mergeable"], "MERGEABLE")
        self.assertEqual(res["merge_state_status"], "CLEAN")
        self.assertEqual(sleeps, [1.25])
        # Int! variable must be passed with -F (not -f).
        self.assertIn("-F", seen_cmds[0])
        idx = seen_cmds[0].index("-F")
        self.assertEqual(seen_cmds[0][idx + 1], "number=77")

    def test_dequeue_guards_never_touch_innocent_or_cascading_prs(self) -> None:
        # Position 1: transiently UNMERGEABLE but CLEAN+MERGEABLE+SUCCESS -> MUST NOT dequeue
        innocent = _make_pr(201, in_merge_queue=True, mergeable="MERGEABLE", merge_state_status="CLEAN", rollup_state="SUCCESS")
        # Position 2: UNMERGEABLE with UNKNOWN mergeability & no failing checks -> MUST NOT dequeue
        unknown_pr = _make_pr(202, in_merge_queue=True, mergeable="UNKNOWN", merge_state_status="UNKNOWN", rollup_state="SUCCESS")
        # Position 3: confirmed poison (DIRTY/CONFLICTING) -> MUST dequeue
        poison = _make_pr(203, in_merge_queue=True, mergeable="CONFLICTING", merge_state_status="DIRTY", rollup_state="SUCCESS")
        # Position 4: downstream UNMERGEABLE whose only failure is MQ group rollup -> spared!
        downstream_innocent = _make_pr(204, in_merge_queue=True, mergeable="MERGEABLE", merge_state_status="CLEAN", rollup_state="SUCCESS")
        # Position 5: downstream PR that ALSO fails its own PR head checks -> confirmed poison, dequeued!
        downstream_bad = _make_pr(205, in_merge_queue=True, mergeable="MERGEABLE", merge_state_status="UNSTABLE", rollup_state="FAILURE")

        queue = [
            mq.QueueEntry("Q1", 1, "UNMERGEABLE", innocent),
            mq.QueueEntry("Q2", 2, "UNMERGEABLE", unknown_pr),
            mq.QueueEntry("Q3", 3, "UNMERGEABLE", poison),
            mq.QueueEntry("Q4", 4, "UNMERGEABLE", downstream_innocent, head_commit_rollup_state="FAILURE"),
            mq.QueueEntry("Q5", 5, "UNMERGEABLE", downstream_bad, head_commit_rollup_state="FAILURE"),
        ]
        plan = mq.plan_actions(queue, [innocent, unknown_pr, poison, downstream_innocent, downstream_bad], set(), self.cfg)
        dequeued = [a.pr_number for a in plan.actions if a.kind == "dequeue_poison"]
        self.assertEqual(dequeued, [203, 205])

    def test_dequeue_guards_cascade_from_skipped_or_error_mq_entries(self) -> None:
        # Pos 1: skipped draft UNMERGEABLE entry marks upstream unhealthy.
        draft_unmergeable = _make_pr(301, is_draft=True, in_merge_queue=True, mergeable="CONFLICTING", merge_state_status="DIRTY")
        # Pos 2: downstream clean PR with MQ FAILURE only -> spared because pos 1 was UNMERGEABLE!
        downstream_spared = _make_pr(302, in_merge_queue=True, mergeable="MERGEABLE", merge_state_status="CLEAN", rollup_state="SUCCESS")
        plan1 = mq.plan_actions(
            [
                mq.QueueEntry("Q1", 1, "UNMERGEABLE", draft_unmergeable),
                mq.QueueEntry("Q2", 2, "UNMERGEABLE", downstream_spared, head_commit_rollup_state="FAILURE"),
            ],
            [draft_unmergeable, downstream_spared],
            set(),
            self.cfg,
        )
        self.assertEqual(plan1.actions, [])

        # Pos 1 with head_commit_rollup_state == "ERROR" (not "FAILURE") on CLEAN PR -> NOT dequeued.
        clean_err_mq = _make_pr(303, in_merge_queue=True, mergeable="MERGEABLE", merge_state_status="CLEAN", rollup_state="SUCCESS")
        plan2 = mq.plan_actions(
            [mq.QueueEntry("Q3", 1, "UNMERGEABLE", clean_err_mq, head_commit_rollup_state="ERROR")],
            [clean_err_mq],
            set(),
            self.cfg,
        )
        self.assertEqual(plan2.actions, [])

        # Pos 1 with explicit "FAILURE" and NO upstream unhealthy entry -> dequeued.
        plan3 = mq.plan_actions(
            [mq.QueueEntry("Q4", 1, "UNMERGEABLE", clean_err_mq, head_commit_rollup_state="FAILURE")],
            [clean_err_mq],
            set(),
            self.cfg,
        )
        self.assertEqual([a.pr_number for a in plan3.actions], [303])

    def test_apply_refresh_clears_stale_rollup_state_on_sha_change(self) -> None:
        ev = mq.TimelineEvent("RemovedFromMergeQueueEvent", "2026-12-25T09:00:00Z", "failed_checks", "github-merge-queue")
        pr = _make_pr(
            401,
            head_oid="1111111111111111",
            mergeable="UNKNOWN",
            merge_state_status="UNKNOWN",
            rollup_state="SUCCESS",
            timeline_events=(ev,),
            failed_checks=(mq.CheckRunFailure("old-gate", "FAILURE"),),
        )

        class ShaMovedClient:
            def refresh_pr_merge_state(self, _pr_number: int) -> dict[str, object]:
                return {
                    "mergeable": "MERGEABLE",
                    "merge_state_status": "CLEAN",
                    "rollup_state": None,  # New commit has no rollup yet!
                    "head_oid": "2222222222222222",
                }

        _queue, refreshed_prs = mq.resolve_unknown_prs(ShaMovedClient(), [], [pr], self.cfg)
        self.assertEqual(refreshed_prs[0].head_oid, "2222222222222222")
        self.assertIsNone(refreshed_prs[0].rollup_state)
        self.assertEqual(refreshed_prs[0].failed_checks, ())

        # If rollup_state became FAILURE on new SHA while merge_state_status lagged, PR is NOT re-enqueued.
        class ShaMovedFailClient:
            def refresh_pr_merge_state(self, _pr_number: int) -> dict[str, object]:
                return {
                    "mergeable": "MERGEABLE",
                    "merge_state_status": "CLEAN",
                    "rollup_state": "FAILURE",
                    "head_oid": "3333333333333333",
                }

        _q2, refreshed_fail = mq.resolve_unknown_prs(ShaMovedFailClient(), [], [pr], self.cfg)
        plan = mq.plan_actions([], refreshed_fail, set(), self.cfg)
        self.assertEqual(plan.actions, [])


class ResilienceAndCliTests(unittest.TestCase):
    def test_transient_http_502_and_timeout_retried_but_403_not_retried(self) -> None:
        sleeps: list[float] = []
        client = mq.GitHubClient(
            "Xaebia/sexos",
            timeout=5.0,
            max_attempts=3,
            retry_backoff=0.5,
            sleep_fn=sleeps.append,
        )

        # 502 then timeout then success on GraphQL read query
        ok_body = json.dumps({"data": {"repository": {"mergeQueue": None}}})
        seq = [
            _proc(1, "", "gh: HTTP 502 Bad Gateway"),
            subprocess.TimeoutExpired(cmd=["gh"], timeout=5.0),
            _proc(0, ok_body, ""),
        ]

        def fake_run(*_a: object, **_kw: object) -> subprocess.CompletedProcess[str]:
            item = seq.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        with mock.patch("subprocess.run", side_effect=fake_run):
            entries = client.fetch_merge_queue("master")
        self.assertEqual(entries, [])
        self.assertEqual(sleeps, [0.5, 1.0])

        # 403 Resource not accessible by integration must NEVER be retried
        sleeps.clear()
        with mock.patch("subprocess.run", return_value=_proc(1, "", "gh: Resource not accessible by integration")) as m_run:
            with self.assertRaisesRegex(RuntimeError, "Resource not accessible by integration"):
                client.dequeue_pull_request("PR_999")
        self.assertEqual(m_run.call_count, 1)
        self.assertEqual(sleeps, [])

    def test_graphql_uses_single_retry_loop_no_nested_multiplier(self) -> None:
        sleeps: list[float] = []
        client = mq.GitHubClient(
            "Xaebia/sexos",
            timeout=5.0,
            max_attempts=3,
            retry_backoff=0.25,
            sleep_fn=sleeps.append,
        )
        with mock.patch("subprocess.run", return_value=_proc(1, "", "gh: HTTP 502 Bad Gateway")) as m_run:
            with self.assertRaisesRegex(RuntimeError, "HTTP 502"):
                client.graphql("{ viewer { login } }", {}, retry=True)
        # Strictly 3 attempts (NOT 3 * 3 = 9!).
        self.assertEqual(m_run.call_count, 3)
        self.assertEqual(sleeps, [0.25, 0.5])

    def test_flake_history_rejects_non_list_and_invalid_completed_at(self) -> None:
        now = datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = Path(tmpdir) / "flake-state.json"
            for bad_failures in (None, 123, True, "bad", {"a": 1}):
                state_path.write_text(json.dumps({"failures": bad_failures}), encoding="utf-8")
                self.assertEqual(mq.load_flake_history(state_path, now=now, window_hours=24), [])

            # Missing or unparseable completed_at must be dropped in both load and save.
            state_path.write_text(
                json.dumps({
                    "failures": [
                        {"gate_name": "valid", "conclusion": "FAILURE", "pr_number": 1, "completed_at": "2026-12-25T10:00:00Z"},
                        {"gate_name": "missing-ts", "conclusion": "FAILURE", "pr_number": 2},
                        {"gate_name": "empty-ts", "conclusion": "FAILURE", "pr_number": 3, "completed_at": ""},
                        {"gate_name": "garbage-ts", "conclusion": "FAILURE", "pr_number": 4, "completed_at": "not-a-timestamp"},
                    ]
                }),
                encoding="utf-8",
            )
            loaded = mq.load_flake_history(state_path, now=now, window_hours=24)
            self.assertEqual([f.gate_name for f in loaded], ["valid"])

            mq.save_flake_history(
                state_path,
                [
                    mq.CheckRunFailure("valid", "FAILURE", pr_number=1, completed_at="2026-12-25T10:00:00Z"),
                    mq.CheckRunFailure("missing-ts", "FAILURE", pr_number=2, completed_at=""),
                    mq.CheckRunFailure("garbage-ts", "FAILURE", pr_number=3, completed_at="not-a-timestamp"),
                ],
                now=now,
                window_hours=24,
            )
            saved_payload = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual([item["gate_name"] for item in saved_payload["failures"]], ["valid"])

    def test_render_flake_report_markdown_sanitizes_html_comment_and_cells(self) -> None:
        evil_gate = "gate --> <script>\n| pipe"
        rec = mq.FlakeGateRecord(
            gate_name=evil_gate,
            severity="P0",
            quarantine_recommended=True,
            unrelated_pr_count=3,
            failure_count=3,
            merge_group_failure_count=0,
            affected_prs=(1, 2, 3),
            affected_branches=("a", "b", "c"),
            conclusions=("FAILURE",),
            sample_urls=(),
            quarantine_reason="bad\nreason | pipe --> end",
        )
        report = mq.FlakeTelemetryReport(
            repo="Xaebia/sexos",
            base_branch="master",
            quarantine_threshold=3,
            scanned_pr_count=3,
            scanned_mq_run_count=0,
            total_gate_failures=3,
            gates=[rec],
            quarantined_gates=[rec],
            generated_at="2026-12-25T12:00:00Z",
        )
        md = mq.render_flake_report_markdown(report)
        comment_line = next(line for line in md.splitlines() if "mq-guardian:p0-flakes=" in line)
        self.assertTrue(comment_line.startswith("<!-- mq-guardian:p0-flakes="))
        self.assertTrue(comment_line.endswith(" -->"))
        # Inner body between <!-- and --> must not contain unescaped -->
        inner = comment_line[len("<!-- "): -len(" -->")]
        self.assertNotIn("-->", inner)
        table_rows = [line for line in md.splitlines() if line.startswith("| `gate")]
        self.assertEqual(len(table_rows), 2)
        for row in table_rows:
            self.assertNotIn("\n", row)
            self.assertIn("\\|", row)

    def test_invalid_json_and_corrupt_flake_state_handled_safely(self) -> None:
        client = mq.GitHubClient("Xaebia/sexos", max_attempts=1, sleep_fn=lambda _s: None)
        with mock.patch("subprocess.run", return_value=_proc(0, "<html>502</html>", "")):
            with self.assertRaisesRegex(RuntimeError, "Invalid JSON"):
                client.graphql("{ viewer { login } }", {})

        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = Path(tmpdir) / "flake-state.json"
            state_path.write_text(
                json.dumps({
                    "failures": [
                        {"gate_name": "valid-gate", "conclusion": "FAILURE", "pr_number": 42, "completed_at": "2026-12-25T10:00:00Z"},
                        {"gate_name": "bad-pr-bool", "conclusion": "FAILURE", "pr_number": True, "completed_at": "2026-12-25T10:00:00Z"},
                        {"gate_name": "bad-pr-str", "conclusion": "FAILURE", "pr_number": "not-an-int", "completed_at": "2026-12-25T10:00:00Z"},
                        {"gate_name": "", "conclusion": "FAILURE", "pr_number": 99, "completed_at": "2026-12-25T10:00:00Z"},
                        "not-a-dict",
                    ]
                }),
                encoding="utf-8",
            )
            now = datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc)
            loaded = mq.load_flake_history(state_path, now=now, window_hours=24)
            self.assertEqual([f.gate_name for f in loaded], ["valid-gate", "bad-pr-bool", "bad-pr-str"])
            self.assertEqual([f.pr_number for f in loaded], [42, 0, 0])

    def test_execute_plan_and_markdown_table_single_line_errors(self) -> None:
        act = mq.GuardianAction(
            kind="dequeue_poison",
            pr_number=1815,
            pr_id="PR_1815",
            pr_title="fix: foo | bar",
            reason="[UNMERGEABLE] at queue position 1",
            head_oid="deadbeef12345678",
        )
        plan = mq.GuardianPlan(actions=[act], queue_count=1, open_pr_count=1, mq_run_count=0)

        class FailingDequeueClient:
            def dequeue_pull_request(self, _pr_id: str) -> None:
                raise RuntimeError("Command gh api graphql -f query=\nmutation {\n  dequeuePullRequest\n} failed: HTTP 403 | forbidden")

        results = mq.execute_plan(FailingDequeueClient(), plan, apply=True, max_retries=2)
        md = mq.render_markdown_summary(plan, results, mq.GuardianConfig(), apply=True)
        action_rows = [line for line in md.splitlines() if line.startswith("| `dequeue_poison`")]
        self.assertEqual(len(action_rows), 1)
        self.assertNotIn("\n", action_rows[0])
        self.assertIn("\\|", action_rows[0])

    def test_main_dry_run_never_mutates_flake_state_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            state_path = tmp / "flake-state.json"
            report_json = tmp / "report.json"
            report_md = tmp / "report.md"
            initial_state = {
                "schema_version": 1,
                "updated_at": "2026-12-25T10:00:00Z",
                "window_hours": 24,
                "failures": [
                    {
                        "gate_name": "usb_storage_gate",
                        "conclusion": "FAILURE",
                        "pr_number": 500,
                        "head_oid": "111111111111",
                        "pr_branch": "feat/old",
                        "details_url": "https://ci/500",
                        "completed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "source": "pr_head",
                    }
                ],
            }
            state_text = json.dumps(initial_state)
            state_path.write_text(state_text, encoding="utf-8")

            now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            open_pr = _make_pr(
                501,
                head_ref_name="feat/live",
                failed_checks=(mq.CheckRunFailure("usb_storage_gate", "FAILURE", completed_at=now_iso),),
            )

            class FakeClient:
                def __init__(self, _repo: str) -> None:
                    pass

                def fetch_merge_queue(self, _branch: str) -> list[mq.QueueEntry]:
                    return []

                def fetch_open_prs(self) -> list[mq.PullRequest]:
                    return [open_pr]

                def fetch_merge_group_runs(self, limit: int = 50) -> list[mq.WorkflowRun]:
                    return []

                def find_merged_base_branches(self, _cand: set[str], _target: str) -> set[str]:
                    return set()

            buf = io.StringIO()
            with (
                mock.patch.object(mq, "GitHubClient", FakeClient),
                mock.patch("sys.stdout", buf),
            ):
                rc = mq.main([
                    "--dry-run",
                    "--repo", "Xaebia/sexos",
                    "--flake-state-file", str(state_path),
                    "--flake-report-json", str(report_json),
                    "--flake-report-md", str(report_md),
                ])

            self.assertEqual(rc, 0)
            # Dry-run MUST leave flake-state.json completely untouched.
            self.assertEqual(state_path.read_text(encoding="utf-8"), state_text)
            payload = json.loads(report_json.read_text(encoding="utf-8"))
            self.assertEqual(payload["gates"][0]["gate_name"], "usb_storage_gate")
            self.assertEqual(payload["gates"][0]["unrelated_pr_count"], 2)
            self.assertIn("usb_storage_gate", report_md.read_text(encoding="utf-8"))

            # Now --apply updates flake-state.json atomically with both PR #500 and #501.
            with (
                mock.patch.object(mq, "GitHubClient", FakeClient),
                mock.patch("sys.stdout", io.StringIO()),
            ):
                rc_apply = mq.main([
                    "--apply",
                    "--repo", "Xaebia/sexos",
                    "--flake-state-file", str(state_path),
                ])
            self.assertEqual(rc_apply, 0)
            saved = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual({f["pr_number"] for f in saved["failures"]}, {500, 501})


if __name__ == "__main__":
    unittest.main()
