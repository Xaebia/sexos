#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Merge-Queue Guardian: zero-LLM-cost GitHub merge queue self-healer.

Prevents the target branch merge queue from stalling overnight by handling:
  1. [UNMERGEABLE] poison entries in the merge queue (dequeue + comment marker).
  2. Evicted CLEAN PRs dropped by batch eviction or transient flaky check timeout
     (re-enqueue with bounded retry cap tracked via <!-- mq-guardian:retries=N -->).
  3. Stacked PRs whose base branch has already merged into the target branch
     (retarget to target branch and re-arm --auto --squash when CLEAN and non-draft).
  4. Orphaned merge_group workflow runs (in_progress/queued/waiting) whose headSha
     is no longer in any active mergeQueue.entries[].headCommit.oid (cancel to free runners).
  5. Flake telemetry & automatic P0 quarantine reporting: tracks recurring gate
     failures across unrelated PRs (and merge_group runs), deduplicates stacked
     or file-overlapping PR lineages, and emits structured JSON/Markdown P0
     quarantine reports (with optional sliding-window state persistence).

Safety invariants:
  - Pure Python 3 stdlib + `gh` CLI (zero third-party deps, zero LLM cost).
  - Never force-pushes; never merges directly bypassing CI or branch protection.
  - Never touches draft PRs, DIRTY/CONFLICTING PRs (outside poison dequeue),
    PRs with failing PR-head checks, or PRs with M1/M2/hold excluded labels.
  - Never cancels merge_group runs belonging to an active merge queue entry.
  - Defaults to --dry-run unless --apply is explicitly passed.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from typing import Any


RETRY_MARKER_RE = re.compile(r"<!--\s*mq-guardian:retries=(\d+)\s*-->")
DEQUEUED_SHA_RE = re.compile(r"<!--\s*mq-guardian:dequeued-sha=([0-9a-fA-F]{7,40})\s*-->")

DEFAULT_EXCLUDED_LABELS: frozenset[str] = frozenset({
    "do-not-merge",
    "dnm",
    "hold",
    "wip",
    "mq-guardian-ignore",
    "no-auto-merge",
    "no-automerge",
    "m1",
    "m2",
    "m1-m2",
    "m1/m2",
    "apple-m1",
    "apple-m2",
    "milestone:m1",
    "milestone:m2",
})

# Regex matching M1/M2 milestone or hardware-exclusion labels like "m1", "m2", "m1-m2", "m1-only".
EXCLUDED_LABEL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(?:apple[-_ ]?)?m[12](?:[-_/ ]m[12])?(?:[-_ ].*)?$", re.IGNORECASE),
    re.compile(r"^milestone[:/_ -]m[12]\b", re.IGNORECASE),
)

FAILING_ROLLUP_STATES: frozenset[str] = frozenset({"FAILURE", "ERROR"})
FAILING_CHECK_CONCLUSIONS: frozenset[str] = frozenset({
    "FAILURE",
    "TIMED_OUT",
    "STARTUP_FAILURE",
    "ACTION_REQUIRED",
    "ERROR",
})
ACTIVE_RUN_STATUSES: frozenset[str] = frozenset({"in_progress", "queued", "waiting"})
DEFAULT_FLAKE_QUARANTINE_THRESHOLD: int = 3
DEFAULT_FLAKE_WINDOW_HOURS: int = 24


@dataclass(frozen=True)
class CheckRunFailure:
    gate_name: str
    conclusion: str
    pr_number: int = 0
    head_oid: str = ""
    pr_branch: str = ""
    details_url: str = ""
    completed_at: str = ""
    source: str = "pr_head"  # "pr_head" | "merge_group"


@dataclass(frozen=True)
class WorkflowRun:
    database_id: int
    status: str
    head_sha: str
    head_branch: str = ""
    created_at: str = ""
    conclusion: str = ""
    name: str = ""
    url: str = ""
    failed_jobs: tuple[str, ...] = ()


@dataclass(frozen=True)
class TimelineEvent:
    typename: str
    created_at: str
    reason: str = ""
    actor_login: str = ""


@dataclass(frozen=True)
class PullRequest:
    id: str
    number: int
    title: str
    is_draft: bool
    base_ref_name: str
    head_ref_name: str
    head_oid: str
    mergeable: str
    merge_state_status: str
    rollup_state: str | None = None
    in_merge_queue: bool = False
    auto_merge_enabled: bool = False
    labels: tuple[str, ...] = ()
    comments: tuple[str, ...] = ()
    timeline_events: tuple[TimelineEvent, ...] = ()
    failed_checks: tuple[CheckRunFailure, ...] = ()
    changed_files: tuple[str, ...] = ()


@dataclass(frozen=True)
class QueueEntry:
    id: str
    position: int
    state: str
    pull_request: PullRequest
    head_commit_oid: str = ""


@dataclass(frozen=True)
class GuardianConfig:
    repo: str = "Xaebia/sexos"
    base_branch: str = "master"
    max_retries: int = 2
    excluded_labels: frozenset[str] = DEFAULT_EXCLUDED_LABELS
    flake_quarantine_threshold: int = DEFAULT_FLAKE_QUARANTINE_THRESHOLD
    flake_window_hours: int = DEFAULT_FLAKE_WINDOW_HOURS


@dataclass(frozen=True)
class FlakeGateRecord:
    gate_name: str
    severity: str  # "P0" | "P1" | "INFO"
    quarantine_recommended: bool
    unrelated_pr_count: int
    failure_count: int
    merge_group_failure_count: int
    affected_prs: tuple[int, ...]
    affected_branches: tuple[str, ...]
    conclusions: tuple[str, ...]
    sample_urls: tuple[str, ...]
    quarantine_reason: str


@dataclass
class FlakeTelemetryReport:
    repo: str
    base_branch: str
    quarantine_threshold: int
    scanned_pr_count: int
    scanned_mq_run_count: int
    total_gate_failures: int
    gates: list[FlakeGateRecord] = field(default_factory=list)
    quarantined_gates: list[FlakeGateRecord] = field(default_factory=list)
    generated_at: str = ""


@dataclass(frozen=True)
class GuardianAction:
    kind: str  # "dequeue_poison" | "reenqueue_evicted" | "retarget_stacked" | "cancel_orphaned_mq_run"
    pr_number: int
    pr_id: str
    pr_title: str
    reason: str
    head_oid: str = ""
    next_retry_count: int = 0
    arm_auto_merge: bool = False
    target_base: str = "master"
    run_id: int = 0


@dataclass(frozen=True)
class SkippedItem:
    pr_number: int
    rule: str
    reason: str


@dataclass
class GuardianPlan:
    actions: list[GuardianAction] = field(default_factory=list)
    skipped: list[SkippedItem] = field(default_factory=list)
    queue_count: int = 0
    open_pr_count: int = 0
    mq_run_count: int = 0
    flake_report: FlakeTelemetryReport | None = None


@dataclass(frozen=True)
class ActionResult:
    action: GuardianAction
    status: str  # "dry-run" | "applied" | "error"
    detail: str = ""


def has_excluded_label(
    labels: tuple[str, ...] | list[str],
    excluded: frozenset[str] = DEFAULT_EXCLUDED_LABELS,
) -> str | None:
    """Return the first matching excluded label name, or None."""
    excluded_lower = {lbl.strip().lower() for lbl in excluded}
    for raw in labels:
        norm = raw.strip().lower()
        if norm in excluded_lower:
            return raw
        for pat in EXCLUDED_LABEL_PATTERNS:
            if pat.match(norm):
                return raw
    return None


def parse_retry_count(comments: tuple[str, ...] | list[str]) -> int:
    """Return the highest retry count recorded in PR comment markers."""
    highest = 0
    for body in comments:
        for match in RETRY_MARKER_RE.finditer(body):
            highest = max(highest, int(match.group(1)))
    return highest


def has_dequeued_sha_marker(
    comments: tuple[str, ...] | list[str],
    head_oid: str,
) -> bool:
    """Return True if mq-guardian already dequeued this exact head SHA as poison."""
    if not head_oid:
        return False
    target = head_oid.lower()
    for body in comments:
        for match in DEQUEUED_SHA_RE.finditer(body):
            found = match.group(1).lower()
            if target.startswith(found) or found.startswith(target):
                return True
    return False


def latest_queue_eviction(events: tuple[TimelineEvent, ...] | list[TimelineEvent]) -> TimelineEvent | None:
    """Return the latest RemovedFromMergeQueueEvent if it is the most recent MQ event
    and was NOT a manual removal by a human."""
    mq_events = [
        ev for ev in events
        if ev.typename in ("RemovedFromMergeQueueEvent", "AddedToMergeQueueEvent")
    ]
    if not mq_events:
        return None
    mq_events.sort(key=lambda e: e.created_at)
    last = mq_events[-1]
    if last.typename != "RemovedFromMergeQueueEvent":
        return None
    if last.reason.strip().lower() == "manual":
        return None
    return last


def is_clean_for_merge(pr: PullRequest) -> bool:
    """Return True iff the PR is CLEAN, MERGEABLE, and has no failing head rollup."""
    if pr.is_draft:
        return False
    if pr.merge_state_status != "CLEAN":
        return False
    if pr.mergeable != "MERGEABLE":
        return False
    if pr.rollup_state and pr.rollup_state.upper() in FAILING_ROLLUP_STATES:
        return False
    return True


def is_dirty_or_conflicting(pr: PullRequest) -> bool:
    """Return True if the PR has merge conflicts."""
    return pr.merge_state_status == "DIRTY" or pr.mergeable == "CONFLICTING"


# ---------------------------------------------------------------------------
# Flake Telemetry & Automatic P0 Quarantine Reporting
# ---------------------------------------------------------------------------

def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _format_iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso_utc(raw: str) -> datetime | None:
    if not raw:
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def parse_check_contexts(
    commit_node: dict[str, Any],
    pr_number: int,
    head_oid: str,
    pr_branch: str,
) -> tuple[CheckRunFailure, ...]:
    """Extract failing CI gate contexts from a GraphQL commit statusCheckRollup node."""
    rollup = (commit_node or {}).get("statusCheckRollup") or {}
    contexts = (rollup.get("contexts") or {}).get("nodes") or []
    failures: list[CheckRunFailure] = []
    for ctx in contexts:
        if not isinstance(ctx, dict):
            continue
        typename = ctx.get("__typename", "")
        if typename == "CheckRun":
            conclusion = (ctx.get("conclusion") or "").strip().upper()
            name = (ctx.get("name") or "").strip()
            if name and conclusion in FAILING_CHECK_CONCLUSIONS:
                failures.append(CheckRunFailure(
                    gate_name=name,
                    conclusion=conclusion,
                    pr_number=pr_number,
                    head_oid=head_oid,
                    pr_branch=pr_branch,
                    details_url=(ctx.get("detailsUrl") or "").strip(),
                    completed_at=(ctx.get("completedAt") or "").strip(),
                    source="pr_head",
                ))
        elif typename == "StatusContext":
            state = (ctx.get("state") or "").strip().upper()
            name = (ctx.get("context") or "").strip()
            if name and state in FAILING_ROLLUP_STATES:
                failures.append(CheckRunFailure(
                    gate_name=name,
                    conclusion=state,
                    pr_number=pr_number,
                    head_oid=head_oid,
                    pr_branch=pr_branch,
                    details_url=(ctx.get("targetUrl") or "").strip(),
                    completed_at=(ctx.get("createdAt") or "").strip(),
                    source="pr_head",
                ))
    return tuple(failures)


def _count_unrelated_pr_lineages(prs: list[PullRequest]) -> int:
    """Count distinct unrelated PR lineages via connected components.

    Two PRs belong to the same lineage (not independent) if they share the same
    head SHA, are stacked on each other's branches, or both declare changed files
    with at least one overlapping path.
    """
    n = len(prs)
    if n <= 1:
        return n
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    file_sets = [set(pr.changed_files) for pr in prs]
    for i in range(n):
        pi = prs[i]
        for j in range(i + 1, n):
            pj = prs[j]
            same_sha = bool(pi.head_oid and pj.head_oid and pi.head_oid.lower() == pj.head_oid.lower())
            stacked = bool(
                (pi.base_ref_name and pi.base_ref_name == pj.head_ref_name)
                or (pj.base_ref_name and pj.base_ref_name == pi.head_ref_name)
            )
            overlapping_files = bool(file_sets[i] and file_sets[j] and (file_sets[i] & file_sets[j]))
            if same_sha or stacked or overlapping_files:
                union(i, j)

    return len({find(i) for i in range(n)})


def collect_gate_failures(
    open_prs: list[PullRequest],
    mq_runs: list[WorkflowRun] | None = None,
    historical_failures: list[CheckRunFailure] | None = None,
) -> list[CheckRunFailure]:
    """Merge and deduplicate failing gate observations from PR heads, merge_group runs, and history."""
    seen: set[tuple[str, int, str, str, str]] = set()
    merged: list[CheckRunFailure] = []

    def add(item: CheckRunFailure) -> None:
        gate = item.gate_name.strip()
        concl = item.conclusion.strip().upper()
        if not gate or concl not in FAILING_CHECK_CONCLUSIONS:
            return
        key = (gate, item.pr_number, item.head_oid.lower(), concl, item.source)
        if key in seen:
            return
        seen.add(key)
        merged.append(CheckRunFailure(
            gate_name=gate,
            conclusion=concl,
            pr_number=item.pr_number,
            head_oid=item.head_oid,
            pr_branch=item.pr_branch,
            details_url=item.details_url,
            completed_at=item.completed_at,
            source=item.source,
        ))

    for hist in historical_failures or []:
        add(hist)

    for pr in open_prs:
        if pr.is_draft:
            continue
        for chk in pr.failed_checks:
            add(CheckRunFailure(
                gate_name=chk.gate_name,
                conclusion=chk.conclusion,
                pr_number=chk.pr_number or pr.number,
                head_oid=chk.head_oid or pr.head_oid,
                pr_branch=chk.pr_branch or pr.head_ref_name,
                details_url=chk.details_url,
                completed_at=chk.completed_at,
                source=chk.source or "pr_head",
            ))

    for run in mq_runs or []:
        concl = run.conclusion.strip().upper()
        if concl not in FAILING_CHECK_CONCLUSIONS:
            continue
        gate_names = list(run.failed_jobs) if run.failed_jobs else ([run.name] if run.name else [])
        for gate_name in gate_names:
            add(CheckRunFailure(
                gate_name=gate_name,
                conclusion=concl,
                pr_number=0,
                head_oid=run.head_sha,
                pr_branch=run.head_branch,
                details_url=run.url,
                completed_at=run.created_at,
                source="merge_group",
            ))

    return merged


def load_flake_history(
    path: Path,
    now: datetime | None = None,
    window_hours: int = DEFAULT_FLAKE_WINDOW_HOURS,
) -> list[CheckRunFailure]:
    """Load persisted gate failures within the sliding telemetry window."""
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    cutoff = (now or _utc_now()) - timedelta(hours=max(1, window_hours))
    items = payload.get("failures", []) if isinstance(payload, dict) else []
    loaded: list[CheckRunFailure] = []
    for raw in items:
        if not isinstance(raw, dict):
            continue
        completed_at = str(raw.get("completed_at") or "")
        ts = _parse_iso_utc(completed_at)
        if ts is not None and ts < cutoff:
            continue
        loaded.append(CheckRunFailure(
            gate_name=str(raw.get("gate_name") or ""),
            conclusion=str(raw.get("conclusion") or ""),
            pr_number=int(raw.get("pr_number") or 0),
            head_oid=str(raw.get("head_oid") or ""),
            pr_branch=str(raw.get("pr_branch") or ""),
            details_url=str(raw.get("details_url") or ""),
            completed_at=completed_at,
            source=str(raw.get("source") or "pr_head"),
        ))
    return loaded


def save_flake_history(
    path: Path,
    failures: list[CheckRunFailure],
    now: datetime | None = None,
    window_hours: int = DEFAULT_FLAKE_WINDOW_HOURS,
) -> None:
    """Persist deduplicated gate failures within the sliding telemetry window."""
    ref_now = now or _utc_now()
    cutoff = ref_now - timedelta(hours=max(1, window_hours))
    kept: list[dict[str, Any]] = []
    for item in failures:
        ts = _parse_iso_utc(item.completed_at)
        if ts is not None and ts < cutoff:
            continue
        kept.append({
            "gate_name": item.gate_name,
            "conclusion": item.conclusion,
            "pr_number": item.pr_number,
            "head_oid": item.head_oid,
            "pr_branch": item.pr_branch,
            "details_url": item.details_url,
            "completed_at": item.completed_at or _format_iso_utc(ref_now),
            "source": item.source,
        })
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "updated_at": _format_iso_utc(ref_now),
        "window_hours": window_hours,
        "failures": kept,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def analyze_flake_telemetry(
    open_prs: list[PullRequest],
    config: GuardianConfig,
    mq_runs: list[WorkflowRun] | None = None,
    historical_failures: list[CheckRunFailure] | None = None,
    generated_at: str | None = None,
) -> FlakeTelemetryReport:
    """Detect recurring gate failures across unrelated PRs and recommend P0 quarantine."""
    threshold = max(2, config.flake_quarantine_threshold)
    runs_list = mq_runs or []
    failures = collect_gate_failures(open_prs, runs_list, historical_failures)

    pr_by_number: dict[int, PullRequest] = {pr.number: pr for pr in open_prs}
    by_gate: dict[str, list[CheckRunFailure]] = {}
    for item in failures:
        by_gate.setdefault(item.gate_name, []).append(item)

    records: list[FlakeGateRecord] = []
    for gate_name, gate_failures in by_gate.items():
        pr_map: dict[int, PullRequest] = {}
        mq_fail_count = 0
        branches: set[str] = set()
        conclusions: set[str] = set()
        urls: list[str] = []

        for obs in gate_failures:
            conclusions.add(obs.conclusion)
            if obs.details_url and obs.details_url not in urls and len(urls) < 5:
                urls.append(obs.details_url)
            if obs.source == "merge_group" or obs.pr_number <= 0:
                mq_fail_count += 1
                continue
            existing = pr_by_number.get(obs.pr_number)
            if existing is not None:
                if existing.is_draft:
                    continue
                pr_map[obs.pr_number] = existing
                if existing.head_ref_name:
                    branches.add(existing.head_ref_name)
            else:
                # Historical failure from a PR no longer open.
                pr_map[obs.pr_number] = PullRequest(
                    id=f"PR_{obs.pr_number}",
                    number=obs.pr_number,
                    title="",
                    is_draft=False,
                    base_ref_name=config.base_branch,
                    head_ref_name=obs.pr_branch or f"pr-{obs.pr_number}",
                    head_oid=obs.head_oid,
                    mergeable="UNKNOWN",
                    merge_state_status="UNKNOWN",
                )
                if obs.pr_branch:
                    branches.add(obs.pr_branch)

        affected_prs = tuple(sorted(pr_map.keys()))
        unrelated_count = _count_unrelated_pr_lineages([pr_map[num] for num in affected_prs])
        total_failures = len(gate_failures)
        quarantine = unrelated_count >= threshold

        if quarantine:
            severity = "P0"
            pr_list_str = ", ".join(f"#{n}" for n in affected_prs)
            reason = (
                f"Recurring failure across {unrelated_count} unrelated PRs ({pr_list_str}); "
                f"meets/exceeds P0 quarantine threshold ({threshold})"
            )
        elif unrelated_count >= max(2, threshold - 1) or (unrelated_count >= 1 and total_failures >= threshold):
            severity = "P1"
            reason = (
                f"Elevated failure watch ({unrelated_count} unrelated PR lineage(s), "
                f"{total_failures} total failure(s); quarantine threshold={threshold})"
            )
        else:
            severity = "INFO"
            reason = f"Isolated failure ({unrelated_count} PR lineage(s), {total_failures} total failure(s))"

        records.append(FlakeGateRecord(
            gate_name=gate_name,
            severity=severity,
            quarantine_recommended=quarantine,
            unrelated_pr_count=unrelated_count,
            failure_count=total_failures,
            merge_group_failure_count=mq_fail_count,
            affected_prs=affected_prs,
            affected_branches=tuple(sorted(branches)),
            conclusions=tuple(sorted(conclusions)),
            sample_urls=tuple(urls),
            quarantine_reason=reason,
        ))

    severity_rank = {"P0": 0, "P1": 1, "INFO": 2}
    records.sort(key=lambda r: (
        not r.quarantine_recommended,
        severity_rank.get(r.severity, 9),
        -r.unrelated_pr_count,
        -r.failure_count,
        r.gate_name,
    ))
    quarantined = [r for r in records if r.quarantine_recommended]
    return FlakeTelemetryReport(
        repo=config.repo,
        base_branch=config.base_branch,
        quarantine_threshold=threshold,
        scanned_pr_count=len(open_prs),
        scanned_mq_run_count=len(runs_list),
        total_gate_failures=len(failures),
        gates=records,
        quarantined_gates=quarantined,
        generated_at=generated_at or _format_iso_utc(_utc_now()),
    )


def flake_report_to_dict(report: FlakeTelemetryReport) -> dict[str, Any]:
    """Serialize FlakeTelemetryReport into a deterministic JSON-ready dict."""
    def _rec(r: FlakeGateRecord) -> dict[str, Any]:
        return {
            "gate_name": r.gate_name,
            "severity": r.severity,
            "quarantine_recommended": r.quarantine_recommended,
            "unrelated_pr_count": r.unrelated_pr_count,
            "failure_count": r.failure_count,
            "merge_group_failure_count": r.merge_group_failure_count,
            "affected_prs": list(r.affected_prs),
            "affected_branches": list(r.affected_branches),
            "conclusions": list(r.conclusions),
            "sample_urls": list(r.sample_urls),
            "quarantine_reason": r.quarantine_reason,
        }

    return {
        "schema_version": 1,
        "repo": report.repo,
        "base_branch": report.base_branch,
        "generated_at": report.generated_at,
        "quarantine_threshold": report.quarantine_threshold,
        "scanned_pr_count": report.scanned_pr_count,
        "scanned_mq_run_count": report.scanned_mq_run_count,
        "total_gate_failures": report.total_gate_failures,
        "p0_quarantine_count": len(report.quarantined_gates),
        "quarantined_gates": [_rec(r) for r in report.quarantined_gates],
        "gates": [_rec(r) for r in report.gates],
    }


def render_flake_report_json(report: FlakeTelemetryReport) -> str:
    """Render structured JSON P0 flake telemetry report."""
    return json.dumps(flake_report_to_dict(report), indent=2, sort_keys=True) + "\n"


def render_flake_report_markdown(report: FlakeTelemetryReport) -> str:
    """Render structured Markdown P0 flake quarantine report."""
    lines = [
        "### Flake Telemetry & Quarantine Report",
        "",
        f"- **Threshold (unrelated PRs for P0 quarantine):** {report.quarantine_threshold}",
        f"- **Gate failures observed:** {report.total_gate_failures}",
        f"- **P0 quarantine candidates:** {len(report.quarantined_gates)}",
        "",
    ]

    if report.quarantined_gates:
        names = ",".join(r.gate_name for r in report.quarantined_gates)
        lines.extend([
            f"<!-- mq-guardian:p0-flakes={names} -->",
            "#### P0 Quarantine Alerts",
            "",
            "| Gate | Severity | Unrelated PRs | Total Failures | Affected PRs | Conclusions | Quarantine Recommendation |",
            "|------|----------|---------------|----------------|--------------|-------------|---------------------------|",
        ])
        for rec in report.quarantined_gates:
            gate_safe = rec.gate_name.replace("|", "\\|")
            prs_cell = ", ".join(f"`#{n}`" for n in rec.affected_prs) or "-"
            concl_cell = ", ".join(rec.conclusions) or "-"
            reason_safe = rec.quarantine_reason.replace("|", "\\|")
            lines.append(
                f"| `{gate_safe}` | **{rec.severity}** | {rec.unrelated_pr_count} | "
                f"{rec.failure_count} | {prs_cell} | {concl_cell} | {reason_safe} |"
            )
        lines.append("")

    if report.gates:
        lines.extend([
            "#### Observed Gate Failures",
            "",
            "| Gate | Severity | Quarantine | Unrelated PRs | Failures (MQ) | Affected PRs |",
            "|------|----------|------------|---------------|---------------|--------------|",
        ])
        for rec in report.gates:
            gate_safe = rec.gate_name.replace("|", "\\|")
            prs_cell = ", ".join(f"`#{n}`" for n in rec.affected_prs) or "-"
            q_cell = "YES (P0)" if rec.quarantine_recommended else "no"
            lines.append(
                f"| `{gate_safe}` | `{rec.severity}` | {q_cell} | {rec.unrelated_pr_count} | "
                f"{rec.failure_count} ({rec.merge_group_failure_count}) | {prs_cell} |"
            )
        lines.append("")
    else:
        lines.extend([
            "No recurring gate failures detected.",
            "",
        ])

    return "\n".join(lines)


def plan_actions(
    queue_entries: list[QueueEntry],
    open_prs: list[PullRequest],
    merged_base_branches: set[str],
    config: GuardianConfig,
    mq_runs: list[WorkflowRun] | None = None,
    historical_failures: list[CheckRunFailure] | None = None,
) -> GuardianPlan:
    """Pure decision engine: compute all safe guardian actions and flake telemetry from repo state."""
    runs_list = mq_runs or []
    plan = GuardianPlan(
        queue_count=len(queue_entries),
        open_pr_count=len(open_prs),
        mq_run_count=len(runs_list),
        flake_report=analyze_flake_telemetry(
            open_prs,
            config,
            mq_runs=runs_list,
            historical_failures=historical_failures,
        ),
    )

    sorted_queue = sorted(queue_entries, key=lambda e: e.position)
    dequeued_pr_numbers: set[int] = set()

    # ------------------------------------------------------------------
    # Rule 1: Dequeue [UNMERGEABLE] poison entries from the merge queue
    # ------------------------------------------------------------------
    for idx, entry in enumerate(sorted_queue):
        if entry.state != "UNMERGEABLE":
            continue
        pr = entry.pull_request
        if pr.is_draft:
            plan.skipped.append(SkippedItem(pr.number, "poison", "draft PR"))
            continue
        excl = has_excluded_label(pr.labels, config.excluded_labels)
        if excl is not None:
            plan.skipped.append(SkippedItem(pr.number, "poison", f"excluded label `{excl}`"))
            continue

        behind_healthy = sum(
            1 for other in sorted_queue[idx + 1:]
            if other.state != "UNMERGEABLE"
        )
        if behind_healthy > 0:
            reason = (
                f"[UNMERGEABLE] at queue position {entry.position}, "
                f"blocking {behind_healthy} healthy PR(s) behind it"
            )
        else:
            reason = f"[UNMERGEABLE] at queue position {entry.position}"

        plan.actions.append(GuardianAction(
            kind="dequeue_poison",
            pr_number=pr.number,
            pr_id=pr.id,
            pr_title=pr.title,
            reason=reason,
            head_oid=pr.head_oid,
            target_base=config.base_branch,
        ))
        dequeued_pr_numbers.add(pr.number)

    # Index open PR head branches so stacked PRs wait if their parent is still open.
    open_head_branches = {pr.head_ref_name for pr in open_prs}

    # ------------------------------------------------------------------
    # Rule 2: Re-enqueue evicted CLEAN PRs targeting base_branch
    # Rule 3: Retarget stacked PRs whose base branch merged into base_branch
    # ------------------------------------------------------------------
    for pr in sorted(open_prs, key=lambda p: p.number):
        if pr.number in dequeued_pr_numbers:
            continue

        # Rule 2: Evicted CLEAN PRs targeting base_branch
        if pr.base_ref_name == config.base_branch and not pr.in_merge_queue:
            eviction = latest_queue_eviction(pr.timeline_events)
            if eviction is None:
                continue

            if pr.is_draft:
                plan.skipped.append(SkippedItem(pr.number, "evicted", "draft PR"))
                continue
            excl = has_excluded_label(pr.labels, config.excluded_labels)
            if excl is not None:
                plan.skipped.append(SkippedItem(pr.number, "evicted", f"excluded label `{excl}`"))
                continue
            if is_dirty_or_conflicting(pr):
                plan.skipped.append(
                    SkippedItem(pr.number, "evicted", f"conflicting ({pr.merge_state_status}/{pr.mergeable})")
                )
                continue
            if not is_clean_for_merge(pr):
                plan.skipped.append(
                    SkippedItem(
                        pr.number,
                        "evicted",
                        f"not CLEAN (state={pr.merge_state_status}, mergeable={pr.mergeable}, rollup={pr.rollup_state})",
                    )
                )
                continue
            if has_dequeued_sha_marker(pr.comments, pr.head_oid):
                plan.skipped.append(
                    SkippedItem(pr.number, "evicted", f"previously dequeued as poison on SHA {pr.head_oid[:8]}")
                )
                continue

            retries = parse_retry_count(pr.comments)
            if retries >= config.max_retries:
                plan.skipped.append(
                    SkippedItem(pr.number, "evicted", f"retry cap reached ({retries}/{config.max_retries})")
                )
                continue

            evict_reason = eviction.reason or "evicted"
            plan.actions.append(GuardianAction(
                kind="reenqueue_evicted",
                pr_number=pr.number,
                pr_id=pr.id,
                pr_title=pr.title,
                reason=(
                    f"CLEAN PR evicted from merge queue (reason={evict_reason}); "
                    f"auto-retry {retries + 1}/{config.max_retries}"
                ),
                head_oid=pr.head_oid,
                next_retry_count=retries + 1,
                target_base=config.base_branch,
            ))
            continue

        # Rule 3: Stacked PRs whose base branch has already merged into base_branch
        if pr.base_ref_name != config.base_branch:
            if pr.base_ref_name in open_head_branches:
                continue
            if pr.base_ref_name not in merged_base_branches:
                continue

            if pr.is_draft:
                plan.skipped.append(
                    SkippedItem(pr.number, "stacked", f"draft PR (base `{pr.base_ref_name}` merged)")
                )
                continue
            excl = has_excluded_label(pr.labels, config.excluded_labels)
            if excl is not None:
                plan.skipped.append(
                    SkippedItem(pr.number, "stacked", f"excluded label `{excl}` (base `{pr.base_ref_name}` merged)")
                )
                continue
            if is_dirty_or_conflicting(pr):
                plan.skipped.append(
                    SkippedItem(
                        pr.number,
                        "stacked",
                        f"DIRTY/CONFLICTING (base `{pr.base_ref_name}` merged; needs manual rebase)",
                    )
                )
                continue

            arm_auto = is_clean_for_merge(pr)
            if arm_auto:
                reason = (
                    f"base branch `{pr.base_ref_name}` merged into `{config.base_branch}`; "
                    f"retarget to `{config.base_branch}` and arm `--auto --squash` (CLEAN)"
                )
            else:
                reason = (
                    f"base branch `{pr.base_ref_name}` merged into `{config.base_branch}`; "
                    f"retarget to `{config.base_branch}` (not CLEAN: {pr.merge_state_status}, skipping auto-merge)"
                )

            plan.actions.append(GuardianAction(
                kind="retarget_stacked",
                pr_number=pr.number,
                pr_id=pr.id,
                pr_title=pr.title,
                reason=reason,
                head_oid=pr.head_oid,
                arm_auto_merge=arm_auto,
                target_base=config.base_branch,
            ))

    # ------------------------------------------------------------------
    # Rule 4: Cancel orphaned merge_group workflow runs not in active MQ
    # ------------------------------------------------------------------
    active_mq_shas = {
        entry.head_commit_oid.lower()
        for entry in sorted_queue
        if entry.head_commit_oid
    }
    branch_queue_prefix = f"gh-readonly-queue/{config.base_branch}/"
    for run in sorted(runs_list, key=lambda r: r.database_id):
        if run.status.strip().lower() not in ACTIVE_RUN_STATUSES:
            continue
        if (
            run.head_branch.startswith("gh-readonly-queue/")
            and not run.head_branch.startswith(branch_queue_prefix)
        ):
            continue
        if run.head_sha and run.head_sha.lower() in active_mq_shas:
            continue
        sha_short = run.head_sha[:12] if run.head_sha else "unknown"
        plan.actions.append(GuardianAction(
            kind="cancel_orphaned_mq_run",
            pr_number=0,
            pr_id="",
            pr_title=run.head_branch or f"merge_group run {run.database_id}",
            reason=(
                f"orphaned merge_group run (status={run.status}, sha={sha_short}) "
                f"not in active `{config.base_branch}` merge queue"
            ),
            head_oid=run.head_sha,
            target_base=config.base_branch,
            run_id=run.database_id,
        ))

    return plan


# ---------------------------------------------------------------------------
# GitHub CLI / GraphQL Client
# ---------------------------------------------------------------------------

MERGE_QUEUE_QUERY = """
query($owner: String!, $name: String!, $branch: String!) {
  repository(owner: $owner, name: $name) {
    mergeQueue(branch: $branch) {
      id
      entries(first: 100) {
        nodes {
          id
          position
          state
          headCommit { oid }
          pullRequest {
            id
            number
            title
            isDraft
            baseRefName
            headRefName
            headRefOid
            mergeable
            mergeStateStatus
            labels(first: 20) { nodes { name } }
          }
        }
      }
    }
  }
}
"""

OPEN_PRS_QUERY = """
query($owner: String!, $name: String!, $cursor: String) {
  repository(owner: $owner, name: $name) {
    pullRequests(states: OPEN, first: 50, after: $cursor, orderBy: {field: UPDATED_AT, direction: DESC}) {
      pageInfo { hasNextPage endCursor }
      nodes {
        id
        number
        title
        isDraft
        baseRefName
        headRefName
        headRefOid
        mergeable
        mergeStateStatus
        autoMergeRequest { mergeMethod }
        mergeQueueEntry { id }
        labels(first: 20) { nodes { name } }
        comments(last: 20) { nodes { body } }
        commits(last: 1) {
          nodes {
            commit {
              oid
              statusCheckRollup {
                state
                contexts(first: 50) {
                  nodes {
                    __typename
                    ... on CheckRun {
                      name
                      conclusion
                      status
                      detailsUrl
                      completedAt
                    }
                    ... on StatusContext {
                      context
                      state
                      targetUrl
                      createdAt
                    }
                  }
                }
              }
            }
          }
        }
        timelineItems(last: 10, itemTypes: [REMOVED_FROM_MERGE_QUEUE_EVENT, ADDED_TO_MERGE_QUEUE_EVENT]) {
          nodes {
            __typename
            ... on RemovedFromMergeQueueEvent {
              createdAt
              reason
              actor { login }
            }
            ... on AddedToMergeQueueEvent {
              createdAt
            }
          }
        }
      }
    }
  }
}
"""

DEQUEUE_MUTATION = """
mutation($prId: ID!) {
  dequeuePullRequest(input: {id: $prId}) {
    mergeQueueEntry { id }
  }
}
"""

ENQUEUE_MUTATION = """
mutation($prId: ID!, $expectedHeadOid: GitObjectID!) {
  enqueuePullRequest(input: {pullRequestId: $prId, expectedHeadOid: $expectedHeadOid}) {
    mergeQueueEntry { id position state }
  }
}
"""


class GitHubClient:
    """Thin wrapper around the `gh` CLI."""

    def __init__(self, repo: str) -> None:
        if "/" not in repo:
            raise ValueError(f"Expected OWNER/NAME for --repo, got: {repo!r}")
        self.repo = repo
        self.owner, self.name = repo.split("/", 1)

    def _run_gh(self, args: list[str]) -> str:
        cmd = ["gh", *args]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()
            raise RuntimeError(f"Command {' '.join(cmd)} failed (exit {proc.returncode}): {err}")
        return proc.stdout

    def graphql(self, query: str, variables: dict[str, Any]) -> dict[str, Any]:
        args = ["api", "graphql", "-f", f"query={query}"]
        for key, val in variables.items():
            if val is None:
                continue
            args.extend(["-f", f"{key}={val}"])
        raw = self._run_gh(args)
        payload = json.loads(raw)
        if payload.get("errors"):
            raise RuntimeError(f"GraphQL errors: {payload['errors']}")
        return payload["data"]

    def fetch_merge_queue(self, branch: str) -> list[QueueEntry]:
        data = self.graphql(
            MERGE_QUEUE_QUERY,
            {"owner": self.owner, "name": self.name, "branch": branch},
        )
        mq = data["repository"].get("mergeQueue")
        if not mq:
            return []
        entries: list[QueueEntry] = []
        for node in mq["entries"]["nodes"]:
            pr_node = node.get("pullRequest")
            if not pr_node:
                continue
            pr = PullRequest(
                id=pr_node["id"],
                number=pr_node["number"],
                title=pr_node["title"],
                is_draft=bool(pr_node["isDraft"]),
                base_ref_name=pr_node["baseRefName"],
                head_ref_name=pr_node["headRefName"],
                head_oid=pr_node.get("headRefOid") or "",
                mergeable=pr_node.get("mergeable") or "UNKNOWN",
                merge_state_status=pr_node.get("mergeStateStatus") or "UNKNOWN",
                in_merge_queue=True,
                labels=tuple(l["name"] for l in pr_node.get("labels", {}).get("nodes", [])),
            )
            head_commit = node.get("headCommit") or {}
            entries.append(QueueEntry(
                id=node["id"],
                position=int(node["position"]),
                state=node["state"],
                pull_request=pr,
                head_commit_oid=head_commit.get("oid") or "",
            ))
        return entries

    def fetch_open_prs(self) -> list[PullRequest]:
        prs: list[PullRequest] = []
        cursor: str | None = None
        while True:
            data = self.graphql(
                OPEN_PRS_QUERY,
                {"owner": self.owner, "name": self.name, "cursor": cursor},
            )
            conn = data["repository"]["pullRequests"]
            for node in conn["nodes"]:
                rollup_state: str | None = None
                failed_checks: tuple[CheckRunFailure, ...] = ()
                commit_nodes = node.get("commits", {}).get("nodes", [])
                if commit_nodes:
                    commit_obj = commit_nodes[0].get("commit") or {}
                    rollup = commit_obj.get("statusCheckRollup")
                    if rollup:
                        rollup_state = rollup.get("state")
                    failed_checks = parse_check_contexts(
                        commit_obj,
                        pr_number=node["number"],
                        head_oid=node.get("headRefOid") or commit_obj.get("oid") or "",
                        pr_branch=node["headRefName"],
                    )

                tl_events: list[TimelineEvent] = []
                for ev in node.get("timelineItems", {}).get("nodes", []):
                    if not ev:
                        continue
                    actor = ev.get("actor") or {}
                    tl_events.append(TimelineEvent(
                        typename=ev.get("__typename", ""),
                        created_at=ev.get("createdAt", ""),
                        reason=ev.get("reason") or "",
                        actor_login=actor.get("login") or "",
                    ))

                prs.append(PullRequest(
                    id=node["id"],
                    number=node["number"],
                    title=node["title"],
                    is_draft=bool(node["isDraft"]),
                    base_ref_name=node["baseRefName"],
                    head_ref_name=node["headRefName"],
                    head_oid=node.get("headRefOid") or "",
                    mergeable=node.get("mergeable") or "UNKNOWN",
                    merge_state_status=node.get("mergeStateStatus") or "UNKNOWN",
                    rollup_state=rollup_state,
                    in_merge_queue=node.get("mergeQueueEntry") is not None,
                    auto_merge_enabled=node.get("autoMergeRequest") is not None,
                    labels=tuple(l["name"] for l in node.get("labels", {}).get("nodes", [])),
                    comments=tuple(c["body"] for c in node.get("comments", {}).get("nodes", []) if c.get("body")),
                    timeline_events=tuple(tl_events),
                    failed_checks=failed_checks,
                ))

            page_info = conn["pageInfo"]
            if not page_info.get("hasNextPage"):
                break
            cursor = page_info.get("endCursor")
        return prs

    def find_merged_base_branches(self, candidate_branches: set[str], target_branch: str) -> set[str]:
        """Check in batched GraphQL queries which candidate branches already have a MERGED PR into target_branch."""
        if not candidate_branches:
            return set()
        merged: set[str] = set()
        branch_list = sorted(candidate_branches)
        # Batch 25 aliases per GraphQL query to stay compact and fast.
        chunk_size = 25
        for start in range(0, len(branch_list), chunk_size):
            chunk = branch_list[start:start + chunk_size]
            alias_lines = []
            variables: dict[str, Any] = {
                "owner": self.owner,
                "name": self.name,
                "target": target_branch,
            }
            var_decls = ["$owner: String!", "$name: String!", "$target: String!"]
            for idx, br in enumerate(chunk):
                var_name = f"b{idx}"
                var_decls.append(f"${var_name}: String!")
                variables[var_name] = br
                alias_lines.append(
                    f'  {var_name}: pullRequests(headRefName: ${var_name}, baseRefName: $target, states: MERGED, first: 1) {{ nodes {{ number }} }}'
                )
            query = (
                f"query({', '.join(var_decls)}) {{\n"
                f"  repository(owner: $owner, name: $name) {{\n"
                + "\n".join(alias_lines)
                + "\n  }\n}"
            )
            data = self.graphql(query, variables)
            repo_data = data["repository"]
            for idx, br in enumerate(chunk):
                nodes = repo_data.get(f"b{idx}", {}).get("nodes", [])
                if nodes:
                    merged.add(br)
        return merged

    def dequeue_pull_request(self, pr_id: str) -> None:
        self.graphql(DEQUEUE_MUTATION, {"prId": pr_id})

    def enqueue_pull_request(self, pr_id: str, expected_head_oid: str) -> None:
        self.graphql(
            ENQUEUE_MUTATION,
            {"prId": pr_id, "expectedHeadOid": expected_head_oid},
        )

    def retarget_pull_request(self, pr_number: int, target_base: str) -> None:
        self._run_gh([
            "pr", "edit", str(pr_number),
            "--repo", self.repo,
            "--base", target_base,
        ])

    def arm_auto_squash(self, pr_number: int) -> None:
        self._run_gh([
            "pr", "merge", str(pr_number),
            "--repo", self.repo,
            "--auto", "--squash",
        ])

    def comment_on_pr(self, pr_number: int, body: str) -> None:
        self._run_gh([
            "pr", "comment", str(pr_number),
            "--repo", self.repo,
            "--body", body,
        ])

    def fetch_merge_group_runs(self, limit: int = 50) -> list[WorkflowRun]:
        raw = self._run_gh([
            "run", "list",
            "--repo", self.repo,
            "--event", "merge_group",
            "--limit", str(limit),
            "--json", "databaseId,status,conclusion,name,url,headSha,headBranch,createdAt",
        ])
        items = json.loads(raw)
        runs: list[WorkflowRun] = []
        for item in items:
            runs.append(WorkflowRun(
                database_id=int(item["databaseId"]),
                status=item.get("status") or "",
                head_sha=item.get("headSha") or "",
                head_branch=item.get("headBranch") or "",
                created_at=item.get("createdAt") or "",
                conclusion=item.get("conclusion") or "",
                name=item.get("name") or "",
                url=item.get("url") or "",
            ))
        return runs

    def cancel_workflow_run(self, run_id: int) -> None:
        self._run_gh([
            "run", "cancel", str(run_id),
            "--repo", self.repo,
        ])


def execute_plan(
    client: GitHubClient,
    plan: GuardianPlan,
    apply: bool,
    max_retries: int,
) -> list[ActionResult]:
    """Execute planned actions (or record dry-run previews)."""
    results: list[ActionResult] = []
    for action in plan.actions:
        if not apply:
            results.append(ActionResult(action=action, status="dry-run", detail="preview only"))
            continue

        try:
            if action.kind == "dequeue_poison":
                client.dequeue_pull_request(action.pr_id)
                comment = (
                    f"<!-- mq-guardian:dequeued-sha={action.head_oid} -->\n"
                    f"**Merge-Queue Guardian** dequeued this PR to unblock the `{action.target_base}` merge queue.\n\n"
                    f"- **Reason:** {action.reason}\n"
                    f"- **Head SHA:** `{action.head_oid[:12]}`\n\n"
                    f"Push a fix commit and re-enqueue once checks pass."
                )
                client.comment_on_pr(action.pr_number, comment)
                results.append(ActionResult(action=action, status="applied", detail="dequeued & commented"))

            elif action.kind == "reenqueue_evicted":
                client.enqueue_pull_request(action.pr_id, action.head_oid)
                comment = (
                    f"<!-- mq-guardian:retries={action.next_retry_count} -->\n"
                    f"**Merge-Queue Guardian** re-enqueued this `CLEAN` PR into the `{action.target_base}` merge queue.\n\n"
                    f"- **Reason:** {action.reason}\n"
                    f"- **Auto-retry:** {action.next_retry_count}/{max_retries}"
                )
                client.comment_on_pr(action.pr_number, comment)
                results.append(
                    ActionResult(
                        action=action,
                        status="applied",
                        detail=f"re-enqueued (retry {action.next_retry_count}/{max_retries})",
                    )
                )

            elif action.kind == "retarget_stacked":
                client.retarget_pull_request(action.pr_number, action.target_base)
                detail = f"retargeted to {action.target_base}"
                if action.arm_auto_merge:
                    client.arm_auto_squash(action.pr_number)
                    detail += " + armed --auto --squash"
                results.append(ActionResult(action=action, status="applied", detail=detail))

            elif action.kind == "cancel_orphaned_mq_run":
                client.cancel_workflow_run(action.run_id)
                results.append(
                    ActionResult(
                        action=action,
                        status="applied",
                        detail=f"cancelled run {action.run_id}",
                    )
                )

            else:
                raise ValueError(f"Unknown action kind: {action.kind}")
        except Exception as exc:  # noqa: BLE001
            results.append(ActionResult(action=action, status="error", detail=str(exc)))
    return results


def render_markdown_summary(
    plan: GuardianPlan,
    results: list[ActionResult],
    config: GuardianConfig,
    apply: bool,
) -> str:
    """Render a clean Markdown report suitable for terminal or GITHUB_STEP_SUMMARY."""
    mode_label = "APPLY" if apply else "DRY-RUN"
    p0_count = len(plan.flake_report.quarantined_gates) if plan.flake_report else 0
    lines = [
        f"## Merge-Queue Guardian ({mode_label})",
        "",
        f"- **Repository:** `{config.repo}` (`{config.base_branch}`)",
        f"- **Merge queue depth:** {plan.queue_count}",
        f"- **Open PRs scanned:** {plan.open_pr_count}",
        f"- **merge_group runs scanned:** {plan.mq_run_count}",
        f"- **Actions planned:** {len(plan.actions)}",
        f"- **Retry cap:** {config.max_retries}",
        f"- **P0 flake quarantine alerts:** {p0_count}",
        "",
    ]

    if results:
        lines.extend([
            "### Actions",
            "",
            "| Rule | Target | Status | Reason |",
            "|------|--------|--------|--------|",
        ])
        for res in results:
            act = res.action
            title_short = act.pr_title.replace("|", "\\|")
            if len(title_short) > 55:
                title_short = title_short[:52] + "..."
            reason_safe = act.reason.replace("|", "\\|")
            status_cell = res.status if not res.detail else f"{res.status} ({res.detail.replace('|', '\\|')})"
            target_ref = f"`run #{act.run_id}`" if act.kind == "cancel_orphaned_mq_run" else f"`#{act.pr_number}`"
            lines.append(f"| `{act.kind}` | {target_ref} {title_short} | {status_cell} | {reason_safe} |")
        lines.append("")
    else:
        lines.extend([
            "### Actions",
            "",
            "No actions required — merge queue and stacked PRs are healthy.",
            "",
        ])

    if plan.skipped:
        lines.extend([
            "### Skipped Candidates",
            "",
            "| Rule | PR | Reason |",
            "|------|----|--------|",
        ])
        for sk in plan.skipped:
            lines.append(f"| `{sk.rule}` | `#{sk.pr_number}` | {sk.reason.replace('|', '\\|')} |")
        lines.append("")

    if plan.flake_report and plan.flake_report.gates:
        lines.append(render_flake_report_markdown(plan.flake_report))

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Offline Self-Test Suite (--self-test)
# ---------------------------------------------------------------------------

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
    timeline_events: tuple[TimelineEvent, ...] = (),
    failed_checks: tuple[CheckRunFailure, ...] = (),
    changed_files: tuple[str, ...] = (),
) -> PullRequest:
    return PullRequest(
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


class GuardianSelfTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = GuardianConfig(repo="Xaebia/sexos", base_branch="master", max_retries=2)

    def test_poison_entry_at_front_dequeued(self) -> None:
        poison = _make_pr(101, head_oid="deadbeef1234", in_merge_queue=True)
        healthy1 = _make_pr(102, in_merge_queue=True)
        healthy2 = _make_pr(103, in_merge_queue=True)
        queue = [
            QueueEntry("MQE_1", 1, "UNMERGEABLE", poison),
            QueueEntry("MQE_2", 2, "AWAITING_CHECKS", healthy1),
            QueueEntry("MQE_3", 3, "QUEUED", healthy2),
        ]
        plan = plan_actions(queue, [poison, healthy1, healthy2], set(), self.cfg)
        self.assertEqual(len(plan.actions), 1)
        self.assertEqual(plan.actions[0].kind, "dequeue_poison")
        self.assertEqual(plan.actions[0].pr_number, 101)
        self.assertIn("blocking 2 healthy PR(s)", plan.actions[0].reason)

    def test_healthy_queue_no_action(self) -> None:
        pr1 = _make_pr(201, in_merge_queue=True)
        pr2 = _make_pr(202, in_merge_queue=True)
        queue = [
            QueueEntry("MQE_1", 1, "AWAITING_CHECKS", pr1),
            QueueEntry("MQE_2", 2, "QUEUED", pr2),
        ]
        plan = plan_actions(queue, [pr1, pr2], set(), self.cfg)
        self.assertEqual(plan.actions, [])

    def test_evicted_clean_pr_reenqueued_with_retry_count(self) -> None:
        ev = TimelineEvent("RemovedFromMergeQueueEvent", "2026-12-09T02:00:00Z", "checks_timed_out", "github-merge-queue")
        pr = _make_pr(301, timeline_events=(ev,))
        plan = plan_actions([], [pr], set(), self.cfg)
        self.assertEqual(len(plan.actions), 1)
        self.assertEqual(plan.actions[0].kind, "reenqueue_evicted")
        self.assertEqual(plan.actions[0].next_retry_count, 1)

    def test_evicted_clean_pr_increments_existing_retry_marker(self) -> None:
        ev = TimelineEvent("RemovedFromMergeQueueEvent", "2026-12-09T03:00:00Z", "failed_checks", "github-merge-queue")
        pr = _make_pr(302, comments=("<!-- mq-guardian:retries=1 -->\nRetried",), timeline_events=(ev,))
        plan = plan_actions([], [pr], set(), self.cfg)
        self.assertEqual(len(plan.actions), 1)
        self.assertEqual(plan.actions[0].next_retry_count, 2)

    def test_evicted_clean_pr_stops_at_retry_cap(self) -> None:
        ev = TimelineEvent("RemovedFromMergeQueueEvent", "2026-12-09T04:00:00Z", "checks_timed_out", "github-merge-queue")
        pr = _make_pr(
            303,
            comments=(
                "<!-- mq-guardian:retries=1 -->",
                "<!-- mq-guardian:retries=2 -->",
            ),
            timeline_events=(ev,),
        )
        plan = plan_actions([], [pr], set(), self.cfg)
        self.assertEqual(plan.actions, [])
        self.assertEqual(len(plan.skipped), 1)
        self.assertIn("retry cap reached (2/2)", plan.skipped[0].reason)

    def test_manual_removal_never_reenqueued(self) -> None:
        ev = TimelineEvent("RemovedFromMergeQueueEvent", "2026-12-09T04:00:00Z", "manual", "xirtus")
        pr = _make_pr(304, timeline_events=(ev,))
        plan = plan_actions([], [pr], set(), self.cfg)
        self.assertEqual(plan.actions, [])

    def test_poison_dequeued_same_sha_not_reenqueued_until_new_commit(self) -> None:
        ev = TimelineEvent("RemovedFromMergeQueueEvent", "2026-12-09T04:00:00Z", "failed_checks", "github-merge-queue")
        same_sha = _make_pr(
            305,
            head_oid="1111111111111111111111111111111111111111",
            comments=("<!-- mq-guardian:dequeued-sha=1111111111111111111111111111111111111111 -->",),
            timeline_events=(ev,),
        )
        plan_same = plan_actions([], [same_sha], set(), self.cfg)
        self.assertEqual(plan_same.actions, [])
        self.assertIn("previously dequeued as poison", plan_same.skipped[0].reason)

        new_sha = _make_pr(
            305,
            head_oid="2222222222222222222222222222222222222222",
            comments=("<!-- mq-guardian:dequeued-sha=1111111111111111111111111111111111111111 -->",),
            timeline_events=(ev,),
        )
        plan_new = plan_actions([], [new_sha], set(), self.cfg)
        self.assertEqual(len(plan_new.actions), 1)
        self.assertEqual(plan_new.actions[0].kind, "reenqueue_evicted")

    def test_failing_rollup_not_reenqueued(self) -> None:
        ev = TimelineEvent("RemovedFromMergeQueueEvent", "2026-12-09T04:00:00Z", "checks_timed_out", "github-merge-queue")
        pr = _make_pr(306, rollup_state="FAILURE", timeline_events=(ev,))
        plan = plan_actions([], [pr], set(), self.cfg)
        self.assertEqual(plan.actions, [])
        self.assertIn("not CLEAN", plan.skipped[0].reason)

    def test_stacked_pr_retarget_and_arm_auto_when_clean(self) -> None:
        pr = _make_pr(401, base_ref_name="feat/parent-done", head_ref_name="feat/child")
        plan = plan_actions([], [pr], {"feat/parent-done"}, self.cfg)
        self.assertEqual(len(plan.actions), 1)
        act = plan.actions[0]
        self.assertEqual(act.kind, "retarget_stacked")
        self.assertEqual(act.target_base, "master")
        self.assertTrue(act.arm_auto_merge)

    def test_stacked_pr_retarget_without_auto_when_blocked(self) -> None:
        pr = _make_pr(
            402,
            base_ref_name="feat/parent-done",
            head_ref_name="feat/child2",
            merge_state_status="BLOCKED",
        )
        plan = plan_actions([], [pr], {"feat/parent-done"}, self.cfg)
        self.assertEqual(len(plan.actions), 1)
        self.assertEqual(plan.actions[0].kind, "retarget_stacked")
        self.assertFalse(plan.actions[0].arm_auto_merge)

    def test_stacked_pr_waits_if_parent_still_open(self) -> None:
        parent = _make_pr(403, base_ref_name="master", head_ref_name="feat/parent-open")
        child = _make_pr(404, base_ref_name="feat/parent-open", head_ref_name="feat/child-open")
        plan = plan_actions([], [parent, child], {"feat/parent-open"}, self.cfg)
        self.assertEqual(plan.actions, [])

    def test_never_touches_draft_dirty_or_m1_m2_excluded_labels(self) -> None:
        ev = TimelineEvent("RemovedFromMergeQueueEvent", "2026-12-09T04:00:00Z", "checks_timed_out", "github-merge-queue")
        draft_poison = _make_pr(501, is_draft=True, in_merge_queue=True)
        draft_evicted = _make_pr(502, is_draft=True, timeline_events=(ev,))
        draft_stacked = _make_pr(503, is_draft=True, base_ref_name="feat/merged-parent")
        dirty_evicted = _make_pr(504, merge_state_status="DIRTY", mergeable="CONFLICTING", timeline_events=(ev,))
        dirty_stacked = _make_pr(505, merge_state_status="DIRTY", mergeable="CONFLICTING", base_ref_name="feat/merged-parent")
        m1_evicted = _make_pr(506, labels=("M1",), timeline_events=(ev,))
        m2_stacked = _make_pr(507, labels=("apple-m2",), base_ref_name="feat/merged-parent")
        m1m2_poison = _make_pr(508, labels=("m1-m2",), in_merge_queue=True)
        hold_evicted = _make_pr(509, labels=("do-not-merge",), timeline_events=(ev,))

        queue = [
            QueueEntry("MQE_501", 1, "UNMERGEABLE", draft_poison),
            QueueEntry("MQE_508", 2, "UNMERGEABLE", m1m2_poison),
        ]
        all_prs = [
            draft_poison, draft_evicted, draft_stacked,
            dirty_evicted, dirty_stacked,
            m1_evicted, m2_stacked, m1m2_poison, hold_evicted,
        ]
        plan = plan_actions(queue, all_prs, {"feat/merged-parent"}, self.cfg)
        self.assertEqual(plan.actions, [])
        self.assertEqual(len(plan.skipped), 9)

    def test_orphaned_mq_runs_cancelled_and_active_preserved(self) -> None:
        pr1 = _make_pr(701, in_merge_queue=True)
        pr2 = _make_pr(702, in_merge_queue=True)
        queue = [
            QueueEntry("MQE_701", 1, "AWAITING_CHECKS", pr1, head_commit_oid="aaaa1111aaaa1111aaaa1111aaaa1111aaaa1111"),
            QueueEntry("MQE_702", 2, "AWAITING_CHECKS", pr2, head_commit_oid="bbbb2222bbbb2222bbbb2222bbbb2222bbbb2222"),
        ]
        runs = [
            # Active MQ runs -> MUST NOT be cancelled
            WorkflowRun(1001, "in_progress", "aaaa1111aaaa1111aaaa1111aaaa1111aaaa1111", "gh-readonly-queue/master/pr-701-abc"),
            WorkflowRun(1002, "queued", "BBBB2222BBBB2222BBBB2222BBBB2222BBBB2222", "gh-readonly-queue/master/pr-702-def"),
            # Orphaned MQ runs -> MUST be cancelled
            WorkflowRun(1003, "in_progress", "cccc3333cccc3333cccc3333cccc3333cccc3333", "gh-readonly-queue/master/pr-699-old"),
            WorkflowRun(1004, "queued", "dddd4444dddd4444dddd4444dddd4444dddd4444", "gh-readonly-queue/master/pr-698-old"),
            WorkflowRun(1005, "waiting", "eeee5555eeee5555eeee5555eeee5555eeee5555", "gh-readonly-queue/master/pr-697-old"),
            # Completed orphan -> ignore
            WorkflowRun(1006, "completed", "ffff6666ffff6666ffff6666ffff6666ffff6666", "gh-readonly-queue/master/pr-696-old"),
            # Different base branch merge queue -> ignore
            WorkflowRun(1007, "in_progress", "9999000099990000999900009999000099990000", "gh-readonly-queue/release/pr-1-other"),
        ]
        plan = plan_actions(queue, [pr1, pr2], set(), self.cfg, mq_runs=runs)
        cancelled_ids = [a.run_id for a in plan.actions if a.kind == "cancel_orphaned_mq_run"]
        self.assertEqual(cancelled_ids, [1003, 1004, 1005])

    def test_markdown_summary_renders(self) -> None:
        ev = TimelineEvent("RemovedFromMergeQueueEvent", "2026-12-09T02:00:00Z", "checks_timed_out", "github-merge-queue")
        pr = _make_pr(601, title="fix(foo): handle | pipe", timeline_events=(ev,))
        orphan = WorkflowRun(9001, "in_progress", "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef", "gh-readonly-queue/master/pr-555-dead")
        plan = plan_actions([], [pr], set(), self.cfg, mq_runs=[orphan])
        results = [ActionResult(act, "dry-run", "preview only") for act in plan.actions]
        md = render_markdown_summary(plan, results, self.cfg, apply=False)
        self.assertIn("Merge-Queue Guardian (DRY-RUN)", md)
        self.assertIn("#601", md)
        self.assertIn("reenqueue_evicted", md)
        self.assertIn("run #9001", md)
        self.assertIn("cancel_orphaned_mq_run", md)

    def test_flake_telemetry_flags_p0_quarantine_across_unrelated_prs(self) -> None:
        pr1 = _make_pr(
            801,
            head_ref_name="feat/audio-dsp",
            head_oid="1111111111111111111111111111111111111111",
            rollup_state="FAILURE",
            changed_files=("crates/sex-acp/src/lib.rs",),
            failed_checks=(
                CheckRunFailure("QEMU TLS Exchange Gate", "TIMED_OUT", details_url="https://ci/run/1"),
            ),
        )
        pr2 = _make_pr(
            802,
            head_ref_name="feat/font-grid",
            head_oid="2222222222222222222222222222222222222222",
            rollup_state="FAILURE",
            changed_files=("crates/sex-font/src/lib.rs",),
            failed_checks=(
                CheckRunFailure("QEMU TLS Exchange Gate", "FAILURE", details_url="https://ci/run/2"),
            ),
        )
        pr3 = _make_pr(
            803,
            head_ref_name="feat/a14-pm",
            head_oid="3333333333333333333333333333333333333333",
            rollup_state="FAILURE",
            changed_files=("crates/sex-amd-pm/src/pmc.rs",),
            failed_checks=(
                CheckRunFailure("QEMU TLS Exchange Gate", "FAILURE", details_url="https://ci/run/3"),
            ),
        )
        plan = plan_actions([], [pr1, pr2, pr3], set(), self.cfg)
        self.assertIsNotNone(plan.flake_report)
        report = plan.flake_report
        assert report is not None
        self.assertEqual(len(report.quarantined_gates), 1)
        rec = report.quarantined_gates[0]
        self.assertEqual(rec.gate_name, "QEMU TLS Exchange Gate")
        self.assertEqual(rec.severity, "P0")
        self.assertTrue(rec.quarantine_recommended)
        self.assertEqual(rec.unrelated_pr_count, 3)
        self.assertEqual(rec.affected_prs, (801, 802, 803))
        self.assertEqual(rec.conclusions, ("FAILURE", "TIMED_OUT"))

        payload = json.loads(render_flake_report_json(report))
        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(payload["p0_quarantine_count"], 1)
        self.assertEqual(payload["quarantined_gates"][0]["gate_name"], "QEMU TLS Exchange Gate")

        md = render_flake_report_markdown(report)
        self.assertIn("<!-- mq-guardian:p0-flakes=QEMU TLS Exchange Gate -->", md)
        self.assertIn("#### P0 Quarantine Alerts", md)
        self.assertIn("`#801`, `#802`, `#803`", md)

    def test_flake_telemetry_dedupes_stacked_and_overlapping_prs(self) -> None:
        # Three PRs fail the same gate, but PR 812 is stacked on 811 and PR 813 touches the same file as 812 -> 1 lineage!
        pr1 = _make_pr(
            811,
            base_ref_name="master",
            head_ref_name="feat/tls-base",
            head_oid="aaaa000000000000000000000000000000000001",
            changed_files=("crates/sex-tls/src/handshake.rs",),
            failed_checks=(CheckRunFailure("tls-lifecycle", "FAILURE"),),
        )
        pr2 = _make_pr(
            812,
            base_ref_name="feat/tls-base",
            head_ref_name="feat/tls-child",
            head_oid="bbbb000000000000000000000000000000000002",
            changed_files=("crates/sex-tls/src/session.rs",),
            failed_checks=(CheckRunFailure("tls-lifecycle", "FAILURE"),),
        )
        pr3 = _make_pr(
            813,
            base_ref_name="master",
            head_ref_name="feat/tls-parallel",
            head_oid="cccc000000000000000000000000000000000003",
            changed_files=("crates/sex-tls/src/session.rs",),
            failed_checks=(CheckRunFailure("tls-lifecycle", "FAILURE"),),
        )
        report = analyze_flake_telemetry([pr1, pr2, pr3], self.cfg, generated_at="2026-12-11T00:00:00Z")
        self.assertEqual(report.quarantined_gates, [])
        self.assertEqual(len(report.gates), 1)
        self.assertEqual(report.gates[0].unrelated_pr_count, 1)
        self.assertFalse(report.gates[0].quarantine_recommended)
        self.assertEqual(report.gates[0].severity, "P1")

    def test_flake_telemetry_excludes_draft_prs_from_quarantine(self) -> None:
        pr1 = _make_pr(
            821,
            head_ref_name="feat/a",
            head_oid="1111000000000000000000000000000000000001",
            failed_checks=(CheckRunFailure("web", "FAILURE"),),
        )
        pr2 = _make_pr(
            822,
            head_ref_name="feat/b",
            head_oid="2222000000000000000000000000000000000002",
            failed_checks=(CheckRunFailure("web", "FAILURE"),),
        )
        draft_pr = _make_pr(
            823,
            is_draft=True,
            head_ref_name="wip/broken",
            head_oid="3333000000000000000000000000000000000003",
            failed_checks=(CheckRunFailure("web", "FAILURE"),),
        )
        report = analyze_flake_telemetry([pr1, pr2, draft_pr], self.cfg)
        self.assertEqual(report.quarantined_gates, [])
        self.assertEqual(report.gates[0].unrelated_pr_count, 2)
        self.assertEqual(report.gates[0].affected_prs, (821, 822))
        self.assertEqual(report.gates[0].severity, "P1")

    def test_flake_telemetry_merges_merge_group_runs_and_p1_watch(self) -> None:
        pr1 = _make_pr(
            831,
            head_ref_name="feat/one",
            head_oid="1111111100000000000000000000000000000001",
            failed_checks=(CheckRunFailure("media", "TIMED_OUT"),),
        )
        pr2 = _make_pr(
            832,
            head_ref_name="feat/two",
            head_oid="2222222200000000000000000000000000000002",
            failed_checks=(CheckRunFailure("media", "FAILURE"),),
        )
        mq_runs = [
            WorkflowRun(
                database_id=5001,
                status="completed",
                head_sha="9999999900000000000000000000000000000009",
                head_branch="gh-readonly-queue/master/pr-830-abc",
                created_at="2026-12-11T04:00:00Z",
                conclusion="failure",
                name="CI",
                url="https://github.com/Xaebia/sexos/actions/runs/5001",
                failed_jobs=("media",),
            ),
        ]
        report = analyze_flake_telemetry([pr1, pr2], self.cfg, mq_runs=mq_runs)
        self.assertEqual(len(report.gates), 1)
        rec = report.gates[0]
        self.assertEqual(rec.gate_name, "media")
        self.assertEqual(rec.unrelated_pr_count, 2)
        self.assertEqual(rec.merge_group_failure_count, 1)
        self.assertEqual(rec.failure_count, 3)
        self.assertEqual(rec.severity, "P1")
        self.assertFalse(rec.quarantine_recommended)

    def test_flake_telemetry_parses_graphql_check_contexts(self) -> None:
        commit_node = {
            "oid": "abcdef123456",
            "statusCheckRollup": {
                "state": "FAILURE",
                "contexts": {
                    "nodes": [
                        {
                            "__typename": "CheckRun",
                            "name": "QEMU Browser Gate",
                            "conclusion": "TIMED_OUT",
                            "status": "COMPLETED",
                            "detailsUrl": "https://github.com/Xaebia/sexos/runs/11",
                            "completedAt": "2026-12-11T05:00:00Z",
                        },
                        {
                            "__typename": "CheckRun",
                            "name": "host-tests",
                            "conclusion": "SUCCESS",
                            "status": "COMPLETED",
                            "detailsUrl": "https://github.com/Xaebia/sexos/runs/12",
                            "completedAt": "2026-12-11T05:00:00Z",
                        },
                        {
                            "__typename": "CheckRun",
                            "name": "cancelled-job",
                            "conclusion": "CANCELLED",
                            "status": "COMPLETED",
                        },
                        {
                            "__typename": "StatusContext",
                            "context": "legacy/hil-smoke",
                            "state": "ERROR",
                            "targetUrl": "https://ci.example/99",
                            "createdAt": "2026-12-11T05:01:00Z",
                        },
                        {
                            "__typename": "StatusContext",
                            "context": "legacy/lint",
                            "state": "SUCCESS",
                        },
                    ]
                },
            },
        }
        parsed = parse_check_contexts(commit_node, pr_number=910, head_oid="abcdef123456", pr_branch="feat/x")
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0].gate_name, "QEMU Browser Gate")
        self.assertEqual(parsed[0].conclusion, "TIMED_OUT")
        self.assertEqual(parsed[0].pr_number, 910)
        self.assertEqual(parsed[1].gate_name, "legacy/hil-smoke")
        self.assertEqual(parsed[1].conclusion, "ERROR")

    def test_flake_telemetry_history_window_persistence_and_expiry(self) -> None:
        now = datetime(2026, 12, 11, 12, 0, 0, tzinfo=timezone.utc)
        fresh = CheckRunFailure(
            gate_name="QEMU Clock Gate",
            conclusion="FAILURE",
            pr_number=700,
            head_oid="1111111111111111",
            pr_branch="feat/old-closed-1",
            completed_at="2026-12-11T06:00:00Z",
        )
        fresh2 = CheckRunFailure(
            gate_name="QEMU Clock Gate",
            conclusion="TIMED_OUT",
            pr_number=701,
            head_oid="2222222222222222",
            pr_branch="feat/old-closed-2",
            completed_at="2026-12-11T08:00:00Z",
        )
        stale = CheckRunFailure(
            gate_name="QEMU Clock Gate",
            conclusion="FAILURE",
            pr_number=699,
            head_oid="0000000000000000",
            pr_branch="feat/ancient",
            completed_at="2026-12-09T01:00:00Z",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = Path(tmpdir) / "flake-state.json"
            save_flake_history(state_path, [fresh, fresh2, stale], now=now, window_hours=24)
            loaded = load_flake_history(state_path, now=now, window_hours=24)
            self.assertEqual(len(loaded), 2)
            self.assertEqual({f.pr_number for f in loaded}, {700, 701})

            # Combine 2 historical failures with 1 open PR failure -> P0 quarantine!
            open_pr = _make_pr(
                702,
                head_ref_name="feat/live-3",
                head_oid="3333333333333333",
                failed_checks=(CheckRunFailure("QEMU Clock Gate", "FAILURE"),),
            )
            report = analyze_flake_telemetry([open_pr], self.cfg, historical_failures=loaded)
            self.assertEqual(len(report.quarantined_gates), 1)
            self.assertEqual(report.quarantined_gates[0].affected_prs, (700, 701, 702))
            self.assertEqual(report.quarantined_gates[0].unrelated_pr_count, 3)

    def test_markdown_summary_includes_p0_flake_quarantine_section(self) -> None:
        prs = [
            _make_pr(
                901 + i,
                head_ref_name=f"feat/indep-{i}",
                head_oid=f"{i+1}" * 40,
                failed_checks=(CheckRunFailure("QEMU Audio Gate", "FAILURE"),),
            )
            for i in range(3)
        ]
        plan = plan_actions([], prs, set(), self.cfg)
        md = render_markdown_summary(plan, [], self.cfg, apply=False)
        self.assertIn("P0 flake quarantine alerts:** 1", md)
        self.assertIn("Flake Telemetry & Quarantine Report", md)
        self.assertIn("QEMU Audio Gate", md)
        self.assertIn("<!-- mq-guardian:p0-flakes=QEMU Audio Gate -->", md)


def run_self_tests() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(GuardianSelfTests)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Zero-LLM-cost GitHub Merge-Queue Guardian."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview planned actions without mutating GitHub (default).",
    )
    mode.add_argument(
        "--apply",
        action="store_true",
        help="Execute planned dequeue/re-enqueue/retarget actions via `gh`.",
    )
    mode.add_argument(
        "--self-test",
        action="store_true",
        help="Run offline unit tests covering all decision logic and exit.",
    )
    parser.add_argument(
        "--repo",
        default=os.environ.get("GITHUB_REPOSITORY", "Xaebia/sexos"),
        help="Target GitHub repository in OWNER/NAME format (default: Xaebia/sexos).",
    )
    parser.add_argument(
        "--base",
        default="master",
        help="Target branch protected by the merge queue (default: master).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Maximum bounded auto-retries for evicted CLEAN PRs (default: 2).",
    )
    parser.add_argument(
        "--exclude-label",
        action="append",
        default=[],
        help="Additional PR label to exclude (may be repeated).",
    )
    parser.add_argument(
        "--summary-file",
        default=os.environ.get("GITHUB_STEP_SUMMARY", ""),
        help="Optional path to append Markdown summary (defaults to $GITHUB_STEP_SUMMARY).",
    )
    parser.add_argument(
        "--flake-threshold",
        type=int,
        default=DEFAULT_FLAKE_QUARANTINE_THRESHOLD,
        help="Minimum unrelated PRs failing the same gate to flag P0 quarantine (default: 3).",
    )
    parser.add_argument(
        "--flake-window-hours",
        type=int,
        default=DEFAULT_FLAKE_WINDOW_HOURS,
        help="Sliding window in hours for persisted flake history (default: 24).",
    )
    parser.add_argument(
        "--flake-state-file",
        default="",
        help="Optional JSON file to persist & merge gate failure telemetry across runs.",
    )
    parser.add_argument(
        "--flake-report-json",
        default="",
        help="Optional path to write structured JSON P0 flake telemetry report.",
    )
    parser.add_argument(
        "--flake-report-md",
        default="",
        help="Optional path to write Markdown P0 flake telemetry report.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])

    if args.self_test:
        return run_self_tests()

    if args.max_retries < 0:
        print("Error: --max-retries must be >= 0", file=sys.stderr)
        return 2
    if args.flake_threshold < 2:
        print("Error: --flake-threshold must be >= 2", file=sys.stderr)
        return 2
    if args.flake_window_hours < 1:
        print("Error: --flake-window-hours must be >= 1", file=sys.stderr)
        return 2

    excluded = frozenset(DEFAULT_EXCLUDED_LABELS | {lbl.strip().lower() for lbl in args.exclude_label if lbl.strip()})
    config = GuardianConfig(
        repo=args.repo,
        base_branch=args.base,
        max_retries=args.max_retries,
        excluded_labels=excluded,
        flake_quarantine_threshold=args.flake_threshold,
        flake_window_hours=args.flake_window_hours,
    )

    client = GitHubClient(config.repo)
    queue_entries = client.fetch_merge_queue(config.base_branch)
    open_prs = client.fetch_open_prs()
    mq_runs = client.fetch_merge_group_runs(limit=50)

    state_path = Path(args.flake_state_file) if args.flake_state_file else None
    historical_failures = (
        load_flake_history(state_path, window_hours=config.flake_window_hours)
        if state_path is not None
        else []
    )

    open_heads = {pr.head_ref_name for pr in open_prs}
    candidate_stacked_bases = {
        pr.base_ref_name
        for pr in open_prs
        if pr.base_ref_name != config.base_branch and pr.base_ref_name not in open_heads
    }
    merged_bases = client.find_merged_base_branches(candidate_stacked_bases, config.base_branch)

    plan = plan_actions(
        queue_entries,
        open_prs,
        merged_bases,
        config,
        mq_runs=mq_runs,
        historical_failures=historical_failures,
    )
    results = execute_plan(client, plan, apply=args.apply, max_retries=config.max_retries)
    summary = render_markdown_summary(plan, results, config, apply=args.apply)

    if state_path is not None and args.apply:
        all_failures = collect_gate_failures(open_prs, mq_runs, historical_failures)
        save_flake_history(state_path, all_failures, window_hours=config.flake_window_hours)

    if plan.flake_report is not None:
        if args.flake_report_json:
            out_json = Path(args.flake_report_json)
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(render_flake_report_json(plan.flake_report), encoding="utf-8")
        if args.flake_report_md:
            out_md = Path(args.flake_report_md)
            out_md.parent.mkdir(parents=True, exist_ok=True)
            out_md.write_text(render_flake_report_markdown(plan.flake_report), encoding="utf-8")

    print(summary)
    if args.summary_file:
        with open(args.summary_file, "a", encoding="utf-8") as fh:
            fh.write(summary + "\n")

    had_errors = any(r.status == "error" for r in results)
    return 1 if had_errors else 0


if __name__ == "__main__":
    sys.exit(main())
