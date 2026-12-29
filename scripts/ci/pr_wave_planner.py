#!/usr/bin/env python3
"""pr_wave_planner.py — turn N open PRs into conflict-free, budget-safe merge waves.

Zero external dependencies (Python 3 stdlib only).

Examples:
  # Offline / deterministic mode (tests & CI)
  python3 scripts/ci/pr_wave_planner.py --from-json prs.json --json

  # Live GitHub PR range
  python3 scripts/ci/pr_wave_planner.py --prs 1733..1763

  # Explicit PR list with strict budget enforcement
  python3 scripts/ci/pr_wave_planner.py --prs 1749,1750,1751 --strict-budget

  # All open PRs (capped)
  python3 scripts/ci/pr_wave_planner.py --open --limit 50 --json
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import dataclasses
import json
import pathlib
import re
import subprocess
import sys
from typing import Any, Iterable, Sequence

SCHEMA_VERSION = 1
DEFAULT_REPO = "Xaebia/sexos"
DEFAULT_GH_TIMEOUT_SECONDS = 30
MAX_PR_SPEC_COUNT = 500
DEFAULT_GH_FIELDS = (
    "number,title,url,headRefName,files,mergeable,mergeStateStatus,"
    "isDraft,labels,additions,deletions"
)

SOFT_EXACT_FILES = frozenset(
    {
        "Cargo.lock",
        "spec/abi_inputs.sha256",
    }
)
SOFT_PREFIXES = (
    "scripts/self_wait_pins.d/",
    "spec/abi_inputs.d/",
    "spec/kernel_budget/",
    "spec/privileged_budget/",
)

_BUDGET_BASE_RE = re.compile(r"^\s*budget\s*=\s*(-?\d+)\b", re.MULTILINE)
_BUDGET_CHANGE_RE = re.compile(r"^\s*change\s*=\s*(-?\d+)\b", re.MULTILINE)
_DIFF_OLD_HEADER_RE = re.compile(r"^---\s+a/(.+)$")
_DIFF_HEADER_RE = re.compile(r"^\+\+\+\s+b/(.+)$")
_RANGE_PART_RE = re.compile(r"^(\d+)(?:\.\.(\d+))?$")


def _is_int(value: Any) -> bool:
    """Return True for integers excluding booleans."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_kernel_rs(path: str) -> bool:
    """Return True for Rust source files counted toward kernel LOC budget."""
    return path.startswith("kernel/src/") and path.endswith(".rs")


@dataclasses.dataclass(frozen=True)
class PrInfo:
    number: int
    title: str
    files: tuple[str, ...]
    hard_files: tuple[str, ...]
    soft_files: tuple[str, ...]
    mergeable: str
    merge_state_status: str
    is_draft: bool
    kernel_loc_delta: int
    privileged_loc_delta: int
    url: str = ""
    head_ref: str = ""
    labels: tuple[str, ...] = ()
    suspicious_paths: tuple[str, ...] = ()

    @property
    def needs_rebase(self) -> bool:
        return (
            self.mergeable.upper() == "CONFLICTING"
            or self.merge_state_status.upper() == "DIRTY"
        )

    @property
    def clean_rank(self) -> int:
        if self.is_draft:
            return 2
        status = self.merge_state_status.upper()
        if status == "CLEAN" and self.mergeable.upper() in ("MERGEABLE", "UNKNOWN", ""):
            return 0
        if status in ("HAS_HOOKS", "UNSTABLE", "BEHIND", "BLOCKED", ""):
            return 1
        return 2


def normalize_repo_path(raw: str) -> tuple[str, bool]:
    """Normalize a repo-relative POSIX path without touching the filesystem.

    Returns ``(normalized_path, is_suspicious)``. Control characters, NUL bytes,
    leading slashes, and ``..`` traversal segments are stripped/collapsed and
    flagged so weird filenames never escape or crash downstream logic.
    """
    suspicious = False
    cleaned = raw.replace("\x00", "")
    if cleaned != raw:
        suspicious = True
    cleaned = "".join(ch for ch in cleaned if ord(ch) >= 32 and ord(ch) != 127)
    if len(cleaned) != len(raw.replace("\x00", "")):
        suspicious = True
    cleaned = cleaned.replace("\\", "/")
    if cleaned.startswith("/"):
        suspicious = True
        cleaned = cleaned.lstrip("/")

    parts: list[str] = []
    for part in cleaned.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            suspicious = True
            if parts:
                parts.pop()
            continue
        parts.append(part)
    normalized = "/".join(parts)
    if not normalized:
        suspicious = True
    return normalized, suspicious


def is_soft_shared_file(path: str) -> bool:
    """Return True for auto-regenerable mechanical shared files."""
    if path in SOFT_EXACT_FILES:
        return True
    return any(path.startswith(prefix) for prefix in SOFT_PREFIXES)


def parse_pr_spec(spec: str) -> list[int]:
    """Parse PR specs like ``1733..1736,1740`` into sorted unique PR numbers.

    Raises ValueError on empty, malformed, non-positive, or inverted ranges.
    """
    if not spec or not spec.strip():
        raise ValueError("PR specification must not be empty.")
    numbers: set[int] = set()
    for raw_part in spec.split(","):
        part = raw_part.strip()
        if not part:
            raise ValueError(f"Empty segment in PR specification: {spec!r}")
        match = _RANGE_PART_RE.match(part)
        if not match:
            raise ValueError(f"Malformed PR range or number: {part!r}")
        start = int(match.group(1))
        end = int(match.group(2)) if match.group(2) is not None else start
        if start <= 0 or end <= 0:
            raise ValueError(f"PR numbers must be positive integers: {part!r}")
        if end < start:
            raise ValueError(f"Inverted PR range: {part!r} ({start} > {end})")
        span = end - start + 1
        if span > MAX_PR_SPEC_COUNT or len(numbers) + span > MAX_PR_SPEC_COUNT:
            raise ValueError(
                f"PR specification exceeds maximum count ({MAX_PR_SPEC_COUNT}): {part!r}"
            )
        numbers.update(range(start, end + 1))
    return sorted(numbers)


def parse_budget_dir(budget_dir: pathlib.Path) -> int | None:
    """Sum ``budget = N`` and ``change = N`` TOML files in a budget directory."""
    if not budget_dir.is_dir():
        return None
    found = False
    base = 0
    changes = 0
    for toml_path in sorted(budget_dir.glob("*.toml")):
        try:
            text = toml_path.read_text(encoding="utf-8")
        except OSError:
            continue
        mb = _BUDGET_BASE_RE.search(text)
        mc = _BUDGET_CHANGE_RE.search(text)
        if mb:
            base += int(mb.group(1))
            found = True
        if mc:
            changes += int(mc.group(1))
            found = True
    return (base + changes) if found else None


def parse_loc_deltas_from_diff(diff_text: str) -> tuple[int, int]:
    """Extract ``(kernel_loc_delta, privileged_loc_delta)`` from a unified diff.

    Tracks ``kernel/src/`` additions minus deletions for ``kernel_loc_delta``.
    For ``privileged_loc_delta``, reads explicit ``change = N`` lines added in
    ``spec/privileged_budget/*.toml`` when present, otherwise falls back to
    ``kernel_loc_delta``.
    """
    old_path = ""
    current_path = ""
    kernel_delta = 0
    privileged_budget_change: int | None = None
    in_hunk = False

    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            old_path = ""
            current_path = ""
            in_hunk = False
            continue
        old_header = _DIFF_OLD_HEADER_RE.match(line)
        if old_header:
            old_path, _ = normalize_repo_path(old_header.group(1))
            continue
        if line.strip() == "+++ /dev/null":
            current_path = old_path
            in_hunk = False
            continue
        header = _DIFF_HEADER_RE.match(line)
        if header:
            current_path, _ = normalize_repo_path(header.group(1))
            in_hunk = False
            continue
        if line.startswith("@@ "):
            in_hunk = True
            continue
        if not in_hunk or not current_path:
            continue
        if line.startswith("+") and not line.startswith("+++"):
            if _is_kernel_rs(current_path):
                kernel_delta += 1
            elif current_path.startswith("spec/privileged_budget/") and current_path.endswith(".toml"):
                mc = _BUDGET_CHANGE_RE.match(line[1:])
                if mc:
                    privileged_budget_change = (privileged_budget_change or 0) + int(mc.group(1))
        elif line.startswith("-") and not line.startswith("---"):
            if _is_kernel_rs(current_path):
                kernel_delta -= 1

    priv_delta = privileged_budget_change if privileged_budget_change is not None else kernel_delta
    return kernel_delta, priv_delta


def _extract_files_and_deltas(raw_pr: dict[str, Any]) -> tuple[list[str], list[str], int, int]:
    """Extract normalized files, suspicious paths, and LOC deltas from a PR dict."""
    raw_files = raw_pr.get("files") or []
    files: list[str] = []
    suspicious: list[str] = []
    seen: set[str] = set()
    file_kernel_delta = 0
    has_file_stats = False

    for entry in raw_files:
        if isinstance(entry, str):
            raw_path = entry
            adds = None
            dels = None
        elif isinstance(entry, dict):
            raw_path_val = entry.get("path")
            if not isinstance(raw_path_val, str):
                continue
            raw_path = raw_path_val
            adds = entry.get("additions")
            dels = entry.get("deletions")
        else:
            continue
        norm, is_bad = normalize_repo_path(raw_path)
        if is_bad:
            suspicious.append(raw_path)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        files.append(norm)
        if _is_int(adds) and _is_int(dels):
            has_file_stats = True
            if _is_kernel_rs(norm):
                file_kernel_delta += adds - dels

    diff_text = raw_pr.get("diff")
    diff_k = diff_p = None
    if isinstance(diff_text, str) and diff_text:
        diff_k, diff_p = parse_loc_deltas_from_diff(diff_text)

    if _is_int(raw_pr.get("kernel_loc_delta")):
        k_delta = int(raw_pr["kernel_loc_delta"])
    elif diff_k is not None:
        k_delta = diff_k
    elif has_file_stats:
        k_delta = file_kernel_delta
    else:
        k_delta = 0

    if _is_int(raw_pr.get("privileged_loc_delta")):
        p_delta = int(raw_pr["privileged_loc_delta"])
    elif diff_p is not None:
        p_delta = diff_p
    else:
        # Conservative fallback: changes in kernel/src also change privileged LOC.
        p_delta = k_delta

    return sorted(files), suspicious, k_delta, p_delta


def pr_from_dict(raw_pr: dict[str, Any]) -> PrInfo:
    """Convert a JSON/GitHub PR dictionary into a normalized ``PrInfo``."""
    if not isinstance(raw_pr, dict):
        raise ValueError(f"PR entry must be an object, got {type(raw_pr).__name__}: {raw_pr!r}")
    if "number" not in raw_pr:
        raise ValueError(f"PR entry missing required 'number' field: {raw_pr!r}")
    raw_number = raw_pr["number"]
    if not _is_int(raw_number):
        raise ValueError(f"PR number must be an integer, got {raw_number!r}")
    number = int(raw_number)
    if number <= 0:
        raise ValueError(f"PR number must be positive: {number}")

    files, suspicious, k_delta, p_delta = _extract_files_and_deltas(raw_pr)
    hard_files = tuple(f for f in files if not is_soft_shared_file(f))
    soft_files = tuple(f for f in files if is_soft_shared_file(f))

    raw_labels = raw_pr.get("labels") or []
    labels: list[str] = []
    for lb in raw_labels:
        if isinstance(lb, str):
            labels.append(lb)
        elif isinstance(lb, dict) and lb.get("name"):
            labels.append(str(lb["name"]))

    return PrInfo(
        number=number,
        title=str(raw_pr.get("title") or ""),
        files=tuple(files),
        hard_files=hard_files,
        soft_files=soft_files,
        mergeable=str(raw_pr.get("mergeable") or "UNKNOWN"),
        merge_state_status=str(raw_pr.get("mergeStateStatus") or raw_pr.get("merge_state_status") or "UNKNOWN"),
        is_draft=bool(raw_pr.get("isDraft") or raw_pr.get("is_draft") or False),
        kernel_loc_delta=k_delta,
        privileged_loc_delta=p_delta,
        url=str(raw_pr.get("url") or ""),
        head_ref=str(raw_pr.get("headRefName") or raw_pr.get("head_ref") or ""),
        labels=tuple(sorted(labels)),
        suspicious_paths=tuple(suspicious),
    )


def build_overlap_graphs(
    prs: Sequence[PrInfo],
) -> tuple[dict[int, set[int]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute pairwise hard-conflict adjacency and soft/hard overlap edge lists."""
    adj: dict[int, set[int]] = {pr.number: set() for pr in prs}
    hard_edges: list[dict[str, Any]] = []
    soft_edges: list[dict[str, Any]] = []

    hard_sets = {pr.number: set(pr.hard_files) for pr in prs}
    soft_sets = {pr.number: set(pr.soft_files) for pr in prs}

    ordered = sorted(prs, key=lambda p: p.number)
    for i in range(len(ordered)):
        a = ordered[i]
        for j in range(i + 1, len(ordered)):
            b = ordered[j]
            hard_shared = sorted(hard_sets[a.number] & hard_sets[b.number])
            soft_shared = sorted(soft_sets[a.number] & soft_sets[b.number])
            if hard_shared:
                adj[a.number].add(b.number)
                adj[b.number].add(a.number)
                hard_edges.append({"a": a.number, "b": b.number, "files": hard_shared})
            if soft_shared:
                soft_edges.append({"a": a.number, "b": b.number, "files": soft_shared})
    return adj, hard_edges, soft_edges


def compute_hotspots(prs: Sequence[PrInfo]) -> dict[str, list[dict[str, Any]]]:
    """Rank hard and soft files by how many PRs touch them."""
    hard_map: dict[str, list[int]] = collections.defaultdict(list)
    soft_map: dict[str, list[int]] = collections.defaultdict(list)
    for pr in sorted(prs, key=lambda p: p.number):
        for path in pr.hard_files:
            hard_map[path].append(pr.number)
        for path in pr.soft_files:
            soft_map[path].append(pr.number)

    def _format(mapping: dict[str, list[int]]) -> list[dict[str, Any]]:
        rows = [
            {"path": path, "pr_count": len(nums), "prs": nums}
            for path, nums in mapping.items()
        ]
        rows.sort(key=lambda r: (-r["pr_count"], r["path"]))
        return rows

    return {"hard": _format(hard_map), "soft": _format(soft_map)}


def color_merge_waves(prs: Sequence[PrInfo], adj: dict[int, set[int]]) -> list[list[PrInfo]]:
    """Partition PRs into conflict-free merge waves via deterministic Welsh-Powell coloring.

    Nodes are colored in order of:
      1. highest conflict degree first
      2. clean merge state first
      3. most negative kernel_loc_delta first
      4. most negative privileged_loc_delta first
      5. PR number ascending

    Resulting waves are ordered so shrinking waves merge before growing waves,
    and PRs within each wave merge shrinking-first.
    """
    if not prs:
        return []

    by_num = {pr.number: pr for pr in prs}
    order = sorted(
        prs,
        key=lambda p: (
            -len(adj.get(p.number, ())),
            p.clean_rank,
            p.kernel_loc_delta,
            p.privileged_loc_delta,
            p.number,
        ),
    )

    color_of: dict[int, int] = {}
    groups: dict[int, list[PrInfo]] = collections.defaultdict(list)
    for pr in order:
        used_colors = {color_of[nb] for nb in adj.get(pr.number, ()) if nb in color_of}
        color = 0
        while color in used_colors:
            color += 1
        color_of[pr.number] = color
        groups[color].append(pr)

    waves: list[list[PrInfo]] = []
    for members in groups.values():
        members.sort(
            key=lambda p: (
                p.kernel_loc_delta,
                p.privileged_loc_delta,
                p.clean_rank,
                p.number,
            )
        )
        waves.append(members)

    # Order waves so net-shrinking waves merge before net-growing waves.
    waves.sort(
        key=lambda w: (
            sum(p.kernel_loc_delta for p in w),
            sum(p.privileged_loc_delta for p in w),
            -sum(1 for p in w if p.clean_rank == 0),
            w[0].number,
        )
    )

    # Defensive invariant check: zero pairwise hard overlaps within any wave.
    for w_idx, wave in enumerate(waves, start=1):
        nums = [p.number for p in wave]
        for i in range(len(nums)):
            for j in range(i + 1, len(nums)):
                if nums[j] in adj.get(nums[i], ()):
                    raise AssertionError(
                        f"Internal error: wave {w_idx} contains conflicting PRs #{nums[i]} and #{nums[j]}"
                    )
    del by_num
    return waves


def plan_waves(
    prs: Iterable[PrInfo],
    *,
    repo: str = DEFAULT_REPO,
    kernel_budget: int | None = None,
    privileged_budget: int | None = None,
    kernel_current: int | None = None,
    privileged_current: int | None = None,
    kernel_budget_source: str = "unset",
    privileged_budget_source: str = "unset",
    include_conflicting: bool = False,
) -> dict[str, Any]:
    """Build the full merge wave plan JSON structure."""
    # Deduplicate by PR number (last one wins only if identical; here sort uniquely).
    dedup: dict[int, PrInfo] = {}
    for pr in prs:
        dedup[pr.number] = pr
    all_prs = sorted(dedup.values(), key=lambda p: p.number)

    warnings: list[str] = []
    for pr in all_prs:
        if pr.suspicious_paths:
            warnings.append(
                f"PR #{pr.number} had normalized/suspicious path(s): {list(pr.suspicious_paths)}"
            )

    if include_conflicting:
        plannable = all_prs
        needs_rebase: list[PrInfo] = []
    else:
        plannable = [p for p in all_prs if not p.needs_rebase]
        needs_rebase = [p for p in all_prs if p.needs_rebase]

    adj, hard_edges, soft_edges = build_overlap_graphs(plannable)
    waves_raw = color_merge_waves(plannable, adj)
    hotspots = compute_hotspots(all_prs)

    k_assumed_ceiling = kernel_budget is not None and kernel_current is None
    p_assumed_ceiling = privileged_budget is not None and privileged_current is None
    k_start = kernel_current if kernel_current is not None else (kernel_budget if kernel_budget is not None else 0)
    p_start = (
        privileged_current
        if privileged_current is not None
        else (privileged_budget if privileged_budget is not None else 0)
    )

    k_running = k_start
    p_running = p_start
    k_peak = k_start
    p_peak = p_start
    k_breached_any = False
    p_breached_any = False

    waves_out: list[dict[str, Any]] = []
    for wave_idx, members in enumerate(waves_raw, start=1):
        steps: list[dict[str, Any]] = []
        wave_k_breach = False
        wave_p_breach = False
        wave_k_delta = 0
        wave_p_delta = 0
        for pr in members:
            k_running += pr.kernel_loc_delta
            p_running += pr.privileged_loc_delta
            wave_k_delta += pr.kernel_loc_delta
            wave_p_delta += pr.privileged_loc_delta
            k_peak = max(k_peak, k_running)
            p_peak = max(p_peak, p_running)
            step_k_breach = kernel_budget is not None and k_running > kernel_budget
            step_p_breach = privileged_budget is not None and p_running > privileged_budget
            if step_k_breach:
                wave_k_breach = True
                k_breached_any = True
                warnings.append(
                    f"Wave {wave_idx} PR #{pr.number} breaches kernel budget: "
                    f"{k_running} > {kernel_budget} (delta {pr.kernel_loc_delta:+d})"
                )
            if step_p_breach:
                wave_p_breach = True
                p_breached_any = True
                warnings.append(
                    f"Wave {wave_idx} PR #{pr.number} breaches privileged budget: "
                    f"{p_running} > {privileged_budget} (delta {pr.privileged_loc_delta:+d})"
                )
            steps.append(
                {
                    "number": pr.number,
                    "title": pr.title,
                    "url": pr.url,
                    "head_ref": pr.head_ref,
                    "mergeable": pr.mergeable,
                    "merge_state_status": pr.merge_state_status,
                    "is_draft": pr.is_draft,
                    "kernel_loc_delta": pr.kernel_loc_delta,
                    "privileged_loc_delta": pr.privileged_loc_delta,
                    "kernel_loc_after": k_running,
                    "privileged_loc_after": p_running,
                    "kernel_breach": step_k_breach,
                    "privileged_breach": step_p_breach,
                    "hard_files": list(pr.hard_files),
                    "soft_files": list(pr.soft_files),
                }
            )
        waves_out.append(
            {
                "wave": wave_idx,
                "pr_count": len(members),
                "prs": [p.number for p in members],
                "kernel_loc_delta": wave_k_delta,
                "privileged_loc_delta": wave_p_delta,
                "kernel_loc_after": k_running,
                "privileged_loc_after": p_running,
                "kernel_breach": wave_k_breach,
                "privileged_breach": wave_p_breach,
                "steps": steps,
            }
        )

    needs_rebase_out = [
        {
            "number": p.number,
            "title": p.title,
            "url": p.url,
            "head_ref": p.head_ref,
            "mergeable": p.mergeable,
            "merge_state_status": p.merge_state_status,
            "kernel_loc_delta": p.kernel_loc_delta,
            "privileged_loc_delta": p.privileged_loc_delta,
            "hard_files": list(p.hard_files),
            "soft_files": list(p.soft_files),
        }
        for p in needs_rebase
    ]

    budget_ok = not k_breached_any and not p_breached_any

    return {
        "schema_version": SCHEMA_VERSION,
        "repo": repo,
        "summary": {
            "total_prs": len(all_prs),
            "plannable_prs": len(plannable),
            "needs_rebase_prs": len(needs_rebase),
            "wave_count": len(waves_out),
            "hard_conflict_edges": len(hard_edges),
            "soft_overlap_edges": len(soft_edges),
            "budget_ok": budget_ok,
            "kernel_budget_breached": k_breached_any,
            "privileged_budget_breached": p_breached_any,
        },
        "budgets": {
            "kernel": {
                "limit": kernel_budget,
                "starting_loc": k_start,
                "assumed_at_ceiling": k_assumed_ceiling,
                "ending_loc": k_running,
                "peak_loc": k_peak,
                "breached": k_breached_any,
                "source": kernel_budget_source,
            },
            "privileged": {
                "limit": privileged_budget,
                "starting_loc": p_start,
                "assumed_at_ceiling": p_assumed_ceiling,
                "ending_loc": p_running,
                "peak_loc": p_peak,
                "breached": p_breached_any,
                "source": privileged_budget_source,
            },
        },
        "waves": waves_out,
        "needs_rebase": needs_rebase_out,
        "conflict_edges": hard_edges,
        "soft_overlaps": soft_edges,
        "hotspots": hotspots,
        "warnings": warnings,
    }


def render_markdown(plan: dict[str, Any]) -> str:
    """Render a clean human-readable Markdown summary of the wave plan."""
    s = plan["summary"]
    kb = plan["budgets"]["kernel"]
    pb = plan["budgets"]["privileged"]
    lines: list[str] = [
        f"# PR Merge Wave Plan (`{plan['repo']}`)",
        "",
        f"- **Total PRs:** {s['total_prs']} ({s['plannable_prs']} plannable, {s['needs_rebase_prs']} needs rebase)",
        f"- **Merge Waves:** {s['wave_count']}",
        f"- **Hard Conflict Edges:** {s['hard_conflict_edges']} | **Soft Overlap Edges:** {s['soft_overlap_edges']}",
    ]

    def _fmt_budget(label: str, b: dict[str, Any]) -> str:
        if b["limit"] is None:
            return f"- **{label} Budget:** unset (net delta {b['ending_loc'] - b['starting_loc']:+d})"
        status = "BREACH" if b["breached"] else "OK"
        note = " (assumed at ceiling)" if b["assumed_at_ceiling"] else ""
        return (
            f"- **{label} Budget:** {status} — start `{b['starting_loc']}`, "
            f"peak `{b['peak_loc']}`, end `{b['ending_loc']}` / limit `{b['limit']}`{note}"
        )

    lines.append(_fmt_budget("Kernel", kb))
    lines.append(_fmt_budget("Privileged", pb))
    lines.append("")

    if not plan["waves"]:
        lines.append("_No plannable PRs._")
        lines.append("")
    else:
        for w in plan["waves"]:
            flags = []
            if w["kernel_breach"]:
                flags.append("KERNEL BREACH")
            if w["privileged_breach"]:
                flags.append("PRIVILEGED BREACH")
            flag_str = f" — **{' / '.join(flags)}**" if flags else ""
            lines.append(
                f"## Wave {w['wave']} ({w['pr_count']} PRs, kernel {w['kernel_loc_delta']:+d}, "
                f"priv {w['privileged_loc_delta']:+d}){flag_str}"
            )
            lines.append("")
            lines.append("| PR | Title | State | Kernel Δ | Priv Δ | Kernel After |")
            lines.append("|---:|---|---|---:|---:|---:|")
            for st in w["steps"]:
                title = st["title"].replace("|", "\\|")
                if len(title) > 64:
                    title = title[:61] + "..."
                state = f"{st['mergeable']}/{st['merge_state_status']}"
                k_after = f"{st['kernel_loc_after']}" + (" !" if st["kernel_breach"] else "")
                lines.append(
                    f"| #{st['number']} | {title} | {state} | {st['kernel_loc_delta']:+d} | "
                    f"{st['privileged_loc_delta']:+d} | {k_after} |"
                )
            lines.append("")

    if plan["needs_rebase"]:
        lines.append(f"## Needs Rebase ({len(plan['needs_rebase'])})")
        lines.append("")
        for p in plan["needs_rebase"]:
            lines.append(
                f"- **#{p['number']}** ({p['mergeable']}/{p['merge_state_status']}, "
                f"kernel {p['kernel_loc_delta']:+d}) — {p['title']}"
            )
        lines.append("")

    hard_hotspots = [h for h in plan["hotspots"]["hard"] if h["pr_count"] > 1][:10]
    soft_hotspots = [h for h in plan["hotspots"]["soft"] if h["pr_count"] > 1][:10]
    if hard_hotspots or soft_hotspots:
        lines.append("## Hotspots")
        lines.append("")
        if hard_hotspots:
            lines.append("**Hard conflicts (split waves):**")
            for h in hard_hotspots:
                pr_list = ", ".join(f"#{n}" for n in h["prs"])
                lines.append(f"- `{h['path']}` ({h['pr_count']} PRs: {pr_list})")
        if soft_hotspots:
            lines.append("**Soft shared files (auto-regenerable after rebase):**")
            for h in soft_hotspots:
                pr_list = ", ".join(f"#{n}" for n in h["prs"])
                lines.append(f"- `{h['path']}` ({h['pr_count']} PRs: {pr_list})")
        lines.append("")

    if plan["warnings"]:
        lines.append("## Warnings")
        lines.append("")
        for w in plan["warnings"]:
            lines.append(f"- {w}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _gh_run_json(cmd: list[str], *, timeout: int = DEFAULT_GH_TIMEOUT_SECONDS) -> Any:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Command timed out after {timeout}s: {' '.join(cmd)}") from exc
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({' '.join(cmd)}): {proc.stderr.strip()}")
    return json.loads(proc.stdout)


def fetch_pr_view(
    repo: str,
    number: int,
    *,
    fetch_diff: bool = False,
    timeout: int = DEFAULT_GH_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    cmd = ["gh", "pr", "view", str(number), "-R", repo, "--json", DEFAULT_GH_FIELDS]
    data = _gh_run_json(cmd, timeout=timeout)
    if fetch_diff:
        diff_cmd = ["gh", "pr", "diff", str(number), "-R", repo]
        try:
            proc = subprocess.run(diff_cmd, capture_output=True, text=True, check=False, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"Command timed out after {timeout}s: {' '.join(diff_cmd)}") from exc
        if proc.returncode == 0:
            data["diff"] = proc.stdout
    return data


def fetch_prs_live(
    repo: str,
    *,
    pr_numbers: Sequence[int] | None = None,
    open_limit: int = 100,
    fetch_diff: bool = False,
    workers: int = 8,
    timeout: int = DEFAULT_GH_TIMEOUT_SECONDS,
) -> list[dict[str, Any]]:
    if pr_numbers is None:
        listed = _gh_run_json(
            [
                "gh",
                "pr",
                "list",
                "-R",
                repo,
                "--state",
                "open",
                "--limit",
                str(open_limit),
                "--json",
                "number",
            ],
            timeout=timeout,
        )
        pr_numbers = [int(item["number"]) for item in listed]
    if not pr_numbers:
        return []
    with cf.ThreadPoolExecutor(max_workers=max(1, min(workers, len(pr_numbers)))) as ex:
        return list(
            ex.map(
                lambda n: fetch_pr_view(repo, n, fetch_diff=fetch_diff, timeout=timeout),
                pr_numbers,
            )
        )


def load_json_input(path: pathlib.Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load PR records and optional metadata from a JSON file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data, {}
    if isinstance(data, dict) and isinstance(data.get("prs"), list):
        meta = {k: v for k, v in data.items() if k != "prs"}
        return data["prs"], meta
    raise ValueError("JSON input must be a list of PR objects or an object with a 'prs' list.")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Plan conflict-free, budget-safe merge waves for open PRs."
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--from-json", type=pathlib.Path, help="Read PR data from a JSON file (offline mode).")
    src.add_argument("--prs", type=str, help="PR numbers/ranges, e.g. 1733..1763 or 1749,1750,1751.")
    src.add_argument("--open", action="store_true", help="Fetch open PRs via gh pr list.")

    p.add_argument("--repo", default=DEFAULT_REPO, help=f"GitHub repository (default: {DEFAULT_REPO}).")
    p.add_argument("--limit", type=int, default=100, help="Max open PRs to fetch with --open (default: 100).")
    p.add_argument("--fetch-diffs", action="store_true", help="Also run gh pr diff for hunk-accurate LOC deltas.")
    p.add_argument("--timeout", type=int, default=DEFAULT_GH_TIMEOUT_SECONDS, help=f"Timeout in seconds for each gh subprocess (default: {DEFAULT_GH_TIMEOUT_SECONDS}).")
    p.add_argument("--repo-root", type=pathlib.Path, default=pathlib.Path("."), help="Repo root for spec/*_budget/ auto-discovery.")
    p.add_argument("--kernel-budget", type=int, default=None, help="Override kernel LOC budget ceiling.")
    p.add_argument("--privileged-budget", type=int, default=None, help="Override privileged LOC budget ceiling.")
    p.add_argument("--kernel-current", type=int, default=None, help="Current kernel LOC (defaults to budget ceiling if set).")
    p.add_argument("--privileged-current", type=int, default=None, help="Current privileged LOC (defaults to budget ceiling if set).")
    p.add_argument("--include-conflicting", action="store_true", help="Include CONFLICTING/DIRTY PRs in wave coloring instead of needs_rebase.")
    p.add_argument("--strict-budget", action="store_true", help="Exit with code 2 if any step breaches kernel or privileged budget.")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON instead of Markdown.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    meta: dict[str, Any] = {}
    try:
        if args.timeout <= 0:
            raise ValueError("--timeout must be a positive integer.")
        if args.from_json is not None:
            raw_prs, meta = load_json_input(args.from_json)
        elif args.prs is not None:
            numbers = parse_pr_spec(args.prs)
            raw_prs = fetch_prs_live(
                args.repo,
                pr_numbers=numbers,
                fetch_diff=args.fetch_diffs,
                timeout=args.timeout,
            )
        else:
            if args.limit <= 0:
                raise ValueError("--limit must be a positive integer.")
            raw_prs = fetch_prs_live(
                args.repo,
                open_limit=args.limit,
                fetch_diff=args.fetch_diffs,
                timeout=args.timeout,
            )
        prs = [pr_from_dict(r) for r in raw_prs]
    except (ValueError, OSError, json.JSONDecodeError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    # Resolve budgets: CLI > JSON metadata > repo spec/*_budget/ auto-read > None.
    if args.kernel_budget is not None:
        k_budget, k_src = args.kernel_budget, "cli"
    elif _is_int(meta.get("kernel_budget")):
        k_budget, k_src = int(meta["kernel_budget"]), "json"
    else:
        auto_k = parse_budget_dir(args.repo_root / "spec" / "kernel_budget")
        k_budget, k_src = auto_k, ("spec/kernel_budget" if auto_k is not None else "unset")

    if args.privileged_budget is not None:
        p_budget, p_src = args.privileged_budget, "cli"
    elif _is_int(meta.get("privileged_budget")):
        p_budget, p_src = int(meta["privileged_budget"]), "json"
    else:
        auto_p = parse_budget_dir(args.repo_root / "spec" / "privileged_budget")
        p_budget, p_src = auto_p, ("spec/privileged_budget" if auto_p is not None else "unset")

    k_cur = (
        args.kernel_current
        if args.kernel_current is not None
        else (int(meta["kernel_current_loc"]) if _is_int(meta.get("kernel_current_loc")) else None)
    )
    p_cur = (
        args.privileged_current
        if args.privileged_current is not None
        else (int(meta["privileged_current_loc"]) if _is_int(meta.get("privileged_current_loc")) else None)
    )

    plan = plan_waves(
        prs,
        repo=str(meta.get("repo") or args.repo),
        kernel_budget=k_budget,
        privileged_budget=p_budget,
        kernel_current=k_cur,
        privileged_current=p_cur,
        kernel_budget_source=k_src,
        privileged_budget_source=p_src,
        include_conflicting=args.include_conflicting,
    )

    if args.json:
        print(json.dumps(plan, indent=2, sort_keys=False))
    else:
        sys.stdout.write(render_markdown(plan))

    if args.strict_budget and not plan["summary"]["budget_ok"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
