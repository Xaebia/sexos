#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""pr_autoforge.py — deterministic zero-conflict PR batcher & mechanical-conflict classifier.

Composes with `scripts/ci/pr_wave_planner.py` (reusing its canonical soft-shared
file rules, path normalization, and budget directory parser) to:

  1. Classify branches against a base ref via non-mutating
     `git merge-tree --write-tree --name-only` into:
       - CLEAN
       - MECHANICAL_ONLY (conflicts strictly inside auto-regenerable singletons)
       - CODE_CONFLICT (lists exact non-mechanical conflicting paths)
  2. Topologically pack disjoint CLEAN + MECHANICAL_ONLY PRs into merge waves
     ordering negative-LOC kernel donors FIRST so cumulative `kernel_loc_delta`
     never exceeds `max_budget_slack` at any prefix step.
  3. Emit a ready-to-run batch plan with exact `git merge` commands, triggered
     regeneration hooks (`scripts/update_abi_hashes.sh`, `pre_mq_gate.py`, etc.),
     and a `Closes` / `Integrates` manifest.

Pure Python 3 stdlib (zero external dependencies).

Examples:
  # Offline deterministic mode
  python3 scripts/ci/pr_autoforge.py --input-json candidates.json --max-budget-slack 20
  python3 scripts/ci/pr_autoforge.py --input-json candidates.json --json

  # Live git merge-tree scan over local refs
  python3 scripts/ci/pr_autoforge.py --live --base-ref origin/master --refs feat/a,feat/b
  python3 scripts/ci/pr_autoforge.py --live --input-json prs.json --base-ref origin/master --json
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import pathlib
import re
import shlex
import subprocess
import sys
from typing import Any, Iterable, Sequence

_CI_DIR = str(pathlib.Path(__file__).resolve().parent)
if _CI_DIR not in sys.path:
    sys.path.insert(0, _CI_DIR)

import pr_wave_planner as pwp  # noqa: E402

SCHEMA_VERSION = 1
SCHEMA_NAME = "sexos.pr_autoforge/1"
DEFAULT_BASE_REF = "origin/master"
DEFAULT_GIT_TIMEOUT_SECONDS = 30

CLASS_CLEAN = "CLEAN"
CLASS_MECHANICAL_ONLY = "MECHANICAL_ONLY"
CLASS_CODE_CONFLICT = "CODE_CONFLICT"
VALID_CLASSIFICATIONS = frozenset({CLASS_CLEAN, CLASS_MECHANICAL_ONLY, CLASS_CODE_CONFLICT})

_CLASS_RANK = {
    CLASS_CLEAN: 0,
    CLASS_MECHANICAL_ONLY: 1,
    CLASS_CODE_CONFLICT: 2,
}

# Re-export canonical constants from pr_wave_planner without duplicating definitions.
MECHANICAL_EXACT_FILES = pwp.SOFT_EXACT_FILES
MECHANICAL_PREFIXES = pwp.SOFT_PREFIXES

_PR_REF_NUM_RE = re.compile(r"(?:^|/)(?:pull/|pr[-_/]?)(\d+)(?:/|$)")
_STAGE_LINE_RE = re.compile(r"^[0-7]{6}\s+[0-9a-fA-F]{40,64}\s+[123]\t(.+)$")
_CONFLICT_MSG_RE = re.compile(r"^CONFLICT\s*\([^)]+\):\s*(.+)$")
_OID_RE = re.compile(r"^[0-9a-fA-F]{40,64}$")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_ref(ref: str, label: str = "ref") -> str:
    if not isinstance(ref, str) or not ref.strip():
        raise ValueError(f"{label} must be a non-empty string")
    cleaned = ref.strip()
    if cleaned.startswith("-") or any(ord(ch) < 32 or ch == "\x7f" for ch in cleaned):
        raise ValueError(f"Unsafe git {label}: {ref!r}")
    return cleaned


def _is_kernel_rs(path: str) -> bool:
    return path.startswith("kernel/src/") and path.endswith(".rs")


def is_mechanical_file(path: str) -> bool:
    """Return True iff normalized path is a mechanical auto-regenerable file."""
    norm, _ = pwp.normalize_repo_path(path)
    return bool(norm) and pwp.is_soft_shared_file(norm)


def classify_conflict_paths(
    conflicting_files: Iterable[str],
) -> tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Classify a set of conflicting paths into CLEAN / MECHANICAL_ONLY / CODE_CONFLICT.

    Returns ``(classification, all_sorted, mechanical_sorted, code_sorted)``.
    """
    all_paths: set[str] = set()
    mechanical: set[str] = set()
    code: set[str] = set()

    for raw in conflicting_files:
        if not isinstance(raw, str):
            continue
        norm, _ = pwp.normalize_repo_path(raw)
        if not norm:
            continue
        all_paths.add(norm)
        if pwp.is_soft_shared_file(norm):
            mechanical.add(norm)
        else:
            code.add(norm)

    all_sorted = tuple(sorted(all_paths))
    mech_sorted = tuple(sorted(mechanical))
    code_sorted = tuple(sorted(code))

    if not all_sorted:
        return CLASS_CLEAN, (), (), ()
    if not code_sorted:
        return CLASS_MECHANICAL_ONLY, all_sorted, mech_sorted, ()
    return CLASS_CODE_CONFLICT, all_sorted, mech_sorted, code_sorted


@dataclasses.dataclass(frozen=True)
class ConflictClassification:
    classification: str
    base_ref: str
    branch_ref: str
    tree_oid: str | None
    conflicting_files: tuple[str, ...]
    mechanical_conflicts: tuple[str, ...]
    code_conflicts: tuple[str, ...]
    messages: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "classification": self.classification,
            "base_ref": self.base_ref,
            "branch_ref": self.branch_ref,
            "tree_oid": self.tree_oid,
            "conflicting_files": list(self.conflicting_files),
            "mechanical_conflicts": list(self.mechanical_conflicts),
            "code_conflicts": list(self.code_conflicts),
            "messages": list(self.messages),
        }


def parse_merge_tree_name_only(stdout: str) -> tuple[str | None, list[str], list[str]]:
    """Parse stdout from `git merge-tree --write-tree --name-only`.

    Format on conflict (exit 1):
      line 0: <tree_oid>
      lines 1..k: conflicted file paths (one per line), ending at first blank line
      lines k+2..: optional informational messages (`Auto-merging ...`, `CONFLICT ...`)

    Also tolerates stage-prefixed entries (`<mode> <oid> <stage>\\t<path>`) if present.
    """
    lines = stdout.splitlines()
    if not lines:
        return None, [], []

    tree_oid = lines[0].strip() or None
    files: set[str] = set()
    messages: list[str] = []

    idx = 1
    while idx < len(lines) and lines[idx] != "":
        raw_line = lines[idx]
        stage_match = _STAGE_LINE_RE.match(raw_line)
        if stage_match:
            candidate = stage_match.group(1)
        else:
            candidate = raw_line
        norm, _ = pwp.normalize_repo_path(candidate)
        if norm:
            files.add(norm)
        idx += 1

    for line in lines[idx + 1 :]:
        stripped = line.strip()
        if stripped.startswith("CONFLICT"):
            messages.append(stripped)
            if not files:
                m = _CONFLICT_MSG_RE.match(stripped)
                if m:
                    body = m.group(1)
                    for marker in (" in ", " at "):
                        if marker in body:
                            norm, _ = pwp.normalize_repo_path(body.rsplit(marker, 1)[1].strip())
                            if norm:
                                files.add(norm)
                            break

    return tree_oid, sorted(files), messages


def _run_git(
    args: Sequence[str],
    *,
    repo_root: str | pathlib.Path = ".",
    timeout: int = DEFAULT_GIT_TIMEOUT_SECONDS,
) -> subprocess.CompletedProcess[str]:
    if not _is_int(timeout) or timeout <= 0:
        raise ValueError(f"timeout must be a positive integer, got {timeout!r}")
    cmd = ["git", "-c", "core.quotepath=false", *args]
    try:
        return subprocess.run(
            cmd,
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"git command timed out after {timeout}s: {' '.join(cmd)}") from exc
    except OSError as exc:
        raise RuntimeError(f"failed to invoke git: {exc}") from exc


def classify_conflict(
    base_ref: str,
    branch_ref: str,
    *,
    repo_root: str | pathlib.Path = ".",
    timeout: int = DEFAULT_GIT_TIMEOUT_SECONDS,
) -> ConflictClassification:
    """Classify a merge between `base_ref` and `branch_ref` via `git merge-tree`.

    Runs non-mutating `git merge-tree --write-tree --name-only <base_ref> <branch_ref>`.
    Returns `CLEAN`, `MECHANICAL_ONLY`, or `CODE_CONFLICT` with exact path breakdowns.
    """
    base = _validate_ref(base_ref, "base_ref")
    branch = _validate_ref(branch_ref, "branch_ref")

    proc = _run_git(
        ["merge-tree", "--write-tree", "--name-only", base, branch],
        repo_root=repo_root,
        timeout=timeout,
    )

    if proc.returncode == 0:
        tree_oid = proc.stdout.splitlines()[0].strip() if proc.stdout.strip() else None
        return ConflictClassification(
            classification=CLASS_CLEAN,
            base_ref=base,
            branch_ref=branch,
            tree_oid=tree_oid,
            conflicting_files=(),
            mechanical_conflicts=(),
            code_conflicts=(),
            messages=(),
        )

    if proc.returncode == 1:
        tree_oid, parsed_files, messages = parse_merge_tree_name_only(proc.stdout)
        if tree_oid and _OID_RE.match(tree_oid):
            cls, all_f, mech_f, code_f = classify_conflict_paths(parsed_files)
            if cls == CLASS_CLEAN:
                # Fail safe: git exited 1 (conflict) even if no paths could be parsed.
                cls = CLASS_CODE_CONFLICT
            return ConflictClassification(
                classification=cls,
                base_ref=base,
                branch_ref=branch,
                tree_oid=tree_oid,
                conflicting_files=all_f,
                mechanical_conflicts=mech_f,
                code_conflicts=code_f,
                messages=tuple(messages),
            )

    detail = (proc.stderr or proc.stdout or "").strip()
    raise RuntimeError(
        f"git merge-tree failed (exit {proc.returncode}) for {base}..{branch}: {detail}"
    )


def git_diff_stats(
    base_ref: str,
    branch_ref: str,
    *,
    repo_root: str | pathlib.Path = ".",
    timeout: int = DEFAULT_GIT_TIMEOUT_SECONDS,
) -> tuple[tuple[str, ...], int]:
    """Compute `(touched_files, kernel_loc_delta)` for `base_ref...branch_ref` via git."""
    base = _validate_ref(base_ref, "base_ref")
    branch = _validate_ref(branch_ref, "branch_ref")
    proc = _run_git(
        ["diff", "--numstat", "--no-renames", f"{base}...{branch}", "--"],
        repo_root=repo_root,
        timeout=timeout,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(
            f"git diff --numstat failed (exit {proc.returncode}) for {base}...{branch}: {detail}"
        )

    files: set[str] = set()
    kernel_delta = 0
    for line in proc.stdout.splitlines():
        parts = line.split("\t", 2)
        if len(parts) != 3:
            continue
        adds_s, dels_s, raw_path = parts
        norm, _ = pwp.normalize_repo_path(raw_path)
        if not norm:
            continue
        files.add(norm)
        if _is_kernel_rs(norm) and adds_s.isdigit() and dels_s.isdigit():
            kernel_delta += int(adds_s) - int(dels_s)

    return tuple(sorted(files)), kernel_delta


@dataclasses.dataclass(frozen=True)
class PrCandidate:
    number: int
    touched_files: tuple[str, ...]
    kernel_loc_delta: int
    classification: str
    title: str = ""
    branch_ref: str = ""
    conflicting_files: tuple[str, ...] = ()
    mechanical_conflicts: tuple[str, ...] = ()
    code_conflicts: tuple[str, ...] = ()

    @property
    def hard_files(self) -> tuple[str, ...]:
        return tuple(f for f in self.touched_files if not pwp.is_soft_shared_file(f))

    @property
    def mechanical_files(self) -> tuple[str, ...]:
        return tuple(f for f in self.touched_files if pwp.is_soft_shared_file(f))

    @property
    def effective_branch_ref(self) -> str:
        return self.branch_ref or f"refs/pull/{self.number}/head"


def _normalize_file_list(raw_files: Any) -> tuple[tuple[str, ...], int | None]:
    """Normalize a list of file paths or GitHub `{path, additions, deletions}` dicts."""
    if not isinstance(raw_files, (list, tuple)):
        return (), None
    seen: set[str] = set()
    kernel_delta = 0
    saw_stats = False
    for entry in raw_files:
        adds: Any = None
        dels: Any = None
        if isinstance(entry, str):
            raw_path = entry
        elif isinstance(entry, dict) and isinstance(entry.get("path"), str):
            raw_path = entry["path"]
            adds = entry.get("additions")
            dels = entry.get("deletions")
        else:
            continue
        norm, _ = pwp.normalize_repo_path(raw_path)
        if not norm:
            continue
        seen.add(norm)
        if _is_int(adds) and _is_int(dels):
            saw_stats = True
            if _is_kernel_rs(norm):
                kernel_delta += int(adds) - int(dels)
    return tuple(sorted(seen)), (kernel_delta if saw_stats else None)


def candidate_from_dict(raw: dict[str, Any]) -> PrCandidate:
    """Validate and convert a candidate dictionary into a `PrCandidate`."""
    if not isinstance(raw, dict):
        raise ValueError(f"Candidate must be a dict, got {type(raw).__name__}")
    raw_num = raw.get("number")
    if not _is_int(raw_num) or int(raw_num) <= 0:
        raise ValueError(f"Candidate 'number' must be a positive integer, got {raw_num!r}")
    number = int(raw_num)

    raw_files = raw.get("touched_files")
    if raw_files is None:
        raw_files = raw.get("files") or []
    touched_files, file_k_delta = _normalize_file_list(raw_files)

    k_delta_val = raw.get("kernel_loc_delta")
    if k_delta_val is None:
        k_delta_val = raw.get("kernel_delta")
    if k_delta_val is not None:
        if not _is_int(k_delta_val):
            raise ValueError(
                f"PR #{number} kernel_loc_delta must be an integer, got {k_delta_val!r}"
            )
        kernel_loc_delta = int(k_delta_val)
    elif isinstance(raw.get("diff"), str) and raw["diff"]:
        kernel_loc_delta, _ = pwp.parse_loc_deltas_from_diff(raw["diff"])
    elif file_k_delta is not None:
        kernel_loc_delta = file_k_delta
    else:
        kernel_loc_delta = 0

    raw_conflicts = raw.get("conflicting_files")
    raw_mech = raw.get("mechanical_conflicts")
    raw_code = raw.get("code_conflicts")
    combined_conflicts: list[str] = []
    for bucket in (raw_conflicts, raw_mech, raw_code):
        if isinstance(bucket, (list, tuple)):
            combined_conflicts.extend(str(x) for x in bucket if isinstance(x, str))

    inferred_cls, all_c, mech_c, code_c = classify_conflict_paths(combined_conflicts)

    raw_cls = raw.get("classification")
    if raw_cls is not None:
        classification = str(raw_cls).strip().upper()
        if classification not in VALID_CLASSIFICATIONS:
            raise ValueError(
                f"PR #{number} has invalid classification {raw_cls!r}; "
                f"expected one of {sorted(VALID_CLASSIFICATIONS)}"
            )
    elif combined_conflicts:
        classification = inferred_cls
    else:
        mergeable = str(raw.get("mergeable") or "").strip().upper()
        classification = CLASS_CODE_CONFLICT if mergeable == "CONFLICTING" else CLASS_CLEAN

    branch_ref = str(
        raw.get("branch_ref") or raw.get("head_ref") or raw.get("headRefName") or ""
    ).strip()

    # Ensure any reported conflicts also appear in touched_files for hook detection.
    merged_touched = tuple(sorted(set(touched_files) | set(all_c)))

    return PrCandidate(
        number=number,
        touched_files=merged_touched,
        kernel_loc_delta=kernel_loc_delta,
        classification=classification,
        title=str(raw.get("title") or "").strip(),
        branch_ref=branch_ref,
        conflicting_files=all_c,
        mechanical_conflicts=mech_c,
        code_conflicts=code_c,
    )


def _coerce_candidate(item: PrCandidate | dict[str, Any]) -> PrCandidate:
    if isinstance(item, PrCandidate):
        if item.classification not in VALID_CLASSIFICATIONS:
            raise ValueError(
                f"PR #{item.number} has invalid classification {item.classification!r}"
            )
        return item
    if isinstance(item, dict):
        return candidate_from_dict(item)
    raise ValueError(f"Expected PrCandidate or dict, got {type(item).__name__}")


def _build_merge_commands(
    pr: PrCandidate,
    *,
    wave_overlapped_soft: Iterable[str] = (),
) -> list[str]:
    """Build exact shell-quoted git merge commands for one PR step."""
    ref = pr.effective_branch_ref
    q_ref = shlex.quote(ref)
    label = f"autoforge: integrate PR #{pr.number}" + (f" ({pr.title})" if pr.title else "")
    q_msg = shlex.quote(label)

    overlapped = sorted(set(wave_overlapped_soft))
    if pr.classification == CLASS_CLEAN and not overlapped:
        return [f"git merge --no-ff --no-edit {q_ref} -m {q_msg}"]

    # MECHANICAL_ONLY or same-wave soft-file overlap: merge without committing,
    # reset overlapped/conflicted mechanical singletons to ours so wave
    # regeneration hooks rebuild them cleanly, then commit.
    cmds = [f"git merge --no-ff --no-commit {q_ref} || true"]
    mech_set: set[str] = set(overlapped)
    if pr.classification == CLASS_MECHANICAL_ONLY:
        mech_set.update(pr.mechanical_conflicts or pr.mechanical_files)
    for path in sorted(mech_set):
        cmds.append(f"git checkout --ours -- {shlex.quote(path)}")
        cmds.append(f"git add -- {shlex.quote(path)}")
    cmds.append(f"git commit --no-edit -m {q_msg}")
    return cmds


def _build_regeneration_hooks(wave_prs: Sequence[PrCandidate], base_ref: str) -> list[str]:
    """Determine exact mechanical regeneration and verification hooks for a wave."""
    all_files: set[str] = set()
    for pr in wave_prs:
        all_files.update(pr.touched_files)
        all_files.update(pr.conflicting_files)

    hooks: list[str] = []
    if "spec/abi_inputs.sha256" in all_files or any(
        f.startswith("spec/abi_inputs.d/") for f in all_files
    ):
        hooks.append("bash scripts/update_abi_hashes.sh")
    if "Cargo.lock" in all_files:
        hooks.append("cargo generate-lockfile --offline")
    if any(f.startswith("scripts/self_wait_pins.d/") for f in all_files):
        hooks.append("python3 scripts/self_wait_pin.py check")
    if any(
        _is_kernel_rs(f)
        or f.startswith("spec/kernel_budget/")
        or f.startswith("spec/privileged_budget/")
        for f in all_files
    ):
        hooks.append("python3 scripts/kernel_size.py")

    hooks.append(f"python3 scripts/pre_mq_gate.py --base {shlex.quote(base_ref)} --head HEAD")
    return hooks


def _build_manifest(prs: Sequence[PrCandidate]) -> dict[str, Any]:
    """Emit a `Closes` / `Integrates` manifest for a wave or full batch."""
    closes = [f"Closes #{pr.number}" for pr in prs]
    integrates = [
        (
            f"Integrates #{pr.number} "
            f"[{pr.classification}, kernel_loc_delta={pr.kernel_loc_delta:+d}]"
            + (f" — {pr.title}" if pr.title else "")
        )
        for pr in prs
    ]
    trailers = "\n".join([*integrates, "", *closes]).strip()
    return {
        "pr_numbers": [pr.number for pr in prs],
        "closes": closes,
        "integrates": integrates,
        "commit_trailers": trailers,
    }


def _collect_soft_overlaps(wave_prs: Sequence[PrCandidate]) -> dict[str, list[int]]:
    buckets: dict[str, list[int]] = collections.defaultdict(list)
    for pr in wave_prs:
        for path in pr.mechanical_files:
            buckets[path].append(pr.number)
    return {
        path: sorted(nums)
        for path, nums in sorted(buckets.items())
        if len(nums) >= 2
    }


def pack_wave(
    candidates: Sequence[PrCandidate | dict[str, Any]],
    max_budget_slack: int | None = None,
    *,
    base_ref: str = DEFAULT_BASE_REF,
    repo: str = pwp.DEFAULT_REPO,
    kernel_budget: int | None = None,
) -> dict[str, Any]:
    """Topologically pack disjoint CLEAN + MECHANICAL_ONLY PRs donor-first into waves.

    Invariants enforced on every wave:
      1. Zero `CODE_CONFLICT` PRs are ever scheduled into a merge wave.
      2. Within any wave, no two PRs touch the same non-mechanical (code) file.
      3. Negative-LOC kernel donors (`kernel_loc_delta < 0`) are ordered FIRST so
         cumulative `kernel_loc_delta` never exceeds `max_budget_slack` at any
         prefix step (negative donors are always allowed to reduce kernel LOC).
      4. PRs that overlap a hard file in Wave k cleanly defer to Wave k+1.
      5. PRs whose `kernel_loc_delta` still exceeds `max_budget_slack` even after
         all available donors land are emitted in `budget_deferred`.
    """
    if max_budget_slack is not None and not _is_int(max_budget_slack):
        raise ValueError(
            f"max_budget_slack must be an int or None, got {max_budget_slack!r}"
        )

    normalized: list[PrCandidate] = []
    seen_nums: set[int] = set()
    for raw in candidates:
        pr = _coerce_candidate(raw)
        if pr.number in seen_nums:
            raise ValueError(f"Duplicate candidate PR number: {pr.number}")
        seen_nums.add(pr.number)
        normalized.append(pr)

    eligible = [
        pr
        for pr in normalized
        if pr.classification in (CLASS_CLEAN, CLASS_MECHANICAL_ONLY)
    ]
    code_conflict_prs = sorted(
        (pr for pr in normalized if pr.classification == CLASS_CODE_CONFLICT),
        key=lambda p: p.number,
    )

    # Canonical donor-first priority order:
    # 1. Most negative kernel_loc_delta first (donors -> neutral -> smallest consumers)
    # 2. CLEAN before MECHANICAL_ONLY on ties
    # 3. PR number ascending for determinism
    remaining = sorted(
        eligible,
        key=lambda p: (p.kernel_loc_delta, _CLASS_RANK[p.classification], p.number),
    )

    waves_out: list[dict[str, Any]] = []
    packed_all: list[PrCandidate] = []
    running_delta = 0
    peak_delta = 0
    wave_idx = 0

    while remaining:
        wave_prs: list[PrCandidate] = []
        used_hard_files: set[str] = set()
        next_remaining: list[PrCandidate] = []

        for pr in remaining:
            pr_hard = set(pr.hard_files)
            if used_hard_files & pr_hard:
                next_remaining.append(pr)
                continue

            fits_budget = (
                max_budget_slack is None
                or pr.kernel_loc_delta < 0
                or (running_delta + pr.kernel_loc_delta) <= max_budget_slack
            )
            if not fits_budget:
                next_remaining.append(pr)
                continue

            wave_prs.append(pr)
            used_hard_files.update(pr_hard)
            running_delta += pr.kernel_loc_delta
            if running_delta > peak_delta:
                peak_delta = running_delta

        if not wave_prs:
            # Remaining PRs are blocked purely by budget slack (no more donors left).
            break

        wave_idx += 1
        # Reconstruct prefix trajectory for this wave from the start of the wave.
        wave_start_delta = running_delta - sum(p.kernel_loc_delta for p in wave_prs)
        step_cum = wave_start_delta
        wave_peak = wave_start_delta
        steps: list[dict[str, Any]] = []
        merge_sequence: list[str] = []
        seen_hard_check: set[str] = set()
        seen_wave_soft_files: set[str] = set()

        for pr in wave_prs:
            pr_hard = set(pr.hard_files)
            if seen_hard_check & pr_hard:
                raise AssertionError(
                    f"Internal invariant violation: overlapping hard files in wave {wave_idx}"
                )
            seen_hard_check.update(pr_hard)

            step_cum += pr.kernel_loc_delta
            if step_cum > wave_peak:
                wave_peak = step_cum
            if (
                max_budget_slack is not None
                and pr.kernel_loc_delta >= 0
                and step_cum > max_budget_slack
            ):
                raise AssertionError(
                    f"Internal invariant violation: step #{pr.number} exceeded slack "
                    f"({step_cum} > {max_budget_slack})"
                )

            wave_overlapped_soft = sorted(set(pr.mechanical_files) & seen_wave_soft_files)
            cmds = _build_merge_commands(pr, wave_overlapped_soft=wave_overlapped_soft)
            seen_wave_soft_files.update(pr.mechanical_files)
            merge_sequence.extend(cmds)
            steps.append(
                {
                    "number": pr.number,
                    "title": pr.title,
                    "branch_ref": pr.effective_branch_ref,
                    "classification": pr.classification,
                    "kernel_loc_delta": pr.kernel_loc_delta,
                    "cumulative_kernel_loc_delta": step_cum,
                    "remaining_budget_slack": (
                        (max_budget_slack - step_cum)
                        if max_budget_slack is not None
                        else None
                    ),
                    "touched_files": list(pr.touched_files),
                    "hard_files": list(pr.hard_files),
                    "mechanical_files": list(pr.mechanical_files),
                    "mechanical_conflicts": list(pr.mechanical_conflicts),
                    "wave_mechanical_overlaps": wave_overlapped_soft,
                    "merge_commands": cmds,
                }
            )

        hooks = _build_regeneration_hooks(wave_prs, base_ref)
        merge_sequence.extend(hooks)
        wave_manifest = _build_manifest(wave_prs)

        waves_out.append(
            {
                "wave": wave_idx,
                "pr_count": len(wave_prs),
                "prs": [p.number for p in wave_prs],
                "wave_kernel_loc_delta": sum(p.kernel_loc_delta for p in wave_prs),
                "cumulative_kernel_loc_delta_after": step_cum,
                "peak_kernel_loc_delta": wave_peak,
                "soft_overlaps": _collect_soft_overlaps(wave_prs),
                "steps": steps,
                "regeneration_hooks": hooks,
                "merge_sequence": merge_sequence,
                "manifest": wave_manifest,
            }
        )
        packed_all.extend(wave_prs)
        remaining = next_remaining

    budget_deferred_out: list[dict[str, Any]] = []
    for pr in sorted(remaining, key=lambda p: (p.kernel_loc_delta, p.number)):
        needed = (
            (running_delta + pr.kernel_loc_delta - max_budget_slack)
            if max_budget_slack is not None
            else 0
        )
        budget_deferred_out.append(
            {
                "number": pr.number,
                "title": pr.title,
                "branch_ref": pr.effective_branch_ref,
                "classification": pr.classification,
                "kernel_loc_delta": pr.kernel_loc_delta,
                "projected_cumulative_delta": running_delta + pr.kernel_loc_delta,
                "max_budget_slack": max_budget_slack,
                "needed_donor_loc": max(0, needed),
                "touched_files": list(pr.touched_files),
            }
        )

    code_conflicts_out = [
        {
            "number": pr.number,
            "title": pr.title,
            "branch_ref": pr.effective_branch_ref,
            "classification": pr.classification,
            "kernel_loc_delta": pr.kernel_loc_delta,
            "code_conflicts": list(pr.code_conflicts),
            "mechanical_conflicts": list(pr.mechanical_conflicts),
            "touched_files": list(pr.touched_files),
        }
        for pr in code_conflict_prs
    ]

    clean_count = sum(1 for p in normalized if p.classification == CLASS_CLEAN)
    mech_count = sum(1 for p in normalized if p.classification == CLASS_MECHANICAL_ONLY)
    code_count = len(code_conflict_prs)

    return {
        "schema_version": SCHEMA_VERSION,
        "schema": SCHEMA_NAME,
        "repo": repo,
        "base_ref": base_ref,
        "max_budget_slack": max_budget_slack,
        "kernel_budget": kernel_budget,
        "summary": {
            "total_candidates": len(normalized),
            "clean_count": clean_count,
            "mechanical_only_count": mech_count,
            "code_conflict_count": code_count,
            "packed_count": len(packed_all),
            "wave_count": len(waves_out),
            "budget_deferred_count": len(budget_deferred_out),
            "net_kernel_loc_delta": running_delta,
            "peak_kernel_loc_delta": peak_delta,
            "budget_safe": (
                max_budget_slack is None or peak_delta <= max_budget_slack
            ),
        },
        "waves": waves_out,
        "budget_deferred": budget_deferred_out,
        "code_conflicts": code_conflicts_out,
        "manifest": _build_manifest(packed_all),
    }


def discover_local_refs(
    repo_root: str | pathlib.Path,
    *,
    ref_prefix: str | None = None,
    base_ref: str = DEFAULT_BASE_REF,
    timeout: int = DEFAULT_GIT_TIMEOUT_SECONDS,
) -> list[str]:
    """List local git refs matching `ref_prefix` (or default PR ref prefixes)."""
    if ref_prefix is not None:
        prefixes = [_validate_ref(ref_prefix, "ref_prefix")]
    else:
        prefixes = ["refs/pull/", "refs/remotes/origin/pr/"]
    for prefix in prefixes:
        proc = _run_git(
            ["for-each-ref", "--format=%(refname)", "--", prefix],
            repo_root=repo_root,
            timeout=timeout,
        )
        if proc.returncode != 0:
            continue
        refs = [
            line.strip()
            for line in proc.stdout.splitlines()
            if line.strip() and line.strip() != base_ref
        ]
        if refs or ref_prefix is not None:
            return sorted(refs)
    return []


def infer_pr_number_from_ref(ref: str, fallback: int) -> int:
    m = _PR_REF_NUM_RE.search(ref)
    if m:
        num = int(m.group(1))
        if num > 0:
            return num
    return fallback


def scan_live_refs(
    refs: Sequence[str],
    *,
    base_ref: str = DEFAULT_BASE_REF,
    repo_root: str | pathlib.Path = ".",
    timeout: int = DEFAULT_GIT_TIMEOUT_SECONDS,
) -> list[PrCandidate]:
    """Classify and compute diff stats for live git refs against `base_ref`."""
    candidates: list[PrCandidate] = []
    used_nums: set[int] = set()
    next_synth = 1

    for ref in refs:
        num = infer_pr_number_from_ref(ref, next_synth)
        while num in used_nums:
            next_synth += 1
            num = next_synth
        used_nums.add(num)

        cls = classify_conflict(base_ref, ref, repo_root=repo_root, timeout=timeout)
        touched, k_delta = git_diff_stats(
            base_ref, ref, repo_root=repo_root, timeout=timeout
        )
        merged_touched = tuple(sorted(set(touched) | set(cls.conflicting_files)))
        candidates.append(
            PrCandidate(
                number=num,
                touched_files=merged_touched,
                kernel_loc_delta=k_delta,
                classification=cls.classification,
                title=ref,
                branch_ref=ref,
                conflicting_files=cls.conflicting_files,
                mechanical_conflicts=cls.mechanical_conflicts,
                code_conflicts=cls.code_conflicts,
            )
        )
    return candidates


def enrich_candidates_live(
    candidates: Sequence[PrCandidate],
    *,
    base_ref: str = DEFAULT_BASE_REF,
    repo_root: str | pathlib.Path = ".",
    timeout: int = DEFAULT_GIT_TIMEOUT_SECONDS,
) -> list[PrCandidate]:
    """Re-classify JSON candidates against live `base_ref` via `git merge-tree`."""
    enriched: list[PrCandidate] = []
    for pr in candidates:
        ref = pr.effective_branch_ref
        cls = classify_conflict(base_ref, ref, repo_root=repo_root, timeout=timeout)
        touched = pr.touched_files
        k_delta = pr.kernel_loc_delta
        if not touched:
            touched, diff_k = git_diff_stats(
                base_ref, ref, repo_root=repo_root, timeout=timeout
            )
            if k_delta == 0:
                k_delta = diff_k
        merged_touched = tuple(sorted(set(touched) | set(cls.conflicting_files)))
        enriched.append(
            PrCandidate(
                number=pr.number,
                touched_files=merged_touched,
                kernel_loc_delta=k_delta,
                classification=cls.classification,
                title=pr.title,
                branch_ref=ref,
                conflicting_files=cls.conflicting_files,
                mechanical_conflicts=cls.mechanical_conflicts,
                code_conflicts=cls.code_conflicts,
            )
        )
    return enriched


def load_input_json(path: pathlib.Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load candidate PR records and optional metadata from JSON."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data, {}
    if isinstance(data, dict) and isinstance(data.get("prs"), list):
        meta = {k: v for k, v in data.items() if k != "prs"}
        return data["prs"], meta
    if isinstance(data, dict) and isinstance(data.get("candidates"), list):
        meta = {k: v for k, v in data.items() if k != "candidates"}
        return data["candidates"], meta
    raise ValueError(
        "JSON input must be a list of PR objects or an object with a 'prs' or 'candidates' list."
    )


def render_table(plan: dict[str, Any]) -> str:
    """Render a concise human-readable table & executable batch plan."""
    s = plan["summary"]
    slack_str = (
        str(plan["max_budget_slack"])
        if plan["max_budget_slack"] is not None
        else "unlimited"
    )
    lines: list[str] = [
        f"PR Autoforge Batch Plan ({plan['repo']} @ {plan['base_ref']})",
        "=" * 72,
        (
            f"Candidates: {s['total_candidates']} "
            f"(CLEAN={s['clean_count']}, MECHANICAL_ONLY={s['mechanical_only_count']}, "
            f"CODE_CONFLICT={s['code_conflict_count']})"
        ),
        (
            f"Packed: {s['packed_count']} across {s['wave_count']} wave(s) | "
            f"Budget Deferred: {s['budget_deferred_count']} | "
            f"Max Slack: {slack_str} | Net Kernel Δ: {s['net_kernel_loc_delta']:+d} "
            f"(Peak: {s['peak_kernel_loc_delta']:+d})"
        ),
        "",
    ]

    if not plan["waves"]:
        lines.append("(No merge waves packed.)")
        lines.append("")
    else:
        for w in plan["waves"]:
            lines.append(
                f"Wave {w['wave']} ({w['pr_count']} PRs, wave Δ={w['wave_kernel_loc_delta']:+d}, "
                f"cumul Δ={w['cumulative_kernel_loc_delta_after']:+d})"
            )
            lines.append("-" * 72)
            lines.append(
                f"{'Step':>4}  {'PR':>6}  {'Class':<15}  {'Kern Δ':>7}  {'Cumul Δ':>7}  "
                f"{'Slack':>7}  Ref / Title"
            )
            for idx, st in enumerate(w["steps"], start=1):
                slack_cell = (
                    f"{st['remaining_budget_slack']:+d}"
                    if st["remaining_budget_slack"] is not None
                    else "-"
                )
                label = st["title"] or st["branch_ref"]
                if len(label) > 40:
                    label = label[:37] + "..."
                lines.append(
                    f"{idx:>4}  #{st['number']:<5}  {st['classification']:<15}  "
                    f"{st['kernel_loc_delta']:>+7d}  {st['cumulative_kernel_loc_delta']:>+7d}  "
                    f"{slack_cell:>7}  {label}"
                )
            if w["soft_overlaps"]:
                lines.append("  Soft overlaps (auto-regenerated):")
                for path, nums in w["soft_overlaps"].items():
                    lines.append(
                        f"    - {path} ({', '.join(f'#{n}' for n in nums)})"
                    )
            lines.append("  Merge sequence & hooks:")
            for cmd in w["merge_sequence"]:
                lines.append(f"    $ {cmd}")
            lines.append("  Manifest:")
            for mline in w["manifest"]["commit_trailers"].splitlines():
                lines.append(f"    {mline}")
            lines.append("")

    if plan["budget_deferred"]:
        lines.append(f"Budget Deferred ({len(plan['budget_deferred'])})")
        lines.append("-" * 72)
        for item in plan["budget_deferred"]:
            lines.append(
                f"  #{item['number']} ({item['classification']}, kernel Δ={item['kernel_loc_delta']:+d}, "
                f"needs {item['needed_donor_loc']} donor LOC) — {item['title'] or item['branch_ref']}"
            )
        lines.append("")

    if plan["code_conflicts"]:
        lines.append(f"Code Conflicts ({len(plan['code_conflicts'])})")
        lines.append("-" * 72)
        for item in plan["code_conflicts"]:
            paths = ", ".join(item["code_conflicts"]) or "(unresolved conflict)"
            lines.append(
                f"  #{item['number']} (kernel Δ={item['kernel_loc_delta']:+d}) — {paths}"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Deterministic zero-conflict PR batcher and mechanical-conflict classifier "
            "using `git merge-tree --write-tree --name-only`."
        )
    )
    p.add_argument(
        "--input-json",
        type=pathlib.Path,
        default=None,
        help="Offline deterministic JSON input (list of PRs or object with 'prs').",
    )
    p.add_argument(
        "--live",
        action="store_true",
        help=(
            "Classify branches against --base-ref via live `git merge-tree`. "
            "Scans --refs / --ref-prefix (or enriches --input-json PRs)."
        ),
    )
    p.add_argument(
        "--refs",
        type=str,
        default=None,
        help="Comma-separated local git refs to scan in --live mode.",
    )
    p.add_argument(
        "--ref-prefix",
        type=str,
        default=None,
        help="Git ref prefix to enumerate in --live mode (default: refs/pull/ then refs/remotes/origin/pr/).",
    )
    p.add_argument(
        "--base-ref",
        type=str,
        default=None,
        help=f"Base git ref for merge-tree & pre_mq_gate (default: {DEFAULT_BASE_REF}).",
    )
    p.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=pathlib.Path("."),
        help="Path to git repository root (default: current directory).",
    )
    p.add_argument(
        "--repo",
        type=str,
        default=None,
        help=f"Repository slug for plan metadata (default: {pwp.DEFAULT_REPO}).",
    )
    p.add_argument(
        "--max-budget-slack",
        type=int,
        default=None,
        help="Maximum allowed cumulative kernel_loc_delta headroom across prefix steps.",
    )
    p.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_GIT_TIMEOUT_SECONDS,
        help=f"Git subprocess timeout in seconds (default: {DEFAULT_GIT_TIMEOUT_SECONDS}).",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of human table.",
    )
    p.add_argument(
        "--strict",
        action="store_true",
        help="Exit 2 if any candidate has CODE_CONFLICT or is budget_deferred.",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.input_json is None and not args.live:
        parser.error("Provide --input-json PATH (offline mode) and/or --live (live git scan).")

    meta: dict[str, Any] = {}
    try:
        if args.timeout <= 0:
            raise ValueError("--timeout must be a positive integer.")

        base_ref = args.base_ref or DEFAULT_BASE_REF
        candidates: list[PrCandidate] = []

        if args.input_json is not None:
            raw_list, meta = load_input_json(args.input_json)
            if args.base_ref is None and isinstance(meta.get("base_ref"), str) and meta["base_ref"].strip():
                base_ref = meta["base_ref"].strip()
            candidates = [candidate_from_dict(item) for item in raw_list]
            if args.live:
                candidates = enrich_candidates_live(
                    candidates,
                    base_ref=base_ref,
                    repo_root=args.repo_root,
                    timeout=args.timeout,
                )
        elif args.live:
            if args.refs:
                refs = [r.strip() for r in args.refs.split(",") if r.strip()]
            else:
                refs = discover_local_refs(
                    args.repo_root,
                    ref_prefix=args.ref_prefix,
                    base_ref=base_ref,
                    timeout=args.timeout,
                )
            candidates = scan_live_refs(
                refs,
                base_ref=base_ref,
                repo_root=args.repo_root,
                timeout=args.timeout,
            )

        slack = args.max_budget_slack
        if slack is None:
            if _is_int(meta.get("max_budget_slack")):
                slack = int(meta["max_budget_slack"])
            elif _is_int(meta.get("kernel_budget")) and _is_int(meta.get("kernel_current_loc")):
                slack = int(meta["kernel_budget"]) - int(meta["kernel_current_loc"])

        repo = args.repo or str(meta.get("repo") or pwp.DEFAULT_REPO)
        kernel_budget = (
            int(meta["kernel_budget"])
            if _is_int(meta.get("kernel_budget"))
            else pwp.parse_budget_dir(args.repo_root / "spec" / "kernel_budget")
        )

        plan = pack_wave(
            candidates,
            max_budget_slack=slack,
            base_ref=base_ref,
            repo=repo,
            kernel_budget=kernel_budget,
        )
    except (ValueError, OSError, json.JSONDecodeError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(plan, indent=2, sort_keys=False))
    else:
        sys.stdout.write(render_table(plan))

    if args.strict and (plan["code_conflicts"] or plan["budget_deferred"]):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
