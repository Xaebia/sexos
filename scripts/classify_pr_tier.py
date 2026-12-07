#!/usr/bin/env python3
"""2-tier fast/system merge queue classifier and queue throughput simulator.

Classifies changed file paths into one of three SexOS merge-queue tiers:
  - fast-tier         (< 10 min target): docs, app-only changes, host-only crates,
                      fuzz seeds, A14 host simulators, and scripts/tests.
  - system-tier       (full QEMU/image gates): kernel, servers, shared/system crates,
                      Cargo.toml/Cargo.lock, workflows, image build scripts, and any
                      unknown path (fail-closed).
  - x17-hardware-tier (system gates + Hardware Replay L13 or x17-train receipt):
                      live hardware paths (kernel/src/hal/**, kernel/src/interrupts.rs,
                      servers/sexgpu-nv/**, servers/sexdisplay/**, servers/sexacpi/**,
                      servers/sexnet/**).

Also provides `--simulate-queue` to compare batching 30 mixed PRs through a
2-tier queue vs a single-tier queue against the 150-minute merge-queue timeout
on the Xaebia (60 jobs) + xirtus/sexos-surculus (20 jobs) runner pools.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import math
import os
import posixpath
import subprocess
import sys
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

TIER_FAST = "fast-tier"
TIER_SYSTEM = "system-tier"
TIER_X17_HARDWARE = "x17-hardware-tier"

TIER_RANK = {
    TIER_FAST: 0,
    TIER_SYSTEM: 1,
    TIER_X17_HARDWARE: 2,
}

# Live hardware paths requiring Hardware Replay (L13) or an x17-train receipt.
X17_HARDWARE_PREFIXES: Tuple[str, ...] = (
    "kernel/src/hal/",
    "servers/sexgpu-nv/",
    "servers/sexdisplay/",
    "servers/sexacpi/",
    "servers/sexnet/",
)

X17_HARDWARE_EXACT: frozenset[str] = frozenset(
    {
        "kernel/src/hal",
        "kernel/src/interrupts.rs",
    }
)

# Crates linked by kernel/ or servers/ (or foundational target/runtime crates).
# Changes to any crate in this set escalate to system-tier.
SYSTEM_LINKED_CRATES: frozenset[str] = frozenset(
    {
        "denim",
        "harness",
        "harness-template",
        "leeloo-keychain",
        "leeloo-wink",
        "sex-acp",
        "sex-amd-pm",
        "sex-app",
        "sex-bt",
        "sex-collar",
        "sex-config",
        "sex-crt",
        "sex-crypt",
        "sex-disk",
        "sex-font",
        "sex-gate",
        "sex-gpu-amd",
        "sex-gpu-intel",
        "sex-gpu-nv",
        "sex-graphics",
        "sex-hda-realtek",
        "sex-hid-touch",
        "sex-hotplug",
        "sex-hwdb",
        "sex-i2c-dw",
        "sex-icons",
        "sex-idle",
        "sex-ime",
        "sex-iommu",
        "sex-ipc",
        "sex-kernel-rules",
        "sex-keymap",
        "sex-laptop",
        "sex-libc",
        "sex-net",
        "sex-net-config",
        "sex-ntp",
        "sex-object-model",
        "sex-organize",
        "sex-pcipm",
        "sex-pdx",
        "sex-pkg",
        "sex-program-rules",
        "sex-rt721",
        "sex-shape",
        "sex-sof",
        "sex-std",
        "sex-theme",
        "sex-thunderbolt",
        "sex-time",
        "sex-tls",
        "sex-trust-config",
        "sex-uvc",
        "sex-vmd",
        "sex-volumes",
        "sex-vt",
        "sex-wifi",
        "sexfs",
        "silkbar-model",
        "voyeur",
    }
)

# Exact root/build/CI files that always require system-tier.
SYSTEM_EXACT_FILES: frozenset[str] = frozenset(
    {
        "Cargo.toml",
        "Cargo.lock",
        "rust-toolchain.toml",
        "scripts/ci_image_pack.sh",
        "scripts/master_runtime_gate.sh",
        "scripts/compose_edition.py",
        "scripts/ci_scope.sh",
        "scripts/ci_paths.sh",
        "scripts/ci_paths.conf",
        "scripts/update_abi_hashes.sh",
        "scripts/build_libcxx.sh",
    }
)

SYSTEM_GLOB_PATTERNS: Tuple[str, ...] = (
    "x86_64-sex*.json",
    "scripts/build_*.sh",
    "scripts/build_*.py",
    "scripts/*_image_*.sh",
    "scripts/*_image_*.py",
)

SYSTEM_PREFIXES: Tuple[str, ...] = (
    "kernel/",
    "servers/",
    ".github/workflows/",
    ".github/actions/",
    "tools/sexbuild/",
    "scripts/ci/",
    "patches/",
    "spec/",
)

# Paths that also trigger the native LLVM cross-build job in ci.yml.
LLVM_JOB_PREFIXES: Tuple[str, ...] = (
    "scripts/selfbuild/",
    "patches/llvm-sexos/",
    "patches/rust-std/",
    "crates/sex-std/",
    "crates/sex-libc/",
)

LLVM_JOB_EXACT: frozenset[str] = frozenset(
    {
        "scripts/build_libcxx.sh",
        "scripts/sex_std_source.py",
        "x86_64-sex-std.json",
    }
)

# A14 host simulator prefixes/globs eligible for fast-tier.
A14_SIM_PREFIXES: Tuple[str, ...] = (
    "scripts/a14/",
    "tools/a14/",
    "sim/a14/",
)

A14_SIM_GLOBS: Tuple[str, ...] = (
    "scripts/a14_*.py",
    "scripts/a14_*.sh",
    "tools/a14_*.py",
)

# Exact job names from .github/workflows/ci.yml.
FAST_DOCS_JOBS: Tuple[str, ...] = ("changes",)
FAST_CODE_JOBS: Tuple[str, ...] = ("changes", "host")
SYSTEM_TIER_JOBS: Tuple[str, ...] = (
    "changes",
    "host",
    "truth",
    "image",
    "editions",
    "boot",
    "web",
    "desktop",
    "devices",
    "crossdress-linux",
    "programs",
    "media",
    "editor",
    "crash",
    "profiles",
    "input-payload-proof",
    "js-jit",
    "recording",
    "productivity",
    "terminal-editor",
    "documents-pictures",
    "reading",
    "places",
    "leaks",
    "latency",
    "denim-double",
    "wild-linker",
    "build",
)

ESTIMATED_MINUTES_FAST_DOCS = 2
ESTIMATED_MINUTES_FAST_CODE = 8
ESTIMATED_MINUTES_SYSTEM = 75
ESTIMATED_MINUTES_SYSTEM_LLVM = 95
ESTIMATED_MINUTES_X17 = 90


@dataclass(frozen=True)
class PathDecision:
    path: str
    tier: str
    rule: str


@dataclass(frozen=True)
class ClassificationResult:
    tier: str
    required_jobs: Tuple[str, ...]
    estimated_minutes: int
    needs_x17_or_replay: bool
    reason: str
    matched_paths_count: int
    escalating_paths: Tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "tier": self.tier,
            "required_jobs": list(self.required_jobs),
            "estimated_minutes": self.estimated_minutes,
            "needs_x17_or_replay": self.needs_x17_or_replay,
            "reason": self.reason,
            "matched_paths_count": self.matched_paths_count,
            "escalating_paths": list(self.escalating_paths),
        }

    def to_github_output(self) -> str:
        # Single-line values safe for $GITHUB_OUTPUT.
        safe_reason = self.reason.replace("\r", " ").replace("\n", " ")
        lines = [
            f"tier={self.tier}",
            f"required_jobs={','.join(self.required_jobs)}",
            f"estimated_minutes={self.estimated_minutes}",
            f"needs_x17_or_replay={'true' if self.needs_x17_or_replay else 'false'}",
            f"reason={safe_reason}",
        ]
        return "\n".join(lines) + "\n"


def normalize_path(raw: str) -> str:
    """Normalize a repository-relative path deterministically."""
    cleaned = raw.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    cleaned = cleaned.lstrip("/")
    if not cleaned:
        return ""
    norm = posixpath.normpath(cleaned)
    if norm == ".":
        return ""
    return norm


def _is_llvm_trigger(path: str) -> bool:
    if path in LLVM_JOB_EXACT:
        return True
    return any(path.startswith(prefix) for prefix in LLVM_JOB_PREFIXES)


def classify_path(raw_path: str) -> PathDecision:
    """Classify a single repository-relative path with fail-closed semantics."""
    path = normalize_path(raw_path)
    if not path or path.startswith("../") or path == "..":
        return PathDecision(
            path=raw_path.strip(),
            tier=TIER_SYSTEM,
            rule="invalid-or-parent-path (fail-closed)",
        )

    # 1. Live hardware paths -> x17-hardware-tier.
    if path in X17_HARDWARE_EXACT or any(
        path.startswith(prefix) for prefix in X17_HARDWARE_PREFIXES
    ):
        return PathDecision(
            path=path,
            tier=TIER_X17_HARDWARE,
            rule="live-hardware-path",
        )

    # 2. Explicit system-tier paths.
    if path in SYSTEM_EXACT_FILES:
        return PathDecision(
            path=path,
            tier=TIER_SYSTEM,
            rule="system-build-or-manifest",
        )
    if any(path.startswith(prefix) for prefix in SYSTEM_PREFIXES):
        return PathDecision(
            path=path,
            tier=TIER_SYSTEM,
            rule="system-subsystem-or-ci",
        )
    if any(fnmatch.fnmatch(path, pat) for pat in SYSTEM_GLOB_PATTERNS):
        return PathDecision(
            path=path,
            tier=TIER_SYSTEM,
            rule="system-image-or-target-script",
        )

    # 3. Crates: kernel/server-linked -> system-tier; host-only -> fast-tier.
    if path.startswith("crates/"):
        parts = path.split("/")
        if len(parts) >= 3 and parts[1]:
            crate_name = parts[1]
            if crate_name in SYSTEM_LINKED_CRATES:
                return PathDecision(
                    path=path,
                    tier=TIER_SYSTEM,
                    rule=f"system-linked-crate ({crate_name})",
                )
            return PathDecision(
                path=path,
                tier=TIER_FAST,
                rule=f"host-only-crate ({crate_name})",
            )
        return PathDecision(
            path=path,
            tier=TIER_SYSTEM,
            rule="unknown-crates-root-path (fail-closed)",
        )

    # 4. Explicit fast-tier paths.
    if path.startswith("docs/"):
        return PathDecision(path=path, tier=TIER_FAST, rule="docs")
    if path.startswith("apps/"):
        return PathDecision(path=path, tier=TIER_FAST, rule="app-only")
    if path.startswith("fuzz/seeds/"):
        return PathDecision(path=path, tier=TIER_FAST, rule="fuzz-seeds")
    if path.startswith("scripts/tests/"):
        return PathDecision(path=path, tier=TIER_FAST, rule="scripts-tests")
    if any(path.startswith(prefix) for prefix in A14_SIM_PREFIXES) or any(
        fnmatch.fnmatch(path, pat) for pat in A14_SIM_GLOBS
    ):
        return PathDecision(path=path, tier=TIER_FAST, rule="a14-host-simulator")

    # 5. Unknown path -> fail-closed to system-tier.
    return PathDecision(
        path=path,
        tier=TIER_SYSTEM,
        rule="unknown-path (fail-closed)",
    )


def _format_sample(paths: Sequence[str], limit: int = 3) -> str:
    shown = list(paths[:limit])
    extra = len(paths) - len(shown)
    if extra > 0:
        return f"{', '.join(shown)} (+{extra} more)"
    return ", ".join(shown)


def classify_paths(paths: Iterable[str]) -> ClassificationResult:
    """Classify a collection of changed paths into a deterministic merge-queue tier."""
    normalized = sorted({normalize_path(p) for p in paths if p and p.strip()})
    if not normalized:
        return ClassificationResult(
            tier=TIER_SYSTEM,
            required_jobs=SYSTEM_TIER_JOBS,
            estimated_minutes=ESTIMATED_MINUTES_SYSTEM,
            needs_x17_or_replay=False,
            reason="No changed paths provided; defaulting fail-closed to system-tier.",
            matched_paths_count=0,
            escalating_paths=(),
        )

    decisions = [classify_path(p) for p in normalized]
    highest_rank = max(TIER_RANK[d.tier] for d in decisions)
    tier = next(t for t, r in TIER_RANK.items() if r == highest_rank)

    escalating = tuple(d.path for d in decisions if d.tier == tier)
    escalating_rules = sorted({d.rule for d in decisions if d.tier == tier})

    if tier == TIER_FAST:
        all_docs = all(d.rule == "docs" for d in decisions)
        jobs = FAST_DOCS_JOBS if all_docs else FAST_CODE_JOBS
        est = ESTIMATED_MINUTES_FAST_DOCS if all_docs else ESTIMATED_MINUTES_FAST_CODE
        reason = (
            f"All {len(decisions)} path(s) match fast-tier ({', '.join(escalating_rules)}): "
            f"{_format_sample(escalating)}."
        )
        return ClassificationResult(
            tier=TIER_FAST,
            required_jobs=jobs,
            estimated_minutes=est,
            needs_x17_or_replay=False,
            reason=reason,
            matched_paths_count=len(decisions),
            escalating_paths=escalating,
        )

    needs_llvm = any(_is_llvm_trigger(d.path) for d in decisions)
    jobs_list = list(SYSTEM_TIER_JOBS)
    if needs_llvm:
        # Insert llvm-sexos before final build aggregator job.
        jobs_list.insert(-1, "llvm-sexos")
    jobs = tuple(jobs_list)

    if tier == TIER_X17_HARDWARE:
        est = ESTIMATED_MINUTES_X17 + (20 if needs_llvm else 0)
        reason = (
            f"Escalated to x17-hardware-tier ({', '.join(escalating_rules)}); "
            f"requires Hardware Replay (L13) or x17-train receipt for: "
            f"{_format_sample(escalating)}."
        )
        return ClassificationResult(
            tier=TIER_X17_HARDWARE,
            required_jobs=jobs,
            estimated_minutes=est,
            needs_x17_or_replay=True,
            reason=reason,
            matched_paths_count=len(decisions),
            escalating_paths=escalating,
        )

    est = ESTIMATED_MINUTES_SYSTEM_LLVM if needs_llvm else ESTIMATED_MINUTES_SYSTEM
    reason = (
        f"Escalated to system-tier ({', '.join(escalating_rules)}): "
        f"{_format_sample(escalating)}."
    )
    return ClassificationResult(
        tier=TIER_SYSTEM,
        required_jobs=jobs,
        estimated_minutes=est,
        needs_x17_or_replay=False,
        reason=reason,
        matched_paths_count=len(decisions),
        escalating_paths=escalating,
    )


def get_git_diff_paths(diff_spec: str, cwd: Optional[str] = None) -> List[str]:
    """Return changed file paths from `git diff --no-renames --name-only <diff_spec>`."""
    cmd = ["git", "diff", "--no-renames", "--name-only", diff_spec]
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


@dataclass(frozen=True)
class SimulatedBatch:
    batch_id: str
    lane: str
    pool: str
    pr_count: int
    slots_used: int
    start_min: int
    run_min: int
    finish_min: int
    timed_out: bool


def _schedule_pool_batches(
    batch_specs: Sequence[Tuple[str, str, int, int, int]],
    pool_name: str,
    pool_slots: int,
    timeout_minutes: int,
) -> List[SimulatedBatch]:
    """Deterministic greedy earliest-start slot scheduler on one runner pool.

    Each item in batch_specs is (batch_id, lane, pr_count, slots_needed, run_min).
    If a batch requests more slots than pool_slots, it uses pool_slots and scales
    run_min proportionally by ceil(slots_needed / pool_slots) overhead factor.
    """
    # Track finish times of active (slots, finish_min) reservations.
    active: List[Tuple[int, int]] = []
    results: List[SimulatedBatch] = []

    for batch_id, lane, pr_count, req_slots, base_run_min in batch_specs:
        if req_slots <= pool_slots:
            slots = req_slots
            run_min = base_run_min
        else:
            slots = pool_slots
            # Overflow pool with fewer slots serializes excess jobs proportionally.
            scale = req_slots / float(pool_slots)
            run_min = int(math.ceil(base_run_min * (0.6 + 0.4 * scale)))

        t = 0
        while True:
            used = sum(s for s, fin in active if fin > t)
            if used + slots <= pool_slots:
                break
            next_times = [fin for _, fin in active if fin > t]
            t = min(next_times)

        finish = t + run_min
        active.append((slots, finish))
        results.append(
            SimulatedBatch(
                batch_id=batch_id,
                lane=lane,
                pool=pool_name,
                pr_count=pr_count,
                slots_used=slots,
                start_min=t,
                run_min=run_min,
                finish_min=finish,
                timed_out=finish > timeout_minutes,
            )
        )

    return results


def _chunk_counts(total: int, batch_size: int) -> List[int]:
    if total <= 0:
        return []
    full, rem = divmod(total, batch_size)
    counts = [batch_size] * full
    if rem:
        counts.append(rem)
    return counts


def simulate_queue(
    total_prs: int = 30,
    fast_ratio: float = 0.60,
    x17_ratio: float = 0.10,
    xaebia_slots: int = 60,
    fork_slots: int = 20,
    timeout_minutes: int = 150,
    single_batch_size: int = 4,
    fast_batch_size: int = 6,
    system_batch_size: int = 4,
    fast_run_min: int = 8,
    system_run_min: int = 75,
    fast_jobs_per_batch: int = 2,
    system_jobs_per_batch: int = 27,
) -> dict:
    """Simulate batching mixed PRs through a single-tier vs 2-tier merge queue.

    Models the Xaebia/sexos (60 jobs) main pool and xirtus/sexos-surculus (20 jobs)
    overflow pool against GitHub's 150-minute merge-queue timeout (#1198).
    """
    if total_prs <= 0:
        raise ValueError("total_prs must be positive")
    if not (0.0 <= fast_ratio <= 1.0 and 0.0 <= x17_ratio <= 1.0):
        raise ValueError("ratios must be in [0.0, 1.0]")
    if fast_ratio + x17_ratio > 1.0 + 1e-9:
        raise ValueError("fast_ratio + x17_ratio must be <= 1.0")

    fast_prs = int(round(total_prs * fast_ratio))
    x17_prs = int(round(total_prs * x17_ratio))
    system_prs = max(0, total_prs - fast_prs - x17_prs)
    # Reconcile rounding so fast + system + x17 == total_prs.
    while fast_prs + system_prs + x17_prs > total_prs:
        if fast_prs > 0:
            fast_prs -= 1
        elif x17_prs > 0:
            x17_prs -= 1

    # --- Single-tier queue (status quo: every PR runs full system CI on Xaebia) ---
    single_counts = _chunk_counts(total_prs, single_batch_size)
    single_specs = [
        (f"single-{i + 1}", "system", cnt, system_jobs_per_batch, system_run_min)
        for i, cnt in enumerate(single_counts)
    ]
    single_batches = _schedule_pool_batches(
        single_specs,
        pool_name="xaebia",
        pool_slots=xaebia_slots,
        timeout_minutes=timeout_minutes,
    )

    single_completed_prs = sum(b.pr_count for b in single_batches if not b.timed_out)
    single_timed_out_batches = sum(1 for b in single_batches if b.timed_out)
    single_timed_out_prs = sum(b.pr_count for b in single_batches if b.timed_out)
    single_max_min = max((b.finish_min for b in single_batches), default=0)
    single_total_wall = single_max_min
    single_job_minutes = sum(b.slots_used * b.run_min for b in single_batches)
    # Effective throughput counts only PRs that land before the queue timeout.
    single_prs_per_day = (
        round((single_completed_prs / float(single_total_wall)) * 1440.0, 1)
        if single_total_wall > 0
        else 0.0
    )

    # --- Two-tier queue (fast lane + system lane across Xaebia + fork overflow) ---
    fast_counts = _chunk_counts(fast_prs, fast_batch_size)
    system_lane_prs = system_prs + x17_prs
    sys_counts = _chunk_counts(system_lane_prs, system_batch_size)

    # Split system batches across Xaebia and sexos-surculus overflow pool when enabled.
    xaebia_sys_specs: List[Tuple[str, str, int, int, int]] = []
    fork_sys_specs: List[Tuple[str, str, int, int, int]] = []
    xaebia_capacity_batches = max(1, xaebia_slots // system_jobs_per_batch)

    for i, cnt in enumerate(sys_counts):
        spec = (f"sys-{i + 1}", "system", cnt, system_jobs_per_batch, system_run_min)
        if fork_slots > 0 and i >= xaebia_capacity_batches and len(fork_sys_specs) < len(xaebia_sys_specs):
            fork_sys_specs.append(spec)
        else:
            xaebia_sys_specs.append(spec)

    # Fast batches share Xaebia's spare slots alongside system batches.
    fast_specs = [
        (f"fast-{i + 1}", "fast", cnt, fast_jobs_per_batch, fast_run_min)
        for i, cnt in enumerate(fast_counts)
    ]

    two_tier_xaebia = _schedule_pool_batches(
        xaebia_sys_specs + fast_specs,
        pool_name="xaebia",
        pool_slots=xaebia_slots,
        timeout_minutes=timeout_minutes,
    )
    two_tier_fork = (
        _schedule_pool_batches(
            fork_sys_specs,
            pool_name="sexos-surculus",
            pool_slots=fork_slots,
            timeout_minutes=timeout_minutes,
        )
        if fork_slots > 0 and fork_sys_specs
        else []
    )
    two_tier_batches = two_tier_xaebia + two_tier_fork

    two_completed_prs = sum(b.pr_count for b in two_tier_batches if not b.timed_out)
    two_timed_out_batches = sum(1 for b in two_tier_batches if b.timed_out)
    two_timed_out_prs = sum(b.pr_count for b in two_tier_batches if b.timed_out)
    fast_only = [b for b in two_tier_batches if b.lane == "fast"]
    sys_only = [b for b in two_tier_batches if b.lane == "system"]
    two_max_fast = max((b.finish_min for b in fast_only), default=0)
    two_max_sys = max((b.finish_min for b in sys_only), default=0)
    two_max_min = max((b.finish_min for b in two_tier_batches), default=0)
    two_job_minutes = sum(b.slots_used * b.run_min for b in two_tier_batches)
    two_prs_per_day = (
        round((two_completed_prs / float(two_max_min)) * 1440.0, 1)
        if two_max_min > 0
        else 0.0
    )
    two_within_timeout = two_timed_out_batches == 0 and two_max_min <= timeout_minutes

    job_minutes_saved_pct = (
        round((1.0 - (two_job_minutes / float(single_job_minutes))) * 100.0, 1)
        if single_job_minutes > 0
        else 0.0
    )
    speedup = (
        round(single_total_wall / float(two_max_min), 2)
        if two_max_min > 0
        else 0.0
    )

    return {
        "config": {
            "total_prs": total_prs,
            "tier_mix": {
                "fast_tier": fast_prs,
                "system_tier": system_prs,
                "x17_hardware_tier": x17_prs,
            },
            "xaebia_slots": xaebia_slots,
            "fork_slots": fork_slots,
            "timeout_minutes": timeout_minutes,
            "single_batch_size": single_batch_size,
            "fast_batch_size": fast_batch_size,
            "system_batch_size": system_batch_size,
        },
        "single_tier": {
            "batches": len(single_batches),
            "completed_prs": single_completed_prs,
            "timed_out_batches": single_timed_out_batches,
            "timed_out_prs": single_timed_out_prs,
            "max_batch_minutes": single_max_min,
            "total_wall_minutes": single_total_wall,
            "total_job_minutes": single_job_minutes,
            "prs_per_day": single_prs_per_day,
            "within_timeout": single_timed_out_batches == 0 and single_max_min <= timeout_minutes,
        },
        "two_tier": {
            "fast_batches": len(fast_only),
            "system_batches": len(sys_only),
            "completed_prs": two_completed_prs,
            "timed_out_batches": two_timed_out_batches,
            "timed_out_prs": two_timed_out_prs,
            "max_fast_batch_minutes": two_max_fast,
            "max_system_batch_minutes": two_max_sys,
            "max_batch_minutes": two_max_min,
            "total_wall_minutes": two_max_min,
            "total_job_minutes": two_job_minutes,
            "prs_per_day": two_prs_per_day,
            "within_timeout": two_within_timeout,
            "meets_target_30_per_day": two_within_timeout and two_prs_per_day >= 30.0,
        },
        "comparison": {
            "wall_speedup_factor": speedup,
            "runner_job_minutes_saved_pct": job_minutes_saved_pct,
            "timeouts_eliminated": single_timed_out_batches > 0 and two_timed_out_batches == 0,
        },
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Classify SexOS PR paths into 2-tier merge-queue tiers or simulate queue throughput."
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="Changed file paths to classify (repository-relative).",
    )
    parser.add_argument(
        "--git-diff",
        metavar="BASE..HEAD",
        help="Read changed paths from `git diff --no-renames --name-only BASE..HEAD`.",
    )
    parser.add_argument(
        "--stdin",
        action="store_true",
        help="Read newline-separated changed file paths from stdin.",
    )
    parser.add_argument(
        "--format",
        choices=("json", "github-output"),
        default="json",
        help="Output format (default: json).",
    )
    parser.add_argument(
        "--github-output",
        metavar="FILE",
        help="Append GitHub Actions output key=value lines to FILE (e.g. $GITHUB_OUTPUT).",
    )
    parser.add_argument(
        "--simulate-queue",
        action="store_true",
        help="Run the 30-PR 2-tier vs single-tier merge-queue throughput simulator.",
    )
    parser.add_argument(
        "--prs",
        type=int,
        default=30,
        help="Total mixed PRs to simulate in --simulate-queue mode (default: 30).",
    )
    parser.add_argument(
        "--xaebia-slots",
        type=int,
        default=60,
        help="Concurrent runner slots on Xaebia/sexos (default: 60).",
    )
    parser.add_argument(
        "--fork-slots",
        type=int,
        default=20,
        help="Concurrent runner slots on xirtus/sexos-surculus (default: 20).",
    )
    parser.add_argument(
        "--timeout-minutes",
        type=int,
        default=150,
        help="Merge-queue batch timeout in minutes (default: 150).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.simulate_queue:
        report = simulate_queue(
            total_prs=args.prs,
            xaebia_slots=args.xaebia_slots,
            fork_slots=args.fork_slots,
            timeout_minutes=args.timeout_minutes,
        )
        print(json.dumps(report, indent=2))
        return 0

    paths: List[str] = list(args.paths)
    if args.git_diff:
        paths.extend(get_git_diff_paths(args.git_diff))
    if args.stdin:
        paths.extend(line.strip() for line in sys.stdin if line.strip())

    result = classify_paths(paths)

    if args.github_output:
        gh_text = result.to_github_output()
        with open(args.github_output, "a", encoding="utf-8") as fh:
            fh.write(gh_text)

    if args.format == "github-output":
        sys.stdout.write(result.to_github_output())
    else:
        print(json.dumps(result.to_dict(), indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
