#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Conflict-free, budget-safe x17 wave planner for micro_train.py.

Partitions candidate PRs into maximal disjoint waves using Welsh-Powell graph
coloring (largest-degree-first, tie-broken by shrinking kernel-LOC first, then
privileged-LOC, then PR number). Mechanical auto-regen / additive files are
tracked separately as `soft_overlaps` instead of creating hard conflict edges.

Integrates directly with `scripts/x17/micro_train.py`:
  - Auto-reads `kernel_code_budget` and `privileged_code_budget` from
    `spec/kernel_budget/*.toml` and `spec/privileged_budget/*.toml`.
  - Discovers matching `scripts/x17/checks/pr-<N>.toml` files per PR.
  - Emits exact ready-to-run `python3 scripts/x17/micro_train.py ...` commands
    and optional structured JSON manifest (`--write-manifest`).

Exit codes:
  0  Success (or budget check passed)
  1  CLI, input, DoS-cap, subprocess timeout, or malformed JSON error
  2  --strict-budget violated (cumulative delta exceeds allowed headroom)

Usage:
  wave_train.py --from-json prs.json [--json] [--write-manifest out.json]
  wave_train.py --prs 1735,1749,1750 [--repo Xaebia/sexos] [--allow-pending]
  wave_train.py --open --limit 30 [--include-unready] [--strict-budget]
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import posixpath
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python < 3.11
    sys.exit('wave_train.py needs Python 3.11+ (tomllib)')

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = 'sexos.x17_wave_train/1'
DEFAULT_REPO = 'Xaebia/sexos'
MAX_PR_COUNT = 500
SUBPROCESS_TIMEOUT = 30

SOFT_OVERLAP_EXACT = frozenset({
    'Cargo.lock',
    'spec/abi_inputs.sha256',
})
SOFT_OVERLAP_PREFIXES = (
    'scripts/self_wait_pins.d/',
    'spec/abi_inputs.d/',
    'spec/kernel_budget/',
    'spec/privileged_budget/',
)

FAILING_CHECK_VALUES = frozenset({
    'FAILURE',
    'ERROR',
    'TIMED_OUT',
    'ACTION_REQUIRED',
    'CANCELLED',
    'STARTUP_FAILURE',
    'STALE',
})
PENDING_CHECK_VALUES = frozenset({
    'PENDING',
    'IN_PROGRESS',
    'QUEUED',
    'WAITING',
    'REQUESTED',
    'EXPECTED',
})

GH_PR_FIELDS = (
    'number,title,state,mergeable,statusCheckRollup,files,'
    'headRefName,headRefOid,url,isDraft,labels'
)

DIFF_CHANGE_RE = re.compile(r'^\+\s*(?:change|budget)\s*=\s*([+-]?[0-9_]+)\s*(?:#.*)?$')
BUDGET_FILE_RE = re.compile(r'^spec/(kernel_budget|privileged_budget)/[^/]+\.toml$')
REPO_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$')


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def normalize_path(raw: str) -> str:
    """Normalize repo-relative path: replace \\ with /, collapse //, strip leading ./."""
    if not isinstance(raw, str):
        return ''
    text = raw.strip().replace('\\', '/')
    if not text:
        return ''
    text = re.sub(r'/+', '/', text)
    norm = posixpath.normpath(text)
    if norm == '.':
        return ''
    while norm.startswith('./'):
        norm = norm[2:]
    return norm


def validate_repo(repo: str) -> str:
    if not isinstance(repo, str) or not REPO_RE.match(repo):
        raise ValueError(f'invalid --repo {repo!r}: expected OWNER/REPO')
    return repo


def validate_timeout(timeout: int) -> int:
    if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
        raise ValueError(f'invalid --timeout {timeout!r}: must be a positive integer')
    return timeout


def is_soft_overlap_path(path: str) -> bool:
    """Return True for mechanical auto-regen or additive conflict-free files."""
    if not isinstance(path, str):
        return False
    norm = normalize_path(path)
    if not norm:
        return False
    if norm in SOFT_OVERLAP_EXACT:
        return True
    return any(norm.startswith(prefix) for prefix in SOFT_OVERLAP_PREFIXES)


def load_privileged_crate_rules(repo_root: Path = ROOT) -> dict[str, str | frozenset[str]]:
    """Parse spec/privileged/crates.toml into {crate_name: 'all' | frozenset(modules)}."""
    crates_toml = Path(repo_root) / 'spec' / 'privileged' / 'crates.toml'
    if not crates_toml.is_file():
        return {}
    try:
        data = tomllib.loads(crates_toml.read_text(encoding='utf-8'))
    except (OSError, tomllib.TOMLDecodeError):
        return {}
    rules: dict[str, str | frozenset[str]] = {}
    for crate, cfg in data.items():
        if not isinstance(crate, str) or not isinstance(cfg, dict):
            continue
        count = cfg.get('count')
        if count == 'all':
            rules[crate] = 'all'
        elif isinstance(count, list):
            mods = frozenset(str(m) for m in count if isinstance(m, str) and m)
            if mods:
                rules[crate] = mods
    return rules


def is_kernel_source_path(path: str) -> bool:
    norm = normalize_path(path)
    return norm.startswith('kernel/src/') and norm.endswith('.rs')


def is_privileged_crate_source_path(
    path: str,
    rules: dict[str, str | frozenset[str]],
) -> bool:
    if not rules:
        return False
    norm = normalize_path(path)
    if not norm.startswith('crates/') or not norm.endswith('.rs'):
        return False
    parts = norm.split('/')
    # Expected shape: crates/<crate>/src/<file_or_module>.rs
    if len(parts) < 4 or parts[2] != 'src':
        return False
    crate = parts[1]
    rule = rules.get(crate)
    if rule is None:
        return False
    if rule == 'all':
        return True
    rel_src = parts[3:]
    top = rel_src[0][:-3] if len(rel_src) == 1 and rel_src[0].endswith('.rs') else rel_src[0]
    return top in rule


def _sum_budget_dir(folder: Path) -> int:
    total = 0
    if not folder.is_dir():
        return 0
    for path in sorted(folder.glob('*.toml')):
        try:
            data = tomllib.loads(path.read_text(encoding='utf-8'))
        except (OSError, tomllib.TOMLDecodeError):
            continue
        budget = data.get('budget', 0)
        change = data.get('change', 0)
        if isinstance(budget, int) and not isinstance(budget, bool):
            total += budget
        if isinstance(change, int) and not isinstance(change, bool):
            total += change
    return total


def load_repo_budgets(repo_root: Path = ROOT) -> dict[str, int]:
    """Read kernel_code_budget and privileged_code_budget matching guardrails test."""
    spec_dir = Path(repo_root) / 'spec'
    return {
        'kernel_code_budget': _sum_budget_dir(spec_dir / 'kernel_budget'),
        'privileged_code_budget': _sum_budget_dir(spec_dir / 'privileged_budget'),
    }


def discover_check_file(pr_number: int, repo_root: Path = ROOT) -> str | None:
    """Return repo-relative scripts/x17/checks/pr-<N>.toml if it exists."""
    rel = f'scripts/x17/checks/pr-{pr_number}.toml'
    if (Path(repo_root) / rel).is_file():
        return rel
    return None


def parse_pr_numbers(raw: str) -> list[int]:
    """Parse comma/space-separated PR numbers with strict validation and DoS cap."""
    tokens = [t.strip() for t in re.split(r'[\s,]+', raw.strip()) if t.strip()]
    if not tokens:
        raise ValueError('no PR numbers provided')
    seen: set[int] = set()
    numbers: list[int] = []
    for tok in tokens:
        if not tok.isdigit():
            raise ValueError(f'invalid PR number: {tok!r}')
        num = int(tok)
        if num <= 0:
            raise ValueError(f'PR number must be positive: {num}')
        if num not in seen:
            seen.add(num)
            numbers.append(num)
    if len(numbers) > MAX_PR_COUNT:
        raise ValueError(f'PR count {len(numbers)} exceeds MAX_PR_COUNT ({MAX_PR_COUNT})')
    return numbers


def _coerce_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        cleaned = value.strip().replace('_', '')
        if re.match(r'^[+-]?[0-9]+$', cleaned):
            return int(cleaned)
    return default


def _strict_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _extract_files(raw_files: Any) -> list[str]:
    if not isinstance(raw_files, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_files:
        raw_path = None
        if isinstance(item, str):
            raw_path = item
        elif isinstance(item, dict) and isinstance(item.get('path'), str):
            raw_path = item['path']
        path = normalize_path(raw_path) if raw_path is not None else ''
        if path and path not in seen:
            seen.add(path)
            out.append(path)
    return sorted(out)


def _extract_loc_deltas_from_files(
    raw_files: Any,
    privileged_rules: dict[str, str | frozenset[str]] | None = None,
) -> tuple[int, int, bool]:
    """Sum (additions - deletions) from raw['files'] for kernel/src & privileged crates.

    Returns (kernel_delta, privileged_delta, saw_file_stats).
    """
    if not isinstance(raw_files, list):
        return 0, 0, False
    rules = privileged_rules or {}
    k_delta = 0
    p_delta = 0
    saw_stats = False
    for item in raw_files:
        if not isinstance(item, dict):
            continue
        raw_path = item.get('path')
        if not isinstance(raw_path, str):
            continue
        path = normalize_path(raw_path)
        if not path:
            continue
        add = _strict_int(item.get('additions'))
        dele = _strict_int(item.get('deletions'))
        if add is None and dele is None:
            continue
        saw_stats = True
        net = (add or 0) - (dele or 0)
        if is_kernel_source_path(path):
            k_delta += net
            p_delta += net
        elif is_privileged_crate_source_path(path, rules):
            p_delta += net
    return k_delta, p_delta, saw_stats


def _extract_budget_deltas_from_diff(diff_text: str) -> tuple[int, int]:
    """Best-effort parse of added `change = N` lines in spec/*_budget/*.toml diffs."""
    kernel_delta = 0
    privileged_delta = 0
    current_kind: str | None = None
    for line in diff_text.splitlines():
        if line.startswith('+++ b/'):
            target = line[6:].strip()
            m = BUDGET_FILE_RE.match(target)
            if m:
                current_kind = m.group(1)
            else:
                current_kind = None
            continue
        if line.startswith('diff --git '):
            current_kind = None
            continue
        if current_kind is None:
            continue
        if line.startswith('+') and not line.startswith('+++'):
            m = DIFF_CHANGE_RE.match(line)
            if m:
                val = int(m.group(1).replace('_', ''))
                if current_kind == 'kernel_budget':
                    kernel_delta += val
                elif current_kind == 'privileged_budget':
                    privileged_delta += val
    return kernel_delta, privileged_delta


def _extract_budget_deltas_from_dict(
    raw: dict[str, Any],
    privileged_rules: dict[str, str | frozenset[str]] | None = None,
) -> tuple[int, int]:
    """Extract (kernel_delta, privileged_delta) from JSON fields, file stats, or diff."""
    k_keys = ('kernel_budget_delta', 'kernel_loc_delta', 'kernel_delta')
    p_keys = ('privileged_budget_delta', 'privileged_loc_delta', 'privileged_delta')

    k_delta = None
    for key in k_keys:
        if key in raw:
            k_delta = _coerce_int(raw[key], 0)
            break

    p_delta = None
    for key in p_keys:
        if key in raw:
            p_delta = _coerce_int(raw[key], 0)
            break

    if k_delta is None or p_delta is None:
        fk, fp, saw_stats = _extract_loc_deltas_from_files(
            raw.get('files'), privileged_rules=privileged_rules
        )
        dk = dp = 0
        if not saw_stats:
            diff_text = raw.get('diff')
            if isinstance(diff_text, str) and diff_text:
                dk, dp = _extract_budget_deltas_from_diff(diff_text)
            budget_files = raw.get('budget_files')
            if isinstance(budget_files, dict):
                for fpath, content in budget_files.items():
                    if not isinstance(fpath, str) or not isinstance(content, str):
                        continue
                    m = BUDGET_FILE_RE.match(normalize_path(fpath))
                    if not m:
                        continue
                    try:
                        data = tomllib.loads(content)
                    except tomllib.TOMLDecodeError:
                        continue
                    val = _coerce_int(data.get('change', 0), 0)
                    if m.group(1) == 'kernel_budget':
                        dk += val
                    else:
                        dp += val
        else:
            dk, dp = fk, fp
        if k_delta is None:
            k_delta = dk
        if p_delta is None:
            p_delta = dp

    return k_delta, p_delta


def evaluate_checks(rollup: Any) -> dict[str, Any]:
    """Classify statusCheckRollup into passing, failing, and pending names."""
    failing: list[str] = []
    pending: list[str] = []
    passing: list[str] = []

    if not isinstance(rollup, list):
        return {'failing': failing, 'pending': pending, 'passing': passing}

    for entry in rollup:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get('name') or entry.get('context') or 'unnamed-check')
        conclusion = str(entry.get('conclusion') or '').upper()
        status = str(entry.get('status') or '').upper()
        state = str(entry.get('state') or '').upper()

        if conclusion in FAILING_CHECK_VALUES or state in FAILING_CHECK_VALUES:
            failing.append(name)
        elif (
            conclusion in PENDING_CHECK_VALUES
            or state in PENDING_CHECK_VALUES
            or (status and status != 'COMPLETED')
        ):
            pending.append(name)
        else:
            passing.append(name)

    return {'failing': failing, 'pending': pending, 'passing': passing}


def normalize_pr(
    raw: Any,
    repo_root: Path = ROOT,
    *,
    privileged_rules: dict[str, str | frozenset[str]] | None = None,
) -> dict[str, Any]:
    """Validate and normalize a single PR JSON record."""
    if not isinstance(raw, dict):
        raise ValueError(f'PR entry must be a JSON object, got {type(raw).__name__}')
    number = raw.get('number')
    if isinstance(number, bool) or not isinstance(number, int) or number <= 0:
        raise ValueError(f'PR entry missing valid positive integer number: {number!r}')

    if privileged_rules is None:
        privileged_rules = load_privileged_crate_rules(repo_root)

    files = _extract_files(raw.get('files'))
    soft_files = [f for f in files if is_soft_overlap_path(f)]
    hard_files = [f for f in files if not is_soft_overlap_path(f)]
    ci = evaluate_checks(raw.get('statusCheckRollup'))
    k_delta, p_delta = _extract_budget_deltas_from_dict(
        raw, privileged_rules=privileged_rules
    )

    raw_check = raw.get('check_file')
    if isinstance(raw_check, str) and raw_check.strip():
        check_file = raw_check.strip()
    else:
        check_file = discover_check_file(number, repo_root=repo_root)

    mergeable_raw = raw.get('mergeable')
    mergeable = str(mergeable_raw).upper() if mergeable_raw else 'UNKNOWN'
    state_raw = raw.get('state')
    state = str(state_raw).upper() if state_raw else 'OPEN'

    return {
        'number': number,
        'title': str(raw.get('title') or ''),
        'state': state,
        'is_draft': bool(raw.get('isDraft', False)),
        'mergeable': mergeable,
        'url': str(raw.get('url') or ''),
        'head_ref': str(raw.get('headRefName') or ''),
        'head_oid': str(raw.get('headRefOid') or ''),
        'files': files,
        'hard_files': hard_files,
        'soft_files': soft_files,
        'ci': ci,
        'kernel_delta': k_delta,
        'privileged_delta': p_delta,
        'check_file': check_file,
    }


def classify_readiness(
    pr: dict[str, Any],
    *,
    allow_pending: bool = False,
    include_unready: bool = False,
) -> tuple[bool, list[str]]:
    """Return (is_eligible_for_waves, reasons)."""
    reasons: list[str] = []
    if pr['state'] != 'OPEN':
        reasons.append(f"state:{pr['state']}")
    if pr['is_draft']:
        reasons.append('draft')
    if pr['mergeable'] != 'MERGEABLE':
        reasons.append(f"mergeable:{pr['mergeable']}")
    if pr['ci']['failing']:
        reasons.append('ci_failing:' + ','.join(pr['ci']['failing'][:5]))
    if pr['ci']['pending'] and not allow_pending:
        reasons.append('ci_pending:' + ','.join(pr['ci']['pending'][:5]))

    eligible = (not reasons) or include_unready
    return eligible, reasons


def _collect_overlaps(prs: list[dict[str, Any]], key: str) -> dict[str, list[int]]:
    file_map: dict[str, list[int]] = {}
    for pr in prs:
        for path in pr[key]:
            file_map.setdefault(path, []).append(pr['number'])
    return {
        path: sorted(nums)
        for path, nums in sorted(file_map.items())
        if len(nums) >= 2
    }


def format_micro_train_cmd(pr: dict[str, Any], *, dry_run: bool = True) -> str:
    """Emit exact ready-to-run `python3 scripts/x17/micro_train.py run ...` command.

    Always passes `--files` (even if empty) and skips leading-`-` paths or check
    files to prevent argparse option injection.
    """
    parts = ['python3', 'scripts/x17/micro_train.py', 'run', '--pr', str(pr['number']), '--files']
    for path in pr.get('files') or ():
        if isinstance(path, str) and path and not path.startswith('-'):
            parts.append(path)
    check_file = pr.get('check_file')
    if isinstance(check_file, str) and check_file and not check_file.startswith('-'):
        parts.extend(['--check', check_file])
    if dry_run:
        parts.append('--dry-run')
    return ' '.join(shlex.quote(p) for p in parts)


def partition_waves(
    ready_prs: list[dict[str, Any]],
    *,
    base_kernel_budget: int = 0,
    base_privileged_budget: int = 0,
    kernel_headroom: int | None = None,
    privileged_headroom: int | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Welsh-Powell largest-degree-first wave partitioning over hard file overlaps."""
    by_num = {pr['number']: pr for pr in ready_prs}
    adj: dict[int, set[int]] = {pr['number']: set() for pr in ready_prs}

    file_to_prs: dict[str, list[int]] = {}
    for pr in ready_prs:
        for path in pr['hard_files']:
            file_to_prs.setdefault(path, []).append(pr['number'])

    for nums in file_to_prs.values():
        if len(nums) < 2:
            continue
        for i, a in enumerate(nums):
            for b in nums[i + 1:]:
                adj[a].add(b)
                adj[b].add(a)

    # Welsh-Powell ordering: highest conflict degree first, then shrinking kernel LOC,
    # then shrinking privileged LOC, then deterministic PR number tie-break.
    ordered = sorted(
        ready_prs,
        key=lambda pr: (
            -len(adj[pr['number']]),
            pr['kernel_delta'],
            pr['privileged_delta'],
            pr['number'],
        ),
    )

    waves_nums: list[list[int]] = []
    for pr in ordered:
        num = pr['number']
        conflicts = adj[num]
        placed = False
        for wave in waves_nums:
            if not any(existing in conflicts for existing in wave):
                wave.append(num)
                placed = True
                break
        if not placed:
            waves_nums.append([num])

    cum_kernel_delta = 0
    cum_priv_delta = 0
    any_over_budget = False
    waves: list[dict[str, Any]] = []

    for idx, nums in enumerate(waves_nums, start=1):
        # Within each wave, order shrinking kernel-LOC PRs before neutral/growing ones.
        wave_prs = sorted(
            (by_num[n] for n in nums),
            key=lambda pr: (pr['kernel_delta'], pr['privileged_delta'], pr['number']),
        )
        hard_overlaps = _collect_overlaps(wave_prs, 'hard_files')
        soft_overlaps = _collect_overlaps(wave_prs, 'soft_files')

        trajectory: list[dict[str, Any]] = []
        cmds: list[str] = []
        check_files: dict[str, str | None] = {}
        pr_details: list[dict[str, Any]] = []

        for pr in wave_prs:
            cum_kernel_delta += pr['kernel_delta']
            cum_priv_delta += pr['privileged_delta']
            k_over = (
                kernel_headroom is not None and cum_kernel_delta > kernel_headroom
            )
            p_over = (
                privileged_headroom is not None and cum_priv_delta > privileged_headroom
            )
            over = k_over or p_over
            if over:
                any_over_budget = True

            trajectory.append({
                'pr': pr['number'],
                'kernel_delta': pr['kernel_delta'],
                'privileged_delta': pr['privileged_delta'],
                'cumulative_kernel_delta': cum_kernel_delta,
                'cumulative_privileged_delta': cum_priv_delta,
                'kernel_budget_after': base_kernel_budget + cum_kernel_delta,
                'privileged_budget_after': base_privileged_budget + cum_priv_delta,
                'over_budget': over,
            })
            check_files[str(pr['number'])] = pr['check_file']
            cmds.append(format_micro_train_cmd(pr, dry_run=True))
            pr_details.append({
                'number': pr['number'],
                'title': pr['title'],
                'url': pr['url'],
                'mergeable': pr['mergeable'],
                'hard_file_count': len(pr['hard_files']),
                'soft_file_count': len(pr['soft_files']),
                'conflict_degree': len(adj[pr['number']]),
                'kernel_delta': pr['kernel_delta'],
                'privileged_delta': pr['privileged_delta'],
                'check_file': pr['check_file'],
                'unready_reasons': pr.get('unready_reasons', []),
            })

        waves.append({
            'wave': idx,
            'prs': [pr['number'] for pr in wave_prs],
            'pr_details': pr_details,
            'hard_overlaps': hard_overlaps,
            'soft_overlaps': soft_overlaps,
            'check_files': check_files,
            'budget_trajectory': trajectory,
            'micro_train_cmd': cmds,
        })

    return waves, any_over_budget


def build_plan(
    raw_prs: list[Any],
    *,
    repo_root: Path = ROOT,
    budgets: dict[str, int] | None = None,
    allow_pending: bool = False,
    include_unready: bool = False,
    kernel_headroom: int | None = None,
    privileged_headroom: int | None = None,
) -> dict[str, Any]:
    """Build full wave-train plan dict from normalized or raw PR records."""
    if len(raw_prs) > MAX_PR_COUNT:
        raise ValueError(f'PR count {len(raw_prs)} exceeds MAX_PR_COUNT ({MAX_PR_COUNT})')

    resolved_budgets = dict(load_repo_budgets(repo_root))
    if isinstance(budgets, dict):
        if 'kernel_code_budget' in budgets:
            resolved_budgets['kernel_code_budget'] = _coerce_int(
                budgets['kernel_code_budget'], resolved_budgets['kernel_code_budget']
            )
        if 'privileged_code_budget' in budgets:
            resolved_budgets['privileged_code_budget'] = _coerce_int(
                budgets['privileged_code_budget'], resolved_budgets['privileged_code_budget']
            )

    privileged_rules = load_privileged_crate_rules(repo_root)
    ready_prs: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []
    seen_numbers: set[int] = set()

    for entry in raw_prs:
        pr = normalize_pr(entry, repo_root=repo_root, privileged_rules=privileged_rules)
        if pr['number'] in seen_numbers:
            raise ValueError(f"duplicate PR number: {pr['number']}")
        seen_numbers.add(pr['number'])
        eligible, reasons = classify_readiness(
            pr,
            allow_pending=allow_pending,
            include_unready=include_unready,
        )
        pr['unready_reasons'] = reasons
        if eligible:
            ready_prs.append(pr)
        else:
            blocked.append({
                'number': pr['number'],
                'title': pr['title'],
                'url': pr['url'],
                'mergeable': pr['mergeable'],
                'reasons': reasons,
            })

    waves, over_budget = partition_waves(
        ready_prs,
        base_kernel_budget=resolved_budgets['kernel_code_budget'],
        base_privileged_budget=resolved_budgets['privileged_code_budget'],
        kernel_headroom=kernel_headroom,
        privileged_headroom=privileged_headroom,
    )

    blocked.sort(key=lambda item: item['number'])

    total_k_delta = sum(pr['kernel_delta'] for pr in ready_prs)
    total_p_delta = sum(pr['privileged_delta'] for pr in ready_prs)

    return {
        'schema': SCHEMA,
        'generated_at': utc_now(),
        'summary': {
            'total_prs': len(raw_prs),
            'ready_prs': len(ready_prs),
            'blocked_prs': len(blocked),
            'wave_count': len(waves),
            'allow_pending': allow_pending,
            'include_unready': include_unready,
            'over_budget': over_budget,
            'kernel_headroom': kernel_headroom,
            'privileged_headroom': privileged_headroom,
            'total_kernel_delta': total_k_delta,
            'total_privileged_delta': total_p_delta,
        },
        'budgets': resolved_budgets,
        'waves': waves,
        'blocked': blocked,
    }


def _run_gh(args: list[str], *, timeout: int = SUBPROCESS_TIMEOUT) -> str:
    """Run `gh` with strict timeout and clear error reporting."""
    validate_timeout(timeout)
    try:
        proc = subprocess.run(
            ['gh', *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f'gh command timed out after {timeout}s: {" ".join(args)}') from exc
    except OSError as exc:
        raise RuntimeError(f'failed to invoke gh: {exc}') from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or '').strip()
        raise RuntimeError(f'gh command failed (exit {proc.returncode}): {detail}')
    return proc.stdout


def fetch_open_pr_numbers(
    limit: int,
    *,
    repo: str = DEFAULT_REPO,
    timeout: int = SUBPROCESS_TIMEOUT,
) -> list[int]:
    validate_repo(repo)
    validate_timeout(timeout)
    if limit <= 0:
        raise ValueError(f'--limit must be positive, got {limit}')
    if limit > MAX_PR_COUNT:
        raise ValueError(f'--limit {limit} exceeds MAX_PR_COUNT ({MAX_PR_COUNT})')
    out = _run_gh(
        ['pr', 'list', '-R', repo, '--state', 'open', '--limit', str(limit), '--json', 'number'],
        timeout=timeout,
    )
    try:
        data = json.loads(out)
    except json.JSONDecodeError as exc:
        raise ValueError(f'malformed JSON from gh pr list: {exc}') from exc
    if not isinstance(data, list):
        raise ValueError('expected JSON array from gh pr list')
    nums: list[int] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        num = item.get('number')
        if isinstance(num, int) and not isinstance(num, bool) and num > 0:
            nums.append(num)
    return nums


def fetch_prs_from_github(
    pr_numbers: list[int],
    *,
    repo: str = DEFAULT_REPO,
    timeout: int = SUBPROCESS_TIMEOUT,
) -> list[dict[str, Any]]:
    validate_repo(repo)
    validate_timeout(timeout)
    if len(pr_numbers) > MAX_PR_COUNT:
        raise ValueError(f'PR count {len(pr_numbers)} exceeds MAX_PR_COUNT ({MAX_PR_COUNT})')
    records: list[dict[str, Any]] = []
    for num in pr_numbers:
        out = _run_gh(
            ['pr', 'view', str(num), '-R', repo, '--json', GH_PR_FIELDS],
            timeout=timeout,
        )
        try:
            data = json.loads(out)
        except json.JSONDecodeError as exc:
            raise ValueError(f'malformed JSON from gh pr view {num}: {exc}') from exc
        if not isinstance(data, dict):
            raise ValueError(f'expected JSON object from gh pr view {num}')

        files = _extract_files(data.get('files'))
        if any(BUDGET_FILE_RE.match(p) for p in files):
            try:
                diff_text = _run_gh(
                    ['pr', 'diff', str(num), '-R', repo],
                    timeout=timeout,
                )
                dk, dp = _extract_budget_deltas_from_diff(diff_text)
                data['kernel_budget_delta'] = dk
                data['privileged_budget_delta'] = dp
            except RuntimeError:
                # Non-fatal: keep zero delta if diff fetch fails or times out.
                pass

        records.append(data)
    return records


def load_from_json_file(path: Path) -> tuple[list[Any], dict[str, int] | None]:
    try:
        raw_text = path.read_text(encoding='utf-8')
    except OSError as exc:
        raise ValueError(f'failed to read JSON file {path}: {exc}') from exc
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f'malformed JSON in {path}: {exc}') from exc

    if isinstance(data, list):
        return data, None
    if isinstance(data, dict) and isinstance(data.get('prs'), list):
        budgets = data.get('budgets') if isinstance(data.get('budgets'), dict) else None
        return data['prs'], budgets
    raise ValueError('JSON input must be a list of PR objects or {"prs": [...]}')


def write_manifest_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2) + '\n'
    fd, tmp_name = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def render_markdown(plan: dict[str, Any]) -> str:
    s = plan['summary']
    b = plan['budgets']
    lines = [
        '# x17 Wave-Train Plan',
        '',
        (
            f"- PRs: **{s['total_prs']}** total, **{s['ready_prs']}** ready, "
            f"**{s['blocked_prs']}** blocked -> **{s['wave_count']}** wave(s)"
        ),
        (
            f"- Repo budgets: `kernel_code_budget={b['kernel_code_budget']}`, "
            f"`privileged_code_budget={b['privileged_code_budget']}`"
        ),
        (
            f"- Planned cumulative delta: kernel `{s['total_kernel_delta']:+d}`, "
            f"privileged `{s['total_privileged_delta']:+d}`"
            + (' (**OVER BUDGET**)' if s['over_budget'] else '')
        ),
        '',
    ]

    if not plan['waves']:
        lines.append('_No eligible PRs scheduled._')
        lines.append('')
    else:
        for wave in plan['waves']:
            pr_list = ', '.join(f"#{n}" for n in wave['prs'])
            lines.append(f"## Wave {wave['wave']}: {pr_list}")
            lines.append('')
            lines.append('| PR | Title | Deg | Hard | Soft | Kernel Δ | Priv Δ | Check |')
            lines.append('|---:|---|---:|---:|---:|---:|---:|---|')
            for d in wave['pr_details']:
                title = d['title'].replace('|', '\\|')
                chk = f"`{d['check_file']}`" if d['check_file'] else '—'
                lines.append(
                    f"| #{d['number']} | {title} | {d['conflict_degree']} | "
                    f"{d['hard_file_count']} | {d['soft_file_count']} | "
                    f"{d['kernel_delta']:+d} | {d['privileged_delta']:+d} | {chk} |"
                )
            lines.append('')
            if wave['soft_overlaps']:
                lines.append('Soft overlaps (auto-regen / additive, non-blocking):')
                for path, nums in wave['soft_overlaps'].items():
                    pr_refs = ', '.join(f'#{n}' for n in nums)
                    lines.append(f'- `{path}` ({pr_refs})')
                lines.append('')
            if wave['budget_trajectory']:
                last = wave['budget_trajectory'][-1]
                lines.append(
                    f"Cumulative after wave {wave['wave']}: "
                    f"kernel `{last['cumulative_kernel_delta']:+d}` "
                    f"(budget `{last['kernel_budget_after']}`), "
                    f"privileged `{last['cumulative_privileged_delta']:+d}` "
                    f"(budget `{last['privileged_budget_after']}`)"
                )
                lines.append('')
            if wave['micro_train_cmd']:
                lines.append('```sh')
                lines.extend(wave['micro_train_cmd'])
                lines.append('```')
                lines.append('')

    if plan['blocked']:
        lines.append('## Blocked PRs')
        lines.append('')
        lines.append('| PR | Mergeable | Reasons | Title |')
        lines.append('|---:|---|---|---|')
        for item in plan['blocked']:
            reasons = ', '.join(item['reasons'])
            title = item['title'].replace('|', '\\|')
            lines.append(f"| #{item['number']} | `{item['mergeable']}` | `{reasons}` | {title} |")
        lines.append('')

    return '\n'.join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--from-json', type=Path, help='offline PR JSON fixture path')
    src.add_argument('--prs', help='comma/space-separated PR numbers to fetch via gh')
    src.add_argument('--open', action='store_true', help='fetch open PRs via gh pr list')

    p.add_argument('--limit', type=int, default=30, help=f'max open PRs for --open (cap {MAX_PR_COUNT})')
    p.add_argument('--repo', default=DEFAULT_REPO, help=f'GitHub repo OWNER/REPO (default: {DEFAULT_REPO})')
    p.add_argument('--timeout', type=int, default=SUBPROCESS_TIMEOUT, help='gh subprocess timeout in seconds')
    p.add_argument('--allow-pending', action='store_true', help='keep PRs with pending CI checks')
    p.add_argument('--include-unready', action='store_true', help='include conflicting/failing/pending PRs in waves')
    p.add_argument('--kernel-headroom', type=int, help='max allowed cumulative kernel LOC delta')
    p.add_argument('--privileged-headroom', type=int, help='max allowed cumulative privileged LOC delta')
    p.add_argument('--strict-budget', action='store_true', help='exit 2 if cumulative delta exceeds headroom')
    p.add_argument('--write-manifest', type=Path, help='write full JSON wave manifest to path')
    p.add_argument('--json', action='store_true', help='emit structured JSON to stdout')
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        validate_repo(args.repo)
        validate_timeout(args.timeout)
        budgets: dict[str, int] | None = None
        if args.from_json is not None:
            raw_prs, budgets = load_from_json_file(args.from_json)
        elif args.prs is not None:
            nums = parse_pr_numbers(args.prs)
            raw_prs = fetch_prs_from_github(nums, repo=args.repo, timeout=args.timeout)
        else:
            nums = fetch_open_pr_numbers(args.limit, repo=args.repo, timeout=args.timeout)
            raw_prs = fetch_prs_from_github(nums, repo=args.repo, timeout=args.timeout)

        plan = build_plan(
            raw_prs,
            repo_root=ROOT,
            budgets=budgets,
            allow_pending=args.allow_pending,
            include_unready=args.include_unready,
            kernel_headroom=args.kernel_headroom,
            privileged_headroom=args.privileged_headroom,
        )

        if args.write_manifest is not None:
            write_manifest_atomic(args.write_manifest, plan)

        if args.json:
            print(json.dumps(plan, indent=2))
        else:
            print(render_markdown(plan), end='')

        if args.strict_budget and plan['summary']['over_budget']:
            return 2
        return 0
    except (ValueError, RuntimeError, OSError) as exc:
        print(f'x17 wave-train: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
