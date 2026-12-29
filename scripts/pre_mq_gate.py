#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fast (<5s) local pre-merge-queue gate and conflict simulator.

Runs existing in-house fast gates and simulates merging `--head` onto `--base`
(and optionally every entry in the live GitHub merge queue for that branch):

  - `scripts/kernel_size.py` (exact kernel/src and kernel-mode slack; warns < 10)
  - `scripts/check_abi_freeze.py` (frozen syscall & sex-pdx ABI guard)
  - `scripts/self_wait_pin.py check` (review pin guard)
  - `ports/mesa/check_wire.py` (Rust/C NVK & swapchain wire constant guard)
  - `scripts/x17/checks/pr-<N>.toml` (existence & TOML parse check when `--pr N`)
  - `scripts/check_tls_platform.py` (path-triggered when TLS/crypto files touched)
  - `scripts/perf/enforce_x17_budgets.py` (path-triggered when x17 perf/report files touched)
  - `git merge-tree --write-tree` against `--base`
  - `git merge-tree --write-tree` against live `mergeQueue(branch: ...)` (`--mq`)
  - `scripts/ci/pr_overlap_radar.py` against changed files (`--overlap`)
  - Optional path-matched bench hooks (`--run-benches` / `--benches`):
    - `hyperion` (`scripts/hyperion_bench.py`)
    - `pixel_glyph` (`scripts/pixel_glyph_bench.py`)
    - `core_perf` (`scripts/core_perf_bench.py`, optional when absent unless requested)

Pure Python 3 stdlib (zero external dependencies). Exit 0 on PASS/WARN, 1 on
FAIL/CONFLICT.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from typing import Any

DEFAULT_SLACK_WARN = 10
SUBPROCESS_TIMEOUT_S = 30
TLS_TIMEOUT_S = 75
X17_BUDGET_TIMEOUT_S = 30.0
OVERLAP_TIMEOUT_S = 30.0
BENCH_TIMEOUT_S = 120
GH_TIMEOUT_S = 15
FETCH_TIMEOUT_S = 20

# Path triggers for `scripts/check_tls_platform.py` (directory prefixes end with `/`).
TLS_TRIGGER_PATHS: tuple[str, ...] = (
    "crates/sex-tls/",
    "crates/sex-trust-config/",
    "crates/sex-http/",
    "crates/sex-net/",
    "crates/sex-net-config/",
    "crates/sex-dtls/",
    "crates/sex-crypt/",
    "crates/kaleidoscope/",
    "apps/kaleidoscope/",
    "crates/sexnet/",
    "servers/sexnet/",
    "vendor/embedded-tls-0.19.0/",
    "Cargo.toml",
    "Cargo.lock",
    "sexos_build_spec.toml",
    "x86_64-sex.json",
    "scripts/check_tls_platform.py",
)

# Path triggers for `scripts/perf/enforce_x17_budgets.py` (directory prefixes end with `/`).
X17_BUDGET_TRIGGER_PATHS: tuple[str, ...] = (
    "docs/perf/x17/",
    "scripts/perf/enforce_x17_budgets.py",
    "scripts/x17/checks/mw5-n14-speed-race.toml",
    "scripts/tests/test_enforce_x17_budgets.py",
    "hw-reports/",
)

# Grounded in this repo's crate layout: CSS/DOM/layout live in crates/sex-html/,
# text shaping in crates/sex-shape/, and canvas/SVG rasterization in crates/sex-canvas/.
BENCH_HOOKS: tuple[dict[str, Any], ...] = (
    {
        "name": "hyperion",
        "script": "scripts/hyperion_bench.py",
        "baseline": "docs/perf/hyperion_baseline.json",
        "paths": (
            "crates/sex-web/",
            "crates/sex-html/",
            "crates/sex-js/",
            "crates/sex-shields/",
            "apps/web/",
            "scripts/hyperion_bench.py",
            "docs/perf/hyperion_baseline.json",
        ),
    },
    {
        "name": "pixel_glyph",
        "script": "scripts/pixel_glyph_bench.py",
        "baseline": "docs/perf/pixel_glyph_baseline.json",
        "paths": (
            "crates/sex-image/",
            "crates/sex-font/",
            "crates/sex-shape/",
            "crates/sex-textedit/",
            "crates/sex-canvas/",
            "crates/sex-web/src/canvas/",
            "crates/sex-web/src/canvas.rs",
            "crates/sex-web/src/svg.rs",
            "scripts/pixel_glyph_bench.py",
            "docs/perf/pixel_glyph_baseline.json",
        ),
    },
    {
        "name": "core_perf",
        "script": "scripts/core_perf_bench.py",
        "baseline": "docs/perf/core_perf_baseline.json",
        "baseline_optional": True,
        "paths": (
            "crates/climax-core/",
            "crates/gaze-core/",
            "crates/moan-core/",
            "crates/tailor-core/",
            "crates/sexgate-core/",
            "crates/sex-pdx/",
            "crates/sex-io-ring/",
            "crates/sex-std/",
            "crates/sex-codecs/",
            "crates/sex-splice/",
            "crates/sex-media/",
            "crates/sex-app/",
            "crates/sex-memmap2/",
            "kernel/",
            "apps/bench/",
            "tools/bench/",
            "scripts/core_perf_bench.py",
            "docs/perf/core_perf_baseline.json",
        ),
    },
)

VALID_BENCH_NAMES: tuple[str, ...] = tuple(h["name"] for h in BENCH_HOOKS)

_BENCH_JSON_METRIC_CONTAINERS = frozenset({"metrics", "results", "deltas", "timings"})
_METRIC_STR_META_KEYS = frozenset({"unit", "direction", "label", "host_caveat"})
_COMPARISON_NUMERIC_KEYS = frozenset(
    {
        "max_regression_pct",
        "geomean_speedup",
        "before_p50",
        "after_p50",
        "before_min",
        "after_min",
        "before_p99",
        "after_p99",
        "delta_pct",
        "speedup",
    }
)
_BENCH_NUMERIC_SUFFIXES = (
    "_ms",
    "_ns",
    "_us",
    "_s",
    "_bytes",
    "_pct",
    "_count",
    "_ratio",
    "_score",
    "_fps",
)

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
            number
            title
            headRefOid
          }
        }
      }
    }
  }
}
"""

_KERNEL_SRC_RE = re.compile(r"^kernel/src\s+(\d+)\s+budget\s+(\d+)\s*$", re.M)
_KERNEL_MODE_RE = re.compile(r"^kernel-mode code\s+(\d+)\s+ceiling\s+(\d+)\s*$", re.M)
_PDX_MODULES_RE = re.compile(r"^sex-pdx modules named\s+(\d+)\s*$", re.M)
_CRATE_LINE_RE = re.compile(r"^  ([A-Za-z0-9_.-]+)\s+(\d+)\s*$", re.M)
_GITHUB_URL_RE = re.compile(
    r"^(?:git@github\.com:|ssh://git@github\.com/|https://github\.com/)"
    r"([^/\s]+)/([^/\s]+?)(?:\.git)?/?$"
)
_CONFLICT_MSG_RE = re.compile(r"^CONFLICT\s*\(([^)]+)\):\s*(.+)$")
_HEX_OID_RE = re.compile(r"^(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})$")


def _valid_oid(value: Any) -> str:
    """Return `value` only if it is a strict 40- or 64-char hex commit OID."""
    return value if isinstance(value, str) and _HEX_OID_RE.fullmatch(value) else ""


def _valid_pr_number(value: Any) -> int | None:
    """Return `value` only if it is a positive int (excluding bool)."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _now_ms() -> int:
    return time.monotonic_ns() // 1_000_000


def _result(
    name: str,
    status: str,
    start_ms: int,
    summary: str,
    details: dict[str, Any] | None = None,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "status": status,
        "duration_ms": max(0, _now_ms() - start_ms),
        "summary": summary,
        "details": details or {},
        "warnings": warnings or [],
    }


def _tail(text: str, limit: int = 3) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return " | ".join(lines[-limit:]) if lines else ""


def _kill_process_group(proc: subprocess.Popen[str]) -> None:
    """Force-kill the entire POSIX session/process group spawned for a subprocess."""
    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    else:
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                pipe.close()
        try:
            proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass


def _run(
    cmd: list[str],
    cwd: Path,
    timeout: float = SUBPROCESS_TIMEOUT_S,
    env: dict[str, str] | None = None,
    stdin_text: str | None = None,
) -> tuple[int, str, str, str | None]:
    """Run subprocess safely, killing its process group on timeout."""
    try:
        if os.name == "posix":
            proc = subprocess.Popen(
                cmd,
                cwd=str(cwd),
                stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                shell=False,
                env=env,
                start_new_session=True,
            )
            try:
                out, err = proc.communicate(input=stdin_text, timeout=timeout)
            except subprocess.TimeoutExpired:
                _kill_process_group(proc)
                return -1, "", "", f"timed out after {timeout}s"
            return proc.returncode, out, err, None
        proc_res = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            shell=False,
            timeout=timeout,
            env=env,
            check=False,
            **({"input": stdin_text} if stdin_text is not None else {"stdin": subprocess.DEVNULL}),
        )
        return proc_res.returncode, proc_res.stdout, proc_res.stderr, None
    except subprocess.TimeoutExpired:
        return -1, "", "", f"timed out after {timeout}s"
    except (OSError, ValueError) as exc:
        return -1, "", "", str(exc)


def parse_kernel_size_output(stdout: str) -> dict[str, Any] | None:
    """Extract kernel/src and kernel-mode line counts and budgets."""
    src_m = _KERNEL_SRC_RE.search(stdout)
    mode_m = _KERNEL_MODE_RE.search(stdout)
    if not src_m or not mode_m:
        return None
    src_lines, src_budget = int(src_m.group(1)), int(src_m.group(2))
    mode_lines, mode_ceiling = int(mode_m.group(1)), int(mode_m.group(2))
    pdx_m = _PDX_MODULES_RE.search(stdout)
    crates = {m.group(1): int(m.group(2)) for m in _CRATE_LINE_RE.finditer(stdout)}
    return {
        "kernel_src_lines": src_lines,
        "kernel_src_budget": src_budget,
        "kernel_src_slack": src_budget - src_lines,
        "kernel_mode_lines": mode_lines,
        "kernel_mode_ceiling": mode_ceiling,
        "kernel_mode_slack": mode_ceiling - mode_lines,
        "sex_pdx_modules": int(pdx_m.group(1)) if pdx_m else None,
        "privileged_crates": crates,
    }


def check_kernel_size(repo_root: Path, slack_warn: int) -> dict[str, Any]:
    start = _now_ms()
    script = repo_root / "scripts" / "kernel_size.py"
    if not script.is_file():
        return _result("kernel_size", "SKIPPED", start, "scripts/kernel_size.py not found")

    rc, out, err, run_err = _run([sys.executable, str(script)], repo_root)
    if run_err is not None:
        return _result("kernel_size", "FAIL", start, f"exec error: {run_err}")
    if rc != 0:
        detail = _tail(err) or _tail(out) or f"exit {rc}"
        return _result("kernel_size", "FAIL", start, f"exit {rc}: {detail}")

    parsed = parse_kernel_size_output(out)
    if parsed is None:
        return _result(
            "kernel_size",
            "FAIL",
            start,
            "could not parse kernel_size.py output",
            {"stdout_tail": _tail(out, 6)},
        )

    src_slack = parsed["kernel_src_slack"]
    mode_slack = parsed["kernel_mode_slack"]
    failures: list[str] = []
    warnings: list[str] = []

    if src_slack < 0:
        failures.append(
            f"kernel/src over budget by {-src_slack} lines "
            f"({parsed['kernel_src_lines']}/{parsed['kernel_src_budget']})"
        )
    elif src_slack < slack_warn:
        warnings.append(
            f"LOW SLACK: kernel/src has {src_slack} lines slack "
            f"({parsed['kernel_src_lines']}/{parsed['kernel_src_budget']}, warn < {slack_warn})"
        )

    if mode_slack < 0:
        failures.append(
            f"kernel-mode over ceiling by {-mode_slack} lines "
            f"({parsed['kernel_mode_lines']}/{parsed['kernel_mode_ceiling']})"
        )
    elif mode_slack < slack_warn:
        warnings.append(
            f"LOW SLACK: kernel-mode has {mode_slack} lines slack "
            f"({parsed['kernel_mode_lines']}/{parsed['kernel_mode_ceiling']}, warn < {slack_warn})"
        )

    summary = (
        f"kernel/src {parsed['kernel_src_lines']}/{parsed['kernel_src_budget']} "
        f"(slack {src_slack}), "
        f"kernel-mode {parsed['kernel_mode_lines']}/{parsed['kernel_mode_ceiling']} "
        f"(slack {mode_slack})"
    )
    if parsed["sex_pdx_modules"] is not None:
        summary += f", sex-pdx {parsed['sex_pdx_modules']}"

    if failures:
        status = "FAIL"
        summary = "; ".join(failures)
        parsed["failures"] = failures
    elif warnings:
        status = "WARN"
    else:
        status = "PASS"

    return _result(name="kernel_size", status=status, start_ms=start, summary=summary, details=parsed, warnings=warnings)


def check_abi_freeze(repo_root: Path) -> dict[str, Any]:
    start = _now_ms()
    script = repo_root / "scripts" / "check_abi_freeze.py"
    if not script.is_file():
        return _result("abi_freeze", "SKIPPED", start, "scripts/check_abi_freeze.py not found")
    snapshot = repo_root / "docs" / "abi" / "SYSCALL_ABI_V1_SNAPSHOT.json"
    if not snapshot.is_file():
        return _result(
            "abi_freeze",
            "SKIPPED",
            start,
            "docs/abi/SYSCALL_ABI_V1_SNAPSHOT.json not found",
        )

    rc, out, err, run_err = _run(
        [sys.executable, str(script), "--repo-root", str(repo_root), "--json"],
        repo_root,
    )
    if run_err is not None:
        return _result("abi_freeze", "FAIL", start, f"exec error: {run_err}")

    report: dict[str, Any] = {}
    if out.strip():
        try:
            loaded = _strict_json_loads(out)
            if isinstance(loaded, dict):
                report = loaded
        except (json.JSONDecodeError, ValueError):
            report = {}

    if rc == 0:
        raw_summary = report.get("summary")
        if raw_summary is not None and not isinstance(raw_summary, dict):
            return _result(
                "abi_freeze",
                "FAIL",
                start,
                "malformed abi_freeze JSON: summary must be an object",
                report,
            )
        if isinstance(raw_summary, dict) and raw_summary:
            summary = (
                f"{raw_summary.get('syscalls', '?')} syscalls, "
                f"{raw_summary.get('pdx_opcodes', '?')} opcodes, "
                f"{raw_summary.get('repr_c_structs', '?')} repr(C) structs"
            )
            additions = raw_summary.get("additions", 0)
            if isinstance(additions, int) and not isinstance(additions, bool) and additions > 0:
                summary += f" (+{additions} additive)"
        else:
            summary = _tail(out, 1) or "ABI freeze check passed"
        return _result("abi_freeze", "PASS", start, summary, report)

    raw_violations = report.get("violations")
    if isinstance(raw_violations, list) and raw_violations:
        msgs = [
            str(v.get("message", v)) if isinstance(v, dict) else str(v)
            for v in raw_violations[:3]
        ]
        summary = f"{len(raw_violations)} violation(s): " + "; ".join(msgs)
    else:
        summary = f"exit {rc}: {_tail(err) or _tail(out) or 'ABI freeze failed'}"
    return _result("abi_freeze", "FAIL", start, summary, report)


def check_self_wait_pin(repo_root: Path) -> dict[str, Any]:
    start = _now_ms()
    script = repo_root / "scripts" / "self_wait_pin.py"
    if not script.is_file():
        return _result("self_wait_pin", "SKIPPED", start, "scripts/self_wait_pin.py not found")

    rc, out, err, run_err = _run([sys.executable, str(script), "check"], repo_root)
    if run_err is not None:
        return _result("self_wait_pin", "FAIL", start, f"exec error: {run_err}")
    if rc == 0:
        return _result(
            "self_wait_pin",
            "PASS",
            start,
            _tail(out, 1) or "self-wait pins match",
        )
    stale = [ln.strip() for ln in out.splitlines() if ln.strip().startswith("stale ")]
    detail = "; ".join(stale[:4]) if stale else (_tail(err) or _tail(out) or f"exit {rc}")
    return _result(
        "self_wait_pin",
        "FAIL",
        start,
        detail,
        {"stale_pins": stale} if stale else {},
    )


def check_mesa_wire(repo_root: Path) -> dict[str, Any]:
    start = _now_ms()
    script = repo_root / "ports" / "mesa" / "check_wire.py"
    if not script.is_file():
        return _result("mesa_check_wire", "SKIPPED", start, "ports/mesa/check_wire.py not found")

    rc, out, err, run_err = _run([sys.executable, str(script)], repo_root)
    if run_err is not None:
        return _result("mesa_check_wire", "FAIL", start, f"exec error: {run_err}")
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    if rc == 0:
        return _result(
            "mesa_check_wire",
            "PASS",
            start,
            f"{len(lines)} wire table(s) matched" if lines else "wire constants matched",
            {"lines": lines},
        )
    return _result(
        "mesa_check_wire",
        "FAIL",
        start,
        _tail(out) or _tail(err) or f"exit {rc}",
        {"lines": lines},
    )


def check_x17_pr_toml(repo_root: Path, pr: int | None) -> dict[str, Any]:
    start = _now_ms()
    if pr is None:
        return _result("x17_pr_check", "SKIPPED", start, "--pr not specified")
    if pr <= 0:
        return _result("x17_pr_check", "FAIL", start, f"invalid --pr value: {pr}")

    rel = Path("scripts") / "x17" / "checks" / f"pr-{pr}.toml"
    path = repo_root / rel
    if not path.is_file():
        return _result("x17_pr_check", "FAIL", start, f"missing {rel.as_posix()}", {"path": rel.as_posix()})

    try:
        raw = path.read_text(encoding="utf-8")
        data = tomllib.loads(raw)
    except tomllib.TOMLDecodeError as exc:
        return _result(
            "x17_pr_check",
            "FAIL",
            start,
            f"invalid TOML in {rel.as_posix()}: {exc}",
            {"path": rel.as_posix(), "error": str(exc)},
        )
    except (OSError, UnicodeDecodeError) as exc:
        return _result(
            "x17_pr_check",
            "FAIL",
            start,
            f"cannot read {rel.as_posix()}: {exc}",
            {"path": rel.as_posix(), "error": str(exc)},
        )

    if not data:
        return _result(
            "x17_pr_check",
            "FAIL",
            start,
            f"empty TOML in {rel.as_posix()}",
            {"path": rel.as_posix()},
        )

    steps = data.get("step")
    step_count = len(steps) if isinstance(steps, list) else 0
    details: dict[str, Any] = {
        "path": rel.as_posix(),
        "name": data.get("name"),
        "proof": data.get("proof"),
        "steps": step_count,
    }
    summary = f"{rel.as_posix()} valid ({step_count} step(s))"
    if data.get("proof"):
        summary += f", proof {data['proof']}"
    return _result("x17_pr_check", "PASS", start, summary, details)


def parse_github_slug(remote_url: str) -> tuple[str, str] | None:
    """Parse (owner, repo) from a GitHub SSH or HTTPS remote URL."""
    m = _GITHUB_URL_RE.match(remote_url.strip())
    if not m:
        return None
    return m.group(1), m.group(2)


def branch_from_base_ref(base_ref: str) -> str:
    """Derive remote branch name from a ref like `origin/master` or `refs/heads/master`."""
    ref = base_ref.strip()
    if ref.startswith("refs/heads/"):
        return ref[len("refs/heads/") :]
    if ref.startswith("refs/remotes/"):
        rest = ref[len("refs/remotes/") :]
        return rest.split("/", 1)[1] if "/" in rest else rest
    if "/" in ref:
        return ref.split("/", 1)[1]
    return ref


def _resolve_commit(repo_root: Path, ref: str) -> tuple[str | None, str]:
    rc, out, err, run_err = _run(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"],
        repo_root,
    )
    if run_err is not None:
        return None, run_err
    if rc != 0:
        return None, _tail(err) or f"exit {rc}"
    return out.strip(), ""


def _commit_exists_locally(repo_root: Path, oid: str) -> bool:
    if not _valid_oid(oid):
        return False
    rc, _, _, run_err = _run(["git", "cat-file", "-e", f"{oid}^{{commit}}"], repo_root)
    return run_err is None and rc == 0


def parse_merge_tree_conflicts(stdout: str) -> tuple[str | None, list[str], list[str]]:
    """Parse `git merge-tree --write-tree --messages` stdout.

    Returns (tree_oid, sorted_unique_conflicting_files, conflict_messages).
    """
    lines = stdout.splitlines()
    tree_oid = lines[0].strip() if lines else None
    files: set[str] = set()
    messages: list[str] = []

    i = 1
    while i < len(lines) and lines[i] != "":
        line = lines[i]
        if "\t" in line:
            meta, path = line.split("\t", 1)
            parts = meta.split()
            if len(parts) == 3 and parts[2] in {"1", "2", "3"}:
                files.add(path)
        i += 1

    for line in lines[i + 1 :]:
        if line.startswith("CONFLICT"):
            messages.append(line.strip())
            m = _CONFLICT_MSG_RE.match(line.strip())
            if m and not files:
                # Fallback if stage entries were absent for any conflict variant.
                msg = m.group(2)
                for marker in (" in ", " at "):
                    if marker in msg:
                        files.add(msg.rsplit(marker, 1)[1].strip())
                        break

    return tree_oid, sorted(files), messages


def simulate_merge_tree(repo_root: Path, lhs_oid: str, rhs_oid: str) -> dict[str, Any]:
    """Run non-mutating `git merge-tree --write-tree` between two commits."""
    rc, out, err, run_err = _run(
        [
            "git",
            "-c",
            "core.quotepath=false",
            "merge-tree",
            "--write-tree",
            "--messages",
            lhs_oid,
            rhs_oid,
        ],
        repo_root,
    )
    if run_err is not None:
        return {"status": "FAIL", "error": run_err, "files": [], "messages": [], "tree_oid": None}

    if rc == 0:
        tree_oid = out.splitlines()[0].strip() if out.strip() else None
        return {"status": "PASS", "error": None, "files": [], "messages": [], "tree_oid": tree_oid}

    if rc == 1:
        tree_oid, files, messages = parse_merge_tree_conflicts(out)
        return {
            "status": "CONFLICT",
            "error": None,
            "files": files,
            "messages": messages,
            "tree_oid": tree_oid,
        }

    return {
        "status": "FAIL",
        "error": _tail(err) or _tail(out) or f"git merge-tree exit {rc}",
        "files": [],
        "messages": [],
        "tree_oid": None,
    }


def check_merge_base(repo_root: Path, base_ref: str, head_ref: str) -> tuple[dict[str, Any], str | None, str | None]:
    start = _now_ms()
    if shutil.which("git") is None:
        return _result("merge_base", "SKIPPED", start, "git not found in PATH"), None, None

    base_oid, base_err = _resolve_commit(repo_root, base_ref)
    if base_oid is None:
        return _result("merge_base", "FAIL", start, f"cannot resolve base '{base_ref}': {base_err}"), None, None

    head_oid, head_err = _resolve_commit(repo_root, head_ref)
    if head_oid is None:
        return _result("merge_base", "FAIL", start, f"cannot resolve head '{head_ref}': {head_err}"), base_oid, None

    sim = simulate_merge_tree(repo_root, base_oid, head_oid)
    details = {
        "base": base_ref,
        "base_oid": base_oid,
        "head": head_ref,
        "head_oid": head_oid,
        "tree_oid": sim["tree_oid"],
        "files": sim["files"],
        "messages": sim["messages"],
    }
    if sim["status"] == "PASS":
        return (
            _result(
                "merge_base",
                "PASS",
                start,
                f"clean merge with {base_ref} ({base_oid[:9]} <- {head_oid[:9]})",
                details,
            ),
            base_oid,
            head_oid,
        )
    if sim["status"] == "CONFLICT":
        file_list = ", ".join(sim["files"][:6])
        if len(sim["files"]) > 6:
            file_list += f", +{len(sim['files']) - 6} more"
        return (
            _result(
                "merge_base",
                "CONFLICT",
                start,
                f"conflict with {base_ref} in {len(sim['files'])} file(s): {file_list}",
                details,
            ),
            base_oid,
            head_oid,
        )
    return _result("merge_base", "FAIL", start, sim["error"] or "merge-tree failed", details), base_oid, head_oid


def _fetch_missing_commits(repo_root: Path, oids: list[str]) -> None:
    safe_oids = [oid for oid in oids if _valid_oid(oid)]
    if not safe_oids:
        return
    # Best-effort batch fetch without interactive prompts; callers re-check availability.
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    _run(
        ["git", "fetch", "--no-tags", "--quiet", "origin", "--", *safe_oids],
        repo_root,
        timeout=FETCH_TIMEOUT_S,
        env=env,
    )


def _fetch_pr_head(repo_root: Path, pr_number: int) -> str | None:
    valid_pr = _valid_pr_number(pr_number)
    if valid_pr is None:
        return None
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    rc, _, _, run_err = _run(
        ["git", "fetch", "--no-tags", "--quiet", "origin", "--", f"refs/pull/{valid_pr}/head"],
        repo_root,
        timeout=FETCH_TIMEOUT_S,
        env=env,
    )
    if run_err is not None or rc != 0:
        return None
    oid, _ = _resolve_commit(repo_root, "FETCH_HEAD")
    return oid


def check_merge_queue(
    repo_root: Path,
    base_ref: str,
    head_oid: str | None,
    enabled: bool,
    pr: int | None,
) -> dict[str, Any]:
    start = _now_ms()
    if not enabled:
        return _result("merge_queue", "SKIPPED", start, "--mq not specified")
    if head_oid is None:
        return _result("merge_queue", "SKIPPED", start, "head commit unresolved")
    if shutil.which("gh") is None:
        return _result("merge_queue", "SKIPPED", start, "gh CLI not found in PATH")

    rc, remote_url, err, run_err = _run(["git", "remote", "get-url", "origin"], repo_root)
    if run_err is not None or rc != 0:
        return _result(
            "merge_queue",
            "SKIPPED",
            start,
            f"cannot read origin remote: {run_err or _tail(err) or f'exit {rc}'}",
        )
    slug = parse_github_slug(remote_url)
    if slug is None:
        return _result(
            "merge_queue",
            "SKIPPED",
            start,
            f"origin remote is not a GitHub URL: {remote_url.strip()}",
        )
    owner, repo_name = slug
    branch = branch_from_base_ref(base_ref)

    rc, out, err, run_err = _run(
        [
            "gh",
            "api",
            "graphql",
            "-f",
            f"query={MERGE_QUEUE_QUERY}",
            "-F",
            f"owner={owner}",
            "-F",
            f"name={repo_name}",
            "-F",
            f"branch={branch}",
        ],
        repo_root,
        timeout=GH_TIMEOUT_S,
    )
    if run_err is not None:
        return _result("merge_queue", "SKIPPED", start, f"gh api graphql unavailable: {run_err}")
    if rc != 0:
        detail = _tail(err) or _tail(out) or f"exit {rc}"
        return _result("merge_queue", "SKIPPED", start, f"gh api graphql failed: {detail}")

    try:
        payload = _strict_json_loads(out)
    except (json.JSONDecodeError, ValueError) as exc:
        return _result("merge_queue", "SKIPPED", start, f"invalid gh GraphQL JSON: {exc}")

    if not isinstance(payload, dict):
        return _result("merge_queue", "SKIPPED", start, "invalid gh GraphQL JSON: expected object")

    data = payload.get("data")
    repo_data = data.get("repository") if isinstance(data, dict) else None
    if not isinstance(repo_data, dict):
        errors = payload.get("errors")
        if isinstance(errors, list) and errors:
            first = errors[0]
            msg = str(first.get("message", "unknown error")) if isinstance(first, dict) else str(first)
        else:
            msg = "repository null"
        return _result("merge_queue", "SKIPPED", start, f"gh GraphQL unavailable: {msg}")

    mq = repo_data.get("mergeQueue")
    if mq is None:
        return _result(
            "merge_queue",
            "PASS",
            start,
            f"no active merge queue on {owner}/{repo_name}:{branch}",
            {"repo": f"{owner}/{repo_name}", "branch": branch, "entries": []},
        )
    if not isinstance(mq, dict):
        return _result(
            "merge_queue",
            "SKIPPED",
            start,
            "invalid gh GraphQL JSON: mergeQueue must be an object",
        )

    entries_conn = mq.get("entries")
    raw_nodes = entries_conn.get("nodes") if isinstance(entries_conn, dict) else None
    if raw_nodes is None:
        raw_nodes = []
    if not isinstance(raw_nodes, list):
        return _result(
            "merge_queue",
            "SKIPPED",
            start,
            "invalid gh GraphQL JSON: entries.nodes must be a list",
        )

    warnings: list[str] = []
    valid_nodes = [n for n in raw_nodes if isinstance(n, dict)]
    dropped_nodes = len(raw_nodes) - len(valid_nodes)
    if dropped_nodes:
        warnings.append(f"ignored {dropped_nodes} malformed mergeQueue entry/entries")
    if not valid_nodes:
        if dropped_nodes:
            return _result(
                "merge_queue",
                "SKIPPED",
                start,
                f"malformed mergeQueue entries ({dropped_nodes} invalid)",
                {"repo": f"{owner}/{repo_name}", "branch": branch, "entries": []},
                warnings,
            )
        return _result(
            "merge_queue",
            "PASS",
            start,
            f"merge queue empty on {owner}/{repo_name}:{branch}",
            {"repo": f"{owner}/{repo_name}", "branch": branch, "entries": []},
        )

    entries = sorted(valid_nodes, key=lambda n: n.get("position") if isinstance(n.get("position"), int) and not isinstance(n.get("position"), bool) else 0)

    # Batch-fetch missing MQ headCommits in one call.
    missing_oids: list[str] = []
    for node in entries:
        raw_pr = node.get("pullRequest")
        pr_node = raw_pr if isinstance(raw_pr, dict) else {}
        raw_hc = node.get("headCommit")
        hc_node = raw_hc if isinstance(raw_hc, dict) else {}
        entry_pr = _valid_pr_number(pr_node.get("number"))
        mq_oid = _valid_oid(hc_node.get("oid"))
        pr_head_oid = _valid_oid(pr_node.get("headRefOid"))
        entry_oid = mq_oid or pr_head_oid
        if pr is not None and entry_pr == pr:
            continue
        if entry_oid == head_oid or pr_head_oid == head_oid:
            continue
        if entry_oid and not _commit_exists_locally(repo_root, entry_oid):
            missing_oids.append(entry_oid)
    _fetch_missing_commits(repo_root, sorted(set(missing_oids)))

    results: list[dict[str, Any]] = []
    seen_conflict_files: set[str] = set()
    has_conflict = False
    has_fail = False
    non_self_count = 0
    skipped_count = 0

    for node in entries:
        pos = node.get("position")
        state = node.get("state")
        raw_pr = node.get("pullRequest")
        pr_node = raw_pr if isinstance(raw_pr, dict) else {}
        raw_hc = node.get("headCommit")
        hc_node = raw_hc if isinstance(raw_hc, dict) else {}
        entry_pr = _valid_pr_number(pr_node.get("number"))
        raw_title = pr_node.get("title")
        entry_title = raw_title if isinstance(raw_title, str) else ""
        mq_oid = _valid_oid(hc_node.get("oid"))
        pr_head_oid = _valid_oid(pr_node.get("headRefOid"))

        if (pr is not None and entry_pr == pr) or (mq_oid and mq_oid == head_oid) or (pr_head_oid and pr_head_oid == head_oid):
            results.append({
                "position": pos,
                "pr": entry_pr,
                "title": entry_title,
                "state": state,
                "ref": mq_oid or pr_head_oid,
                "ref_source": "self",
                "status": "SKIPPED",
                "reason": "matches --head/--pr",
                "files": [],
                "introduced_files": [],
            })
            continue

        non_self_count += 1
        target_oid = mq_oid or pr_head_oid
        ref_source = "mq_head_commit" if mq_oid else "pr_head_oid"

        if target_oid and not _commit_exists_locally(repo_root, target_oid):
            if pr_head_oid and pr_head_oid != target_oid and _commit_exists_locally(repo_root, pr_head_oid):
                target_oid = pr_head_oid
                ref_source = "pr_head_fallback"
                warnings.append(
                    f"MQ PR #{entry_pr}: headCommit {mq_oid[:9]} unavailable; simulated against PR head {pr_head_oid[:9]}"
                )
            elif entry_pr is not None:
                fetched = _fetch_pr_head(repo_root, entry_pr)
                if fetched:
                    target_oid = fetched
                    ref_source = "pr_head_fallback"
                    warnings.append(
                        f"MQ PR #{entry_pr}: headCommit {mq_oid[:9]} unavailable; simulated against fetched PR head {fetched[:9]}"
                    )
                else:
                    target_oid = ""
            else:
                target_oid = ""

        if not target_oid or not _commit_exists_locally(repo_root, target_oid):
            skipped_count += 1
            reason = (
                f"commit {(mq_oid or pr_head_oid)[:9]} unavailable locally and fetch failed"
                if (mq_oid or pr_head_oid)
                else "invalid or missing commit OID"
            )
            warnings.append(f"MQ PR #{entry_pr}: {reason}")
            results.append({
                "position": pos,
                "pr": entry_pr,
                "title": entry_title,
                "state": state,
                "ref": mq_oid or pr_head_oid,
                "ref_source": ref_source,
                "status": "SKIPPED",
                "reason": reason,
                "files": [],
                "introduced_files": [],
            })
            continue

        sim = simulate_merge_tree(repo_root, target_oid, head_oid)
        introduced: list[str] = []
        if sim["status"] == "CONFLICT":
            has_conflict = True
            introduced = sorted(set(sim["files"]) - seen_conflict_files)
            seen_conflict_files.update(sim["files"])
        elif sim["status"] == "FAIL":
            has_fail = True

        results.append({
            "position": pos,
            "pr": entry_pr,
            "title": entry_title,
            "state": state,
            "ref": target_oid,
            "ref_source": ref_source,
            "status": sim["status"],
            "reason": sim["error"],
            "files": sim["files"],
            "introduced_files": introduced,
            "messages": sim["messages"],
        })

    conflict_entries = [r for r in results if r["status"] == "CONFLICT"]
    details = {
        "repo": f"{owner}/{repo_name}",
        "branch": branch,
        "entry_count": len(entries),
        "checked_count": non_self_count - skipped_count,
        "skipped_count": skipped_count,
        "conflicting_prs": [r["pr"] for r in conflict_entries],
        "conflicting_files": sorted(seen_conflict_files),
        "entries": results,
    }

    if has_conflict:
        parts = [
            f"PR #{r['pr']} ({', '.join(r['introduced_files'] or r['files'])})"
            for r in conflict_entries
        ]
        return _result(
            "merge_queue",
            "CONFLICT",
            start,
            f"conflict with {len(conflict_entries)} MQ entry/entries: " + "; ".join(parts),
            details,
            warnings,
        )
    if has_fail:
        return _result("merge_queue", "FAIL", start, "merge-tree failed on one or more MQ entries", details, warnings)
    if non_self_count > 0 and skipped_count == non_self_count:
        return _result(
            "merge_queue",
            "SKIPPED",
            start,
            f"could not fetch any of {non_self_count} MQ entry commit(s)",
            details,
            warnings,
        )
    if skipped_count > 0:
        return _result(
            "merge_queue",
            "WARN",
            start,
            f"checked {non_self_count - skipped_count}/{non_self_count} MQ entries clean ({skipped_count} skipped)",
            details,
            warnings,
        )
    checked = non_self_count
    return _result(
        "merge_queue",
        "PASS",
        start,
        f"clean against {checked} MQ entry/entries on {branch}",
        details,
        warnings,
    )


def _valid_bench_timeout(value: Any) -> float | None:
    """Return `value` as positive finite float (excluding bool), else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0:
        return None
    return fval


def normalize_repo_path(path: str) -> str:
    """Normalize a repo-relative path without stripping leading dots from dotfiles."""
    norm = path.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


def matches_path_patterns(changed_paths: list[str], patterns: tuple[str, ...]) -> list[str]:
    """Return sorted unique changed paths matching dir prefixes (`dir/`) or exact files."""
    matched: set[str] = set()
    for raw in changed_paths:
        norm = normalize_repo_path(raw)
        if not norm:
            continue
        for pat in patterns:
            if pat.endswith("/"):
                if norm.startswith(pat):
                    matched.add(norm)
                    break
            elif norm == pat:
                matched.add(norm)
                break
    return sorted(matched)


def matches_bench_paths(changed_paths: list[str], patterns: tuple[str, ...]) -> list[str]:
    """Return sorted unique changed paths matching bench dir prefixes (`dir/`) or exact files."""
    return matches_path_patterns(changed_paths, patterns)


def _list_changed_files(
    repo_root: Path,
    base_oid: str,
    head_oid: str,
) -> tuple[list[str] | None, str | None]:
    """List repo-relative changed paths between merge-base(base_oid, head_oid) and head_oid."""
    if not _valid_oid(base_oid) or not _valid_oid(head_oid):
        return None, "invalid base or head commit OID"
    rc, out, err, run_err = _run(
        [
            "git",
            "-c",
            "core.quotepath=false",
            "diff",
            "--name-only",
            "--no-renames",
            "-z",
            f"{base_oid}...{head_oid}",
        ],
        repo_root,
    )
    if run_err is not None:
        return None, f"git diff exec error: {run_err}"
    if rc != 0:
        return None, f"git diff failed: {_tail(err) or _tail(out) or f'exit {rc}'}"
    paths = [normalize_repo_path(p) for p in out.split("\0") if p]
    return sorted(set(p for p in paths if p)), None


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant not allowed: {token}")


def _no_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, val in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key!r}")
        obj[key] = val
    return obj


def _strict_json_loads(text: str) -> Any:
    """Parse JSON strictly, rejecting NaN/Infinity constants and duplicate object keys."""
    return json.loads(
        text,
        parse_constant=_reject_json_constant,
        object_pairs_hook=_no_duplicate_json_keys,
    )


def _validate_numeric_tree(
    obj: Any,
    path: str,
    allow_meta_strings: bool = False,
    depth: int = 0,
) -> str | None:
    """Reject bool-as-int, null, strings (except nested metric metadata keys), and non-finite floats."""
    if obj is None:
        return f"invalid null value at {path} (expected number)"
    if isinstance(obj, bool):
        return f"invalid bool value at {path} (expected number)"
    if isinstance(obj, (int, float)):
        if not math.isfinite(obj):
            return f"non-finite number at {path}"
        return None
    if isinstance(obj, str):
        return f"invalid string value at {path} (expected number)"
    if isinstance(obj, dict):
        for key, val in obj.items():
            meta_ok = allow_meta_strings and depth == 1 and key in _METRIC_STR_META_KEYS
            if meta_ok:
                if not isinstance(val, str):
                    return f"invalid metadata value at {path}.{key} (expected string)"
                continue
            err = _validate_numeric_tree(
                val,
                f"{path}.{key}",
                allow_meta_strings=allow_meta_strings,
                depth=depth + 1,
            )
            if err is not None:
                return err
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            err = _validate_numeric_tree(
                item,
                f"{path}[{idx}]",
                allow_meta_strings=False,
                depth=depth + 1,
            )
            if err is not None:
                return err
    return None


def _validate_comparison(comp: Any) -> str | None:
    """Validate #1770/#1796 `comparison` object; return error message or None."""
    if not isinstance(comp, dict):
        return "malformed bench JSON output: 'comparison' must be an object"
    if "passed" not in comp or not isinstance(comp["passed"], bool):
        return "malformed bench JSON output: 'comparison.passed' must be a boolean"

    regressed = comp.get("regressed_metrics")
    if regressed is not None:
        if not isinstance(regressed, list) or not all(isinstance(x, str) for x in regressed):
            return "malformed bench JSON output: 'comparison.regressed_metrics' must be a list of strings"

    for num_key in ("max_regression_pct", "geomean_speedup"):
        if num_key in comp:
            val = comp[num_key]
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                return f"malformed bench JSON output: 'comparison.{num_key}' must be a finite number"

    failing_rows: list[str] = []
    rows = comp.get("rows")
    if rows is not None:
        if not isinstance(rows, list):
            return "malformed bench JSON output: 'comparison.rows' must be a list"
        for idx, row in enumerate(rows):
            if not isinstance(row, dict):
                return f"malformed bench JSON output: 'comparison.rows[{idx}]' must be an object"
            rstatus = row.get("status")
            if isinstance(rstatus, str) and rstatus.strip().upper() in {
                "REGRESSION",
                "REGRESSED",
                "FAIL",
                "FAILED",
                "ERROR",
            }:
                failing_rows.append(str(row.get("metric") or f"rows[{idx}]"))
            for rkey, rval in row.items():
                if rkey in _COMPARISON_NUMERIC_KEYS:
                    if isinstance(rval, bool) or not isinstance(rval, (int, float)) or not math.isfinite(rval):
                        return f"malformed bench JSON output: 'comparison.rows[{idx}].{rkey}' must be a finite number"

    if comp["passed"] is False:
        if isinstance(regressed, list) and regressed:
            return f"bench regression: {', '.join(regressed)}"
        if failing_rows:
            return f"bench regression: {', '.join(failing_rows)}"
        return "bench reported comparison.passed=false"

    if isinstance(regressed, list) and regressed:
        return f"bench contradiction: comparison.passed=true with regressed_metrics={', '.join(regressed)}"
    if failing_rows:
        return f"bench contradiction: comparison.passed=true with failing row(s): {', '.join(failing_rows)}"

    return None


def _looks_like_json(text: str) -> bool:
    stripped = text.lstrip()
    if not stripped:
        return False
    if stripped[0] in "{[":
        return True
    if stripped in {"true", "false", "null", "NaN", "Infinity", "-Infinity"}:
        return True
    return False


def validate_bench_json(
    stdout: str,
    require_json: bool = False,
) -> tuple[dict[str, Any] | None, str | None, str | None]:
    """Validate JSON emitted by a bench script.

    When `require_json=True`, stdout must be a single valid JSON object (no
    leading/trailing log lines). Always rejects NaN/Infinity, bool-as-int, null
    metric leaves, and failing verdict fields (`ok`, `passed`, `pass`,
    `regression`, `regressed`, `error`, `status`, `comparison.passed`).
    """
    stripped = stdout.strip()
    if not stripped:
        if require_json:
            return None, "malformed bench JSON output: empty stdout (expected JSON object)", None
        return None, None, None
    if not require_json and not _looks_like_json(stripped):
        return None, None, None

    try:
        loaded = _strict_json_loads(stripped)
    except (json.JSONDecodeError, ValueError) as exc:
        return None, f"malformed bench JSON output: {exc}", None

    if not isinstance(loaded, dict):
        return None, "malformed bench JSON output: root must be an object", None

    for bool_key in ("ok", "passed", "pass"):
        if bool_key in loaded:
            if not isinstance(loaded[bool_key], bool):
                return loaded, f"malformed bench JSON output: '{bool_key}' must be a boolean", None
            if loaded[bool_key] is False:
                return loaded, f"bench reported {bool_key}=false", None

    for reg_key in ("regression", "regressed"):
        if reg_key in loaded:
            if not isinstance(loaded[reg_key], bool):
                return loaded, f"malformed bench JSON output: '{reg_key}' must be a boolean", None
            if loaded[reg_key] is True:
                return loaded, f"bench reported {reg_key}=true", None

    if "error" in loaded and loaded["error"] not in (None, ""):
        return loaded, f"bench reported error: {loaded['error']}", None

    status_override: str | None = None
    if "status" in loaded:
        raw_status = loaded["status"]
        if not isinstance(raw_status, str):
            return loaded, "malformed bench JSON output: 'status' must be a string", None
        norm_status = raw_status.strip().upper()
        if norm_status in {"FAIL", "FAILED", "ERROR", "REGRESSION", "REGRESSED"}:
            return loaded, f"bench reported status={raw_status}", None
        if norm_status == "WARN":
            status_override = "WARN"
        elif norm_status not in {"PASS", "PASSED", "OK"}:
            return loaded, f"malformed bench JSON output: unknown status={raw_status!r}", None

    if "comparison" in loaded:
        comp_err = _validate_comparison(loaded["comparison"])
        if comp_err is not None:
            return loaded, comp_err, None

    for key, val in loaded.items():
        if key in _BENCH_JSON_METRIC_CONTAINERS:
            if not isinstance(val, dict):
                return loaded, f"malformed bench JSON output: '{key}' must be an object", None
            err = _validate_numeric_tree(val, key, allow_meta_strings=(key == "metrics"))
            if err is not None:
                return loaded, f"malformed bench JSON output: {err}", None
        elif key == "summary":
            if isinstance(val, dict):
                err = _validate_numeric_tree(val, key)
                if err is not None:
                    return loaded, f"malformed bench JSON output: {err}", None
            elif not isinstance(val, str):
                return (
                    loaded,
                    "malformed bench JSON output: 'summary' must be a string or object",
                    None,
                )
        elif key.endswith(_BENCH_NUMERIC_SUFFIXES):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                return (
                    loaded,
                    f"malformed bench JSON output: '{key}' must be a number (not bool)",
                    None,
                )
            if not math.isfinite(val):
                return loaded, f"malformed bench JSON output: '{key}' must be finite", None

    return loaded, None, status_override


def check_tls_platform(
    repo_root: Path,
    base_oid: str | None,
    head_oid: str | None,
    changed_paths: list[str] | None = None,
    diff_err: str | None = None,
    timeout: float = TLS_TIMEOUT_S,
) -> dict[str, Any]:
    """Run scripts/check_tls_platform.py automatically when TLS/crypto paths are touched."""
    start = _now_ms()
    if changed_paths is None and diff_err is None:
        if not base_oid or not head_oid:
            return _result(
                "tls_platform",
                "SKIPPED",
                start,
                "base or head commit unresolved",
                {"matched_paths": [], "reason": "base or head commit unresolved"},
            )
        changed_paths, diff_err = _list_changed_files(repo_root, base_oid, head_oid)

    if diff_err is not None or changed_paths is None:
        return _result(
            "tls_platform",
            "FAIL",
            start,
            diff_err or "git diff failed",
            {"reason": "git diff failed"},
        )

    matched = matches_path_patterns(changed_paths, TLS_TRIGGER_PATHS)
    if not matched:
        return _result(
            "tls_platform",
            "SKIPPED",
            start,
            "no TLS/crypto paths touched",
            {"matched_paths": []},
        )

    script_rel = "scripts/check_tls_platform.py"
    script = repo_root / script_rel
    if script.is_symlink() and not script.is_file():
        return _result(
            "tls_platform",
            "FAIL",
            start,
            f"broken tls_platform script symlink: {script_rel}",
            {"script": script_rel, "matched_paths": matched, "reason": "broken symlink"},
        )
    if script.exists() and not script.is_file():
        return _result(
            "tls_platform",
            "FAIL",
            start,
            f"tls_platform script is not a regular file: {script_rel}",
            {"script": script_rel, "matched_paths": matched, "reason": "not a file"},
        )
    if not script.exists():
        return _result(
            "tls_platform",
            "FAIL",
            start,
            f"missing tls_platform script: {script_rel}",
            {"script": script_rel, "matched_paths": matched, "reason": "missing script"},
        )

    rc, out, err, run_err = _run(
        [sys.executable, str(script), "--root", str(repo_root)],
        repo_root,
        timeout=timeout,
    )
    if run_err is not None:
        return _result(
            "tls_platform",
            "FAIL",
            start,
            f"exec error: {run_err}",
            {"script": script_rel, "matched_paths": matched, "reason": "exec error", "error": run_err},
        )

    report: dict[str, Any] | None = None
    json_err: str | None = None
    if out.strip():
        try:
            loaded = _strict_json_loads(out)
            if isinstance(loaded, dict):
                report = loaded
            else:
                json_err = "malformed check_tls_platform JSON: root must be an object"
        except (json.JSONDecodeError, ValueError) as exc:
            json_err = f"malformed check_tls_platform JSON: {exc}"
    else:
        json_err = "empty output from check_tls_platform.py"

    details: dict[str, Any] = {
        "script": script_rel,
        "matched_paths": matched,
        "returncode": rc,
    }
    if report is not None:
        details["report"] = report

    if json_err is not None:
        detail = _tail(err) or _tail(out) or json_err
        summary = f"exit {rc}: {detail}" if rc != 0 else json_err
        details["reason"] = "tls policy failed" if rc != 0 else "invalid json"
        return _result("tls_platform", "FAIL", start, summary, details)

    assert report is not None
    ok_val = report.get("ok")
    if not isinstance(ok_val, bool):
        details["reason"] = "invalid json"
        return _result(
            "tls_platform",
            "FAIL",
            start,
            "malformed check_tls_platform JSON: 'ok' must be a boolean",
            details,
        )

    raw_errors = report.get("errors")
    if raw_errors is not None and not isinstance(raw_errors, list):
        details["reason"] = "invalid json"
        return _result(
            "tls_platform",
            "FAIL",
            start,
            "malformed check_tls_platform JSON: 'errors' must be a list",
            details,
        )
    errors = raw_errors or []

    if rc != 0 or ok_val is False or errors:
        if errors:
            msgs = [str(e) for e in errors[:3]]
            summary = f"{len(errors)} violation(s): " + "; ".join(msgs)
        else:
            summary = f"exit {rc}: {_tail(err) or _tail(out) or 'TLS platform policy failed'}"
        details["reason"] = "tls policy violated"
        return _result("tls_platform", "FAIL", start, summary, details)

    packages = report.get("packages")
    graph_sha = report.get("graph_sha256")
    summary = f"{len(matched)} TLS path(s) touched; TLS policy verified"
    if isinstance(packages, dict):
        summary += f" ({len(packages)} graph pkg(s))"
    if isinstance(graph_sha, str) and graph_sha:
        summary += f" [sha256:{graph_sha[:12]}]"
    return _result("tls_platform", "PASS", start, summary, details)


def check_x17_budgets(
    repo_root: Path,
    base_oid: str | None,
    head_oid: str | None,
    changed_paths: list[str] | None = None,
    diff_err: str | None = None,
    timeout: float = X17_BUDGET_TIMEOUT_S,
) -> dict[str, Any]:
    """Run scripts/perf/enforce_x17_budgets.py and its unit tests when x17 perf paths change."""
    start = _now_ms()
    if changed_paths is None and diff_err is None:
        if not base_oid or not head_oid:
            return _result(
                "x17_budgets",
                "SKIPPED",
                start,
                "base or head commit unresolved",
                {"matched_paths": [], "reason": "base or head commit unresolved"},
            )
        changed_paths, diff_err = _list_changed_files(repo_root, base_oid, head_oid)

    if diff_err is not None or changed_paths is None:
        return _result(
            "x17_budgets",
            "FAIL",
            start,
            diff_err or "git diff failed",
            {"reason": "git diff failed"},
        )

    matched = matches_path_patterns(changed_paths, X17_BUDGET_TRIGGER_PATHS)
    if not matched:
        return _result(
            "x17_budgets",
            "SKIPPED",
            start,
            "no x17 budget/perf paths touched",
            {"matched_paths": []},
        )

    required_files = (
        ("script", "scripts/perf/enforce_x17_budgets.py"),
        ("budgets", "docs/perf/x17/baseline_budgets.json"),
        ("history", "docs/perf/x17/history.jsonl"),
        ("test", "scripts/tests/test_enforce_x17_budgets.py"),
    )
    resolved: dict[str, Path] = {}
    for label, rel in required_files:
        path = repo_root / rel
        if path.is_symlink() and not path.is_file():
            return _result(
                "x17_budgets",
                "FAIL",
                start,
                f"broken x17_budgets {label} symlink: {rel}",
                {label: rel, "matched_paths": matched, "reason": "broken symlink"},
            )
        if path.exists() and not path.is_file():
            return _result(
                "x17_budgets",
                "FAIL",
                start,
                f"x17_budgets {label} is not a regular file: {rel}",
                {label: rel, "matched_paths": matched, "reason": "not a file"},
            )
        if not path.exists():
            return _result(
                "x17_budgets",
                "FAIL",
                start,
                f"missing x17_budgets {label}: {rel}",
                {label: rel, "matched_paths": matched, "reason": f"missing {label}"},
            )
        resolved[label] = path

    rc, out, err, run_err = _run(
        [
            sys.executable,
            str(resolved["script"]),
            "--budgets",
            str(resolved["budgets"]),
            "--history",
            str(resolved["history"]),
            "--json",
        ],
        repo_root,
        timeout=timeout,
    )
    if run_err is not None:
        return _result(
            "x17_budgets",
            "FAIL",
            start,
            f"exec error: {run_err}",
            {"matched_paths": matched, "reason": "exec error", "error": run_err},
        )

    report: dict[str, Any] | None = None
    json_err: str | None = None
    if out.strip():
        try:
            loaded = _strict_json_loads(out)
            if isinstance(loaded, dict):
                report = loaded
            else:
                json_err = "malformed enforce_x17_budgets JSON: root must be an object"
        except (json.JSONDecodeError, ValueError) as exc:
            json_err = f"malformed enforce_x17_budgets JSON: {exc}"
    else:
        json_err = "empty output from enforce_x17_budgets.py"

    details: dict[str, Any] = {
        "script": "scripts/perf/enforce_x17_budgets.py",
        "budgets": "docs/perf/x17/baseline_budgets.json",
        "history": "docs/perf/x17/history.jsonl",
        "test": "scripts/tests/test_enforce_x17_budgets.py",
        "matched_paths": matched,
        "returncode": rc,
    }
    if report is not None:
        details["report"] = report

    if json_err is not None:
        detail = _tail(err) or _tail(out) or json_err
        summary = f"exit {rc}: {detail}" if rc != 0 else json_err
        details["reason"] = "x17 budget gate failed" if rc != 0 else "invalid json"
        return _result("x17_budgets", "FAIL", start, summary, details)

    assert report is not None
    raw_status = report.get("status")
    failures = report.get("failures")
    forbid_hits = report.get("forbid_hits")
    checked_count = report.get("checked_count")
    passed_count = report.get("passed_count")
    failed_count = report.get("failed_count")
    missing_count = report.get("missing_count")

    if (
        not isinstance(raw_status, str)
        or not isinstance(failures, list)
        or not isinstance(forbid_hits, list)
        or not isinstance(checked_count, int)
        or isinstance(checked_count, bool)
        or not isinstance(passed_count, int)
        or isinstance(passed_count, bool)
        or not isinstance(failed_count, int)
        or isinstance(failed_count, bool)
        or not isinstance(missing_count, int)
        or isinstance(missing_count, bool)
    ):
        details["reason"] = "invalid json"
        return _result(
            "x17_budgets",
            "FAIL",
            start,
            "malformed enforce_x17_budgets JSON: missing or invalid summary fields",
            details,
        )

    if (
        rc != 0
        or raw_status != "PASS"
        or checked_count <= 0
        or passed_count != checked_count
        or failed_count != 0
        or missing_count != 0
        or forbid_hits
        or failures
    ):
        if failures:
            summary = f"{len(failures)} budget failure(s): " + "; ".join(str(x) for x in failures[:3])
        elif checked_count <= 0:
            summary = "x17 budget gate checked 0 metrics"
        else:
            summary = f"exit {rc}: {_tail(err) or _tail(out) or f'status={raw_status}'}"
        details["reason"] = "x17 budget violated"
        return _result("x17_budgets", "FAIL", start, summary, details)

    test_env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    trc, tout, terr, trun_err = _run(
        [sys.executable, "-m", "unittest", "scripts/tests/test_enforce_x17_budgets.py"],
        repo_root,
        timeout=timeout,
        env=test_env,
    )
    details["test_returncode"] = trc
    if trun_err is not None:
        details["reason"] = "test exec error"
        return _result("x17_budgets", "FAIL", start, f"unittest exec error: {trun_err}", details)
    if trc != 0:
        detail = _tail(terr) or _tail(tout) or f"exit {trc}"
        details["reason"] = "x17 budget tests failed"
        return _result("x17_budgets", "FAIL", start, f"unittest failed: {detail}", details)

    summary = f"{len(matched)} x17 perf path(s) touched; {passed_count} budget(s) + unittest passed"
    return _result("x17_budgets", "PASS", start, summary, details)


def check_overlap(
    repo_root: Path,
    base_ref: str,
    head_ref: str,
    enabled: bool = False,
    overlap_base: str | None = None,
    base_oid: str | None = None,
    head_oid: str | None = None,
    pr: int | None = None,
    overlap_timeout: float = OVERLAP_TIMEOUT_S,
    changed_paths: list[str] | None = None,
    diff_err: str | None = None,
) -> dict[str, Any]:
    """Run scripts/ci/pr_overlap_radar.py against changed files when --overlap is enabled."""
    start = _now_ms()
    if not enabled:
        return _result("pr_overlap", "SKIPPED", start, "--overlap not specified")

    timeout = _valid_bench_timeout(overlap_timeout)
    if timeout is None:
        return _result(
            "pr_overlap",
            "FAIL",
            start,
            f"invalid overlap timeout: {overlap_timeout!r}",
            {"reason": "invalid timeout"},
        )

    script_rel = "scripts/ci/pr_overlap_radar.py"
    script = repo_root / script_rel
    if script.is_symlink() and not script.is_file():
        return _result(
            "pr_overlap",
            "FAIL",
            start,
            f"broken overlap script symlink: {script_rel}",
            {"script": script_rel, "reason": "broken symlink"},
        )
    if not script.is_file():
        return _result(
            "pr_overlap",
            "FAIL",
            start,
            f"missing overlap script: {script_rel}",
            {"script": script_rel, "reason": "missing script"},
        )

    eff_base_ref = overlap_base if overlap_base is not None else base_ref
    if overlap_base is not None:
        stripped = overlap_base.strip() if isinstance(overlap_base, str) else ""
        if not stripped or stripped.startswith("-"):
            return _result(
                "pr_overlap",
                "FAIL",
                start,
                f"invalid --overlap-base ref: {overlap_base!r}",
                {"overlap_base": overlap_base, "reason": "invalid overlap_base"},
            )
        eff_base_oid, base_err = _resolve_commit(repo_root, stripped)
        if eff_base_oid is None:
            return _result(
                "pr_overlap",
                "FAIL",
                start,
                f"cannot resolve --overlap-base '{stripped}': {base_err}",
                {"overlap_base": stripped, "reason": "invalid overlap_base"},
            )
        if head_oid is None:
            head_oid, head_err = _resolve_commit(repo_root, head_ref)
            if head_oid is None:
                return _result(
                    "pr_overlap",
                    "FAIL",
                    start,
                    f"cannot resolve head '{head_ref}': {head_err}",
                    {"head": head_ref, "reason": "invalid head"},
                )
        paths, d_err = _list_changed_files(repo_root, eff_base_oid, head_oid)
    else:
        if base_oid is None:
            base_oid, base_err = _resolve_commit(repo_root, base_ref)
            if base_oid is None:
                return _result(
                    "pr_overlap",
                    "FAIL",
                    start,
                    f"cannot resolve base '{base_ref}': {base_err}",
                    {"base": base_ref, "reason": "invalid base"},
                )
        if head_oid is None:
            head_oid, head_err = _resolve_commit(repo_root, head_ref)
            if head_oid is None:
                return _result(
                    "pr_overlap",
                    "FAIL",
                    start,
                    f"cannot resolve head '{head_ref}': {head_err}",
                    {"head": head_ref, "reason": "invalid head"},
                )
        if changed_paths is not None or diff_err is not None:
            paths, d_err = changed_paths, diff_err
        else:
            paths, d_err = _list_changed_files(repo_root, base_oid, head_oid)

    if d_err is not None or paths is None:
        return _result(
            "pr_overlap",
            "FAIL",
            start,
            d_err or "git diff failed",
            {"base": eff_base_ref, "reason": "git diff failed"},
        )

    if not paths:
        return _result(
            "pr_overlap",
            "SKIPPED",
            start,
            f"no changed files between {eff_base_ref} and {head_ref}",
            {
                "base": eff_base_ref,
                "head": head_ref,
                "changed_paths": [],
                "reason": "no changed paths",
            },
        )

    cmd = [
        sys.executable,
        str(script),
        "check-paths",
        "--repo-root",
        str(repo_root),
        "--paths-file",
        "-",
        "--timeout",
        f"{max(0.1, timeout):g}",
        "--json",
    ]
    valid_pr = _valid_pr_number(pr)
    if valid_pr is not None:
        cmd.extend(["--exclude-pr", str(valid_pr)])

    rc, out, err, run_err = _run(
        cmd,
        repo_root,
        timeout=timeout,
        stdin_text="\n".join(paths) + "\n",
    )
    if run_err is not None:
        return _result(
            "pr_overlap",
            "FAIL",
            start,
            f"exec error: {run_err}",
            {
                "script": script_rel,
                "base": eff_base_ref,
                "changed_paths": paths,
                "reason": "exec error",
                "error": run_err,
            },
        )

    report: dict[str, Any] | None = None
    json_err: str | None = None
    if out.strip():
        try:
            loaded = _strict_json_loads(out)
            if isinstance(loaded, dict):
                report = loaded
            else:
                json_err = "malformed overlap JSON: root must be an object"
        except (json.JSONDecodeError, ValueError) as exc:
            json_err = f"malformed overlap JSON: {exc}"
    else:
        json_err = "empty output from pr_overlap_radar.py"

    details: dict[str, Any] = {
        "script": script_rel,
        "base": eff_base_ref,
        "head": head_ref,
        "changed_paths": paths,
        "returncode": rc,
    }
    if report is not None:
        details["radar"] = report

    if json_err is not None or report is None:
        detail = _tail(err) or _tail(out) or json_err or "invalid overlap output"
        summary = f"overlap check failed (exit {rc}): {detail}" if rc != 0 else json_err or detail
        details["reason"] = "invalid overlap output"
        return _result("pr_overlap", "FAIL", start, summary, details)

    radar_ok = report.get("ok")
    radar_status = report.get("status")
    overlaps = report.get("overlaps")
    summary_obj = report.get("summary")
    raw_warnings = report.get("warnings")

    if radar_ok is not None and not isinstance(radar_ok, bool):
        details["reason"] = "invalid overlap output"
        return _result(
            "pr_overlap",
            "FAIL",
            start,
            "malformed overlap JSON: 'ok' must be a boolean",
            details,
        )
    if overlaps is not None and not isinstance(overlaps, list):
        details["reason"] = "invalid overlap output"
        return _result(
            "pr_overlap",
            "FAIL",
            start,
            "malformed overlap JSON: 'overlaps' must be a list",
            details,
        )
    if raw_warnings is not None and (
        not isinstance(raw_warnings, list) or not all(isinstance(w, str) for w in raw_warnings)
    ):
        details["reason"] = "invalid overlap output"
        return _result(
            "pr_overlap",
            "FAIL",
            start,
            "malformed overlap JSON: 'warnings' must be a list of strings",
            details,
        )
    warnings = list(raw_warnings or [])

    if rc == 0:
        if radar_ok is False or radar_status in {"CONFLICT", "ERROR"}:
            details["reason"] = "contradictory overlap status"
            return _result(
                "pr_overlap",
                "FAIL",
                start,
                f"overlap check contradiction: exit 0 with ok={radar_ok} status={radar_status}",
                details,
                warnings,
            )
        if radar_status not in {"DISJOINT", "WARN_STALE_ONLY"} or radar_ok is not True:
            details["reason"] = "unexpected overlap status"
            return _result(
                "pr_overlap",
                "FAIL",
                start,
                f"malformed overlap JSON: unexpected status={radar_status!r} ok={radar_ok!r}",
                details,
                warnings,
            )
        scanned = summary_obj.get("open_prs_scanned", "?") if isinstance(summary_obj, dict) else "?"
        if radar_status == "WARN_STALE_ONLY":
            warn_prs = summary_obj.get("warning_prs", []) if isinstance(summary_obj, dict) else []
            pr_txt = (
                ", ".join(f"#{p}" for p in warn_prs[:5])
                if isinstance(warn_prs, list) and warn_prs
                else "open PR(s)"
            )
            return _result(
                "pr_overlap",
                "WARN",
                start,
                f"stale/draft overlap with {pr_txt} ({len(paths)} path(s) checked)",
                details,
                warnings,
            )
        return _result(
            "pr_overlap",
            "PASS",
            start,
            f"disjoint across {scanned} open PR(s) ({len(paths)} path(s) checked)",
            details,
            warnings,
        )

    if rc == 1 and radar_status == "CONFLICT":
        ov_list = [o for o in (overlaps or []) if isinstance(o, dict)]
        blocking = [o for o in ov_list if o.get("blocking", True)] or ov_list
        details["overlaps"] = ov_list
        parts: list[str] = []
        for ov in blocking[:4]:
            pr_num = ov.get("pr", "?")
            ov_paths = [
                m["pr_path"]
                for m in ov.get("overlapping_paths", [])
                if isinstance(m, dict) and isinstance(m.get("pr_path"), str)
            ]
            path_txt = ", ".join(ov_paths[:3])
            if len(ov_paths) > 3:
                path_txt += f", +{len(ov_paths) - 3} more"
            parts.append(f"PR #{pr_num}" + (f" ({path_txt})" if path_txt else ""))
        if len(blocking) > 4:
            parts.append(f"+{len(blocking) - 4} more")
        summary = f"conflict with {len(blocking) or '?'} open PR(s): " + (
            "; ".join(parts) if parts else "overlap detected"
        )
        details["reason"] = "pr overlap conflict"
        return _result("pr_overlap", "CONFLICT", start, summary, details, warnings)

    err_msg = (
        report.get("error")
        if isinstance(report.get("error"), str) and report.get("error")
        else (_tail(err) or _tail(out) or f"exit {rc}")
    )
    details["reason"] = "overlap check failed"
    return _result(
        "pr_overlap",
        "FAIL",
        start,
        f"overlap check failed (exit {rc}): {err_msg}",
        details,
        warnings,
    )


def parse_bench_allowlist(
    raw_benches: str | list[str] | tuple[str, ...] | None,
    valid_names: tuple[str, ...] = VALID_BENCH_NAMES,
) -> tuple[str, ...] | None:
    """Validate and normalize `--benches` suite selection."""
    if raw_benches is None:
        return None
    if isinstance(raw_benches, str):
        entries: list[str] = [raw_benches]
    elif isinstance(raw_benches, (list, tuple)):
        entries = list(raw_benches)
    else:
        raise ValueError(f"invalid --benches value: {raw_benches!r}")

    if not entries:
        raise ValueError("--benches must name at least one benchmark suite")

    valid_set = set(valid_names)
    selected: list[str] = []
    seen: set[str] = set()
    for entry in entries:
        if not isinstance(entry, str):
            raise ValueError(f"invalid --benches entry: {entry!r}")
        for part in entry.split(","):
            token = part.strip()
            if not token:
                raise ValueError("--benches contains an empty benchmark suite name")
            if token not in valid_set:
                raise ValueError(
                    f"unknown bench suite {token!r}; valid: {', '.join(valid_names)}"
                )
            if token not in seen:
                seen.add(token)
                selected.append(token)
    return tuple(selected)


def check_bench_hooks(
    repo_root: Path,
    base_oid: str | None,
    head_oid: str | None,
    bench_timeout: float = BENCH_TIMEOUT_S,
    hooks: tuple[dict[str, Any], ...] = BENCH_HOOKS,
    benches: str | list[str] | tuple[str, ...] | None = None,
    changed_paths: list[str] | None = None,
    diff_err: str | None = None,
) -> list[dict[str, Any]]:
    """Run path-matched bench hooks sequentially, failing closed on errors/regressions."""
    valid_names = tuple(h["name"] for h in hooks)
    try:
        selected_names = parse_bench_allowlist(benches, valid_names=valid_names)
    except ValueError as exc:
        return [
            _result(
                "benches",
                "FAIL",
                _now_ms(),
                str(exc),
                {"reason": "invalid bench allowlist", "error": str(exc)},
            )
        ]

    explicit_names = set(selected_names) if selected_names is not None else set()
    active_hooks = (
        tuple(h for h in hooks if h["name"] in explicit_names)
        if selected_names is not None
        else hooks
    )

    timeout = _valid_bench_timeout(bench_timeout)
    if timeout is None:
        start = _now_ms()
        return [
            _result(
                f"bench_{hook['name']}",
                "FAIL",
                start,
                f"invalid bench timeout: {bench_timeout!r}",
                {"bench": hook["name"], "script": hook["script"], "reason": "invalid timeout"},
            )
            for hook in active_hooks
        ]

    if not base_oid or not head_oid:
        start = _now_ms()
        if explicit_names:
            results_unresolved: list[dict[str, Any]] = []
            for hook in active_hooks:
                script_rel = hook["script"]
                script_path = repo_root / script_rel
                if script_path.is_symlink() and not script_path.is_file():
                    results_unresolved.append(
                        _result(
                            f"bench_{hook['name']}",
                            "FAIL",
                            start,
                            f"broken bench script symlink: {script_rel}",
                            {"bench": hook["name"], "script": script_rel, "reason": "broken symlink"},
                        )
                    )
                elif not script_path.is_file():
                    results_unresolved.append(
                        _result(
                            f"bench_{hook['name']}",
                            "FAIL",
                            start,
                            f"requested bench script not present: {script_rel}",
                            {
                                "bench": hook["name"],
                                "script": script_rel,
                                "reason": "requested bench script not present",
                                "matched_paths": [],
                            },
                        )
                    )
                else:
                    results_unresolved.append(
                        _result(
                            f"bench_{hook['name']}",
                            "SKIPPED",
                            start,
                            "base or head commit unresolved",
                            {
                                "bench": hook["name"],
                                "script": script_rel,
                                "reason": "base or head commit unresolved",
                                "matched_paths": [],
                            },
                        )
                    )
            return results_unresolved
        return [
            _result(
                f"bench_{hook['name']}",
                "SKIPPED",
                start,
                "base or head commit unresolved",
                {
                    "bench": hook["name"],
                    "script": hook["script"],
                    "reason": "base or head commit unresolved",
                    "matched_paths": [],
                },
            )
            for hook in active_hooks
        ]

    if changed_paths is None and diff_err is None:
        changed_paths, diff_err = _list_changed_files(repo_root, base_oid, head_oid)
    if diff_err is not None or changed_paths is None:
        start = _now_ms()
        msg = diff_err or "git diff failed"
        return [
            _result(
                f"bench_{hook['name']}",
                "FAIL",
                start,
                msg,
                {"bench": hook["name"], "script": hook["script"], "reason": "git diff failed"},
            )
            for hook in active_hooks
        ]

    results: list[dict[str, Any]] = []
    for hook in active_hooks:
        start = _now_ms()
        name = hook["name"]
        script_rel = hook["script"]
        check_name = f"bench_{name}"
        script_path = repo_root / script_rel
        explicit = name in explicit_names
        matched = matches_path_patterns(changed_paths, hook["paths"])

        if script_path.is_symlink() and not script_path.is_file():
            results.append(
                _result(
                    check_name,
                    "FAIL",
                    start,
                    f"broken bench script symlink: {script_rel}",
                    {
                        "bench": name,
                        "script": script_rel,
                        "reason": "broken symlink",
                        "matched_paths": matched,
                    },
                )
            )
            continue

        if explicit and not script_path.is_file():
            results.append(
                _result(
                    check_name,
                    "FAIL",
                    start,
                    f"requested bench script not present: {script_rel}",
                    {
                        "bench": name,
                        "script": script_rel,
                        "reason": "requested bench script not present",
                        "matched_paths": matched,
                    },
                )
            )
            continue

        if not matched:
            results.append(
                _result(
                    check_name,
                    "SKIPPED",
                    start,
                    "no matching changed paths",
                    {
                        "bench": name,
                        "script": script_rel,
                        "reason": "no matching changed paths",
                        "matched_paths": [],
                    },
                )
            )
            continue

        if not script_path.is_file():
            results.append(
                _result(
                    check_name,
                    "SKIPPED",
                    start,
                    f"bench script not present: {script_rel}",
                    {
                        "bench": name,
                        "script": script_rel,
                        "reason": "bench script not present",
                        "matched_paths": matched,
                    },
                )
            )
            continue

        baseline_rel = hook.get("baseline")
        baseline_path = repo_root / baseline_rel if isinstance(baseline_rel, str) and baseline_rel else None
        if baseline_path is not None and baseline_path.is_symlink() and not baseline_path.is_file():
            results.append(
                _result(
                    check_name,
                    "FAIL",
                    start,
                    f"broken baseline symlink: {baseline_rel}",
                    {
                        "bench": name,
                        "script": script_rel,
                        "baseline": baseline_rel,
                        "reason": "broken baseline symlink",
                        "matched_paths": matched,
                    },
                )
            )
            continue

        baseline_used = baseline_path is not None and baseline_path.is_file()
        baseline_missing = (
            baseline_rel is not None
            and not baseline_used
            and not bool(hook.get("baseline_optional", False))
        )
        cmd = [sys.executable, str(script_path), "--json"]
        if baseline_used and baseline_path is not None:
            cmd.extend(["--compare", str(baseline_path)])

        rc, out, err, run_err = _run(cmd, repo_root, timeout=timeout)
        if run_err is not None:
            results.append(
                _result(
                    check_name,
                    "FAIL",
                    start,
                    f"exec error: {run_err}",
                    {
                        "bench": name,
                        "script": script_rel,
                        "baseline": baseline_rel,
                        "baseline_used": baseline_used,
                        "baseline_missing": baseline_missing,
                        "reason": "exec error",
                        "error": run_err,
                        "matched_paths": matched,
                    },
                )
            )
            continue

        parsed, json_err, status_override = validate_bench_json(out, require_json=True)
        details: dict[str, Any] = {
            "bench": name,
            "script": script_rel,
            "baseline": baseline_rel,
            "baseline_used": baseline_used,
            "baseline_missing": baseline_missing,
            "returncode": rc,
            "matched_paths": matched,
        }
        if parsed is not None:
            details["report"] = parsed

        if rc != 0:
            detail = _tail(err) or (json_err if out.strip() else None) or _tail(out) or f"exit {rc}"
            summary = f"exit {rc}: {detail}"
            details["reason"] = "bench failed"
            results.append(_result(check_name, "FAIL", start, summary, details))
            continue

        if json_err is not None:
            details["reason"] = "invalid bench output"
            results.append(_result(check_name, "FAIL", start, json_err, details))
            continue

        warnings: list[str] = []
        status = status_override or "PASS"
        if details["baseline_missing"]:
            warnings.append(f"baseline missing: {baseline_rel} (ran --json without --compare)")
            if status == "PASS":
                status = "WARN"

        if parsed is not None and isinstance(parsed.get("summary"), str):
            summary = parsed["summary"]
        elif parsed is not None and isinstance(parsed.get("comparison"), dict):
            geomean = parsed["comparison"].get("geomean_speedup")
            suffix = f" (geomean {geomean}x)" if isinstance(geomean, (int, float)) and not isinstance(geomean, bool) else ""
            summary = f"{len(matched)} matched file(s), comparison passed{suffix}"
        elif details["baseline_missing"]:
            summary = f"{len(matched)} matched file(s), bench passed (baseline missing: {baseline_rel})"
        else:
            summary = f"{len(matched)} matched file(s), bench passed"
            if status == "WARN":
                summary = f"{len(matched)} matched file(s), bench warned"
        results.append(_result(check_name, status, start, summary, details, warnings))

    return results


def format_human(report: dict[str, Any]) -> str:
    lines: list[str] = []
    name_w = max(len(c["name"]) for c in report["checks"])
    for c in report["checks"]:
        lines.append(f"{c['status']:<8}  {c['name']:<{name_w}}  {c['duration_ms']:>5}ms  {c['summary']}")
        if c["name"] == "merge_queue" and c["status"] == "CONFLICT":
            for entry in c["details"].get("entries", []):
                if entry["status"] == "CONFLICT":
                    intro = ", ".join(entry.get("introduced_files") or []) or "(inherited)"
                    all_files = ", ".join(entry.get("files") or [])
                    lines.append(
                        f"          -> pos {entry['position']} PR #{entry['pr']}: "
                        f"files=[{all_files}] introduced=[{intro}]"
                    )
        if c["name"] == "pr_overlap" and c["status"] == "CONFLICT":
            for ov in c["details"].get("overlaps", []):
                if not isinstance(ov, dict) or not ov.get("blocking", True):
                    continue
                ov_paths = [
                    m.get("pr_path", "")
                    for m in ov.get("overlapping_paths", [])
                    if isinstance(m, dict)
                ]
                title = ov.get("title", "")
                lines.append(
                    f"          -> PR #{ov.get('pr', '?')} [{ov.get('classification', '?')}] "
                    f"{title}: files=[{', '.join(ov_paths[:6])}]"
                )
        for warn in c.get("warnings", []):
            lines.append(f"          WARN: {warn}")
    counts = report["counts"]
    lines.append(
        f"RESULT: {report['status']} in {report['duration_ms']}ms "
        f"(pass={counts['pass']} warn={counts['warn']} fail={counts['fail']} "
        f"conflict={counts['conflict']} skipped={counts['skipped']})"
    )
    return "\n".join(lines)


def run_gates(
    repo_root: Path,
    base_ref: str = "origin/master",
    head_ref: str = "HEAD",
    mq: bool = False,
    pr: int | None = None,
    slack_warn: int = DEFAULT_SLACK_WARN,
    run_benches: bool = False,
    bench_timeout: float = BENCH_TIMEOUT_S,
    bench_json_out: Path | None = None,
    benches: str | list[str] | tuple[str, ...] | None = None,
    overlap: bool = False,
    overlap_base: str | None = None,
    overlap_timeout: float = OVERLAP_TIMEOUT_S,
) -> dict[str, Any]:
    total_start = _now_ms()
    repo_root = repo_root.resolve()
    benches_enabled = run_benches or (benches is not None)

    with ThreadPoolExecutor(max_workers=8) as pool:
        f_ksize = pool.submit(check_kernel_size, repo_root, slack_warn)
        f_abi = pool.submit(check_abi_freeze, repo_root)
        f_swp = pool.submit(check_self_wait_pin, repo_root)
        f_wire = pool.submit(check_mesa_wire, repo_root)
        f_pr = pool.submit(check_x17_pr_toml, repo_root, pr)
        f_base = pool.submit(check_merge_base, repo_root, base_ref, head_ref)

        base_res, base_oid, head_oid = f_base.result()
        changed_paths: list[str] | None = None
        diff_err: str | None = None
        if base_oid and head_oid:
            changed_paths, diff_err = _list_changed_files(repo_root, base_oid, head_oid)

        f_tls = pool.submit(
            check_tls_platform,
            repo_root,
            base_oid,
            head_oid,
            changed_paths=changed_paths,
            diff_err=diff_err,
        )
        f_x17_budgets = pool.submit(
            check_x17_budgets,
            repo_root,
            base_oid,
            head_oid,
            changed_paths=changed_paths,
            diff_err=diff_err,
        )
        f_overlap = pool.submit(
            check_overlap,
            repo_root,
            base_ref,
            head_ref,
            enabled=overlap,
            overlap_base=overlap_base,
            base_oid=base_oid,
            head_oid=head_oid,
            pr=pr,
            overlap_timeout=overlap_timeout,
            changed_paths=changed_paths,
            diff_err=diff_err,
        )
        f_mq = pool.submit(check_merge_queue, repo_root, base_ref, head_oid, mq, pr)

        checks = [
            f_ksize.result(),
            f_abi.result(),
            f_swp.result(),
            f_wire.result(),
            f_pr.result(),
            f_tls.result(),
            f_x17_budgets.result(),
            base_res,
            f_mq.result(),
            f_overlap.result(),
        ]

    bench_checks: list[dict[str, Any]] = []
    if benches_enabled:
        bench_checks = check_bench_hooks(
            repo_root,
            base_oid,
            head_oid,
            bench_timeout=bench_timeout,
            benches=benches,
            changed_paths=changed_paths,
            diff_err=diff_err,
        )
        checks.extend(bench_checks)

    if benches_enabled and bench_json_out is not None:
        write_start = _now_ms()
        selected_benches_meta: list[str]
        if benches is not None:
            try:
                selected_benches_meta = list(parse_bench_allowlist(benches) or VALID_BENCH_NAMES)
            except ValueError:
                selected_benches_meta = []
        else:
            selected_benches_meta = list(VALID_BENCH_NAMES)
        bench_payload = {
            "ok": all(c["status"] in {"PASS", "WARN", "SKIPPED"} for c in bench_checks),
            "repo_root": str(repo_root),
            "base": base_ref,
            "head": head_ref,
            "bench_timeout_s": _valid_bench_timeout(bench_timeout),
            "selected_benches": selected_benches_meta,
            "benches": bench_checks,
        }
        try:
            bench_json_out.parent.mkdir(parents=True, exist_ok=True)
            bench_json_out.write_text(
                json.dumps(bench_payload, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        except OSError as exc:
            checks.append(
                _result(
                    "bench_json_out",
                    "FAIL",
                    write_start,
                    f"failed to write {bench_json_out}: {exc}",
                    {"path": str(bench_json_out), "error": str(exc)},
                )
            )

    counts = {"pass": 0, "warn": 0, "fail": 0, "conflict": 0, "skipped": 0}
    warnings: list[str] = []
    for c in checks:
        key = c["status"].lower()
        if key in counts:
            counts[key] += 1
        warnings.extend(c.get("warnings", []))

    if counts["fail"] > 0:
        status = "FAIL"
    elif counts["conflict"] > 0:
        status = "CONFLICT"
    elif counts["warn"] > 0:
        status = "WARN"
    else:
        status = "PASS"

    return {
        "ok": status in {"PASS", "WARN"},
        "status": status,
        "repo_root": str(repo_root),
        "base": base_ref,
        "head": head_ref,
        "pr": pr,
        "mq_enabled": mq,
        "overlap_enabled": overlap,
        "duration_ms": max(0, _now_ms() - total_start),
        "counts": counts,
        "warnings": warnings,
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fast pre-merge-queue gates and git merge-tree conflict simulator."
    )
    parser.add_argument(
        "--base",
        default="origin/master",
        help="Base ref to simulate merge against (default: origin/master)",
    )
    parser.add_argument(
        "--head",
        default="HEAD",
        help="Head ref to validate (default: HEAD)",
    )
    parser.add_argument(
        "--mq",
        action="store_true",
        help="Query live GitHub mergeQueue for --base branch and simulate conflicts",
    )
    parser.add_argument(
        "--overlap",
        action="store_true",
        help="Run scripts/ci/pr_overlap_radar.py against changed files",
    )
    parser.add_argument(
        "--overlap-base",
        default=None,
        help="Base ref to diff changed files against for --overlap (default: --base)",
    )
    parser.add_argument(
        "--overlap-timeout",
        type=float,
        default=OVERLAP_TIMEOUT_S,
        help=f"Timeout in seconds for --overlap check (default: {OVERLAP_TIMEOUT_S:g})",
    )
    parser.add_argument(
        "--pr",
        type=int,
        default=None,
        help="Validate scripts/x17/checks/pr-<N>.toml and skip self in --mq/--overlap",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit machine-readable JSON output",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory (default: parent of scripts/)",
    )
    parser.add_argument(
        "--slack-warn",
        type=int,
        default=DEFAULT_SLACK_WARN,
        help=f"Warn when kernel/src or kernel-mode slack < N lines (default: {DEFAULT_SLACK_WARN})",
    )
    parser.add_argument(
        "--run-benches",
        action="store_true",
        help="Run path-matched optional benchmark hooks (hyperion, pixel_glyph, core_perf)",
    )
    parser.add_argument(
        "--benches",
        action="append",
        default=None,
        help=(
            "Comma-separated or repeated benchmark allowlist "
            f"({', '.join(VALID_BENCH_NAMES)}); implies running selected benches"
        ),
    )
    parser.add_argument(
        "--bench-timeout",
        type=float,
        default=BENCH_TIMEOUT_S,
        help=f"Per-bench timeout in seconds when benches are enabled (default: {BENCH_TIMEOUT_S})",
    )
    parser.add_argument(
        "--bench-json-out",
        type=Path,
        default=None,
        help="Optional path to write structured bench hook results JSON",
    )
    args = parser.parse_args(argv)

    if args.benches is not None:
        try:
            parse_bench_allowlist(args.benches)
        except ValueError as exc:
            parser.error(str(exc))

    benches_enabled = args.run_benches or (args.benches is not None)
    if args.bench_json_out is not None and not benches_enabled:
        parser.error("--bench-json-out requires --run-benches or --benches")
    if benches_enabled and _valid_bench_timeout(args.bench_timeout) is None:
        parser.error("--bench-timeout must be a positive finite number")
    if args.overlap_base is not None and not args.overlap:
        parser.error("--overlap-base requires --overlap")
    if args.overlap and args.overlap_base is not None:
        stripped_ob = args.overlap_base.strip()
        if not stripped_ob or stripped_ob.startswith("-"):
            parser.error("--overlap-base must be a valid non-flag git ref")
    if args.overlap and _valid_bench_timeout(args.overlap_timeout) is None:
        parser.error("--overlap-timeout must be a positive finite number")

    report = run_gates(
        repo_root=args.repo_root,
        base_ref=args.base,
        head_ref=args.head,
        mq=args.mq,
        pr=args.pr,
        slack_warn=args.slack_warn,
        run_benches=args.run_benches,
        bench_timeout=args.bench_timeout,
        bench_json_out=args.bench_json_out,
        benches=args.benches,
        overlap=args.overlap,
        overlap_base=args.overlap_base,
        overlap_timeout=args.overlap_timeout,
    )
    if args.json_output:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print(format_human(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
