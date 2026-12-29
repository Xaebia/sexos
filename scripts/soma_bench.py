#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Soma OS Neural Kernel CI Gate, E2E Benchmark & Regression Harness.

Pure Python 3 stdlib (zero external dependencies). Orchestrates:
  1. `tools/soma-bench-gate check-abi-parity` against live `origin/master`
     mirrors (`crates/sex-soma-abi/src/lib.rs`, `crates/sex-soma-abi/include/sex_soma_abi.h`,
     `crates/sex-kernel-rules/src/advisory.rs`, `crates/sex-agent/src/soma_router.rs`,
     `tools/ray-jepa-bench/src/abi.rs`, and `tools/ray-jepa-bench/src/jepa.rs`),
     plus optional mirrors (`crates/sex-amd-pm/src/soma_dvfs.rs`) when present.
  2. `tools/soma-bench-gate check-ip-firewall --scope runtime` (when sibling
     `ursula` and `pms-education` repos exist; gracefully skipped otherwise).
  3. `tools/soma-os-e2e` (unless `--skip-e2e` or `--from-json` is set) at native
     release optimization (`[profile.release]`, defaulting to Cargo's `"3"`),
     with `--warmup` discarded warmup runs + `--runs` timed runs (exact median
     `p50_ns`/`p99_ns` + `min`/`median`/`max` variance summary).
  4. `tools/soma-bench-gate check-report` on baseline and E2E output.
  5. Metric regression comparison against `--compare <baseline.json>` with
     fail-closed NaN/Infinity/negative validation.

Builds use ephemeral `CARGO_TARGET_DIR=/tmp/soma-bench-gate-ci` (cleaned up on
exit via `try/finally`). Emits 100% clean JSON on stdout under `--json`,
matching `scripts/pre_mq_gate.py`'s `validate_bench_json` contract.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any

SCHEMA_VERSION = 1
MAX_JSON_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_REGRESSION_PCT = 15.0
DEFAULT_E2E_RUNS = 5
DEFAULT_E2E_WARMUP = 1
DEFAULT_TARGET_DIR = Path("/tmp/soma-bench-gate-ci")
FULL_GATE_TARGET_DIR = Path("/tmp/soma-full-gate")
DEFAULT_BASELINE_REL = "docs/perf/soma_baseline.json"
DEFAULT_CARGO_RELEASE_OPT_LEVEL = "3"
ALLOWED_OPT_LEVELS: tuple[str, ...] = ("1", "2", "3", "s", "z")

ABI_FREEZE_SCRIPT_REL = "scripts/check_abi_freeze.py"
SELF_WAIT_PIN_SCRIPT_REL = "scripts/self_wait_pin.py"
SOMA_SERVER_MANIFEST_REL = "servers/soma/Cargo.toml"
SOMA_KERNELS_MANIFEST_REL = "crates/soma-kernels/Cargo.toml"
RAY_JEPA_MANIFEST_REL = "crates/sex-ray-jepa/Cargo.toml"
SEX_SXP9_MANIFEST_REL = "crates/sex-sxp9/Cargo.toml"
SOMA_SP1_CONVERT_MANIFEST_REL = "tools/soma-sp1-convert/Cargo.toml"
SOMA_NO_STD_TARGET = "x86_64-unknown-none"
_CARGO_TEST_SUMMARY_RE = re.compile(
    r"test result:\s+(?:ok|FAILED)\.\s+(\d+)\s+passed;\s+(\d+)\s+failed;\s+(\d+)\s+ignored"
)
_TOML_SECTION_RE = re.compile(r"^\s*\[([^\[\]]+)\]\s*$")
_TOML_OPT_LEVEL_RE = re.compile(r'^\s*opt-level\s*=\s*(?:"([^"]+)"|\'([^\']+)\'|([0-9]+))')

RUST_ABI_REL = "crates/sex-soma-abi/src/lib.rs"
C_HEADER_REL = "crates/sex-soma-abi/include/sex_soma_abi.h"
KERNEL_ADVISORY_REL = "crates/sex-kernel-rules/src/advisory.rs"
# Required live mirrors on origin/master (`ray-jepa-bench/src/abi.rs` is a
# `pub use sex_soma_abi::*;` re-export validated directly by soma-bench-gate).
REQUIRED_MIRROR_RELS: tuple[tuple[str, str], ...] = (
    ("router-mirror", "crates/sex-agent/src/soma_router.rs"),
    ("ray-jepa-abi-mirror", "tools/ray-jepa-bench/src/abi.rs"),
    ("ray-jepa-mirror", "tools/ray-jepa-bench/src/jepa.rs"),
)
# Optional mirrors checked when present and recorded in `skipped_sources` when absent.
OPTIONAL_MIRROR_RELS: tuple[tuple[str, str], ...] = (
    ("dvfs-mirror", "crates/sex-amd-pm/src/soma_dvfs.rs"),
)
GATE_MANIFEST_REL = "tools/soma-bench-gate/Cargo.toml"
E2E_MANIFEST_REL = "tools/soma-os-e2e/Cargo.toml"

METRIC_SPECS: tuple[dict[str, str], ...] = (
    {
        "key": "p50_ns",
        "label": "Tick Latency p50",
        "unit": "ns",
        "direction": "lower_is_better",
    },
    {
        "key": "p99_ns",
        "label": "Tick Latency p99",
        "unit": "ns",
        "direction": "lower_is_better",
    },
    {
        "key": "surprise_per_mj",
        "label": "Surprise per mJ (analytical proxy)",
        "unit": "surprise/mJ",
        "direction": "higher_is_better",
    },
    {
        "key": "turbo_kv_ratio",
        "label": "TurboKV Compression Ratio",
        "unit": "x",
        "direction": "higher_is_better",
    },
    {
        "key": "dma_coalesce_ratio",
        "label": "DMA Coalesce Ratio",
        "unit": "x",
        "direction": "higher_is_better",
    },
    {
        "key": "tinylfu_hit_pct",
        "label": "TinyLFU Hit Rate",
        "unit": "%",
        "direction": "higher_is_better",
    },
)

SAFETY_TRUE_KEYS: tuple[str, ...] = ("invariants_passed", "cross_crate_parity_ok")
SAFETY_ZERO_KEYS: tuple[str, ...] = (
    "turbo_kv_nan_inf_escapes",
    "verifier_bypasses",
    "torn_reads",
)


class BenchError(Exception):
    """CLI, I/O, build, or malformed input error (exit code 2)."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _tail(text: str, limit: int = 400) -> str:
    cleaned = " ".join(text.strip().split())
    if len(cleaned) <= limit:
        return cleaned
    return "..." + cleaned[-(limit - 3) :]


def _run_cmd(
    cmd: list[str],
    cwd: Path,
    env: dict[str, str] | None = None,
    timeout: int = 300,
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except OSError as exc:
        raise BenchError(f"failed to execute {cmd[0]}: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise BenchError(f"command timed out after {timeout}s: {' '.join(cmd)}") from exc


def _is_host_prototype_only(host_arch: str) -> bool:
    return host_arch.strip().lower() not in ("x86_64", "amd64")


def detect_repo_root(explicit: str | None) -> Path:
    if explicit:
        root = Path(explicit).resolve()
        if not root.is_dir():
            raise BenchError(f"--repo does not exist or is not a directory: {root}")
        return root
    fallback = Path(__file__).resolve().parent.parent
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=str(fallback),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return Path(proc.stdout.strip()).resolve()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return fallback


def _detect_workspace_parent(repo_root: Path) -> Path:
    """Resolve parent directory of the main repo checkout (works inside .worktrees/*)."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            common_dir = Path(proc.stdout.strip())
            if not common_dir.is_absolute():
                common_dir = repo_root / common_dir
            common_dir = common_dir.resolve()
            if common_dir.name == ".git":
                return common_dir.parent.parent
    except (OSError, subprocess.TimeoutExpired):
        pass
    return repo_root.parent


def resolve_sibling_repos(
    repo_root: Path,
    ursula_arg: str | None,
    pms_arg: str | None,
) -> tuple[Path | None, Path | None, str | None]:
    """Return (ursula_dir, pms_dir, skip_reason). Explicit overrides fail closed."""
    ursula_env = os.environ.get("SOMA_URSULA_DIR")
    pms_env = os.environ.get("SOMA_PMS_DIR")
    explicit_ursula = ursula_arg or ursula_env
    explicit_pms = pms_arg or pms_env

    def _check_explicit(raw: str, label: str) -> Path:
        path = Path(raw).resolve()
        if not path.is_dir():
            raise BenchError(f"explicit {label} dir does not exist: {path}")
        return path

    workspace_parent = _detect_workspace_parent(repo_root)
    candidates_ursula = (
        workspace_parent / "ursula",
        repo_root.parent / "ursula",
    )
    candidates_pms = (
        workspace_parent / "pms-education",
        repo_root.parent / "pms-education",
    )

    ursula_dir = (
        _check_explicit(explicit_ursula, "ursula")
        if explicit_ursula
        else next((p for p in candidates_ursula if p.is_dir()), None)
    )
    pms_dir = (
        _check_explicit(explicit_pms, "pms")
        if explicit_pms
        else next((p for p in candidates_pms if p.is_dir()), None)
    )

    missing: list[str] = []
    if ursula_dir is None:
        missing.append(f"ursula (checked {', '.join(str(p) for p in candidates_ursula)})")
    if pms_dir is None:
        missing.append(f"pms-education (checked {', '.join(str(p) for p in candidates_pms)})")
    if missing:
        return None, None, f"external sibling repo(s) not present: {'; '.join(missing)}"
    return ursula_dir, pms_dir, None


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant not allowed: {token}")


def load_json_object(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise BenchError(f"{label} file not found: {path}")
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise BenchError(f"failed to stat {label} JSON ({path}): {exc}") from exc
    if size > MAX_JSON_BYTES:
        raise BenchError(
            f"{label} JSON ({path}) exceeds max size ({size} > {MAX_JSON_BYTES} bytes)"
        )
    try:
        with path.open("rb") as f:
            raw = f.read(MAX_JSON_BYTES + 1)
    except OSError as exc:
        raise BenchError(f"failed to read {label} JSON ({path}): {exc}") from exc
    if len(raw) > MAX_JSON_BYTES:
        raise BenchError(
            f"{label} JSON ({path}) exceeds max size (> {MAX_JSON_BYTES} bytes)"
        )
    try:
        data = json.loads(raw.decode("utf-8"), parse_constant=_reject_json_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise BenchError(f"failed to parse {label} JSON ({path}): {exc}") from exc
    if not isinstance(data, dict):
        raise BenchError(f"{label} JSON root must be an object: {path}")
    return data


def _parse_stdout_json(stdout: str, label: str) -> dict[str, Any]:
    stripped = stdout.strip()
    if not stripped:
        raise BenchError(f"{label} produced empty stdout (expected JSON)")
    try:
        data = json.loads(stripped, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        raise BenchError(f"{label} produced invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise BenchError(f"{label} JSON root must be an object")
    return data


def _parse_cargo_toml_release_opt_level(cargo_toml: Path) -> str | None:
    """Read `opt-level` strictly from `[profile.release]` if declared."""
    if not cargo_toml.is_file():
        return None
    try:
        lines = cargo_toml.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    in_release = False
    for raw_line in lines:
        line = raw_line.split("#", 1)[0]
        sec = _TOML_SECTION_RE.match(line)
        if sec is not None:
            in_release = sec.group(1).strip() == "profile.release"
            continue
        if not in_release:
            continue
        m = _TOML_OPT_LEVEL_RE.match(line)
        if m is not None:
            return m.group(1) or m.group(2) or m.group(3)
    return None


def detect_release_opt_level(
    repo_root: Path,
    manifest_rel: str = GATE_MANIFEST_REL,
    environ: dict[str, str] | None = None,
) -> tuple[str, str]:
    """Resolve effective release opt-level and its provenance without hardcoding stale values."""
    env = os.environ if environ is None else environ
    soma_override = env.get("SOMA_BENCH_OPT_LEVEL", "").strip()
    if soma_override:
        if soma_override not in ALLOWED_OPT_LEVELS:
            raise BenchError(
                f"invalid SOMA_BENCH_OPT_LEVEL={soma_override!r}; "
                f"expected one of {', '.join(ALLOWED_OPT_LEVELS)}"
            )
        return soma_override, "SOMA_BENCH_OPT_LEVEL"

    cargo_env_override = env.get("CARGO_PROFILE_RELEASE_OPT_LEVEL", "").strip()
    if cargo_env_override:
        if cargo_env_override not in ALLOWED_OPT_LEVELS:
            raise BenchError(
                f"invalid CARGO_PROFILE_RELEASE_OPT_LEVEL={cargo_env_override!r}; "
                f"expected one of {', '.join(ALLOWED_OPT_LEVELS)}"
            )
        return cargo_env_override, "CARGO_PROFILE_RELEASE_OPT_LEVEL"

    for candidate_rel in (manifest_rel, "Cargo.toml"):
        parsed = _parse_cargo_toml_release_opt_level(repo_root / candidate_rel)
        if parsed is not None:
            if parsed not in ALLOWED_OPT_LEVELS:
                raise BenchError(
                    f"invalid [profile.release].opt-level={parsed!r} in {candidate_rel}; "
                    f"expected one of {', '.join(ALLOWED_OPT_LEVELS)}"
                )
            return parsed, f"{candidate_rel}:[profile.release]"

    return DEFAULT_CARGO_RELEASE_OPT_LEVEL, "cargo release default"


def _cargo_env(target_dir: Path, opt_level: str | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env["CARGO_TARGET_DIR"] = str(target_dir)
    if opt_level is not None:
        if opt_level not in ALLOWED_OPT_LEVELS:
            raise BenchError(
                f"invalid opt-level={opt_level!r}; "
                f"expected one of {', '.join(ALLOWED_OPT_LEVELS)}"
            )
        env["CARGO_PROFILE_RELEASE_OPT_LEVEL"] = opt_level
    return env


def _build_binary(
    repo_root: Path,
    manifest_rel: str,
    bin_name: str,
    target_dir: Path,
    env: dict[str, str],
) -> Path:
    manifest = repo_root / manifest_rel
    if not manifest.is_file():
        raise BenchError(f"Cargo manifest not found: {manifest}")
    proc = _run_cmd(
        ["cargo", "build", "--release", "--manifest-path", str(manifest)],
        cwd=repo_root,
        env=env,
        timeout=900,
    )
    if proc.returncode != 0:
        detail = _tail(proc.stderr or proc.stdout) or f"exit {proc.returncode}"
        raise BenchError(f"cargo build failed for {bin_name}: {detail}")
    exe_name = f"{bin_name}.exe" if os.name == "nt" else bin_name
    binary = target_dir / "release" / exe_name
    if not binary.is_file():
        raise BenchError(f"expected built binary not found: {binary}")
    return binary


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def run_abi_parity(gate_bin: Path, repo_root: Path) -> dict[str, Any]:
    rust_abi = repo_root / RUST_ABI_REL
    c_header = repo_root / C_HEADER_REL
    kernel_advisory = repo_root / KERNEL_ADVISORY_REL
    required_mirrors = [(label, repo_root / rel) for label, rel in REQUIRED_MIRROR_RELS]
    optional_mirrors = [(label, repo_root / rel) for label, rel in OPTIONAL_MIRROR_RELS]

    for path, label in (
        (rust_abi, "rust-abi"),
        (c_header, "c-header"),
        (kernel_advisory, "kernel-advisory"),
        *((p, lbl) for lbl, p in required_mirrors),
    ):
        if not path.is_file():
            raise BenchError(f"missing {label} file for ABI parity check: {path}")

    cmd = [
        str(gate_bin),
        "check-abi-parity",
        "--rust-abi",
        str(rust_abi),
        "--c-header",
        str(c_header),
        "--kernel-advisory",
        str(kernel_advisory),
    ]
    for _, mirror_path in required_mirrors:
        cmd.extend(["--extra-mirror", str(mirror_path)])
    has_missing_optional = False
    for _, mirror_path in optional_mirrors:
        if not mirror_path.is_file():
            has_missing_optional = True
        cmd.extend(["--extra-mirror", str(mirror_path)])
    if has_missing_optional:
        cmd.append("--skip-missing-mirrors")
    cmd.append("--json")

    proc = _run_cmd(cmd, cwd=repo_root, timeout=60)
    if proc.returncode not in (0, 1):
        detail = _tail(proc.stderr or proc.stdout) or f"exit {proc.returncode}"
        raise BenchError(f"soma-bench-gate check-abi-parity error (rc={proc.returncode}): {detail}")
    data = _parse_stdout_json(proc.stdout, "check-abi-parity")
    mismatches = data.get("mismatches")
    if not isinstance(mismatches, list) or not isinstance(data.get("passed"), bool):
        raise BenchError("check-abi-parity returned unexpected JSON schema")
    checked_sources = data.get("checked_sources", [])
    skipped_sources = data.get("skipped_sources", [])
    if not isinstance(checked_sources, list) or not isinstance(skipped_sources, list):
        raise BenchError("check-abi-parity returned unexpected source lists")
    mismatch_count = len(mismatches)
    passed = proc.returncode == 0 and data["passed"] and mismatch_count == 0
    return {
        "passed": passed,
        "skipped": False,
        "checked_sources": checked_sources,
        "skipped_sources": skipped_sources,
        "mismatch_count": mismatch_count,
        "mismatches": mismatches,
    }


def run_ip_firewall(
    gate_bin: Path,
    repo_root: Path,
    ursula_dir: Path | None,
    pms_dir: Path | None,
    skip_reason: str | None,
    scope: str = "runtime",
) -> dict[str, Any]:
    if skip_reason is not None or ursula_dir is None or pms_dir is None:
        return {
            "passed": True,
            "skipped": True,
            "scope": scope,
            "reason": skip_reason or "external sibling repos not present",
            "scanned_files": 0,
            "skipped_symlinks": None,
            "info_mentions": None,
            "leak_count": None,
            "leaks": [],
        }

    proc = _run_cmd(
        [
            str(gate_bin),
            "check-ip-firewall",
            "--ursula",
            str(ursula_dir),
            "--pms",
            str(pms_dir),
            "--scope",
            scope,
            "--json",
        ],
        cwd=repo_root,
        timeout=120,
    )
    if proc.returncode not in (0, 1):
        detail = _tail(proc.stderr or proc.stdout) or f"exit {proc.returncode}"
        raise BenchError(f"soma-bench-gate check-ip-firewall error (rc={proc.returncode}): {detail}")
    data = _parse_stdout_json(proc.stdout, "check-ip-firewall")
    leaks = data.get("leaks")
    skipped_symlinks = data.get("skipped_symlinks")
    info_mentions = data.get("info_mentions")
    if (
        not isinstance(leaks, list)
        or not isinstance(data.get("passed"), bool)
        or isinstance(skipped_symlinks, bool)
        or not isinstance(skipped_symlinks, int)
        or not isinstance(info_mentions, list)
    ):
        raise BenchError("check-ip-firewall returned unexpected JSON schema")
    leak_count = len(leaks)
    passed = proc.returncode == 0 and data["passed"] and leak_count == 0
    return {
        "passed": passed,
        "skipped": False,
        "scope": data.get("scope", scope),
        "ursula": str(ursula_dir),
        "pms": str(pms_dir),
        "scanned_files": data.get("scanned_files", 0),
        "skipped_symlinks": skipped_symlinks,
        "info_mentions": len(info_mentions),
        "leak_count": leak_count,
        "leaks": leaks,
    }


def _parse_cargo_test_counts(output: str) -> tuple[int, int, int]:
    passed_total = 0
    failed_total = 0
    ignored_total = 0
    for m in _CARGO_TEST_SUMMARY_RE.finditer(output):
        passed_total += int(m.group(1))
        failed_total += int(m.group(2))
        ignored_total += int(m.group(3))
    return passed_total, failed_total, ignored_total


def _run_full_gate_abi_freeze(repo_root: Path) -> dict[str, Any]:
    t0 = time.monotonic()
    script = repo_root / ABI_FREEZE_SCRIPT_REL
    if not script.is_file():
        return {
            "passed": False,
            "duration_s": round(time.monotonic() - t0, 3),
            "detail": f"missing script: {script}",
        }
    proc = _run_cmd(
        [sys.executable, str(script), "--repo-root", str(repo_root), "--json"],
        cwd=repo_root,
        timeout=120,
    )
    duration_s = round(time.monotonic() - t0, 3)
    if proc.returncode not in (0, 1):
        return {
            "passed": False,
            "duration_s": duration_s,
            "detail": _tail(proc.stderr or proc.stdout) or f"exit {proc.returncode}",
        }
    try:
        data = _parse_stdout_json(proc.stdout, "check_abi_freeze")
    except BenchError as exc:
        return {"passed": False, "duration_s": duration_s, "detail": str(exc)}
    violations = data.get("violations", [])
    ok = proc.returncode == 0 and data.get("ok") is True and len(violations) == 0
    return {
        "passed": ok,
        "duration_s": duration_s,
        "summary": data.get("summary", {}),
        "violations": len(violations),
    }


def _run_full_gate_self_wait_pin(repo_root: Path) -> dict[str, Any]:
    t0 = time.monotonic()
    script = repo_root / SELF_WAIT_PIN_SCRIPT_REL
    if not script.is_file():
        return {
            "passed": False,
            "duration_s": round(time.monotonic() - t0, 3),
            "detail": f"missing script: {script}",
        }
    proc = _run_cmd([sys.executable, str(script), "check"], cwd=repo_root, timeout=120)
    duration_s = round(time.monotonic() - t0, 3)
    ok = proc.returncode == 0
    return {
        "passed": ok,
        "duration_s": duration_s,
        "detail": _tail(proc.stdout or proc.stderr) or ("ok" if ok else f"exit {proc.returncode}"),
    }


def _run_full_gate_cargo_test(
    repo_root: Path,
    manifest_rel: str,
    env: dict[str, str],
) -> dict[str, Any]:
    t0 = time.monotonic()
    manifest = repo_root / manifest_rel
    if not manifest.is_file():
        return {
            "passed": False,
            "duration_s": round(time.monotonic() - t0, 3),
            "manifest": manifest_rel,
            "detail": f"missing manifest: {manifest}",
        }
    proc = _run_cmd(
        ["cargo", "test", "--release", "--manifest-path", str(manifest), "--", "--test-threads=1"],
        cwd=repo_root,
        env=env,
        timeout=900,
    )
    duration_s = round(time.monotonic() - t0, 3)
    combined = f"{proc.stdout}\n{proc.stderr}"
    tests_passed, tests_failed, tests_ignored = _parse_cargo_test_counts(combined)
    ok = proc.returncode == 0 and tests_failed == 0 and tests_passed > 0
    res: dict[str, Any] = {
        "passed": ok,
        "duration_s": duration_s,
        "manifest": manifest_rel,
        "tests_passed": tests_passed,
        "tests_failed": tests_failed,
        "tests_ignored": tests_ignored,
    }
    if not ok:
        stdout_tail = _tail(proc.stdout, limit=300)
        stderr_tail = _tail(proc.stderr, limit=200)
        res["detail"] = (
            f"{stdout_tail} | {stderr_tail}"
            if stdout_tail and stderr_tail
            else (stdout_tail or stderr_tail or f"exit {proc.returncode}")
        )
    return res


def _run_full_gate_cargo_check_no_std(
    repo_root: Path,
    manifest_rel: str,
    target: str,
    env: dict[str, str],
) -> dict[str, Any]:
    t0 = time.monotonic()
    manifest = repo_root / manifest_rel
    if not manifest.is_file():
        return {
            "passed": False,
            "duration_s": round(time.monotonic() - t0, 3),
            "manifest": manifest_rel,
            "target": target,
            "detail": f"missing manifest: {manifest}",
        }
    proc = _run_cmd(
        ["cargo", "check", "--manifest-path", str(manifest), "--target", target],
        cwd=repo_root,
        env=env,
        timeout=300,
    )
    duration_s = round(time.monotonic() - t0, 3)
    ok = proc.returncode == 0
    res: dict[str, Any] = {
        "passed": ok,
        "duration_s": duration_s,
        "manifest": manifest_rel,
        "target": target,
    }
    if not ok:
        res["detail"] = _tail(proc.stderr or proc.stdout) or f"exit {proc.returncode}"
    return res


def _run_full_gate_ip_firewall_all(
    gate_bin: Path,
    repo_root: Path,
    ursula_dir: Path | None,
    pms_dir: Path | None,
    skip_reason: str | None,
    runtime_fw_res: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.monotonic()
    if skip_reason is not None or ursula_dir is None or pms_dir is None:
        return {
            "passed": bool(runtime_fw_res["passed"]),
            "duration_s": round(time.monotonic() - t0, 3),
            "skipped": True,
            "scope": "runtime",
            "reason": skip_reason or "external sibling repos not present",
        }
    all_res = run_ip_firewall(
        gate_bin, repo_root, ursula_dir, pms_dir, None, scope="all"
    )
    duration_s = round(time.monotonic() - t0, 3)
    leak_count = int(all_res.get("leak_count") or 0)
    leaks = all_res.get("leaks") if isinstance(all_res.get("leaks"), list) else []
    all_scope_passed = bool(all_res["passed"]) and leak_count == 0
    runtime_ok = bool(runtime_fw_res["passed"])
    passed = all_scope_passed and runtime_ok
    res: dict[str, Any] = {
        "passed": passed,
        "duration_s": duration_s,
        "skipped": False,
        "scope": "all",
        "scanned_files": all_res["scanned_files"],
        "leak_count": leak_count,
        "leaks": leaks,
        "runtime_passed": runtime_ok,
        "all_scope_passed": all_scope_passed,
    }
    if not passed:
        res["detail"] = f"ip-firewall --scope all failed ({leak_count} leak(s))"
    return res


def run_check_report(gate_bin: Path, repo_root: Path, report_path: Path, label: str) -> dict[str, Any]:
    if not report_path.is_file():
        raise BenchError(f"{label} report not found for check-report: {report_path}")
    proc = _run_cmd(
        [str(gate_bin), "check-report", str(report_path), "--json"],
        cwd=repo_root,
        timeout=60,
    )
    if proc.returncode not in (0, 1):
        detail = _tail(proc.stderr or proc.stdout) or f"exit {proc.returncode}"
        raise BenchError(f"soma-bench-gate check-report ({label}) error (rc={proc.returncode}): {detail}")
    data = _parse_stdout_json(proc.stdout, f"check-report({label})")
    failures = data.get("failures")
    warnings = data.get("warnings")
    if not isinstance(data.get("passed"), bool) or not isinstance(failures, list):
        raise BenchError(f"check-report({label}) returned unexpected JSON schema")
    passed = proc.returncode == 0 and data["passed"] and len(failures) == 0
    return {
        "passed": passed,
        "path": str(report_path),
        "host_arch": data.get("host_arch"),
        "target_arch": data.get("target_arch"),
        "host_prototype_only": bool(data.get("host_prototype_only", False)),
        "opt_level": data.get("opt_level"),
        "black_box": data.get("black_box"),
        "warnings": warnings if isinstance(warnings, list) else [],
        "failures": failures,
    }


def extract_metrics_block(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Build a validate_bench_json-compatible `metrics` dict from a soma-os-e2e report."""
    host_arch = report.get("host_arch", platform.machine())
    target_arch = report.get("target_arch", "unknown")
    caveat = f"host-{host_arch}, not bare-metal {target_arch}"
    out: dict[str, dict[str, Any]] = {}
    for spec in METRIC_SPECS:
        key = spec["key"]
        raw = report.get(key)
        if not _is_finite_number(raw):
            raise BenchError(f"missing or invalid numeric metric `{key}` in E2E report")
        out[key] = {
            "unit": spec["unit"],
            "direction": spec["direction"],
            "label": spec["label"],
            "value": float(raw),
            "host_caveat": caveat,
        }
    return out


def check_e2e_safety_invariants(report: dict[str, Any]) -> list[str]:
    failures: list[str] = []
    for key in SAFETY_TRUE_KEYS:
        if report.get(key) is not True:
            failures.append(f"E2E invariant `{key}` is not true ({report.get(key)!r})")
    for key in SAFETY_ZERO_KEYS:
        if key not in report:
            failures.append(f"E2E invariant `{key}` is missing")
            continue
        val = report[key]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            failures.append(f"E2E invariant `{key}` is non-numeric ({val!r})")
        elif val != 0:
            failures.append(f"E2E invariant `{key}` must be 0, got {val}")
    return failures


def compare_reports(
    baseline: dict[str, Any],
    current: dict[str, Any],
    max_regression_pct: float,
) -> dict[str, Any]:
    if not math.isfinite(max_regression_pct) or max_regression_pct < 0.0:
        raise BenchError(f"--max-regression-pct must be finite and >= 0, got {max_regression_pct}")

    rows: list[dict[str, Any]] = []
    regressed_metrics: list[str] = []
    speedups: list[float] = []

    for spec in METRIC_SPECS:
        key = spec["key"]
        direction = spec["direction"]
        before_raw = baseline.get(key)
        after_raw = current.get(key)
        if not _is_finite_number(before_raw):
            raise BenchError(f"baseline missing finite numeric metric `{key}`")
        if not _is_finite_number(after_raw):
            raise BenchError(f"current report missing finite numeric metric `{key}`")
        before = float(before_raw)
        after = float(after_raw)
        if before <= 0.0:
            raise BenchError(f"baseline metric `{key}` must be > 0, got {before}")
        if after < 0.0:
            raise BenchError(f"current metric `{key}` must be >= 0, got {after}")

        delta_pct = ((after - before) / before) * 100.0
        if not math.isfinite(delta_pct):
            raise BenchError(
                f"non-finite delta_pct for metric `{key}` "
                f"(before={before!r}, after={after!r})"
            )
        if direction == "lower_is_better":
            regressed = delta_pct > max_regression_pct
            speedup = (before / after) if after > 0.0 else None
        else:
            regressed = (-delta_pct) > max_regression_pct
            speedup = after / before

        if regressed:
            row_status = "REGRESSION"
            regressed_metrics.append(key)
        elif speedup is not None and speedup > 1.0001:
            row_status = "FASTER"
        else:
            row_status = "OK"

        row: dict[str, Any] = {
            "metric": key,
            "label": spec["label"],
            "unit": spec["unit"],
            "direction": direction,
            "before_p50": before,
            "after_p50": after,
            "delta_pct": round(delta_pct, 3),
            "status": row_status,
        }
        if speedup is not None and math.isfinite(speedup):
            row["speedup"] = round(speedup, 4)
            if speedup > 0.0:
                speedups.append(speedup)
        rows.append(row)

    safety_failures = check_e2e_safety_invariants(current)
    comp: dict[str, Any] = {
        "passed": len(regressed_metrics) == 0 and len(safety_failures) == 0,
        "max_regression_pct": max_regression_pct,
        "regressed_metrics": regressed_metrics,
        "rows": rows,
    }
    if safety_failures:
        comp["safety_failures"] = safety_failures
    if speedups and len(speedups) == len(rows):
        geomean = math.exp(sum(math.log(s) for s in speedups) / len(speedups))
        if math.isfinite(geomean):
            comp["geomean_speedup"] = round(geomean, 4)
    return comp


def _summarize_series(values: list[float]) -> dict[str, float]:
    return {
        "min": min(values),
        "median": float(statistics.median(values)),
        "max": max(values),
    }


def _run_e2e_multi(
    e2e_bin: Path,
    repo_root: Path,
    target_dir: Path,
    env: dict[str, str],
    runs: int,
    warmup: int,
) -> tuple[dict[str, Any], Path, dict[str, Any], list[str]]:
    """Run `warmup` discarded warmups + `runs` timed `soma-os-e2e` executions."""
    run_failures: list[str] = []

    warmup_out = target_dir / "wave2_e2e_warmup.json"
    for w_idx in range(warmup):
        warmup_out.unlink(missing_ok=True)
        proc = _run_cmd(
            [str(e2e_bin), "--out", str(warmup_out)],
            cwd=repo_root,
            env=env,
            timeout=300,
        )
        if proc.returncode not in (0, 1):
            detail = _tail(proc.stderr or proc.stdout) or f"exit {proc.returncode}"
            raise BenchError(
                f"soma-os-e2e warmup {w_idx + 1}/{warmup} error (rc={proc.returncode}): {detail}"
            )
        if proc.returncode != 0:
            run_failures.append(
                f"soma-os-e2e warmup {w_idx + 1}/{warmup} exited {proc.returncode}: "
                f"{_tail(proc.stderr or proc.stdout)}"
            )
    warmup_out.unlink(missing_ok=True)

    reports: list[dict[str, Any]] = []
    for r_idx in range(runs):
        run_out = target_dir / f"wave2_e2e_run_{r_idx}.json"
        run_out.unlink(missing_ok=True)
        proc = _run_cmd(
            [str(e2e_bin), "--out", str(run_out)],
            cwd=repo_root,
            env=env,
            timeout=300,
        )
        if proc.returncode not in (0, 1):
            detail = _tail(proc.stderr or proc.stdout) or f"exit {proc.returncode}"
            raise BenchError(
                f"soma-os-e2e run {r_idx + 1}/{runs} error (rc={proc.returncode}): {detail}"
            )
        if proc.returncode != 0:
            run_failures.append(
                f"soma-os-e2e run {r_idx + 1}/{runs} exited {proc.returncode}: "
                f"{_tail(proc.stderr or proc.stdout)}"
            )
        run_data = load_json_object(run_out, f"e2e report run {r_idx + 1}/{runs}")
        for key in ("p50_ns", "p99_ns"):
            if not _is_finite_number(run_data.get(key)):
                raise BenchError(f"e2e run {r_idx + 1}/{runs} missing finite numeric `{key}`")
        for inv_err in check_e2e_safety_invariants(run_data):
            run_failures.append(f"run {r_idx + 1}/{runs}: {inv_err}")
        reports.append(run_data)

    p50_vals = [float(r["p50_ns"]) for r in reports]
    p99_vals = [float(r["p99_ns"]) for r in reports]
    p50_summary = _summarize_series(p50_vals)
    p99_summary = _summarize_series(p99_vals)

    variance: dict[str, Any] = {
        "runs": runs,
        "warmup": warmup,
        "p50_ns": p50_summary,
        "p99_ns": p99_summary,
    }

    med_p99 = p99_summary["median"]
    template_idx = min(range(len(reports)), key=lambda i: abs(p99_vals[i] - med_p99))
    aggregated = dict(reports[template_idx])
    aggregated["p50_ns"] = p50_summary["median"]
    aggregated["p99_ns"] = p99_summary["median"]
    for opt_key in ("max_ns", "mean_ns", "total_wall_ms"):
        if all(_is_finite_number(r.get(opt_key)) for r in reports):
            stats = _summarize_series([float(r[opt_key]) for r in reports])
            variance[opt_key] = stats
            aggregated[opt_key] = stats["median"]

    aggregated["runs"] = runs
    aggregated["warmup_runs"] = warmup
    aggregated_out = target_dir / "wave2_e2e_metrics.json"
    aggregated_out.write_text(
        json.dumps(aggregated, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return aggregated, aggregated_out, variance, run_failures


def _is_safe_tmp_target(path: Path) -> bool:
    tmp_root = Path("/tmp").resolve()
    resolved = path.resolve()
    return resolved != tmp_root and resolved.is_relative_to(tmp_root)


def _format_human(payload: dict[str, Any]) -> str:
    lines = [f"soma_bench: {payload['status']} — {payload['summary']}"]
    for note in payload.get("notes", []):
        lines.append(f"  note: {note}")
    var = payload.get("e2e_variance")
    if isinstance(var, dict):
        p50 = var["p50_ns"]
        p99 = var["p99_ns"]
        lines.append(
            f"  e2e variance ({var['warmup']} warmup + {var['runs']} runs): "
            f"p50={p50['min']:.1f}/{p50['median']:.1f}/{p50['max']:.1f}ns, "
            f"p99={p99['min']:.1f}/{p99['median']:.1f}/{p99['max']:.1f}ns (min/median/max)"
        )
    comp = payload.get("comparison")
    if isinstance(comp, dict) and comp.get("rows"):
        lines.append(f"  comparison (max_regression_pct={comp['max_regression_pct']}):")
        for row in comp["rows"]:
            sign = "+" if row["delta_pct"] > 0 else ""
            spd = f"{row['speedup']:.3f}x" if "speedup" in row else "n/a"
            lines.append(
                f"    {row['status']:<10} {row['metric']:<20} "
                f"{row['before_p50']:>10.4g} -> {row['after_p50']:>10.4g} {row['unit']:<11} "
                f"({sign}{row['delta_pct']:.2f}%, {spd})"
            )
    fg = payload.get("full_gate")
    if isinstance(fg, dict) and isinstance(fg.get("checks"), dict):
        lines.append(
            f"  full_gate ({'PASS' if fg.get('overall_passed') else 'FAIL'}, "
            f"{fg.get('total_duration_s', 0.0):.2f}s):"
        )
        for name, item in fg["checks"].items():
            tag = "PASS" if item.get("passed") else "FAIL"
            dur = item.get("duration_s", 0.0)
            extra = ""
            if "tests_passed" in item:
                extra = f" ({item['tests_passed']} tests)"
            elif item.get("skipped"):
                extra = " (skipped)"
            elif not item.get("passed") and item.get("leak_count"):
                extra = f" ({item['leak_count']} leak(s))"
            lines.append(f"    {tag:<4} {name:<28} {dur:>6.2f}s{extra}")
    for err in payload.get("failures", []):
        lines.append(f"  FAIL: {err}")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="soma_bench.py",
        description="Soma OS ABI-parity, IP-firewall, anti-theater report & E2E regression gate.",
    )
    p.add_argument(
        "--repo",
        default=None,
        help="Path to SexOS repository or worktree (default: auto-detected git root).",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Emit a single clean JSON object to stdout matching pre_mq_gate.validate_bench_json.",
    )
    p.add_argument(
        "--compare",
        default=None,
        help="Compare E2E metrics against baseline JSON and run check-report on it.",
    )
    p.add_argument(
        "--skip-e2e",
        action="store_true",
        help="Skip building/running tools/soma-os-e2e (fast CI ABI + firewall + baseline check-report).",
    )
    p.add_argument(
        "--runs",
        type=int,
        default=DEFAULT_E2E_RUNS,
        help=f"Number of timed soma-os-e2e runs for median/min/max latency (default: {DEFAULT_E2E_RUNS}).",
    )
    p.add_argument(
        "--warmup",
        type=int,
        default=DEFAULT_E2E_WARMUP,
        help=f"Number of discarded warmup soma-os-e2e runs (default: {DEFAULT_E2E_WARMUP}).",
    )
    p.add_argument(
        "--from-json",
        default=None,
        help="Validate/compare an existing soma-os-e2e JSON report instead of running cargo.",
    )
    p.add_argument(
        "--max-regression-pct",
        type=float,
        default=DEFAULT_MAX_REGRESSION_PCT,
        help=f"Fail-closed regression threshold percentage (default: {DEFAULT_MAX_REGRESSION_PCT}).",
    )
    p.add_argument(
        "--ursula",
        default=None,
        help="Override sibling ursula repo directory (also honors SOMA_URSULA_DIR).",
    )
    p.add_argument(
        "--pms",
        default=None,
        help="Override sibling pms-education repo directory (also honors SOMA_PMS_DIR).",
    )
    p.add_argument(
        "--out",
        default=None,
        help="Optional path to write JSON output payload.",
    )
    p.add_argument(
        "--full-gate",
        action="store_true",
        help=(
            "Run complete Soma OS factory gate in ephemeral /tmp/soma-full-gate: "
            "ABI freeze, self-wait pin, sex-sxp9, sex-ray-jepa, soma-kernels, "
            "servers/soma (+x86_64-unknown-none), soma-sp1-convert, "
            "soma-os-e2e tests, IP firewall --scope all/runtime, "
            "and median E2E + baseline check."
        ),
    )
    p.add_argument(
        "--keep-target",
        action="store_true",
        help="Keep ephemeral CARGO_TARGET_DIR for debugging instead of removing it on exit.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    default_target = FULL_GATE_TARGET_DIR if args.full_gate else DEFAULT_TARGET_DIR
    target_dir = Path(os.environ.get("SOMA_BENCH_TARGET_DIR", str(default_target)))
    target_cleaned = False
    created_or_used_tmp = _is_safe_tmp_target(target_dir)

    try:
        full_gate_t0 = time.monotonic()
        if not math.isfinite(args.max_regression_pct) or args.max_regression_pct < 0.0:
            raise BenchError(
                f"--max-regression-pct must be finite and >= 0, got {args.max_regression_pct}"
            )
        if args.runs < 1:
            raise BenchError(f"--runs must be >= 1, got {args.runs}")
        if args.warmup < 0:
            raise BenchError(f"--warmup must be >= 0, got {args.warmup}")
        if args.skip_e2e and args.from_json:
            raise BenchError("--skip-e2e and --from-json are mutually exclusive")

        repo_root = detect_repo_root(args.repo)
        ursula_dir, pms_dir, fw_skip_reason = resolve_sibling_repos(
            repo_root, args.ursula, args.pms
        )
        baseline_path = Path(args.compare).resolve() if args.compare else None
        if baseline_path is None:
            default_baseline = repo_root / DEFAULT_BASELINE_REL
            if (args.skip_e2e or args.full_gate) and default_baseline.is_file():
                baseline_path = default_baseline

        active_manifest = GATE_MANIFEST_REL if (args.skip_e2e or args.from_json) else E2E_MANIFEST_REL
        effective_opt_level, opt_level_source = detect_release_opt_level(
            repo_root, manifest_rel=active_manifest
        )
        env = _cargo_env(target_dir, opt_level=effective_opt_level)
        notes: list[str] = [
            f"release opt-level={effective_opt_level} (source: {opt_level_source})"
        ]
        failures: list[str] = []

        if created_or_used_tmp:
            target_dir.mkdir(parents=True, exist_ok=True)

        fg_checks: dict[str, dict[str, Any]] = {}
        if args.full_gate:
            fg_checks["check_abi_freeze"] = _run_full_gate_abi_freeze(repo_root)
            fg_checks["self_wait_pin"] = _run_full_gate_self_wait_pin(repo_root)
            fg_checks["sex_sxp9_tests"] = _run_full_gate_cargo_test(
                repo_root, SEX_SXP9_MANIFEST_REL, env
            )
            fg_checks["sex_ray_jepa_tests"] = _run_full_gate_cargo_test(
                repo_root, RAY_JEPA_MANIFEST_REL, env
            )
            fg_checks["soma_kernels_tests"] = _run_full_gate_cargo_test(
                repo_root, SOMA_KERNELS_MANIFEST_REL, env
            )
            fg_checks["soma_server_tests"] = _run_full_gate_cargo_test(
                repo_root, SOMA_SERVER_MANIFEST_REL, env
            )
            fg_checks["soma_sp1_convert_tests"] = _run_full_gate_cargo_test(
                repo_root, SOMA_SP1_CONVERT_MANIFEST_REL, env
            )
            fg_checks["soma_server_no_std_x86_64"] = _run_full_gate_cargo_check_no_std(
                repo_root, SOMA_SERVER_MANIFEST_REL, SOMA_NO_STD_TARGET, env
            )

        gate_bin = _build_binary(
            repo_root, GATE_MANIFEST_REL, "soma-bench-gate", target_dir, env
        )

        # 1. Live ABI parity gate across required origin/master mirrors + optional mirrors.
        t_abi = time.monotonic()
        abi_res = run_abi_parity(gate_bin, repo_root)
        abi_duration_s = round(time.monotonic() - t_abi, 3)
        if abi_res["skipped_sources"]:
            notes.append(
                f"abi optional mirror(s) skipped: {', '.join(abi_res['skipped_sources'])}"
            )
        if not abi_res["passed"]:
            failures.append(f"ABI parity failed: {abi_res['mismatch_count']} mismatch(es)")

        # 2. Runtime clean-room IP-firewall gate (gracefully skipped if sibling repos absent).
        fw_res = run_ip_firewall(gate_bin, repo_root, ursula_dir, pms_dir, fw_skip_reason)
        if fw_res["skipped"]:
            notes.append(f"ip-firewall skipped: {fw_res['reason']}")
        elif not fw_res["passed"]:
            failures.append(f"IP firewall failed: {fw_res['leak_count']} runtime leak(s)")

        # 3. check-report on baseline when requested or available in --skip-e2e/--full-gate mode.
        baseline_report_check: dict[str, Any] | None = None
        baseline_data: dict[str, Any] | None = None
        if baseline_path is not None:
            if not baseline_path.is_file():
                raise BenchError(f"baseline file not found: {baseline_path}")
            baseline_report_check = run_check_report(
                gate_bin, repo_root, baseline_path, "baseline"
            )
            if not baseline_report_check["passed"]:
                failures.append(
                    f"baseline check-report failed: {len(baseline_report_check['failures'])} failure(s)"
                )
            baseline_data = load_json_object(baseline_path, "baseline")

        # 4. E2E run (unless --skip-e2e or --from-json).
        t_e2e = time.monotonic()
        e2e_report_check: dict[str, Any] | None = None
        e2e_data: dict[str, Any] | None = None
        e2e_variance: dict[str, Any] | None = None
        e2e_mode = "skipped"
        e2e_manifest_exists = (repo_root / E2E_MANIFEST_REL).is_file()
        if args.from_json:
            e2e_mode = "from_json"
            e2e_path = Path(args.from_json).resolve()
            e2e_data = load_json_object(e2e_path, "e2e report")
            e2e_report_check = run_check_report(gate_bin, repo_root, e2e_path, "e2e")
            if not e2e_report_check["passed"]:
                failures.append(
                    f"E2E check-report failed: {len(e2e_report_check['failures'])} failure(s)"
                )
            failures.extend(check_e2e_safety_invariants(e2e_data))
        elif not args.skip_e2e:
            e2e_mode = "executed"
            e2e_bin = _build_binary(
                repo_root, E2E_MANIFEST_REL, "soma-os-e2e", target_dir, env
            )
            e2e_data, e2e_out, e2e_variance, run_failures = _run_e2e_multi(
                e2e_bin=e2e_bin,
                repo_root=repo_root,
                target_dir=target_dir,
                env=env,
                runs=args.runs,
                warmup=args.warmup,
            )
            failures.extend(run_failures)
            e2e_report_check = run_check_report(gate_bin, repo_root, e2e_out, "e2e")
            if not e2e_report_check["passed"]:
                failures.append(
                    f"E2E check-report failed: {len(e2e_report_check['failures'])} failure(s)"
                )
            notes.append(
                f"e2e: {args.warmup} warmup + {args.runs} timed run(s) "
                f"(p50 median={e2e_variance['p50_ns']['median']:.1f}ns "
                f"[{e2e_variance['p50_ns']['min']:.1f}..{e2e_variance['p50_ns']['max']:.1f}], "
                f"p99 median={e2e_variance['p99_ns']['median']:.1f}ns "
                f"[{e2e_variance['p99_ns']['min']:.1f}..{e2e_variance['p99_ns']['max']:.1f}])"
            )
        else:
            if not e2e_manifest_exists:
                notes.append(f"e2e skipped (--skip-e2e; {E2E_MANIFEST_REL} absent)")
            else:
                notes.append("e2e skipped (--skip-e2e)")

        # 5. Baseline comparison (when --compare was passed, or default baseline under --full-gate).
        comparison: dict[str, Any] | None = None
        if args.compare or (args.full_gate and baseline_data is not None):
            assert baseline_data is not None
            if e2e_data is not None:
                comparison = compare_reports(
                    baseline=baseline_data,
                    current=e2e_data,
                    max_regression_pct=args.max_regression_pct,
                )
                if comparison["regressed_metrics"]:
                    failures.append(
                        f"regression > {args.max_regression_pct}%: "
                        + ", ".join(comparison["regressed_metrics"])
                    )
            else:
                base_ok = bool(
                    baseline_report_check is not None and baseline_report_check["passed"]
                )
                comparison = {
                    "passed": base_ok,
                    "max_regression_pct": args.max_regression_pct,
                    "regressed_metrics": [],
                    "rows": [],
                }
        e2e_duration_s = round(time.monotonic() - t_e2e, 3)

        # 6. Finish optional full-gate factory suite (--full-gate).
        full_gate_block: dict[str, Any] | None = None
        if args.full_gate:
            fg_checks["soma_os_e2e_tests"] = _run_full_gate_cargo_test(
                repo_root, E2E_MANIFEST_REL, env
            )
            fg_checks["ip_firewall_all"] = _run_full_gate_ip_firewall_all(
                gate_bin, repo_root, ursula_dir, pms_dir, fw_skip_reason, fw_res
            )
            fg_checks["abi_parity"] = {
                "passed": bool(abi_res["passed"]),
                "duration_s": abi_duration_s,
                "checked_sources": len(abi_res["checked_sources"]),
                "skipped_sources": len(abi_res["skipped_sources"]),
                "mismatch_count": abi_res["mismatch_count"],
            }
            e2e_gate_ok = (
                (e2e_report_check is None or bool(e2e_report_check["passed"]))
                and (baseline_report_check is None or bool(baseline_report_check["passed"]))
                and (comparison is None or bool(comparison["passed"]))
                and len(failures) == 0
            )
            fg_checks["e2e_median_and_baseline"] = {
                "passed": e2e_gate_ok,
                "duration_s": e2e_duration_s,
                "e2e_mode": e2e_mode,
                "runs": args.runs,
                "warmup": args.warmup,
                "geomean_speedup": (
                    comparison.get("geomean_speedup") if isinstance(comparison, dict) else None
                ),
            }
            for check_name, check_res in fg_checks.items():
                if not check_res["passed"]:
                    detail = check_res.get("detail") or "check returned passed=false"
                    failures.append(f"full-gate `{check_name}` failed: {detail}")
            fg_overall = all(c["passed"] for c in fg_checks.values()) and len(failures) == 0
            full_gate_block = {
                "overall_passed": fg_overall,
                "target_dir": str(target_dir),
                "total_duration_s": round(time.monotonic() - full_gate_t0, 3),
                "checks": fg_checks,
            }

        passed = len(failures) == 0
        regression = bool(
            comparison is not None and len(comparison.get("regressed_metrics", [])) > 0
        )

        # Clean up ephemeral target dir BEFORE recording target_dir_cleaned.
        if not args.keep_target and created_or_used_tmp and target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
            target_cleaned = not target_dir.exists()

        host_arch = platform.machine()
        host_prototype_only = _is_host_prototype_only(host_arch)

        abi_ways = len(abi_res["checked_sources"])
        summary_parts = [
            f"abi={abi_ways}-way {'PASS' if abi_res['passed'] else 'FAIL'} "
            f"({abi_res['mismatch_count']} mismatches)",
        ]
        if fw_res["skipped"]:
            summary_parts.append("firewall=SKIPPED (sibling repo missing)")
        else:
            summary_parts.append(
                f"firewall=runtime {'PASS' if fw_res['passed'] else 'FAIL'} "
                f"({fw_res['leak_count']} leaks, {fw_res['scanned_files']} files, "
                f"{fw_res['skipped_symlinks']} skipped_symlinks, {fw_res['info_mentions']} info_mentions)"
            )
        if baseline_report_check is not None:
            summary_parts.append(
                f"baseline={'PASS' if baseline_report_check['passed'] else 'FAIL'}"
            )
        if e2e_mode == "skipped":
            summary_parts.append("e2e=SKIPPED")
        elif e2e_report_check is not None:
            summary_parts.append(
                f"e2e={'PASS' if e2e_report_check['passed'] and not regression else 'FAIL'}"
            )

        if (
            e2e_report_check is not None
            and e2e_report_check.get("opt_level")
            and str(e2e_report_check["opt_level"]) != effective_opt_level
        ):
            notes.append(
                f"e2e report opt_level={e2e_report_check['opt_level']} "
                f"(differs from cargo_profile_release_opt_level={effective_opt_level})"
            )

        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "tool": "soma_bench",
            "generated_utc": _utc_now(),
            "status": "PASS" if passed else "FAIL",
            "passed": passed,
            "ok": passed,
            "regression": regression,
            "host_prototype_only": host_prototype_only,
            "opt_level": effective_opt_level,
            "abi_mismatches": abi_res["mismatch_count"],
            "skipped_symlinks": fw_res["skipped_symlinks"],
            "info_mentions": fw_res["info_mentions"],
            "summary": ", ".join(summary_parts),
            "notes": notes,
            "environment": {
                "arch": host_arch,
                "os": platform.system(),
                "host_prototype_only": host_prototype_only,
                "host_caveat": f"host-{host_arch}, not bare-metal x86_64",
                "opt_level": effective_opt_level,
                "opt_level_source": opt_level_source,
                "cargo_profile_release_opt_level": effective_opt_level,
                "cargo_target_dir": str(target_dir),
                "target_dir_cleaned": target_cleaned,
            },
            "gates": {
                "abi_parity": abi_res,
                "ip_firewall": fw_res,
                "baseline_report_check": baseline_report_check,
                "e2e_report_check": e2e_report_check,
                "e2e_mode": e2e_mode,
            },
        }
        if not fw_res["skipped"]:
            payload["runtime_leaks"] = fw_res["leak_count"]
        if e2e_variance is not None:
            payload["e2e_variance"] = e2e_variance
        if e2e_data is not None:
            payload["metrics"] = extract_metrics_block(e2e_data)
        if comparison is not None:
            payload["comparison"] = comparison
        if full_gate_block is not None:
            payload["full_gate"] = full_gate_block
            summary_parts.append(
                f"full_gate={'PASS' if full_gate_block['overall_passed'] else 'FAIL'}"
            )
            payload["summary"] = ", ".join(summary_parts)
        if failures:
            payload["failures"] = failures

        rendered_json = json.dumps(payload, indent=2, allow_nan=False)
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(rendered_json + "\n", encoding="utf-8")

        if args.json:
            print(rendered_json)
        else:
            print(_format_human(payload))

        return 0 if passed else 1
    except BenchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        if not args.keep_target and created_or_used_tmp and target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
