#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""SexOS local preflight verification guard.

Inspects changed files (from `git diff --name-only -z <base>...HEAD` or explicit
`--files <path>...`), deterministically routes them to the matching SexOS local
verification gates, evaluates policy guards (`spec/kernel_budget/**` raise check
and `docs/trajectories/**` in PR branches), and optionally executes the gates.

Pure Python 3 stdlib (zero external dependencies, zero `shell=True`).

Exit codes:
  0 = planned cleanly (dry-run) or all executed gates passed (and no policy errors)
  1 = one or more executed gates failed/timed out/missing, or `--strict-policy`
      rejected a policy finding, or a kernel budget raise lacks a reason
  2 = invalid CLI arguments, missing repo root, git failure, or output write error
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import fnmatch
import json
import math
import os
import posixpath
import re
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
DEFAULT_BASE = "origin/master"
DEFAULT_TIMEOUT_S = 300.0
OUTPUT_TAIL_BYTES = 64 * 1024
UNSAFE_STEM_RE = re.compile(r"[^A-Za-z0-9_.-]+")
UNSAFE_IDENT_RE = re.compile(r"[^A-Za-z0-9_]+")


@dataclass(frozen=True)
class ChangedEntry:
    """Represents one normalized changed file path."""

    display_path: str  # Strict UTF-8 (RFC-8259 safe, no lone surrogates)
    raw_path: str      # OS filesystem path (may contain surrogateescape bytes)
    non_utf8: bool = False


@dataclass
class GateSpec:
    """One planned/executed verification gate."""

    id: str
    kind: str
    command: list[str]            # Strict UTF-8 display/JSON command argv
    env: dict[str, str] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    script_path: str | None = None
    _script_path_raw: str | None = field(default=None, repr=False)
    temp_binary_slot: int | None = None
    _argv: list[str] = field(default_factory=list, repr=False)

    # Execution state
    status: str = "planned"
    exit_code: int | None = None
    elapsed_ms: float | None = None
    stdout_tail: str = ""
    stderr_tail: str = ""
    note: str = ""

    def effective_argv(self) -> list[str]:
        return self._argv if self._argv else self.command

    def effective_script_path(self) -> str | None:
        return self._script_path_raw if self._script_path_raw is not None else self.script_path

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "command": self.command,
            "env": self.env,
            "reasons": self.reasons,
            "status": self.status,
            "exit_code": self.exit_code,
            "elapsed_ms": self.elapsed_ms,
            "stdout_tail": self.stdout_tail,
            "stderr_tail": self.stderr_tail,
            "note": self.note,
        }


@dataclass(frozen=True)
class PolicyFinding:
    """A policy warning or error triggered by a changed path."""

    id: str
    severity: str  # "info" | "warning" | "error"
    path: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "severity": self.severity,
            "path": self.path,
            "message": self.message,
        }


class GuardError(Exception):
    """Expected CLI/environment failure mapped to exit code 2."""


def normalize_rel_path(path: str) -> str:
    """Normalize a relative POSIX path without corrupting leading dotfiles."""
    normalized = path.replace("\\", "/") if "\\" in path and os.sep == "\\" else path
    while normalized.startswith("./"):
        normalized = normalized[2:]
    if not normalized or normalized == ".":
        return ""
    if normalized.startswith("/"):
        return normalized
    collapsed = posixpath.normpath(normalized)
    if collapsed in ("", "."):
        return ""
    return collapsed


def decode_git_path(raw: bytes) -> ChangedEntry | None:
    """Decode a NUL-separated git path entry without risking surrogate leakage."""
    if not raw:
        return None
    non_utf8 = False
    try:
        strict = raw.decode("utf-8")
        display = normalize_rel_path(strict)
        raw_str = normalize_rel_path(strict)
    except UnicodeDecodeError:
        non_utf8 = True
        display = normalize_rel_path(raw.decode("utf-8", errors="backslashreplace"))
        raw_str = normalize_rel_path(os.fsdecode(raw))
    if not display:
        return None
    return ChangedEntry(display_path=display, raw_path=raw_str, non_utf8=non_utf8)


def dedupe_entries(entries: list[ChangedEntry]) -> list[ChangedEntry]:
    """Deduplicate entries deterministically by raw OS path preserving order."""
    seen: set[str] = set()
    out: list[ChangedEntry] = []
    for entry in entries:
        if entry.raw_path in seen:
            continue
        seen.add(entry.raw_path)
        out.append(entry)
    return out


def safe_py_compile_arg(path: str) -> str:
    """Prevent `py_compile` from treating a leading-dash filename as stdin/flag."""
    return f"./{path}" if path.startswith("-") else path


def sanitize_stem(name: str) -> str:
    """Return a filesystem-safe stem for temporary rustc test output paths."""
    cleaned = UNSAFE_STEM_RE.sub("_", name).strip("._")
    return cleaned or "test"


def sanitize_crate_name(name: str) -> str:
    """Return a valid Rust identifier suitable for `rustc --crate-name`."""
    cleaned = UNSAFE_IDENT_RE.sub("_", name).strip("_")
    if not cleaned:
        return "preflight_test"
    if cleaned[0].isdigit():
        return f"t_{cleaned}"
    return cleaned


def sanitize_for_json(text: str) -> str:
    """Ensure no unpaired surrogateescape code points reach JSON output."""
    try:
        text.encode("utf-8")
        return text
    except UnicodeEncodeError:
        return text.encode("utf-8", errors="surrogateescape").decode(
            "utf-8", errors="backslashreplace"
        )


def decode_tail(data: bytes | str | None, limit: int = OUTPUT_TAIL_BYTES) -> str:
    """Return the last `limit` bytes decoded safely as strict UTF-8."""
    if not data:
        return ""
    if isinstance(data, str):
        raw = data.encode("utf-8", errors="replace")
    else:
        raw = data
    if len(raw) > limit:
        raw = raw[-limit:]
    return raw.decode("utf-8", errors="replace")


def load_toml_safe(path: Path, warnings: list[str], display: str) -> dict[str, Any] | None:
    """Parse a TOML file, recording a warning on syntax/read errors."""
    if not path.is_file():
        return None
    try:
        return tomllib.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        warnings.append(f"failed to parse TOML {display}: {exc}")
        return None


def is_virtual_workspace(cargo_data: dict[str, Any] | None) -> bool:
    """Return True if parsed root Cargo.toml defines a virtual workspace."""
    if not cargo_data:
        return False
    return "workspace" in cargo_data and "package" not in cargo_data


def is_crate_in_workspace(crate_rel: str, root_cargo: dict[str, Any] | None) -> bool:
    """Return True if `crates/<name>` belongs to the root Cargo workspace."""
    if not root_cargo or "workspace" not in root_cargo:
        return False
    ws = root_cargo.get("workspace")
    if not isinstance(ws, dict):
        return False
    excludes = ws.get("exclude", [])
    if isinstance(excludes, list):
        for pat in excludes:
            if isinstance(pat, str) and fnmatch.fnmatch(crate_rel, pat.rstrip("/")):
                return False
    members = ws.get("members", [])
    if isinstance(members, list):
        for pat in members:
            if isinstance(pat, str) and fnmatch.fnmatch(crate_rel, pat.rstrip("/")):
                return True
    return False


def get_changed_files_from_git(repo_root: Path, base: str, timeout_s: float) -> list[ChangedEntry]:
    """Read changed files via `git diff --name-only -z --end-of-options <base>...HEAD --`."""
    if not base or not base.strip():
        raise GuardError("--base must not be empty")
    if "\x00" in base:
        raise GuardError("--base must not contain NUL bytes")
    if base.startswith("-"):
        raise GuardError(f"--base must not start with '-': {sanitize_for_json(base)!r}")
    argv = ["git", "diff", "--name-only", "-z", "--end-of-options", f"{base}...HEAD", "--"]
    try:
        proc = subprocess.run(
            argv,
            cwd=repo_root,
            capture_output=True,
            timeout=timeout_s,
            shell=False,
        )
    except FileNotFoundError as exc:
        raise GuardError(f"git executable not found: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise GuardError(f"git diff timed out after {timeout_s}s") from exc
    except OSError as exc:
        raise GuardError(f"failed to run git diff: {exc}") from exc

    if proc.returncode != 0:
        err = decode_tail(proc.stderr, limit=2048).strip()
        raise GuardError(
            f"git diff failed (exit {proc.returncode}) for base "
            f"{sanitize_for_json(base)!r}: {err or 'no stderr'}"
        )

    entries: list[ChangedEntry] = []
    for chunk in proc.stdout.split(b"\x00"):
        entry = decode_git_path(chunk)
        if entry is not None:
            entries.append(entry)
    return dedupe_entries(entries)


def get_changed_files_from_args(raw_files: list[str]) -> list[ChangedEntry]:
    """Validate and normalize explicit `--files` entries."""
    entries: list[ChangedEntry] = []
    for item in raw_files:
        safe_item = sanitize_for_json(item)
        if "\x00" in item:
            raise GuardError(f"--files entry must not contain NUL bytes: {safe_item!r}")
        if item.startswith("/") or os.path.isabs(item):
            raise GuardError(f"--files entry must be a relative path: {safe_item!r}")
        if any(seg == ".." for seg in item.split("/")):
            raise GuardError(f"--files entry must not contain '..' traversal: {safe_item!r}")
        raw_bytes = os.fsencode(item)
        entry = decode_git_path(raw_bytes)
        if entry is not None:
            if entry.display_path.startswith("/") or any(
                seg == ".." for seg in entry.display_path.split("/")
            ):
                raise GuardError(f"--files entry escapes repository root: {entry.display_path!r}")
            entries.append(entry)
    return dedupe_entries(entries)


def evaluate_policies(
    repo_root: Path,
    entries: list[ChangedEntry],
    strict_policy: bool,
    warnings: list[str],
) -> list[PolicyFinding]:
    """Evaluate forbidden/sensitive path policies for all changed files."""
    findings: list[PolicyFinding] = []
    default_sev = "error" if strict_policy else "warning"

    for entry in entries:
        p = entry.display_path
        if p == "docs/trajectories" or p.startswith("docs/trajectories/"):
            findings.append(
                PolicyFinding(
                    id="trajectories_in_pr",
                    severity=default_sev,
                    path=p,
                    message=(
                        "forbidden edit in PR branch: docs/trajectories/ must not be "
                        "committed on PR branches"
                    ),
                )
            )
            continue

        if p.startswith("spec/kernel_budget/"):
            full_path = repo_root / entry.raw_path
            if not p.endswith(".toml") or not full_path.is_file():
                findings.append(
                    PolicyFinding(
                        id="kernel_budget_edit",
                        severity=default_sev,
                        path=p,
                        message=(
                            "edit under spec/kernel_budget/: verify kernel budget "
                            "policy and raise justification"
                        ),
                    )
                )
                continue

            data = load_toml_safe(full_path, warnings, p)
            if data is None:
                findings.append(
                    PolicyFinding(
                        id="kernel_budget_invalid",
                        severity=default_sev,
                        path=p,
                        message="unable to parse spec/kernel_budget TOML entry",
                    )
                )
                continue

            if "budget" in data:
                findings.append(
                    PolicyFinding(
                        id="kernel_budget_base_edit",
                        severity=default_sev,
                        path=p,
                        message=(
                            "base kernel budget file modified; add a separate change "
                            "TOML instead of editing the base budget"
                        ),
                    )
                )
                continue

            change = data.get("change")
            if isinstance(change, bool) or not isinstance(change, int):
                findings.append(
                    PolicyFinding(
                        id="kernel_budget_invalid",
                        severity="error",
                        path=p,
                        message=(
                            "spec/kernel_budget entry must have a finite integer 'change' field "
                            f"(got {type(change).__name__}: {change!r})"
                        ),
                    )
                )
            elif change > 0:
                reason = data.get("reason")
                has_reason = isinstance(reason, str) and bool(reason.strip())
                if not has_reason:
                    findings.append(
                        PolicyFinding(
                            id="kernel_budget_raise_missing_reason",
                            severity="error",
                            path=p,
                            message=(
                                f"kernel budget raised by +{change} without a non-empty "
                                "'reason' explaining why the code cannot be a server"
                            ),
                        )
                    )
                else:
                    findings.append(
                        PolicyFinding(
                            id="kernel_budget_raise",
                            severity=default_sev,
                            path=p,
                            message=(
                                f"kernel budget raised by +{change}; verify justification "
                                "against docs/DESIGN_GUARDRAILS.md section 1"
                            ),
                        )
                    )
            else:
                findings.append(
                    PolicyFinding(
                        id="kernel_budget_lower",
                        severity="info",
                        path=p,
                        message=f"kernel budget change is {change} (non-raising)",
                    )
                )

    return findings


def plan_gates(
    repo_root: Path,
    entries: list[ChangedEntry],
    warnings: list[str],
) -> list[GateSpec]:
    """Deterministically plan and deduplicate verification gates in stable order."""
    for entry in entries:
        if entry.non_utf8:
            warnings.append(f"non-UTF-8 path encountered: {entry.display_path}")

    rs_reasons: list[str] = []
    kernel_reasons: list[str] = []
    crate_reasons: dict[str, list[str]] = {}
    py_entries: list[ChangedEntry] = []
    unittest_reasons: dict[str, list[str]] = {}
    unittest_raw_paths: dict[str, str] = {}
    rustc_test_entries: dict[str, ChangedEntry] = {}

    for entry in entries:
        p = entry.display_path
        parts = p.split("/")

        if p.endswith(".rs"):
            rs_reasons.append(p)

        if p.startswith("kernel/src/"):
            kernel_reasons.append(p)

        if len(parts) >= 3 and parts[0] == "crates":
            crate_dir = parts[1]
            if crate_dir and crate_dir not in (".", ".."):
                manifest = repo_root / "crates" / crate_dir / "Cargo.toml"
                if manifest.is_file():
                    crate_reasons.setdefault(crate_dir, []).append(p)

        if len(parts) >= 2 and parts[0] == "scripts" and p.endswith(".py"):
            full_py = repo_root / entry.raw_path
            if full_py.is_file():
                py_entries.append(entry)
            basename = parts[-1]
            stem = basename[:-3]
            if len(parts) >= 3 and parts[1] == "tests" and stem.startswith("test_"):
                test_rel = p
                test_raw = entry.raw_path
            else:
                test_rel = f"scripts/tests/test_{stem}.py"
                test_raw = test_rel
            if (repo_root / test_raw).is_file():
                unittest_reasons.setdefault(test_rel, []).append(p)
                unittest_raw_paths.setdefault(test_rel, test_raw)

        if len(parts) == 2 and parts[0] == "tests" and parts[1].endswith(".rs"):
            if (repo_root / entry.raw_path).is_file():
                rustc_test_entries.setdefault(p, entry)

    gates: list[GateSpec] = []
    seen_ids: set[str] = set()

    def add_gate(gate: GateSpec) -> None:
        if gate.id in seen_ids:
            return
        seen_ids.add(gate.id)
        gates.append(gate)

    # 1. Static repo-wide Rust invariant gate
    if rs_reasons:
        rel_script = "scripts/no_per_process_tables_gate.sh"
        if (repo_root / rel_script).is_file():
            add_gate(
                GateSpec(
                    id="no_per_process_tables_gate",
                    kind="static",
                    command=["bash", rel_script],
                    reasons=sorted(set(rs_reasons)),
                    script_path=rel_script,
                )
            )
        else:
            warnings.append(f"missing gate script: {rel_script}")

    # 2. Kernel-specific gates
    if kernel_reasons:
        k_reasons = sorted(set(kernel_reasons))
        kernel_size_rel = "scripts/kernel_size.py"
        if (repo_root / kernel_size_rel).is_file():
            add_gate(
                GateSpec(
                    id="kernel_size",
                    kind="kernel",
                    command=[sys.executable, kernel_size_rel],
                    reasons=k_reasons,
                    script_path=kernel_size_rel,
                )
            )

        abi_rel = "scripts/check_abi_freeze.py"
        if (repo_root / abi_rel).is_file():
            add_gate(
                GateSpec(
                    id="abi_freeze",
                    kind="kernel",
                    command=[sys.executable, abi_rel],
                    reasons=k_reasons,
                    script_path=abi_rel,
                )
            )

        guardrails_rel = "scripts/tests/test_kernel_design_guardrails.py"
        if (repo_root / guardrails_rel).is_file():
            add_gate(
                GateSpec(
                    id="kernel_design_guardrails",
                    kind="kernel",
                    command=[sys.executable, "-m", "unittest", guardrails_rel, "-v"],
                    reasons=k_reasons,
                    script_path=guardrails_rel,
                )
            )
        else:
            warnings.append(f"missing gate script: {guardrails_rel}")

    # 3. Root Cargo.toml parsing (used by crate routing and standalone tests)
    root_cargo: dict[str, Any] | None = None
    if crate_reasons or rustc_test_entries:
        root_cargo = load_toml_safe(repo_root / "Cargo.toml", warnings, "Cargo.toml")

    # 4. Crate cargo check gates
    for crate_dir in sorted(crate_reasons):
        manifest_rel = f"crates/{crate_dir}/Cargo.toml"
        manifest_data = load_toml_safe(repo_root / manifest_rel, warnings, manifest_rel)
        crate_rel = f"crates/{crate_dir}"
        standalone = (
            crate_dir == "sex-soma"
            or (manifest_data is not None and "workspace" in manifest_data)
            or root_cargo is None
            or not is_crate_in_workspace(crate_rel, root_cargo)
        )
        if standalone:
            cmd = ["cargo", "check", "--manifest-path", manifest_rel, "--no-default-features"]
        else:
            pkg_name = crate_dir
            if manifest_data and isinstance(manifest_data.get("package"), dict):
                raw_name = manifest_data["package"].get("name")
                if isinstance(raw_name, str) and raw_name.strip():
                    pkg_name = raw_name.strip()
            cmd = ["cargo", "check", "-p", pkg_name, "--no-default-features"]
        add_gate(
            GateSpec(
                id=f"cargo_check:{crate_dir}",
                kind="cargo",
                command=cmd,
                env={"RUSTFLAGS": "-D warnings"},
                reasons=sorted(set(crate_reasons[crate_dir])),
            )
        )

    # 5. Python syntax check (batched)
    if py_entries:
        sorted_py = sorted(py_entries, key=lambda e: e.display_path)
        display_cmd = [
            sys.executable,
            "-m",
            "py_compile",
            *[safe_py_compile_arg(e.display_path) for e in sorted_py],
        ]
        raw_argv = [
            sys.executable,
            "-m",
            "py_compile",
            *[safe_py_compile_arg(e.raw_path) for e in sorted_py],
        ]
        add_gate(
            GateSpec(
                id="py_compile",
                kind="python",
                command=display_cmd,
                reasons=[e.display_path for e in sorted_py],
                _argv=raw_argv,
            )
        )

    # 6. Matching Python unit tests (keyed on full normalized path; deduplicated vs guardrails)
    for test_rel in sorted(unittest_reasons):
        if (
            test_rel == "scripts/tests/test_kernel_design_guardrails.py"
            and "kernel_design_guardrails" in seen_ids
        ):
            continue
        test_raw = unittest_raw_paths[test_rel]
        display_cmd = [sys.executable, "-m", "unittest", test_rel, "-v"]
        raw_argv = [sys.executable, "-m", "unittest", test_raw, "-v"]
        add_gate(
            GateSpec(
                id=f"unittest:{test_rel}",
                kind="python_test",
                command=display_cmd,
                reasons=sorted(set(unittest_reasons[test_rel])),
                script_path=test_rel,
                _script_path_raw=test_raw,
                _argv=raw_argv,
            )
        )

    # 7. Standalone tests/<name>.rs checks (virtual workspace only)
    if rustc_test_entries and is_virtual_workspace(root_cargo):
        for test_rel in sorted(rustc_test_entries):
            entry = rustc_test_entries[test_rel]
            stem = Path(test_rel).stem
            safe_stem = sanitize_stem(stem)
            crate_name = sanitize_crate_name(stem)
            out_placeholder = f"/tmp/sexos-preflight-{safe_stem}"
            display_cmd = [
                "rustc",
                "--edition=2021",
                "--crate-name",
                crate_name,
                "-O",
                "-C",
                "overflow-checks=on",
                "-D",
                "warnings",
                "--test",
                test_rel,
                "-o",
                out_placeholder,
            ]
            raw_argv = [
                "rustc",
                "--edition=2021",
                "--crate-name",
                crate_name,
                "-O",
                "-C",
                "overflow-checks=on",
                "-D",
                "warnings",
                "--test",
                entry.raw_path,
                "-o",
                out_placeholder,
            ]
            add_gate(
                GateSpec(
                    id=f"rustc_test:{test_rel}",
                    kind="rustc_test",
                    command=display_cmd,
                    reasons=[test_rel],
                    temp_binary_slot=len(raw_argv) - 1,
                    _argv=raw_argv,
                )
            )

    return gates


def merged_env(extra: dict[str, str]) -> dict[str, str]:
    """Merge gate env overrides without dropping existing RUSTFLAGS."""
    env = dict(os.environ)
    for key, val in extra.items():
        if key == "RUSTFLAGS" and env.get("RUSTFLAGS"):
            existing = env["RUSTFLAGS"]
            if val not in existing.split() and val not in existing:
                env[key] = f"{existing} {val}".strip()
            continue
        env[key] = val
    return env


def execute_gates(
    repo_root: Path,
    gates: list[GateSpec],
    timeout_s: float,
    fail_fast: bool,
) -> None:
    """Execute planned gates sequentially with per-gate timeout and clean capture."""
    aborted = False
    for gate in gates:
        if aborted:
            gate.status = "skipped"
            gate.note = "fail_fast"
            continue

        effective_script = gate.effective_script_path()
        if effective_script is not None and not (repo_root / effective_script).is_file():
            gate.status = "missing_script"
            gate.exit_code = 127
            gate.elapsed_ms = 0.0
            gate.note = f"missing script: {gate.script_path or sanitize_for_json(effective_script)}"
            if fail_fast:
                aborted = True
            continue

        argv = list(gate.effective_argv())
        env = merged_env(gate.env) if gate.env else None
        start_ns = time.monotonic_ns()

        tmpdir_ctx: tempfile.TemporaryDirectory[str] | None = None
        try:
            bin_path: str | None = None
            if gate.temp_binary_slot is not None:
                tmpdir_ctx = tempfile.TemporaryDirectory(prefix="sexos-preflight-")
                bin_path = str(Path(tmpdir_ctx.name) / "test_bin")
                argv[gate.temp_binary_slot] = bin_path

            proc = subprocess.run(
                argv,
                cwd=repo_root,
                env=env,
                capture_output=True,
                timeout=timeout_s,
                shell=False,
            )
            stdout_buf = proc.stdout or b""
            stderr_buf = proc.stderr or b""
            rc = proc.returncode

            if gate.kind == "rustc_test" and rc == 0 and bin_path is not None:
                elapsed_s = (time.monotonic_ns() - start_ns) / 1_000_000_000.0
                remaining_s = timeout_s - elapsed_s
                if remaining_s <= 0:
                    raise subprocess.TimeoutExpired(
                        cmd=[bin_path],
                        timeout=timeout_s,
                        output=stdout_buf,
                        stderr=stderr_buf,
                    )
                test_proc = subprocess.run(
                    [bin_path],
                    cwd=repo_root,
                    env=env,
                    capture_output=True,
                    timeout=remaining_s,
                    shell=False,
                )
                if test_proc.stdout:
                    stdout_buf = (stdout_buf + b"\n" if stdout_buf else b"") + test_proc.stdout
                if test_proc.stderr:
                    stderr_buf = (stderr_buf + b"\n" if stderr_buf else b"") + test_proc.stderr
                rc = test_proc.returncode

            elapsed_ms = round((time.monotonic_ns() - start_ns) / 1_000_000.0, 3)
            gate.elapsed_ms = elapsed_ms if math.isfinite(elapsed_ms) else 0.0
            gate.exit_code = rc
            gate.stdout_tail = decode_tail(stdout_buf)
            gate.stderr_tail = decode_tail(stderr_buf)
            gate.status = "pass" if rc == 0 else "fail"
        except subprocess.TimeoutExpired as exc:
            elapsed_ms = round((time.monotonic_ns() - start_ns) / 1_000_000.0, 3)
            gate.elapsed_ms = elapsed_ms if math.isfinite(elapsed_ms) else timeout_s * 1000.0
            gate.exit_code = 124
            gate.stdout_tail = decode_tail(exc.stdout)
            gate.stderr_tail = decode_tail(exc.stderr)
            gate.status = "timeout"
            gate.note = f"timed out after {timeout_s}s"
        except FileNotFoundError as exc:
            elapsed_ms = round((time.monotonic_ns() - start_ns) / 1_000_000.0, 3)
            gate.elapsed_ms = elapsed_ms if math.isfinite(elapsed_ms) else 0.0
            gate.exit_code = 127
            gate.stderr_tail = decode_tail(str(exc))
            gate.status = "missing_tool"
            gate.note = f"executable not found: {sanitize_for_json(argv[0])}"
        except OSError as exc:
            elapsed_ms = round((time.monotonic_ns() - start_ns) / 1_000_000.0, 3)
            gate.elapsed_ms = elapsed_ms if math.isfinite(elapsed_ms) else 0.0
            gate.exit_code = 126
            gate.stderr_tail = decode_tail(str(exc))
            gate.status = "error"
            gate.note = sanitize_for_json(str(exc))
        finally:
            if tmpdir_ctx is not None:
                tmpdir_ctx.cleanup()

        if fail_fast and gate.status != "pass":
            aborted = True


def build_report(
    mode: str,
    repo_root: Path,
    base: str,
    source: str,
    entries: list[ChangedEntry],
    gates: list[GateSpec],
    findings: list[PolicyFinding],
    warnings: list[str],
    strict_policy: bool,
) -> dict[str, Any]:
    """Assemble the strict RFC-8259 JSON report dictionary."""
    passed = sum(1 for g in gates if g.status == "pass")
    failed = sum(
        1 for g in gates if g.status in ("fail", "timeout", "missing_tool", "missing_script", "error")
    )
    skipped = sum(1 for g in gates if g.status == "skipped")
    policy_warnings = sum(1 for f in findings if f.severity == "warning")
    policy_errors = sum(1 for f in findings if f.severity == "error")
    ok = (failed == 0) and (policy_errors == 0)

    return {
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "repo_root": sanitize_for_json(str(repo_root)),
        "base": sanitize_for_json(base),
        "source": source,
        "changed_files": [e.display_path for e in entries],
        "gates": [g.to_dict() for g in gates],
        "policy_findings": [f.to_dict() for f in findings],
        "warnings": warnings,
        "summary": {
            "total_files": len(entries),
            "total_gates": len(gates),
            "passed": passed,
            "failed": failed,
            "skipped": skipped,
            "policy_warnings": policy_warnings,
            "policy_errors": policy_errors,
            "strict_policy": strict_policy,
            "ok": ok,
        },
    }


def format_human(report: dict[str, Any]) -> str:
    """Format the report as concise human-readable text."""
    s = report["summary"]
    lines = [
        f"preflight_guard ({report['mode']}) — files={s['total_files']} gates={s['total_gates']} "
        f"source={report['source']}"
    ]
    if not report["gates"]:
        lines.append("  (no verification gates matched)")
    for g in report["gates"]:
        env_prefix = " ".join(f"{k}={v}" for k, v in g["env"].items())
        cmd_str = " ".join(g["command"])
        full_cmd = f"{env_prefix} {cmd_str}".strip() if env_prefix else cmd_str
        timing = f" ({g['elapsed_ms']} ms)" if g["elapsed_ms"] is not None else ""
        code = f" exit={g['exit_code']}" if g["exit_code"] is not None else ""
        note = f" [{g['note']}]" if g["note"] else ""
        lines.append(f"  [{g['status'].upper()}] {g['id']}{code}{timing}{note}: {full_cmd}")
    for f in report["policy_findings"]:
        lines.append(f"  [POLICY:{f['severity'].upper()}] {f['id']} ({f['path']}): {f['message']}")
    for w in report["warnings"]:
        lines.append(f"  [WARN] {w}")
    if report["mode"] == "run":
        lines.append(
            f"Summary: passed={s['passed']} failed={s['failed']} skipped={s['skipped']} "
            f"policy_warnings={s['policy_warnings']} policy_errors={s['policy_errors']} "
            f"ok={s['ok']}"
        )
    else:
        lines.append(
            f"Summary: planned={s['total_gates']} policy_warnings={s['policy_warnings']} "
            f"policy_errors={s['policy_errors']} ok={s['ok']}"
        )
    return "\n".join(lines) + "\n"


def render_json(payload: dict[str, Any]) -> str:
    """Serialize strict RFC-8259 JSON (rejecting NaN/Infinity)."""
    return json.dumps(payload, indent=2, allow_nan=False) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="preflight_guard.py",
        description="Plan and optionally run SexOS local verification gates for changed files.",
    )
    parser.add_argument(
        "--base",
        default=DEFAULT_BASE,
        help=f"Git diff base ref for `<base>...HEAD` (default: {DEFAULT_BASE}).",
    )
    parser.add_argument(
        "--files",
        nargs="*",
        default=None,
        help="Explicit changed file paths (bypasses `git diff`).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Emit planned commands without executing them (default mode).",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Execute planned gates with per-gate timeout.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop executing remaining gates after the first non-passing gate.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_S,
        help=f"Per-gate timeout in seconds, must be > 0 and finite (default: {DEFAULT_TIMEOUT_S}).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit strict RFC-8259 JSON output (`allow_nan=False`).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Write formatted report to this file path (rejects empty string).",
    )
    parser.add_argument(
        "--repo-root",
        default=None,
        help="Repository root directory (default: auto-detected from script location).",
    )
    parser.add_argument(
        "--strict-policy",
        action="store_true",
        help="Promote policy warnings to errors (exit code 1).",
    )
    return parser.parse_args(argv)


def emit_error(msg: str, json_output: bool) -> int:
    safe_msg = sanitize_for_json(msg)
    if json_output:
        sys.stdout.write(render_json({"schema_version": SCHEMA_VERSION, "ok": False, "error": safe_msg}))
    else:
        sys.stderr.write(f"error: {safe_msg}\n")
    return 2


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.dry_run and args.run:
        return emit_error("cannot specify both --dry-run and --run", args.json_output)

    if not math.isfinite(args.timeout) or args.timeout <= 0:
        return emit_error("--timeout must be a finite number > 0", args.json_output)

    if args.output is not None and not args.output.strip():
        return emit_error("--output must not be empty", args.json_output)

    if args.repo_root is None:
        repo_root = Path(__file__).resolve().parents[2]
    else:
        if not args.repo_root.strip():
            return emit_error("--repo-root must not be empty", args.json_output)
        repo_root = Path(args.repo_root).resolve()

    if not repo_root.is_dir():
        return emit_error(f"--repo-root does not exist or is not a directory: {repo_root}", args.json_output)

    try:
        if args.files is not None:
            entries = get_changed_files_from_args(args.files)
            source = "explicit-files"
        else:
            entries = get_changed_files_from_git(repo_root, args.base, args.timeout)
            source = "git-diff"
    except GuardError as exc:
        return emit_error(str(exc), args.json_output)

    mode = "run" if args.run else "dry-run"
    warnings: list[str] = []
    findings = evaluate_policies(repo_root, entries, args.strict_policy, warnings)
    gates = plan_gates(repo_root, entries, warnings)

    if args.run:
        execute_gates(repo_root, gates, args.timeout, args.fail_fast)

    report = build_report(
        mode=mode,
        repo_root=repo_root,
        base=args.base,
        source=source,
        entries=entries,
        gates=gates,
        findings=findings,
        warnings=warnings,
        strict_policy=args.strict_policy,
    )

    rendered = render_json(report) if args.json_output else format_human(report)

    if args.output is not None:
        out_path = Path(args.output)
        try:
            if out_path.parent and str(out_path.parent) not in ("", "."):
                out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(rendered, encoding="utf-8")
        except OSError as exc:
            return emit_error(f"failed to write --output {out_path}: {exc}", args.json_output)

    sys.stdout.write(rendered)
    return 0 if report["summary"]["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
