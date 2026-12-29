#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compute conflict-free merge micro-trains and x17 hardware soak manifests.

Zero-dependency Python 3 stdlib CLI that reads PR metadata from a JSON file
(`--input <path>`, or `-` for stdin) or live GitHub PRs (`--live-gh`), filters
eligible PRs, builds an exact file-overlap conflict graph, partitions PRs into
conflict-free waves via deterministic Welsh-Powell largest-degree-first coloring
(tie-breaking by PR number ascending), classifies each PR into an x17 soak lane,
and emits either JSON or escaped Markdown.

Expected JSON record schema for `--input`:
  {
    "number": 1234,
    "title": "Fix GPU reset path",
    "head_ref": "feat/gpu-reset",
    "files": ["servers/sexgpu-nv/src/main.rs"],
    "ci_pass": 12,
    "ci_fail": 0,
    "ci_pend": 0,
    "mergeable": "MERGEABLE"
  }
"""
from __future__ import annotations

import argparse
import json
import posixpath
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

SCHEMA = "sexos.x17_soak_manifest/1"
DEFAULT_REPO = "Xaebia/sexos"
DEFAULT_GH_LIMIT = 200
DEFAULT_GH_TIMEOUT_S = 60

REQUIRED_FIELDS = (
    "number",
    "title",
    "head_ref",
    "files",
    "ci_pass",
    "ci_fail",
    "ci_pend",
    "mergeable",
)

VALID_MERGEABLE: frozenset[str] = frozenset({"MERGEABLE", "CONFLICTING", "UNKNOWN"})

# Priority order (highest hardware blast radius first) when a PR spans multiple lanes.
LANE_ORDER: tuple[str, ...] = (
    "kernel",
    "acpi-a14",
    "gpu",
    "storage",
    "net",
    "ai-soma",
    "ci-tooling",
)

LANE_SOAK_COMMANDS: dict[str, tuple[str, ...]] = {
    "kernel": (
        "python3 scripts/x17/run_checks.py --check scripts/x17/checks/p5.toml",
        "python3 scripts/x17/run_checks.py --check scripts/x17/checks/p2.toml",
        'python3 scripts/tether_host.py send "score boot"',
    ),
    "acpi-a14": (
        "python3 scripts/x17/run_checks.py --check scripts/x17/checks/p2.toml",
        'python3 scripts/tether_host.py send "score power"',
    ),
    "gpu": (
        "python3 scripts/x17/run_checks.py --check scripts/x17/checks/p1.toml",
        "python3 scripts/x17/run_checks.py --check scripts/x17/checks/pr-gpu-reset.toml",
    ),
    "storage": (
        "python3 scripts/x17/run_checks.py --check scripts/x17/checks/p5.toml",
        "python3 scripts/x17/powercut_loop.py --help",
        'python3 scripts/tether_host.py send "sweep save /data"',
    ),
    "net": (
        "python3 scripts/x17/run_checks.py --check scripts/x17/checks/p4.toml",
        "python3 scripts/x17/run_checks.py --check scripts/x17/checks/pr-1165.toml",
    ),
    "ai-soma": (
        "bash scripts/soma_host_gate.sh",
        "bash scripts/soma_kernels_host_gate.sh",
        "bash scripts/soma_server_host_gate.sh",
        "python3 scripts/x17/run_checks.py --check scripts/x17/checks/pr-vegavis-zebra-rtx.toml",
    ),
    "ci-tooling": (
        "python3 -m unittest discover -s scripts/tests -p 'test_x17_*.py' -v",
    ),
}

_TOKEN_SPLIT_RE = re.compile(r"[/._\-]+")

_EXACT_PREFIX_RULES: tuple[tuple[str, str], ...] = (
    # kernel
    ("kernel/", "kernel"),
    ("kernel-arm64/", "kernel"),
    ("limine/", "kernel"),
    ("spec/abi_inputs.d/", "kernel"),
    ("spec/abi_inputs.sha256", "kernel"),
    ("crates/sex-pdx/", "kernel"),
    ("crates/organza/", "kernel"),
    ("crates/sex-arch-", "kernel"),
    # acpi-a14
    ("servers/sexacpi/", "acpi-a14"),
    ("crates/sex-amd-pm/", "acpi-a14"),
    ("crates/sex-pcipm/", "acpi-a14"),
    ("docs/a14/", "acpi-a14"),
    # gpu
    ("servers/sexgpu-nv/", "gpu"),
    ("servers/sexdisplay/", "gpu"),
    ("crates/sex-gpu-", "gpu"),
    ("crates/sex-canvas/", "gpu"),
    ("crates/sex-3d/", "gpu"),
    # storage
    ("servers/sexdrive/", "storage"),
    ("servers/sexfiles/", "storage"),
    ("crates/sex-disk", "storage"),
    ("crates/sexfs/", "storage"),
    ("apps/sexdrive/", "storage"),
    ("apps/files/", "storage"),
    # net
    ("servers/sexnet/", "net"),
    ("crates/sex-net", "net"),
    ("crates/sex-wifi", "net"),
    ("crates/sex-bt/", "net"),
    ("crates/sex-tls/", "net"),
    ("crates/sex-dtls/", "net"),
    ("crates/sex-http/", "net"),
    ("crates/silknet/", "net"),
    ("apps/stdnet", "net"),
    # ai-soma
    ("crates/sex-soma", "ai-soma"),
    ("crates/soma-", "ai-soma"),
    ("servers/sexgemini/", "ai-soma"),
    ("servers/soma", "ai-soma"),
    ("crates/sex-agent/", "ai-soma"),
    ("crates/gemini-client/", "ai-soma"),
    ("apps/vegavis/", "ai-soma"),
    ("apps/zebra/", "ai-soma"),
    ("scripts/soma", "ai-soma"),
    ("tools/soma", "ai-soma"),
    ("docs/trajectories/", "ai-soma"),
    ("docs/soma", "ai-soma"),
    # ci-tooling
    (".github/", "ci-tooling"),
    ("scripts/", "ci-tooling"),
    ("tools/", "ci-tooling"),
    ("tests/", "ci-tooling"),
    ("docs/", "ci-tooling"),
)

_TOKEN_LANE_RULES: tuple[tuple[str, frozenset[str]], ...] = (
    ("acpi-a14", frozenset({"acpi", "a14", "sexacpi", "pcipm"})),
    ("gpu", frozenset({"gpu", "nvidia", "sexgpu", "nvk", "vulkan", "drm", "scanout"})),
    ("storage", frozenset({"nvme", "ahci", "sexfs", "sexdrive", "sexfiles"})),
    ("net", frozenset({"sexnet", "wifi", "wireguard", "dtls", "silknet"})),
    ("ai-soma", frozenset({"soma", "zebra", "gguf", "vegavis", "lora"})),
)

_SUBSTRING_LANE_RULES: tuple[tuple[str, str], ...] = (
    ("virtio-blk", "storage"),
    ("virtio_blk", "storage"),
)


class ManifestError(ValueError):
    """Raised on invalid input, schema violation, or external CLI error."""


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def normalize_path(raw: Any, context: str) -> str:
    """Normalize a repository-relative POSIX path and reject invalid entries."""
    if not isinstance(raw, str):
        raise ManifestError(f"{context}: file path must be a string, got {type(raw).__name__}")
    cleaned = raw.strip().replace("\\", "/")
    if not cleaned:
        raise ManifestError(f"{context}: empty file path")
    if "\x00" in cleaned:
        raise ManifestError(f"{context}: file path contains NUL byte")
    # Strip leading slashes so '/kernel/a.rs' and 'kernel/a.rs' normalize identically.
    stripped = cleaned.lstrip("/")
    if not stripped:
        raise ManifestError(f"{context}: invalid file path {raw!r}")
    norm = posixpath.normpath(stripped)
    if norm in ("", ".") or norm == ".." or norm.startswith("../"):
        raise ManifestError(f"{context}: invalid relative path {raw!r}")
    return norm


def escape_markdown(text: str) -> str:
    """Escape Markdown special characters and flatten newlines for table cells."""
    flattened = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    out = flattened.replace("\\", "\\\\")
    for ch in ("|", "[", "]", "*", "`"):
        out = out.replace(ch, f"\\{ch}")
    return out


def _markdown_code_span(text: str) -> str:
    """Format text as a CommonMark inline code span without backslash escaping."""
    flattened = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    longest_run = max((len(m.group(0)) for m in re.finditer(r"`+", flattened)), default=0)
    fence = "`" * (longest_run + 1)
    needs_padding = (
        flattened.startswith("`")
        or flattened.endswith("`")
        or (flattened.startswith(" ") and flattened.endswith(" ") and flattened.strip() != "")
    )
    if needs_padding:
        return f"{fence} {flattened} {fence}"
    return f"{fence}{flattened}{fence}"


def classify_path(path: str) -> str:
    """Classify a single normalized repository path into an x17 soak lane."""
    lower = path.lower()
    # Exact/prefix rules first, checking hardware lanes before generic ci-tooling prefixes.
    for prefix, lane in _EXACT_PREFIX_RULES:
        if lane == "ci-tooling":
            continue
        if lower == prefix or lower.startswith(prefix):
            return lane
    # Token match catches paths like docs/a14/soak.md or scripts/x17/checks/pr-gpu-reset.toml.
    tokens = set(_TOKEN_SPLIT_RE.split(lower))
    for lane, keywords in _TOKEN_LANE_RULES:
        if tokens & keywords:
            return lane
    for needle, lane in _SUBSTRING_LANE_RULES:
        if needle in lower:
            return lane
    for prefix, lane in _EXACT_PREFIX_RULES:
        if lane == "ci-tooling" and (lower == prefix or lower.startswith(prefix)):
            return lane
    return "ci-tooling"


def classify_pr_lanes(files: list[str] | tuple[str, ...]) -> tuple[str, list[str]]:
    """Return (primary_lane, sorted_matched_lanes_by_priority) for a PR's touched files."""
    if not files:
        return "ci-tooling", ["ci-tooling"]
    matched = {classify_path(f) for f in files}
    ordered = [lane for lane in LANE_ORDER if lane in matched]
    if not ordered:
        return "ci-tooling", ["ci-tooling"]
    return ordered[0], ordered


def commands_for_lanes(lanes: list[str] | tuple[str, ...]) -> list[str]:
    """Return deduplicated ordered smoke/soak verification commands for the given lanes."""
    seen: set[str] = set()
    cmds: list[str] = []
    for lane in LANE_ORDER:
        if lane not in lanes:
            continue
        for cmd in LANE_SOAK_COMMANDS.get(lane, ()):
            if cmd not in seen:
                seen.add(cmd)
                cmds.append(cmd)
    return cmds


def validate_pr_record(raw: Any, index: int) -> dict[str, Any]:
    """Validate and normalize one PR record dict."""
    if not isinstance(raw, dict):
        raise ManifestError(f"PR entry [{index}]: expected object, got {type(raw).__name__}")
    missing = [field for field in REQUIRED_FIELDS if field not in raw]
    if missing:
        label = raw.get("number", f"index {index}")
        raise ManifestError(f"PR {label}: missing required field(s): {', '.join(missing)}")

    number = raw["number"]
    if not _is_strict_int(number) or number <= 0:
        raise ManifestError(f"PR entry [{index}]: 'number' must be a positive integer, got {number!r}")

    title = raw["title"]
    if not isinstance(title, str):
        raise ManifestError(f"PR #{number}: 'title' must be a string, got {type(title).__name__}")

    head_ref = raw["head_ref"]
    if not isinstance(head_ref, str):
        raise ManifestError(f"PR #{number}: 'head_ref' must be a string, got {type(head_ref).__name__}")

    files_raw = raw["files"]
    if not isinstance(files_raw, list):
        raise ManifestError(f"PR #{number}: 'files' must be a list of strings, got {type(files_raw).__name__}")
    norm_files = sorted({normalize_path(f, f"PR #{number}") for f in files_raw})

    counts: dict[str, int] = {}
    for field in ("ci_pass", "ci_fail", "ci_pend"):
        val = raw[field]
        if not _is_strict_int(val) or val < 0:
            raise ManifestError(f"PR #{number}: '{field}' must be a non-negative integer, got {val!r}")
        counts[field] = val

    mergeable = raw["mergeable"]
    if not isinstance(mergeable, str) or not mergeable.strip():
        raise ManifestError(f"PR #{number}: 'mergeable' must be a non-empty string, got {mergeable!r}")
    mergeable_norm = mergeable.strip().upper()
    if mergeable_norm not in VALID_MERGEABLE:
        allowed = ", ".join(sorted(VALID_MERGEABLE))
        raise ManifestError(
            f"PR #{number}: 'mergeable' must be one of {allowed}, got {mergeable!r}"
        )

    primary_lane, matched_lanes = classify_pr_lanes(norm_files)
    return {
        "number": number,
        "title": title,
        "head_ref": head_ref,
        "files": norm_files,
        "ci_pass": counts["ci_pass"],
        "ci_fail": counts["ci_fail"],
        "ci_pend": counts["ci_pend"],
        "mergeable": mergeable_norm,
        "lane": primary_lane,
        "lanes": matched_lanes,
        "soak_commands": commands_for_lanes(matched_lanes),
    }


def validate_pr_records(data: Any) -> list[dict[str, Any]]:
    """Validate a JSON list of PR records and reject duplicate PR numbers."""
    if not isinstance(data, list):
        raise ManifestError(f"Input JSON must be a list of PR objects, got {type(data).__name__}")
    records: list[dict[str, Any]] = []
    seen_numbers: set[int] = set()
    for idx, entry in enumerate(data):
        rec = validate_pr_record(entry, idx)
        num = rec["number"]
        if num in seen_numbers:
            raise ManifestError(f"Duplicate PR number #{num} in input")
        seen_numbers.add(num)
        records.append(rec)
    records.sort(key=lambda r: r["number"])
    return records


def _parse_gh_rollup(rollup: Any) -> tuple[int, int, int]:
    """Count (ci_pass, ci_fail, ci_pend) from GitHub statusCheckRollup entries."""
    if rollup is None:
        return 0, 0, 0
    if not isinstance(rollup, list):
        raise ManifestError(f"gh statusCheckRollup must be a list, got {type(rollup).__name__}")
    ci_pass = 0
    ci_fail = 0
    ci_pend = 0
    pass_conclusions = {"SUCCESS", "NEUTRAL", "SKIPPED"}
    fail_conclusions = {
        "FAILURE",
        "TIMED_OUT",
        "CANCELLED",
        "ACTION_REQUIRED",
        "STARTUP_FAILURE",
        "STALE",
    }
    for check in rollup:
        if not isinstance(check, dict):
            continue
        typename = check.get("__typename")
        if typename == "StatusContext" or ("state" in check and "status" not in check):
            state = str(check.get("state") or "").upper()
            if state == "SUCCESS":
                ci_pass += 1
            elif state in {"FAILURE", "ERROR"}:
                ci_fail += 1
            else:
                ci_pend += 1
        else:
            status = str(check.get("status") or "").upper()
            conclusion = str(check.get("conclusion") or "").upper()
            if status != "COMPLETED":
                ci_pend += 1
            elif conclusion in pass_conclusions:
                ci_pass += 1
            elif conclusion in fail_conclusions:
                ci_fail += 1
            else:
                ci_pend += 1
    return ci_pass, ci_fail, ci_pend


def normalize_gh_prs(raw_data: Any) -> list[dict[str, Any]]:
    """Convert `gh pr list --json ...` output into validated PR records."""
    if not isinstance(raw_data, list):
        raise ManifestError(f"gh output must be a JSON list, got {type(raw_data).__name__}")
    converted: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_data):
        if not isinstance(item, dict):
            raise ManifestError(f"gh PR entry [{idx}]: expected object, got {type(item).__name__}")
        missing = [k for k in ("number", "title", "headRefName", "files") if k not in item]
        if missing:
            label = item.get("number", f"index {idx}")
            raise ManifestError(f"gh PR {label}: missing field(s): {', '.join(missing)}")
        files_raw = item["files"]
        if not isinstance(files_raw, list):
            raise ManifestError(f"gh PR {item['number']}: 'files' must be a list")
        files: list[Any] = []
        for f_entry in files_raw:
            if isinstance(f_entry, dict) and "path" in f_entry:
                files.append(f_entry["path"])
            elif isinstance(f_entry, str):
                files.append(f_entry)
            else:
                raise ManifestError(f"gh PR {item['number']}: invalid file entry {f_entry!r}")
        ci_pass, ci_fail, ci_pend = _parse_gh_rollup(item.get("statusCheckRollup"))
        mergeable = item.get("mergeable")
        if mergeable is None or (isinstance(mergeable, str) and not mergeable.strip()):
            mergeable_str = "UNKNOWN"
        else:
            mergeable_str = mergeable
        converted.append(
            {
                "number": item["number"],
                "title": item["title"],
                "head_ref": item["headRefName"],
                "files": files,
                "ci_pass": ci_pass,
                "ci_fail": ci_fail,
                "ci_pend": ci_pend,
                "mergeable": mergeable_str,
            }
        )
    return validate_pr_records(converted)


def load_json_bytes(raw: bytes, source: str) -> Any:
    """Decode strict UTF-8 bytes and parse JSON."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ManifestError(f"{source}: invalid UTF-8 input ({exc})") from exc
    try:
        return json.loads(text, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        raise ManifestError(f"{source}: malformed JSON ({exc.msg} at line {exc.lineno} col {exc.colno})") from exc
    except ValueError as exc:
        raise ManifestError(f"{source}: malformed JSON ({exc})") from exc


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON constant {token!r}")


def load_from_input(path: str) -> list[dict[str, Any]]:
    """Read, strictly decode as UTF-8, parse, and validate PR records from a file or stdin ('-')."""
    if path == "-":
        try:
            raw = sys.stdin.buffer.read()
        except OSError as exc:
            raise ManifestError(f"stdin: failed to read input ({exc})") from exc
        data = load_json_bytes(raw, "stdin")
    else:
        file_path = Path(path)
        try:
            raw = file_path.read_bytes()
        except OSError as exc:
            raise ManifestError(f"{path}: failed to read input ({exc})") from exc
        data = load_json_bytes(raw, path)
    return validate_pr_records(data)


def load_from_live_gh(
    repo: str = DEFAULT_REPO,
    limit: int = DEFAULT_GH_LIMIT,
    timeout_s: int = DEFAULT_GH_TIMEOUT_S,
) -> list[dict[str, Any]]:
    """Fetch open PR metadata via `gh` CLI and normalize into validated PR records."""
    if not _is_strict_int(limit) or limit <= 0:
        raise ManifestError(f"--limit must be a positive integer, got {limit!r}")
    cmd = [
        "gh",
        "pr",
        "list",
        "-R",
        repo,
        "--state",
        "open",
        "--limit",
        str(limit),
        "--json",
        "number,title,headRefName,files,statusCheckRollup,mergeable",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout_s, check=False)
    except FileNotFoundError as exc:
        raise ManifestError("gh CLI not found in PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise ManifestError(f"gh CLI timed out after {timeout_s}s") from exc
    except OSError as exc:
        raise ManifestError(f"gh CLI execution failed ({exc})") from exc

    if proc.returncode != 0:
        stderr_text = proc.stderr.decode("utf-8", errors="replace").strip()
        detail = f": {stderr_text}" if stderr_text else ""
        raise ManifestError(f"gh CLI exited with code {proc.returncode}{detail}")

    data = load_json_bytes(proc.stdout, "gh stdout")
    return normalize_gh_prs(data)


def filter_eligible(
    records: list[dict[str, Any]],
    require_all_green: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split PR records into (eligible, excluded_with_reasons)."""
    eligible: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for rec in sorted(records, key=lambda r: r["number"]):
        reasons: list[str] = []
        if rec["ci_fail"] != 0:
            reasons.append(f"ci_fail={rec['ci_fail']}")
        if rec["mergeable"] == "CONFLICTING":
            reasons.append("mergeable=CONFLICTING")
        if require_all_green and rec["ci_pend"] != 0:
            reasons.append(f"ci_pend={rec['ci_pend']}")
        if reasons:
            item = dict(rec)
            item["reasons"] = reasons
            excluded.append(item)
        else:
            eligible.append(dict(rec))
    return eligible, excluded


def build_conflict_graph(
    prs: list[dict[str, Any]],
) -> tuple[dict[int, set[int]], dict[tuple[int, int], list[str]]]:
    """Build exact file-overlap conflict adjacency and edge->shared_files map."""
    by_file: dict[str, list[int]] = defaultdict(list)
    adj: dict[int, set[int]] = {pr["number"]: set() for pr in prs}
    for pr in prs:
        num = pr["number"]
        for path in pr["files"]:
            by_file[path].append(num)

    shared: dict[tuple[int, int], set[str]] = defaultdict(set)
    for path, owners in by_file.items():
        if len(owners) < 2:
            continue
        sorted_owners = sorted(owners)
        for i in range(len(sorted_owners)):
            u = sorted_owners[i]
            for j in range(i + 1, len(sorted_owners)):
                v = sorted_owners[j]
                adj[u].add(v)
                adj[v].add(u)
                shared[(u, v)].add(path)

    edge_files = {edge: sorted(paths) for edge, paths in sorted(shared.items())}
    return adj, edge_files


def partition_waves_welsh_powell(
    prs: list[dict[str, Any]],
    adj: dict[int, set[int]],
) -> list[list[int]]:
    """Partition PR numbers into conflict-free waves using deterministic Welsh-Powell coloring.

    Vertices are ordered by descending degree, tie-breaking by PR number ascending.
    Each wave greedily collects all remaining uncolored PRs that have no conflict edge
    to any PR already in that wave. PR numbers within each wave are sorted ascending.
    """
    ordered = sorted((pr["number"] for pr in prs), key=lambda n: (-len(adj.get(n, set())), n))
    remaining = ordered
    waves: list[list[int]] = []
    while remaining:
        wave: list[int] = []
        wave_set: set[int] = set()
        next_remaining: list[int] = []
        for num in remaining:
            if not (adj.get(num, set()) & wave_set):
                wave.append(num)
                wave_set.add(num)
            else:
                next_remaining.append(num)
        waves.append(sorted(wave))
        remaining = next_remaining
    return waves


def verify_wave_invariants(
    prs_by_num: dict[int, dict[str, Any]],
    waves: list[list[int]],
) -> None:
    """Assert zero file overlap within every wave and exact partition coverage."""
    seen_prs: list[int] = []
    for wave_idx, wave in enumerate(waves, start=1):
        file_owner: dict[str, int] = {}
        for num in wave:
            if num not in prs_by_num:
                raise ManifestError(f"Internal error: wave {wave_idx} references unknown PR #{num}")
            seen_prs.append(num)
            for path in prs_by_num[num]["files"]:
                if path in file_owner:
                    raise ManifestError(
                        f"Internal error: wave {wave_idx} file overlap on {path!r} "
                        f"between PR #{file_owner[path]} and PR #{num}"
                    )
                file_owner[path] = num
    expected = sorted(prs_by_num.keys())
    if sorted(seen_prs) != expected:
        raise ManifestError(
            f"Internal error: wave partition mismatch (got {sorted(seen_prs)}, expected {expected})"
        )


def build_manifest(
    records: list[dict[str, Any]],
    *,
    require_all_green: bool = False,
    source: str = "input",
) -> dict[str, Any]:
    """Build the full conflict-free wave and x17 soak manifest dict."""
    eligible, excluded = filter_eligible(records, require_all_green=require_all_green)
    adj, edge_files = build_conflict_graph(eligible)
    raw_waves = partition_waves_welsh_powell(eligible, adj)
    prs_by_num = {pr["number"]: pr for pr in eligible}
    verify_wave_invariants(prs_by_num, raw_waves)

    waves_out: list[dict[str, Any]] = []
    for idx, pr_nums in enumerate(raw_waves, start=1):
        wave_prs: list[dict[str, Any]] = []
        wave_lanes_set: set[str] = set()
        wave_files_count = 0
        for num in pr_nums:
            pr = dict(prs_by_num[num])
            pr["degree"] = len(adj[num])
            pr["conflicts_with"] = sorted(adj[num])
            wave_prs.append(pr)
            wave_lanes_set.update(pr["lanes"])
            wave_files_count += len(pr["files"])
        wave_lanes = [lane for lane in LANE_ORDER if lane in wave_lanes_set]
        waves_out.append(
            {
                "wave": idx,
                "pr_count": len(wave_prs),
                "file_count": wave_files_count,
                "lanes": wave_lanes,
                "soak_commands": commands_for_lanes(wave_lanes),
                "prs": wave_prs,
            }
        )

    conflicts_out = [
        {"a": a, "b": b, "files": files}
        for (a, b), files in edge_files.items()
    ]

    lane_counts: dict[str, int] = {}
    for lane in LANE_ORDER:
        count = sum(1 for pr in eligible if pr["lane"] == lane)
        if count:
            lane_counts[lane] = count

    return {
        "schema": SCHEMA,
        "source": source,
        "require_all_green": require_all_green,
        "summary": {
            "total_prs": len(records),
            "eligible_prs": len(eligible),
            "excluded_prs": len(excluded),
            "wave_count": len(waves_out),
            "conflict_edges": len(conflicts_out),
            "lanes": lane_counts,
        },
        "waves": waves_out,
        "conflicts": conflicts_out,
        "excluded": excluded,
    }


def render_markdown(manifest: dict[str, Any]) -> str:
    """Render the manifest as Markdown with escaped special chars in PR titles."""
    s = manifest["summary"]
    lines: list[str] = [
        "# x17 Conflict-Free Merge Micro-Train & Soak Manifest",
        "",
        f"- **Schema:** {_markdown_code_span(manifest['schema'])}",
        f"- **Source:** {_markdown_code_span(manifest['source'])}",
        f"- **Require all green (`ci_pend == 0`):** `{str(manifest['require_all_green']).lower()}`",
        (
            f"- **Totals:** {s['total_prs']} PR(s) | {s['eligible_prs']} eligible | "
            f"{s['excluded_prs']} excluded | {s['wave_count']} wave(s) | "
            f"{s['conflict_edges']} conflict edge(s)"
        ),
        "",
    ]

    if not manifest["waves"]:
        lines.append("_No eligible PRs to schedule._")
        lines.append("")
    else:
        for wave in manifest["waves"]:
            lanes_label = ", ".join(f"`{lane}`" for lane in wave["lanes"])
            lines.append(
                f"## Wave {wave['wave']} ({wave['pr_count']} PR(s), "
                f"{wave['file_count']} file(s), lanes: {lanes_label})"
            )
            lines.append("")
            lines.append("| PR | Title | Head Ref | Lane | Files | CI (P/F/Pend) | Degree |")
            lines.append("| ---: | --- | --- | --- | ---: | --- | ---: |")
            for pr in wave["prs"]:
                safe_title = escape_markdown(pr["title"])
                safe_ref = escape_markdown(pr["head_ref"])
                ci_text = f"{pr['ci_pass']}/{pr['ci_fail']}/{pr['ci_pend']}"
                lines.append(
                    f"| #{pr['number']} | {safe_title} | {safe_ref} | "
                    f"`{pr['lane']}` | {len(pr['files'])} | {ci_text} | {pr['degree']} |"
                )
            lines.append("")
            lines.append("**x17 Soak / Smoke Commands:**")
            lines.append("")
            for cmd in wave["soak_commands"]:
                lines.append(f"- `{cmd}`")
            lines.append("")

    if manifest["excluded"]:
        lines.append("## Excluded PRs")
        lines.append("")
        lines.append("| PR | Title | Mergeable | CI (P/F/Pend) | Reasons |")
        lines.append("| ---: | --- | --- | --- | --- |")
        for pr in manifest["excluded"]:
            safe_title = escape_markdown(pr["title"])
            safe_mergeable = escape_markdown(str(pr["mergeable"]))
            ci_text = f"{pr['ci_pass']}/{pr['ci_fail']}/{pr['ci_pend']}"
            reasons = escape_markdown(", ".join(pr["reasons"]))
            lines.append(
                f"| #{pr['number']} | {safe_title} | {safe_mergeable} | {ci_text} | {reasons} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="x17_soak_manifest.py",
        description="Compute conflict-free merge micro-trains and x17 hardware soak manifests.",
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--input",
        metavar="JSON",
        help="Path to JSON file containing PR metadata list (use '-' for stdin).",
    )
    src.add_argument(
        "--live-gh",
        action="store_true",
        help="Fetch open PR metadata live via the GitHub `gh` CLI.",
    )
    parser.add_argument(
        "--repo",
        default=DEFAULT_REPO,
        help=f"GitHub repository for --live-gh (default: {DEFAULT_REPO}).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_GH_LIMIT,
        help=f"Maximum PRs to fetch with --live-gh (default: {DEFAULT_GH_LIMIT}).",
    )
    parser.add_argument(
        "--require-all-green",
        action="store_true",
        help="Exclude PRs with pending CI checks (require ci_pend == 0).",
    )
    parser.add_argument(
        "--format",
        choices=("json", "markdown"),
        default="json",
        dest="out_format",
        help="Output format (default: json).",
    )
    parser.add_argument(
        "--output",
        metavar="PATH",
        help="Write output to PATH instead of stdout.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.live_gh:
            records = load_from_live_gh(repo=args.repo, limit=args.limit)
            source = f"live-gh:{args.repo}"
        else:
            records = load_from_input(args.input)
            source = args.input

        manifest = build_manifest(
            records,
            require_all_green=args.require_all_green,
            source=source,
        )

        if args.out_format == "markdown":
            rendered = render_markdown(manifest)
        else:
            rendered = json.dumps(manifest, indent=2, sort_keys=False) + "\n"

        if args.output is not None:
            if not args.output.strip():
                raise ManifestError("--output path must not be empty or whitespace")
            out_path = Path(args.output)
            try:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(rendered, encoding="utf-8")
            except OSError as exc:
                raise ManifestError(f"{args.output}: failed to write output ({exc})") from exc
        else:
            sys.stdout.write(rendered)
    except ManifestError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
