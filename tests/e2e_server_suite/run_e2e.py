#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Unified opaque-box E2E test runner for the SexOS Server & Cloud Suite (Tiers 1-4)."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from harness import (  # noqa: E402
    BuildPreflightError,
    WorktreeContext,
    resolve_default_worktree,
    set_global_context,
)

TIER_MODULES: dict[int, str] = {
    1: "test_tier1_features",
    2: "test_tier2_boundaries",
    3: "test_tier3_combinations",
    4: "test_tier4_scenarios",
}


def parse_tiers(raw_tiers: list[str] | None) -> list[int]:
    if not raw_tiers:
        return [1, 2, 3, 4]
    selected: list[int] = []
    for item in raw_tiers:
        for tok in item.split(","):
            t = tok.strip().lower()
            if not t:
                continue
            if t == "all":
                for k in (1, 2, 3, 4):
                    if k not in selected:
                        selected.append(k)
            elif t in ("1", "2", "3", "4"):
                val = int(t)
                if val not in selected:
                    selected.append(val)
            else:
                raise ValueError(f"Invalid tier '{tok}': expected 1, 2, 3, 4, or all")
    if not selected:
        raise ValueError("No valid tiers specified")
    return sorted(selected)


def iter_suite_tests(suite: unittest.TestSuite) -> list[unittest.TestCase]:
    out: list[unittest.TestCase] = []
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            out.extend(iter_suite_tests(item))
        else:
            out.append(item)
    return out


def infer_tier(test: unittest.TestCase) -> int:
    tier_attr = getattr(test, "TIER", None)
    if isinstance(tier_attr, int):
        return tier_attr
    mod = type(test).__module__
    for t_num, m_name in TIER_MODULES.items():
        if mod.endswith(m_name):
            return t_num
    return 0


class StructuredTestResult(unittest.TextTestResult):
    """TextTestResult that captures per-case timing, tier, and status for JSON export."""

    def __init__(self, stream: Any, descriptions: bool, verbosity: int) -> None:
        super().__init__(stream, descriptions, verbosity)
        self.cases: list[dict[str, Any]] = []
        self._starts: dict[str, float] = {}

    def startTest(self, test: unittest.TestCase) -> None:
        self._starts[test.id()] = time.monotonic()
        super().startTest(test)

    def _record(self, test: unittest.TestCase, status: str, detail: str = "") -> None:
        started = self._starts.pop(test.id(), time.monotonic())
        duration = round(max(0.0, time.monotonic() - started), 4)
        self.cases.append(
            {
                "id": test.id(),
                "tier": infer_tier(test),
                "status": status,
                "duration_secs": duration,
                "detail": detail,
            }
        )

    def addSuccess(self, test: unittest.TestCase) -> None:
        super().addSuccess(test)
        self._record(test, "passed")

    def addFailure(self, test: unittest.TestCase, err: Any) -> None:
        super().addFailure(test, err)
        self._record(test, "failed", self._exc_info_to_string(err, test))

    def addError(self, test: unittest.TestCase, err: Any) -> None:
        super().addError(test, err)
        self._record(test, "error", self._exc_info_to_string(err, test))

    def addSkip(self, test: unittest.TestCase, reason: str) -> None:
        super().addSkip(test, reason)
        self._record(test, "skipped", reason)


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".e2e_report_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=False)
            fh.write("\n")
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run SexOS Server & Cloud Suite opaque-box E2E tests (Tiers 1-4)."
    )
    parser.add_argument(
        "--tier",
        action="append",
        help="Tier(s) to run: 1, 2, 3, 4, or all (comma-separated or repeated; default: all).",
    )
    parser.add_argument(
        "--worktree",
        type=Path,
        default=None,
        help="Target SexOS git worktree (auto-detected if running inside repo; else .worktrees/feat-server-suite-integration).",
    )
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=None,
        help="Cargo target directory (defaults to <worktree>/target or CARGO_TARGET_DIR).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Write structured JSON test report atomically to this path.",
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Skip upfront `cargo build` of the 8 suite binaries.",
    )
    parser.add_argument(
        "--allow-missing-bins",
        action="store_true",
        help="Continue into test execution even if preflight binary build fails or binaries are absent.",
    )
    parser.add_argument(
        "--keep-tmp",
        action="store_true",
        help="Preserve per-test temporary workspaces after completion.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List discovered test cases per selected tier and exit 0 without building/running.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Verbose unittest output.",
    )
    return parser


def load_tier_suite(tiers: list[int]) -> unittest.TestSuite:
    loader = unittest.TestLoader()
    master = unittest.TestSuite()
    for t in tiers:
        mod_name = TIER_MODULES[t]
        mod = __import__(mod_name)
        master.addTests(loader.loadTestsFromModule(mod))
    return master


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    try:
        args = parser.parse_args(argv)
        tiers = parse_tiers(args.tier)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        suite = load_tier_suite(tiers)
    except Exception as exc:
        print(f"error: failed to import E2E test modules: {exc}", file=sys.stderr)
        return 2

    discovered = iter_suite_tests(suite)
    if args.list:
        by_tier: dict[int, list[str]] = {t: [] for t in tiers}
        for tc in discovered:
            by_tier.setdefault(infer_tier(tc), []).append(tc.id())
        for t in tiers:
            ids = by_tier.get(t, [])
            print(f"Tier {t} ({len(ids)} tests):")
            for tid in ids:
                print(f"  {tid}")
        print(f"Total discovered: {len(discovered)}")
        return 0

    worktree = args.worktree or resolve_default_worktree(Path(__file__))
    try:
        ctx = WorktreeContext.create(
            worktree=worktree,
            target_dir=args.target_dir,
            skip_build=args.skip_build,
            keep_tmp=args.keep_tmp,
            allow_missing_bins=args.allow_missing_bins,
        )
        set_global_context(ctx)
        if not args.skip_build:
            ctx.ensure_binaries_built()
    except BuildPreflightError as exc:
        print(f"preflight error: {exc}", file=sys.stderr)
        return 2

    verbosity = 2 if args.verbose else 1
    runner = unittest.TextTestRunner(
        stream=sys.stdout,
        verbosity=verbosity,
        resultclass=StructuredTestResult,
    )
    started_at = time.monotonic()
    result: StructuredTestResult = runner.run(suite)  # type: ignore[assignment]
    duration_secs = round(max(0.0, time.monotonic() - started_at), 4)

    passed = sum(1 for c in result.cases if c["status"] == "passed")
    failed = len(result.failures)
    errors = len(result.errors)
    skipped = len(result.skipped)
    total = result.testsRun

    summary = {
        "total": total,
        "passed": passed,
        "failed": failed,
        "errors": errors,
        "skipped": skipped,
        "duration_secs": duration_secs,
    }

    print(
        f"\n[e2e_server_suite] worktree={ctx.worktree} head={ctx.git_head} "
        f"tiers={tiers} total={total} passed={passed} failed={failed} errors={errors} skipped={skipped} "
        f"duration={duration_secs:.2f}s"
    )

    if args.json_out:
        report = {
            "schema_version": 1,
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "worktree": str(ctx.worktree),
            "git_head": ctx.git_head,
            "tiers_requested": tiers,
            "summary": summary,
            "cases": result.cases,
        }
        write_json_atomic(args.json_out, report)

    if failed == 0 and errors == 0 and passed > 0:
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
