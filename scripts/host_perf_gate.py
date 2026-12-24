#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fast, deterministic host perf-regression gate (stdlib only).

Runs built-in host micro-benchmarks (`--suite sexfs,sex-build,sex-tls`) or
evaluates pre-recorded metrics (`--from-json <path>`) against a JSON floor spec
(`--floors <path>` or conservative built-in defaults) with a configurable
regression threshold (`--max-regression-pct 25`).

Exit codes:
  0  all evaluated metrics passed (or --dry-run succeeded)
  1  usage, schema, input, or subprocess timeout error
  2  one or more metrics breached their regression floor
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

EXIT_PASS = 0
EXIT_ERROR = 1
EXIT_REGRESSION = 2

DEFAULT_MAX_REGRESSION_PCT = 25.0
DEFAULT_TIMEOUT_SEC = 30.0
BOUNDARY_EPS = 1e-12

VALID_SUITES: tuple[str, ...] = ('sexfs', 'sex-build', 'sex-tls')
VALID_DIRECTIONS: tuple[str, ...] = ('lower', 'higher')
METRIC_NAME_RE = re.compile(r'^[a-z][a-z0-9_.-]{0,127}$')

# Conservative built-in floors so clean developer/CI hosts pass while severe
# regressions are caught immediately.
DEFAULT_FLOORS: dict[str, dict[str, Any]] = {
    'sexfs.seq_write_mib_s': {
        'suite': 'sexfs',
        'direction': 'higher',
        'baseline': 50.0,
        'unit': 'mib_s',
        'description': 'Sequential temp-file write throughput',
    },
    'sexfs.seq_read_mib_s': {
        'suite': 'sexfs',
        'direction': 'higher',
        'baseline': 100.0,
        'unit': 'mib_s',
        'description': 'Sequential temp-file read throughput',
    },
    'sexfs.small_save_us': {
        'suite': 'sexfs',
        'direction': 'lower',
        'baseline': 25000.0,
        'unit': 'us',
        'description': 'Small file create, write, fsync, and rename latency',
    },
    'sex-build.hash_scan_us': {
        'suite': 'sex-build',
        'direction': 'lower',
        'baseline': 50000.0,
        'unit': 'us',
        'description': 'Deterministic SHA-256 manifest digest latency',
    },
    'sex-build.json_plan_us': {
        'suite': 'sex-build',
        'direction': 'lower',
        'baseline': 50000.0,
        'unit': 'us',
        'description': 'Build-graph JSON parse and topological sort latency',
    },
    'sex-tls.cert_der_parse_us': {
        'suite': 'sex-tls',
        'direction': 'lower',
        'baseline': 50000.0,
        'unit': 'us',
        'description': 'Deterministic DER length-value frame encode/decode latency',
    },
    'sex-tls.hmac_sha256_mib_s': {
        'suite': 'sex-tls',
        'direction': 'higher',
        'baseline': 20.0,
        'unit': 'mib_s',
        'description': 'HMAC-SHA256 record authentication throughput',
    },
}


class GateError(ValueError):
    """Raised on invalid CLI arguments, malformed JSON/schema, or timeout."""


def _validate_finite_number(
    value: Any,
    name: str,
    *,
    allow_zero: bool = False,
    allow_negative: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GateError(f'{name} must be a number (got {type(value).__name__})')
    fval = float(value)
    if not math.isfinite(fval):
        raise GateError(f'{name} must be finite (got {value!r})')
    if not allow_negative and fval < 0.0:
        raise GateError(f'{name} must not be negative (got {value!r})')
    if not allow_zero and fval == 0.0:
        raise GateError(f'{name} must be non-zero (got {value!r})')
    return fval


def _validate_metric_name(name: Any) -> str:
    if not isinstance(name, str) or not METRIC_NAME_RE.match(name):
        raise GateError(f'Invalid metric name: {name!r}')
    return name


def _validate_safe_path(raw: str, label: str) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise GateError(f'{label} path must be non-empty')
    if '\x00' in raw:
        raise GateError(f'{label} path contains NUL byte')
    if raw.startswith('-'):
        raise GateError(f'{label} path must not start with "-" (got {raw!r})')
    return Path(raw)


def parse_suites(raw: str) -> list[str]:
    if not isinstance(raw, str) or not raw.strip():
        raise GateError('--suite must be a non-empty comma-separated list')
    if raw.startswith('-'):
        raise GateError(f'--suite must not start with "-" (got {raw!r})')
    parts = [p.strip() for p in raw.split(',')]
    if any(not p for p in parts):
        raise GateError(f'--suite contains empty entry: {raw!r}')
    seen: set[str] = set()
    ordered: list[str] = []
    for p in parts:
        if p not in VALID_SUITES:
            raise GateError(
                f'Unknown suite {p!r}; valid suites: {", ".join(VALID_SUITES)}'
            )
        if p not in seen:
            seen.add(p)
            ordered.append(p)
    return ordered


def load_json_object(path: Path, label: str) -> dict[str, Any]:
    if not path.exists():
        raise GateError(f'{label} file not found: {path}')
    if not path.is_file():
        raise GateError(f'{label} path is not a file: {path}')
    try:
        text = path.read_text(encoding='utf-8')
    except OSError as exc:
        raise GateError(f'Failed reading {label} file {path}: {exc}') from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise GateError(f'Malformed JSON in {label} ({path}): {exc}') from exc
    if not isinstance(data, dict):
        raise GateError(f'{label} JSON root must be an object')
    return data


def load_floors(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {k: dict(v) for k, v in DEFAULT_FLOORS.items()}
    raw = load_json_object(path, 'floors')
    entries = raw.get('metrics') if 'metrics' in raw else raw
    if not isinstance(entries, dict) or not entries:
        raise GateError('floors JSON must contain a non-empty object of metric specs')
    floors: dict[str, dict[str, Any]] = {}
    for key, spec in entries.items():
        name = _validate_metric_name(key)
        if not isinstance(spec, dict):
            raise GateError(f'Floor spec for {name!r} must be an object')
        direction = spec.get('direction')
        if direction not in VALID_DIRECTIONS:
            raise GateError(
                f'Floor spec for {name!r} has invalid direction {direction!r} '
                f'(expected "lower" or "higher")'
            )
        baseline = _validate_finite_number(
            spec.get('baseline'),
            f'floors[{name}].baseline',
            allow_zero=False,
            allow_negative=False,
        )
        suite = spec.get('suite')
        if suite is None:
            suite = name.split('.', 1)[0] if '.' in name else 'custom'
        if not isinstance(suite, str) or not suite.strip():
            raise GateError(f'Floor spec for {name!r} has invalid suite {suite!r}')
        unit = spec.get('unit', '')
        if not isinstance(unit, str):
            raise GateError(f'Floor spec for {name!r} has invalid unit {unit!r}')
        entry: dict[str, Any] = {
            'suite': suite.strip(),
            'direction': direction,
            'baseline': baseline,
            'unit': unit,
        }
        if 'max_regression_pct' in spec and spec['max_regression_pct'] is not None:
            entry['max_regression_pct'] = _validate_finite_number(
                spec['max_regression_pct'],
                f'floors[{name}].max_regression_pct',
                allow_zero=True,
                allow_negative=False,
            )
        floors[name] = entry
    return floors


def load_measurements(path: Path) -> dict[str, float]:
    raw = load_json_object(path, 'measurements')
    entries = raw.get('metrics') if 'metrics' in raw else raw
    if not isinstance(entries, dict) or not entries:
        raise GateError('measurements JSON must contain a non-empty object of numeric metrics')
    metrics: dict[str, float] = {}
    for key, val in entries.items():
        name = _validate_metric_name(key)
        metrics[name] = _validate_finite_number(
            val,
            f'metrics[{name}]',
            allow_zero=True,
            allow_negative=False,
        )
    return metrics


def run_command_bounded(
    cmd: Sequence[str],
    timeout: float,
) -> subprocess.CompletedProcess[str]:
    """Run a command with shell=False and a strict positive timeout."""
    timeout_val = _validate_finite_number(timeout, 'timeout', allow_zero=False, allow_negative=False)
    if not cmd or not all(isinstance(arg, str) and '\x00' not in arg for arg in cmd):
        raise GateError('Command must be a non-empty sequence of strings without NUL bytes')
    if not cmd[0]:
        raise GateError('Command executable must be non-empty')
    try:
        return subprocess.run(
            list(cmd),
            shell=False,
            capture_output=True,
            text=True,
            timeout=timeout_val,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise GateError(f'Command timed out after {timeout_val:g}s: {cmd[0]}') from exc
    except OSError as exc:
        raise GateError(f'Failed to execute command {cmd[0]!r}: {exc}') from exc


def _bench_sexfs(timeout: float) -> dict[str, float]:
    deadline = time.monotonic() + timeout

    def _check_deadline() -> None:
        if time.monotonic() > deadline:
            raise GateError(f'Suite "sexfs" timed out after {timeout:g}s')

    payload = b'X' * (64 * 1024)
    chunks = 64  # 4 MiB total
    total_bytes = len(payload) * chunks
    with tempfile.TemporaryDirectory(prefix='sexos-host-perf-') as tmp:
        big = Path(tmp) / 'seq.bin'
        t0 = time.perf_counter_ns()
        with big.open('wb') as f:
            for _ in range(chunks):
                f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        write_s = max((time.perf_counter_ns() - t0) / 1e9, 1e-9)
        _check_deadline()

        t1 = time.perf_counter_ns()
        with big.open('rb') as f:
            while f.read(64 * 1024):
                pass
        read_s = max((time.perf_counter_ns() - t1) / 1e9, 1e-9)
        _check_deadline()

        small_tmp = Path(tmp) / 'small.tmp'
        small_dst = Path(tmp) / 'small.dst'
        rounds = 8
        t2 = time.perf_counter_ns()
        small_buf = b'S' * 4096
        for _ in range(rounds):
            with small_tmp.open('wb') as f:
                f.write(small_buf)
                f.flush()
                os.fsync(f.fileno())
            os.replace(small_tmp, small_dst)
            _check_deadline()
        small_us = ((time.perf_counter_ns() - t2) / 1000.0) / rounds

    return {
        'sexfs.seq_write_mib_s': round((total_bytes / (1 << 20)) / write_s, 2),
        'sexfs.seq_read_mib_s': round((total_bytes / (1 << 20)) / read_s, 2),
        'sexfs.small_save_us': round(small_us, 2),
    }


def _bench_sex_build(timeout: float) -> dict[str, float]:
    deadline = time.monotonic() + timeout
    blocks = [bytes([i & 0xFF]) * 4096 for i in range(64)]

    t0 = time.perf_counter_ns()
    h = hashlib.sha256()
    for blk in blocks:
        h.update(blk)
    _ = h.digest()
    hash_us = (time.perf_counter_ns() - t0) / 1000.0
    if time.monotonic() > deadline:
        raise GateError(f'Suite "sex-build" timed out after {timeout:g}s')

    graph = {
        'nodes': [
            {'id': f'pkg-{i}', 'deps': [f'pkg-{i - 1}'] if i > 0 else []}
            for i in range(256)
        ]
    }
    encoded = json.dumps(graph)
    t1 = time.perf_counter_ns()
    parsed = json.loads(encoded)
    deps_map = {n['id']: n['deps'] for n in parsed['nodes']}
    visited: set[str] = set()
    order: list[str] = []
    for node_id in deps_map:
        stack = [(node_id, False)]
        while stack:
            cur, done = stack.pop()
            if done:
                order.append(cur)
                continue
            if cur in visited:
                continue
            visited.add(cur)
            stack.append((cur, True))
            for dep in deps_map[cur]:
                if dep not in visited:
                    stack.append((dep, False))
    plan_us = (time.perf_counter_ns() - t1) / 1000.0
    if time.monotonic() > deadline:
        raise GateError(f'Suite "sex-build" timed out after {timeout:g}s')

    return {
        'sex-build.hash_scan_us': round(hash_us, 2),
        'sex-build.json_plan_us': round(plan_us, 2),
    }


def _bench_sex_tls(timeout: float) -> dict[str, float]:
    deadline = time.monotonic() + timeout

    # Deterministic DER-style TLV encode/decode round-trip loop.
    def encode_tlv(tag: int, body: bytes) -> bytes:
        n = len(body)
        if n < 128:
            return bytes((tag, n)) + body
        ln_bytes = n.to_bytes((n.bit_length() + 7) // 8, 'big')
        return bytes((tag, 0x80 | len(ln_bytes))) + ln_bytes + body

    inner = b''.join(encode_tlv(0x04, bytes((i & 0xFF,)) * 32) for i in range(16))
    cert = encode_tlv(0x30, inner)
    t0 = time.perf_counter_ns()
    for _ in range(128):
        pos = 0
        tag, ln = cert[pos], cert[pos + 1]
        pos += 2
        if ln & 0x80:
            cnt = ln & 0x7F
            ln = int.from_bytes(cert[pos:pos + cnt], 'big')
            pos += cnt
        end = pos + ln
        _ = (tag, end)
        while pos < end:
            sub_ln = cert[pos + 1]
            pos += 2 + sub_ln
    der_us = (time.perf_counter_ns() - t0) / 1000.0
    if time.monotonic() > deadline:
        raise GateError(f'Suite "sex-tls" timed out after {timeout:g}s')

    key = b'sexos-host-perf-gate-hmac-key-01'
    record = b'R' * 16384
    rounds = 64  # 1 MiB total
    t1 = time.perf_counter_ns()
    for _ in range(rounds):
        _ = hmac.new(key, record, hashlib.sha256).digest()
    elapsed_s = max((time.perf_counter_ns() - t1) / 1e9, 1e-9)
    if time.monotonic() > deadline:
        raise GateError(f'Suite "sex-tls" timed out after {timeout:g}s')

    mib = (len(record) * rounds) / (1 << 20)
    return {
        'sex-tls.cert_der_parse_us': round(der_us, 2),
        'sex-tls.hmac_sha256_mib_s': round(mib / elapsed_s, 2),
    }


SUITE_RUNNERS = {
    'sexfs': _bench_sexfs,
    'sex-build': _bench_sex_build,
    'sex-tls': _bench_sex_tls,
}


def evaluate(
    measured: dict[str, float],
    floors: dict[str, dict[str, Any]],
    max_regression_pct: float,
    suites: Sequence[str] | None = None,
) -> dict[str, Any]:
    max_reg = _validate_finite_number(
        max_regression_pct,
        'max_regression_pct',
        allow_zero=True,
        allow_negative=False,
    )
    allowed_suites = set(suites) if suites is not None else None
    results: list[dict[str, Any]] = []
    passed = 0
    regressed = 0
    missing = 0

    for name, spec in floors.items():
        if allowed_suites is not None and spec['suite'] not in allowed_suites:
            continue
        if name not in measured:
            missing += 1
            continue
        val = _validate_finite_number(
            measured[name],
            f'metrics[{name}]',
            allow_zero=True,
            allow_negative=False,
        )
        baseline = _validate_finite_number(
            spec['baseline'],
            f'floors[{name}].baseline',
            allow_zero=False,
            allow_negative=False,
        )
        direction = spec['direction']
        tol = spec.get('max_regression_pct', max_reg)
        if direction == 'lower':
            reg_pct = ((val - baseline) / baseline) * 100.0
            limit = baseline * (1.0 + tol / 100.0)
        else:
            reg_pct = ((baseline - val) / baseline) * 100.0
            limit = baseline * (1.0 - tol / 100.0)

        is_pass = reg_pct <= tol + BOUNDARY_EPS
        if is_pass:
            passed += 1
        else:
            regressed += 1
        results.append({
            'metric': name,
            'suite': spec['suite'],
            'direction': direction,
            'unit': spec.get('unit', ''),
            'measured': round(val, 4),
            'baseline': round(baseline, 4),
            'limit': round(limit, 4),
            'max_regression_pct': round(tol, 4),
            'regression_pct': round(reg_pct, 4),
            'status': 'pass' if is_pass else 'fail',
        })

    status = 'fail' if regressed > 0 else 'pass'
    return {
        'status': status,
        'max_regression_pct': max_reg,
        'suites': list(suites) if suites is not None else sorted({r['suite'] for r in results}),
        'summary': {
            'total': len(results),
            'passed': passed,
            'regressed': regressed,
            'missing': missing,
        },
        'results': results,
    }


def render_markdown(report: dict[str, Any]) -> str:
    status = report['status'].upper()
    s = report['summary']
    lines = [
        f'## Host Perf Gate: **{status}**',
        '',
        f'Threshold: `{report["max_regression_pct"]:g}%` max regression | '
        f'Passed: **{s["passed"]}** | Regressed: **{s["regressed"]}** | Missing: **{s["missing"]}**',
        '',
    ]
    if report['status'] == 'dry_run':
        lines.append('| Metric | Suite | Direction | Baseline | Limit |')
        lines.append('|---|---|---|---:|---:|')
        for r in report['results']:
            lines.append(
                f'| `{r["metric"]}` | `{r["suite"]}` | {r["direction"]} | '
                f'{r["baseline"]:g} {r["unit"]} | {r["limit"]:g} {r["unit"]} |'
            )
        return '\n'.join(lines) + '\n'

    lines.append('| Metric | Suite | Measured | Baseline | Limit | Delta | Status |')
    lines.append('|---|---|---:|---:|---:|---:|---|')
    for r in report['results']:
        delta = f'{r["regression_pct"]:+.2f}%'
        badge = 'PASS' if r['status'] == 'pass' else 'FAIL'
        lines.append(
            f'| `{r["metric"]}` | `{r["suite"]}` | {r["measured"]:g} {r["unit"]} | '
            f'{r["baseline"]:g} {r["unit"]} | {r["limit"]:g} {r["unit"]} | {delta} | **{badge}** |'
        )
    if not report['results']:
        lines.append('| *(no metrics evaluated)* | — | — | — | — | — | — |')
    return '\n'.join(lines) + '\n'


def render_text(report: dict[str, Any]) -> str:
    s = report['summary']
    if report['status'] == 'dry_run':
        lines = [
            f'host_perf_gate: DRY-RUN ({s["total"]} metric(s), '
            f'max_regression_pct={report["max_regression_pct"]:g}%)'
        ]
        for r in report['results']:
            lines.append(
                f'  PLAN {r["metric"]} [{r["suite"]}] {r["direction"]} '
                f'baseline={r["baseline"]:g}{r["unit"]} limit={r["limit"]:g}{r["unit"]}'
            )
        return '\n'.join(lines) + '\n'

    lines = [
        f'host_perf_gate: {report["status"].upper()} '
        f'(passed={s["passed"]}, regressed={s["regressed"]}, missing={s["missing"]}, '
        f'max_regression_pct={report["max_regression_pct"]:g}%)'
    ]
    for r in report['results']:
        tag = 'PASS' if r['status'] == 'pass' else 'FAIL'
        lines.append(
            f'  {tag} {r["metric"]}: {r["measured"]:g}{r["unit"]} vs '
            f'baseline={r["baseline"]:g}{r["unit"]} limit={r["limit"]:g}{r["unit"]} '
            f'({r["regression_pct"]:+.2f}%)'
        )
    return '\n'.join(lines) + '\n'


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='Fast deterministic host perf-regression gate (stdlib only).'
    )
    p.add_argument(
        '--suite',
        default=','.join(VALID_SUITES),
        help='Comma-separated suites to run (default: sexfs,sex-build,sex-tls).',
    )
    p.add_argument(
        '--from-json',
        default=None,
        help='Read measured metrics from a JSON file instead of running benchmarks.',
    )
    p.add_argument(
        '--floors',
        default=None,
        help='Path to JSON floor specification (default: built-in conservative floors).',
    )
    p.add_argument(
        '--max-regression-pct',
        default=str(DEFAULT_MAX_REGRESSION_PCT),
        help=f'Default maximum allowed regression percentage (default: {DEFAULT_MAX_REGRESSION_PCT:g}).',
    )
    p.add_argument(
        '--timeout',
        default=str(DEFAULT_TIMEOUT_SEC),
        help=f'Per-suite timeout in seconds (must be > 0, default: {DEFAULT_TIMEOUT_SEC:g}).',
    )
    p.add_argument(
        '--dry-run',
        action='store_true',
        help='Validate arguments and floor spec and print planned checks without running.',
    )
    fmt = p.add_mutually_exclusive_group()
    fmt.add_argument('--json', action='store_true', help='Emit JSON report on stdout.')
    fmt.add_argument(
        '--markdown',
        action='store_true',
        help='Emit GitHub-Flavored Markdown table (ready for $GITHUB_STEP_SUMMARY).',
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
        try:
            max_reg = float(args.max_regression_pct)
        except ValueError as exc:
            raise GateError(f'--max-regression-pct must be a number (got {args.max_regression_pct!r})') from exc
        max_reg = _validate_finite_number(
            max_reg, '--max-regression-pct', allow_zero=True, allow_negative=False
        )

        try:
            timeout = float(args.timeout)
        except ValueError as exc:
            raise GateError(f'--timeout must be a number (got {args.timeout!r})') from exc
        timeout = _validate_finite_number(
            timeout, '--timeout', allow_zero=False, allow_negative=False
        )

        floors_path = _validate_safe_path(args.floors, '--floors') if args.floors is not None else None
        floors = load_floors(floors_path)

        from_json_path = (
            _validate_safe_path(args.from_json, '--from-json')
            if args.from_json is not None
            else None
        )
        suites = parse_suites(args.suite) if from_json_path is None else None

        if args.dry_run:
            selected_suites = set(suites) if suites is not None else None
            planned = []
            for name, spec in floors.items():
                if selected_suites is not None and spec['suite'] not in selected_suites:
                    continue
                tol = spec.get('max_regression_pct', max_reg)
                limit = (
                    spec['baseline'] * (1.0 + tol / 100.0)
                    if spec['direction'] == 'lower'
                    else spec['baseline'] * (1.0 - tol / 100.0)
                )
                planned.append({
                    'metric': name,
                    'suite': spec['suite'],
                    'direction': spec['direction'],
                    'unit': spec.get('unit', ''),
                    'baseline': round(spec['baseline'], 4),
                    'limit': round(limit, 4),
                    'max_regression_pct': round(tol, 4),
                })
            report: dict[str, Any] = {
                'status': 'dry_run',
                'max_regression_pct': max_reg,
                'timeout_sec': timeout,
                'suites': list(suites) if suites is not None else sorted({r['suite'] for r in planned}),
                'summary': {'total': len(planned), 'passed': 0, 'regressed': 0, 'missing': 0},
                'results': planned,
            }
            if args.json:
                print(json.dumps(report, indent=2))
            elif args.markdown:
                print(render_markdown(report), end='')
            else:
                print(render_text(report), end='')
            return EXIT_PASS

        if from_json_path is not None:
            measured = load_measurements(from_json_path)
        else:
            measured = {}
            for suite_name in suites or ():
                measured.update(SUITE_RUNNERS[suite_name](timeout))

        report = evaluate(measured, floors, max_reg, suites=suites)
        report['timeout_sec'] = timeout

        if args.json:
            print(json.dumps(report, indent=2))
        elif args.markdown:
            print(render_markdown(report), end='')
        else:
            print(render_text(report), end='')

        return EXIT_PASS if report['status'] == 'pass' else EXIT_REGRESSION
    except GateError as exc:
        print(f'host_perf_gate error: {exc}', file=sys.stderr)
        return EXIT_ERROR


if __name__ == '__main__':
    sys.exit(main())
