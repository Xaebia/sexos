#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""7-Day (168h) Reliability Soak Harness & Strict Zero-Growth Leak Gate for SexOS (#1557 P5).

  soak_7day.py [--hours 168] [--interval-s 300] [--out DIR] [--resume]
  soak_7day.py --self-test

Drives a live tethered SexOS x17 R1 (via scripts/tether_host.py and Spindle) across
hours/days while enforcing fail-closed zero-growth bounds on:
  1. PD memory (`pd_mem_pages`, `lent_pages`)
  2. Kernel heap (`kernel_heap_kib`)
  3. Kernel/service capability & handle count (`handle_count` via OP_ORGAN)
  4. Open file descriptors (`open_fds` via sexfiles OP_OPEN_FD_COUNT)
  5. Kernel slab/pool counts (`slab_pool_blocks` = `heap_blocks` + `store_pages`)

Also detects silent reboots (`uptime_ms` regression) and unexpected service restarts
(`restarts` change), recovers from bounded transient Tether timeouts/drops, and writes
JSON/Markdown state atomically. Complements #1589 (`powercut_loop.py`) and #1544.
"""
import argparse
import datetime
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_checks import Tether, default_dir, default_host  # noqa: E402

METRICS = (
    'pd_mem_pages',
    'kernel_heap_kib',
    'handle_count',
    'open_fds',
    'slab_pool_blocks',
)

DEFAULT_LIMITS = {
    'warmup_iters': 4,
    'settled_window': 3,
    'max_residual': {
        'pd_mem_pages': 128,
        'kernel_heap_kib': 512,
        'handle_count': 8,
        'open_fds': 4,
        'slab_pool_blocks': 64,
    },
    'min_slope_samples': 6,
    'max_slope_per_iter': 0.25,
    'long_slope_samples': 48,
    'max_long_slope_per_iter': 0.01,
    'noisy_drip_samples': 120,
    'min_r2_for_slope': 0.70,
    'min_r2_for_noisy_drip': 0.05,
    'monotonic_window': 6,
    'min_monotonic_rise': {
        'pd_mem_pages': 24,
        'kernel_heap_kib': 64,
        'handle_count': 4,
        'open_fds': 4,
        'slab_pool_blocks': 16,
    },
    'tail_mean_window': 12,
}

BAD_REPLIES = (
    r'(?i)kernel panic',
    r'KERNEL PAGE FAULT',
    r'panicked at',
    r'remote:\s*unknown command',
)

FS_WRITE_ERRORS = (
    'The disk is busy',
    'The disk is not available',
    'Audio playback is reading',
    'Path too long',
    'Name the file',
    'not found',
    'already exists',
    'denied',
    'no space',
    'read-only',
    'too big',
    'I/O error',
    'unavailable',
    'corrupt',
    'Usage:',
)


@dataclass
class LeakViolation(Exception):
    metric: str
    kind: str
    detail: str

    def __str__(self):
        return f'{self.metric} ({self.kind}): {self.detail}'


def atomic_write_text(path: Path, text: str):
    """Write `text` to `path` atomically via same-directory temp file + fsync + replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f'.{path.name}.', suffix='.tmp')
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def _median(vals):
    s = sorted(vals)
    return s[len(s) // 2]


def validate_limits(limits):
    settled = int(limits.get('settled_window', 0))
    min_slope = int(limits.get('min_slope_samples', 0))
    long_slope = int(limits.get('long_slope_samples', 0))
    noisy_drip = int(limits.get('noisy_drip_samples', 0))
    mono_win = int(limits.get('monotonic_window', 0))
    tail_win = int(limits.get('tail_mean_window', 0))
    if settled < 1 or min_slope < 2 or long_slope < min_slope or noisy_drip < long_slope or mono_win < 2 or tail_win < 2:
        raise LeakViolation('thresholds', 'degenerate', 'invalid window sizes in limits')
    for key in ('max_slope_per_iter', 'max_long_slope_per_iter', 'min_r2_for_slope', 'min_r2_for_noisy_drip'):
        val = float(limits.get(key, float('nan')))
        if not math.isfinite(val) or val < 0.0:
            raise LeakViolation('thresholds', 'degenerate', f'{key} must be finite and >= 0')
    if float(limits['min_r2_for_slope']) > 1.0 or float(limits['min_r2_for_noisy_drip']) > 1.0:
        raise LeakViolation('thresholds', 'degenerate', 'R2 thresholds must be <= 1.0')


def welford_ols_update(st, x, t_hr, y):
    """Welford/Chan online update for `(n, mean_x, m2_x, mean_t, m2_t, mean_y, m2_y, c_xy, c_ty)`."""
    n = st[0] + 1
    dx = x - st[1]
    dt = t_hr - st[3]
    dy = y - st[5]
    mean_x = st[1] + dx / n
    mean_t = st[3] + dt / n
    mean_y = st[5] + dy / n
    dx2 = x - mean_x
    dt2 = t_hr - mean_t
    dy2 = y - mean_y
    st[0] = n
    st[1] = mean_x
    st[2] += dx * dx2
    st[3] = mean_t
    st[4] += dt * dt2
    st[5] = mean_y
    st[6] += dy * dy2
    st[7] += dx * dy2
    st[8] += dt * dy2


def welford_ols_finish(st):
    n, _, m2_x, _, m2_t, _, m2_y, c_xy, c_ty = st
    if n < 2:
        return 0.0, 0.0, 0.0
    slope_iter = c_xy / m2_x if m2_x > 1e-12 else 0.0
    slope_hour = c_ty / m2_t if m2_t > 1e-12 else 0.0
    raw_r2 = (c_xy * c_xy) / (m2_x * m2_y) if (m2_x > 1e-12 and m2_y > 1e-12) else 0.0
    r_sq = max(0.0, min(1.0, raw_r2)) if math.isfinite(raw_r2) else 0.0
    if not math.isfinite(slope_iter):
        slope_iter = 0.0
    if not math.isfinite(slope_hour):
        slope_hour = 0.0
    return round(slope_iter, 6), round(slope_hour, 6), round(r_sq, 6)


class ZeroGrowthLeakGate:
    """Fail-closed zero-growth detector matching `crates/sex-init/src/soak_gate.rs`."""

    def __init__(self, limits=None, baselines=None, samples=None):
        self.limits = limits or json.loads(json.dumps(DEFAULT_LIMITS))
        self.warmup_medians = dict(baselines or {})
        self.settled_baselines = {}
        self.samples = list(samples or [])
        self._ols = {m: [0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] for m in METRICS}
        warmup = self.limits['warmup_iters']
        settled_win = self.limits['settled_window']
        if len(self.samples) >= warmup and warmup > 0:
            for m in METRICS:
                self.warmup_medians[m] = _median([int(s[m]) for s in self.samples[:warmup]])
        post = self.samples[warmup:]
        if len(post) >= settled_win:
            for m in METRICS:
                self.settled_baselines[m] = _median([int(s[m]) for s in post[:settled_win]])
        for i, s in enumerate(post):
            welford_ols_update(self._ols[METRICS[0]], float(i), float(s['elapsed_s']) / 3600.0, float(int(s[METRICS[0]])))
            for m in METRICS[1:]:
                welford_ols_update(self._ols[m], float(i), float(s['elapsed_s']) / 3600.0, float(int(s[m])))

    def _effective_baseline(self, m, fallback):
        s = self.settled_baselines.get(m)
        w = self.warmup_medians.get(m)
        if s is not None and w is not None:
            return min(int(s), int(w))
        if s is not None:
            return int(s)
        if w is not None:
            return int(w)
        return int(fallback)

    def record(self, sample):
        validate_limits(self.limits)
        idx = len(self.samples)
        self.samples.append(sample)
        warmup = self.limits['warmup_iters']
        settled_win = self.limits['settled_window']

        if idx < warmup:
            if idx + 1 == warmup:
                for m in METRICS:
                    self.warmup_medians[m] = _median([int(s[m]) for s in self.samples[:warmup]])
            return None

        post = self.samples[warmup:]
        if len(post) == settled_win:
            for m in METRICS:
                self.settled_baselines[m] = _median([int(s[m]) for s in post[:settled_win]])
        elif not self.warmup_medians and not self.settled_baselines:
            for m in METRICS:
                self.warmup_medians[m] = int(sample[m])

        post_idx = float(len(post) - 1)
        t_hr = float(sample['elapsed_s']) / 3600.0
        for m in METRICS:
            v = int(sample[m])
            welford_ols_update(self._ols[m], post_idx, t_hr, float(v))
            base = self._effective_baseline(m, v)
            delta = max(0, v - base)
            limit = int(self.limits['max_residual'][m])
            if delta > limit:
                raise LeakViolation(
                    m,
                    'residual',
                    f"iter {sample['iter']}: residual +{delta} > limit {limit} (observed={v}, baseline={base})",
                )

            win = int(self.limits['monotonic_window'])
            min_rise_cfg = self.limits['min_monotonic_rise']
            min_rise = int(min_rise_cfg[m] if isinstance(min_rise_cfg, dict) else min_rise_cfg)
            if len(post) >= win:
                tail = [int(s[m]) for s in post[-win:]]
                if all(tail[i + 1] >= tail[i] for i in range(len(tail) - 1)):
                    rise = tail[-1] - tail[0]
                    if rise >= min_rise:
                        raise LeakViolation(
                            m,
                            'monotonic',
                            f"iter {sample['iter']}: monotonic rise +{rise} across {win} samples ({tail})",
                        )

            tail_win = int(self.limits['tail_mean_window'])
            if len(post) >= tail_win + settled_win:
                tail_vals = [int(s[m]) for s in post[-tail_win:]]
                tail_mean = sum(tail_vals) / tail_win
                drift_limit = limit * 0.5
                if tail_mean - base > drift_limit:
                    raise LeakViolation(
                        m,
                        'mean_drift',
                        f"iter {sample['iter']}: tail mean {tail_mean:.2f} drifted above baseline {base} (limit {drift_limit:.2f})",
                    )

            if len(post) >= int(self.limits['min_slope_samples']):
                slope_iter, _, r2 = welford_ols_finish(self._ols[m])
                max_slope = float(self.limits['max_slope_per_iter'])
                min_r2 = float(self.limits['min_r2_for_slope'])
                if slope_iter > max_slope and r2 >= min_r2:
                    raise LeakViolation(
                        m,
                        'ols_slope',
                        f"iter {sample['iter']}: slope {slope_iter}/iter (R2={r2}) > limit {max_slope}/iter",
                    )
                if len(post) >= int(self.limits['long_slope_samples']):
                    long_limit = float(self.limits['max_long_slope_per_iter'])
                    noisy_n = int(self.limits['noisy_drip_samples'])
                    noisy_r2 = float(self.limits['min_r2_for_noisy_drip'])
                    if slope_iter > long_limit and (r2 >= min_r2 or (len(post) >= noisy_n and r2 >= noisy_r2)):
                        raise LeakViolation(
                            m,
                            'ols_long_slope',
                            f"iter {sample['iter']}: long-window slope {slope_iter}/iter (R2={r2}) > limit {long_limit}/iter",
                        )
        return None

    def summary(self):
        warmup = self.limits['warmup_iters']
        post = self.samples[warmup:] if len(self.samples) > warmup else self.samples
        trends = {}
        for m in METRICS:
            vals = [int(s[m]) for s in post]
            slope_iter, slope_hr, r2 = welford_ols_finish(self._ols[m])
            base = self._effective_baseline(m, vals[0] if vals else 0)
            max_res = max([max(0, v - base) for v in vals], default=0)
            trends[m] = {
                'baseline': base,
                'final': vals[-1] if vals else 0,
                'max_residual': max_res,
                'slope_per_iter': slope_iter,
                'slope_per_hour': slope_hr,
                'r_squared': r2,
            }
        return trends


def parse_score_soak(reply):
    """Parse all 4 short `score soak` lines from Spindle Scrollback reply."""
    m1 = re.search(
        r'score soak free_frames=(\d+) free_pages=(\d+) heap_kib=(\d+) heap_blocks=(\d+)',
        reply,
    )
    m2 = re.search(
        r'score soak\.pool lent_pages=(\d+) packed_pages=(\d+) store_pages=(\d+)',
        reply,
    )
    m3 = re.search(
        r'score soak\.domains domains=(\d+) pd_mem_pages=(\d+) handles=(\d+)',
        reply,
    )
    m4 = re.search(
        r'score soak\.io open_fds=(\d+|na) restarts=(\d+) uptime_ms=(\d+)',
        reply,
    )
    if not (m1 and m2 and m3 and m4):
        return None
    open_fds = 0 if m4.group(1) == 'na' else int(m4.group(1))
    heap_blocks = int(m1.group(4))
    store_pages = int(m2.group(3))
    return {
        'free_frames': int(m1.group(1)),
        'free_pages': int(m1.group(2)),
        'kernel_heap_kib': int(m1.group(3)),
        'heap_blocks': heap_blocks,
        'lent_pages': int(m2.group(1)),
        'packed_pages': int(m2.group(2)),
        'store_pages': store_pages,
        'slab_pool_blocks': heap_blocks + store_pages,
        'domains': int(m3.group(1)),
        'pd_mem_pages': int(m3.group(2)),
        'handle_count': int(m3.group(3)),
        'open_fds': open_fds,
        'open_fds_raw': m4.group(1),
        'restarts': int(m4.group(2)),
        'uptime_ms': int(m4.group(3)),
    }


def check_crashes_reply(reply):
    if 'Nothing has crashed.' in reply:
        return True, 'clean'
    if re.search(r'\[spindle\.crashes\] count=0\b', reply):
        return True, 'clean'
    return False, reply.strip()[:240]


def check_write_reply(reply):
    """Spindle `write` prints nothing to Scrollback on success; any text is an error."""
    stripped = reply.strip()
    if not stripped:
        return True, ''
    for err in FS_WRITE_ERRORS:
        if err.lower() in stripped.lower():
            return False, stripped[:160]
    return False, f"unexpected write output: {stripped[:160]}"


class TransientTetherError(RuntimeError):
    """Retryable Tether timeout or brief link drop."""


class SoakRunner:
    def __init__(self, tether, out, hours=168.0, interval_s=300.0, seed=7,
                 resume=False, sleep=time.sleep, clock=time.monotonic,
                 max_transient_errors=3, reconnect_wait_s=5.0):
        self.t = tether
        self.out = Path(out)
        self.hours = hours
        self.interval_s = interval_s
        self.seed = seed
        self.sleep = sleep
        self.clock = clock
        self.max_transient_errors = max_transient_errors
        self.reconnect_wait_s = reconnect_wait_s
        self.out.mkdir(parents=True, exist_ok=True)
        self.state_path = self.out / 'soak_7day.json'
        self.state = {
            'schema': 'sexos.p5_soak_7day/1',
            'hours_target': hours,
            'seed': seed,
            'ok': None,
            'why': '',
            'elapsed_s': 0.0,
            'prev_uptime_ms': None,
            'prev_restarts': None,
            'baselines': {},
            'samples': [],
            'canary_cycles': [],
        }
        if resume and self.state_path.exists():
            prev = json.loads(self.state_path.read_text())
            self.state.update(prev)
            self.state['hours_target'] = hours
        self.gate = ZeroGrowthLeakGate(
            baselines=self.state.get('baselines'),
            samples=self.state.get('samples'),
        )
        self.rng = random.Random(seed * 1_000_003 + len(self.state['samples']))

    def save(self):
        self.state['baselines'] = self.gate.warmup_medians
        self.state['samples'] = self.gate.samples
        atomic_write_text(self.state_path, json.dumps(self.state, indent=1))
        trends = self.gate.summary()
        rows = [
            f"| {m} | {t['baseline']} | {t['final']} | {t['max_residual']} | "
            f"{t['slope_per_iter']} | {t['slope_per_hour']} | {t['r_squared']} |"
            for m, t in trends.items()
        ]
        status = 'PASS' if self.state['ok'] else ('FAIL' if self.state['ok'] is False else 'RUNNING')
        md = (
            f"# SexOS P5 7-Day Reliability Soak Report\n\n"
            f"- **Status**: `{status}`\n"
            f"- **Iterations**: {len(self.gate.samples)}\n"
            f"- **Elapsed**: {round(self.state['elapsed_s'] / 3600.0, 3)} / {self.hours} h\n"
            f"- **Last Uptime (ms)**: {self.state.get('prev_uptime_ms')}\n"
            f"- **Reason**: {self.state['why'] or 'none'}\n\n"
            "| Metric | Baseline | Final | Max Residual | Slope / Iter | Slope / Hour | R^2 |\n"
            "|---|---:|---:|---:|---:|---:|---:|\n"
            + '\n'.join(rows) + '\n'
        )
        atomic_write_text(self.out / 'results.md', md)

    def send(self, cmd, wait=8):
        try:
            code, reply = self.t.run('send', cmd, '--wait', wait, timeout=wait + 60)
        except subprocess.TimeoutExpired as exc:
            raise TransientTetherError(f"tether send '{cmd}' timed out: {exc}") from exc
        body = '\n'.join(ln for ln in reply.splitlines() if not ln.startswith('remote> '))
        if code != 0:
            raise TransientTetherError(f"tether send '{cmd}' failed (rc={code}): {body[-160:]}")
        for pat in BAD_REPLIES:
            if re.search(pat, body):
                raise RuntimeError(f"forbidden pattern /{pat}/ in reply to '{cmd}': {body[:160]}")
        return body

    def run_iteration(self, iter_idx, elapsed_s):
        # 1. File churn + canary readback (write prints nothing to Scrollback on success)
        slot = iter_idx % 4
        payload = f"p5-soak-iter-{iter_idx}-seed-{self.rng.randint(1000, 9999)}"
        w_rep = self.send(f'write soak_c{slot}.txt {payload}', 8)
        ok_write, write_err = check_write_reply(w_rep)
        if not ok_write:
            raise RuntimeError(f"write soak_c{slot}.txt failed: {write_err}")
        cat_rep = self.send(f'cat soak_c{slot}.txt', 8)
        if payload not in cat_rep:
            raise RuntimeError(f"canary readback mismatch for soak_c{slot}.txt")

        # 2. Verify core service health & crash ring
        for svc in ('shell', 'display', 'files', 'network'):
            st_rep = self.send(f'service-state {svc}', 6)
            if not re.search(rf'{svc}: Live, generation [1-9]\d*', st_rep):
                raise RuntimeError(f"service {svc} not Live: {st_rep.strip()}")
        crashes_rep = self.send('crashes', 6)
        ok_crash, crash_msg = check_crashes_reply(crashes_rep)
        if not ok_crash:
            raise RuntimeError(f"crash ring non-empty: {crash_msg}")

        # 3. Sample leak telemetry via `score soak`
        soak_rep = self.send('score soak', 8)
        parsed = parse_score_soak(soak_rep)
        if parsed is None:
            raise RuntimeError(f"unparseable score soak output: {soak_rep.strip()}")

        # 4. Silent reboot & unexpected service restart detection
        prev_up = self.state.get('prev_uptime_ms')
        if prev_up is not None and parsed['uptime_ms'] < prev_up:
            raise RuntimeError(
                f"silent reboot detected: uptime_ms regressed {prev_up} -> {parsed['uptime_ms']}"
            )
        prev_restarts = self.state.get('prev_restarts')
        if prev_restarts is not None and parsed['restarts'] != prev_restarts:
            raise RuntimeError(
                f"unexpected service restart count change: {prev_restarts} -> {parsed['restarts']}"
            )

        sample = {'iter': iter_idx, 'elapsed_s': round(elapsed_s, 3), **parsed}
        self.gate.record(sample)
        self.state['prev_uptime_ms'] = parsed['uptime_ms']
        self.state['prev_restarts'] = parsed['restarts']
        self.state['canary_cycles'].append(iter_idx)

    def run(self, max_iters=None):
        start_wall = self.clock()
        base_elapsed = float(self.state.get('elapsed_s', 0.0))
        target_s = self.hours * 3600.0
        iter_idx = len(self.gate.samples)
        transient_streak = 0
        try:
            while True:
                elapsed_s = base_elapsed + (self.clock() - start_wall)
                self.state['elapsed_s'] = elapsed_s
                try:
                    if not self.t.connected():
                        raise TransientTetherError('x17 tether disconnected')
                    self.run_iteration(iter_idx, elapsed_s)
                    transient_streak = 0
                except TransientTetherError as exc:
                    transient_streak += 1
                    if transient_streak > self.max_transient_errors:
                        raise RuntimeError(
                            f"tether did not recover after {transient_streak} transient failures: {exc}"
                        ) from exc
                    if self.reconnect_wait_s > 0:
                        self.sleep(self.reconnect_wait_s)
                    continue

                iter_idx += 1
                self.state['ok'] = True
                self.state['why'] = ''
                self.save()
                if max_iters is not None and iter_idx >= max_iters:
                    break
                if elapsed_s >= target_s:
                    break
                if self.interval_s > 0:
                    self.sleep(self.interval_s)
            return True
        except (LeakViolation, RuntimeError) as exc:
            self.state['ok'] = False
            self.state['why'] = str(exc)
            self.save()
            return False


class FakeTether:
    """In-memory fake x17 Spindle responder matching real Scrollback behavior."""

    def __init__(self, leak_handles_per_iter=0, leak_fds_per_iter=0, panic_at=None,
                 reboot_at=None, restart_bump_at=None, timeout_once_at=None, drop_once_at=None):
        self.files = {}
        self.iters = 0
        self.calls = 0
        self.leak_handles_per_iter = leak_handles_per_iter
        self.leak_fds_per_iter = leak_fds_per_iter
        self.panic_at = panic_at
        self.reboot_at = reboot_at
        self.restart_bump_at = restart_bump_at
        self.timeout_once_at = timeout_once_at
        self.drop_once_at = drop_once_at
        self._timed_out = False
        self._dropped = False

    def connected(self):
        if self.drop_once_at is not None and self.iters == self.drop_once_at and not self._dropped:
            self._dropped = True
            return False
        return True

    def run(self, *args, timeout=120):
        cmd = args[1]
        self.calls += 1
        if self.timeout_once_at is not None and self.iters == self.timeout_once_at and not self._timed_out and cmd == 'score soak':
            self._timed_out = True
            raise subprocess.TimeoutExpired(cmd='tether_host.py', timeout=timeout)
        if self.panic_at is not None and self.iters >= self.panic_at:
            return 0, 'KERNEL PANIC in test\n'
        if cmd.startswith('write '):
            _, path, text = cmd.split(' ', 2)
            self.files[path] = text
            return 0, ''
        if cmd.startswith('cat '):
            path = cmd.split(' ', 1)[1]
            return 0, f"{self.files.get(path, '')}\n"
        if cmd.startswith('service-state '):
            svc = cmd.split(' ', 1)[1]
            return 0, f'{svc}: Live, generation 1\n'
        if cmd == 'crashes':
            return 0, 'Nothing has crashed. No records from this start or earlier ones.\n'
        if cmd == 'score soak':
            i = self.iters
            self.iters += 1
            handles = 142 + (i % 3 == 1) + i * self.leak_handles_per_iter
            fds = 12 + (i % 2) + i * self.leak_fds_per_iter
            blocks = 320 + (i % 3) * 2
            pd_pages = 4096 + (i % 3) * 4
            uptime_ms = 60_000 + i * 300_000
            if self.reboot_at is not None and i >= self.reboot_at:
                uptime_ms = 5_000
            restarts = 1 if (self.restart_bump_at is not None and i >= self.restart_bump_at) else 0
            return 0, (
                f'score soak free_frames=7000000 free_pages=6500000 heap_kib=1024 heap_blocks={blocks}\n'
                f'score soak.pool lent_pages=1200 packed_pages=0 store_pages=0\n'
                f'score soak.domains domains=14 pd_mem_pages={pd_pages} handles={handles}\n'
                f'score soak.io open_fds={fds} restarts={restarts} uptime_ms={uptime_ms}\n'
            )
        return 0, ''


def write_receipt(out_dir, image_id, state_path):
    state = json.loads(Path(state_path).read_text())
    receipt = {
        'schema': 'sexos.x17_proof/1',
        'lane': 'P5',
        'result': 'pass' if state.get('ok') else 'fail',
        'image': image_id,
        'date': datetime.date.today().isoformat(),
        'summary': (
            f"{round(state.get('elapsed_s', 0.0) / 3600.0, 2)} h soak, "
            f"{len(state.get('samples', []))} iterations, zero-growth leak gate "
            f"{'pass' if state.get('ok') else 'fail'}"
        ),
        'evidence': ['soak_7day.json', 'results.md'],
    }
    atomic_write_text(Path(out_dir) / 'P5.json', json.dumps(receipt, indent=2) + '\n')


def self_test():
    # 1. Healthy fake-tether soak passes.
    with tempfile.TemporaryDirectory() as d:
        t = [0.0]
        def adv(dt): t[0] += dt
        runner = SoakRunner(FakeTether(), d, hours=1.0, interval_s=300.0,
                            sleep=adv, clock=lambda: t[0], reconnect_wait_s=0.0)
        assert runner.run(max_iters=16), runner.state
        assert (Path(d) / 'results.md').exists()

    # 2. Injected 1-handle/iter leak fails closed.
    with tempfile.TemporaryDirectory() as d:
        t = [0.0]
        def adv(dt): t[0] += dt
        runner = SoakRunner(FakeTether(leak_handles_per_iter=1), d, hours=1.0,
                            interval_s=300.0, sleep=adv, clock=lambda: t[0], reconnect_wait_s=0.0)
        assert not runner.run(max_iters=32)
        assert 'handle_count' in runner.state['why']

    # 3. Injected 1-FD/iter leak fails closed.
    with tempfile.TemporaryDirectory() as d:
        t = [0.0]
        def adv(dt): t[0] += dt
        runner = SoakRunner(FakeTether(leak_fds_per_iter=1), d, hours=1.0,
                            interval_s=300.0, sleep=adv, clock=lambda: t[0], reconnect_wait_s=0.0)
        assert not runner.run(max_iters=32)
        assert 'open_fds' in runner.state['why']

    print('soak_7day self-test: ok')


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--hours', type=float, default=168.0)
    p.add_argument('--interval-s', type=float, default=300.0)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--out', type=Path, default=Path('x17-checks/soak-7day'))
    p.add_argument('--resume', action='store_true')
    p.add_argument('--max-iters', type=int, default=None)
    p.add_argument('--image', default=None, help='Optional image ID for P5.json receipt')
    p.add_argument('--host', type=Path, default=None)
    p.add_argument('--dir', type=Path, default=None)
    p.add_argument('--self-test', action='store_true')
    a = p.parse_args()
    if a.self_test:
        return self_test()
    t = Tether(a.host or default_host(), a.dir or default_dir())
    runner = SoakRunner(t, a.out, hours=a.hours, interval_s=a.interval_s,
                        seed=a.seed, resume=a.resume)
    ok = runner.run(max_iters=a.max_iters)
    if a.image:
        write_receipt(a.out, a.image, runner.state_path)
    print((a.out / 'results.md').read_text())
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
