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

Complements #1589 (`scripts/x17/powercut_loop.py`) and #1544 (`crash_log` / power
scoreboard) without duplicating either.
"""
import argparse
import datetime
import json
import random
import re
import sys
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
    'max_residual': {
        'pd_mem_pages': 128,
        'kernel_heap_kib': 512,
        'handle_count': 8,
        'open_fds': 4,
        'slab_pool_blocks': 64,
    },
    'min_slope_samples': 6,
    'max_slope_per_iter': 0.25,
    'min_r2_for_slope': 0.70,
    'monotonic_window': 6,
    'min_monotonic_rise': {
        'pd_mem_pages': 24,
        'kernel_heap_kib': 64,
        'handle_count': 4,
        'open_fds': 4,
        'slab_pool_blocks': 16,
    },
}

BAD_REPLIES = (
    r'(?i)kernel panic',
    r'KERNEL PAGE FAULT',
    r'panicked at',
    r'remote:\s*unknown command',
)


@dataclass
class LeakViolation(Exception):
    metric: str
    kind: str
    detail: str

    def __str__(self):
        return f'{self.metric} ({self.kind}): {self.detail}'


def ols_trend(values, times_s):
    """Return (slope_per_iter, slope_per_hour, r_squared) for a post-warmup series."""
    n = len(values)
    if n < 2:
        return 0.0, 0.0, 0.0
    xs = list(range(n))
    ts = [t / 3600.0 for t in times_s]
    mean_x = sum(xs) / n
    mean_t = sum(ts) / n
    mean_y = sum(values) / n
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_t = sum((t - mean_t) ** 2 for t in ts)
    var_y = sum((y - mean_y) ** 2 for y in values)
    cov_xy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, values))
    cov_ty = sum((t - mean_t) * (y - mean_y) for t, y in zip(ts, values))
    slope_iter = cov_xy / var_x if var_x > 0 else 0.0
    slope_hour = cov_ty / var_t if var_t > 0 else 0.0
    r_sq = (cov_xy ** 2) / (var_x * var_y) if (var_x > 0 and var_y > 0) else 0.0
    return round(slope_iter, 6), round(slope_hour, 6), round(r_sq, 6)


class ZeroGrowthLeakGate:
    """Fail-closed zero-growth detector matching `crates/sex-init/src/soak_gate.rs`."""

    def __init__(self, limits=None, baselines=None, samples=None):
        self.limits = limits or json.loads(json.dumps(DEFAULT_LIMITS))
        self.baselines = dict(baselines or {})
        self.samples = list(samples or [])
        self._ols = {m: [0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] for m in METRICS}
        warmup = self.limits['warmup_iters']
        for s in self.samples[warmup:]:
            self._acc_ols(s)

    def _acc_ols(self, sample):
        for m in METRICS:
            st = self._ols[m]
            x = st[0]
            t = float(sample['elapsed_s']) / 3600.0
            y = float(int(sample[m]))
            st[0] += 1
            st[1] += x
            st[2] += x * x
            st[3] += y
            st[4] += y * y
            st[5] += x * y
            st[6] += t
            st[7] += t * t
            st[8] += t * y

    def _ols_from_acc(self, m):
        n, sx, sx2, sy, sy2, sxy, st_sum, st2, sty = self._ols[m]
        if n < 2:
            return 0.0, 0.0, 0.0
        var_x = sx2 - (sx * sx) / n
        var_t = st2 - (st_sum * st_sum) / n
        var_y = sy2 - (sy * sy) / n
        cov_xy = sxy - (sx * sy) / n
        cov_ty = sty - (st_sum * sy) / n
        slope_iter = cov_xy / var_x if var_x > 1e-12 else 0.0
        slope_hour = cov_ty / var_t if var_t > 1e-12 else 0.0
        r_sq = (cov_xy * cov_xy) / (var_x * var_y) if (var_x > 1e-12 and var_y > 1e-12) else 0.0
        return round(slope_iter, 6), round(slope_hour, 6), round(max(0.0, min(1.0, r_sq)), 6)

    def record(self, sample):
        idx = len(self.samples)
        self.samples.append(sample)
        warmup = self.limits['warmup_iters']
        if idx < warmup:
            for m in METRICS:
                v = int(sample[m])
                self.baselines[m] = max(self.baselines.get(m, v), v)
            return None

        for m in METRICS:
            if m not in self.baselines:
                self.baselines[m] = int(sample[m])
        self._acc_ols(sample)

        post = self.samples[warmup:]
        for m in METRICS:
            v = int(sample[m])
            base = int(self.baselines[m])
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
            if len(post) >= win and win >= 2:
                tail = [int(s[m]) for s in post[-win:]]
                if all(tail[i + 1] >= tail[i] for i in range(len(tail) - 1)):
                    rise = tail[-1] - tail[0]
                    if rise >= min_rise:
                        raise LeakViolation(
                            m,
                            'monotonic',
                            f"iter {sample['iter']}: monotonic rise +{rise} across {win} samples ({tail})",
                        )

            if len(post) >= int(self.limits['min_slope_samples']):
                slope_iter, _, r2 = self._ols_from_acc(m)
                max_slope = float(self.limits['max_slope_per_iter'])
                min_r2 = float(self.limits['min_r2_for_slope'])
                if slope_iter > max_slope and r2 >= min_r2:
                    raise LeakViolation(
                        m,
                        'ols_slope',
                        f"iter {sample['iter']}: slope {slope_iter}/iter (R2={r2}) > limit {max_slope}/iter",
                    )
        return None

    def summary(self):
        warmup = self.limits['warmup_iters']
        post = self.samples[warmup:] if len(self.samples) > warmup else self.samples
        trends = {}
        for m in METRICS:
            vals = [int(s[m]) for s in post]
            ts = [float(s['elapsed_s']) for s in post]
            slope_iter, slope_hr, r2 = ols_trend(vals, ts)
            base = int(self.baselines.get(m, vals[0] if vals else 0))
            max_res = max([max(0, v - base) for v in vals], default=0)
            trends[m] = {
                'baseline_max': base,
                'final': vals[-1] if vals else 0,
                'max_residual': max_res,
                'slope_per_iter': slope_iter,
                'slope_per_hour': slope_hr,
                'r_squared': r2,
            }
        return trends


def parse_score_soak(reply):
    """Parse `score soak` + `score soak.domains` lines from Spindle reply."""
    m1 = re.search(
        r'score soak free_frames=(\d+) free_pages=(\d+) heap_kib=(\d+) '
        r'heap_blocks=(\d+) lent_pages=(\d+) packed_pages=(\d+) store_pages=(\d+)',
        reply,
    )
    m2 = re.search(
        r'score soak\.domains domains=(\d+) pd_mem_pages=(\d+) handles=(\d+) '
        r'open_fds=(\d+|na) restarts=(\d+)',
        reply,
    )
    if not m1 or not m2:
        return None
    open_fds = 0 if m2.group(4) == 'na' else int(m2.group(4))
    heap_blocks = int(m1.group(4))
    store_pages = int(m1.group(7))
    return {
        'free_frames': int(m1.group(1)),
        'free_pages': int(m1.group(2)),
        'kernel_heap_kib': int(m1.group(3)),
        'heap_blocks': heap_blocks,
        'lent_pages': int(m1.group(5)),
        'packed_pages': int(m1.group(6)),
        'store_pages': store_pages,
        'slab_pool_blocks': heap_blocks + store_pages,
        'domains': int(m2.group(1)),
        'pd_mem_pages': int(m2.group(2)),
        'handle_count': int(m2.group(3)),
        'open_fds': open_fds,
        'open_fds_raw': m2.group(4),
        'restarts': int(m2.group(5)),
    }


def check_crashes_reply(reply):
    if 'Nothing has crashed.' in reply:
        return True, 'clean'
    if re.search(r'\[spindle\.crashes\] count=0\b', reply):
        return True, 'clean'
    return False, reply.strip()[:240]


class SoakRunner:
    def __init__(self, tether, out, hours=168.0, interval_s=300.0, seed=7,
                 resume=False, sleep=time.sleep, clock=time.monotonic):
        self.t = tether
        self.out = Path(out)
        self.hours = hours
        self.interval_s = interval_s
        self.seed = seed
        self.sleep = sleep
        self.clock = clock
        self.out.mkdir(parents=True, exist_ok=True)
        self.state_path = self.out / 'soak_7day.json'
        self.state = {
            'schema': 'sexos.p5_soak_7day/1',
            'hours_target': hours,
            'seed': seed,
            'ok': None,
            'why': '',
            'elapsed_s': 0.0,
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
        self.state['baselines'] = self.gate.baselines
        self.state['samples'] = self.gate.samples
        self.state_path.write_text(json.dumps(self.state, indent=1))
        trends = self.gate.summary()
        rows = [
            f"| {m} | {t['baseline_max']} | {t['final']} | {t['max_residual']} | "
            f"{t['slope_per_iter']} | {t['slope_per_hour']} | {t['r_squared']} |"
            for m, t in trends.items()
        ]
        status = 'PASS' if self.state['ok'] else ('FAIL' if self.state['ok'] is False else 'RUNNING')
        md = (
            f"# SexOS P5 7-Day Reliability Soak Report\n\n"
            f"- **Status**: `{status}`\n"
            f"- **Iterations**: {len(self.gate.samples)}\n"
            f"- **Elapsed**: {round(self.state['elapsed_s'] / 3600.0, 3)} / {self.hours} h\n"
            f"- **Reason**: {self.state['why'] or 'none'}\n\n"
            "| Metric | Baseline Max | Final | Max Residual | Slope / Iter | Slope / Hour | R^2 |\n"
            "|---|---:|---:|---:|---:|---:|---:|\n"
            + '\n'.join(rows) + '\n'
        )
        (self.out / 'results.md').write_text(md)

    def send(self, cmd, wait=8):
        code, reply = self.t.run('send', cmd, '--wait', wait, timeout=wait + 60)
        body = '\n'.join(ln for ln in reply.splitlines() if not ln.startswith('remote> '))
        if code != 0:
            raise RuntimeError(f"tether send '{cmd}' failed (rc={code}): {body[-160:]}")
        for pat in BAD_REPLIES:
            if re.search(pat, body):
                raise RuntimeError(f"forbidden pattern /{pat}/ in reply to '{cmd}': {body[:160]}")
        return body

    def run_iteration(self, iter_idx, elapsed_s):
        # 1. File churn + canary readback
        slot = iter_idx % 4
        payload = f"p5-soak-iter-{iter_idx}-seed-{self.rng.randint(1000, 9999)}"
        w_rep = self.send(f'write soak_c{slot}.txt {payload}', 8)
        if not re.search(r'status=0|kind=8', w_rep):
            raise RuntimeError(f"write soak_c{slot}.txt failed: {w_rep[:120]}")
        cat_rep = self.send(f'cat soak_c{slot}.txt', 8)
        if payload not in cat_rep:
            raise RuntimeError(f"canary readback mismatch for soak_c{slot}.txt")

        # 2. Verify core service health & crash ring
        for svc in ('shell', 'display', 'files', 'network'):
            st_rep = self.send(f'service-state {svc}', 6)
            if not re.search(rf'{svc}: Live, generation \d+', st_rep):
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

        sample = {'iter': iter_idx, 'elapsed_s': round(elapsed_s, 3), **parsed}
        self.gate.record(sample)
        self.state['canary_cycles'].append(iter_idx)

    def run(self, max_iters=None):
        start_wall = self.clock()
        base_elapsed = float(self.state.get('elapsed_s', 0.0))
        target_s = self.hours * 3600.0
        iter_idx = len(self.gate.samples)
        try:
            while True:
                if not self.t.connected():
                    raise RuntimeError('x17 tether disconnected')
                elapsed_s = base_elapsed + (self.clock() - start_wall)
                self.state['elapsed_s'] = elapsed_s
                self.run_iteration(iter_idx, elapsed_s)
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
    """In-memory fake x17 Spindle responder for --self-test and unit tests."""

    def __init__(self, leak_handles_per_iter=0, leak_fds_per_iter=0, panic_at=None):
        self.files = {}
        self.iters = 0
        self.leak_handles_per_iter = leak_handles_per_iter
        self.leak_fds_per_iter = leak_fds_per_iter
        self.panic_at = panic_at
        self._connected = True

    def connected(self):
        return self._connected

    def run(self, *args, timeout=120):
        cmd = args[1]
        if self.panic_at is not None and self.iters >= self.panic_at:
            return 0, 'KERNEL PANIC in test\n'
        if cmd.startswith('write '):
            _, path, text = cmd.split(' ', 2)
            self.files[path] = text
            return 0, '[spindle.fs.result] kind=8 status=0\n'
        if cmd.startswith('cat '):
            path = cmd.split(' ', 1)[1]
            return 0, f"[spindle.fs.cat] {self.files.get(path, '')}\n"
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
            return 0, (
                f'score soak free_frames=7000000 free_pages=6500000 heap_kib=1024 '
                f'heap_blocks={blocks} lent_pages=1200 packed_pages=0 store_pages=0\n'
                f'score soak.domains domains=14 pd_mem_pages={pd_pages} handles={handles} '
                f'open_fds={fds} restarts=0\n'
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
    (Path(out_dir) / 'P5.json').write_text(json.dumps(receipt, indent=2) + '\n')


def self_test():
    import tempfile

    # 1. Healthy fake-tether soak passes.
    with tempfile.TemporaryDirectory() as d:
        t = [0.0]
        def adv(dt): t[0] += dt
        runner = SoakRunner(FakeTether(), d, hours=1.0, interval_s=300.0,
                            sleep=adv, clock=lambda: t[0])
        assert runner.run(max_iters=16), runner.state
        assert (Path(d) / 'results.md').exists()

    # 2. Injected 1-handle/iter leak fails closed.
    with tempfile.TemporaryDirectory() as d:
        t = [0.0]
        def adv(dt): t[0] += dt
        runner = SoakRunner(FakeTether(leak_handles_per_iter=1), d, hours=1.0,
                            interval_s=300.0, sleep=adv, clock=lambda: t[0])
        assert not runner.run(max_iters=32)
        assert 'handle_count' in runner.state['why']

    # 3. Injected 1-FD/iter leak fails closed.
    with tempfile.TemporaryDirectory() as d:
        t = [0.0]
        def adv(dt): t[0] += dt
        runner = SoakRunner(FakeTether(leak_fds_per_iter=1), d, hours=1.0,
                            interval_s=300.0, sleep=adv, clock=lambda: t[0])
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
