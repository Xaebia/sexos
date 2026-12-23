#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for the 7-day x17 reliability soak harness (scripts/x17/soak_7day.py)."""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/x17'))

import soak_7day  # noqa: E402


def sample_at(i, dt=300.0, **overrides):
    base = {
        'iter': i,
        'elapsed_s': i * dt,
        'pd_mem_pages': 4096 + (i % 3) * 4,
        'kernel_heap_kib': 1024 + (i % 3) * 8,
        'handle_count': 142 + (i % 2),
        'open_fds': 12 + (i % 2),
        'slab_pool_blocks': 320 + (i % 3) * 2,
    }
    base.update(overrides)
    return base


class TestZeroGrowthLeakGate(unittest.TestCase):
    def test_168h_virtual_clock_soak_passes_zero_growth(self):
        gate = soak_7day.ZeroGrowthLeakGate()
        # 2016 * 300s = 604800s = 168 hours
        for i in range(2017):
            gate.record(sample_at(i, dt=300.0))
        trends = gate.summary()
        for m, t in trends.items():
            self.assertLessEqual(abs(t['slope_per_iter']), 0.01, msg=f'{m}: {t}')

    def test_injected_1_handle_per_iter_leak_fails_closed(self):
        gate = soak_7day.ZeroGrowthLeakGate()
        with self.assertRaises(soak_7day.LeakViolation) as ctx:
            for i in range(32):
                extra = max(0, i - gate.limits['warmup_iters'] + 1)
                gate.record(sample_at(i, handle_count=142 + extra))
        self.assertEqual(ctx.exception.metric, 'handle_count')

    def test_injected_1_fd_per_iter_leak_fails_closed(self):
        gate = soak_7day.ZeroGrowthLeakGate()
        with self.assertRaises(soak_7day.LeakViolation) as ctx:
            for i in range(32):
                extra = max(0, i - gate.limits['warmup_iters'] + 1)
                gate.record(sample_at(i, open_fds=12 + extra))
        self.assertEqual(ctx.exception.metric, 'open_fds')

    def test_injected_pd_mem_and_slab_leaks_fail_closed(self):
        for metric, step in (('pd_mem_pages', 20), ('kernel_heap_kib', 64), ('slab_pool_blocks', 12)):
            gate = soak_7day.ZeroGrowthLeakGate()
            with self.assertRaises(soak_7day.LeakViolation) as ctx:
                for i in range(40):
                    extra = max(0, i - gate.limits['warmup_iters'] + 1) * step
                    s = sample_at(i)
                    s[metric] += extra
                    gate.record(s)
            self.assertEqual(ctx.exception.metric, metric)

    def test_slow_drip_sawtooth_and_warmup_spike_caught(self):
        # 1. Slow drip: +1 page every 20 iterations (0.05/iter)
        gate = soak_7day.ZeroGrowthLeakGate()
        with self.assertRaises(soak_7day.LeakViolation):
            for i in range(240):
                extra = (i - 4) // 20 if i >= 4 else 0
                gate.record(sample_at(i, pd_mem_pages=4096 + (i % 3) * 4 + extra))

        # 2. Sawtooth climb: (+8, 0) oscillation + 2/iter drift
        gate2 = soak_7day.ZeroGrowthLeakGate()
        with self.assertRaises(soak_7day.LeakViolation):
            for i in range(80):
                extra = ((i - 4) * 2 + (8 if (i - 4) % 2 else 0)) if i >= 4 else 0
                gate2.record(sample_at(i, pd_mem_pages=4096 + extra))

        # 3. Warmup spike must not mask post-warmup leak
        gate3 = soak_7day.ZeroGrowthLeakGate()
        with self.assertRaises(soak_7day.LeakViolation) as ctx:
            for i in range(24):
                s = sample_at(i)
                if i == 1:
                    s['handle_count'] += 500
                if i >= 4:
                    s['handle_count'] += i - 3
                gate3.record(s)
        self.assertEqual(ctx.exception.metric, 'handle_count')

    def test_constant_series_and_degenerate_thresholds(self):
        gate = soak_7day.ZeroGrowthLeakGate()
        for i in range(64):
            gate.record({
                'iter': i,
                'elapsed_s': i * 300.0,
                'pd_mem_pages': 4096,
                'kernel_heap_kib': 1024,
                'handle_count': 142,
                'open_fds': 12,
                'slab_pool_blocks': 320,
            })
        for t in gate.summary().values():
            self.assertEqual(t['slope_per_iter'], 0.0)
            self.assertEqual(t['r_squared'], 0.0)

        bad_limits = copy.deepcopy(soak_7day.DEFAULT_LIMITS)
        bad_limits['max_slope_per_iter'] = float('nan')
        bad_gate = soak_7day.ZeroGrowthLeakGate(limits=bad_limits)
        with self.assertRaises(soak_7day.LeakViolation) as ctx:
            bad_gate.record(sample_at(0))
        self.assertEqual(ctx.exception.kind, 'degenerate')


class TestSoakRunner(unittest.TestCase):
    def test_parse_score_soak_and_resume_continuity(self):
        reply = (
            'score soak free_frames=1000 free_pages=900 heap_kib=512 heap_blocks=200\n'
            'score soak.pool lent_pages=80 packed_pages=4 store_pages=2\n'
            'score soak.domains domains=13 pd_mem_pages=2500 handles=98\n'
            'score soak.io open_fds=7 restarts=1 uptime_ms=123456\n'
        )
        parsed = soak_7day.parse_score_soak(reply)
        self.assertEqual(parsed['slab_pool_blocks'], 202)
        self.assertEqual(parsed['handle_count'], 98)
        self.assertEqual(parsed['open_fds'], 7)
        self.assertEqual(parsed['restarts'], 1)
        self.assertEqual(parsed['uptime_ms'], 123456)

        with tempfile.TemporaryDirectory() as d:
            now = [0.0]
            def adv(dt): now[0] += dt
            tether = soak_7day.FakeTether()
            r1 = soak_7day.SoakRunner(
                tether, d, hours=10.0, interval_s=60.0,
                sleep=adv, clock=lambda: now[0], reconnect_wait_s=0.0,
            )
            self.assertTrue(r1.run(max_iters=6))

            r2 = soak_7day.SoakRunner(
                tether, d, hours=10.0, interval_s=60.0,
                resume=True, sleep=adv, clock=lambda: now[0], reconnect_wait_s=0.0,
            )
            self.assertTrue(r2.run(max_iters=10), r2.state)
            state = json.loads((Path(d) / 'soak_7day.json').read_text())
            self.assertEqual(len(state['samples']), 10)
            self.assertTrue(state['ok'])
            soak_7day.write_receipt(d, 'test/x17-p5', Path(d) / 'soak_7day.json')
            receipt = json.loads((Path(d) / 'P5.json').read_text())
            self.assertEqual(receipt['schema'], 'sexos.x17_proof/1')
            self.assertEqual(receipt['result'], 'pass')

    def test_transient_timeout_and_drop_recover_cleanly(self):
        with tempfile.TemporaryDirectory() as d:
            now = [0.0]
            def adv(dt): now[0] += dt
            tether = soak_7day.FakeTether(timeout_once_at=2, drop_once_at=4)
            r = soak_7day.SoakRunner(
                tether, d, hours=1.0, interval_s=60.0,
                sleep=adv, clock=lambda: now[0],
                max_transient_errors=2, reconnect_wait_s=1.0,
            )
            self.assertTrue(r.run(max_iters=8), r.state)
            self.assertEqual(len(r.gate.samples), 8)

    def test_silent_reboot_and_restart_bump_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            now = [0.0]
            def adv(dt): now[0] += dt
            r = soak_7day.SoakRunner(
                soak_7day.FakeTether(reboot_at=3), d, hours=1.0, interval_s=60.0,
                sleep=adv, clock=lambda: now[0], reconnect_wait_s=0.0,
            )
            self.assertFalse(r.run(max_iters=6))
            self.assertIn('silent reboot detected', r.state['why'])

        with tempfile.TemporaryDirectory() as d:
            now = [0.0]
            def adv(dt): now[0] += dt
            r = soak_7day.SoakRunner(
                soak_7day.FakeTether(restart_bump_at=3), d, hours=1.0, interval_s=60.0,
                sleep=adv, clock=lambda: now[0], reconnect_wait_s=0.0,
            )
            self.assertFalse(r.run(max_iters=6))
            self.assertIn('unexpected service restart', r.state['why'])


if __name__ == '__main__':
    unittest.main()
