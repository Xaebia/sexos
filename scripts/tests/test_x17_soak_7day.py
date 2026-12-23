#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for the 7-day x17 reliability soak harness (scripts/x17/soak_7day.py)."""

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
            self.assertLessEqual(abs(t['slope_per_iter']), 0.05, msg=f'{m}: {t}')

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


class TestSoakRunner(unittest.TestCase):
    def test_parse_score_soak_and_resume_continuity(self):
        reply = (
            'score soak free_frames=1000 free_pages=900 heap_kib=512 '
            'heap_blocks=200 lent_pages=80 packed_pages=4 store_pages=2\n'
            'score soak.domains domains=13 pd_mem_pages=2500 handles=98 '
            'open_fds=7 restarts=1\n'
        )
        parsed = soak_7day.parse_score_soak(reply)
        self.assertEqual(parsed['slab_pool_blocks'], 202)
        self.assertEqual(parsed['handle_count'], 98)
        self.assertEqual(parsed['open_fds'], 7)
        self.assertEqual(parsed['restarts'], 1)

        with tempfile.TemporaryDirectory() as d:
            now = [0.0]
            def adv(dt): now[0] += dt
            r1 = soak_7day.SoakRunner(
                soak_7day.FakeTether(), d, hours=10.0, interval_s=60.0,
                sleep=adv, clock=lambda: now[0],
            )
            self.assertTrue(r1.run(max_iters=6))

            r2 = soak_7day.SoakRunner(
                soak_7day.FakeTether(), d, hours=10.0, interval_s=60.0,
                resume=True, sleep=adv, clock=lambda: now[0],
            )
            self.assertTrue(r2.run(max_iters=10))
            state = json.loads((Path(d) / 'soak_7day.json').read_text())
            self.assertEqual(len(state['samples']), 10)
            self.assertTrue(state['ok'])
            soak_7day.write_receipt(d, 'test/x17-p5', Path(d) / 'soak_7day.json')
            receipt = json.loads((Path(d) / 'P5.json').read_text())
            self.assertEqual(receipt['schema'], 'sexos.x17_proof/1')
            self.assertEqual(receipt['result'], 'pass')


if __name__ == '__main__':
    unittest.main()
