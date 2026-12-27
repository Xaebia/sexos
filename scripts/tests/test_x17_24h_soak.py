#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for the 24-Hour x17 Stability Soak Harness (scripts/x17_24h_soak.py)."""
import json
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
import x17_24h_soak as soak  # noqa: E402


class TestParsers(unittest.TestCase):
    def test_parse_swatch(self):
        log = """
[swatch.handles.row] pd=12 pku=4 caps=9 pages=320
[swatch.restarts] total=0 checked=5 denied=1 errors=0 non_live=0 display=0 files=0 shell=0 bell=0 net=0 linen=denied
[swatch.handles] domains=19 total_caps=142 denim_packed=12 denim_store=4
[swatch.sample] heap_used=4100000 heap_mapped=8000000 heap_blocks=2200 heap_peak=4500000 free_frames=7000000 free_pages=612000 rows=14 row_pages=4800 denim_packed=12 denim_store=4
"""
        sw = soak.parse_swatch(log)
        self.assertEqual(sw['free_pages'], 612000)
        self.assertEqual(sw['total_caps'], 142)
        self.assertEqual(sw['denim_packed'], 12)
        self.assertEqual(sw['denim_store'], 4)
        self.assertEqual(sw['restarts'], 0)
        self.assertEqual(sw['restarts_checked'], 5)
        self.assertEqual(sw['restarts_denied'], 1)
        self.assertEqual(sw['restarts_errors'], 0)
        self.assertEqual(sw['non_live'], 0)
        self.assertEqual(sw['service_restarts']['linen'], 'denied')

    def test_parse_crashes_since(self):
        reply = """remote> crashes since 2
crashes.since cursor=2 count=4 boot=0x1234abcd matched=2 last_seq=4
crash seq=3 kind=4 pd=13 uptime_s=1200 earlier=0 msg=Network restarted (1)
crash seq=4 kind=2 pd=13 uptime_s=1201 earlier=0 msg=Network faulted: #PF at 0x1000
"""
        hdr, rows = soak.parse_crashes_since(reply)
        self.assertIsNotNone(hdr)
        self.assertEqual(hdr['cursor'], 2)
        self.assertEqual(hdr['boot'], '0x1234abcd')
        self.assertEqual(hdr['matched'], 2)
        self.assertEqual(hdr['last_seq'], 4)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]['seq'], 3)
        self.assertEqual(rows[1]['kind'], 2)

    def test_parse_power_and_df(self):
        p = soak.parse_power_sample(
            'score power mw=9200 samples=12 remaining_mwh=55000 on_battery=1\n'
            '[score.power] idle_mw=9200 rapl_mw=3500 samples=12 bright=60 dgpu=off epp=balanced\n'
            '[score.power.wifi] wifi_ps=unknown(link-only)\n'
        )
        self.assertEqual(p['idle_mw'], 9200)
        self.assertEqual(p['rapl_mw'], 3500)
        self.assertEqual(p['dgpu'], 'off')
        self.assertEqual(p['epp'], 'balanced')
        self.assertEqual(p['wifi_ps'], 'unknown(link-only)')
        self.assertEqual(soak.parse_df_free_mib('/data: 12345 MiB free'), 12345)


class TestSoakAnalyzer(unittest.TestCase):
    def test_memory_and_handle_leak_detection(self):
        a = soak.SoakAnalyzer(warmup=2, leak_pages=100, leak_handles=10, target_hours=24.0)
        a.record_round({'n': 1, 'free_pages': 50000, 'total_caps': 100, 'elapsed_s': 60, 'restarts': 0})
        a.record_round({'n': 2, 'free_pages': 50000, 'total_caps': 100, 'elapsed_s': 120, 'restarts': 0})
        r3 = {'n': 3, 'free_pages': 49950, 'total_caps': 105, 'elapsed_s': 180, 'restarts': 0}
        a.record_round(r3)
        self.assertTrue(a.check_round_health(r3)[0])

        # Handle growth breach
        r4 = {'n': 4, 'free_pages': 49950, 'total_caps': 115, 'elapsed_s': 240, 'restarts': 0}
        a.record_round(r4)
        ok, why = a.check_round_health(r4)
        self.assertFalse(ok)
        self.assertIn('capabilities/handles', why)

    def test_silent_restart_fails_immediately(self):
        a = soak.SoakAnalyzer(warmup=1)
        r1 = {'n': 1, 'free_pages': 50000, 'total_caps': 100, 'elapsed_s': 60, 'restarts': 1}
        a.record_round(r1)
        ok, why = a.check_round_health(r1)
        self.assertFalse(ok)
        self.assertIn('OP_RESTARTS', why)

    def test_missing_swatch_sample_fails_explicitly(self):
        a = soak.SoakAnalyzer(warmup=1)
        r1 = {'n': 1, 'free_pages': None, 'total_caps': 100, 'elapsed_s': 60, 'restarts': 0}
        a.record_round(r1)
        ok, why = a.check_round_health(r1)
        self.assertFalse(ok)
        self.assertIn('telemetry miss', why)

    def test_insufficient_checked_peers_fails_explicitly(self):
        a = soak.SoakAnalyzer(warmup=1)
        r1 = {'n': 1, 'free_pages': 50000, 'total_caps': 100, 'elapsed_s': 60, 'restarts': 0, 'restarts_checked': 2}
        a.record_round(r1)
        ok, why = a.check_round_health(r1)
        self.assertFalse(ok)
        self.assertIn('checked only 2 peer', why)

    def test_ols_memory_and_handle_slopes(self):
        a = soak.SoakAnalyzer(warmup=2, leak_pages=500, leak_handles=50, target_hours=24.0)
        for n in range(1, 10):
            r = {
                'n': n,
                'free_pages': 100000 - (0 if n <= 2 else (n - 2) * 20),
                'total_caps': 100 + (0 if n <= 2 else (n - 2) * 2),
                'elapsed_s': n * 1800.0,  # 0.5 hr per round
                'restarts': 0,
            }
            a.record_round(r)
        slope = a.compute_ols_slope()
        self.assertAlmostEqual(slope['slope_per_round'], -20.0, places=2)
        self.assertAlmostEqual(slope['slope_per_hour'], -40.0, places=1)
        self.assertAlmostEqual(slope['handle_slope_per_round'], 2.0, places=2)
        self.assertAlmostEqual(slope['handle_slope_per_hour'], 4.0, places=1)
        ok, why = a.check_round_health(a.rounds[-1])
        self.assertFalse(ok)
        self.assertIn('OLS regression', why)


class TestDryRunAndResume(unittest.TestCase):
    def test_http_server_and_dry_run_resume(self):
        srv, port = soak.start_http_server('127.0.0.1', 0)
        try:
            data = urllib.request.urlopen(f'http://127.0.0.1:{port}/soak/payload-3.bin', timeout=5).read()
            self.assertEqual(data, soak.deterministic_payload(3))
        finally:
            srv.shutdown()
            srv.server_close()

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'soak'
            rc1 = soak.main(['--dry-run', '--max-rounds', '3', '--warmup', '2', '--out', str(out), '--http-port', '0'])
            self.assertEqual(rc1, 0)
            rep1 = json.loads((out / 'soak-report.json').read_text())
            self.assertEqual(rep1['total_rounds'], 3)
            self.assertTrue((out / 'soak-report.md').exists())

            rc2 = soak.main(['--dry-run', '--resume', '--max-rounds', '2', '--warmup', '2', '--out', str(out), '--http-port', '0'])
            self.assertEqual(rc2, 0)
            rep2 = json.loads((out / 'soak-report.json').read_text())
            self.assertEqual(rep2['total_rounds'], 5)
            md = (out / 'soak-report.md').read_text()
            self.assertIn('SexOS Alienware x17 R1 24-Hour Stability Soak Report', md)
            self.assertIn('PASS', md)


if __name__ == '__main__':
    unittest.main()
