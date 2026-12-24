#!/usr/bin/env python3
"""Unit tests for tools/bench/x17/scores.py dwell guard and scripts/host_perf_gate.py."""
from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools' / 'bench' / 'x17'))
sys.path.insert(0, str(ROOT / 'scripts'))

import host_perf_gate as hpg  # noqa: E402
import scores  # noqa: E402


class ScoresBootMenuDwellTests(unittest.TestCase):
    def test_high_firmware_ms_sets_boot_menu_dwell_and_suppresses_boot_ms_alert(self) -> None:
        log = 'score boot firmware_ms=239296 kernel_to_desktop_ms=5200 desktop_ms=244496 tsc_mhz=2304\n'
        parsed = scores.parse_sexos(log)
        self.assertEqual(parsed['extra']['firmware_ms'], 239296)
        self.assertTrue(parsed['extra'].get('boot_menu_dwell'))

        history = [
            {'metrics': {'boot_ms': 17946, 'boot_os_ms': 5207}, 'extra': {'firmware_ms': 12739}}
        ]
        found = scores.regressions(parsed['metrics'], history, extra=parsed['extra'])
        keys = [r['key'] for r in found]
        self.assertNotIn('boot_ms', keys)
        self.assertNotIn('boot_os_ms', keys)

    def test_boot_os_ms_still_gates_at_10_pct_during_boot_menu_dwell(self) -> None:
        log = 'score boot firmware_ms=239296 kernel_to_desktop_ms=5800 desktop_ms=245096 tsc_mhz=2304\n'
        parsed = scores.parse_sexos(log)
        self.assertTrue(parsed['extra'].get('boot_menu_dwell'))

        history = [{'metrics': {'boot_ms': 17946, 'boot_os_ms': 5200}}]
        found = scores.regressions(parsed['metrics'], history, extra=parsed['extra'])
        keys = [r['key'] for r in found]
        self.assertNotIn('boot_ms', keys)
        self.assertIn('boot_os_ms', keys)
        os_alert = next(r for r in found if r['key'] == 'boot_os_ms')
        self.assertGreater(os_alert['worse_pct'], 10.0)

    def test_normal_firmware_ms_does_not_set_boot_menu_dwell(self) -> None:
        log = 'score boot firmware_ms=4100 kernel_to_desktop_ms=1900 desktop_ms=6000 tsc_mhz=2304\n'
        parsed = scores.parse_sexos(log)
        self.assertNotIn('boot_menu_dwell', parsed['extra'])

        history = [{'metrics': {'boot_ms': 4000, 'boot_os_ms': 1900}}]
        found = scores.regressions(parsed['metrics'], history, extra=parsed['extra'])
        self.assertIn('boot_ms', [r['key'] for r in found])

    def test_board_cli_notes_boot_menu_dwell_in_alerts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            sexos = scores.parse_sexos(
                'score boot firmware_ms=239296 kernel_to_desktop_ms=5200 desktop_ms=244496 tsc_mhz=2304\n'
            )
            sexos.update(when='2026-12-24', image='test/x17-900')
            (d / 's.json').write_text(json.dumps(sexos))
            (d / 'h.jsonl').write_text(
                json.dumps({'metrics': {'boot_ms': 17946, 'boot_os_ms': 5200}}) + '\n'
            )
            alerts = d / 'alerts.md'
            rc = scores.main([
                'board',
                '--sexos', str(d / 's.json'),
                '--linux', str(d / 'missing-linux.json'),
                '--history', str(d / 'h.jsonl'),
                '--scoreboard', str(d / 'SCOREBOARD.md'),
                '--alerts', str(alerts),
            ])
            self.assertEqual(rc, 0)
            text = alerts.read_text()
            self.assertNotIn('Power-on to desktop', text)
            self.assertIn('boot-menu dwell', text)
            self.assertIn('None.', text)


class HostPerfGateTests(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = hpg.main(argv)
        return rc, out.getvalue(), err.getvalue()

    def test_boundary_25_pct_pass_vs_25_1_pct_fail_lower_is_better(self) -> None:
        floors = {
            'sexfs.small_save_us': {
                'suite': 'sexfs',
                'direction': 'lower',
                'baseline': 1000.0,
                'unit': 'us',
            }
        }
        pass_report = hpg.evaluate({'sexfs.small_save_us': 1250.0}, floors, 25.0)
        self.assertEqual(pass_report['status'], 'pass')
        self.assertEqual(pass_report['results'][0]['regression_pct'], 25.0)

        fail_report = hpg.evaluate({'sexfs.small_save_us': 1251.0}, floors, 25.0)
        self.assertEqual(fail_report['status'], 'fail')
        self.assertEqual(fail_report['results'][0]['regression_pct'], 25.1)

    def test_boundary_25_pct_pass_vs_25_1_pct_fail_higher_is_better(self) -> None:
        floors = {
            'sexfs.seq_read_mib_s': {
                'suite': 'sexfs',
                'direction': 'higher',
                'baseline': 1000.0,
                'unit': 'mib_s',
            }
        }
        pass_report = hpg.evaluate({'sexfs.seq_read_mib_s': 750.0}, floors, 25.0)
        self.assertEqual(pass_report['status'], 'pass')
        self.assertEqual(pass_report['results'][0]['regression_pct'], 25.0)

        fail_report = hpg.evaluate({'sexfs.seq_read_mib_s': 749.0}, floors, 25.0)
        self.assertEqual(fail_report['status'], 'fail')
        self.assertEqual(fail_report['results'][0]['regression_pct'], 25.1)

    def test_cli_from_json_exit_codes_and_output_formats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            floors_file = d / 'floors.json'
            floors_file.write_text(json.dumps({
                'metrics': {
                    'sexfs.small_save_us': {'direction': 'lower', 'baseline': 100.0, 'unit': 'us'},
                    'sexfs.seq_read_mib_s': {'direction': 'higher', 'baseline': 200.0, 'unit': 'mib_s'},
                }
            }))

            pass_metrics = d / 'pass.json'
            pass_metrics.write_text(json.dumps({
                'metrics': {'sexfs.small_save_us': 125.0, 'sexfs.seq_read_mib_s': 150.0}
            }))
            rc, out, err = self._run_cli([
                '--from-json', str(pass_metrics), '--floors', str(floors_file), '--json'
            ])
            self.assertEqual(rc, 0, err)
            data = json.loads(out)
            self.assertEqual(data['status'], 'pass')
            self.assertEqual(data['summary']['passed'], 2)

            fail_metrics = d / 'fail.json'
            fail_metrics.write_text(json.dumps({
                'metrics': {'sexfs.small_save_us': 125.1, 'sexfs.seq_read_mib_s': 150.0}
            }))
            rc, out, err = self._run_cli([
                '--from-json', str(fail_metrics), '--floors', str(floors_file), '--markdown'
            ])
            self.assertEqual(rc, 2, err)
            self.assertIn('## Host Perf Gate: **FAIL**', out)
            self.assertIn('`sexfs.small_save_us`', out)
            self.assertIn('| Metric | Suite | Measured | Baseline | Limit | Delta | Status |', out)

    def test_rejects_malformed_json_bool_negative_and_zero_floors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)

            bad_json = d / 'bad.json'
            bad_json.write_text('{not valid json')
            rc, _, err = self._run_cli(['--from-json', str(bad_json)])
            self.assertEqual(rc, 1)
            self.assertIn('Malformed JSON', err)

            bool_floor = d / 'bool_floor.json'
            bool_floor.write_text(json.dumps({
                'sexfs.small_save_us': {'direction': 'lower', 'baseline': True}
            }))
            rc, _, err = self._run_cli(['--dry-run', '--floors', str(bool_floor)])
            self.assertEqual(rc, 1)
            self.assertIn('must be a number', err)

            zero_floor = d / 'zero_floor.json'
            zero_floor.write_text(json.dumps({
                'sexfs.small_save_us': {'direction': 'lower', 'baseline': 0}
            }))
            rc, _, err = self._run_cli(['--dry-run', '--floors', str(zero_floor)])
            self.assertEqual(rc, 1)
            self.assertIn('non-zero', err)

            neg_floor = d / 'neg_floor.json'
            neg_floor.write_text(json.dumps({
                'sexfs.small_save_us': {'direction': 'lower', 'baseline': -10}
            }))
            rc, _, err = self._run_cli(['--dry-run', '--floors', str(neg_floor)])
            self.assertEqual(rc, 1)
            self.assertIn('negative', err)

            bool_metric = d / 'bool_metric.json'
            bool_metric.write_text(json.dumps({'sexfs.small_save_us': False}))
            rc, _, err = self._run_cli(['--from-json', str(bool_metric)])
            self.assertEqual(rc, 1)
            self.assertIn('must be a number', err)

    def test_rejects_flag_injection_and_invalid_suite_and_timeout(self) -> None:
        rc, _, err = self._run_cli(['--suite', 'sexfs;rm -rf /'])
        self.assertEqual(rc, 1)
        self.assertIn('Unknown suite', err)

        rc, _, err = self._run_cli(['--from-json=--evil'])
        self.assertEqual(rc, 1)
        self.assertIn('must not start with "-"', err)

        rc, _, err = self._run_cli(['--timeout', '0'])
        self.assertEqual(rc, 1)
        self.assertIn('non-zero', err)

        rc, _, err = self._run_cli(['--timeout', '-5'])
        self.assertEqual(rc, 1)
        self.assertIn('negative', err)

    def test_subprocess_timeout_handling(self) -> None:
        with self.assertRaises(hpg.GateError) as ctx:
            hpg.run_command_bounded([sys.executable, '-c', 'import time; time.sleep(5)'], timeout=0.05)
        self.assertIn('timed out', str(ctx.exception))

    def test_dry_run_json_and_markdown(self) -> None:
        rc, out, err = self._run_cli(['--suite', 'sexfs,sex-tls', '--dry-run', '--json'])
        self.assertEqual(rc, 0, err)
        data = json.loads(out)
        self.assertEqual(data['status'], 'dry_run')
        self.assertEqual(data['suites'], ['sexfs', 'sex-tls'])
        self.assertTrue(all(r['suite'] in {'sexfs', 'sex-tls'} for r in data['results']))

        rc, md, err = self._run_cli(['--suite', 'sex-build', '--dry-run', '--markdown'])
        self.assertEqual(rc, 0, err)
        self.assertIn('DRY_RUN', md)
        self.assertIn('sex-build.hash_scan_us', md)

    def test_live_benchmark_smoke_passes(self) -> None:
        rc, out, err = self._run_cli(['--suite', 'sexfs,sex-build,sex-tls', '--json'])
        self.assertEqual(rc, 0, err)
        data = json.loads(out)
        self.assertEqual(data['status'], 'pass')
        self.assertEqual(data['summary']['total'], 7)


if __name__ == '__main__':
    unittest.main()
