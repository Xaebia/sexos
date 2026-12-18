# SPDX-License-Identifier: GPL-3.0-only
"""Hermetic host tests for SexOS 1.0 Beta Unified Release Gate (scripts/x17/run_checks.py --suite)."""
import importlib.util
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parent


def load_run_checks():
    spec = importlib.util.spec_from_file_location('x17_run_checks_beta', HERE / 'x17/run_checks.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MOCK_REPLIES = {
    'hw timer': 'source=crystal hz=38400000\n',
    'crashes': 'crashes: 0\n',
    'hw shell.boot.spindle': 'open=1 program=spindle\n',
    'hw spindle.tether.boot': 'auto=1\n',
    'hw shell.boot.tether': 'open=1 program=tether\n',
    'gpu nvidia status': 'driver_held=1 rm.ready=1\n',
    'power': 'power: ac=1 watts=18 thermal: cpu=48C\n',
    'hw trace.intel_display': '[trace.intel_display] end=1 events=42 dropped=0\n',
    'hw trace.hda': '[trace.hda] end=1 events=19 dropped=0\n',
    'hw sexacpi.tables': '[sexacpi.tables] loaded=12 of=12 oems=[DELL]\n',
    'status': 'status: ok uptime=123s\n',
    'wifi': '[wifi.link.now4] ba tid=0 rx=1024\n',
    'net': 'net: up link=1 dhcp=1\n',
    'fetch https://example.com/ p4.html': 'Saved 1256 bytes\n',
    'score mem': 'score mem free_mib=28100\n',
    'score idle': 'score idle pct_x10=991 cores=16\n',
    'score syscalls': 'score syscalls domains=14 syscalls_per_s=2400 total_syscalls=120000\n',
    'run +net kaleidoscope https://en.wikipedia.org/wiki/Main_Page': 'ok\n',
    'run +net kaleidoscope https://example.com/': 'ok\n',
    'hw web': '[web.pace] ms=1000 frames=0 busy_ms=14 events=0 worst_event_ms=0 ticks=1 worst_tick_ms=1 poll=m0/f0+0/p0+0/w0 quiet=986\n',
    'run quil': 'launched quil\n',
    'run files': 'launched files\n',
    'run spreadeagle': 'launched spreadeagle\n',
    'run bobbinrun': 'launched bobbinrun\n',
    'hw bobbinrun': (
        '[bobbinrun] compiled kernel=vector_add bytes=1024 regs=16\n'
        '[bobbinrun] pass=cpu fence=0xb0bb1001 expected=0xb0bb1001 ok=1000 untouched=24 wrong=0\n'
        '[bobbinrun] pass=satin fence=0xb0bb1002 expected=0xb0bb1002 ok=1000 untouched=24 wrong=0\n'
        '[bobbinrun] complete kernel=vector_add n=1000 passes=cpu,satin\n'
    ),
    'run sexport': 'launched sexport\n',
    'hw sexport': '[sexport.ready] target=1 task=2 games=4\n',
    'pkg list': 'installed: 0 packages\n',
    'score boot': 'score boot firmware_ms=800 kernel_to_desktop_ms=1400 desktop_ms=2200\n',
    'score launch jot [jot.ready]': 'score launch name=jot us=42000\n',
    'score frame': 'score frame p50_us=2777 p99_us=3100\n',
    'score power': 'score power mw=11200\n',
}

MOCK_LOG = '\n'.join([
    '[wifi.ba] sessions=1 declined=0 flushes=0 open=1 tids=0x1',
    '[quil.code.ready]',
    '[files.app.ready]',
    '[display.frame.meter] hz=360 dropped=0',
]) + '\n'


class FakeTether:
    def __init__(self, connected=True, overrides=None, fail_cmds=None):
        self._connected = connected
        self.dry = False
        self.overrides = dict(overrides or {})
        self.fail_cmds = dict(fail_cmds or {})
        self.calls = []

    def connected(self):
        return self._connected

    def log_size(self):
        return 0

    def log_since(self, at):
        return MOCK_LOG

    def run(self, *args, timeout=120):
        self.calls.append(args)
        if args[0] == 'send':
            cmd = args[1]
            if cmd in self.fail_cmds:
                return 1, self.fail_cmds[cmd]
            if cmd in self.overrides:
                return 0, self.overrides[cmd]
            return 0, MOCK_REPLIES.get(cmd, 'ok\n')
        if args[0] == 'shot':
            Path(args[1]).write_bytes(b'PNG')
            return 0, 'ok\n'
        return 0, 'ok\n'


class BetaGateTest(unittest.TestCase):
    def setUp(self):
        self.m = load_run_checks()
        self.real_sleep = self.m.time.sleep
        self.m.time.sleep = lambda _s: None
        self._old_hw = os.environ.pop('SEXOS_ATTACHED_HW', None)

    def tearDown(self):
        self.m.time.sleep = self.real_sleep
        if self._old_hw is None:
            os.environ.pop('SEXOS_ATTACHED_HW', None)
        else:
            os.environ['SEXOS_ATTACHED_HW'] = self._old_hw

    def _run_mocked(self, argv, fake_tether):
        out_buf, err_buf = io.StringIO(), io.StringIO()
        with mock.patch.object(self.m, 'Tether', return_value=fake_tether):
            with redirect_stdout(out_buf), redirect_stderr(err_buf):
                rc = self.m.main(argv)
        return rc, out_buf.getvalue(), err_buf.getvalue()

    def _assert_report_schema(self, report):
        required_keys = {
            'schema', 'suite', 'title', 'tag', 'issue', 'generated_at', 'dry_run',
            'full_suite', 'skip_unattached', 'strict_optional', 'attached_hardware',
            'boot_cmd', 'boot_ok', 'tether_connected', 'preflight', 'counts',
            'all_required_passed', 'all_checks_passed', 'release_ready', 'exit_code', 'lanes',
        }
        self.assertTrue(required_keys <= set(report.keys()))
        self.assertEqual(report['schema'], 'sexos.beta_gate_report/1')
        self.assertEqual(report['suite'], 'v1.0-beta')
        count_keys = {
            'total', 'passed', 'failed', 'skipped',
            'required_total', 'required_passed', 'required_failed', 'required_skipped',
            'optional_total', 'optional_passed', 'optional_failed', 'optional_skipped',
        }
        self.assertEqual(set(report['counts'].keys()), count_keys)
        self.assertEqual(report['counts']['total'], len(report['lanes']))
        lane_keys = {
            'id', 'name', 'title', 'category', 'tier', 'check', 'depends_on',
            'hardware', 'missing_hardware', 'blocked_by', 'assertions',
            'proof_goal', 'status_note', 'status', 'result', 'steps', 'seconds', 'detail',
        }
        for ln in report['lanes']:
            self.assertEqual(set(ln.keys()), lane_keys)
            self.assertIn(ln['category'], ('A', 'B', 'C', 'D'))
            self.assertIn(ln['tier'], ('required', 'hardware_optional'))
            self.assertIn(ln['status'], ('PASS', 'FAIL', 'SKIPPED'))

    def test_beta_suite_and_p_checks_parse(self):
        suite = self.m.load_suite(HERE / 'x17/beta_suite.toml', repo_root=REPO)
        self.assertEqual(suite['name'], 'v1.0-beta')
        self.assertEqual(suite['tag'], 'v1.0-beta')
        self.assertEqual(len(suite['lanes']), 19)
        ids = {ln['id'] for ln in suite['lanes']}
        self.assertEqual(ids, {f'P{i}' for i in range(1, 20)})
        cats = {ln['category'] for ln in suite['lanes']}
        self.assertEqual(cats, {'A', 'B', 'C', 'D'})
        tiers = {ln['tier'] for ln in suite['lanes']}
        self.assertEqual(tiers, {'required', 'hardware_optional'})
        suite_checks = {Path(ln['check']).name for ln in suite['lanes']}
        disk_checks = {p.name for p in (HERE / 'x17/checks').glob('p[0-9]*.toml')}
        self.assertEqual(suite_checks, disk_checks)

    def test_all_19_lanes_pass_with_all_hardware_attached(self):
        all_hw = 'bt_headset,wpa3_ap,wireguard_peer,smb_share,rtc_peer,usb_webcam,gamepad,usb_installer,secure_boot_keys,tpm2'
        with tempfile.TemporaryDirectory() as d:
            fake = FakeTether(connected=True)
            rc, stdout, _ = self._run_mocked(
                ['--suite', 'v1.0-beta', '--skip-unattached', '--hardware', all_hw, '--out', d],
                fake,
            )
            self.assertEqual(rc, 0)
            report = json.loads((Path(d) / 'beta_gate_report.json').read_text())
            self._assert_report_schema(report)
            self.assertEqual(report['counts']['passed'], 19)
            self.assertEqual(report['counts']['failed'], 0)
            self.assertEqual(report['counts']['skipped'], 0)
            self.assertTrue(report['all_required_passed'])
            self.assertTrue(report['all_checks_passed'])
            self.assertTrue(report['release_ready'])
            self.assertEqual(report['exit_code'], 0)
            self.assertIn('Required: 13/13 PASS', stdout)
            self.assertIn('Optional: 6/6 PASS', stdout)
            self.assertTrue((Path(d) / 'results.md').is_file())
            self.assertTrue((Path(d) / 'results.json').is_file())
            self.assertEqual(report['preflight']['status'], 'PASS')

    def test_skip_unattached_optional_hardware(self):
        with tempfile.TemporaryDirectory() as d:
            fake = FakeTether(connected=True)
            rc, stdout, _ = self._run_mocked(
                ['--suite', 'v1.0-beta', '--skip-unattached', '--out', d],
                fake,
            )
            self.assertEqual(rc, 0)
            report = json.loads((Path(d) / 'beta_gate_report.json').read_text())
            self._assert_report_schema(report)
            by_id = {ln['id']: ln for ln in report['lanes']}
            self.assertEqual(report['counts']['required_passed'], 13)
            self.assertEqual(report['counts']['required_failed'], 0)
            self.assertEqual(report['counts']['required_skipped'], 0)
            self.assertEqual(report['counts']['optional_skipped'], 6)
            for opt_id in ('P3', 'P4', 'P7', 'P13', 'P14', 'P15'):
                self.assertEqual(by_id[opt_id]['status'], 'SKIPPED')
                self.assertIn('missing optional hardware:', by_id[opt_id]['detail'])
            self.assertTrue(report['all_required_passed'])
            self.assertFalse(report['all_checks_passed'])
            self.assertFalse(report['release_ready'])
            self.assertIn('SKIPPED', stdout)

    def test_partial_hardware_runs_only_attached_optional(self):
        with tempfile.TemporaryDirectory() as d:
            fake = FakeTether(connected=True)
            rc, _, _ = self._run_mocked(
                ['--suite', 'v1.0-beta', '--skip-unattached', '--hardware', 'bt_headset', '--hardware', 'gamepad', '--out', d],
                fake,
            )
            self.assertEqual(rc, 0)
            report = json.loads((Path(d) / 'beta_gate_report.json').read_text())
            by_id = {ln['id']: ln for ln in report['lanes']}
            self.assertEqual(by_id['P3']['status'], 'PASS')
            self.assertEqual(by_id['P13']['status'], 'PASS')
            for skipped_id in ('P4', 'P7', 'P14', 'P15'):
                self.assertEqual(by_id[skipped_id]['status'], 'SKIPPED')

    def test_failed_required_gate_fails_and_blocks_dependents(self):
        with tempfile.TemporaryDirectory() as d:
            fake = FakeTether(connected=True, overrides={'gpu nvidia status': 'not ready\n'})
            rc, _, _ = self._run_mocked(
                ['--suite', 'v1.0-beta', '--skip-unattached', '--out', d],
                fake,
            )
            self.assertEqual(rc, 1)
            report = json.loads((Path(d) / 'beta_gate_report.json').read_text())
            self._assert_report_schema(report)
            by_id = {ln['id']: ln for ln in report['lanes']}
            self.assertEqual(by_id['P1']['status'], 'FAIL')
            for dep_id in ('P6', 'P11', 'P12', 'P17'):
                self.assertEqual(by_id[dep_id]['status'], 'SKIPPED')
                self.assertTrue(by_id[dep_id]['blocked_by'])
            self.assertEqual(by_id['P2']['status'], 'PASS')
            self.assertEqual(by_id['P18']['status'], 'PASS')
            self.assertEqual(by_id['P19']['status'], 'PASS')
            self.assertFalse(report['all_required_passed'])
            self.assertFalse(report['release_ready'])
            self.assertEqual(report['exit_code'], 1)

    def test_optional_failure_not_skipped_without_flag(self):
        with tempfile.TemporaryDirectory() as d:
            fake = FakeTether(connected=True, overrides={'wifi': 'tests: ba=off\n'})
            rc, _, stderr = self._run_mocked(['--suite', 'v1.0-beta', '--out', d], fake)
            self.assertEqual(rc, 0)
            self.assertIn('hardware_optional lane(s) FAILED', stderr)
            report = json.loads((Path(d) / 'beta_gate_report.json').read_text())
            by_id = {ln['id']: ln for ln in report['lanes']}
            self.assertEqual(by_id['P4']['status'], 'FAIL')
            self.assertTrue(report['all_required_passed'])
            self.assertFalse(report['all_checks_passed'])
            self.assertFalse(report['release_ready'])

        with tempfile.TemporaryDirectory() as d:
            fake = FakeTether(connected=True, overrides={'wifi': 'tests: ba=off\n'})
            rc, _, _ = self._run_mocked(['--suite', 'v1.0-beta', '--strict-optional', '--out', d], fake)
            self.assertEqual(rc, 1)

    def test_preflight_failure_skips_lanes(self):
        with tempfile.TemporaryDirectory() as d:
            fake = FakeTether(connected=True, overrides={'hw timer': 'source=pit\n'})
            rc, _, _ = self._run_mocked(['--suite', 'v1.0-beta', '--skip-unattached', '--out', d], fake)
            self.assertEqual(rc, 1)
            report = json.loads((Path(d) / 'beta_gate_report.json').read_text())
            self.assertEqual(report['preflight']['status'], 'FAIL')
            self.assertTrue(all(ln['status'] == 'SKIPPED' for ln in report['lanes']))
            self.assertFalse(report['all_required_passed'])
            self.assertFalse(report['release_ready'])

    def test_tether_down_returns_exit_2(self):
        with tempfile.TemporaryDirectory() as d:
            fake = FakeTether(connected=False)
            rc, _, stderr = self._run_mocked(
                ['--suite', 'v1.0-beta', '--wait-tether', '0', '--out', d],
                fake,
            )
            self.assertEqual(rc, 2)
            self.assertIn('tether is down', stderr)
            report = json.loads((Path(d) / 'beta_gate_report.json').read_text())
            self._assert_report_schema(report)
            self.assertFalse(report['tether_connected'])
            self.assertEqual(report['exit_code'], 2)

    def test_boot_cmd_failure_returns_exit_2(self):
        with tempfile.TemporaryDirectory() as d:
            fake = FakeTether(connected=True)
            rc, _, stderr = self._run_mocked(
                ['--suite', 'v1.0-beta', '--boot-cmd', 'exit 7', '--wait-tether', '0', '--out', d],
                fake,
            )
            self.assertEqual(rc, 2)
            self.assertIn('exited 7', stderr)
            report = json.loads((Path(d) / 'beta_gate_report.json').read_text())
            self.assertFalse(report['boot_ok'])
            self.assertEqual(report['exit_code'], 2)

    def test_only_filter_and_unknown_selector(self):
        with tempfile.TemporaryDirectory() as d:
            fake = FakeTether(connected=True)
            rc, _, stderr = self._run_mocked(
                ['--suite', 'v1.0-beta', '--only', 'P1,P11', '--out', d],
                fake,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(stderr, '')
            report = json.loads((Path(d) / 'beta_gate_report.json').read_text())
            self.assertFalse(report['full_suite'])
            self.assertFalse(report['release_ready'])
            self.assertEqual([ln['id'] for ln in report['lanes']], ['P1', 'P11'])

        with tempfile.TemporaryDirectory() as d:
            fake = FakeTether(connected=True)
            rc, _, stderr = self._run_mocked(
                ['--suite', 'v1.0-beta', '--only', 'P99', '--out', d],
                fake,
            )
            self.assertEqual(rc, 1)
            self.assertIn('unknown lane', stderr)

    def test_cli_dry_run_v1_0_beta(self):
        with tempfile.TemporaryDirectory() as d:
            rc = self.m.main(['--suite', 'v1.0-beta', '--dry-run', '--skip-unattached', '--out', d])
            self.assertEqual(rc, 0)
            report = json.loads((Path(d) / 'beta_gate_report.json').read_text())
            self._assert_report_schema(report)
            self.assertTrue(report['dry_run'])
            self.assertFalse(report['release_ready'])
            self.assertEqual(report['counts']['required_passed'], 13)
            self.assertEqual(report['counts']['optional_skipped'], 6)

    def test_loader_rejects_invalid_manifests(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'c.toml').write_text('[[step]]\nsend = "status"\nforbid = ["panic"]\n')
            suite_file = root / 'bad.toml'

            cases = [
                # Dependency cycle
                (
                    'schema = "sexos.beta_suite/1"\nname = "bad"\n'
                    '[[lane]]\nid = "A1"\ncategory = "A"\ntier = "required"\ncheck = "c.toml"\n'
                    'depends_on = ["A2"]\nassertions = ["tether"]\n'
                    '[[lane]]\nid = "A2"\ncategory = "A"\ntier = "required"\ncheck = "c.toml"\n'
                    'depends_on = ["A1"]\nassertions = ["tether"]\n',
                    'cycle',
                ),
                # Required depends on optional
                (
                    'schema = "sexos.beta_suite/1"\nname = "bad"\n'
                    '[[lane]]\nid = "O1"\ncategory = "A"\ntier = "hardware_optional"\ncheck = "c.toml"\n'
                    'hardware = ["usb"]\nassertions = ["tether"]\n'
                    '[[lane]]\nid = "R1"\ncategory = "A"\ntier = "required"\ncheck = "c.toml"\n'
                    'depends_on = ["O1"]\nassertions = ["tether"]\n',
                    'cannot depend on hardware_optional',
                ),
                # Declared assertion not exercised by check file
                (
                    'schema = "sexos.beta_suite/1"\nname = "bad"\n'
                    '[[lane]]\nid = "R1"\ncategory = "A"\ntier = "required"\ncheck = "c.toml"\n'
                    'assertions = ["tether", "screenshot"]\n',
                    'screenshot',
                ),
                # Required lane declaring hardware
                (
                    'schema = "sexos.beta_suite/1"\nname = "bad"\n'
                    '[[lane]]\nid = "R1"\ncategory = "A"\ntier = "required"\ncheck = "c.toml"\n'
                    'hardware = ["usb"]\nassertions = ["tether"]\n',
                    'must not declare optional hardware',
                ),
                # Missing P2..P19 in v1.0-beta
                (
                    'schema = "sexos.beta_suite/1"\nname = "v1.0-beta"\n'
                    '[[lane]]\nid = "P1"\ncategory = "A"\ntier = "required"\ncheck = "c.toml"\n'
                    'assertions = ["tether"]\n',
                    'missing lanes',
                ),
            ]
            for text, needle in cases:
                suite_file.write_text(text)
                with self.assertRaises(ValueError) as ctx:
                    self.m.load_suite(suite_file, repo_root=root)
                self.assertIn(needle, str(ctx.exception))


if __name__ == '__main__':
    unittest.main()
