# SPDX-License-Identifier: GPL-3.0-only
"""Hermetic host tests for SexOS 1.0 Beta Unified Release Gate (scripts/x17/run_checks.py --suite)."""
import importlib.util
import io
import json
import os
import tempfile
import tomllib
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parent

ALL_HW = (
    'bt_headset,wpa3_ap,wireguard_peer,smb_share,rtc_peer,usb_webcam,'
    'gamepad,usb_installer,secure_boot_keys,tpm2'
)


def load_run_checks():
    spec = importlib.util.spec_from_file_location('x17_run_checks_beta', HERE / 'x17/run_checks.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MOCK_REPLIES = {
    'hw timer': '[timer.source] source=crystal per_ms=38400 crystal_hz=38400000 tsc_hz=2304000000 hypervisor=0\n',
    'crashes': 'Nothing has crashed. No records from this start or earlier ones.\n',
    'hw shell.boot.spindle': '[shell.boot.spindle] open=1 program=spindle waited_ms=42\n',
    'hw spindle.tether.boot': '[spindle.tether.boot] auto=1\n',
    'hw spindle.tether.app': '[spindle.tether.app] asked=1\n',
    'gpu nvidia status': (
        '[sexacpi.gpu.policy] at=01:00.0 mode=Auto by=desktop\n'
        '[sexacpi.gpu] at=01:00.0 name="NVIDIA RTX 3070" action=keep reason=driver_held\n'
        '  RTX telemetry: temp=46 C  vram=512/8192 MiB  boost=on  nvdec=1 nvenc=1 ofa=1\n'
    ),
    'hw nvidia.rm.ready': '[nvidia.rm.ready] other_events=0\n',
    'power': (
        'power: cpu=hwp idle=C3(50us,mwait) aml=ok bat=1 thermal=1 lid=1\n'
        '  profile: balanced  power: AC online  lid: open\n'
        '  thermal: hottest 48.5 C (critical 105.0 C)\n'
    ),
    'hw trace.intel_display': '[trace.intel_display] end=1 events=42 dropped=0\n',
    'hw trace.hda': '[trace.hda] end=1 events=19 dropped=0\n',
    'hw sexacpi.tables': '[sexacpi.tables] loaded=12 of=12 oems=[DELL]\n',
    'hw sexusb.bt.route': '[sexusb.bt.route] region=1\n',
    'hw bell.bt.route': '[bell.bt.route] region=1\n',
    'hw cufflinks.audio.sink': '[cufflinks.audio.sink] handle=0x0041 psm=0x0019 avdtp=0x0103 a2dp=0x0103 features=0x0001\n',
    'wifi': (
        'Wi-Fi: connected\n'
        '[wifi.link.now4] ba tid=0 window=64 head=10 stored=0 passed=100 released=100 dropped=0 in_a_row=0 dup_flagged=0 last_status=0x0 reorder=0x0\n'
    ),
    'hw wifi.ba': '[wifi.ba] sessions=1 declined=0 flushes=0 open=1 tids=0x1\n',
    'net-status': 'NET / idle\n',
    'service-state network': 'network: Live, generation 1\n',
    'service-state files': 'files: Live, generation 1\n',
    'service-state shell': 'shell: Live, generation 1\n',
    'service-state display': 'display: Live, generation 1\n',
    'fetch https://example.com/ p4.html': 'Saved 1256 bytes\n',
    'score mem': 'score mem free_mib=28100 kernel_heap_kib=4096 programs_mib=220 programs_peak_mib=300\n',
    'score idle': 'score idle pct_x10=991 cores=16 over_ms=2000\n',
    'run +net kaleidoscope https://en.wikipedia.org/wiki/Main_Page': 'Asked for the program. A window opens if it starts.\n',
    'run +net kaleidoscope https://example.com/': 'Asked for the program. A window opens if it starts.\n',
    'hw web': '[web.pace] ms=1000 frames=0 busy_ms=14 events=0 worst_event_ms=0 ticks=1 worst_tick_ms=1 poll=m0/f0+0/p0+0/w0 quiet=986\n',
    'run quil': 'Asked for the program. A window opens if it starts.\n',
    'hw quil.code.ready': '[quil.code.ready] target=1 task=2 keymap=default\n',
    'run files': 'Asked for the program. A window opens if it starts.\n',
    'hw files.app.ready': '[files.app.ready] target=1 task=3 root=/store portal=0\n',
    'run spreadeagle': 'Asked for the program. A window opens if it starts.\n',
    'hw spreadeagle.open': '[spreadeagle.open] target=1 task=4 name=untitled.xlsx sheets=Sheet1\n',
    'run bobbinrun': 'Asked for the program. A window opens if it starts.\n',
    'hw bobbinrun': (
        '[bobbinrun] compiled kernel=vector_add bytes=1024 regs=16\n'
        '[bobbinrun] pass=cpu fence=0xb0bb1001 expected=0xb0bb1001 ok=1000 untouched=24 wrong=0\n'
        '[bobbinrun] pass=satin fence=0xb0bb1002 expected=0xb0bb1002 ok=1000 untouched=24 wrong=0\n'
        '[bobbinrun] complete kernel=vector_add n=1000 passes=cpu,satin\n'
    ),
    'run sexport': 'Asked for the program. A window opens if it starts.\n',
    'hw sexport': '[sexport.ready] target=1 task=5 games=4\n',
    'hw sexdrive.disk.layout': '[sexdrive.disk.layout] kind=store base=2048 sectors=1048576 disk=2097152\n',
    'hw sexstore.ready': '[sexstore.ready]\n',
    'hw sexfiles.ready': '[sexfiles.ready]\n',
    'pkg list': 'No packages grafted.\n',
    'hw display.frame.meter': '[display.frame.meter] frames=120 hz=360 last_ms=2 p50=2 p95=3 p99=4 max_ms=8 slow=0\n',
    'score boot': 'score boot firmware_ms=800 kernel_to_desktop_ms=1400 desktop_ms=2200 tsc_mhz=2304\n',
    'score launch jot [jot.ready]': 'score launch name=jot us=42000 ms=42\n',
    'score frame': 'score frame frames=120 hz=360 p50_ms=2 p95_ms=3 p99_ms=4 max_ms=8 slow=0\n',
    'score power': 'score power mw=11200 samples=6 remaining_mwh=60000 on_battery=1\n',
}


class FakeTether:
    def __init__(self, connected=True, overrides=None, fail_cmds=None):
        self._connected = connected
        self.dry = False
        self.overrides = dict(overrides or {})
        self.fail_cmds = dict(fail_cmds or {})
        self.calls = []
        self._syscall_calls = 0

    def connected(self):
        return self._connected

    def log_size(self):
        return 0

    def log_since(self, at):
        # Tether::fill() streams only Spindle Scrollback post-boot, never live serial_record!.
        return ''

    def run(self, *args, timeout=120):
        self.calls.append(args)
        if args[0] == 'send':
            cmd = args[1]
            if cmd in self.fail_cmds:
                return 1, self.fail_cmds[cmd]
            echo = f'remote> {cmd}\n'
            if cmd in self.overrides:
                return 0, echo + self.overrides[cmd]
            if cmd == 'score syscalls':
                self._syscall_calls += 1
                if self._syscall_calls % 2 == 1:
                    return 0, echo + 'score syscalls domains=14 dt_ms=0 syscalls_per_s=0 total_syscalls=100000 top5=baseline\n'
                return 0, echo + 'score syscalls domains=14 dt_ms=10000 syscalls_per_s=1200 total_syscalls=112000 top5=pd12:900,pd3:300\n'
            if cmd in MOCK_REPLIES:
                return 0, echo + MOCK_REPLIES[cmd]
            return 0, echo + 'remote: unknown command.\n'
        if args[0] == 'shot':
            Path(args[1]).write_bytes(b'PNG')
            return 0, 'ok\n'
        return 0, 'ok\n'


ALL_LANES = tuple(f'P{i}' for i in range(1, 20))


def write_proofs(d, lanes=ALL_LANES, image='test/x17-900', **override):
    """Valid x17 proof receipts (with evidence files) for `lanes` under folder d."""
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    for lid in lanes:
        (d / f'{lid}.log').write_text(f'{lid} proof log\n')
        rec = {'schema': 'sexos.x17_proof/1', 'lane': lid, 'result': 'pass', 'image': image,
               'date': '2026-12-18', 'summary': f'{lid} proof run', 'evidence': [f'{lid}.log']}
        rec.update(override.get(lid, {}))
        (d / f'{lid}.json').write_text(json.dumps(rec))
    return d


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

    def _run_mocked(self, argv, fake_tether, proofs=True):
        if proofs and '--proofs' not in argv:
            pd = tempfile.mkdtemp()
            self.addCleanup(__import__('shutil').rmtree, pd, True)
            argv = [*argv, '--proofs', str(write_proofs(pd))]
        out_buf, err_buf = io.StringIO(), io.StringIO()
        with mock.patch.object(self.m, 'Tether', return_value=fake_tether):
            with redirect_stdout(out_buf), redirect_stderr(err_buf):
                rc = self.m.main(argv)
        return rc, out_buf.getvalue(), err_buf.getvalue()

    def _assert_report_schema(self, report):
        required_keys = {
            'schema', 'suite', 'title', 'tag', 'issue', 'generated_at', 'dry_run',
            'full_suite', 'skip_unattached', 'proofs', 'image', 'attached_hardware',
            'boot_cmd', 'boot_ok', 'tether_connected', 'preflight', 'counts',
            'all_required_passed', 'all_checks_passed', 'release_ready', 'exit_code', 'lanes',
        }
        self.assertTrue(required_keys <= set(report.keys()))
        self.assertEqual(report['schema'], 'sexos.beta_gate_report/1')
        self.assertEqual(report['suite'], 'v1.0-beta')
        count_keys = {
            'total', 'passed', 'failed', 'skipped', 'not_run',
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
            self.assertIn(ln['status'], ('PASS', 'FAIL', 'SKIPPED', 'DRY'))

    def test_beta_suite_and_p_checks_parse_and_use_real_queries(self):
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

        # Preflight must use hw spindle.tether.app (never removed hw shell.boot.tether).
        train_text = (HERE / 'x17/checks/train.toml').read_text()
        self.assertNotIn('shell.boot.tether', train_text)
        self.assertIn('hw spindle.tether.app', train_text)

        # No p*.toml may rely on post-boot grep, static `status`, or non-existent `net`.
        for p in sorted((HERE / 'x17/checks').glob('p[0-9]*.toml')):
            data = tomllib.loads(p.read_text())
            for step in data['step']:
                self.assertNotIn('grep', step, p)
                if 'send' in step:
                    self.assertNotIn(step['send'], ('status', 'net'), p)
                    self.assertTrue(step.get('expect'), f'{p}: send {step["send"]!r} lacks expect')

    def test_all_19_lanes_pass_with_all_hardware_attached(self):
        with tempfile.TemporaryDirectory() as d:
            fake = FakeTether(connected=True)
            rc, stdout, _ = self._run_mocked(
                ['--suite', 'v1.0-beta', '--skip-unattached', '--hardware', ALL_HW, '--out', d],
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
            self.assertEqual(rc, 1)  # a skipped lane is not a pass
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
            self.assertEqual(rc, 1)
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

    def test_score_unknown_replies_fail_p18(self):
        for cmd, bad_reply in (
            ('score frame', 'score frame unknown (no [display.frame.meter] in the log yet)\n'),
            ('score power', 'score power unknown (no battery readings; unplug AC for a minute)\n'),
        ):
            with tempfile.TemporaryDirectory() as d:
                fake = FakeTether(connected=True, overrides={cmd: bad_reply})
                rc, _, _ = self._run_mocked(['--suite', 'v1.0-beta', '--only', 'P18', '--out', d], fake)
                self.assertEqual(rc, 1, cmd)
                report = json.loads((Path(d) / 'beta_gate_report.json').read_text())
                self.assertEqual(report['lanes'][0]['status'], 'FAIL', cmd)

    def test_remote_echo_stripped_and_unknown_command_fails(self):
        # Echo contains `kaleidoscope`, so forbid=['kaleidoscope'] must pass and expect=['kaleidoscope'] must fail.
        t_forbid = FakeTether(connected=True, overrides={'run +net kaleidoscope https://example.com/': 'Asked for the program.\n'})
        ok, detail = self.m.run_step(
            t_forbid,
            {'send': 'run +net kaleidoscope https://example.com/', 'expect': ['Asked for the program\\.'], 'forbid': ['kaleidoscope']},
            Path('/tmp'),
            0,
        )
        self.assertTrue(ok, detail)
        ok, detail = self.m.run_step(
            t_forbid,
            {'send': 'run +net kaleidoscope https://example.com/', 'expect': ['kaleidoscope']},
            Path('/tmp'),
            0,
        )
        self.assertFalse(ok)
        self.assertIn('reply lacks', detail)

        # Unknown command fails globally even when forbid is empty.
        t_unk = FakeTether(connected=True)
        ok, detail = self.m.run_step(t_unk, {'send': 'net'}, Path('/tmp'), 0)
        self.assertFalse(ok)
        self.assertIn('unknown command', detail)

    def test_no_preflight_and_missing_preflight_block_release_ready(self):
        with tempfile.TemporaryDirectory() as d:
            fake = FakeTether(connected=True)
            rc, _, _ = self._run_mocked(
                ['--suite', 'v1.0-beta', '--no-preflight', '--skip-unattached', '--hardware', ALL_HW, '--out', d],
                fake,
            )
            self.assertEqual(rc, 0)
            report = json.loads((Path(d) / 'beta_gate_report.json').read_text())
            self.assertTrue(report['all_checks_passed'])
            self.assertIsNone(report['preflight'])
            self.assertFalse(report['release_ready'])

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'c.toml').write_text('[[step]]\nsend = "hw timer"\nexpect = ["source=crystal"]\n')
            suite_file = root / 'nopreflight.toml'
            suite_file.write_text(
                'schema = "sexos.beta_suite/1"\nname = "custom"\n'
                '[[lane]]\nid = "A1"\ncategory = "A"\ntier = "required"\ncheck = "c.toml"\n'
                'assertions = ["tether", "serial"]\n'
            )
            fake = FakeTether(connected=True)
            rc, _, _ = self._run_mocked(['--suite', str(suite_file), '--out', d], fake)
            self.assertEqual(rc, 1)  # relative check resolves from ROOT, fails cleanly

            # Resolve check via absolute path to confirm missing preflight blocks release_ready.
            suite_file.write_text(
                'schema = "sexos.beta_suite/1"\nname = "custom"\n'
                f'[[lane]]\nid = "A1"\ncategory = "A"\ntier = "required"\ncheck = "{root / "c.toml"}"\n'
                'assertions = ["tether", "serial"]\n'
            )
            rc, _, _ = self._run_mocked(['--suite', str(suite_file), '--out', d,
                                         '--proofs', str(write_proofs(root / 'proofs', ['A1']))], fake)
            self.assertEqual(rc, 0)
            report = json.loads((root / 'beta_gate_report.json').read_text())
            self.assertTrue(report['all_checks_passed'])
            self.assertFalse(report['release_ready'])

    def test_optional_failure_not_skipped_without_flag(self):
        with tempfile.TemporaryDirectory() as d:
            fake = FakeTether(connected=True, overrides={'wifi': 'tests: ba=off\n'})
            rc, _, stderr = self._run_mocked(['--suite', 'v1.0-beta', '--out', d], fake)
            self.assertEqual(rc, 1)  # an optional lane that ran and failed fails the gate
            report = json.loads((Path(d) / 'beta_gate_report.json').read_text())
            by_id = {ln['id']: ln for ln in report['lanes']}
            self.assertEqual(by_id['P4']['status'], 'FAIL')
            self.assertTrue(report['all_required_passed'])
            self.assertFalse(report['all_checks_passed'])
            self.assertFalse(report['release_ready'])


    def test_preflight_failure_skips_lanes(self):
        with tempfile.TemporaryDirectory() as d:
            fake = FakeTether(connected=True, overrides={'hw timer': '[timer.source] source=pit\n'})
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
            self.assertFalse(report['all_required_passed'])
            # A dry run checks nothing, so it passes nothing.
            self.assertEqual(report['counts']['passed'], 0)
            self.assertEqual(report['counts']['not_run'], 13)
            self.assertEqual(report['counts']['optional_skipped'], 6)
            self.assertTrue(all(ln['status'] in ('DRY', 'SKIPPED') for ln in report['lanes']))

    def test_missing_proof_receipt_fails_lane(self):
        with tempfile.TemporaryDirectory() as d:
            proofs = write_proofs(Path(d) / 'proofs', [x for x in ALL_LANES if x != 'P5'])
            rc, _, _ = self._run_mocked(
                ['--suite', 'v1.0-beta', '--hardware', ALL_HW, '--out', d, '--proofs', str(proofs)],
                FakeTether(connected=True))
            self.assertEqual(rc, 1)
            report = json.loads((Path(d) / 'beta_gate_report.json').read_text())
            by_id = {ln['id']: ln for ln in report['lanes']}
            self.assertEqual(by_id['P5']['status'], 'FAIL')
            self.assertIn('no x17 proof receipt', by_id['P5']['detail'])
            self.assertIn('7-day soak', by_id['P5']['detail'])
            self.assertFalse(report['release_ready'])

    def test_no_proofs_dir_fails_every_lane(self):
        with tempfile.TemporaryDirectory() as d:
            rc, _, _ = self._run_mocked(['--suite', 'v1.0-beta', '--hardware', ALL_HW, '--out', d],
                                        FakeTether(connected=True), proofs=False)
            self.assertEqual(rc, 1)
            report = json.loads((Path(d) / 'beta_gate_report.json').read_text())
            self.assertEqual(report['counts']['passed'], 0)
            self.assertEqual(report['counts']['failed'], 19)
            self.assertFalse(report['all_required_passed'])

    def test_bad_receipts_fail(self):
        bad = {
            'P1': {'result': 'fail'},
            'P2': {'lane': 'P3'},
            'P3': {'evidence': []},
            'P4': {'evidence': ['nope.log']},
            'P5': {'evidence': ['../outside.log']},
            'P6': {'schema': 'other'},
            'P7': {'summary': ''},
            'P8': {'image': 'test/x17-1'},
        }
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / 'outside.log').write_text('x\n')
            proofs = write_proofs(Path(d) / 'proofs', **bad)
            (proofs / 'P9.log').write_text('')  # empty evidence
            rc, _, _ = self._run_mocked(
                ['--suite', 'v1.0-beta', '--hardware', ALL_HW, '--out', d, '--proofs', str(proofs),
                 '--image', 'test/x17-900'], FakeTether(connected=True))
            self.assertEqual(rc, 1)
            report = json.loads((Path(d) / 'beta_gate_report.json').read_text())
            by_id = {ln['id']: ln for ln in report['lanes']}
            for lid in (*bad, 'P9'):
                self.assertEqual(by_id[lid]['status'], 'FAIL', lid)
            self.assertEqual(by_id['P10']['status'], 'PASS')

    def test_loader_rejects_invalid_manifests(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'c.toml').write_text('[[step]]\nsend = "hw timer"\nexpect = ["source=crystal"]\n')
            (root / 'noexpect.toml').write_text('[[step]]\nsend = "crashes"\nforbid = ["panic"]\n')
            (root / 'badregex.toml').write_text('[[step]]\nsend = "hw timer"\nexpect = ["[unclosed"]\n')
            (root / 'badgrep.toml').write_text('[[step]]\ngrep = "(unclosed"\n')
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
                # forbid-only send step rejected
                (
                    'schema = "sexos.beta_suite/1"\nname = "bad"\n'
                    '[[lane]]\nid = "R1"\ncategory = "A"\ntier = "required"\ncheck = "noexpect.toml"\n'
                    'assertions = ["tether"]\n',
                    'expect must not be empty',
                ),
                # Invalid expect regex rejected
                (
                    'schema = "sexos.beta_suite/1"\nname = "bad"\n'
                    '[[lane]]\nid = "R1"\ncategory = "A"\ntier = "required"\ncheck = "badregex.toml"\n'
                    'assertions = ["tether"]\n',
                    'invalid expect regex',
                ),
                # Invalid grep regex rejected
                (
                    'schema = "sexos.beta_suite/1"\nname = "bad"\n'
                    '[[lane]]\nid = "R1"\ncategory = "A"\ntier = "required"\ncheck = "badgrep.toml"\n'
                    'assertions = ["log"]\n',
                    'invalid grep regex',
                ),
                # Invalid preflight regex rejected
                (
                    'schema = "sexos.beta_suite/1"\nname = "bad"\npreflight = "badregex.toml"\n'
                    '[[lane]]\nid = "R1"\ncategory = "A"\ntier = "required"\ncheck = "c.toml"\n'
                    'assertions = ["tether"]\n',
                    'preflight',
                ),
                # Non-list depends_on rejected
                (
                    'schema = "sexos.beta_suite/1"\nname = "bad"\n'
                    '[[lane]]\nid = "R1"\ncategory = "A"\ntier = "required"\ncheck = "c.toml"\n'
                    'depends_on = "P1"\nassertions = ["tether"]\n',
                    'must be a list',
                ),
                # Duplicate hardware / assertions / depends_on rejected
                (
                    'schema = "sexos.beta_suite/1"\nname = "bad"\n'
                    '[[lane]]\nid = "O1"\ncategory = "A"\ntier = "hardware_optional"\ncheck = "c.toml"\n'
                    'hardware = ["usb", "usb"]\nassertions = ["tether"]\n',
                    'duplicate entry',
                ),
                (
                    'schema = "sexos.beta_suite/1"\nname = "bad"\n'
                    '[[lane]]\nid = "R1"\ncategory = "A"\ntier = "required"\ncheck = "c.toml"\n'
                    'assertions = ["tether", "tether"]\n',
                    'duplicate entry',
                ),
                (
                    'schema = "sexos.beta_suite/1"\nname = "bad"\n'
                    '[[lane]]\nid = "R1"\ncategory = "A"\ntier = "required"\ncheck = "c.toml"\n'
                    'assertions = ["tether"]\n'
                    '[[lane]]\nid = "R2"\ncategory = "A"\ntier = "required"\ncheck = "c.toml"\n'
                    'depends_on = ["R1", "R1"]\nassertions = ["tether"]\n',
                    'duplicate entry',
                ),
            ]
            for text, needle in cases:
                suite_file.write_text(text)
                with self.assertRaises(ValueError, msg=text) as ctx:
                    self.m.load_suite(suite_file, repo_root=root)
                self.assertIn(needle, str(ctx.exception))


if __name__ == '__main__':
    unittest.main()
