# SPDX-License-Identifier: GPL-3.0-only
"""Hermetic unit tests for scripts/x17/micro_train.py (Kintsugi Seam 9, Slice 1)."""
import importlib.util
import io
import json
import os
import re
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parent


def load_micro_train():
    spec = importlib.util.spec_from_file_location('x17_micro_train', HERE / 'x17/micro_train.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_args(m, **overrides):
    defaults = {
        'cmd': 'run',
        'files': [],
        'git_diff': None,
        'pr': 1684,
        'check': None,
        'base': 'x17-proven',
        'json': None,
        'dry_run': False,
        'tether_host': Path('/fake/tether_host.py'),
        'tether_dir': Path('/fake/tether-logs'),
        'state_file': Path('/fake/state.json'),
        'baseline_dir': None,
        'target_dir': Path('/fake/target'),
        'out': Path('/fake/out'),
        'wait_tether': 30,
        'push_wait': 60,
    }
    defaults.update(overrides)
    return type('Args', (), defaults)()


def write_fake_elf(path, size=1024):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'\x7fELF' + b'\x00' * max(0, size - 4))
    return path


class KernelTruthCrossCheckTest(unittest.TestCase):
    def test_hot_swappable_servers_match_kernel_init_and_crash_log(self):
        m = load_micro_train()
        init_src = (REPO / 'kernel/src/init.rs').read_text(encoding='utf-8')
        crash_src = (REPO / 'crates/sex-pdx/src/crash_log.rs').read_text(encoding='utf-8')

        # Collect captured PD IDs from kernel/src/init.rs.
        captured_pds = set()
        for match in re.finditer(r'service_restart::capture\([^,]+,\s*([0-9]+)\)', init_src):
            captured_pds.add(int(match.group(1)))
        for match in re.finditer(r'\([a-z_]+,\s*([0-9]+)\)', init_src):
            if f'({match.group(0)[1:-1]})' in init_src and 'service_restart::capture(id, dom)' in init_src:
                pd = int(match.group(1))
                if pd in (50, 52, 53):
                    captured_pds.add(pd)
        if 'DENIM_PD' in init_src:
            captured_pds.add(51)
        if 'SADDLE_PD' in init_src:
            captured_pds.add(54)

        configured_pds = {pd for _name, pd in m.HOT_SWAPPABLE_SERVERS.values()}
        self.assertEqual(configured_pds, captured_pds)
        self.assertEqual(len(m.HOT_SWAPPABLE_SERVERS), 13)

        # Every configured server name must be accepted by sex_pdx::crash_log::server_pd_by_name.
        fn_body = crash_src.split('pub fn server_pd_by_name', 1)[1].split('\n}', 1)[0]
        for server_name, pd in m.HOT_SWAPPABLE_SERVERS.values():
            self.assertRegex(
                fn_body,
                rf'"{re.escape(server_name)}"[^=]*=>\s*Some\({pd}\)',
                f'{server_name} -> pd {pd} missing from server_pd_by_name',
            )

        # sexuvc is in server_pd_by_name but NOT captured in init.rs: must be non-hot-restartable.
        self.assertIn('servers/sexuvc', m.NON_HOT_RESTARTABLE_SERVERS)
        self.assertNotIn('servers/sexuvc', m.HOT_SWAPPABLE_SERVERS)

    def test_workflow_is_read_only_and_opt_in(self):
        wf = (REPO / '.github/workflows/x17-micro-train.yml').read_text(encoding='utf-8')
        self.assertIn('workflow_dispatch:', wf)
        self.assertIn('types: [labeled]', wf)
        self.assertIn("github.event.label.name == 'x17-micro-train'", wf)
        self.assertIn('contents: read', wf)
        self.assertNotIn('contents: write', wf)
        self.assertIn('--dry-run', wf)
        self.assertNotIn('x17-train.yml', wf)
        self.assertNotIn('merge_group', wf)


class ClassifierTest(unittest.TestCase):
    def setUp(self):
        self.m = load_micro_train()
        self.targets = self.m.load_build_targets(REPO)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.valid_check = Path(self.tmp.name) / 'pr-9001.toml'
        self.valid_check.write_text('name = "pr-9001"\n[[step]]\nsend = "crashes"\nexpect = ["Nothing"]\n')

    def classify(self, files, pr=9001, check=None):
        use_check = self.valid_check if check is None else check
        return self.m.classify_diff(files, repo_root=REPO, pr_number=pr, check_path=use_check, build_targets=self.targets)

    def test_single_hot_swappable_server(self):
        res = self.classify(['servers/sexbell/src/main.rs', 'servers/sexbell/tests/smoke.rs', 'docs/ci/X17_TRAIN.md'])
        self.assertEqual(res['classification'], 'MICRO_TRAIN')
        self.assertEqual(res['promote_reasons'], [])
        self.assertEqual([t['name'] for t in res['targets']], ['sexbell'])
        self.assertEqual(res['targets'][0]['kind'], 'server')
        self.assertEqual(res['targets'][0]['pd'], 10)

    def test_sexdrive_under_apps_is_hot_swappable_server(self):
        res = self.classify(['apps/sexdrive/src/main.rs'])
        self.assertEqual(res['classification'], 'MICRO_TRAIN')
        self.assertEqual([t['name'] for t in res['targets']], ['sexdrive'])
        self.assertEqual(res['targets'][0]['kind'], 'server')
        self.assertEqual(res['targets'][0]['pd'], 2)

    def test_standalone_program_with_build_std_and_rename(self):
        res = self.classify(['apps/pdf/src/main.rs', 'docs/apps/vellum.md'])
        self.assertEqual(res['classification'], 'MICRO_TRAIN')
        self.assertEqual(len(res['targets']), 1)
        t = res['targets'][0]
        self.assertEqual(t['kind'], 'program')
        self.assertEqual(t['name'], 'vellum')
        self.assertEqual(t['remote_path'], '/bin/vellum')
        bc = self.m.build_command_for_target(t, Path('/tmp/t'), repo_root=REPO)
        self.assertIn('build-std=std,panic_abort', ' '.join(bc['argv']))
        self.assertIn('-C relocation-model=pic -C link-arg=-pie', bc['env']['RUSTFLAGS'])
        self.assertTrue(bc['needs_std_src'])
        self.assertTrue(bc['std_src_cmd'][1].endswith('scripts/sex_std_source.py'))
        self.assertTrue(bc['elf_path'].endswith('/x86_64-sex-std/release/pdf'))

    def test_server_preserves_sexos_build_spec_rustflags(self):
        res = self.classify(['servers/sexfiles/src/main.rs'])
        self.assertEqual(res['classification'], 'MICRO_TRAIN')
        bc = self.m.build_command_for_target(res['targets'][0], Path('/tmp/t'), repo_root=REPO)
        self.assertIn('build-std=core,compiler_builtins,alloc', ' '.join(bc['argv']))
        self.assertIn('-C relocation-model=pic -C link-arg=-pie', bc['env']['RUSTFLAGS'])
        self.assertIn('aes_force_soft', bc['env']['RUSTFLAGS'])
        self.assertFalse(bc['needs_std_src'])

    def test_multiple_targets_sorted_servers_by_pd_then_programs(self):
        res = self.classify(['apps/pdf/src/main.rs', 'servers/sexnet/src/main.rs', 'servers/sexbell/src/main.rs'])
        self.assertEqual(res['classification'], 'MICRO_TRAIN')
        self.assertEqual([(t['kind'], t['name']) for t in res['targets']], [
            ('server', 'sexbell'),
            ('server', 'sexnet'),
            ('program', 'vellum'),
        ])

    def test_all_p3_paths_promote_to_full_train(self):
        cases = [
            (['kernel/src/main.rs'], 'kernel_change'),
            (['kernel-arm64/src/main.rs'], 'kernel_change'),
            (['limine.cfg'], 'bootloader_limine'),
            (['bootloader/limine/boot.c'], 'bootloader_limine'),
            (['spec/abi_inputs.sha256'], 'abi_pin'),
            (['crates/sex-pdx/src/crash_log.rs'], 'abi_crate:sex-pdx'),
            (['crates/organza/src/lib.rs'], 'abi_crate:organza'),
            (['crates/sex-init/src/lib.rs'], 'boot_or_firmware'),
            (['firmware/NVGSP.PAK'], 'boot_or_firmware'),
            (['tools/sexbuild/src/main.rs'], 'boot_or_firmware'),
            (['Cargo.lock'], 'toolchain_or_manifest'),
            (['Cargo.toml'], 'toolchain_or_manifest'),
            (['servers/sexbell/Cargo.lock'], 'cargo_lock'),
            (['sexos_build_spec.toml'], 'toolchain_or_manifest'),
            (['x86_64-sex.json'], 'toolchain_or_manifest'),
            (['.github/workflows/ci.yml'], 'ci_workflow'),
            (['servers/silkbar/src/main.rs'], 'non_hot_restartable:silkbar'),
            (['servers/sexuvc/src/main.rs'], 'non_hot_restartable:sexuvc'),
            (['servers/linen/src/main.rs'], 'non_hot_restartable:linen'),
            (['apps/spindle/src/main.rs'], 'boot_embedded_non_restartable:spindle'),
            (['apps/kaleidoscope/src/main.rs'], 'boot_embedded_non_restartable:kaleidoscope'),
            (['crates/sex-http/src/lib.rs'], 'shared_crate'),
            (['vendor/foo/src/lib.rs'], 'vendor_change'),
            (['scripts/foo.py'], 'scripts_change'),
            (['mystery/file.rs'], 'unknown_path'),
            (['apps/pdf/build.rs'], 'build_script:apps/pdf'),
        ]
        for files, expected in cases:
            with self.subTest(files=files):
                res = self.classify(files)
                self.assertEqual(res['classification'], 'FULL_TRAIN', files)
                self.assertTrue(any(expected in r for r in res['promote_reasons']), (expected, res['promote_reasons']))

    def test_mixed_app_and_kernel_promotes(self):
        res = self.classify(['apps/pdf/src/main.rs', 'kernel/src/ipc.rs'])
        self.assertEqual(res['classification'], 'FULL_TRAIN')
        self.assertTrue(any('kernel_change' in r for r in res['promote_reasons']))

    def test_empty_and_docs_only_promote(self):
        res_empty = self.classify([])
        self.assertEqual(res_empty['classification'], 'FULL_TRAIN')
        self.assertIn('empty_diff', res_empty['promote_reasons'])

        res_docs = self.classify(['docs/ci/X17_TRAIN.md'])
        self.assertEqual(res_docs['classification'], 'FULL_TRAIN')
        self.assertIn('no_swappable_targets', res_docs['promote_reasons'])

    def test_missing_invalid_symlink_and_other_pr_check_manifest(self):
        # Missing check manifest for PR 999999.
        res_missing = self.m.classify_diff(
            ['servers/sexbell/src/main.rs'], repo_root=REPO, pr_number=999999, build_targets=self.targets
        )
        self.assertEqual(res_missing['classification'], 'FULL_TRAIN')
        self.assertIn('missing_check_manifest', res_missing['promote_reasons'])

        # Invalid TOML check manifest.
        bad_toml = Path(self.tmp.name) / 'bad.toml'
        bad_toml.write_text('[[step\nbroken')
        res_bad = self.classify(['servers/sexbell/src/main.rs'], check=bad_toml)
        self.assertEqual(res_bad['classification'], 'FULL_TRAIN')
        self.assertTrue(any('invalid_check_manifest' in r for r in res_bad['promote_reasons']))

        # Valid TOML without steps.
        empty_toml = Path(self.tmp.name) / 'empty.toml'
        empty_toml.write_text('name = "empty"\n')
        res_nostep = self.classify(['servers/sexbell/src/main.rs'], check=empty_toml)
        self.assertEqual(res_nostep['classification'], 'FULL_TRAIN')
        self.assertIn('invalid_check_manifest:no_steps', res_nostep['promote_reasons'])

        # Symlinked check manifest rejected.
        sym_check = Path(self.tmp.name) / 'sym.toml'
        os.symlink(self.valid_check, sym_check)
        res_sym = self.classify(['servers/sexbell/src/main.rs'], check=sym_check)
        self.assertEqual(res_sym['classification'], 'FULL_TRAIN')
        self.assertIn('invalid_check_manifest:symlink', res_sym['promote_reasons'])

        # Touching another PR's check manifest fails closed.
        res_other = self.classify(['servers/sexbell/src/main.rs', 'scripts/x17/checks/pr-1234.toml'], pr=9001)
        self.assertEqual(res_other['classification'], 'FULL_TRAIN')
        self.assertTrue(any('other_pr_check' in r for r in res_other['promote_reasons']))

        # Real repo check manifest pr-1684.toml works without explicit --check.
        res_real = self.m.classify_diff(
            ['apps/pdf/src/main.rs', 'scripts/x17/checks/pr-1684.toml'],
            repo_root=REPO, pr_number=1684, build_targets=self.targets,
        )
        self.assertEqual(res_real['classification'], 'MICRO_TRAIN')
        self.assertEqual(res_real['check_file'], 'scripts/x17/checks/pr-1684.toml')

    def test_path_traversal_and_weird_filenames_fail_closed(self):
        weird = [
            '../kernel/src/main.rs',
            'servers/sexbell/../../kernel/src/main.rs',
            '/etc/passwd',
            '~/secret',
            'C:\\Windows\\System32\\cmd.exe',
            'servers\\sexbell\\src\\main.rs',
            'servers/sexbell/foo\x00bar.rs',
            'servers/sexbell/foo\nbar.rs',
            'servers/sexbell/foo bar.rs',
            'servers/sexbell/foo;rm.rs',
            'servers/sexbell/$(id).rs',
            'servers/sexbell//src/main.rs',
            'servers/sexbell/',
            'servers/sexbell/-rf.rs',
            '',
            ' servers/sexbell/src/main.rs',
            'servers/sexbell/a*b.rs',
        ]
        for path in weird:
            with self.subTest(path=path):
                res = self.classify(['servers/sexbell/src/main.rs', path])
                self.assertEqual(res['classification'], 'FULL_TRAIN', path)
                self.assertTrue(any('invalid_path:' in r for r in res['promote_reasons']), (path, res['promote_reasons']))


class RunnerTest(unittest.TestCase):
    def setUp(self):
        self.m = load_micro_train()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.state_file = self.root / 'state.json'
        self.tether_dir = self.root / 'tether-logs'
        self.tether_dir.mkdir(parents=True, exist_ok=True)
        self.target_dir = self.root / 'target'
        self.baseline_dir = self.root / 'baseline'
        self.out_dir = self.root / 'out'
        self.check_file = str(REPO / 'scripts/x17/checks/pr-1684.toml')

        # Seed fake built ELFs for sexbell, sexnet, and vellum (pdf).
        write_fake_elf(self.target_dir / 'x86_64-sex/release/sexbell', 1024)
        write_fake_elf(self.target_dir / 'x86_64-sex/release/sexnet', 1024)
        write_fake_elf(self.target_dir / 'x86_64-sex-std/release/pdf', 2048)

        # Seed fake x17-proven baseline ELFs.
        write_fake_elf(self.baseline_dir / 'iso_root/servers/sexbell', 1000)
        write_fake_elf(self.baseline_dir / 'iso_root/programs/vellum', 2000)

    def _args(self, **kw):
        defaults = {
            'files': ['servers/sexbell/src/main.rs'],
            'pr': 1684,
            'check': self.check_file,
            'state_file': self.state_file,
            'tether_dir': self.tether_dir,
            'target_dir': self.target_dir,
            'baseline_dir': self.baseline_dir,
            'out': self.out_dir,
        }
        defaults.update(kw)
        return make_args(self.m, **defaults)

    def test_dry_run_receipt_touches_nothing(self):
        out_json = self.root / 'receipt.json'
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = self.m.main([
                'run', '--files', 'servers/sexbell/src/main.rs', '--pr', '1684',
                '--dry-run', '--state-file', str(self.state_file),
                '--tether-dir', str(self.tether_dir), '--target-dir', str(self.target_dir),
                '--baseline-dir', str(self.baseline_dir), '--json', str(out_json),
            ])
        self.assertEqual(rc, 0)
        self.assertFalse(self.state_file.exists())
        rec = json.loads(out_json.read_text())
        self.assertEqual(rec['schema'], 'sexos.x17_micro_train/1')
        self.assertEqual(rec['classification'], 'MICRO_TRAIN')
        self.assertEqual(rec['decision'], 'DRY_RUN')
        self.assertTrue(rec['dry_run'])
        self.assertFalse(rec['passed'])
        self.assertEqual(rec['build_commands'][0]['target'], 'sexbell')
        self.assertIn('push-server', rec['push_commands'][0]['argv'])

    def test_baseline_restore_runs_before_push_and_check(self):
        # Prior PR left sexbell (server) and vellum (program) dirty.
        self.m.save_state(self.state_file, {
            'schema': self.m.STATE_SCHEMA,
            'swaps_since_reboot': 2,
            'dirty_servers': ['sexbell'],
            'dirty_programs': ['vellum'],
            'last_reboot_at': None,
            'history': [],
        })
        events = []

        def fake_runner(argv, env=None, timeout=600, cwd=None):
            if argv[0] == 'cargo':
                events.append(('build', argv))
                return 0, 'ok\n'
            if 'push-server' in argv:
                events.append(('push-server', argv))
                return 0, 'hotswap: ok sexbell pd=10\n'
            if 'push-file' in argv:
                events.append(('push-file', argv))
                return 0, 'push-file: ok /bin/vellum\n'
            if 'run_checks.py' in str(argv[1]):
                events.append(('check', argv))
                return 0, 'passed\n'
            raise AssertionError(f'unexpected cmd: {argv}')

        rc, rec = self.m.run_micro_train(
            self._args(files=['servers/sexnet/src/main.rs']),
            repo_root=REPO, runner=fake_runner, waiter=lambda _d, _s: True,
        )
        self.assertEqual(rc, 0)
        self.assertEqual(rec['decision'], 'PASS')
        self.assertTrue(rec['passed'])

        kinds = [e[0] for e in events]
        # Build -> restore dirty server -> restore dirty program -> push new server -> check
        self.assertEqual(kinds, ['build', 'push-server', 'push-file', 'push-server', 'check'])
        self.assertIn(str(self.baseline_dir / 'iso_root/servers/sexbell'), events[1][1])
        self.assertIn(str(self.baseline_dir / 'iso_root/programs/vellum'), events[2][1])
        self.assertIn('sexnet', events[3][1])
        self.assertEqual(rec['swaps_before'], 2)
        self.assertEqual(rec['swaps_after'], 3)

        saved = self.m.load_state(self.state_file)
        self.assertEqual(saved['dirty_servers'], ['sexnet'])
        self.assertEqual(saved['dirty_programs'], [])

    def test_ten_swap_warm_reboot_guard_and_program_restore(self):
        # At 10 swaps: warm reboot runs (`send restart`), clears dirty_servers, STILL restores dirty_programs!
        self.m.save_state(self.state_file, {
            'schema': self.m.STATE_SCHEMA,
            'swaps_since_reboot': 10,
            'dirty_servers': ['sexbell'],
            'dirty_programs': ['vellum'],
            'last_reboot_at': None,
            'history': [],
        })
        events = []

        def fake_runner(argv, env=None, timeout=600, cwd=None):
            if argv[0] == 'cargo':
                events.append('build')
            elif 'send' in argv and 'restart' in argv:
                events.append('restart')
            elif 'push-file' in argv:
                events.append('restore-vellum')
            elif 'push-server' in argv:
                events.append('push-sexnet')
            elif 'run_checks.py' in str(argv[1]):
                events.append('check')
            return 0, 'ok\n'

        rc, rec = self.m.run_micro_train(
            self._args(files=['servers/sexnet/src/main.rs']),
            repo_root=REPO, runner=fake_runner, waiter=lambda _d, _s: True,
        )
        self.assertEqual(rc, 0)
        self.assertTrue(rec['warm_reboot_required'])
        self.assertTrue(rec['warm_reboot_executed'])
        self.assertIn('swap_limit_reached:10>=10', rec['warm_reboot_reason'])
        # No redundant server baseline restore after reboot, but program baseline restore still ran!
        self.assertEqual(events, ['build', 'restart', 'restore-vellum', 'push-sexnet', 'check'])
        self.assertEqual(rec['swaps_after'], 1)

    def test_batch_exceeding_ten_swaps_triggers_reboot(self):
        self.m.save_state(self.state_file, {
            'schema': self.m.STATE_SCHEMA,
            'swaps_since_reboot': 9,
            'dirty_servers': [],
            'dirty_programs': [],
            'last_reboot_at': None,
            'history': [],
        })
        state = self.m.load_state(self.state_file)
        self.assertEqual(self.m.needs_warm_reboot(state, 1), (False, ''))
        req, reason = self.m.needs_warm_reboot(state, 2)
        self.assertTrue(req)
        self.assertIn('swap_batch_exceeds_limit', reason)

    def test_corrupt_state_file_forces_warm_reboot(self):
        self.state_file.write_text('{not valid json')
        state = self.m.load_state(self.state_file)
        req, reason = self.m.needs_warm_reboot(state, 1)
        self.assertTrue(req)
        self.assertEqual(reason, 'corrupt_state')

    def test_missing_baseline_promotes_in_live_mode(self):
        self.m.save_state(self.state_file, {
            'schema': self.m.STATE_SCHEMA,
            'swaps_since_reboot': 1,
            'dirty_servers': ['sexbell'],
            'dirty_programs': [],
            'last_reboot_at': None,
            'history': [],
        })
        rc, rec = self.m.run_micro_train(
            self._args(baseline_dir=self.root / 'empty-baseline'),
            repo_root=REPO, runner=lambda *_a, **_k: (0, ''), waiter=lambda _d, _s: True,
        )
        self.assertEqual(rc, 2)
        self.assertEqual(rec['decision'], 'PROMOTE_TO_FULL_TRAIN')
        self.assertFalse(rec['passed'])
        self.assertTrue(any('missing_baseline_server:sexbell' in r for r in rec['promote_reasons']))

    def test_hotswap_error_and_reattach_timeout_promote_to_full_train(self):
        # Case 1: hotswap: err returned even if exit code was 0.
        def err_runner(argv, env=None, timeout=600, cwd=None):
            if argv[0] == 'cargo':
                return 0, 'ok\n'
            return 0, 'hotswap: err sexbell pd=10 code=3\n'

        rc, rec = self.m.run_micro_train(self._args(), repo_root=REPO, runner=err_runner, waiter=lambda _d, _s: True)
        self.assertEqual(rc, 2)
        self.assertEqual(rec['decision'], 'PROMOTE_TO_FULL_TRAIN')
        self.assertFalse(rec['passed'])

        # Case 2: tether fails to re-attach after push-server.
        def ok_runner(argv, env=None, timeout=600, cwd=None):
            if argv[0] == 'cargo':
                return 0, 'ok\n'
            if 'push-server' in argv:
                return 0, 'hotswap: ok sexbell pd=10\n'
            raise AssertionError('check must not run when tether failed to re-attach')

        rc2, rec2 = self.m.run_micro_train(self._args(), repo_root=REPO, runner=ok_runner, waiter=lambda _d, _s: False)
        self.assertEqual(rc2, 2)
        self.assertEqual(rec2['decision'], 'PROMOTE_TO_FULL_TRAIN')
        self.assertTrue(any('tether_reattach_timeout' in r for r in rec2['promote_reasons']))

        # Case 3: run_checks.py returns exit 2 (tether down during check).
        def drop_on_check(argv, env=None, timeout=600, cwd=None):
            if 'run_checks.py' in str(argv[1]):
                return 2, 'tether down\n'
            return 0, 'ok\n'

        rc3, rec3 = self.m.run_micro_train(self._args(), repo_root=REPO, runner=drop_on_check, waiter=lambda _d, _s: True)
        self.assertEqual(rc3, 2)
        self.assertEqual(rec3['decision'], 'PROMOTE_TO_FULL_TRAIN')
        self.assertTrue(any('tether_down_during_check' in r for r in rec3['promote_reasons']))

    def test_oversized_elf_promotes_to_full_train(self):
        # Over 8 MiB server limit.
        write_fake_elf(self.target_dir / 'x86_64-sex/release/sexbell', self.m.HOTSWAP_MAX_BYTES + 1)
        rc, rec = self.m.run_micro_train(
            self._args(), repo_root=REPO, runner=lambda *_a, **_k: (0, 'ok\n'), waiter=lambda _d, _s: True,
        )
        self.assertEqual(rc, 2)
        self.assertEqual(rec['decision'], 'PROMOTE_TO_FULL_TRAIN')
        self.assertTrue(any('elf_size_out_of_bounds' in r for r in rec['promote_reasons']))

    def test_check_failure_returns_check_failed_not_pass(self):
        def fail_check(argv, env=None, timeout=600, cwd=None):
            if 'run_checks.py' in str(argv[1]):
                return 1, 'step 1 failed\n'
            return 0, 'ok\n'

        rc, rec = self.m.run_micro_train(self._args(), repo_root=REPO, runner=fail_check, waiter=lambda _d, _s: True)
        self.assertEqual(rc, 1)
        self.assertEqual(rec['decision'], 'CHECK_FAILED')
        self.assertFalse(rec['passed'])

    def test_std_program_resolves_src_root_and_pushes_to_bin(self):
        seen_env = {}
        events = []

        def fake_runner(argv, env=None, timeout=600, cwd=None):
            if len(argv) >= 2 and str(argv[1]).endswith('sex_std_source.py'):
                events.append('std_src')
                return 0, '/fake/std/library\n'
            if argv[0] == 'cargo':
                events.append('build')
                seen_env.update(env or {})
                return 0, 'ok\n'
            if 'push-file' in argv:
                events.append(('push-file', argv))
                return 0, 'push-file: ok /bin/vellum\n'
            if 'run_checks.py' in str(argv[1]):
                events.append('check')
                return 0, 'ok\n'
            raise AssertionError(f'unexpected cmd: {argv}')

        rc, rec = self.m.run_micro_train(
            self._args(files=['apps/pdf/src/main.rs']),
            repo_root=REPO, runner=fake_runner, waiter=lambda _d, _s: True,
        )
        self.assertEqual(rc, 0)
        self.assertEqual(rec['decision'], 'PASS')
        self.assertEqual(seen_env.get('__CARGO_TESTS_ONLY_SRC_ROOT'), '/fake/std/library')
        self.assertEqual(events[0], 'std_src')
        self.assertEqual(events[1], 'build')
        self.assertEqual(events[2][0], 'push-file')
        self.assertIn('/bin/vellum', events[2][1])
        self.assertEqual(events[3], 'check')


if __name__ == '__main__':
    unittest.main()
