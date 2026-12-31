# SPDX-License-Identifier: GPL-3.0-only
"""Hermetic unit tests for scripts/x17/wave_train.py."""
from __future__ import annotations

import importlib.util
import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parent


def load_wave_train():
    spec = importlib.util.spec_from_file_location('x17_wave_train', HERE / 'x17/wave_train.py')
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def make_pr(
    number: int,
    files: list[str],
    *,
    title: str = '',
    state: str = 'OPEN',
    mergeable: str = 'MERGEABLE',
    is_draft: bool = False,
    checks: list[dict] | None = None,
    kernel_delta: int = 0,
    privileged_delta: int = 0,
) -> dict:
    if checks is None:
        checks = [{'name': 'ci', 'status': 'COMPLETED', 'conclusion': 'SUCCESS'}]
    return {
        'number': number,
        'title': title or f'PR {number}',
        'state': state,
        'mergeable': mergeable,
        'isDraft': is_draft,
        'url': f'https://github.com/Xaebia/sexos/pull/{number}',
        'headRefName': f'feat/pr-{number}',
        'headRefOid': 'a' * 40,
        'statusCheckRollup': checks,
        'files': [{'path': p} for p in files],
        'kernel_budget_delta': kernel_delta,
        'privileged_budget_delta': privileged_delta,
    }


class WaveTrainTest(unittest.TestCase):
    def setUp(self):
        self.w = load_wave_train()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tmp_path = Path(self.tmp.name)

    def test_parse_pr_numbers_and_dos_cap(self):
        self.assertEqual(self.w.parse_pr_numbers('1735, 1749,1735 1750'), [1735, 1749, 1750])
        with self.assertRaises(ValueError):
            self.w.parse_pr_numbers('')
        with self.assertRaises(ValueError):
            self.w.parse_pr_numbers('abc')
        with self.assertRaises(ValueError):
            self.w.parse_pr_numbers('0')
        over = ','.join(str(i) for i in range(1, self.w.MAX_PR_COUNT + 2))
        with self.assertRaises(ValueError):
            self.w.parse_pr_numbers(over)

    def test_fetch_open_pr_numbers_limit_cap(self):
        with self.assertRaises(ValueError):
            self.w.fetch_open_pr_numbers(self.w.MAX_PR_COUNT + 1)
        with self.assertRaises(ValueError):
            self.w.fetch_open_pr_numbers(0)

    def test_subprocess_timeout_handled_cleanly(self):
        with mock.patch(
            'subprocess.run',
            side_effect=subprocess.TimeoutExpired(cmd=['gh'], timeout=30),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                self.w._run_gh(['pr', 'view', '1'], timeout=30)
            self.assertIn('timed out', str(ctx.exception))

    def test_filters_conflicting_failing_pending_draft_and_closed(self):
        prs = [
            make_pr(10, ['apps/a.rs']),
            make_pr(11, ['apps/b.rs'], mergeable='CONFLICTING'),
            make_pr(12, ['apps/c.rs'], mergeable='UNKNOWN'),
            make_pr(
                13,
                ['apps/d.rs'],
                checks=[{'name': 'build', 'status': 'COMPLETED', 'conclusion': 'FAILURE'}],
            ),
            make_pr(
                14,
                ['apps/e.rs'],
                checks=[{'name': 'x17', 'status': 'IN_PROGRESS', 'conclusion': None}],
            ),
            make_pr(15, ['apps/f.rs'], is_draft=True),
            make_pr(16, ['apps/g.rs'], state='CLOSED'),
        ]
        plan = self.w.build_plan(prs, repo_root=self.tmp_path)
        self.assertEqual(plan['summary']['ready_prs'], 1)
        self.assertEqual(plan['waves'][0]['prs'], [10])
        blocked = {b['number']: b['reasons'] for b in plan['blocked']}
        self.assertEqual(set(blocked.keys()), {11, 12, 13, 14, 15, 16})
        self.assertIn('mergeable:CONFLICTING', blocked[11])
        self.assertIn('mergeable:UNKNOWN', blocked[12])
        self.assertTrue(any(r.startswith('ci_failing:build') for r in blocked[13]))
        self.assertTrue(any(r.startswith('ci_pending:x17') for r in blocked[14]))
        self.assertIn('draft', blocked[15])
        self.assertIn('state:CLOSED', blocked[16])

        # --allow-pending admits #14.
        plan_pending = self.w.build_plan(prs, repo_root=self.tmp_path, allow_pending=True)
        self.assertEqual(plan_pending['summary']['ready_prs'], 2)
        self.assertEqual(plan_pending['waves'][0]['prs'], [10, 14])

        # --include-unready keeps all PRs.
        plan_all = self.w.build_plan(prs, repo_root=self.tmp_path, include_unready=True)
        self.assertEqual(plan_all['summary']['ready_prs'], 7)
        self.assertEqual(plan_all['summary']['blocked_prs'], 0)

    def test_soft_vs_hard_overlap_separation(self):
        prs = [
            make_pr(
                101,
                [
                    'servers/sexbell/src/main.rs',
                    'Cargo.lock',
                    'spec/abi_inputs.d/crates__sex-pdx__src__lib.rs.sha256',
                    'scripts/self_wait_pins.d/a.pin',
                    'spec/kernel_budget/2026-12-24-a.toml',
                    'spec/privileged_budget/2026-12-24-a.toml',
                ],
            ),
            make_pr(
                102,
                [
                    'servers/denim/src/main.rs',
                    'Cargo.lock',
                    'spec/abi_inputs.d/crates__sex-pdx__src__lib.rs.sha256',
                    'scripts/self_wait_pins.d/a.pin',
                    'spec/kernel_budget/2026-12-24-a.toml',
                    'spec/privileged_budget/2026-12-24-a.toml',
                ],
            ),
            make_pr(
                103,
                [
                    'servers/sexbell/src/main.rs',
                ],
            ),
        ]
        plan = self.w.build_plan(prs, repo_root=self.tmp_path)
        self.assertEqual(plan['summary']['wave_count'], 2)
        wave1 = plan['waves'][0]
        wave2 = plan['waves'][1]
        self.assertEqual(wave1['prs'], [101, 102])
        self.assertEqual(wave1['hard_overlaps'], {})
        self.assertEqual(
            set(wave1['soft_overlaps'].keys()),
            {
                'Cargo.lock',
                'spec/abi_inputs.d/crates__sex-pdx__src__lib.rs.sha256',
                'scripts/self_wait_pins.d/a.pin',
                'spec/kernel_budget/2026-12-24-a.toml',
                'spec/privileged_budget/2026-12-24-a.toml',
            },
        )
        self.assertEqual(wave2['prs'], [103])
        self.assertEqual(wave2['hard_overlaps'], {})

    def test_welsh_powell_largest_degree_first_and_shrinking_budget_order(self):
        # PR 200 conflicts with 201 and 202 (degree 2).
        # Within wave 1, shrinking PR 203 (-50) must be ordered before growing PR 201 (+30) and 202 (+10).
        prs = [
            make_pr(201, ['a.rs', 'b.rs'], kernel_delta=30),
            make_pr(202, ['a.rs', 'c.rs'], kernel_delta=10),
            make_pr(200, ['b.rs', 'c.rs'], kernel_delta=5),
            make_pr(203, ['d.rs'], kernel_delta=-50),
        ]
        plan = self.w.build_plan(
            prs,
            repo_root=self.tmp_path,
            budgets={'kernel_code_budget': 1000, 'privileged_code_budget': 2000},
            kernel_headroom=0,
        )
        self.assertEqual(plan['summary']['wave_count'], 3)
        # Wave 1 gets 200 (degree 2, first colored) and 203 (disjoint from 200), ordered shrinking first!
        self.assertEqual(plan['waves'][0]['prs'], [203, 200])
        traj1 = plan['waves'][0]['budget_trajectory']
        self.assertEqual(traj1[0]['cumulative_kernel_delta'], -50)
        self.assertEqual(traj1[1]['cumulative_kernel_delta'], -45)
        self.assertEqual(traj1[1]['kernel_budget_after'], 955)
        self.assertFalse(plan['summary']['over_budget'])

        # 201 and 202 conflict on a.rs, so they split into separate waves (2 and 3).
        self.assertEqual(plan['waves'][1]['prs'], [202])
        self.assertEqual(plan['waves'][2]['prs'], [201])

    def test_welsh_powell_three_waves_and_strict_budget_exit_2(self):
        prs = [
            make_pr(301, ['shared.rs'], kernel_delta=100),
            make_pr(302, ['shared.rs'], kernel_delta=-20),
            make_pr(303, ['other.rs'], kernel_delta=50),
        ]
        fixture = self.tmp_path / 'prs.json'
        fixture.write_text(json.dumps({
            'budgets': {'kernel_code_budget': 18000, 'privileged_code_budget': 22000},
            'prs': prs,
        }), encoding='utf-8')
        manifest = self.tmp_path / 'manifest.json'

        out = io.StringIO()
        with redirect_stdout(out):
            rc = self.w.main([
                '--from-json', str(fixture),
                '--kernel-headroom', '80',
                '--strict-budget',
                '--write-manifest', str(manifest),
                '--json',
            ])
        self.assertEqual(rc, 2)
        payload = json.loads(out.getvalue())
        self.assertTrue(payload['summary']['over_budget'])
        self.assertEqual(payload['summary']['wave_count'], 2)
        # Wave 1 gets 302 (-20) and 303 (+50) -> +30 cumulative (within 80).
        self.assertEqual(payload['waves'][0]['prs'], [302, 303])
        # Wave 2 gets 301 (+100) -> +130 cumulative (exceeds 80).
        self.assertEqual(payload['waves'][1]['prs'], [301])
        self.assertTrue(payload['waves'][1]['budget_trajectory'][0]['over_budget'])
        self.assertTrue(manifest.is_file())
        saved = json.loads(manifest.read_text(encoding='utf-8'))
        self.assertEqual(saved['schema'], self.w.SCHEMA)

    def test_check_discovery_and_micro_train_command_generation(self):
        checks_dir = self.tmp_path / 'scripts/x17/checks'
        checks_dir.mkdir(parents=True)
        (checks_dir / 'pr-1735.toml').write_text('name = "pr-1735"\n', encoding='utf-8')

        prs = [
            make_pr(1735, ['servers/sexbell/src/main.rs']),
            make_pr(1749, ['servers/denim/src/main.rs']),
        ]
        plan = self.w.build_plan(prs, repo_root=self.tmp_path)
        w1 = plan['waves'][0]
        self.assertEqual(w1['check_files']['1735'], 'scripts/x17/checks/pr-1735.toml')
        self.assertIsNone(w1['check_files']['1749'])
        cmd_1735 = w1['micro_train_cmd'][0]
        cmd_1749 = w1['micro_train_cmd'][1]
        self.assertIn('scripts/x17/micro_train.py run --pr 1735', cmd_1735)
        self.assertIn('--check scripts/x17/checks/pr-1735.toml', cmd_1735)
        self.assertIn('--dry-run', cmd_1735)
        self.assertIn('scripts/x17/micro_train.py run --pr 1749', cmd_1749)
        self.assertNotIn('--check', cmd_1749)

    def test_extract_budget_deltas_from_diff(self):
        diff = """\
diff --git a/spec/kernel_budget/2026-12-24-cut.toml b/spec/kernel_budget/2026-12-24-cut.toml
new file mode 100644
--- /dev/null
+++ b/spec/kernel_budget/2026-12-24-cut.toml
@@ -0,0 +1,2 @@
+change = -120
+reason = "Moved out"
diff --git a/spec/privileged_budget/2026-12-24-grow.toml b/spec/privileged_budget/2026-12-24-grow.toml
new file mode 100644
--- /dev/null
+++ b/spec/privileged_budget/2026-12-24-grow.toml
@@ -0,0 +1,2 @@
+change = +45
+reason = "Needed"
"""
        dk, dp = self.w._extract_budget_deltas_from_diff(diff)
        self.assertEqual(dk, -120)
        self.assertEqual(dp, 45)

    def test_repo_budgets_auto_read_from_spec(self):
        budgets = self.w.load_repo_budgets(REPO)
        self.assertGreater(budgets['kernel_code_budget'], 0)
        self.assertGreater(budgets['privileged_code_budget'], 0)

    def test_malformed_json_fails_safely(self):
        bad = self.tmp_path / 'bad.json'
        bad.write_text('{not valid json', encoding='utf-8')
        err = io.StringIO()
        with redirect_stderr(err):
            rc = self.w.main(['--from-json', str(bad)])
        self.assertEqual(rc, 1)
        self.assertIn('malformed JSON', err.getvalue())

        wrong_shape = self.tmp_path / 'shape.json'
        wrong_shape.write_text('{"foo": "bar"}', encoding='utf-8')
        err2 = io.StringIO()
        with redirect_stderr(err2):
            rc2 = self.w.main(['--from-json', str(wrong_shape)])
        self.assertEqual(rc2, 1)

    def test_markdown_output_contains_waves_cmds_and_blocked(self):
        prs = [
            make_pr(1, ['servers/sexbell/src/main.rs', 'Cargo.lock'], title='Bell fix'),
            make_pr(2, ['servers/denim/src/main.rs', 'Cargo.lock'], title='Denim fix'),
            make_pr(3, ['kernel/src/main.rs'], mergeable='CONFLICTING', title='Kernel wip'),
        ]
        fixture = self.tmp_path / 'md.json'
        fixture.write_text(json.dumps(prs), encoding='utf-8')
        out = io.StringIO()
        with redirect_stdout(out):
            rc = self.w.main(['--from-json', str(fixture)])
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn('# x17 Wave-Train Plan', text)
        self.assertIn('## Wave 1: #1, #2', text)
        self.assertIn('Cargo.lock', text)
        self.assertIn('python3 scripts/x17/micro_train.py run --pr 1', text)
        self.assertIn('## Blocked PRs', text)
        self.assertIn('mergeable:CONFLICTING', text)

    def test_kernel_and_privileged_loc_deltas_from_file_stats(self):
        # Set up a temporary spec/privileged/crates.toml
        priv_dir = self.tmp_path / 'spec/privileged'
        priv_dir.mkdir(parents=True)
        (priv_dir / 'crates.toml').write_text(
            '[sex-iommu]\ncount = "all"\n[sex-pdx]\ncount = ["program_image"]\n',
            encoding='utf-8',
        )
        prs = [
            {
                'number': 501,
                'title': 'Shrink kernel',
                'state': 'OPEN',
                'mergeable': 'MERGEABLE',
                'statusCheckRollup': [{'name': 'ci', 'status': 'COMPLETED', 'conclusion': 'SUCCESS'}],
                'files': [
                    {'path': 'kernel/src/console.rs', 'additions': 10, 'deletions': 60},
                    {'path': 'crates/sex-iommu/src/lib.rs', 'additions': 5, 'deletions': 0},
                    # Unlisted module in sex-pdx should NOT count
                    {'path': 'crates/sex-pdx/src/other.rs', 'additions': 100, 'deletions': 0},
                    # Bool additions/deletions must be rejected
                    {'path': 'kernel/src/bad.rs', 'additions': True, 'deletions': False},
                ],
            },
            {
                'number': 502,
                'title': 'Grow kernel',
                'state': 'OPEN',
                'mergeable': 'MERGEABLE',
                'statusCheckRollup': [{'name': 'ci', 'status': 'COMPLETED', 'conclusion': 'SUCCESS'}],
                'files': [
                    {'path': 'kernel/src/smp.rs', 'additions': 80, 'deletions': 10},
                ],
            },
        ]
        fixture = self.tmp_path / 'loc.json'
        fixture.write_text(json.dumps(prs), encoding='utf-8')
        plan = self.w.build_plan(prs, repo_root=self.tmp_path, kernel_headroom=10)
        # Shrinking PR 501 (-50 kernel, -45 privileged) must be ordered before growing PR 502 (+70 kernel, +70 privileged).
        self.assertEqual(plan['waves'][0]['prs'], [501, 502])
        traj = plan['waves'][0]['budget_trajectory']
        self.assertEqual(traj[0]['kernel_delta'], -50)
        self.assertEqual(traj[0]['privileged_delta'], -45)
        self.assertEqual(traj[1]['kernel_delta'], 70)
        self.assertEqual(traj[1]['cumulative_kernel_delta'], 20)
        self.assertTrue(plan['summary']['over_budget'])

        # Confirm --strict-budget exits 2 with real file-stat deltas.
        out = io.StringIO()
        with redirect_stdout(out):
            rc = self.w.main(['--from-json', str(fixture), '--kernel-headroom', '10', '--strict-budget', '--json'])
        self.assertEqual(rc, 2)

    def test_format_micro_train_cmd_always_emits_files_and_blocks_option_injection(self):
        empty_pr = make_pr(600, [])
        cmd_empty = self.w.format_micro_train_cmd(empty_pr)
        self.assertEqual(
            cmd_empty,
            'python3 scripts/x17/micro_train.py run --pr 600 --files --dry-run',
        )

        evil_pr = self.w.normalize_pr(
            make_pr(601, ['--json', '-rf', 'servers/sexbell/src/main.rs']),
            repo_root=self.tmp_path,
        )
        evil_pr['check_file'] = '--evil-flag'
        cmd_evil = self.w.format_micro_train_cmd(evil_pr)
        self.assertNotIn('--json', cmd_evil)
        self.assertNotIn(' -rf', cmd_evil)
        self.assertNotIn('--evil-flag', cmd_evil)
        self.assertNotIn('--check', cmd_evil)
        self.assertIn('servers/sexbell/src/main.rs', cmd_evil)

    def test_validate_repo_and_timeout_guards(self):
        self.assertEqual(self.w.validate_repo('Xaebia/sexos'), 'Xaebia/sexos')
        for bad_repo in ('--evil/repo', 'no-slash', 'a/b/c', 'a b/c'):
            with self.assertRaises(ValueError):
                self.w.validate_repo(bad_repo)
        for bad_timeout in (0, -5, True):
            with self.assertRaises(ValueError):
                self.w.validate_timeout(bad_timeout)

        err = io.StringIO()
        with redirect_stderr(err):
            rc = self.w.main(['--prs', '1', '--repo=--flag/bad'])
        self.assertEqual(rc, 1)

        err2 = io.StringIO()
        with redirect_stderr(err2):
            rc2 = self.w.main(['--prs', '1', '--timeout', '0'])
        self.assertEqual(rc2, 1)

    def test_path_normalization_conflicts_and_soft_overlaps(self):
        self.assertTrue(self.w.is_soft_overlap_path('./Cargo.lock'))
        self.assertTrue(self.w.is_soft_overlap_path(r'spec\kernel_budget\a.toml'))
        self.assertEqual(self.w.normalize_path(r'.//servers\\a.rs'), 'servers/a.rs')
        prs = [
            make_pr(701, ['./servers//a.rs', './Cargo.lock']),
            make_pr(702, ['servers/a.rs', 'Cargo.lock']),
        ]
        plan = self.w.build_plan(prs, repo_root=self.tmp_path)
        # ./servers//a.rs and servers/a.rs MUST conflict -> 2 waves.
        self.assertEqual(plan['summary']['wave_count'], 2)

    def test_duplicate_pr_numbers_rejected(self):
        prs = [make_pr(800, ['a.rs']), make_pr(800, ['b.rs'])]
        with self.assertRaises(ValueError) as ctx:
            self.w.build_plan(prs, repo_root=self.tmp_path)
        self.assertIn('duplicate PR number: 800', str(ctx.exception))

    def test_fetch_open_pr_numbers_rejects_bool_and_non_positive(self):
        fake = json.dumps([
            {'number': 42},
            {'number': True},
            {'number': False},
            {'number': 0},
            {'number': -3},
            {'number': '99'},
            'bad',
        ])
        with mock.patch.object(self.w, '_run_gh', return_value=fake):
            nums = self.w.fetch_open_pr_numbers(10)
        self.assertEqual(nums, [42])


if __name__ == '__main__':
    unittest.main()
