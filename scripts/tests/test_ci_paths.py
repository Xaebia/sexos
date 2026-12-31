"""scripts/ci_paths.sh: which narrowed CI jobs a pull request needs (scripts/ci_paths.conf)."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[2]
CONF="""# comment
llvm-sexos  crates/sex-std/*
llvm-sexos  Cargo.lock
truth       -apps/*
truth       -docs/handoff/ledger/*
latency     +apps/spindle/*
latency     -apps/*
latency     -docs/handoff/ledger/*
"""


def _clean_env(extra=None):
    env=dict(os.environ)
    env.pop('SEXOS_CI_SCOPED_PLANNER',None)
    env.pop('SEXOS_CI_PYTHON',None)
    if extra:
        env.update(extra)
    return env


class CiPaths(unittest.TestCase):
    def setUp(self):
        self.dir=tempfile.TemporaryDirectory();self.addCleanup(self.dir.cleanup)
        self.root=Path(self.dir.name)
        (self.root/'scripts').mkdir();shutil.copyfile(ROOT/'scripts/ci_paths.sh',self.root/'scripts/ci_paths.sh')
        (self.root/'scripts/ci_paths.conf').write_text(CONF)
        for f in ('apps/quil/src/main.rs','apps/spindle/src/main.rs','crates/sex-std/src/lib.rs','kernel/src/lib.rs','docs/handoff/ledger/a.md'):
            (self.root/f).parent.mkdir(parents=True,exist_ok=True);(self.root/f).write_text('a\n')
        self.git('init','-q');self.git('add','.');self.git('-c','user.name=t','-c','user.email=t@t','commit','-qm','base')

    def git(self,*args):
        subprocess.run(['git',*args],cwd=self.root,check=True,capture_output=True)

    def change(self,*paths):
        for p in paths:
            (self.root/p).parent.mkdir(parents=True,exist_ok=True);(self.root/p).write_text('changed\n')
        self.git('add','.');self.git('-c','user.name=t','-c','user.email=t@t','commit','-qm','change')

    def run_paths(self,*args,env=None):
        return subprocess.run(['bash','scripts/ci_paths.sh',*args],cwd=self.root,env=_clean_env(env),check=True,capture_output=True,text=True).stdout.strip()

    def skips(self,event='pull_request',env=None):
        out=subprocess.run(['bash','scripts/ci_paths.sh','--skips',event],cwd=self.root,env=_clean_env(env),check=True,capture_output=True,text=True).stdout
        out=out.strip();self.assertTrue(out.startswith(',') and out.endswith(','),repr(out))
        return set(filter(None,out.split(',')))

    def test_an_app_only_change_skips_system_jobs(self):
        self.change('apps/quil/src/main.rs','docs/handoff/ledger/2026-12-05-x.md')
        self.assertEqual(self.skips(),{'llvm-sexos','truth','latency'})
        self.assertEqual(self.run_paths('latency','pull_request'),'false')

    def test_an_app_a_system_job_launches_runs_it(self):
        self.change('apps/spindle/src/main.rs')
        self.assertEqual(self.skips(),{'llvm-sexos','truth'})

    def test_any_file_no_line_names_runs_every_system_job(self):
        self.change('apps/quil/src/main.rs','kernel/src/lib.rs')
        self.assertEqual(self.skips(),{'llvm-sexos'})

    def test_plain_patterns_run_a_job_only_for_its_inputs(self):
        self.change('crates/sex-std/src/lib.rs')
        self.assertEqual(self.run_paths('llvm-sexos','pull_request'),'true')
        self.assertEqual(self.skips(),set())

    def test_a_merge_queue_batch_compares_with_its_base(self):
        base=subprocess.run(['git','rev-parse','HEAD'],cwd=self.root,check=True,capture_output=True,text=True).stdout.strip()
        self.change('kernel/src/lib.rs');self.change('apps/quil/src/main.rs')
        run=lambda b:set(filter(None,subprocess.run(['bash','scripts/ci_paths.sh','--skips','merge_group',b],cwd=self.root,env=_clean_env(),check=True,capture_output=True,text=True).stdout.strip().split(',')))
        self.assertEqual(run(base),{'llvm-sexos'})  # the batch's kernel change counts
        self.assertEqual(run('HEAD^1'),{'llvm-sexos','truth','latency'})
        self.assertEqual(run('unreadable'),set())

    def test_other_events_skip_nothing(self):
        self.change('apps/quil/src/main.rs')
        for event in ('push','schedule','workflow_dispatch'):
            self.assertEqual(self.skips(event),set())
            self.assertEqual(self.run_paths('truth',event),'true')

    def test_every_narrowed_job_is_a_ci_job_and_skippable_in_build(self):
        """The real conf names only jobs ci.yml has, and each of those jobs reads the skip list."""
        ci=(ROOT/'.github/workflows/ci.yml').read_text()
        jobs={l.split()[0] for l in (ROOT/'scripts/ci_paths.conf').read_text().splitlines() if l.strip() and not l.startswith('#')}
        for job in jobs:
            self.assertRegex(ci,rf'(?m)^  {re.escape(job)}:$',job)
            if job=='llvm-sexos':continue
            block=re.search(rf'(?ms)^  {re.escape(job)}:$\n(.*?)^  \S',ci)[1]
            self.assertIn(f"',{job},'",block,f'{job} must skip itself when ci_paths.sh --skips lists it')

    def test_the_generated_app_lines_are_current(self):
        """scripts/ci/gate_programs.py --write keeps each gate job's app list in step with
        the programs its scripts launch."""
        r=subprocess.run(['python3',str(ROOT/'scripts/ci/gate_programs.py'),'--check'],capture_output=True,text=True)
        self.assertEqual(r.returncode,0,r.stderr+r.stdout)

    def test_the_real_conf_skips_web_gates_for_a_reading_app_only_change(self):
        """An app-only change runs the gate jobs that launch that app and skips the rest."""
        conf=(ROOT/'scripts/ci_paths.conf').read_text()
        (self.root/'scripts/ci_paths.conf').write_text(conf)
        self.git('add','.');self.git('-c','user.name=t','-c','user.email=t@t','commit','-qm','real conf')
        self.change('apps/gossip/src/main.rs')
        skips=self.skips('pull_request')
        self.assertNotIn('reading',skips)
        for job in ('web','media','editor','places','productivity','documents-pictures','devices','profiles'):
            self.assertIn(job,skips)
        self.change('apps/term/src/main.rs')
        self.assertNotIn('web',self.skips('pull_request'))


class TestCiPathsScopedPlanner(unittest.TestCase):
    """Integration tests for `--scoped-planner` / `SEXOS_CI_SCOPED_PLANNER=1` in `scripts/ci_paths.sh`."""

    SCOPED_QEMU_GATES={
        'boot','crossdress-linux','denim-double','desktop','devices',
        'documents-pictures','editor','input-payload-proof','js-jit',
        'latency','media','places','productivity','profiles','programs',
        'reading','recording','terminal-editor','truth','web',
    }

    def setUp(self):
        self.dir=tempfile.TemporaryDirectory();self.addCleanup(self.dir.cleanup)
        self.root=Path(self.dir.name)
        (self.root/'scripts').mkdir()
        shutil.copyfile(ROOT/'scripts/ci_paths.sh',self.root/'scripts/ci_paths.sh')
        shutil.copyfile(ROOT/'scripts/ci_paths.conf',self.root/'scripts/ci_paths.conf')
        shutil.copyfile(ROOT/'scripts/ci_scoped_gates.py',self.root/'scripts/ci_scoped_gates.py')
        (self.root/'spec/abi_inputs.d').mkdir(parents=True)
        (self.root/'spec/abi_inputs.d/crates__silkbar-model__src__civil_clock.rs.sha256').write_text(
            '0'*64+'  crates/silkbar-model/src/civil_clock.rs\n',
            encoding='utf-8',
        )
        for f in (
            'Cargo.lock',
            'apps/gossip/src/main.rs',
            'servers/sex-media-srv/src/main.rs',
            'kernel/src/ipc.rs',
            'crates/sex-pdx/src/lib.rs',
            'crates/silkbar-model/src/civil_clock.rs',
        ):
            p=self.root/f
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_text('base\n',encoding='utf-8')
        self.seq=0
        self.git('init','-q')
        self.git('add','.')
        self.git('-c','user.name=t','-c','user.email=t@t','commit','-qm','base')

    def git(self,*args):
        return subprocess.run(['git',*args],cwd=self.root,check=True,capture_output=True,text=True).stdout.strip()

    def change(self,*paths):
        self.seq+=1
        for p in paths:
            target=self.root/p
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_text(f'change-{self.seq}\n',encoding='utf-8')
        self.git('add','.')
        self.git('-c','user.name=t','-c','user.email=t@t','commit','-qm',f'change {self.seq}')

    def run_raw(self,*args,env=None):
        return subprocess.run(
            ['bash','scripts/ci_paths.sh',*args],
            cwd=self.root,
            env=_clean_env(env),
            check=True,
            capture_output=True,
            text=True,
        )

    def parse_skips(self,stdout):
        out=stdout.strip()
        self.assertTrue(out.startswith(',') and out.endswith(','),repr(out))
        return set(filter(None,out.split(',')))

    def test_default_mode_preserves_legacy_behavior_for_organ_server_change(self):
        self.change('servers/sex-media-srv/src/main.rs')
        default_skips=self.parse_skips(self.run_raw('--skips','pull_request').stdout)
        explicit_off=self.parse_skips(self.run_raw('--skips','pull_request',env={'SEXOS_CI_SCOPED_PLANNER':'0'}).stdout)
        self.assertEqual(default_skips,explicit_off)
        # Legacy mode does not narrow server changes; all 20 QEMU gates stay unskipped.
        self.assertEqual(default_skips & self.SCOPED_QEMU_GATES,set())
        self.assertEqual(default_skips,{'llvm-sexos','native-cargo','native-rustc','wild-linker'})
        self.assertEqual(self.run_raw('web','pull_request').stdout.strip(),'true')

    def test_scoped_planner_single_app_skips_unrelated_gates(self):
        self.change('apps/gossip/src/main.rs')
        skips_env=self.parse_skips(
            self.run_raw('--skips','pull_request',env={'SEXOS_CI_SCOPED_PLANNER':'1'}).stdout
        )
        skips_flag_first=self.parse_skips(
            self.run_raw('--scoped-planner','--skips','pull_request').stdout
        )
        skips_flag_after=self.parse_skips(
            self.run_raw('--skips','--scoped-planner','pull_request').stdout
        )
        self.assertEqual(skips_env,skips_flag_first)
        self.assertEqual(skips_env,skips_flag_after)

        self.assertNotIn('reading',skips_env)
        for gate in ('boot','desktop','devices','documents-pictures','editor','js-jit','latency','media','places','productivity','profiles','truth','web'):
            self.assertIn(gate,skips_env)
        self.assertEqual(self.run_raw('reading','pull_request',env={'SEXOS_CI_SCOPED_PLANNER':'1'}).stdout.strip(),'true')
        self.assertEqual(self.run_raw('web','pull_request',env={'SEXOS_CI_SCOPED_PLANNER':'1'}).stdout.strip(),'false')
        self.assertEqual(self.run_raw('--scoped-planner','llvm-sexos','pull_request').stdout.strip(),'false')

    def test_scoped_planner_narrows_organ_server_change(self):
        self.change('servers/sex-media-srv/src/main.rs')
        skips=self.parse_skips(
            self.run_raw('--skips','pull_request',env={'SEXOS_CI_SCOPED_PLANNER':'1'}).stdout
        )
        required_media={'documents-pictures','media','programs','recording','truth'}
        self.assertEqual(skips & required_media,set())
        for skipped in ('boot','crossdress-linux','denim-double','desktop','devices','editor','input-payload-proof','js-jit','latency','places','productivity','profiles','reading','terminal-editor','web'):
            self.assertIn(skipped,skips)
        self.assertEqual(self.run_raw('media','pull_request',env={'SEXOS_CI_SCOPED_PLANNER':'1'}).stdout.strip(),'true')
        self.assertEqual(self.run_raw('web','pull_request',env={'SEXOS_CI_SCOPED_PLANNER':'1'}).stdout.strip(),'false')

    def test_scoped_planner_kernel_change_enforces_full_qemu_suite(self):
        self.change('apps/gossip/src/main.rs','kernel/src/ipc.rs')
        res=self.run_raw('--skips','pull_request',env={'SEXOS_CI_SCOPED_PLANNER':'1'})
        skips=self.parse_skips(res.stdout)
        self.assertEqual(skips & self.SCOPED_QEMU_GATES,set())
        self.assertIn('full_fallback=true',res.stderr)
        self.assertEqual(self.run_raw('web','pull_request',env={'SEXOS_CI_SCOPED_PLANNER':'1'}).stdout.strip(),'true')

    def test_scoped_planner_abi_and_pinned_abi_inputs_enforce_full_qemu_suite(self):
        self.change('crates/sex-pdx/src/lib.rs')
        skips_pdx=self.parse_skips(
            self.run_raw('--skips','pull_request',env={'SEXOS_CI_SCOPED_PLANNER':'1'}).stdout
        )
        self.assertEqual(skips_pdx & self.SCOPED_QEMU_GATES,set())
        self.assertNotIn('llvm-sexos',skips_pdx)

        self.change('crates/silkbar-model/src/civil_clock.rs')
        skips_pinned=self.parse_skips(
            self.run_raw('--scoped-planner','--skips','pull_request').stdout
        )
        self.assertEqual(skips_pinned & self.SCOPED_QEMU_GATES,set())

    def test_scoped_planner_unknown_path_enforces_full_qemu_suite(self):
        self.change('crates/brand-new-unknown/src/lib.rs')
        skips=self.parse_skips(
            self.run_raw('--skips','pull_request',env={'SEXOS_CI_SCOPED_PLANNER':'1'}).stdout
        )
        self.assertEqual(skips & self.SCOPED_QEMU_GATES,set())

    def test_scoped_planner_merge_group_base_and_non_pr_events(self):
        base=self.git('rev-parse','HEAD')
        self.change('kernel/src/ipc.rs')
        self.change('apps/gossip/src/main.rs')

        batch_skips=self.parse_skips(
            self.run_raw('--scoped-planner','--skips','merge_group',base).stdout
        )
        self.assertEqual(batch_skips & self.SCOPED_QEMU_GATES,set())

        head_only_skips=self.parse_skips(
            self.run_raw('--scoped-planner','--skips','merge_group','HEAD^1').stdout
        )
        self.assertNotIn('reading',head_only_skips)
        self.assertIn('web',head_only_skips)

        # Unreadable base ref must fail-safe to empty skips (full suite, including toolchains).
        self.assertEqual(
            self.parse_skips(self.run_raw('--scoped-planner','--skips','merge_group','unreadable').stdout),
            set(),
        )

        for event in ('push','schedule','workflow_dispatch'):
            self.assertEqual(
                self.parse_skips(self.run_raw('--skips',event,env={'SEXOS_CI_SCOPED_PLANNER':'1'}).stdout),
                set(),
            )
            self.assertEqual(
                self.run_raw('--scoped-planner','web',event).stdout.strip(),
                'true',
            )

    def test_scoped_planner_fails_safe_to_empty_skips_when_python_or_planner_fails(self):
        self.change('apps/gossip/src/main.rs')

        # 1. Unavailable Python binary.
        res_no_py=self.run_raw(
            '--skips','pull_request',
            env={'SEXOS_CI_SCOPED_PLANNER':'1','SEXOS_CI_PYTHON':'/nonexistent/python3'},
        )
        self.assertEqual(self.parse_skips(res_no_py.stdout),set())
        self.assertEqual(
            self.run_raw('web','pull_request',env={'SEXOS_CI_SCOPED_PLANNER':'1','SEXOS_CI_PYTHON':'/nonexistent/python3'}).stdout.strip(),
            'true',
        )

        # 2. Planner script exits non-zero.
        (self.root/'scripts/ci_scoped_gates.py').write_text('import sys\nsys.exit(42)\n',encoding='utf-8')
        res_crash=self.run_raw('--scoped-planner','--skips','pull_request')
        self.assertEqual(self.parse_skips(res_crash.stdout),set())
        self.assertEqual(self.run_raw('--scoped-planner','web','pull_request').stdout.strip(),'true')

        # 3. Planner emits malformed skip_csv.
        (self.root/'scripts/ci_scoped_gates.py').write_text('print("skip_csv=malformed")\n',encoding='utf-8')
        res_bad=self.run_raw('--skips','pull_request',env={'SEXOS_CI_SCOPED_PLANNER':'1'})
        self.assertEqual(self.parse_skips(res_bad.stdout),set())

        # 4. Planner script missing altogether.
        (self.root/'scripts/ci_scoped_gates.py').unlink()
        res_missing=self.run_raw('--skips','pull_request',env={'SEXOS_CI_SCOPED_PLANNER':'1'})
        self.assertEqual(self.parse_skips(res_missing.stdout),set())
        self.assertEqual(self.run_raw('web','pull_request',env={'SEXOS_CI_SCOPED_PLANNER':'1'}).stdout.strip(),'true')


if __name__=='__main__':unittest.main()
