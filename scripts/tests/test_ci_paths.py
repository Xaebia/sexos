"""scripts/ci_paths.sh: which narrowed CI jobs a pull request needs (scripts/ci_paths.conf)."""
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

    def run_paths(self,*args):
        return subprocess.run(['bash','scripts/ci_paths.sh',*args],cwd=self.root,check=True,capture_output=True,text=True).stdout.strip()

    def skips(self,event='pull_request'):
        out=subprocess.run(['bash','scripts/ci_paths.sh','--skips',event],cwd=self.root,check=True,capture_output=True,text=True).stdout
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
        run=lambda b:set(filter(None,subprocess.run(['bash','scripts/ci_paths.sh','--skips','merge_group',b],cwd=self.root,check=True,capture_output=True,text=True).stdout.strip().split(',')))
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


if __name__=='__main__':unittest.main()
