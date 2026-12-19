"""Two branches that each add a self-wait pin merge without a conflict.

GitHub's merges ignore .gitattributes merge drivers, so the pins are one file
each (scripts/self_wait_pins.d/KIND-HASH.py): parallel pins are new files.
"""
import ast
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
import self_wait_pins  # noqa: E402

KINDS={'timed':3,'observer':3,'tree':3,'acpi':3}


def git(cwd,*args):
    return subprocess.run(['git','-c','user.name=t','-c','user.email=t@t',*args],cwd=cwd,check=True,capture_output=True,text=True)


def pin_file(tup,why):
    # The same naming self_wait_pin.py add uses.
    import hashlib
    key=hashlib.sha256(repr(tup).encode()).hexdigest()[:16]
    return f'{tup[0]}-{key}.py',f'# SPDX-License-Identifier: GPL-3.0-only\n# {why}\nPIN = {tup!r}\n'


class PinsMerge(unittest.TestCase):
    def test_every_pin_file_holds_one_well_formed_pin_named_by_its_hash(self):
        files=sorted(self_wait_pins.DIR.glob('*.py'))
        self.assertTrue(files)
        for path in files:
            tup=self_wait_pins.pin_of(path.read_text())
            self.assertIn(tup[0],KINDS,path)
            self.assertEqual(len(tup),KINDS[tup[0]],path)
            self.assertEqual(pin_file(tup,'x')[0],path.name,'rename the file to its hash: '+path.name)
        self.assertEqual(len(self_wait_pins.PINS),len(files))
        self.assertFalse((ROOT/'scripts/self_wait_pins.py').read_text().count("PINS = (\n"),'pins live in self_wait_pins.d')

    def test_add_writes_one_file(self):
        import self_wait_pin
        name,text=self_wait_pin.pin_file('timed','a/b.rs','f'*64,'why  it\nis safe')
        self.assertEqual(self_wait_pins.pin_of(text),('timed','a/b.rs','f'*64))
        self.assertEqual(name,pin_file(('timed','a/b.rs','f'*64),'')[0])
        name,text=self_wait_pin.pin_file('acpi','-',('a'*64,'b'*64),'why')
        self.assertEqual(self_wait_pins.pin_of(text),('acpi','a'*64,'b'*64))

    def test_parallel_pins_merge_with_no_merge_driver(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);d=repo/'scripts/self_wait_pins.d';d.mkdir(parents=True)
            base=('tree','','0'*64);n,t=pin_file(base,'base');(d/n).write_text(t)
            git(repo,'init','-q','-b','main');git(repo,'add','.');git(repo,'commit','-qm','base')
            a=('timed','servers/x/src/main.rs','a'*64);b=('timed','servers/x/src/main.rs','b'*64)
            git(repo,'checkout','-qb','a');n,t=pin_file(a,'branch a');(d/n).write_text(t);git(repo,'add','.');git(repo,'commit','-qm','a')
            git(repo,'checkout','-q','main');git(repo,'checkout','-qb','b');n,t=pin_file(b,'branch b');(d/n).write_text(t);git(repo,'add','.');git(repo,'commit','-qm','b')
            git(repo,'merge','-q','--no-edit','a')
            pins={self_wait_pins.pin_of(p.read_text()) for p in d.glob('*.py')}
            self.assertEqual(pins,{base,a,b})


if __name__=='__main__':unittest.main()
