#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""uutils coreutils 0.13.0 (apps/coreutils, one program `coreutils`) runs the file
commands Spindle has none of its own for, typed into Spindle as a person would.

* Spindle's own `mkdir`, `write` and `append` make /data/cu/a.txt (three lines).
* `cp /data/cu/a.txt /data/cu/b.txt` (absolute paths: Spindle hands the run the
  filesystem as `@/`, the program spells them `@/data/cu/...`): Spindle's `cat` shows
  the copy's first line.
* `cd /data/cu`, then relative paths from Spindle's working folder: `cp a.txt c.txt`,
  `head -n 1 c.txt`, `tail -n 1 a.txt`, `wc -l a.txt`, `sort a.txt`, `cp -r` of a
  folder and `rmdir` of an empty one (Spindle's `cat` and `ls` confirm).
* `seq 3` (text, no paths); `cp nope x` fails with status 1 and says why.

Output must reach the serial record as `[std.out]`/`[std.err]` lines; each run must exit
with the right status and close."""
import argparse,re,shutil,time
from pathlib import Path
from install_program import install
import os
os.environ.setdefault('SEXOS_GATE_BOUND','1800')
from quil_autosave_gate import boot
from lua_gate import qcodes,SURFACE
ROOT=Path(__file__).resolve().parents[1]

# fs.rs request kinds, as `[spindle.fs.result]` names them.
MKDIR,WRITE=3,8

def main():
 p=argparse.ArgumentParser();p.add_argument('--iso',required=True,type=Path);p.add_argument('--source-disk',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--resolution',default='1280x800');a=p.parse_args()
 elf=(ROOT/'iso_root/programs/coreutils').read_bytes();assert elf[:4]==b'\x7fELF'
 a.out.mkdir(parents=True,exist_ok=True);disk=a.out/'nvme.img';shutil.copyfile(a.source_disk,disk)
 install(disk,[('coreutils',elf)])
 g=boot(a.iso,disk,a.out,'coreutils',a.resolution);t=g['text'];q=g['q']
 def type_line(line):
  assert len(line)<256,f'line too long for Spindle: {len(line)}'
  g['focus'](153);time.sleep(.5)
  # One key at a time, each confirmed by Spindle's echo (see lua_gate.py).
  base=None
  for n,ch in enumerate(line):
   s=len(t())
   q.cmd('send-key',{'keys':[{'type':'qcode','data':k}for k in qcodes(ch)],'hold-time':40})
   m=g['wait'](rf'\[spindle\.input\.recv\] key=printable ch={re.escape(ch)} len=(\d+)\n',s,30)
   if base is None:base=int(m[1])-n
   assert int(m[1])==base+n,f'Spindle dropped a key before {line[:n+1]!r}'
  s=len(t());q.key('ret')
  g['wait'](rf'\[spindle\.input\.recv\] key=enter len={base+len(line)-1}\n',s,30)
 def shell(cmd,rest,kind=None,status='0'):
  s=len(t());type_line(f'{cmd} {rest}'.rstrip())
  if kind is not None:g['wait'](rf'\[spindle\.fs\.result\] kind={kind} status={status} ',s,60)
  return s
 def cat(path):
  s=shell('cat',path);return g['wait'](r'\[spindle\.fs\.cat\] ([^\n]*)\n',s,60)[1]
 def run(line,status=0):
  s=len(t());type_line(line)
  util=line.split()[0]
  g['wait'](rf'\[spindle\.coreutils\] util={re.escape(util)}\n',s,30)
  # Wait for this run's own exit (its load is the first after typing).
  l=g['wait'](r'\[app\.program\.loaded\] target=(\d+) task=(\d+) ',s,120)
  e=g['wait'](rf'\[std\.exit\] target=({l[1]}) task=({l[2]}) status=(\d+)\n',s,600)
  target,task=int(e[1]),int(e[2])
  done=t()[s:s+e.start()]
  out=re.findall(r'\[std\.out\] ([^\n]*)\n',done)
  err=re.findall(r'\[std\.err\] ([^\n]*)\n',done)
  # A run that printed nothing opened no window and ends by itself; otherwise its
  # window stays until the person closes it.
  if out or err:
   s2=len(t());g['focus'](SURFACE[target]);time.sleep(.5);q.key('f11')
  else:s2=s
  g['wait'](rf'\[app\.private\.retired\] target={target} task={task} ',s2,180)
  print(f'$ {line}  (status {e[3]})',flush=True)
  for o in out:print('  '+o,flush=True)
  for o in err:print('  stderr: '+o,flush=True)
  assert int(e[3])==status,f'{line}: status {e[3]}, want {status}'
  return out,err
 def same(got,want,what):
  assert got==want,f'{what}: got {got!r}, want {want!r}'
 try:
  g['wait'](r'\[app.private.retired\] target=41 ',0,120);time.sleep(2)
  # A fresh disk has no /data until a program runs: make it, any answer.
  shell('mkdir','/data',MKDIR,r'\d+')
  shell('mkdir','/data/cu',MKDIR)
  shell('write','/data/cu/a.txt pear',WRITE)
  for word in ('apple','fig'):shell('append',f'/data/cu/a.txt {word}',WRITE)
  out,err=run('cp /data/cu/a.txt /data/cu/b.txt');same(out+err,[],'cp absolute')
  same(cat('/data/cu/b.txt'),'pear','the copy')
  shell('cd','/data/cu');time.sleep(1)
  out,err=run('cp a.txt c.txt');same(out+err,[],'cp relative')
  out,err=run('head -n 1 c.txt');same(out,['pear'],'head');same(err,[],'head stderr')
  out,err=run('tail -n 1 a.txt');same(out,['fig'],'tail');same(err,[],'tail stderr')
  out,err=run('wc -l a.txt');same(out,['3 a.txt'],'wc');same(err,[],'wc stderr')
  out,err=run('sort a.txt');same(out,['apple','fig','pear'],'sort');same(err,[],'sort stderr')
  shell('mkdir','/data/cu/d',MKDIR);shell('write','/data/cu/d/x.txt inside',WRITE)
  out,err=run('cp -r d e');same(out+err,[],'cp -r')
  same(cat('/data/cu/e/x.txt'),'inside','cp -r copy')
  # Absolute paths become granted ones (`@/data/...`): x17 v540 found `cp -r` refused
  # them ("File name too long") when uucore looked at `@` alone as a file.
  out,err=run('cp -r /data/cu/d /data/cu/e3');same(out+err,[],'cp -r absolute')
  same(cat('/data/cu/e3/x.txt'),'inside','cp -r absolute copy')
  shell('mkdir','/data/cu/empty',MKDIR)
  out,err=run('rmdir empty');same(out+err,[],'rmdir')
  s=shell('cat','/data/cu/empty');g['wait'](r'\[spindle\.fs\.result\] kind=\d+ status=[1-9]',s,60)
  out,err=run('seq 3');same(out,['1','2','3'],'seq');same(err,[],'seq stderr')
  out,err=run('cp nope x',status=1);same(out,[],'cp nope stdout')
  assert len(err)==1 and err[0].startswith('cp: cannot stat') and 'nope' in err[0],err
  text=t();assert 'KERNEL PANIC' not in text and '[std.abort]' not in text and 'KERNEL PAGE FAULT' not in text
  print({'ok':True})
 finally:g['stop']()
if __name__=='__main__':main()
