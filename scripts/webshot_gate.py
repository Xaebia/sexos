#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""WebKit's page engine runs on SexOS (ports/webkit, WebKit port stage 2).

  webshot_gate.py --iso sexos-v1.0.0.iso --webshot PATH/webshot --source-disk blank.img --out DIR

Puts `webshot` into the disk program store, boots, and types `run webshot` in Spindle.
webshot parses a small page, runs its script, lays it out and paints it with WebCore:

* the title is the one only the page's script can make (`script 42 1`);
* the painted picture has the page's red square, pixel for pixel (`red=1200`), and more
  ink than the square alone: the text was drawn through the font stack;
* a click on the page's button and two keys typed into its text field reach the page's
  own handlers (`click title=clicked`, `typed title=typed hi`);
* local storage reads what the host kept and hands back what a page stored, and session
  storage holds a value (`storage title=stored b 2 1 seeded=v writes=N`);
* IndexedDB keeps and returns a record (`database title=db 42`; `off` while the build
  leaves it out), and a drop-down list opens, is drawn and takes the keyboard
  (`list title=chose two ink=N`);
* a stream the host decodes is asked for, sized, played and painted
  (`video title=video 64x48 2 playing green=3072 opened=1`; `off` in a build without video);
* the program ends with status 0.

It reports what the run said even when it fails: a first-run fault is a result."""
import argparse,os,re,shutil,sys,time
from pathlib import Path
os.environ.setdefault('SEXOS_GATE_BOUND','2700')
os.environ.setdefault('SEXOS_GATE_MEMORY','4G')
from big_program import fault,place,until
from quil_autosave_gate import boot
def main():
 p=argparse.ArgumentParser();p.add_argument('--iso',required=True,type=Path);p.add_argument('--webshot',required=True,type=Path)
 p.add_argument('--source-disk',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--resolution',default='1280x800');a=p.parse_args()
 elf=a.webshot.read_bytes();assert elf[:4]==b'\x7fELF','webshot is not an ELF file'
 print(f'[webshot.gate] webshot is {len(elf)>>20} MiB',flush=True)
 a.out.mkdir(parents=True,exist_ok=True);disk=a.out/'nvme.img';shutil.copyfile(a.source_disk,disk)
 put=place(disk,'webshot',a.webshot)
 g=boot(a.iso,disk,a.out,'webshot',a.resolution);t=g['text'];q=g['q']
 def named(text):
  fault(text,a.webshot,'webshot')
  at=re.findall(r'\[web\.abort\] (?:at|from)=(0x[0-9a-f]+)',text) or [x for row in re.findall(r'\[std\.abort\] callers=([0-9a-fx,]+)',text) for x in row.split(',') if x]
  tool=shutil.which('llvm-symbolizer-20') or shutil.which('llvm-symbolizer')
  if not at or not tool:return
  import subprocess
  out=subprocess.run([tool,'--obj='+str(a.webshot),'-f','-C','-p','--relative-address']+at,capture_output=True,text=True).stdout
  print('--- where webshot called abort() ---\n'+out,flush=True)
 keep=re.compile(r'\[std\.|\[libc\.|\[paging\.|EXCEPTION|\[app\.program|\[shell\.program|fault|FAULT|panic|\[crash|webshot|stack')
 try:
  g['wait'](r'\[app.private.retired\] target=41 ',0,180)
  put(g)
  s=len(t());g['focus'](153);time.sleep(.5)
  for k in 'run webshot':q.key('spc' if k==' ' else k);time.sleep(.05)
  q.key('ret')
  wanted=[r'\[std\.out\] \[webshot\] title=script 42 1\n',r'\[std\.out\] \[webshot\] painted 320x120 ink=(?!1200 )\d{4,} red=1200 sum=[0-9a-f]{8}\n',r'\[std\.out\] \[webshot\] click title=clicked\n',r'\[std\.out\] \[webshot\] typed title=typed hi\n',r'\[std\.out\] \[webshot\] storage title=stored b 2 1 seeded=v writes=[1-9]\d*\n',r'\[std\.out\] \[webshot\] database title=(db 42|off)\n',r'\[std\.out\] \[webshot\] list title=chose two ink=\d{3,}\n',r'\[std\.out\] \[webshot\] video title=(video 64x48 2 playing green=3072 opened=1|off)\n',r'\[std\.exit\] target=\d+ task=\d+ status=0\n']
  try:
   for pattern in wanted:until(t,pattern,s,600)
  except Exception as e:
   time.sleep(2);said=''.join(l+'\n' for l in t()[s:].split('\n') if keep.search(l) and '[app.program.code]' not in l and 'eligible=1' not in l)[-8000:]
   print(f'[webshot.gate] FAILED: {type(e).__name__}: {str(e)[:300]}\n--- what the system said ---\n{said}',flush=True)
   print('--- the last lines, whatever they are ---\n'+'\n'.join(l[:240] for l in t()[s:].split('\n')[-60:]),flush=True)
   named(t()[s:]);sys.exit('[webshot.gate] failed')
  print('[webshot.gate] passed\n'+''.join(l+'\n' for l in t()[s:].split('\n') if 'webshot' in l),flush=True)
 finally:
  g['stop']()
if __name__=='__main__':main()
