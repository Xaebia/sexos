#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Prism (apps/prism) shows a WebKit page in a SexOS window and the page answers keys.

  prism_gate.py --iso sexos-v1.0.0.iso --prism PATH/prism --source-disk blank.img --out DIR

Puts `prism` into the disk program store, boots, types `run prism about:check` in Spindle:

* Prism starts the engine with the desktop's fonts (`[prism.ready] ... fonts=N`, N > 0);
* the page's script ran (`[prism.title] check 42 1`) and the load finished;
* the first frame has ink, and the screen shows the page's magenta square inside the
  window: WebKit's pixels went through the window to Display;
* `hi` typed on the keyboard reaches the page's text field (`[prism.title] typed hi`) and
  F2 arrives as the web names it (`[prism.title] key F2 113`).

It reports what the run said even when it fails: a first-run fault is a result. The
screen is kept as prism.png beside the logs."""
import argparse,os,re,shutil,sys,time
from pathlib import Path
os.environ.setdefault('SEXOS_GATE_BOUND','900')
os.environ.setdefault('SEXOS_GATE_MEMORY','4G')
from install_program import install
from quil_autosave_gate import boot
def main():
 p=argparse.ArgumentParser();p.add_argument('--iso',required=True,type=Path);p.add_argument('--prism',required=True,type=Path)
 p.add_argument('--source-disk',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--resolution',default='1280x800');a=p.parse_args()
 elf=a.prism.read_bytes();assert elf[:4]==b'\x7fELF','prism is not an ELF file'
 assert len(elf)>(20<<20),'prism is the build without its WebKit engine (it is far too small)'
 print(f'[prism.gate] prism is {len(elf)>>20} MiB',flush=True)
 a.out.mkdir(parents=True,exist_ok=True);disk=a.out/'nvme.img';shutil.copyfile(a.source_disk,disk)
 install(disk,[('prism',elf)])
 g=boot(a.iso,disk,a.out,'prism',a.resolution);t=g['text'];q=g['q']
 def named(text):
  at=[x for row in re.findall(r'\[std\.abort\] callers=([0-9a-fx,]+)',text) for x in row.split(',') if x]
  tool=shutil.which('llvm-symbolizer-20') or shutil.which('llvm-symbolizer')
  if not at or not tool:return
  import subprocess
  out=subprocess.run([tool,'--obj='+str(a.prism),'-f','-C','-p','--relative-address']+at,capture_output=True,text=True).stdout
  print('--- where prism called abort() ---\n'+out,flush=True)
 def shot(name):
  ppm=a.out/f'{name}.ppm';q.cmd('screendump',{'filename':str(ppm)});time.sleep(.7)
  try:
   from PIL import Image
   img=Image.open(ppm).convert('RGB');img.save(a.out/f'{name}.png');return img
  except Exception as e:
   print(f'[prism.gate] no picture: {e}',flush=True)
 keep=re.compile(r'\[std\.|\[libc\.|\[paging\.|EXCEPTION|\[app\.program|\[shell\.program|fault|FAULT|panic|\[crash|prism|stack')
 try:
  g['wait'](r'\[app.private.retired\] target=41 ',0,180)
  s=len(t());g['focus'](153);time.sleep(.5)
  for k in 'run prism about:check':q.key({' ':'spc',':':'shift-semicolon'}.get(k,k));time.sleep(.05)
  q.key('ret')
  try:
   ready=g['wait'](r'\[prism\.ready\] target=(\d+) task=(\d+) fonts=(\d+) size=(\d+)x(\d+)\n',s,600)
   assert int(ready[3])>0,'the engine took none of the fonts'
   g['wait'](r'\[prism\.title\] check 42 1\n',s,600)
   g["wait"](r"\[prism\.loaded\] title=\"check 42 1\" url=\S* requests=0 failed=0\n",s,600)
   frame=g['wait'](r'\[prism\.frame\] n=\d+ ink=(\d+) ms=(\d+)\n',s,600)
   launch=re.findall(r'\[shell.program.launch\] target=(\d+) task=(\d+) surface=(\d+)',t()[s:])
   surface=int(launch[-1][2]) if launch else None
   time.sleep(2);img=shot('prism')
   if img is not None:
    w,h=img.size;step=3
    magenta=sum(1 for y in range(0,h,step) for x in range(0,w,step) if (lambda c:c[0]>230 and c[1]<40 and c[2]>230)(img.getpixel((x,y))))
    print(f'[prism.gate] screen {w}x{h}: {magenta} of the sampled pixels are the page\'s magenta',flush=True)
    # The square is 60x60 CSS pixels: 400 samples at every third pixel when all of it shows.
    assert magenta>=150,f'the page\'s square is not on the screen ({magenta} samples)'
   k=len(t())
   if surface is not None:g['focus'](surface);time.sleep(.5)
   for key in 'hi':q.key(key);time.sleep(.15)
   g['wait'](r'\[prism\.title\] typed hi\n',k,120)
   q.key('f2');g['wait'](r'\[prism\.title\] key F2 113\n',k,60)
   time.sleep(1);shot('prism-typed')
   text=t()[s:];assert '[std.abort]' not in text and 'KERNEL PANIC' not in text and 'KERNEL PAGE FAULT' not in text and 'panicked' not in text,'a fault after the checks passed'
  except Exception as e:
   time.sleep(2);shot('prism-failed');said=''.join(l+'\n' for l in t()[s:].split('\n') if keep.search(l))[-8000:]
   print(f'[prism.gate] FAILED: {type(e).__name__}: {str(e)[:300]}\n--- what the system said ---\n{said}',flush=True)
   named(t()[s:]);sys.exit('[prism.gate] failed')
  print('[prism.gate] passed\n'+''.join(l+'\n' for l in t()[s:].split('\n') if '[prism.' in l),flush=True)
 finally:
  g['stop']()
if __name__=='__main__':main()
