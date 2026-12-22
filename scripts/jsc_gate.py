#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""WebKit's JavaScriptCore shell runs on SexOS (ports/jsc, WebKit port stage 1).

  jsc_gate.py --iso sexos-v1.0.0.iso --jsc PATH/jsc --source-disk blank.img --out DIR

Puts `jsc` into the disk program store, boots, and types in Spindle:

* `run jsc -e 6`: the engine starts, evaluates and the program ends with status 0.
* `run jsc -e print(6*7)`: the answer reaches standard output as `[std.out] 42`.
* with `--jit`, a hot function whose constant holds bytes the system refuses in code
  still gives the right sum (its compile is given up, the interpreter carries on);
* with `--jit`, a hot function: the sum it computes is right and the shell counts at
  least one DFG compile of it.

It reports what each run said even when one fails: a first-run fault is a result."""
import argparse,os,re,shutil,sys,time
from pathlib import Path
os.environ.setdefault('SEXOS_GATE_BOUND','900')
os.environ.setdefault('SEXOS_GATE_MEMORY','4G')
from install_program import install
from quil_autosave_gate import boot
SHIFTED={'+':'equal','(':'9',')':'0','*':'8','{':'bracket_left','}':'bracket_right'}
PLAIN={' ':'spc','.':'dot','-':'minus',',':'comma'}
def main():
 p=argparse.ArgumentParser();p.add_argument('--iso',required=True,type=Path);p.add_argument('--jsc',required=True,type=Path)
 p.add_argument('--source-disk',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--resolution',default='1280x800');p.add_argument('--jit',action='store_true');a=p.parse_args()
 elf=a.jsc.read_bytes();assert elf[:4]==b'\x7fELF','jsc is not an ELF file'
 print(f'[jsc.gate] jsc is {len(elf)>>20} MiB',flush=True)
 a.out.mkdir(parents=True,exist_ok=True);disk=a.out/'nvme.img';shutil.copyfile(a.source_disk,disk)
 install(disk,[('jsc',elf)])
 g=boot(a.iso,disk,a.out,'jsc',a.resolution);t=g['text'];q=g['q']
 def run(line):
  g['focus'](153);time.sleep(.5)
  for k in line:
   if k in SHIFTED or k.isupper():q.cmd('send-key',{'keys':[{'type':'qcode','data':'shift'},{'type':'qcode','data':SHIFTED.get(k,k.lower())}],'hold-time':80})
   else:q.key(PLAIN.get(k,k))
   time.sleep(.05)
  q.key('ret')
 def named(elf,text):
  # [jsc.abort] lines carry offsets into jsc (ports/jsc/sexos_abort.c): name the functions.
  at=re.findall(r'\[jsc\.abort\] (?:at|from)=(0x[0-9a-f]+)',text)
  for row in re.findall(r'\[std\.abort\] callers=([0-9a-fx,]+)',text):at+=[x for x in row.split(',') if x]
  tool=shutil.which('llvm-symbolizer-20') or shutil.which('llvm-symbolizer')
  if not at or not tool:return
  import subprocess
  out=subprocess.run([tool,'--obj='+str(elf),'-f','-C','-p','--relative-address']+at,capture_output=True,text=True).stdout
  print('--- where jsc called abort() ---\n'+out,flush=True)
 failed=[]
 def said(s):
  keep=re.compile(r'\[std\.|\[libc\.|\[paging\.|EXCEPTION|\[app\.program|\[shell\.program|fault|FAULT|panic|\[crash|jsc|stack')
  return ''.join(l+'\n' for l in t()[s:].split('\n') if keep.search(l))[-6000:]
 def step(line,wanted,seconds):
  s=len(t());run(line)
  try:
   for pattern in wanted:g['wait'](pattern,s,seconds)
   print(f'[jsc.gate] ok: {line}\n{said(s)}',flush=True)
  except Exception as e:
   time.sleep(2);failed.append(line)
   print(f'[jsc.gate] FAILED: {line}: {type(e).__name__}: {str(e)[:300]}\n--- what the system said ---\n{said(s)}',flush=True)
   named(a.jsc,t()[s:])
 try:
  g['wait'](r'\[app.private.retired\] target=41 ',0,180)
  step('run jsc -e 6',[r'\[std\.exit\] target=\d+ task=\d+ status=0\n'],300)
  step('run jsc -e print(6*7)',[r'\[std\.out\] 42\n',r'\[std\.exit\] target=\d+ task=\d+ status=0\n'],300)
  if a.jit:
   # A function called 200,000 times is compiled, up to the DFG: the shell's own count
   # of DFG compiles of that function is printed after the sum.
   step('run jsc -e (function(f){print(Array.from(Array(200000).keys()).reduce(f,0),numberOfDFGCompiles(f))})(function(a,b){return(a+b)})',
        [r'\[std\.out\] 19999900000 [1-9]\d*\n',r'\[std\.exit\] target=\d+ task=\d+ status=0\n'],600)
   # A constant whose bytes are XRSTOR's (799936256 is 0x2fae0f00, which holds 0F AE 2F): the system refuses
   # code pages with those bytes, so the compilers give such a function up and it runs
   # on in the interpreter. The sum is right, the program does not stop, and jsc says
   # that it gave a compile up.
   step('run jsc -e (function(f){print(Array.from(Array(200000).keys()).reduce(f,0))})(function(a,b){return(a+b+799936256)})',
        [r'\[jsc\.code\.refused\]',r'\[std\.out\] 160007251100000\n',r'\[std\.exit\] target=\d+ task=\d+ status=0\n'],600)
 finally:
  g['stop']()
 if failed:sys.exit('[jsc.gate] failed: '+'; '.join(failed))
 print('[jsc.gate] passed')
if __name__=='__main__':main()
