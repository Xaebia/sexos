#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Rust terminal (TUI) ports (lane L20): bottom and yazi graft from Patchwork and run full
screen in Term, on crossterm's and sysinfo's SexOS backends (yazi also on Lua 5.5 through
mlua and tokio::process).

* Patchwork: the host packs `btm` (sex-packages/patchwork/btm.manifest) and serves the
  signed catalog; Spindle types `pkg trust`, `pkg refresh`, `pkg get btm`.
* Spindle's `spindle` command opens Term; `btm --version` prints bottom's version.
* Term fills the screen (Meta+M) so bottom has room to draw every widget.
* `btm`: crossterm puts Term in raw mode (mode 7) and draws; after a few samples its
  drawing (the run's output in the serial record) holds bottom's widgets (CPU, the process table with its PID, CPU% and Mem%
  columns) and a CPU row per core (sysinfo's SexOS backend, syscall 87).
* `q` (read through crossterm's SexOS event source) ends bottom with status 0, and Term
  is back in its cooked mode.
* yazi: `^yazi --version` (`^` passes Term's own built-in file manager by), then
  `^yazi` full screen: Term in raw mode, a file in yazi's own folder drawn, `q` quits
  with status 0. Term's runs carry no grants, so a program there sees only its own
  folder (/data/yazi is its `/`); Spindle puts the file there first.

Output must reach the serial record; nothing panics or aborts."""
import argparse,functools,http.server,re,shutil,threading,time
from pathlib import Path
import os
os.environ['SEXOS_GATE_NIC']='-netdev user,id=n0 -device e1000e,netdev=n0'
os.environ.setdefault('SEXOS_GATE_BOUND','1800')
from quil_autosave_gate import boot
from lua_gate import qcodes
from patchwork_pack import pack,sexpkg
from install_program import install
ROOT=Path(__file__).resolve().parents[1]
SURFACE={int(a):int(b)for a,b in re.findall(r'app: App::Program, ordinal: \d+, target: (\d+), surface: (\d+)',(ROOT/'crates/sex-pdx/src/app_catalog.rs').read_text())}
TOOLS=['btm','yazi']
VERSIONS={'btm':'0.15.0','yazi':'26.5.6'}
SHIFTED={'^':'6'}
KEYS={' ':'spc','.':'dot','/':'slash','-':'minus','=':'equal',',':'comma',';':'semicolon'}

class Quiet(http.server.SimpleHTTPRequestHandler):
 def log_message(self,*a):pass

def main():
 p=argparse.ArgumentParser();p.add_argument('--iso',required=True,type=Path);p.add_argument('--source-disk',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--resolution',default='1280x800');a=p.parse_args()
 a.out.mkdir(parents=True,exist_ok=True)
 serve=a.out/'patchwork';shutil.rmtree(serve,ignore_errors=True)
 made=pack('test',serve/'store',ROOT/'iso_root/programs',TOOLS)
 assert sorted(n for n,_,_ in made)==sorted(TOOLS),made
 key=sexpkg('public','test');assert re.fullmatch(r'[0-9a-f]{64}',key)
 web=http.server.ThreadingHTTPServer(('127.0.0.1',0),functools.partial(Quiet,directory=str(serve)));threading.Thread(target=web.serve_forever,daemon=True).start()
 base=f'http://10.0.2.2:{web.server_address[1]}/'
 disk=a.out/'nvme.img';shutil.copyfile(a.source_disk,disk)
 with disk.open('r+b') as f:f.truncate(1024**3)
 # Term itself comes from the program store, as in program_term_native_gate.py.
 install(disk,[('spindle',(ROOT/'iso_root/programs/spindle').read_bytes())])
 g=boot(a.iso,disk,a.out,'tui-ports',a.resolution);t=g['text'];q=g['q']
 def type_line(line):
  assert len(line)<256,f'line too long for Spindle: {len(line)}'
  g['focus'](153);time.sleep(.5)
  # One key at a time, each confirmed by Spindle's echo (see lua_gate.py).
  base_len=None
  for n,ch in enumerate(line):
   s=len(t())
   q.cmd('send-key',{'keys':[{'type':'qcode','data':k}for k in qcodes(ch)],'hold-time':40})
   m=g['wait'](rf'\[spindle\.input\.recv\] key=printable ch={re.escape(ch)} len=(\d+)\n',s,30)
   if base_len is None:base_len=int(m[1])-n
   assert int(m[1])==base_len+n,f'Spindle dropped a key before {line[:n+1]!r}'
  s=len(t());q.key('ret')
  g['wait'](rf'\[spindle\.input\.recv\] key=enter len={base_len+len(line)-1}\n',s,30)
 def do(line,pattern,timeout=600):
  s=len(t());type_line(line);return g['wait'](pattern,s,timeout)
 def keys(text):
  for k in text:
   if k in SHIFTED:q.cmd('send-key',{'keys':[{'type':'qcode','data':'shift'},{'type':'qcode','data':SHIFTED[k]}],'hold-time':80})
   else:q.key(KEYS.get(k,k))
   time.sleep(.05)
 def term_line(line):keys(line);q.key('ret')
 def chord(*ks):q.cmd('send-key',{'keys':[{'type':'qcode','data':k} for k in ks],'hold-time':80});time.sleep(.2)
 def said(s):
  # What the run and Term said, for CI logs: the generic evidence drops these lines.
  lines=[l for l in t()[s:].splitlines() if re.search(r'\[(std|term|files\.console|files\.program|app\.program)\.|fault|FAULT|abort|panic|exception|refused|denied',l)]
  print('--- tui-ports: run and Term lines ---',*lines[-200:],sep='\n',flush=True)
 def ran(name,code,s,timeout=300):
  m=g['wait'](rf'\[term\.job\.exit\] name={name} code=(-?\d+)\n',s,timeout);assert m[1]==str(code),m[0];time.sleep(1)
 try:
  g['wait'](r'\[app.private.retired\] target=41 ',0,120);time.sleep(2)
  do(f'pkg trust {key}',r'\[files\.pkg\.trusted\] key='+key[:16])
  do(f'pkg refresh {base}store',rf'\[files\.pkg\.catalog\] packages={len(TOOLS)}\n')
  # A file for yazi to show, in its own folder (Term runs see nothing else). A fresh
  # disk has no /data until a program runs (see aftercare_gate.py), so make it first
  # and take any answer.
  s=len(t());type_line('mkdir /data')
  g['wait'](r'\[spindle\.fs\.result\] kind=3 status=\d+ ',s,60)
  s=len(t());type_line('mkdir /data/yazi')
  g['wait'](r'\[spindle\.fs\.result\] kind=3 status=0 ',s,60)
  s=len(t());type_line('write /data/yazi/hello-yazi.txt hi')
  g['wait'](r'\[spindle\.fs\.result\] kind=8 status=0 ',s,60)
  for prog in TOOLS:
   m=do(f'pkg get {prog}',r'\[files\.pkg\.(refused|installed)\] ([^\n]*)\n')
   assert m[1]=='installed' and f'name={prog} ' in m[2] and f'program={prog} upgrade=0' in m[2],m[0]
  # Term, Spindle's terminal window.
  s=len(t());type_line('spindle')
  m=g['wait'](r'\[term\.ready\] target=(\d+) task=(\d+) cols=(\d+) rows=(\d+)',s,240)
  target,cols,rows=int(m[1]),int(m[3]),int(m[4])
  g['wait'](rf'\[display\.app\.title\] target={target} ',s,60);time.sleep(1)
  g['focus'](SURFACE[target]);time.sleep(.5)
  s=len(t());term_line('btm --version')
  try:g['wait'](r'\[std\.out\] bottom '+re.escape(VERSIONS['btm']),s,300)
  except TimeoutError:said(s);raise
  ran('btm',0,s)
  # Full screen: raw mode, widgets drawn from SexOS's numbers, q quits. Term opens
  # small (about 49x6 inside); one window filling the screen gives bottom room for
  # its memory row and the process table's columns.
  r=len(t());chord('meta_l','m');g['wait'](r'\[shell\.wm\.action\] action=ToggleMonocle done=1',r,30);time.sleep(1)
  term_line('clear');s=len(t());term_line('btm')
  g['wait'](r'\[files\.console\.attached\] ',s,240)
  g['wait'](r'\[term\.native\.mode\] name=btm mode=7\n',s,120)
  time.sleep(8)
  # Term's `snapshot` is a command of its own line, so while btm holds the screen its
  # drawing is read from the serial record's copy of the run's output, escapes dropped.
  drawn=re.sub(r'\x1b\[[0-9;?]*[ -/]*[@-~]','',''.join(re.findall(r'\[std\.out\] ([^\n]*)\n',t()[s:])))
  print(drawn[-3000:],flush=True)
  q.cmd('screendump',{'filename':str(a.out/'btm.ppm')})
  # The serial record shortens long output lines (`...`) and bottom draws a widget in
  # pieces, so only words written whole on one row are looked for: the CPU widget and
  # the process table's header (memory as its Mem% column).
  for word in ('CPU','PID','CPU%','Mem%'):assert word in drawn,f'btm drew no {word!r}'
  r=len(t());keys('q');ran('btm',0,r,120)
  assert re.search(r'\[term\.native\.mode\] name=btm mode=0\n',t()[s:]),'btm left Term in raw mode'
  # yazi: Lua presets, the folder listing, q quits.
  term_line('clear');s=len(t());term_line('^yazi --version')
  # yazi asks the terminal what it is (escape queries, no newline) before it answers,
  # so its version shares a line with those bytes.
  g['wait'](r'\[std\.out\] [^\n]*Yazi '+re.escape(VERSIONS['yazi']),s,300);ran('yazi',0,s)
  term_line('clear');s=len(t());term_line('^yazi')
  g['wait'](r'\[files\.console\.attached\] ',s,240)
  g['wait'](r'\[term\.native\.mode\] name=yazi mode=7\n',s,120)
  time.sleep(10)
  drawn=re.sub(r'\x1b\[[0-9;?]*[ -/]*[@-~]','',''.join(re.findall(r'\[std\.out\] ([^\n]*)\n',t()[s:])))
  print(drawn[-3000:],flush=True)
  q.cmd('screendump',{'filename':str(a.out/'yazi.ppm')})
  assert 'hello-yazi.txt' in drawn,'yazi drew no hello-yazi.txt'
  r=len(t());keys('q');ran('yazi',0,r,120)
  assert re.search(r'\[term\.native\.mode\] name=yazi mode=0\n',t()[s:]),'yazi left Term in raw mode'
  text=t();assert 'KERNEL PANIC' not in text and '[std.abort]' not in text and 'KERNEL PAGE FAULT' not in text and 'panicked at' not in text
  print({'ok':True,'grafted':TOOLS,'term':(cols,rows)})
 finally:
  g['stop']();web.shutdown()
if __name__=='__main__':main()
