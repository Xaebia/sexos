#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Rust command-line ports, pack 1 (lane L20): jaq, eza, dust, tokei and hyperfine graft
one by one from a Patchwork catalog and run on SexOS.

The host packs each program with scripts/patchwork_pack.py (sex-packages/patchwork/*.manifest,
signed with the gates' test key) and serves the signed catalog over HTTP. Everything else
is typed into Spindle, as a person would:

* `pkg trust KEY`, `pkg refresh URL` (6 packages), then `pkg get NAME` for each program:
  each grafts on its own into /bin;
* jaq: `--version`; `-c map(.*2)` over a file Spindle wrote; `-nc` object addition;
* eza: `--version`; a folder of two files and a folder lists one name per line with `-1`; `-1D`
  lists only the folder;
* dust: `--version`; the folder's tree names the file Spindle wrote;
* tokei: `--version`; a one-line Rust file counts as 1 line of Rust code;
* hyperfine: `--version`; `-r 2 -w 0 --style basic "jaq --version"` starts jaq twice
  (std::process::Command, no shell) and prints its benchmark.
* delta: `--version`; `delta a.txt b.txt` over two files Spindle wrote shows the changed
  line (no `diff` program on SexOS: delta makes the unified diff itself) and exits 1, as
  `diff` does for different files.

Output must reach the serial record as `[std.out]` lines; each run must exit with the
right status and close."""
import argparse,functools,http.server,re,shutil,threading,time
from pathlib import Path
import os
os.environ['SEXOS_GATE_NIC']='-netdev user,id=n0 -device e1000e,netdev=n0'
os.environ.setdefault('SEXOS_GATE_BOUND','2400')
from quil_autosave_gate import boot
from lua_gate import qcodes,SURFACE
from patchwork_pack import pack,sexpkg
ROOT=Path(__file__).resolve().parents[1]
TOOLS=['jaq','eza','dust','tokei','hyperfine','delta']
VERSIONS={'jaq':'3.2.0','eza':'0.23.5','dust':'1.2.8','tokei':'15.0.0','hyperfine':'2.0.0','delta':'0.23.0'}

# fs.rs request kinds, as `[spindle.fs.result]` names them.
MKDIR,WRITE=3,8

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
 g=boot(a.iso,disk,a.out,'cli-ports',a.resolution);t=g['text'];q=g['q']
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
 def shell(cmd,rest):
  s=len(t());type_line(f'{cmd} {rest}')
  g['wait'](rf'\[spindle\.fs\.result\] kind={MKDIR if cmd=="mkdir" else WRITE} status=0 ',s,60)
 def run(prog,args,status=0):
  s=len(t());type_line(f'run {prog} {args}'.rstrip())
  # The first program loaded after the line is the one typed; it may start others
  # (hyperfine runs jaq), so wait for its own exit.
  l=g['wait'](r'\[app\.program\.loaded\] target=(\d+) task=(\d+) ',s,120)
  e=g['wait'](rf'\[std\.exit\] target=({l[1]}) task=({l[2]}) status=(\d+)\n',s,600)
  target,task=int(e[1]),int(e[2])
  # The serial record holds whole lines: everything before the exit is in.
  done=t()[s:s+e.start()]
  out=re.findall(r'\[std\.out\] ([^\n]*)\n',done)
  err=re.findall(r'\[std\.err\] ([^\n]*)\n',done)
  # A run that printed nothing opened no window and ends by itself; otherwise its
  # window stays until the person closes it.
  if out or err:
   s2=len(t());g['focus'](SURFACE[target]);time.sleep(.5);q.key('f11')
  else:s2=s
  g['wait'](rf'\[app\.private\.retired\] target={target} task={task} ',s2,180)
  print(f'$ run {prog} {args}  (status {e[3]})',flush=True)
  shown=out if len(out)<=16 else out[:8]+[f'... ({len(out)-16} more lines)']+out[-8:]
  for line in shown:print('  '+line,flush=True)
  for line in err:print('  stderr: '+line,flush=True)
  assert int(e[3])==status,f'run {prog} {args}: status {e[3]}, want {status}'
  return out,err
 def same(got,want,what):
  assert got==want,f'{what}: got {got!r}, want {want!r}'
 def version(prog):
  out,err=run(prog,'--version')
  assert any(VERSIONS[prog] in line for line in out),f'{prog} --version: {out!r}'
 try:
  g['wait'](r'\[app.private.retired\] target=41 ',0,120)
  # Patchwork: trust the publisher, read the catalog, graft each program on its own.
  do(f'pkg trust {key}',r'\[files\.pkg\.trusted\] key='+key[:16])
  do(f'pkg refresh {base}store',rf'\[files\.pkg\.catalog\] packages={len(TOOLS)}\n')
  for n,prog in enumerate(TOOLS):
   m=do(f'pkg get {prog}',r'\[files\.pkg\.(refused|installed)\] ([^\n]*)\n')
   assert m[1]=='installed' and f'name={prog} ' in m[2] and f'program={prog} upgrade=0' in m[2],m[0]
  do('pkg list',rf'\[files\.pkg\.list\] count={len(TOOLS)}\n')
  # jaq
  version('jaq')
  shell('write','/data/jaq/a.json [1,2,3]')
  out,err=run('jaq','-c "map(.*2)" a.json');same(out,['[2,4,6]'],'jaq map');same(err,[],'jaq map stderr')
  out,err=run('jaq','-nc "{a:1}+{b:2}"');same(out,['{"a":1,"b":2}'],'jaq -n');same(err,[],'jaq -n stderr')
  # eza: the run's window is a terminal (eza would lay names out in a grid), so -1 asks
  # for one name per line, sorted by name.
  version('eza')
  for cmd,rest in [('write','/data/eza/a.txt one'),('write','/data/eza/b.rs fn b() {}'),('mkdir','/data/eza/d')]:shell(cmd,rest)
  out,err=run('eza','-1');same(out,['a.txt','b.rs','d'],'eza -1');same(err,[],'eza stderr')
  out,err=run('eza','-1D');same(out,['d'],'eza -1D');same(err,[],'eza -D stderr')
  # dust
  version('dust')
  shell('write','/data/dust/big.txt dust counts this file')
  out,err=run('dust','-c');same(err,[],'dust stderr')
  assert any('big.txt' in line for line in out),f'dust did not show big.txt: {out!r}'
  # tokei
  version('tokei')
  shell('write','/data/tokei/m.rs fn main() {}')
  out,err=run('tokei','m.rs');same(err,[],'tokei stderr')
  assert any(re.match(r'\s*Rust\s+1\s+1\s+1\s+0\s+0\s*$',line) for line in out),f'tokei did not count m.rs: {out!r}'
  # hyperfine starts another program (no shell on SexOS: hyperfine 2 runs commands directly).
  version('hyperfine')
  out,err=run('hyperfine','-r 2 -w 0 --style basic "jaq --version"')
  assert any(line.startswith('Benchmark 1: jaq --version') for line in out),f'hyperfine: {out!r}'
  # hyperfine 2 names each metric's row: `Wall Time  145.5 ms ± 94.0 ms` (style basic).
  assert any('Time (mean' in line or 'Time (abs' in line or line.lstrip().startswith('Wall Time') for line in out),f'hyperfine printed no time: {out!r}'
  # delta: two files Spindle wrote, diffed by delta itself; status 1 = they differ.
  version('delta')
  for rest in ['/data/delta/a.txt hello world','/data/delta/b.txt hullo world']:shell('write',rest)
  out,err=run('delta','--paging never a.txt b.txt',status=1);same(err,[],'delta stderr')
  plain=[re.sub(r'\x1b\[[0-9;]*[A-Za-z]','',line) for line in out]
  assert any('hullo world' in line for line in plain) and any('hello world' in line for line in plain),f'delta: {plain!r}'
  text=t();assert 'KERNEL PANIC' not in text and '[std.abort]' not in text and 'KERNEL PAGE FAULT' not in text
  print({'ok':True,'grafted':TOOLS})
 finally:
  g['stop']();web.shutdown()
if __name__=='__main__':main()
