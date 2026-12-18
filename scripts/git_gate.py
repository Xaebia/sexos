#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""git on gitoxide (apps/git) grafts from Patchwork, clones and fetches over git's smart
HTTP protocol, and commits, on SexOS.

The host makes a repository with two commits and serves it with `git http-backend`
(scripts/git_smart_http.py, chunked responses as GitHub sends them). The git package is
packed with scripts/patchwork_pack.py and served as a catalog. In Spindle:

* `pkg trust`, `pkg refresh`, `pkg get git`, `pkg allow git network`;
* `run git --version`; `run git clone URL`: the two files are checked out and
  `git -C demo log --oneline` shows the host's two commits, ids equal;
* Spindle writes demo/new.txt: `status -s` says `?? new.txt`; `add`, `config user.*`,
  `commit -m`: `[main ID] from SexOS`; `status -s` is then empty and `log -n 1` shows it;
* the host adds a third commit: `git -C demo fetch` updates origin/main and
  `log --oneline -n 1 origin/main` shows the host's new id;
* `git -C demo commit -m again` with nothing new exits 1 (`nothing to commit`)."""
import argparse,functools,http.server,re,shutil,subprocess,threading,time
from pathlib import Path
import os
os.environ['SEXOS_GATE_NIC']='-netdev user,id=n0 -device e1000e,netdev=n0'
os.environ.setdefault('SEXOS_GATE_BOUND','2400')
from quil_autosave_gate import boot
from lua_gate import qcodes,SURFACE
from patchwork_pack import pack,sexpkg
from git_smart_http import serve as serve_git
ROOT=Path(__file__).resolve().parents[1]
WRITE=8

class Quiet(http.server.SimpleHTTPRequestHandler):
 def log_message(self,*a):pass

def host_git(*args,cwd):
 env=dict(os.environ,GIT_AUTHOR_NAME='Host',GIT_AUTHOR_EMAIL='host@example.com',GIT_COMMITTER_NAME='Host',GIT_COMMITTER_EMAIL='host@example.com')
 return subprocess.run(['git',*args],cwd=cwd,env=env,check=True,capture_output=True,text=True).stdout.strip()

def main():
 p=argparse.ArgumentParser();p.add_argument('--iso',required=True,type=Path);p.add_argument('--source-disk',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--resolution',default='1280x800');a=p.parse_args()
 a.out.mkdir(parents=True,exist_ok=True)
 # The host's repository: two commits on main, served bare.
 work=a.out/'host';shutil.rmtree(work,ignore_errors=True);work.mkdir()
 host_git('init','-q','-b','main','demo',cwd=work);demo=work/'demo'
 (demo/'README.md').write_text('# demo\n');host_git('add','.',cwd=demo);host_git('commit','-q','-m','first',cwd=demo)
 (demo/'src').mkdir();(demo/'src/main.rs').write_text('fn main() {}\n');host_git('add','.',cwd=demo);host_git('commit','-q','-m','second',cwd=demo)
 bare=work/'srv';bare.mkdir();host_git('clone','-q','--bare',str(demo),str(bare/'demo.git'),cwd=work)
 host_log=host_git('log','--format=%h %s',cwd=demo).splitlines()
 git_web=serve_git(bare,chunked=True);git_url=f'http://10.0.2.2:{git_web.server_address[1]}/demo.git'
 serve=a.out/'patchwork';shutil.rmtree(serve,ignore_errors=True)
 pack('test',serve/'store',ROOT/'iso_root/programs',['git'])
 key=sexpkg('public','test')
 web=http.server.ThreadingHTTPServer(('127.0.0.1',0),functools.partial(Quiet,directory=str(serve)));threading.Thread(target=web.serve_forever,daemon=True).start()
 base=f'http://10.0.2.2:{web.server_address[1]}/'
 disk=a.out/'nvme.img';shutil.copyfile(a.source_disk,disk)
 g=boot(a.iso,disk,a.out,'git',a.resolution);t=g['text'];q=g['q']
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
 def run(args,status=0):
  s=len(t());type_line(f'run git {args}'.rstrip())
  # Wait for the typed program's own exit (its load is the first after typing).
  l=g['wait'](r'\[app\.program\.loaded\] target=(\d+) task=(\d+) ',s,120)
  try:e=g['wait'](rf'\[std\.exit\] target=({l[1]}) task=({l[2]}) status=(\d+)\n',s,600)
  except TimeoutError:
   evidence(s,f'run git {args}');raise
  target,task=int(e[1]),int(e[2])
  done=t()[s:s+e.start()]
  out=re.findall(r'\[std\.out\] ([^\n]*)\n',done)
  err=re.findall(r'\[std\.err\] ([^\n]*)\n',done)
  # `--trace` steps (apps/git, gix-transport's sexos.rs) go to stderr: print, then drop.
  for line in err:
   if line.startswith('trace: '):print('  '+line,flush=True)
  err=[line for line in err if not line.startswith('trace: ')]
  if out or err:
   s2=len(t());g['focus'](SURFACE[target]);time.sleep(.5);q.key('f11')
  else:s2=s
  g['wait'](rf'\[app\.private\.retired\] target={target} task={task} ',s2,180)
  print(f'$ run git {args}  (status {e[3]})',flush=True)
  for line in out:print('  '+line,flush=True)
  for line in err:print('  stderr: '+line,flush=True)
  assert int(e[3])==status,f'run git {args}: status {e[3]}, want {status}'
  return out,err
 def evidence(s,what):
  # Everything the program printed since the command was typed, and the system's own
  # lines without the periodic noise, so a stopped step shows where it stopped.
  text=t()[s:]
  noise=re.compile(r'\[(sched\.donation|display\.(frame\.cost|run\.stats)|scheduler\.ownership|views\.switch|perf\.noise\.summary|shell\.app\.viewport)\]')
  lines=[x for x in text.splitlines() if x.startswith('[') and not noise.match(x)]
  print(f'--- {what}: program output and system lines since it was typed ({len(lines)}) ---',flush=True)
  for x in lines[:150]+(['...']+lines[-150:] if len(lines)>300 else lines[150:]):print('  '+x,flush=True)
 def same(got,want,what):
  assert got==want,f'{what}: got {got!r}, want {want!r}'
 try:
  g['wait'](r'\[app.private.retired\] target=41 ',0,120)
  do(f'pkg trust {key}',r'\[files\.pkg\.trusted\] key='+key[:16])
  do(f'pkg refresh {base}store',r'\[files\.pkg\.catalog\] packages=1\n')
  m=do('pkg get git',r'\[files\.pkg\.(refused|installed)\] ([^\n]*)\n')
  assert m[1]=='installed' and 'program=git upgrade=0' in m[2],m[0]
  do('pkg allow git network',r'\[files\.pkg\.consent\] program=git answered=1 allowed=1\n')
  out,_=run('--version');assert out and out[0].startswith('git version') and 'gitoxide' in out[0],out
  out,err=run(f'--trace clone {git_url}')
  same(out,["Cloning into 'demo'...",f'Checked out 2 files at {host_log[0].split()[0]}.'],'clone');same(err,[],'clone stderr')
  out,err=run('-C demo log --oneline');same(out,host_log,'log after clone');same(err,[],'log stderr')
  s=len(t());type_line('write /data/git/demo/new.txt made on SexOS')
  g['wait'](rf'\[spindle\.fs\.result\] kind={WRITE} status=0 ',s,60)
  out,_=run('-C demo status -s');same(out,['?? new.txt'],'status before add')
  run('-C demo add new.txt')
  out,_=run('-C demo status -s');same(out,['A  new.txt'],'status after add')
  run('-C demo config user.name Gate');run('-C demo config user.email gate@sexos.dev')
  out,_=run('-C demo commit -m "from SexOS"')
  assert len(out)==1 and re.fullmatch(r'\[main [0-9a-f]{7,}\] from SexOS',out[0]),out
  mine=re.search(r'\[main ([0-9a-f]+)\]',out[0])[1]
  out,_=run('-C demo status -s');same(out,[],'status after commit')
  out,_=run('-C demo log --oneline -n 1');same(out,[f'{mine} from SexOS'],'log after commit')
  out,_=run('-C demo commit -m again',status=1);assert 'nothing to commit, working tree clean' in out,out
  # The host moves on; fetch brings its commit to origin/main.
  (demo/'third.txt').write_text('3\n');host_git('add','.',cwd=demo);host_git('commit','-q','-m','third',cwd=demo)
  host_git('push','-q',str(bare/'demo.git'),'main',cwd=demo)
  third=host_git('log','-1','--format=%h %s',cwd=demo)
  out,err=run('--trace -C demo fetch');same(out,[' * origin/main'],'fetch');same(err,[],'fetch stderr')
  out,_=run('-C demo log --oneline -n 1 origin/main');same(out,[third],'origin/main after fetch')
  text=t();assert 'KERNEL PANIC' not in text and '[std.abort]' not in text and 'KERNEL PAGE FAULT' not in text
  print({'ok':True,'clone':host_log,'commit':mine,'fetched':third})
 finally:
  g['stop']();web.shutdown();git_web.shutdown()
if __name__=='__main__':main()
