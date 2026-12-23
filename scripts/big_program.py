#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""A gate's program that may be larger than the disk program store (64 MiB a program).

  put = place(disk, 'webshot', path)      # before boot
  ...boot...
  put(guest)                              # after the desktop is up; does nothing if it fit

The program is stripped first (debug names are for the gate's symbolizer, not the run).
If it then fits the store it goes there. Otherwise this serves it to the guest, which
saves it with Spindle's `fetch` as /bin/NAME, where `run NAME` looks first. The guest
needs a network card (SEXOS_GATE_NIC is set here) and an image region as large as the
file: BOOT sizes that from memory, a sixteenth rounded down to a power of two, so
SEXOS_GATE_MEMORY is raised to fit."""
import http.server,os,shutil,subprocess,tempfile,threading,time
from pathlib import Path
from install_program import fits,install
from lua_gate import qcodes
def stripped(path):
 tool=shutil.which('llvm-strip-20') or shutil.which('llvm-strip') or shutil.which('strip')
 if not tool:return Path(path).read_bytes()
 with tempfile.TemporaryDirectory() as d:
  out=Path(d)/'program';subprocess.run([tool,'-o',str(out),str(path)],check=True);return out.read_bytes()
def place(disk,name,path):
 elf=stripped(path);assert elf[:4]==b'\x7fELF',f'{name} is not an ELF file'
 if len(elf)<=64<<20 and fits([(name,elf)]):
  install(disk,[(name,elf)]);print(f'[gate.program] {name}: {len(elf)>>20} MiB, in the program store',flush=True);return lambda guest:None
 need=32*len(elf);memory=4
 while memory<<30 < need+(1<<30):memory*=2
 have=os.environ.get('SEXOS_GATE_MEMORY','')
 if not (have.endswith('G') and have[:-1].isdigit() and int(have[:-1])>=memory):os.environ['SEXOS_GATE_MEMORY']=f'{memory}G'
 os.environ.setdefault('SEXOS_GATE_NIC','-netdev user,id=n0 -device e1000e,netdev=n0')
 class Handler(http.server.BaseHTTPRequestHandler):
  def do_GET(self):
   if self.path!='/bin/'+name:return self.send_error(404)
   self.send_response(200);self.send_header('Content-Length',str(len(elf)));self.end_headers();self.wfile.write(elf)
  def log_message(self,*a):pass
 class Quiet(http.server.ThreadingHTTPServer):daemon_threads=True
 server=Quiet(('127.0.0.1',0),Handler);threading.Thread(target=server.serve_forever,daemon=True).start()
 print(f'[gate.program] {name}: {len(elf)>>20} MiB, over the store; the guest fetches it to /bin/{name} (memory {os.environ["SEXOS_GATE_MEMORY"]})',flush=True)
 def put(guest):
  text,q=guest['text'],guest['q']
  def line(command,pattern,bound):
   guest['focus'](153);time.sleep(.5);start=len(text())
   for char in command:
    q.cmd('send-key',{'keys':[{'type':'qcode','data':k} for k in qcodes(char)],'hold-time':40});time.sleep(.03)
   q.key('ret');return guest['wait'](pattern,start,bound)
  line('mkdir /bin',r'\[spindle.fs.result\] kind=3 status=[03] ',120)
  began=time.time()
  got=line(f'fetch http://10.0.2.2:{server.server_address[1]}/bin/{name} /bin/{name}',r'\[spindle.fetch.line\] (Saved \d+ bytes|fetch: [^\n]*)',1500)
  assert got[1].startswith(f'Saved {len(elf)} bytes'),f'/bin/{name}: {got[1]}'
  print(f'[gate.program] {name} saved in {time.time()-began:.0f} s',flush=True)
 return put

def until(text,pattern,start,limit):
 """Waits for a line of the program, and stops at once if the system says the program ended badly."""
 import re
 end=time.time()+limit;bad=re.compile(r'\[std\.abort\]|\[shell\.program\.denied\]|\[app\.program\.rejected\]|\[crash\.record\]')
 while time.time()<end:
  now=text()[start:];found=re.search(pattern,now)
  if found:return found
  if bad.search(now):time.sleep(1);raise RuntimeError('the program stopped before: '+pattern)
  time.sleep(.5)
 raise TimeoutError(pattern)

def fault(text,path,name):
 """Names the function a page fault of the program happened in: the loader's entry line gives where the image sits."""
 import re,struct
 loaded=re.findall(r'\[app\.program\.loaded\][^\n]* entry=0x([0-9a-f]+)',text);rips=re.findall(r'\[(?:paging\.fault\.trap|crash\.record)\][^\n]* rip=0x([0-9a-f]+)',text)
 sym=shutil.which('llvm-symbolizer-20') or shutil.which('llvm-symbolizer');dump=shutil.which('llvm-objdump-20') or shutil.which('llvm-objdump')
 if not loaded or not rips or not sym:return
 base=int(loaded[-1],16)-struct.unpack_from('<Q',Path(path).read_bytes()[:64],24)[0]
 for at in dict.fromkeys(int(r,16)-base for r in rips[-4:]):
  print(f'--- where {name} faulted (image offset {at:#x}) ---\n'+subprocess.run([sym,'--obj='+str(path),'-f','-C','-p','-i','--relative-address',hex(at)],capture_output=True,text=True).stdout,flush=True)
  if dump:print(subprocess.run([dump,'-d','-C','--no-show-raw-insn',f'--start-address={at-40:#x}',f'--stop-address={at+16:#x}',str(path)],capture_output=True,text=True).stdout[-1500:],flush=True)
