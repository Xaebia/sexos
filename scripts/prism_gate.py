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
  F2 arrives as the web names it (`[prism.title] key F2 113`);
* Ctrl+L and an address typed into the toolbar (itself a page the engine draws) take the
  page there (`[prism.title] Prism 42`, the start page).

Then the network and the cache kept in Files (a second visit), on SexOS's own stack, against a small site this script serves:
`run +net prism http://10.0.2.2:PORT/net/`. The address redirects and sets a cookie; the
page behind it wants the cookie back and brings a packed style sheet, a script, a
picture, a request made while the script waits and one made with fetch. The title the
page ends with says each of them arrived (`net ok css=7px img=3 cookie=seen=1 sync=42
fetch=42`).

It reports what the run said even when it fails: a first-run fault is a result. The
screen is kept as prism.png beside the logs."""
import argparse,gzip,http.server,os,re,shutil,struct,sys,threading,time,zlib
from pathlib import Path
os.environ.setdefault('SEXOS_GATE_BOUND','2700')
os.environ.setdefault('SEXOS_GATE_MEMORY','4G')
def png(w,h,rgb):
 raw=b''.join(b'\0'+bytes(rgb)*w for _ in range(h))
 def chunk(kind,data):return struct.pack('>I',len(data))+kind+data+struct.pack('>I',zlib.crc32(kind+data))
 return b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b'')
PAGE=b"""<!doctype html><meta charset=utf-8><title>net loading</title><link rel=stylesheet href=style.css>
<p>Prism network check</p><img id=p src=dot.png><script src=code.js></script>"""
CODE=b"""var x=new XMLHttpRequest();x.open('GET','data.json',false);x.send();var sync=JSON.parse(x.responseText).n;
var img=document.getElementById('p');
function done(){fetch('data.json').then(function(r){return r.json()}).then(function(d){
 document.title='net ok css='+getComputedStyle(document.body).marginLeft+' img='+img.naturalWidth+' cookie='+document.cookie+' sync='+sync+' fetch='+d.n})
 .catch(function(e){document.title='net fetch failed '+e})}
if(img.complete&&img.naturalWidth)done();else{img.onload=done;img.onerror=function(){document.title='net picture failed'}}"""
# A real clip for the page's <video>: Prism's player fetches it itself, by range.
CLIP=(Path(__file__).resolve().parent.parent/'apps/play/tests/clip.mp4').read_bytes()
VIDEO=b"""<!doctype html><meta charset=utf-8><title>video waiting</title><body style="margin:0;background:#fff">
<video id=v muted playsinline width=320 src="/media/clip.mp4"></video><script>var v=document.getElementById('v'),size='';
v.onerror=function(){document.title='video failed '+(v.error&&v.error.code)};
v.onloadedmetadata=function(){size=v.videoWidth+'x'+v.videoHeight;document.title='video meta '+size};
v.ontimeupdate=function(){if(v.currentTime>0.2&&!v.paused&&v.videoWidth)document.title='video ok '+v.videoWidth+'x'+v.videoHeight+' moving'};
['playing','pause','waiting','stalled','suspend','canplay','canplaythrough','timeupdate','seeking','emptied','abort'].forEach(function(n){v.addEventListener(n,function(){console.log('video '+n+' t='+v.currentTime.toFixed(2)+' ready='+v.readyState+' paused='+v.paused)})});
setTimeout(function(){console.log('video after 6 s t='+v.currentTime.toFixed(2)+' ready='+v.readyState+' paused='+v.paused+' ended='+v.ended+' net='+v.networkState)},6000);v.onended=function(){document.title='video ok '+v.videoWidth+'x'+v.videoHeight+' ended t='+v.currentTime.toFixed(2)};
v.play().catch(function(e){document.title='video refused '+e.name})</script>"""
asked=[]
sent=[]
again=[]
ranges=[]
class Handler(http.server.BaseHTTPRequestHandler):
 protocol_version='HTTP/1.1'
 def send(self,code,body=b'',kind='text/html; charset=utf-8',extra=()):
  self.send_response(code);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)))
  for k,v in extra:self.send_header(k,v)
  self.end_headers();self.wfile.write(body)
 def do_GET(self):
  path=self.path.split('?')[0];asked.append(path)
  if path=='/net/site/page' and not sent:sent.extend(f'{k}: {v}' for k,v in self.headers.items())
  if path=='/net/':return self.send(302,extra=[('Location','/net/site/page'),('Set-Cookie','seen=1; Path=/')])
  if path=='/media/page':return self.send(200,VIDEO)
  if path=='/media/clip.mp4':
   want=self.headers.get('Range','');ranges.append(want)
   m=re.fullmatch(r'bytes=(\d+)-(\d*)',want)
   if not m:return self.send(200,CLIP,'video/mp4',[('Accept-Ranges','bytes')])
   a=int(m[1]);b=min(int(m[2]) if m[2] else len(CLIP)-1,len(CLIP)-1)
   if a>b:return self.send(416,extra=[('Content-Range',f'bytes */{len(CLIP)}')])
   return self.send(206,CLIP[a:b+1],'video/mp4',[('Accept-Ranges','bytes'),('Content-Range',f'bytes {a}-{b}/{len(CLIP)}')])
  if not path.startswith('/net/site/'):return self.send(404,b'not here')
  if 'seen=1' not in self.headers.get('Cookie',''):return self.send(403,b'<title>net no cookie</title>no cookie came back')
  name=path.removeprefix('/net/site/')
  if name=='page':return self.send(200,PAGE)
  if name=='style.css':
   # Kept by its tag: a second visit asks whether it changed and is told no.
   if self.headers.get('If-None-Match')=='"v1"':again.append(name);return self.send(304,extra=[('ETag','"v1"')])
   return self.send(200,gzip.compress(b'body{margin-left:7px;background:#fff}'),'text/css',[('Content-Encoding','gzip'),('ETag','"v1"')])
  if name=='code.js':return self.send(200,CODE,'text/javascript',[('Cache-Control','max-age=600')])
  if name=='dot.png':return self.send(200,png(3,3,(255,0,0)),'image/png')
  if name=='data.json':return self.send(200,b'{"n":42}','application/json')
  self.send(404,b'not here')
 def do_HEAD(self):
  if self.path.split('?')[0]=='/media/clip.mp4':
   self.send_response(200);self.send_header('Content-Type','video/mp4');self.send_header('Content-Length',str(len(CLIP)));self.send_header('Accept-Ranges','bytes');self.end_headers();return
  self.send_response(404);self.send_header('Content-Length','0');self.end_headers()
 def log_message(self,*a):pass
class Quiet(http.server.ThreadingHTTPServer):daemon_threads=True
server=Quiet(('127.0.0.1',0),Handler);PORT=server.server_address[1]
threading.Thread(target=server.serve_forever,daemon=True).start()
os.environ['SEXOS_GATE_NIC']='-netdev user,id=n0 -device e1000e,netdev=n0'
from lua_gate import qcodes
def typed(q,text,gap=.05):
 for ch in text:q.cmd('send-key',{'keys':[{'type':'qcode','data':k} for k in qcodes(ch)],'hold-time':40});time.sleep(gap)
from big_program import fault,place,until
from quil_autosave_gate import boot
def main():
 p=argparse.ArgumentParser();p.add_argument('--iso',required=True,type=Path);p.add_argument('--prism',required=True,type=Path)
 p.add_argument('--source-disk',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--resolution',default='1280x800');a=p.parse_args()
 elf=a.prism.read_bytes();assert elf[:4]==b'\x7fELF','prism is not an ELF file'
 assert len(elf)>(20<<20),'prism is the build without its WebKit engine (it is far too small)'
 print(f'[prism.gate] prism is {len(elf)>>20} MiB',flush=True)
 a.out.mkdir(parents=True,exist_ok=True);disk=a.out/'nvme.img';shutil.copyfile(a.source_disk,disk)
 put=place(disk,'prism',a.prism)
 g=boot(a.iso,disk,a.out,'prism',a.resolution);t=g['text'];q=g['q']
 def named(text):
  fault(text,a.prism,'prism')
  at=re.findall(r'\[web\.abort\] (?:at|from)=(0x[0-9a-f]+)',text) or [x for row in re.findall(r'\[std\.abort\] callers=([0-9a-fx,]+)',text) for x in row.split(',') if x]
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
  put(g)
  s=len(t());g['focus'](153);time.sleep(.5)
  typed(q,'run prism about:check')
  q.key('ret')
  try:
   ready=until(t,r'\[prism\.ready\] target=(\d+) task=(\d+) fonts=(\d+) size=(\d+)x(\d+)\n',s,600)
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
   # The toolbar is a page too: Ctrl+L puts the keys into its address field, Enter goes.
   k=len(t());q.cmd('send-key',{'keys':[{'type':'qcode','data':'ctrl'},{'type':'qcode','data':'l'}],'hold-time':40});time.sleep(.6)
   typed(q,'about:start',.08)
   q.key('ret');g['wait'](r'\[prism\.title\] Prism 42\n',k,120)
   time.sleep(1);shot('prism-start')
   # Tabs: Ctrl+T opens one with the keys in the address field, Ctrl+W closes it again.
   chord=lambda key:q.cmd('send-key',{'keys':[{'type':'qcode','data':'ctrl'},{'type':'qcode','data':key}],'hold-time':40})
   k=len(t());chord('t');g['wait'](r'\[prism\.tab\] opened n=2 of=2\n',k,60);time.sleep(.6)
   typed(q,'about:check',.08)
   q.key('ret');g['wait'](r'\[prism\.title\] check',k,120)
   time.sleep(1);shot('prism-tabs')
   chord('w');g['wait'](r'\[prism\.tab\] closed n=2 left=1\n',k,60)
   # Each Prism is closed before the next starts (Ctrl+W on its last tab): the desktop
   # tiles its windows, and four of them leave a page a few rows high.
   def shut():
    newest=int(re.findall(r'\[shell.program.launch\] target=\d+ task=\d+ surface=(\d+)',t())[-1])
    g['focus'](newest);time.sleep(.5);k=len(t());chord('w');g['wait'](r'\[prism\.closed\] ',k,60);time.sleep(1)
   shut()
   # The network.
   n=len(t());g['focus'](153);time.sleep(.5)
   typed(q,f'run +net prism http://10.0.2.2:{PORT}/net/')
   q.key('ret')
   try:
    g['wait'](r'\[prism\.title\] net ok css=7px img=3 cookie=seen=1 sync=42 fetch=42\n',n,300)
   finally:
    print(f'[prism.gate] the site was asked for: {asked}',flush=True);print('[prism.gate] a page is asked for with these lines:\n  '+'\n  '.join(sent),flush=True);time.sleep(1);shot('prism-net')
   shut()
   # The cache, kept in Files: a second Prism shows the same page without asking for the
   # script again (fresh for ten minutes) and is told the style sheet did not change.
   time.sleep(6);n=len(t());g['focus'](153);time.sleep(.5)
   typed(q,f'run +net prism http://10.0.2.2:{PORT}/net/')
   q.key('ret')
   try:
    g['wait'](r'\[prism\.title\] net ok css=7px img=3 cookie=seen=1 sync=42 fetch=42\n',n,300)
   finally:
    print(f'[prism.gate] after the second visit the site was asked for: {asked}; not changed: {again}',flush=True)
   shut()
   assert asked.count('/net/site/code.js')==1,'the kept script was asked for again'
   assert again==['style.css'],'the kept style sheet was not asked about with its tag'
   # A real clip in a page: the engine's <video> on Prism's own player and decoders.
   n=len(t());g['focus'](153);time.sleep(.5)
   typed(q,f'run +net prism http://10.0.2.2:{PORT}/media/page')
   q.key('ret')
   try:
    g['wait'](r'\[prism\.title\] video ok 320x240 (moving|ended t=2\.00)\n',n,240)
    # Pictures were shown, not only counted past: the player says how many when it ends.
    shown=int(g['wait'](r'\[prism\.media\] stream=1 ended frames=(\d+) at_ms=\d+\n',n,60)[1])
    assert shown>=5,f'the clip ended after {shown} pictures'
   finally:
    print(f'[prism.gate] the clip was asked for with: {ranges[:12]} ({len(ranges)} asks)',flush=True);time.sleep(1);shot('prism-video')
   # A real site over HTTP/2, told only (the open web is not this gate's to pass or fail):
   # Wikipedia answers a browser that speaks only HTTP/1.1 with "we suspect this request is automated".
   n=len(t())
   try:
    shut();n=len(t());g['focus'](153);time.sleep(.5)
    typed(q,'run +net prism https://en.wikipedia.org/wiki/Microkernel')
    q.key('ret')
    title=g['wait'](r'\[prism\.title\] ([^\n]*)\n',n,150)[1];time.sleep(8);shot('prism-wikipedia')
    print(f'[prism.gate] the open web: Wikipedia gave the title "{title}"',flush=True)
   except Exception as e:
    print(f'[prism.gate] the open web: no title from Wikipedia ({type(e).__name__}); not counted',flush=True)
   seen=[l[:200] for l in t()[n:].split('\n') if '[net.tls.agreed]' in l or '[prism.loaded]' in l or '[prism.failed]' in l or 'automated' in l]
   print('[prism.gate] the open web said:\n'+'\n'.join(seen[:14]),flush=True)
   text=t()[s:];assert '[std.abort]' not in text and 'KERNEL PANIC' not in text and 'KERNEL PAGE FAULT' not in text and 'panicked' not in text,'a fault after the checks passed'
  except Exception as e:
   time.sleep(2);shot('prism-failed');said=''.join(l+'\n' for l in t()[s:].split('\n') if keep.search(l) and '[app.program.code]' not in l and 'eligible=1' not in l)[-8000:]
   print(f'[prism.gate] FAILED: {type(e).__name__}: {str(e)[:300]}\n--- what the system said ---\n{said}',flush=True)
   print('--- the last lines, whatever they are ---\n'+'\n'.join(l[:240] for l in t()[s:].split('\n')[-60:]),flush=True)
   named(t()[s:]);sys.exit('[prism.gate] failed')
  print('[prism.gate] passed\n'+''.join(l+'\n' for l in t()[s:].split('\n') if '[prism.' in l),flush=True)
 finally:
  g['stop']()
if __name__=='__main__':main()
