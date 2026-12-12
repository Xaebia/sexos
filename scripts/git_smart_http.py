#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Serves git repositories over git's smart HTTP protocol through `git http-backend` (CGI),
for gates that clone and fetch from inside QEMU (scripts/git_gate.py).

  git_smart_http.py ROOT PORT [--chunked]

`serve(root, chunked)` starts it on a free port in a thread and returns the server.
With chunked, responses use Transfer-Encoding: chunked (as GitHub's do) instead of a
Content-Length."""
import http.server,os,subprocess,sys,threading

def handler(root,chunked):
 class H(http.server.BaseHTTPRequestHandler):
  protocol_version='HTTP/1.1'
  def log_message(self,*a):pass
  def go(self):
   path,_,query=self.path.partition('?')
   n=int(self.headers.get('Content-Length') or 0);body=self.rfile.read(n) if n else b''
   env=dict(os.environ,GIT_PROJECT_ROOT=str(root),GIT_HTTP_EXPORT_ALL='1',PATH_INFO=path,QUERY_STRING=query,
            REQUEST_METHOD=self.command,CONTENT_TYPE=self.headers.get('Content-Type',''),CONTENT_LENGTH=str(len(body)),
            REMOTE_USER='gate',REMOTE_ADDR='127.0.0.1',GIT_PROTOCOL=self.headers.get('Git-Protocol',''))
   out=subprocess.run(['git','http-backend'],input=body,env=env,capture_output=True).stdout
   head,sep,data=out.partition(b'\r\n\r\n')
   if not sep:head,sep,data=out.partition(b'\n\n')
   status=200;hs=[]
   for l in head.decode().splitlines():
    k,_,v=l.partition(':')
    if k.lower()=='status':status=int(v.split()[0])
    elif k:hs.append((k,v.strip()))
   self.send_response(status)
   for k,v in hs:self.send_header(k,v)
   if chunked:
    self.send_header('Transfer-Encoding','chunked');self.end_headers()
    for i in range(0,len(data),8192):c=data[i:i+8192];self.wfile.write(b'%x\r\n'%len(c)+c+b'\r\n')
    self.wfile.write(b'0\r\n\r\n')
   else:
    self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
  do_GET=do_POST=go
 return H

def serve(root,chunked=False,port=0):
 web=http.server.ThreadingHTTPServer(('127.0.0.1',port),handler(root,chunked))
 threading.Thread(target=web.serve_forever,daemon=True).start()
 return web

if __name__=='__main__':
 serve(sys.argv[1],'--chunked' in sys.argv,int(sys.argv[2]));threading.Event().wait()
