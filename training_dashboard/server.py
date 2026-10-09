"""Loopback-only monitor. Persistent SSH streams live snapshots once per second."""
import atexit
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import queue
from pathlib import Path
import subprocess
import threading
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PORT=8765
INTERVAL=1
CACHE=ROOT/'output/training_multi_20260911/dashboard'


class Poller:
    def __init__(self):
        self.lock=threading.Lock();self.event=threading.Event()
        self.active_until=0;self.last_attempt=0;self.last_success=None;self.error=None;self.data=None
        self.collecting=False
        self.process=None;self.stream=None;self.last_received=0;self.last_saved=0
        try:
            self.data=json.loads((CACHE/'last-snapshot.json').read_text(encoding='utf-8'))
            self.last_success=self.data['observed_at']
        except (FileNotFoundError,ValueError):pass

    def view(self):
        with self.lock:
            self.active_until=time.time()+8
            self.event.set()
            value={'data':copy.deepcopy(self.data),'last_success':self.last_success,'last_attempt':self.last_attempt,
                   'error':self.error,'collecting':self.collecting,'refresh_seconds':INTERVAL,'server_now':time.time()}
        try:
            p=json.loads((ROOT/'build/authorized/champion-feed/last-check.json').read_text(encoding='utf-8'))
            value['publication']={k:p.get(k) for k in ('checked_at','status','default')}
        except (FileNotFoundError,ValueError):value['publication']=None
        return value

    def disconnect(self):
        process=self.process;self.process=None
        if process is not None:
            if process.poll() is None:process.terminate()
            try:process.wait(timeout=2)
            except subprocess.TimeoutExpired:process.kill();process.wait(timeout=2)
        with self.lock:self.collecting=False

    def connect(self):
        key=Path.home()/'.ssh/gargantua_stage_a_20260912'
        args=['ssh','-p','31679','-i',str(key),'-o','UserKnownHostsFile='+str(Path.home()/'.ssh/gargantua_stage_a_known_hosts'),'-o','StrictHostKeyChecking=yes',
            '-o','BatchMode=yes','-o','ConnectTimeout=7','-o','ServerAliveInterval=5',
            '-o','ServerAliveCountMax=2','root@your-training-server.example.com',
            '/root/miniconda3/bin/python -u - --stream']
        process=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
            text=True,encoding='utf-8',creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        self.process=process;self.stream=queue.Queue(maxsize=4);stream=self.stream
        def enqueue(item):
            while True:
                try:stream.put_nowait(item);break
                except queue.Full:
                    try:stream.get_nowait()
                    except queue.Empty:pass
        def receive():
            try:
                for line in process.stdout:enqueue(line)
            finally:
                process.stdout.close();enqueue(None)
        threading.Thread(target=receive,daemon=True).start()
        process.stdin.write((HERE/'collect.py').read_text(encoding='utf-8'))
        process.stdin.close()
        self.last_received=time.time()

    def accept(self,data):
        if not isinstance(data.get('observed_at'),(int,float)):
            with self.lock:self.error='服务器数据暂不可读；显示上次成功数据'
            return
        if time.time()-self.last_saved>=15:
            CACHE.mkdir(parents=True,exist_ok=True)
            tmp=CACHE/'last-snapshot.tmp';tmp.write_text(json.dumps(data),encoding='utf-8');tmp.replace(CACHE/'last-snapshot.json')
            self.last_saved=time.time()
        with self.lock:
            self.data=data;self.last_success=data['observed_at'];self.error=None;self.collecting=False

    def loop(self):
        while True:
            self.event.wait(timeout=.15);self.event.clear()
            now=time.time()
            if now>self.active_until:
                self.disconnect();continue
            try:
                if self.process is None:
                    if now-self.last_attempt<5:continue
                    with self.lock:self.last_attempt=now;self.collecting=True
                    self.connect()
                while True:
                    try:line=self.stream.get_nowait()
                    except queue.Empty:break
                    if line is None:raise RuntimeError('Stream closed')
                    self.last_received=time.time();self.accept(json.loads(line))
                if now-self.last_received>12:raise TimeoutError('Stream stalled')
            except Exception:
                self.disconnect()
                with self.lock:
                    self.error='连接或读取失败；显示上次成功数据';self.last_attempt=time.time()


def serve():
    poller=Poller()
    atexit.register(poller.disconnect)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_GET(self):
            host=self.headers.get('Host','')
            if host not in (f'127.0.0.1:{PORT}',f'localhost:{PORT}'):
                self.send_error(403);return
            if self.path=='/health':body=b'{"service":"gargantua-training-dashboard"}';ctype='application/json'
            elif self.path=='/api/status':body=json.dumps(poller.view(),allow_nan=False).encode();ctype='application/json'
            elif self.path in ('/','/index.html'):body=(HERE/'index.html').read_bytes();ctype='text/html; charset=utf-8'
            else:self.send_error(404);return
            self.send_response(200)
            self.send_header('Content-Type',ctype);self.send_header('Content-Length',str(len(body)))
            self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers();self.wfile.write(body)
    server=ThreadingHTTPServer(('127.0.0.1',PORT),Handler)
    threading.Thread(target=poller.loop,daemon=True).start()
    server.serve_forever()


if __name__=='__main__':serve()
