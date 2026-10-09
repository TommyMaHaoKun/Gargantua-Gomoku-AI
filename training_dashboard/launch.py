"""Open an existing dashboard or start its hidden local server."""
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import webbrowser

URL='http://127.0.0.1:8765'


def ready():
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(URL+'/health',timeout=1) as r:
            return json.load(r).get('service')=='gargantua-training-dashboard'
    except Exception:return False


def main():
    if not ready():
        root=Path(__file__).resolve().parents[1]
        log=root/'output/training_multi_20260911/dashboard';log.mkdir(parents=True,exist_ok=True)
        with (log/'server.log').open('ab') as output:
            subprocess.Popen([sys.executable,str(root/'training_dashboard/server.py')],cwd=root,
                stdout=output,stderr=output,stdin=subprocess.DEVNULL,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        for _ in range(40):
            if ready():break
            time.sleep(.25)
        else:
            import ctypes
            ctypes.windll.user32.MessageBoxW(0,'监控面板启动失败，请检查 8765 端口或 server.log。','训练监控',16)
            return
    if '--no-browser' not in sys.argv:webbrowser.open(URL)


if __name__=='__main__':main()
