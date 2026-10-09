"""Build a model-free Windows x64 EXE in .release-venv."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT/'build'/'release'
STAGE = BUILD/'online-stage'
DIST = ROOT/'dist'


def main():
    if sys.platform != 'win32' or sys.maxsize <= 2**32: raise RuntimeError('Windows x64 required')
    (STAGE/'alphazero_training').mkdir(parents=True,exist_ok=True)
    DIST.mkdir(parents=True,exist_ok=True)
    for name in ('release_core.py','remote_agent.py'):
        shutil.copy2(ROOT/'release'/name,STAGE/name)
    shutil.copy2(ROOT/'Gomoku AI player V1.0.py',STAGE/'gomoku_desktop.py')
    for name in ('__init__.py','game_logger.py'):
        shutil.copy2(ROOT/'alphazero_training'/name,STAGE/'alphazero_training'/name)
    shutil.copy2(ROOT/'build'/'server'/'server.crt',STAGE/'server.crt')
    wrapper = STAGE/'Gargantua.py'
    wrapper.write_text('import release_core\nif __name__ == "__main__":\n'
                       '    raise SystemExit(release_core.main())\n',encoding='utf-8')
    subprocess.run([sys.executable,'-m','PyInstaller','--noconfirm','--clean','--onefile','--windowed',
                    '--name=Gargantua','--noupx','--distpath='+str(DIST),
                    '--workpath='+str(BUILD/'pyinstaller'),'--specpath='+str(BUILD),
                    '--paths='+str(STAGE),'--add-data='+str(STAGE/'server.crt')+';.',
                    '--exclude-module=torch','--exclude-module=alphazero_training.play_agent',
                    '--exclude-module=pytest','--exclude-module=IPython',
                    '--exclude-module=matplotlib',str(wrapper)],cwd=STAGE,check=True)
    from PyInstaller.archive.readers import CArchiveReader
    archive = CArchiveReader(str(DIST/'Gargantua.exe'))
    names = list(archive.toc)
    for name in tuple(names):
        if name.endswith('.pyz'):
            names += list(archive.open_embedded_archive(name).toc)
    forbidden = [name for name in names if name.lower().endswith(('.pt','.pth','.onnx','.npz','.key'))
                 or name.startswith(('torch','alphazero_training.play_agent','alphazero_training.train_alphazero'))]
    if forbidden: raise RuntimeError('Private content in EXE: '+repr(forbidden))
    exe = DIST/'Gargantua.exe'
    digest = hashlib.sha256(exe.read_bytes()).hexdigest()
    manifest = {'target':'Windows 10/11 x64','mode':'online, no model weights in client',
                'server':'https://your-server.example.com:8443','exe_sha256':digest,'exe_bytes':exe.stat().st_size,
                'archive_model_scan':'PASS','python':sys.version,
                'packages':{name:importlib.metadata.version(name) for name in ('pygame','numpy','pyinstaller')}}
    (DIST/'build-manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    (DIST/'SHA256SUMS.txt').write_text(digest+'  Gargantua.exe\n',encoding='ascii')
    shutil.copy2(ROOT/'release'/'README.txt',DIST/'README.txt')
    licenses = DIST/'licenses'
    licenses.mkdir(exist_ok=True)
    for package in ('numpy','pygame','pyinstaller'):
        distribution = importlib.metadata.distribution(package)
        for path in distribution.files or []:
            if any(word in path.name.lower() for word in ('license','copying','copyright')) and path.suffix != '.py':
                source = Path(distribution.locate_file(path))
                if source.is_file():
                    target = licenses/package/str(path).replace('..','_')
                    target.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copy2(source,target)
    python_license = Path(sys.base_prefix)/'LICENSE.txt'
    if python_license.is_file(): shutil.copy2(python_license,licenses/'Python-LICENSE.txt')
    print('BUILT',exe,flush=True)


if __name__ == '__main__': main()
