"""Reproducible offline build: prepare / compile / package (or all).

Only dist/offline is distributable. build/offline contains PRIVATE build inputs.
The native extension requires the same Python 3.11 ABI as the bundled runtime.
"""
from pathlib import Path
import argparse
import ast
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
BUILD=ROOT/'build'/'offline'
STAGE=BUILD/'stage'
NATIVE=BUILD/'native'
LAUNCHER=BUILD/'launcher'
DIST=ROOT/'dist'/'offline'
PRIVATE={'offline_core','offline_seal','gomoku_desktop','alphazero_training','training_audit','__future__'}


def run(args,cwd=ROOT):
    subprocess.run([str(a) for a in args],cwd=cwd,check=True)


def prepare():
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    for path in (STAGE/'alphazero_training',NATIVE,LAUNCHER,DIST): path.mkdir(parents=True,exist_ok=True)
    if not (BUILD/'private-model.pack').is_file():
        run([ROOT/'.venv'/'Scripts'/'python.exe',ROOT/'release'/'export_offline.py'])
    for name in ('__init__','play_agent','train_alphazero','tactical_solver','v3_search','game_logger','training_audit'):
        shutil.copy2(ROOT/'alphazero_training'/(name+'.py'),STAGE/'alphazero_training'/(name+'.py'))
    ui=(ROOT/'Gomoku AI player V1.0.py').read_text(encoding='utf-8-sig')
    ui=ui.replace("APP_CAPTION = 'Gargantua - Gomoku AI'","APP_CAPTION = 'Gargantua Offline - Gomoku AI'")
    anchor='        return\n\n    def __init__(self,bPic'
    if ui.count(anchor) != 1: raise RuntimeError('Desktop notice insertion point changed')
    ui=ui.replace(anchor,"        draw_text(scr,self.fontLabel,INK_SOFT,\n"
                  "                  'NO PLAGIARISM | NO MODEL EXTRACTION',PANEL_X,SCREEN_HEIGHT - S(23))\n"
                  +anchor)
    (STAGE/'gomoku_desktop.py').write_text(ui,encoding='utf-8')
    raw=(BUILD/'private-model.pack').read_bytes()
    key,mask,nonce=os.urandom(32),os.urandom(32),os.urandom(12)
    cipher=nonce+AESGCM(key).encrypt(nonce,raw,b'Gargantua Offline / original model / 1')
    assert AESGCM(key).decrypt(nonce,cipher[12:],b'Gargantua Offline / original model / 1') == raw
    (STAGE/'engine.dat').write_bytes(cipher)
    combined=tuple(a^b for a,b in zip(key,mask))
    seal='''# PRIVATE GENERATED BUILD INPUT. Never distribute this source.
import ctypes
import hashlib
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

def open_sealed(encrypted):
    if hashlib.sha256(encrypted).hexdigest() != CIPHER_DIGEST:
        raise ValueError('Model integrity check failed')
    key = bytearray(a ^ b for a,b in zip(KEY_PART_A,KEY_PART_B))
    plain = bytearray(len(encrypted)-28)
    try:
        AESGCM(key).decrypt_into(encrypted[:12],encrypted[12:],b'Gargantua Offline / original model / 1',plain)
        return plain
    except Exception:
        ctypes.memset(ctypes.addressof(ctypes.c_char.from_buffer(plain)),0,len(plain))
        raise ValueError('Model authentication failed') from None
    finally:
        ctypes.memset(ctypes.addressof(ctypes.c_char.from_buffer(key)),0,len(key))
'''
    # The key parts are function-local constants inside compiled machine code.
    seal=seal.replace('CIPHER_DIGEST',repr(hashlib.sha256(cipher).hexdigest()))
    seal=seal.replace('KEY_PART_A',repr(tuple(mask))).replace('KEY_PART_B',repr(combined))
    (BUILD/'private-decryption.py').write_text(seal,encoding='utf-8')
    core=ast.parse((ROOT/'release'/'offline_core.py').read_text(encoding='utf-8'))
    # Keep decryption and model construction inside the compiled entry point,
    # rather than exposing a module-level callable that returns plaintext.
    class RemoveSealImport(ast.NodeTransformer):
        def visit_ImportFrom(self,node):
            return None if node.module == 'offline_seal' else node
    core=RemoveSealImport().visit(core)
    helpers=[node for node in core.body if isinstance(node,ast.FunctionDef) and node.name != 'main']
    main_node=next(node for node in core.body if isinstance(node,ast.FunctionDef) and node.name == 'main')
    core.body=[node for node in core.body if node not in helpers]
    main_node.body=ast.parse(seal).body+helpers+main_node.body
    ast.fix_missing_locations(core)
    (STAGE/'offline_core.py').write_text(ast.unparse(core)+'\n',encoding='utf-8')
    if (STAGE/'offline_seal.py').exists(): (STAGE/'offline_seal.py').unlink()
    manifest=json.loads((BUILD/'model-manifest.json').read_text())
    manifest['ciphertext_sha256']=hashlib.sha256(cipher).hexdigest()
    (BUILD/'model-manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    # The original checkpoint remains private in its existing location.
    (BUILD/'private-model.pack').unlink()
    print('Prepared authenticated encrypted resource; plaintext staging file removed.',flush=True)


def compile_native():
    # Keep compiler headers below Windows path limits (desktop app paths are long).
    os.environ['NUITKA_CACHE_DIR']=str(BUILD/'compiler-cache')
    run([sys.executable,'-m','nuitka','--mode=module','offline_core.py',
         '--include-module=gomoku_desktop',
         '--include-package=alphazero_training','--nofollow-import-to=torch,numpy,pygame,cryptography',
         '--python-flag=no_docstrings','--no-pyi-file','--mingw64','--assume-yes-for-downloads',
         '--jobs=4','--lto=yes','--output-dir='+str(NATIVE),
         '--report='+str(BUILD/'native-report.xml')],cwd=STAGE)


def package():
    import torch
    if torch.version.cuda is not None: raise RuntimeError('CPU-only PyTorch required')
    native=list(NATIVE.glob('offline_core*.pyd'))
    if len(native) != 1: raise RuntimeError('Expected one native core')
    native_digest=hashlib.sha256(native[0].read_bytes()).hexdigest()
    # No model, key or private application implementation appears in this wrapper.
    wrapper='''import hashlib
import multiprocessing
from pathlib import Path
import sys

if __name__ == '__main__':
    multiprocessing.freeze_support()
    root=Path(getattr(sys,'_MEIPASS',Path(__file__).parent))
    if hashlib.sha256((root/NATIVE_NAME).read_bytes()).hexdigest() != NATIVE_DIGEST:
        import ctypes
        ctypes.windll.user32.MessageBoxW(None,'Application integrity check failed. Please use the original release.','Gargantua Offline',16)
        raise SystemExit(1)
    import offline_core
    raise SystemExit(offline_core.main())
'''
    wrapper=wrapper.replace('NATIVE_NAME',repr(native[0].name)).replace('NATIVE_DIGEST',repr(native_digest))
    entry=LAUNCHER/'GargantuaOffline.py'
    entry.write_text(wrapper,encoding='utf-8')
    external={'pygame.gfxdraw','cryptography.hazmat.primitives.ciphers.aead','torch.nn.functional'}
    for path in STAGE.rglob('*.py'):
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8-sig'))):
            if isinstance(node,ast.Import): external.update(a.name for a in node.names if a.name.split('.')[0] not in PRIVATE)
            elif isinstance(node,ast.ImportFrom) and node.level == 0 and node.module and node.module.split('.')[0] not in PRIVATE:
                external.add(node.module)
    run([sys.executable,'-m','PyInstaller','--noconfirm','--clean','--onefile','--windowed','--noupx',
         '--name=GargantuaOffline','--distpath='+str(DIST),'--workpath='+str(BUILD/'pyinstaller'),
         '--specpath='+str(BUILD),'--paths='+str(NATIVE),'--hidden-import=offline_core',
         '--add-data='+str(STAGE/'engine.dat')+';.',
         '--exclude-module=pytest','--exclude-module=IPython','--exclude-module=matplotlib',
         *['--hidden-import='+name for name in sorted(external)],str(entry)],cwd=LAUNCHER)
    from PyInstaller.archive.readers import CArchiveReader
    archive=CArchiveReader(str(DIST/'GargantuaOffline.exe'))
    names=list(archive.toc)
    python_modules=[]
    for name in tuple(names):
        if name.endswith('.pyz'): python_modules+=list(archive.open_embedded_archive(name).toc)
    forbidden=[name for name in names if name.lower().endswith(('.pt','.pth','.onnx','.npz','.key','.pack'))]
    forbidden += [name for name in names if name.replace('\\','/').split('/')[0].split('.')[0] in PRIVATE-{'__future__'}
                  and not name.endswith('.pyd')]
    forbidden += [name for name in python_modules if name.split('.')[0] in PRIVATE-{'__future__'}]
    if forbidden: raise RuntimeError('Private plaintext/bytecode leaked into archive: '+repr(forbidden))
    assert native[0].name in names and 'engine.dat' in names
    manifest=json.loads((BUILD/'model-manifest.json').read_text())
    exe=DIST/'GargantuaOffline.exe'
    manifest.update({'target':'Windows 10/11 x64 CPU offline','native_core_sha256':native_digest,
                     'exe_sha256':hashlib.sha256(exe.read_bytes()).hexdigest(),'exe_bytes':exe.stat().st_size,
                     'archive_check':'PASS: no plaintext checkpoint or private Python bytecode',
                     'protection':'native private code, AES-256-GCM model, RAM-only decryption; not extraction-proof',
                     'packages':{p:importlib.metadata.version(p) for p in ('torch','numpy','pygame','cryptography','nuitka','pyinstaller')}})
    (DIST/'build-manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    (DIST/'SHA256SUMS.txt').write_text(manifest['exe_sha256']+'  GargantuaOffline.exe\n',encoding='ascii')
    shutil.copy2(ROOT/'release'/'NOTICE_OFFLINE.txt',DIST/'禁止剽窃-NOTICE.txt')
    shutil.copy2(ROOT/'release'/'README_OFFLINE.txt',DIST/'README.txt')
    licenses=DIST/'licenses'
    licenses.mkdir(exist_ok=True)
    for package_name in sorted({d.metadata['Name'] for d in importlib.metadata.distributions() if d.metadata['Name']}):
        distribution=importlib.metadata.distribution(package_name)
        for path in distribution.files or []:
            if any(term in path.name.lower() for term in ('license','copying','copyright')) and path.suffix not in ('.py','.pyc'):
                source=Path(distribution.locate_file(path))
                if source.is_file():
                    target=licenses/package_name/str(path).replace('..','_')
                    target.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copy2(source,target)
    shutil.copy2(Path(sys.base_prefix)/'LICENSE.txt',licenses/'Python-LICENSE.txt')
    print('OFFLINE BUILD COMPLETE:',exe,flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('step',choices=('prepare','compile','package','all'),default='all',nargs='?')
    args=parser.parse_args()
    if sys.platform != 'win32' or sys.maxsize <= 2**32: raise RuntimeError('Windows x64 required')
    if args.step in ('all','prepare'): prepare()
    if args.step in ('all','compile'): compile_native()
    if args.step in ('all','package'): package()
