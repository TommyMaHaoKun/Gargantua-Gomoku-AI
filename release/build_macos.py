"""Build and verify the private Apple Silicon application on macOS only."""
import ast
import hashlib
import json
import importlib.metadata
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / 'build/macos'
STAGE = BUILD / 'stage'
OUT = ROOT / 'dist/macos'
TITLE = 'Guargantua Developer V1.1'
REPO = 'TommyMaHaoKun/Garguantua-Authorized-Offline-Version'
PRIVATE = {'authorized_core', 'developer_ui', 'developer', 'alphazero_training'}


def run(args, **kwargs):
    subprocess.run([str(a) for a in args], check=True, **kwargs)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    if sys.platform != 'darwin' or platform.machine() != 'arm64':
        raise RuntimeError('Requires a native Apple Silicon macOS builder')
    for folder in (BUILD, STAGE, OUT):
        folder.mkdir(parents=True, exist_ok=True)
    native = BUILD / 'engine'
    eigen = subprocess.check_output(['brew', '--prefix', 'eigen'], text=True).strip()
    run(['cmake', '-S', ROOT/'third_party/KataGomo/cpp', '-B', native,
         '-DUSE_BACKEND=EIGEN', '-DNO_GIT_REVISION=1', '-DUSE_AVX2=0',
         '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_OSX_ARCHITECTURES=arm64',
         '-DCMAKE_OSX_DEPLOYMENT_TARGET=14.0', '-DCMAKE_CXX_FLAGS=-I'+eigen+'/include/eigen3'])
    run(['cmake', '--build', native, '--target', 'katago', '-j', '3'])
    runtime = BUILD/'runtime'; runtime.mkdir(exist_ok=True)
    shutil.copy2(native/'katago', runtime/'katagomo-eigen')
    shutil.copy2(ROOT/'developer/runtime/analysis.cfg', runtime/'analysis.cfg')

    assets = BUILD/'assets'; assets.mkdir(exist_ok=True)
    run(['gh', 'release', 'download', 'v1.0', '-R', REPO, '-p', 'models.json', '-D', assets, '--clobber'])
    manifest = json.loads((assets/'models.json').read_text())
    model = next(e for e in manifest['models'] if e['id'] == 'multi-g000240')
    run(['gh', 'release', 'download', 'v1.0', '-R', REPO, '-p', model['asset'], '-D', assets, '--clobber'])
    plain = assets/model['asset']
    if sha(plain) != model['sha256']:
        raise ValueError('Seed checksum mismatch')
    model['file'] = 'models/' + model['asset']
    catalog = {'schema': 1, 'default': model['id'], 'models': [model]}
    (BUILD/'seed-catalog.json').write_text(json.dumps(catalog), encoding='utf-8')

    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    key, nonce = AESGCM.generate_key(bit_length=256), os.urandom(12)
    (BUILD/'seed-model.enc').write_bytes(nonce + AESGCM(key).encrypt(nonce, plain.read_bytes(), b'Gargantua-macOS-v1'))
    plain.unlink()
    for package, names in (
        ('developer', ('__init__', 'paths', 'agents', 'desktop', 'game_logger', 'github_updates', 'authorized_smoke', 'rapfi')),
        ('alphazero_training', ('__init__', 'play_agent', 'train_alphazero', 'tactical_solver', 'v3_search', 'training_audit'))):
        (STAGE/package).mkdir(exist_ok=True)
        for name in names:
            shutil.copy2(ROOT/package/(name+'.py'), STAGE/package/(name+'.py'))
    (STAGE/'developer/bundled_seed.py').write_text('''import hashlib, json, os
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
def install(root, library):
    catalog = json.loads((root/'seed-catalog.json').read_text())
    item = catalog['models'][0]
    target = library/item['file']
    if not target.exists():
        raw = (root/'seed-model.enc').read_bytes()
        data = AESGCM(bytes.fromhex(KEY)).decrypt(raw[:12], raw[12:], b'Gargantua-macOS-v1')
        if hashlib.sha256(data).hexdigest() != item['sha256']:
            raise ValueError('Seed integrity failure')
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix('.tmp')
        with temporary.open('wb') as stream:
            stream.write(data); stream.flush(); os.fsync(stream.fileno())
        temporary.chmod(0o600)
        temporary.replace(target)
    if not (library/'catalog.json').exists():
        (library/'catalog.json').write_text(json.dumps(catalog), encoding='utf-8')
'''.replace('KEY', repr(key.hex())), encoding='utf-8')
    shutil.copy2(ROOT/'Guargantua Developer.py', STAGE/'developer_ui.py')
    (STAGE/'authorized_core.py').write_text('''import sys
def main():
    if len(sys.argv) == 3 and sys.argv[1] == '--verify-runtime':
        from developer.authorized_smoke import run
        return run(sys.argv[2])
    import developer_ui
    from developer.desktop import run
    return run(developer_ui)
''')
    run([sys.executable, '-m', 'nuitka', '--mode=module', 'authorized_core.py',
         '--include-module=developer_ui', '--include-package=developer', '--include-package=alphazero_training',
         '--nofollow-import-to=torch,numpy,pygame,tkinter,cryptography,keyring',
         '--no-pyi-file', '--jobs=3', '--assume-yes-for-downloads', '--output-dir='+str(BUILD/'compiled')], cwd=STAGE)

    rapfi = BUILD/'rapfi-third-party'; engine = rapfi/'engine'; engine.mkdir(parents=True, exist_ok=True)
    for name in ('Rapfi-engine.7z', 'Rapfi-250615-source.zip', 'Copying.txt', 'THIRD_PARTY_RAPFI.md'):
        run(['gh', 'release', 'download', 'v1.0', '-R', REPO, '-p', name, '-D', rapfi, '--clobber'])
    import py7zr
    wanted = ('pbrain-rapfi-macos-apple-silicon', 'config.toml', 'model210901.bin',
              'mix9svqfreestyle_bsmix.bin.lz4', 'mix9svqrenju_bs15_black.bin.lz4',
              'mix9svqrenju_bs15_white.bin.lz4', 'mix9svqstandard_bs15.bin.lz4', 'AUTHORS')
    with py7zr.SevenZipFile(rapfi/'Rapfi-engine.7z') as archive:
        archive.extract(path=engine, targets=list(wanted))
    for name in wanted:
        if not (engine/name).is_file():
            raise FileNotFoundError('Missing official Rapfi resource: '+name)
    (engine/wanted[0]).chmod(0o755)
    (rapfi/'Rapfi-engine.7z').unlink()
    (rapfi/'engine-hashes.json').write_text(json.dumps({n: sha(engine/n) for n in wanted}))

    launcher = BUILD/'launcher'; launcher.mkdir(exist_ok=True)
    (launcher/'launch.py').write_text('''import multiprocessing
if __name__ == '__main__':
    multiprocessing.freeze_support()
    try:
        import authorized_core
        raise SystemExit(authorized_core.main())
    except Exception:
        import traceback
        from pathlib import Path
        folder = Path.home()/'Library/Application Support/GargantuaAuthorized'
        folder.mkdir(parents=True, exist_ok=True)
        (folder/'startup-error.txt').write_text(traceback.format_exc())
        raise
''')
    external = {'pygame.gfxdraw', 'torch.nn.functional', 'tkinter.simpledialog', 'tkinter.filedialog',
                'keyring.backends.macOS', 'cryptography.hazmat.primitives.ciphers.aead'}
    for path in STAGE.rglob('*.py'):
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8-sig'))):
            if isinstance(node, ast.Import):
                external.update(a.name for a in node.names if a.name.split('.')[0] not in PRIVATE)
            elif isinstance(node, ast.ImportFrom) and not node.level and node.module and node.module.split('.')[0] not in PRIVATE:
                external.add(node.module)
    external.discard('training_audit')
    run([sys.executable, '-m', 'PyInstaller', '--noconfirm', '--clean', '--windowed', '--onedir',
         '--target-architecture=arm64', '--osx-bundle-identifier=com.haokun.gargantua.authorized',
         '--name='+TITLE, '--distpath='+str(OUT), '--workpath='+str(BUILD/'pyinstaller'),
         '--specpath='+str(BUILD), '--paths='+str(BUILD/'compiled'), '--hidden-import=authorized_core',
         '--add-data='+str(BUILD/'seed-model.enc')+':.', '--add-data='+str(BUILD/'seed-catalog.json')+':.',
         '--add-data='+str(rapfi)+':rapfi-third-party', '--add-data='+str(runtime/'analysis.cfg')+':developer/runtime',
         '--add-binary='+str(runtime/'katagomo-eigen')+':developer/runtime',
         '--exclude-module=pytest', '--exclude-module=IPython', '--exclude-module=matplotlib',
         *['--hidden-import='+name for name in sorted(external)], launcher/'launch.py'], cwd=launcher)
    app = OUT/(TITLE+'.app')
    resources = app/'Contents/Resources'
    # PyInstaller ad-hoc signs Mach-O inputs. Hash the final signed Rapfi binary.
    bundled = resources/'rapfi-third-party'
    shutil.copytree(ROOT/'developer/licenses', resources/'licenses', dirs_exist_ok=True)
    for package in ('torch', 'numpy', 'pygame', 'pyinstaller', 'nuitka', 'cryptography', 'keyring',
                    'sympy', 'mpmath', 'networkx', 'jinja2', 'markupsafe', 'filelock', 'fsspec', 'typing_extensions'):
        distribution = importlib.metadata.distribution(package)
        for file in distribution.files or []:
            source = Path(distribution.locate_file(file))
            if source.is_file() and any(s in file.name.lower() for s in ('license', 'copying', 'copyright')) and file.suffix not in ('.py', '.pyc'):
                target = resources/'licenses'/package/str(file).replace('..', '_')
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
    (resources/'NOTICE.txt').write_text('Gargantua original code and models: Copyright Haokun Ma. Authorized use only.\nRapfi: Haobin Duan and contributors, GPLv3. Independent third-party engine, not trained by Gargantua.\n')
    run(['codesign', '--force', '--deep', '--sign', '-', app])
    (bundled/'engine-hashes.json').write_text(json.dumps({n: sha(bundled/'engine'/n) for n in wanted}))
    run(['codesign', '--force', '--sign', '-', app])
    # Signing must not change an engine after its integrity manifest was generated.
    assert all(sha(bundled/'engine'/n) == digest for n, digest in json.loads((bundled/'engine-hashes.json').read_text()).items())
    run(['codesign', '--verify', '--deep', '--strict', '--verbose=2', app])
    from PyInstaller.archive.readers import CArchiveReader
    executable = app/'Contents/MacOS'/TITLE
    archive = CArchiveReader(str(executable))
    for name in archive.toc:
        if name.endswith('.pyz'):
            assert not any(n.split('.')[0] in PRIVATE for n in archive.open_embedded_archive(name).toc), 'Private bytecode leaked'
    assert not list(app.rglob('*.pt')) and not list(app.rglob('private_build.h'))
    env = dict(os.environ, GARGANTUA_DATA_DIR=str(BUILD/'verification-home'), CI='true')
    # No credential may be inherited by the packaged app verification.
    for name in ('GH_TOKEN', 'GITHUB_TOKEN'): env.pop(name, None)
    run([executable, '--verify-runtime', BUILD/'verification'], env=env, timeout=900)
    assert json.loads((BUILD/'verification/installed-runtime.json').read_text())['passed']
    name = 'Gargantua-Developer-V1.1-macOS-arm64.zip'
    run(['ditto', '-c', '-k', '--sequesterRsrc', '--keepParent', app, OUT/name])
    (OUT/'SHA256SUMS-macOS.txt').write_text(sha(OUT/name)+'  '+name+'\n')
    (OUT/'README-macOS.txt').write_text('Apple Silicon; macOS 14 or later. Extract and move the .app to Applications.\nAd-hoc signed, not Apple-notarized. First launch may require approval in System Settings > Privacy & Security.\nG240 and separately attributed Rapfi are bundled for offline use. Local CPU inference.\nModels and game records: ~/Library/Application Support/GargantuaAuthorized\nGitHub access is optional for new models; credentials are stored in macOS Keychain.\nBundled Gargantua model is encrypted; authorized inference models are installed to the user data folder.\n', encoding='utf-8')


if __name__ == '__main__':
    main()
