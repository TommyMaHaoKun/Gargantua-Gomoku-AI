"""Build the model-free 'Gargantua 1.1 online' Windows x64 EXE in .release-venv.

The client contains no weights and no engine source. It reads the server URL
from a bundled server.json. Set that URL (your Hugging Face Space) before
building, or override at runtime with the GARGANTUA_SERVER env variable.
"""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
BUILD = ROOT / 'build' / 'online'
STAGE = BUILD / 'stage'
DIST = ROOT / 'dist' / 'Gargantua 1.1 online-Windows-x64'
NAME = 'Gargantua 1.1 online'
VERSION = '1.1 online'


def main():
    if sys.platform != 'win32' or sys.maxsize <= 2 ** 32:
        raise RuntimeError('Windows x64 required')
    if STAGE.exists():
        shutil.rmtree(STAGE)
    (STAGE / 'alphazero_training').mkdir(parents=True, exist_ok=True)
    DIST.mkdir(parents=True, exist_ok=True)

    shutil.copy2(HERE / 'release_core.py', STAGE / 'release_core.py')
    shutil.copy2(HERE / 'remote_agent.py', STAGE / 'remote_agent.py')
    shutil.copy2(HERE / 'server.json', STAGE / 'server.json')
    shutil.copy2(ROOT / 'Gomoku AI player V1.0.py', STAGE / 'gomoku_desktop.py')
    for name in ('__init__.py', 'game_logger.py'):
        shutil.copy2(ROOT / 'alphazero_training' / name, STAGE / 'alphazero_training' / name)

    wrapper = STAGE / 'Gargantua.py'
    wrapper.write_text('import release_core\nif __name__ == "__main__":\n'
                       '    raise SystemExit(release_core.main())\n', encoding='utf-8')

    subprocess.run([sys.executable, '-m', 'PyInstaller', '--noconfirm', '--clean', '--onefile', '--windowed',
                    '--name=' + NAME, '--noupx', '--distpath=' + str(DIST),
                    '--workpath=' + str(BUILD / 'pyinstaller'), '--specpath=' + str(BUILD),
                    '--paths=' + str(STAGE), '--add-data=' + str(STAGE / 'server.json') + ';.',
                    '--exclude-module=torch', '--exclude-module=alphazero_training.play_agent',
                    '--exclude-module=alphazero_training.train_alphazero',
                    '--exclude-module=alphazero_training.v3_search',
                    '--exclude-module=alphazero_training.tactical_solver',
                    '--exclude-module=pytest', '--exclude-module=IPython',
                    '--exclude-module=matplotlib', str(wrapper)], cwd=STAGE, check=True)

    exe = DIST / (NAME + '.exe')

    from PyInstaller.archive.readers import CArchiveReader
    archive = CArchiveReader(str(exe))
    names = list(archive.toc)
    for name in tuple(names):
        if name.endswith('.pyz'):
            names += list(archive.open_embedded_archive(name).toc)
    forbidden = [n for n in names if n.lower().endswith(('.pt', '.pth', '.onnx', '.npz', '.key', '.dat'))
                 or n.startswith(('torch', 'alphazero_training.play_agent',
                                  'alphazero_training.train_alphazero', 'alphazero_training.v3_search',
                                  'alphazero_training.tactical_solver'))]
    if forbidden:
        raise RuntimeError('Private content in EXE: ' + repr(forbidden))

    digest = hashlib.sha256(exe.read_bytes()).hexdigest()
    server_url = json.loads((STAGE / 'server.json').read_text(encoding='utf-8'))['url']
    manifest = {'name': NAME, 'version': VERSION, 'author': 'Haokun Ma',
                'target': 'Windows 10/11 x64', 'mode': 'online, no model weights in client',
                'server': server_url, 'exe_sha256': digest, 'exe_bytes': exe.stat().st_size,
                'archive_model_scan': 'PASS', 'python': sys.version,
                'packages': {name: importlib.metadata.version(name) for name in ('pygame', 'numpy', 'pyinstaller')}}
    (DIST / 'build-manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    (DIST / 'SHA256SUMS.txt').write_text(digest + '  ' + exe.name + '\n', encoding='ascii')
    (DIST / 'version.txt').write_text(NAME + '\n', encoding='utf-8')
    shutil.copy2(ROOT / 'online' / 'NOTICE.txt', DIST / 'NOTICE.txt')
    shutil.copy2(ROOT / 'online' / 'README_client.txt', DIST / 'README.txt')

    licenses = DIST / 'licenses'
    licenses.mkdir(exist_ok=True)
    for package in ('numpy', 'pygame', 'pyinstaller'):
        distribution = importlib.metadata.distribution(package)
        for path in distribution.files or []:
            if any(word in path.name.lower() for word in ('license', 'copying', 'copyright')) and path.suffix != '.py':
                source = Path(distribution.locate_file(path))
                if source.is_file():
                    target = licenses / package / str(path).replace('..', '_')
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
    python_license = Path(sys.base_prefix) / 'LICENSE.txt'
    if python_license.is_file():
        shutil.copy2(python_license, licenses / 'Python-LICENSE.txt')
    print('BUILT', exe, digest, flush=True)


if __name__ == '__main__':
    main()
