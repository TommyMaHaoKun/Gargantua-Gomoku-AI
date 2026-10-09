"""Build the competition distribution: "RT Gobang Haokun Ma.exe".

One file, no console, no Python needed on the competition machine.  It carries
the classroom interface, the Gen30 weights and both KataGomo backends, so the
program picks the graphics card when the machine has a usable one and the
processor otherwise.

打包比赛版单文件 EXE：内含课堂界面、Gen30 权重与显卡/处理器两个引擎后端。

    python release/build_competition.py stage
    python release/build_competition.py package
    python release/build_competition.py verify
"""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / 'build/competition-bz15-g8'
DIST = ROOT / 'dist/bz15-g8/competition'
STAGED = ROOT / 'competition_g8/runtime'
NAME = 'RT Gobang Haokun Ma - bz15-g8'
MODEL = ROOT / 'developer_models/bz15/g000008/model.bin'
MODEL_SHA256 = 'a32c2ade65b47159996ef43638f70461b95735829f48d3881dfde4fc0f2c2459'
ENGINES = ('katagomo-eigen.exe', 'katagomo-opencl.exe', 'libwinpthread-1.dll',
           'analysis.cfg')   # the developer build's own search settings
ASSETS = ('face01.bmp', 'BCMan.bmp', 'WCMan.bmp')

LAUNCHER = '''import multiprocessing
import sys
if __name__ == '__main__':
    multiprocessing.freeze_support()
    try:
        from competition_g8.app import main
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        import ctypes, os, traceback
        from pathlib import Path
        folder = Path(os.environ.get('LOCALAPPDATA', Path.home())) / 'RT Gobang Haokun Ma - bz15-g8'
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'startup-error.txt').write_text(traceback.format_exc(), encoding='utf-8')
        ctypes.windll.user32.MessageBoxW(
            None, 'Startup failed. See %s' % (folder / 'startup-error.txt'), 'Garguantua', 16)
        raise SystemExit(1)
'''


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def stage():
    """Collect the weights, the engines and the tuning cache next to the code."""
    STAGED.mkdir(parents=True, exist_ok=True)
    if sha(MODEL) != MODEL_SHA256:
        raise SystemExit('Gen30 weights do not match the expected checksum')
    shutil.copyfile(MODEL, STAGED / 'gargantua-bz15-g8.bin')
    for name in ENGINES:
        shutil.copyfile(ROOT / 'developer/runtime' / name, STAGED / name)
    tuning = ROOT / 'developer/runtime/KataGoData/opencltuning'
    if tuning.is_dir():
        # Shipping this machine's tuning saves the first launch here; another
        # graphics card simply tunes itself once. 带上本机调优结果。
        target = STAGED / 'KataGoData/opencltuning'
        target.mkdir(parents=True, exist_ok=True)
        for path in tuning.glob('*.txt'):
            shutil.copyfile(path, target / path.name)
    for name in ASSETS:
        if not (ROOT / 'competition_g8' / name).is_file():
            raise SystemExit('Missing interface asset: ' + name)
    print('Staged', sum(1 for _ in STAGED.rglob('*') if _.is_file()), 'runtime files')


def icon():
    """A stone on the board colour, for the taskbar. Optional."""
    target = BUILD / 'app.ico'
    if target.is_file():
        return target
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return None
    image = Image.new('RGB', (256, 256), (240, 200, 0))
    draw = ImageDraw.Draw(image)
    for offset in (0, 96):
        draw.line((24, 32 + offset * 1.6, 232, 32 + offset * 1.6), fill=(0, 0, 0), width=4)
    draw.ellipse((36, 36, 148, 148), fill=(250, 250, 250), outline=(0, 0, 0), width=4)
    draw.ellipse((108, 108, 220, 220), fill=(20, 20, 20), outline=(0, 0, 0), width=4)
    BUILD.mkdir(parents=True, exist_ok=True)
    image.save(target, sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    return target


def package():
    stage()
    BUILD.mkdir(parents=True, exist_ok=True)
    entry = BUILD / 'launch.py'
    entry.write_text(LAUNCHER, encoding='utf-8')
    data = [(ROOT / 'competition_g8' / name, 'competition') for name in ASSETS]
    data += [(STAGED / name, 'competition_g8/runtime') for name in ENGINES]
    data.append((STAGED / 'gargantua-bz15-g8.bin', 'competition_g8/runtime'))
    for path in (STAGED / 'KataGoData/opencltuning').glob('*.txt'):
        data.append((path, 'competition_g8/runtime/KataGoData/opencltuning'))
    command = [sys.executable, '-m', 'PyInstaller', '--noconfirm', '--clean', '--onefile',
               '--windowed', '--noupx', '--name=' + NAME,
               '--distpath=' + str(DIST), '--workpath=' + str(BUILD / 'pyinstaller'),
               '--specpath=' + str(BUILD), '--paths=' + str(ROOT),
               '--hidden-import=competition_g8.app', '--hidden-import=competition_g8.engine']
    for module in ('torch', 'numpy', 'scipy', 'matplotlib', 'tkinter', 'PIL', 'pytest',
                   'IPython', 'unittest', 'pygame.tests'):
        command.append('--exclude-module=' + module)
    for source, destination in data:
        if not Path(source).is_file():
            raise SystemExit('Missing build input: ' + str(source))
        command.append('--add-data=%s;%s' % (source, destination))
    art = icon()
    if art is not None:
        command.append('--icon=' + str(art))
    command.append(str(entry))
    subprocess.run([str(part) for part in command], cwd=ROOT, check=True)
    exe = DIST / (NAME + '.exe')
    print(exe, '%.1f MB' % (exe.stat().st_size / 1048576), sha(exe))


def verify():
    """Run the packaged EXE headless and read back what the engine did."""
    import os
    exe = DIST / (NAME + '.exe')
    data = Path(os.environ.get('LOCALAPPDATA', Path.home())) / NAME
    report = data / 'self-test.txt'
    if report.is_file():
        report.unlink()
    result = subprocess.run([str(exe), '--self-test'], cwd=DIST, timeout=1800)
    text = report.read_text(encoding='utf-8') if report.is_file() else '(no report written)'
    print('exit', result.returncode, '|', text.strip())
    if result.returncode != 0 or 'PASS' not in text:
        raise SystemExit('Packaged EXE self-test failed')
    print('Self-test passed:', exe)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('step', choices=('stage', 'package', 'verify'))
    {'stage': stage, 'package': package, 'verify': verify}[parser.parse_args().step]()
