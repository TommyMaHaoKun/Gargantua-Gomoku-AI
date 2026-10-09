"""Separate bundled resources from writable, persistent user data."""
import os
import sys
from pathlib import Path

ROOT = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parents[1]))
HOME = Path(os.environ.get('GARGANTUA_DATA_DIR') or (
    (Path.home() / 'Library/Application Support/GargantuaAuthorized' if sys.platform == 'darwin'
     else Path(os.environ.get('LOCALAPPDATA', Path.home())) / 'GargantuaAuthorized')
    if getattr(sys, 'frozen', False) else ROOT))
LIBRARY = HOME / 'developer_models'
RUNTIME = ROOT / 'developer/runtime'
LOGS = HOME / 'developer_logs'
CACHE = HOME / 'engine_cache'


def initialize():
    import json
    import shutil
    for path in (LIBRARY, LOGS, CACHE):
        path.mkdir(parents=True, exist_ok=True)
    if (ROOT / 'seed-model.enc').is_file():
        from .bundled_seed import install
        install(ROOT, LIBRARY)
    # A full offline distribution keeps seed models alongside its EXE.
    seed = Path(sys.executable).parent / 'developer_models' if getattr(sys, 'frozen', False) else LIBRARY
    if not (LIBRARY / 'catalog.json').exists() and seed.resolve() != LIBRARY.resolve():
        if not (seed / 'catalog.json').exists():
            shutil.copyfile(ROOT / 'seed-catalog.json', LIBRARY / 'catalog.json')
            return
        data = json.loads((seed / 'catalog.json').read_text(encoding='utf-8'))
        for entry in data['models']:
            source = (seed / entry['file']).resolve()
            if not source.is_relative_to(seed.resolve()):
                raise ValueError('Invalid seed model path')
            target = LIBRARY / entry['file']
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        shutil.copyfile(seed / 'catalog.json', LIBRARY / 'catalog.json')
