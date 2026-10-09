"""Independent Piskvork process client; Rapfi remains an attributed third-party engine."""
import hashlib
import json
from pathlib import Path
import queue
import re
import subprocess
import threading
import time
import sys
from .paths import ROOT, LIBRARY


EXECUTABLE = 'pbrain-rapfi-macos-apple-silicon' if sys.platform == 'darwin' else 'pbrain-rapfi-windows-sse.exe'


def installation():
    for base in (LIBRARY / 'third_party/Rapfi-250615', ROOT / 'rapfi-third-party'):
        if (base / 'engine' / EXECUTABLE).is_file():
            return base
    return None


def entry():
    base = installation()
    if base is None:
        return None
    return {'id': 'third-party-rapfi-250615', 'name': 'Rapfi 250615（第三方，非自研）',
            'family': 'rapfi', 'boards': [9, 13, 15, 19, 20], 'trained_boards': [],
            'sha256': hashlib.sha256((base / 'engine' / EXECUTABLE).read_bytes()).hexdigest(),
            'author': 'Haobin Duan (dblue) and contributors', 'license': 'GPL-3.0',
            'source': 'https://github.com/dhbloo/rapfi'}


class RapfiAgent:
    strict_errors = True
    supported_boards = (9, 13, 15, 19, 20)
    search_label = 'Rapfi / CPU / 1 s / third-party'

    def __init__(self, item):
        self.model_label = item['name']
        self.label = self.model_label + ' / ' + self.search_label
        self.base = installation()
        if self.base is None:
            raise FileNotFoundError('Rapfi third-party engine is not installed')
        manifest = json.loads((self.base / 'engine-hashes.json').read_text(encoding='utf-8'))
        roots = [(self.base / 'engine').resolve()]
        if sys.platform == 'darwin' and self.base == ROOT / 'rapfi-third-party':
            # PyInstaller splits Mach-O binaries and data across these two
            # directories, connecting each view with signed bundle symlinks.
            roots.extend((ROOT.parent / part / 'rapfi-third-party/engine').resolve()
                         for part in ('Frameworks', 'Resources'))
        for name, digest in manifest.items():
            path = (self.base / 'engine' / name).resolve()
            if Path(name).name != name or not any(path.is_relative_to(root) for root in roots):
                raise ValueError('Rapfi resource path rejected: ' + name)
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError('Rapfi resource checksum mismatch: ' + name)
        self.lock = threading.Lock()
        self.proc = None
        self.size = None
        self.closed = False

    def _start(self, size):
        self._stop()
        self.lines = queue.Queue()
        self.proc = subprocess.Popen([str(self.base / 'engine' / EXECUTABLE)],
            cwd=self.base / 'engine', stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace',
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), bufsize=1)
        stream, output = self.proc.stdout, self.lines
        def reader():
            try:
                for line in stream:
                    output.put(line.strip())
            finally:
                output.put(None)
        threading.Thread(target=reader, daemon=True).start()
        self._send('START ' + str(size))
        self._receive(lambda line: line == 'OK')
        for line in ('INFO rule 0', 'INFO timeout_turn 1000', 'INFO timeout_match 86400000',
                     'INFO max_memory 268435456', 'INFO thread_num 2'):
            self._send(line)
        self.size = size

    def _send(self, line):
        self.proc.stdin.write(line + '\n')
        self.proc.stdin.flush()

    def _receive(self, accept):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            try:
                line = self.lines.get(timeout=max(.01, deadline-time.monotonic()))
            except queue.Empty:
                break
            if line is None:
                raise RuntimeError('Rapfi process exited')
            if line.startswith(('ERROR', 'UNKNOWN')):
                raise RuntimeError(line)
            if accept(line):
                return line
        raise TimeoutError('Rapfi response timed out')

    def choose_move(self, grid, last_move=None, ai_color=1, history=None):
        with self.lock:
            size = len(grid)
            if self.closed or size not in self.supported_boards or ai_color not in (1, 2):
                raise ValueError('Unsupported board, color, or closed Rapfi agent')
            if any(len(row) != size or any(v not in (0, 1, 2) for v in row) for row in grid):
                raise ValueError('Invalid board')
            try:
                if self.size != size or self.proc is None or self.proc.poll() is not None:
                    self._start(size)
                self._send('BOARD')
                for y, row in enumerate(grid):
                    for x, color in enumerate(row):
                        if color:
                            self._send(f'{x},{y},{1 if color == ai_color else 2}')
                self._send('DONE')
                line = self._receive(lambda s: re.fullmatch(r'\d+,\d+', s) is not None)
                x, y = map(int, line.split(','))
                if not (0 <= x < size and 0 <= y < size) or grid[y][x]:
                    raise RuntimeError('Rapfi returned an illegal move')
                return x, y
            except Exception:
                self._stop()
                raise

    def _stop(self):
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=3)
            for stream in (self.proc.stdin, self.proc.stdout):
                if stream:
                    stream.close()
        self.proc = None
        self.size = None

    def close(self):
        with self.lock:
            self.closed = True
            self._stop()

    def abort(self):
        self.closed = True
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
