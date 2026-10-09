"""Garguantua competition engine bridge / 比赛版引擎桥接。

The Gen30 weights are played as the authorized Guargantua Developer build plays
them: the same KataGomo executables, the same ``analysis.cfg``, the same query,
and the graphics card first with the processor as the fallback.  The one
difference is the search limit - a per-move time budget instead of the
developer build's fixed 100 visits - and nothing else about the move choice is
decided here.  Which backend answered is never shown in the interface.

与 dist/authorized 的开发版一致：同一份权重、同一个 KataGomo 引擎、同一个
analysis.cfg、同样的查询，优先显卡、失败退回处理器。唯一的区别是搜索上限改为
每手的时间预算（开发版是固定 100 visits）。本文件不对着法做任何额外规则。
"""
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parents[1]))
DATA = Path(os.environ.get('GARGUANTUA_DATA_DIR') or
            Path(os.environ.get('LOCALAPPDATA', Path.home())) / 'RT Gobang Haokun Ma - bz15-g8')
RESOURCES = ROOT / 'competition_g8/runtime'
MODEL = RESOURCES / 'gargantua-bz15-g8.bin'
CONFIG = RESOURCES / 'analysis.cfg'
CREATE_NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)

# Searching more wins more games, so a move is limited by the clock rather than
# by a fixed number of simulations: the engine searches for its budget and uses
# as many visits as the machine manages in that time.  ``maxTime`` is honoured
# by this build only when it comes from the configuration file, and the engine
# was measured to return within about 0.08 s of it, so a budget of 4.6 s keeps
# every move under the five seconds asked for, with room for one slow network
# evaluation on a slow machine.  The visit ceilings only let an easy position
# finish early.
#
# 每手用时间限制而不是固定搜索量：引擎在预算内能搜多少就搜多少。maxTime 只有
# 写进配置文件才生效（查询里的会被忽略），实测超出预算不到 0.08 秒，因此 4.6 秒
# 的预算可以保证每手在 5 秒以内。visits 上限只是让简单局面提前返回。
SECONDS = {'opencl': 4.6, 'eigen': 4.6}
CEILING = {'opencl': 9000, 'eigen': 900}
if os.environ.get('GARGUANTUA_SECONDS'):
    SECONDS = dict.fromkeys(SECONDS, float(os.environ['GARGUANTUA_SECONDS']))
if os.environ.get('GARGUANTUA_VISITS'):
    CEILING = dict.fromkeys(CEILING, int(os.environ['GARGUANTUA_VISITS']))

# Board columns skip 'I', as every Gomoku/Go coordinate convention does.
LETTERS = 'ABCDEFGHJKLMNOPQRSTU'
BINARIES = ('katagomo-eigen.exe', 'katagomo-opencl.exe', 'libwinpthread-1.dll')


def staged_runtime():
    """Copy the engines into a writable folder and return it.

    A one-file EXE unpacks into a new temporary folder on every launch, and the
    engine keeps its OpenCL tuning cache next to its own executable.  Running
    the copies from the user's application data folder means a machine tunes
    its graphics card once instead of once per launch.

    单文件 EXE 每次启动都解包到新的临时目录，而引擎把 OpenCL 调优缓存放在自身
    所在目录，因此把引擎复制到用户数据目录运行，显卡调优只需做一次。
    """
    target = DATA / 'engine'
    target.mkdir(parents=True, exist_ok=True)
    for name in BINARIES:
        source, destination = RESOURCES / name, target / name
        if not destination.is_file() or destination.stat().st_size != source.stat().st_size:
            shutil.copyfile(source, destination)
    seed = RESOURCES / 'KataGoData'
    if seed.is_dir():
        for path in seed.rglob('*'):
            destination = target / 'KataGoData' / path.relative_to(seed)
            if path.is_file() and not destination.is_file():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, destination)
    return target


class Engine:
    """One analysis process, spoken to over its JSON protocol."""

    def __init__(self, backend, size=19):
        self.backend, self.size = backend, size
        self.proc, self.log = None, None
        self.last_visits = None               # what the last search managed
        self.replies = queue.Queue()
        self.counter = 0
        self.lock = threading.Lock()

    def start(self, timeout):
        directory = staged_runtime()
        # The developer build's own settings, plus this backend's time limit.
        config = DATA / ('analysis-%s.cfg' % self.backend)
        config.write_text(CONFIG.read_text(encoding='utf-8')
                          + 'maxTime = %.2f\n' % SECONDS[self.backend], encoding='utf-8')
        executable = directory / ('katagomo-%s.exe' % self.backend)
        self.log = (DATA / ('engine-%s.log' % self.backend)).open('w', encoding='utf-8')
        self.proc = subprocess.Popen(
            [str(executable), 'analysis', '-model', str(MODEL), '-config', str(config)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
            text=True, encoding='utf-8', cwd=str(directory),
            creationflags=CREATE_NO_WINDOW, bufsize=1)
        threading.Thread(target=self._read, args=(self.proc, self.replies), daemon=True).start()
        # Loading the weights is part of the first answer, so warm up here.
        self.move([], 1, visits=2, timeout=timeout)
        return self

    @staticmethod
    def _read(process, replies):
        try:
            for line in process.stdout:
                try:
                    replies.put(json.loads(line))
                except json.JSONDecodeError:
                    continue
        finally:
            replies.put({'_closed': True})

    def move(self, history, ai_color, visits=100, timeout=120):
        """Return the engine's move for ``history`` as (x, y).

        The query is the one the developer build sends: freestyle rules, no
        VCN, the move list with its first player, and a visit budget.
        """
        size = self.size
        board = [[0] * size for _ in range(size)]
        for x, y, color in history:
            if not (0 <= x < size and 0 <= y < size) or board[y][x] or color not in (1, 2):
                raise ValueError('Invalid move history')
            board[y][x] = color
        if (1 if not history else 3 - history[-1][2]) != ai_color:
            raise ValueError('Turn does not match move history')
        with self.lock:
            self.counter += 1
            identifier = str(self.counter)
            query = {'id': identifier, 'boardXSize': size, 'boardYSize': size,
                     'rules': {'basicrule': 'FREESTYLE', 'vcnrule': 'NOVC',
                               'firstpasswin': False, 'maxmoves': 0},
                     'initialPlayer': 'B' if not history or history[0][2] == 1 else 'W',
                     'moves': [['B' if color == 1 else 'W', LETTERS[x] + str(size - y)]
                               for x, y, color in history],
                     'maxVisits': visits, 'includePolicy': True}
            self.proc.stdin.write(json.dumps(query) + '\n')
            self.proc.stdin.flush()
            deadline = time.monotonic() + timeout
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('The engine did not answer in time')
                try:
                    reply = self.replies.get(timeout=remaining)
                except queue.Empty:
                    raise TimeoutError('The engine did not answer in time')
                if reply.get('_closed'):
                    raise RuntimeError('The engine stopped; see ' + self.backend + ' log')
                if reply.get('id') != identifier or reply.get('isDuringSearch'):
                    continue
                if 'error' in reply:
                    raise RuntimeError(str(reply['error']))
                infos = reply.get('moveInfos') or []
                if not infos:
                    raise RuntimeError('The engine returned no move')
                self.last_visits = (reply.get('rootInfo') or {}).get('visits')
                token = min(infos, key=lambda info: info.get('order', 0))['move']
                if token.lower() in ('pass', 'resign'):
                    raise RuntimeError('The engine passed in a Gomoku position')
                x, y = LETTERS.index(token[0].upper()), size - int(token[1:])
                if not (0 <= x < size and 0 <= y < size) or board[y][x]:
                    raise RuntimeError('The engine returned an occupied point')
                return x, y

    def close(self):
        process, self.proc = self.proc, None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
        if self.log is not None:
            self.log.close()
            self.log = None


class Brain:
    """The graphics card first, the processor as the fallback.

    The developer build starts the OpenCL engine and only drops to Eigen when
    OpenCL fails, so the same order is kept here.  Both are loaded in parallel
    so that the fallback is instant, but a move waits for the OpenCL outcome
    before the processor is allowed to answer.

    与开发版一致：优先 OpenCL，失败才用 Eigen。两者并行加载，只是为了让退回
    立即可用；只要显卡端还有希望，就不会让处理器抢答。
    """

    def __init__(self, size=19, ceiling=None):
        self.size = size
        self.ceiling = dict(ceiling or CEILING)
        self.cpu = self.gpu = None
        self.settled = {'opencl': threading.Event(), 'eigen': threading.Event()}
        self.errors = {}
        self._lock = threading.Lock()
        for backend, timeout in (('eigen', 240), ('opencl', 900)):
            threading.Thread(target=self._prepare, args=(backend, timeout), daemon=True).start()

    def _prepare(self, backend, timeout):
        engine = Engine(backend, self.size)
        try:
            engine.start(timeout)
        except Exception as error:
            engine.close()
            with self._lock:
                self.errors[backend] = str(error)
        else:
            with self._lock:
                if backend == 'opencl':
                    self.gpu = engine
                else:
                    self.cpu = engine
        self.settled[backend].set()

    def move(self, history, ai_color, wait=900):
        """Answer through the graphics card, or the processor if it failed."""
        self.settled['opencl'].wait(wait)
        errors = []
        for backend in ('opencl', 'eigen'):
            self.settled[backend].wait(wait)
            engine = self.gpu if backend == 'opencl' else self.cpu
            if engine is None:
                errors.append('%s: %s' % (backend, self.errors.get(backend, 'not available')))
                continue
            try:
                return engine.move(history, ai_color, self.ceiling[backend])
            except Exception as error:
                errors.append('%s: %s' % (backend, error))
                if backend == 'opencl':
                    # A failing graphics driver must not end the game.
                    with self._lock:
                        self.gpu = None
                    engine.close()
        raise RuntimeError('; '.join(errors) or 'No engine is available')

    def close(self):
        engines, self.gpu, self.cpu = [self.gpu, self.cpu], None, None
        for engine in engines:
            if engine is not None:
                engine.close()
