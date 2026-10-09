"""Inference adapters. Imported checkpoints are always loaded in weights-only mode."""
from pathlib import Path
import dataclasses
import gzip
import hashlib
import importlib.util
import json
import os
import queue
import subprocess
import threading
import time
import sys

from .paths import ROOT, LIBRARY, RUNTIME, LOGS, CACHE
CREATE_NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)


def file_hash(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def catalog():
    data = json.loads((LIBRARY / 'catalog.json').read_text(encoding='utf-8'))
    extras = LIBRARY / 'imports.json'
    if extras.exists():
        data['models'].extend(json.loads(extras.read_text(encoding='utf-8')))
    if sys.platform == 'darwin':
        for item in data['models']:
            if item['family'] == 'public':
                item['name'] = 'Public V1.0 weights / macOS legacy CPU search'
    from .rapfi import entry
    third_party = entry()
    if third_party:
        data['models'] = [e for e in data['models'] if e['id'] != third_party['id']]
        data['models'].append(third_party)
    return data


def model_path(entry):
    path = (LIBRARY / entry['file']).resolve()
    if not path.is_relative_to(LIBRARY.resolve()):
        raise ValueError('Model must be inside the private model library')
    if file_hash(path) != entry['sha256']:
        raise ValueError('Model checksum mismatch; please import the original file again')
    return path


def import_model(path):
    """Validate and copy data, never import Python or deserialize executable pickle."""
    import shutil
    path = Path(path)
    digest = file_hash(path)
    if path.suffix.lower() in ('.pt', '.pth'):
        import torch
        from alphazero_training.train_alphazero import PolicyValueNet, Config
        data = torch.load(path, map_location='cpu', weights_only=True)
        if not isinstance(data, dict) or 'config' not in data or 'best_model' not in data:
            raise ValueError('Expected a legacy checkpoint with config and best_model. New training uses exported model.bin.')
        cfg = Config(**data['config'])
        if cfg.board_size != 19 or not 1 <= cfg.channels <= 512 or not 1 <= cfg.residual_blocks <= 40:
            raise ValueError('Unsupported legacy network dimensions')
        model = PolicyValueNet(19, cfg.channels, cfg.residual_blocks)
        model.load_state_dict(data['best_model'], strict=True)
        if any(t.is_floating_point() and not torch.isfinite(t).all() for t in data['best_model'].values()):
            raise ValueError('Non-finite model weights')
        family, boards, suffix = 'legacy', [9, 13, 15, 19], '.pt'
    elif path.name.endswith(('.bin', '.bin.gz')):
        opener = gzip.open if path.name.endswith('.gz') else open
        with opener(path, 'rb') as f:
            header = [f.readline(256).decode('ascii').strip() for _ in range(2)]
        if header[1] != '102':
            raise ValueError('Only the current KataGomo model format 102 is supported')
        family, boards, suffix = 'katagomo', [9, 13, 15, 19, 20], '.bin.gz' if path.name.endswith('.gz') else '.bin'
    else:
        raise ValueError('Choose a legacy .pt/.pth or a new training .bin/.bin.gz file')
    target = LIBRARY / 'imported' / (digest[:20] + suffix)
    target.parent.mkdir(parents=True, exist_ok=True)
    if family == 'legacy':
        torch.save({'config': data['config'], 'best_model': data['best_model'],
                    'iteration': int(data.get('iteration', -1))}, target)
    else:
        shutil.copyfile(path, target)
    entry = {'id': 'import-' + digest[:20], 'name': 'Imported: ' + path.stem,
             'family': family, 'file': str(target.relative_to(LIBRARY)), 'sha256': file_hash(target),
             'boards': boards, 'trained_boards': [], 'note': 'User import; strength and training provenance unverified.',
             'source_sha256': digest}
    return entry


def register_import(entry):
    path = LIBRARY / 'imports.json'
    entries = json.loads(path.read_text(encoding='utf-8')) if path.exists() else []
    entries = [e for e in entries if e['id'] != entry['id']] + [entry]
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


class LegacyAgent:
    strict_errors = True
    supported_boards = (9, 13, 15, 19)

    def __init__(self, entry):
        import torch
        from alphazero_training.play_agent import AlphaZeroGomokuAgent
        path = model_path(entry)
        data = torch.load(path, map_location='cpu', weights_only=True)
        self.inner = AlphaZeroGomokuAgent(None, simulations=256, checkpoint_data=data)
        self.model_label = entry['name']
        self._lock = threading.Lock()
        self._searches = {}

    @property
    def search_label(self):
        return self.inner.search_label + ' / legacy'

    @property
    def label(self):
        return self.model_label + ' / ' + self.search_label

    def choose_move(self, grid, last_move=None, ai_color=1, history=None):
        import numpy as np
        import torch
        from alphazero_training.train_alphazero import GomokuGame
        from alphazero_training.tactical_solver import TacticalSolver
        from alphazero_training.v3_search import V3RootSearch
        size = len(grid)
        if size not in self.supported_boards:
            raise ValueError('Legacy networks support up to 19x19; select a new training model for 20x20')
        with self._lock:
            # Search the real board; only neural inputs are centered in the trained 19x19 tensor.
            # This avoids introducing synthetic wall stones into the tactical solver.
            if size not in self._searches:
                net = self.inner.model
                class CenteredNet(torch.nn.Module):
                    def __init__(self):
                        super().__init__(); self.base = net
                    def forward(self, x):
                        n = x.shape[-1]; offset = (19-n)//2
                        padded = x.new_zeros((x.shape[0], 4, 19, 19))
                        padded[:, 3] = x[:, 3, 0, 0, None, None]
                        padded[:, :, offset:offset+n, offset:offset+n] = x
                        policy, value = self.base(padded)
                        return policy.reshape(-1, 19, 19)[:, offset:offset+n, offset:offset+n].reshape(-1, n*n), value
                cfg = dataclasses.replace(self.inner.config, board_size=size)
                self._searches[size] = V3RootSearch(CenteredNet().eval(), cfg, self.inner.device,
                    rng=np.random.default_rng(20260717), tactical_solver=TacticalSolver(board_size=size, win_length=5))
            game = GomokuGame(size, 5)
            array = np.asarray(grid, dtype=np.int8)
            game.board[array == 1] = 1; game.board[array == 2] = -1
            game.player = 1 if ai_color == 1 else -1
            game.move_count = int(np.count_nonzero(array))
            if last_move is not None:
                game.last_action = last_move[1] * size + last_move[0]
            try:
                decision = self._searches[size].decide(game, simulations=self.inner.simulations, add_noise=False, temperature=0.0)
            except RuntimeError:
                if self.inner.device.type != 'cuda':
                    raise
                self.inner.device = torch.device('cpu'); self.inner.model.to('cpu'); self._searches.clear()
                # Retry after releasing the lock so no recursive lock can deadlock the UI.
                decision = None
            if decision is not None:
                return int(decision.action) % size, int(decision.action) // size
        return self.choose_move(grid, last_move, ai_color, history)

    def close(self):
        pass


_public_agent = None


def public_agent():
    global _public_agent
    if _public_agent is None:
        from . import public_core as module
        _public_agent = module.NativeAgent(RUNTIME / 'public')
        _public_agent.supported_boards = (9, 13, 15, 19)
    return _public_agent


# A move is limited by the clock rather than by a fixed number of simulations,
# so the engine uses as many visits as the machine manages in the budget.  Self
# play on one card measured +105 Elo from 100 to 1600 visits and only +14 more
# from 1600 to 6400, so a few seconds is worth taking and more is not.
# ``maxTime`` is honoured only from the configuration file, never from a query.
#
# 每手按时间预算搜索：自对弈实测 100→1600 visits 约 +105 Elo，1600→6400 只再
# 加 +14，所以给几秒钟值得，再多没有意义。maxTime 只有写进配置文件才生效。
SEARCH_SECONDS = 4.6
SEARCH_CEILING = {'opencl': 6000, 'eigen': 600}


class NewAgent:
    strict_errors = True
    supported_boards = (9, 13, 15, 19, 20)

    def __init__(self, entry, backend='auto', visits=None, seconds=None):
        self.entry = entry; self.path = model_path(entry); self.model_label = entry['name']
        self.visits = visits; self.seconds = seconds or SEARCH_SECONDS
        self._lock = threading.Lock(); self.proc = None; self.mode = None
        self.backend = 'loading'; self.counter = 0; self.last_reply = None
        self.fallback_reason = None; self.closed = False
        LOGS.mkdir(exist_ok=True)
        modes = (['eigen'] if sys.platform == 'darwin' else ['opencl', 'eigen']) if backend == 'auto' else [backend]
        errors = []
        for mode in modes:
            try:
                self._start(mode)
                grid = [[0]*19 for _ in range(19)]; grid[9][9] = 1
                self._query(grid, (9, 9), 2, [(9, 9, 1)], visits=2, timeout=240)
                if errors:
                    self.fallback_reason = '; '.join(errors)
                return
            except Exception as exc:
                errors.append(mode + ': ' + str(exc)); self._stop()
        raise RuntimeError('New model engine failed: ' + '; '.join(errors))

    @property
    def budget(self):
        """Visits one move may use; the clock usually stops it first."""
        return self.visits or SEARCH_CEILING.get(self.mode, 600)

    @property
    def search_label(self):
        limit = ('%.1f s / ≤%d visits' % (self.seconds, self.budget) if self.visits is None
                 else '%d visits' % self.visits)
        return f'{limit} / {self.backend}' + (' / GPU fallback' if self.fallback_reason else '')

    @property
    def label(self):
        return self.model_label + ' / ' + self.search_label

    def _config(self, mode):
        """The shipped settings plus this run's time limit, in a writable copy.

        运行时在可写目录生成配置副本，附加本次的每手时间上限。
        """
        text = (RUNTIME / 'analysis.cfg').read_text(encoding='utf-8')
        if 'maxTime' not in text:
            text += 'maxTime = %.2f\n' % self.seconds
        target = (CACHE if CACHE.exists() else LOGS) / ('analysis-%s.cfg' % mode)
        target.write_text(text, encoding='utf-8')
        return target

    def _start(self, mode):
        exe = RUNTIME / ('katagomo-' + mode + ('.exe' if sys.platform == 'win32' else ''))
        if not exe.exists():
            raise FileNotFoundError(exe.name)
        self.mode = mode
        config = self._config(mode)
        self.responses = queue.Queue()
        logpath = LOGS / f'engine-{self.entry["id"]}-{mode}-{time.time_ns()}.log'
        self.log = logpath.open('w', encoding='utf-8')
        self.proc = subprocess.Popen([str(exe), 'analysis', '-model', str(self.path), '-config', str(config)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, encoding='utf-8',
            cwd=CACHE if CACHE.exists() else RUNTIME, creationflags=CREATE_NO_WINDOW, bufsize=1)
        process, responses = self.proc, self.responses

        def read():
            try:
                for line in process.stdout:
                    try:
                        responses.put(json.loads(line))
                    except json.JSONDecodeError:
                        continue
            finally:
                responses.put({'_closed': True})
        threading.Thread(target=read, daemon=True).start()
        self.backend = 'OpenCL GPU' if mode == 'opencl' else 'CPU (Eigen)'

    def _query(self, grid, last_move, ai_color, history, visits=None, timeout=90):
        size = len(grid)
        if size not in self.supported_boards or any(len(row) != size for row in grid):
            raise ValueError('Invalid board dimensions')
        letters = 'ABCDEFGHJKLMNOPQRSTU'
        def move(x, y, c):
            return ['B' if c == 1 else 'W', letters[x] + str(size-y)]
        self.counter += 1; query_id = str(self.counter)
        query = {'id': query_id, 'boardXSize': size, 'boardYSize': size,
                 'rules': {'basicrule': 'FREESTYLE', 'vcnrule': 'NOVC', 'firstpasswin': False, 'maxmoves': 0},
                 'maxVisits': visits or self.budget, 'includePolicy': True}
        if history is not None:
            rebuilt = [[0]*size for _ in range(size)]
            for x, y, color in history:
                if not (0 <= x < size and 0 <= y < size) or rebuilt[y][x] or color not in (1, 2):
                    raise ValueError('Invalid move history')
                rebuilt[y][x] = color
            if rebuilt != grid:
                raise ValueError('Board and move history disagree')
            query['moves'] = [move(*m) for m in history]
            query['initialPlayer'] = 'B' if not history or history[0][2] == 1 else 'W'
            expected = 1 if not history else 3-history[-1][2]
            if expected != ai_color:
                raise ValueError('Turn does not match move history')
        else:
            query['initialStones'] = [move(x, y, c) for y, row in enumerate(grid) for x, c in enumerate(row) if c]
            query['moves'] = []; query['initialPlayer'] = 'B' if ai_color == 1 else 'W'
        self.proc.stdin.write(json.dumps(query) + '\n'); self.proc.stdin.flush()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                reply = self.responses.get(timeout=max(.01, deadline-time.monotonic()))
            except queue.Empty:
                break
            if reply.get('_closed'):
                code = self.proc.wait(timeout=3)
                raise RuntimeError(f'Engine exited ({code}); see developer_logs')
            if reply.get('id') != query_id:
                continue
            if 'error' in reply:
                raise RuntimeError(str(reply['error']))
            if reply.get('isDuringSearch'):
                continue
            infos = reply.get('moveInfos', [])
            if not infos:
                raise RuntimeError('Engine returned no move')
            token = min(infos, key=lambda m: m.get('order', 0))['move']
            if token.lower() in ('pass', 'resign'):
                raise RuntimeError('Engine returned pass/resign in freestyle Gomoku')
            x, y = letters.index(token[0].upper()), size-int(token[1:])
            if not (0 <= x < size and 0 <= y < size) or grid[y][x]:
                raise RuntimeError('Engine returned an illegal move')
            self.last_reply = reply
            return x, y
        raise TimeoutError('Engine search timed out; retry or select another model')

    def choose_move(self, grid, last_move=None, ai_color=1, history=None):
        with self._lock:
            try:
                return self._query(grid, last_move, ai_color, history)
            except Exception as exc:
                if self.closed:
                    raise RuntimeError('Engine was closed') from exc
                if self.backend != 'OpenCL GPU':
                    self._stop(); self._start('eigen')
                    raise
                self.fallback_reason = str(exc)
                self._stop(); self._start('eigen')
                return self._query(grid, last_move, ai_color, history)

    def _stop(self):
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.proc.kill(); self.proc.wait(timeout=3)
            for stream in (self.proc.stdin, self.proc.stdout):
                if stream:
                    try:
                        stream.close()
                    except OSError:
                        # A terminated GPU process can leave a broken Windows pipe.
                        pass
            self.proc = None
        if getattr(self, 'log', None):
            self.log.close()

    def close(self):
        with self._lock:
            self._stop()

    def abort(self):
        """Terminate this app's child engine promptly on window close."""
        self.closed = True
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()


def load_agent(entry):
    if entry['family'] == 'rapfi':
        from .rapfi import RapfiAgent
        return RapfiAgent(entry)
    if entry['family'] == 'public':
        if sys.platform == 'darwin':
            return LegacyAgent(entry)
        return public_agent()
    if entry['family'] == 'legacy':
        return LegacyAgent(entry)
    if entry['family'] == 'katagomo':
        return NewAgent(entry)
    raise ValueError('Unknown model architecture')


def dispose(agent):
    if agent is not None and agent is not _public_agent:
        agent.close()
