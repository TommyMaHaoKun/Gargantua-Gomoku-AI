"""Compiled desktop bridge. The Python runtime never receives model weights."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
import traceback

TITLE = 'Gargantua Public V1.0'
REASONS = ('mcts', 'immediate_win', 'immediate_block', 'unavoidable_immediate_loss',
           'win_in_3', 'block_win_in_3', 'block_win_in_3_mcts', 'mcts_vcf_attack', 'mcts_vcf_safe')


class NativeAgent:
    strict_errors = True
    model_label = TITLE
    simulations = 256

    @property
    def backend(self):
        return 'GPU' if self._dll.gu_backend() == 1 else 'CPU'

    @property
    def search_label(self):
        return f'{self.simulations} MCTS / Local {self.backend}'

    @property
    def label(self):
        return TITLE + ' / ' + self.search_label

    def __init__(self, root):
        # Resource identities are generated into the compiled bridge at build time.
        for name, expected in BUILD_RESOURCE_HASHES.items():
            if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
                raise RuntimeError('Release integrity check failed')
        self._lock = threading.Lock()
        self._dll = ctypes.CDLL(str(root / 'gu_engine.dll'), winmode=0x1100)
        self._dll.gu_init.argtypes = [ctypes.c_wchar_p]
        self._dll.gu_init.restype = ctypes.c_int
        self._dll.gu_move.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,
                                      ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        self._dll.gu_move.restype = ctypes.c_int
        self._dll.gu_close.argtypes = []
        self._dll.gu_close.restype = None
        self._dll.gu_backend.argtypes = []
        self._dll.gu_backend.restype = ctypes.c_int
        self._dll.gu_device_name.argtypes = [ctypes.c_wchar_p, ctypes.c_int]
        self._dll.gu_device_name.restype = ctypes.c_int
        if self._dll.gu_init(str(root)) != 0:
            raise RuntimeError('The local engine could not load the authenticated model')
        device_name = ctypes.create_unicode_buffer(256)
        if self._dll.gu_device_name(device_name, len(device_name)) < 0:
            raise RuntimeError('Could not read engine device status')
        self.device_name = device_name.value
        print('Local device:', self.backend, self.device_name, flush=True)
        self.last_decision_reason = None

    def choose_move(self, grid, last_move=None, ai_color=1):
        size = len(grid)
        if size not in (9, 13, 15, 19) or any(len(row) != size for row in grid):
            raise ValueError('Unsupported board size')
        if any(type(cell) is not int or cell not in (0, 1, 2) for row in grid for cell in row):
            raise ValueError('Invalid board cell')
        if ai_color not in (1, 2):
            raise ValueError('Invalid player color')
        if last_move is not None and (len(last_move) != 2 or any(type(v) is not int or not 0 <= v < size for v in last_move)):
            raise ValueError('Invalid last move')
        offset = (19-size)//2
        cells = (ctypes.c_int * 361)()
        for y, row in enumerate(grid):
            for x, cell in enumerate(row): cells[(y+offset)*19+x+offset] = cell
        last = -1 if last_move is None else (last_move[1]+offset)*19+last_move[0]+offset
        reason = ctypes.c_int()
        with self._lock:
            previous_backend = self.backend
            action = self._dll.gu_move(cells, last, ai_color, self.simulations, size, ctypes.byref(reason))
            if self.backend != previous_backend:
                print('GPU became unavailable; continued with local CPU.', flush=True)
        if action == -2:
            self.last_decision_reason = 'terminal_position'
            return None
        x, y = action % 19 - offset, action // 19 - offset
        if not 0 <= action < 361 or not (0 <= x < size and 0 <= y < size) or grid[y][x]:
            raise RuntimeError('The local engine could not produce a legal move')
        self.last_decision_reason = REASONS[reason.value]
        return x, y

    def close(self):
        with self._lock:
            self._dll.gu_close()


def main():
    os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'
    test_dir = next((a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith('--self-test=')), None)
    if test_dir:
        os.environ['SDL_VIDEODRIVER'] = 'dummy'
        os.environ['SDL_AUDIODRIVER'] = 'dummy'
        os.environ.setdefault('GOMOKU_UI_SCALE', '1')
        import socket
        def forbid(*args, **kwargs):
            raise RuntimeError('Network is forbidden in the offline self-test')
        socket.socket.connect = forbid
        socket.create_connection = forbid
    root = Path(getattr(sys, '_MEIPASS', Path(__file__).parent))
    data = Path(os.environ.get('LOCALAPPDATA', Path.home() / 'AppData/Local')) / 'GargantuaPublicV1'
    data.mkdir(parents=True, exist_ok=True)
    with (data / 'application.log').open('w', encoding='utf-8', buffering=1) as log:
        previous = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = log
        agent = None
        try:
            agent = NativeAgent(root)
            if test_dir:
                return packaged_test(agent, Path(test_dir))
            import gomoku_desktop
            size = 19
            while True:
                gomoku_desktop.configure_board(size)
                result = gomoku_desktop.main(ai_agent=agent, log_dir=data / 'play_logs' / str(size))
                if result not in (9, 13, 15, 19): return result
                size = result
        except Exception:
            traceback.print_exc()
            if not test_dir:
                ctypes.windll.user32.MessageBoxW(None,
                    'The local engine could not start. Please use the complete original release.\n\n' + str(data / 'application.log'), TITLE, 16)
            return 1
        finally:
            # A daemon UI worker may still be finishing when the window closes.
            if agent is not None:
                agent.close()
            sys.stdout, sys.stderr = previous


def packaged_test(agent, destination):
    import gomoku_desktop as ui
    results = []
    for size in (9, 13, 15, 19):
        ui.configure_board(size)
        results.append(test_board(agent, destination / str(size), size))
    import pygame
    ui._FONT_CACHE.clear()
    pygame.quit()
    (destination / 'self-test.json').write_text(json.dumps({'passed': True, 'name': TITLE,
        'author': 'Haokun Ma', 'boards': results, 'runtime': f'C++ native {agent.backend}; no PyTorch',
        'backend': agent.backend, 'device_name': agent.device_name,
        'network_test': 'Python IP connection calls blocked'}, indent=2), encoding='utf-8')
    return 0


def test_board(agent, destination, size):
    import pygame
    import gomoku_desktop as ui
    from game_logger import GameReplayLogger
    destination.mkdir(parents=True, exist_ok=True)
    checks = []
    center = size//2
    board = [[0] * size for _ in range(size)]
    board[center][center] = 1
    start = time.perf_counter()
    move = agent.choose_move(board, (center, center), ai_color=2)
    elapsed = time.perf_counter() - start
    assert move is not None and board[move[1]][move[0]] == 0
    checks.append('native_256_mcts_legal_move_offline')
    for color in (1, 2):
        for stone in (1, 2):
            board = [[0] * size for _ in range(size)]
            board[center][2:6] = [stone] * 4
            assert agent.choose_move(board, (5, center), ai_color=color) in ((1, center), (6, center))
    checks.append('both_colors_win_and_block')
    pygame.init()
    window = pygame.display.set_mode((ui.SCREEN_WIDTH, ui.SCREEN_HEIGHT))
    black = ui.make_stone(ui.STONE_D, (8, 8, 9), (74, 72, 76), spec=86, rim=(96, 92, 90))
    white = ui.make_stone(ui.STONE_D, (219, 213, 200), (255, 253, 248), spec=150, rim=(206, 199, 184))
    game = ui.CLS_gomoku(black, white, ai_agent=agent, game_logger=GameReplayLogger(destination / 'play_logs', board_size=size))
    game.ai_search_label = 'stale device label'
    game.draw(window)
    assert game.ai_search_label == agent.search_label and agent.backend in game.ai_search_label
    checks.append('sidebar_shows_actual_backend')
    rect = pygame.Rect(ui.BOARD_X, ui.BOARD_Y, ui.BOARD_SURF, ui.BOARD_SURF)
    for name, winner in (('win', 1), ('loss', 2), ('draw', 0)):
        game.grid_init(1)
        history = []
        if winner:
            for i in range(5):
                if winner == 2: history.append((2 * i, 0, 1))
                history.append(((size-5)//2 + i, center, winner))
                if winner == 1 and i < 4: history.append((2 * i, 0, 2))
        else:
            stones = [(x, y, 1 if (x + 2*y) % 4 < 2 else 2) for y in range(size) for x in range(size)]
            blacks, whites = [m for m in stones if m[2] == 1], [m for m in stones if m[2] == 2]
            for i in range(len(blacks)):
                history.append(blacks[i])
                if i < len(whites): history.append(whites[i])
        game.move_history = history
        for number, (x, y, color) in enumerate(history, 1):
            game.grid[y][x] = color
            game.move_numbers[y][x] = number
        game.move_count = len(history)
        game.last_move = history[-1][:2]
        game.last_ai_move = next(m[:2] for m in reversed(history) if m[2] == 2)
        game.draw(window)
        before = pygame.image.tobytes(window.subsurface(rect), 'RGB')
        game._finish_game(winner)
        game.draw(window)
        assert pygame.image.tobytes(window.subsurface(rect), 'RGB') == before
        pygame.image.save(window, str(destination / (name + '.png')))
        assert game.undo() and game.sysStat == 0
        game.grid_init(1)
        assert game.move_count == 0
        checks.append(name + '_board_visible_undo_restart')
    # AI errors remain visible; do not silently replace the model with a heuristic.
    class BrokenAgent:
        strict_errors = True
        def choose_move(self, *args, **kwargs): raise RuntimeError('test failure')
    game.grid_init(1)
    game.ai_agent = BrokenAgent()
    game.turn = 2
    game._calculate_ai_move([[0]*size for _ in range(size)], None, game.game_generation, 2)
    game.update()
    assert game.ai_error and game.move_count == 0
    checks.append('engine_failure_does_not_silently_downgrade')
    next_size, button = next((n, r) for n, r in ui.board_size_buttons() if n != size)
    game.mouse_down(*button.center)
    assert game.pending_board_size == next_size
    # Exercise the real main event loop and its transition back to the launcher.
    original_get = pygame.event.get
    original_class = ui.CLS_gomoku
    worker_finished = threading.Event()
    def prepared_game(*args, **kwargs):
        active = original_class(*args, **kwargs)
        active.grid_init(1)
        active.grid[0][0] = 1
        active.move_numbers[0][0] = 1
        active.move_history = [(0, 0, 1)]
        active.move_count = 1
        active.last_move = (0, 0)
        def finish_worker():
            time.sleep(0.05)
            worker_finished.set()
        worker = threading.Thread(target=finish_worker)
        active._workers.append(worker)
        worker.start()
        return active
    ui.CLS_gomoku = prepared_game
    events = [[pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=button.center)],
              [pygame.event.Event(pygame.QUIT)]]
    pygame.event.get = lambda: events.pop(0) if events else [pygame.event.Event(pygame.QUIT)]
    try:
        assert ui.main(ai_agent=agent, log_dir=destination / 'transition_logs') == next_size
        assert worker_finished.is_set()
    finally:
        pygame.event.get = original_get
        ui.CLS_gomoku = original_class
    transitions = [json.loads(p.read_text(encoding='utf-8')) for p in (destination / 'transition_logs/all_games').glob('*.json')]
    assert any(r['termination'] == 'board_size_changed' and r['board_size'] == size for r in transitions)
    checks.append('board_size_button_archives_game_and_joins_workers')
    replays = [json.loads(p.read_text(encoding='utf-8')) for p in (destination / 'play_logs/all_games').glob('*.json')]
    assert len(replays) >= 3 and all(r['board_size'] == size for r in replays)
    assert any(r['ai_result'] == 'loss' for r in replays)
    if size != 19:
        assert all(not r['eligible_for_pending_training'] for r in replays)
    checks.append('correct_size_replays_and_training_queue_isolation')
    assert ui.APP_CAPTION == TITLE and ui.APP_AUTHOR == 'Haokun Ma'
    result = {'passed': True, 'checks': checks, 'board_size': size,
        'move_seconds': round(elapsed, 3), 'name': TITLE, 'author': 'Haokun Ma',
        'runtime': f'C++ native {agent.backend}; no PyTorch', 'backend': agent.backend,
        'network_test': 'Python IP connection calls blocked'}
    (destination / 'self-test.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result

BUILD_RESOURCE_HASHES = {'engine.dat': 'c09298bee9d9fae7f7de534323877b33aad364ea7426d9bf47f67f80a2cc60d9', 'gu_engine.dll': 'abefe036ef99ee5373ba6a96dda6d28a0ee6ea9bc7da2b060697b0dd2f2a04ba', 'libscipy_openblas64_-13e2df515630b4a41f92893938845698.dll': '6547e9fb966e9773caee2755e91a8bf4d6f3a2f0eebf9646b0158f8675ea4ab5', 'msvcp140-263139962577ecda4cd9469ca360a746.dll': 'a4c2229bdc2a2a630acdc095b4d86008e5c3e3bc7773174354f3da4f5beb9cde'}
