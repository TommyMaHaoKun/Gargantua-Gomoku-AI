"""PRIVATE. Bounded plain-HTTP inference core for the online Space.

TLS is terminated by the Hugging Face Spaces platform, so this listens on a
plain HTTP port inside the container. Same validation, rate limiting and
single-search serialization as the original TLS server. Never distribute.
"""
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json
import os
import threading
import time


def validate_position(payload):
    if not isinstance(payload, dict): raise ValueError('Expected an object')
    grid, color, last = payload.get('grid'), payload.get('ai_color'), payload.get('last_move')
    if type(color) is not int or color not in (1, 2): raise ValueError('Invalid color')
    if not isinstance(grid, list) or len(grid) != 19: raise ValueError('Expected 19 rows')
    if any(not isinstance(row, list) or len(row) != 19 or
           any(type(cell) is not int or cell not in (0, 1, 2) for cell in row) for row in grid):
        raise ValueError('Invalid board')
    blacks = sum(row.count(1) for row in grid)
    whites = sum(row.count(2) for row in grid)
    if not (blacks == whites if color == 1 else blacks == whites + 1):
        raise ValueError('Board does not match the player to move')
    if blacks + whites == 361: raise ValueError('The board is full')
    if blacks + whites == 0:
        if last is not None: raise ValueError('Empty board has no last move')
    else:
        if (not isinstance(last, list) or len(last) != 2 or
                any(type(n) is not int or not 0 <= n < 19 for n in last) or grid[last[1]][last[0]] != 3 - color):
            raise ValueError('Invalid last move')
    for y in range(19):
        for x in range(19):
            if not grid[y][x]: continue
            for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
                if 0 <= x + 4 * dx < 19 and 0 <= y + 4 * dy < 19:
                    if all(grid[y + k * dy][x + k * dx] == grid[y][x] for k in range(1, 5)):
                        raise ValueError('Game has already ended')
    return grid, color, tuple(last) if last is not None else None


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 16

    def __init__(self, address, agent):
        self.agent = agent
        self.inference_lock = threading.Lock()
        self.rate_lock = threading.Lock()
        self.rates = OrderedDict()
        super().__init__(address, Handler)

    def allow(self, host):
        now = time.monotonic()
        with self.rate_lock:
            while self.rates and next(iter(self.rates.values())) < now - 60:
                self.rates.popitem(last=False)
            last = self.rates.get(host)
            if last is not None and now - last < 0.5:
                return False
            self.rates[host] = now
            self.rates.move_to_end(host)
            return True


class Handler(BaseHTTPRequestHandler):
    server_version = 'Gargantua'
    sys_version = ''
    protocol_version = 'HTTP/1.1'

    def log_message(self, *args):
        pass

    def reply(self, status, payload):
        raw = json.dumps(payload, separators=(',', ':')).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(raw)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Connection', 'close')
        if status in (429, 503): self.send_header('Retry-After', '3')
        self.end_headers()
        self.wfile.write(raw)
        self.close_connection = True

    def do_GET(self):
        if self.path != '/health': return self.reply(404, {'error': 'Not found'})
        self.reply(200, {'status': 'ok', 'protocol': 1, 'model': self.server.agent.model_label,
                         'simulations': self.server.agent.simulations, 'capacity': 1})

    def do_POST(self):
        if self.path != '/move': return self.reply(404, {'error': 'Not found'})
        if self.headers.get('Transfer-Encoding'): return self.reply(400, {'error': 'Unsupported encoding'})
        lengths = self.headers.get_all('Content-Length', [])
        if len(lengths) != 1: return self.reply(411, {'error': 'Content-Length required'})
        try: length = int(lengths[0])
        except ValueError: return self.reply(400, {'error': 'Invalid length'})
        if not 0 < length <= 8192: return self.reply(413, {'error': 'Request too large'})
        if self.headers.get_content_type() != 'application/json': return self.reply(415, {'error': 'JSON required'})
        if not self.server.allow(self.client_address[0]): return self.reply(429, {'error': 'Please wait before retrying'})
        try:
            raw = self.rfile.read(length)
            if len(raw) != length: raise ValueError('Incomplete body')
            grid, color, last = validate_position(json.loads(raw))
        except (ValueError, UnicodeError): return self.reply(400, {'error': 'Invalid game position'})
        if not self.server.inference_lock.acquire(blocking=False):
            return self.reply(503, {'error': 'Engine busy; please retry'})
        try:
            started = time.monotonic()
            move = self.server.agent.choose_move(grid, last, ai_color=color)
            if move is None or grid[move[1]][move[0]]: raise RuntimeError('Invalid engine result')
            self.reply(200, {'move': list(move), 'seconds': round(time.monotonic() - started, 3),
                             'model': self.server.agent.model_label})
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        except Exception:
            import traceback
            traceback.print_exc()
            self.reply(500, {'error': 'Engine error; please retry'})
        finally:
            self.server.inference_lock.release()


def serve(host='0.0.0.0', port=7860, model_path=None):
    import torch
    from alphazero_training.play_agent import AlphaZeroGomokuAgent
    torch.set_num_interop_threads(1)
    torch.set_num_threads(int(os.environ.get('GOMOKU_BLAS_THREADS', '2')))
    simulations = int(os.environ.get('GOMOKU_MCTS_SIMULATIONS', '256'))
    agent = AlphaZeroGomokuAgent(Path(model_path), simulations=simulations)
    server = Server((host, port), agent)
    print(f'READY: Gargantua online, {simulations} MCTS, port {port}', flush=True)
    server.serve_forever()
