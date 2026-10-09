"""Model-free desktop adapter. Talks to the Gargantua online Space over HTTPS.

No weights, no engine here: the client sends a board and receives a move. The
server base URL is resolved from, in order: the GARGANTUA_SERVER environment
variable, a bundled server.json, then a build-time default. TLS uses the system
certificate store (Hugging Face serves a valid public certificate).
"""
from pathlib import Path
from urllib.parse import urlparse
import http.client
import json
import ssl
import sys
import time

DEFAULT_URL = 'https://your-server.example.com'


def _resolve_base_url():
    import os
    env = os.environ.get('GARGANTUA_SERVER')
    if env:
        return env.strip().rstrip('/')
    resource_dir = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parent))
    config = resource_dir / 'server.json'
    if config.is_file():
        try:
            url = json.loads(config.read_text(encoding='utf-8')).get('url')
            if url:
                return url.strip().rstrip('/')
        except (ValueError, OSError):
            pass
    return DEFAULT_URL


class RemoteAgent:
    requires_network = True
    model_label = 'Gargantua 1.1'
    search_label = '256 MCTS (online)'
    simulations = 256
    iteration = 'server'
    label = model_label + ' ' + search_label

    def __init__(self):
        self.base = _resolve_base_url()
        parsed = urlparse(self.base)
        if parsed.scheme != 'https' or not parsed.hostname:
            raise RuntimeError('Server URL must be https://host')
        self.host = parsed.hostname
        self.port = parsed.port or 443
        self.context = ssl.create_default_context()
        self.context.minimum_version = ssl.TLSVersion.TLSv1_2

    def request(self, path, payload=None):
        last_error = None
        for attempt in range(4):
            connection = http.client.HTTPSConnection(self.host, self.port, timeout=120, context=self.context)
            try:
                raw = None if payload is None else json.dumps(payload, separators=(',', ':')).encode('utf-8')
                connection.request('GET' if raw is None else 'POST', path, body=raw,
                                   headers={'Content-Type': 'application/json',
                                            'User-Agent': 'Gargantua/1.1',
                                            'Host': self.host})
                response = connection.getresponse()
                data = response.read(16385)
                if len(data) > 16384: raise RuntimeError('Invalid server response')
                # 503 also covers a sleeping free Space waking up; back off and retry.
                if response.status in (429, 503) and attempt < 3:
                    time.sleep(5)
                    continue
                if response.status != 200:
                    raise RuntimeError('Server busy' if response.status in (429, 503) else 'Server rejected the request')
                return json.loads(data)
            except (OSError, http.client.HTTPException, ValueError) as exc:
                last_error = exc
                if attempt < 3:
                    time.sleep(3)
                    continue
                raise RuntimeError('Cannot reach the AI server. Check your connection and retry.') from exc
            finally:
                connection.close()
        raise RuntimeError('Cannot reach the AI server. Check your connection and retry.') from last_error

    def choose_move(self, grid, last_move=None, ai_color=1):
        result = self.request('/move', {'grid': grid, 'last_move': last_move, 'ai_color': ai_color})
        move = result.get('move')
        if (not isinstance(move, list) or len(move) != 2 or
                any(type(n) is not int or not 0 <= n < 19 for n in move) or grid[move[1]][move[0]]):
            raise RuntimeError('Server returned an invalid move')
        return tuple(move)
