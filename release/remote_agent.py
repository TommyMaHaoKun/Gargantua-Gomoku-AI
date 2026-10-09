"""Model-free desktop adapter with certificate-verified HTTPS transport."""
from pathlib import Path
import http.client
import json
import ssl
import sys
import time


class RemoteAgent:
    requires_network = True
    model_label = 'Gargantua V3.2 R7'
    search_label = '256 MCTS (online)'
    simulations = 256
    iteration = 'server'
    label = model_label + ' ' + search_label

    def __init__(self):
        resource_dir = Path(getattr(sys,'_MEIPASS',Path(__file__).resolve().parent))
        self.context = ssl.create_default_context(cafile=str(resource_dir/'server.crt'))
        self.context.minimum_version = ssl.TLSVersion.TLSv1_2

    def request(self,path,payload=None):
        for attempt in range(3):
            connection = http.client.HTTPSConnection('your-server.example.com',8443,timeout=90,context=self.context)
            try:
                raw = None if payload is None else json.dumps(payload,separators=(',',':')).encode('utf-8')
                connection.request('GET' if raw is None else 'POST',path,body=raw,
                                   headers={'Content-Type':'application/json','User-Agent':'Gargantua/1.0'})
                response = connection.getresponse()
                data = response.read(16385)
                if len(data) > 16384: raise RuntimeError('Invalid server response')
                if response.status in (429,503) and attempt < 2:
                    time.sleep(3)
                    continue
                if response.status != 200:
                    raise RuntimeError('Server busy' if response.status in (429,503) else 'Server rejected the request')
                return json.loads(data)
            except (OSError,http.client.HTTPException,ValueError) as exc:
                raise RuntimeError('Cannot reach the AI server. Check your connection and retry.') from exc
            finally: connection.close()

    def choose_move(self,grid,last_move=None,ai_color=1):
        result = self.request('/move',{'grid':grid,'last_move':last_move,'ai_color':ai_color})
        move = result.get('move')
        if (not isinstance(move,list) or len(move) != 2 or
            any(type(n) is not int or not 0 <= n < 19 for n in move) or grid[move[1]][move[0]]):
            raise RuntimeError('Server returned an invalid move')
        return tuple(move)
