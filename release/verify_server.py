"""Verify the live service's TLS, input limits, tactics and concurrency cap."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import http.client
import json
import ssl
import time

root = Path(__file__).resolve().parents[1]
context = ssl.create_default_context(cafile=str(root/'build'/'server'/'server.crt'))


def request(path, payload=None, headers=None):
    connection = http.client.HTTPSConnection('your-server.example.com',8443,context=context,timeout=30)
    raw = None if payload is None else json.dumps(payload).encode()
    try:
        connection.request('GET' if raw is None else 'POST',path,body=raw,
                           headers=headers or {'Content-Type':'application/json'})
        response = connection.getresponse()
        return response.status,response.read().decode()
    finally: connection.close()


checks = []
assert request('/health')[0] == 200
for path in ('/model.pt','/../shared/server.key','/server.py'):
    assert request(path)[0] == 404
checks.append('no_model_or_file_download_endpoint')
assert request('/move',{'padding':'x'*9000})[0] == 413
time.sleep(1)
assert request('/move',{})[0] == 400
checks.append('invalid_and_oversized_request_rejected')
grid = [[0]*19 for _ in range(19)]
grid[9][9]=1
payload = {'grid':grid,'ai_color':2,'last_move':[9,9]}
time.sleep(1)
with ThreadPoolExecutor(2) as pool:
    first = pool.submit(request,'/move',payload)
    time.sleep(1.5)
    busy,_ = request('/move',payload)
    assert busy == 503,(busy,'Expected busy while another search runs')
    assert first.result()[0] == 200
checks.append('single_concurrent_search_enforced')
for ai_color in (1,2):
    for stone in (1,2):
        grid = [[0]*19 for _ in range(19)]
        grid[9][5:9]=[stone]*4
        others = 4 if ai_color == 1 else (3 if stone == 1 else 5)
        for i in range(others): grid[2][i*2]=3-stone
        previous = 3-ai_color
        last = next([x,y] for y in range(19) for x in range(19) if grid[y][x] == previous)
        time.sleep(1)
        status,body = request('/move',{'grid':grid,'ai_color':ai_color,'last_move':last})
        assert status == 200,(status,body)
        assert json.loads(body)['move'] in ([4,9],[9,9])
checks.append('both_colors_immediate_win_and_block')
result = {'passed':True,'checks':checks}
(root/'build'/'server'/'api-verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
