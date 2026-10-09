from pathlib import Path
import json
import resource
import time
import torch
from alphazero_training.play_agent import AlphaZeroGomokuAgent

torch.set_num_interop_threads(1)
started = time.perf_counter()
agent = AlphaZeroGomokuAgent(Path(__file__).parent/'model.pt')
torch.set_num_threads(1)
result = {'load_seconds':round(time.perf_counter()-started,3),'torch':torch.__version__,'positions':[]}
for moves in ([(9,9,1)],[(9,9,1),(10,9,2),(8,8,1),(10,10,2),(9,7,1)],
              [(9,9,1),(10,9,2),(8,8,1),(10,10,2),(9,7,1),(8,10,2),(11,9,1),(7,7,2),(9,11,1)]):
    grid = [[0]*19 for _ in range(19)]
    for x,y,color in moves: grid[y][x] = color
    started = time.perf_counter()
    move = agent.choose_move(grid,moves[-1][:2],ai_color=2)
    result['positions'].append({'stones':len(moves),'move':move,'seconds':round(time.perf_counter()-started,3)})
    print(json.dumps(result['positions'][-1]),flush=True)
result['peak_rss_mib'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1)
Path(__file__).with_name('benchmark.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result),flush=True)
