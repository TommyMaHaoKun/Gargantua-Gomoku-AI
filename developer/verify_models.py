"""Actual model loading, GPU/CPU comparison, and killed-GPU-process recovery."""
from pathlib import Path
import json
import numpy as np
from . import agents

ROOT = Path(__file__).resolve().parents[1]


def main():
    entries = agents.catalog()['models']
    entry = next(e for e in entries if e.get('current_new'))
    gpu = agents.NewAgent(entry, backend='opencl', visits=8)
    cpu = agents.NewAgent(entry, backend='eigen', visits=8)
    report = {'model':entry['id'], 'sha256':entry['sha256'], 'numeric':[], 'load_checks':[]}
    try:
        for n in (9,13,15,19,20):
            c=n//2; history=[(c,c,1),(c-1,c,2),(c+1,c+1,1)];board=[[0]*n for _ in range(n)]
            for x,y,color in history: board[y][x]=color
            gm=gpu.choose_move(board,history[-1][:2],2,history)
            cm=cpu.choose_move(board,history[-1][:2],2,history)
            gp=np.array(gpu.last_reply['policy']);cp=np.array(cpu.last_reply['policy'])
            delta=float(abs(gp-cp).max())
            assert np.isfinite(gp).all() and np.isfinite(cp).all() and delta < .001,(n,delta)
            row={'board':n,'max_policy_abs_error':delta,'gpu_move':gm,'cpu_move':cm}
            report['numeric'].append(row);print(row,flush=True)
        gpu.proc.kill();gpu.proc.wait()
        move=gpu.choose_move(board,history[-1][:2],2,history)
        assert gpu.backend=='CPU (Eigen)' and board[move[1]][move[0]]==0
        report['runtime_gpu_failure']={'recomputed_on_cpu':True,'move':move}
        print('RUNTIME FALLBACK PASS',flush=True)
    finally:
        gpu.close();cpu.close()
    for e in entries:
        if e['family']=='katagomo':
            a=agents.NewAgent(e,backend='opencl',visits=2);a.close()
        elif e['family']=='legacy':
            a=agents.LegacyAgent(e)
        else:
            continue
        report['load_checks'].append(e['id']);print('LOAD',e['id'],flush=True)
    path=ROOT/'build/developer/verification/model-report.json'
    path.write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__': main()
