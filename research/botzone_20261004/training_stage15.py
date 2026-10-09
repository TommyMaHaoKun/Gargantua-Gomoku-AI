"""Run an explicitly reviewed eight-generation stage, then its registered gates.

This is not yet authorized to run. R1/extension review records, natural starts,
and frozen 19x19 diagnostic starts must exist before starting a real stage.
"""
from arena_core import *
from training_generation15 import approved,guard,run
from drift_loss19 import evaluate
import fcntl,shutil,sys,traceback

def evaluate_stage(end):
    T=R/'training15';p=approved();A=T/f'g{end:06d}'
    assert json.loads((A/'result.json').read_text())['complete']
    pools=R/'openings15';frozen=json.loads((pools/'FROZEN.json').read_text())
    for name,digest in frozen['files'].items():assert sha(pools/name)==digest
    candidate=A/'export/model.bin';reference=R/p['start_model'];reference_generation=0
    # Freeze the opponent before this stage's result can change the retained list.
    planpath=T/f'gate_g{end:03d}_opponent.json'
    if planpath.exists():
        opponent=json.loads(planpath.read_text());reference=R/opponent['model_path'];reference_generation=opponent['generation'];assert sha(reference)==opponent['model_sha']
    else:
        if (T/'retained.json').exists():
            older=[r for r in json.loads((T/'retained.json').read_text())['candidates'] if r['generation']<end]
            if older:
                latest=max(older,key=lambda x:x['generation']);reference=R/latest['model_path'];reference_generation=latest['generation']
        write_json(planpath,{'generation':reference_generation,'model_path':str(reference.relative_to(R)),'model_sha':sha(reference)})
    n=json.loads((pools/'N_gates.json').read_text());b=json.loads((pools/'B_gates.json').read_text());openings=[r for pair in zip(n,b) for r in pair]
    assert 0<len(openings)<=1500
    gate=run_arena(f'g{end:03d}_64_gate',candidate,reference,openings,64,64,gate=[0,20],work_root=T/'arenas')
    if gate['decision']=='H1':
        manifest=T/'retained.json';retained=json.loads(manifest.read_text()) if manifest.exists() else {'candidates':[]}
        record={'generation':end,'model_path':str(candidate.relative_to(R)),'checkpoint_path':str((A/'train/checkpoint.ckpt').relative_to(R)),'model_sha':sha(candidate),'checkpoint_sha':sha(A/'train/checkpoint.ckpt'),'gate_result':str((T/'arenas'/f'g{end:03d}_64_gate/result.json').relative_to(R)),'reference_generation':reference_generation,'status':'Gate-supported, independent final confirmation pending'}
        existing=[r for r in retained['candidates'] if r['generation']==end]
        if existing:assert existing==[record]
        else:retained['candidates'].append(record)
        write_json(manifest,retained)
        # Preserve a separate cloud copy immediately; local backup is pulled by
        # Codex/monitor with backup_retained_models.py before the next stage.
        dest=T/'retained_models'/f'g{end:06d}';dest.mkdir(parents=True,exist_ok=True)
        for source,name,digest in [(candidate,'model.bin',record['model_sha']),(A/'train/checkpoint.ckpt','checkpoint.ckpt',record['checkpoint_sha'])]:
            target=dest/name
            if target.exists():assert sha(target)==digest
            else:
                temp=target.with_suffix('.partial');shutil.copy2(source,temp);assert sha(temp)==digest;temp.replace(target)
        write_json(dest/'manifest.json',record)
    # Descriptive higher-search test reuses disclosed B0 starts, never finals.
    n=json.loads((pools/'N_b0.json').read_text());b=json.loads((pools/'B_b0.json').read_text());aux=[r for pair in zip(n[:100],b[:100]) for r in pair];assert len(aux)==200
    low=run_arena(f'g{end:03d}_32_descriptive',candidate,reference,aux,32,32,work_root=T/'arenas')
    high=run_arena(f'g{end:03d}_600_descriptive',candidate,reference,aux,600,600,work_root=T/'arenas')
    # This 19x19 list must have been frozen using Gen30 before any specialization.
    drift_path=R/p['drift_openings_file'];assert sha(drift_path)==p['drift_openings_sha']
    drift=json.loads(drift_path.read_text());assert len(drift['openings'])==100 and drift['frozen_before_specialization']
    drift_arena=run_arena(f'g{end:03d}_19_drift',candidate,R/'baseline_gen30/model.bin',drift['openings'],128,128,work_root=T/'arenas',size=19)
    loss=evaluate(A/'train/checkpoint.ckpt',A/'historical19_loss.json');baseline=json.loads((R/'reference19/gen30_loss.json').read_text())
    delta={k:loss['metrics'][k]/baseline['metrics'][k]-1 for k in ['p0loss','vloss']}
    result={'complete':True,'generation':end,'gate':gate,'lower_visits_descriptive':low,'higher_visits_descriptive':high,'drift19_arena':drift_arena,'historical19_loss':loss,'historical19_loss_relative_change':delta,'reference_generation':reference_generation,'review_required':'Codex own review then same Claude Opus5.5 Medium, Max only if strategic redesign is required','training_extension_authorized':False,'online_published':False}
    write_json(T/f'stage_g{end:03d}.json',result);print(json.dumps({'stage_complete':end,'gate':gate['decision'],'review_required':True}),flush=True)

def deterioration(losses,ratio):
    bad=[losses[i]>ratio*min(losses[:i]) for i in range(1,len(losses))]
    return len(bad)>=3 and all(bad[-3:])

def main(end):
    assert end in [8,16,24];p=approved();assert p['authorized_through_generation']>=end
    assert p['validation_reference']=='best_prior_including_gen30','R1 must explicitly settle the deterioration reference'
    assert (R/p['drift_openings_file']).exists() and sha(R/p['drift_openings_file'])==p['drift_openings_sha']
    T=R/'training15';T.mkdir(exist_ok=True);lock=(T/'stage_controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (T/f'stage_g{end:03d}.json').exists():return
    if end>8:
        assert (T/f'stage_g{end-8:03d}.json').exists()
        assert json.loads((T/'stage_g008.json').read_text())['gate']['decision']=='H1'
    if not (T/'plan.json').exists():
        assert end==8
        write_json(T/'plan.json',{'started':time.time(),'deadline_scope':'See immutable per-stage clock files; review wait excluded','r1_sha':sha(R/'r1_approval.json'),'initial_model_sha':p['start_model_sha'],'initial_checkpoint_sha':p['start_checkpoint_sha']})
    clock=T/f'stage_g{end:03d}_clock.json'
    if not clock.exists():
        approval=R/'r1_approval.json' if end==8 else T/f'approval_g{end:03d}.json'
        write_json(clock,{'started':time.time(),'deadline':time.time()+(14 if end==8 else 8)*3600,'hours':14 if end==8 else 8,'approval_sha':sha(approval),'end':end,'review_wait_excluded':True})
    deadline=json.loads(clock.read_text())['deadline'];work=T/f'stage_g{end:03d}';work.mkdir(exist_ok=True)
    for generation in range(end-7,end+1):
        guard(T,deadline);A=T/f'g{generation:06d}'
        if not (A/'result.json').exists():run(work,T,['/root/miniconda3/bin/python',str(R/'training_generation15.py'),str(generation)],f'g{generation:06d}',deadline,publish_status=False)
        baseline=json.loads((T/'gen30_fixed_val15.json').read_text())['metrics']
        metrics=[baseline]+[json.loads((T/f'g{g:06d}'/'result.json').read_text())['validation'] for g in range(1,generation+1)]
        violations=[]
        for metric,ratio in [('p0loss',1.03),('vloss',1.10)]:
            losses=[row[metric] for row in metrics]
            if deterioration(losses,ratio):violations.append({'metric':metric,'ratio':ratio,'losses':losses})
        if violations:
            write_json(T/'PAUSE.json',{'time':time.time(),'reason':'Three consecutive fixed FP32 validation degradations against best prior including original Gen30','generation':generation,'violations':violations,'advisor_review_required':True})
            raise RuntimeError('Three-generation validation deterioration; no further training')
    run(work,T,['/root/miniconda3/bin/python',str(R/'training_stage15.py'),str(end),'--evaluate'],'evaluation',deadline,publish_status=False)
    result=json.loads((T/f'stage_g{end:03d}.json').read_text());assert result['complete']
    write_json(R/'status.json',{'phase':'major_stage_needs_review','generation':end,'gate':result['gate']['decision'],'training':False,'time':time.time()})
    print('Major stage finished; waiting for Codex and same-Claude review, no extension launched',flush=True)

if __name__=='__main__':
    end=int(sys.argv[1])
    try:evaluate_stage(end) if '--evaluate' in sys.argv else main(end)
    except Exception:write_json(R/'training15'/f'stage_g{end:03d}_error.json',{'time':time.time(),'error':traceback.format_exc(),'automatic_retry':False});raise
