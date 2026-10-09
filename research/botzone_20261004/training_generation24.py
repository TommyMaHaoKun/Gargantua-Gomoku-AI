"""One approved cloud generation. This entrypoint cannot run without R1 evidence.

No auto promotion, no partial optimizer resume, no online publication. Main-stage
controller must evaluate g008/016/024 and obtain the required Claude reviews.
"""
from arena_core import *
from audit_training15 import audit
from training_replay15 import prepare,EXPOSURES,KEYS
import shutil,signal,fcntl,re,traceback,sys

SESSION='4d7c806b-50d0-4db9-8844-599de428fded'

def stop_owned_tree(identity):
    """Include analysis engines that start their own sessions, using ancestry."""
    root=Path('/proc')/str(identity['pid'])
    if not root.exists() or (root/'stat').read_text().split()[21]!=identity['start_ticks']:return
    assert str(R) in (root/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
    owned={identity['pid']:identity['start_ticks']}
    os.kill(identity['pid'],signal.SIGSTOP)
    for _ in range(4):
        added=False
        for proc in Path('/proc').iterdir():
            if not proc.name.isdigit():continue
            try:
                stat=(proc/'stat').read_text().split();pid=int(proc.name)
                if int(stat[3]) in owned and pid not in owned:
                    owned[pid]=stat[21];os.kill(pid,signal.SIGSTOP);added=True
            except (OSError,ProcessLookupError):pass
        if not added:break
    for sig in [signal.SIGTERM,signal.SIGCONT]:
        for pid,tick in owned.items():
            try:
                if (Path('/proc')/str(pid)/'stat').read_text().split()[21]==tick:os.kill(pid,sig)
            except (OSError,ProcessLookupError):pass
    time.sleep(2)
    for pid,tick in owned.items():
        try:
            if (Path('/proc')/str(pid)/'stat').read_text().split()[21]==tick:os.kill(pid,signal.SIGKILL)
        except (OSError,ProcessLookupError):pass

def approved():
    path=R/'r1_approval.json';p=json.loads(path.read_text())
    assert p['r1_approved'] and p['claude_session']==SESSION and p['board_size']==15
    assert p['samples_per_epoch']==EXPOSURES and p['batch_size']==128 and p['games_per_generation']==4096
    for name,digest in p['required_evidence_shas'].items():assert sha(R/name)==digest,name
    assert sha(R/p['claude_review_file'])==p['claude_review_sha']
    for rel in ['runtime_checks/a1_result.json','runtime_checks/a3_result.json','qualification_cpu/result.json','qualification_collectors/result.json']:
        assert json.loads((R/rel).read_text())['pass']
    assert p['start_model']=='baseline_gen30/model.bin','User fixed Gen30 as the starting model'
    assert json.loads((R/'training_path_smoke/g000001/result.json').read_text())['complete']
    assert json.loads((R/'training_path_smoke_result.json').read_text())['complete']
    assert json.loads((R/'codex_smoke_review_result.json').read_text())['pass']
    decision=json.loads((R/'deployment_arena/A4_native64_numpy22/result.json').read_text())['decision']
    assert decision=='H1' or decision=='inconclusive' and p.get('explicit_inconclusive_override') is True
    assert json.loads((R/'training_provenance_smoke/result.json').read_text())['complete']
    # Extension authority is a separate, immutable major-stage review record;
    # never rewrite R1 or infer authority from a promising intermediate metric.
    for end,previous in [(16,8),(24,16)]:
        extension=R/'training15'/f'approval_g{end:03d}.json'
        if extension.exists():
            a=json.loads(extension.read_text())
            assert a['approved'] and a['claude_session']==SESSION and a['authorized_through_generation']==end
            assert sha(R/a['claude_review_file'])==a['claude_review_sha']
            assert sha(R/'training15'/f'stage_g{previous:03d}.json')==a['previous_stage_sha']
            assert json.loads((R/'training15/stage_g008.json').read_text())['gate']['decision']=='H1'
            p['authorized_through_generation']=end
    return p

def guard(T,deadline):
    if time.time()>=deadline:raise TimeoutError('Approved major-stage deadline reached')
    free=shutil.disk_usage(R).free
    if free<10*1024**3:
        write_json(T/('STOP.json' if free<4*1024**3 else 'PAUSE.json'),{'time':time.time(),'reason':'disk free below threshold','free':free})
        raise RuntimeError('Insufficient disk space; retain all evidence')
    assert not (T/'STOP.json').exists() and not (T/'PAUSE.json').exists(),'Recorded stop/pause must be reviewed'

def run(A,T,cmd,phase,deadline,extra_env=None,publish_status=True):
    guard(T,deadline);logpath=A/(phase+'.log');start=time.time()
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'0','NVIDIA_TF32_OVERRIDE':'0','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'1',**(extra_env or {})}
    for k in ['GARGANTUA_COMMON_SEED','GARGANTUA_SEARCH_SEED','GARGANTUA_RAW_PROBE']:env.pop(k,None)
    with logpath.open('a') as log,(A/'telemetry.jsonl').open('a') as telemetry:
        child=subprocess.Popen(cmd,cwd=R,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        identity={'phase':phase,'command':cmd,'pid':child.pid,'start_ticks':Path(f'/proc/{child.pid}/stat').read_text().split()[21],'started':start,'deadline':deadline,'training':phase=='training'}
        write_json(A/(phase+'_command.json'),identity);last_size=-1;last_change=time.time()
        try:
            while child.poll() is None:
                guard(T,deadline);size=logpath.stat().st_size
                if size!=last_size:last_size=size;last_change=time.time()
                if publish_status and time.time()-last_change>1200:raise TimeoutError('20 minutes without child log progress')
                record={'time':time.time(),'phase':phase,'generation':A.name,'child':identity,'log_bytes':size,'disk_free':shutil.disk_usage(R).free}
                try:record['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,temperature.gpu','--format=csv,noheader,nounits'],text=True,timeout=10).strip()
                except subprocess.SubprocessError:record['gpu_probe_failed']=True
                if phase=='selfplay':record['completed_games']=sum(sum(s.startswith('(;') and s.rstrip().endswith(')') for s in f.read_text().splitlines()) for f in (A/'raw').rglob('*.sgfs'))
                telemetry.write(json.dumps(record)+'\n');telemetry.flush()
                if publish_status:write_json(R/'status.json',record)
                time.sleep(10)
        except Exception:
            if child.poll() is None:
                stop_owned_tree(identity);child.wait(timeout=20)
            raise
    assert child.returncode==0,(phase,child.returncode,str(logpath))
    return time.time()-start

def finite_checkpoint(path):
    import torch
    state=torch.load(path,map_location='cpu',weights_only=False)
    assert all(k in state for k in ['model','optimizer','swa_model','gargantua_scaler','gargantua_rng','train_state'])
    def check(v):
        if torch.is_tensor(v) and (v.is_floating_point() or v.is_complex()):assert torch.isfinite(v).all().item(),'Non-finite checkpoint tensor'
        elif isinstance(v,dict):
            for x in v.values():check(x)
        elif isinstance(v,(list,tuple)):
            for x in v:check(x)
    check(state['model']);check(state['optimizer']);check(state['swa_model'])
    return state

def main(generation,smoke=False):
    if smoke:
        p=json.loads((R/'training_smoke_approval.json').read_text())
        assert generation==1 and p['training_smoke_authorized'] and not p['r1_approved']
        assert p['claude_session']==SESSION and p['games_per_generation']==256
        assert p['start_model']=='baseline_gen30/model.bin'
        assert sha(R/p['claude_review_file'])==p['claude_review_sha']
        assert json.loads((R/'runtime_checks/a3_result.json').read_text())['pass']
        assert json.loads((R/'deployment_arena/A4_native64_numpy22/result.json').read_text())['decision']=='H1'
        T=R/'training_path_smoke';approval_file=R/'training_smoke_approval.json'
    else:p=approved();T=R/'training15';approval_file=R/'r1_approval.json'
    T.mkdir(exist_ok=True);games=p['games_per_generation']
    assert 1<=generation<=p['authorized_through_generation'],'Major-stage review boundary'
    stage=T/'plan.json' if smoke else T/f'stage_g{((generation-1)//8+1)*8:03d}_clock.json'
    if not smoke:assert stage.exists(),'Stage controller must initialize approved stage clock'
    if not stage.exists():
        assert generation==1
        write_json(stage,{'started':time.time(),'deadline':time.time()+(2 if smoke else 14)*3600,'approval_sha':sha(approval_file),'smoke_only':smoke,'initial_model_sha':p['start_model_sha'],'initial_checkpoint_sha':p['start_checkpoint_sha']})
    deadline=json.loads(stage.read_text())['deadline']
    if not smoke:
        assert 17<=generation<=24
        # R2 amendment: finish a started generation; admission is guarded by stage controller.
        deadline=253402300799.0 # finite sentinel, boundary-only admission
    guard(T,deadline)
    A=T/f'g{generation:06d}';A.mkdir(exist_ok=True);lock=(A/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (A/'result.json').exists():return
    prior=T/f'g{generation-1:06d}'
    if generation==1:model=R/p['start_model'];checkpoint=R/p['start_checkpoint'];model_sha=p['start_model_sha'];checkpoint_sha=p['start_checkpoint_sha']
    else:
        last=json.loads((prior/'result.json').read_text());assert last['complete']
        model=prior/'export/model.bin';checkpoint=prior/'train/checkpoint.ckpt';model_sha=last['model_sha'];checkpoint_sha=last['checkpoint_sha']
    assert sha(model)==model_sha and sha(checkpoint)==checkpoint_sha
    exe=R/'training_native/build/katago';config=R/p['selfplay_config']
    assert sha(exe)==p['collection_engine_sha'] and sha(config)==p['selfplay_config_sha']
    cfg=dict(line.split('=',1) for line in config.read_text().splitlines() if '=' in line and not line.lstrip().startswith('#'));cfg={k.strip():v.strip() for k,v in cfg.items()}
    for k,v in {'bSizes':'15','maxMovesPerGame':'225','dataBoardLen':'20','maxVisits':'600','cheapSearchVisits':'100','cheapSearchTargetWeight':'0','useVCFInput':'true'}.items():assert cfg[k]==v,(k,cfg[k])
    assert float(cfg['cheapSearchProb'])==.75 and float(cfg['sidePositionProb'])==.04 and float(cfg['startPosesProb'])==.5
    manifest=json.loads((R/p['natural_manifest']).read_text())
    for rel,digest in manifest['files'].items():assert sha(R/rel)==digest
    plan={'generation':generation,'generator_sha':model_sha,'source_checkpoint_sha':checkpoint_sha,'engine_sha':sha(exe),'config_sha':sha(config),'natural_manifest_sha':sha(R/p['natural_manifest']),'games':games,'exposures':EXPOSURES,'deadline':deadline,'approval_sha':sha(approval_file),'smoke_only':smoke,'formal_generation':None if smoke else generation}
    if (A/'plan.json').exists():assert json.loads((A/'plan.json').read_text())==plan
    else:write_json(A/'plan.json',plan)
    if not (A/'collection_complete.json').exists():
        raw=A/'raw';assert not raw.exists(),'Partial collection: preserve and reconcile/quarantine before retry'
        raw.mkdir();models=A/'models/generator';models.mkdir(parents=True);shutil.copy2(model,models/'model.bin');assert sha(models/'model.bin')==model_sha
        trace=A/'side_trace.jsonl';trace.touch()
        seconds=run(A,T,[str(exe),'selfplay','-models-dir',str(models.parent),'-output-dir',str(raw),'-config',str(config),'-max-games-total',str(games)],'selfplay',deadline,{'GARGANTUA_SIDE_TRACE':str(trace)})
        text=(A/'selfplay.log').read_text();assert '/dev/null' not in text and 'Found new neural net random' not in text
        assert sum(map(int,re.findall(r'Final NN rows: (\d+)',text)))>0
        assert f"Kept {manifest['count']} start positions" in text
        assert sha(models/'model.bin')==model_sha
        write_json(A/'collection_complete.json',{'complete':True,'seconds':seconds,'model_sha':model_sha,'raw_shas':{str(f.relative_to(A)):sha(f) for f in raw.rglob('*') if f.is_file()},'side_trace_sha':sha(trace)})
    excluded=set(json.loads((R/'openings15/excluded_B_families.json').read_text()))
    if not (A/'audit/audit.json').exists():audit(A,generation,[{'kind':'mixed','raw':str(A/'raw'),'side_trace':str(A/'side_trace.jsonl'),'expected_games':games}],excluded)
    ready=prepare(A,generation,p)
    if not smoke:
        from fixed_validation15 import evaluate as fixed_evaluate
        fixed=T/'fixed_val15/positions.npz';baseline=T/'gen30_fixed_val15.json'
        if not baseline.exists():
            assert generation==1
            fixed_evaluate(R/'baseline_gen30/checkpoint.ckpt',baseline,fixed)
        baseline_record=json.loads(baseline.read_text())
        assert baseline_record['data_sha']==sha(fixed) and baseline_record['checkpoint_sha']==p['start_checkpoint_sha']
    before_state=finite_checkpoint(checkpoint);before=int(before_state['train_state']['global_step_samples']);del before_state
    if smoke:assert before==8941312
    source=R/'training_python';assert sha(source/'train.py')==p['trainer_sha']
    if not (A/'training_complete.json').exists():
        assert not (A/'train').exists() and not (A/'exposures.u32').exists(),'Partial optimizer run: reconcile checkpoint and exposure log; never blindly resume'
        cmd=['/root/miniconda3/bin/python',str(source/'train.py'),'-traindir',str(A/'train'),'-datadir',str(A/'data'),'-initial-checkpoint',str(checkpoint),'-model-kind','b10c256nbt-fson-rvgl-bnh','-pos-len','20','-batch-size','128','-samples-per-epoch',str(EXPOSURES),'-max-epochs-this-instance','1','-lr-scale','1.0','-use-fp16','-max-val-samples','8192','-no-export','-quit-if-no-data','-sleep-seconds-per-epoch','0']
        seconds=run(A,T,cmd,'training',deadline,{'GARGANTUA_EXPOSURE_LOG':str(A/'exposures.u32')})
        after_state=finite_checkpoint(A/'train/checkpoint.ckpt');after=int(after_state['train_state']['global_step_samples']);del after_state
        actual=np.fromfile(A/'exposures.u32',dtype='<u4');planned=np.fromfile(A/'data/planned_exposures.u32',dtype='<u4')
        assert after-before==EXPOSURES and np.array_equal(actual,planned)
        events=[json.loads(s) for s in (A/'optimizer_events.jsonl').read_text().splitlines()]
        assert len(events)==EXPOSURES//128 and events[-1]['global_step_samples']==after
        last_event=events[-1];assert last_event['optimizer_updates']+last_event['skipped_overflow_steps']==len(events)
        assert last_event['skipped_overflow_steps']<=20 and last_event['scale_after']>=1
        write_json(A/'optimizer_accounting.json',{'complete':True,'presented_batches':len(events),'optimizer_updates':last_event['optimizer_updates'],'skipped_overflow_steps':last_event['skipped_overflow_steps'],'final_scale':last_event['scale_after'],'events_sha':sha(A/'optimizer_events.jsonl'),'exposures_include_skipped_steps':True})
        counts=np.bincount(actual,minlength=ready['rows']);assert counts.max()-counts.min()<=1 and counts.max()<=math.ceil(EXPOSURES/ready['rows']);np.save(A/'coverage.npy',counts)
        write_json(A/'training_complete.json',{'complete':True,'seconds':seconds,'before_samples':before,'after_samples':after,'exposures':len(actual),'checkpoint_sha':sha(A/'train/checkpoint.ckpt'),'exact_planned_order':True,'side_presentations':ready['side_exposures'],'by_kind_presentations':ready['by_kind_exposures'],'exposure_histogram':{str(k):int(v) for k,v in zip(*np.unique(counts,return_counts=True))},'meaning':'Presented samples; native epoch-end Lookahead copies slow weights back, so not a claim all final fast updates survive'})
    if not (A/'export/model.bin').exists():run(A,T,['/root/miniconda3/bin/python',str(R/'source/python/export_model_pytorch.py'),'-checkpoint',str(A/'train/checkpoint.ckpt'),'-export-dir',str(A/'export'),'-model-name',f'gargantua-bz15-g{generation:06d}','-filename-prefix','model'],'export',deadline)
    candidate=A/'export/model.bin';eng=Engine(candidate,A,'export_health',threads=1)
    try:
        rows=json.loads((R/'openings15/N_diagnostic.json').read_text())[:4]
        checks=[eng.query(r['moves'],16,15) for r in rows]
        assert all(np.isfinite(c['rootInfo']['winrate']) for c in checks)
        write_json(A/'export_health.json',{'complete':True,'model_sha':sha(candidate),'checks':checks,'scope':'Read/load/legal inference health only, no strength claim'})
    finally:eng.close()
    val=[json.loads(s) for s in (A/'train/metrics_val.json').read_text().splitlines() if s.strip()][-1];assert math.isfinite(val['p0loss'])
    if not smoke:
        write_json(A/'native_validation.json',val)
        val=fixed_evaluate(A/'train/checkpoint.ckpt',A/'fixed_val15.json',fixed)['metrics']
    result={'complete':True,'generation':generation,'smoke_only':smoke,'formal_generation':None if smoke else generation,'model_sha':sha(candidate),'checkpoint_sha':sha(A/'train/checkpoint.ckpt'),'plan':plan,'collection':json.loads((A/'collection_complete.json').read_text()),'audit':json.loads((A/'audit/audit.json').read_text()),'replay':ready,'training':json.loads((A/'training_complete.json').read_text()),'validation':val,'promoted':False,'strength':'Unevaluated candidate; only pre-registered major checkpoints receive strength gates'}
    write_json(A/'result.json',result)
    with (T/'training_log.jsonl').open('a') as log:log.write(json.dumps({'time':time.time(),'generation':generation,'result_sha':sha(A/'result.json'),'model_sha':sha(candidate),'checkpoint_sha':result['checkpoint_sha'],'exposures':EXPOSURES,'val_p0loss':val['p0loss']})+'\n')
    write_json(R/'status.json',{'phase':'training_smoke_complete' if smoke else 'generation_complete','generation':generation,'training':False,'result':str(A/'result.json'),'time':time.time()})
    print(json.dumps({'generation':generation,'complete':True,'model_sha':sha(candidate),'promoted':False}),flush=True)

if __name__=='__main__':
    g=int(sys.argv[1])
    smoke='--smoke' in sys.argv
    try:main(g,smoke)
    except Exception:
        write_json(R/('training_path_smoke' if smoke else 'training15')/f'g{g:06d}'/'error.json',{'time':time.time(),'error':traceback.format_exc(),'training_must_not_auto_resume':True});raise
