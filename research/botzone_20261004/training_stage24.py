"""R3-authorized stage16, separate boundary-only training and bounded evaluation clocks."""
from arena_stage16 import *
from training_generation15 import approved,run,guard,stop_owned_tree
from drift_loss19 import evaluate
import sys,shutil,traceback,fcntl
T=R/'training15'

def evaluation():
 p=approved();a=json.loads((T/'approval_g024.json').read_text());C=json.loads((T/'stage_g024_eval_clock.json').read_text());deadline=C['deadline'];os.environ['GARGANTUA_EVAL_DEADLINE']=str(deadline)
 A=T/'g000024';candidate=A/'export/model.bin';reference=T/'retained_models/g000016/model.bin';assert sha(reference)==a['opponent_sha']
 n=json.loads((R/'openings15/N_gates.json').read_text());b=json.loads((R/'openings15/B_gates.json').read_text());opens=[v for pair in zip(n,b) for v in pair]
 gate=run_arena('g024_64_gate',candidate,reference,opens,64,64,gate=[0,20],work_root=T/'arenas')
 out={'generation':24,'gate':gate,'complete':False,'online_published':False,'extension_authorized':False,'600_descriptive':'cancelled by R3','review_required':'R4 same Claude Medium'}
 if gate.get('decision')=='H1':
  d=T/'retained_models/g000024';d.mkdir(parents=True,exist_ok=True)
  record={'generation':24,'model_path':'training15/g000024/export/model.bin','checkpoint_path':'training15/g000024/train/checkpoint.ckpt','model_sha':sha(candidate),'checkpoint_sha':sha(A/'train/checkpoint.ckpt'),'gate_result':'training15/arenas/g024_64_gate/result.json','reference_generation':16,'status':'Gate supported, independent final confirmation pending'}
  for src,name in [(candidate,'model.bin'),(A/'train/checkpoint.ckpt','checkpoint.ckpt')]:shutil.copy2(src,d/name);assert sha(src)==sha(d/name)
  write_json(d/'manifest.json',record);m=json.loads((T/'retained.json').read_text());assert not any(r['generation']==24 for r in m['candidates']);m['candidates'].append(record);write_json(T/'retained.json',m)
 write_json(T/'stage_g024_partial.json',out)
 if time.time()<deadline:
  loss=evaluate(A/'train/checkpoint.ckpt',A/'historical19_loss.json');baseline=json.loads((R/'reference19/gen30_loss.json').read_text());out['historical19_loss_relative_change']={k:loss['metrics'][k]/baseline['metrics'][k]-1 for k in ['p0loss','vloss']}
 if time.time()<deadline:
  drift=json.loads((R/p['drift_openings_file']).read_text());out['drift19_arena']=run_arena('g024_19_drift',candidate,R/'baseline_gen30/model.bin',drift['openings'],128,128,work_root=T/'arenas',size=19)
 write_json(T/'stage_g024_partial.json',out)
 # Previous measured32-visits duration1134s, preregister safety multiplier1.2.
 if deadline-time.time()>=1134.0421047210693*1.2:
  n=json.loads((R/'openings15/N_b0.json').read_text());b=json.loads((R/'openings15/B_b0.json').read_text());aux=[v for pair in zip(n[:100],b[:100]) for v in pair]
  out['lower_visits_descriptive']=run_arena('g024_32_descriptive',candidate,reference,aux,32,32,work_root=T/'arenas')
 else:out['lower_visits_descriptive']={'status':'skipped','reason':'Insufficient remaining time for prior duration times1.2'}
 out['complete']=gate.get('complete',False) and 'historical19_loss_relative_change' in out and out.get('drift19_arena',{}).get('complete',False) and out['lower_visits_descriptive'].get('complete',out['lower_visits_descriptive'].get('status')=='skipped')
 out['incomplete']=not out['complete'];write_json(T/'stage_g024.json',out)

def main():
 p=approved();assert p['authorized_through_generation']==24
 assert json.loads((R/'a4_equal_time/codex_review.json').read_text())['pass']
 assert json.loads((T/'stage_g016.json').read_text())['gate']['decision']=='H1'
 a=json.loads((T/'approval_g024.json').read_text());assert sha(R/a['amendment_file'])==a['amendment_sha']
 for name,digest in a['implementation_shas'].items():assert sha(R/name)==digest
 lock=(T/'stage_controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 clock=T/'stage_g024_clock.json';assert not clock.exists(),'Never blindly relaunch this stage'
 now=time.time();write_json(clock,{'started':now,'deadline':now+8*3600,'hours':8,'approval_sha':sha(T/'approval_g024.json'),'policy':'Admission only at generation boundaries; allow admitted generation to finish'})
 deadline=now+8*3600;work=T/'stage_g024';work.mkdir(exist_ok=True)
 durations=[]
 for g in range(1,17):
  A=T/f'g{g:06d}';durations.append((A/'result.json').stat().st_mtime-(A/'plan.json').stat().st_mtime)
 for g in range(17,25):
  guard(T,253402300799.0)
  reserve=max(durations)*1.1
  if deadline-time.time()<reserve:
   write_json(T/'PAUSE.json',{'time':time.time(),'reason':'R3 training admission budget insufficient','next_generation':g,'required_seconds':reserve,'remaining':deadline-time.time(),'review_required':'R4'});return
  started=time.time();run(work,T,['/root/miniconda3/bin/python',str(R/'training_generation24.py'),str(g)],f'g{g:06d}',253402300799.0,publish_status=False);durations.append(time.time()-started)
  base=json.loads((T/'gen30_fixed_val15.json').read_text())['metrics'];metrics=[base]+[json.loads((T/f'g{i:06d}/result.json').read_text())['validation'] for i in range(1,g+1)]
  for k,ratio in [('p0loss',1.03),('vloss',1.10)]:
   losses=[v[k] for v in metrics];bad=[losses[i]>ratio*min(losses[:i]) for i in range(1,len(losses))]
   if len(bad)>=3 and all(bad[-3:]):write_json(T/'PAUSE.json',{'time':time.time(),'reason':'R3 validation deterioration','metric':k,'losses':losses,'generation':g});return
  if time.time()>=deadline:
   write_json(T/'PAUSE.json',{'time':time.time(),'reason':'Training deadline passed after finishing current generation','generation':g,'overrun_seconds':time.time()-deadline});return
 now=time.time();write_json(T/'stage_g024_eval_clock.json',{'started':now,'deadline':now+3*3600,'grace_seconds':600,'approval_sha':sha(T/'approval_g024.json')})
 try:run(work,T,['/root/miniconda3/bin/python',str(R/'training_stage24.py'),'--evaluate'],'evaluation',now+3*3600+600,publish_status=False)
 except TimeoutError:
  write_json(T/'stage_g024.json',{'complete':False,'incomplete':True,'reason':'Evaluation3h and10min grace expired','preserved_pair_files':True,'review_required':'R4','extension_authorized':False})
 write_json(R/'status.json',{'phase':'major_stage_needs_review','generation':24,'time':time.time(),'training':False})

if __name__=='__main__':
 try:evaluation() if '--evaluate' in sys.argv else main()
 except Exception:write_json(T/'stage_g024_error.json',{'time':time.time(),'error':traceback.format_exc(),'automatic_retry':False});raise
