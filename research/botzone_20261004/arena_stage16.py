"""Cloud-native, resumable paired Gomoku evaluation with independent adjudication."""
from pathlib import Path
from concurrent.futures import Future,ThreadPoolExecutor
import hashlib,json,math,os,subprocess,threading,time
import numpy as np
R=Path('/root/autodl-tmp/botzone_improvement_20261004')
LETTERS='ABCDEFGHJKLMNOPQRSTU'
RULE={'basicrule':'FREESTYLE','vcnrule':'NOVC','firstpasswin':False,'maxmoves':0}
def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2));tmp.replace(path)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def point(move,size=15):return LETTERS.index(move[0]),size-int(move[1:])
def coord(x,y,size=15):return LETTERS[x]+str(size-y)
def winner(board,x,y):
    color=int(board[y,x]);size=len(board)
    if not color:return 0
    for dx,dy in [(1,0),(0,1),(1,1),(1,-1)]:
        n=1
        for sign in [-1,1]:
            xx,yy=x+sign*dx,y+sign*dy
            while 0<=xx<size and 0<=yy<size and board[yy,xx]==color:n+=1;xx+=sign*dx;yy+=sign*dy
        if n>=5:return color
    return 0
def replay(moves,size=15,allow_terminal=False):
    b=np.zeros((size,size),np.uint8);won=0
    for i,(color,m) in enumerate(moves):
        assert not won,'Move after terminal'
        assert color==('B' if i%2==0 else 'W'),'Nonalternating colors'
        x,y=point(m,size);assert 0<=x<size and 0<=y<size and not b[y,x],'Illegal move'
        b[y,x]=1+i%2;won=winner(b,x,y)
    assert allow_terminal or not won,'Terminal opening'
    return b,won
def key(moves,size=15):
    b,_=replay(moves,size,True)
    raw=min([np.rot90(b,k).tobytes() for k in range(4)]+[np.fliplr(np.rot90(b,k)).tobytes() for k in range(4)])
    return hashlib.sha256(bytes([size,len(moves)%2])+raw).hexdigest()
def family(moves,size=15):return key(moves[:4],size)
class Engine:
    def __init__(self,model,work,label,exe=None,fp16=False,threads=24,raw=False,common_seed=None,search_seed=None):
        self.model=Path(model);self.exe=Path(exe or R/'build_probe20/katago');self.work=Path(work);self.work.mkdir(parents=True,exist_ok=True)
        self.lock=threading.Lock();self.pending={};self.serial=0
        cfg=self.work/(label+'.cfg')
        cfg.write_text('\n'.join(['numAnalysisThreads = '+str(threads),'numSearchThreadsPerAnalysisThread = 1','nnMaxBatchSize = '+str(threads),'nnCacheSizePowerOfTwo = 18','nnMutexPoolSizePowerOfTwo = 16','numNNServerThreadsPerModel = 1','cudaUseFP16 = '+str(fp16).lower(),'cudaUseNHWC = true','nnRandomize = false','rootNumSymmetriesToSample = 1','rootNoiseEnabled = false','maxVisits = 128','useVCFInput = true','logToStderr = false','logToStdout = false','analysisPVLen = 1'])+'\n')
        with cfg.open('a') as f:f.write('forDeterministicTesting = true\nwideRootNoise = 0\nchosenMoveTemperature = 0\nchosenMoveTemperatureEarly = 0\n')
        self.log=(self.work/(label+'.log')).open('a')
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'0','NVIDIA_TF32_OVERRIDE':'0'}
        if raw:env['GARGANTUA_RAW_PROBE']='1'
        else:env.pop('GARGANTUA_RAW_PROBE',None)
        for name,value in [('GARGANTUA_COMMON_SEED',common_seed),('GARGANTUA_SEARCH_SEED',search_seed)]:
            if value is None:env.pop(name,None)
            else:env[name]=str(value)
        self.proc=subprocess.Popen([str(self.exe),'analysis','-model',str(model),'-config',str(cfg)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,bufsize=1,env=env,start_new_session=True)
        threading.Thread(target=self._read,daemon=True).start()
    def _read(self):
        error=None
        try:
            for line in self.proc.stdout:
                obj=json.loads(line)
                if obj.get('isDuringSearch') or 'warning' in obj:continue
                with self.lock:f=self.pending.pop(obj.get('id'),None)
                if f is not None:
                    if 'error' in obj:f.set_exception(RuntimeError(str(obj)))
                    else:f.set_result(obj)
        except Exception as exc:error=exc
        finally:
            with self.lock:
                for f in self.pending.values():
                    if not f.done():f.set_exception(RuntimeError('Engine closed: '+str(error)+'; '+self.log.name))
                self.pending.clear()
    def query(self,moves,visits,size=15,policy=True):
        with self.lock:
            if self.proc.poll() is not None:raise RuntimeError('Engine exited')
            self.serial+=1;ident=str(self.serial);f=Future();self.pending[ident]=f
            self.proc.stdin.write(json.dumps({'id':ident,'moves':moves,'rules':RULE,'boardXSize':size,'boardYSize':size,'maxVisits':visits,'includePolicy':policy,'initialPlayer':'B'})+'\n');self.proc.stdin.flush()
        return f.result(timeout=300)
    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:self.proc.wait(timeout=25)
            except subprocess.TimeoutExpired:self.proc.terminate();self.proc.wait(timeout=15)
        self.log.close()
def llr(counts,elo0=0,elo1=20):
    if not sum(counts):return 0.0
    c=[float(n) if n else .001 for n in counts];n=sum(c);emp=[v/n for v in c];x=[i/4 for i in range(5)]
    def mle(mu):
        off=[v-mu for v in x];lo=-1/max(off)+1e-9;hi=-1/min(off)-1e-9
        for _ in range(100):
            z=(lo+hi)/2;v=sum(p*a/(1+z*a) for p,a in zip(emp,off))
            if v>0:lo=z
            else:hi=z
        z=(lo+hi)/2;return [p/(1+z*a) for p,a in zip(emp,off)]
    p0=mle(1/(1+10**(-elo0/400)));p1=mle(1/(1+10**(-elo1/400)))
    return sum(a*math.log(b/c0) for a,b,c0 in zip(c,p1,p0))
def summary(pairs):
    arr=np.array(pairs,float);means=arr.mean(1);rng=np.random.default_rng(2026100403)
    draws=np.concatenate([means[rng.integers(len(means),size=(100,len(means)))].mean(1) for _ in range(40)])
    ci=np.quantile(draws,[.025,.975]);p=float(means.mean())
    elo=lambda q:400*math.log10(q/(1-q)) if 0<q<1 else None
    return {'games':len(arr)*2,'pairs':len(arr),'score':p,'elo':elo(p),'score_ci95':ci.tolist(),'elo_ci95':[elo(float(q)) for q in ci],'candidate_black':float(arr[:,0].mean()),'candidate_white':float(arr[:,1].mean()),'reference_black':float(1-arr[:,1].mean()),'reference_white':float(1-arr[:,0].mean()),'ci_scope':'Paired bootstrap; descriptive only if used at sequential stop'}
def game(candidate,reference,opening,index,swap,visits_a,visits_b,size=15):
    moves=[m[:] for m in opening['moves']];board,_=replay(moves,size);trace=[];won=0
    while len(moves)<size*size:
        color=1+len(moves)%2;is_a=color==(1+swap);eng=candidate if is_a else reference;v=visits_a if is_a else visits_b
        started=time.monotonic();answer=eng.query(moves,v,size,False)
        assert answer.get('moveInfos'),'No legal result'
        best=min(answer['moveInfos'],key=lambda z:z.get('order',99999));m=best['move'];assert m.lower() not in ['pass','resign']
        x,y=point(m,size);assert 0<=x<size and 0<=y<size and board[y,x]==0
        board[y,x]=color;moves.append(['B' if color==1 else 'W',m]);won=winner(board,x,y)
        trace.append({'move':m,'seconds':time.monotonic()-started,'visits':answer['rootInfo']['visits'],'winrate':answer['rootInfo']['winrate'],**({'cold_debug':answer['coldDebug']} if 'coldDebug' in answer else {})})
        if won:break
    return {'pair':index,'swap':swap,'opening_key':opening['key'],'opening_kind':opening['kind'],'winner':won,'candidate_color':1+swap,'score':.5 if not won else float(won==1+swap),'moves':moves,'trace':trace}
def saved_game(path,*args):
    row=game(*args);write_json(path,row);return row

def run_arena(name,model_a,model_b,openings,va,vb,workers=12,gate=None,work_root=None,size=15):
    assert size in [15,19] and workers>=2 and workers%2==0 and openings
    work=Path(work_root or R/'b0')/name;work.mkdir(parents=True,exist_ok=True)
    plan={'candidate_sha':sha(model_a),'reference_sha':sha(model_b),'engine_sha':sha(R/'build_probe20/katago'),'openings_sha':hashlib.sha256(json.dumps(openings,sort_keys=True).encode()).hexdigest(),'opening_keys':[r['key'] for r in openings],'visits_candidate':va,'visits_reference':vb,'gate':gate,'seed':2026100403,'fixed_pairs':len(openings),'purpose':'descriptive' if gate is None else 'preregistered_gate'}
    if size!=15:plan['board_size']=size
    if (work/'plan.json').exists():assert json.loads((work/'plan.json').read_text())==plan,'Protocol drift'
    else:write_json(work/'plan.json',plan)
    if (work/'result.json').exists():return json.loads((work/'result.json').read_text())
    a=Engine(model_a,work,'candidate');b=Engine(model_b,work,'reference');pairs=[];bins=[0]*5;decision='fixed_sample';start=time.time()
    # Reconstruct the prefix from complete immutable games. Rebuilding this
    # derived log prevents duplicate LLR rows when resuming an interrupted run.
    (work/'llr.jsonl').write_text('')
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            timed_out=False
            for batch_start in range(0,len(openings),workers//2):
                if time.time()>=float(os.environ.get('GARGANTUA_EVAL_DEADLINE','inf')):
                    timed_out=True;break
                jobs=[]
                write_json(work/'active_batch.json',{'started':time.time(),'pairs':list(range(batch_start,min(len(openings),batch_start+workers//2))),'deadline':float(os.environ.get('GARGANTUA_EVAL_DEADLINE','253402300799'))})
                for i in range(batch_start,min(len(openings),batch_start+workers//2)):
                    for swap in [0,1]:
                        p=work/f'game_{i:05d}_{swap}.json'
                        jobs.append((i,swap,p,None if p.exists() else pool.submit(saved_game,p,a,b,openings[i],i,swap,va,vb,size)))
                batch={}
                for i,swap,path,future in jobs:
                    if future is not None:write_json(path,future.result(timeout=max(1,float(os.environ.get('GARGANTUA_EVAL_DEADLINE','inf'))+600-time.time())) if 'GARGANTUA_EVAL_DEADLINE' in os.environ else future.result())
                    row=json.loads(path.read_text());_,won=replay(row['moves'],size,True)
                    assert row['opening_key']==openings[i]['key'] and won==row['winner']
                    assert won or len(row['moves'])==size*size,'Incomplete drawn game'
                    assert row['moves'][:len(openings[i]['moves'])]==openings[i]['moves']
                    assert row['score']==(.5 if not won else float(won==1+swap))
                    batch.setdefault(i,{})[swap]=row
                for i in sorted(batch):
                    scores=[batch[i][s]['score'] for s in [0,1]];pairs.append(scores);bins[round(2*sum(scores))]+=1
                    value=llr(bins,*(gate or [0,20]));decision='H1' if gate and value>=math.log(19) else 'H0' if gate and value<=-math.log(19) else 'inconclusive' if gate else 'fixed_sample'
                    with (work/'llr.jsonl').open('a') as f:f.write(json.dumps({'pairs':len(pairs),'llr':value,'bins':bins,'decision':decision})+'\n')
                    if gate and decision in ['H0','H1']:break
                write_json(R/'status.json',{'phase':'b0_arena' if work_root is None else 'training_gate_arena','name':name,'pid':os.getpid(),'start_ticks':Path('/proc/self/stat').read_text().split()[21],'updated':time.time(),'pairs':len(pairs),'total_pairs':len(openings),'training':False})
                print(name,len(pairs),'/',len(openings),flush=True)
                if gate and decision in ['H0','H1']:break
        if not pairs:
            result={'complete':False,'incomplete':True,'pairs':0,'games':0,'plan':plan,'decision':'incomplete'};write_json(work/'result.json',result);return result
        result={**summary(pairs),'decision':decision,'llr':value,'bins':bins,'seconds':time.time()-start,'plan':plan,'complete':not timed_out,'incomplete':timed_out}
        result['tail_games_saved']=len(list(work.glob('game_*.json')))-2*len(pairs)
        write_json(work/'result.json',result);return result
    finally:a.close();b.close()
