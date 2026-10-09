"""Audited 15-only replay preparation. This module never runs a training step.

Input contract: audit/audited.npz + audit/sources.json from an independent full-game
and side-branch audit. The training controller must first obtain Claude R1 approval.
"""
from arena_core import *
from collections import Counter
KEYS=('binaryInputNCHWPacked','globalInputNC','policyTargetsNCMove','globalTargetsNC','scoreDistrN','valueTargetsNCHW')
EXPOSURES=130304;BATCH=128;WINDOW=300000

def validation_game(gamehash):
    return int(hashlib.sha256(('bz15-whole-game-validation/'+gamehash).encode()).hexdigest()[:16],16)%20==0

def exposure_order(n,seed):
    assert n>0;rng=np.random.default_rng(seed);out=[];remaining=EXPOSURES
    while remaining:
        a=rng.permutation(n)[:remaining];out.append(a);remaining-=len(a)
    ids=np.concatenate(out).astype('<u4');counts=np.bincount(ids,minlength=n)
    assert len(ids)==EXPOSURES and counts.max()<=math.ceil(EXPOSURES/n) and counts.max()-counts.min()<=1
    return ids,counts

def prepare(generation_dir,generation,approved_protocol):
    A=Path(generation_dir);T=A.parent;out=A/'data';out.mkdir(exist_ok=True)
    if approved_protocol.get('training_smoke_authorized'):
        assert A==R/'training_path_smoke/g000001' and generation==1
        assert sha(R/approved_protocol['claude_review_file'])==approved_protocol['claude_review_sha']
    else:assert approved_protocol['r1_approved']
    assert approved_protocol['board_size']==15
    assert approved_protocol['samples_per_epoch']==EXPOSURES
    if (out/'READY.json').exists():return json.loads((out/'READY.json').read_text())
    meta=json.loads((A/'audit/sources.json').read_text());audit=json.loads((A/'audit/audit.json').read_text());assert audit['complete'] and audit['all_rows_independently_verified']
    with np.load(A/'audit/audited.npz') as z:fresh={k:z[k].copy() for k in KEYS}
    assert all(len(v)==len(meta) for v in fresh.values())
    excluded=set(json.loads((R/'openings15/excluded_B_families.json').read_text()))
    registry=T/'validation_position_registry.json';valkeys=set(json.loads(registry.read_text())) if registry.exists() else set()
    val_ids=[i for i,r in enumerate(meta) if validation_game(r['game']) and r['family'] not in excluded]
    assert val_ids,'No whole-game validation data'
    valkeys.update(meta[i]['key'] for i in val_ids)
    write_json(registry,sorted(valkeys));write_json(out/'withheld_generation_validation_sources.json',[meta[i] for i in val_ids])
    fixed=T/'fixed_val15'
    if generation==1:
        assert not fixed.exists(),'Fixed validation already exists without a complete replay state'
        fixed.mkdir();np.savez_compressed(fixed/'positions.npz',**{k:v[val_ids] for k,v in fresh.items()});write_json(fixed/'sources.json',[meta[i] for i in val_ids])
        write_json(fixed/'manifest.json',{'npz_sha':sha(fixed/'positions.npz'),'sources_sha':sha(fixed/'sources.json'),'game_split':'sha256 salted gameHash modulo20==0','frozen_before_first_15_training':True})
    fixed_manifest=json.loads((fixed/'manifest.json').read_text());assert sha(fixed/'positions.npz')==fixed_manifest['npz_sha']
    sources=[];seen=set();parts={k:[] for k in KEYS};dropped=Counter()
    def append(data,metadata,label):
        chosen=[]
        for i,r in enumerate(metadata):
            assert r['board_size']==15 and r['kind'] in ['N','B'] and isinstance(r['side'],bool)
            if len(sources)>=WINDOW:break
            if validation_game(r['game']):dropped[label+'_whole_validation_game']+=1;continue
            if r['family'] in excluded:dropped[label+'_eval_B_family']+=1;continue
            if r['key'] in valkeys:dropped[label+'_validation_position']+=1;continue
            if r['key'] in seen:dropped[label+'_duplicate_position']+=1;continue
            seen.add(r['key']);chosen.append(i);sources.append(r)
        for k in KEYS:parts[k].append(data[k][chosen].copy())
    append(fresh,meta,'fresh');fresh_rows=len(sources);del fresh
    if generation>1:
        prior=T/f'g{generation-1:06d}'/'data';prior_sources=json.loads((prior/'sources.json').read_text())
        with np.load(prior/'window.npz') as z:append(z,prior_sources,'prior')
    assert len(sources)>=BATCH and fresh_rows>0
    arrays={k:np.concatenate(parts[k]) for k in KEYS};del parts
    assert not {r['key'] for r in sources}&valkeys and not {r['family'] for r in sources}&excluded
    n=len(sources);arrays['globalTargetsNC'][:,62]=np.arange(n,dtype=np.float32)
    np.savez_compressed(out/'window.npz',**arrays);write_json(out/'sources.json',sources)
    seed=2026100471+generation;ids,counts=exposure_order(n,seed);ids.tofile(out/'planned_exposures.u32');np.save(out/'planned_coverage.npy',counts)
    train=out/'train';train.mkdir(exist_ok=True)
    # A single already ordered file prevents native file shuffling from changing cycle order.
    np.savez_compressed(train/'00000.npz',**{k:v[ids] for k,v in arrays.items()});write_json(train/'00000.json',{'num_rows':EXPOSURES})
    val=out/'val';val.mkdir(exist_ok=True)
    with np.load(fixed/'positions.npz') as z:
        assert len(z['globalTargetsNC'])>=BATCH
        np.savez_compressed(val/'00000.npz',**{k:z[k] for k in KEYS});write_json(val/'00000.json',{'num_rows':len(z['globalTargetsNC'])})
    write_json(out/'train.json',{'range':[0,EXPOSURES]})
    result={'complete':True,'rows':n,'fresh_rows':fresh_rows,'exposures':EXPOSURES,'batches':EXPOSURES//BATCH,'seed':seed,'order_sha':sha(out/'planned_exposures.u32'),'sources_sha':sha(out/'sources.json'),'window_sha':sha(out/'window.npz'),'counts_histogram':{str(k):int(v) for k,v in zip(*np.unique(counts,return_counts=True))},'by_kind_exposures':{kind:int(sum(counts[i] for i,r in enumerate(sources) if r['kind']==kind)) for kind in ['N','B']},'side_exposures':int(sum(counts[i] for i,r in enumerate(sources) if r['side'])),'dropped':dict(dropped),'fixed_validation_sha':fixed_manifest['npz_sha'],'isolation':'All generations exclude fixed-gen1 D4 validation positions; later 5% whole games withheld and their positions removed from current/future windows, but those later heldouts are not claimed never seen historically and are not used for fixed validation trend'}
    write_json(out/'READY.json',result);return result
