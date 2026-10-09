"""Independent 15x15 game, branch, policy-mask, value-label, and source audit.

Preparation only. Requires native side provenance instrumentation before use.
No optimizer is invoked here and no unaudited rows may enter training_replay15.
"""
from arena_core import *
from training_replay15 import KEYS
from collections import Counter,defaultdict
import re

def boardkey(board,next_player):
    raw=min([np.rot90(board,k).tobytes() for k in range(4)]+[np.fliplr(np.rot90(board,k)).tobytes() for k in range(4)])
    return hashlib.sha256(bytes([15,0 if next_player==1 else 1])+raw).hexdigest()

def row_gamehash(row):
    x=[int(v) for v in row[41:47]];lo=x[0]|x[1]<<22|x[2]<<44;hi=x[3]|x[4]<<22|x[5]<<44
    return f'{hi:016X}{lo:016X}'

def audit(generation_dir,generation,collections,excluded_families):
    A=Path(generation_dir);out=A/'audit';out.mkdir(exist_ok=True);games={};side=defaultdict(list);arrays={k:[] for k in KEYS};sources=[];counts=Counter()
    for collection in collections:
        kind=collection['kind'];raw=Path(collection['raw']);expected=collection['expected_games'];before=len(games)
        assert kind in ['N','B','mixed']
        for path in sorted(raw.rglob('*.sgfs')):
            for line in path.read_text().splitlines():
                assert line.startswith('(;') and line.endswith(')') and 'SZ[15]' in line and 'FREESTYLE' in line.upper()
                assert not re.search(r'(?:AB|AW)\[',line),'Initial setup needs explicit provenance reconstruction, never silently omit it'
                gh=re.search(r'gameHash=([0-9A-Fa-f]{32})',line)[1].upper();assert gh not in games
                parsed=re.findall(r';([BW])\[([^]]*)\]',line);moves=[];positions=set();b=np.zeros((15,15),np.uint8);won=0
                for c,xy in parsed:
                    assert not won and len(xy)==2 and all('a'<=s<='o' for s in xy)
                    x,y=ord(xy[0])-97,ord(xy[1])-97;player=1+len(moves)%2;assert c==('B' if player==1 else 'W') and not b[y,x]
                    positions.add(boardkey(b,player));b[y,x]=player;moves.append([c,coord(x,y)]);won=winner(b,x,y)
                assert won or len(moves)==225
                assert re.search(r'RE\[([^]]*)\]',line)[1]==('B+' if won==1 else 'W+' if won==2 else '0')
                fam=family(moves)
                mode=re.search(r'gtype=([a-z]+)',line)[1];assert mode in ['normal','asym','sgfpos']
                actual_kind='N' if mode=='sgfpos' else 'B'
                assert kind=='mixed' or kind==actual_kind,'Collection mode disagrees with source label'
                games[gh]={'moves':moves,'positions':positions,'winner':won,'kind':actual_kind,'family':fam};counts[actual_kind+'_games']+=1;counts['winner_'+str(won)]+=1
        assert len(games)-before==expected
        trace=Path(collection['side_trace']);assert trace.exists(),'Required side trace absent'
        for line in trace.read_text().splitlines():
            r=json.loads(line);gh=r['gameHash'].upper();assert gh in games and not r['initial']
            moves=[['B' if c==1 else 'W',coord(x,y)] for x,y,c in r['moves']];b,won=replay(moves);player=1+len(moves)%2
            assert not won and r['nextPlayer']==player and r['turn']==len(moves)
            assert moves!=games[gh]['moves'][:len(moves)],'Side trace did not branch'
            value=np.array(r['whiteValue'],float);assert np.isfinite(value).all() and np.min(value)>=0 and abs(value.sum()-1)<1e-4
            branch_family=family(moves)
            side[(gh,boardkey(b,player))].append({'value':value if player==2 else value[[1,0,2]],'family':branch_family})
        for path in sorted(raw.rglob('*.npz')):
            with np.load(path) as z:data={k:z[k].copy() for k in KEYS}
            n=len(data['globalTargetsNC']);assert all(len(a)==n and np.isfinite(a).all() for a in data.values())
            bits=np.unpackbits(data['binaryInputNCHWPacked'],axis=2)[:,:,:400].reshape(n,22,20,20)
            admitted=[]
            for i,target in enumerate(data['globalTargetsNC']):
                gh=row_gamehash(target);assert gh in games;g=games[gh];mask=np.zeros((20,20),np.uint8);mask[:15,:15]=1;assert np.array_equal(bits[i,0],mask)
                own,opp=bits[i,1,:15,:15],bits[i,2,:15,:15];assert not (own&opp).any();assert own.sum()==opp.sum() or own.sum()+1==opp.sum()
                player=1 if own.sum()==opp.sum() else 2;b=(own*player+opp*(3-player)).astype(np.uint8);k=boardkey(b,player)
                assert target[54] in [0,1] and target[52]==0;is_side=bool(target[54]);value=target[:3];assert value.min()>=0 and abs(value.sum()-1)<1e-4
                if is_side:
                    assert (gh,k) in side,'Untraced side row'
                    matches=[s for s in side[gh,k] if np.max(abs(value-s['value']))<2e-5]
                    assert matches,'Side label mismatches native search proof'
                    assert len({s['family'] for s in matches})==1,'Ambiguous branch family requires explicit native row identity'
                    row_family=matches[0]['family']
                else:
                    assert k in g['positions'];won=g['winner'];expected_value=np.array([won==player,won==3-player,won==0],float);assert np.max(abs(value-expected_value))<1e-4
                    row_family=g['family']
                policy=data['policyTargetsNCMove'][i,0];assert policy.min()>=0 and policy.sum()>0 and policy[-1]==0;grid=policy[:-1].reshape(20,20);assert not grid[mask==0].any() and not grid[:15,:15][b!=0].any()
                # Raw games can reach a frozen family after their 1-3 move start.
                # Verify them fully, then quarantine the entire parent game's
                # rows if its main opening is excluded, and any excluded branch.
                # Raw evidence is preserved; these rows never reach replay.
                if g['family'] in excluded_families or row_family in excluded_families:
                    counts['quarantined_eval_family_rows']+=1
                    continue
                admitted.append(i)
                counts['side_rows' if is_side else 'main_rows']+=1
                sources.append({'key':k,'game':gh,'family':row_family,'kind':g['kind'],'side':is_side,'generation':generation,'board_size':15,'raw_file':str(path),'raw_index':i})
            for k in KEYS:arrays[k].append(data[k][admitted])
    assert sources
    np.savez_compressed(out/'audited.npz',**{k:np.concatenate(v) for k,v in arrays.items()});write_json(out/'sources.json',sources)
    assert not {r['family'] for r in sources}&excluded_families
    result={'complete':True,'all_rows_independently_verified':True,'games':len(games),'rows':len(sources),'counts':dict(counts),'side_positions_proved':len(side),'row_metadata_sha':sha(out/'sources.json'),'audited_npz_sha':sha(out/'audited.npz'),'evaluation_B_family_overlap':0,'quarantined_parent_games':sum(g['family'] in excluded_families for g in games.values()),'quarantine_scope':'All raw rows verified; excluded parent-game rows and excluded side families removed before audited NPZ/replay; raw files retained'}
    write_json(out/'audit.json',result);return result
