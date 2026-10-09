"""Reconstruct authenticated training-position prefixes from committed selfplay."""
from pathlib import Path
import argparse
from collections import Counter
import hashlib
import json
import numpy as np
from .train_alphazero import GomokuGame
from .round8_teacher_pilot import _candidate, _validate_history, _position_id, canonical_sha256, _atomic_json
from .training_split import canonical_state


def reconstruct(states, *, iteration, chunk_sha256, checkpoint_sha256, min_plies=6, max_plies=15):
    rows = []
    game_index = -1
    game = None
    history = []
    for index, state in enumerate(states):
        if state.shape != (4,19,19):
            raise ValueError("Unexpected replay state shape")
        occupied = int(np.count_nonzero(state[0]) + np.count_nonzero(state[1]))
        if occupied == 0:
            game_index += 1
            game = GomokuGame()
            history = []
        else:
            if game is None:
                raise ValueError("Replay game does not start from its initial state")
            last = np.flatnonzero(state[2])
            if len(last) != 1:
                raise ValueError("Replay has no unique preceding move")
            action = int(last[0])
            player = 1 if game.player == 1 else 2
            game.play(action)
            history.append([action % 19, action // 19, player])
        if game.terminal or not np.array_equal(game.encode(),state):
            raise ValueError(f"Replay transition/state mismatch at row {index}")
        if min_plies <= len(history) <= max_plies:
            rows.append(_candidate(history=[m[:] for m in history],player=1 if game.player == 1 else 2,
                category="other",priority=1.0,student_move=None,old_teacher_move=None,
                source={"kind":"selfplay_replay","report_sha256":checkpoint_sha256,
                    "game_id":iteration*1_000_000+game_index,"iteration":iteration,
                    "game_index":game_index,"replay_row":index,"chunk_sha256":chunk_sha256,
                    "canonical_state_sha256":canonical_state(state)}))
    return rows, game_index+1


def build(checkpoint, replay_dir, output, *, min_plies=6, max_plies=15):
    import torch
    checkpoint = Path(checkpoint)
    raw = checkpoint.read_bytes()
    checkpoint_sha = hashlib.sha256(raw).hexdigest()
    import io
    cp = torch.load(io.BytesIO(raw),map_location="cpu",weights_only=False)
    if cp.get("format_version") != 3 or cp.get("v3_stage") != "selfplay":
        raise ValueError("Only committed selfplay training checkpoints are accepted")
    if not 1 <= min_plies <= max_plies:
        raise ValueError("Invalid prefix bounds")
    rows=[];games=0;positions=0
    for entry in cp["replay_manifest"]:
        path=Path(replay_dir)/entry["filename"]
        if path.parent.resolve() != Path(replay_dir).resolve():
            raise ValueError("Replay manifest escapes its directory")
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError("Committed replay hash mismatch")
        with np.load(path,allow_pickle=False) as data:
            if len(data["states"]) != entry["positions"]:
                raise ValueError("Replay position count mismatch")
            part,count=reconstruct(data["states"],iteration=entry["iteration"],chunk_sha256=entry["sha256"],
                checkpoint_sha256=checkpoint_sha,min_plies=min_plies,max_plies=max_plies)
        rows.extend(part);games+=count;positions+=entry["positions"]
    if positions != cp["replay_size"]:
        raise ValueError("Checkpoint replay size mismatch")
    # Preserve whole-game groups even when the same D4 state appears in
    # multiple source games; then deduplicate actual inference requests.
    parent={};seen={}
    def find(x):
        parent.setdefault(x,x)
        while parent[x]!=x:
            parent[x]=parent[parent[x]];x=parent[x]
        return x
    for row in rows:
        source=row["source"];gid=source["game_id"];key=source["canonical_state_sha256"];find(gid)
        if key in seen: parent[find(gid)]=find(seen[key])
        seen[key]=gid
    unique={}
    for row in rows:
        row["source"]["split_group_id"]=find(row["source"]["game_id"])
        unique.setdefault(row["source"]["canonical_state_sha256"],row)
    payload={"schema_version":1,"kind":"selfplay_replay_position_prefixes","complete":True,
        "checkpoint":str(checkpoint.resolve()),"checkpoint_sha256":checkpoint_sha,
        "checkpoint_iteration":cp["iteration"],"source_games":games,"source_positions":positions,
        "min_plies":min_plies,"max_plies":max_plies,"prefix_rows_before_deduplication":len(rows),
        "unique_d4_positions":len(unique),"represented_original_games":len({r['source']['game_id'] for r in unique.values()}),
        "split_components":len({r['source']['split_group_id'] for r in unique.values()}),
        "side_counts":dict(Counter(str(r['player']) for r in unique.values())),
        "scope":"Actual training prefixes only; no fabricated terminal move, opponent or teacher labels",
        "positions":list(unique.values())}
    payload["payload_sha256"]=canonical_sha256(payload)
    _atomic_json(Path(output),payload)
    return {k:v for k,v in payload.items() if k!='positions'}


def load_candidates(path):
    payload=json.loads(Path(path).read_text(encoding="utf-8"));expected=payload.pop("payload_sha256",None)
    if canonical_sha256(payload)!=expected or payload.get("kind")!='selfplay_replay_position_prefixes' or not payload.get("complete"):
        raise ValueError("Invalid replay prefix archive hash/type/completeness")
    rows=payload["positions"]
    if len(rows)!=payload['unique_d4_positions']:
        raise ValueError("Replay prefix archive count mismatch")
    for row in rows:
        source=row['source'];_validate_history(row['history'],row['player'])
        if source.get('kind')!='selfplay_replay' or source.get('report_sha256')!=payload['checkpoint_sha256']:
            raise ValueError("Replay prefix source mismatch")
        if not all(isinstance(source.get(k),int) for k in ('game_id','split_group_id','iteration','replay_row')):
            raise ValueError("Missing original-game provenance")
        if row['position_id']!=_position_id(row['history'],row['player']):
            raise ValueError("Replay prefix position hash mismatch")
    return rows


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--replay-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--min-plies',type=int,default=6);p.add_argument('--max-plies',type=int,default=15);a=p.parse_args()
    print(json.dumps(build(a.checkpoint,a.replay_dir,a.output,min_plies=a.min_plies,max_plies=a.max_plies),indent=2))
