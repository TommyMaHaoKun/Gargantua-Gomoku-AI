"""Conservative policy-only pilot from authenticated Rapfi calibration records."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np

from .build_round8_teacher_dataset import (
    _verify_record, _state_from_history, _atomic_npz, _atomic_json,
    _transform_state, _transform_xy, CATEGORY_PRIORITY,
)
from .rapfi_distill import sha256_file


def canonical_state(state: np.ndarray) -> str:
    return hashlib.sha256(min(_transform_state(state, s).tobytes() for s in range(8))).hexdigest()


def convert(labels: Path, summary_path: Path, output: Path, *, recover_forced_blocks: bool = False) -> dict:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if sha256_file(labels) != summary["labels_sha256"]:
        raise ValueError("Teacher labels hash mismatch")
    rows = [json.loads(line) for line in labels.read_text(encoding="utf-8").splitlines()]
    if len(rows) != summary["completed_positions"]:
        raise ValueError("Teacher record count mismatch")
    rejected = Counter()
    recovered = Counter()
    retained = []
    parent = {}
    seen_states = {}

    def find(group):
        parent.setdefault(group, group)
        if parent[group] != group:
            parent[group] = find(parent[group])
        return parent[group]

    for row in rows:
        _verify_record(row)
        source = row["source"]
        if source.get("kind") == "rapfi_match_report" and isinstance(source.get("pair_index"), int):
            group_id = source["pair_index"]
        elif source.get("kind") == "selfplay_replay" and all(isinstance(source.get(k), int) for k in ("game_id", "split_group_id", "iteration", "replay_row")):
            group_id = source["split_group_id"]
        else:
            raise ValueError("Original training report/game provenance is required")
        report_hash = source.get("report_sha256", "")
        if len(report_hash) != 64 or any(c not in "0123456789abcdef" for c in report_hash):
            raise ValueError("Invalid source report SHA256")
        group = f"{source['kind']}:{report_hash}:{group_id}"
        state, board = _state_from_history(row)
        if source['kind'] == 'selfplay_replay' and canonical_state(state) != source.get('canonical_state_sha256'):
            raise ValueError('Reconstructed teacher state differs from authenticated replay state')
        if row["player"] != 1 + len(row["history"]) % 2 or any(move[2] != 1 + i % 2 for i, move in enumerate(row["history"])):
            raise ValueError("History must alternate and match the side to move")
        analysis = row["analysis"]
        lines, depth = analysis["lines"], analysis["completed_depth"]
        if recover_forced_blocks and (not lines or depth is None or depth < 12 or len(lines) < 2):
            from .tactical_solver import FreestyleBoard
            position = FreestyleBoard.from_stones([(x, y, 1 if p == 1 else -1) for x, y, p in row["history"]])
            player = 1 if row["player"] == 1 else -1
            attacks = position.winning_actions(-player)
            own_wins = position.winning_actions(player)
            if not own_wins and len(attacks) == 1 and analysis["best_move"] == [attacks[0] % 19, attacks[0] // 19]:
                policy = np.zeros(361, dtype=np.float32)
                policy[attacks[0]] = 1.0
                key = canonical_state(state)
                find(group)
                if key in seen_states:
                    parent[find(group)] = find(seen_states[key])
                seen_states[key] = group
                retained.append((row, state, policy, group, key))
                recovered[str(row["player"])] += 1
                continue
        if not lines or depth is None:
            rejected["no_complete_multipv"] += 1
            continue
        if depth < 12 or len(lines) < 2:
            rejected["shallow_or_single_line"] += 1
            continue
        if any(line.get("depth") != depth for line in lines) or [p["rank"] for p in lines] != list(range(len(lines))):
            rejected["inconsistent_block"] += 1
            continue
        if analysis["best_move"] != lines[0]["move"]:
            rejected["final_move_disagrees_with_complete_block"] += 1
            continue
        utilities = np.asarray([p.get("win_rate") for p in lines], dtype=np.float64)
        if not np.isfinite(utilities).all() or np.any((utilities < 0) | (utilities > 1)):
            rejected["invalid_utilities"] += 1
            continue
        if utilities.max() == 0 or utilities[0] + 1e-7 < utilities.max():
            rejected["all_losing_or_inconsistent_order"] += 1
            continue
        # This temperature is a policy-target heuristic, not probability calibration.
        weights = np.exp((utilities - utilities.max()) / 0.15)
        weights /= weights.sum()
        policy = np.zeros(361, dtype=np.float32)
        seen_moves = set()
        for line, weight in zip(lines, weights):
            x, y = line["move"]
            if not (0 <= x < 19 and 0 <= y < 19) or board[y, x] != 0 or (x, y) in seen_moves:
                raise ValueError("Invalid or duplicate teacher move")
            seen_moves.add((x, y))
            policy[y * 19 + x] = weight
        key = canonical_state(state)
        find(group)
        if key in seen_states:
            parent[find(group)] = find(seen_states[key])
        seen_states[key] = group
        retained.append((row, state, policy, group, key))
    if len(retained) < 2:
        raise ValueError("Insufficient validated teacher records")
    groups = {group: i for i, group in enumerate(sorted({find(r[3]) for r in retained}))}
    states, policies, group_ids, position_ids, sides, priorities = [], [], [], [], [], []
    for row, state, policy, group, key in retained:
        for symmetry in range(8):
            transformed = np.zeros(361, dtype=np.float32)
            for action in np.flatnonzero(policy):
                x, y = _transform_xy(int(action % 19), int(action // 19), symmetry)
                transformed[y * 19 + x] = policy[action]
            states.append(_transform_state(state, symmetry))
            policies.append(transformed)
            group_ids.append(groups[find(group)])
            position_ids.append(key)
            sides.append(row["player"])
            priorities.append(CATEGORY_PRIORITY[row["category"]])
    count = len(states)
    arrays = {"states": np.asarray(states, dtype=np.uint8), "policies": np.asarray(policies, dtype=np.float32),
        "values": np.zeros(count, dtype=np.float32), "value_weights": np.zeros(count, dtype=np.float32),
        "policy_weights": np.ones(count, dtype=np.float32), "priority": np.asarray(priorities, dtype=np.float32),
        "group_id": np.asarray(group_ids, dtype=np.int32), "canonical_state_sha256": np.asarray(position_ids),
        "player": np.asarray(sides, dtype=np.int8), "split": np.full(count, "train"),
        "source": np.full(count, "round8_validated_policy")}
    _atomic_npz(output, arrays)
    report = {"schema_version": 1, "dataset_kind": "round8_policy_only_pilot", "input_records": len(rows),
        "retained_positions": len(retained), "rejected": dict(rejected), "samples": count,
        "exact_immediate_blocks_recovered_by_side": dict(recovered),
        "forced_block_scope": "unique move preventing opponent immediate five, not a claim of long-term safety",
        "unique_d4_states": len(seen_states),
        "original_pairs": len({(r[0]['source']['report_sha256'],r[0]['source']['pair_index']) for r in retained if r[0]['source']['kind']=='rapfi_match_report'}),
        "original_replay_games": len({(r[0]['source']['report_sha256'],r[0]['source']['game_id']) for r in retained if r[0]['source']['kind']=='selfplay_replay'}),
        "source_group_count": len(parent), "groups_after_d4_union": len(groups),
        "side_counts_before_augmentation": dict(Counter(str(r[0]["player"]) for r in retained)),
        "group_rule": "whole source report/pair or replay original-game component, unioned for identical D4 states; DatasetPool splits groups",
        "value_supervision": "disabled; all values and value weights zero",
        "scope": "new teacher searches on historical training positions; NOT blind playing-strength evaluation",
        "policy_rule": "softmax of relative reported utility with temperature 0.15; heuristic policy targets",
        "labels_sha256": sha256_file(labels), "summary_sha256": sha256_file(summary_path),
        "npz_sha256": sha256_file(output)}
    _atomic_json(output.with_suffix(".npz.json"), report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--summary", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--recover-forced-blocks", action="store_true")
    a = p.parse_args()
    print(json.dumps(convert(a.labels, a.summary, a.output, recover_forced_blocks=a.recover_forced_blocks), indent=2))
