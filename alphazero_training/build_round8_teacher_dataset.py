"""Convert authenticated Round8 Rapfi MultiPV labels into V3 training arrays."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from .build_rapfi_loss_curriculum import _encode_state, _transform_state, _transform_xy
from .rapfi_distill import BOARD_SIZE, EMPTY, sha256_file
from .round8_teacher_pilot import canonical_sha256


SCHEMA_VERSION = 1
CATEGORY_PRIORITY = {
    "loss_disagreement": 3.0,
    "disagreement": 2.0,
    "loss_agreement": 1.5,
    "other": 1.0,
    "focus": 8.0,
}


def _atomic_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _verify_record(row: dict[str, Any]) -> None:
    expected = row.get("record_sha256")
    body = dict(row)
    body.pop("record_sha256", None)
    actual = canonical_sha256(body)
    if expected != actual:
        raise ValueError(
            f"teacher record hash mismatch for {row.get('position_id')}: "
            f"expected {expected}, got {actual}"
        )


def _line_probability(line: dict[str, Any], rank: int) -> float:
    win_rate = line.get("win_rate")
    if isinstance(win_rate, (int, float)) and math.isfinite(float(win_rate)):
        strength = min(1.0, max(0.0, float(win_rate)))
    else:
        evaluation = line.get("evaluation")
        if isinstance(evaluation, (int, float)) and math.isfinite(float(evaluation)):
            strength = 1.0 / (1.0 + math.exp(-float(evaluation) / 200.0))
        else:
            strength = 0.0
    # Preserve a small amount of information from the engine ranking even when
    # Rapfi reports an exact zero or omits the utility for a low-ranked line.
    return strength**1.25 + 0.005 * math.exp(-rank / 2.0)


def _policy_and_value(row: dict[str, Any]) -> tuple[np.ndarray, float, float, int]:
    analysis = row.get("analysis")
    if not isinstance(analysis, dict):
        raise ValueError(f"{row.get('position_id')}: missing analysis")
    lines = analysis.get("lines")
    if not isinstance(lines, list) or not lines:
        raise ValueError(f"{row.get('position_id')}: no teacher lines")

    policy = np.zeros(BOARD_SIZE * BOARD_SIZE, dtype=np.float32)
    seen: set[int] = set()
    best_value_probability: float | None = None
    for fallback_rank, line in enumerate(lines):
        if not isinstance(line, dict):
            continue
        move = line.get("move")
        if not isinstance(move, list) or len(move) != 2:
            continue
        x, y = int(move[0]), int(move[1])
        if not (0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE):
            continue
        action = y * BOARD_SIZE + x
        if action in seen:
            continue
        seen.add(action)
        rank = int(line.get("rank", fallback_rank))
        weight = _line_probability(line, rank)
        policy[action] = weight
        if best_value_probability is None:
            win_rate = line.get("win_rate")
            evaluation = line.get("evaluation")
            if isinstance(win_rate, (int, float)) and math.isfinite(float(win_rate)):
                best_value_probability = min(1.0, max(0.0, float(win_rate)))
            elif isinstance(evaluation, (int, float)) and math.isfinite(float(evaluation)):
                best_value_probability = 1.0 / (
                    1.0 + math.exp(-float(evaluation) / 200.0)
                )
    total = float(policy.sum())
    if not seen or not math.isfinite(total) or total <= 0:
        raise ValueError(f"{row.get('position_id')}: unusable teacher policy")
    policy /= total
    top_action = int(np.argmax(policy))
    value = 0.0 if best_value_probability is None else 2.0 * best_value_probability - 1.0
    depth = max(0, int(analysis.get("completed_depth") or 0))
    coverage = min(1.0, len(seen) / max(1, int(analysis.get("requested_top_k") or 8)))
    value_weight = min(1.0, depth / 20.0) * (0.5 + 0.5 * coverage)
    return policy, float(value), float(value_weight), top_action


def _state_from_history(row: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
    last_action = -1
    history = row.get("history")
    if not isinstance(history, list):
        raise ValueError(f"{row.get('position_id')}: history is not a list")
    for raw in history:
        if not isinstance(raw, list) or len(raw) != 3:
            raise ValueError(f"{row.get('position_id')}: malformed history move")
        x, y, player = map(int, raw)
        if not (0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE and player in (1, 2)):
            raise ValueError(f"{row.get('position_id')}: invalid history move {raw}")
        if board[y, x] != EMPTY:
            raise ValueError(f"{row.get('position_id')}: duplicate move at {(x, y)}")
        board[y, x] = player
        last_action = y * BOARD_SIZE + x
    player = int(row.get("player", 0))
    if player not in (1, 2):
        raise ValueError(f"{row.get('position_id')}: invalid side to move {player}")
    return _encode_state(board, player, last_action), board


def build_dataset(
    labels_path: Path,
    summary_path: Path,
    output_path: Path,
    *,
    symmetries: int = 8,
) -> dict[str, Any]:
    if symmetries not in (1, 8):
        raise ValueError("symmetries must be 1 or 8")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    labels_sha = sha256_file(labels_path)
    if summary.get("labels_sha256") != labels_sha:
        raise ValueError("teacher labels SHA256 does not match summary")

    states: list[np.ndarray] = []
    policies: list[np.ndarray] = []
    values: list[float] = []
    priorities: list[float] = []
    value_weights: list[float] = []
    mistake_actions: list[int] = []
    teacher_actions: list[int] = []
    group_ids: list[int] = []
    sources: list[str] = []
    category_counts: dict[str, int] = {}
    base_positions = 0

    with labels_path.open("r", encoding="utf-8") as stream:
        for group_id, line in enumerate(stream):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"line {group_id + 1}: teacher record is not an object")
            _verify_record(row)
            category = str(row.get("category"))
            if category not in CATEGORY_PRIORITY:
                raise ValueError(f"line {group_id + 1}: unknown category {category!r}")
            state, board = _state_from_history(row)
            policy, value, value_weight, teacher_action = _policy_and_value(row)
            student_move = row.get("student_move")
            if isinstance(student_move, list) and len(student_move) == 2:
                mistake_action = int(student_move[1]) * BOARD_SIZE + int(student_move[0])
                # A historical disagreement is not a valid hard negative when
                # the deeper MultiPV teacher still includes it as acceptable.
                if policy[mistake_action] > 0:
                    mistake_action = -1
            else:
                mistake_action = -1
            category_counts[category] = category_counts.get(category, 0) + 1
            base_positions += 1

            for symmetry in range(symmetries):
                transformed_state = _transform_state(state, symmetry)
                transformed_policy = np.zeros_like(policy)
                for action in np.flatnonzero(policy):
                    x, y = int(action % BOARD_SIZE), int(action // BOARD_SIZE)
                    tx, ty = _transform_xy(x, y, symmetry)
                    transformed_policy[ty * BOARD_SIZE + tx] = policy[action]
                teacher_x, teacher_y = _transform_xy(
                    teacher_action % BOARD_SIZE, teacher_action // BOARD_SIZE, symmetry
                )
                if mistake_action >= 0:
                    mistake_x, mistake_y = _transform_xy(
                        mistake_action % BOARD_SIZE, mistake_action // BOARD_SIZE, symmetry
                    )
                    transformed_mistake = mistake_y * BOARD_SIZE + mistake_x
                else:
                    transformed_mistake = -1
                states.append(transformed_state)
                policies.append(transformed_policy)
                values.append(value)
                priorities.append(CATEGORY_PRIORITY[category])
                value_weights.append(value_weight)
                mistake_actions.append(transformed_mistake)
                teacher_actions.append(teacher_y * BOARD_SIZE + teacher_x)
                group_ids.append(group_id)
                sources.append(f"round8_teacher|{category}")

    if base_positions != int(summary.get("completed_positions", -1)):
        raise ValueError(
            f"label count {base_positions} does not match summary "
            f"{summary.get('completed_positions')}"
        )
    count = len(states)
    arrays = {
        "states": np.stack(states).astype(np.uint8),
        "policies": np.stack(policies).astype(np.float32),
        "values": np.asarray(values, dtype=np.float32),
        "priority": np.asarray(priorities, dtype=np.float32),
        "policy_weights": np.ones(count, dtype=np.float32),
        "value_weights": np.asarray(value_weights, dtype=np.float32),
        "mistake_action": np.asarray(mistake_actions, dtype=np.int16),
        "teacher_action": np.asarray(teacher_actions, dtype=np.int16),
        "group_id": np.asarray(group_ids, dtype=np.int32),
        "source": np.asarray(sources, dtype="<U40"),
        "split": np.full(count, "train", dtype="<U5"),
    }
    if not np.allclose(arrays["policies"].sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("one or more transformed policies do not sum to one")
    _atomic_npz(output_path, arrays)
    metadata: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "dataset_kind": "round8_rapfi_multipv_policy_value_distillation",
        "teacher_labels": str(labels_path.resolve()),
        "teacher_labels_sha256": labels_sha,
        "teacher_summary": str(summary_path.resolve()),
        "teacher_summary_sha256": sha256_file(summary_path),
        "base_positions": base_positions,
        "samples": count,
        "groups": base_positions,
        "symmetries": symmetries,
        "category_counts": category_counts,
        "mean_value_weight": float(np.mean(arrays["value_weights"])),
        "mean_policy_entropy": float(
            np.mean(-np.sum(arrays["policies"] * np.log(arrays["policies"] + 1e-12), axis=1))
        ),
        "npz_sha256": sha256_file(output_path),
        "arrays": {name: list(value.shape) for name, value in arrays.items()},
    }
    metadata["manifest_sha256"] = canonical_sha256(metadata)
    _atomic_json(output_path.with_suffix(output_path.suffix + ".json"), metadata)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--symmetries", type=int, choices=(1, 8), default=8)
    args = parser.parse_args()
    result = build_dataset(
        args.labels.resolve(),
        args.summary.resolve(),
        args.output.resolve(),
        symmetries=args.symmetries,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
