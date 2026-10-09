from __future__ import annotations

import json
from pathlib import Path

import pytest

from alphazero_training.round8_teacher_pilot import (
    _authenticate_row,
    _focus_candidates,
    _load_shard,
    _report_candidates,
    select_positions,
)


def _write_games_report(path: Path) -> Path:
    games = []
    for index in range(4):
        games.append(
            {
                "pair_index": index,
                "student_result": -1 if index < 2 else 1,
                "student_color": 1,
                "winner": 2 if index < 2 else 1,
                "error": None,
                "record_sha256": f"record-{index}",
                "moves": [
                    {
                        "ply": 0,
                        "x": index,
                        "y": 0,
                        "player": 1,
                        "source": "opening",
                    },
                    {
                        "ply": 1,
                        "x": index,
                        "y": 1,
                        "player": 2,
                        "source": "opening",
                    },
                    {
                        "ply": 2,
                        "x": index,
                        "y": 2,
                        "player": 1,
                        "source": "student",
                        "teacher_x": index + 1,
                        "teacher_y": 2,
                        "student_disagreed": True,
                        "decision_reason": "mcts",
                    },
                ],
            }
        )
    path.write_text(
        json.dumps(
            {
                "complete": True,
                "report_sha256": "inner-report-sha",
                "games": games,
            }
        ),
        encoding="utf-8",
    )
    return path


def _write_focus_report(path: Path) -> Path:
    path.write_text(
        json.dumps(
            {
                "report_sha256": "focus-inner-sha",
                "branch": {
                    "task": {
                        "history_before": [
                            [9, 9, 1],
                            [8, 9, 2],
                            [10, 8, 1],
                        ],
                        "player": 2,
                        "teacher_x": 9,
                        "teacher_y": 8,
                        "mistake_x": 7,
                        "mistake_y": 10,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    return path


def test_report_extraction_prioritizes_loss_disagreement(tmp_path: Path) -> None:
    rows = _report_candidates(_write_games_report(tmp_path / "games.json"))
    assert len(rows) == 4
    assert rows[0]["category"] == "loss_disagreement"
    assert rows[0]["history"] == [[0, 0, 1], [0, 1, 2]]
    assert rows[0]["player"] == 1
    assert rows[0]["student_move"] == [0, 2]
    assert rows[0]["old_teacher_move"] == [1, 2]


def test_report_extraction_accepts_zero_one_result_encoding(tmp_path: Path) -> None:
    report = _write_games_report(tmp_path / "games.json")
    payload = json.loads(report.read_text(encoding="utf-8"))
    payload["games"][0]["student_result"] = 0.0
    report.write_text(json.dumps(payload), encoding="utf-8")

    rows = _report_candidates(report)

    assert rows[0]["category"] == "loss_disagreement"
    assert rows[0]["source"]["student_lost"] is True
    assert rows[0]["source"]["winner"] == 2
    assert rows[0]["source"]["student_color"] == 1


def test_selection_keeps_all_focus_symmetries_and_is_deterministic(tmp_path: Path) -> None:
    games = _write_games_report(tmp_path / "games.json")
    focus = _write_focus_report(tmp_path / "focus.json")
    assert len(_focus_candidates(focus)) == 8

    first = select_positions([games], [focus], count=10, seed=123)
    second = select_positions([games], [focus], count=10, seed=123)
    assert first == second
    assert len(first) == 10
    assert sum(row["category"] == "focus" for row in first) == 8
    assert len({row["position_id"] for row in first}) == 10


def test_authenticated_shard_detects_tampering(tmp_path: Path) -> None:
    row = _authenticate_row(
        {
            "position_id": "ab" * 32,
            "history": [],
            "player": 1,
            "analysis": {"best_move": [9, 9], "lines": []},
        }
    )
    shard = tmp_path / "shard.json"
    shard.write_text(json.dumps(row), encoding="utf-8")
    assert _load_shard(shard, "ab" * 32)["record_sha256"] == row["record_sha256"]

    changed = dict(row)
    changed["player"] = 2
    shard.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        _load_shard(shard, "ab" * 32)
