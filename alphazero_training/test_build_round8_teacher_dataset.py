from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from alphazero_training.build_round8_teacher_dataset import build_dataset
from alphazero_training.rapfi_distill import sha256_file
from alphazero_training.round8_teacher_pilot import _authenticate_row


def _write_fixture(tmp_path: Path) -> tuple[Path, Path]:
    row = _authenticate_row(
        {
            "schema_version": 1,
            "position_id": "ab" * 32,
            "history": [[9, 9, 1], [8, 9, 2]],
            "player": 1,
            "category": "loss_disagreement",
            "priority": 4.0,
            "source": {"kind": "fixture"},
            "student_move": [7, 9],
            "old_teacher_move": [10, 9],
            "analysis": {
                "requested_top_k": 2,
                "completed_depth": 16,
                "best_move": [10, 9],
                "lines": [
                    {"rank": 0, "move": [10, 9], "win_rate": 0.75},
                    {"rank": 1, "move": [10, 10], "win_rate": 0.25},
                ],
            },
        }
    )
    labels = tmp_path / "teacher_labels.jsonl"
    labels.write_text(json.dumps(row) + "\n", encoding="utf-8")
    summary = tmp_path / "summary.json"
    summary.write_text(
        json.dumps({"labels_sha256": sha256_file(labels), "completed_positions": 1}),
        encoding="utf-8",
    )
    return labels, summary


def test_builds_grouped_soft_policy_dataset(tmp_path: Path) -> None:
    labels, summary = _write_fixture(tmp_path)
    output = tmp_path / "dataset.npz"
    metadata = build_dataset(labels, summary, output, symmetries=8)

    assert metadata["samples"] == 8
    assert metadata["base_positions"] == 1
    assert metadata["category_counts"] == {"loss_disagreement": 1}
    with np.load(output) as data:
        assert data["states"].shape == (8, 4, 19, 19)
        assert data["policies"].shape == (8, 361)
        np.testing.assert_allclose(data["policies"].sum(axis=1), 1.0)
        assert np.all(data["group_id"] == 0)
        assert np.all(data["priority"] == 3.0)
        assert np.all(data["values"] == pytest.approx(0.5))
        assert np.all(data["teacher_action"] != data["mistake_action"])


def test_rejects_tampered_teacher_record(tmp_path: Path) -> None:
    labels, summary = _write_fixture(tmp_path)
    row = json.loads(labels.read_text(encoding="utf-8"))
    row["player"] = 2
    labels.write_text(json.dumps(row) + "\n", encoding="utf-8")
    summary.write_text(
        json.dumps({"labels_sha256": sha256_file(labels), "completed_positions": 1}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="record hash mismatch"):
        build_dataset(labels, summary, tmp_path / "dataset.npz")


def test_multipv_move_is_not_marked_as_hard_negative(tmp_path: Path) -> None:
    labels, summary = _write_fixture(tmp_path)
    row = json.loads(labels.read_text(encoding="utf-8"))
    row["student_move"] = [10, 10]
    row = _authenticate_row({key: value for key, value in row.items() if key != "record_sha256"})
    labels.write_text(json.dumps(row) + "\n", encoding="utf-8")
    summary.write_text(
        json.dumps({"labels_sha256": sha256_file(labels), "completed_positions": 1}),
        encoding="utf-8",
    )

    output = tmp_path / "dataset.npz"
    build_dataset(labels, summary, output, symmetries=1)
    with np.load(output) as data:
        assert data["mistake_action"].tolist() == [-1]
