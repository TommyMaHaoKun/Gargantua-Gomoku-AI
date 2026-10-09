import json
from pathlib import Path
import numpy as np
import tempfile
import unittest
from alphazero_training.round8_policy_dataset import convert
from alphazero_training.round8_teacher_pilot import _authenticate_row
from alphazero_training.rapfi_distill import sha256_file


def fixture(tmp_path: Path, *, tampered=False):
    records = []
    for index, pair in enumerate([4, 4, 8, 9]):
        history = [[9, 9, 1], [8, 9, 2]]
        if index == 1:
            history += [[8, 8, 1], [9, 8, 2]]
        row = {"position_id": str(index), "history": history, "player": 1,
            "category": "loss_disagreement", "source": {"kind": "rapfi_match_report", "report_sha256": "a"*64, "pair_index": pair},
            "analysis": {"best_move": [10, 9], "completed_depth": 16,
                "lines": [{"rank": 0, "move": [10, 9], "depth": 16, "win_rate": 0.75}, {"rank": 1, "move": [10, 10], "depth": 16, "win_rate": 0.25}]}}
        if index == 3:
            row["analysis"]["best_move"] = [1, 1]
        records.append(_authenticate_row(row))
    if tampered:
        records[0]["analysis"]["best_move"] = [0, 0]
    labels = tmp_path / "labels.jsonl"
    labels.write_text("\n".join(json.dumps(r) for r in records))
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"labels_sha256": sha256_file(labels), "completed_positions": len(records)}))
    return labels, summary


def check_policy_only_rejects_conflicts_and_keeps_pairs_and_d4_together(tmp_path):
    labels, summary = fixture(tmp_path)
    report = convert(labels, summary, tmp_path / "train.npz")
    assert report["retained_positions"] == 3
    assert report["rejected"]["final_move_disagrees_with_complete_block"] == 1
    assert report["groups_after_d4_union"] == 1
    with np.load(tmp_path / "train.npz") as data:
        assert len(set(data["group_id"])) == 1
        assert not data["values"].any() and not data["value_weights"].any()
        np.testing.assert_allclose(data["policies"].sum(1), 1, atol=1e-6)
        assert data["states"].shape == (24, 4, 19, 19)


class PolicyDatasetTests(unittest.TestCase):
    def test_side_balanced_sampler_is_deterministic_and_respects_pair_balance(self):
        from alphazero_training.round8_teacher_pilot import select_side_balanced
        rows=[{"position_id": f"{side}-{pair}-{i}", "player": side,
               "source": {"report_sha256": "a"*64, "pair_index": pair}}
              for side in (1,2) for pair in range(4) for i in range(5)]
        chosen=select_side_balanced(rows,16,0.75,42)
        self.assertEqual(sum(r['player']==2 for r in chosen),12)
        self.assertEqual(chosen,select_side_balanced(rows,16,0.75,42))
        self.assertEqual(len({r['position_id'] for r in chosen}),16)
        for pair in range(4):
            self.assertEqual(sum(r['player']==2 and r['source']['pair_index']==pair for r in chosen),3)
        with self.assertRaisesRegex(ValueError,'need'):
            select_side_balanced(rows,50,0.75,42)

    def test_grouping_and_filtering(self):
        with tempfile.TemporaryDirectory() as directory:
            check_policy_only_rejects_conflicts_and_keeps_pairs_and_d4_together(Path(directory))

    def test_tampering_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            labels, summary = fixture(tmp_path, tampered=True)
            with self.assertRaisesRegex(ValueError, "record hash mismatch"):
                convert(labels, summary, tmp_path / "train.npz")
