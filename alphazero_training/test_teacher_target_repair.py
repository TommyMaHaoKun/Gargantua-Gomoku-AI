import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from alphazero_training.rapfi_adapter import RapfiAdapter
from alphazero_training.rapfi_distill import sha256_file
from alphazero_training.round8_policy_dataset import convert
from alphazero_training.round8_teacher_pilot import _authenticate_row


class TargetRepairTests(unittest.TestCase):
    def test_numeric_mate_and_unknown_scores_remain_distinct(self):
        for raw, kind, distance, numeric in [("-M4", "mate_loss", 4, None), ("+M7", "mate_win", 7, None), ("M3", "mate_win", 3, None), ("-450", "numeric", None, -450), ("unavailable", "unknown", None, None)]:
            with self.subTest(raw=raw):
                result=RapfiAdapter._pv_from_fields({"PV":"0","BESTLINE":"10,9","EVAL":raw})
                self.assertEqual(result.raw_evaluation,raw)
                self.assertEqual(result.evaluation_kind,kind)
                self.assertEqual(result.mate_distance,distance)
                self.assertEqual(result.evaluation,numeric)

    def test_recover_only_independently_verified_immediate_blocks(self):
        history=[[6,9,1],[5,9,2],[7,9,1],[0,0,2],[8,9,1],[0,1,2],[9,9,1]]
        rows=[]
        for i,move in enumerate(([10,9],[10,9],[11,9])):
            rows.append(_authenticate_row({"position_id":str(i),"player":2,"history":history,"category":"loss_disagreement",
                "source":{"kind":"rapfi_match_report","report_sha256":"b"*64,"pair_index":i},
                "analysis":{"best_move":move,"completed_depth":None,"lines":[]}}))
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);labels=folder/'labels.jsonl';summary=folder/'summary.json';output=folder/'recovered.npz'
            labels.write_text('\n'.join(json.dumps(row) for row in rows))
            summary.write_text(json.dumps({'labels_sha256':sha256_file(labels),'completed_positions':3}))
            result=convert(labels,summary,output,recover_forced_blocks=True)
            self.assertEqual(result['exact_immediate_blocks_recovered_by_side'],{'2':2})
            self.assertEqual(result['rejected'],{'no_complete_multipv':1})
            self.assertEqual(result['unique_d4_states'],1)
            with np.load(output) as data:
                self.assertFalse(data['value_weights'].any())
                self.assertTrue(np.all((data['policies']>0).sum(1)==1))
