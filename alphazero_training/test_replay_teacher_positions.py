import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from .train_alphazero import GomokuGame
from .replay_teacher_positions import reconstruct, load_candidates
from .round8_teacher_pilot import canonical_sha256, select_positions


class ReplayPrefixTests(unittest.TestCase):
    def states(self):
        g=GomokuGame();rows=[g.encode()]
        for a in (180,181,161,162,142,143,123,124):
            g.play(a);rows.append(g.encode())
        return np.asarray(rows)

    def records(self):
        return reconstruct(self.states(),iteration=3,chunk_sha256='b'*64,checkpoint_sha256='a'*64,min_plies=2,max_plies=7)

    def test_reconstructs_actual_prefix_and_side_without_teacher_labels(self):
        rows,n=self.records();self.assertEqual(n,1);self.assertEqual(len(rows),6)
        self.assertEqual(rows[0]['history'],[[9,9,1],[10,9,2]])
        self.assertEqual(rows[1]['player'],2)
        self.assertTrue(all(r['student_move'] is None and r['old_teacher_move'] is None for r in rows))
        self.assertEqual({r['source']['game_id'] for r in rows},{3000000})

    def test_corrupt_transition_fails(self):
        states=self.states();states[3,2].fill(0);states[3,2,0,0]=1
        with self.assertRaisesRegex(ValueError,'mismatch'):
            reconstruct(states,iteration=1,chunk_sha256='b'*64,checkpoint_sha256='a'*64)

    def test_authenticated_archive_and_collector_integration(self):
        rows,_=self.records()
        for r in rows:r['source']['split_group_id']=3000000
        payload={'kind':'selfplay_replay_position_prefixes','complete':True,'checkpoint_sha256':'a'*64,'unique_d4_positions':len(rows),'positions':rows}
        payload['payload_sha256']=canonical_sha256(payload)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'prefixes.json';p.write_text(json.dumps(payload))
            self.assertEqual(load_candidates(p),rows)
            selected=select_positions([],[],count=4,seed=17,white_fraction=.5,replay_positions=[p])
            self.assertEqual(sum(r['player']==2 for r in selected),2)
            payload['positions'][0]['history'][0][0]=0;p.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError,'hash'):
                load_candidates(p)

    def test_replay_teacher_conversion_preserves_original_game_and_perspective(self):
        import hashlib
        from .round8_teacher_pilot import _authenticate_row
        from .round8_policy_dataset import convert
        rows,_=self.records()
        for row in rows:
            row['source']['split_group_id']=3000000
            row['analysis']={'best_move':[0,0],'completed_depth':16,'lines':[
                {'rank':0,'move':[0,0],'depth':16,'win_rate':.75},
                {'rank':1,'move':[1,0],'depth':16,'win_rate':.25}]}
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);labels=p/'labels.jsonl';labels.write_text('\n'.join(json.dumps(_authenticate_row(r)) for r in rows))
            summary=p/'summary.json';summary.write_text(json.dumps({'labels_sha256':hashlib.sha256(labels.read_bytes()).hexdigest(),'completed_positions':len(rows)}))
            report=convert(labels,summary,p/'data.npz')
            self.assertEqual(report['retained_positions'],6)
            self.assertEqual(report['original_replay_games'],1)
            self.assertEqual(report['original_pairs'],0)
            self.assertEqual(report['groups_after_d4_union'],1)


if __name__=='__main__':unittest.main()
