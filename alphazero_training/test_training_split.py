from types import SimpleNamespace
import unittest
import numpy as np
from alphazero_training.training_split import regroup_pools, canonical_state


class SplitTests(unittest.TestCase):
    def test_joint_split_keeps_games_and_cross_source_d4_together(self):
        states=[]
        for count in range(1, 13):
            state=np.zeros((4,19,19), dtype=np.uint8)
            state[0,3,1:count+1]=1
            states.append(state)
        # Two original positions in group zero; alias of its second row in source two.
        a=SimpleNamespace(states=np.asarray(states), group_ids=np.asarray([0,0]+list(range(2,12))), priority=np.ones(12))
        b=SimpleNamespace(states=np.asarray([np.rot90(states[1],axes=(1,2)),states[8],states[9]]), group_ids=np.asarray([20,21,22]), priority=np.ones(3))
        report=regroup_pools([a,b],42,0.2)
        self.assertEqual(a.group_ids[0], a.group_ids[1])
        self.assertEqual(a.group_ids[1], b.group_ids[0])
        train={canonical_state(p.states[i]) for p in [a,b] for i in p.training_indices}
        val={canonical_state(p.states[i]) for p in [a,b] for i in p.validation_indices}
        self.assertFalse(train & val)
        self.assertEqual(report['train_validation_d4_overlap'],0)
        for pool in [a,b]:
            self.assertGreater(len(pool.training_indices),0)
            self.assertAlmostEqual(float(pool.training_probabilities.sum()),1)
