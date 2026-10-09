import unittest
from .classified_tactics import classify
from .tactical_solver import FreestyleBoard


class ClassificationTests(unittest.TestCase):
    def board(self, stones):
        return FreestyleBoard.from_stones(stones).cells

    def test_win_before_defense(self):
        stones=[(x, 8, 1) for x in range(4,8)]+[(x, 12, -1) for x in range(4,8)]
        r=classify(self.board(stones),1)
        self.assertEqual(r['category'],'win_now')
        self.assertEqual(set(r['actions']),{8*19+3,8*19+8})

    def test_defense_is_not_a_win_label(self):
        stones=[(3,8,1)]+[(x,8,-1) for x in range(4,8)]
        r=classify(self.board(stones),1)
        self.assertEqual(r['category'],'block_now')
        self.assertEqual(r['actions'],[8*19+8])
        self.assertIsNone(r['value'])

    def test_open_four_cannot_be_blocked_with_one_move(self):
        r=classify(self.board([(x,8,-1) for x in range(4,8)]),1)
        self.assertFalse(r['trainable'])
        self.assertEqual(r['category'],'unavoidable_immediate_loss')

    def test_open_three_attack_and_color_swap(self):
        b=self.board([(x,8,1) for x in (7,8,9)])
        a=classify(b,1);c=classify([-v for v in b],-1)
        self.assertEqual(a,c)
        self.assertEqual(a['category'],'win_in_three')
        self.assertEqual(set(a['actions']),{8*19+6,8*19+10})

    def test_terminal_rejected(self):
        r=classify(self.board([(x,8,1) for x in range(5)]),-1)
        self.assertEqual(r['category'],'terminal_rejected')

    def test_double_three_does_not_get_unverified_training_label(self):
        b=self.board([(8,9,1),(10,9,1),(9,8,1),(9,10,1)])
        r=classify(b,1)
        self.assertFalse(r['trainable'])


if __name__ == '__main__': unittest.main()
