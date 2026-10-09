import copy
import unittest
from .tactical_solver import FreestyleBoard
from .tactical_certificates import motifs, prove_five, verify_certificate


class CertificateTests(unittest.TestCase):
    def double_three(self):
        return FreestyleBoard.from_stones([(8,9,1),(10,9,1),(9,8,1),(9,10,1)])

    def test_double_three_all_defenses_verified(self):
        b=self.double_three();a=9*19+9
        self.assertIn('double_three_shape',motifs(b,a,1))
        c=prove_five(b,a,1)
        self.assertIsNotNone(c)
        self.assertTrue(verify_certificate(b,c))

    def test_missing_defense_rejected(self):
        b=self.double_three();c=prove_five(b,9*19+9,1)
        c['branches'].pop()
        with self.assertRaises(AssertionError):verify_certificate(b,c)

    def test_counterwin_invalidates_shape(self):
        b=FreestyleBoard.from_stones([(8,9,1),(10,9,1),(9,8,1),(9,10,1)]+[(x,2,-1) for x in range(3,7)])
        self.assertIn('double_three_shape',motifs(b,9*19+9,1))
        self.assertIsNone(prove_five(b,9*19+9,1))

    def test_empty_board_is_unknown(self):
        self.assertIsNone(prove_five(FreestyleBoard((0,)*361),180,1))


if __name__=='__main__':unittest.main()
