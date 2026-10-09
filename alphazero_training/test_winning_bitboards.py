"""Compare fast immediate wins with an independent directional rule oracle."""
import itertools
import random
import unittest
from .tactical_solver import FreestyleBoard


class WinningBitboardsTests(unittest.TestCase):
    def compare(self, board):
        for player in (1, -1):
            expected = tuple(a for a in board.legal_actions() if board.would_win(a, player))
            self.assertEqual(board.winning_actions(player), expected, (board, player))

    def test_exhaustive_small_boards(self):
        for cells in itertools.product((0, 1, -1), repeat=4):
            self.compare(FreestyleBoard(cells, 2, 2))

    def test_seeded_sparse_dense_and_impossible_lengths(self):
        rng = random.Random(2026091532)
        for size, length in ((1, 2), (5, 2), (5, 3), (5, 5), (5, 6), (9, 5), (15, 5), (19, 5), (19, 7)):
            for density in (0.0, 0.10, 0.35, 0.7, 1.0):
                for _ in range(20):
                    cells = tuple(rng.choice((1, -1)) if rng.random() < density else 0 for _ in range(size * size))
                    self.compare(FreestyleBoard(cells, size, length))

    def test_all_gap_offsets_directions_and_board_edges(self):
        for dx, dy in ((1, 0), (0, 1), (1, 1), (-1, 1)):
            for x, y in ((0, 0), (4, 0), (0, 14), (14, 14), (18, 0)):
                points = [(x + i * dx, y + i * dy) for i in range(5)]
                if any(not (0 <= a < 19 and 0 <= b < 19) for a, b in points):
                    continue
                for gap in range(5):
                    self.compare(FreestyleBoard.from_stones((a, b, 1) for i, (a, b) in enumerate(points) if i != gap))
        # Four flattened adjacent bits across a row boundary are not a line.
        self.compare(FreestyleBoard.from_stones(((17, 0, 1), (18, 0, 1), (0, 1, 1), (1, 1, 1))))


if __name__ == "__main__":
    unittest.main()
