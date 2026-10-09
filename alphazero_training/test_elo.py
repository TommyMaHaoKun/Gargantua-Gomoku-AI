import math
import unittest

from alphazero_training.elo import (
    BLACK,
    WHITE,
    binomial_interval,
    bootstrap_interval,
    elo_difference,
    expected_score,
    pair_scores,
    summarize,
)


def game(pair, colour, result):
    return {"pair_index": pair, "student_color": colour, "student_result": result}


class EloScaleTests(unittest.TestCase):
    def test_even_score_is_zero_and_the_scale_matches_the_textbook_values(self):
        self.assertEqual(elo_difference(0.5), 0.0)
        self.assertAlmostEqual(elo_difference(0.75), 190.8485, places=3)
        self.assertAlmostEqual(elo_difference(0.25), -190.8485, places=3)
        self.assertAlmostEqual(expected_score(400.0), 10 / 11)

    def test_score_and_difference_invert_each_other(self):
        for score in (0.01, 0.2344, 0.5, 0.6, 0.99):
            self.assertAlmostEqual(expected_score(elo_difference(score)), score)

    def test_perfect_results_are_infinite_rather_than_an_error(self):
        self.assertEqual(elo_difference(0.0), -math.inf)
        self.assertEqual(elo_difference(1.0), math.inf)
        with self.assertRaises(ValueError):
            elo_difference(1.5)


class BinomialIntervalTests(unittest.TestCase):
    def test_shutout_matches_the_closed_form_clopper_pearson_bound(self):
        low, high = binomial_interval(0, 32)
        self.assertEqual(low, 0.0)
        self.assertAlmostEqual(high, 1 - 0.025 ** (1 / 32), places=6)

    def test_interval_brackets_the_observed_rate_and_narrows_with_games(self):
        low, high = binomial_interval(15, 32)
        self.assertLess(low, 15 / 32)
        self.assertGreater(high, 15 / 32)
        wide = binomial_interval(150, 320)
        self.assertLess(wide[1] - wide[0], high - low)

    def test_counts_outside_the_sample_are_rejected(self):
        with self.assertRaises(ValueError):
            binomial_interval(5, 4)


class PairingTests(unittest.TestCase):
    def test_only_complete_colour_swapped_pairs_are_scored(self):
        games = [game(0, BLACK, 1.0), game(0, WHITE, 0.0),
                 game(1, BLACK, 1.0), game(1, WHITE, 1.0),
                 game(2, BLACK, 1.0)]
        self.assertEqual(pair_scores(games), [0.5, 1.0])

    def test_unscored_games_are_ignored(self):
        games = [game(0, BLACK, 1.0), game(0, WHITE, None)]
        self.assertEqual(pair_scores(games), [])


class SummaryTests(unittest.TestCase):
    def test_colour_split_reports_a_bound_when_one_colour_is_shut_out(self):
        games = []
        for pair in range(16):
            games.append(game(pair, BLACK, 1.0 if pair < 8 else 0.0))
            games.append(game(pair, WHITE, 0.0))
        report = summarize(games, resamples=2000)
        self.assertEqual(report["games"], 32)
        self.assertEqual(report["complete_pairs"], 16)
        self.assertAlmostEqual(report["score"], 0.25)
        self.assertAlmostEqual(report["elo"], elo_difference(0.25))
        self.assertEqual(report["white"]["elo"], -math.inf)
        self.assertLess(report["white"]["elo_interval"][1], 0.0)
        self.assertTrue(math.isfinite(report["black"]["elo"]))

    def test_interval_brackets_the_point_estimate_and_is_seed_stable(self):
        games = []
        for pair in range(64):
            games.append(game(pair, BLACK, 1.0 if pair % 2 else 0.0))
            games.append(game(pair, WHITE, 1.0 if pair % 4 == 0 else 0.0))
        first = summarize(games, resamples=4000, seed=7)
        second = summarize(games, resamples=4000, seed=7)
        self.assertEqual(first["elo_interval"], second["elo_interval"])
        low, high = first["elo_interval"]
        self.assertLess(low, first["elo"])
        self.assertGreater(high, first["elo"])

    def test_anchoring_shifts_the_difference_onto_an_opponent_rating(self):
        games = [game(pair, colour, 1.0 if colour == BLACK else 0.0)
                 for pair in range(8) for colour in (BLACK, WHITE)]
        report = summarize(games, resamples=1000, opponent_elo=3000.0)
        self.assertAlmostEqual(report["anchored_elo"], 3000.0)
        self.assertEqual(len(report["anchored_elo_interval"]), 2)

    def test_bootstrap_needs_observations(self):
        with self.assertRaises(ValueError):
            bootstrap_interval([])
        with self.assertRaises(ValueError):
            summarize([])


if __name__ == "__main__":
    unittest.main()
