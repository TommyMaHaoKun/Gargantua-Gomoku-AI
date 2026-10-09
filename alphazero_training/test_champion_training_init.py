import unittest
import torch
from alphazero_training.train_v3_selfplay import initial_model_state


class ChampionInitializationTests(unittest.TestCase):
    def champion(self):
        return {"format_version": 3, "v3_stage": "external_champion",
                "is_approved": True, "approval_status": "approved",
                "best_model": {"w": torch.tensor([1.0])},
                "approved_model": {"w": torch.tensor([1.0])},
                "candidate_model": {"w": torch.tensor([99.0])}}

    def test_pinned_champion_uses_approved_weights_not_candidate(self):
        source = self.champion()
        result = initial_model_state(source, source_sha256="a", approved_sha256="a")
        self.assertIs(result, source["best_model"])

    def test_champion_requires_out_of_band_matching_identity(self):
        for expected in (None, "b"):
            with self.subTest(expected=expected), self.assertRaises(ValueError):
                initial_model_state(self.champion(), source_sha256="a", approved_sha256=expected)

    def test_unapproved_or_inconsistent_champion_rejected(self):
        for change in ({"is_approved": False}, {"approval_status": "pending"},
                       {"approved_model": {"w": torch.tensor([2.0])}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                initial_model_state({**self.champion(), **change}, source_sha256="a", approved_sha256="a")

    def test_warmstart_keeps_training_weights(self):
        source = {"format_version": 3, "v3_stage": "tactical_expert_warmstart",
                  "train_model": {"w": torch.tensor([2.0])}, "best_model": {"w": torch.tensor([1.0])}}
        self.assertIs(initial_model_state(source, source_sha256="a", approved_sha256="b"), source["train_model"])

    def test_candidate_cannot_certify_itself(self):
        source = {**self.champion(), "v3_stage": "candidate_evaluation"}
        with self.assertRaises(ValueError):
            initial_model_state(source, source_sha256="a", approved_sha256="a")


if __name__ == "__main__":
    unittest.main()
