import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIRECTORY = str(REPOSITORY_ROOT / "ml-model")
if MODEL_DIRECTORY not in sys.path:
    sys.path.insert(0, MODEL_DIRECTORY)

import calibrate_consensus  # noqa: E402
from model_artifacts import save_oof_scores  # noqa: E402


choose = calibrate_consensus.choose_consensus_cutoffs


class ChooseConsensusCutoffsTests(unittest.TestCase):
    def test_zero_budget_excludes_every_human(self):
        x = [0.95, 0.6, 0.97, 0.99, 0.8]
        n = [0.99, 0.9, 0.96, 0.98, 0.7]
        labels = [0, 0, 1, 1, 1]
        cutoffs = choose(x, n, labels, target_fpr=0.0)
        flagged = (np.array(x) >= cutoffs.xgboost) & (np.array(n) >= cutoffs.nnue)
        self.assertFalse(flagged[:2].any())
        self.assertEqual(cutoffs.false_positives, 0)
        # Both remaining AI games above the human scores are caught.
        self.assertEqual(cutoffs.true_positives, 2)

    def test_the_human_needs_both_engines_to_be_flagged(self):
        # The human beats XGBoost's AI scores but not the NNUE's, so a NNUE
        # cutoff alone removes it and every AI game is still caught.
        x = [0.99, 0.9, 0.92]
        n = [0.6, 0.9, 0.92]
        cutoffs = choose(x, n, [0, 1, 1], target_fpr=0.0)
        self.assertEqual(cutoffs.true_positives, 2)
        self.assertEqual(cutoffs.false_positives, 0)
        self.assertGreater(cutoffs.nnue, 0.6)

    def test_cutoffs_never_drop_below_the_minimum(self):
        cutoffs = choose([0.1, 0.4, 0.45], [0.1, 0.4, 0.45], [0, 1, 1], target_fpr=0.5)
        self.assertGreaterEqual(cutoffs.xgboost, 0.5)
        self.assertGreaterEqual(cutoffs.nnue, 0.5)

    def test_matches_an_exhaustive_search_on_random_scores(self):
        rng = np.random.default_rng(3)
        labels = rng.random(300) < 0.4
        x = np.clip(rng.normal(0.35 + 0.5 * labels, 0.2), 0.001, 0.999)
        n = np.clip(rng.normal(0.35 + 0.5 * labels, 0.2), 0.001, 0.999)
        for target in (0.0, 0.01, 0.05):
            cutoffs = choose(x, n, labels, target)
            budget = int(np.floor(target * (~labels).sum()))
            grid = [0.5] + [float(np.nextafter(v, np.inf)) for v in np.r_[x, n] if v >= 0.5]
            best = 0
            for tx in grid:
                for tn in grid:
                    flagged = (x >= tx) & (n >= tn)
                    if (flagged & ~labels).sum() <= budget:
                        best = max(best, int((flagged & labels).sum()))
            with self.subTest(target=target):
                self.assertEqual(cutoffs.true_positives, best)
                self.assertLessEqual(cutoffs.false_positives, budget)

    def test_rejects_inputs_that_cannot_be_calibrated(self):
        with self.assertRaises(ValueError):
            choose([0.9], [0.9], [1], 0.01)
        with self.assertRaises(ValueError):
            choose([0.9, 0.1], [0.9], [1, 0], 0.01)
        with self.assertRaises(ValueError):
            choose([0.9, 0.1], [0.9, 0.1], [1, 0], 1.0)


class AlignedOofScoresTests(unittest.TestCase):
    def test_scores_are_matched_by_game_id(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            save_oof_scores("xgboost", ["b", "a"], [1, 0], [0.9, 0.2], directory)
            save_oof_scores("nnue", ["a", "b"], [0, 1], [0.3, 0.8], directory)
            x, n, labels = calibrate_consensus.aligned_oof_scores(directory)
        np.testing.assert_allclose(x, [0.2, 0.9])
        np.testing.assert_allclose(n, [0.3, 0.8])
        np.testing.assert_array_equal(labels, [0, 1])

    def test_mismatched_games_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            save_oof_scores("xgboost", ["a"], [0], [0.2], directory)
            save_oof_scores("nnue", ["b"], [0], [0.3], directory)
            with self.assertRaises(ValueError):
                calibrate_consensus.aligned_oof_scores(directory)


if __name__ == "__main__":
    unittest.main()
