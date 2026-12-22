import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIRECTORY = str(REPOSITORY_ROOT / "ml-model")
if MODEL_DIRECTORY not in sys.path:
    sys.path.insert(0, MODEL_DIRECTORY)

from evaluate_player_model import flag_at_fpr, simulate_cheating  # noqa: E402
from player_history import (  # noqa: E402
    OPENING_PLIES,
    player_features,
    player_game_rows,
    split_player_names,
)


def game(game_id, white_loss, black_loss, plies=60):
    """A game where each side loses a fixed amount on every move."""
    numbers = np.arange(1, plies + 1)
    white = numbers % 2 == 1
    return pd.DataFrame(
        {
            "GameID": game_id,
            "move_number": numbers,
            "centipawn_loss": np.where(white, white_loss, black_loss),
            "best_move_match": np.where(white, 1, 0),
            "rating_diff": np.where(white, 50, -50),
            "evaluation": 0,
        }
    )


def scores(*game_ids, value=0.1):
    return pd.DataFrame({"xgboost": value, "nnue": value}, index=list(game_ids))


class PlayerGameRowsTests(unittest.TestCase):
    def test_each_side_gets_its_own_accuracy(self):
        rows = player_game_rows(
            game("Ann vs. Bob #1 Clean", 5, 40), scores("Ann vs. Bob #1 Clean")
        ).set_index("player")
        self.assertEqual(rows.loc["Ann", "loss"], 5)
        self.assertEqual(rows.loc["Ann", "loss_opponent"], 40)
        self.assertEqual(rows.loc["Ann", "match"], 1)
        self.assertEqual(rows.loc["Ann", "rating_gap"], 50)
        self.assertEqual(rows.loc["Bob", "loss"], 40)
        self.assertEqual(rows.loc["Bob", "rating_gap"], -50)

    def test_opening_moves_are_ignored(self):
        moves = game("Ann vs. Bob #1 Clean", 5, 40)
        moves.loc[moves["move_number"] <= OPENING_PLIES, "centipawn_loss"] = 900
        rows = player_game_rows(moves, scores("Ann vs. Bob #1 Clean"))
        self.assertEqual(sorted(rows["loss"]), [5, 40])

    def test_short_games_are_dropped(self):
        moves = game("Ann vs. Bob #1 Clean", 5, 40, plies=OPENING_PLIES + 10)
        self.assertTrue(player_game_rows(moves, scores("Ann vs. Bob #1 Clean")).empty)

    def test_unreadable_game_id_is_an_error(self):
        with self.assertRaises(ValueError):
            split_player_names(pd.Series(["no names here"]))


class PlayerFeaturesTests(unittest.TestCase):
    def rows(self, count):
        ids = [f"Ann vs. Foe{n} #{n} Clean" for n in range(count)]
        moves = pd.concat([game(game_id, 5, 40) for game_id in ids])
        return player_game_rows(moves, scores(*ids, value=0.9))

    def test_a_history_is_combined_across_games(self):
        features = player_features(self.rows(5), min_games=5)
        self.assertEqual(features.index.tolist(), ["Ann"])
        self.assertEqual(features.loc["Ann", "games"], 5)
        self.assertEqual(features.loc["Ann", "flagged_share"], 1)
        self.assertEqual(features.loc["Ann", "loss_edge_mean"], 35)

    def test_players_with_too_few_games_get_no_verdict(self):
        self.assertTrue(player_features(self.rows(4), min_games=5).empty)

    def test_missing_scores_are_an_error(self):
        rows = self.rows(5)
        rows.loc[0, "nnue"] = np.nan
        with self.assertRaises(ValueError):
            player_features(rows)


class SimulationTests(unittest.TestCase):
    def simulate(self, move_share):
        human = game("Ann vs. Bob #1 Clean", 50, 60)
        engine = game("E1 vs. E2 #1 Cheating", 1, 1, plies=200)
        cheats = pd.DataFrame(
            {"white": [False], "move_share": [move_share]}, index=["Ann vs. Bob #1 Clean"]
        )
        rng = np.random.default_rng(0)
        return human, simulate_cheating(human, cheats, engine, rng)

    def test_only_the_cheaters_moves_after_the_opening_change(self):
        human, result = self.simulate(1.0)
        changed = result["centipawn_loss"] != human["centipawn_loss"]
        expected = (human["move_number"] % 2 == 0) & (human["move_number"] > OPENING_PLIES)
        pd.testing.assert_series_equal(changed, expected, check_names=False)

    def test_zero_share_changes_nothing(self):
        human, result = self.simulate(0.0)
        pd.testing.assert_frame_equal(result, human)


class FlagAtFprTests(unittest.TestCase):
    def test_never_flags_more_humans_than_allowed(self):
        labels = np.array([0] * 100 + [1] * 2)
        values = np.concatenate([np.arange(100), [98.5, 200]])
        flagged, fpr = flag_at_fpr(values, labels, 0.01)
        self.assertEqual(fpr, 0.01)
        self.assertEqual(flagged[labels == 1].tolist(), [True, True])


if __name__ == "__main__":
    unittest.main()
