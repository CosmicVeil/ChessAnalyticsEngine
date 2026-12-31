import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml-model"))

from train_timed_game_model import caught_at, player_splits, variant_frame  # noqa: E402


def _games(count=300, players=20):
    rng = np.random.default_rng(0)
    white = rng.integers(players, size=count)
    black = (white + 1 + rng.integers(players - 1, size=count)) % players
    return pd.DataFrame({"white": white, "black": black})


class TimedGameModelTests(unittest.TestCase):
    def test_player_splits_test_each_game_once_without_shared_players(self):
        games = _games()
        tested = []
        for train, test in player_splits(games):
            seen = set(games.iloc[train][["white", "black"]].to_numpy().ravel())
            held = set(games.iloc[test][["white", "black"]].to_numpy().ravel())
            assert not seen & held
            tested.extend(test)
        assert sorted(tested) == list(range(len(games)))


    def test_variants_add_or_remove_only_the_time_columns(self):
        moves = pd.DataFrame(columns=["GameID", "Cheating", "move_number", "centipawn_loss",
                                      "seconds_spent", "seconds_left"])
        assert "seconds_spent" in variant_frame(moves, "with time")
        assert list(variant_frame(moves, "without time")) == [
            "GameID", "Cheating", "move_number", "centipawn_loss"]
        assert "centipawn_loss" not in variant_frame(moves, "time only")
        with self.assertRaises(ValueError):
            variant_frame(moves, "other")


    def test_caught_at_uses_the_line_set_by_unhelped_games(self):
        labels = [0] * 20 + [1] * 2
        scores = np.array([i / 20 for i in range(20)] + [0.99, 0.5])
        assert caught_at(labels, scores, 0.05) == 0.5


if __name__ == "__main__":
    unittest.main()
