import sys
import unittest
from pathlib import Path

import pandas as pd


MODEL_DIRECTORY = str(Path(__file__).resolve().parents[1] / "ml-model")
if MODEL_DIRECTORY not in sys.path:
    sys.path.insert(0, MODEL_DIRECTORY)

from fetch_player_labels import account_status, human_players  # noqa: E402


class FetchPlayerLabelsTests(unittest.TestCase):
    def test_only_lichess_usernames_from_human_games(self):
        game_ids = pd.Series(
            [
                "Ann vs. Bob #1 Clean",
                "Bob vs. Carlsen, Magnus #2 Clean",
                "Houdini vs. Komodo #1 Cheating",
            ]
        )
        self.assertEqual(human_players(game_ids), ["Ann", "Bob"])

    def test_account_status(self):
        self.assertEqual(account_status(None), "missing")
        self.assertEqual(account_status({"id": "a"}), "ok")
        self.assertEqual(account_status({"id": "a", "disabled": True}), "closed")
        # A mark matters more than the account also being closed.
        self.assertEqual(
            account_status({"id": "a", "disabled": True, "tosViolation": True}), "marked"
        )


if __name__ == "__main__":
    unittest.main()
