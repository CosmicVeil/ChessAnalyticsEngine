import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml-model"))

import fetch_player_games  # noqa: E402
import final_test_players as final  # noqa: E402
import lichess_api  # noqa: E402


START = 1596326400000  # 2020-08-02 00:00 UTC, in milliseconds.
NAMES = ["cheat", "fair1", "fair2", "fair3", "old"]


def dump_text() -> str:
    games = []
    for name in NAMES:
        for number in range(2):
            games.append(
                f'[Event "Rated Blitz game"]\n[White "{name}"]\n[Black "anon{name}{number}"]\n'
                '[Date "2020.08.02"]\n[WhiteElo "1800"]\n[BlackElo "1800"]\n'
                '[TimeControl "300+0"]\n\n1. e4 e5 *\n\n')
    return "".join(games)


def fake_history(name: str, overrides: dict) -> list[dict]:
    return [
        {
            "id": f"{name}{number}",
            "variant": "standard",
            "moves": "e4 e5",
            "speed": "blitz",
            "createdAt": START + number * 3600 * 1000,
            "players": {
                "white": {"user": {"id": name}, "rating": 1800},
                "black": {"user": {"id": "someone"}, "rating": 1800},
            },
        }
        for number in range(20)
    ]


class FinalTestPlayersTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tmp_path = Path(temporary.name)

    def patch(self, target, name: str, value) -> None:
        patcher = mock.patch.object(target, name, value)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_used_names_come_from_every_kind_of_file(self):
        tmp_path = self.tmp_path
        data = tmp_path / "ml-model" / "player_data"
        data.mkdir(parents=True)
        (data / "player_labels.csv").write_text("player,status\nAlice,ok\n")
        (data / "fetches.jsonl").write_text('{"player": "Bob", "games": []}\n{"play')
        (data / "explored_players.txt").write_text("carol\n")
        (tmp_path / "ml-model" / "chess_dataset.csv").write_text(
            "GameID\nDan vs. Eve #1 Clean\n")
        (tmp_path / "data").mkdir()
        (tmp_path / "data" / "sample.pgn").write_text('[White "Frank"]\n')
        self.patch(final, "DATA", data / "final_test")
        self.patch(final, "USED_PATH", data / "final_test" / "used_names.txt")

        final.collect_used([tmp_path])

        assert final.USED_PATH.read_text().split() == [
            "alice", "bob", "carol", "dan", "eve", "frank"]


    def test_collect_freezes_new_matched_players(self):
        tmp_path = self.tmp_path
        for name in ("USED_PATH", "STATUS_PATH", "GAMES_PATH", "FETCHES_PATH",
                     "PLAYERS_PATH", "CHOSEN_PATH"):
            self.patch(final, name, tmp_path / name.lower())
        self.patch(lichess_api, "EXCLUDED_PATH", tmp_path / "excluded.txt")
        self.patch(fetch_player_games, "excluded_names", lambda: set())
        (tmp_path / "excluded.txt").write_text("")
        final.USED_PATH.write_text("old\n")
        (tmp_path / "dump.pgn").write_text(dump_text())
        asked = []

        def fetch_users(names):
            asked.extend(names)
            return {name: {"tosViolation": name == "cheat"} for name in names}

        final.collect(tmp_path / "dump.pgn", 100, 10, fetch_users=fetch_users,
                      history=fake_history, pause=0)

        players = pd.read_csv(final.PLAYERS_PATH)
        assert "old" not in asked
        assert list(players["status"]) == ["marked", "ok", "ok"]
        assert set(players["player"]) <= {"cheat", "fair1", "fair2", "fair3"}
        assert pd.read_csv(final.CHOSEN_PATH).groupby("player").size().nunique() == 1


    def test_collect_fills_a_rating_band_from_a_sightings_table(self):
        tmp_path = self.tmp_path
        for name in ("USED_PATH", "STATUS_PATH", "GAMES_PATH", "FETCHES_PATH",
                     "PLAYERS_PATH", "CHOSEN_PATH"):
            self.patch(final, name, tmp_path / name.lower())
        self.patch(lichess_api, "EXCLUDED_PATH", tmp_path / "excluded.txt")
        self.patch(fetch_player_games, "excluded_names", lambda: set())
        (tmp_path / "excluded.txt").write_text("")
        final.USED_PATH.write_text("old\n")
        (tmp_path / "first.csv").write_text("player\nfair3\n")
        (tmp_path / "seen.tsv").write_text("".join(
            f"{name}\t1800\tblitz\t2020.08.02\t0\n" for name in NAMES for _ in range(2)))

        final.collect(
            tmp_path / "unused.pgn", 0, 0,
            fetch_users=lambda names: {n: {"tosViolation": n == "cheat"} for n in names},
            history=fake_history, pause=0, quota=final.parse_quota("2200:5,1700:1"),
            exclude=[tmp_path / "first.csv"], sightings=tmp_path / "seen.tsv")

        players = pd.read_csv(final.PLAYERS_PATH)
        assert sorted(players["player"]) == ["cheat", "fair1", "fair2"]


if __name__ == "__main__":
    unittest.main()
