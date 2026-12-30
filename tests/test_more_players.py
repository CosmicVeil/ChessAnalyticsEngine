"""The extra development players: who may enter, and what a finished list holds."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml-model"))

import more_players as more  # noqa: E402


DAY = 86_400_000


def history(rating: int, prefix: str, count: int = 12, speed: str = "blitz") -> pd.DataFrame:
    return pd.DataFrame(
        [(f"{prefix}{i}", rating, speed, (100 - i) * DAY, False) for i in range(count)],
        columns=["id", "rating", "speed", "date", "bot"],
    )


def patch(test: unittest.TestCase, target, name: str, value) -> None:
    patcher = mock.patch.object(target, name, value)
    patcher.start()
    test.addCleanup(patcher.stop)


class MorePlayersTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        tmp_path = Path(temporary.name)
        out, final = tmp_path / "more_players", tmp_path / "final_test"
        out.mkdir()
        final.mkdir()
        (tmp_path / "players.csv").write_text("player,status\nOldOne,ok\n")
        (final / "players.csv").write_text("player,status\nfinalist,marked\n")
        patch(self, more, "DATA_DIRECTORY", tmp_path)
        patch(self, more, "OUT", out)
        patch(self, more, "excluded_names", lambda: {"me"})
        self.folders = out, final

    def test_every_other_set_is_forbidden(self):
        folders = self.folders
        out, final = folders
        reserved = out / "reserved_names.txt"
        reserved.write_text("Reserved\n")
        assert more.forbidden(final, reserved) == {"oldone", "finalist", "reserved", "me"}


    def test_look_up_skips_strong_used_banned_and_known_names(self):
        folders = self.folders
        names = ["new", "strong", "used", "banned", "known", "robot"]
        seen = pd.DataFrame(
            [(n, 2300 if n == "strong" else 1500, "blitz", 0, n == "robot") for n in names],
            columns=more.COLUMNS,
        )
        asked = []
        patch(self, more, "PAUSE_SECONDS", 0)
        patch(
            self, more, "fetch_users",
            lambda batch: asked.extend(batch) or {"new": {"id": "new", "tosViolation": True}},
        )
        more.look_up(seen, {"known": "ok"}, {"banned"}, {"used"}, 10)
        assert asked == ["new"]
        assert (folders[0] / "labels.csv").read_text() == "player,status\nnew,marked\n"


    def test_partner_jobs_are_near_in_rating_and_never_repeated(self):
        folders = self.folders
        marked = {"m1": history(1500, "a"), "m2": history(1500, "b"), "done": history(1500, "c")}
        candidates = pd.DataFrame(
            [(f"p{i}", "blitz", 1500 + 10 * i, 3) for i in range(20)] + [("far", "blitz", 1700, 3)],
            columns=["player", "speed", "rating", "games"],
        )
        jobs = more.partner_jobs(marked, {}, candidates, {"done": ["x", "y"]})
        assert set(jobs) == {f"p{i}" for i in range(6)}
        assert all(job["until"] == 100 * DAY + 1 for job in jobs.values())


    def test_freeze_keeps_complete_groups_and_refuses_banned_players(self):
        folders = self.folders
        marked = {"m1": history(1500, "a"), "m2": history(1500, "b")}
        unmarked = {"p1": history(1510, "c"), "p2": history(1490, "d"), "p3": history(1500, "e")}
        status = dict.fromkeys(marked, "marked") | dict.fromkeys(unmarked, "ok")
        good = {"m1": ["p1", "p2"], "m2": ["p3"]}
        more.freeze(marked, unmarked, good, status, set(), set())
        players = pd.read_csv(folders[0] / "players.csv")
        assert set(players["player"]) == {"m1", "p1", "p2"}
        assert len(pd.read_csv(folders[0] / "chosen_games.csv")) == 36
        with self.assertRaises(SystemExit):
            more.freeze(marked, unmarked, good, status, {"p1"}, set())


    def test_a_partner_with_two_speeds_serves_only_once(self):
        folders = self.folders
        marked = {"m1": history(1500, "a"), "m2": history(1500, "b", speed="rapid")}
        both = pd.concat([history(1500, "c"), history(1500, "d", speed="rapid")])
        good = more.assign(marked, {"p": both})
        assert good == {"m1": [], "m2": ["p"]}


    def test_partners_who_never_played_at_the_same_time_are_not_grouped(self):
        folders = self.folders
        long = history(1500, "a", count=90)
        early = history(1500, "b", count=40).assign(date=lambda g: g["date"] - 45 * DAY)
        late = history(1500, "c", count=45)
        other = history(1500, "d", count=45)
        good = more.assign({"m": long}, {"early": early, "late": late, "other": other})
        assert sorted(good["m"]) == ["late", "other"]
        assert more.assign({"m": long}, {"early": early, "late": late}) == {"m": ["late"]}


if __name__ == "__main__":
    unittest.main()
