import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd


MODEL_DIRECTORY = str(Path(__file__).resolve().parents[1] / "ml-model")
if MODEL_DIRECTORY not in sys.path:
    sys.path.insert(0, MODEL_DIRECTORY)

import check_side_blend as check  # noqa: E402
from calibrate_side_blend import strict_cutoff  # noqa: E402
from side_blend import SideBlend  # noqa: E402


def game(number, white, black, extra=""):
    return "Clean", number, f'[White "{white}"]\n[Black "{black}"]\n{extra}\n1. e4 e5 1-0\n'


class SelectionTests(unittest.TestCase):
    def test_only_new_players_of_standard_games_without_bots_are_scored(self):
        found = {"White": "Ann", "Black": "Bob"}
        self.assertEqual(check.new_sides(found, {"ann"}), [False])
        self.assertEqual(check.new_sides(found, set()), [True, False])
        self.assertEqual(check.new_sides(found, {"ann", "bob"}), [])
        self.assertEqual(check.new_sides(found | {"BlackTitle": "BOT"}, set()), [])
        self.assertEqual(check.new_sides(found | {"FEN": "8/8"}, set()), [])
        self.assertEqual(check.new_sides({"White": "Ann"}, set()), [])

    def choose(self, kind, games, avoid=frozenset(), used=frozenset(), count=100):
        with (mock.patch.object(check, "read_game_texts", return_value=games),
              mock.patch.dict(check.SOURCES, {kind: Path("unused")})):
            return check.choose(kind, set(avoid), set(used), count)

    def test_people_are_capped_and_used_games_are_skipped(self):
        games = [game(n, "Ann", "Known") for n in range(1, 6)] + [game(6, "Eve", "Known")]
        chosen = self.choose("Clean", games, {"known"}, {"Eve vs. Known #6 Clean"})
        self.assertEqual(len(chosen), check.PER_NAME)
        self.assertTrue(all(white is True for _, white in chosen))
        self.assertEqual(chosen, self.choose("Clean", games, {"known"},
                                             {"Eve vs. Known #6 Clean"}))

    def test_an_engine_game_needs_two_new_engines(self):
        games = [game(1, "E1", "Old"), game(2, "E1", "E2")]
        chosen = self.choose("Cheating", games, {"old"})
        self.assertEqual([(job[1], white) for job, white in chosen], [(2, None)])

    def test_each_side_keeps_its_random_draws(self):
        record = {"info": {"id": "g"}, "scored_white": True, "help": [[17, 0, 1], [19, 5, 0]]}
        first = check.help_table([record, {"info": {"id": "x"}, "scored_white": None}])
        self.assertEqual(first["move_number"].tolist(), [17, 19])
        self.assertTrue(first["draw"].between(0, 1).all())
        pd.testing.assert_frame_equal(first, check.help_table([record]))


class SecondBatchTests(unittest.TestCase):
    def tearDown(self):
        check.use_batch("first")

    def test_the_second_batch_has_its_own_files_and_avoids_the_first(self):
        first = check.GAMES_PATH
        check.use_batch("second")
        self.assertNotEqual(check.GAMES_PATH, first)
        records = [{"info": {"white": "ann", "black": "bob"}}, {"number": 3, "skip": "no moves"}]
        with mock.patch.object(check, "read_records", return_value=records):
            self.assertEqual(check.earlier_batch("second"), {"ann", "bob"})
            self.assertEqual(check.earlier_batch("first"), set())
        with mock.patch.object(check, "read_records", return_value=[]):
            with self.assertRaises(FileNotFoundError):
                check.earlier_batch("second")

    def test_the_strict_cutoff_flags_one_percent_and_refuses_small_samples(self):
        scores = pd.Series(np.random.default_rng(0).normal(size=5000))
        self.assertEqual((scores > strict_cutoff(scores)).sum(), 50)
        for bad in (scores[:500], scores.where(scores < 3)):
            with self.assertRaises(ValueError):
                strict_cutoff(bad)


class ScoringTests(unittest.TestCase):
    def test_the_average_needs_only_the_scaling(self):
        rng = np.random.default_rng(0)
        ordinary = pd.DataFrame({"xgboost": rng.random(2000), "nnue": rng.random(2000),
                                 "scorer_live": rng.normal(size=2000)})
        average = SideBlend.scaling(ordinary).rules(ordinary)["average"]
        self.assertAlmostEqual(np.median(average), 0, delta=0.05)
        table = check.all_methods(ordinary, SideBlend.scaling(ordinary),
                                  {"xgboost": 0.6, "nnue": 0.8})
        both = (ordinary["xgboost"] >= 0.6) & (ordinary["nnue"] >= 0.8)
        self.assertTrue(((table["consensus"] >= 0.5) == both).all())

    def test_the_nnue_step_never_loads_xgboost(self):
        code = (f"import sys; sys.path.insert(0, {MODEL_DIRECTORY!r}); import check_side_blend, "
                "train_side_nnue; sys.exit('xgboost' in sys.modules)")
        self.assertEqual(subprocess.run([sys.executable, "-c", code]).returncode, 0)


if __name__ == "__main__":
    unittest.main()
