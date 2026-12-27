import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd


MODEL_DIRECTORY = str(Path(__file__).resolve().parents[1] / "ml-model")
if MODEL_DIRECTORY not in sys.path:
    sys.path.insert(0, MODEL_DIRECTORY)

import side_features  # noqa: E402
import side_training  # noqa: E402
from side_examples import (  # noqa: E402
    CONTEXT,
    KIND_WEIGHTS,
    OUTCOME,
    UNUSED_COLUMNS,
    SideExamples,
    assisted,
    dataset_sides,
    fingerprints,
    training_rows,
    training_weights,
)
from side_features import QUALITIES, ExpectedPlay, side_inputs  # noqa: E402
from side_moves import side_moves  # noqa: E402


def random_moves(sides, per_side=20, seed=0, best=0.4):
    """Moves of ``sides`` sides whose quality does not depend on the position."""
    rng = np.random.default_rng(seed)
    count = sides * per_side
    limits = {"move_number": (17, 120), "lead": (-1000, 1000), "legal_moves": (2, 45),
              "major_pieces": (0, 4), "minor_pieces": (0, 5), "opponent_loss": (0, 400),
              "opponent_capture": (0, 6)}
    moves = pd.DataFrame({name: rng.integers(*limits[name], count) for name in CONTEXT})
    is_best = rng.random(count) < best
    return moves.assign(
        side=np.repeat(np.arange(sides), per_side), best_move_match=is_best.astype(int),
        centipawn_loss=np.where(is_best, 0, rng.integers(0, 250, count)),
    )


def uniform_play():
    """A person who plays every quality equally often in every position."""
    columns = side_features._design(random_moves(1)).shape[1]
    return ExpectedPlay(np.zeros((columns, QUALITIES), "float32"), np.zeros(QUALITIES, "float32"))


def side_table(rows):
    columns = ["source", "id", "white", "person", "kind", "rating", "fold", "held_out"]
    table = pd.DataFrame(rows, columns=columns)
    return table.assign(group=table["person"], edge=0)


class SplitTests(unittest.TestCase):
    def games(self):
        return pd.DataFrame({
            "id": ["Ann vs. Bob #1 Clean", "Cat vs. Dan #2 Clean", "E1 vs. E2 #1 Cheating",
                   "Ann vs. Eve #3 Clean"],
            "engine": [False, False, True, False], "held_out": [False, True, False, False],
        })

    def test_both_sides_of_a_game_share_their_split(self):
        sides = dataset_sides(self.games(), {"ann": "7"}, set())
        self.assertEqual(sides.groupby("id").size().tolist(), [2] * 4)
        for column in ("fold", "held_out", "kind"):
            self.assertTrue((sides.groupby("id")[column].nunique() == 1).all())
        of_ann = sides[sides["group"] == "7"]
        self.assertEqual(of_ann["id"].nunique(), 2)
        self.assertEqual(of_ann["fold"].nunique(), 1)

    def test_games_with_a_locked_player_are_left_out_whole(self):
        sides = dataset_sides(self.games(), {}, {"eve", "e1"})
        # "e1" is an engine's name here, so its game stays.
        self.assertEqual(sorted(sides["id"].unique()), sorted(self.games()["id"][:3]))

    def test_a_tested_person_never_trains_the_same_fold(self):
        sides = side_table([
            ("bot", "g1", True, "bot-a", "bot", 2800, 0, False),
            ("bot", "g1", False, "pat", "opponent", 1900, 0, False),
            ("bot", "g2", True, "bot-b", "bot", 2800, 1, False),
            ("bot", "g2", False, "pat", "opponent", 1900, 1, False),
            ("bot", "g3", True, "bot-c", "bot", 2800, 1, False),
            ("bot", "g3", False, "sam", "opponent", 1900, 1, False),
            ("bot", "g4", True, "bot-d", "bot", 1500, 2, False),
            ("dataset", "g5", True, "x", "human", np.nan, 0, True),
        ])
        # g2 is out because pat is tested in fold 0; the weak bot and the
        # held-out game are never used.
        self.assertEqual(training_rows(sides, 0).tolist(), [4, 5])
        self.assertEqual(training_rows(sides, None).tolist(), [0, 1, 2, 3, 4, 5])

    def test_every_class_and_source_keeps_its_share_of_the_weight(self):
        rows = [("dataset", f"e{n}", True, f"e{n}", "engine", 0, 0, False) for n in range(90)]
        rows += [("dataset", f"h{n}", True, f"h{n}", "human", 0, 0, False) for n in range(30)]
        rows += [("bot", f"b{n}", True, "big" if n < 9 else "small", "bot", 2800, 0, False)
                 for n in range(10)]
        sides = side_table(rows)
        weights = pd.Series(training_weights(sides))
        self.assertAlmostEqual(weights.mean(), 1)
        by_kind = weights.groupby(sides["kind"]).sum()
        self.assertAlmostEqual(by_kind["bot"] / by_kind["engine"],
                               KIND_WEIGHTS["bot"] / KIND_WEIGHTS["engine"])
        self.assertAlmostEqual(by_kind["human"], by_kind["engine"] + by_kind["bot"])
        by_bot = weights.groupby(sides["person"]).sum()
        self.assertAlmostEqual(by_bot["big"] / by_bot["small"], 3)

    def test_the_same_moves_have_the_same_fingerprint(self):
        moves = pd.DataFrame({"complexity_score": [20, 21, 20, 21, 20],
                              "material_balance": [0, 1, 0, 1, 0]})
        first, second, third = fingerprints([2, 2, 1], moves)
        self.assertEqual(first, second)
        self.assertNotEqual(first, third)


class OneSideTests(unittest.TestCase):
    def game(self):
        rng = np.random.default_rng(3)
        plies = 80
        return pd.DataFrame({
            "id": "g", "move_number": np.arange(1, plies + 1),
            "evaluation": rng.integers(-200, 200, plies),
            "complexity_score": rng.integers(5, 40, plies), "num_major_pieces": 3,
            "num_minor_pieces": 2, "centipawn_loss": rng.integers(0, 200, plies),
            "material_swings": 0, "best_move_match": rng.integers(0, 2, plies),
            "rating_diff": 300, **UNUSED_COLUMNS,
        })

    def inputs(self, moves):
        sides = pd.DataFrame({"id": ["g", "g"], "white": [True, False], "rating": np.nan})
        own = side_moves(sides, pd.DataFrame({"id": ["g"], "initial": 0}), moves)
        return side_inputs(uniform_play(), own, 2)

    def test_whites_best_moves_change_whites_inputs_and_not_blacks(self):
        moves, white = self.game(), np.arange(80) % 2 == 0
        before = self.inputs(moves)
        after = self.inputs(moves.assign(
            best_move_match=np.where(white, 1, moves["best_move_match"])))
        self.assertFalse(np.allclose(before.accumulator[0], after.accumulator[0]))
        np.testing.assert_array_equal(before.accumulator[1], after.accumulator[1])
        np.testing.assert_array_equal(before.summary.iloc[1], after.summary.iloc[1])

    def test_the_rating_gap_and_the_final_evaluation_are_not_inputs(self):
        moves = self.game()
        changed = moves.assign(rating_diff=-900)
        # The last move's evaluation is only known after it was played.
        changed.loc[79, "evaluation"] = 1000
        before, after = self.inputs(moves), self.inputs(changed)
        np.testing.assert_array_equal(before.accumulator, after.accumulator)
        np.testing.assert_array_equal(before.summary, after.summary)
        self.assertFalse({"rating", "rating_diff", "plies"} & set(CONTEXT))


class FeatureTests(unittest.TestCase):
    def test_ordinary_play_averages_to_zero_in_short_and_long_games(self):
        people = random_moves(3000)
        expected = ExpectedPlay.fit(people, np.ones(len(people)))
        for per_side in (12, 60):
            sides = 1500
            inputs = side_inputs(expected, random_moves(sides, per_side, seed=1), sides)
            spread = inputs.accumulator.std(axis=0) / np.sqrt(sides)
            distance = np.abs(inputs.accumulator.mean(axis=0)) / np.maximum(spread, 1e-6)
            self.assertLess(np.median(distance), 2)
            self.assertAlmostEqual(inputs.summary["best"].std(), 0.49, delta=0.03)

    def test_expected_play_learns_the_position_and_survives_saving(self):
        people = random_moves(3000)
        few = people["legal_moves"] < 4
        people.loc[few, "best_move_match"] = 1
        expected = ExpectedPlay.fit(people, np.ones(len(people)))
        chances = expected.probabilities(people)
        np.testing.assert_allclose(chances.sum(axis=1), 1, atol=1e-5)
        self.assertGreater(chances[few, 0].mean(), 0.9)
        self.assertLess(chances[~few, 0].mean(), 0.5)
        with tempfile.TemporaryDirectory() as folder:
            expected.save(Path(folder) / "expected.json")
            loaded = ExpectedPlay.load(Path(folder) / "expected.json")
        np.testing.assert_allclose(loaded.probabilities(people), chances, rtol=1e-5)

    def test_the_accumulator_is_a_sum_over_moves(self):
        moves = random_moves(2, 15)
        expected = uniform_play()
        together = side_inputs(expected, moves, 2).accumulator
        alone = side_inputs(expected, moves[moves["side"] == 0], 1).accumulator
        np.testing.assert_allclose(together[0], alone[0], atol=1e-6)
        residual = side_features.residuals(expected, moves[moves["side"] == 0])
        np.testing.assert_allclose(
            alone[0, :QUALITIES], residual.sum(axis=0) / np.sqrt(15), atol=1e-5
        )

    def test_the_previous_move_never_comes_from_another_side(self):
        moves = pd.DataFrame({"side": [0, 0, 1, 1], "best_move_match": [1, 0, 0, 1],
                              "centipawn_loss": [0, 500, 5, 0]})
        self.assertEqual(side_features.previous_own_quality(moves).tolist(),
                         [QUALITIES, 0, QUALITIES, 2])


class SimulationTests(unittest.TestCase):
    def test_only_helped_moves_change_and_the_original_does_not(self):
        sides = side_table([("dataset", "g0", True, "x", "human", 0, 0, False),
                            ("history", "g1", True, "ann", "ok", 0, 2, False),
                            ("history", "g2", True, "bob", "ok", 0, 3, False)])
        moves = random_moves(3, 12).assign(best_move_match=0, centipawn_loss=50)
        moves["move_number"] = np.tile(np.arange(17, 41, 2), 3)
        examples = SideExamples(sides, moves)
        swaps = pd.DataFrame({"id": "g1", "move_number": np.arange(17, 41, 2),
                              "draw": [0.1, 0.9] * 6, "centipawn_loss": 0, "best_move_match": 1})
        helped = assisted(examples, swaps, 0.3)
        self.assertEqual(helped.sides["id"].tolist(), ["g1"])
        self.assertEqual(helped.sides["fold"].tolist(), [2])
        self.assertEqual(helped.moves["best_move_match"].tolist(), [1, 0] * 6)
        self.assertEqual(moves[OUTCOME].drop_duplicates().to_numpy().tolist(), [[50, 0]])


class TrainingTests(unittest.TestCase):
    def test_no_model_scores_a_side_it_was_trained_on(self):
        rows = [("history", f"g{n}", True, f"p{n}", "ok", 0, n % 5, False) for n in range(20)]
        rows += [("dataset", f"d{n}", True, f"q{n}", "engine", 0, n % 5, n >= 10)
                 for n in range(20)]
        examples = SideExamples(side_table(rows), random_moves(40, 12))

        def fit(train, weights):
            self.assertEqual(len(train.sides), len(weights))
            return set(train.sides["id"])

        def score(seen, tested):
            self.assertFalse(seen & set(tested.sides["id"]))
            return np.full(len(tested.sides), len(seen))

        swaps = pd.DataFrame({"id": ["g3"], "move_number": [17], "draw": [0.0],
                              "centipawn_loss": [0], "best_move_match": [1]})
        examples.moves.loc[examples.moves["side"] == 3, "move_number"] = np.arange(17, 41, 2)
        with (mock.patch.object(side_training.pd, "read_csv", return_value=swaps),
              mock.patch("builtins.print")):
            scores, final = side_training.cross_fit(examples, fit, score)
        self.assertEqual(scores.groupby("test").size().to_dict(), {
            "held out": 10, "out of fold": 30, "simulated 0.3": 1, "simulated 0.6": 1,
            "simulated 1.0": 1,
        })
        self.assertEqual(len(final), 30)

    def test_the_nnue_trainer_never_loads_xgboost_nor_the_other_way_round(self):
        for module, forbidden in (("train_side_nnue", "xgboost"), ("train_side_xgboost", "torch")):
            code = (f"import sys; sys.path.insert(0, {MODEL_DIRECTORY!r}); import {module}; "
                    f"sys.exit({forbidden!r} in sys.modules)")
            self.assertEqual(subprocess.run([sys.executable, "-c", code]).returncode, 0, module)


# Both trainers are run on a tiny problem, each in its own process because
# XGBoost and PyTorch must not share one on macOS.
ROUND_TRIP = """
import sys, tempfile
from pathlib import Path
from unittest import mock
sys.path[:0] = [{models!r}, {tests!r}]
import numpy as np, pandas as pd
import {module} as trainer
from side_examples import SideExamples
from test_side_games import random_moves, side_table
sides = side_table([("dataset", str(n), True, str(n), "human" if n < 200 else "engine", 0, 0,
                     False) for n in range(400)])
engine = random_moves(200, seed=1, best=0.9)
moves = pd.concat([random_moves(200), engine.assign(side=engine["side"] + 200)],
                  ignore_index=True)
examples = SideExamples(sides, moves)
# Heavy enough for XGBoost's minimum leaf weight, which suits 145,000 sides.
model = trainer.{model}.fit(examples, np.full(400, 10.0){extra})
scores = model.score(examples)
assert scores[200:].mean() > scores[:200].mean() + 0.1, scores
with tempfile.TemporaryDirectory() as folder:
    with mock.patch.object(trainer, "model_artifact_path", lambda name: Path(folder) / name):
        model.save()
        np.testing.assert_allclose(trainer.{model}.load().score(examples), scores, atol=1e-5)
"""


class RoundTripTests(unittest.TestCase):
    def run_round_trip(self, module, model, extra=""):
        code = ROUND_TRIP.format(models=MODEL_DIRECTORY, tests=str(Path(__file__).parent),
                                 module=module, model=model, extra=extra)
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_xgboost_learns_and_reloads(self):
        self.run_round_trip("train_side_xgboost", "SideXGBoost")

    def test_nnue_learns_and_reloads(self):
        self.run_round_trip(
            "train_side_nnue", "SideNNUE",
            ", trainer.SideNNUEConfig(seeds=2, epochs=15, batch_size=64, dropout=0.1)",
        )


if __name__ == "__main__":
    unittest.main()
