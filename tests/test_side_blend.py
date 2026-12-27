import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd


MODEL_DIRECTORY = str(Path(__file__).resolve().parents[1] / "ml-model")
for folder in (MODEL_DIRECTORY, str(Path(__file__).parent)):
    if folder not in sys.path:
        sys.path.insert(0, folder)

# Everything here may load XGBoost, so nothing here may load PyTorch.
import side_blend  # noqa: E402
import side_nested  # noqa: E402
import side_scorer_no_rating as no_rating  # noqa: E402
from evaluate_side_blend import weighted_cutoff  # noqa: E402
from side_blend import SideBlend, blend_weights  # noqa: E402
from side_examples import FOLDS, SideExamples  # noqa: E402
from test_side_games import random_moves, side_table  # noqa: E402


def many_sides(per_fold=60):
    """Ok players, bots with their opponents, and dataset games, in every fold."""
    rows = []
    for fold in range(FOLDS):
        for n in range(per_fold):
            tag = f"{fold}-{n}"
            rows += [
                ("history", f"h{tag}", True, f"ok{tag}", "ok", 2000, fold, False),
                ("bot", f"b{tag}", True, f"bot{fold}-{n % 4}", "bot", 2800, fold, False),
                ("bot", f"b{tag}", False, f"opp{tag}", "opponent", 1700, fold, False),
                ("dataset", f"d{tag}", True, f"hum{tag}", "human", np.nan, fold, False),
                ("dataset", f"e{tag}", True, f"eng{tag}", "engine", np.nan, fold, False),
            ]
    return side_table(rows)


def informative_scores(sides, seed=0):
    """``xgboost`` and ``nnue`` see the class; ``scorer_live`` is pure noise."""
    rng = np.random.default_rng(seed)
    engine = sides["kind"].isin(["bot", "engine"]).to_numpy()
    odds = {name: 2.0 * engine + rng.normal(size=len(sides)) for name in ("xgboost", "nnue")}
    return pd.DataFrame({name: 1 / (1 + np.exp(-value)) for name, value in odds.items()}
                        | {"scorer_live": rng.normal(size=len(sides))})


def tables(sides, seed=0):
    """The two tables of ``cross_fit_blend``, with distinct scores in each."""
    keyed = sides[["id", "white"]]
    ordinary = pd.concat([keyed.assign(test="out of fold"), informative_scores(sides, seed)],
                         axis=1).set_index(["test", "id", "white"]).sort_index()
    nested = []
    for fold in range(FOLDS):
        own = pd.concat([keyed.assign(tested_fold=fold),
                         informative_scores(sides, seed + 1 + fold)], axis=1)
        nested.append(own[(sides["fold"] != fold).to_numpy()])
    return ordinary, pd.concat(nested).set_index(["tested_fold", "id", "white"]).sort_index()


class BlendTests(unittest.TestCase):
    def setUp(self):
        self.sides = many_sides()
        self.scores = informative_scores(self.sides)

    def test_inputs_share_one_scale_and_the_useful_ones_get_the_weight(self):
        blend = SideBlend.fit(self.scores, self.sides, 0.25)
        ok = (self.sides["kind"] == "ok").to_numpy()
        scaled = blend.scaled(self.scores)[ok]
        np.testing.assert_allclose(np.median(scaled, axis=0), 0, atol=1e-9)
        np.testing.assert_allclose(np.quantile(scaled, 0.99, axis=0), 1, atol=1e-9)
        self.assertGreater(min(blend.weights[:2]), 5 * abs(blend.weights[2]))

    def test_a_saved_blend_scores_the_same_and_ignores_column_order(self):
        blend = SideBlend.fit(self.scores, self.sides, 0.25)
        blend.flag_above = {"blend": 0.7}
        with tempfile.TemporaryDirectory() as folder:
            blend.save(Path(folder) / "blend.json")
            loaded = SideBlend.load(Path(folder) / "blend.json")
        self.assertEqual(loaded, blend)
        swapped = self.scores[self.scores.columns[::-1]]
        np.testing.assert_allclose(loaded.score(swapped), blend.score(self.scores))

    def test_extreme_probabilities_stay_finite_and_a_missing_input_gives_no_score(self):
        blend = SideBlend.fit(self.scores, self.sides, 0.25)
        odd = pd.DataFrame({"xgboost": [0.0, 1.0, 0.5], "nnue": [0.0, 1.0, np.nan],
                            "scorer_live": [-9.0, 9.0, 0.0]})
        scores = blend.score(odd)
        self.assertTrue(0 <= scores[0] < scores[1] <= 1)
        self.assertTrue(np.isnan(scores[2]))

    def test_the_bot_share_moves_weight_but_keeps_the_classes_equal(self):
        for share in side_blend.BOT_SHARES:
            weights = pd.Series(blend_weights(self.sides, share))
            of = weights.groupby(self.sides["kind"]).sum() / weights.sum()
            self.assertAlmostEqual(of["bot"] + of["engine"], 0.5)
            self.assertAlmostEqual(of["bot"] / 0.5, share)
        without_dataset = self.sides[self.sides["source"] != "dataset"].reset_index(drop=True)
        weights = pd.Series(blend_weights(without_dataset, 0.1))
        self.assertAlmostEqual(weights.mean(), 1)
        self.assertAlmostEqual(weights[(without_dataset["kind"] == "bot")].sum(),
                               len(without_dataset) / 2)

    def test_a_blend_never_uses_scores_or_people_of_the_fold_it_is_tested_on(self):
        sides = self.sides.copy()
        # This opponent of a fold 0 bot also meets a fold 1 bot.
        shared = sides.index[(sides["kind"] == "opponent") & sides["fold"].isin([0, 1])]
        sides.loc[[shared[0], shared[-1]], "person"] = "pat"
        ordinary, nested = tables(sides)
        seen = []
        fit = SideBlend.fit.__func__

        def spy(cls, scores, trained, share):
            seen.append((set(trained["person"]), set(trained["fold"]), scores))
            return fit(cls, scores, trained, share)

        with (mock.patch.object(SideBlend, "fit", classmethod(spy)),
              mock.patch.object(side_blend, "choose_bot_share", return_value=0.25),
              mock.patch("builtins.print")):
            scores, _ = side_blend.cross_fit_blend(ordinary, nested, sides)
        self.assertEqual(len(seen), FOLDS + 1)
        for fold in range(FOLDS):
            people, folds, used = seen[fold]
            self.assertFalse(people & set(sides.loc[sides["fold"] == fold, "person"]))
            self.assertNotIn(fold, folds)
            clean = set(nested.loc[fold]["scorer_live"])
            self.assertTrue(set(used["scorer_live"]) <= clean)
        counts = scores.groupby("rule").size()
        self.assertEqual(counts.to_dict(),
                         {rule: len(sides) for rule in ("average", "blend", "minimum")})

    def test_the_setting_is_one_of_the_offered_ones(self):
        self.assertIn(side_blend.choose_bot_share(self.scores, self.sides),
                      side_blend.BOT_SHARES)


class NestedTests(unittest.TestCase):
    def setUp(self):
        self.sides = many_sides(per_fold=4)
        self.examples = SideExamples(self.sides, random_moves(len(self.sides), 10))

    def test_no_pair_model_saw_either_fold(self):
        def fit(train, weights):
            self.assertEqual(len(train.sides), len(weights))
            return train.sides

        def score(trained, tested):
            self.assertFalse(set(trained["fold"]) & {1, 3})
            self.assertFalse(set(trained["person"]) & set(tested.sides["person"]))
            return tested.sides["fold"].to_numpy()

        scores = side_nested.score_pair(self.examples, (1, 3), fit, score)
        # What is scored in fold 3 trains the blend for fold 1, and the reverse.
        self.assertEqual(set(zip(scores["tested_fold"], scores["score"])), {(1, 3), (3, 1)})

    def test_a_stopped_run_continues_and_a_retrained_engine_starts_again(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            stored = side_nested.side_scores_path("nnue", folder)
            stored.write_text("first training", encoding="utf-8")
            with (mock.patch.object(side_nested, "nested_folder",
                                    lambda engine, directory=folder, real=side_nested.nested_folder:
                                    real(engine, folder)),
                  mock.patch.object(side_nested, "score_pair") as work,
                  mock.patch("builtins.print")):
                work.return_value = pd.DataFrame(
                    [[0, "g", True, 0.5]], columns=side_nested.COLUMNS)
                with self.assertRaises(FileNotFoundError):
                    side_nested.load_nested("nnue")
                side_nested.run("nnue", self.examples, None, None)
                self.assertEqual(work.call_count, 10)
                next(side_nested.nested_folder("nnue").glob("*.csv")).unlink()
                side_nested.run("nnue", self.examples, None, None)
                self.assertEqual(work.call_count, 11)
                self.assertEqual(len(side_nested.load_nested("nnue")), 10)
                stored.write_text("second training", encoding="utf-8")
                with self.assertRaises(FileNotFoundError):
                    side_nested.load_nested("nnue")


def scorer_examples():
    """200 ok sides and 200 strong-bot sides that find the best move far more often."""
    sides = side_table(
        [("history", f"h{n}", True, f"p{n}", "ok", 2000, 0, False) for n in range(200)]
        + [("bot", f"b{n}", True, f"bot{n % 5}", "bot", 2800, 0, False) for n in range(200)])
    bots = random_moves(200, 30, seed=1, best=0.9)
    moves = pd.concat([random_moves(200, 30), bots.assign(side=bots["side"] + 200)],
                      ignore_index=True)
    moves["move_number"] = np.tile(np.arange(17, 77, 2), 400)
    return SideExamples(sides, moves)


class NoRatingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.examples = scorer_examples()

    def test_the_live_scorer_tells_bots_apart_without_rating_gap_or_clock(self):
        scorer = no_rating.LiveScorer.fit(self.examples)
        scores = scorer.score(self.examples)
        self.assertGreater(np.median(scores[200:]), np.median(scores[:200]) + 1)
        told = SideExamples(self.examples.sides, self.examples.moves.assign(
            rating=1200.0, gap=250, gap_best_match=0, base_seconds=60))
        np.testing.assert_array_equal(scorer.score(told), scores)
        with tempfile.TemporaryDirectory() as folder:
            scorer.save(Path(folder))
            loaded = no_rating.LiveScorer.load(Path(folder))
        np.testing.assert_allclose(loaded.score(self.examples), scores, atol=1e-5)

    def full_examples(self, chosen_sides=400):
        rng = np.random.default_rng(5)
        moves = self.examples.moves.assign(
            gap=100, gap_best_match=self.examples.moves["best_move_match"], base_seconds=300)
        sides = self.examples.sides.assign(sampled=self.examples.sides["kind"] == "ok")
        examples = SideExamples(sides, moves)
        rows = moves["side"].to_numpy() < chosen_sides
        chosen = no_rating._move_keys(examples, rows).assign(white=True)
        deep = chosen[no_rating.MOVE_KEY].assign(
            gap=rng.integers(0, 300, len(chosen)), lead=0,
            centipawn_loss=moves["centipawn_loss"].to_numpy()[rows],
            best_move_match=moves["best_move_match"].to_numpy()[rows])
        return examples, chosen, deep

    def test_the_full_scorer_ignores_the_rating_and_needs_every_chosen_search(self):
        examples, chosen, deep = self.full_examples()
        with self.assertRaisesRegex(ValueError, "still need"):
            no_rating.add_deep_values(examples, chosen, deep.iloc[1:])
        ready = no_rating.add_deep_values(examples, chosen, deep)
        scorer = no_rating.FullScorer.fit(ready)
        scores = scorer.score(ready)
        self.assertGreater(np.median(scores[200:]), np.median(scores[:200]))
        told = SideExamples(ready.sides, ready.moves.assign(rating=1200.0))
        np.testing.assert_array_equal(scorer.score(told), scores)
        # Without a search a side cannot get past the first stage's highest evidence.
        unsearched = SideExamples(ready.sides.assign(searched=False), ready.moves)
        self.assertLessEqual(scorer.score(unsearched).max(),
                             -np.log10(no_rating.PASS_SHARE) + 1e-9)

    def test_simulated_help_changes_only_helped_moves(self):
        ready = no_rating.add_deep_values(*self.full_examples())
        keys = no_rating._move_keys(ready, ready.moves["side"].to_numpy() < 200)
        swaps = keys.assign(draw=np.tile([0.1, 0.9], len(keys) // 2), centipawn_loss=0,
                            best_move_match=1, gap_best_match=1, deep_class=0)
        helped = no_rating.with_help(ready, swaps, 0.3)
        self.assertEqual(len(helped.sides), 200)
        before = ready.moves[ready.moves["side"] < 200]
        names = ["centipawn_loss", "best_move_match", "gap_best_match", "deep_class"]
        first, second = np.arange(len(keys)) % 2 == 0, np.arange(len(keys)) % 2 == 1
        self.assertTrue((helped.moves[names][first] == [0, 1, 1, 0]).all(axis=None))
        np.testing.assert_array_equal(helped.moves[names][second], before[names][second])


class CutoffTests(unittest.TestCase):
    def test_the_cutoff_flags_the_target_share_of_the_drawn_rows(self):
        scores = np.random.default_rng(0).permutation(1000).astype(float)
        self.assertEqual((scores > weighted_cutoff(scores, np.ones(1000), 0.01)).sum(), 9)
        # Rows that were not drawn do not count.
        weights = (scores < 500).astype(int)
        self.assertLess(weighted_cutoff(scores, weights, 0.01), 500)


if __name__ == "__main__":
    unittest.main()
