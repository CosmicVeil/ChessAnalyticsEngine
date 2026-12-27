import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd


for folder in (Path(__file__).resolve().parents[1] / "ml-model", Path(__file__).parent):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import side_example_trials as trials  # noqa: E402
import side_help_plan  # noqa: E402
import side_more_examples as more  # noqa: E402
from side_examples import KIND_WEIGHTS, SideExamples, training_weights  # noqa: E402
from test_side_games import random_moves, side_table  # noqa: E402


def examples(rows, extra="", rivals=None):
    """Sides with ten or more moves each; ``rows`` as in ``side_table``."""
    sides = side_table(rows).assign(extra=extra)
    sides["rival"] = rivals if rivals is not None else ""
    return SideExamples(sides, random_moves(len(rows), 12))


def original():
    """Five folds of ok players and bots, with one person who met two bots."""
    rows = [("history", f"h{n}", True, f"ok{n}", "ok", 2000, n % 5, False) for n in range(10)]
    for n in range(5):
        rows += [("bot", f"b{n}", True, f"bot{n}", "bot", 2800, n, False),
                 ("bot", f"b{n}", False, "pat" if n < 2 else f"opp{n}", "opponent", 1900, n,
                  False)]
    rows += [("dataset", f"e{n}", True, f"e{n}", "engine", np.nan, n % 5, n >= 5)
             for n in range(10)]
    rows += [("dataset", "Eve vs. Dan #1 Clean", True, "eve", "human", np.nan, 0, True),
             ("dataset", "Al vs. Bo #2 Clean", True, "al", "human", np.nan, 1, False)]
    return examples(rows)


class LeakTests(unittest.TestCase):
    def test_no_extra_game_touches_a_tested_person_or_game(self):
        base = original()
        extra = examples([
            ("extra", "x0", True, "new", "people", 2000, 0, False),   # rival is tested in fold 0
            ("extra", "x1", True, "pat", "people", 2000, 3, False),   # tested in folds 0 and 1
            ("extra", "h5", False, "else", "people", 2000, 2, False),  # other side of a tested game
            ("extra", "x3", True, "new", "people", 2000, 0, False),   # nobody tested
        ], "people", ["ok0", "someone", "nobody", "stranger"])
        self.assertEqual(more.extra_rows(extra, base.sides, [0]).tolist(), [3])
        self.assertEqual(more.extra_rows(extra, base.sides, [1]).tolist(), [0, 2, 3])
        self.assertEqual(more.extra_rows(extra, base.sides, [0, 1]).tolist(), [3])
        self.assertEqual(more.extra_rows(extra, base.sides, []).tolist(), [0, 1, 2, 3])

    def test_training_and_evaluation_never_overlap_in_any_fold(self):
        base = original()
        people = examples([("extra", f"x{n}", True, f"ok{n}" if n < 10 else f"new{n}", "people",
                            2000, n % 5, False) for n in range(20)], "people",
                          [f"opp{n % 5}" for n in range(20)])
        for folds in ([0], [1], [2], [3], [4], [0, 1], [2, 4]):
            train, weights = more.training_set(base, {"people": people}, {"people": 0.2}, folds)
            tested = base.sides[base.sides["fold"].isin(folds) & (base.sides["source"] != "dataset")]
            for column in ("person", "rival"):
                self.assertFalse(set(train.sides[column]) & set(tested["person"]))
            self.assertFalse(set(train.sides["id"]) & set(tested["id"]))
            self.assertFalse(train.sides["held_out"].any())
            self.assertEqual(len(weights), len(train.sides))
            self.assertTrue((train.sides["extra"] == "people").any())

    def test_people_of_held_out_games_and_locked_players_are_reserved_on_both_sides(self):
        with mock.patch.object(more, "locked_players", return_value={"loki"}):
            reserved = more.reserved_people(original().sides)
        self.assertEqual(reserved, {"eve", "dan", "loki"})
        sides = pd.DataFrame({"id": list("abcd"), "person": ["eve", "x", "x", "x"],
                              "rival": ["x", "loki", "y", "y"]})
        self.assertEqual(more.without(sides, reserved, ["d"])["id"].tolist(), ["c"])

    def test_people_with_an_unknown_or_bad_status_are_not_used(self):
        sides = pd.DataFrame({"person": ["good", "marked", "unknown", "good", "good"],
                              "is_bot": [False, False, False, True, False],
                              "against_bot": [False] * 4 + [True]})
        status = pd.Series({"good": "ok", "marked": "marked"})
        self.assertEqual(more.pick_people(sides, status).index.tolist(), [0])

    def test_a_bot_against_a_bot_is_an_engine_on_both_sides(self):
        table = pd.DataFrame({
            "id": ["g", "h"], "white": ["B1", "Ann"], "black": ["B2", "B1"],
            "white_title": ["BOT", ""], "black_title": ["BOT", "BOT"],
            "white_rating": [2500, 1900], "black_rating": [2450, 2500]})
        picked = more.pick_bot_games(more.both_sides(table)).set_index(["id", "white"])
        self.assertEqual(picked["kind"].to_dict(), {
            ("g", True): "bot", ("g", False): "bot", ("h", True): "opponent", ("h", False): "bot"})
        self.assertEqual(picked.loc[("h", True), "group"], "b1")

    def test_inner_judging_never_uses_the_tested_fold(self):
        base = original()
        helped = examples([("extra", f"s{n}", True, f"ok{n}", kind, 2000, n % 5, False)
                           for n in range(10) for kind in ("helped", "unhelped")], "help")
        sides = trials.inner_sides(base, {"help": helped}, tested=0, judged=1).sides
        self.assertEqual(set(sides["fold"]), {1})
        # "pat" is tested in fold 0, so the game against bot1 cannot be used for fold 1.
        self.assertFalse({"pat", "ok0", "ok5"} & set(sides["person"]))
        self.assertEqual(sides.loc[sides["extra"] == "help", "kind"].unique().tolist(), ["helped"])


class WeightTests(unittest.TestCase):
    def test_extras_get_their_share_and_the_original_weights_do_not_change(self):
        base = original()
        plain = training_weights(base.sides)
        np.testing.assert_array_equal(plain, training_weights(base.sides, dict(KIND_WEIGHTS)))
        helped = examples([("extra", f"s{n}", True, f"new{n // 2}", kind, 2000, 0, False)
                           for n, kind in enumerate(("helped", "unhelped") * 4)], "help")
        with mock.patch.object(more, "mislabelled", return_value=np.zeros(len(base.sides), bool)):
            train, weights = more.training_set(base, {"help": helped}, {"help": 0.3}, [])
        by_kind = pd.Series(weights).groupby(train.sides["kind"]).sum()
        self.assertAlmostEqual(by_kind["helped"] / by_kind["engine"], 0.3 / 0.9)
        self.assertAlmostEqual(by_kind["unhelped"] / by_kind["ok"], 0.3 / 0.45)
        engines = by_kind[["engine", "bot", "helped"]].sum()
        self.assertAlmostEqual(engines, by_kind.sum() - engines)
        self.assertEqual(train.labels[train.sides["kind"] == "helped"].tolist(), [1] * 4)
        self.assertEqual(train.labels[train.sides["kind"] == "unhelped"].tolist(), [0] * 4)

    def test_the_weight_control_adds_no_examples(self):
        base = original()
        plain, _ = more.training_set(base, {}, {}, [0])
        control, weights = more.training_set(base, {}, trials.CONTROL_RECIPE, [0])
        self.assertEqual(plain.sides["id"].tolist(), control.sides["id"].tolist())
        by_kind = pd.Series(weights).groupby(control.sides["kind"]).sum()
        self.assertAlmostEqual(by_kind["bot"] / by_kind["engine"], 0.2 / 0.9)

    def test_a_kind_without_a_weight_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "people"):
            training_weights(side_table([("extra", "x", True, "a", "people", 0, 0, False)]))

    def test_weak_bots_train_only_when_asked_for(self):
        sides = side_table([("bot", "g", True, "weak", "bot", 2250, 0, False),
                            ("bot", "h", True, "strong", "bot", 2700, 0, False)])
        self.assertEqual(more.base_rows(sides, [1]).tolist(), [1])
        self.assertEqual(more.base_rows(sides, [1], weak_bots=True).tolist(), [0, 1])


class KeptTests(unittest.TestCase):
    def test_the_normal_trainers_use_simulated_help_and_keep_their_file_format(self):
        base, seen = original(), []
        helped = examples([("extra", "s", True, "new", "helped", 2000, 0, False),
                           ("extra", "s", True, "new", "unhelped", 2000, 0, False)], "help")

        def fit(train, weights):
            seen.append((train.sides["kind"] == "helped").any())

        with mock.patch.multiple(
            trials, load_examples=lambda: base, load_helped=lambda *_: helped,
            reserved_people=lambda _: set(), known_fingerprints=set,
            assisted=lambda examples, *_: examples, help_test=lambda examples: examples,
            SIMULATION_PATH=Path(__file__),
        ), mock.patch.object(trials.pd, "read_csv"):
            scores, _ = trials.train_kept(fit, lambda _, tested: np.zeros(len(tested.sides)))
        self.assertEqual(seen, [True] * 6)
        self.assertEqual(set(scores["test"]), {
            "out of fold", "held out", "simulated 1.0", "simulated 0.6", "simulated 0.3"})

    def test_training_stops_when_the_simulated_help_is_missing(self):
        nothing = examples([("extra", "s", True, "a", "helped", 0, 0, False)]).subset(
            np.array([], dtype=int))
        with mock.patch.multiple(
            trials, load_examples=original, load_helped=lambda *_: nothing,
            reserved_people=lambda _: set(), known_fingerprints=set,
        ), self.assertRaisesRegex(FileNotFoundError, "analyse_side_extras"):
            trials.train_kept(None, None)


class HelpTests(unittest.TestCase):
    def moves(self, **columns):
        return random_moves(1, 20).assign(
            move_number=np.arange(17, 57, 2), gap=np.arange(20) * 10, lead=0, **columns)

    def test_a_burst_is_one_run_and_the_plan_is_repeatable(self):
        sides = pd.DataFrame({"id": ["g1"], "white": [True]})
        plan = side_help_plan.training_plan(sides, self.moves())
        self.assertEqual(set(plan["timing"]), {"burst"})  # Never losing here.
        self.assertTrue((np.diff(plan["move_number"]) == 2).all())
        self.assertTrue(6 <= len(plan) <= 16)
        pd.testing.assert_frame_equal(plan, side_help_plan.training_plan(sides, self.moves()))

    def test_losing_help_starts_at_the_first_bad_position(self):
        own = self.moves()
        own.loc[8, "lead"] = -150
        self.assertEqual(side_help_plan.losing(own).tolist(), list(range(8, 20)))
        own.loc[:, "lead"], own.loc[18, "lead"] = 0, -150
        self.assertEqual(len(side_help_plan.losing(own)), 0)

    def test_critical_help_takes_the_largest_gaps_and_is_not_a_training_kind(self):
        self.assertEqual(side_help_plan.critical(self.moves()).tolist(), list(range(13, 20)))
        self.assertEqual(len(side_help_plan.critical(self.moves().assign(gap=10))), 0)
        self.assertNotIn(side_help_plan.TEST_TIMING, side_help_plan.TRAINING_TIMINGS)

    def test_only_the_planned_moves_of_the_planned_side_change(self):
        played = examples([("extra", "g", True, "a", "unhelped", 0, 0, False),
                           ("extra", "g", False, "b", "unhelped", 0, 0, False)])
        played.moves["move_number"] = np.r_[np.arange(17, 41, 2), np.arange(18, 42, 2)]
        played.moves[["centipawn_loss", "best_move_match"]] = [70, 0]
        swaps = pd.DataFrame({"id": "g", "white": True, "move_number": [17, 21],
                              "centipawn_loss": [0, 3], "best_move_match": [1, 0]})
        helped = more.swap_moves(played, swaps)
        self.assertEqual(helped.moves["centipawn_loss"].tolist(), [0, 70, 3] + [70] * 21)
        self.assertEqual(helped.moves["best_move_match"].sum(), 1)
        self.assertTrue((played.moves["centipawn_loss"] == 70).all())

    def test_hidden_help_never_blunders(self):
        moves = pd.DataFrame({"helper": ["second", "second", "quick"],
                              "centipawn_loss": [300, 20, 300], "best_move_match": [0, 0, 0]})
        hidden = more.hide_sensibly(moves)
        self.assertEqual(hidden["centipawn_loss"].tolist(), [0, 20, 300])
        self.assertEqual(hidden["best_move_match"].tolist(), [1, 0, 0])

    def test_an_interrupted_line_is_ignored(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "records.jsonl"
            self.assertEqual(more.read_records(path), [])
            path.write_text('{"a":1}\n{"a":', encoding="utf-8")
            self.assertEqual(more.read_records(path), [{"a": 1}])


class ChoiceTests(unittest.TestCase):
    def trial_table(self, better):
        rows = []
        for recipe in trials.trial_recipes():
            for tested in range(5):
                for judged in set(range(5)) - {tested}:
                    rows.append({"recipe": recipe, "tested": tested, "judged": judged,
                                 "criterion": 0.1 + better.get((recipe, tested), 0)})
        return pd.DataFrame(rows)

    def test_each_fold_chooses_from_its_own_trials(self):
        table = self.trial_table({("people 0.45", 0): 0.1, ("help 0.1", 3): 0.2})
        chosen = trials.choose(table)
        self.assertEqual(chosen["combined"]["0"], {"people": 0.45})
        self.assertEqual(chosen["combined"]["1"], {})
        self.assertEqual(chosen["combined"]["3"], {"help": 0.1})
        self.assertEqual(chosen["people"]["0"], {"people": 0.45})
        self.assertEqual(chosen["base"]["final"], {})
        # An extra that does not beat the original is still tested alone.
        self.assertEqual(set(chosen["strong"]["2"]), {"strong"})

    def test_the_criterion_rewards_catches_and_punishes_false_flags(self):
        self.assertAlmostEqual(
            trials.criterion({"a caught": 0.6, "b caught": 0.4, "c flagged": 0.1}), 0.4)

    def test_a_curve_drops_whole_bots_with_their_opponents(self):
        sides = original().sides
        sides["group"] = np.where(sides["source"] == "bot", "bot-" + sides["id"], sides["person"])
        rows = trials.curve_rows(sides, "bots", 0.4, seed=0)
        kept = sides.iloc[rows]
        self.assertEqual((kept["source"] == "bot").sum(), 4)
        self.assertEqual((kept["source"] != "bot").sum(), (sides["source"] != "bot").sum())


if __name__ == "__main__":
    unittest.main()
