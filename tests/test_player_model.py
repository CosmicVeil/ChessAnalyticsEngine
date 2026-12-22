import contextlib
import io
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

import evaluate_players  # noqa: E402
import player_report  # noqa: E402
from evaluate_players import at_rate, caught_at, exact, group_weights  # noqa: E402
from player_model import (  # noqa: E402
    GAME_INPUTS,
    MIN_SCORED_GAMES,
    NOT_ENOUGH,
    NOT_STRONG,
    STRONG,
    PlayerModel,
    cutoff_for,
    load_frozen,
    save_frozen,
    soft_maximum,
)
from rehearse_locked_run import pretend_locked  # noqa: E402
from side_moves import CONTEXT  # noqa: E402
from thinking_time import TimeModel, _inputs  # noqa: E402


def history(player, first_z, time_spread=0.0):
    """One game per value of ``first_z``, with every column the report reads."""
    count = len(first_z)
    return pd.DataFrame(
        {
            "player": player, "id": [f"g{n}" for n in range(count)], "white": True,
            "first_z": first_z, "time_spread": time_spread, "evidence": 1.0,
            "provisional": False, "moves": 30,
        }
    )


def simple_model(cutoff=1.0, sharpness=1.0):
    return PlayerModel([0.0, 0.0], [1.0, 1.0], [1.0, -1.0], sharpness, 0.0, cutoff)


def timed_moves(count, seed=0, **columns):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({name: rng.integers(1, 50, count) for name in CONTEXT})
    frame = frame.assign(
        rating=2000, base_seconds=180, clock_before=9000,
        time_spent=np.exp(rng.normal(6, 1, count)).astype(int), side=np.arange(count) // 20,
    )
    return frame.assign(**columns)


class SoftMaximumTests(unittest.TestCase):
    def test_sharpness_moves_it_from_the_average_to_the_highest_game(self):
        values, player = np.array([0.0, 4.0]), np.zeros(2, int)
        blunt, _ = soft_maximum(values, player, 1, 1e-6)
        sharp, shares = soft_maximum(values, player, 1, 50.0)
        self.assertAlmostEqual(blunt[0], 2, places=3)
        self.assertAlmostEqual(sharp[0], 4, delta=0.02)
        self.assertAlmostEqual(shares[1], 1)

    def test_repeating_a_history_does_not_change_the_score(self):
        games = np.array([0.5, -1.0, 2.0])
        once, _ = soft_maximum(games, np.zeros(3, int), 1, 0.9)
        often, _ = soft_maximum(np.tile(games, 10), np.zeros(30, int), 1, 0.9)
        self.assertAlmostEqual(once[0], often[0])

    def test_huge_values_do_not_overflow(self):
        result, _ = soft_maximum(np.array([5000.0, 0.0]), np.zeros(2, int), 1, 1.0)
        self.assertTrue(np.isfinite(result).all())


class PlayerModelTests(unittest.TestCase):
    def training(self):
        """Marked players have some games of better and more even play."""
        rng = np.random.default_rng(0)
        parts, marked = [], {}
        for number in range(120):
            name, helped = f"p{number}", number % 3 == 0
            z = rng.normal(0, 1, 20) + helped * 3 * (rng.random(20) < 0.5)
            parts.append(history(name, z, rng.normal(-0.5 * helped, 0.3, 20)))
            marked[name] = helped
        return pd.concat(parts, ignore_index=True), pd.Series(marked)

    def test_it_learns_from_player_labels_alone(self):
        games, marked = self.training()
        model = PlayerModel.fit(games, marked)
        self.assertGreater(model.weights[0], 0)
        self.assertLess(model.weights[1], 0)
        scores = model.scores(games)[marked.index]
        self.assertGreater(scores[marked].median(), scores[~marked].max() - 1)

    def test_the_order_of_players_and_games_does_not_matter(self):
        games, marked = self.training()
        shuffled = games.sample(frac=1, random_state=1)
        first = PlayerModel.fit(games, marked)
        second = PlayerModel.fit(shuffled, marked.iloc[::-1])
        np.testing.assert_allclose(first.weights, second.weights, rtol=1e-2)

    def test_inputs_hold_no_shortcut(self):
        self.assertEqual(GAME_INPUTS, ["first_z", "time_spread"])
        games = history("ann", [1.0] * 12)
        other = games.assign(provisional=True, white=False, moves=99, evidence=5.0)
        model = simple_model()
        self.assertEqual(model.scores(games)["ann"], model.scores(other)["ann"])

    def test_a_missing_clock_counts_as_average(self):
        model = simple_model()
        self.assertEqual(
            model.scores(history("ann", [1.0], np.nan))["ann"],
            model.scores(history("ann", [1.0], 0.0))["ann"],
        )

    def test_short_histories_get_no_answer_however_high_the_score(self):
        games = pd.concat([
            history("short", [9.0] * (MIN_SCORED_GAMES - 1)),
            history("high", [9.0] * MIN_SCORED_GAMES),
            history("usual", [0.0] * MIN_SCORED_GAMES),
        ])
        answers = simple_model().judge(games)["answer"]
        self.assertEqual(answers["short"], NOT_ENOUGH)
        self.assertEqual(answers["high"], STRONG)
        self.assertEqual(answers["usual"], NOT_STRONG)

    def test_the_cutoff_never_flags_more_than_allowed(self):
        scores = np.arange(250.0)
        self.assertEqual((scores > cutoff_for(scores, 0.01)).sum(), 2)
        self.assertEqual((np.ones(100) > cutoff_for(np.ones(100), 0.01)).sum(), 0)

    def test_the_stricter_rule_ignores_only_the_best_game(self):
        games = pd.concat([
            history("one", [9.0] + [0.0] * 11),
            history("two", [9.0, 9.0] + [0.0] * 10),
        ]).sample(frac=1, random_state=0)
        model = simple_model()
        strict = model.scores_without_best(games)
        expected = model.scores(history("two", [9.0] + [0.0] * 10))["two"]
        self.assertAlmostEqual(strict["two"], expected)
        self.assertAlmostEqual(strict["one"], 0)
        self.assertGreater(model.scores(games)["one"], model.cutoff)

    def test_a_contribution_is_the_drop_without_that_game(self):
        games, model = history("ann", [0.0, 1.0, 5.0]), simple_model()
        parts = model.contributions(games)
        drop = model.scores(games)["ann"] - model.scores(games.iloc[:2])["ann"]
        self.assertAlmostEqual(parts.iloc[2], drop)
        self.assertEqual(parts.idxmax(), 2)

    def test_a_frozen_model_survives_saving(self):
        times = TimeModel.fit(timed_moves(2000))
        with tempfile.TemporaryDirectory() as folder:
            save_frozen(simple_model(), times, {"ok_scores": [1.0]}, Path(folder))
            model, loaded, stored = load_frozen(Path(folder))
        moves = timed_moves(100, seed=1)
        self.assertEqual(model, simple_model())
        self.assertEqual(stored["ok_scores"], [1.0])
        np.testing.assert_allclose(loaded.spread(moves, 5), times.spread(moves, 5))


class ThinkingTimeTests(unittest.TestCase):
    def test_even_times_give_a_low_spread_and_pace_does_not_matter(self):
        times = TimeModel.fit(timed_moves(4000))
        usual = timed_moves(20, seed=1, side=0)
        even = usual.assign(time_spent=300, side=1)
        slow = usual.assign(time_spent=usual["time_spent"] * 3, side=2)
        spread = times.spread(pd.concat([usual, even, slow], ignore_index=True), 4)
        self.assertLess(spread[1], spread[0] - 0.5)
        self.assertAlmostEqual(spread[2], spread[0], delta=0.25)
        self.assertTrue(np.isnan(spread[3]))  # A side without any moves.

    def test_the_time_itself_is_not_an_input(self):
        moves = timed_moves(10)
        pd.testing.assert_frame_equal(_inputs(moves), _inputs(moves.assign(time_spent=1)))

    def test_moves_without_a_clock_are_left_out(self):
        times = TimeModel.fit(timed_moves(2000))
        moves = timed_moves(20, side=0)
        extra = moves.assign(time_spent=-1)
        both = pd.concat([moves, extra], ignore_index=True)
        self.assertEqual(times.spread(both, 1)[0], times.spread(moves, 1)[0])


class EvaluationTests(unittest.TestCase):
    def test_trios_are_drawn_whole(self):
        weights = group_weights(pd.Series(["a", "b", "a", "b", "a"]))
        self.assertTrue((weights[:, 0] == weights[:, 2]).all())
        self.assertTrue((weights[:, 0] + weights[:, 1] == 2).all())

    def test_caught_uses_the_weighted_ok_players_for_its_cutoff(self):
        scores = np.concatenate([np.arange(100.0), [98.5, 200.0]])
        marked = np.arange(102) >= 100
        self.assertEqual(caught_at(scores, marked, np.ones(102)), 1.0)
        doubled = np.where(scores == 99, 2, 1)  # The top ok player, drawn twice.
        self.assertEqual(caught_at(scores, marked, doubled), 0.5)

    def test_nobody_flagged_is_not_a_zero_rate(self):
        low, high = exact(np.zeros(394, bool))
        self.assertEqual(low, 0)
        self.assertAlmostEqual(high, 0.0093, places=3)

    def test_a_probability_falls_where_marked_players_are_rare(self):
        self.assertAlmostEqual(at_rate(1 / 3, 1 / 3, 0.01), 0.01)
        self.assertAlmostEqual(at_rate(0.5, 0.5, 0.5), 0.5)
        self.assertLess(at_rate(0.7, 1 / 3, 0.01), 0.05)


class LockedSetTests(unittest.TestCase):
    def run_main(self, *arguments):
        with mock.patch.object(sys, "argv", ["evaluate_players.py", *arguments]), \
                contextlib.redirect_stderr(io.StringIO()):
            evaluate_players.main()

    def test_it_needs_the_explicit_flag(self):
        with mock.patch.object(evaluate_players, "locked") as opened:
            with self.assertRaises(SystemExit):
                self.run_main("locked")
            opened.assert_not_called()

    def test_it_cannot_be_opened_twice_or_refrozen_afterwards(self):
        with tempfile.TemporaryDirectory() as folder:
            result = Path(folder) / "locked_result.txt"
            result.write_text("done", encoding="utf-8")
            with mock.patch.object(evaluate_players, "LOCKED_RESULT_PATH", result), \
                    mock.patch.object(evaluate_players, "load_history") as loaded:
                for command in (["locked", "--open-locked-set"], ["develop", "--freeze"]):
                    with self.assertRaises(SystemExit):
                        self.run_main(*command)
                loaded.assert_not_called()
            self.assertEqual(result.read_text(encoding="utf-8"), "done")

    def test_the_rehearsal_never_contains_a_real_locked_player(self):
        players = pd.DataFrame(
            {
                "player": list("abcdef"), "status": "ok",
                "split": ["development"] * 4 + ["locked"] * 2, "pair": list("xxyyzz"),
            }
        )
        fake = pretend_locked(players, 2)
        self.assertEqual(sorted(fake["player"]), list("abcd"))
        self.assertEqual(set(fake["split"]), {"locked"})


class ReportTests(unittest.TestCase):
    def describe(self, games):
        return player_report.describe("ann", games, simple_model(), [0.0, 2.0], top=3)

    def test_it_lists_the_strongest_games_as_evidence_not_a_verdict(self):
        text = self.describe(history("ann", [2.0] * 11 + [4.0]))
        listed = [line for line in text.splitlines() if "lichess.org" in line]
        self.assertEqual(len(listed), 3)
        self.assertIn("/g11/", listed[0])
        self.assertIn("not proof", text)
        self.assertNotIn("cheat", text.lower())

    def test_it_warns_when_one_game_decides_or_the_player_is_new(self):
        steady = history("ann", [2.0] * 12)
        single = history("ann", [0.0] * 11 + [6.0])
        self.assertNotIn("Caution", self.describe(steady))
        self.assertIn("one game decides", self.describe(single))
        self.assertIn("provisional", self.describe(steady.assign(provisional=True)))

    def test_a_short_history_gets_no_games_listed(self):
        text = self.describe(history("ann", [9.0] * 3))
        self.assertIn(NOT_ENOUGH, text)
        self.assertNotIn("lichess.org", text)


if __name__ == "__main__":
    unittest.main()
