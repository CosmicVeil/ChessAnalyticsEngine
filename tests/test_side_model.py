import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import chess
import chess.engine
import numpy as np
import pandas as pd


MODEL_DIRECTORY = str(Path(__file__).resolve().parents[1] / "ml-model")
if MODEL_DIRECTORY not in sys.path:
    sys.path.insert(0, MODEL_DIRECTORY)

import deep_search  # noqa: E402
import side_scorer  # noqa: E402
from evaluate_side_model import assign_folds, caught_draws, choose_donors  # noqa: E402
from side_baseline import with_assistance  # noqa: E402
from side_model import (  # noqa: E402
    CLASSES,
    MoveEvidence,
    MoveModel,
    deep_outcome_classes,
    fit_engine,
    fit_person,
    outcome_classes,
    side_z,
)
import side_moves as side_moves_module  # noqa: E402
from side_moves import (  # noqa: E402
    CONTEXT,
    TIME_CONTEXT,
    before_the_move,
    is_locked_bot_game,
    side_moves,
)


def game_moves(plies=20, game_id="g1", **columns):
    """Stored rows of one game, with every column that ``side_moves`` reads."""
    base = {
        "id": game_id, "move_number": np.arange(1, plies + 1), "evaluation": 0, "gap": 50,
        "complexity_score": 30, "num_major_pieces": 3, "num_minor_pieces": 4,
        "centipawn_loss": 0, "material_swings": 0, "clock_before": 1000, "time_spent": 100,
        "best_move_match": 1, "gap_best_match": 1,
    }
    return pd.DataFrame(base | columns)


def table(*ids):
    return pd.DataFrame({"id": list(ids), "initial": 180})


def random_moves(count, seed=0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {name: rng.integers(0, 50, count) for name in CONTEXT + TIME_CONTEXT}
    ).astype("float32")
    return frame.assign(rating=rng.integers(1500, 2400, count).astype("float32"))


class ContextTests(unittest.TestCase):
    def test_context_is_the_position_before_the_move_from_the_movers_side(self):
        moves = game_moves(4, evaluation=[10, 40, -30, 5], complexity_score=[20, 25, 1, 9],
                           centipawn_loss=[1, 2, 3, 4])
        result = before_the_move(moves, table("g1"))
        self.assertEqual(result["lead"].tolist(), [0, -10, 40, 30])
        self.assertEqual(result["legal_moves"].tolist(), [20, 20, 25, 1])
        self.assertEqual(result["opponent_loss"].tolist(), [0, 1, 2, 3])

    def test_nothing_leaks_from_the_previous_game(self):
        moves = pd.concat([game_moves(3, evaluation=900), game_moves(3, "g2")])
        result = before_the_move(moves, table("g1", "g2"))
        self.assertEqual(result["lead"].tolist()[3], 0)
        self.assertEqual(result["game"].tolist(), [0, 0, 0, 1, 1, 1])

    def test_only_own_moves_after_the_opening_with_a_choice_count(self):
        forced = np.where(np.arange(1, 25) == 18, 1, 30)  # Move 19 has one legal move.
        sides = pd.DataFrame({"id": ["g1", "g1"], "white": [True, False], "rating": [2000, 2100]})
        moves = side_moves(sides, table("g1"), game_moves(24, complexity_score=forced))
        white = moves[moves["side"] == 0]
        self.assertEqual(white["move_number"].tolist(), [17, 21, 23])
        self.assertEqual(moves[moves["side"] == 1]["rating"].unique().tolist(), [2100])

    def test_a_bot_game_is_locked_by_its_human_not_by_the_bot(self):
        games = pd.DataFrame({
            "bot_side": ["white", "white", "black"],
            "white_split": ["locked", "development", "locked"],
            "black_split": ["development", "locked", "development"],
        })
        self.assertEqual(is_locked_bot_game(games).tolist(), [False, True, True])


class SplitRuleTests(unittest.TestCase):
    def test_shared_games_are_dropped_from_development_only(self):
        games = pd.DataFrame({
            "id": ["g1", "g2"], "crosses_split": [True, False], "speed": "blitz",
            "white_rating": 2100, "black_rating": 2000, "white_title": "", "black_title": "",
        })
        with tempfile.TemporaryDirectory() as folder:
            players, links = Path(folder) / "players.csv", Path(folder) / "links.csv"
            pd.DataFrame({"player": ["dev", "test"], "status": "ok", "pair": [1, 2],
                          "split": ["development", "locked"]}).to_csv(players, index=False)
            pd.DataFrame({"player": ["dev", "test", "dev"], "id": ["g1", "g1", "g2"],
                          "white": [True, False, False]}).to_csv(links, index=False)
            with (
                mock.patch.object(side_moves_module, "PLAYERS_PATH", players),
                mock.patch.object(side_moves_module, "PLAYER_GAMES_PATH", links),
                mock.patch.object(side_moves_module, "load_game_table", lambda: games),
            ):
                development = side_moves_module.history_sides("development")
                locked = side_moves_module.history_sides("locked")
        self.assertEqual(development["id"].tolist(), ["g2"])
        self.assertEqual(development["edge"].tolist(), [-100])
        self.assertEqual(locked[["id", "player"]].to_numpy().tolist(), [["g1", "test"]])


class OutcomeTests(unittest.TestCase):
    def test_classes_go_from_both_searches_best_to_a_blunder(self):
        moves = pd.DataFrame({
            "best_move_match": [1, 1, 0, 0, 0, 1],
            "gap_best_match": [1, 0, 1, 0, 0, -1],
            "centipawn_loss": [0, 0, 50, 0, 500, 0],
        })
        self.assertEqual(outcome_classes(moves).tolist(), [0, 2, 3, 4, CLASSES - 1, 0])

    def test_the_deep_best_move_is_class_zero(self):
        moves = pd.DataFrame({"best_move_match": [1, 0, 0], "centipawn_loss": [0, 0, 15]})
        self.assertEqual(deep_outcome_classes(moves).tolist(), [0, 1, 3])


class EvidenceTests(unittest.TestCase):
    def test_a_person_collects_no_evidence_on_average(self):
        person = np.array([[0.5, 0.3, 0.2]])
        evidence = MoveEvidence.compare(person, np.array([[0.7, 0.2, 0.1]]))
        three = MoveEvidence(*(np.repeat(part, 3, axis=0) for part in
                               (evidence.ratios, evidence.expected, evidence.variance)))
        surprise = three.surprise(np.array([0, 1, 2]))
        self.assertAlmostEqual(float(person[0] @ surprise), 0)
        self.assertAlmostEqual(float(person[0] @ surprise**2), evidence.variance[0])
        self.assertGreater(surprise[0], surprise[2])

    def test_the_same_play_over_more_moves_is_stronger_evidence(self):
        side = np.array([0] * 4 + [1] * 16)
        z = side_z(np.ones(20), np.ones(20), side, 3)
        self.assertEqual(z.tolist(), [2, 4, 0])

    def test_rating_and_time_never_reach_the_engine_model(self):
        moves, labels = random_moves(600), np.random.default_rng(1).integers(0, 3, 600)
        person = fit_person(moves, labels, 3, rounds=3)
        timed = fit_person(moves, labels, 3, CONTEXT + TIME_CONTEXT, rounds=3)
        engine = fit_engine(person, moves, labels, np.repeat(["a", "b"], 300), 3)
        for name in ("rating", "base_seconds", *TIME_CONTEXT):
            self.assertNotIn(name, engine.feature_names)
        model = MoveModel(person, engine, timed)
        with tempfile.TemporaryDirectory() as folder:
            model.save(Path(folder), "first")
            loaded = MoveModel.load(Path(folder), "first")
        for use_time in (False, True):
            np.testing.assert_allclose(
                loaded.evidence(moves, use_time).ratios, model.evidence(moves, use_time).ratios
            )

    def test_ratings_above_the_cap_are_treated_alike(self):
        moves, labels = random_moves(600), np.random.default_rng(1).integers(0, 3, 600)
        person = fit_person(moves, labels, 3, rounds=3)
        model = MoveModel(person, fit_engine(person, moves, labels, np.repeat("a", 600), 3))
        high, higher = (model.evidence(moves.assign(rating=np.float32(value))).ratios
                        for value in (2500, 3000))
        np.testing.assert_array_equal(high, higher)


class ChoiceTests(unittest.TestCase):
    def test_only_the_most_informative_positions_with_a_gap_are_searched(self):
        moves = pd.DataFrame({"side": [0] * 30 + [1] * 5, "gap": [-1.0] + [9.0] * 34})
        variance = np.r_[99.0, np.arange(29), np.ones(5)]
        rows = side_scorer.informative_moves(moves, variance, np.array([True, False]))
        self.assertEqual(rows.tolist(), list(range(10, 30)))

    def test_missing_deep_results_are_an_error_not_a_zero(self):
        sides = pd.DataFrame({"id": ["g1"]})
        moves = pd.DataFrame({"side": [0, 0], "move_number": [17.0, 19.0], "gap": 5.0,
                              "lead": 0.0, "centipawn_loss": 7.0, "best_move_match": 0.0})
        deep = pd.DataFrame([["g1", 19, 1, 0, 80, -20]], columns=deep_search.DEEP_COLUMNS)
        found = side_scorer.with_deep_values(sides, moves, np.array([1]), deep)
        self.assertEqual(found[["gap", "lead", "best_move_match"]].iloc[0].tolist(), [80, -20, 1])
        with self.assertRaises(ValueError):
            side_scorer.with_deep_values(sides, moves, np.array([0, 1]), deep)


class RarityTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        first = rng.normal(size=20000)
        self.rarity = side_scorer.Rarity.of(first, first + rng.normal(size=20000))

    def test_an_unsearched_side_cannot_look_rarer_than_the_pass_share(self):
        evidence = self.rarity.evidence(np.array([0.0, 9.0]), np.array([np.nan, np.nan]))
        self.assertAlmostEqual(evidence[0], -np.log10(0.5), delta=0.02)
        self.assertAlmostEqual(evidence[1], -np.log10(side_scorer.PASS_SHARE))

    def test_evidence_rises_with_the_second_score_past_the_highest_example(self):
        z = np.linspace(-1, 12, 50)
        evidence = self.rarity.evidence(np.full(50, 3.0), z)
        self.assertTrue((np.diff(evidence) >= 0).all())
        self.assertGreater(evidence[-1], evidence[-2])

    def test_a_saved_reference_gives_the_same_answers(self):
        with tempfile.TemporaryDirectory() as folder:
            self.rarity.save(Path(folder))
            loaded = side_scorer.Rarity.load(Path(folder))
        first, second = np.array([0.0, 1.0, 3.0]), np.array([np.nan, np.nan, 2.5])
        np.testing.assert_allclose(
            loaded.evidence(first, second), self.rarity.evidence(first, second), atol=0.01
        )


class LockedSetTests(unittest.TestCase):
    def test_the_locked_set_needs_an_explicit_flag(self):
        with (
            mock.patch.object(sys, "argv", ["side_scorer.py", "score"]),
            mock.patch.object(side_scorer, "load_sides") as load,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            with self.assertRaises(SystemExit):
                side_scorer.main()
        load.assert_not_called()


class DeepSearchTests(unittest.TestCase):
    def test_a_move_outside_the_best_two_gets_its_own_search(self):
        def line(uci, score):
            return {"pv": [chess.Move.from_uci(uci)],
                    "score": chess.engine.PovScore(chess.engine.Cp(score), chess.WHITE)}

        engine = mock.Mock()
        engine.analyse.side_effect = [[line("e2e4", 40), line("d2d4", 30)], line("g2g4", -90)]
        result = deep_search.deep_features(engine, chess.Board(), chess.Move.from_uci("g2g4"))
        self.assertEqual(result, (0, 130, 10, 40))
        self.assertEqual(engine.analyse.call_args.kwargs["root_moves"],
                         [chess.Move.from_uci("g2g4")])

        engine.analyse.side_effect = [[line("e2e4", 40), line("d2d4", 30)]]
        result = deep_search.deep_features(engine, chess.Board(), chess.Move.from_uci("d2d4"))
        self.assertEqual(result, (0, 10, 10, 40))

    def test_searched_positions_are_not_searched_again(self):
        wanted = pd.DataFrame({"id": ["g1", "g1", "g2"], "move_number": [17, 19, 17]})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "deep.jsonl"
            self.assertEqual(len(deep_search.missing_positions(wanted, path)), 3)
            path.write_text('[["g1",17,1,0,5,0]]\n')
            left = deep_search.missing_positions(wanted, path)
        self.assertEqual(left.to_numpy().tolist(), [["g1", 19], ["g2", 17]])


class EvaluationTests(unittest.TestCase):
    def test_a_group_stays_in_one_fold(self):
        folds = assign_folds(pd.Series(["1", "2", "1", "3", "2"]))
        self.assertEqual(folds[0], folds[2])
        self.assertEqual(folds[1], folds[4])

    def test_donors_are_usable_moves_of_the_same_fold_and_situation(self):
        rng = np.random.default_rng(0)

        def positions(count):
            return pd.DataFrame({"gap": rng.integers(0, 40, count), "lead": 0})

        moves, offered = positions(100), positions(2000)
        folds, offered_folds = rng.integers(0, 5, 100), rng.integers(0, 5, 2000)
        usable = rng.random(2000) < 0.7
        donors = choose_donors(moves, folds, offered, offered_folds, usable, rng)
        self.assertTrue(usable[donors].all())
        self.assertTrue((offered_folds[donors] == folds).all())
        self.assertTrue(
            (np.digitize(offered["gap"].to_numpy()[donors], [10, 30])
             == np.digitize(moves["gap"], [10, 30])).all()
        )

    def test_equal_methods_have_no_gain_in_any_draw(self):
        rng = np.random.default_rng(0)
        human, bots = rng.normal(size=5000), rng.normal(2, 1, 300)
        draws = caught_draws(
            {"a": human, "b": human * 2}, np.repeat(np.arange(100), 50),
            {"bots": ({"a": bots, "b": bots * 2}, np.repeat(np.arange(30), 10))},
        )
        np.testing.assert_array_equal(draws["bots", "a"], draws["bots", "b"])
        self.assertAlmostEqual(draws["bots", "a"].mean(), 0.37, delta=0.1)

    def test_the_baseline_sees_the_swapped_outcomes_only_where_help_was_given(self):
        moves = pd.DataFrame({"GameID": ["g1", "g1", "g2"], "move_number": [17, 19, 17],
                              "centipawn_loss": 50, "best_move_match": 0}).astype(
                                  {"centipawn_loss": "int16", "best_move_match": "int16"})
        swaps = pd.DataFrame({"id": ["g1", "g1"], "move_number": [17, 19], "draw": [0.2, 0.9],
                              "centipawn_loss": 0, "best_move_match": 1})
        helped = with_assistance(moves, swaps, 0.3)
        self.assertEqual(helped["centipawn_loss"].tolist(), [0, 50])
        self.assertEqual(moves["centipawn_loss"].tolist(), [50, 50, 50])


if __name__ == "__main__":
    unittest.main()
