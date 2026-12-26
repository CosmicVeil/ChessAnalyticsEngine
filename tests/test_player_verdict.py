import io
import json
import random
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import chess.pgn
import numpy as np
import pandas as pd


MODEL_DIRECTORY = str(Path(__file__).resolve().parents[1] / "ml-model")
if MODEL_DIRECTORY not in sys.path:
    sys.path.insert(0, MODEL_DIRECTORY)

import evaluate_player_verdict  # noqa: E402
import player_verdict  # noqa: E402
from add_games import MOVE_FEATURES  # noqa: E402
from player_model import MIN_SCORED_GAMES, PlayerModel, load_frozen, save_frozen  # noqa: E402
from player_verdict import (  # noqa: E402
    MAX_GAMES,
    NO_SIGNS,
    NOT_ENOUGH,
    OUTSIDE,
    SINGLE_GAME,
    STRONG,
    PlayerNotInGames,
    choose_games,
    decide,
    describe,
    lay_out,
    usual_score,
)


MOVES = "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6"
# A different first move per game, so that games are not duplicates.
FIRST = ["a3", "a4", "b3", "b4", "c3", "c4", "d3", "d4", "e3", "e4", "f3", "f4", "g3", "g4", "h3", "h4"]


def pgn(white="Ada", black="Bob", moves=MOVES, result="1-0", **headers):
    values = {"Event": "x", "White": white, "Black": black, "Result": result,
              "TimeControl": "180+2", "WhiteElo": "2000", "BlackElo": "2100",
              "UTCDate": "2020.01.01"} | headers
    lines = [f'[{name} "{value}"]' for name, value in values.items() if value is not None]
    return "\n".join(lines) + f"\n\n{moves} {result}\n\n"


def random_game(white, black, seed):
    rng, board = random.Random(seed), chess.Board()
    while board.ply() < 70 and not board.is_game_over():
        board.push(rng.choice(list(board.legal_moves)))
    game = chess.pgn.Game.from_board(board)
    game.headers.update({"White": white, "Black": black})
    return f"{game}\n\n"


def choose(text, player="Ada"):
    return choose_games(io.StringIO(text), player)


class ChooseGamesTests(unittest.TestCase):
    def test_takes_the_players_side_whatever_the_case_of_the_name(self):
        games, skipped = choose(pgn() + pgn("Bob", "Ada", "1. d4 d5") + pgn("Bob", "Cy", "1. c4 c5"), " aDA ")
        self.assertEqual([game.white for game in games], [True, False])
        self.assertEqual([game.rating for game in games], [2000, 2100])
        self.assertEqual([game.opponent for game in games], ["Bob", "Bob"])
        self.assertEqual(skipped, Counter())

    def test_a_player_who_is_in_no_game_is_an_error(self):
        with self.assertRaises(PlayerNotInGames):
            choose(pgn(), "Adam")

    def test_leaves_out_what_the_training_histories_left_out(self):
        text = (
            pgn(TimeControl="60+0") + pgn(TimeControl="120+1") + pgn(Variant="Atomic")
            + pgn() + pgn() + pgn("Ada", "ada", "1. c4 c5")
        )
        games, skipped = choose(text)
        self.assertEqual(len(games), 1)
        self.assertEqual(skipped, Counter({
            "bullet": 2, "non-standard start": 1, "duplicate moves": 1,
            "same name on both sides": 1,
        }))

    def test_keeps_only_the_latest_games(self):
        text = "".join(
            pgn(moves=f"1. {FIRST[day // 16]} {('a6 b6 c6 d6 e6 f6 g6 h6 a5 b5 c5 d5 e5 f5 g5 h5').split()[day % 16]}",
                UTCDate=f"2020.{1 + day // 28:02}.{1 + day % 28:02}")
            for day in range(MAX_GAMES + 3)
        )
        games, skipped = choose(text)
        self.assertEqual(len(games), MAX_GAMES)
        self.assertGreater(games[0].date, games[-1].date)
        self.assertEqual(games[-1].date, "2020.01.04")
        self.assertEqual(skipped, {f"older than the latest {MAX_GAMES}": 3})

    def test_missing_ratings_and_clocks_are_unknown_not_zero(self):
        for elo in (None, "?", "0", ""):
            with self.subTest(elo=elo):
                game = choose(pgn(WhiteElo=elo, TimeControl=None))[0][0]
                self.assertTrue(np.isnan(game.rating))
                self.assertTrue(all(row == (-1, -1, -1) for row in game.clocks))

    def test_reads_clock_times_only_when_every_move_has_one(self):
        full = "1. e4 {[%clk 0:03:00]} e5 {[%clk 0:03:00]} 2. Nf3 {[%clk 0:02:52]} Nc6 {[%clk 0:02:40]}"
        self.assertEqual(choose(pgn(moves=full))[0][0].clocks[2][2], 1000)
        half = full.replace(" {[%clk 0:02:52]}", "")
        self.assertEqual(choose(pgn(moves=half))[0][0].clocks[2][2], -1)

    def test_only_plain_web_addresses_become_links(self):
        for site, link in {
            "https://lichess.org/abcdEFGH": "https://lichess.org/abcdEFGH",
            "javascript:alert(1)": "",
            "http://lichess.org/abcdEFGH": "",
            "https://x.org/' onclick='y": "",
            "London": "",
        }.items():
            with self.subTest(site=site):
                self.assertEqual(choose(pgn(Site=site))[0][0].link, link)


class InputTests(unittest.TestCase):
    def test_a_rating_between_knots_is_interpolated_and_an_unknown_one_gets_the_benefit(self):
        usual = usual_score(np.array([1000, 2000, 2100, 3000, np.nan]), [2000, 2200], [-3.0, -1.0])
        self.assertEqual(usual.tolist(), [-3.0, -3.0, -2.0, -1.0, -1.0])

    def test_evaluation_and_live_path_share_the_correction_and_the_folder(self):
        self.assertIs(evaluate_player_verdict.usual_score, usual_score)
        self.assertEqual(evaluate_player_verdict.VERDICT_DIRECTORY, player_verdict.VERDICT_DIRECTORY)

    def test_the_moves_belong_to_the_right_side_and_have_no_second_best(self):
        games, _ = choose(random_game("Ada", "Bob", 1) + random_game("Bob", "Ada", 2))
        engine = [
            [{"centipawn_loss": 10 * (ply % 2), "evaluation": 0, "win_chance": 0.5, "mate": 0,
              "best_move_match": 0} for ply in range(len(game.moves))]
            for game in games
        ]
        sides, moves = lay_out(games, engine)
        self.assertEqual(sides["white"].tolist(), [True, False])
        self.assertEqual(moves.groupby("side")["centipawn_loss"].unique().map(list).tolist(), [[0], [10]])
        self.assertTrue((moves["gap"] == -1).all())
        self.assertEqual(sides["moves"].tolist(), moves.groupby("side").size().tolist())


class DecideTests(unittest.TestCase):
    model = PlayerModel([0.0, 0.0], [1.0, 1.0], [1.0, -1.0], 1.0, 0.0, 1.0, ["a", "time_spread"])

    def decide(self, values, **columns):
        games = choose("".join(pgn(moves=f"1. {FIRST[n % 16]} {'a6' if n < 16 else 'h6'}") for n in range(len(values))))[0]
        inputs = pd.DataFrame({"a": values, "time_spread": 0.0, "rating": 2000.0, "moves": 30, "against_usual": 0.0} | columns)
        return decide("Ada", inputs, games, Counter(bullet=2), self.model,
                      {"ok_scores": [-1.0, 0.0, 1.5, 9.0], "lowest_against_usual": -0.5})

    def test_every_answer(self):
        few = MIN_SCORED_GAMES
        for values, answer in (
            ([2.0] * few, STRONG),
            ([0.0] * few, NO_SIGNS),
            ([0.0] * (few - 1) + [9.0], SINGLE_GAME),
            ([9.0] * (few - 1), NOT_ENOUGH),
        ):
            with self.subTest(answer=answer):
                verdict = self.decide(values)
                self.assertEqual(verdict.answer, answer)
                self.assertEqual(verdict.scored_games, len(values))
                self.assertEqual(verdict.skipped, {"bullet": 2})
                json.dumps(verdict.to_dict(), allow_nan=False)
                self.assertIn("not proof", describe(verdict))

    def test_too_few_games_give_no_score_at_all(self):
        verdict = self.decide([9.0] * (MIN_SCORED_GAMES - 1))
        self.assertIsNone(verdict.score)
        self.assertEqual(verdict.games, [])

    def test_play_far_below_the_tested_players_is_not_judged(self):
        verdict = self.decide([9.0] * 12, against_usual=-0.6)
        self.assertEqual((verdict.answer, verdict.score, verdict.games), (OUTSIDE, None, []))
        self.assertEqual(self.decide([9.0] * 12, against_usual=-0.4).answer, STRONG)

    def test_compares_with_ordinary_players_and_lists_only_games_that_raise_the_score(self):
        verdict = self.decide([0.0] * 9 + [3.0, 4.0])
        self.assertEqual((verdict.ordinary_players_above, verdict.ordinary_players), (1 + (verdict.score < 1.5), 4))
        self.assertEqual([game["contribution"] > 0 for game in verdict.games], [True, True])
        self.assertGreater(verdict.games[0]["contribution"], verdict.games[1]["contribution"])

    def test_counts_games_without_clocks_or_ratings(self):
        gaps = [np.nan] * 3 + [0.0] * 9
        verdict = self.decide([0.0] * 12, time_spread=gaps, rating=[np.nan] + [2000.0] * 11)
        self.assertEqual((verdict.clocked_games, verdict.rated_games), (9, 11))


class FrozenModelTests(unittest.TestCase):
    def test_the_inputs_are_stored_and_old_files_without_them_still_load(self):
        times = mock.Mock()
        with tempfile.TemporaryDirectory() as folder, mock.patch(
            "player_model.TimeModel.load", return_value=times
        ):
            save_frozen(DecideTests.model, times, {"version": "x"}, Path(folder))
            model, _, stored = load_frozen(Path(folder))
            self.assertEqual((model, stored["version"]), (DecideTests.model, "x"))

            path = Path(folder) / "player_model.json"
            old = json.loads(path.read_text())
            del old["model"]["inputs"]
            old["game_inputs"] = ["first_z", "time_spread"]
            path.write_text(json.dumps(old))
            self.assertEqual(load_frozen(Path(folder))[0].inputs, ["first_z", "time_spread"])
            old["game_inputs"] = ["something else"]
            path.write_text(json.dumps(old))
            with self.assertRaises(ValueError):
                load_frozen(Path(folder))


@unittest.skipUnless(
    (player_verdict.VERDICT_DIRECTORY / "player_model.json").exists() and player_verdict.find_stockfish(),
    "needs the frozen models and Stockfish",
)
class RealModelTests(unittest.TestCase):
    """The whole path. Also catches PyTorch and XGBoost meeting in one process."""

    def test_the_same_games_get_the_same_answer_twice(self):
        text = "".join(random_game("Ada", "Bob", seed) for seed in range(MIN_SCORED_GAMES))
        model, times, stored = load_frozen(player_verdict.VERDICT_DIRECTORY)
        runs = []
        for workers in (2, 4):
            games, _ = choose(text)
            sides, moves = lay_out(games, player_verdict.analyse(
                games, player_verdict.find_stockfish(), workers, lambda done, total: None))
            runs.append(player_verdict.game_inputs(sides, moves, times, stored))
        pd.testing.assert_frame_equal(*runs)
        self.assertFalse(runs[0][["side_xgboost_by_rating", "side_nnue_by_rating"]].isna().any(axis=None))
        # Random moves are unlike any person's, and the game models score that high.
        verdict = decide("Ada", runs[0], games, Counter(), model, stored)
        self.assertEqual(verdict.answer, OUTSIDE)


if __name__ == "__main__":
    unittest.main()
