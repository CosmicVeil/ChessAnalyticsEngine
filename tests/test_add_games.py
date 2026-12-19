import io
import sys
import tempfile
import unittest
from pathlib import Path

import chess
import chess.pgn
import pandas as pd


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIRECTORY = str(REPOSITORY_ROOT / "ml-model")
if MODEL_DIRECTORY not in sys.path:
    sys.path.insert(0, MODEL_DIRECTORY)

import add_games  # noqa: E402


def game(moves: str, **headers) -> chess.pgn.Game:
    headers = {"White": "A", "Black": "B", "WhiteElo": "2500", "BlackElo": "2300", **headers}
    tags = "".join(f'[{key} "{value}"]\n' for key, value in headers.items())
    return chess.pgn.read_game(io.StringIO(f"{tags}\n{moves}\n"))


def rows(parsed: chess.pgn.Game) -> list[dict]:
    values, _ = add_games.move_feature_rows(parsed)
    return [dict(zip(add_games.MOVE_FEATURES, row)) for row in values]


def skip_reason(parsed: chess.pgn.Game) -> str | None:
    values, played_on = add_games.move_feature_rows(parsed)
    return add_games.skip_reason(parsed, values, played_on)


class MoveFeatureTests(unittest.TestCase):
    def test_capturing_a_queen_swings_material_by_ten(self):
        queen_taken = rows(game("1. e4 e5 2. Qh5 Nf6 3. a3 Nxh5 *"))[-1]
        self.assertEqual(queen_taken["material_balance"], -10)
        self.assertEqual(queen_taken["material_swings"], 10)

    def test_pieces_and_rating_gap_belong_to_the_mover(self):
        moves = rows(game("1. e4 e5 2. Qh5 Nf6 3. a3 Nxh5 4. a4 *"))
        self.assertEqual([row["rating_diff"] for row in moves[:2]], [200, -200])
        self.assertEqual(moves[5]["num_major_pieces"], 3)
        self.assertEqual(moves[6]["num_major_pieces"], 2)
        self.assertEqual(moves[6]["num_minor_pieces"], 4)

    def test_complexity_counts_the_opponents_replies(self):
        self.assertEqual(rows(game("1. e4 *"))[0]["complexity_score"], 20)

    def test_bad_ratings_become_zero_one_at_a_time(self):
        self.assertEqual(rows(game("1. e4 *", BlackElo="?"))[0]["rating_diff"], 2500)
        self.assertEqual(add_games.go_atoi(None), 0)
        self.assertEqual(add_games.go_atoi("25 00"), 0)
        self.assertEqual(add_games.go_atoi("-5"), -5)

    def test_time_delta_is_the_drop_since_the_previous_move(self):
        clocked = game("1. e4 { [%clk 0:03:00] } e5 { [%clk 0:02:58] } 2. d4 *")
        self.assertEqual([row["time_delta"] for row in rows(clocked)], [0, 2, 178])


class SkipTests(unittest.TestCase):
    def test_ordinary_game_is_kept(self):
        self.assertIsNone(skip_reason(game("1. e4 e5 *")))

    def test_games_the_live_pipeline_cannot_score_are_skipped(self):
        fen = "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"
        self.assertEqual(
            skip_reason(game("1. e4 *", SetUp="1", FEN=fen)), "non-standard start"
        )
        self.assertEqual(
            skip_reason(game("1. e4 *", Variant="Chess960")), "non-standard start"
        )
        self.assertEqual(skip_reason(game("*")), "no moves")
        self.assertEqual(skip_reason(game("1. e4 *", White="?", Black="?")), "headers lost")

    def test_play_after_fivefold_repetition_is_skipped(self):
        shuffle = "Nf3 Nf6 Ng1 Ng8 " * 4
        # The fifth occurrence of the start position ends the game in Go.
        self.assertIsNone(skip_reason(game(shuffle + "*")))
        self.assertEqual(
            skip_reason(game(shuffle + "e4 *")), "played on after an automatic draw"
        )


class DatasetTests(unittest.TestCase):
    def test_numbering_matches_python_chess_on_a_malformed_pgn(self):
        one = '[Event "x"]\n[White "A"]\n[Black "B"]\n\n1. e4 *\n'
        text = one + "\n" + one + one + "\n" + one  # no blank line after game 2
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "games.pgn"
            path.write_text(text, encoding="utf-8")
            parts = list(add_games.read_game_texts("Clean", path))
            stream = io.StringIO(text)
            expected = [chess.pgn.read_game(stream) for _ in range(4)]
        self.assertEqual([number for _, number, _ in parts], [1, 2, 3, 4])
        for part, reference in zip(parts, expected, strict=True):
            result = add_games.extract_game(part)
            self.assertIn(reference.headers["White"] + " vs. ", result["game_id"])
            self.assertEqual(len(result["rows"]), 1)

    def test_mismatch_names_the_first_difference(self):
        result = add_games.extract_game(("Clean", 7, '[White "A"]\n[Black "B"]\n\n1. e4 *\n'))
        expected = pd.DataFrame(result["rows"], columns=add_games.MOVE_FEATURES)
        self.assertIsNone(add_games.mismatch(result, "A vs. B #7 Clean", expected))
        self.assertIn("ID is", add_games.mismatch(result, "A vs. C #7 Clean", expected))
        expected.loc[0, "complexity_score"] += 1
        self.assertIn("dataset has", add_games.mismatch(result, "A vs. B #7 Clean", expected))

    def test_new_rows_carry_the_label_and_the_dataset_columns(self):
        result = add_games.extract_game(("Cheating", 7, '[White "A"]\n[Black "B"]\n\n1. e4 *\n'))
        columns = ["game_id", *add_games.MOVE_FEATURES, "GameID", "Cheating", "mate"]
        frame = add_games.new_rows([result], columns)
        self.assertEqual(frame.columns.tolist(), columns)
        self.assertEqual(frame.loc[0, "GameID"], "A vs. B #7 Cheating")
        self.assertEqual(frame.loc[0, "Cheating"], 1)
        self.assertEqual(frame.loc[0, "mate"], 0)


if __name__ == "__main__":
    unittest.main()
