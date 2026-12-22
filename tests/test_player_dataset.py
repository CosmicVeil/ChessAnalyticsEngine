import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import chess
import chess.engine
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


MODEL_DIRECTORY = str(Path(__file__).resolve().parents[1] / "ml-model")
if MODEL_DIRECTORY not in sys.path:
    sys.path.insert(0, MODEL_DIRECTORY)

import analyse_player_games  # noqa: E402
import fetch_player_games  # noqa: E402
import lichess_api  # noqa: E402
import player_dataset  # noqa: E402
from fetch_bot_games import bot_side, strong_bots  # noqa: E402
from fetch_player_labels import names_to_look_up, pgn_players  # noqa: E402
from match_players import (  # noqa: E402
    History,
    assign_partners,
    choose_partners,
    cut_to_one_shape,
    histories,
    mismatch_cost,
    sample_sightings,
    speed_of,
    top_up_jobs,
)
from player_split import player_split  # noqa: E402
from validate_player_dataset import matching_auc, recomputed_mismatches  # noqa: E402


def lichess_game(game_id="g1", white="ann", black="bob", sans="e4 e5 Nf3", **extra):
    """A game as the Lichess export sends it."""
    numbered = [
        f"{ply // 2 + 1}. {san}" if ply % 2 == 0 else san for ply, san in enumerate(sans.split())
    ]
    headers = extra.pop("headers", "")
    return {
        "id": game_id,
        "variant": "standard",
        "speed": "blitz",
        "status": "resign",
        "rated": True,
        "createdAt": 1000,
        "players": {
            "white": {"user": {"id": white}, "rating": 2100},
            "black": {"user": {"id": black}, "rating": 2000},
        },
        "clock": {"initial": 180, "increment": 2},
        "pgn": f'[White "{white}"]\n[Black "{black}"]\n[WhiteElo "2100"]\n[BlackElo "2000"]\n'
        f'{headers}\n{" ".join(numbered)} *\n',
    } | extra


class SplitTests(unittest.TestCase):
    def test_letter_case_does_not_matter_and_the_result_is_fixed(self):
        # Pinned values: if they change, the locked set was reshuffled.
        self.assertEqual(player_split("player1", set()), player_split("PLAYER1", set()))
        splits = [player_split(f"player{n}", set()) for n in range(12)]
        self.assertEqual([n for n, split in enumerate(splits) if split == "locked"], [1])

    def test_about_a_fifth_is_locked(self):
        locked = sum(player_split(f"p{n}", set()) == "locked" for n in range(5000))
        self.assertAlmostEqual(locked / 5000, 0.2, delta=0.02)

    def test_explored_players_are_never_locked(self):
        explored = {f"p{n}" for n in range(200)}
        self.assertEqual({player_split(f"P{n}", explored) for n in range(200)}, {"development"})


class ApiRuleTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        (self.folder / "excluded.txt").write_text("Me_Myself\n")
        for name, value in {
            "EXCLUDED_PATH": self.folder / "excluded.txt",
            "BYTES_PATH": self.folder / "bytes.txt",
            "DATA_DIRECTORY": self.folder,
            "MIN_FREE_BYTES": 0,
        }.items():
            patch = mock.patch.object(lichess_api, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def test_an_excluded_name_is_never_sent(self):
        with mock.patch("urllib.request.urlopen") as urlopen:
            with self.assertRaises(ValueError):
                lichess_api.fetch("/api/users", ["ann", "ME_MYSELF"])
        urlopen.assert_not_called()

    def test_a_missing_exclusion_file_stops_everything(self):
        (self.folder / "excluded.txt").unlink()
        with mock.patch("urllib.request.urlopen") as urlopen:
            with self.assertRaises(FileNotFoundError):
                lichess_api.fetch("/api/users", ["ann"])
        urlopen.assert_not_called()

    def test_the_download_budget_is_enforced(self):
        (self.folder / "bytes.txt").write_text(str(lichess_api.MAX_TOTAL_BYTES))
        with mock.patch("urllib.request.urlopen") as urlopen:
            with self.assertRaises(SystemExit):
                lichess_api.fetch("/api/users", ["ann"])
        urlopen.assert_not_called()

    def test_repeated_rate_limits_wait_at_least_a_minute_then_stop(self):
        error = lichess_api.urllib.error.HTTPError("", 429, "", {}, None)
        with (
            mock.patch("urllib.request.urlopen", side_effect=error) as urlopen,
            mock.patch("time.sleep") as sleep,
            mock.patch.object(lichess_api, "_pause_seconds", 1.0),
            mock.patch("builtins.print"),
        ):
            with self.assertRaises(lichess_api.urllib.error.HTTPError):
                lichess_api.fetch("/api/users", ["ann"])
        self.assertEqual(urlopen.call_count, 1 + len(lichess_api.RATE_LIMIT_WAITS))
        self.assertGreaterEqual(min(call.args[0] for call in sleep.call_args_list), 60)


class LabelNamesTests(unittest.TestCase):
    def test_names_come_from_the_player_headers(self):
        lines = ['[White "Ann"]\n', '[Black "Carlsen, Magnus"]\n', '[Event "Bob"]\n', "1. e4\n"]
        self.assertEqual(pgn_players(lines), ["Ann"])

    def test_known_excluded_and_repeated_names_are_skipped(self):
        names = names_to_look_up(["Ann", "ann", "Bob", "Me", "Cy"], ["BOB"], {"me"})
        self.assertEqual([name.lower() for name in names], ["ann", "cy"])


class DownloadTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.games = Path(folder.name) / "games.jsonl"
        self.fetches = Path(folder.name) / "fetches.jsonl"
        fakes = {"excluded_names": lambda: {"me"}, "downloaded_bytes": lambda: 0}
        for name, value in fakes.items():
            patch = mock.patch.object(fetch_player_games, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def download(self, names, games):
        asked = []

        def history(name, overrides):
            asked.append(name)
            return games

        with mock.patch("builtins.print"):
            fetch_player_games.download(
                {name: {} for name in names}, self.games, self.fetches, history
            )
        return asked

    def stored(self, path):
        return [json.loads(line) for line in path.read_text().splitlines()]

    def test_a_shared_game_is_stored_once_but_listed_for_both(self):
        self.download(["Ann", "Bob"], [lichess_game()])
        self.assertEqual(len(self.stored(self.games)), 1)
        self.assertEqual([r["games"] for r in self.stored(self.fetches)], [["g1"], ["g1"]])

    def test_a_second_run_skips_finished_players_and_repairs_a_cut_line(self):
        self.download(["Ann"], [lichess_game()])
        with self.games.open("a") as handle:
            handle.write('{"id": "cut of')
        self.assertEqual(self.download(["Ann", "Bob"], [lichess_game("g2")]), ["Bob"])
        self.assertEqual([game["id"] for game in self.stored(self.games)], ["g1", "g2"])

    def test_an_older_window_of_the_same_player_is_a_new_fetch(self):
        self.download(["Ann"], [lichess_game()])
        with mock.patch("builtins.print"):
            fetch_player_games.download(
                {"ann": {"until": 5}}, self.games, self.fetches, lambda *_: [lichess_game("g2")]
            )
        self.assertEqual([r["games"] for r in self.stored(self.fetches)], [["g1"], ["g2"]])

    def test_the_excluded_account_is_neither_fetched_nor_kept_as_an_opponent(self):
        asked = self.download(["Me", "Ann"], [lichess_game(black="me")])
        self.assertEqual(asked, ["Ann"])
        self.assertEqual(self.stored(self.games), [])


class BotGameTests(unittest.TestCase):
    def test_the_bot_side_is_known_only_against_a_person(self):
        game = lichess_game()
        self.assertIsNone(bot_side(game))
        game["players"]["black"]["user"]["title"] = "BOT"
        self.assertEqual(bot_side(game), "black")
        game["players"]["white"]["user"]["title"] = "BOT"
        self.assertIsNone(bot_side(game))
        anonymous = lichess_game()
        anonymous["players"] = {
            "white": {"user": {"id": "engine", "title": "BOT"}, "rating": 2500}, "black": {}
        }
        self.assertIsNone(bot_side(anonymous))

    def test_only_established_strong_bots_are_used(self):
        def user(name, rating, games, title="BOT"):
            perfs = {"blitz": {"rating": rating, "games": games}}
            return {"username": name, "title": title, "perfs": perfs}

        users = [user("strong", 2500, 500), user("weak", 1500, 500), user("new", 2500, 3),
                 user("person", 2500, 500, title="GM")]
        self.assertEqual(strong_bots(users), ["strong"])


class ClockTests(unittest.TestCase):
    def test_time_spent_adds_the_increment_back(self):
        rows = player_dataset.clock_rows([18000, 18000, 17700, 18100], 4, 18000, 200)
        self.assertEqual(rows[0], (-1, 18000, -1))
        self.assertEqual(rows[2], (18000, 17700, 500))
        self.assertEqual(rows[3], (18000, 18100, 100))

    def test_a_berserking_side_gets_no_increment(self):
        rows = player_dataset.clock_rows([9000, 18000, 8800, 18000], 4, 18000, 200)
        self.assertEqual(rows[2][2], 200)
        self.assertEqual(rows[3][2], 200)

    def test_a_zero_first_clock_is_not_a_berserk(self):
        self.assertFalse(player_dataset.is_berserk(0, 18000))
        self.assertFalse(player_dataset.is_berserk(0, 0))
        self.assertTrue(player_dataset.is_berserk(9003, 18000))

    def test_engine_results_are_joined_by_game(self):
        game = lichess_game()
        engine = {"id": "g1"} | {key: [1, 2, 3] for key in player_dataset.ENGINE_KEYS}
        with tempfile.TemporaryDirectory() as folder:
            games_path, engine_path = Path(folder) / "g.jsonl", Path(folder) / "e.jsonl"
            games_path.write_text(json.dumps(game) + "\n")
            engine_path.write_text(json.dumps(engine) + "\n")
            with (
                mock.patch.object(player_dataset, "load_explored", return_value={"ann", "bob"}),
                mock.patch("builtins.print"),
            ):
                table, columns = player_dataset.build(games_path, engine_path, workers=1)
        self.assertEqual(table["id"].tolist(), ["g1"])
        self.assertFalse(table["crosses_split"][0])
        self.assertEqual(columns["gap"].tolist(), [1, 2, 3])
        self.assertEqual(columns["move_number"].tolist(), [1, 2, 3])

    def test_a_history_keeps_the_side_the_player_had(self):
        table = pd.DataFrame({"id": ["g1"], "white": ["ann"], "black": ["bob"]})
        chosen = pd.DataFrame({"player": ["bob", "bob"], "id": ["g1", "skipped"]})
        links = player_dataset.player_games(chosen, table)
        self.assertEqual(links.to_numpy().tolist(), [["bob", "g1", False]])

    def test_missing_clocks_are_marked_missing(self):
        self.assertEqual(player_dataset.clock_rows([], 2, 18000, 0), [(-1, -1, -1)] * 2)


class ExtractTests(unittest.TestCase):
    def test_ratings_and_moves_are_read_from_the_mover_s_side(self):
        result = player_dataset.extract(lichess_game())
        self.assertIsNone(result["problem"])
        self.assertEqual(result["moves"], ["e2e4", "e7e5", "g1f3"])
        self.assertEqual([row[4] for row in result["rows"]], [100, -100, 100])

    def test_variants_and_custom_starts_are_refused(self):
        custom = lichess_game(headers='[FEN "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"]\n', sans="e4")
        self.assertEqual(player_dataset.extract(custom)["problem"], "non-standard start")
        variant = lichess_game(variant="threeCheck")
        self.assertEqual(player_dataset.extract(variant)["problem"], "non-standard start")

    def test_repeated_moves_are_counted_as_duplicates(self):
        skipped = Counter()
        results = [player_dataset.extract(lichess_game(name)) for name in ("a", "b")]
        kept = list(player_dataset.unique_games(results, skipped))
        self.assertEqual([result["info"]["id"] for result in kept], ["a"])
        self.assertEqual(skipped, {"duplicate moves": 1})

    def test_moves_are_joined_to_their_game(self):
        table = pd.DataFrame({"id": ["a", "b"], "plies": [2, 1]})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "moves.npz"
            np.savez(path, evaluation=np.array([0, 100, -1000], dtype=np.int16))
            moves = player_dataset.load_moves(table, path)
        self.assertEqual(moves["id"].tolist(), ["a", "a", "b"])
        self.assertAlmostEqual(moves["win_chance"][0], 50)
        self.assertLess(moves["win_chance"][2], 3)


class GapTests(unittest.TestCase):
    MIDDLEGAME = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 20"

    def gap(self, best, second, evaluation=0, fen=MIDDLEGAME, played="f1b5"):
        def line(score, uci):
            relative = chess.engine.PovScore(score, chess.WHITE)
            return {"score": relative, "pv": [chess.Move.from_uci(uci)]}

        engine = mock.Mock()
        engine.analyse.return_value = [line(best, "f1b5"), line(second, "f1c4")]
        with mock.patch.object(analyse_player_games, "_gap_engine", engine):
            return analyse_player_games.gap_before_move(chess.Board(fen), evaluation, played)

    def test_the_gap_is_the_lead_of_the_best_move(self):
        cp = chess.engine.Cp
        self.assertEqual(self.gap(cp(150), cp(30)), (120, 1))
        self.assertEqual(self.gap(cp(150), cp(30), played="f1c4"), (120, 0))
        self.assertEqual(self.gap(chess.engine.Mate(2), cp(400)), (600, 1))

    def test_it_is_left_out_where_it_says_nothing(self):
        cp = chess.engine.Cp
        self.assertEqual(self.gap(cp(9), cp(1), fen=chess.STARTING_FEN), (-1, -1))
        self.assertEqual(self.gap(cp(9), cp(1), evaluation=-1000), (-1, -1))
        one_legal_move = "7k/8/8/8/8/8/6q1/7K w - - 0 40"
        self.assertEqual(self.gap(cp(9), cp(1), fen=one_legal_move), (-1, -1))


DAY = 24 * 3600 * 1000


def history(count=50, rating=2200, speed="blitz", last_day=100, bot=False):
    """A player's games, newest first, one per hour."""
    return pd.DataFrame(
        {
            "id": [f"{rating}-{last_day}-{n}" for n in range(count)],
            "rating": rating,
            "speed": speed,
            "date": [last_day * DAY - n * 3600 * 1000 for n in range(count)],
            "bot": bot,
        }
    )


class MatchingTests(unittest.TestCase):
    def test_speed_names_follow_lichess(self):
        controls = ("60+0", "180+0", "300+3", "600+0", "1800+0", "-")
        names = [speed_of(control) for control in controls]
        self.assertEqual(names, ["bullet", "blitz", "blitz", "rapid", "classical", ""])

    def test_partners_share_split_and_speed_and_played_at_the_same_time(self):
        rows = [
            ("too_early", "blitz", 2201, 90 * DAY, "locked"),
            ("near", "blitz", 2210, 99 * DAY, "locked"),
            ("other_split", "blitz", 2201, 99 * DAY, "development"),
            ("other_speed", "rapid", 2201, 99 * DAY, "locked"),
            ("too_strong", "blitz", 2300, 99 * DAY, "locked"),
            ("too_late", "blitz", 2201, 110 * DAY, "locked"),
        ]
        candidates = pd.DataFrame(rows, columns=["player", "speed", "rating", "date", "split"])
        candidates["activity"] = 3.0
        self.assertEqual(choose_partners(history(), 3.0, "locked", 5, candidates), ["near"])

    def test_similar_activity_beats_a_slightly_closer_rating(self):
        candidates = pd.DataFrame(
            {"player": ["busy", "alike"], "speed": "blitz", "rating": [2200, 2210],
             "date": 99 * DAY, "split": "locked", "activity": [8.0, 3.0]}
        )
        self.assertEqual(choose_partners(history(), 3.0, "locked", 1, candidates), ["alike"])

    def test_a_partner_must_really_be_similar(self):
        marked = History(history(80))
        self.assertAlmostEqual(mismatch_cost(marked, History(history())), 0)
        self.assertLess(mismatch_cost(marked, History(history(rating=2240))), 1)
        slow = history(50)
        slow["date"] = 100 * DAY - np.arange(50) * 10 * 3600 * 1000
        for name, games in {
            "rating": history(rating=2300),
            "count": history(30),
            "end too early": history(last_day=97),
            "time span": slow,
        }.items():
            self.assertEqual(mismatch_cost(marked, History(games)), np.inf, name)

    def test_partners_are_shared_out_without_reuse(self):
        marked = {"m1": History(history(rating=2200)), "m2": History(history(rating=2260))}
        ratings = {"a": 2200, "b": 2220, "c": 2250, "d": 2270, "far": 2500}
        partners = {name: History(history(rating=rating)) for name, rating in ratings.items()}
        result = assign_partners(marked, partners)
        self.assertEqual({name: sorted(found) for name, found in result.items()},
                         {"m1": ["a", "b"], "m2": ["c", "d"]})

    def test_a_missing_partner_leaves_a_gap(self):
        result = assign_partners(
            {"m": History(history())},
            {"a": History(history()), "far": History(history(rating=2500))},
        )
        self.assertEqual(result, {"m": ["a"]})

    def test_a_group_ends_up_with_one_speed_end_and_count(self):
        mixed = pd.concat([history(40, last_day=99), history(20, last_day=99, speed="rapid")])
        group = cut_to_one_shape([history(80), history(60, last_day=99), mixed])
        self.assertEqual([len(games) for games in group], [40, 40, 40])
        self.assertEqual({speed for games in group for speed in games["speed"]}, {"blitz"})
        self.assertLessEqual(max(games["date"].max() for games in group), 99 * DAY)

    def test_only_a_single_full_window_is_topped_up(self):
        marked = {"full": history(50), "short": history(20), "done": history(80)}
        fetches = [
            {"player": "Full", "games": ["x"] * 50},
            {"player": "short", "games": ["x"] * 20},
            {"player": "done", "games": ["x"] * 50},
            {"player": "done", "games": ["x"] * 30},
        ]
        jobs = top_up_jobs(marked, fetches)
        self.assertEqual(jobs["player"].tolist(), ["full"])
        self.assertEqual(jobs["max"].tolist(), [30])
        self.assertEqual(jobs["until"].tolist(), [100 * DAY - 49 * 3600 * 1000])

    def test_a_history_only_uses_the_players_own_side_and_each_game_once(self):
        games = {"g": [("ann", 2100, "blitz", 5, False), ("bob", 1500, "blitz", 5, False)]}
        fetches = [{"player": "Ann", "games": ["g", "unusable"]}, {"player": "ann", "games": ["g"]}]
        table = histories(fetches, games)
        self.assertEqual(list(table), ["ann"])
        self.assertEqual(table["ann"]["rating"].tolist(), [2100])

    def test_sightings_from_pgn_headers(self):
        lines = ['[Event "x"]\n', '[White "Ann"]\n', '[Black "Rob"]\n', '[Date "2020.06.01"]\n',
                 '[WhiteElo "2400"]\n', '[BlackElo "2500"]\n', '[TimeControl "180+0"]\n',
                 '[BlackTitle "BOT"]\n', "\n", "1. e4 *\n"]
        sightings = sample_sightings(lines)
        self.assertEqual(
            [s[:3] for s in sightings], [("ann", 2400, "blitz"), ("rob", 2500, "blitz")]
        )
        self.assertEqual([s[4] for s in sightings], [False, True])


class ValidationTests(unittest.TestCase):
    def histories(self, marked_advantage):
        rng = np.random.default_rng(0)
        pair = np.repeat(np.arange(200), 3)
        marked = np.arange(600) % 3 == 0
        rating = rng.normal(0, 1, 200)[pair] + rng.normal(0, 0.3, 600)
        return pd.DataFrame(
            {
                "status": np.where(marked, "marked", "ok"),
                "pair": pair,
                "rating": rating + marked_advantage * marked,
            }
        )

    def test_the_matching_check_passes_matched_and_catches_unmatched_players(self):
        model = LogisticRegression()
        matched = np.mean(matching_auc(self.histories(0), ["rating"], model))
        self.assertTrue(0.45 <= matched <= 0.55, matched)
        self.assertGreater(np.mean(matching_auc(self.histories(1), ["rating"], model)), 0.6)

    def test_a_changed_stored_value_is_noticed(self):
        game = lichess_game(clocks=[18000, 18000, 17000])
        result = player_dataset.extract(game)
        columns = player_dataset.MOVE_FEATURES + player_dataset.CLOCK_COLUMNS
        moves = pd.DataFrame(
            [a + b for a, b in zip(result["rows"], result["clocks"], strict=True)], columns=columns
        ).assign(id="g1")
        self.assertEqual(recomputed_mismatches({"g1": game}, moves), [])
        moves.loc[1, "clock_after"] += 1
        self.assertEqual(recomputed_mismatches({"g1": game}, moves), ["g1"])


if __name__ == "__main__":
    unittest.main()
