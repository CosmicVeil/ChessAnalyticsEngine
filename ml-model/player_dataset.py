"""Turn downloaded Lichess games into the tables the player model learns from.

The non-engine features come from ``add_games.move_feature_rows``, the same
code that built the game models' dataset, applied to the game's PGN. The clock
columns are new. Lichess's JSON has clocks in hundredths of a second, while the
PGN rounds them to whole seconds, so clocks are read from the JSON.

It writes three files to ``player_data/``:

* ``game_table.csv``: one row per game (players, ratings, result, date, splits)
* ``moves.npz``: one row per move, as columns; ``load_moves`` makes a DataFrame
* ``player_games.csv``: which games form each selected player's history, and
  which side they had. A game can be in two players' histories.

A game stays out of the tables when ``game_problem`` gives a reason. The
reasons are counted, not hidden.

Usage (from ml-model/), after analyse_player_games.py:
    ../.venv/bin/python player_dataset.py
"""

import argparse
import hashlib
import io
import multiprocessing
import os
from collections import Counter
from pathlib import Path

import chess.pgn
import numpy as np
import pandas as pd

from add_games import MOVE_FEATURES, move_feature_rows, skip_reason
from engine_features import win_chance
from fetch_player_games import GAMES_PATH, read_lines
from match_players import CHOSEN_PATH
from player_split import DATA_DIRECTORY, load_explored, player_split


GAME_TABLE_PATH = DATA_DIRECTORY / "game_table.csv"
PLAYER_GAMES_PATH = DATA_DIRECTORY / "player_games.csv"
MOVES_PATH = DATA_DIRECTORY / "moves.npz"
ENGINE_PATH = DATA_DIRECTORY / "engine.jsonl"
CLOCK_COLUMNS = ["clock_before", "clock_after", "time_spent"]
ENGINE_KEYS = ["centipawn_loss", "evaluation", "mate", "best_move_match", "gap", "gap_best_match"]
NO_VALUE = -1  # For clocks and gaps, which are never negative.


def is_berserk(first_clock: int, initial: int) -> bool:
    """A berserking player halves their clock and gives up the increment.

    Lichess does not say so in the export, but clocks do not run on the first
    move, so a first clock near half the starting time gives it away.
    """
    return 0.45 * initial < first_clock < 0.55 * initial


def clock_rows(clocks: list[int], plies: int, initial: int, increment: int) -> list[tuple]:
    """``CLOCK_COLUMNS`` per move, in centiseconds; ``initial`` too.

    ``time_spent`` adds back the increment, which ``clock_after`` includes. It
    is ``NO_VALUE`` on each side's first move, where the clock has not started,
    and never below 0 (an opponent can give extra time).
    """
    if len(clocks) < plies:
        return [(NO_VALUE, NO_VALUE, NO_VALUE)] * plies
    rows = []
    for ply in range(plies):
        after = clocks[ply]
        if ply < 2:
            rows.append((NO_VALUE, after, NO_VALUE))
            continue
        before = clocks[ply - 2]
        gain = 0 if is_berserk(clocks[ply % 2], initial) else increment
        rows.append((before, after, max(0, before - after + gain)))
    return rows


def parse_game(game: dict) -> tuple[chess.pgn.Game, list[tuple], str | None]:
    """The parsed PGN, its ``MOVE_FEATURES`` rows, and why to skip it, if so."""
    parsed = chess.pgn.read_game(io.StringIO(game["pgn"]))
    rows, played_on = move_feature_rows(parsed)
    problem = skip_reason(parsed, rows, played_on)
    if problem is None and game["variant"] != "standard":
        problem = "non-standard start"
    return parsed, rows, problem


def extract(game: dict) -> dict:
    """Everything known about one game before the engine looks at it."""
    parsed, rows, problem = parse_game(game)
    moves = [move.uci() for move in parsed.mainline_moves()]
    sides = {}
    for color, side in game["players"].items():
        user = side.get("user", {})
        sides |= {
            f"{color}": user.get("id", ""),
            f"{color}_title": user.get("title", ""),
            f"{color}_rating": side.get("rating", 0),
            f"{color}_provisional": bool(side.get("provisional")),
        }
    clock = game.get("clock", {"initial": 0, "increment": 0})
    initial, increment = clock["initial"] * 100, clock["increment"] * 100
    clocks = game.get("clocks", [])
    return {
        "info": {
            "id": game["id"],
            **sides,
            "winner": game.get("winner", "draw"),
            "status": game["status"],
            "speed": game["speed"],
            "source": game.get("source", ""),
            "rated": game["rated"],
            "date": game["createdAt"],
            "initial": clock["initial"],
            "increment": clock["increment"],
            "white_berserk": bool(clocks) and is_berserk(clocks[0], initial),
            "black_berserk": len(clocks) > 1 and is_berserk(clocks[1], initial),
            "plies": len(rows),
            "bot_side": game.get("bot_side", ""),
        },
        "rows": rows,
        "clocks": clock_rows(clocks, len(rows), initial, increment),
        "moves": moves,
        "fingerprint": hashlib.sha256(" ".join(moves).encode()).digest(),
        "problem": problem,
    }


def unique_games(results, skipped: Counter):
    """Drop games with a problem, and repeats of the same moves."""
    seen = set()
    for result in results:
        problem = result["problem"]
        if problem is None and result["fingerprint"] in seen:
            problem = "duplicate moves"
        if problem:
            skipped[problem] += 1
            continue
        seen.add(result["fingerprint"])
        yield result


def build(games_path: Path, engine_path: Path, workers: int) -> tuple[pd.DataFrame, dict]:
    """Join games, clocks and engine results; games without engine data wait."""
    engine = {}
    for record in read_lines(engine_path):
        engine[record["id"]] = {
            key: np.asarray(record[key], dtype=np.int16) for key in ENGINE_KEYS
        }
    games = (game for game in read_lines(games_path) if game["id"] in engine)
    explored, skipped = load_explored(), Counter()
    table, columns = [], {name: [] for name in MOVE_FEATURES + CLOCK_COLUMNS + ENGINE_KEYS}
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for result in unique_games(pool.imap(extract, games, chunksize=50), skipped):
            info = result["info"]
            splits = {
                color: player_split(info[color], explored) for color in ("white", "black")
            }
            # Such a game would show a locked player to the training data.
            crosses = splits["white"] != splits["black"]
            table.append(
                info
                | {f"{color}_split": split for color, split in splits.items()}
                | {"crosses_split": crosses}
            )
            values = np.asarray(
                [a + b for a, b in zip(result["rows"], result["clocks"], strict=True)],
                dtype=np.int32,
            )
            for index, name in enumerate(MOVE_FEATURES + CLOCK_COLUMNS):
                columns[name].append(values[:, index])
            for name in ENGINE_KEYS:
                if len(engine[info["id"]][name]) != len(values):
                    raise ValueError(f"engine results do not line up for game {info['id']}")
                columns[name].append(engine[info["id"]][name])
    print(f"{len(table)} games kept; skipped {dict(skipped)}", flush=True)
    return pd.DataFrame(table), {name: np.concatenate(parts) for name, parts in columns.items()}


def player_games(chosen: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Add each player's side to their chosen games, dropping unusable games."""
    white, black = (
        dict(zip(table["id"], table[color], strict=True)) for color in ("white", "black")
    )
    rows = [
        (player, game_id, white[game_id] == player)
        for player, game_id in chosen[["player", "id"]].itertuples(index=False)
        if game_id in white and player in (white[game_id], black[game_id])
    ]
    return pd.DataFrame(rows, columns=["player", "id", "white"])


def load_moves(table: pd.DataFrame, moves_path: Path = MOVES_PATH) -> pd.DataFrame:
    """One row per move with its game ID, in the order of ``table`` (all of it)."""
    with np.load(moves_path) as stored:
        moves = pd.DataFrame({name: stored[name] for name in stored.files})
    moves.insert(0, "id", np.repeat(table["id"].to_numpy(), table["plies"]))
    # A formula of the evaluation, so it is computed rather than stored.
    chances = np.array([win_chance(value) for value in range(-1000, 1001)])
    moves["win_chance"] = chances[moves["evaluation"].to_numpy() + 1000]
    return moves


def load_game_table(path: Path = GAME_TABLE_PATH) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--prefix", default="", help="'bot_' builds the bot games instead")
    args = parser.parse_args()

    def path(name: Path) -> Path:
        return name.with_name(args.prefix + name.name)

    table, columns = build(path(GAMES_PATH), path(ENGINE_PATH), args.workers)
    table.to_csv(path(GAME_TABLE_PATH), index=False)
    np.savez_compressed(path(MOVES_PATH), **columns)
    if not args.prefix:
        chosen = pd.read_csv(CHOSEN_PATH, keep_default_na=False)
        links = player_games(chosen, table)
        links.to_csv(PLAYER_GAMES_PATH, index=False)
    print(
        f"wrote {len(table)} games, {len(columns['move_number'])} moves; "
        f"{int(table['crosses_split'].sum())} games join a locked and a development player"
    )


if __name__ == "__main__":
    main()
