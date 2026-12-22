"""Look longer at the few positions that decide whether a side is suspicious.

The stored features come from 5,000-node searches. In a pilot on 12,000
positions, a move compared with a 60,000-node search told bots from people
about twice as well (0.062 against 0.032 nats per move), because strong bots
agree with the deeper search more often and people do not. ``NODES`` is a little
lower to fit the time available. Searching all
2.5 million positions that deeply would take most of a day, so ``side_scorer.py`` picks
sides that already look unusual, and the positions in them where the played
move says most.

Each position starts with an empty hash table, so unlike the first pass, the
result does not depend on what was searched before it.

Reads positions (``id``, ``move_number``) from one or more CSV files and
appends to ``deep_engine.jsonl``. Positions already there are skipped, so it can
be stopped and rerun.

Usage (from ml-model/):
    caffeinate -i ../.venv/bin/python deep_search.py player_data/deep_positions.csv
"""

import argparse
import json
import multiprocessing
import os
import shutil
import time
from pathlib import Path

import chess
import chess.engine
import pandas as pd

from engine_features import EVALUATION_CLAMP, clamp_centipawns
from fetch_player_games import GAMES_PATH, drop_partial_line, read_lines
from player_dataset import DATA_DIRECTORY, parse_game


DEEP_PATH = DATA_DIRECTORY / "deep_engine.jsonl"
BOT_GAMES_PATH = GAMES_PATH.with_name("bot_games.jsonl")
NODES = 50_000
DEEP_COLUMNS = ["id", "move_number", "best_move_match", "centipawn_loss", "gap", "lead"]

_engine = None


def _start_engine(stockfish_path: str) -> None:
    global _engine
    _engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    _engine.configure({"Threads": 1, "Hash": 16})


def _score(line: dict) -> int:
    score = line["score"].relative
    return clamp_centipawns(score.score(), score.mate())


def deep_features(engine, board: chess.Board, played: chess.Move) -> tuple[int, int, int, int]:
    """Best-move match, loss, gap and lead of ``played``, for the mover.

    A move outside the best two gets a search of its own, so its loss compares
    two scores of the same position instead of two different ones.
    """
    search = object()  # A new game for the engine: it clears its hash table.
    lines = engine.analyse(board, chess.engine.Limit(nodes=NODES), multipv=2, game=search)
    best = _score(lines[0])
    scores = {line["pv"][0]: _score(line) for line in lines}
    if played not in scores:
        alone = engine.analyse(
            board, chess.engine.Limit(nodes=NODES // 2), root_moves=[played], game=search
        )
        scores[played] = _score(alone)
    second = _score(lines[1]) if len(lines) > 1 else -EVALUATION_CLAMP
    match = int(lines[0]["pv"][0] == played)
    return match, max(0, best - scores[played]), max(0, best - second), best


def analyse(job: tuple[dict, list[int]]) -> list[list]:
    """One row of ``DEEP_COLUMNS`` per wanted move of a game."""
    game, wanted = job
    parsed, _, _ = parse_game(game)
    board, rows = chess.Board(), []
    for number, move in enumerate(parsed.mainline_moves(), start=1):
        if number in wanted:
            rows.append([game["id"], number, *deep_features(_engine, board, move)])
        board.push(move)
    return rows


def load_deep(path: Path = DEEP_PATH) -> pd.DataFrame:
    rows = [row for game in read_lines(path) for row in game]
    return pd.DataFrame(rows, columns=DEEP_COLUMNS)


def missing_positions(wanted: pd.DataFrame, path: Path = DEEP_PATH) -> pd.DataFrame:
    """The ``id`` and ``move_number`` pairs that have not been searched yet."""
    wanted = wanted[["id", "move_number"]].drop_duplicates()
    found = pd.MultiIndex.from_frame(load_deep(path)[["id", "move_number"]])
    return wanted[~pd.MultiIndex.from_frame(wanted).isin(found)]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("positions", type=Path, nargs="+")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--stockfish", default=shutil.which("stockfish") or "stockfish")
    args = parser.parse_args()
    drop_partial_line(DEEP_PATH)
    left = missing_positions(pd.concat(map(pd.read_csv, args.positions)))
    numbers = left.groupby("id")["move_number"].agg(set).to_dict()
    # A game downloaded twice (as a history and as a bot game) is done once.
    jobs = {
        game["id"]: (game, numbers[game["id"]])
        for path in (GAMES_PATH, BOT_GAMES_PATH)
        for game in read_lines(path)
        if game["id"] in numbers
    }
    print(f"{len(left)} positions in {len(jobs)} games to search", flush=True)
    with multiprocessing.get_context("spawn").Pool(
        args.workers, initializer=_start_engine, initargs=(args.stockfish,)
    ) as pool, DEEP_PATH.open("a", encoding="utf-8") as output:
        started, done = time.time(), 0
        for count, rows in enumerate(pool.imap_unordered(analyse, jobs.values(), chunksize=2), 1):
            output.write(json.dumps(rows, separators=(",", ":")) + "\n")
            done += len(rows)
            if count % 500 == 0:
                output.flush()
                remaining = (len(left) - done) * (time.time() - started) / done / 60
                print(f"{done}/{len(left)} positions, ~{remaining:.0f} min left", flush=True)


if __name__ == "__main__":
    main()
