"""Run Stockfish over the downloaded games, resumably.

The five existing engine features come from ``add_engine_features.analyse_game``
itself, so they mean the same as in the game models' dataset.

The new one is the **gap**: how many centipawns the best move is ahead of the
second-best (clamped scores, mover's side). Finding the only good move is
stronger evidence than picking one of five equal ones. It needs MultiPV=2,
which splits the node budget over two moves. In the pilot that changed the best
move in 31% of positions, so the gap gets its own engine process and never
touches the search or the hash table behind the existing features.

A gap is left out (-1) where it says nothing: opening moves, positions that are
already decided, and positions with one legal move. ``gap_best_match`` is 1 when
the played move is the gap search's own best move.

Usage (from ml-model/):
    ../.venv/bin/python analyse_player_games.py                # the chosen histories
    ../.venv/bin/python analyse_player_games.py --prefix bot_  # bot games
"""

import argparse
import json
import multiprocessing
import os
import shutil
import time
from collections import Counter
from pathlib import Path

import chess
import chess.engine
import pandas as pd

import add_engine_features
from engine_features import ANALYSIS_NODES, EVALUATION_CLAMP, clamp_centipawns
from fetch_player_games import GAMES_PATH, drop_partial_line, read_lines
from lichess_api import check_limits
from match_players import CHOSEN_PATH
from player_dataset import ENGINE_PATH, NO_VALUE, extract, unique_games
from player_history import OPENING_PLIES


_gap_engine = None


def _start_engines(stockfish_path: str) -> None:
    global _gap_engine
    add_engine_features._start_engine(stockfish_path)
    _gap_engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    _gap_engine.configure({"Threads": 1, "Hash": 16})


def _score(line: dict) -> int:
    score = line["score"].relative
    return clamp_centipawns(score.score(), score.mate())


def gap_before_move(board: chess.Board, evaluation: int, played: str) -> tuple[int, int]:
    """The gap in this position, and whether ``played`` is its best move."""
    if (
        board.ply() < OPENING_PLIES
        or abs(evaluation) >= EVALUATION_CLAMP
        or board.legal_moves.count() < 2
    ):
        return NO_VALUE, NO_VALUE
    lines = _gap_engine.analyse(board, chess.engine.Limit(nodes=ANALYSIS_NODES), multipv=2)
    if len(lines) < 2:
        return NO_VALUE, NO_VALUE
    gap = max(0, _score(lines[0]) - _score(lines[1]))
    return gap, int(lines[0]["pv"][0].uci() == played)


def analyse(job: tuple[str, list[str]]) -> dict:
    """Engine columns for one game, one list per column to keep the file small."""
    game_id, moves = job
    _, rows = add_engine_features.analyse_game(job)
    board, evaluation, gaps = chess.Board(), 0, []
    for uci, row in zip(moves, rows, strict=True):
        gaps.append(gap_before_move(board, evaluation, uci))
        board.push_uci(uci)
        evaluation = row["evaluation"]
    return {
        "id": game_id,
        **{
            key: [row[key] for row in rows]
            for key in ("centipawn_loss", "evaluation", "mate", "best_move_match")
        },
        "gap": [gap for gap, _ in gaps],
        "gap_best_match": [match for _, match in gaps],
    }


def games_to_analyse(games_path: Path, wanted: set[str] | None, done: set[str], pool):
    """``(id, UCI moves)`` of the valid games that still need the engine."""
    games = (
        game for game in read_lines(games_path) if wanted is None or game["id"] in wanted
    )
    skipped = Counter()
    # Repeats are found over all games first, so a resumed run picks the same ones.
    jobs = [
        (result["info"]["id"], result["moves"])
        for result in unique_games(pool.imap(extract, games, chunksize=50), skipped)
    ]
    left = [job for job in jobs if job[0] not in done]
    print(f"{len(jobs)} usable games, skipped {dict(skipped)}, {len(left)} to do", flush=True)
    return left


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--stockfish", default=shutil.which("stockfish") or "stockfish")
    parser.add_argument("--prefix", default="", help="'bot_' analyses the bot games instead")
    args = parser.parse_args()
    games_path = GAMES_PATH.with_name(args.prefix + GAMES_PATH.name)
    engine_path = ENGINE_PATH.with_name(args.prefix + ENGINE_PATH.name)
    wanted = None
    if not args.prefix:
        wanted = set(pd.read_csv(CHOSEN_PATH, keep_default_na=False)["id"])
    drop_partial_line(engine_path)
    done = {record["id"] for record in read_lines(engine_path)}

    with multiprocessing.get_context("spawn").Pool(
        args.workers, initializer=_start_engines, initargs=(args.stockfish,)
    ) as pool, engine_path.open("a", encoding="utf-8") as output:
        jobs = games_to_analyse(games_path, wanted, done, pool)
        started = time.time()
        for count, record in enumerate(pool.imap_unordered(analyse, jobs, chunksize=4), 1):
            output.write(json.dumps(record, separators=(",", ":")) + "\n")
            if count % 500 == 0:
                output.flush()
                check_limits()
                rate = count / (time.time() - started)
                print(
                    f"{count}/{len(jobs)} games, {rate * 3600:.0f} per hour, "
                    f"~{(len(jobs) - count) / rate / 60:.0f} min left",
                    flush=True,
                )


if __name__ == "__main__":
    main()
