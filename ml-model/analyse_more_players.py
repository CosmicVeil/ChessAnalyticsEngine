"""Run Stockfish over the extra player-check games, resumably.

The search is the one ``player_verdict.py`` uses live: the five engine columns at
the usual node budget, with an empty hash table at the start of every game. The
second-best-move search of ``analyse_player_games.py`` is left out, because the
player check never reads it (``evaluate_player_verdict.as_in_pgn``).

Games against players of a test set are never analysed.

Usage (from ml-model/), rerun after any interruption:
    ../.venv/bin/python analyse_more_players.py
    ../.venv/bin/python analyse_more_players.py --limit 200   # a timing sample
"""

import argparse
import json
import multiprocessing
import os
import shutil
import time
from collections import Counter

import pandas as pd

import add_engine_features
from fetch_player_games import drop_partial_line, read_lines
from player_dataset import extract, unique_games
from player_split import DATA_DIRECTORY
from player_verdict import analyse_alone


MORE = DATA_DIRECTORY / "more_players"
GAMES_PATH = MORE / "games.jsonl"
ENGINE_PATH = MORE / "engine.jsonl"
EXCLUDED_PATH = MORE / "games_against_test_players.csv"


def usable_games(pool, skipped: Counter):
    """``extract`` results of the games that may be used, in file order."""
    excluded = set(pd.read_csv(EXCLUDED_PATH, keep_default_na=False)["id"])
    games = (game for game in read_lines(GAMES_PATH) if game["id"] not in excluded)
    return unique_games(pool.imap(extract, games, chunksize=50), skipped)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--stockfish", default=shutil.which("stockfish") or "stockfish")
    parser.add_argument("--limit", type=int, help="stop after this many games")
    args = parser.parse_args()
    drop_partial_line(ENGINE_PATH)
    done = {record["id"] for record in read_lines(ENGINE_PATH)}

    with multiprocessing.get_context("spawn").Pool(
        args.workers, initializer=add_engine_features._start_engine, initargs=(args.stockfish,)
    ) as pool, ENGINE_PATH.open("a", encoding="utf-8") as output:
        skipped = Counter()
        jobs = [(result["info"]["id"], result["moves"]) for result in usable_games(pool, skipped)]
        left = [job for job in jobs if job[0] not in done][:args.limit]
        print(f"{len(jobs)} usable games, skipped {dict(skipped)}, {len(left)} to do", flush=True)
        started = time.time()
        for count, (game_id, rows) in enumerate(
            pool.imap_unordered(analyse_alone, left, chunksize=4), 1
        ):
            record = {"id": game_id, "rows": rows}
            output.write(json.dumps(record, separators=(",", ":")) + "\n")
            output.flush()
            if count % 1000 == 0 or count == len(left):
                rate = count / (time.time() - started)
                print(
                    f"{count}/{len(left)} games, {rate * 3600:.0f} per hour, "
                    f"~{(len(left) - count) / rate / 60:.0f} min left",
                    flush=True,
                )


if __name__ == "__main__":
    main()
