"""Download players' game histories, with clock times, from the Lichess API.

By default a player's last 50 rated blitz, rapid or classical games before
July 2020 are fetched, because ``data/sample.pgn`` covers June 2020. Unmarked
partners (``--jobs``, from match_players.py) get the window of the marked player
they are matched to, and a marked player can get a second, older window. Two
reasons for not simply taking the latest games:

* Marked and unmarked players are then compared over the same period.
* A marked player's *latest* games are often from after the mark, when Lichess
  pairs marked accounts with each other. In the pilot 23% of the opponents in
  those games were marked, against 6% in this window. A model could learn that
  pairing rule instead of cheating.

Two append-only files make the run resumable. ``games.jsonl`` holds each game
once, as Lichess sent it. ``fetches.jsonl`` holds one line per finished player
with the window asked for and the IDs of the games in it. It is written after
the games, so an interrupted player is simply fetched again.

Usage (from ml-model/):
    ../.venv/bin/python fetch_player_games.py --names player_data/marked.txt
    ../.venv/bin/python fetch_player_games.py --jobs player_data/partner_jobs.csv
"""

import argparse
import json
import time
import urllib.error
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd

from lichess_api import downloaded_bytes, excluded_names, fetch
from player_split import DATA_DIRECTORY


GAMES_PATH = DATA_DIRECTORY / "games.jsonl"
FETCHES_PATH = DATA_DIRECTORY / "fetches.jsonl"
MAX_GAMES = 50
WINDOW_END = 1593561600000  # 2020-07-01 00:00 UTC, in milliseconds.
QUERY = {
    "max": MAX_GAMES,
    "until": WINDOW_END,
    "rated": "true",
    # Bullet is left out: its move times are mostly premoves and mouse speed.
    "perfType": "blitz,rapid,classical",
    "clocks": "true",
    "pgnInJson": "true",
}


def drop_partial_line(path: Path) -> None:
    """Cut an unfinished last line left by an interrupted write."""
    if not path.exists():
        return
    with path.open("rb+") as handle:
        data_end = handle.seek(0, 2)
        position = data_end
        while position > 0:
            start = max(0, position - 65536)
            handle.seek(start)
            newline = handle.read(position - start).rfind(b"\n")
            if newline >= 0:
                handle.truncate(start + newline + 1)
                return
            position = start
        handle.truncate(0)


def read_lines(path: Path):
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            yield from map(json.loads, handle)


def player_names(game: dict) -> set[str]:
    """Lowercased account names in a game (anonymous or AI sides have none)."""
    return {
        side["user"]["id"] for side in game["players"].values() if side.get("user")
    }


def fetch_history(name: str, overrides: dict) -> list[dict]:
    query = {key: value for key, value in (QUERY | overrides).items() if value is not None}
    path = f"/api/games/user/{name}?{urlencode(query)}"
    try:
        body = fetch(path, [name], accept="application/x-ndjson")
    except urllib.error.HTTPError as error:
        if error.code == 404:  # The account no longer exists.
            return []
        raise
    return [json.loads(line) for line in body.splitlines() if line.strip()]


def download(
    jobs: dict[str, dict], games_path: Path, fetches_path: Path, history=fetch_history
) -> None:
    """Fetch each player's window not yet in ``fetches_path``, storing games once.

    ``jobs`` maps a name to the ``QUERY`` settings that differ for that player.
    """
    excluded = excluded_names()
    for path in (games_path, fetches_path):
        drop_partial_line(path)
    done = {(record["player"].lower(), record["until"]) for record in read_lines(fetches_path)}
    seen = {game["id"] for game in read_lines(games_path)}
    windows = {name: job.get("until", WINDOW_END) for name, job in jobs.items()}
    names = [
        name
        for name in jobs
        if (name.lower(), windows[name]) not in done and name.lower() not in excluded
    ]
    print(f"{len(done)} histories done, {len(names)} to fetch", flush=True)
    started = time.time()
    with games_path.open("a", encoding="utf-8") as games_file, fetches_path.open(
        "a", encoding="utf-8"
    ) as fetches_file:
        for count, name in enumerate(names, start=1):
            # Games against an excluded account are not kept either.
            games = [
                game for game in history(name, jobs[name]) if not player_names(game) & excluded
            ]
            for game in games:
                if game["id"] not in seen:
                    seen.add(game["id"])
                    games_file.write(json.dumps(game) + "\n")
            games_file.flush()
            ids = [game["id"] for game in games]
            record = {"player": name, "until": windows[name], "games": ids}
            fetches_file.write(json.dumps(record) + "\n")
            fetches_file.flush()
            if count % 50 == 0:
                left = (time.time() - started) / count * (len(names) - count) / 60
                print(
                    f"{count}/{len(names)} players, {len(seen)} games, "
                    f"{downloaded_bytes() / 1e6:.0f} MB downloaded, ~{left:.0f} min left",
                    flush=True,
                )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--names", type=Path, help="one username per line")
    source.add_argument("--jobs", type=Path, help="CSV with player, until, max and perfType")
    args = parser.parse_args()
    if args.names:
        jobs = {name: {} for name in args.names.read_text(encoding="utf-8").split()}
    else:
        table = pd.read_csv(args.jobs, keep_default_na=False).set_index("player")
        jobs = table[["until", "max", "perfType"]].to_dict("index")
    download(jobs, GAMES_PATH, FETCHES_PATH)


if __name__ == "__main__":
    main()
