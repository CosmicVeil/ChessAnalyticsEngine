"""Look up which human players in the dataset Lichess has publicly marked.

Lichess marks accounts that broke its terms (``tosViolation``). The mark is a
noisy cheating label: it also covers other offences, it says nothing about
which games were affected, and unmarked players are not proven clean.

Writes ``player_data/player_labels.csv`` (kept out of git) with one status per
player: ``marked``, ``closed``, ``ok``, or ``missing``. Players already in the
file are kept and not looked up again, and each batch is saved as it arrives,
so an interrupted run resumes where it stopped.

Usage (from ml-model/):
    echo <your username> > player_data/excluded_players.txt   # never looked up
    ../.venv/bin/python fetch_player_labels.py                # original dataset
    ../.venv/bin/python fetch_player_labels.py --pgn ../data/sample.pgn
    ../.venv/bin/python fetch_player_labels.py --names player_data/opponents.txt
"""

import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd

from lichess_api import excluded_names, fetch
from player_history import split_player_names
from player_split import DATA_DIRECTORY


DATASET_PATH = Path(__file__).with_name("chess_dataset.csv")
LABELS_PATH = DATA_DIRECTORY / "player_labels.csv"
BATCH_SIZE = 300  # The endpoint's maximum.
PAUSE_SECONDS = 15  # One a second was refused after about 7,000 names.
USERNAME = re.compile(r"[A-Za-z0-9_-]{2,30}")
PLAYER_HEADER = re.compile(r'\[(?:White|Black) "(.*)"\]')


def human_players(game_ids: pd.Series) -> list[str]:
    """Lichess usernames from the human games; over-the-board names are skipped."""
    names = split_player_names(game_ids[game_ids.str.endswith(" Clean")])
    players = pd.unique(pd.concat([names["white"], names["black"]]))
    return sorted(name for name in players if USERNAME.fullmatch(name))


def account_status(user: dict | None) -> str:
    if user is None:
        return "missing"
    if user.get("tosViolation"):
        return "marked"
    return "closed" if user.get("disabled") else "ok"


def pgn_players(lines) -> list[str]:
    """Lichess usernames from a PGN's White and Black headers."""
    headers = (PLAYER_HEADER.match(line) for line in lines)
    return sorted({match[1] for match in headers if match and USERNAME.fullmatch(match[1])})


def names_to_look_up(names, known, excluded: set[str]) -> list[str]:
    """Drop known, excluded and repeated names; Lichess ignores letter case."""
    skip = {name.lower() for name in known} | excluded
    unique = {name.lower(): name for name in names if name.lower() not in skip}
    return [unique[name] for name in sorted(unique)]


def fetch_users(names: list[str]) -> dict[str, dict]:
    body = fetch("/api/users", names, data=",".join(names).encode())
    return {user["id"]: user for user in json.loads(body)}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--pgn", type=Path, help="look up this PGN's players instead")
    source.add_argument("--names", type=Path, help="look up these names (one per line) instead")
    args = parser.parse_args()

    if args.pgn:
        with args.pgn.open(encoding="utf-8", errors="replace") as handle:
            names = pgn_players(handle)
    elif args.names:
        names = [n for n in args.names.read_text().split() if USERNAME.fullmatch(n)]
    else:
        names = human_players(pd.read_csv(DATASET_PATH, usecols=["GameID"])["GameID"])
    known = []
    if LABELS_PATH.exists():
        # "NA" and "null" are valid usernames, so pandas must not blank them.
        known = pd.read_csv(LABELS_PATH, keep_default_na=False)["player"]
    names = names_to_look_up(names, known, excluded_names())
    print(f"{len(names)} new players to look up", flush=True)
    for start in range(0, len(names), BATCH_SIZE):
        if start:
            time.sleep(PAUSE_SECONDS)
        batch = names[start:start + BATCH_SIZE]
        users = fetch_users(batch)
        statuses = [account_status(users.get(name.lower())) for name in batch]
        pd.DataFrame({"player": batch, "status": statuses}).to_csv(
            LABELS_PATH, mode="a", header=not LABELS_PATH.exists(), index=False
        )
    labels = pd.read_csv(LABELS_PATH, keep_default_na=False)
    print(labels["status"].value_counts().to_string())


if __name__ == "__main__":
    main()
