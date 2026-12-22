"""Decide which players belong to the locked test set, before any feature work.

A player's split comes from a hash of their name, so it needs no stored state
and cannot drift: adding players later never moves anyone already assigned.
Lichess treats names as case-insensitive, so the name is lowercased first.

One exception: players already studied in the first exploration (5 or more
usable games in ``chess_dataset.csv``) are forced into development. Their
results have been seen, so they could not give an honest final test.

Usage (from ml-model/), once, to write the list of explored players:
    ../.venv/bin/python player_split.py
"""

import hashlib
from pathlib import Path

import pandas as pd

from player_history import player_features, player_game_rows


DATASET_PATH = Path(__file__).with_name("chess_dataset.csv")
DATA_DIRECTORY = Path(__file__).with_name("player_data")
EXPLORED_PATH = DATA_DIRECTORY / "explored_players.txt"
LOCKED_PERCENT = 20
# Changing this would reshuffle the locked set, so it must never change.
SALT = "player-model-v1:"


def player_split(player: str, explored: set[str]) -> str:
    """``"locked"`` or ``"development"``; ``explored`` holds lowercased names."""
    name = player.lower()
    if name in explored:
        return "development"
    bucket = int(hashlib.sha256((SALT + name).encode()).hexdigest(), 16) % 100
    return "locked" if bucket < LOCKED_PERCENT else "development"


def load_explored() -> set[str]:
    return set(EXPLORED_PATH.read_text(encoding="utf-8").split())


def explored_players() -> list[str]:
    """Players with enough usable human games in the original dataset."""
    columns = ["GameID", "Cheating", "move_number", "centipawn_loss", "best_move_match",
               "rating_diff"]
    moves = pd.read_csv(DATASET_PATH, usecols=columns)
    moves = moves[moves["Cheating"] == 0]
    # Only the number of usable games matters here, so the scores can be blank.
    scores = pd.DataFrame({"xgboost": 0.0, "nnue": 0.0}, index=moves["GameID"].unique())
    features = player_features(player_game_rows(moves, scores))
    return sorted({name.lower() for name in features.index})


def main() -> None:
    if EXPLORED_PATH.exists():
        raise SystemExit(f"{EXPLORED_PATH} exists; rewriting it could move locked players")
    players = explored_players()
    DATA_DIRECTORY.mkdir(exist_ok=True)
    EXPLORED_PATH.write_text("\n".join(players) + "\n", encoding="utf-8")
    print(f"{len(players)} explored players are forced into development")


if __name__ == "__main__":
    main()
