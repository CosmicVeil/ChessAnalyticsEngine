"""Practise the one-time locked evaluation on development players.

The locked commands may only run for real once, so a crash in them must be
found beforehand. This copies the code to an empty folder and gives it a
``player_data/`` in which some development trios are called "locked" and no
other player exists. Then it runs the real commands there, unchanged. Files
they only read are links; files they write are copies, so the real
``player_data/`` cannot change, and no real locked player can be scored.

The numbers it prints are *not* a test result: the frozen model has already
learned from these players.

Usage (from ml-model/):
    caffeinate -i ../.venv/bin/python rehearse_locked_run.py EMPTY_FOLDER --trios 60
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

from player_dataset import DATA_DIRECTORY, load_game_table


SCORE_COMMANDS = [
    ["side_scorer.py", "positions", "--split", "locked", "--open-locked-set"],
    ["deep_search.py", "player_data/locked_deep_positions.csv"],
    ["side_scorer.py", "score", "--split", "locked", "--open-locked-set"],
]
FINAL_COMMAND = ["evaluate_players.py", "locked", "--open-locked-set"]
READ_ONLY = ["games.jsonl", "bot_games.jsonl", "game_table.csv", "moves.npz",
             "explored_players.txt", "side_model", "player_model"]


def pretend_locked(players: pd.DataFrame, trios: int, seed: int = 0) -> pd.DataFrame:
    """Some development trios, called locked. Nobody else is in the table."""
    known = players[players["split"] == "development"]
    chosen = known["pair"].drop_duplicates().sample(trios, random_state=seed)
    return known[known["pair"].isin(chosen)].assign(split="locked")


def prepare(folder: Path, trios: int) -> None:
    data = folder / "player_data"
    data.mkdir(parents=True)
    for code in Path(__file__).parent.glob("*.py"):
        shutil.copy(code, folder)
    for name in READ_ONLY:
        os.symlink(DATA_DIRECTORY / name, data / name)
    # deep_search.py appends to this one, so it must be a copy.
    shutil.copy(DATA_DIRECTORY / "deep_engine.jsonl", data)
    players = pretend_locked(
        pd.read_csv(DATA_DIRECTORY / "players.csv", keep_default_na=False), trios
    )
    players.to_csv(data / "players.csv", index=False)
    # The locked commands keep games between splits. Here those would be games
    # against real locked players, so they are taken out.
    table = load_game_table()
    links = pd.read_csv(DATA_DIRECTORY / "player_games.csv", keep_default_na=False)
    links = links[links["player"].isin(players["player"])
                  & links["id"].isin(table.loc[~table["crosses_split"], "id"])]
    links.to_csv(data / "player_games.csv", index=False)


def run(folder: Path, command: list[str], should_fail: bool = False) -> None:
    print("\n$ " + " ".join(command), flush=True)
    done = subprocess.run([sys.executable, "-W", "ignore", *command], cwd=folder)
    if (done.returncode != 0) != should_fail:
        raise SystemExit(f"rehearsal failed: exit code {done.returncode}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("folder", type=Path)
    parser.add_argument("--trios", type=int, default=60)
    args = parser.parse_args()
    if args.folder.exists() and any(args.folder.iterdir()):
        parser.error("the folder must be empty")
    prepare(args.folder, args.trios)
    run(args.folder, FINAL_COMMAND[:-1], should_fail=True)  # No flag.
    run(args.folder, FINAL_COMMAND, should_fail=True)  # No scores yet.
    for command in SCORE_COMMANDS:
        run(args.folder, command)
    run(args.folder, FINAL_COMMAND)
    run(args.folder, FINAL_COMMAND, should_fail=True)  # A second time.
    print("\nrehearsal passed: every command ran, and all three refusals worked")


if __name__ == "__main__":
    main()
