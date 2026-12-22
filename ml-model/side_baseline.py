"""The current game models' consensus score on the sides of step 2's test.

The consensus judges a whole game, so both sides of a game get one score. It is
the baseline that a side score has to beat, on the same games and with the same
simulated assistance.

The games are also scored with ``rating_diff`` set to zero. The game models may
use the rating gap, and bots outrate most of their human opponents by far, so
this shows how much of a catch comes from the moves.

This is a separate program because the side models load XGBoost, and
``compare_engines.py`` explains why PyTorch must not share a process with it.
Nothing here may import ``side_model``. ``evaluate_side_model.py`` runs it.

Reads ``side_simulation.csv`` (one row per swapped move) and
``side_baseline_games.csv`` (the games to score); writes
``side_baseline_scores.csv``.
"""

import numpy as np
import pandas as pd

from add_games import MOVE_FEATURES
from evaluate_player_model import score_moves
from player_dataset import DATA_DIRECTORY, load_game_table, load_moves


SIMULATION_PATH = DATA_DIRECTORY / "side_simulation.csv"
GAMES_PATH = DATA_DIRECTORY / "side_baseline_games.csv"
SCORES_PATH = DATA_DIRECTORY / "side_baseline_scores.csv"
SHARES = (1.0, 0.6, 0.3)
GAP_HIDDEN = ", rating gap hidden"
ENGINE_FEATURES = ["centipawn_loss", "evaluation", "win_chance", "mate", "best_move_match"]


def game_moves(source: str, wanted: set[str]) -> pd.DataFrame:
    """The game models' columns for the ``wanted`` games of one table."""
    prefix = "bot_" if source == "bot" else ""
    table = load_game_table(DATA_DIRECTORY / f"{prefix}game_table.csv")
    moves = load_moves(table, DATA_DIRECTORY / f"{prefix}moves.npz")
    moves = moves[np.repeat(table["id"].isin(wanted), table["plies"]).to_numpy()]
    moves = moves.rename(columns={"id": "GameID"})
    # The label column is required by the loader and dropped before scoring.
    return moves[["GameID"] + MOVE_FEATURES + ENGINE_FEATURES].assign(Cheating=0)


def with_assistance(moves: pd.DataFrame, swaps: pd.DataFrame, share: float) -> pd.DataFrame:
    """Copy the simulated sides' games with the swapped move outcomes."""
    used = swaps[swaps["draw"] < share].set_index(["id", "move_number"])
    copied = moves[moves["GameID"].isin(swaps["id"])].copy()
    keys = pd.MultiIndex.from_frame(copied[["GameID", "move_number"]])
    new = used.reindex(keys)
    changed = new["centipawn_loss"].notna().to_numpy()
    for name in ("centipawn_loss", "best_move_match"):
        copied.loc[changed, name] = new.loc[changed, name].to_numpy().astype("int16")
    return copied


def consensus(moves: pd.DataFrame) -> pd.Series:
    return score_moves(moves).min(axis=1)


def main() -> None:
    games = pd.read_csv(GAMES_PATH)
    swaps = pd.read_csv(SIMULATION_PATH)
    scores = {}
    for source, group in games.groupby("source"):
        moves = game_moves(source, set(group["id"]))
        scores[source] = consensus(moves)
        scores[source + GAP_HIDDEN] = consensus(moves.assign(rating_diff=0))
        if source == "history":
            for share in SHARES:
                scores[f"simulated {share}"] = consensus(with_assistance(moves, swaps, share))
        print(f"scored {source} games", flush=True)
    table = pd.concat(scores, names=["kind", "id"]).rename("score")
    table.reset_index().to_csv(SCORES_PATH, index=False)


if __name__ == "__main__":
    main()
