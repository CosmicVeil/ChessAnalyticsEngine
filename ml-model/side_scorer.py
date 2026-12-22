"""The complete scorer for one side of one game, in two stages.

Every side gets a **first score** from the stored 5,000-node features. Only
sides in the top ``PASS_SHARE`` of ok players' first scores are searched more
deeply (``deep_search.py``) and get a **second score**. This is a cascade: the
cheap test throws out most people, the expensive one decides about the rest.

The final ``evidence`` is minus the base-10 logarithm of how rare the side is
among ok players: 2 means 1 in 100. A side that stopped at the first stage has
at most ``-log10(PASS_SHARE)``. It is a statement about rarity, not a
probability of cheating.

Scoring the locked players is a one-time act that belongs to step 3, so the
command refuses to do it without ``--open-locked-set``. From ml-model/:

    ../.venv/bin/python side_scorer.py positions --split locked --open-locked-set
    caffeinate -i ../.venv/bin/python deep_search.py player_data/locked_deep_positions.csv
    ../.venv/bin/python side_scorer.py score --split locked --open-locked-set
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from deep_search import load_deep, missing_positions
from player_dataset import DATA_DIRECTORY
from side_model import (
    MoveEvidence,
    MoveModel,
    deep_outcome_classes,
    outcome_classes,
    side_z,
)
from side_moves import load_sides


SCORER_DIRECTORY = DATA_DIRECTORY / "side_model"
PASS_SHARE = 0.15
MAX_DEEP_MOVES = 20
SCORE_COLUMNS = ["id", "player", "white", "moves", "enough", "first_z", "searched", "z",
                 "evidence"]


def informative_moves(moves: pd.DataFrame, variance: np.ndarray, wanted: np.ndarray):
    """Row numbers of the moves worth a deeper search in the ``wanted`` sides.

    ``variance`` is how much a move's evidence can differ between outcomes. It
    depends on the position, not on what was played, so choosing by it cannot
    favour good or bad moves. Moves without a gap are left out: their positions
    are already decided, so the scores are clamped and say little.
    """
    rows = np.flatnonzero(wanted[moves["side"]] & (moves["gap"] >= 0).to_numpy())
    order = rows[np.lexsort((-variance[rows], moves["side"].to_numpy()[rows]))]
    rank = pd.Series(order).groupby(moves["side"].to_numpy()[order]).cumcount()
    return np.sort(order[rank.to_numpy() < MAX_DEEP_MOVES])


def positions_table(sides: pd.DataFrame, moves: pd.DataFrame, rows: np.ndarray) -> pd.DataFrame:
    chosen = moves.iloc[rows]
    return pd.DataFrame(
        {
            "id": sides["id"].to_numpy()[chosen["side"]],
            "move_number": chosen["move_number"].to_numpy().astype(int),
        }
    )


def with_deep_values(
    sides: pd.DataFrame, moves: pd.DataFrame, rows: np.ndarray, deep: pd.DataFrame
) -> pd.DataFrame:
    """The moves in ``rows`` with their gap, lead and outcome from the deeper search."""
    keys = pd.MultiIndex.from_frame(positions_table(sides, moves, rows))
    found = deep.drop_duplicates(["id", "move_number"]).set_index(["id", "move_number"])
    values = found.reindex(keys)
    if values["gap"].isna().any():
        raise ValueError(
            f"{int(values['gap'].isna().sum())} positions still need deep_search.py"
        )
    names = ["gap", "lead", "centipawn_loss", "best_move_match"]
    return moves.iloc[rows].assign(
        **{name: values[name].to_numpy(dtype="float32") for name in names}
    )


def refined_z(
    moves: pd.DataFrame,
    first: MoveEvidence,
    played: np.ndarray,
    rows: np.ndarray,
    second: MoveEvidence,
    deep_played: np.ndarray,
    sides: int,
) -> np.ndarray:
    """The z-score when the moves in ``rows`` use the deeper search's evidence."""
    surprise, variance = first.surprise(played), first.variance.copy()
    surprise[rows], variance[rows] = second.surprise(deep_played), second.variance
    return side_z(surprise, variance, moves["side"], sides)


@dataclass
class Rarity:
    """Turns z-scores into "how rare among ok players", from stored examples."""

    pass_z: float
    first: np.ndarray  # Sorted first scores of ok sides.
    second: np.ndarray  # Sorted second scores of the ok sides that passed.

    @classmethod
    def of(cls, first_z: np.ndarray, second_z: np.ndarray) -> "Rarity":
        """``second_z`` belongs to the same ok sides; only passing ones count."""
        pass_z = float(np.quantile(first_z, 1 - PASS_SHARE))
        return cls(pass_z, np.sort(first_z), np.sort(second_z[first_z > pass_z]))

    def evidence(self, first_z: np.ndarray, second_z: np.ndarray) -> np.ndarray:
        """``second_z`` is NaN for the sides that were not searched."""
        first = np.maximum(self._share_above(self.first, first_z), PASS_SHARE)
        second = PASS_SHARE * self._share_above(self.second, second_z)
        return -np.log10(np.where(np.isnan(second_z), first, second))

    @staticmethod
    def _share_above(reference: np.ndarray, values: np.ndarray) -> np.ndarray:
        """Share of ``reference`` at or above each value.

        Past the highest 1% there are few examples and then none, so the tail
        continues exponentially. That keeps the order of extreme sides, but
        shares far below 1 in 10,000 are extrapolated, not observed.
        """
        share = 1 - np.searchsorted(reference, values) / len(reference)
        start = np.quantile(reference, 0.99)
        scale = (reference[reference > start] - start).mean()
        tail = 0.01 * np.exp(-(np.nan_to_num(values) - start) / scale)
        return np.where(values > start, tail, np.maximum(share, 0.01))

    def save(self, folder: Path) -> None:
        # 1,001 quantiles describe the first stage well enough.
        grid = np.quantile(self.first, np.linspace(0, 1, 1001))
        payload = {"pass_z": self.pass_z, "first": grid.tolist(), "second": self.second.tolist()}
        (folder / "rarity.json").write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> "Rarity":
        stored = json.loads((folder / "rarity.json").read_text(encoding="utf-8"))
        return cls(stored["pass_z"], np.array(stored["first"]), np.array(stored["second"]))


@dataclass
class SideScorer:
    """The saved models, fitted on all development ok players and all bots."""

    first: MoveModel
    second: MoveModel
    rarity: Rarity

    def save(self, folder: Path = SCORER_DIRECTORY) -> None:
        self.first.save(folder, "first")
        self.second.save(folder, "second")
        self.rarity.save(folder)

    @classmethod
    def load(cls, folder: Path = SCORER_DIRECTORY) -> "SideScorer":
        return cls(
            MoveModel.load(folder, "first"), MoveModel.load(folder, "second"),
            Rarity.load(folder),
        )

    def first_stage(self, sides: pd.DataFrame, moves: pd.DataFrame):
        """First z-scores, the evidence behind them, and the rows to search."""
        evidence = self.first.evidence(moves)
        played = outcome_classes(moves)
        z = side_z(evidence.surprise(played), evidence.variance, moves["side"], len(sides))
        passed = (z > self.rarity.pass_z) & sides["enough"].to_numpy()
        return z, evidence, informative_moves(moves, evidence.variance, passed)

    def score(self, sides: pd.DataFrame, moves: pd.DataFrame, deep: pd.DataFrame):
        """``SCORE_COLUMNS`` for every side; run ``deep_search.py`` first."""
        first_z, evidence, rows = self.first_stage(sides, moves)
        searched = with_deep_values(sides, moves, rows, deep)
        z = refined_z(
            moves, evidence, outcome_classes(moves), rows,
            self.second.evidence(searched), deep_outcome_classes(searched), len(sides),
        )
        return score_table(sides, first_z, z, np.unique(moves["side"].to_numpy()[rows]),
                           self.rarity)


def score_table(sides, first_z, refined, searched_sides, rarity: Rarity) -> pd.DataFrame:
    """One row per side. ``evidence`` is empty where there are too few moves."""
    searched = np.zeros(len(sides), dtype=bool)
    searched[searched_sides] = True
    evidence = rarity.evidence(first_z, np.where(searched, refined, np.nan))
    return sides.assign(
        first_z=first_z,
        searched=searched,
        z=np.where(searched, refined, first_z),
        evidence=np.where(sides["enough"], evidence, np.nan),
    )[SCORE_COLUMNS]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", choices=["positions", "score"])
    parser.add_argument("--split", default="locked", choices=["locked"])
    parser.add_argument("--open-locked-set", action="store_true")
    args = parser.parse_args()
    if not args.open_locked_set:
        parser.error("the locked set is opened once, in step 3: add --open-locked-set")
    scorer = SideScorer.load()
    sides, moves = load_sides("history", split=args.split)
    positions_path = DATA_DIRECTORY / f"{args.split}_deep_positions.csv"
    if args.action == "positions":
        _, _, rows = scorer.first_stage(sides, moves)
        positions = positions_table(sides, moves, rows)
        positions.to_csv(positions_path, index=False)
        print(f"{len(missing_positions(positions))} positions need deep_search.py")
        return
    scores_path = DATA_DIRECTORY / f"side_scores_{args.split}.csv"
    scorer.score(sides, moves, load_deep()).to_csv(scores_path, index=False)
    print(f"wrote {len(sides)} sides to {scores_path}")


if __name__ == "__main__":
    main()
