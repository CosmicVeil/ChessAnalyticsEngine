"""Decide which moves of a person's game get simulated engine help, and by whom.

``side_examples.assisted`` is the existing *test*: each move is helped at
random, with the outcome of a strong bot's move from a similar position. A model
trained on that would only learn that recipe. So the help planned here differs
in both respects:

* **who helps**: Stockfish itself, searching the real position, in three ways:
  a quick look, a long look, or the second-best move to hide the help;
* **when**: ``burst`` (one unbroken run of moves) or ``losing`` (from the first
  clearly worse position on). Both are for training.

A third timing, ``critical`` (only where one move is much better than the rest),
is **never trained on**. It is planned for the evaluation sides, to test whether
a model learned engine play or just the simulator (leave-one-generator-out).

Only positions are chosen here; ``analyse_side_extras.py`` asks the engine.
"""

import zlib

import numpy as np
import pandas as pd


HELPERS = ("quick", "long", "second")
TRAINING_TIMINGS = ("burst", "losing")
TEST_TIMING = "critical"
BURST_SHARE = (0.3, 0.8)
LOSING_LEAD = -100
MIN_HELPED = 4
# A best move this many centipawns ahead of the next one is worth looking up.
CRITICAL_GAP = 50
CRITICAL_SHARE = 1 / 3


def _rng(game_id: str, white: bool) -> np.random.Generator:
    """The same plan for a side whatever else is planned with it."""
    return np.random.default_rng(zlib.crc32(f"help:{game_id}:{white}".encode()))


def burst(moves: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    length = max(MIN_HELPED, round(rng.uniform(*BURST_SHARE) * len(moves)))
    start = rng.integers(0, len(moves) - length + 1)
    return np.arange(start, start + length)


def losing(moves: pd.DataFrame) -> np.ndarray:
    """From the first clearly worse position to the end; empty if too late."""
    worse = np.flatnonzero(moves["lead"] <= LOSING_LEAD)
    if not len(worse) or len(moves) - worse[0] < MIN_HELPED:
        return np.empty(0, dtype=int)
    return np.arange(worse[0], len(moves))


def critical(moves: pd.DataFrame) -> np.ndarray:
    gap = moves["gap"].to_numpy()
    most = np.argsort(-gap, kind="stable")[: max(1, round(CRITICAL_SHARE * len(moves)))]
    return np.sort(most[gap[most] >= CRITICAL_GAP])


def training_plan(sides: pd.DataFrame, moves: pd.DataFrame) -> pd.DataFrame:
    """One row per helped move: ``id``, ``white``, ``move_number``, ``timing``, ``helper``.

    ``moves["side"]`` holds the row number in ``sides``.
    """
    parts = []
    for side, own in moves.groupby("side"):
        row = sides.iloc[side]
        rng = _rng(row["id"], row["white"])
        timing = TRAINING_TIMINGS[rng.integers(len(TRAINING_TIMINGS))]
        helped = losing(own) if timing == "losing" else np.empty(0, dtype=int)
        if not len(helped):
            timing, helped = "burst", burst(own, rng)
        parts.append(_rows(row, own, helped, timing, HELPERS[rng.integers(len(HELPERS))]))
    return pd.concat(parts, ignore_index=True)


def test_plan(sides: pd.DataFrame, moves: pd.DataFrame) -> pd.DataFrame:
    parts = [
        _rows(sides.iloc[side], own, critical(own), TEST_TIMING, "long")
        for side, own in moves.groupby("side")
    ]
    return pd.concat(parts, ignore_index=True)


def _rows(row, own: pd.DataFrame, helped: np.ndarray, timing: str, helper: str) -> pd.DataFrame:
    return pd.DataFrame({
        "id": row["id"], "white": bool(row["white"]),
        "move_number": own["move_number"].to_numpy()[helped].astype(int),
        "timing": timing, "helper": helper,
    })
