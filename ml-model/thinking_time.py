"""How even are a player's thinking times, for the positions they were in?

People play recaptures at once and stop to think when the position is hard.
Someone copying moves from elsewhere tends to need a similar few seconds for
all of them. Raw times cannot show that, because the spread also depends on the
clock, the time control and the positions. So this follows the idea of
``side_model.py``: learn what is normal, then measure what is left over.

1. One model predicts the logarithm of a move's time, a second one how far
   people usually are from that prediction. Both learn from ok players only.
2. Every time becomes a surprise: (log time - predicted) / usual distance.
3. A side's **time spread** is the logarithm of the standard deviation of its
   surprises. Lower means more even than people normally are.

Being fast or slow is not evidence, only being unusually even is.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost

from side_model import RATING_CAP, THREADS
from side_moves import CONTEXT


SETTINGS = {
    "max_depth": 6, "eta": 0.15, "min_child_weight": 100, "subsample": 0.8,
    "colsample_bytree": 0.8, "nthread": THREADS, "seed": 7,
}
EXPECTED_ROUNDS = 120
DISTANCE_ROUNDS = 60
# A floor for spreads, so that a few identical times cannot give minus infinity.
SMALLEST = 0.05


def has_clock(moves: pd.DataFrame) -> np.ndarray:
    return (moves["time_spent"] >= 0).to_numpy()


def log_seconds(moves: pd.DataFrame) -> np.ndarray:
    """A tenth of a second is added so that instant moves stay finite."""
    return np.log(moves["time_spent"].to_numpy() / 100 + 0.1)


def _inputs(moves: pd.DataFrame) -> pd.DataFrame:
    """What was known before the move, including the clock it was played on."""
    return moves[[*CONTEXT, "clock_before"]].assign(
        rating=moves["rating"].clip(upper=RATING_CAP),
        clock_share=moves["clock_before"] / (moves["base_seconds"] * 100).clip(lower=1),
    )


@dataclass
class TimeModel:
    expected: xgboost.Booster
    distance: xgboost.Booster

    @classmethod
    def fit(cls, moves: pd.DataFrame) -> "TimeModel":
        """``moves`` must belong to ok players only."""
        moves = moves[has_clock(moves)]
        inputs, target = _inputs(moves), log_seconds(moves)
        expected = xgboost.train(
            SETTINGS, xgboost.QuantileDMatrix(inputs, target, nthread=THREADS), EXPECTED_ROUNDS
        )
        off = np.abs(target - expected.predict(xgboost.DMatrix(inputs, nthread=THREADS)))
        distance = xgboost.train(
            SETTINGS, xgboost.QuantileDMatrix(inputs, off, nthread=THREADS), DISTANCE_ROUNDS
        )
        return cls(expected, distance)

    def surprise(self, moves: pd.DataFrame) -> np.ndarray:
        data = xgboost.DMatrix(_inputs(moves), nthread=THREADS)
        usual = np.maximum(self.distance.predict(data), SMALLEST)
        return (log_seconds(moves) - self.expected.predict(data)) / usual

    def spread(self, moves: pd.DataFrame, sides: int) -> np.ndarray:
        """The time spread of each side; NaN where a side has no clock times."""
        moves = moves[has_clock(moves)]
        deviation = pd.Series(self.surprise(moves)).groupby(moves["side"].to_numpy()).std()
        return np.log(deviation.clip(lower=SMALLEST)).reindex(range(sides)).to_numpy()

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for part, model in vars(self).items():
            model.save_model(folder / f"time_{part}.json")

    @classmethod
    def load(cls, folder: Path) -> "TimeModel":
        return cls(**{
            part: xgboost.Booster(model_file=folder / f"time_{part}.json")
            for part in cls.__dataclass_fields__
        })
