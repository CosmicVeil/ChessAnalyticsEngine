"""Score one side of one game: how far does its play look like an engine's?

Three steps, each with a reason:

1. **Expected play.** Boosted trees learn how likely each quality of move is
   for a *person* of this rating in this position, from ok players only.
   A second set starts from that answer and learns how strong bots differ.
2. **Evidence per move.** log(P(move | engine) / P(move | person)), the
   log-likelihood ratio. Both sides of the ratio see the same position, so
   *which* positions someone meets cannot count as evidence, only what they did
   there. That matters because bots meet weaker opponents than our players do.
3. **Evidence per side.** The sum over moves, minus what a person would be
   expected to collect in these same positions, over its standard deviation (a
   z-score). Long and short games, and all ratings, then share one scale.

The engine side never sees the rating, and ratings above ``RATING_CAP`` count as
the cap: hardly any person in the data is higher, so there is nothing to learn
there, and a higher number should not buy more benefit of the doubt.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost

from side_moves import CONTEXT


RATING_CAP = 2500
# The rating at which the engine model starts from the person model.
REFERENCE_RATING = 2400
LOSS_EDGES = [0.5, 10, 20, 40, 80, 160]
CLASSES = 4 + len(LOSS_EDGES) + 1
DEEP_CLASSES = 1 + len(LOSS_EDGES) + 1
THREADS = 10
# Engine evidence may depend on the position but not on who is playing.
PERSON_ONLY = ["rating", "base_seconds"]

PERSON_SETTINGS = {
    "max_depth": 6, "eta": 0.15, "min_child_weight": 50, "subsample": 0.8,
    "colsample_bytree": 0.8,
}
# Few bots are available, so their model may only tilt the person model.
ENGINE_SETTINGS = {"max_depth": 2, "eta": 0.05, "min_child_weight": 100, "subsample": 0.8}
PERSON_ROUNDS = 150
ENGINE_ROUNDS = 30


def outcome_classes(moves: pd.DataFrame) -> np.ndarray:
    """Which kind of move was played, best first.

    Two searches named a best move, and each is noisy. 0-1: the move is both
    searches' choice; 2-3: one search's choice; 4 and up: neither, by loss.
    The first two pairs split at a 10-centipawn loss.
    """
    first = moves["best_move_match"].to_numpy() == 1
    second = moves["gap_best_match"].to_numpy()
    agree = np.where(second >= 0, first & (second == 1), first)
    one = (second >= 0) & (first != (second == 1))
    band = np.digitize(moves["centipawn_loss"], LOSS_EDGES)
    costly = (band >= 2).astype(int)
    return np.where(agree, costly, np.where(one, 2 + costly, 4 + band))


def deep_outcome_classes(moves: pd.DataFrame) -> np.ndarray:
    """0 for the deeper search's best move, else 1 and up by loss."""
    band = np.digitize(moves["centipawn_loss"], LOSS_EDGES)
    return np.where(moves["best_move_match"] == 1, 0, 1 + band)


def _softmax(margins: np.ndarray) -> np.ndarray:
    exponent = np.exp(margins - margins.max(axis=1, keepdims=True))
    return (exponent / exponent.sum(axis=1, keepdims=True)).astype(float)


def _settings(tree_settings: dict, classes: int) -> dict:
    return tree_settings | {
        "objective": "multi:softprob", "num_class": classes, "nthread": THREADS, "seed": 7,
    }


def _capped(moves: pd.DataFrame, context: list[str]) -> pd.DataFrame:
    return moves[context].assign(rating=moves["rating"].clip(upper=RATING_CAP))


def _person_margins(person: xgboost.Booster, moves: pd.DataFrame) -> np.ndarray:
    data = xgboost.DMatrix(_capped(moves, person.feature_names), nthread=THREADS)
    return person.predict(data, output_margin=True)


def fit_person(moves, labels, classes: int, context=CONTEXT, rounds=PERSON_ROUNDS):
    """How likely a person of this rating is to play each kind of move here."""
    data = xgboost.QuantileDMatrix(_capped(moves, list(context)), labels, nthread=THREADS)
    return xgboost.train(_settings(PERSON_SETTINGS, classes), data, rounds)


def _engine_data(person, moves, labels=None, weight=None) -> xgboost.DMatrix:
    """Engine-model input: the position, starting from a 2400 person's answer."""
    names = [name for name in CONTEXT if name not in PERSON_ONLY]
    data = xgboost.DMatrix(moves[names], labels, weight=weight, nthread=THREADS)
    data.set_base_margin(_person_margins(person, moves.assign(rating=REFERENCE_RATING)))
    return data


def fit_engine(person, moves, labels, bots, classes: int):
    """How strong bots differ from ``person``, which must not use time.

    ``bots`` names the bot behind each move. A bot with many games counts for
    more than one with few, but only by the square root.
    """
    counts = pd.Series(bots).groupby(np.asarray(bots)).transform("size").to_numpy()
    weight = counts**-0.5
    data = _engine_data(person, moves, labels, weight / weight.mean())
    settings = _settings(ENGINE_SETTINGS, classes) | {"base_score": 0.0}
    return xgboost.train(settings, data, ENGINE_ROUNDS)


@dataclass
class MoveModel:
    """Person and engine models for one kind of outcome classes.

    ``timed_person`` also knows the clock and the time spent. It replaces the
    person model only: a bot's own tempo is never evidence, but "found it in
    two seconds" can make a good move more surprising for a person.
    """

    person: xgboost.Booster
    engine: xgboost.Booster
    timed_person: xgboost.Booster | None = None

    def evidence(self, moves: pd.DataFrame, timed: bool = False) -> "MoveEvidence":
        person = _softmax(_person_margins(self.timed_person if timed else self.person, moves))
        engine = self.engine.predict(_engine_data(self.person, moves)).astype(float)
        return MoveEvidence.compare(person, engine)

    def save(self, folder: Path, name: str) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for part, model in vars(self).items():
            if model is not None:
                model.save_model(folder / f"{name}_{part}.json")

    @classmethod
    def load(cls, folder: Path, name: str) -> "MoveModel":
        paths = {part: folder / f"{name}_{part}.json" for part in cls.__dataclass_fields__}
        return cls(**{
            part: xgboost.Booster(model_file=path) for part, path in paths.items() if path.exists()
        })


@dataclass
class MoveEvidence:
    """What each possible outcome of each move would be worth.

    Keeping the whole table, not just the played move, gives the expected value
    and variance under "this is a person" exactly, and lets the simulator swap
    a move's outcome without predicting again.
    """

    ratios: np.ndarray  # moves x classes, log-likelihood ratios
    expected: np.ndarray
    variance: np.ndarray

    @classmethod
    def compare(cls, person: np.ndarray, engine: np.ndarray) -> "MoveEvidence":
        ratios = np.log(engine / person)
        expected = (person * ratios).sum(axis=1)
        variance = (person * ratios**2).sum(axis=1) - expected**2
        return cls(ratios, expected, variance)

    def surprise(self, played: np.ndarray) -> np.ndarray:
        return self.ratios[np.arange(len(played)), played] - self.expected


def side_z(surprise, variance, side, sides: int) -> np.ndarray:
    """Sum the evidence of each side's moves and put it on the z scale."""
    total = np.bincount(side, surprise, minlength=sides)
    spread = np.bincount(side, variance, minlength=sides)
    return total / np.sqrt(np.maximum(spread, 1e-9))
