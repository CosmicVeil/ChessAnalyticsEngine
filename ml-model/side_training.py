"""The training procedure that both per-side models share.

``cross_fit`` scores every side with a model that never saw it:

* sides outside the held-out split: out of fold, by player trio or bot;
* simulated assistance: by the model of the fold the original side is in;
* the held-out dataset games: by the final model, trained on all the rest.

An engine plugs in as two functions, ``fit(examples, weights)`` and
``score(model, examples)``, so both are trained and tested identically.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from model_artifacts import MODELS_DIRECTORY
from side_examples import (
    FOLDS,
    SHARES,
    SIMULATION_PATH,
    SideExamples,
    assisted,
    training_rows,
    training_weights,
)
from side_features import ExpectedPlay


# Leaves room for the other trainer to run at the same time.
THREADS = 5
SCORE_COLUMNS = ["test", "id", "white", "score"]


def side_scores_path(engine: str, model_directory: Path = MODELS_DIRECTORY) -> Path:
    return model_directory / f"side_scores_{engine}.csv"


def fit_expected_play(examples: SideExamples, weights: np.ndarray) -> ExpectedPlay:
    """What people play, learned from the human sides of these examples only."""
    side = examples.moves["side"].to_numpy()
    human = examples.labels[side] == 0
    return ExpectedPlay.fit(examples.moves[human], weights[side][human])


def fit_on(examples: SideExamples, fold: int | None, fit, allowed=None):
    """Fit on everything that may train ``fold``; ``allowed`` narrows it further."""
    rows = training_rows(examples.sides, fold)
    if allowed is not None:
        rows = rows[allowed[rows]]
    train = examples.subset(rows)
    return fit(train, training_weights(train.sides))


def cross_fit(examples: SideExamples, fit, score, allowed=None) -> tuple[pd.DataFrame, object]:
    """``(scores, final model)``; ``scores`` has ``SCORE_COLUMNS``."""
    swaps = pd.read_csv(SIMULATION_PATH)
    tests = {"out of fold": examples.subset(np.flatnonzero(~examples.sides["held_out"]))}
    tests |= {f"simulated {share}": assisted(examples, swaps, share) for share in SHARES}
    parts = []

    def add(test: str, scored: SideExamples, scores: np.ndarray) -> None:
        parts.append(scored.sides[["id", "white"]].assign(test=test, score=scores))

    for fold in range(FOLDS):
        model = fit_on(examples, fold, fit, allowed)
        for test, tested in tests.items():
            part = tested.subset(np.flatnonzero(tested.sides["fold"] == fold))
            add(test, part, score(model, part))
        print(f"  fold {fold + 1}/{FOLDS} done", flush=True)
    final = fit_on(examples, None, fit, allowed)
    held_out = examples.subset(np.flatnonzero(examples.sides["held_out"]))
    add("held out", held_out, score(final, held_out))
    return pd.concat(parts, ignore_index=True)[SCORE_COLUMNS], final
