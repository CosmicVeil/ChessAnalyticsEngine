"""Base-model scores that are clean enough to *fit a blend* on (nested stacking).

The ordinary out-of-fold scores are enough to test a model, not to train a
second model on. Say a blend is tested on fold A and fitted on the scores of
folds B to E. The model that scored fold B was trained on A, C, D and E, so A's
people would have shaped the blend's training scores.

So for every pair of folds, one model is trained without either. It scores fold
B for the blend that is tested on A, and fold A for the blend tested on B: ten
fits per engine for five folds.

Each engine runs in its own process (XGBoost and PyTorch must not share one on
macOS). Every finished pair is kept, so a stopped run continues where it was.
The folder name holds a hash of the engine's ordinary scores: after the engine
is retrained, old pairs are no longer found and are made again.

Usage (from ml-model/, after the engine's own trainer):
    ../.venv/bin/python side_nested.py xgboost
    ../.venv/bin/python side_nested.py nnue
    ../.venv/bin/python side_nested.py scorer_live
    ../.venv/bin/python side_nested.py scorer_full
"""

import argparse
import hashlib
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from model_artifacts import MODELS_DIRECTORY
from side_examples import FOLDS, SideExamples, load_examples, training_rows, training_weights
from side_training import side_scores_path


ENGINES = ("xgboost", "nnue", "scorer_live", "scorer_full")
PAIRS = list(combinations(range(FOLDS), 2))
COLUMNS = ["tested_fold", "id", "white", "score"]


def nested_folder(engine: str, model_directory: Path = MODELS_DIRECTORY) -> Path:
    scores = side_scores_path(engine, model_directory).read_bytes()
    version = hashlib.md5(scores).hexdigest()[:10]
    return model_directory / "side_nested" / f"{engine}-{version}"


def pair_rows(sides: pd.DataFrame, pair: tuple[int, int]) -> np.ndarray:
    """Rows that may train a model for both folds of ``pair``."""
    return np.intersect1d(*(training_rows(sides, fold) for fold in pair))


def score_pair(examples: SideExamples, pair: tuple[int, int], fit, score) -> pd.DataFrame:
    """Scores for fitting the blend that is tested on ``tested_fold``."""
    train = examples.subset(pair_rows(examples.sides, pair))
    model = fit(train, training_weights(train.sides))
    parts = []
    for tested_fold, scored_fold in (pair, pair[::-1]):
        wanted = (examples.sides["fold"] == scored_fold) & ~examples.sides["held_out"]
        part = examples.subset(np.flatnonzero(wanted))
        parts.append(part.sides[["id", "white"]].assign(
            tested_fold=tested_fold, score=score(model, part)
        ))
    return pd.concat(parts)[COLUMNS]


def run(engine: str, examples: SideExamples, fit, score) -> None:
    folder = nested_folder(engine)
    folder.mkdir(parents=True, exist_ok=True)
    for pair in PAIRS:
        path = folder / f"without_{pair[0]}_{pair[1]}.csv"
        if not path.exists():
            unfinished = path.with_suffix(".tmp")
            score_pair(examples, pair, fit, score).to_csv(unfinished, index=False)
            unfinished.rename(path)
        print(f"  {engine}: pair {pair} done", flush=True)


def load_nested(engine: str, model_directory: Path = MODELS_DIRECTORY) -> pd.DataFrame:
    folder = nested_folder(engine, model_directory)
    paths = [folder / f"without_{first}_{second}.csv" for first, second in PAIRS]
    if not all(path.exists() for path in paths):
        raise FileNotFoundError(
            f"{engine} has new or incomplete scores: run side_nested.py {engine} first"
        )
    return pd.concat(map(pd.read_csv, paths), ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("engine", choices=ENGINES)
    engine = parser.parse_args().engine
    if engine == "nnue":
        import torch

        from side_training import THREADS
        from train_side_nnue import SideNNUE as Model

        torch.set_num_threads(THREADS)
    elif engine == "xgboost":
        from train_side_xgboost import SideXGBoost as Model
    elif engine == "scorer_live":
        from side_scorer_no_rating import LiveScorer as Model
    else:
        from side_scorer_no_rating import FullScorer as Model, load_full_examples

        run(engine, load_full_examples(), Model.fit, Model.score)
        return
    run(engine, load_examples(), Model.fit, Model.score)


if __name__ == "__main__":
    main()
