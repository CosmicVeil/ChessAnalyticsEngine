"""Train the per-side XGBoost model: how engine-like were *this player's* moves?

Writes ``models/side_xgboost.json``, ``models/side_xgboost_expected.json`` (what
people normally play) and ``models/side_scores_xgboost.csv`` (honest scores for
``evaluate_side_games.py``). The per-game model's files are not touched.

Trains on ``side_examples.py`` plus simulated help (``side_example_trials.train_kept``).

``--ablation`` trains three simpler versions instead, without simulated help, and saves only their
scores, to show what each part of the design is worth:

* ``naive``: just split each dataset game into its two sides, and summarise
  each side's moves as the per-game model does;
* ``naive_bots``: the same summaries, with the bot games and ok players added;
* ``dataset_only``: the residual inputs, but trained on the dataset alone.

Usage (from ml-model/):
    ../.venv/bin/python train_side_xgboost.py
    ../.venv/bin/python train_side_xgboost.py --ablation
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from model_artifacts import model_artifact_path
from side_example_trials import train_kept
from side_examples import CONTEXT, OUTCOME, SideExamples, load_examples
from side_features import ExpectedPlay, side_inputs
from side_training import THREADS, cross_fit, fit_expected_play, side_scores_path
from training_data import GAME_AGGREGATIONS


MODEL_FILENAME = "side_xgboost.json"
EXPECTED_FILENAME = "side_xgboost_expected.json"


def side_classifier() -> XGBClassifier:
    """Shallow trees, as in ``train_xgboost.py``, with fewer and larger steps.

    ``min_child_weight`` is higher because a bot side can weigh many times
    more than others, and one of them must not get a leaf of its own.
    """
    return XGBClassifier(
        n_estimators=600, max_depth=4, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.5, min_child_weight=100, tree_method="hist",
        objective="binary:logistic", n_jobs=THREADS, random_state=0,
    )


@dataclass
class SideXGBoost:
    expected: ExpectedPlay
    model: XGBClassifier

    @classmethod
    def fit(cls, examples: SideExamples, weights: np.ndarray) -> "SideXGBoost":
        expected = fit_expected_play(examples, weights)
        inputs = side_inputs(expected, examples.moves, len(examples.sides)).summary
        return cls(expected, side_classifier().fit(inputs, examples.labels, sample_weight=weights))

    def score(self, examples: SideExamples) -> np.ndarray:
        inputs = side_inputs(self.expected, examples.moves, len(examples.sides)).summary
        return self.model.predict_proba(inputs)[:, 1]

    def save(self) -> None:
        self.model.save_model(model_artifact_path(MODEL_FILENAME))
        self.expected.save(model_artifact_path(EXPECTED_FILENAME))

    @classmethod
    def load(cls, folder: Path | None = None) -> "SideXGBoost":
        def path(name: str) -> Path:
            return folder / name if folder else model_artifact_path(name)

        model = XGBClassifier()
        model.load_model(path(MODEL_FILENAME))
        return cls(ExpectedPlay.load(path(EXPECTED_FILENAME)), model)


def naive_features(examples: SideExamples) -> pd.DataFrame:
    grouped = examples.moves.groupby("side")[CONTEXT + OUTCOME]
    features = grouped.agg(list(GAME_AGGREGATIONS))
    features.columns = ["_".join(names) for names in features.columns]
    return features.fillna(0.0).assign(move_count=grouped.size())


def fit_naive(examples: SideExamples, weights: np.ndarray) -> XGBClassifier:
    return side_classifier().fit(
        naive_features(examples), examples.labels, sample_weight=weights
    )


def score_naive(model: XGBClassifier, examples: SideExamples) -> np.ndarray:
    return model.predict_proba(naive_features(examples))[:, 1]


def run_ablation(examples: SideExamples) -> None:
    dataset = (examples.sides["source"] == "dataset").to_numpy()
    versions = {
        "naive": (fit_naive, score_naive, dataset),
        "naive_bots": (fit_naive, score_naive, None),
        "dataset_only": (SideXGBoost.fit, SideXGBoost.score, dataset),
    }
    for name, (fit, score, allowed) in versions.items():
        print(f"Training {name}...", flush=True)
        cross_fit(examples, fit, score, allowed)[0].to_csv(side_scores_path(name), index=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--ablation", action="store_true")
    args = parser.parse_args()
    if args.ablation:
        run_ablation(load_examples())
        return
    print("Training the per-side XGBoost model...", flush=True)
    scores, final = train_kept(SideXGBoost.fit, SideXGBoost.score)
    scores.to_csv(side_scores_path("xgboost"), index=False)
    final.save()
    print(f"Saved {MODEL_FILENAME} and scores of {len(scores)} sides")


if __name__ == "__main__":
    main()
