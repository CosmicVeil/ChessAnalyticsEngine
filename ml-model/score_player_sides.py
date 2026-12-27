"""Score every development player's games with the per-side models, honestly.

The player model learns from the per-side models' scores (**stacking**). The
saved per-side models trained on the ok development players themselves, so their
scores would look too clean for exactly those people. Here each player is
scored by a model fitted without their fold (**cross-fitting**). A new player,
whom no model has seen, is scored by the saved models instead.

``side_training.py`` already does this for ok players, but it never scores the
marked ones. One leak is closed on top of its rules: a marked player's games in
the dataset are labelled "human", so those rows never train the model that
scores that player.

XGBoost and PyTorch must not share a process (``compare_engines.py``).
Usage (from ml-model/):
    ../.venv/bin/python score_player_sides.py xgboost
    ../.venv/bin/python score_player_sides.py nnue
"""

import argparse

import numpy as np
import pandas as pd

from side_example_trials import KEPT_RECIPES, load_engine
from side_examples import CONTEXT, FOLDS, OUTCOME, SideExamples, load_examples, stable_fold
from side_more_examples import known_fingerprints, load_helped, reserved_people, training_set
from side_moves import load_sides
from side_training import side_scores_path


KEY = ["id", "player", "white"]


def player_scores_path(engine: str):
    return side_scores_path(f"players_{engine}")


def development_sides() -> SideExamples:
    """Every scored side of a development player, marked or ok, with its fold."""
    sides, moves = load_sides("history")
    sides = sides.assign(fold=sides["group"].map(stable_fold))
    examples = SideExamples(sides, moves[["side", *CONTEXT, *OUTCOME]])
    return examples.subset(np.flatnonzero(sides["enough"]))


def without_people(examples: SideExamples, weights: np.ndarray, people: set[str]):
    keep = np.flatnonzero(~examples.sides["person"].isin(people))
    return examples.subset(keep), weights[keep]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("engine", choices=("xgboost", "nnue"))
    args = parser.parse_args()
    engine, base = load_engine(args.engine), load_examples()
    helped = load_helped(base.sides, reserved_people(base.sides), known_fingerprints())
    tested = development_sides()
    sides, scores = tested.sides, np.full(len(tested.sides), np.nan)
    for fold in range(FOLDS):
        own = np.flatnonzero(sides["fold"] == fold)
        train = training_set(base, {"help": helped}, KEPT_RECIPES[str(fold)], [fold])
        model = engine.fit(*without_people(*train, set(sides["player"].iloc[own])))
        scores[own] = engine.score(model, tested.subset(own))
        print(f"  fold {fold + 1}/{FOLDS} done", flush=True)
    sides[KEY].assign(score=scores).to_csv(player_scores_path(args.engine), index=False)
    print(f"scored {len(sides)} sides of {sides['player'].nunique()} players")


if __name__ == "__main__":
    main()
