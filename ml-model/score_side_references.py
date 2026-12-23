"""Score the test sides with the two existing scorers: the "before" columns.

* ``consensus``: the per-game models' score. Both sides of a game get the same
  number, which is the problem the per-side models are meant to fix. Its scores
  on player and bot games come from ``side_baseline.py``; only the held-out
  dataset games are scored here.
* ``scorer``: ``side_scorer.py``'s evidence, out of fold, from the fold models
  that ``evaluate_side_model.py`` saved.

They are separate runs because one needs PyTorch and the other XGBoost, which
must not share a process on macOS. Both only read the saved models.

Usage (from ml-model/):
    ../.venv/bin/python score_side_references.py consensus
    ../.venv/bin/python score_side_references.py scorer
"""

import argparse

import numpy as np
import pandas as pd

from side_baseline import SCORES_PATH, SHARES
from side_training import SCORE_COLUMNS, side_scores_path


def both_sides(test: str, scores: pd.Series) -> pd.DataFrame:
    """The same score for White and Black of each game."""
    return pd.concat([
        pd.DataFrame({"test": test, "id": scores.index, "white": white, "score": scores.to_numpy()})
        for white in (True, False)
    ])


def consensus_scores() -> pd.DataFrame:
    from evaluate_player_model import held_out_moves, score_moves
    from side_examples import DATASET_PATH

    stored = pd.read_csv(SCORES_PATH).set_index("id")
    of_kind = {kind: rows["score"] for kind, rows in stored.groupby("kind")}
    parts = [both_sides("out of fold", of_kind[kind]) for kind in ("history", "bot")]
    parts += [both_sides(f"simulated {share}", of_kind[f"simulated {share}"]) for share in SHARES]
    moves = held_out_moves(pd.read_csv(DATASET_PATH))
    return pd.concat([*parts, both_sides("held out", score_moves(moves).min(axis=1))])


def scorer_scores() -> pd.DataFrame:
    from deep_search import load_deep
    from evaluate_side_model import Evaluation

    evaluation = Evaluation(refit=False)
    evaluation.first_stage()
    evaluation.choose_positions()
    evaluation.second_stage(load_deep())
    evaluation.simulate()
    evaluation.methods()  # Sets the reference that turns z-scores into evidence.
    rarity, pass_z = evaluation.rarity[False], evaluation.pass_z

    def table(test: str, sides: pd.DataFrame, first_z, second_z) -> pd.DataFrame:
        evidence = rarity.evidence(first_z, np.where(first_z > pass_z, second_z, np.nan))
        return sides[["id", "white"]].assign(test=test, score=evidence)

    parts = [
        table("out of fold", group.sides, group.first_z[False], group.second_z[False])
        for group in (evaluation.history, evaluation.bots)
    ]
    sampled = evaluation.history.sides.iloc[evaluation.sample]
    parts += [
        table(f"simulated {share}", sampled, *evaluation.simulated[share][False])
        for share in SHARES
    ]
    return pd.concat(parts)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("reference", choices=["consensus", "scorer"])
    reference = parser.parse_args().reference
    scores = consensus_scores() if reference == "consensus" else scorer_scores()
    scores[SCORE_COLUMNS].to_csv(side_scores_path(reference), index=False)
    print(f"wrote {len(scores)} {reference} scores")


if __name__ == "__main__":
    main()
