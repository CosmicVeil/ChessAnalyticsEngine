"""Choose the consensus engine's two decision cutoffs for a target false positive rate.

Consensus flags a game as AI only when XGBoost's raw probability reaches ``tx``
**and** the NNUE's raw probability reaches ``tn``. This script picks the pair
(tx, tn) that catches the most AI games while flagging at most
``target_fpr`` of human games, using only out-of-fold scores on training games
(``models/oof_scores_*.csv``, written by the two trainers). Test games never
influence the cutoffs.

Each cutoff is then folded into its own model, so the live workers keep the
shared ``score >= 0.5`` rule and consensus keeps ``min(xgboost, nnue)``:

* XGBoost: ``decision_threshold`` in ``xgboost_preprocessing.json``;
* NNUE: ``decision_offset`` (the cutoff's logit) in ``nnue_model.pt``.

Neither cutoff goes below 0.5, so choosing a consensus operating point never
makes either engine looser when it runs on its own.

Usage (from ml-model/, after train_xgboost.py and train_nnue.py):
    ../.venv/bin/python calibrate_consensus.py --target-fpr 0.003
"""

import argparse
from dataclasses import dataclass

import numpy as np

from model_artifacts import MODELS_DIRECTORY, load_oof_scores


DEFAULT_TARGET_FPR = 0.003
MINIMUM_CUTOFF = 0.5


@dataclass(frozen=True)
class ConsensusCutoffs:
    xgboost: float
    nnue: float
    false_positives: int
    human_games: int
    true_positives: int
    ai_games: int

    @property
    def false_positive_rate(self) -> float:
        return self.false_positives / self.human_games

    @property
    def true_positive_rate(self) -> float:
        return self.true_positives / self.ai_games

    @property
    def accuracy(self) -> float:
        correct = self.true_positives + self.human_games - self.false_positives
        return correct / (self.human_games + self.ai_games)


def _just_above(value: float) -> float:
    """The smallest cutoff that a score equal to ``value`` fails."""
    return float(np.nextafter(value, np.inf))


def choose_consensus_cutoffs(
    xgboost_scores,
    nnue_scores,
    labels,
    target_fpr: float,
    minimum_cutoff: float = MINIMUM_CUTOFF,
) -> ConsensusCutoffs:
    """Exact search for the most sensitive cutoff pair within the FPR budget.

    For each candidate XGBoost cutoff, the NNUE cutoff is set just above the
    (budget + 1)-th highest NNUE score among the humans that pass XGBoost, which
    is the loosest NNUE cutoff that stays within budget. Candidate XGBoost
    cutoffs are the minimum plus "just above each human's score", because the
    set of flagged humans only changes there. Ties in AI games caught go to the
    pair with fewer false positives.
    """
    x = np.asarray(xgboost_scores, dtype="float64")
    n = np.asarray(nnue_scores, dtype="float64")
    labels = np.asarray(labels).astype(bool)
    if not (len(x) == len(n) == len(labels)):
        raise ValueError("scores and labels must have the same length")
    if not 0.0 <= target_fpr < 1.0:
        raise ValueError("target_fpr must be in [0, 1)")
    human_games, ai_games = int((~labels).sum()), int(labels.sum())
    if human_games == 0 or ai_games == 0:
        raise ValueError("calibration needs both human and AI games")

    budget = int(np.floor(target_fpr * human_games))
    human_x, human_n = x[~labels], n[~labels]
    candidates = [minimum_cutoff] + [
        _just_above(value) for value in np.unique(human_x) if value >= minimum_cutoff
    ]

    best = None
    for x_cutoff in candidates:
        if x_cutoff >= 1.0:
            continue
        passing = np.sort(human_n[human_x >= x_cutoff])[::-1]
        n_cutoff = minimum_cutoff
        if len(passing) > budget:
            n_cutoff = max(minimum_cutoff, _just_above(passing[budget]))
        if n_cutoff >= 1.0:
            continue
        flagged = (x >= x_cutoff) & (n >= n_cutoff)
        result = ConsensusCutoffs(
            xgboost=float(x_cutoff),
            nnue=float(n_cutoff),
            false_positives=int((flagged & ~labels).sum()),
            human_games=human_games,
            true_positives=int((flagged & labels).sum()),
            ai_games=ai_games,
        )
        key = (result.true_positives, -result.false_positives)
        if best is None or key > (best.true_positives, -best.false_positives):
            best = result
    if best is None:
        raise ValueError("no cutoff pair below 1.0 meets the target")
    return best


def aligned_oof_scores(model_directory=MODELS_DIRECTORY):
    """Both engines' out-of-fold scores, matched by game ID."""
    xgboost = load_oof_scores("xgboost", model_directory)
    nnue = load_oof_scores("nnue", model_directory)
    if set(xgboost) != set(nnue):
        raise ValueError(
            "out-of-fold files cover different games; retrain both engines "
            "on the same dataset"
        )
    game_ids = sorted(xgboost)
    if any(xgboost[game][0] != nnue[game][0] for game in game_ids):
        raise ValueError("out-of-fold files disagree on a game's label")
    labels = np.array([xgboost[game][0] for game in game_ids])
    return (
        np.array([xgboost[game][1] for game in game_ids]),
        np.array([nnue[game][1] for game in game_ids]),
        labels,
    )


def write_cutoffs(cutoffs: ConsensusCutoffs, target_fpr: float, model_directory=MODELS_DIRECTORY):
    import torch

    from model_preprocessing import set_xgboost_decision_threshold
    from nnue_model import NNUE_MODEL_FILENAME

    set_xgboost_decision_threshold(cutoffs.xgboost, model_directory)
    nnue_path = model_directory / NNUE_MODEL_FILENAME
    checkpoint = torch.load(nnue_path, map_location="cpu")
    checkpoint["decision_offset"] = float(np.log(cutoffs.nnue / (1.0 - cutoffs.nnue)))
    checkpoint.setdefault("metrics", {}).update(
        {
            "threshold": cutoffs.nnue,
            "consensus_target_fpr": target_fpr,
            "consensus_oof_false_positive_rate": cutoffs.false_positive_rate,
            "consensus_oof_true_positive_rate": cutoffs.true_positive_rate,
        }
    )
    torch.save(checkpoint, nnue_path)


def print_tradeoff(xgboost_scores, nnue_scores, labels) -> None:
    """Out-of-fold accuracy and recall at a range of false positive budgets."""
    print("Out-of-fold consensus trade-off (training games only):")
    for target in (0.02, 0.01, 0.005, 0.002, 0.001, 0.0):
        cutoffs = choose_consensus_cutoffs(xgboost_scores, nnue_scores, labels, target)
        print(
            f"  target FPR {target:6.2%}: FP {cutoffs.false_positives:>4} / "
            f"{cutoffs.human_games}  TPR {cutoffs.true_positive_rate:6.2%}  "
            f"accuracy {cutoffs.accuracy:6.2%}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target-fpr",
        type=float,
        default=DEFAULT_TARGET_FPR,
        help="highest share of human training games consensus may flag (default 0.003)",
    )
    args = parser.parse_args()

    xgboost_scores, nnue_scores, labels = aligned_oof_scores()
    print_tradeoff(xgboost_scores, nnue_scores, labels)
    cutoffs = choose_consensus_cutoffs(xgboost_scores, nnue_scores, labels, args.target_fpr)
    write_cutoffs(cutoffs, args.target_fpr)
    print(
        f"Chosen for target FPR {args.target_fpr:.2%}: XGBoost >= {cutoffs.xgboost:.6f}, "
        f"NNUE >= {cutoffs.nnue:.6f}"
    )
    print(
        f"Out of fold: FPR {cutoffs.false_positive_rate:.3%}, "
        f"TPR {cutoffs.true_positive_rate:.2%}, accuracy {cutoffs.accuracy:.2%}"
    )
    print("Wrote the cutoffs into xgboost_preprocessing.json and nnue_model.pt.")


if __name__ == "__main__":
    main()
