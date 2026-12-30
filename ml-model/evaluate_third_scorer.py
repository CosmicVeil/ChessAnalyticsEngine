"""Does the live scorer help the player check as a third input per game?

The player check weighs two per-side scores of each game (XGBoost and NNUE) and
how even the thinking times are. The candidate adds the rating-free scorer of
``side_scorer_no_rating.py``, which needs only what a PGN has.

**Fixed before the first result.** One candidate only, because the development
players have been used many times. The scorer's score gets the same "minus the
usual score at that rating" step as the other two. It is kept if, against the
current version, it clearly raises the catch at 1% or the AUC (the 95% interval
of the paired difference is above zero) and clearly lowers neither.

The scorer is cross-fitted as in ``score_player_sides.py``: each player is
scored by a model that never saw their fold or them. Only development players
are read. Nothing is frozen, and the final test players are not touched.

Usage (from ml-model/), after score_player_sides.py for both engines:
    ../.venv/bin/python evaluate_third_scorer.py score
    ../.venv/bin/python evaluate_third_scorer.py compare
"""

import argparse

import numpy as np
import pandas as pd

import evaluate_player_verdict as check
import evaluate_players as first
from player_model import MIN_SCORED_GAMES, cutoff_for
from score_player_sides import KEY, development_sides, player_scores_path, without_people
from side_examples import FOLDS, load_examples
from side_scorer_no_rating import LiveScorer
from side_training import training_rows, training_weights


THIRD = "scorer_live"
CURRENT = "pair + time, by rating"
CANDIDATE = "with the live scorer"


def score() -> None:
    base, tested = load_examples(), development_sides()
    sides, scores = tested.sides, np.full(len(tested.sides), np.nan)
    for fold in range(FOLDS):
        own = np.flatnonzero(sides["fold"] == fold)
        train = base.subset(training_rows(base.sides, fold))
        train, weights = without_people(
            train, training_weights(train.sides), set(sides["player"].iloc[own]))
        scores[own] = LiveScorer.fit(train, weights).score(tested.subset(own))
        print(f"  fold {fold + 1}/{FOLDS} done", flush=True)
    sides[KEY].assign(score=scores).to_csv(player_scores_path(THIRD), index=False)
    print(f"scored {len(sides)} sides of {sides['player'].nunique()} players")


def compare() -> None:
    sides, moves = check.load_sides_with_scores()
    stored = pd.read_csv(player_scores_path(THIRD), keep_default_na=False).set_index(KEY)
    sides[THIRD] = stored["score"].reindex(pd.MultiIndex.from_frame(sides[KEY])).to_numpy()
    if sides.loc[sides["enough"], THIRD].isna().any():
        raise ValueError("some games have no score from the live scorer")

    # The check's own code, told about one more score.
    current = check.VERSIONS[CURRENT]
    check.PAIR = [*check.PAIR, THIRD]
    check.VERSIONS = {CURRENT: current, CANDIDATE: [*current, f"{THIRD}_by_rating"]}
    games, players, models = check.cross_fit(sides, moves)
    judged = players[players["games"] >= MIN_SCORED_GAMES]
    print("\n".join(check.compare(judged)))

    marked = judged["marked"]
    print(f"\njudged: {marked.sum()} marked, {(~marked).sum()} ok players")
    for version in check.VERSIONS:
        cutoff = cutoff_for(judged.loc[~marked, version].to_numpy())
        over = judged[version] > cutoff
        strong = over & (judged[f"{version} (strict)"] > cutoff)
        winners = ~marked & (judged["win rate"] >= 0.7)
        quiet = marked & (judged["win rate"] < 0.5)
        print(f"\n# {version}")
        print(f"  strong signs: marked {first.share(strong[marked].to_numpy())}, "
              f"ok {first.share(strong[~marked].to_numpy())}")
        print(f"  ok players who win 70%+ over the line {first.share(over[winners].to_numpy())}")
        print(f"  marked players who win under half caught {first.share(over[quiet].to_numpy())}")
        print("\n".join(check.input_lines(sides, games, judged, models[version], cutoff)))
    weights = [models[CANDIDATE][fold].weights for fold in sorted(models[CANDIDATE])]
    print(f"\nweights of {check.VERSIONS[CANDIDATE]} by fold:\n{np.round(weights, 2)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", choices=("score", "compare"))
    {"score": score, "compare": compare}[parser.parse_args().action]()


if __name__ == "__main__":
    main()
