"""Set the average's cutoff for the retrained models, and test it on other people.

The first cutoff came from ok players of all strengths and flagged 2.6% of new
2200+ people instead of 1%. A score without a rating cannot have a fair cutoff
for everybody, so the strict choice is made here: 1% of the *strong* new people
(the first batch of ``check_side_blend.py``). Weaker people are then flagged less.

A cutoff flags exactly 1% of the people it was set on, which proves nothing. So
the share that counts is the one in the second batch: other people, never used
for anything else. The rule was fixed before those scores existed.

Writes ``models/after_more_examples/side_blend_live.json``. It holds the scaling
and this cutoff for the ``average`` rule only: the learned blend was not refitted,
so its weights are zero and it must not be used from this file.

Usage (from ml-model/), after ``check_side_blend.py`` games and score for both batches:
    ../.venv/bin/python calibrate_side_blend.py
"""

import numpy as np
import pandas as pd

import check_side_blend as check
from evaluate_side_games import RATING_BANDS
from evaluate_side_model import share_interval
from side_blend import KEY, TARGET_FLAGGED
from side_examples import load_examples
from side_training import side_scores_path


VERSION = "after"
RULE = "average"


def strict_cutoff(scores: pd.Series) -> float:
    """The score that 1% of these sides exceed."""
    if scores.isna().any() or len(scores) < 10 / TARGET_FLAGGED:
        raise ValueError("a 1% cutoff needs at least 1,000 scored sides")
    return float(scores.quantile(1 - TARGET_FLAGGED))


def batch_scores(batch: str, blend) -> pd.DataFrame:
    """The average of every side of a batch, with who played it."""
    check.use_batch(batch)
    files = {name: name if name == "scorer_live" else f"{name}_{VERSION}"
             for name in check.ENGINES}
    scores = pd.concat([
        pd.read_csv(check.FOLDER / f"scores_{file}.csv").set_index(["test", *KEY])["score"]
        .rename(name) for name, file in files.items()
    ], axis=1)
    sides = pd.read_csv(check.FOLDER / "sides.csv").set_index(["test", *KEY])
    return sides[["person", "group", "kind", "rating"]].assign(
        score=pd.Series(blend.rules(scores)[RULE], scores.index))


def old_ok_scores(blend) -> pd.DataFrame:
    """Out-of-fold averages of the ok players, who include weaker people."""
    folder = check.VERSIONS[VERSION]
    scores = pd.concat([
        pd.read_csv(side_scores_path(
            name, check.MODELS_DIRECTORY if name == "scorer_live" else folder))
        .query("test == 'out of fold'").set_index(KEY)["score"].rename(name)
        for name in check.ENGINES
    ], axis=1, join="inner")
    sides = load_examples().sides
    ok = sides[sides["kind"] == "ok"].set_index(KEY)[["person", "rating"]]
    return ok.assign(score=pd.Series(blend.rules(scores)[RULE], scores.index))


def main() -> None:
    blend, _, old_limits = check.frozen(VERSION)
    first, second = (batch_scores(batch, blend) for batch in check.BATCHES)
    setting = first.loc["new"].query("kind == 'person'")
    testing = second.loc["new"].query("kind == 'person'")
    if set(setting["person"]) & set(testing["person"]):
        raise ValueError("somebody is in both batches")
    old, new = float(old_limits[RULE]), strict_cutoff(setting["score"])
    rng = np.random.default_rng(7)

    def line(name: str, rows: pd.DataFrame, by: str = "person") -> None:
        shares = "   ".join(
            f"{label} {(rows['score'] > cutoff).mean():6.2%} "
            f"({share_interval((rows['score'] > cutoff).to_numpy(), rows[by].to_numpy(), rng)})"
            for label, cutoff in (("old", old), ("new", new)))
        print(f"  {name:<28} {len(rows):>6} sides   {shares}")

    def bands(rows: pd.DataFrame) -> None:
        for band, part in rows.groupby(pd.cut(rows["rating"], RATING_BANDS, right=False),
                                       observed=True):
            line(str(band), part)

    print(f"Cutoff {old:.4f} -> {new:.4f}, set on {len(setting)} sides of "
          f"{setting['person'].nunique()} people")
    print(f"\n# The test: {testing['person'].nunique()} other new people (goal: 1%)")
    line("all", testing)
    bands(testing)
    print("\n# Old ok players, out of fold")
    ok = old_ok_scores(blend)
    line("all", ok)
    bands(ok)
    print("\n# Caught")
    for test in second.index.unique(0):
        if test != "new":
            line(f"{test}, second batch", second.loc[test])
    line("engine sides, first batch", first.loc["new"].query("kind == 'engine'"))

    blend.flag_above = {RULE: new}
    path = check.VERSIONS[VERSION] / "side_blend_live.json"
    blend.save(path)
    print(f"\nsaved {path.name} next to the retrained models")


if __name__ == "__main__":
    main()
