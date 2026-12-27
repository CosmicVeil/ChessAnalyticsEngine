"""Do more examples help? Learning curves, nested weights, and honest scores.

    ../.venv/bin/python side_example_trials.py curves          # XGBoost
    ../.venv/bin/python side_example_trials.py select          # XGBoost
    ../.venv/bin/python side_example_trials.py score xgboost
    ../.venv/bin/python side_example_trials.py score nnue      # its own process
    ../.venv/bin/python side_example_trials.py help_curve      # XGBoost
    ../.venv/bin/python side_example_trials.py keep xgboost --variants help
    ../.venv/bin/python side_example_trials.py keep nnue --variants help

* ``curves`` trains on a part of the bots, people or tournament games. If the
  last step still helps, more of that kind is worth getting.
* ``select`` picks each extra's weight by **nested cross-validation**: for tested
  fold k, models are trained without folds k and j and judged on fold j. Fold k,
  the held-out games and both help tests play no part in its own choice.
* ``score`` refits with those weights, for each extra alone and all together, and
  writes ``models/side_scores_<engine>_<variant>.csv``.
* ``help_curve`` does the same as ``curves`` for the number of helped people.
* ``keep`` makes one variant the per-side model: it saves the final model and its
  scores under the usual names, in the usual format. ``base`` is the first version,
  without extra examples.

``train_side_xgboost.py`` and ``train_side_nnue.py`` train the kept version through
``train_kept``, so the normal commands never bring the first version back.

The weights are chosen with XGBoost, which is quick, and used for the NNUE too.
"""

import argparse
import itertools
import json

import numpy as np
import pandas as pd

from model_artifacts import MODELS_DIRECTORY
from side_examples import (
    FOLDS,
    SHARES,
    SIMULATION_PATH,
    STRONG_BOT,
    SideExamples,
    assisted,
    combine,
    load_examples,
    training_weights,
)
from side_more_examples import (
    base_rows,
    extra_rows,
    help_test,
    known_fingerprints,
    load_extras,
    load_helped,
    reserved_people,
    training_set,
)
from side_training import SCORE_COLUMNS, side_scores_path


OPTIONS = {
    "people": (0.15, 0.45),
    "strong": (0.1, 0.3),
    "bots": (0.1, 0.2),
    "weak_bots": (0.1, 0.2),
    "help": (0.1, 0.3),
}
BASE, COMBINED = "base", "combined"
# No new examples, only the original bot games at the weight that ``bots`` chose.
# Without it, a gain from the weight would look like a gain from the new bots.
CONTROL = "bot_weight"
CONTROL_RECIPE = {CONTROL: 0.2}
VARIANTS = (BASE, *OPTIONS, COMBINED, CONTROL)
# The version in use: simulated help only, at the weights ``select`` chose without
# the fold that each of them is tested on.
KEPT_RECIPES = {"0": {"help": 0.3}, "1": {"help": 0.3}, "2": {"help": 0.1},
                "3": {"help": 0.1}, "4": {"help": 0.1}, "final": {"help": 0.3}}
CRITICAL = "critical help"
FLAGGED = 0.01
# As in evaluate_side_model.py, which cannot be imported here: it loads XGBoost.
CLEAR_EDGE = 400
CHOICES_PATH = MODELS_DIRECTORY / "side_example_choices.json"
TRIALS_PATH = MODELS_DIRECTORY / "side_example_trials.csv"
CURVES_PATH = MODELS_DIRECTORY / "side_example_curves.csv"
HELP_CURVE_PATH = MODELS_DIRECTORY / "side_example_help_curve.csv"
CURVE_PARTS = (0.25, 0.5, 1.0)
CURVE_SEEDS = 2


def measures(sides: pd.DataFrame, scores: np.ndarray) -> dict[str, float]:
    """Shares caught and flagged on one fold, at 1% of its own ordinary sides."""
    kind, rating, edge = sides["kind"], sides["rating"], sides["edge"]
    ordinary = np.quantile(scores[(kind == "ok").to_numpy()], 1 - FLAGGED)
    masks = {
        "strong bots caught": (kind == "bot") & (rating >= STRONG_BOT),
        "training help caught": kind == "helped",
        "opponents flagged": kind == "opponent",
        "favourites flagged": (kind == "ok") & (edge >= CLEAR_EDGE),
        "strong people flagged": (kind == "ok") & (rating >= STRONG_BOT),
    }
    found = {name: float((scores[mask.to_numpy()] > ordinary).mean())
             for name, mask in masks.items() if mask.any()}
    human = scores[(kind == "human").to_numpy()]
    engine = scores[(kind == "engine").to_numpy()]
    return found | {"tournament engines caught":
                    float((engine > np.quantile(human, 1 - FLAGGED)).mean())}


def criterion(found: dict[str, float]) -> float:
    """Fixed before the first trial: mean share caught minus mean share wrongly flagged."""
    caught = [value for name, value in found.items() if name.endswith("caught")]
    flagged = [value for name, value in found.items() if name.endswith("flagged")]
    return float(np.mean(caught) - np.mean(flagged))


def inner_sides(base: SideExamples, extras: dict, tested: int, judged: int) -> SideExamples:
    """What a model may be judged on when ``tested`` is kept for the final test."""
    rows = base_rows(base.sides, [tested], weak_bots=True)
    rows = rows[(base.sides["fold"] == judged).to_numpy()[rows]]
    helped = extras["help"]
    keep = extra_rows(helped, base.sides, [tested])
    mine = ((helped.sides["fold"] == judged) & (helped.sides["kind"] == "helped")).to_numpy()
    return combine([base.subset(rows), helped.subset(keep[mine[keep]])])


def trial_recipes() -> dict[str, dict[str, float]]:
    recipes = {BASE: {}, f"{CONTROL} 0.2": CONTROL_RECIPE}
    for extra, shares in OPTIONS.items():
        recipes |= {f"{extra} {share}": {extra: share} for share in shares}
    return recipes


def run_trials(base: SideExamples, extras: dict, fit, score) -> pd.DataFrame:
    """One row per recipe, tested fold and judged fold. Resumable per recipe."""
    done = pd.read_csv(TRIALS_PATH) if TRIALS_PATH.exists() else pd.DataFrame({"recipe": []})
    helped = extras["help"].sides
    for name, recipe in trial_recipes().items():
        if (done["recipe"] == name).any():
            continue
        rows = []
        for pair in itertools.combinations(range(FOLDS), 2):
            avoid = set(helped.loc[helped["fold"].isin(pair), "person"])
            model = fit(*training_set(base, extras, recipe, pair, avoid))
            for tested, judged in (pair, pair[::-1]):
                sides = inner_sides(base, extras, tested, judged)
                found = measures(sides.sides, score(model, sides))
                rows.append({"recipe": name, "tested": tested, "judged": judged,
                             "criterion": criterion(found), **found})
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        done.to_csv(TRIALS_PATH, index=False)
        print(f"{name}: {np.mean([row['criterion'] for row in rows]):.4f}", flush=True)
    return done


def choose(trials: pd.DataFrame) -> dict[str, dict[str, dict[str, float]]]:
    """``{variant: {fold: recipe}}``; fold ``"final"`` uses every trial.

    Alone, an extra gets its best weight. Combined, it must also beat the
    original examples in the same folds, or it is left out.
    """
    recipes = trial_recipes()
    choices = {variant: {} for variant in VARIANTS}
    for fold in [*range(FOLDS), "final"]:
        part = trials if fold == "final" else trials[trials["tested"] == fold]
        value = part.groupby("recipe")["criterion"].mean()
        choices[BASE][str(fold)], combined = {}, {}
        choices[CONTROL][str(fold)] = CONTROL_RECIPE
        for extra in OPTIONS:
            best = max((name for name in recipes if extra in recipes[name]), key=value.get)
            choices[extra][str(fold)] = recipes[best]
            if value[best] > value[BASE]:
                combined |= recipes[best]
        choices[COMBINED][str(fold)] = combined
    return choices


def cross_fit_recipe(base: SideExamples, extras: dict, recipes: dict, fit, score):
    """``side_training.cross_fit`` with extra training examples; same tests, plus one."""
    swaps = pd.read_csv(SIMULATION_PATH)
    tests = {"out of fold": base.subset(np.flatnonzero(~base.sides["held_out"]))}
    tests |= {f"simulated {share}": assisted(base, swaps, share) for share in SHARES}
    tests[CRITICAL] = help_test(base)
    parts = []

    def add(test: str, scored: SideExamples, scores: np.ndarray) -> None:
        parts.append(scored.sides[["id", "white"]].assign(test=test, score=scores))

    for fold in range(FOLDS):
        model = fit(*training_set(base, extras, recipes[str(fold)], [fold]))
        for test, tested in tests.items():
            part = tested.subset(np.flatnonzero(tested.sides["fold"] == fold))
            add(test, part, score(model, part))
    final = fit(*training_set(base, extras, recipes["final"], []))
    held_out = base.subset(np.flatnonzero(base.sides["held_out"]))
    add("held out", held_out, score(final, held_out))
    return pd.concat(parts, ignore_index=True)[SCORE_COLUMNS], final


def train_kept(fit, score):
    """``(scores, final model)`` of the version in use, for the two trainers."""
    base = load_examples()
    helped = load_helped(base.sides, reserved_people(base.sides), known_fingerprints())
    if helped.sides.empty:
        raise FileNotFoundError(
            "no simulated help found: run analyse_side_extras.py plan, then help")
    scores, final = cross_fit_recipe(base, {"help": helped}, KEPT_RECIPES, fit, score)
    # Only ``compare_side_examples.py`` knows this test.
    return scores[scores["test"] != CRITICAL].reset_index(drop=True), final


def curve_rows(sides: pd.DataFrame, what: str, part: float, seed: int) -> np.ndarray:
    """Keep ``part`` of the groups of one kind, and everything of the other kinds."""
    kinds = {"bots": ["bot", "opponent"], "people": ["ok"], "tournament games": ["engine"]}[what]
    mine = sides["kind"].isin(kinds).to_numpy()
    names = np.sort(sides.loc[mine, "group"].unique())
    count = max(1, round(part * len(names)))
    kept = np.random.default_rng(seed).choice(names, count, replace=False)
    return np.flatnonzero(~mine | sides["group"].isin(kept).to_numpy())


def run_curves(base: SideExamples, fit, score) -> None:
    rows = []
    for what, part, seed in itertools.product(
        ("bots", "people", "tournament games"), CURVE_PARTS, range(CURVE_SEEDS)
    ):
        # All of it is the same model for every kind and seed.
        if part == 1 and (seed or what != "bots"):
            continue
        for fold in range(FOLDS):
            train = base.subset(base_rows(base.sides, [fold]))
            train = train.subset(curve_rows(train.sides, what, part, seed))
            model = fit(train, training_weights(train.sides))
            tested = base.subset(np.flatnonzero(
                (base.sides["fold"] == fold) & ~base.sides["held_out"]))
            rows.append({"what": what if part < 1 else "all", "part": part, "seed": seed,
                         "fold": fold, **measures(tested.sides, score(model, tested))})
        pd.DataFrame(rows).to_csv(CURVES_PATH, index=False)
        print(what, part, seed, flush=True)


def run_help_curve(base: SideExamples, extras: dict, recipe: dict, fit, score) -> None:
    """The two help tests, neither trained on, for a part of the helped people."""
    swaps = pd.read_csv(SIMULATION_PATH)
    tests = {f"simulated {share}": assisted(base, swaps, share) for share in SHARES}
    tests[CRITICAL] = help_test(base)
    people = np.sort(extras["help"].sides["person"].unique())
    rows = []
    for part in CURVE_PARTS:
        kept = np.random.default_rng(0).choice(people, round(part * len(people)), replace=False)
        some = extras["help"].subset(
            np.flatnonzero(extras["help"].sides["person"].isin(kept)))
        for fold in range(FOLDS):
            model = fit(*training_set(base, {"help": some}, recipe, [fold]))
            mine = (base.sides["fold"] == fold).to_numpy()
            ok = base.subset(np.flatnonzero(mine & (base.sides["kind"] == "ok").to_numpy()))
            cutoff = np.quantile(score(model, ok), 1 - FLAGGED)
            rows.append({"part": part, "people": len(kept), "fold": fold} | {
                name: (score(model, tested.subset(np.flatnonzero(
                    tested.sides["fold"] == fold))) > cutoff).mean()
                for name, tested in tests.items()})
        pd.DataFrame(rows).to_csv(HELP_CURVE_PATH, index=False)
        print(pd.DataFrame(rows).groupby("people").mean().round(4).to_string(), flush=True)


def load_engine(name: str):
    if name == "nnue":
        import torch

        from side_training import THREADS
        from train_side_nnue import SideNNUE

        torch.set_num_threads(THREADS)
        return SideNNUE
    from train_side_xgboost import SideXGBoost

    return SideXGBoost


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("step", choices=("curves", "select", "score", "help_curve", "keep"))
    parser.add_argument("engine", nargs="?", choices=("xgboost", "nnue"), default="xgboost")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    args = parser.parse_args()
    engine, base = load_engine(args.engine), load_examples()
    if args.step == "curves":
        run_curves(base, engine.fit, engine.score)
        return
    extras = load_extras(base.sides)
    if args.step == "select":
        choices = choose(run_trials(base, extras, engine.fit, engine.score))
        CHOICES_PATH.write_text(json.dumps(choices, indent=1), encoding="utf-8")
        print(json.dumps(choices, indent=1))
        return
    choices = json.loads(CHOICES_PATH.read_text(encoding="utf-8"))
    if args.step == "help_curve":
        run_help_curve(base, extras, choices["help"]["final"], engine.fit, engine.score)
        return
    if args.step == "keep":
        [variant] = args.variants
        engine.fit(*training_set(base, extras, choices[variant]["final"], [])).save()
        scores = pd.read_csv(side_scores_path(f"{args.engine}_{variant}"))
        scores[scores["test"] != CRITICAL].to_csv(side_scores_path(args.engine), index=False)
        print(f"{variant} is now the per-side {args.engine} model")
        return
    for variant in args.variants:
        path = side_scores_path(f"{args.engine}_{variant}")
        if path.exists():
            continue
        scores, _ = cross_fit_recipe(
            base, extras, choices[variant], engine.fit, engine.score)
        scores.to_csv(path, index=False)
        print(f"scored {args.engine} {variant}", flush=True)


if __name__ == "__main__":
    main()
