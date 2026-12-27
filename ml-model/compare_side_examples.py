"""Compare the per-side models trained with and without each kind of extra example.

Reads the score files of ``side_example_trials.py score`` and uses exactly the
sides, tests, cutoffs and bootstrap of ``evaluate_side_games.py``. Every number is
the side consensus. Differences are paired: in each of the 1,000 draws both
versions see the same people, bots and cutoff sides.

Usage (from ml-model/):
    ../.venv/bin/python compare_side_examples.py [--engine xgboost|nnue]
"""

import argparse

import numpy as np
import pandas as pd

from evaluate_side_games import (
    DRAWS,
    KEY,
    NEW,
    TARGET_FLAGGED,
    Comparison,
    add_consensus,
    load_scores,
)
from evaluate_side_model import CLEAR_EDGE, caught_draws
from side_example_trials import BASE, CRITICAL, VARIANTS
from side_examples import SHARES, STRONG_BOT, load_examples
from side_training import side_scores_path


HELD_OUT_TARGETS = (0.0033, 0.01)


def variant_scores(variant: str, sides: pd.DataFrame, engine: str | None) -> pd.Series:
    """The consensus of one variant, or one engine's own score."""
    columns = {
        name: pd.read_csv(side_scores_path(f"{key}_{variant}")).drop_duplicates(KEY)
        .set_index(KEY)["score"]
        for name, key in (("side XGBoost", "xgboost"), ("side NNUE", "nnue"))
        if engine in (None, key)
    }
    if engine:
        return next(iter(columns.values()))
    return add_consensus(pd.DataFrame(columns), sides)[0][NEW]


def available(engine: str | None) -> list[str]:
    engines = [engine] if engine else ["xgboost", "nnue"]
    return [variant for variant in VARIANTS
            if all(side_scores_path(f"{key}_{variant}").exists() for key in engines)]


def tested_sides(sides: pd.DataFrame, scores: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """``(ordinary sides, {test: (scored sides, column to resample by)})``.

    ``evaluate_side_games.py`` only counts sides that every older method scored
    too, so the same condition is applied here through its own score files.
    """
    everything = load_scores()
    reference = everything.dropna()
    indexed = sides.set_index(["id", "white"])

    def of(test: str, wanted: pd.DataFrame, like: str | None = None) -> pd.DataFrame:
        known = reference.loc[like or test].index
        kept = wanted[wanted.index.isin(known)]
        found = scores.loc[test].reindex(kept.index)
        return found.dropna().join(kept[["person", "group", "edge", "rating"]])

    kind = indexed["kind"]
    ok, bots = indexed[kind == "ok"], indexed[kind == "bot"]
    # The sample includes 32 sides whose moves were too few for a simulated score.
    sample = ok[ok.index.isin(everything.loc[f"simulated {SHARES[0]}"].index)]
    out = "out of fold"
    tests = {
        "Bot sides caught": (of(out, bots), "group"),
        f"Bot sides rated {STRONG_BOT}+ caught":
            (of(out, bots[bots["rating"] >= STRONG_BOT]), "group"),
        "Bots' human opponents flagged": (of(out, indexed[kind == "opponent"]), "person"),
        **{f"Simulated help on {share:.0%} caught": (of(f"simulated {share}", sample), "person")
           for share in SHARES},
        "Held-out kind: help in critical positions":
            (of(CRITICAL, sample, f"simulated {SHARES[0]}"), "person"),
        f"Ok sides with a {CLEAR_EDGE}+ edge flagged":
            (of(out, ok[ok["edge"] >= CLEAR_EDGE]), "person"),
    }
    return of(out, sample), tests


def add_line(lines: list, title: str, values: dict, draws: dict) -> None:
    """One table row per variant: the value, its interval, and the change from ``BASE``."""
    for variant, value in values.items():
        low, high = np.quantile(draws[variant], [0.025, 0.975])
        change = np.quantile(draws[variant] - draws[BASE], [0.025, 0.975])
        lines.append({
            "measure": title, "variant": variant, "value": f"{value:.1%}",
            "interval": f"{low:.1%} to {high:.1%}",
            "change": f"{(value - values[BASE]) * 100:+.1f}",
            "paired": "" if variant == BASE else
                      f"{change[0] * 100:+.1f} to {change[1] * 100:+.1f}",
        })


def caught_lines(lines: list, people: pd.DataFrame, tests: dict, variants: list[str]) -> None:
    human = {name: people[name].to_numpy() for name in variants}
    arrays = {test: ({name: found[name].to_numpy() for name in variants}, found[by].to_numpy())
              for test, (found, by) in tests.items()}
    draws = caught_draws(human, people["person"].to_numpy(), arrays)
    for test, (values, _) in arrays.items():
        shares = {name: (values[name] > np.quantile(human[name], 1 - TARGET_FLAGGED)).mean()
                  for name in variants}
        add_line(lines, test, shares, {name: draws[test, name] for name in variants})


def same_game_lines(lines: list, sides: pd.DataFrame, scores: pd.DataFrame,
                    variants: list[str]) -> None:
    """How often a bot scores above its own opponent, resampling whole bots."""
    known = load_scores().dropna().loc["out of fold"].index
    found = scores.loc["out of fold"].reset_index().merge(
        sides[["id", "white", "kind", "group"]], on=["id", "white"])
    found = found[pd.MultiIndex.from_frame(found[["id", "white"]]).isin(known)]
    pairs = found[found["kind"] == "bot"].merge(
        found[found["kind"] == "opponent"], on="id", suffixes=("", "_person"))
    better = {name: ((np.sign(pairs[name] - pairs[f"{name}_person"]) + 1) / 2).to_numpy()
              for name in variants}
    codes, names = pd.factorize(pairs["group"])
    rng = np.random.default_rng(7)
    picks = rng.integers(len(names), size=(DRAWS, len(names)))
    sizes = np.bincount(codes)
    draws = {name: (np.bincount(codes, value)[picks].sum(axis=1) / sizes[picks].sum(axis=1))
             for name, value in better.items()}
    add_line(lines, "Bot scores above its own opponent",
             {name: value.mean() for name, value in better.items()}, draws)


def rating_lines(lines: list, sides: pd.DataFrame, scores: pd.DataFrame,
                 variants: list[str]) -> None:
    """All ok sides, at a cutoff that flags 1% of all of them; people are resampled."""
    ok = sides[sides["kind"] == "ok"].merge(
        scores.loc["out of fold"].reset_index(), on=["id", "white"])
    bands = {"2400-2599": ok["rating"].between(STRONG_BOT, 2599), "2600+": ok["rating"] >= 2600}
    codes, names = pd.factorize(ok["person"])
    rng = np.random.default_rng(7)
    picks = [np.bincount(rng.integers(len(names), size=len(names)), minlength=len(names))
             for _ in range(DRAWS)]
    for band, mask in bands.items():
        values, draws = {}, {}
        for name in variants:
            flagged = (ok[name] > ok[name].quantile(1 - TARGET_FLAGGED)).to_numpy()
            values[name] = flagged[mask].mean()
            hits = np.bincount(codes, flagged & mask, minlength=len(names))
            sizes = np.bincount(codes, mask, minlength=len(names))
            draws[name] = np.array([(pick @ hits) / (pick @ sizes) for pick in picks])
        add_line(lines, f"Ok sides rated {band} flagged", values, draws)


def held_out_lines(lines: list, sides: pd.DataFrame, scores: pd.DataFrame,
                   variants: list[str]) -> None:
    """A game counts as flagged when either side is, as in ``evaluate_side_games.py``."""
    # Also the games in which neither side has enough moves: those are never flagged.
    reference = pd.read_csv(side_scores_path("consensus")).query("test == 'held out'")
    every = pd.Index(reference["id"].unique())
    judged = sides.loc[sides["held_out"], "id"].unique()
    every = every[every.isin(judged) | ~every.isin(Comparison.skipped())]
    highest = (scores.loc["held out"].groupby(level="id")[variants].max()
               .reindex(every).fillna(-np.inf))
    label = every.str.endswith("Cheating")
    people, engines = np.flatnonzero(~label), np.flatnonzero(label)
    rng = np.random.default_rng(7)
    picks = [(rng.choice(people, len(people)), rng.choice(engines, len(engines)))
             for _ in range(DRAWS)]
    for target in HELD_OUT_TARGETS:
        values, draws = {}, {}
        for name in variants:
            score = highest[name].to_numpy()

            def share(human, machine, score=score):
                return (score[machine] > np.quantile(score[human], 1 - target)).mean()

            values[name] = share(people, engines)
            draws[name] = np.array([share(*pick) for pick in picks])
        add_line(lines, f"Held-out engine games caught at {target:.2%}", values, draws)


def compare(engine: str | None) -> pd.DataFrame:
    sides, variants = load_examples().sides, available(engine)
    scores = pd.concat(
        [variant_scores(name, sides, engine).rename(name) for name in variants], axis=1)
    people, tests = tested_sides(sides, scores)
    lines = []
    caught_lines(lines, people, tests, variants)
    # Like against like: the cutoff also comes from sides with a clear edge.
    [ok_edge] = [found for name, (found, _) in tests.items() if name.endswith("edge flagged")]
    bots, _ = tests["Bot sides caught"]
    caught_lines(lines, ok_edge, {
        f"Bot sides with a {CLEAR_EDGE}+ edge, cutoff from such ok sides":
            (bots[bots["edge"] >= CLEAR_EDGE], "group")}, variants)
    same_game_lines(lines, sides, scores, variants)
    rating_lines(lines, sides, scores, variants)
    held_out_lines(lines, sides, scores, variants)
    return pd.DataFrame(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--engine", choices=("xgboost", "nnue"),
                        help="one engine's own score instead of the consensus")
    table = compare(parser.parse_args().engine)
    for title, rows in table.groupby("measure", sort=False):
        print(f"\n## {title}")
        print(rows.drop(columns="measure").to_string(index=False))


if __name__ == "__main__":
    main()
