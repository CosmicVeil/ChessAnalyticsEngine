"""Does the blend beat its parts? The tests of ``evaluate_side_games.py``, paired.

Same sides, same 1% cutoffs. Two things differ in the intervals only: here every
interval also carries the uncertainty of the cutoff, and held-out games are
drawn by player and engine name instead of one by one, because one engine
plays many games. Only reads score files. First run ``side_blend.py``, then from ml-model/:

    ../.venv/bin/python evaluate_side_blend.py
"""

import numpy as np
import pandas as pd

from evaluate_side_games import DRAWS, KEY, OLD, Comparison
from evaluate_side_model import CLEAR_EDGE, caught_draws, interval
from player_history import split_player_names
from side_blend import TARGET_FLAGGED, blend_scores_name
from side_examples import SHARES, STRONG_BOT
from side_training import side_scores_path


LIVE, FULL, AVERAGE = "blend, live", "blend, full", "average, live"
# Shown name -> score file.
ADDED = {
    LIVE: blend_scores_name("live", "blend"),
    AVERAGE: blend_scores_name("live", "average"),
    "minimum, live": blend_scores_name("live", "minimum"),
    "blend, no TCEC": blend_scores_name("no_dataset", "blend"),
    "blend of two": blend_scores_name("pair", "blend"),
    "scorer, live": "scorer_live",
    FULL: blend_scores_name("full", "blend"),
    "average, full": blend_scores_name("full", "average"),
    "scorer, full": "scorer_full",
}
METHODS = [LIVE, AVERAGE, "minimum, live", "blend, no TCEC", "blend of two",
           "side XGBoost", "side NNUE", "side consensus", "scorer, live",
           FULL, "average, full", "scorer, full", "side_scorer.py", OLD]
# These have no scores on the held-out dataset games: no gap, no deep search.
NOT_HELD_OUT = [FULL, "average, full", "scorer, full", "side_scorer.py"]
SINGLE = ["side XGBoost", "side NNUE", "scorer, live"]
PAIRS = [(LIVE, name) for name in [*SINGLE, "side consensus", AVERAGE, "blend of two"]]
PAIRS += [(AVERAGE, name) for name in [*SINGLE, "side consensus"]]
PAIRS += [("blend, no TCEC", LIVE), ("blend, no TCEC", "scorer, live")]
PAIRS += [("average, full", "scorer, full"), ("average, full", AVERAGE)]
PAIRS += [(FULL, "scorer, full"), (FULL, "side XGBoost"), (FULL, "blend, no TCEC"),
          ("scorer, full", "side_scorer.py"), ("scorer, live", "scorer, full")]


def group_weights(names: np.ndarray, rng) -> np.ndarray:
    """How often each row's person or bot is drawn in one bootstrap sample."""
    codes, unique = pd.factorize(names)
    return np.bincount(rng.integers(len(unique), size=len(unique)), minlength=len(unique))[codes]


def weighted_cutoff(scores: np.ndarray, weights: np.ndarray, target: float) -> float:
    """The score that a ``target`` share of the weighted rows exceeds."""
    order = np.argsort(-scores)
    above = np.cumsum(weights[order])
    return scores[order[np.searchsorted(above, target * above[-1])]]


def share_draws(values: dict, groups: np.ndarray, seed: int = 7) -> dict:
    """Bootstrap the mean of each method's column over the same drawn groups."""
    rng = np.random.default_rng(seed)
    weights = [group_weights(groups, rng) for _ in range(DRAWS)]
    return {name: np.array([np.average(column, weights=w) for w in weights])
            for name, column in values.items()}


def report(title: str, shares: dict, draws: dict) -> None:
    print(f"\n## {title}")
    for name, share in shares.items():
        print(f"  {name:<16} {share:6.1%}  ({interval(draws[name])})")
    for first, second in PAIRS:
        if first in shares and second in shares:
            print(f"    {first} minus {second}: {shares[first] - shares[second]:+.1%} "
                  f"({interval(draws[first] - draws[second])})")


class BlendComparison(Comparison):
    def __init__(self) -> None:
        super().__init__()
        added = {
            shown: pd.read_csv(side_scores_path(name)).set_index(KEY)["score"]
            for shown, name in ADDED.items()
        }
        self.scores = self.scores.join(pd.DataFrame(added), how="left")
        self.methods = METHODS

    def cut_at(self, people: pd.DataFrame, tests: dict, title: str) -> None:
        human = {name: people[name].to_numpy() for name in people if name in METHODS}
        arrays = {test: ({name: found[name].to_numpy() for name in human}, found[by].to_numpy())
                  for test, (found, by) in tests.items()}
        draws = caught_draws(human, people["person"].to_numpy(), arrays)
        cutoffs = {name: np.quantile(values, 1 - TARGET_FLAGGED)
                   for name, values in human.items()}
        print(f"\n# {title}: cutoffs flag 1% of {len(people)} ok sides")
        for test, (values, groups) in arrays.items():
            report(f"{test} ({len(groups)} sides, {len(np.unique(groups))} people or bots)",
                   {name: (values[name] > cutoffs[name]).mean() for name in human},
                   {name: draws[test, name] for name in human})

    def report_sides(self) -> None:
        kind, edge = self.sides["kind"], self.sides["edge"]
        ok, bots = self.sides[kind == "ok"], self.sides[kind == "bot"]
        sample = ok[ok.index.isin(self.scores.loc[f"simulated {SHARES[0]}"].index)]

        def ordinary(sides, methods=None):
            return self.of("out of fold", sides, methods)

        clear = ordinary(ok[ok["edge"] >= CLEAR_EDGE])
        tests = {
            "bot sides caught": (ordinary(bots), "group"),
            f"bot sides rated {STRONG_BOT}+ caught":
                (ordinary(bots[bots["rating"] >= STRONG_BOT]), "group"),
            "bots' human opponents flagged (lower is better)":
                (ordinary(self.sides[kind == "opponent"]), "person"),
            f"ok sides with a {CLEAR_EDGE}+ edge flagged (goal: 1%)": (clear, "person"),
        }
        tests |= {f"simulated help on {share:.0%} of moves caught":
                  (self.of(f"simulated {share}", sample), "person") for share in SHARES}
        self.cut_at(ordinary(sample), tests, "Ordinary players")
        self.cut_at(clear, {f"bot sides with a {CLEAR_EDGE}+ edge caught":
                            (ordinary(bots[edge[kind == "bot"] >= CLEAR_EDGE]), "group")},
                    f"Like against like, {CLEAR_EDGE}+ edge")
        # The game consensus was not run on all ok sides.
        people = ordinary(ok, [name for name in METHODS if name != OLD])
        rating = people["rating"]
        self.cut_at(people, {
            "ok sides rated under 2000 flagged": (people[rating < 2000], "person"),
            "ok sides rated 2400-2599 flagged":
                (people[(rating >= 2400) & (rating < 2600)], "person"),
            "ok sides rated 2600+ flagged": (people[rating >= 2600], "person"),
        }, "Strong players")

    def report_same_game(self) -> None:
        bots = self.of("out of fold", self.sides[self.sides["kind"] == "bot"])
        people = self.of("out of fold", self.sides[self.sides["kind"] == "opponent"])
        pairs = bots.reset_index().merge(people.reset_index(), on="id", suffixes=("", "_person"))
        better = {
            name: ((np.sign(pairs[name] - pairs[f"{name}_person"]) + 1) / 2).to_numpy()
            for name in METHODS
        }
        report(f"Bot scores higher than its own opponent ({len(pairs)} games)",
               {name: values.mean() for name, values in better.items()},
               share_draws(better, pairs["group"].to_numpy()))

    def report_held_out(self) -> None:
        """A game counts as flagged when either side is."""
        methods = [name for name in METHODS if name not in NOT_HELD_OUT]
        scored = self.scores.loc["held out"].reset_index()
        games = scored.loc[scored[OLD].notna(), "id"].unique()
        engine = pd.Series(games).str.endswith("Cheating").to_numpy()
        locked = ~engine & np.isin(games, self.skipped())
        games, engine = games[~locked], engine[~locked]
        highest = scored.groupby("id")[methods].max().reindex(games).fillna(-np.inf)
        names = split_player_names(pd.Series(games))
        white, black = names["white"].to_numpy(), names["black"].to_numpy()
        values = {name: highest[name].to_numpy() for name in methods}
        for target in (0.0033, TARGET_FLAGGED):
            def caught(weights):
                return {
                    name: np.average(
                        value[engine] > weighted_cutoff(value[~engine], weights[~engine], target),
                        weights=weights[engine])
                    for name, value in values.items()
                }

            rng = np.random.default_rng(7)
            draws = []
            for _ in range(DRAWS):
                # A game is drawn as often as both of its players are.
                people = np.r_[white, black]
                both = group_weights(people, rng).reshape(2, -1).prod(axis=0)
                draws.append(caught(both))
            report(f"Held out: engine games caught at {target:.2%} of human games flagged "
                   f"({(~engine).sum()} human, {engine.sum()} engine games)",
                   caught(np.ones(len(games))),
                   {name: np.array([draw[name] for draw in draws]) for name in methods})


def main() -> None:
    comparison = BlendComparison()
    comparison.report_sides()
    comparison.report_same_game()
    comparison.report_held_out()


if __name__ == "__main__":
    main()
