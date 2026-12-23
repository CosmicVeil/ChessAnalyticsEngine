"""Compare the per-side game models with the per-game consensus, on the same sides.

Only reads score files, so it needs no model and runs in about a minute. First:

    ../.venv/bin/python train_side_xgboost.py
    ../.venv/bin/python train_side_nnue.py
    ../.venv/bin/python score_side_references.py consensus
    ../.venv/bin/python score_side_references.py scorer
    ../.venv/bin/python train_side_xgboost.py --ablation     # optional

then, from ml-model/:

    ../.venv/bin/python evaluate_side_games.py

Every method gets its own cutoff that flags 1% of the same ok players' sides.
Intervals are 95% bootstrap intervals over whole players, bots or games.
"""

import json

import numpy as np
import pandas as pd

from calibrate_consensus import choose_consensus_cutoffs
from evaluate_side_model import CLEAR_EDGE, caught_draws, interval, share_interval
from model_artifacts import model_artifact_path
from model_preprocessing import threshold_adjusted_score
from side_examples import ENGINE_KINDS, SHARES, STRONG_BOT, load_examples
from side_training import side_scores_path


CUTOFFS_FILENAME = "side_consensus_cutoffs.json"
TARGET_FLAGGED = 0.01
# Share of human sides that the saved cutoffs may flag, as for the game models.
TARGET_FPR = 0.003
NEW = "side consensus"
OLD = "game consensus"
TOGETHER = "both sides, averaged"
ABLATIONS = ("naive", "naive_bots", "dataset_only")
KEY = ["test", "id", "white"]
RATING_BANDS = [0, 1600, 1800, 2000, 2200, 2400, 2600, 4000]
DRAWS = 1000


def load_scores() -> pd.DataFrame:
    """One row per tested side, one column per method."""
    names = {"xgboost": "side XGBoost", "nnue": "side NNUE", "consensus": OLD,
             "scorer": "side_scorer.py"}
    names |= {name: name for name in ABLATIONS if side_scores_path(name).exists()}
    columns = [
        pd.read_csv(side_scores_path(engine)).drop_duplicates(KEY).set_index(KEY)["score"]
        .rename(name)
        for engine, name in names.items()
    ]
    return pd.concat(columns, axis=1)


def add_consensus(scores: pd.DataFrame, sides: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Both side models must agree; cutoffs come from out-of-fold sides only."""
    own = scores.loc["out of fold"].reindex(pd.MultiIndex.from_frame(sides[["id", "white"]]))
    known = own["side XGBoost"].notna().to_numpy()
    # Weak bots were not trained on and are no example of engine play.
    known = known & ~((sides["kind"] == "bot") & (sides["rating"] < STRONG_BOT)).to_numpy()
    cutoffs = choose_consensus_cutoffs(
        own["side XGBoost"][known], own["side NNUE"][known],
        sides["kind"].isin(ENGINE_KINDS)[known], TARGET_FPR,
    )
    combined = np.minimum(
        threshold_adjusted_score(scores["side XGBoost"], cutoffs.xgboost),
        threshold_adjusted_score(scores["side NNUE"], cutoffs.nnue),
    )
    return scores.assign(**{NEW: combined}), {"xgboost": cutoffs.xgboost, "nnue": cutoffs.nnue}


class Comparison:
    def __init__(self) -> None:
        sides = load_examples().sides
        self.scores, self.cutoffs = add_consensus(load_scores(), sides)
        self.methods = [NEW, "side XGBoost", "side NNUE", OLD, "side_scorer.py"]
        self.methods += [name for name in ABLATIONS if name in self.scores]
        self.sides = sides.set_index(["id", "white"])
        self.rng = np.random.default_rng(7)

    def of(self, test: str, sides: pd.DataFrame, methods=None) -> pd.DataFrame:
        """Scores of those sides that every method has scored."""
        found = self.scores.loc[test].reindex(sides.index)[methods or self.methods]
        return found.dropna().join(sides[["person", "group", "edge", "rating"]])

    def caught(self, title: str, people: pd.DataFrame, tests: dict) -> None:
        """``tests`` maps a name to its scored sides and the column to resample by."""
        human = {name: people[name].to_numpy() for name in self.methods}
        arrays = {
            test: ({name: found[name].to_numpy() for name in self.methods},
                   found[by].to_numpy())
            for test, (found, by) in tests.items()
        }
        draws = caught_draws(human, people["person"].to_numpy(), arrays)
        cutoffs = {name: np.quantile(values, 1 - TARGET_FLAGGED) for name, values in human.items()}
        print(f"\n## {title} (cutoffs: 1% of {len(people)} ok sides)")
        for test, (values, groups) in arrays.items():
            print(f"{test}: {len(groups)} sides, {len(np.unique(groups))} people or bots")
            for name in self.methods:
                line = (f"  {name:<16} {(values[name] > cutoffs[name]).mean():6.1%}  "
                        f"({interval(draws[test, name])})")
                if name != NEW:
                    line += f"   {NEW} minus this: {interval(draws[test, NEW] - draws[test, name])}"
                print(line)

    def report_sides(self) -> None:
        kind = self.sides["kind"]
        ok, bots = self.sides[kind == "ok"], self.sides[kind == "bot"]
        opponents = self.sides[kind == "opponent"]
        # The random sample that carries the simulation; the consensus was only
        # run on it and on the sides with a clear rating edge.
        sample = ok[ok.index.isin(self.scores.loc[f"simulated {SHARES[0]}"].index)]
        people = self.of("out of fold", sample)
        strong = bots[bots["rating"] >= STRONG_BOT]
        tests = {
            "bot sides": (self.of("out of fold", bots), "group"),
            f"bot sides rated {STRONG_BOT}+": (self.of("out of fold", strong), "group"),
            "bots' human opponents (lower is better)":
                (self.of("out of fold", opponents), "person"),
        }
        tests |= {
            f"simulated help on {share:.0%} of moves":
                (self.of(f"simulated {share}", sample), "person")
            for share in SHARES
        }
        self.caught("Ordinary players as the human class", people, tests)
        edge = self.of("out of fold", ok[ok["edge"] >= CLEAR_EDGE])
        self.caught(f"Like against like: sides that outrate their opponent by {CLEAR_EDGE}+", edge,
                    {"bot sides": (self.of("out of fold", bots[bots["edge"] >= CLEAR_EDGE]),
                                   "group")})
        print(f"\n## Ok sides with a {CLEAR_EDGE}+ edge flagged at the ordinary cutoffs (goal: 1%)")
        for name in self.methods:
            flagged = (edge[name] > np.quantile(people[name], 1 - TARGET_FLAGGED)).to_numpy()
            print(f"  {name:<16} {flagged.mean():6.1%}  "
                  f"({share_interval(flagged, edge['person'].to_numpy(), self.rng)})")

    def report_same_game(self) -> None:
        """In one bot game, which side scores higher? 50% means "judges the game"."""
        bots = self.of("out of fold", self.sides[self.sides["kind"] == "bot"])
        people = self.of("out of fold", self.sides[self.sides["kind"] == "opponent"])
        pairs = bots.reset_index().merge(people.reset_index(), on="id", suffixes=("", "_person"))
        print(f"\n## Bot scores higher than its own opponent ({len(pairs)} games)")
        for name in self.methods:
            better = (np.sign(pairs[name] - pairs[f"{name}_person"]) + 1) / 2
            print(f"  {name:<16} {better.mean():6.1%}  "
                  f"({share_interval(better.to_numpy(), pairs['group'].to_numpy(), self.rng)})")

    def report_ratings(self) -> None:
        """All ok sides. The game consensus was not run on all of them."""
        methods = [name for name in self.methods if name != OLD]
        people = self.of("out of fold", self.sides[self.sides["kind"] == "ok"], methods)
        band = pd.cut(people["rating"], RATING_BANDS, right=False)
        shares = {
            name: (people[name] > people[name].quantile(1 - TARGET_FLAGGED)).groupby(
                band, observed=True).mean()
            for name in methods
        }
        print(f"\n## Share of ok sides flagged by rating, 1% overall ({len(people)} sides)")
        table = pd.DataFrame(shares).map("{:.2%}".format)
        print(table.assign(sides=band.value_counts()).to_string())

    def report_held_out(self) -> None:
        """The original task. A game counts as flagged when either side is."""
        held_out = self.sides[self.sides["held_out"]].reset_index()
        games = held_out.groupby("id")["kind"].first()
        engine = (games == "engine").to_numpy()
        scored = self.scores.loc["held out"].reset_index()
        # The game consensus scores every game, also those with too few moves.
        every = scored.loc[scored[OLD].notna(), "id"].unique()
        label = pd.Series(every).str.endswith("Cheating").to_numpy()
        locked = ~label & ~np.isin(every, games.index[~engine]) & np.isin(every, self.skipped())
        every, label = every[~locked], label[~locked]
        by_game = scored.groupby("id")[[c for c in self.methods if c != "side_scorer.py"]]
        highest, lowest = (frame.reindex(every) for frame in (by_game.max(), by_game.min()))
        # Not a side score: how good the pair is at the old question, "is this an
        # engine game?", when the evidence of both sides is put together again.
        clipped = scored.set_index("id")[NEW].clip(1e-9, 1 - 1e-9)
        highest[TOGETHER] = np.log(clipped / (1 - clipped)).groupby(level=0).mean()
        counted = scored.groupby("id")[NEW].count().reindex(every)
        print(f"\n## Held-out split: {(~label).sum()} human and {label.sum()} engine games")
        print("At the saved cutoffs (score >= 0.5)")
        for name in (OLD, NEW):
            flagged = (highest[name] >= 0.5).to_numpy()
            print(f"  {name:<16} human games flagged {flagged[~label].mean():.2%} "
                  f"({flagged[~label].sum()}), engine games caught {flagged[label].mean():.2%}")
        both = ((lowest[NEW] >= 0.5) & (counted == 2)).to_numpy()
        print(f"  {NEW:<16} engine games with both sides caught {both[label].mean():.2%}")
        print("With each method's cutoff set on these games, engine games caught at")
        rng = np.random.default_rng(7)
        people, engines = np.flatnonzero(~label), np.flatnonzero(label)
        draws = [(rng.choice(people, len(people)), rng.choice(engines, len(engines)))
                 for _ in range(DRAWS)]
        for target in (0.0033, TARGET_FLAGGED):
            caught = {}
            for name in highest:
                values = highest[name].fillna(-np.inf).to_numpy()

                def share(human, machine, values=values):
                    return (values[machine] > np.quantile(values[human], 1 - target)).mean()

                caught[name] = np.array([share(*draw) for draw in draws])
                print(f"  {target:.2%} of human games: {name:<16} {share(people, engines):.2%} "
                      f"({interval(caught[name])})")
            print(f"    {NEW} minus {OLD}: {interval(caught[NEW] - caught[OLD])}")

    @staticmethod
    def skipped() -> list[str]:
        """Held-out human games left out because a locked player is in them."""
        from side_examples import PLAYERS_PATH
        from player_history import split_player_names

        ids = pd.Series(pd.read_csv(side_scores_path("consensus"),
                                    usecols=["test", "id"]).query("test == 'held out'")["id"].unique())
        players = pd.read_csv(PLAYERS_PATH, keep_default_na=False)
        locked = set(players.loc[players["split"] == "locked", "player"])
        names = split_player_names(ids).apply(lambda column: column.str.lower())
        return ids[names.isin(locked).any(axis=1)].tolist()


def main() -> None:
    comparison = Comparison()
    model_artifact_path(CUTOFFS_FILENAME).write_text(
        json.dumps(comparison.cutoffs), encoding="utf-8"
    )
    print(f"Side consensus cutoffs at {TARGET_FPR:.1%} of human sides: {comparison.cutoffs}")
    comparison.report_sides()
    comparison.report_same_game()
    comparison.report_ratings()
    comparison.report_held_out()


if __name__ == "__main__":
    main()
