"""Test the side scorer honestly, and save its scores and models.

Everything is scored **out of fold**: a matched trio of players, or a bot, is
in exactly one of five folds, and its scores come from models fitted on the
other four. So no bot is recognised because its own games were in training, and
step 3 gets development scores that were not fitted to those players.

Three tests, all at a cutoff that flags 1% of ok players' sides:

* **Bot sides**: real one-sided engine play, by bots not seen in training.
* **Simulated assistance**: ok sides where a share of the moves takes its
  outcome from a held-out strong bot's move in a similar position. Limits: the
  positions, evaluations and thinking times stay as they were, moves are helped
  at random, and the game's result does not change. Real cheaters differ.
* **False flags** by rating, title and length, and among bots' human opponents.

The first run fits the models, writes the positions that need a deeper search,
and stops. After ``deep_search.py`` it finishes. Fold models are kept in
``player_data/side_model/``, so later runs only take a few minutes.

Usage (from ml-model/):
    ../.venv/bin/python evaluate_side_model.py            # the headline numbers
    ../.venv/bin/python evaluate_side_model.py --save     # and save scores and scorer
    ../.venv/bin/python evaluate_side_model.py --refit    # ignore the saved fold models
"""

import argparse
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from deep_search import load_deep, missing_positions
from player_dataset import DATA_DIRECTORY
from side_baseline import GAP_HIDDEN, GAMES_PATH, SCORES_PATH, SHARES, SIMULATION_PATH
from side_model import (
    CLASSES,
    DEEP_CLASSES,
    PERSON_ROUNDS,
    MoveEvidence,
    MoveModel,
    deep_outcome_classes,
    fit_engine,
    fit_person,
    outcome_classes,
    side_z,
)
from side_moves import CONTEXT, TIME_CONTEXT, load_sides
from side_scorer import (
    SCORER_DIRECTORY,
    Rarity,
    SideScorer,
    informative_moves,
    positions_table,
    refined_z,
    score_table,
    with_deep_values,
)


FOLDS = 5
TARGET_FLAGGED = 0.01
STRONG_BOT = 2400
# Ok sides chosen at random, whatever their score. They show what people
# normally play in a deeper search, and they carry the simulated assistance.
SAMPLED_SIDES = 4000
DEEP_PERSON_ROUNDS = 60
# Bots outrate most people they meet by hundreds of points. This compares them
# with people in the same situation.
CLEAR_EDGE = 400
DRAWS = 1000
SEED = 7
POSITIONS_PATH = DATA_DIRECTORY / "deep_positions.csv"
SCORES_OUT = DATA_DIRECTORY / "side_scores_development.csv"
RATING_BANDS = [0, 1600, 1800, 2000, 2200, 2400, 2600, 4000]
BOT_BANDS = [0, 2200, 2400, 2600, 2800, 4000]
LENGTH_BANDS = [10, 15, 25, 40, 1000]


def assign_folds(groups: pd.Series) -> np.ndarray:
    """A stable fold per matched trio or bot, from a hash of its name."""
    return groups.map(lambda name: zlib.crc32(f"f{name}".encode()) % FOLDS).to_numpy()


def situation(moves: pd.DataFrame) -> np.ndarray:
    """Bucket moves by how much the best move matters and by the lead."""
    gap = np.digitize(moves["gap"], [0, 10, 30, 100, 300])
    return gap * 4 + np.digitize(moves["lead"].abs(), [100, 300, 999.5])


def choose_donors(moves, folds, bot_moves, bot_folds, usable, rng) -> np.ndarray:
    """For each move, the row of a usable bot move of the same fold and situation.

    Donors come from the fold under test, so the models that judge a simulated
    side have never seen the bot that helped it.
    """
    wanted, offered = situation(moves), situation(bot_moves)
    donors = np.empty(len(moves), dtype=int)
    for fold in range(FOLDS):
        for bucket in np.unique(wanted[folds == fold]):
            target = np.flatnonzero((folds == fold) & (wanted == bucket))
            pool = np.flatnonzero(usable & (bot_folds == fold) & (offered == bucket))
            donors[target] = rng.choice(pool, len(target))
    return donors


class Group:
    """One table of sides with its moves and everything computed about them."""

    def __init__(self, source: str) -> None:
        self.sides, self.moves = load_sides(source)
        self.folds = assign_folds(self.sides["group"])
        self.side = self.moves["side"].to_numpy()
        self.move_folds = self.folds[self.side]
        self.played = outcome_classes(self.moves)

    def is_kind(self, *kinds: str) -> np.ndarray:
        return self.sides["kind"].isin(kinds).to_numpy()

    def usable(self, *kinds: str) -> np.ndarray:
        return self.is_kind(*kinds) & self.sides["enough"].to_numpy()

    def __len__(self) -> int:
        return len(self.sides)


def fold_models(name: str, refit: bool, fit) -> list[MoveModel]:
    """Fit one model per fold with ``fit(fold)``, or load the saved ones."""
    models = []
    for fold in range(FOLDS):
        folder = SCORER_DIRECTORY / f"fold{fold}"
        if refit or not (folder / f"{name}_engine.json").exists():
            fit(fold).save(folder, name)
            print(f"  fitted {name} fold {fold}", flush=True)
        models.append(MoveModel.load(folder, name))
    return models


def out_of_fold(models, moves, folds, timed: bool) -> MoveEvidence:
    """Each move's evidence, from the model that did not see its group."""
    parts = [model.evidence(moves[folds == fold], timed) for fold, model in enumerate(models)]
    order = np.argsort(np.concatenate([np.flatnonzero(folds == f) for f in range(FOLDS)]))
    return MoveEvidence(
        *(np.concatenate([getattr(part, name) for part in parts])[order]
          for name in ("ratios", "expected", "variance"))
    )


def fit_move_model(people, people_labels, bots, bot_labels, bot_names, classes, rounds):
    person = fit_person(people, people_labels, classes, rounds=rounds)
    timed = fit_person(people, people_labels, classes, CONTEXT + TIME_CONTEXT, rounds)
    engine = fit_engine(person, bots, bot_labels, bot_names, classes)
    return MoveModel(person, engine, timed)


def caught_draws(human, human_groups, tests: dict, seed: int = SEED) -> dict:
    """Bootstrap the caught share of several score sets at the 1% cutoff.

    ``human`` and every value of ``tests`` hold one array per method, and all
    methods see the same draws, so their difference is a paired comparison.
    Whole players and whole bots are drawn: games of one player are alike, and
    drawing games would make the intervals too narrow.
    """
    rng = np.random.default_rng(seed)
    codes, people = pd.factorize(human_groups)
    orders = {name: np.argsort(-scores) for name, scores in human.items()}
    test_codes = {test: pd.factorize(groups) for test, (_, groups) in tests.items()}
    draws = {(test, name): [] for test in tests for name in human}
    for _ in range(DRAWS):
        weight = np.bincount(rng.integers(len(people), size=len(people)),
                             minlength=len(people))[codes]
        test_weights = {
            test: np.bincount(rng.integers(len(names), size=len(names)),
                              minlength=len(names))[own]
            for test, (own, names) in test_codes.items()
        }
        for name, scores in human.items():
            order = orders[name]
            above = np.cumsum(weight[order])
            cutoff = scores[order[np.searchsorted(above, TARGET_FLAGGED * above[-1])]]
            for test, (methods, _) in tests.items():
                flagged = methods[name] > cutoff
                draws[test, name].append(np.average(flagged, weights=test_weights[test]))
    return {key: np.array(values) for key, values in draws.items()}


def interval(draws: np.ndarray) -> str:
    low, high = np.quantile(draws, [0.025, 0.975])
    return f"{low:.1%} to {high:.1%}"


def share_interval(flagged: np.ndarray, groups: np.ndarray, rng) -> str:
    """Bootstrap interval of a flagged share, drawing whole players or bots."""
    totals = pd.DataFrame({"group": groups, "flagged": flagged}).groupby("group")["flagged"]
    hits, sizes = totals.sum().to_numpy(), totals.size().to_numpy()
    picks = rng.integers(len(hits), size=(DRAWS, len(hits)))
    return interval(hits[picks].sum(axis=1) / sizes[picks].sum(axis=1))


class Evaluation:
    def __init__(self, refit: bool) -> None:
        self.refit = refit
        self.rng = np.random.default_rng(SEED)
        self.history, self.bots = Group("history"), Group("bot")
        history, bots = self.history, self.bots
        self.ok = history.usable("ok")
        self.ok_with_edge = self.ok & (history.sides["edge"] >= CLEAR_EDGE).to_numpy()
        self.sample = np.sort(
            self.rng.choice(np.flatnonzero(self.ok), SAMPLED_SIDES, replace=False)
        )
        self.in_sample = np.isin(np.arange(len(history)), self.sample)
        self.strong_move = (
            bots.is_kind("bot")[bots.side]
            & (bots.moves["rating"] >= STRONG_BOT).to_numpy()
        )

    # Stage one: the stored features, for every side.

    def first_stage(self) -> None:
        history, bots = self.history, self.bots
        ok_move = history.is_kind("ok")[history.side]
        bot_names = bots.sides["group"].to_numpy()[bots.side]

        def fit(fold: int) -> MoveModel:
            people = ok_move & (history.move_folds != fold)
            engines = self.strong_move & (bots.move_folds != fold)
            return fit_move_model(
                history.moves[people], history.played[people],
                bots.moves[engines], bots.played[engines], bot_names[engines],
                CLASSES, PERSON_ROUNDS,
            )

        self.models = fold_models("first", self.refit, fit)
        for group in (history, bots):
            group.first = {
                timed: out_of_fold(self.models, group.moves, group.move_folds, timed)
                for timed in (False, True)
            }
            group.first_z = {
                timed: side_z(evidence.surprise(group.played), evidence.variance,
                              group.side, len(group))
                for timed, evidence in group.first.items()
            }
        pass_z = Rarity.of(history.first_z[False][self.ok], history.first_z[False][self.ok]).pass_z
        for group in (history, bots):
            group.passed = (group.first_z[False] > pass_z) & group.sides["enough"].to_numpy()
        self.pass_z = pass_z

    def choose_positions(self) -> None:
        """Which moves use the deeper search; the same rule for every group."""
        history, bots = self.history, self.bots
        history.rows = informative_moves(
            history.moves, history.first[False].variance, history.passed | self.in_sample
        )
        # Every strong-bot side is searched, passed or not: a model of how bots
        # play may not be fitted only on the sides that looked like bots.
        searched = bots.passed | bots.usable("bot")
        bots.rows = informative_moves(bots.moves, bots.first[False].variance, searched)
        self.donor_rows = np.flatnonzero(
            self.strong_move & searched[bots.side] & (bots.moves["gap"] >= 0).to_numpy()
        )

    def wanted_positions(self) -> pd.DataFrame:
        bots = self.bots
        rows = np.union1d(bots.rows, self.donor_rows)
        return pd.concat([
            positions_table(self.history.sides, self.history.moves, self.history.rows),
            positions_table(bots.sides, bots.moves, rows),
        ]).drop_duplicates()

    # Stage two: the deeper search, for the sides that passed.

    def second_stage(self, deep: pd.DataFrame) -> None:
        history, bots = self.history, self.bots
        donors = with_deep_values(bots.sides, bots.moves, self.donor_rows, deep)
        self.donor_played = np.full(len(bots.moves), -1)
        self.donor_played[self.donor_rows] = deep_outcome_classes(donors)
        for group in (history, bots):
            group.deep = with_deep_values(group.sides, group.moves, group.rows, deep)
            group.deep_played = deep_outcome_classes(group.deep)
            group.deep_folds = group.move_folds[group.rows]
        # People are learned from the random sample only: the sides that passed
        # were picked for good play and would make it look normal.
        sampled = self.in_sample[history.side[history.rows]]
        bot_names = bots.sides["group"].to_numpy()[bots.side[self.donor_rows]]
        donor_folds = bots.move_folds[self.donor_rows]

        def fit(fold: int) -> MoveModel:
            people = sampled & (history.deep_folds != fold)
            engines = donor_folds != fold
            return fit_move_model(
                history.deep[people], history.deep_played[people], donors[engines],
                self.donor_played[self.donor_rows][engines], bot_names[engines],
                DEEP_CLASSES, DEEP_PERSON_ROUNDS,
            )

        self.deep_models = fold_models("second", self.refit, fit)
        for group in (history, bots):
            group.second = {
                timed: out_of_fold(self.deep_models, group.deep, group.deep_folds, timed)
                for timed in (False, True)
            }
            group.second_z = {
                timed: refined_z(group.moves, group.first[timed], group.played, group.rows,
                                 group.second[timed], group.deep_played, len(group))
                for timed in (False, True)
            }

    def simulate(self) -> None:
        """Swap move outcomes in the sampled sides for held-out strong bots' ones."""
        history, bots = self.history, self.bots
        rows = np.flatnonzero(self.in_sample[history.side])
        no_gap = self.strong_move & (bots.moves["gap"] < 0).to_numpy()
        usable = no_gap | (self.donor_played >= 0)
        donors = choose_donors(
            history.moves.iloc[rows], history.move_folds[rows],
            bots.moves, bots.move_folds, usable, self.rng,
        )
        draw = self.rng.random(len(rows))
        self.swaps = positions_table(history.sides, history.moves, rows).assign(
            draw=draw,
            **{name: bots.moves[name].to_numpy()[donors].astype(int)
               for name in ("centipawn_loss", "best_move_match")},
        )
        self.simulated = {}
        deep_place = np.searchsorted(rows, history.rows)
        in_rows = self.in_sample[history.side[history.rows]]
        for share in SHARES:
            helped = draw < share
            played = history.played.copy()
            played[rows[helped]] = bots.played[donors[helped]]
            deep_played = history.deep_played.copy()
            changed = in_rows.copy()
            changed[in_rows] = helped[deep_place[in_rows]]
            deep_played[changed] = self.donor_played[donors[deep_place[changed]]]
            self.simulated[share] = {
                timed: (
                    side_z(history.first[timed].surprise(played), history.first[timed].variance,
                           history.side, len(history))[self.sample],
                    refined_z(history.moves, history.first[timed], played, history.rows,
                              history.second[timed], deep_played, len(history))[self.sample],
                )
                for timed in (False, True)
            }

    def methods(self) -> tuple[dict, dict]:
        """Every scoring method, for ok sides and for each test."""
        history, bots, ok = self.history, self.bots, self.ok
        is_bot = bots.usable("bot")
        self.rarity = {
            timed: Rarity.of(history.first_z[False][ok], history.second_z[timed][ok])
            for timed in (False, True)
        }

        def final(first_z, second_z, timed):
            # Passing is decided without time in both variants, because only
            # those sides were searched.
            return self.rarity[timed].evidence(
                first_z, np.where(first_z > self.pass_z, second_z, np.nan)
            )

        def of_group(group, wanted):
            return {
                "average loss": -average_loss(group)[wanted],
                "first stage": group.first_z[False][wanted],
                "first stage, timed": group.first_z[True][wanted],
                "both stages": final(group.first_z[False], group.second_z[False], False)[wanted],
                "both stages, timed":
                    final(group.first_z[False], group.second_z[True], True)[wanted],
            }

        names = bots.sides["group"].to_numpy()
        strong = is_bot & (bots.sides["rating"] >= STRONG_BOT).to_numpy()
        tests = {
            "bot sides": (of_group(bots, is_bot), names[is_bot]),
            "bot sides, 2400+": (of_group(bots, strong), names[strong]),
        }
        players = history.sides["player"].to_numpy()
        for share in SHARES:
            untimed, timed = (self.simulated[share][key] for key in (False, True))
            tests[f"simulated {share:.0%}"] = (
                {
                    "average loss": -self.simulated_loss(share),
                    "first stage": untimed[0],
                    "first stage, timed": timed[0],
                    "both stages": final(untimed[0], untimed[1], False),
                    "both stages, timed": final(untimed[0], timed[1], True),
                },
                players[self.sample],
            )
        return of_group(history, ok), tests

    def simulated_loss(self, share: float) -> np.ndarray:
        history = self.history
        rows = np.flatnonzero(self.in_sample[history.side])
        loss = history.moves["centipawn_loss"].to_numpy(copy=True)
        helped = (self.swaps["draw"] < share).to_numpy()
        loss[rows[helped]] = self.swaps["centipawn_loss"].to_numpy()[helped]
        return average_loss(history, loss)[self.sample]


def average_loss(group: Group, loss=None) -> np.ndarray:
    values = group.moves["centipawn_loss"].to_numpy() if loss is None else loss
    counts = np.maximum(np.bincount(group.side, minlength=len(group)), 1)
    return np.bincount(group.side, values, minlength=len(group)) / counts


def report_caught(human, players, tests) -> None:
    """Goals A and B, and every method against "both stages" on paired draws."""
    draws = caught_draws(human, players, tests)
    cutoffs = {name: np.quantile(scores, 1 - TARGET_FLAGGED) for name, scores in human.items()}
    print(f"\nCaught while flagging {TARGET_FLAGGED:.0%} of ok players' sides, 95% intervals")
    for test, (methods, groups) in tests.items():
        print(f"{test}: {len(groups)} sides, {len(np.unique(groups))} bots or players")
        for name, scores in methods.items():
            gain = draws[test, "both stages"] - draws[test, name]
            print(
                f"  {name:<20} {(scores > cutoffs[name]).mean():6.1%}  "
                f"({interval(draws[test, name])})"
                + (f"   both stages gain {interval(gain)}" if name != "both stages" else "")
            )


def report_bands(title: str, flagged, frame: pd.DataFrame, column: str, bands, rng) -> None:
    print(title)
    cut = pd.cut(frame[column], bands, right=False)
    for band in cut.cat.categories:
        wanted = (cut == band).to_numpy()
        if wanted.any():
            print(f"  {str(band):<16} {flagged[wanted].mean():6.2%}  "
                  f"({share_interval(flagged[wanted], frame['group'].to_numpy()[wanted], rng)})"
                  f"  of {wanted.sum()}")


def report_flags(evaluation: "Evaluation", human: dict, tests: dict, rng) -> None:
    """Who gets flagged: ok players by band, bots by strength, bots' opponents."""
    name = "both stages"
    cutoff = np.quantile(human[name], 1 - TARGET_FLAGGED)
    ok_sides = evaluation.history.sides[evaluation.ok]
    ok_sides = ok_sides.assign(group=ok_sides["player"])
    flagged = human[name] > cutoff
    report_bands("\nOk players flagged, by rating", flagged, ok_sides, "rating",
                 RATING_BANDS, rng)
    report_bands("Ok players flagged, by own moves", flagged, ok_sides, "moves",
                 LENGTH_BANDS, rng)
    titled = (ok_sides["title"] != "").to_numpy()
    print(f"Titled ok players flagged {flagged[titled].mean():.2%} "
          f"({share_interval(flagged[titled], ok_sides['group'].to_numpy()[titled], rng)})"
          f" of {titled.sum()}")

    bots = evaluation.bots
    is_bot = bots.usable("bot")
    caught = tests["bot sides"][0][name] > cutoff
    report_bands("Bots caught, by the bot's rating", caught, bots.sides[is_bot], "rating",
                 BOT_BANDS, rng)
    every = bots.is_kind("bot").sum()
    print(f"Bot sides caught with short games counted as missed: {caught.sum() / every:.1%} "
          f"of {every}")

    opponent = bots.usable("opponent")
    evidence = evaluation.rarity[False].evidence(
        bots.first_z[False], np.where(bots.passed, bots.second_z[False], np.nan)
    )
    people = bots.sides["player"].to_numpy()[opponent]
    flagged = evidence[opponent] > cutoff
    print(f"Bots' human opponents flagged {flagged.mean():.1%} "
          f"({share_interval(flagged, people, rng)}) of {opponent.sum()}, "
          f"by {len(np.unique(people[flagged]))} of {len(np.unique(people))} people; "
          f"median first z {np.median(bots.first_z[False][opponent]):.2f} "
          f"(ok players {np.median(evaluation.history.first_z[False][evaluation.ok]):.2f})")


def baseline_scores(evaluation: "Evaluation", refit: bool) -> pd.Series:
    """Run ``side_baseline.py`` if needed; scores by kind of game and game ID."""
    history, bots = evaluation.history, evaluation.bots
    if refit or not SCORES_PATH.exists():
        evaluation.swaps.to_csv(SIMULATION_PATH, index=False)
        wanted = evaluation.in_sample | evaluation.ok_with_edge
        pd.concat([
            pd.DataFrame({"id": history.sides["id"][wanted], "source": "history"}),
            pd.DataFrame({"id": bots.sides["id"][bots.usable("bot")], "source": "bot"}),
        ]).to_csv(GAMES_PATH, index=False)
        subprocess.run([sys.executable, str(Path(__file__).with_name("side_baseline.py"))],
                       check=True)
    return pd.read_csv(SCORES_PATH).set_index(["kind", "id"])["score"]


def report_baseline(evaluation: "Evaluation", human: dict, tests: dict, refit: bool) -> None:
    """The game models' consensus on the same games, each at its own 1% cutoff."""
    sides, bot_table = evaluation.history.sides, evaluation.bots.sides
    stored = baseline_scores(evaluation, refit)
    is_bot = evaluation.bots.usable("bot")
    strong = is_bot & (bot_table["rating"] >= STRONG_BOT).to_numpy()
    clear = is_bot & (bot_table["edge"] >= CLEAR_EDGE).to_numpy()
    names, players = bot_table["group"].to_numpy(), sides["player"].to_numpy()
    place = np.full(len(sides), -1)
    place[evaluation.ok] = np.arange(evaluation.ok.sum())
    bot_place = np.cumsum(is_bot) - 1
    own = ["average loss", "both stages", "both stages, timed"]

    def of_people(rows: np.ndarray) -> dict:
        ids = sides["id"].iloc[rows]
        return {name: human[name][place[rows]] for name in own} | {
            "consensus": stored["history"].loc[ids].to_numpy(),
            "consensus, no gap": stored["history" + GAP_HIDDEN].loc[ids].to_numpy(),
        }

    def of_bots(mask: np.ndarray) -> tuple[dict, np.ndarray]:
        ids, scores = bot_table["id"][mask], tests["bot sides"][0]
        return {name: scores[name][bot_place[mask]] for name in own} | {
            "consensus": stored["bot"].loc[ids].to_numpy(),
            "consensus, no gap": stored["bot" + GAP_HIDDEN].loc[ids].to_numpy(),
        }, names[mask]

    sample = evaluation.sample
    print(f"\nAgainst the game models; cutoffs from {len(sample)} random ok sides")
    people = of_people(sample)
    report_caught(people, players[sample],
                  {"bot sides": of_bots(is_bot), "bot sides, 2400+": of_bots(strong)})
    for share in SHARES:
        test = f"simulated {share:.0%}"
        scores = stored[f"simulated {share}"].loc[sides["id"].iloc[sample]].to_numpy()
        both = ("both stages", "consensus")
        report_caught(
            {name: people[name] for name in both}, players[sample],
            {test: ({"both stages": tests[test][0]["both stages"], "consensus": scores},
                    players[sample])},
        )
    edge = np.flatnonzero(evaluation.ok_with_edge)
    print(f"\nLike against like: cutoffs from {len(edge)} ok sides that outrate their "
          f"opponent by {CLEAR_EDGE}+, tested on bots that do too")
    with_edge = of_people(edge)
    report_caught(with_edge, players[edge], {"bot sides": of_bots(clear)})
    print("Share of those ok sides flagged at the ordinary cutoffs")
    for name, scores in with_edge.items():
        cutoff = np.quantile(people[name], 1 - TARGET_FLAGGED)
        print(f"  {name:<20} {(scores > cutoff).mean():6.1%}")


def save_everything(evaluation: "Evaluation", deep: pd.DataFrame) -> None:
    """Out-of-fold development scores, and one scorer fitted on everything."""
    history, bots = evaluation.history, evaluation.bots
    searched = np.flatnonzero(history.passed)
    table = score_table(history.sides, history.first_z[False], history.second_z[False],
                        searched, evaluation.rarity[False])
    table.assign(
        fold=history.folds, first_z_timed=history.first_z[True],
    ).to_csv(SCORES_OUT, index=False)

    ok_move = history.is_kind("ok")[history.side]
    names = bots.sides["group"].to_numpy()[bots.side]
    strong = evaluation.strong_move
    first = fit_move_model(
        history.moves[ok_move], history.played[ok_move], bots.moves[strong],
        bots.played[strong], names[strong], CLASSES, PERSON_ROUNDS,
    )
    donors = with_deep_values(bots.sides, bots.moves, evaluation.donor_rows, deep)
    sampled = evaluation.in_sample[history.side[history.rows]]
    second = fit_move_model(
        history.deep[sampled], history.deep_played[sampled], donors,
        evaluation.donor_played[evaluation.donor_rows], names[evaluation.donor_rows],
        DEEP_CLASSES, DEEP_PERSON_ROUNDS,
    )
    SideScorer(first, second, evaluation.rarity[False]).save()
    print(f"saved {len(table)} development sides to {SCORES_OUT} and the scorer to "
          f"{SCORER_DIRECTORY}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()

    evaluation = Evaluation(args.refit)
    evaluation.first_stage()
    evaluation.choose_positions()
    wanted = evaluation.wanted_positions()
    missing = missing_positions(wanted)
    if len(missing):
        wanted.to_csv(POSITIONS_PATH, index=False)
        raise SystemExit(
            f"{len(missing)} positions need a deeper search. Run\n"
            f"    caffeinate -i ../.venv/bin/python deep_search.py {POSITIONS_PATH}\n"
            "and then this command again."
        )
    deep = load_deep()
    evaluation.second_stage(deep)
    evaluation.simulate()
    human, tests = evaluation.methods()
    history = evaluation.history
    print(f"{evaluation.ok.sum()} ok sides with enough moves, of "
          f"{history.is_kind('ok').sum()}")
    report_caught(human, history.sides["player"].to_numpy()[evaluation.ok], tests)
    report_flags(evaluation, human, tests, np.random.default_rng(SEED))
    report_baseline(evaluation, human, tests, args.refit)
    if args.save:
        save_everything(evaluation, deep)


if __name__ == "__main__":
    main()
