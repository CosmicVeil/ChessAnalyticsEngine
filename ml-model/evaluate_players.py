"""Test the player model on real labels, freeze it, and open the locked set once.

``develop`` scores every development player with models fitted on the other
four folds, using step 2's folds, so a matched trio is never split. With
``--freeze`` it then sets the cutoff from those out-of-fold scores, fits one
model on all development players and saves both.

``locked`` applies the frozen model and cutoff, unchanged, to the locked
players. Looking twice would turn the test into training data, so it needs
``--open-locked-set`` and refuses to run once its result file exists. It writes
that file before it prints anything.

Win rate and the spread of a player's rating appear here only to compare
against. The model never sees them.

Usage (from ml-model/):
    ../.venv/bin/python evaluate_players.py develop             # the numbers
    ../.venv/bin/python evaluate_players.py develop --freeze    # and save the model
    ../.venv/bin/python evaluate_players.py locked --open-locked-set   # once

``locked`` needs the three commands in side_scorer.py to be run first.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from player_dataset import DATA_DIRECTORY, load_game_table
from player_model import (
    MIN_SCORED_GAMES,
    TARGET_FLAGGED,
    PlayerModel,
    cutoff_for,
    load_frozen,
    save_frozen,
)
from side_moves import load_sides
from thinking_time import TimeModel


LOCKED_RESULT_PATH = DATA_DIRECTORY / "locked_result.txt"
DRAWS = 2000
SEED = 7
SCORE = "player model"
# The same score without the player's best game, at the same cutoff. Dropping the
# best game only lowers a score, so whoever passes this passes the main rule too.
STRICT = "stricter rule"
# The model must beat these. Each gets its own cutoff from development players.
COMPARISONS = ["mean first_z", "win rate"]
SHORTCUTS = ["win rate", "rating spread"]
BANDS = {
    "rating": [0, 1800, 2000, 2200, 2400, 4000],
    "games": [10, 20, 30, 40, 51],
    "win rate": [0, 0.5, 0.6, 0.7, 1.01],
    "rating spread": [0, 20, 40, 80, 2000],
    # Newcomers are often underrated, so their honest games look surprising too.
    "provisional share": [0, 0.001, 1.01],
}
CHEATING_RATES = [0.01, 0.05]
HISTORY_LENGTHS = [5, 10, 15, 20, 30]


def scores_path(split: str) -> Path:
    return DATA_DIRECTORY / f"side_scores_{split}.csv"


def load_history(split: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Step 2's sides and moves, with their scores and results joined on."""
    sides, moves = load_sides("history", split=split)
    numbers = ["first_z", "z", "evidence"]
    stored = pd.read_csv(scores_path(split), keep_default_na=False,
                         na_values={name: [""] for name in numbers})
    keys = ["id", "player", "white", "moves"]
    if not stored[keys].equals(sides[keys]):
        raise ValueError(f"{scores_path(split)} does not match the {split} games")
    games = load_game_table().set_index("id").loc[sides["id"]]
    won = (games["winner"] == "white").to_numpy() == sides["white"].to_numpy()
    sides["won"] = np.where(games["winner"] == "draw", 0.5, won)
    white = sides["white"].to_numpy()
    sides["provisional"] = np.where(
        white, games["white_provisional"], games["black_provisional"]
    ).astype(str) == "True"
    extra = numbers + (["fold"] if split == "development" else [])
    return sides.join(stored[extra]), moves


def scored_games(sides: pd.DataFrame, spread: np.ndarray) -> pd.DataFrame:
    return sides.assign(time_spread=spread)[sides["enough"].to_numpy()]


def player_table(sides: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """One row per player, with what the reports compare. No model inputs here."""
    everyone = sides.groupby("player").agg(marked=("kind", "first"), group=("group", "first"))
    mine = games.groupby("player")
    return everyone.assign(marked=everyone["marked"] == "marked").join(
        pd.DataFrame(
            {
                "games": mine.size(),
                "rating": mine["rating"].mean(),
                "win rate": mine["won"].mean(),
                "rating spread": mine["rating"].std(),
                "provisional share": mine["provisional"].mean(),
                "mean first_z": mine["first_z"].mean(),
            }
        )
    ).fillna({"games": 0})


def out_of_fold(sides: pd.DataFrame, moves: pd.DataFrame) -> tuple:
    """Games with time spreads, the fold models, and each player's own score."""
    move_folds = sides["fold"].to_numpy()[moves["side"]]
    ok_move = (sides["kind"] == "ok").to_numpy()[moves["side"]]
    spread = np.full(len(sides), np.nan)
    for fold in np.unique(sides["fold"]):
        times = TimeModel.fit(moves[ok_move & (move_folds != fold)])
        own = (sides["fold"] == fold).to_numpy()
        spread[own] = times.spread(moves[move_folds == fold], len(sides))[own]
    games = scored_games(sides, spread)
    players = player_table(sides, games)
    judged = players[players["games"] >= MIN_SCORED_GAMES]
    games = games[games["player"].isin(judged.index)]
    models, scores, strict = {}, [], []
    for fold, own in games.groupby("fold"):
        others = games[games["fold"] != fold]
        marked = judged.loc[judged.index.isin(others["player"]), "marked"]
        models[fold] = PlayerModel.fit(others, marked)
        scores.append(models[fold].scores(own))
        strict.append(models[fold].scores_without_best(own))
    return games, players.assign(**{SCORE: pd.concat(scores), STRICT: pd.concat(strict)}), models


# Uncertainty.


def group_weights(groups: pd.Series) -> np.ndarray:
    """``DRAWS`` rows of player weights that draw whole matched trios."""
    rng = np.random.default_rng(SEED)
    codes, names = pd.factorize(groups)
    picks = rng.integers(len(names), size=(DRAWS, len(names)))
    return np.stack([np.bincount(pick, minlength=len(names)) for pick in picks])[:, codes]


def weighted_auc(scores, marked, weights) -> float:
    return roc_auc_score(marked, scores, sample_weight=weights)


def caught_at(scores, marked, weights, share: float = TARGET_FLAGGED) -> float:
    """Caught share at the cutoff that flags ``share`` of the weighted ok players."""
    order = np.argsort(-scores, kind="stable")
    ok = np.cumsum(weights[order] * ~marked[order])
    place = np.searchsorted(ok, share * ok[-1], side="right")
    return float(np.average(scores[marked] > scores[order[place]], weights=weights[marked]))


def interval(draws) -> str:
    low, high = np.quantile(draws, [0.025, 0.975])
    return f"{low:.3f} to {high:.3f}"


def exact(flagged: np.ndarray) -> tuple[float, float]:
    """Exact 95% interval of a share; unlike the bootstrap it works for 0 of n."""
    if not len(flagged):
        return 0.0, 1.0
    found = binomtest(int(flagged.sum()), len(flagged)).proportion_ci()
    return found.low, found.high


def share(flagged: np.ndarray) -> str:
    if not len(flagged):
        return "none"
    low, high = exact(flagged)
    return (f"{flagged.mean():6.1%} ({low:.1%}-{high:.1%}), "
            f"{int(flagged.sum())} of {len(flagged)}")


# Reports. Each returns lines, so that ``locked`` can save before printing.


def report(players: pd.DataFrame, cutoffs: dict) -> list[str]:
    """Everything that is reported in the same way for both sets."""
    judged = players[players["games"] >= MIN_SCORED_GAMES]
    marked = judged["marked"].to_numpy()
    flagged = (judged[SCORE] > cutoffs[SCORE]).to_numpy()
    weights = group_weights(judged["group"])
    lines = [f"{len(judged)} players judged: {marked.sum()} marked, {(~marked).sum()} ok"]
    for name, own in (("marked", players["marked"]), ("ok", ~players["marked"])):
        short = (players.loc[own, "games"] < MIN_SCORED_GAMES).to_numpy()
        lines.append(f"  not enough evidence, {name}: {share(short)}")

    lines.append("\nAt the frozen cutoffs (share, exact 95% interval)")
    auc_draws = {}
    for name in [SCORE, *COMPARISONS]:
        scores = judged[name].to_numpy()
        above = scores > cutoffs[name]
        auc_draws[name] = np.array([weighted_auc(scores, marked, row) for row in weights])
        lines += [
            f"{name}: AUC {roc_auc_score(marked, scores):.3f} ({interval(auc_draws[name])})",
            f"  marked players caught {share(above[marked])}",
            f"  ok players flagged    {share(above[~marked])}",
        ]
    everyone = players.loc[players["marked"], "games"] >= MIN_SCORED_GAMES
    caught = everyone & (players.loc[players["marked"], SCORE] > cutoffs[SCORE])
    lines.append(f"caught, counting not enough evidence as missed: {share(caught.to_numpy())}")
    for name in COMPARISONS:
        extra = flagged.astype(float) - (judged[name] > cutoffs[name]).to_numpy()
        gains = [np.average(extra[marked], weights=row[marked]) for row in weights]
        lines.append(
            f"player model minus {name}: caught {extra[marked].mean():+.3f} ({interval(gains)}), "
            f"AUC {interval(auc_draws[SCORE] - auc_draws[name])}"
        )

    lines += band_lines(judged, marked, flagged)
    lines += calibration_lines(judged[SCORE].to_numpy(), marked)
    lines += precision_lines(flagged[marked], flagged[~marked])

    strict = (judged[STRICT] > cutoffs[SCORE]).to_numpy()
    lines += [
        "\nStricter rule: still above the same cutoff without their best game",
        f"  marked players caught {share(strict[marked])}",
        f"  ok players flagged    {share(strict[~marked])}",
    ]
    lines += precision_lines(strict[marked], strict[~marked])
    return lines


def band_lines(judged, marked, flagged) -> list[str]:
    lines = []
    for column, edges in BANDS.items():
        lines.append(f"\nBy {column}")
        cut = pd.cut(judged[column], edges, right=False)
        for band in cut.cat.categories:
            own = (cut == band).to_numpy()
            both = marked[own].any() and (~marked[own]).any()
            auc = f"{roc_auc_score(marked[own], judged[SCORE][own]):.2f}" if both else "-"
            lines.append(f"  {str(band):<16} AUC {auc}  caught {share(flagged[own & marked])}"
                         f"   flagged {share(flagged[own & ~marked])}")
    return lines


def at_rate(odds_share: float, trained: float, rate: float) -> float:
    """A probability moved from the test's share of marked players to ``rate``."""
    return float(expit(logit(odds_share) - logit(trained) + logit(rate)))


def calibration_lines(scores: np.ndarray, marked: np.ndarray) -> list[str]:
    """Of players given about p%, how many were marked?"""
    given = expit(scores)
    lines = [
        f"\nCalibration: {marked.mean():.0%} of these players are marked. The last columns move "
        "the given\nprobability to places where fewer are.",
        "  given      mean    marked" + "".join(f"   if {rate:.0%}" for rate in CHEATING_RATES),
    ]
    bins = np.digitize(given, [0.2, 0.3, 0.4, 0.6, 0.8])
    names = ["under 20%", "20-30%", "30-40%", "40-60%", "60-80%", "over 80%"]
    for number, name in enumerate(names):
        own = bins == number
        if not own.any():
            continue
        mean = given[own].mean()
        moved = "".join(
            f"  {at_rate(mean, marked.mean(), rate):6.1%}" for rate in CHEATING_RATES
        )
        lines.append(f"  {name:<9} {mean:6.1%}  {share(marked[own])}{moved}")
    return lines


def precision_lines(caught: np.ndarray, flagged: np.ndarray) -> list[str]:
    """How many flagged players would be marked where marked players are rare."""
    def precision(hit, false, rate):
        total = hit * rate + false * (1 - rate)
        return hit * rate / total if total else float("nan")

    (low_hit, high_hit), (low_false, high_false) = exact(caught), exact(flagged)
    return ["\nOf the players flagged, how many would be marked"] + [
        f"  if {rate:.0%} of players are marked: "
        f"{precision(caught.mean(), flagged.mean(), rate):.0%} "
        f"({precision(low_hit, high_false, rate):.0%} to "
        f"{precision(high_hit, low_false, rate):.0%}, worst and best end of both intervals)"
        for rate in CHEATING_RATES
    ]


def beyond_shortcuts(judged: pd.DataFrame, folds: pd.Series, weights) -> list[str]:
    """Does the score add to win rate and rating spread, and the other way round?"""
    marked = judged["marked"].to_numpy()

    def fitted(columns) -> np.ndarray:
        result = np.empty(len(judged))
        for fold in np.unique(folds):
            own = (folds == fold).to_numpy()
            model = make_pipeline(StandardScaler(), LogisticRegression())
            model.fit(judged.loc[~own, columns], marked[~own])
            result[own] = model.decision_function(judged.loc[own, columns])
        return result

    lines = ["\nDoes the score add to win rate and rating spread? (cross-validated)"]
    without, both = fitted(SHORTCUTS), fitted([*SHORTCUTS, SCORE])
    for name, measure in (("AUC", weighted_auc), ("caught at 1%", caught_at)):
        ones = np.ones(len(judged))
        gains = [measure(both, marked, row) - measure(without, marked, row) for row in weights]
        lines.append(f"  {name}: {measure(without, marked, ones):.3f} without the score, "
                     f"{measure(both, marked, ones):.3f} with it, gain {interval(gains)}")
    return lines


def rescored(games: pd.DataFrame, models: dict) -> pd.Series:
    return pd.concat([models[fold].scores(own) for fold, own in games.groupby("fold")])


def subset_lines(games, judged, models, cutoff) -> list[str]:
    """The same models and cutoff on parts of each history."""
    marked = judged["marked"]

    def line(name, part) -> str:
        flagged = rescored(part, models) > cutoff
        own = marked.loc[flagged.index]
        return (f"  {name:<34} caught {share(flagged[own].to_numpy())}"
                f"   flagged {share(flagged[~own].to_numpy())}")

    lines = [f"\nPlayers with {max(HISTORY_LENGTHS)}+ games, judged on some of them"]
    long = games[games["player"].isin(judged.index[judged["games"] >= max(HISTORY_LENGTHS)])]
    lines.append(line("all games", long))
    shuffled = long.sample(frac=1, random_state=SEED)
    for length in HISTORY_LENGTHS:
        part = shuffled[shuffled.groupby("player").cumcount() < length]
        lines.append(line(f"{length} random games", part))
    lines.append("\nEveryone, judged on lost games only (3 or more)")
    lost = games[games["won"] == 0]
    lost = lost[lost.groupby("player")["id"].transform("size") >= 3]
    lines.append(line("lost games", lost))
    settled = games[~games["provisional"]]
    settled = settled[settled.groupby("player")["id"].transform("size") >= MIN_SCORED_GAMES]
    lines.append("\nEveryone, without the games played on a provisional rating")
    lines.append(line("settled games", settled))
    return lines


def develop(freeze: bool) -> None:
    if freeze and LOCKED_RESULT_PATH.exists():
        raise SystemExit("the locked set has been opened; the model may not change any more")
    sides, moves = load_history("development")
    games, players, models = out_of_fold(sides, moves)
    judged = players[players["games"] >= MIN_SCORED_GAMES]
    marked = judged["marked"].to_numpy()
    cutoffs = {
        name: cutoff_for(judged.loc[~marked, name].to_numpy()) for name in [SCORE, *COMPARISONS]
    }
    print("Development players, out of fold\n")
    print("\n".join(report(players, cutoffs)))

    weights, ones = group_weights(judged["group"]), np.ones(len(judged))
    print("\nWith the cutoff's own uncertainty (redrawn trios, new cutoff each time)")
    for flagged in (TARGET_FLAGGED, 0.001):
        draws = {}
        for name in [SCORE, *COMPARISONS]:
            scores = judged[name].to_numpy()
            draws[name] = np.array([caught_at(scores, marked, row, flagged) for row in weights])
            gain = "" if name == SCORE else (
                f"   player model gains {interval(draws[SCORE] - draws[name])}")
            print(f"  {name:<14} at {flagged:.1%}: {caught_at(scores, marked, ones, flagged):.3f} "
                  f"({interval(draws[name])}){gain}")
    folds = games.groupby("player")["fold"].first().loc[judged.index]
    print("\n".join(beyond_shortcuts(judged, folds, weights)))
    print("\n".join(subset_lines(games, judged, models, cutoffs[SCORE])))

    if freeze:
        # The time spreads stay out of fold: the locked players' are too.
        model = PlayerModel.fit(games, judged["marked"])
        model.cutoff = cutoffs[SCORE]
        ok_move = (sides["kind"] == "ok").to_numpy()[moves["side"]]
        extra = {
            "comparison_cutoffs": {name: cutoffs[name] for name in COMPARISONS},
            "ok_scores": np.sort(judged.loc[~marked, SCORE]).round(4).tolist(),
        }
        save_frozen(model, TimeModel.fit(moves[ok_move]), extra)
        print(f"\nfrozen: {model}")


def locked() -> None:
    if LOCKED_RESULT_PATH.exists():
        raise SystemExit(f"{LOCKED_RESULT_PATH} exists: the locked set was already opened")
    if not scores_path("locked").exists():
        raise SystemExit("run the three commands in side_scorer.py first")
    model, times, stored = load_frozen()
    sides, moves = load_history("locked")
    games = scored_games(sides, times.spread(moves, len(sides)))
    players = player_table(sides, games)
    answers = model.judge(games)
    cutoffs = {SCORE: model.cutoff, **stored["comparison_cutoffs"]}
    lines = ["Locked players, frozen model and cutoffs", ""]
    scores = {SCORE: answers["score"], STRICT: model.scores_without_best(games)}
    lines += report(players.assign(**scores), cutoffs)
    # Mode "x" fails if the file appeared meanwhile; saved before it is shown.
    with LOCKED_RESULT_PATH.open("x", encoding="utf-8") as output:
        output.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("develop").add_argument("--freeze", action="store_true")
    commands.add_parser("locked").add_argument("--open-locked-set", action="store_true")
    args = parser.parse_args()
    if args.command == "develop":
        develop(args.freeze)
    elif args.open_locked_set:
        locked()
    else:
        parser.error("the locked set is opened once, at the very end: add --open-locked-set")


if __name__ == "__main__":
    main()
