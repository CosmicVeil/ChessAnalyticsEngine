"""Rebuild the player model on the per-side game models, test it and freeze it.

The first player model needed ratings, a second-best-move search and a deep
search, so it could only judge players in the prepared dataset. This one uses
what any PGN gives: the two per-side scores of each game, and the clock times
when there are any. ``player_verdict.py`` applies the frozen model.

**Fixed before the first result.** Three versions, each one step from the last:

1. ``pair``: log odds of the per-side XGBoost and NNUE;
2. ``pair + time``: also how even the thinking times are;
3. ``pair + time, by rating``: also takes out what ok players of the same rating
   usually score, because the per-side models flag strong people too often.

A step is kept if it clearly raises the catch at 1% or the AUC (the 95% interval
of the paired difference is above zero) and clearly lowers neither. Step 3 is
about fairness, so it is also kept if it only lowers the share of 2400+ ok
players flagged and clearly lowers nothing.

Every number is out of fold, for both stages. The locked players were used up
by the first model, so they are not touched here, and a final test needs new
players.

Usage (from ml-model/), after score_player_sides.py for both engines:
    ../.venv/bin/python evaluate_player_verdict.py
    ../.venv/bin/python evaluate_player_verdict.py --freeze "pair + time" \\
        --side-models models/after_more_examples
"""

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit

import evaluate_players as first
from model_artifacts import MODELS_DIRECTORY
from player_model import MIN_SCORED_GAMES, PlayerModel, cutoff_for, save_frozen
from player_verdict import VERDICT_DIRECTORY, against_usual, usual_score
from score_player_sides import KEY, player_scores_path
from side_examples import stable_fold
from side_features import ExpectedPlay
from thinking_time import TimeModel


SIDE_FILES = ["side_xgboost.json", "side_xgboost_expected.json", "side_nnue.pt"]
PAIR = ["side_xgboost", "side_nnue"]
VERSIONS = {
    "pair": PAIR,
    "pair + time": [*PAIR, "time_spread"],
    "pair + time, by rating": [*[f"{name}_by_rating" for name in PAIR], "time_spread"],
}
STRONG_RATING = 2400
# Ratings at which the usual score of ok players is measured, by neighbours.
RATING_KNOTS = [1400, 1600, 1800, 2000, 2200, 2400, 2600]
# Players whose play is worse than this share of ok players are not judged. Added
# after the versions were compared: random moves got a high score.
OUTSIDE_SHARE = 0.01


def log_odds(score: np.ndarray) -> np.ndarray:
    return logit(np.clip(score, 1e-7, 1 - 1e-7))


def as_in_pgn(moves: pd.DataFrame) -> pd.DataFrame:
    """The moves as a PGN would have given them, so training matches live use.

    A PGN's clocks are rounded to whole seconds, and it has no second-best move.
    Increments are whole seconds, so they cancel out of the rounded time.
    """
    def rounded(centiseconds):
        return np.floor(centiseconds / 100 + 0.5) * 100

    before, spent = moves["clock_before"].to_numpy(), moves["time_spent"].to_numpy()
    known = spent >= 0
    return moves.assign(
        gap=-1.0,
        clock_before=np.where(known, rounded(before), before),
        time_spent=np.where(known, np.maximum(0, rounded(before) - rounded(before - spent)), spent),
    )


def usual_by_rating(ratings: pd.Series, values: pd.Series) -> list[float]:
    """Mean score of ok players near each knot; bands meet halfway between knots."""
    edges = [-np.inf, *np.convolve(RATING_KNOTS, [0.5, 0.5], "valid"), np.inf]
    return values.groupby(pd.cut(ratings, edges, labels=RATING_KNOTS)).mean().tolist()


def load_sides_with_scores() -> tuple[pd.DataFrame, pd.DataFrame]:
    sides, moves = first.load_history("development")
    if (sides["fold"] != sides["group"].map(stable_fold)).any():
        raise ValueError("the two stages must use the same folds")
    for name, engine in zip(PAIR, ("xgboost", "nnue"), strict=True):
        scores = pd.read_csv(player_scores_path(engine), keep_default_na=False).set_index(KEY)
        sides[name] = log_odds(
            scores["score"].reindex(pd.MultiIndex.from_frame(sides[KEY])).to_numpy())
    if sides.loc[sides["enough"], PAIR].isna().any(axis=None):
        raise ValueError("some games have no per-side score")
    return sides, as_in_pgn(moves)


def by_rating(sides: pd.DataFrame, known: bool = True) -> pd.DataFrame:
    """Each score minus the usual one at that rating, from the other folds' ok players.

    ``known=False`` scores everybody as if the PGN had no ratings.
    """
    sides = sides.copy()
    for name in PAIR:
        sides[f"{name}_by_rating"] = np.nan
        for fold in np.unique(sides["fold"]):
            own = sides["fold"] == fold
            others = sides[~own & sides["enough"] & (sides["kind"] == "ok")]
            usual = usual_by_rating(others["rating"], others[name])
            ratings = sides.loc[own, "rating"] if known else np.full(own.sum(), np.nan)
            sides.loc[own, f"{name}_by_rating"] = (
                sides.loc[own, name] - usual_score(ratings, RATING_KNOTS, usual))
    return sides


def cross_fit(sides: pd.DataFrame, moves: pd.DataFrame) -> tuple:
    """``(games, players, models)``; players have one column of scores per version.

    ``models`` holds each version's five fold models.
    """
    folds = sides["fold"].to_numpy()[moves["side"]]
    ok_move = (sides["kind"] == "ok").to_numpy()[moves["side"]]
    spread = np.full(len(sides), np.nan)
    for fold in np.unique(sides["fold"]):
        times = TimeModel.fit(moves[ok_move & (folds != fold)])
        own = (sides["fold"] == fold).to_numpy()
        spread[own] = times.spread(moves[folds == fold], len(sides))[own]
    games = first.scored_games(by_rating(sides), spread)
    players = first.player_table(sides, games)
    judged = players[players["games"] >= MIN_SCORED_GAMES]
    games = games[games["player"].isin(judged.index)]
    columns, models = {}, {}
    for version, inputs in VERSIONS.items():
        scores, strict, models[version] = [], [], {}
        for fold, own in games.groupby("fold"):
            others = games[games["fold"] != fold]
            marked = judged.loc[judged.index.isin(others["player"]), "marked"]
            model = models[version][fold] = PlayerModel.fit(others, marked, inputs)
            scores.append(model.scores(own))
            strict.append(model.scores_without_best(own))
        columns[version] = pd.concat(scores)
        columns[f"{version} (strict)"] = pd.concat(strict)
    return games, players.assign(**columns), models


def compare(judged: pd.DataFrame) -> list[str]:
    marked, weights = judged["marked"].to_numpy(), first.group_weights(judged["group"])
    ones, strong = np.ones(len(judged)), (judged["rating"] >= STRONG_RATING).to_numpy()
    draws, lines = {}, []
    for version in VERSIONS:
        scores = judged[version].to_numpy()
        draws[version] = {
            "caught": np.array([first.caught_at(scores, marked, row) for row in weights]),
            "AUC": np.array([first.weighted_auc(scores, marked, row) for row in weights]),
        }
        flagged = scores > cutoff_for(scores[~marked])
        lines += [
            f"\n{version}: AUC {first.weighted_auc(scores, marked, ones):.3f} "
            f"({first.interval(draws[version]['AUC'])}), caught at 1% "
            f"{first.caught_at(scores, marked, ones):.3f} "
            f"({first.interval(draws[version]['caught'])})",
            f"  2400+ ok players flagged {first.share(flagged[strong & ~marked])}",
            f"  2400+ marked players caught {first.share(flagged[strong & marked])}",
        ]
    names = list(VERSIONS)
    for before, after in zip(names, names[1:], strict=False):
        lines.append(f"\n{after} minus {before}: " + ", ".join(
            f"{measure} {first.interval(draws[after][measure] - draws[before][measure])}"
            for measure in ("caught", "AUC")))
    return lines


def input_lines(sides, games, judged, models, cutoff: float) -> list[str]:
    """What users bring may lack clocks, ratings or games: same models, same cutoff."""
    marked = judged["marked"]
    unrated = by_rating(sides, known=False).loc[games.index, [f"{name}_by_rating" for name in PAIR]]
    no_ratings = games.assign(**unrated)
    versions = {
        "everything": games,
        "no clocks": games.assign(time_spread=np.nan),
        "no ratings": no_ratings,
        "neither": no_ratings.assign(time_spread=np.nan),
    }
    shuffled = games.sample(frac=1, random_state=first.SEED)
    place = shuffled.groupby("player").cumcount()
    versions |= {f"{length} random games": shuffled[place < length] for length in (10, 15, 20, 30)}
    lines = ["\nWith less to go on (main rule; then also without the best game)"]
    for name, part in versions.items():
        rules = [first.rescored(part, models) > cutoff, pd.concat([
            models[fold].scores_without_best(own) for fold, own in part.groupby("fold")]) > cutoff]
        for flagged in rules:
            own = marked.loc[flagged.index]
            lines.append(f"  {name:<16} caught {first.share(flagged[own].to_numpy())}"
                         f"   flagged {first.share(flagged[~own].to_numpy())}")
            name = ""
    return lines


def outside_range(sides, moves, games, judged, version: str, cutoff: float,
                  side_models: Path) -> tuple[float, list[str]]:
    """The limit below which ``player_verdict.py`` does not judge, and its cost."""
    expected = ExpectedPlay.load(side_models / "side_xgboost_expected.json")
    play = pd.Series(against_usual(moves, len(sides), expected), index=sides.index)
    mean = play.loc[games.index].groupby(games["player"]).mean().reindex(judged.index)
    marked = judged["marked"]
    limit = float(mean[~marked].quantile(OUTSIDE_SHARE))
    lines = [f"\nNot judged: average play below {limit:.3f}"]
    for name, own in (("marked", marked), ("ok", ~marked)):
        out = own & (mean < limit)
        flagged = [int((judged.loc[out, column] > cutoff).sum())
                   for column in (version, f"{version} (strict)")]
        lines.append(f"  {name}: {out.sum()} of {own.sum()}, of whom flagged {flagged[0]}, "
                     f"also without the best game {flagged[1]}")
    return limit, lines


def freeze(version: str, side_models: Path, sides, moves, games, judged) -> None:
    """Fit on everybody, but keep the cutoff from the out-of-fold scores.

    The per-side models are copied next to it, so that retraining them later
    cannot silently change what this player model is fed.
    """
    marked = judged["marked"]
    model = PlayerModel.fit(games, marked, VERSIONS[version])
    ok = judged.loc[~marked, version].to_numpy()
    model.cutoff = cutoff_for(ok)
    ok_sides = sides[sides["enough"] & (sides["kind"] == "ok")]
    ok_move = (sides["kind"] == "ok").to_numpy()[moves["side"]]
    limit, lines = outside_range(
        sides, moves, games, judged, version, model.cutoff, side_models)
    print("\n".join(lines))
    extra = {
        "lowest_against_usual": limit,
        "version": version,
        "ok_scores": np.sort(ok).round(4).tolist(),
        "rating_knots": RATING_KNOTS,
        "usual_by_rating": {
            name: usual_by_rating(ok_sides["rating"], ok_sides[name]) for name in PAIR},
    }
    save_frozen(model, TimeModel.fit(moves[ok_move]), extra, VERDICT_DIRECTORY)
    for name in SIDE_FILES:
        shutil.copyfile(side_models / name, VERDICT_DIRECTORY / name)
    print(f"\nfrozen in {VERDICT_DIRECTORY}: {model}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--freeze", choices=VERSIONS, metavar="VERSION")
    parser.add_argument("--side-models", type=Path, default=MODELS_DIRECTORY,
                        help="folder of the per-side models that score_player_sides.py matches")
    parser.add_argument("--report", choices=VERSIONS, metavar="VERSION")
    args = parser.parse_args()
    sides, moves = load_sides_with_scores()
    games, players, models = cross_fit(sides, moves)
    judged = players[players["games"] >= MIN_SCORED_GAMES]
    print("\n".join(compare(judged)))
    version = args.freeze or args.report
    if version:
        ok = judged[~judged["marked"]]
        cutoffs = {first.SCORE: cutoff_for(ok[version].to_numpy())} | {
            name: cutoff_for(ok[name].to_numpy()) for name in first.COMPARISONS}
        named = players.assign(**{
            first.SCORE: players[version], first.STRICT: players[f"{version} (strict)"]})
        print(f"\n# {version}\n" + "\n".join(first.report(named, cutoffs)))
        print("\n".join(input_lines(sides, games, judged, models[version], cutoffs[first.SCORE])))
    if args.freeze:
        freeze(version, args.side_models, sides, moves, games, judged)


if __name__ == "__main__":
    main()
