"""Try new per-game signals in the player model, one at a time, on all development players.

The shipped inputs are the two per-side scores (against the usual at that rating)
and how even the thinking times are. Each candidate here is one more input to the
same player model, made from data a PGN already gives.

**Fixed before the first result.** A candidate is kept if, against the shipped
inputs on the same players, the 95% interval of the paired difference is above
zero for the AUC or the catch at 1%, and below zero for neither. Five are tried,
so one narrow pass could be luck and would need a fresh test.

No final test set is read.

Usage (from ml-model/), after analyse_more_players.py:
    ../.venv/bin/python try_player_signals.py --worktree PATH
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost

import evaluate_player_verdict as verdict_eval
import evaluate_players as first
import retrain_player_check as retrain
from fetch_player_games import read_lines
from player_model import MIN_SCORED_GAMES, PlayerModel
from player_verdict import VERDICT_DIRECTORY, usual_score
from side_features import QUALITIES, ExpectedPlay, residuals
from thinking_time import THREADS, TimeModel, _inputs, has_clock, log_seconds


BASE = verdict_eval.VERSIONS["pair + time, by rating"]
STRETCH = 8  # Consecutive judged moves in the best stretch.
HARD_SHARE = 1 / 3
SHORT_CLOCK = 0.2  # Share of the starting time left that counts as time pressure.
MIN_MOVES_IN_PART = 4
# name -> what it asks
CANDIDATES = {
    "time_follows": "do thinking times rise and fall with what the position asks for?",
    "quick_accuracy": "are the quickest moves better than usual?",
    "best_stretch": "is there a stretch of moves far better than usual (help now and then)?",
    "hard_positions": "are moves better than usual where people usually go wrong?",
    "short_clock": "does play stay better than usual when the clock is nearly gone?",
}


def mean_where(values: np.ndarray, side: np.ndarray, chosen: np.ndarray, sides: int) -> np.ndarray:
    """Each side's mean of ``values`` over its ``chosen`` moves; NaN when too few."""
    counts = np.bincount(side[chosen], minlength=sides)
    totals = np.bincount(side[chosen], values[chosen], minlength=sides)
    return np.where(counts >= MIN_MOVES_IN_PART, totals / np.maximum(counts, 1), np.nan)


def quality_signals(moves: pd.DataFrame, sides: int, expected: ExpectedPlay) -> dict:
    """The candidates that need no clock model."""
    side = moves["side"].to_numpy()
    levels = np.arange(QUALITIES)
    better = -residuals(expected, moves) @ levels
    stretch = (pd.Series(better).groupby(side).rolling(STRETCH).mean()
               .groupby(level=0).max().reindex(range(sides)).to_numpy())
    # The chance that a person does not find the best move here. Uses the position only.
    hardness = expected.probabilities(moves)[:, 1:].sum(axis=1)
    hard = hardness >= np.quantile(hardness, 1 - HARD_SHARE)
    share_left = (moves["clock_before"] / (moves["base_seconds"] * 100).clip(lower=1)).to_numpy()
    short = (moves["clock_before"].to_numpy() >= 0) & (share_left < SHORT_CLOCK)
    return {
        "best_stretch": stretch,
        "hard_positions": mean_where(better, side, hard, sides),
        "short_clock": mean_where(better, side, short, sides),
    }


def time_signals(moves: pd.DataFrame, sides: int, expected: ExpectedPlay,
                 times: TimeModel) -> dict:
    timed = moves[has_clock(moves)]
    side = timed["side"].to_numpy()
    wanted = times.expected.predict(xgboost.DMatrix(_inputs(timed), nthread=THREADS))
    pairs = pd.DataFrame({"side": side, "spent": log_seconds(timed), "wanted": wanted})
    follows = pairs.groupby("side")[["spent", "wanted"]].corr().unstack()[("spent", "wanted")]
    better = -residuals(expected, timed) @ np.arange(QUALITIES)
    surprise = times.surprise(timed)
    quick = surprise <= np.quantile(surprise, HARD_SHARE)
    return {
        "time_follows": follows.reindex(range(sides)).to_numpy(),
        "quick_accuracy": mean_where(better, side, quick, sides),
    }


def with_signals(sides: pd.DataFrame, moves: pd.DataFrame) -> pd.DataFrame:
    """``sides`` with the candidates, each against what ok players of that rating show.

    Everything learned (usual times, usual values) comes from the other folds' ok
    players.
    """
    expected = ExpectedPlay.load(VERDICT_DIRECTORY / "side_xgboost_expected.json")
    sides = sides.copy()
    count = len(sides)
    for name, values in quality_signals(moves, count, expected).items():
        sides[name] = values
    folds = sides["fold"].to_numpy()[moves["side"]]
    ok_move = (sides["kind"] == "ok").to_numpy()[moves["side"]]
    sides["time_follows"] = sides["quick_accuracy"] = np.nan
    for fold in np.unique(sides["fold"]):
        times = TimeModel.fit(moves[ok_move & (folds != fold)])
        own = (sides["fold"] == fold).to_numpy()
        for name, values in time_signals(moves[folds == fold], count, expected, times).items():
            sides.loc[own, name] = values[own]
        print(f"  signals, fold {fold + 1} done", flush=True)
    raw = sides[list(CANDIDATES)].copy()
    for fold in np.unique(sides["fold"]):
        own = sides["fold"] == fold
        others = ~own & sides["enough"] & (sides["kind"] == "ok")
        for name in CANDIDATES:
            usual = verdict_eval.usual_by_rating(sides.loc[others, "rating"], raw.loc[others, name])
            sides.loc[own, name] = raw.loc[own, name] - usual_score(
                sides.loc[own, "rating"].to_numpy(), verdict_eval.RATING_KNOTS, usual)
    return sides


def out_of_fold(games: pd.DataFrame, judged: pd.DataFrame, inputs: list[str]) -> pd.Series:
    scores = []
    for fold, own in games.groupby("fold"):
        others = games[games["fold"] != fold]
        marked = judged.loc[judged.index.isin(others["player"]), "marked"]
        scores.append(PlayerModel.fit(others, marked, inputs).scores(own))
    return pd.concat(scores).reindex(judged.index)


def paired(judged: pd.DataFrame, base: pd.Series, new: pd.Series) -> dict:
    marked, weights = judged["marked"].to_numpy(), first.group_weights(judged["group"])
    result = {}
    for measure, score in (("AUC", first.weighted_auc), ("caught", first.caught_at)):
        values = {}
        for name, column in (("base", base), ("new", new)):
            column = column.reindex(judged.index).to_numpy()
            values[name] = (score(column, marked, np.ones(len(judged))),
                            np.array([score(column, marked, row) for row in weights]))
        result[measure] = (values["new"][0],
                           *np.quantile(values["new"][1] - values["base"][1], [0.025, 0.975]))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--worktree", type=Path, required=True)
    args = parser.parse_args()
    scored = args.worktree / "ml-model" / "models"
    verdict_eval.player_scores_path = lambda engine: scored / f"side_scores_players_{engine}.csv"
    helped = {record["id"] for record in read_lines(
        args.worktree / "ml-model" / "player_data" / "side_help.jsonl")}

    old = verdict_eval.load_sides_with_scores()
    new = retrain.new_history(helped, 8)
    sides, moves = retrain.join(old, new)
    games, players, _ = verdict_eval.cross_fit(sides, moves)
    judged = players[players["games"] >= MIN_SCORED_GAMES]
    signals = with_signals(sides, moves)
    games = games.join(signals[list(CANDIDATES)])
    is_new = judged.index.isin(set(new[0]["player"]))

    base = out_of_fold(games, judged, BASE)
    marked = judged["marked"].to_numpy()
    print(f"\nshipped inputs: AUC {first.weighted_auc(base, marked, np.ones(len(judged))):.3f}, "
          f"caught {first.caught_at(base.to_numpy(), marked, np.ones(len(judged))):.3f}")
    kept = []
    for name, question in CANDIDATES.items():
        score = out_of_fold(games, judged, [*BASE, name])
        print(f"\n{name}: {question}")
        for label, part in (("all", judged), ("old", judged[~is_new]), ("new", judged[is_new])):
            found = paired(part, base, score)
            print(f"  {label}: " + ", ".join(
                f"{measure} {value:.3f} (change {low:+.3f} to {high:+.3f})"
                for measure, (value, low, high) in found.items()))
            if label == "all" and any(low > 0 for _, low, _ in found.values()) and not any(
                    high < 0 for _, _, high in found.values()):
                kept.append(name)
    print(f"\nkept: {kept}")
    if len(kept) > 1:
        found = paired(judged, base, out_of_fold(games, judged, [*BASE, *kept]))
        print("all kept together: " + ", ".join(
            f"{measure} {value:.3f} (change {low:+.3f} to {high:+.3f})"
            for measure, (value, low, high) in found.items()))


if __name__ == "__main__":
    main()
