"""Refit the player check with the extra players, and compare it with the current one.

Only the second stage is refitted: the player model, its usual score by rating,
the time model and the cutoff. The per-side game models stay the shipped ones.
The version and every setting are the ones ``evaluate_player_verdict.py`` kept;
nothing is chosen here.

* **Old players** keep their cross-fitted per-side scores.
* **New players** are scored by the shipped per-side models, which never
  trained on them, exactly as a live check would score them.

Both checks are compared on the same players. The current one has never seen the
new players, so its frozen model is applied to them as it stands; everything else
is out of fold. No final test set is read.

The new model goes to ``player_data/more_players/model``, never over the
shipped one.

Usage (from ml-model/), after analyse_more_players.py:
    ../.venv/bin/python retrain_player_check.py --worktree PATH
``--worktree`` is the checkout that holds the cross-fitted per-side scores.
"""

import argparse
import json
import multiprocessing
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate_player_verdict as verdict_eval
import evaluate_players as first
from add_games import MOVE_FEATURES
from analyse_more_players import ENGINE_PATH, MORE, usable_games
from fetch_player_games import read_lines
from player_dataset import CLOCK_COLUMNS, load_game_table, player_games
from player_model import MIN_SCORED_GAMES, cutoff_for, load_frozen
from player_verdict import VERDICT_DIRECTORY, side_scores, usual_score
from side_examples import CONTEXT, OUTCOME, SideExamples, stable_fold
from side_more_examples import known_fingerprints, repeated_games
from side_moves import describe_sides, side_moves
from player_history import MIN_OWN_MOVES


VERSION = "pair + time, by rating"
PAIR = verdict_eval.PAIR
OUTPUT = MORE / "model"
BANDS = [0, 1600, 1800, 2000, 2200, 2400, 4000]
KEEP = ["id", "white", "player", "group", "kind", "rating", "won", "enough", "fold",
        "first_z", "provisional", *PAIR]


def new_history(helped: set[str], workers: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(sides, moves)`` of the new players, scored by the shipped per-side models."""
    engine = {record["id"]: record["rows"] for record in read_lines(ENGINE_PATH)}
    skipped, table, rows, clocks, evaluated = Counter(), [], [], [], []
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for result in usable_games(pool, skipped):
            info = result["info"]
            if info["id"] not in engine:
                raise SystemExit("not every game is analysed yet: run analyse_more_players.py")
            table.append(info)
            rows += result["rows"]
            clocks += result["clocks"]
            evaluated += engine[info["id"]]
    table = pd.DataFrame(table)
    moves = pd.concat([
        pd.DataFrame(rows, columns=MOVE_FEATURES),
        pd.DataFrame(clocks, columns=CLOCK_COLUMNS),
        pd.DataFrame(evaluated),
    ], axis=1).assign(gap=-1, gap_best_match=-1)
    moves.insert(0, "id", np.repeat(table["id"].to_numpy(), table["plies"]))

    # Games a per-side model may have trained on are left out.
    repeated = repeated_games(table, moves, known_fingerprints())
    leaked = repeated | (set(table["id"]) & helped)
    print(f"{len(table)} new games; left out {len(repeated)} dataset repeats and "
          f"{len(set(table['id']) & helped)} games with simulated help", flush=True)
    keep = ~table["id"].isin(leaked)
    moves = moves[np.repeat(keep.to_numpy(), table["plies"])]
    table = table[keep].reset_index(drop=True)

    players = pd.read_csv(MORE / "players.csv", keep_default_na=False).set_index("player")
    links = pd.read_csv(MORE / "chosen_games.csv", keep_default_na=False)
    sides = describe_sides(player_games(links, table), table)
    sides["group"] = sides["player"].map(players["pair"]).astype(str)
    sides["kind"] = sides["player"].map(players["status"])
    games = table.set_index("id").loc[sides["id"]]
    won = (games["winner"] == "white").to_numpy() == sides["white"].to_numpy()
    sides["won"] = np.where(games["winner"] == "draw", 0.5, won)
    sides["provisional"] = np.where(
        sides["white"], games["white_provisional"], games["black_provisional"]).astype(bool)

    own = side_moves(sides, table, moves)
    counts = np.bincount(own["side"], minlength=len(sides))
    sides = sides.assign(enough=counts >= MIN_OWN_MOVES, first_z=np.nan,
                         fold=sides["group"].map(stable_fold))
    # The scores come from the moves as they are; side models use no clocks.
    examples = SideExamples(sides, own[["side", *CONTEXT, *OUTCOME]])
    kept = np.flatnonzero(sides["enough"])
    print(f"scoring {len(kept)} sides with the per-side models", flush=True)
    scores = side_scores(examples.subset(kept)).set_index(kept)
    return sides.join(scores), verdict_eval.as_in_pgn(own)


def join(old: tuple, new: tuple) -> tuple[pd.DataFrame, pd.DataFrame]:
    (old_sides, old_moves), (new_sides, new_moves) = old, new
    overlap = set(old_sides["player"]) & set(new_sides["player"])
    if overlap:
        raise ValueError(f"{len(overlap)} players are in both sets")
    sides = pd.concat([old_sides[KEEP], new_sides[KEEP]], ignore_index=True)
    moves = pd.concat([
        old_moves, new_moves.assign(side=new_moves["side"] + len(old_sides))
    ], ignore_index=True)
    return sides, moves


def current_on(sides: pd.DataFrame, moves: pd.DataFrame) -> tuple[pd.Series, float]:
    """The shipped model's score of each player, and its cutoff."""
    model, times, stored = load_frozen(VERDICT_DIRECTORY)
    scores = sides[["player", "enough", *PAIR]].copy()
    for name, usual in stored["usual_by_rating"].items():
        scores[f"{name}_by_rating"] = sides[name] - usual_score(
            sides["rating"].to_numpy(), stored["rating_knots"], usual)
    scores["time_spread"] = times.spread(moves, len(sides))
    return model.scores(scores[scores["enough"]]), model.cutoff


def judged_table(sides: pd.DataFrame) -> pd.DataFrame:
    players = first.player_table(sides, sides[sides["enough"]])
    return players[players["games"] >= MIN_SCORED_GAMES]


def comparison(judged: pd.DataFrame, title: str) -> list[str]:
    """AUC and catch at 1% of these ok players, current against new, paired."""
    marked = judged["marked"].to_numpy()
    weights, ones = first.group_weights(judged["group"]), np.ones(len(judged))
    lines = [f"\n## {title}: {marked.sum()} marked, {(~marked).sum()} ok"]
    draws = {}
    for name in ("current", "new"):
        scores = judged[name].to_numpy()
        draws[name] = {
            "AUC": np.array([first.weighted_auc(scores, marked, row) for row in weights]),
            "caught": np.array([first.caught_at(scores, marked, row) for row in weights]),
        }
        lines.append(
            f"{name:<8} AUC {first.weighted_auc(scores, marked, ones):.3f} "
            f"({first.interval(draws[name]['AUC'])}), caught at 1% "
            f"{first.caught_at(scores, marked, ones):.3f} "
            f"({first.interval(draws[name]['caught'])})")
    lines.append("new minus current: " + ", ".join(
        f"{measure} {first.interval(draws['new'][measure] - draws['current'][measure])}"
        for measure in ("AUC", "caught")))
    return lines


def at_cutoffs(judged: pd.DataFrame, cutoffs: dict, title: str) -> list[str]:
    """What each check would really answer, by rating band."""
    lines = [f"\n## At each check's own cutoff, by rating: {title}"]
    bands = pd.cut(judged["rating"], BANDS, right=False)
    for band in [None, *bands.cat.categories]:
        own = judged if band is None else judged[bands == band]
        label = "all" if band is None else f"{int(band.left)}-{int(band.right)}"
        lines.append(label)
        for name, cutoff in cutoffs.items():
            flagged = (own[name] > cutoff).to_numpy()
            marked = own["marked"].to_numpy()
            lines.append(f"  {name:<8} caught {first.share(flagged[marked])}   "
                         f"ok flagged {first.share(flagged[~marked])}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--worktree", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    scored = args.worktree / "ml-model" / "models"
    verdict_eval.player_scores_path = lambda engine: scored / f"side_scores_players_{engine}.csv"
    help_path = args.worktree / "ml-model" / "player_data" / "side_help.jsonl"
    helped = {record["id"] for record in read_lines(help_path)}
    if not helped:
        raise SystemExit(f"no simulated-help games in {help_path}")

    old_sides, old_moves = verdict_eval.load_sides_with_scores()
    _, old_players, _ = verdict_eval.cross_fit(old_sides, old_moves)
    new_sides, new_moves = new_history(helped, args.workers)
    sides, moves = join((old_sides, old_moves), (new_sides, new_moves))
    games, players, models = verdict_eval.cross_fit(sides, moves)

    judged = players[players["games"] >= MIN_SCORED_GAMES]
    frozen_scores, frozen_cutoff = current_on(new_sides, new_moves)
    current = pd.concat([old_players[VERSION], frozen_scores])
    judged = judged.assign(new=judged[VERSION], current=current.reindex(judged.index))
    if judged[["new", "current"]].isna().any(axis=None):
        raise ValueError("some judged players have no score")
    is_new = judged.index.isin(set(new_sides["player"]))
    new_cutoff = cutoff_for(judged.loc[~judged["marked"], "new"].to_numpy())
    cutoffs = {"current": frozen_cutoff, "new": new_cutoff}

    lines = [f"# Player check refitted with the extra players ({VERSION})"]
    lines.append(f"cutoffs: current {frozen_cutoff:.3f}, new {new_cutoff:.3f}")
    for title, part in (("Old players", judged[~is_new]), ("New players", judged[is_new]),
                        ("All players", judged)):
        lines += comparison(part, title)
    for title, part in (("old players", judged[~is_new]), ("new players", judged[is_new]),
                        ("all players", judged)):
        lines += at_cutoffs(part, cutoffs, title)
    report = "\n".join(lines) + "\n"
    print(report)

    # Freeze beside the data, with the shipped per-side models next to it.
    shipped = verdict_eval.VERDICT_DIRECTORY
    OUTPUT.mkdir(exist_ok=True)
    verdict_eval.VERDICT_DIRECTORY = OUTPUT
    games_judged = players[players["games"] >= MIN_SCORED_GAMES]
    verdict_eval.freeze(VERSION, shipped, sides, moves, games, games_judged)
    (OUTPUT / "comparison.md").write_text(report, encoding="utf-8")
    model = json.loads((OUTPUT / "player_model.json").read_text(encoding="utf-8"))["model"]
    print(f"new model: {model}")


if __name__ == "__main__":
    main()
