"""Score a final test set with the shipped player check, once.

**Fixed before any result of a final test was seen.**

The check is the one in ``models/player_verdict``, unchanged, with its own cutoff,
and it answers as ``player_verdict.py`` would: fewer than 10 scored games or play
below the tested range means no judgement. Each set is reported on its own.

1. Main result: at the shipped cutoff, the share of judged marked players over it
   and of judged ok players over it (exact 95% intervals); then the same for
   ``strong_signs`` (still over it without the best game).
2. Caught share of all marked players, counting "not judged" as missed.
3. AUC, and the catch at 1% of this set's ok players, resampling matched groups.
4. A rule that uses only the win rate, its cutoff set to flag 1% of the ok tuning
   players, on the same players.
5. By rating band.
6. For ``final_test_rated`` only: 1, 3 and 4 again with each matched group
   weighted so that the marked players' rating bands are as in the old tuning set.

Usage (from ml-model/):
    ../.venv/bin/python score_final_test.py analyse player_data/final_test
    ../.venv/bin/python score_final_test.py score player_data/final_test \\
        --helped PATH/side_help.jsonl
``score`` writes ``result.txt`` into the set and refuses to run a second time.
``--rehearse DIR`` writes to DIR instead, to try the code on development players.
"""

import argparse
import hashlib
import json
import multiprocessing
import os
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import add_engine_features
import evaluate_player_verdict as verdict_eval
import evaluate_players as first
from add_games import MOVE_FEATURES
from fetch_player_games import drop_partial_line, read_lines
from player_dataset import CLOCK_COLUMNS, extract, player_games, unique_games
from player_history import MIN_OWN_MOVES
from player_model import MIN_SCORED_GAMES, cutoff_for, load_frozen
from player_verdict import (
    VERDICT_DIRECTORY, against_usual, analyse_alone, side_scores, usual_score,
)
from side_examples import CONTEXT, OUTCOME, SideExamples
from side_features import ExpectedPlay
from side_more_examples import known_fingerprints, repeated_games
from side_moves import describe_sides, side_moves


BANDS = [0, 1600, 1800, 2000, 2200, 2400, 4000]
PAIR = verdict_eval.PAIR


def set_games(folder: Path, pool, skipped: Counter):
    """``extract`` results of the chosen games, each once."""
    wanted = set(pd.read_csv(folder / "chosen_games.csv", keep_default_na=False)["id"])
    games = (game for game in read_lines(folder / "games.jsonl") if game["id"] in wanted)
    return unique_games(pool.imap(extract, games, chunksize=50), skipped)


def analyse(folder: Path, workers: int) -> None:
    path = folder / "engine.jsonl"
    drop_partial_line(path)
    done = {record["id"] for record in read_lines(path)}
    stockfish = shutil.which("stockfish") or "stockfish"
    with multiprocessing.get_context("spawn").Pool(
        workers, initializer=add_engine_features._start_engine, initargs=(stockfish,)
    ) as pool, path.open("a", encoding="utf-8") as output:
        skipped = Counter()
        jobs = [(result["info"]["id"], result["moves"])
                for result in set_games(folder, pool, skipped)]
        left = [job for job in jobs if job[0] not in done]
        print(f"{folder.name}: {len(jobs)} games, skipped {dict(skipped)}, {len(left)} to do",
              flush=True)
        started = time.time()
        for count, (game_id, rows) in enumerate(
            pool.imap_unordered(analyse_alone, left, chunksize=4), 1
        ):
            output.write(json.dumps({"id": game_id, "rows": rows}, separators=(",", ":")) + "\n")
            output.flush()
            if count % 2000 == 0 or count == len(left):
                rate = count / (time.time() - started)
                print(f"{count}/{len(left)} games, ~{(len(left) - count) / rate / 60:.0f} min left",
                      flush=True)


def judge(folder: Path, helped: set[str], workers: int,
          partial: bool = False) -> tuple[pd.DataFrame, list[str]]:
    """One row per player, answered as ``player_verdict.decide`` would."""
    engine = {record["id"]: record["rows"] for record in read_lines(folder / "engine.jsonl")}
    table, rows, clocks, evaluated, skipped = [], [], [], [], Counter()
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for result in set_games(folder, pool, skipped):
            if result["info"]["id"] not in engine:
                if partial:  # Rehearsal data leaves out games against test players.
                    continue
                raise SystemExit("not every game is analysed yet")
            table.append(result["info"])
            rows += result["rows"]
            clocks += result["clocks"]
            evaluated += engine[result["info"]["id"]]
    table = pd.DataFrame(table)
    moves = pd.concat([
        pd.DataFrame(rows, columns=MOVE_FEATURES),
        pd.DataFrame(clocks, columns=CLOCK_COLUMNS),
        pd.DataFrame(evaluated),
    ], axis=1).assign(gap=-1, gap_best_match=-1)
    moves.insert(0, "id", np.repeat(table["id"].to_numpy(), table["plies"]))
    repeated = repeated_games(table, moves, known_fingerprints())
    seen = set(table["id"]) & helped
    keep = ~table["id"].isin(repeated | seen)
    notes = [f"{len(table)} games, skipped {dict(skipped)}; left out {len(repeated)} dataset "
             f"repeats and {len(seen)} games with simulated help"]
    moves = moves[np.repeat(keep.to_numpy(), table["plies"])]
    table = table[keep].reset_index(drop=True)

    players = pd.read_csv(folder / "players.csv", keep_default_na=False).set_index("player")
    links = pd.read_csv(folder / "chosen_games.csv", keep_default_na=False)
    sides = describe_sides(player_games(links, table), table)
    games = table.set_index("id").loc[sides["id"]]
    won = (games["winner"] == "white").to_numpy() == sides["white"].to_numpy()
    sides["won"] = np.where(games["winner"] == "draw", 0.5, won)

    own = side_moves(sides, table, moves)
    enough = np.bincount(own["side"], minlength=len(sides)) >= MIN_OWN_MOVES
    examples = SideExamples(sides, own[["side", *CONTEXT, *OUTCOME]])
    kept = np.flatnonzero(enough)
    scores = side_scores(examples.subset(kept)).set_index(kept)
    model, times, stored = load_frozen(VERDICT_DIRECTORY)
    for name, usual in stored["usual_by_rating"].items():
        scores[f"{name}_by_rating"] = scores[name] - usual_score(
            sides["rating"].to_numpy()[kept], stored["rating_knots"], usual)
    own = verdict_eval.as_in_pgn(own)
    expected = ExpectedPlay.load(VERDICT_DIRECTORY / "side_xgboost_expected.json")
    inputs = sides.assign(
        time_spread=times.spread(own, len(sides)),
        against_usual=against_usual(own, len(sides), expected),
    ).loc[kept].join(scores)

    by_player = inputs.groupby("player")
    result = pd.DataFrame({
        "games": by_player.size(), "rating": by_player["rating"].mean(),
        "win": by_player["won"].mean(), "usual": by_player["against_usual"].mean(),
        "score": model.scores(inputs), "without_best": model.scores_without_best(inputs),
    }).reindex(players.index)
    result["marked"] = players["status"] == "marked"
    result["group"] = players["pair"]
    result["judged"] = (
        (result["games"] >= MIN_SCORED_GAMES) & (result["usual"] >= stored["lowest_against_usual"]))
    result["flagged"] = result["judged"] & (result["score"] > model.cutoff)
    result["strong"] = result["flagged"] & (result["without_best"] > model.cutoff)
    notes.append(f"cutoff {model.cutoff:.4f}")
    return result, notes


def tuning_players() -> pd.DataFrame:
    """The old development players, for the win-rate cutoff and the rating mix."""
    sides, _ = first.load_history("development")
    players = first.player_table(sides, sides[sides["enough"]])
    return players[players["games"] >= MIN_SCORED_GAMES]


def measures(judged: pd.DataFrame, weight: np.ndarray, win_cutoff: float) -> list[str]:
    """Items 1, 3 and 4, with one weight per player (all ones when unweighted)."""
    marked = judged["marked"].to_numpy()
    draws = first.group_weights(judged["group"]) * weight
    lines = []
    win_flag = (judged["win"] > win_cutoff).to_numpy()
    for name, flag in (("over the cutoff", judged["flagged"]), ("strong_signs", judged["strong"]),
                       ("win-rate rule", pd.Series(win_flag, index=judged.index))):
        flag = flag.to_numpy().astype(float)
        if (weight == 1).all():
            lines.append(f"{name:<16} marked {first.share(flag[marked].astype(bool))}   "
                         f"ok {first.share(flag[~marked].astype(bool))}")
            continue
        parts = []
        for label, own in (("marked", marked), ("ok", ~marked)):
            values = [np.average(flag[own], weights=row[own]) for row in draws]
            parts.append(f"{label} {np.average(flag[own], weights=weight[own]):.1%} "
                         f"({first.interval(values)})")
        lines.append(f"{name:<16} " + "   ".join(parts))
    for name, column in (("check", "score"), ("win rate", "win")):
        score = judged[column].to_numpy()
        lines.append(
            f"{name:<9} AUC {first.weighted_auc(score, marked, weight):.3f} "
            f"({first.interval([first.weighted_auc(score, marked, row) for row in draws])}), "
            f"caught at 1% {first.caught_at(score, marked, weight):.3f} "
            f"({first.interval([first.caught_at(score, marked, row) for row in draws])})")
    gains = [first.weighted_auc(judged["score"], marked, row)
             - first.weighted_auc(judged["win"], marked, row) for row in draws]
    lines.append(f"AUC, check minus win rate: {first.interval(gains)}")
    return lines


def report(result: pd.DataFrame, weigh: bool) -> list[str]:
    tuning = tuning_players()
    win_cutoff = cutoff_for(tuning.loc[~tuning["marked"], "win rate"].to_numpy())
    judged = result[result["judged"]]
    marked = result["marked"]
    lines = [f"\n{len(result)} players, {len(judged)} judged: {judged['marked'].sum()} marked, "
             f"{(~judged['marked']).sum()} ok; win-rate rule: above {win_cutoff:.3f}"]
    lines += measures(judged, np.ones(len(judged)), win_cutoff)
    lines.append("of all marked players, not judged counted as missed: "
                 + first.share(result.loc[marked, "flagged"].to_numpy()))
    bands = pd.cut(judged["rating"], BANDS, right=False)
    lines.append("\nBy rating band")
    for band in bands.cat.categories:
        own = judged[bands == band]
        lines.append(f"  {int(band.left)}-{int(band.right)}: "
                     f"marked {first.share(own.loc[own['marked'], 'flagged'].to_numpy())}   "
                     f"ok {first.share(own.loc[~own['marked'], 'flagged'].to_numpy())}")
    if weigh:
        old = pd.cut(tuning.loc[tuning["marked"], "rating"], BANDS, right=False)
        target = old.value_counts(normalize=True, sort=False)
        here = bands[judged["marked"]].value_counts(normalize=True, sort=False)
        per_band = (target / here.where(here > 0)).fillna(0)
        of_group = pd.Series(bands[judged["marked"]].to_numpy(),
                             index=judged.loc[judged["marked"], "group"])
        # A group whose marked player was not judged keeps its ok players at weight 1.
        weight = judged["group"].map(of_group).map(per_band).astype(float).fillna(1.0).to_numpy()
        lines.append("\nWeighted to the old tuning set's rating mix")
        lines += measures(judged, weight, win_cutoff)
    return lines


def fingerprint() -> str:
    digest = hashlib.sha256()
    for path in sorted(VERDICT_DIRECTORY.iterdir()) + [Path(__file__)]:
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("step", choices=["analyse", "score"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--helped", type=Path, help="side_help.jsonl of the trained side models")
    parser.add_argument("--rehearse", type=Path)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()
    if args.step == "analyse":
        analyse(args.folder, args.workers)
        return
    helped = {record["id"] for record in read_lines(args.helped)} if args.helped else set()
    if not helped:
        raise SystemExit("--helped must name the side_help.jsonl of the side models")
    output = (args.rehearse or args.folder) / "result.txt"
    if output.exists() and not args.rehearse:
        raise SystemExit(f"{output} exists: this set has been used")
    result, notes = judge(args.folder, helped, args.workers, partial=args.rehearse is not None)
    head = [f"{args.folder.name}; check and scoring code {fingerprint()}", *notes]
    text = "\n".join(head + report(result, args.folder.name == "final_test_rated"
                                   or args.rehearse is not None)) + "\n"
    output.write_text(text, encoding="utf-8")
    result.to_csv(output.with_name("scores.csv"))
    print(text)


if __name__ == "__main__":
    main()
