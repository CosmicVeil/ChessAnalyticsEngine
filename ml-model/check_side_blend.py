"""Does the plain average hold up on games that no model or choice has seen?

``side_blend.md`` preferred the average after looking at its own results. This
is the confirmation: other games, and nothing fitted or chosen on them.

**New** means: the game is in no training or evaluation set, the scored person
or engine is in none either, and known marked, closed or locked players are out.
A new person's opponent may be known, because only the new side is scored.

**Fixed before any score was seen:**

* models, scaling and cutoffs are the saved ones, in two versions: ``before``
  (what ``side_blend.md`` tested) and ``after`` (XGBoost and NNUE retrained on
  simulated help, the versions that were kept);
* the average holds up if it catches more fully helped sides than the side
  consensus, with a 95% interval above zero, and is clearly worse on none of:
  60% and 30% help, engine sides, bot sides, strong people flagged.

The help here is Stockfish's own move in the person's real position, at random
moves. ``side_blend.md`` used outcomes of bots' moves instead.

``--batch second`` does the same for other new people, who are in neither the
first batch nor any earlier set. ``calibrate_side_blend.py`` sets the cutoff on
the first batch and tests it on the second.

Everything is local. From ml-model/, the first step is resumable (~30 minutes):

    caffeinate -i ../.venv/bin/python check_side_blend.py games
    ../.venv/bin/python check_side_blend.py score xgboost
    ../.venv/bin/python check_side_blend.py score nnue
    ../.venv/bin/python check_side_blend.py report
"""

import argparse
import hashlib
import io
import json
import shutil
import zlib
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import pandas as pd

import analyse_side_extras as extras_work
import side_more_examples
from add_engine_features import SOURCES
from add_games import read_game_texts
from fetch_player_games import drop_partial_line
from model_artifacts import MODELS_DIRECTORY
from model_preprocessing import threshold_adjusted_score
from player_dataset import load_game_table
from player_history import OPENING_PLIES, split_player_names
from side_blend import KEY, TARGET_FLAGGED, SideBlend, blend_path
from side_examples import DATASET_PATH, OUTCOME, SHARES, SideExamples, combine, load_examples
from side_more_examples import (
    as_examples,
    both_sides,
    known_fingerprints,
    load_bots_and_strong,
    pgn_games,
    read_records,
    repeated_games,
    reserved_people,
    statuses,
    swap_moves,
)
from side_training import side_scores_path


FOLDER = MODELS_DIRECTORY / "side_blend_check"
GAMES_PATH = FOLDER / "games.jsonl"
VERSIONS = {"before": MODELS_DIRECTORY, "after": MODELS_DIRECTORY / "after_more_examples"}
ENGINES = ["xgboost", "nnue", "scorer_live"]
PEOPLE, HELPED, ENGINE_GAMES = 4000, 1500, 1000
PER_NAME = 2
BATCHES = ("first", "second")


def use_batch(batch: str) -> None:
    """Read and write the files of this batch; the first one keeps the plain folder."""
    global FOLDER, GAMES_PATH
    FOLDER = MODELS_DIRECTORY / "side_blend_check"
    if batch != "first":
        FOLDER = FOLDER / batch
    GAMES_PATH = FOLDER / "games.jsonl"


def earlier_batch(batch: str) -> set[str]:
    """Both players of every game of the first batch, for a later one to avoid."""
    if batch == "first":
        return set()
    path = MODELS_DIRECTORY / "side_blend_check" / "games.jsonl"
    infos = [record["info"] for record in read_records(path) if "info" in record]
    if not infos:
        raise FileNotFoundError("the first batch must be analysed before another one")
    return {info[color] for info in infos for color in ("white", "black")}


# Step 1: choose and analyse the games.

def used_names(base: pd.DataFrame) -> set[str]:
    """Everyone whose moves trained or tested a model, or are in the dataset."""
    ids = pd.Series(pd.read_csv(DATASET_PATH, usecols=["GameID"])["GameID"].unique())
    names = split_player_names(ids)
    # The retrained models also saw the sides that carry training help.
    helped = {record["id"] for record in read_records(side_more_examples.HELP_PATH)}
    table = load_game_table()
    table = table[table["id"].isin(helped)]
    every = pd.concat([base["person"], names["white"], names["black"], table["white"],
                       table["black"]])
    return set(every.dropna().str.lower())


def new_sides(found: dict, avoid: set[str]) -> list[bool]:
    """The sides (True is White) of one game whose player is new."""
    if {"FEN", "SetUp"} & set(found) or found.get("Variant", "Standard") != "Standard":
        return []
    names = [found.get(color, "?").lower() for color in ("White", "Black")]
    if "?" in names or "BOT" in (found.get("WhiteTitle"), found.get("BlackTitle")):
        return []
    return [white for white, name in zip((True, False), names, strict=True) if name not in avoid]


def choose(kind: str, avoid: set[str], used_ids: set[str], count: int) -> list[tuple]:
    """``(job, white)`` in hash order, with at most ``PER_NAME`` games per name.

    Of an engine game both sides are scored, so both must be new; ``white`` is None.
    """
    offered = []
    for job in read_game_texts(kind, SOURCES[kind]):
        found = extras_work.headers(job[2])
        sides = new_sides(found, avoid)
        game_id = f'{found.get("White")} vs. {found.get("Black")} #{job[1]} {kind}'
        if not sides or game_id in used_ids or (kind == "Cheating" and len(sides) < 2):
            continue
        order = hashlib.md5(f"check{job[1]}".encode()).hexdigest()
        white = None if kind == "Cheating" else sides[int(order, 16) % len(sides)]
        names = [found["White"].lower(), found["Black"].lower()]
        if white is not None:
            names = [names[0] if white else names[1]]
        offered.append((order, names, job, white))
    counts, chosen = {}, []
    for _, names, job, white in sorted(offered, key=lambda offer: offer[0]):
        if len(chosen) == count:
            break
        if all(counts.get(name, 0) < PER_NAME for name in names):
            chosen.append((job, white))
            for name in names:
                counts[name] = counts.get(name, 0) + 1
    return chosen


def analyse(job: tuple) -> dict:
    """One game's features; and what Stockfish would have played for ``white``."""
    game, white, wants_help = job
    record = extras_work.analyse_pgn_game(game)
    if "skip" in record:
        return record | {"kind": game[0]}
    record |= {"kind": game[0], "scored_white": white}
    if wants_help:
        parsed = chess.pgn.read_game(io.StringIO(game[2]))
        board, rows = chess.Board(), []
        for number, move in enumerate(parsed.mainline_moves(), start=1):
            if (number > OPENING_PLIES and (board.turn == chess.WHITE) == white
                    and board.legal_moves.count() > 1):
                helper = extras_work.helper_move(board, "long", record["number"])
                rows.append([number, *extras_work.judge(board, helper)])
            board.push(move)
        record["help"] = rows
    return record


def analyse_games(batch: str) -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    base = load_examples().sides
    status = statuses()
    avoid = used_names(base) | reserved_people(base) | set(status.index[status != "ok"])
    avoid |= earlier_batch(batch)
    used_ids = set(pd.read_csv(DATASET_PATH, usecols=["GameID"])["GameID"].unique())
    used_ids |= {record["info"]["id"] for record in read_records(side_more_examples.PGN_GAMES_PATH)
                 if "info" in record}
    people = choose("Clean", avoid, used_ids, PEOPLE)
    # Engines play no part in a cutoff, so only the first batch has them.
    engines = choose("Cheating", avoid, used_ids, ENGINE_GAMES) if batch == "first" else []
    print(f"{len(people)} people's sides, {len(engines)} engine games", flush=True)
    jobs = [(game, white, place < HELPED) for place, (game, white) in enumerate(people)]
    jobs += [(game, None, False) for game, _ in engines]
    if GAMES_PATH.exists():
        drop_partial_line(GAMES_PATH)
    done = {(record["kind"], record["number"]) for record in read_records(GAMES_PATH)}
    extras_work.run([job for job in jobs if job[0][:2] not in done], analyse, GAMES_PATH,
                    shutil.which("stockfish") or "stockfish")


# Step 2: score with the saved models.

def help_table(records: list[dict]) -> pd.DataFrame:
    """One row per move that could be helped; ``draw`` below a share means helped."""
    rows = []
    for record in records:
        if record.get("help"):
            name = record["info"]["id"]
            draws = np.random.default_rng(zlib.crc32(name.encode())).random(len(record["help"]))
            rows += [(name, record["scored_white"], draw, *move)
                     for draw, move in zip(draws, record["help"], strict=True)]
    return pd.DataFrame(rows, columns=["id", "white", "draw", "move_number", *OUTCOME])


def new_examples() -> dict[str, SideExamples]:
    """``new`` holds every new side as played; the others carry simulated help."""
    base = load_examples().sides
    known, reserved = known_fingerprints(), reserved_people(base)
    bots = load_bots_and_strong(base, reserved, known)["bots"]
    seen = used_names(base)
    in_dataset = bots.sides["id"].str.contains(" vs. ") & bots.sides["id"].isin(
        pd.read_csv(DATASET_PATH, usecols=["GameID"])["GameID"].unique())
    bots = bots.subset(np.flatnonzero(~bots.sides["person"].isin(seen) & ~in_dataset))

    records = [record for record in read_records(GAMES_PATH) if "info" in record]
    side_more_examples.PGN_GAMES_PATH = GAMES_PATH
    table, moves = pgn_games()
    scored = {record["info"]["id"]: record["scored_white"] for record in records}
    sides = both_sides(table)
    sides = sides[~sides["id"].isin(repeated_games(table, moves, known))]
    wanted = sides["id"].map(scored)
    engine = wanted.isna()
    sides = sides.assign(kind=np.where(engine, "engine", "person"), group=sides["person"])
    sides = sides[engine | (wanted == sides["white"])]
    fresh = as_examples(sides, "check", table, moves)
    tests = {"new": combine([fresh, bots])}
    helped = help_table(records)
    carries = pd.MultiIndex.from_frame(fresh.sides[KEY]).isin(
        pd.MultiIndex.from_frame(helped[KEY]))
    helped_sides = fresh.subset(np.flatnonzero(carries))
    for share in SHARES:
        tests[f"help {share:.0%}"] = swap_moves(helped_sides, helped[helped["draw"] < share])
    return tests


def score(engine: str) -> None:
    if engine == "nnue":
        import train_side_nnue as trainer

        models = {"nnue": trainer.SideNNUE}
    else:
        import train_side_xgboost as trainer
        from side_scorer_no_rating import LiveScorer

        models = {"xgboost": trainer.SideXGBoost}
    tests = new_examples()
    for name, kind in models.items():
        for version, folder in VERSIONS.items():
            trainer.model_artifact_path = lambda file, folder=folder: folder / file
            save_scores(f"{name}_{version}", kind.load(), tests)
    if engine == "xgboost":
        save_scores("scorer_live", LiveScorer.load(), tests)
        pd.concat([test.sides.assign(test=name) for name, test in tests.items()]).to_csv(
            FOLDER / "sides.csv", index=False)


def save_scores(name: str, model, tests: dict) -> None:
    pd.concat([
        test.sides[KEY].assign(test=test_name, score=model.score(test))
        for test_name, test in tests.items()
    ]).to_csv(FOLDER / f"scores_{name}.csv", index=False)
    print(f"scored {name}", flush=True)


# Step 3: compare.

def all_methods(scores: pd.DataFrame, blend: SideBlend, cutoffs: dict) -> pd.DataFrame:
    """The three base scores, the side consensus and the average."""
    return scores.assign(
        consensus=np.minimum(threshold_adjusted_score(scores["xgboost"], cutoffs["xgboost"]),
                             threshold_adjusted_score(scores["nnue"], cutoffs["nnue"])),
        average=blend.rules(scores)["average"],
    )


def frozen(version: str) -> tuple[SideBlend, dict, pd.Series]:
    """Scaling and cutoffs from the old ok players' out-of-fold scores only."""
    folder = VERSIONS[version]
    columns = [
        pd.read_csv(side_scores_path(name, MODELS_DIRECTORY if name == "scorer_live" else folder))
        .query("test == 'out of fold'").set_index(KEY)["score"].rename(name)
        for name in ENGINES
    ]
    sides = load_examples().sides
    ok = pd.MultiIndex.from_frame(sides.loc[sides["kind"] == "ok", KEY])
    ordinary = pd.concat(columns, axis=1, join="inner").loc[ok]
    if version == "before":
        blend = SideBlend.load(blend_path("live"))
    else:
        # Only the scaling matters for the average, and it needs no engine sides.
        blend = SideBlend.scaling(ordinary)
    cutoffs = json.loads((folder / "side_consensus_cutoffs.json").read_text(encoding="utf-8"))
    return blend, cutoffs, all_methods(ordinary, blend, cutoffs).quantile(1 - TARGET_FLAGGED)


def report() -> None:
    # Loads XGBoost, which must stay out of the NNUE's scoring process.
    from evaluate_side_model import caught_draws, interval

    sides = pd.read_csv(FOLDER / "sides.csv").set_index(["test", *KEY])
    for version in VERSIONS:
        files = {name: name if name == "scorer_live" else f"{name}_{version}" for name in ENGINES}
        scores = pd.concat([
            pd.read_csv(FOLDER / f"scores_{file}.csv").set_index(["test", *KEY])["score"]
            .rename(name) for name, file in files.items()
        ], axis=1)
        blend, cutoffs, old_limits = frozen(version)
        table = all_methods(scores, blend, cutoffs).join(
            sides[["person", "group", "kind", "rating"]])
        new = table.loc["new"]
        people = new[new["kind"] == "person"]
        methods = ["average", "consensus", *ENGINES]
        strong = people[people["rating"] >= 2400]
        tests = {name: (table.loc[name], "person") for name in table.index.unique(0)
                 if name != "new"}
        tests |= {
            "engine sides": (new[new["kind"] == "engine"], "person"),
            "new bots": (new[new["kind"] == "bot"], "group"),
            "their opponents": (new[new["kind"] == "opponent"], "person"),
            "people rated 2400+": (strong, "person"),
        }
        arrays = {name: ({method: rows[method].to_numpy() for method in methods},
                         rows[by].to_numpy()) for name, (rows, by) in tests.items()}
        draws = caught_draws({method: people[method].to_numpy() for method in methods},
                             people["person"].to_numpy(), arrays)
        limits = people[methods].quantile(1 - TARGET_FLAGGED)
        print(f"\n# Models {version}: {len(people)} new people's sides, "
              f"{people['person'].nunique()} people, median rating {people['rating'].median():.0f}")
        print("Flagged at the old, frozen cutoffs (goal: 1%): " + ", ".join(
            f"{method} {(people[method] > old_limits[method]).mean():.2%}" for method in methods))
        for name, (values, groups) in arrays.items():
            print(f"\n## {name}: {len(groups)} sides, {len(np.unique(groups))} people or engines; "
                  "cutoffs flag 1% of new people")
            for method in methods:
                line = (f"  {method:<12} {(values[method] > limits[method]).mean():6.1%}  "
                        f"({interval(draws[name, method])})   at the old cutoff "
                        f"{(values[method] > old_limits[method]).mean():6.1%}")
                if method != "average":
                    gain = draws[name, "average"] - draws[name, method]
                    point = ((values["average"] > limits["average"]).mean()
                             - (values[method] > limits[method]).mean())
                    line += f"   average minus this {point:+.1%} ({interval(gain)})"
                print(line)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("step", choices=["games", "score", "report"])
    parser.add_argument("engine", nargs="?", choices=["xgboost", "nnue"])
    parser.add_argument("--batch", choices=BATCHES, default="first")
    args = parser.parse_args()
    use_batch(args.batch)
    if args.step == "games":
        analyse_games(args.batch)
    elif args.step == "report":
        report()
    elif args.engine is None:
        parser.error("score needs an engine")
    else:
        score(args.engine)


if __name__ == "__main__":
    main()
