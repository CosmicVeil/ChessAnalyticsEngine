"""Engine work for ``side_more_examples.py``: local files and Stockfish only.

Three resumable steps, in this order:

    ../.venv/bin/python analyse_side_extras.py pgn    # games from data/sample.pgn
    ../.venv/bin/python analyse_side_extras.py plan   # which moves get help
    ../.venv/bin/python analyse_side_extras.py help   # the helpers' moves

``pgn`` analyses games as ``add_engine_features.py`` does, so the columns mean the
same. ``help`` asks a helper for a move in a person's real position, and judges
that move as the pipeline would: best-move match and loss from 5,000 nodes. The
helper has its own engine process, so it cannot leave hints in the judge's hash.

New files are written to ``player_data/``; no existing file is changed.
"""

import argparse
import hashlib
import io
import json
import multiprocessing
import re
import shutil
import time
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import numpy as np
import pandas as pd

import add_engine_features
from add_games import extract_game, read_game_texts
from engine_features import ANALYSIS_NODES, centipawn_loss
from fetch_player_games import GAMES_PATH, drop_partial_line, read_lines
from player_dataset import parse_game
from side_examples import SIMULATION_PATH, STRONG_BOT, load_examples
from side_help_plan import test_plan, training_plan
from side_more_examples import (
    HELP_PATH,
    HELP_PLAN_PATH,
    PGN_GAMES_PATH,
    history_moves,
    known_fingerprints,
    pick_people,
    read_records,
    repeated_games,
    reserved_people,
    statuses,
    unused_history_sides,
    without,
)
from side_moves import side_moves


SAMPLE_PGN = Path(add_engine_features.SOURCES["Clean"])
WORKERS = 5
STRONG_GAMES = 5000
GAMES_PER_PERSON = 2
HELPED_PEOPLE = 3500
QUICK_NODES, LONG_NODES = 1_000, 20_000
HEADER = re.compile(
    r'^\[(White|Black|WhiteElo|BlackElo|WhiteTitle|BlackTitle|Variant|FEN) "(.*)"\]')
SEED = 11

_helper = None


def _start(stockfish: str) -> None:
    global _helper
    add_engine_features._start_engine(stockfish)
    _helper = chess.engine.SimpleEngine.popen_uci(stockfish)
    _helper.configure({"Threads": 1, "Hash": 16})


# Step 1: games from the PGN.

def headers(text: str) -> dict:
    return {match[1]: match[2] for match in map(HEADER.match, text.splitlines()) if match}


def choose_pgn_games(reserved: set[str], used_ids: set[str]) -> list[tuple[str, int, str]]:
    """Every game with a bot, and strong people's games with few per person.

    Games are visited in the order of a hash, so the choice does not depend on
    the date order of the file and is the same on every run.
    """
    status, bots, strong = statuses(), [], []
    unwanted = set(status.index[status != "ok"]) | reserved
    for kind, number, text in read_game_texts("Clean", SAMPLE_PGN):
        found = headers(text)
        names = [found.get(color, "?").lower() for color in ("White", "Black")]
        if "FEN" in found or "?" in names or set(names) & reserved:
            continue
        job = (kind, number, text)
        if "BOT" in (found.get("WhiteTitle"), found.get("BlackTitle")):
            bots.append(job)
            continue
        ratings = [int(found.get(f"{color}Elo", "0") or 0) if
                   found.get(f"{color}Elo", "0").isdigit() else 0 for color in ("White", "Black")]
        game_id = f'{found["White"]} vs. {found["Black"]} #{number} {kind}'
        if max(ratings) >= STRONG_BOT and not set(names) & unwanted and game_id not in used_ids:
            order = hashlib.md5(str(number).encode()).hexdigest()
            strong.append((order, names, job))
    counts, chosen = {}, []
    for _, names, job in sorted(strong, key=lambda item: item[0]):
        if len(chosen) == STRONG_GAMES:
            break
        if all(counts.get(name, 0) < GAMES_PER_PERSON for name in names):
            chosen.append(job)
            for name in names:
                counts[name] = counts.get(name, 0) + 1
    print(f"{len(bots)} bot games, {len(chosen)} strong people's games", flush=True)
    return bots + chosen


def analyse_pgn_game(job: tuple[str, int, str]) -> dict:
    kind, number, text = job
    parsed, found = extract_game(job), headers(text)
    if parsed["skip"]:
        return {"number": number, "skip": parsed["skip"]}
    game = chess.pgn.read_game(io.StringIO(text))
    moves = [move.uci() for move in game.mainline_moves()]
    _, rows = add_engine_features.analyse_game((parsed["game_id"], moves))
    info = {"id": parsed["game_id"]}
    for color in ("white", "black"):
        name = color.capitalize()
        rating = found.get(f"{name}Elo", "0")
        info |= {color: found[name].lower(), f"{color}_title": found.get(f"{name}Title", ""),
                 f"{color}_rating": int(rating) if rating.isdigit() else 0}
    return {"number": number, "info": info, "rows": parsed["rows"],
            **{name: [row[name] for row in rows]
               for name in ("centipawn_loss", "evaluation", "best_move_match")}}


# Step 2: the plan.

def make_plan() -> None:
    base = load_examples().sides
    reserved = reserved_people(base)
    sampled = pd.read_csv(SIMULATION_PATH, usecols=["id"])["id"].unique()
    ok = base[base["kind"] == "ok"]
    # The sides of the existing simulation test carry the held-out timing.
    tested = ok[ok["id"].isin(sampled)]
    unused = pick_people(unused_history_sides(base), statuses())
    table = history_moves(ok["id"])[0].set_index("id")
    rival = np.where(ok["white"], ok["id"].map(table["black"]), ok["id"].map(table["white"]))
    pool = pd.concat([ok.assign(rival=rival), unused])[["id", "white", "person", "rival", "rating"]]
    pool = without(pool, reserved, sampled).sample(frac=1, random_state=SEED)
    pool = pool.drop_duplicates("person").drop_duplicates("id")
    # Some history games are also dataset games, which may be held out.
    pool = pool[~pool["id"].isin(repeated_games(*history_moves(pool["id"]), known_fingerprints()))]
    plans = []
    for sides, plan, count in ((tested, test_plan, None), (pool, training_plan, HELPED_PEOPLE)):
        sides = sides.reset_index(drop=True)
        table, moves = history_moves(sides["id"])
        own = side_moves(sides, table, moves)
        enough = np.flatnonzero(np.bincount(own["side"], minlength=len(sides)) >= 10)[:count]
        plans.append(plan(sides, own[own["side"].isin(enough)]))
        print(f"{plan.__name__}: {len(enough)} sides, {len(plans[-1])} helped moves", flush=True)
    pd.concat(plans).to_csv(HELP_PLAN_PATH, index=False)


# Step 3: the helpers' moves.

def helper_move(board: chess.Board, helper: str, game: object) -> chess.Move:
    if helper == "second":
        lines = _helper.analyse(board, chess.engine.Limit(nodes=ANALYSIS_NODES), multipv=2,
                                game=game)
        return lines[-1]["pv"][0]
    nodes = QUICK_NODES if helper == "quick" else LONG_NODES
    return _helper.analyse(board, chess.engine.Limit(nodes=nodes), game=game)["pv"][0]


def judge(board: chess.Board, move: chess.Move) -> tuple[int, int]:
    """``(centipawn_loss, best_move_match)``, with the pipeline's own definitions."""
    before, _, best = add_engine_features._evaluate(board)
    board.push(move)
    after, _, _ = add_engine_features._evaluate(board)
    board.pop()
    return centipawn_loss(before, after, board.turn == chess.WHITE), int(move.uci() == best)


def analyse_help(job: tuple[dict, dict]) -> dict:
    """The planned moves of one side. ``played`` checks the judge against stored columns."""
    game, plan = job
    parsed, _, _ = parse_game(game)
    board, wanted, rows, played = chess.Board(), set(plan["moves"]), [], []
    for number, move in enumerate(parsed.mainline_moves(), start=1):
        if number in wanted:
            rows.append([number, *judge(board, helper_move(board, plan["helper"], game["id"]))])
            if number == plan["moves"][0]:
                played = [number, *judge(board, move)]
        board.push(move)
    return {key: plan[key] for key in ("id", "white", "timing", "helper")} | {
        "moves": rows, "played": played}


def help_jobs() -> list[tuple[dict, dict]]:
    plan = pd.read_csv(HELP_PLAN_PATH)
    done = {(record["id"], record["white"], record["timing"]) for record in read_records(HELP_PATH)}
    wanted = {}
    for (game_id, white, timing, helper), own in plan.groupby(["id", "white", "timing", "helper"]):
        if (game_id, bool(white), timing) not in done:
            wanted.setdefault(game_id, []).append({
                "id": game_id, "white": bool(white), "timing": timing, "helper": helper,
                "moves": own["move_number"].astype(int).tolist()})
    return [(game, side) for game in read_lines(GAMES_PATH) if game["id"] in wanted
            for side in wanted.pop(game["id"])]


def run(jobs: list, work, path: Path, stockfish: str) -> None:
    started = time.time()
    with multiprocessing.get_context("spawn").Pool(
        WORKERS, initializer=_start, initargs=(stockfish,)
    ) as pool, path.open("a", encoding="utf-8") as output:
        for count, record in enumerate(pool.imap_unordered(work, jobs, chunksize=2), 1):
            output.write(json.dumps(record, separators=(",", ":")) + "\n")
            if count % 200 == 0:
                output.flush()
                left = (len(jobs) - count) * (time.time() - started) / count / 60
                print(f"{count}/{len(jobs)}, ~{left:.0f} min left", flush=True)
    print(f"done: {len(jobs)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("step", choices=("pgn", "plan", "help"))
    parser.add_argument("--stockfish", default=shutil.which("stockfish") or "stockfish")
    args = parser.parse_args()
    if args.step == "plan":
        make_plan()
        return
    path = PGN_GAMES_PATH if args.step == "pgn" else HELP_PATH
    if path.exists():
        drop_partial_line(path)
    if args.step == "help":
        run(help_jobs(), analyse_help, HELP_PATH, args.stockfish)
        return
    base = load_examples().sides
    done = {record["number"] for record in read_records(PGN_GAMES_PATH)}
    jobs = choose_pgn_games(reserved_people(base), set(base["id"]))
    run([job for job in jobs if job[1] not in done], analyse_pgn_game, path, args.stockfish)


if __name__ == "__main__":
    main()
