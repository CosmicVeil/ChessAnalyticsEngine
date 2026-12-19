"""Append more PGN games to the training dataset, without running Kafka or Go.

``python-pipeline/simulator.py`` streamed the first games of each PGN through
the Go extractor to build the dataset. This script computes the same non-engine
move features directly, so growing the dataset needs no running pipeline.

Those features must equal what ``go-backend/main.go`` produces live. So every
run first recomputes **all** rows already in the dataset from the source PGNs
and stops without writing if any value differs.

New games continue each PGN where the dataset stops and keep the
``"<White> vs. <Black> #N Clean|Cheating"`` IDs, where N is the game's position
in its PGN. Games are skipped when the live pipeline could not score them, or
when they would distort the evaluation:

* a non-standard start (Chess960, or a FEN): Go always starts from
  ``chess.NewGame()``;
* no moves, an illegal move, or headers lost to a malformed PGN;
* play continuing after an automatic draw: Go closes the game at that point;
* the same moves as another game, which could land on both sides of the
  train/test split.

Usage (from ml-model/):
    ../.venv/bin/python add_games.py --verify-only
    ../.venv/bin/python add_games.py --human 20000 --ai 20000
    ../.venv/bin/python add_engine_features.py     # then fill the engine columns
"""

import argparse
import hashlib
import io
import multiprocessing
import os
import re
import sys
from collections import Counter
from pathlib import Path

import chess
import chess.pgn
import pandas as pd

from add_engine_features import BACKUP, DATASET, GAME_ID_PATTERN, SOURCES


LABELS = {"Clean": 0, "Cheating": 1}
MOVE_FEATURES = [
    "move_number",
    "material_balance",
    "complexity_score",
    "time_delta",
    "rating_diff",
    "num_major_pieces",
    "num_minor_pieces",
    "material_swings",
]
# The Go extractor's piece values. Its queen is worth 10, not the usual 9.
PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 10,
}


def go_atoi(value: str | None) -> int:
    """``strconv.Atoi`` with its error ignored, as main.go does: bad input is 0."""
    return int(value) if value and re.fullmatch(r"[+-]?[0-9]+", value) else 0


def material_balance(board: chess.Board) -> int:
    return sum(
        value
        * (
            chess.popcount(board.pieces_mask(piece, chess.WHITE))
            - chess.popcount(board.pieces_mask(piece, chess.BLACK))
        )
        for piece, value in PIECE_VALUES.items()
    )


def count_pieces(board: chess.Board, color: chess.Color, *pieces: chess.PieceType) -> int:
    return sum(chess.popcount(board.pieces_mask(piece, color)) for piece in pieces)


def is_automatic_draw(board: chess.Board) -> bool:
    """Draws that the Go chess library declares itself, ending the game."""
    return (
        board.is_insufficient_material()
        or board.is_seventyfive_moves()
        or board.is_fivefold_repetition()
    )


def move_feature_rows(game: chess.pgn.Game) -> tuple[list[tuple], bool]:
    """One ``MOVE_FEATURES`` tuple per move, and whether play outlived a draw."""
    rating_gap = go_atoi(game.headers.get("WhiteElo")) - go_atoi(game.headers.get("BlackElo"))
    board = game.board()
    previous_balance = material_balance(board)
    previous_clock = None
    rows, drawn, played_on = [], False, False
    for number, node in enumerate(game.mainline(), start=1):
        played_on = played_on or drawn
        mover = board.turn
        board.push(node.move)
        balance = material_balance(board)
        # A missing clock reaches Go as JSON null, which decodes to 0.
        clock = node.clock() or 0
        rows.append(
            (
                number,
                balance,
                board.legal_moves.count(),
                0 if previous_clock is None else previous_clock - clock,
                rating_gap if mover == chess.WHITE else -rating_gap,
                count_pieces(board, mover, chess.ROOK, chess.QUEEN),
                count_pieces(board, mover, chess.KNIGHT, chess.BISHOP),
                abs(balance - previous_balance),
            )
        )
        previous_balance, previous_clock = balance, clock
        drawn = is_automatic_draw(board)
    return rows, played_on


def skip_reason(game: chess.pgn.Game, rows: list[tuple], played_on: bool) -> str | None:
    headers = game.headers
    if (
        "FEN" in headers
        or "SetUp" in headers
        or headers.get("Variant", "Standard").lower() != "standard"
    ):
        return "non-standard start"
    if headers.get("White") == "?" and headers.get("Black") == "?":
        return "headers lost"
    if game.errors:
        return "illegal move"
    if not rows:
        return "no moves"
    if played_on:
        return "played on after an automatic draw"
    return None


def extract_game(job: tuple[str, int, str]) -> dict:
    """Parse one game's PGN text into its dataset ID, rows, and move fingerprint."""
    kind, number, text = job
    game = chess.pgn.read_game(io.StringIO(text))
    rows, played_on = move_feature_rows(game)
    moves = " ".join(move.uci() for move in game.mainline_moves())
    return {
        "kind": kind,
        "number": number,
        "game_id": (
            f'{game.headers.get("White")} vs. {game.headers.get("Black")} #{number} {kind}'
        ),
        "rows": rows,
        "fingerprint": hashlib.sha256(moves.encode()).digest(),
        "skip": skip_reason(game, rows, played_on),
    }


def read_game_texts(kind: str, path: Path):
    """Yield ``(kind, game number, PGN text)``; parsing is left to the workers.

    A game with no blank line after it makes python-chess swallow the next
    game's headers when it reads the PGN as a stream, as the simulator and
    ``add_engine_features.py`` do. Dropping them here keeps every ID the same.
    """
    number, lines, headers_lost = 0, [], False
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("[Event ") and lines:
                number += 1
                yield kind, number, "".join(lines)
                headers_lost = bool(lines[-1].strip())
                lines = []
            if headers_lost and line.startswith("["):
                continue
            headers_lost = False
            lines.append(line)
    if lines:
        yield kind, number + 1, "".join(lines)


def existing_games(dataframe: pd.DataFrame) -> dict[str, dict[int, tuple[str, pd.DataFrame]]]:
    """Map each source to {game number: (game ID, that game's feature rows)}."""
    games = {kind: {} for kind in SOURCES}
    for game_id, group in dataframe.groupby("GameID", sort=False):
        match = GAME_ID_PATTERN.search(game_id)
        if not match:
            raise ValueError(f"game ID without a source number: {game_id}")
        games[match.group(2)][int(match.group(1))] = (game_id, group[MOVE_FEATURES])
    return games


def mismatch(result: dict, expected_id: str, expected: pd.DataFrame) -> str | None:
    """Explain how a recomputed game differs from its dataset rows, if it does."""
    if result["game_id"] != expected_id:
        return f'ID is {result["game_id"]!r}'
    if len(result["rows"]) != len(expected):
        return f'{len(result["rows"])} moves, dataset has {len(expected)}'
    for actual, wanted in zip(result["rows"], expected.itertuples(index=False), strict=True):
        if actual != tuple(wanted):
            return f"computed {actual}, dataset has {tuple(wanted)}"
    return None


def process_source(kind, existing, wanted, seen, pool) -> tuple[list[dict], int, list[str]]:
    """Check this source's existing games, then collect ``wanted`` new ones.

    Returns the new games, how many existing games were checked, and mismatches.
    """
    last = max(existing, default=0)
    added, checked, problems, skipped = [], 0, [], Counter()

    def jobs():
        for job in read_game_texts(kind, SOURCES[kind]):
            number = job[1]
            if number > last and wanted == 0:
                return
            # Games before the first captured one were never in the dataset.
            if number > last or number in existing:
                yield job

    # Batches bound the read-ahead; imap alone would queue the whole PGN.
    source, batch_size = jobs(), 2000
    while len(added) < wanted or checked < len(existing):
        batch = [job for _, job in zip(range(batch_size), source)]
        if not batch:
            break
        for result in pool.imap(extract_game, batch, chunksize=20):
            number = result["number"]
            if number in existing:
                checked += 1
                problem = mismatch(result, *existing[number])
                if problem:
                    problems.append(f"{existing[number][0]}: {problem}")
                seen.add(result["fingerprint"])
                continue
            if len(added) >= wanted:
                break
            reason = result["skip"]
            if reason is None and result["fingerprint"] in seen:
                reason = "duplicate moves"
            if reason:
                skipped[reason] += 1
                continue
            seen.add(result["fingerprint"])
            added.append(result)
    print(
        f"{kind}: {checked - len(problems)} of {len(existing)} existing games reproduced "
        f"exactly; {len(added)} new games"
        + (f" (#{added[0]['number']} to #{added[-1]['number']})" if added else "")
        + (f"; skipped {dict(skipped)}" if skipped else ""),
        flush=True,
    )
    return added, checked, problems


def new_rows(games: list[dict], columns: list[str]) -> pd.DataFrame:
    """Dataset rows for new games, with engine columns zero until they are filled."""
    frame = pd.DataFrame(
        [row for game in games for row in game["rows"]], columns=MOVE_FEATURES
    )
    frame["GameID"] = [game["game_id"] for game in games for _ in game["rows"]]
    frame["game_id"] = frame["GameID"]
    frame["Cheating"] = [LABELS[game["kind"]] for game in games for _ in game["rows"]]
    return frame.reindex(columns=columns, fill_value=0)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--human", type=int, default=0, help="human games to add")
    parser.add_argument("--ai", type=int, default=0, help="AI games to add")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    wanted = {"Clean": args.human, "Cheating": args.ai}
    if args.verify_only:
        wanted = dict.fromkeys(wanted, 0)
    elif not any(wanted.values()):
        parser.error("give --human and/or --ai, or --verify-only")

    # add_engine_features.py rebuilds DATASET from this file, so games go here.
    target = BACKUP if BACKUP.exists() else DATASET
    dataframe = pd.read_csv(target)
    existing = existing_games(dataframe)
    seen: set[bytes] = set()
    added, problems = [], []
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        for kind in SOURCES:
            games, checked, found = process_source(
                kind, existing[kind], wanted[kind], seen, pool
            )
            if checked != len(existing[kind]):
                found.append(f"{kind}: {len(existing[kind]) - checked} games not found in PGN")
            added += games
            problems += found
    if problems:
        print("\n".join(problems[:20]), file=sys.stderr)
        sys.exit(f"{len(problems)} mismatches with the existing dataset; nothing written")
    if not added:
        return

    frame = pd.concat([dataframe, new_rows(added, dataframe.columns.tolist())])
    # Write beside the target, then swap, so an interrupted run cannot truncate it.
    temporary = target.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, target)
    print(f"wrote {frame['GameID'].nunique()} games, {len(frame)} moves to {target.name}")
    print("Run add_engine_features.py next to fill the engine columns.")


if __name__ == "__main__":
    main()
