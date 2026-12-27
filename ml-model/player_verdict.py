"""Judge any player from a PGN: does their play look like engine help?

Two models work one after the other:

1. the **per-side game models** score this player's half of every game;
2. the **player model** weighs those games together (``player_model.py``).

Features come from the same functions that built the training data, so a game
means the same here as it did there. The games are also chosen like the training
histories: the latest 50, no variants and no bullet.

The answer is evidence, not proof. How often it is right and wrong is in
``experiments/player_verdict.md``.

Usage (from ml-model/), needs Stockfish:
    ../.venv/bin/python player_verdict.py --pgn games.pgn --player NAME
    ../.venv/bin/python player_verdict.py --lichess NAME_OR_PROFILE_URL
"""

import argparse
import io
import json
import multiprocessing
import os
import re
import shutil
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TextIO

import chess.engine
import chess.pgn
import numpy as np
import pandas as pd
from scipy.special import logit

import add_engine_features
from add_games import MOVE_FEATURES, move_feature_rows, skip_reason
from nnue_side_scores import score_sides
from player_dataset import CLOCK_COLUMNS, clock_rows
from player_history import MIN_OWN_MOVES
from player_model import MIN_SCORED_GAMES, PlayerModel, load_frozen
from side_examples import CONTEXT, OUTCOME, SideExamples
from side_features import QUALITIES, ExpectedPlay, residuals
from side_moves import side_moves
from thinking_time import TimeModel
from train_side_xgboost import SideXGBoost


MODELS = Path(__file__).with_name("models")
VERDICT_DIRECTORY = MODELS / "player_verdict"
MAX_GAMES = 50
TOP_GAMES = 5
# Lichess's own rule: expected seconds per player, assuming 40 moves.
FASTEST_BLITZ = 180

STRONG = "strong_signs"
SINGLE_GAME = "one_game_decides"
NO_SIGNS = "no_strong_signs"
NOT_ENOUGH = "not_enough_games"
OUTSIDE = "outside_tested_range"
HEADLINES = {
    STRONG: "Strong signs of engine help",
    SINGLE_GAME: "Some signs of engine help, but one game decides it",
    NO_SIGNS: "No strong signs of engine help",
    NOT_ENOUGH: "Not enough games to judge",
    OUTSIDE: "This check cannot judge play like this",
}


class PlayerNotInGames(ValueError):
    """The PGN has games, but none that this player played."""


@dataclass
class ChosenGame:
    """One game of the player, before the engine has looked at it."""

    white: bool
    opponent: str
    rating: float
    date: str
    link: str
    result: str
    initial: int
    moves: list[str]
    rows: list[tuple]
    clocks: list[tuple]


@dataclass
class Verdict:
    player: str
    answer: str
    headline: str
    scored_games: int
    needed_games: int
    score: float | None = None
    cutoff: float | None = None
    # How many of the ordinary players in the training data score at least this.
    ordinary_players_above: int | None = None
    ordinary_players: int | None = None
    # Without clocks or ratings the models see less and miss more.
    clocked_games: int | None = None
    rated_games: int | None = None
    skipped: dict[str, int] = field(default_factory=dict)
    games: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# Step 1: pick this player's games.

def time_control(value: str | None) -> tuple[int, int] | None:
    """``(initial, increment)`` in seconds; None for anything but Fischer clocks."""
    found = re.fullmatch(r"(\d+)(?:\+(\d+))?", value or "")
    return (int(found[1]), int(found[2] or 0)) if found else None


def rating_of(value: str | None) -> float:
    return float(value) if value and value.isdigit() and int(value) > 0 else np.nan


def pgn_clocks(game: chess.pgn.Game) -> list[int]:
    """Clocks in centiseconds; empty when any move has none."""
    clocks = [node.clock() for node in game.mainline()]
    return [] if None in clocks else [round(clock * 100) for clock in clocks]


def link_of(headers) -> str:
    """Only a plain web address: the PGN is the user's, and this becomes a link."""
    for name in ("Link", "Site"):
        if re.fullmatch(r"https://[\w./-]+", headers.get(name, "")):
            return headers[name]
    return ""


def read_game(game: chess.pgn.Game, player: str) -> ChosenGame | str | None:
    """The player's side of this game, why it cannot count, or None if not theirs."""
    headers = game.headers
    names = [headers.get(color, "?").strip().lower() for color in ("White", "Black")]
    if player not in names:
        return None
    if names[0] == names[1]:
        return "same name on both sides"
    rows, played_on = move_feature_rows(game)
    problem = skip_reason(game, rows, played_on)
    if problem:
        return problem
    control = time_control(headers.get("TimeControl"))
    if control and control[0] + 40 * control[1] < FASTEST_BLITZ:
        return "bullet"
    initial, increment = control or (0, 0)
    clocks = pgn_clocks(game) if control else []
    white = names[0] == player
    return ChosenGame(
        white=white,
        opponent=headers.get("Black" if white else "White", "?"),
        rating=rating_of(headers.get("WhiteElo" if white else "BlackElo")),
        date=f"{headers.get('UTCDate') or headers.get('Date', '')} "
             f"{headers.get('UTCTime', '')}".strip(),
        link=link_of(headers),
        result=headers.get("Result", "*"),
        initial=initial,
        moves=[move.uci() for move in game.mainline_moves()],
        rows=rows,
        clocks=clock_rows(clocks, len(rows), initial * 100, increment * 100),
    )


class _QuietBuilder(chess.pgn.GameBuilder):
    """Collects parse errors in the game instead of logging each one."""

    def handle_error(self, error: Exception) -> None:
        self.game.errors.append(error)


def choose_games(stream: TextIO, player: str) -> tuple[list[ChosenGame], Counter]:
    """The player's latest usable games, and why the others were left out."""
    name, chosen, skipped, seen = player.strip().lower(), [], Counter(), set()
    while (game := chess.pgn.read_game(stream, Visitor=_QuietBuilder)) is not None:
        found = read_game(game, name)
        if isinstance(found, str):
            skipped[found] += 1
        elif found is not None:
            if tuple(found.moves) in seen:
                skipped["duplicate moves"] += 1
                continue
            seen.add(tuple(found.moves))
            chosen.append(found)
    if not chosen and not skipped:
        raise PlayerNotInGames(f"{player} did not play in any of these games")
    # The sort is stable, so undated games keep the order of the file.
    chosen.sort(key=lambda game: game.date, reverse=True)
    if len(chosen) > MAX_GAMES:
        skipped[f"older than the latest {MAX_GAMES}"] = len(chosen) - MAX_GAMES
    return chosen[:MAX_GAMES], skipped


# Step 2: Stockfish, then the same columns as the training data.

def analyse_alone(job: tuple[str, list[str]]) -> tuple[str, list[dict]]:
    """One game, with an engine that remembers nothing of the games before it.

    A search this short is swayed by what is left in the engine's hash table, so
    without this the same player got another score on every run. python-chess
    sends ``ucinewgame``, which empties the table, when ``game`` changes.
    """
    add_engine_features._engine.analyse(chess.Board(), chess.engine.Limit(nodes=1), game=job[0])
    return add_engine_features.analyse_game(job)


def analyse(games: list[ChosenGame], stockfish: str, workers: int,
            progress: Callable[[int, int], None]) -> list[list[dict]]:
    jobs = [(str(number), game.moves) for number, game in enumerate(games)]
    results: list = [None] * len(games)
    with multiprocessing.get_context("spawn").Pool(
        min(workers, len(games)), initializer=add_engine_features._start_engine,
        initargs=(stockfish,),
    ) as pool:
        for done, (number, rows) in enumerate(
            pool.imap_unordered(analyse_alone, jobs), start=1
        ):
            results[int(number)] = rows
            progress(done, len(games))
    return results


def lay_out(games: list[ChosenGame], engine: list[list[dict]]):
    """``(sides, moves)`` as ``side_moves.load_sides`` returns them."""
    ids = [str(number) for number in range(len(games))]
    sides = pd.DataFrame({
        "id": ids, "white": [game.white for game in games], "player": "",
        "rating": [game.rating for game in games],
    })
    table = pd.DataFrame({"id": ids, "initial": [game.initial for game in games]})
    parts = []
    for number, (game, rows) in enumerate(zip(games, engine, strict=True)):
        parts.append(pd.concat([
            pd.DataFrame(game.rows, columns=MOVE_FEATURES),
            pd.DataFrame(game.clocks, columns=CLOCK_COLUMNS),
            pd.DataFrame(rows),
        ], axis=1).assign(id=str(number), gap=-1, gap_best_match=-1))
    moves = side_moves(sides, table, pd.concat(parts, ignore_index=True))
    counts = np.bincount(moves["side"], minlength=len(sides))
    return sides.assign(moves=counts, enough=counts >= MIN_OWN_MOVES), moves


# Step 3: both models.

def side_scores(examples: SideExamples) -> pd.DataFrame:
    """Log odds of both models.

    The models come from the frozen folder: the player model only fits the
    scores of the versions it was trained with.
    """
    found = {
        "side_xgboost": SideXGBoost.load(VERDICT_DIRECTORY).score(examples),
        "side_nnue": score_sides(examples, VERDICT_DIRECTORY),
    }
    return pd.DataFrame({
        name: logit(np.clip(score.astype("float64"), 1e-7, 1 - 1e-7))
        for name, score in found.items()
    })


def usual_score(ratings: np.ndarray, knots: list[float], usual: list[float]) -> np.ndarray:
    """What an ok player of this rating scores. Without a rating, the highest usual
    score of any rating: an unknown player may be strong, and gets the benefit of it."""
    ratings = np.asarray(ratings, dtype=float)
    return np.where(np.isnan(ratings), max(usual), np.interp(ratings, knots, usual))


def against_usual(moves: pd.DataFrame, sides: int, expected: ExpectedPlay) -> np.ndarray:
    """How much better than usual each side's average move is, in quality bands.

    Not a model input. It tells whether a player is one the check was tested on:
    the game models learned "unlike normal play", so far *worse* play than they
    ever saw, even random moves, would score high too.
    """
    better = -residuals(expected, moves) @ np.arange(QUALITIES)
    side = moves["side"].to_numpy()
    counts = np.maximum(np.bincount(side, minlength=sides), 1)
    return np.bincount(side, better, minlength=sides) / counts


def game_inputs(sides: pd.DataFrame, moves: pd.DataFrame, times: TimeModel,
                stored: dict) -> pd.DataFrame:
    """One row per side with enough moves, with everything the player model reads."""
    examples = SideExamples(sides, moves[["side", *CONTEXT, *OUTCOME]])
    kept = np.flatnonzero(sides["enough"])
    scores = side_scores(examples.subset(kept)).set_index(kept)
    for name, usual in stored["usual_by_rating"].items():
        scores[f"{name}_by_rating"] = scores[name] - usual_score(
            sides["rating"].to_numpy()[kept], stored["rating_knots"], usual)
    clocked = bool((moves["time_spent"] >= 0).any())
    spread = times.spread(moves, len(sides)) if clocked else np.full(len(sides), np.nan)
    play = against_usual(
        moves, len(sides), ExpectedPlay.load(VERDICT_DIRECTORY / "side_xgboost_expected.json"))
    return sides.assign(time_spread=spread, against_usual=play).loc[kept].join(scores)


# Step 4: the answer.

def decide(player: str, inputs: pd.DataFrame, games: list[ChosenGame], skipped: Counter,
           model: PlayerModel, stored: dict) -> Verdict:
    """``inputs`` is indexed by the place of each game in ``games``."""
    count = len(inputs)
    verdict = Verdict(player, NOT_ENOUGH, HEADLINES[NOT_ENOUGH], count, MIN_SCORED_GAMES,
                      skipped=dict(skipped))
    if count < MIN_SCORED_GAMES:
        return verdict
    if inputs["against_usual"].mean() < stored["lowest_against_usual"]:
        verdict.answer, verdict.headline = OUTSIDE, HEADLINES[OUTSIDE]
        return verdict
    inputs, ok_scores = inputs.assign(player=player), stored["ok_scores"]
    score = float(model.scores(inputs).iloc[0])
    if score <= model.cutoff:
        verdict.answer = NO_SIGNS
    elif float(model.scores_without_best(inputs).iloc[0]) > model.cutoff:
        verdict.answer = STRONG
    else:
        verdict.answer = SINGLE_GAME
    verdict.headline = HEADLINES[verdict.answer]
    verdict.score, verdict.cutoff = round(score, 3), round(model.cutoff, 3)
    verdict.ordinary_players = len(ok_scores)
    verdict.ordinary_players_above = int((np.asarray(ok_scores) >= score).sum())
    verdict.clocked_games = int(inputs["time_spread"].notna().sum())
    verdict.rated_games = int(inputs["rating"].notna().sum())
    top = model.contributions(inputs).nlargest(TOP_GAMES)
    for place, part in top[top > 0].items():
        game = games[place]
        verdict.games.append({
            "opponent": game.opponent, "color": "white" if game.white else "black",
            "date": game.date.split(" ")[0], "result": game.result, "link": game.link,
            "contribution": round(float(part), 3), "moves": int(inputs.loc[place, "moves"]),
        })
    return verdict


def check_installation() -> None:
    """Fail early and clearly when a model file or Stockfish is missing."""
    load_frozen(VERDICT_DIRECTORY)
    missing = [name for name in ("side_xgboost.json", "side_xgboost_expected.json", "side_nnue.pt")
               if not (VERDICT_DIRECTORY / name).exists()]
    if missing:
        raise FileNotFoundError(f"{VERDICT_DIRECTORY} lacks {', '.join(missing)}")
    if find_stockfish() is None:
        raise FileNotFoundError("Stockfish is not installed; set STOCKFISH_PATH or install it")


def find_stockfish() -> str | None:
    """As the Go extractor does: STOCKFISH_PATH first, then PATH."""
    return os.environ.get("STOCKFISH_PATH") or shutil.which("stockfish")


def judge_player(stream: TextIO, player: str, *, stockfish: str | None = None,
                 workers: int | None = None,
                 progress: Callable[[int, int], None] = lambda done, total: None) -> Verdict:
    """The whole path, from a PGN to the verdict."""
    model, times, stored = load_frozen(VERDICT_DIRECTORY)
    games, skipped = choose_games(stream, player)
    # Too few games cannot be judged, so Stockfish need not run for them.
    if len(games) < MIN_SCORED_GAMES:
        return decide(player, pd.DataFrame(index=range(len(games))), games, skipped, model, stored)
    engine = analyse(games, stockfish or find_stockfish() or "stockfish",
                     workers or max(1, (os.cpu_count() or 2) - 1), progress)
    sides, moves = lay_out(games, engine)
    short = int((~sides["enough"]).sum())
    if short:
        skipped["too short to judge"] += short
    if sides["enough"].sum() < MIN_SCORED_GAMES:
        return decide(player, sides[sides["enough"]], games, skipped, model, stored)
    inputs = game_inputs(sides, moves, times, stored)
    return decide(player, inputs, games, skipped, model, stored)


def describe(verdict: Verdict) -> str:
    lines = [f"{verdict.player}: {verdict.headline} ({verdict.scored_games} games counted)"]
    if verdict.score is not None:
        lines.append(
            f"Score {verdict.score:.2f}, cutoff {verdict.cutoff:.2f}. "
            f"{verdict.ordinary_players_above} of {verdict.ordinary_players} ordinary players "
            "score this high or higher.")
        lines.append("Games that raise the score most:")
        lines += [f"  {game['date']}  {game['color']} against {game['opponent']}  "
                  f"{game['contribution']:+.3f}  {game['link']}" for game in verdict.games]
    if verdict.skipped:
        lines.append("Left out: " + ", ".join(
            f"{count} {reason}" for reason, count in verdict.skipped.items()))
    lines.append("This is evidence to look into, not proof.")
    return "\n".join(lines)


def open_lichess(raw_player: str) -> tuple[str, TextIO]:
    """The player's name and a PGN of their latest rated games."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from webapp.lichess import LichessClient, player_history_ref

    ref = player_history_ref(raw_player)
    with LichessClient(os.environ.get("LICHESS_API_TOKEN", "")).open_player_games(ref) as body:
        return ref.username, io.StringIO(body.read().decode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pgn", type=Path)
    source.add_argument("--lichess", metavar="NAME_OR_URL")
    parser.add_argument("--player", help="the name in the PGN; needed with --pgn")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.pgn and not args.player:
        parser.error("--pgn needs --player")
    if args.pgn:
        player, stream = args.player, args.pgn.open(encoding="utf-8", errors="replace")
    else:
        player, stream = open_lichess(args.lichess)

    def progress(done: int, total: int) -> None:
        print(f"\r{done}/{total} games analysed", end="", file=sys.stderr, flush=True)

    with stream:
        verdict = judge_player(stream, player, progress=progress)
    print(file=sys.stderr)
    print(json.dumps(verdict.to_dict(), indent=2) if args.json else describe(verdict))


if __name__ == "__main__":
    main()
