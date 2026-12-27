"""Lay out one side of one game as moves with their context: step 2's input.

A move alone says little: a 0-centipawn loss is routine when recapturing and
remarkable when only one move holds. So each move gets two groups of columns:

* **context**: what was known before the move (the position, the phase, how far
  ahead the best move is, the player's rating). It sets what play is expected.
* **outcome**: how good the chosen move was.

Everything is seen from the mover's side, and context never includes anything
that the move itself changed. That separation is what lets ``side_model.py``
ask "how good was this move *for this position and rating*?" without learning
that bots simply meet other opponents than people do.

This module also enforces the data rules, so no caller can forget them: only
development players, no game between a locked and a development player, and no
bot game whose human is a locked player.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from player_dataset import (
    DATA_DIRECTORY,
    PLAYER_GAMES_PATH,
    load_game_table,
    load_moves,
)
from player_history import MIN_OWN_MOVES, OPENING_PLIES


PLAYERS_PATH = DATA_DIRECTORY / "players.csv"
BOT_GAME_TABLE_PATH = DATA_DIRECTORY / "bot_game_table.csv"
BOT_MOVES_PATH = DATA_DIRECTORY / "bot_moves.npz"

# Known before the move. ``base_seconds`` is the time control, not a clock.
CONTEXT = [
    "rating",
    "move_number",
    "lead",
    "gap",
    "legal_moves",
    "major_pieces",
    "minor_pieces",
    "opponent_loss",
    "opponent_capture",
    "base_seconds",
]
# Optional extra context: how long the move took, and the clock it was played on.
TIME_CONTEXT = ["clock_before", "time_spent"]
OUTCOME = ["centipawn_loss", "best_move_match", "gap_best_match"]
SIDE_COLUMNS = ["id", "white", "player", "rating", "edge", "title", "speed", "group", "kind"]


def is_locked_bot_game(table: pd.DataFrame) -> pd.Series:
    """True where the bot's human opponent is a locked player.

    ``crosses_split`` cannot be used: it also hashes the bot's own name.
    """
    human_split = table["black_split"].where(table["bot_side"] == "white", table["white_split"])
    return human_split == "locked"


def describe_sides(links: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Add each side's rating, title and speed to ``id`` and ``white``.

    ``edge`` is how far they outrate their opponent. It is for reports only.
    """
    games = table.set_index("id").loc[links["id"]]
    sides = links.reset_index(drop=True)
    white = sides["white"].to_numpy(dtype=bool)
    for name in ("rating", "title"):
        sides[name] = np.where(white, games[f"white_{name}"], games[f"black_{name}"])
    difference = (games["white_rating"] - games["black_rating"]).to_numpy()
    return sides.assign(
        speed=games["speed"].to_numpy(), edge=np.where(white, difference, -difference)
    )


def history_sides(split: str = "development") -> pd.DataFrame:
    """One row per player per game of ``split``; ``group`` is the matched trio.

    Development data leaves out games against a locked player, so no locked
    player's game is ever trained on. For the same reason the locked set keeps
    all its games: those against development names were never used either.
    """
    players = pd.read_csv(PLAYERS_PATH, keep_default_na=False)
    players = players[players["split"] == split].set_index("player")
    table = load_game_table()
    links = pd.read_csv(PLAYER_GAMES_PATH, keep_default_na=False)
    links = links[links["player"].isin(players.index)]
    if split == "development":
        links = links[links["id"].isin(table.loc[~table["crosses_split"], "id"])]
    sides = describe_sides(links, table)
    return sides.assign(
        group=sides["player"].map(players["pair"]).astype(str),
        kind=sides["player"].map(players["status"]),
    )[SIDE_COLUMNS]


def bot_sides() -> pd.DataFrame:
    """Both sides of every usable bot game; ``group`` is the bot in either case."""
    table = load_game_table(BOT_GAME_TABLE_PATH)
    table = table[~is_locked_bot_game(table)]
    bot_white = table["bot_side"] == "white"
    bots = table["white"].where(bot_white, table["black"])
    people = table["black"].where(bot_white, table["white"])
    parts = [
        pd.DataFrame({"id": table["id"], "white": bot_white, "player": bots,
                      "group": bots, "kind": "bot"}),
        pd.DataFrame({"id": table["id"], "white": ~bot_white, "player": people,
                      "group": bots, "kind": "opponent"}),
    ]
    return describe_sides(pd.concat(parts), table)[SIDE_COLUMNS]


def before_the_move(moves: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Context and outcome of every move, by both players, in game order."""
    first = (moves["move_number"] == 1).to_numpy()
    white = (moves["move_number"] % 2 == 1).to_numpy()

    def previous(name: str, steps: int, at_start: int) -> np.ndarray:
        values = np.roll(moves[name].to_numpy(), steps)
        values[(moves["move_number"] <= steps).to_numpy()] = at_start
        return values

    evaluation = previous("evaluation", 1, 0)
    game = np.cumsum(first) - 1  # The row in ``table`` of each move's game.
    frame = {
        "move_number": moves["move_number"].to_numpy(),
        "lead": np.where(white, evaluation, -evaluation),
        "gap": moves["gap"].to_numpy(),
        # Legal replies after the opponent's move: the mover's own choices.
        "legal_moves": previous("complexity_score", 1, 20),
        "major_pieces": moves["num_major_pieces"].to_numpy(),
        "minor_pieces": moves["num_minor_pieces"].to_numpy(),
        "opponent_loss": previous("centipawn_loss", 1, 0),
        "opponent_capture": previous("material_swings", 1, 0),
        "base_seconds": table["initial"].to_numpy()[game],
        **{name: moves[name].to_numpy() for name in TIME_CONTEXT + OUTCOME},
    }
    result = pd.DataFrame(frame).astype("float32")
    result["game"], result["white"] = game, white
    return result


def side_moves(sides: pd.DataFrame, table: pd.DataFrame, moves: pd.DataFrame) -> pd.DataFrame:
    """The moves that count as evidence, one block per row of ``sides``.

    Opening theory is left out, as in the player features, and so are positions
    with one legal move, where nothing was chosen. ``side`` is the row number
    in ``sides``, which must have a 0..n-1 index.
    """
    described = before_the_move(moves, table)
    described = described[
        (described["move_number"] > OPENING_PLIES) & (described["legal_moves"] > 1)
    ]
    game_number = pd.Series(np.arange(len(table)), index=table["id"])
    keys = pd.DataFrame(
        {
            "game": sides["id"].map(game_number).to_numpy(),
            "white": sides["white"].to_numpy(dtype=bool),
            "side": np.arange(len(sides)),
            "rating": sides["rating"].to_numpy(dtype="float32"),
        }
    )
    # Two players of one game may both be selected, but never for one side.
    own = keys.merge(described, on=["game", "white"], validate="one_to_many")
    return own.drop(columns=["game", "white"]).sort_values(
        ["side", "move_number"], ignore_index=True
    )


def load_sides(
    source: str, split: str = "development"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(sides, moves)`` for ``"history"`` or ``"bot"`` games.

    ``moves`` in ``sides`` counts own moves that qualify as evidence. Sides
    under ``MIN_OWN_MOVES`` stay in the table, so that nobody can mistake
    "not enough evidence" for "looked fine".
    """
    if source == "history":
        sides, table, moves_args = history_sides(split), load_game_table(), ()
    elif source == "bot":
        sides, table = bot_sides(), load_game_table(BOT_GAME_TABLE_PATH)
        moves_args = (BOT_MOVES_PATH,)
    else:
        raise ValueError(f"unknown source: {source}")
    sides = sides.reset_index(drop=True)
    all_moves = load_moves(table, *moves_args)
    wanted = table["id"].isin(sides["id"])
    all_moves = all_moves[np.repeat(wanted.to_numpy(), table["plies"])]
    moves = side_moves(sides, table[wanted].reset_index(drop=True), all_moves)
    counts = np.bincount(moves["side"], minlength=len(sides))
    return sides.assign(moves=counts, enough=counts >= MIN_OWN_MOVES), moves
