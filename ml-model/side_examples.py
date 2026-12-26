"""Training and test examples for the per-side game models: one per side, not per game.

Four sources, and why each is here:

* **dataset engine sides**: both sides of the TCEC games in ``chess_dataset.csv``;
* **dataset human sides**: both sides of its Lichess games;
* **bot games**: the bot's side is an engine, the opponent's side is a person.
  Both labels come from the *same game*, so nothing about the game (length,
  time control, opening) can separate them. These are paired negatives;
* **ok players' sides**: ordinary games from the player histories.

Marked players are never used: a mark is about a player, not about a game.

Splits, all enforced here so that no trainer can forget them:

* the game models' held-out dataset games stay held out (``held_out``);
* everything else has a fold: one per matched player trio, one per bot;
* ``training_rows`` also drops every example of a person who is in the fold
  under test, because one person can meet several bots;
* games with a locked player, and history games that are also in the dataset,
  are left out completely.
"""

import hashlib
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from player_dataset import DATA_DIRECTORY, load_game_table, load_moves
from player_history import MIN_OWN_MOVES, split_player_names
from side_moves import (
    BOT_GAME_TABLE_PATH,
    BOT_MOVES_PATH,
    PLAYERS_PATH,
    bot_sides,
    history_sides,
    side_moves,
)
from training_data import group_train_test_indices


DATASET_PATH = Path(__file__).with_name("chess_dataset.csv")
SIMULATION_PATH = DATA_DIRECTORY / "side_simulation.csv"
FOLDS = 5
# Weaker bots are mostly built to play badly, so they do not show engine play.
STRONG_BOT = 2400
SHARES = (1.0, 0.6, 0.3)
# Known before the move. No rating, clock, game length or final result.
CONTEXT = ["move_number", "lead", "legal_moves", "major_pieces", "minor_pieces",
           "opponent_loss", "opponent_capture"]
OUTCOME = ["centipawn_loss", "best_move_match"]
SIDE_COLUMNS = ["source", "id", "white", "person", "group", "kind", "rating", "edge", "fold",
                "held_out"]
# Columns of ``side_moves`` that the dataset does not have and these models do not use.
UNUSED_COLUMNS = {"gap": -1, "gap_best_match": -1, "clock_before": -1, "time_spent": -1}
# How much each kind of side counts in training; each class sums to one. The bot
# games are only 1-4% of their class, so they are weighted up to 10%. Chosen from
# 0, 10, 25 and 50% on out-of-fold sides: more catches more bots, but by learning
# how favourites play, and it loses engine games and simulated help.
KIND_WEIGHTS = {"engine": 0.9, "bot": 0.1, "human": 0.45, "ok": 0.45, "opponent": 0.1}
# "helped" only exists in ``side_more_examples.py``: people's sides with simulated help.
ENGINE_KINDS = ("engine", "bot", "helped")


@dataclass
class SideExamples:
    """``sides`` has a 0..n-1 index; ``moves["side"]`` points into it, sorted."""

    sides: pd.DataFrame
    moves: pd.DataFrame

    def subset(self, rows: np.ndarray) -> "SideExamples":
        """The sides in the sorted array ``rows``, renumbered from zero."""
        place = np.full(len(self.sides), -1)
        place[rows] = np.arange(len(rows))
        side = place[self.moves["side"].to_numpy()]
        moves = self.moves[side >= 0].assign(side=side[side >= 0])
        return SideExamples(
            self.sides.iloc[rows].reset_index(drop=True), moves.reset_index(drop=True)
        )

    @property
    def labels(self) -> np.ndarray:
        return self.sides["kind"].isin(ENGINE_KINDS).to_numpy().astype("float32")


def stable_fold(name: str) -> int:
    """The same folds as ``evaluate_side_model.py``, so the two can be compared."""
    return zlib.crc32(f"f{name}".encode()) % FOLDS


def fingerprints(lengths, moves: pd.DataFrame) -> np.ndarray:
    """One hash per game from columns that do not depend on the engine's search."""
    values = moves[["complexity_score", "material_balance"]].to_numpy("int32")
    ends = np.cumsum(lengths)
    return np.array([
        hashlib.md5(values[end - length:end].tobytes()).hexdigest()
        for end, length in zip(ends, lengths, strict=True)
    ])


def dataset_sides(games: pd.DataFrame, trios: dict[str, str], locked: set[str]) -> pd.DataFrame:
    """Two sides per dataset game. ``games`` has ``id``, ``engine`` and ``held_out``.

    A game of a selected player follows that player's trio into its fold.
    Both sides of a game always share fold and ``held_out``.
    """
    names = split_player_names(games["id"]).apply(lambda column: column.str.lower())
    human = ~games["engine"].to_numpy(dtype=bool)
    is_locked = human & (names["white"].isin(locked) | names["black"].isin(locked)).to_numpy()
    trio = names["white"].map(trios).fillna(names["black"].map(trios))
    group = trio.where(human & trio.notna(), games["id"]).astype(str)
    shared = {
        "source": "dataset", "id": games["id"], "group": group,
        "kind": np.where(human, "human", "engine"), "rating": np.nan,
        "fold": group.map(stable_fold), "held_out": games["held_out"],
    }
    both = pd.concat([
        pd.DataFrame(shared | {"white": white, "person": names[color], "edge": np.nan})
        for white, color in ((True, "white"), (False, "black"))
    ])
    return both[~np.concatenate([is_locked, is_locked])][SIDE_COLUMNS]


def usable(sides: pd.DataFrame, moves: pd.DataFrame) -> SideExamples:
    """Drop sides with too few moves to judge."""
    examples = SideExamples(
        sides.reset_index(drop=True), moves[["side"] + CONTEXT + OUTCOME]
    )
    counts = np.bincount(moves["side"], minlength=len(sides))
    return examples.subset(np.flatnonzero(counts >= MIN_OWN_MOVES))


def load_dataset(locked: set[str], trios: dict[str, str]) -> tuple[SideExamples, set[str]]:
    """The dataset's sides, and the fingerprints of all its games."""
    moves = pd.read_csv(DATASET_PATH).drop(columns="game_id").rename(columns={"GameID": "id"})
    codes, ids = pd.factorize(moves["id"])
    if (np.diff(codes) < 0).any() or (np.diff(moves["move_number"]) != 1)[np.diff(codes) == 0].any():
        raise ValueError("the dataset must hold each game's moves together and in order")
    lengths = np.bincount(codes)
    names = pd.Series(ids, dtype="string")
    held_out = np.zeros(len(ids), dtype=bool)
    # The split of train_xgboost.py and train_nnue.py: same function, IDs and seed.
    held_out[group_train_test_indices(names, names, names)[1]] = True
    starts = np.cumsum(lengths) - lengths
    games = pd.DataFrame({
        "id": ids, "engine": moves["Cheating"].to_numpy()[starts] == 1, "held_out": held_out,
    })
    sides = dataset_sides(games, trios, locked).reset_index(drop=True)
    table = pd.DataFrame({"id": ids, "initial": 0})
    own = side_moves(sides, table, moves.assign(**UNUSED_COLUMNS))
    return usable(sides, own), set(fingerprints(lengths, moves))


def load_history(known: set[str]) -> SideExamples:
    """Ok development players' sides, without games that are in the dataset."""
    sides = history_sides()
    sides = sides[sides["kind"] == "ok"]
    table = load_game_table()
    moves = load_moves(table)
    repeated = table["id"][np.isin(fingerprints(table["plies"], moves), list(known))]
    sides = sides[~sides["id"].isin(repeated)].reset_index(drop=True)
    wanted = table["id"].isin(sides["id"]).to_numpy()
    moves = moves[np.repeat(wanted, table["plies"])]
    own = side_moves(sides, table[wanted].reset_index(drop=True), moves)
    return usable(sides.assign(source="history", person=sides["player"], held_out=False,
                               fold=sides["group"].map(stable_fold))[SIDE_COLUMNS], own)


def load_bots() -> SideExamples:
    sides = bot_sides().reset_index(drop=True)
    table = load_game_table(BOT_GAME_TABLE_PATH)
    own = side_moves(sides, table, load_moves(table, BOT_MOVES_PATH))
    return usable(sides.assign(source="bot", person=sides["player"], held_out=False,
                               fold=sides["group"].map(stable_fold))[SIDE_COLUMNS], own)


def combine(parts: list[SideExamples]) -> SideExamples:
    offsets = np.cumsum([0] + [len(part.sides) for part in parts[:-1]])
    return SideExamples(
        pd.concat([part.sides for part in parts], ignore_index=True),
        pd.concat([part.moves.assign(side=part.moves["side"] + offset)
                   for part, offset in zip(parts, offsets, strict=True)], ignore_index=True),
    )


def load_examples() -> SideExamples:
    players = pd.read_csv(PLAYERS_PATH, keep_default_na=False)
    locked = set(players.loc[players["split"] == "locked", "player"])
    development = players[players["split"] == "development"]
    trios = dict(zip(development["player"], development["pair"].astype(str), strict=True))
    dataset, known = load_dataset(locked, trios)
    return combine([dataset, load_history(known), load_bots()])


def training_rows(sides: pd.DataFrame, fold: int | None) -> np.ndarray:
    """Rows that may train the models for ``fold``; None means the final models."""
    allowed = ~sides["held_out"] & ~((sides["kind"] == "bot") & (sides["rating"] < STRONG_BOT))
    if fold is not None:
        tested = sides[(sides["fold"] == fold) & (sides["source"] != "dataset")]
        same_person = sides["person"].isin(tested["person"])
        # Drop the whole game, so its two sides are never on different sides of a split.
        same_game = sides["id"].isin(sides.loc[same_person & (sides["fold"] != fold), "id"])
        allowed &= (sides["fold"] != fold) & ~same_game
    return np.flatnonzero(allowed)


def training_weights(sides: pd.DataFrame, shares: dict | None = None) -> np.ndarray:
    """Weights averaging one: fixed shares per kind, and no bot counts too much.

    ``shares`` replaces ``KIND_WEIGHTS``. Each class still sums to one half.

    Inside the bot games a bot counts by the square root of its number of
    games, as in ``side_model.fit_engine``; its opponents get the same weight.
    """
    shares = shares or KIND_WEIGHTS
    unknown = set(sides["kind"]) - set(shares)
    if unknown:
        raise ValueError(f"no training weight for {sorted(unknown)}")
    weights = np.ones(len(sides))
    from_bots = sides["kind"].isin(["bot", "opponent"]).to_numpy()
    counts = sides[from_bots].groupby(["kind", "group"])["id"].transform("size")
    weights[from_bots] = counts.to_numpy() ** -0.5
    present = [kind for kind in shares if (sides["kind"] == kind).any()]
    for engines in (True, False):
        kinds = [kind for kind in present if (kind in ENGINE_KINDS) == engines]
        total = sum(shares[kind] for kind in kinds)
        for kind in kinds:
            rows = (sides["kind"] == kind).to_numpy()
            weights[rows] *= shares[kind] / total / weights[rows].sum()
    return weights * len(sides) / weights.sum()


def assisted(examples: SideExamples, swaps: pd.DataFrame, share: float) -> SideExamples:
    """The simulated sides of ``evaluate_side_model.py``: some moves are a bot's.

    Used for testing only. A model trained on this simulation could learn how
    the simulation is made instead of what engine play looks like.
    """
    history = examples.subset(np.flatnonzero(examples.sides["source"] == "history"))
    keys = pd.DataFrame({
        "id": history.sides["id"].to_numpy()[history.moves["side"]],
        "move_number": history.moves["move_number"].to_numpy().astype(int),
    })
    found = swaps.set_index(["id", "move_number"]).reindex(pd.MultiIndex.from_frame(keys))
    helped = (found["draw"] < share).to_numpy()
    moves = history.moves.copy()
    for name in OUTCOME:
        moves[name] = np.where(helped, found[name], moves[name]).astype("float32")
    swapped = SideExamples(history.sides, moves)
    in_simulation = np.unique(moves["side"][found["draw"].notna().to_numpy()])
    return swapped.subset(in_simulation)
