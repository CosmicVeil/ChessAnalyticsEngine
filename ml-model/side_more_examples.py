"""More examples for the per-side models, on top of ``side_examples.load_examples``.

The original examples and their folds stay exactly as they are, because they are
also the evaluation sides. Everything here is *training only*, in five kinds:

* ``people``: sides of checked, unmarked people in already analysed history
  games that the original examples do not use (mostly the players' opponents);
* ``strong``: people's games from ``data/sample.pgn`` with a 2400+ player. The
  rating only picks the games. It is not a feature;
* ``bots``: games of bots that the original examples do not have;
* ``weak_bots``: bots rated under 2400, which were left out of training so far;
* ``help``: people's sides with simulated help (``side_help_plan.py``), next to
  the same sides without it, so that the position cannot explain the label.

The leak rule is ``extra_rows``: an extra game is dropped from a fold when
*either* player is tested in it, and nobody from the held-out games is ever used.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from add_games import MOVE_FEATURES
from player_dataset import DATA_DIRECTORY, load_game_table, load_moves
from player_history import MIN_OWN_MOVES, split_player_names
from side_examples import (
    CONTEXT,
    DATASET_PATH,
    KIND_WEIGHTS,
    OUTCOME,
    SIDE_COLUMNS,
    STRONG_BOT,
    UNUSED_COLUMNS,
    SideExamples,
    combine,
    fingerprints,
    stable_fold,
    training_rows,
    training_weights,
)
from side_help_plan import TEST_TIMING, TRAINING_TIMINGS
from side_moves import PLAYERS_PATH, side_moves


LABELS_PATH = DATA_DIRECTORY / "player_labels.csv"
PGN_GAMES_PATH = DATA_DIRECTORY / "side_extra_pgn_games.jsonl"
HELP_PLAN_PATH = DATA_DIRECTORY / "side_help_plan.csv"
HELP_PATH = DATA_DIRECTORY / "side_help.jsonl"
SECOND_LIMIT = 50  # Centipawns that a helper may give up to hide the help.
ENGINE_COLUMNS = ["centipawn_loss", "evaluation", "best_move_match"]
EXTRA_COLUMNS = SIDE_COLUMNS + ["rival", "extra"]


def read_records(path: Path) -> list[dict]:
    """The records of a JSON-lines file; empty when it has not been made yet."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.endswith("\n")]


def statuses() -> pd.Series:
    """``ok``, ``marked`` or ``closed`` per player that was looked up."""
    labels = pd.read_csv(LABELS_PATH, keep_default_na=False).set_index("player")["status"]
    players = pd.read_csv(PLAYERS_PATH, keep_default_na=False).set_index("player")["status"]
    return pd.concat([players, labels[~labels.index.isin(players.index)]])


def locked_players() -> set[str]:
    players = pd.read_csv(PLAYERS_PATH, keep_default_na=False)
    return set(players.loc[players["split"] == "locked", "player"])


def both_sides(table: pd.DataFrame) -> pd.DataFrame:
    """Two rows per game, each with its ``rival``: the person or bot opposite."""
    parts = []
    for white, own, other in ((True, "white", "black"), (False, "black", "white")):
        parts.append(pd.DataFrame({
            "id": table["id"], "white": white, "person": table[own].str.lower(),
            "rival": table[other].str.lower(), "rating": table[f"{own}_rating"],
            "edge": table[f"{own}_rating"] - table[f"{other}_rating"],
            "is_bot": table[f"{own}_title"] == "BOT",
            "against_bot": table[f"{other}_title"] == "BOT",
        }))
    return pd.concat(parts, ignore_index=True)


def reserved_people(base: pd.DataFrame) -> set[str]:
    """Everyone in a held-out game, and the locked players: never in an extra."""
    held_out = base[base["held_out"] & (base["kind"] == "human")]
    names = split_player_names(held_out["id"].drop_duplicates())
    return set(pd.concat([names["white"], names["black"]]).str.lower()) | locked_players()


def unused_history_sides(base: pd.DataFrame) -> pd.DataFrame:
    """People's sides in analysed development games that ``base`` does not have."""
    table = load_game_table()
    sides = both_sides(table[~table["crosses_split"] & (table["white_split"] == "development")])
    used = pd.MultiIndex.from_frame(base.loc[base["source"] == "history", ["id", "white"]])
    fresh = ~pd.MultiIndex.from_frame(sides[["id", "white"]]).isin(used)
    return sides[fresh].reset_index(drop=True)


def pick_people(sides: pd.DataFrame, status: pd.Series) -> pd.DataFrame:
    """Only people who were looked up and are unmarked; an unknown status is not "ok"."""
    ok = (sides["person"].map(status) == "ok") & ~sides["is_bot"] & ~sides["against_bot"]
    return sides[ok].assign(kind="ok", group=sides["person"])


def pick_bot_games(sides: pd.DataFrame) -> pd.DataFrame:
    """Bot sides, and people's sides against them; ``group`` is the bot, as before."""
    picked = sides[sides["is_bot"] | sides["against_bot"]]
    return picked.assign(
        kind=np.where(picked["is_bot"], "bot", "opponent"),
        group=picked["person"].where(picked["is_bot"], picked["rival"]),
    )


def as_examples(picked: pd.DataFrame, extra: str, table: pd.DataFrame,
                moves: pd.DataFrame) -> SideExamples:
    """Lay the picked sides out as moves, exactly as the original examples are."""
    picked = picked.reset_index(drop=True)
    own = side_moves(picked, table, moves)
    sides = picked.assign(source="extra", extra=extra, held_out=False,
                          fold=picked["group"].map(stable_fold))[EXTRA_COLUMNS]
    examples = SideExamples(sides, own[["side", *CONTEXT, *OUTCOME]])
    counts = np.bincount(own["side"], minlength=len(sides))
    return examples.subset(np.flatnonzero(counts >= MIN_OWN_MOVES))


def history_moves(ids) -> tuple[pd.DataFrame, pd.DataFrame]:
    table = load_game_table()
    wanted = table["id"].isin(ids).to_numpy()
    moves = load_moves(table)[np.repeat(wanted, table["plies"])]
    return table[wanted].reset_index(drop=True), moves


def pgn_games() -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(table, moves)`` of the games that ``analyse_side_extras.py`` took from the PGN."""
    records = [record for record in read_records(PGN_GAMES_PATH) if "info" in record]
    table = pd.DataFrame([record["info"] for record in records]).assign(initial=0)
    table["plies"] = [len(record["rows"]) for record in records]
    moves = pd.DataFrame(np.concatenate([record["rows"] for record in records]),
                         columns=MOVE_FEATURES)
    for name in ENGINE_COLUMNS:
        moves[name] = np.concatenate([record[name] for record in records])
    moves.insert(0, "id", np.repeat(table["id"].to_numpy(), table["plies"]))
    return table, moves.assign(**UNUSED_COLUMNS)


def without(sides: pd.DataFrame, people: set[str], games) -> pd.DataFrame:
    """Drop games with one of ``people`` in them, on either side, and ``games``."""
    reserved = sides["person"].isin(people) | sides["rival"].isin(people)
    return sides[~reserved & ~sides["id"].isin(games)]


def known_fingerprints() -> set[str]:
    """The fingerprints of all dataset games, held out or not."""
    columns = ["GameID", "complexity_score", "material_balance"]
    moves = pd.read_csv(DATASET_PATH, usecols=columns)
    return set(fingerprints(np.bincount(pd.factorize(moves["GameID"])[0]), moves))


def repeated_games(table: pd.DataFrame, moves: pd.DataFrame, known: set[str]) -> set[str]:
    marks = fingerprints(table["plies"], moves)
    return set(table["id"][np.isin(marks, list(known))])


def swap_moves(examples: SideExamples, help_moves: pd.DataFrame) -> SideExamples:
    """Give the moves in ``help_moves`` the helper's outcome instead of the person's."""
    keys = pd.DataFrame({
        "id": examples.sides["id"].to_numpy()[examples.moves["side"]],
        "white": examples.sides["white"].to_numpy(dtype=bool)[examples.moves["side"]],
        "move_number": examples.moves["move_number"].to_numpy().astype(int),
    })
    found = help_moves.set_index(["id", "white", "move_number"])[OUTCOME].reindex(
        pd.MultiIndex.from_frame(keys))
    moves = examples.moves.copy()
    helped = found[OUTCOME[0]].notna().to_numpy()
    for name in OUTCOME:
        moves[name] = np.where(helped, found[name], moves[name]).astype("float32")
    return SideExamples(examples.sides, moves)


def load_help(timings) -> pd.DataFrame:
    """One row per helped move of these timings, with the helper's outcome."""
    rows = [
        (record["id"], record["white"], record["timing"], record["helper"], *move)
        for record in read_records(HELP_PATH) if record["timing"] in timings
        for move in record["moves"]
    ]
    columns = ["id", "white", "timing", "helper", "move_number", *OUTCOME]
    return hide_sensibly(pd.DataFrame(rows, columns=columns))


def hide_sensibly(help_moves: pd.DataFrame) -> pd.DataFrame:
    """Nobody hides help by blundering: a costly second-best move becomes the best one.

    Where only one move is good, the second-best loses the game. Taken as it is,
    this helper lost 99 centipawns a move against the people's own 54, and would
    have taught the models that bad moves are engine moves.
    """
    costly = (help_moves["helper"] == "second") & (help_moves["centipawn_loss"] >= SECOND_LIMIT)
    return help_moves.assign(
        centipawn_loss=help_moves["centipawn_loss"].mask(costly, 0),
        best_move_match=help_moves["best_move_match"].mask(costly, 1),
    )


def extra_rows(extra: SideExamples, base: pd.DataFrame, folds) -> np.ndarray:
    """Rows of ``extra`` that may train a model that is tested on ``folds`` of ``base``.

    A game is dropped when either player is tested, so neither a tested person
    nor the other side of a tested game is ever trained on.
    """
    tested = base[base["fold"].isin(folds) & (base["source"] != "dataset")]
    people = set(tested["person"])
    sides = extra.sides
    leaks = (sides["person"].isin(people) | sides["rival"].isin(people)
             | sides["id"].isin(tested["id"]))
    return np.flatnonzero(~leaks)


def base_rows(base: pd.DataFrame, folds, weak_bots: bool = False) -> np.ndarray:
    """``training_rows`` for one or more tested folds, optionally with weak bots."""
    sides = base.assign(rating=base["rating"].clip(lower=STRONG_BOT)) if weak_bots else base
    rows = training_rows(sides, None)
    for fold in folds:
        rows = np.intersect1d(rows, training_rows(sides, fold))
    return rows


def help_test(base: SideExamples) -> SideExamples:
    """The held-out kind of simulated help, on the sides of the existing simulation test.

    Models that saw ``burst`` and ``losing`` help are tested on this, so it asks
    whether they learned engine play or only how our training help is made.
    """
    help_moves = load_help([TEST_TIMING])
    wanted = pd.MultiIndex.from_frame(help_moves[["id", "white"]])
    sides = base.sides
    rows = (sides["source"] == "history") & pd.MultiIndex.from_frame(
        sides[["id", "white"]]).isin(wanted)
    return swap_moves(base.subset(np.flatnonzero(rows)), help_moves)


def load_people(base: pd.DataFrame, reserved: set[str], known: set[str]) -> SideExamples:
    picked = without(pick_people(unused_history_sides(base), statuses()), reserved, [])
    table, moves = history_moves(picked["id"])
    picked = picked[~picked["id"].isin(repeated_games(table, moves, known))]
    return as_examples(picked.assign(kind="people"), "people", table, moves)


def load_bots_and_strong(base: pd.DataFrame, reserved: set[str],
                         known: set[str]) -> dict[str, SideExamples]:
    """New bots from the downloaded histories and the PGN; strong people from the PGN.

    A few PGN bot games are dataset games labelled "human". They are kept here
    with the right label, and ``mislabelled`` takes the wrong copy out.
    """
    history = without(pick_bot_games(unused_history_sides(base)), reserved, [])
    table, moves = history_moves(history["id"])
    history = history[~history["id"].isin(repeated_games(table, moves, known))]
    from_histories = as_examples(history, "bots", table, moves)
    table, moves = pgn_games()
    sides = without(both_sides(table), reserved, [])
    with_bot = pick_bot_games(sides)
    strong = sides[~sides["id"].isin(with_bot["id"])]
    strong = strong[~strong["id"].isin(repeated_games(table, moves, known))]
    strong = strong.assign(kind="strong", group=strong["person"])
    bots = combine([from_histories, as_examples(with_bot, "bots", table, moves)])
    # As in training_rows: weaker bots are mostly built to play badly.
    is_weak = (bots.sides["kind"] == "bot") & (bots.sides["rating"] < STRONG_BOT)
    weak = bots.subset(np.flatnonzero(is_weak))
    weak.sides["extra"] = "weak_bots"
    return {"bots": bots.subset(np.flatnonzero(~is_weak)), "weak_bots": weak,
            "strong": as_examples(strong, "strong", table, moves)}


def load_helped(base: pd.DataFrame, reserved: set[str], known: set[str]) -> SideExamples:
    """Each planned side twice: ``helped`` (engine) and ``unhelped`` (person)."""
    help_moves = load_help(TRAINING_TIMINGS)
    wanted = help_moves[["id", "white"]].drop_duplicates()
    table, moves = history_moves(wanted["id"])
    sides = both_sides(table).merge(wanted, on=["id", "white"])
    sides = without(sides, reserved, repeated_games(table, moves, known))
    # A tested player keeps their trio's fold; everyone else has their own.
    trios = base[base["source"] == "history"].drop_duplicates("person").set_index("person")
    group = sides["person"].map(trios["group"]).fillna(sides["person"])
    original = as_examples(sides.assign(kind="unhelped", group=group), "help", table, moves)
    helped = swap_moves(original, help_moves)
    helped = SideExamples(helped.sides.assign(kind="helped"), helped.moves)
    return combine([helped, original])


def load_extras(base: pd.DataFrame) -> dict[str, SideExamples]:
    """Every kind of extra by name, without the leak rule of ``extra_rows``."""
    reserved, known = reserved_people(base), known_fingerprints()
    return {"people": load_people(base, reserved, known),
            **load_bots_and_strong(base, reserved, known),
            "help": load_helped(base, reserved, known)}


def mislabelled(base: pd.DataFrame) -> np.ndarray:
    """Dataset games labelled "human" in which one side has the BOT title."""
    table = pd.DataFrame([record["info"] for record in read_records(PGN_GAMES_PATH)
                          if "info" in record])
    with_bot = table.loc[(table["white_title"] == "BOT") | (table["black_title"] == "BOT"), "id"]
    return base["id"].isin(with_bot).to_numpy()


def recipe_shares(recipe: dict[str, float]) -> dict[str, float]:
    """``KIND_WEIGHTS`` with the shares that ``recipe`` gives to extras.

    A paired kind gets the same share in both classes, so that the kind of game
    says nothing about the label.
    """
    shares = dict(KIND_WEIGHTS)
    for extra, share in recipe.items():
        if extra in ("bots", "weak_bots", "bot_weight"):
            shares["bot"] = max(shares["bot"], share)
            shares["opponent"] = max(shares["opponent"], share)
        elif extra == "help":
            shares |= {"helped": share, "unhelped": share}
        else:
            shares[extra] = share
    return shares


def training_set(base: SideExamples, extras: dict[str, SideExamples], recipe: dict[str, float],
                 folds, avoid: set[str] = frozenset()) -> tuple[SideExamples, np.ndarray]:
    """``(examples, weights)`` for a model tested on ``folds``; ``[]`` for the final model.

    ``recipe`` maps an extra to its share of the class weight. ``avoid`` names
    more people whose extra games must stay out.
    """
    rows = base_rows(base.sides, folds, "weak_bots" in recipe)
    if "bots" in recipe:
        rows = rows[~mislabelled(base.sides)[rows]]
    parts = [base.subset(rows)]
    for name in recipe:
        if name == "bot_weight":  # A weight for the original bot games, not an extra.
            continue
        extra = extras[name]
        keep = extra_rows(extra, base.sides, folds)
        named = extra.sides["person"].isin(avoid) | extra.sides["rival"].isin(avoid)
        parts.append(extra.subset(keep[~named.to_numpy()[keep]]))
    examples = combine(parts)
    return examples, training_weights(examples.sides, recipe_shares(recipe))
