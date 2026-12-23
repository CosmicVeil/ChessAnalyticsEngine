"""``side_scorer.py`` for games where nobody's rating is known.

The scorer asks "how good was this move for a person of this rating?". Here the
question becomes "for a person?", in two versions:

* ``live``: only what the live pipeline already sends (the columns behind the
  per-side models). No rating, no time control, no best-versus-second-best gap,
  no second search and no deep search, so there is one stage instead of two.
* ``full``: only the ratings are gone. It still needs the gap, the second
  search and ``deep_search.py``, which the live pipeline does not have.

An unknown input is replaced by one constant, in training and in scoring. A
tree cannot split on a constant, so the models cannot use it, and all of
``side_model.py`` is reused as it is.

Both versions plug into ``side_training.cross_fit`` like the per-side models:
same sides, same folds, and no person or bot of the tested fold in training.
The saved scores of ``side_scorer.py`` cannot be blended directly. They know the
rating, and two people were scored by a fold model that had seen them.

Which sides and positions get the deep search used to depend on the rating, so
``full`` needs positions that were never searched. ``search`` runs Stockfish on
those and stores them next to the models, not in the shared player data.

Usage (from ml-model/):
    ../.venv/bin/python side_scorer_no_rating.py live
    ../.venv/bin/python side_scorer_no_rating.py choose     # what to search
    caffeinate -i ../.venv/bin/python side_scorer_no_rating.py search   # 20 min
    ../.venv/bin/python side_scorer_no_rating.py full
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import deep_search
import side_model
from deep_search import load_deep, missing_positions
from fetch_player_games import drop_partial_line
from model_artifacts import model_artifact_path
from side_examples import (
    FOLDS,
    OUTCOME,
    SHARES,
    SIMULATION_PATH,
    SideExamples,
    load_examples,
)
from side_model import (
    CLASSES,
    DEEP_CLASSES,
    REFERENCE_RATING,
    MoveModel,
    deep_outcome_classes,
    fit_engine,
    fit_person,
    outcome_classes,
    side_z,
)
from side_moves import load_sides
from side_scorer import PASS_SHARE, Rarity, informative_moves
from side_training import SCORE_COLUMNS, THREADS, cross_fit, fit_on, side_scores_path


side_model.THREADS = THREADS  # Its own 10 would crowd out a parallel job.

NO_RATING = {"rating": float(REFERENCE_RATING)}
LIVE_ONLY = NO_RATING | {"gap": -1.0, "gap_best_match": -1.0, "base_seconds": 0.0}
LIVE_FOLDER = "side_scorer_live"
FULL_FOLDER = "side_scorer_full"
DEEP_VALUES = ["gap", "lead", "centipawn_loss", "best_move_match"]
SEARCH_COLUMNS = ["gap", "gap_best_match", "base_seconds"]
MOVE_KEY = ["id", "move_number"]
DEEP_PERSON_ROUNDS = 60  # As in evaluate_side_model.py.


def without(moves: pd.DataFrame, unknown: dict) -> pd.DataFrame:
    """``moves`` with every unknown input set to its constant."""
    return moves.assign(**unknown)


def people_and_bots(examples: SideExamples) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Masks of the moves that teach each model, and the bot behind each bot move."""
    side = examples.moves["side"].to_numpy()
    kind = examples.sides["kind"].to_numpy()[side]
    bots = kind == "bot"
    return kind == "ok", bots, examples.sides["group"].to_numpy()[side[bots]]


@dataclass
class LiveScorer:
    model: MoveModel

    @classmethod
    def fit(cls, examples: SideExamples, weights=None) -> "LiveScorer":
        """``weights`` is ignored: people and bots train separate models."""
        moves = without(examples.moves, LIVE_ONLY)
        played = outcome_classes(moves)
        people, bots, names = people_and_bots(examples)
        person = fit_person(moves[people], played[people], CLASSES)
        return cls(MoveModel(
            person, fit_engine(person, moves[bots], played[bots], names, CLASSES)
        ))

    def score(self, examples: SideExamples) -> np.ndarray:
        moves = without(examples.moves, LIVE_ONLY)
        evidence = self.model.evidence(moves)
        return side_z(evidence.surprise(outcome_classes(moves)), evidence.variance,
                      moves["side"], len(examples.sides))

    def save(self, folder: Path | None = None) -> None:
        self.model.save(folder or model_artifact_path(LIVE_FOLDER), "live")

    @classmethod
    def load(cls, folder: Path | None = None) -> "LiveScorer":
        return cls(MoveModel.load(folder or model_artifact_path(LIVE_FOLDER), "live"))


class FullScorer:
    """Both stages of ``side_scorer.py`` without the ratings.

    Needs the examples of ``load_full_examples``. A side whose first score
    passes gets the second stage only if it was searched.
    """

    def __init__(self, first: MoveModel, second: MoveModel, rarity: Rarity) -> None:
        self.first, self.second, self.rarity = first, second, rarity

    @classmethod
    def fit(cls, examples: SideExamples, weights=None) -> "FullScorer":
        moves = without(examples.moves, NO_RATING)
        people, bots, names = people_and_bots(examples)
        first = _fit_stage(moves, outcome_classes(moves), people, bots, names, CLASSES,
                           side_model.PERSON_ROUNDS)
        # As in evaluate_side_model.py, people are learned from the random
        # sample only: the sides that passed were picked for good play.
        sampled = examples.sides["sampled"].to_numpy()[moves["side"]]
        known = (moves["deep_class"] >= 0).to_numpy()
        second = _fit_stage(
            deep_view(moves), moves["deep_class"].to_numpy(),
            people & sampled & moves["chosen"].to_numpy(), bots & known, names[known[bots]],
            DEEP_CLASSES, DEEP_PERSON_ROUNDS,
        )
        scorer = cls(first, second, None)
        first_z, second_z = scorer.z_scores(examples)
        ok = (examples.sides["kind"] == "ok").to_numpy()
        pass_z = float(np.quantile(first_z[ok], 1 - PASS_SHARE))
        passed = ok & (first_z > pass_z) & examples.sides["searched"].to_numpy()
        scorer.rarity = Rarity(pass_z, np.sort(first_z[ok]), np.sort(second_z[passed]))
        return scorer

    def z_scores(self, examples: SideExamples) -> tuple[np.ndarray, np.ndarray]:
        moves = without(examples.moves, NO_RATING)
        sides = len(examples.sides)
        evidence = self.first.evidence(moves)
        surprise, variance = evidence.surprise(outcome_classes(moves)), evidence.variance.copy()
        first_z = side_z(surprise, variance, moves["side"], sides)
        rows = np.flatnonzero(moves["chosen"])
        deep = moves.iloc[rows]
        second = self.second.evidence(deep_view(deep))
        surprise[rows] = second.surprise(deep["deep_class"].to_numpy())
        variance[rows] = second.variance
        return first_z, side_z(surprise, variance, moves["side"], sides)

    def score(self, examples: SideExamples) -> np.ndarray:
        first_z, second_z = self.z_scores(examples)
        deep = (first_z > self.rarity.pass_z) & examples.sides["searched"].to_numpy()
        return self.rarity.evidence(first_z, np.where(deep, second_z, np.nan))

    def save(self) -> None:
        folder = model_artifact_path(FULL_FOLDER)
        self.first.save(folder, "first")
        self.second.save(folder, "second")
        self.rarity.save(folder)


def _fit_stage(moves, played, people, bots, names, classes, rounds) -> MoveModel:
    person = fit_person(moves[people], played[people], classes, rounds=rounds)
    return MoveModel(person, fit_engine(person, moves[bots], played[bots], names, classes))


def deep_view(moves: pd.DataFrame) -> pd.DataFrame:
    """The moves as the deeper search saw them."""
    return moves.assign(gap=moves["deep_gap"], lead=moves["deep_lead"])


def local_deep_path() -> Path:
    return model_artifact_path(FULL_FOLDER) / "deep_engine.jsonl"


def all_deep_values() -> pd.DataFrame:
    return pd.concat([load_deep(), load_deep(local_deep_path())]).drop_duplicates(MOVE_KEY)


def add_search_columns(examples: SideExamples) -> SideExamples:
    """The player and bot sides, with what the dataset does not have."""
    examples = examples.subset(np.flatnonzero(examples.sides["source"] != "dataset"))
    parts = []
    for source in ("history", "bot"):
        sides, moves = load_sides(source)
        parts.append(moves[["move_number", *SEARCH_COLUMNS]].assign(
            source=source, **{name: sides[name].to_numpy()[moves["side"]]
                              for name in ("id", "white")}
        ))
    key = ["source", "id", "white", "move_number"]
    own = examples.moves.assign(**{
        name: examples.sides[name].to_numpy()[examples.moves["side"]]
        for name in ("source", "id", "white")
    })
    moves = own.merge(pd.concat(parts), on=key, how="left", validate="one_to_one")
    if moves["gap"].isna().any():
        raise ValueError("a side's moves have no stored gap")
    sampled = examples.sides["id"].isin(pd.read_csv(SIMULATION_PATH, usecols=["id"])["id"])
    sides = examples.sides.assign(sampled=sampled & (examples.sides["source"] == "history"))
    return SideExamples(sides, moves.drop(columns=["source", "id", "white"]))


def _move_keys(examples: SideExamples, rows=slice(None)) -> pd.DataFrame:
    moves = examples.moves.iloc[rows]
    return pd.DataFrame({
        "id": examples.sides["id"].to_numpy()[moves["side"]],
        "move_number": moves["move_number"].to_numpy().astype(int),
    })


def choose_positions(examples: SideExamples) -> pd.DataFrame:
    """Which moves get the deep search: ``id``, ``move_number`` and ``white``.

    Decided once, by first-stage models that did not see the side's fold. The
    choice looks at the position and at whether the side passed, as before.
    """
    moves = without(examples.moves, NO_RATING)
    fold = examples.sides["fold"].to_numpy()
    variance, first_z = np.empty(len(moves)), np.empty(len(fold))
    for tested in range(FOLDS):
        model = fit_on(examples, tested, _first_stage)
        rows, sides = np.flatnonzero(fold[moves["side"]] == tested), fold == tested
        evidence = model.evidence(moves.iloc[rows])
        z = side_z(evidence.surprise(outcome_classes(moves.iloc[rows])), evidence.variance,
                   moves["side"].iloc[rows], len(fold))
        variance[rows], first_z[sides] = evidence.variance, z[sides]
        print(f"  first stage, fold {tested + 1}/{FOLDS} done", flush=True)
    kind = examples.sides["kind"]
    passed = first_z > np.quantile(first_z[kind == "ok"], 1 - PASS_SHARE)
    wanted = passed | (kind == "bot").to_numpy() | examples.sides["sampled"].to_numpy()
    rows = informative_moves(moves, variance, wanted)
    return _move_keys(examples, rows).assign(
        white=examples.sides["white"].to_numpy()[moves["side"].iloc[rows]]
    )


def _first_stage(examples: SideExamples, weights) -> MoveModel:
    moves = without(examples.moves, NO_RATING)
    return _fit_stage(moves, outcome_classes(moves), *people_and_bots(examples), CLASSES,
                      side_model.PERSON_ROUNDS)


def add_deep_values(examples: SideExamples, chosen: pd.DataFrame, deep: pd.DataFrame):
    """Mark the chosen moves and add what the deeper search said about each move."""
    keys = pd.MultiIndex.from_frame(_move_keys(examples))
    found = deep.set_index(MOVE_KEY)[DEEP_VALUES].reindex(keys)
    white = examples.sides["white"].to_numpy()[examples.moves["side"]]
    is_chosen = pd.MultiIndex.from_frame(
        _move_keys(examples).assign(white=white)
    ).isin(pd.MultiIndex.from_frame(chosen[[*MOVE_KEY, "white"]]))
    known = found["gap"].notna().to_numpy()
    if (is_chosen & ~known).any():
        raise ValueError(f"{(is_chosen & ~known).sum()} positions still need the search")
    classes = np.where(known, deep_outcome_classes(found), -1)
    moves = examples.moves.assign(
        chosen=is_chosen, deep_class=classes, deep_gap=found["gap"].to_numpy("float32"),
        deep_lead=found["lead"].to_numpy("float32"),
    )
    searched = np.bincount(moves["side"], is_chosen, minlength=len(examples.sides)) > 0
    return SideExamples(examples.sides.assign(searched=searched), moves)


def load_full_examples() -> SideExamples:
    chosen = pd.read_csv(model_artifact_path(FULL_FOLDER) / "chosen.csv")
    return add_deep_values(add_search_columns(load_examples()), chosen, all_deep_values())


def full_swaps() -> pd.DataFrame:
    """The simulated help of ``side_simulation.csv``, with the donors' other columns.

    The stored file has only the two columns that the live pipeline sends. This
    replays the same random draws to find the same donor moves again, and
    checks that they match the stored ones.
    """
    import evaluate_side_model

    found = {}
    choose = evaluate_side_model.choose_donors

    def remember(*args):
        found["donors"] = choose(*args)
        return found["donors"]

    evaluate_side_model.choose_donors = remember
    try:
        evaluation = evaluate_side_model.Evaluation(refit=False)
        evaluation.first_stage()
        evaluation.choose_positions()
        evaluation.second_stage(load_deep())
        evaluation.simulate()
    finally:
        evaluate_side_model.choose_donors = choose
    donors = found["donors"]
    swaps = evaluation.swaps.reset_index(drop=True)
    stored = pd.read_csv(SIMULATION_PATH)
    if not (len(stored) == len(swaps) and (stored[OUTCOME] == swaps[OUTCOME]).all(axis=None)
            and np.allclose(stored["draw"], swaps["draw"])):
        raise ValueError("the replayed simulation differs from side_simulation.csv")
    return swaps.assign(
        gap_best_match=evaluation.bots.moves["gap_best_match"].to_numpy()[donors],
        deep_class=evaluation.donor_played[donors],
    )


def with_help(examples: SideExamples, swaps: pd.DataFrame, share: float) -> SideExamples:
    """``side_examples.assisted`` for the columns of the full scorer."""
    history = examples.subset(np.flatnonzero(examples.sides["sampled"]))
    found = swaps.set_index(MOVE_KEY).reindex(pd.MultiIndex.from_frame(_move_keys(history)))
    helped = (found["draw"] < share).to_numpy()
    changed = {
        name: np.where(helped, found[name], history.moves[name]).astype("float32")
        for name in (*OUTCOME, "gap_best_match")
    }
    # The deeper search only counts where this side's position was searched.
    deep = helped & history.moves["chosen"].to_numpy()
    if (found["deep_class"].to_numpy()[deep] < 0).any():
        raise ValueError("a helped move has no deep result from its donor")
    changed["deep_class"] = np.where(
        deep, found["deep_class"], history.moves["deep_class"]
    ).astype(int)
    return SideExamples(history.sides, history.moves.assign(**changed))


def full_scores(examples: SideExamples, swaps: pd.DataFrame) -> tuple[pd.DataFrame, FullScorer]:
    """``cross_fit`` for the full scorer; its columns do not exist for the dataset."""
    tests = {"out of fold": examples}
    tests |= {f"simulated {share}": with_help(examples, swaps, share) for share in SHARES}
    parts = []
    for fold in range(FOLDS):
        model = fit_on(examples, fold, FullScorer.fit)
        for test, tested in tests.items():
            part = tested.subset(np.flatnonzero(tested.sides["fold"] == fold))
            parts.append(part.sides[["id", "white"]].assign(test=test, score=model.score(part)))
        print(f"  fold {fold + 1}/{FOLDS} done", flush=True)
    return pd.concat(parts, ignore_index=True)[SCORE_COLUMNS], fit_on(
        examples, None, FullScorer.fit
    )


def search(workers: int) -> None:
    """Search the chosen positions that nobody has searched yet; can be rerun."""
    folder = model_artifact_path(FULL_FOLDER)
    drop_partial_line(local_deep_path())
    missing = missing_positions(missing_positions(pd.read_csv(folder / "chosen.csv")),
                                local_deep_path())
    if missing.empty:
        print("every chosen position has been searched")
        return
    missing.to_csv(folder / "missing.csv", index=False)
    # The shared player data is read-only here, so results go to a file of our own.
    deep_search.DEEP_PATH = local_deep_path()
    sys.argv = ["deep_search.py", str(folder / "missing.csv"), "--workers", str(workers)]
    deep_search.main()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", choices=["live", "choose", "search", "full"])
    parser.add_argument("--workers", type=int, default=THREADS)
    args = parser.parse_args()
    if args.action == "search":
        search(args.workers)
        return
    if args.action == "choose":
        chosen = choose_positions(add_search_columns(load_examples()))
        folder = model_artifact_path(FULL_FOLDER)
        folder.mkdir(exist_ok=True)
        chosen.to_csv(folder / "chosen.csv", index=False)
        print(f"chose {len(chosen)} positions")
        return
    if args.action == "live":
        scores, final = cross_fit(load_examples(), LiveScorer.fit, LiveScorer.score)
    else:
        scores, final = full_scores(load_full_examples(), full_swaps())
    scores.to_csv(side_scores_path(f"scorer_{args.action}"), index=False)
    final.save()
    print(f"Saved the {args.action} scorer and scores of {len(scores)} sides")


if __name__ == "__main__":
    main()
