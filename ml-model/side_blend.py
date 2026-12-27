"""One score per side from three: XGBoost, NNUE and the rating-free scorer.

This is **stacking**: a small logistic regression whose inputs are the base
models' scores. It uses one game and no rating. Two rules without any fitting
are saved next to it, because a blend is only worth keeping if it beats them:

* ``average`` of the three scores;
* ``minimum``: all three must agree, like the consensus engine.

Every input is first put on one scale from ordinary players' sides: 0 is their
median and 1 is the score that only 1% of them exceed.

Versions: ``live`` can go live. ``full`` uses the scorer with the deep search,
which cannot. ``pair`` leaves the scorer out, to show what it adds. ``no_dataset``
is ``live`` fitted without the dataset games: it was added after the first
results, to test why the blend ignored the scorer, and to compare with ``full``,
whose scorer cannot score those games either.

Nobody is scored by anything that saw them. The blend tested on a fold is
fitted on ``side_nested.py``'s scores, whose base models did not see that fold
either, and its one setting is chosen inside those training folds. Simulated
help is only ever scored, never fitted on.

After retraining a base model: run ``side_nested.py`` for it, then this again.
Usage (from ml-model/):
    ../.venv/bin/python side_blend.py
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from model_artifacts import model_artifact_path
from side_examples import (
    ENGINE_KINDS,
    FOLDS,
    KIND_WEIGHTS,
    load_examples,
    training_rows,
    training_weights,
)
from side_nested import load_nested
from side_training import SCORE_COLUMNS, side_scores_path


VERSIONS = {
    "live": ["xgboost", "nnue", "scorer_live"],
    "full": ["xgboost", "nnue", "scorer_full"],
    "pair": ["xgboost", "nnue"],
    "no_dataset": ["xgboost", "nnue", "scorer_live"],
}
WITHOUT_DATASET = ("full", "no_dataset")
PROBABILITIES = ("xgboost", "nnue")
# How much the few bot games count within the engine class; chosen per fold.
BOT_SHARES = (0.1, 0.25, 0.5)
TARGET_FLAGGED = 0.01
KEY = ["id", "white"]


@dataclass
class SideBlend:
    """Everything needed to score a side: plain numbers, so a worker needs no sklearn."""

    inputs: list[str]
    middle: list[float]
    cutoff: list[float]
    weights: list[float]
    bias: float
    bot_share: float
    # Per rule, the score that 1% of ordinary sides exceed; set by ``main``.
    flag_above: dict[str, float] | None = None

    @classmethod
    def fit(cls, scores: pd.DataFrame, sides: pd.DataFrame, bot_share: float) -> "SideBlend":
        """``scores`` has one column per input, in the same rows as ``sides``."""
        blend = cls.scaling(scores[(sides["kind"] == "ok").to_numpy()])
        blend.bot_share = bot_share
        model = LogisticRegression(max_iter=1000)
        model.fit(blend.scaled(scores), sides["kind"].isin(ENGINE_KINDS),
                  sample_weight=blend_weights(sides, bot_share))
        blend.weights, blend.bias = model.coef_[0].tolist(), float(model.intercept_[0])
        return blend

    @classmethod
    def scaling(cls, ordinary: pd.DataFrame) -> "SideBlend":
        """Only the common scale, from ordinary sides; enough for the two simple rules."""
        raw = raw_inputs(ordinary)
        return cls(list(ordinary), np.median(raw, axis=0).tolist(),
                   np.quantile(raw, 1 - TARGET_FLAGGED, axis=0).tolist(),
                   [0.0] * raw.shape[1], 0.0, 0.0)

    def scaled(self, scores: pd.DataFrame) -> np.ndarray:
        middle = np.array(self.middle)
        return (raw_inputs(scores[self.inputs]) - middle) / (np.array(self.cutoff) - middle)

    def score(self, scores: pd.DataFrame) -> np.ndarray:
        """Between 0 and 1, but not a probability of cheating. NaN if an input is."""
        return 1 / (1 + np.exp(-(self.scaled(scores) @ np.array(self.weights) + self.bias)))

    def rules(self, scores: pd.DataFrame) -> dict[str, np.ndarray]:
        scaled = self.scaled(scores)
        return {"blend": self.score(scores), "average": scaled.mean(axis=1),
                "minimum": scaled.min(axis=1)}

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "SideBlend":
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def raw_inputs(scores: pd.DataFrame) -> np.ndarray:
    """Probabilities become log-odds, so that all inputs add up like evidence."""
    values = scores.to_numpy(dtype="float64", copy=True)
    for place, name in enumerate(scores):
        if name in PROBABILITIES:
            clipped = np.clip(values[:, place], 1e-7, 1 - 1e-7)
            values[:, place] = np.log(clipped / (1 - clipped))
    return values


def blend_weights(sides: pd.DataFrame, bot_share: float) -> np.ndarray:
    """``training_weights`` with another share for the bot games; classes stay equal."""
    shares = {"engine": 1 - bot_share, "bot": bot_share, "human": (1 - bot_share) / 2,
              "ok": (1 - bot_share) / 2, "opponent": bot_share}
    change = sides["kind"].map({kind: shares[kind] / KIND_WEIGHTS[kind] for kind in shares})
    weights = training_weights(sides) * change.to_numpy()
    engine = sides["kind"].isin(ENGINE_KINDS).to_numpy()
    for rows in (engine, ~engine):
        weights[rows] /= weights[rows].sum()
    return weights * len(sides) / 2


def caught(engine: np.ndarray, human: np.ndarray) -> float:
    return float((engine > np.quantile(human, 1 - TARGET_FLAGGED)).mean())


def usefulness(score: np.ndarray, kind: pd.Series) -> float:
    """What the setting is chosen by: bots and dataset engines count equally."""
    of = {name: score[(kind == name).to_numpy()] for name in kind.unique()}
    parts = [caught(of["bot"], of["ok"])]
    if "engine" in of:
        parts.append(caught(of["engine"], of["human"]))
    return float(np.mean(parts))


def choose_bot_share(scores: pd.DataFrame, sides: pd.DataFrame) -> float:
    """Cross-validation inside the given (training) sides only."""
    folds = np.unique(sides["fold"])
    results = []
    for share in BOT_SHARES:
        found = np.full(len(sides), np.nan)
        for fold in folds:
            rows = training_rows(sides, fold)
            tested = (sides["fold"] == fold).to_numpy()
            blend = SideBlend.fit(scores.iloc[rows], sides.iloc[rows], share)
            found[tested] = blend.score(scores[tested])
        results.append(usefulness(found, sides["kind"]))
    return BOT_SHARES[int(np.argmax(results))]


def fit_blend(scores: pd.DataFrame, sides: pd.DataFrame) -> SideBlend:
    return SideBlend.fit(scores, sides, choose_bot_share(scores, sides))


def table_of(parts: dict[str, pd.DataFrame], first_key: str) -> pd.DataFrame:
    """One row per side, one column per engine; sides that one engine lacks drop out."""
    keys = [first_key, *KEY]
    columns = [part.set_index(keys)["score"].rename(name) for name, part in parts.items()]
    return pd.concat(columns, axis=1, join="inner").sort_index()


def training_part(table: pd.DataFrame, sides: pd.DataFrame, fold: int | None):
    """The scores and sides that may train the blend for ``fold``, in the same order."""
    # Ask before filtering: ``table`` lacks the tested fold's sides, and without
    # them nobody could tell which people are being tested.
    allowed = sides.iloc[training_rows(sides, fold)]
    known = allowed[pd.MultiIndex.from_frame(allowed[KEY]).isin(table.index)]
    known = known.reset_index(drop=True)
    scores = table.loc[pd.MultiIndex.from_frame(known[KEY])].reset_index(drop=True)
    return scores, known


def cross_fit_blend(ordinary: pd.DataFrame, nested: pd.DataFrame, sides: pd.DataFrame):
    """``(scores per rule, final blend)`` for every test of the base models.

    ``ordinary`` is indexed by test, ``nested`` by the fold it is clean for.
    """
    fold_of = sides.set_index(KEY)["fold"]
    parts = []

    def add(blend: SideBlend, test: str, tested: pd.DataFrame) -> None:
        for rule, score in blend.rules(tested).items():
            parts.append(tested.index.to_frame(index=False).assign(
                test=test, rule=rule, score=score))

    tests = [test for test in ordinary.index.unique(0) if test != "held out"]
    for fold in range(FOLDS):
        blend = fit_blend(*training_part(nested.loc[fold], sides, fold))
        print(f"  fold {fold + 1}/{FOLDS}: bot share {blend.bot_share}, "
              f"weights {np.round(blend.weights, 2)}", flush=True)
        for test in tests:
            tested = ordinary.loc[test]
            add(blend, test, tested[(fold_of.reindex(tested.index) == fold).to_numpy()])
    final = fit_blend(*training_part(ordinary.loc["out of fold"], sides, None))
    print(f"  final: bot share {final.bot_share}, weights {np.round(final.weights, 2)}")
    if "held out" in ordinary.index.unique(0):
        add(final, "held out", ordinary.loc["held out"])
    return pd.concat(parts, ignore_index=True), final


def blend_scores_name(version: str, rule: str) -> str:
    return f"{rule}_{version}"


def blend_path(version: str) -> Path:
    return model_artifact_path(f"side_blend_{version}.json")


def main() -> None:
    sides = load_examples().sides
    for version, engines in VERSIONS.items():
        print(f"Blending {version}: {', '.join(engines)}", flush=True)
        ordinary = table_of(
            {name: pd.read_csv(side_scores_path(name)) for name in engines}, "test")
        nested = table_of({name: load_nested(name) for name in engines}, "tested_fold")
        used = sides
        if version in WITHOUT_DATASET:
            used = sides[sides["source"] != "dataset"].reset_index(drop=True)
        scores, final = cross_fit_blend(ordinary, nested, used)
        for rule, rows in scores.groupby("rule"):
            rows[SCORE_COLUMNS].to_csv(
                side_scores_path(blend_scores_name(version, rule)), index=False)
        ok = pd.MultiIndex.from_frame(used.loc[used["kind"] == "ok", KEY])
        ordinary_play = scores[(scores["test"] == "out of fold")
                               & pd.MultiIndex.from_frame(scores[KEY]).isin(ok)]
        final.flag_above = ordinary_play.groupby("rule")["score"].quantile(
            1 - TARGET_FLAGGED).to_dict()
        final.save(blend_path(version))


if __name__ == "__main__":
    main()
