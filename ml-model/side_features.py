"""Turn one side's moves into model inputs that describe play, not the game.

If a model saw the average evaluation, the number of pieces or the game's
length, it could learn "this is a TCEC game". So the position is used only to
work out what a person would *normally* play there, and the models see the
difference between that and what was played (a residual):

    residual = one-hot(quality played) - P(quality | position, person)

Someone who plays like an average person has residuals that average to zero in
every kind of position, so the kind of position alone says nothing. The sum
over a side's moves is divided by sqrt(moves): then the noise is the same size
in short and long games.

Nothing here imports XGBoost or PyTorch, so both trainers can share it.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression


# Quality 0 is the engine's best move; the rest are bands of centipawn loss.
LOSS_EDGES = [0.5, 10, 20, 40, 80, 160]
QUALITIES = 1 + len(LOSS_EDGES) + 1
SEVERE = 6  # From this quality on, a move lost 80 centipawns or more.
CONTEXT_EDGES = {
    "move_number": [25, 33, 41, 51, 71, 101],
    "lead": [-999.5, -500, -250, -100, -30, 30, 100, 250, 500, 999.5],
    "legal_moves": [4, 8, 15, 22, 30, 38],
    "major_pieces": [1, 2, 3],
    "minor_pieces": [1, 2, 3],
    "opponent_loss": [0.5, 20, 60, 150, 300],
    "opponent_capture": [0.5, 2, 4, 6],
}
# A big mistake or a capture matters differently by position.
CROSSES = [("lead", "opponent_loss"), ("legal_moves", "opponent_capture")]
# Position buckets that the NNUE's residuals are split by.
SPLIT_BY = ["move_number", "lead", "legal_moves", "opponent_loss"]
FIT_MOVES = 600_000


def move_quality(moves: pd.DataFrame) -> np.ndarray:
    band = np.digitize(moves["centipawn_loss"], LOSS_EDGES)
    return np.where(moves["best_move_match"] == 1, 0, 1 + band)


def context_buckets(moves: pd.DataFrame) -> dict[str, np.ndarray]:
    return {name: np.digitize(moves[name], edges) for name, edges in CONTEXT_EDGES.items()}


def _design(moves: pd.DataFrame) -> csr_matrix:
    """One-hot position buckets and their crosses, as a sparse matrix."""
    buckets = context_buckets(moves)
    sizes = {name: len(edges) + 1 for name, edges in CONTEXT_EDGES.items()}
    columns, offset = [], 0
    for name in CONTEXT_EDGES:
        columns.append(offset + buckets[name])
        offset += sizes[name]
    for first, second in CROSSES:
        columns.append(offset + buckets[first] * sizes[second] + buckets[second])
        offset += sizes[first] * sizes[second]
    indices = np.stack(columns, axis=1)
    return csr_matrix(
        (np.ones(indices.size, dtype="float32"), indices.ravel(),
         np.arange(0, indices.size + 1, indices.shape[1])),
        shape=(len(moves), offset),
    )


@dataclass
class ExpectedPlay:
    """P(quality | position) for a person: softmax regression on buckets.

    A simple model on purpose. It is a matrix product, so a live worker needs
    neither XGBoost nor PyTorch for it.
    """

    weights: np.ndarray  # (design columns, qualities)
    bias: np.ndarray

    @classmethod
    def fit(cls, moves: pd.DataFrame, weights: np.ndarray, seed: int = 0) -> "ExpectedPlay":
        """``moves`` are people's moves only; ``weights`` is one weight per move."""
        if len(moves) > FIT_MOVES:
            rows = np.random.default_rng(seed).choice(len(moves), FIT_MOVES, replace=False)
            moves, weights = moves.iloc[rows], weights[rows]
        model = LogisticRegression(C=1.0, max_iter=200, tol=1e-3)
        model.fit(_design(moves), move_quality(moves), sample_weight=weights / weights.mean())
        if len(model.classes_) != QUALITIES:
            raise ValueError("every move quality must occur in the training moves")
        return cls(model.coef_.T.astype("float32"), model.intercept_.astype("float32"))

    def probabilities(self, moves: pd.DataFrame) -> np.ndarray:
        scores = _design(moves) @ self.weights + self.bias
        scores = np.exp(scores - scores.max(axis=1, keepdims=True))
        return scores / scores.sum(axis=1, keepdims=True)

    def to_dict(self) -> dict:
        return {"weights": self.weights.tolist(), "bias": self.bias.tolist()}

    @classmethod
    def from_dict(cls, stored: dict) -> "ExpectedPlay":
        return cls(np.array(stored["weights"], "float32"), np.array(stored["bias"], "float32"))

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ExpectedPlay":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def residuals(expected: ExpectedPlay, moves: pd.DataFrame) -> np.ndarray:
    result = -expected.probabilities(moves)
    result[np.arange(len(moves)), move_quality(moves)] += 1
    return result.astype("float32")


def per_root_move(values: np.ndarray, side: np.ndarray, sides: int) -> np.ndarray:
    """Sum of ``values`` over each side's moves, divided by sqrt(moves)."""
    values = values.reshape(len(values), -1)
    pool = csr_matrix((np.ones(len(side), "float32"), (side, np.arange(len(side)))),
                      shape=(sides, len(side)))
    counts = np.maximum(np.bincount(side, minlength=sides), 1)
    return np.asarray(pool @ values / np.sqrt(counts)[:, None], dtype="float32")


def previous_own_quality(moves: pd.DataFrame) -> np.ndarray:
    """The same player's previous quality, or ``QUALITIES`` when there is none."""
    quality, side = move_quality(moves), moves["side"].to_numpy()
    previous = np.roll(quality, 1)
    previous[np.r_[True, side[1:] != side[:-1]]] = QUALITIES
    return previous


def accumulator_inputs(moves: pd.DataFrame, residual: np.ndarray, sides: int) -> np.ndarray:
    """The NNUE's inputs: residuals summed overall and by bucket.

    Every move adds its residual to one slot per block, so this is still an
    efficiently updatable sum. The last block pairs a move with the same
    player's previous one, never with the opponent's.
    """
    buckets = context_buckets(moves)
    blocks = [(np.zeros(len(moves), dtype=int), 1)]
    blocks += [(buckets[name], len(CONTEXT_EDGES[name]) + 1) for name in SPLIT_BY]
    blocks.append((previous_own_quality(moves), QUALITIES + 1))
    side = moves["side"].to_numpy()
    counts = np.maximum(np.bincount(side, minlength=sides), 1)
    parts = []
    for bucket, size in blocks:
        pool = csr_matrix((np.ones(len(side), "float32"),
                           (side * size + bucket, np.arange(len(side)))),
                          shape=(sides * size, len(side)))
        parts.append(np.asarray(pool @ residual).reshape(sides, size * QUALITIES))
    return (np.concatenate(parts, axis=1) / np.sqrt(counts)[:, None]).astype("float32")


def summary_features(moves: pd.DataFrame, residual: np.ndarray, sides: int) -> pd.DataFrame:
    """A short description of each side for XGBoost: surprise, where and how steady.

    No counts, minimums or maximums: those grow with the length of the game.
    """
    side = moves["side"].to_numpy()
    # Average quality number as one scale: above zero means better than expected.
    better = -residual @ np.arange(QUALITIES, dtype="float32")
    best, severe = residual[:, 0], -residual[:, SEVERE:].sum(axis=1)
    level = moves["lead"].abs().to_numpy() < 150
    phase = np.digitize(moves["move_number"], [33, 61])
    reply = ((moves["opponent_loss"] >= 60) | (moves["opponent_capture"] > 0)).to_numpy()
    situations = {
        "": np.ones(len(moves), dtype=bool), "_level": level, "_decided": ~level,
        "_early": phase == 0, "_middle": phase == 1, "_late": phase == 2,
        "_after_event": reply, "_quiet": ~reply,
    }
    columns = {
        f"{name}{situation}": values * mask
        for name, values in (("better", better), ("best", best), ("severe", severe))
        for situation, mask in situations.items()
    }
    columns |= {f"quality_{number}": residual[:, number] for number in range(QUALITIES)}
    result = pd.DataFrame(
        per_root_move(np.stack(list(columns.values()), axis=1), side, sides),
        columns=list(columns),
    )
    counts = np.maximum(np.bincount(side, minlength=sides), 1)
    mean = np.bincount(side, better, minlength=sides) / counts
    spread = np.bincount(side, (better - mean[side]) ** 2, minlength=sides) / counts
    return result.assign(better_spread=np.sqrt(spread).astype("float32"))


@dataclass
class SideInputs:
    summary: pd.DataFrame
    accumulator: np.ndarray


def side_inputs(expected: ExpectedPlay, moves: pd.DataFrame, sides: int) -> SideInputs:
    residual = residuals(expected, moves)
    return SideInputs(
        summary_features(moves, residual, sides), accumulator_inputs(moves, residual, sides)
    )
