"""Judge a player's history: how unusual are their games, taken together?

The labels say which *player* was marked, never which *games* were helped.
Treating every game of a marked player as a helped one would be wrong, so the
model learns from whole histories (**multiple-instance learning**):

1. Each game gets a linear score from ``GAME_INPUTS``.
2. A player's score is the **soft maximum** of their games' scores,
   ``log(mean(exp(a * score))) / a``. With ``a`` near 0 that is the plain
   average, with a large ``a`` only the best game counts. ``a`` is learned.
3. That number goes through logistic regression against marked or ok.

Because the soft maximum is built on a mean, a longer history does not raise
the score by itself. ``GAME_INPUTS`` holds only surprises compared with what
people of the same rating do in the same positions. Results, ratings, dates,
titles and the number of games are never inputs.

The answer is evidence, not a verdict: "strong evidence", "no strong evidence"
or "not enough evidence".
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from player_dataset import DATA_DIRECTORY
from thinking_time import TimeModel


PLAYER_MODEL_DIRECTORY = DATA_DIRECTORY / "player_model"
# first_z: move quality for this rating and position (side_model.py).
# time_spread: how even the thinking times are (thinking_time.py).
GAME_INPUTS = ["first_z", "time_spread"]
# A game needs MIN_OWN_MOVES moves that count (side_moves.py) to be scored, and
# a player needs this many scored games. Below it, one game weighs too much.
MIN_SCORED_GAMES = 10
TARGET_FLAGGED = 0.01
PENALTY = 1e-3
NOT_ENOUGH = "not enough evidence"
STRONG = "strong evidence"
NOT_STRONG = "no strong evidence"


def soft_maximum(values: np.ndarray, player: np.ndarray, players: int, sharpness: float):
    """Each player's soft maximum, and each game's share in it.

    ``player`` is the row number of each game's player. Every player needs at
    least one game. The largest value is taken out first, so exp cannot overflow.
    """
    scaled = sharpness * values
    largest = np.full(players, -np.inf)
    np.maximum.at(largest, player, scaled)
    powers = np.exp(scaled - largest[player])
    totals = np.bincount(player, powers, minlength=players)
    games = np.bincount(player, minlength=players)
    return (np.log(totals / games) + largest) / sharpness, powers / totals[player]


def cutoff_for(ok_scores: np.ndarray, share: float = TARGET_FLAGGED) -> float:
    """Flagging scores strictly above this flags at most ``share`` of ok players."""
    return float(np.sort(ok_scores)[::-1][int(share * len(ok_scores))])


@dataclass
class PlayerModel:
    centre: list[float]
    scale: list[float]
    weights: list[float]
    sharpness: float
    offset: float
    cutoff: float | None = None  # Set when the model is frozen.
    inputs: list[str] = field(default_factory=lambda: list(GAME_INPUTS))

    @classmethod
    def fit(cls, games: pd.DataFrame, marked: pd.Series,
            names: list[str] = GAME_INPUTS) -> "PlayerModel":
        """``games``: ``player`` and the columns ``names``. ``marked`` is by player."""
        inputs = games[names].to_numpy(dtype=float)
        centre, scale = np.nanmean(inputs, axis=0), np.nanstd(inputs, axis=0)
        inputs = np.nan_to_num((inputs - centre) / scale)
        player = marked.index.get_indexer(games["player"])
        labels, count = marked.to_numpy(dtype=float), inputs.shape[1]

        def loss_and_slope(parameters):
            weights, sharpness = parameters[:count], np.exp(parameters[count])
            values = inputs @ weights
            pooled, shares = soft_maximum(values, player, len(labels), sharpness)
            logits = pooled + parameters[-1]
            loss = np.mean(np.logaddexp(0, logits) - labels * logits)
            error = (expit(logits) - labels) / len(labels)
            pull = shares * error[player]
            by_sharpness = np.bincount(player, shares * values, minlength=len(labels)) - pooled
            slope = [*(inputs.T @ pull + 2 * PENALTY * weights), by_sharpness @ error, error.sum()]
            return loss + PENALTY * weights @ weights, np.array(slope)

        # The logarithm of the sharpness is fitted, which keeps it positive.
        start = np.array([0.1] * count + [-1.0, 0.0])
        bounds = [(None, None)] * count + [(-4, 2.5), (None, None)]
        found = minimize(loss_and_slope, start, jac=True, method="L-BFGS-B", bounds=bounds)
        if not found.success:
            raise RuntimeError(f"the player model did not converge: {found.message}")
        return cls(
            centre.tolist(), scale.tolist(), found.x[:count].tolist(),
            float(np.exp(found.x[count])), float(found.x[-1]), inputs=list(names),
        )

    def game_scores(self, games: pd.DataFrame) -> np.ndarray:
        """A game without clock times counts as average there, not as suspicious."""
        inputs = (games[self.inputs].to_numpy(dtype=float) - self.centre) / self.scale
        return np.nan_to_num(inputs) @ self.weights

    def scores(self, games: pd.DataFrame) -> pd.Series:
        """Log odds per player, at the training data's one marked in three."""
        player, names = pd.factorize(games["player"])
        pooled, _ = soft_maximum(self.game_scores(games), player, len(names), self.sharpness)
        return pd.Series(pooled + self.offset, index=names)

    def scores_without_best(self, games: pd.DataFrame) -> pd.Series:
        """``scores`` after dropping each player's single highest-scoring game.

        The stricter rule asks this to pass the cutoff too, so one odd game
        cannot decide alone. Players with only one game are left out.
        """
        values = pd.Series(self.game_scores(games), index=range(len(games)))
        best = values.groupby(games["player"].to_numpy()).idxmax()
        return self.scores(games[~np.isin(np.arange(len(games)), best)])

    def judge(self, games: pd.DataFrame) -> pd.DataFrame:
        """``games``, ``score`` and ``answer`` for every player with a scored game."""
        result = pd.DataFrame(
            {"games": games.groupby("player").size(), "score": self.scores(games)}
        )
        answer = np.where(result["score"] > self.cutoff, STRONG, NOT_STRONG)
        return result.assign(
            answer=np.where(result["games"] < MIN_SCORED_GAMES, NOT_ENOUGH, answer)
        )

    def contributions(self, games: pd.DataFrame) -> pd.Series:
        """How much one player's score would drop without each of their games."""
        values, count = self.game_scores(games), len(games)
        if count < 2:
            return pd.Series(np.nan, index=games.index)
        total = self.scores(games).iloc[0]
        without = [
            soft_maximum(np.delete(values, row), np.zeros(count - 1, int), 1, self.sharpness)[0][0]
            for row in range(count)
        ]
        return pd.Series(total - self.offset - np.array(without), index=games.index)


def save_frozen(model: PlayerModel, times: TimeModel, extra: dict,
                folder: Path = PLAYER_MODEL_DIRECTORY) -> None:
    times.save(folder)
    payload = {
        "game_inputs": model.inputs, "min_scored_games": MIN_SCORED_GAMES,
        "model": asdict(model), **extra,
    }
    (folder / "player_model.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_frozen(folder: Path = PLAYER_MODEL_DIRECTORY) -> tuple[PlayerModel, TimeModel, dict]:
    stored = json.loads((folder / "player_model.json").read_text(encoding="utf-8"))
    # Models frozen before ``inputs`` was stored get the default, GAME_INPUTS.
    model = PlayerModel(**stored["model"])
    if (stored["game_inputs"], stored["min_scored_games"]) != (model.inputs, MIN_SCORED_GAMES):
        raise ValueError("the frozen model was made with other inputs or another rule")
    return model, TimeModel.load(folder), stored
