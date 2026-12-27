"""Turn scored games into one feature row per player: the second model's input.

The game models score a whole game, so a high score does not say which side was
engine-like. This module therefore keeps two kinds of evidence per player:

* the game scores of every game they played, and
* how accurately *they* moved compared with their opponent, read from the same
  move rows (White makes the odd ``move_number`` moves, Black the even ones).

Two steps, so the per-game table can be inspected on its own:
moves + game scores -> ``player_game_rows`` -> ``player_features``.
"""

import numpy as np
import pandas as pd


# Early moves are mostly memorised theory: accurate, but not evidence.
OPENING_PLIES = 16
# Fewer own moves than this after the opening say little about accuracy.
MIN_OWN_MOVES = 10
MIN_GAMES = 5


def is_white_move(move_number):
    return move_number % 2 == 1


def split_player_names(game_ids: pd.Series) -> pd.DataFrame:
    """Read both names from ``"<White> vs. <Black> #N Clean|Cheating"`` IDs."""
    names = game_ids.str.extract(r"^(?P<white>.+?) vs\. (?P<black>.+) #\d+ (?:Clean|Cheating)$")
    if names.isna().any(axis=None):
        raise ValueError("game IDs must look like '<White> vs. <Black> #N Clean'")
    return names


def player_game_rows(moves: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """One row per player per game, with their own and their opponent's accuracy.

    ``scores`` is indexed by game ID with ``xgboost`` and ``nnue`` columns.
    Games where either side made too few moves after the opening are dropped.
    """
    late = moves[moves["move_number"] > OPENING_PLIES]
    sides = (
        late.assign(white=is_white_move(late["move_number"]))
        .groupby(["GameID", "white"], sort=False)
        .agg(
            own_moves=("move_number", "size"),
            loss=("centipawn_loss", "mean"),
            match=("best_move_match", "mean"),
            # Already from the mover's side: their rating minus the opponent's.
            rating_gap=("rating_diff", "first"),
        )
        .reset_index()
    )
    opponents = sides.assign(white=~sides["white"])[
        ["GameID", "white", "own_moves", "loss", "match"]
    ]
    rows = sides.merge(opponents, on=["GameID", "white"], suffixes=("", "_opponent"))
    rows = rows[
        (rows["own_moves"] >= MIN_OWN_MOVES)
        & (rows["own_moves_opponent"] >= MIN_OWN_MOVES)
    ].reset_index(drop=True)
    names = split_player_names(rows["GameID"])
    rows["player"] = names["white"].where(rows["white"], names["black"])
    return rows.join(scores[["xgboost", "nnue"]], on="GameID", validate="many_to_one")


def _logit(score: pd.Series) -> pd.Series:
    clipped = score.clip(1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped))


def player_features(rows: pd.DataFrame, min_games: int = MIN_GAMES) -> pd.DataFrame:
    """Summarise each player's games; players with too few games are left out.

    Averages catch someone who cheats in most games. The spread and the best
    quarter of games catch someone who cheats in only some of them.
    """
    if rows[["xgboost", "nnue"]].isna().any(axis=None):
        raise ValueError("every game needs an xgboost and an nnue score")
    # The consensus engine's score: high only when both models agree.
    consensus = rows[["xgboost", "nnue"]].min(axis=1)
    rows = rows.assign(
        flagged=consensus >= 0.5,
        score=_logit(consensus),
        loss_edge=rows["loss_opponent"] - rows["loss"],
        match_edge=rows["match"] - rows["match_opponent"],
    )
    games = rows.groupby("player")
    features = pd.DataFrame(
        {
            "games": games.size(),
            "flagged_share": games["flagged"].mean(),
            "score_mean": games["score"].mean(),
            "score_top_quarter": games["score"].quantile(0.75),
            "loss_mean": games["loss"].mean(),
            "loss_std": games["loss"].std(),
            "loss_best_quarter": games["loss"].quantile(0.25),
            "loss_edge_mean": games["loss_edge"].mean(),
            "match_mean": games["match"].mean(),
            "match_std": games["match"].std(),
            "match_top_quarter": games["match"].quantile(0.75),
            "match_edge_mean": games["match_edge"].mean(),
            "rating_gap_mean": games["rating_gap"].mean(),
        }
    )
    return features[features["games"] >= min_games]
