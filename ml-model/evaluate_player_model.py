"""First experiment for a player-level model: does a history beat single games?

There are no labelled cheaters' histories yet: the dataset's "Cheating" games
are engine-vs-engine. So this script **simulates** cheaters. It copies a real
human's history, then in some games replaces some of that player's move quality
(centipawn loss and best-move match) with values drawn from engine moves in a
similar phase and position, and rescores those games with the saved models.

Read the results as a check of the pipeline and features, not as real-world
accuracy. A simulated cheater does not win more, keeps the original position
evaluations, and picks games and moves at random. Real cheaters do not.

Only games from the game models' held-out split are used, so their scores are
as honest as on new games. Nothing is saved: a model trained on simulated
cheaters should not judge real people.

Usage (from ml-model/):
    ../.venv/bin/python evaluate_player_model.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from compare_engines import _saved_xgboost_scores, in_xgboost_process
from model_artifacts import MODELS_DIRECTORY, load_feature_schema
from player_history import (
    OPENING_PLIES,
    is_white_move,
    player_features,
    player_game_rows,
)
from training_data import (
    LABEL_COLUMN,
    group_train_test_indices,
    prepare_game_training_data,
)


DATASET_PATH = Path(__file__).with_name("chess_dataset.csv")
SEED = 7
FOLDS = 5
TARGET_FPR = 0.01
GAME_SHARES = (0.25, 0.5, 1.0)
MOVE_SHARES = (0.3, 0.6, 1.0)
ENGINE_QUALITY = ["centipawn_loss", "best_move_match"]
SCORE_FEATURES = ["flagged_share", "score_mean", "score_top_quarter"]


def held_out_moves(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Moves of the games in the split that neither game model trained on."""
    game_ids = pd.Series(dataframe["GameID"].unique(), dtype="string")
    _, test_index = group_train_test_indices(game_ids, game_ids, game_ids)
    return dataframe[dataframe["GameID"].isin(game_ids.iloc[test_index])]


def situation(moves: pd.DataFrame) -> np.ndarray:
    """Bucket moves by game phase and by how one-sided the position is."""
    phase = np.minimum(moves["move_number"].to_numpy() // 20, 5)
    lead = np.digitize(moves["evaluation"].abs().to_numpy(), [100, 300])
    return phase * 3 + lead


def simulate_cheating(
    moves: pd.DataFrame, cheats: pd.DataFrame, engine_moves: pd.DataFrame, rng
) -> pd.DataFrame:
    """Give one side of each game engine-quality moves.

    ``cheats`` is indexed by game ID with ``white`` (the cheater's side) and
    ``move_share`` (how many of their moves after the opening are assisted).
    """
    moves = moves[moves["GameID"].isin(cheats.index)].copy()
    white = moves["GameID"].map(cheats["white"]).to_numpy(dtype=bool)
    share = moves["GameID"].map(cheats["move_share"]).to_numpy(dtype=float)
    assisted = (
        (moves["move_number"] > OPENING_PLIES).to_numpy()
        & (is_white_move(moves["move_number"]).to_numpy() == white)
        & (rng.random(len(moves)) < share)
    )
    buckets = situation(moves)
    donor_buckets = situation(engine_moves)
    donors = engine_moves[ENGINE_QUALITY].to_numpy()
    quality = moves[ENGINE_QUALITY].to_numpy(copy=True)
    for bucket in np.unique(buckets[assisted]):
        target = np.flatnonzero(assisted & (buckets == bucket))
        # Both values come from one engine move, so they stay consistent.
        pool = np.flatnonzero(donor_buckets == bucket)
        quality[target] = donors[rng.choice(pool, len(target))]
    moves[ENGINE_QUALITY] = quality
    return moves


def score_moves(moves: pd.DataFrame) -> pd.DataFrame:
    """Score every game with the saved XGBoost and NNUE models."""
    schema = load_feature_schema()
    features, _ = prepare_game_training_data(moves)
    if features.columns.tolist() != schema:
        raise ValueError("Saved feature schema does not match the dataset; retrain.")
    # XGBoost runs in its own process and torch loads late; compare_engines.py
    # explains why.
    xgboost = in_xgboost_process(_saved_xgboost_scores, features.to_numpy("float32"))

    import torch
    from nnue_model import NNUE_MODEL_FILENAME, load_ensemble
    from train_nnue import load_game_move_data, score_games

    checkpoint = torch.load(MODELS_DIRECTORY / NNUE_MODEL_FILENAME, map_location="cpu")
    data = load_game_move_data(moves)
    nnue = score_games(
        load_ensemble(checkpoint, schema), data, np.arange(len(data.game_ids))
    )
    return pd.DataFrame({"xgboost": xgboost, "nnue": nnue}, index=features.index)


def flag_at_fpr(scores, labels, target_fpr: float) -> tuple[np.ndarray, float]:
    """Flag as many as possible while flagging at most ``target_fpr`` of humans."""
    humans = np.sort(scores[labels == 0])[::-1]
    cutoff = humans[int(target_fpr * len(humans))]
    flagged = scores > cutoff
    return flagged, float(flagged[labels == 0].mean())


def build_examples(human, engine_moves, rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Each player's real history (label 0) and one simulated copy (label 1)."""
    rows = player_game_rows(human, score_moves(human))
    clean = player_features(rows)
    rows = rows[rows["player"].isin(clean.index)]

    doses = pd.DataFrame(
        {
            "game_share": rng.choice(GAME_SHARES, len(clean)),
            "move_share": rng.choice(MOVE_SHARES, len(clean)),
        },
        index=clean.index,
    )
    cheated = rng.random(len(rows)) < rows["player"].map(doses["game_share"])
    # A game can be cheated by either player, in two separate simulated
    # histories, so White's and Black's versions are simulated independently.
    replaced = [rows[~cheated]]
    for white in (True, False):
        side = rows[cheated & (rows["white"] == white)].set_index("GameID")
        cheats = side[["white"]].assign(move_share=side["player"].map(doses["move_share"]))
        moves = simulate_cheating(human, cheats, engine_moves, rng)
        new = player_game_rows(moves, score_moves(moves))
        replaced.append(new[new["white"] == white])
    simulated_rows = pd.concat(replaced)
    report_game_scores(rows, cheated, simulated_rows, doses)

    simulated = player_features(simulated_rows).join(doses)
    examples = pd.concat([clean.assign(label=0), simulated.assign(label=1)])
    return examples.drop(columns=["game_share", "move_share"]), examples


def report_game_scores(rows, cheated, simulated_rows, doses) -> None:
    """Show how often the existing game-level consensus notices one-sided help."""
    def flagged(frame):
        return frame[["xgboost", "nnue"]].min(axis=1) >= 0.5

    changed = simulated_rows.iloc[int((~cheated).sum()):]
    print(f"Single games flagged by the game models (human: {flagged(rows).mean():.1%})")
    by_dose = flagged(changed).groupby(changed["player"].map(doses["move_share"])).mean()
    for share, value in by_dose.items():
        print(f"  one side assisted on {share:.0%} of moves: {value:.1%} flagged")


def main() -> None:
    rng = np.random.default_rng(SEED)
    moves = held_out_moves(pd.read_csv(DATASET_PATH))
    human = moves[moves[LABEL_COLUMN] == 0]
    engine_moves = moves[moves[LABEL_COLUMN] == 1]
    features, examples = build_examples(human, engine_moves, rng)
    labels = features.pop("label").to_numpy()
    print(f"\n{(labels == 0).sum()} players, median {features['games'].median():.0f} games")

    def cross_validated(columns) -> np.ndarray:
        # A player's real and simulated histories always share a fold.
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        return cross_val_predict(
            model, features[columns], labels, groups=features.index,
            cv=GroupKFold(FOLDS), method="predict_proba",
        )[:, 1]

    everything = features.columns.tolist()
    candidates = {
        "mean game score (baseline)": features["score_mean"].to_numpy(),
        "own accuracy only": cross_validated(
            [name for name in everything if name not in SCORE_FEATURES]
        ),
        "all features": cross_validated(everything),
    }
    print(f"\nSimulated cheaters caught at {TARGET_FPR:.0%} of real players flagged")
    for name, scores in candidates.items():
        flagged, fpr = flag_at_fpr(scores, labels, TARGET_FPR)
        print(
            f"{name:<28} AUC {roc_auc_score(labels, scores):.3f}   "
            f"caught {flagged[labels == 1].mean():.1%}   real players flagged {fpr:.1%}"
        )
    # ``flagged`` is still the last candidate's: all features.
    print("\nAll features: caught, by share of games (rows) and of moves (columns)")
    print(
        examples.assign(flagged=flagged)[labels == 1]
        .pivot_table(index="game_share", columns="move_share", values="flagged")
        .map("{:.0%}".format)
        .to_string()
    )


if __name__ == "__main__":
    main()
