from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier

from model_artifacts import model_artifact_path, save_feature_schema, save_oof_scores
from model_preprocessing import (
    prepare_min_max_splits,
    save_xgboost_preprocessing,
)
from training_data import group_train_test_indices, prepare_game_training_data


OOF_FOLDS = 5


def xgboost_classifier() -> XGBClassifier:
    """The XGBoost settings shared by training and ``compare_engines.py``.

    Shallow trees with more rounds: depths 4 to 12 all scored within 0.0002
    cross-validated AUC of each other, so the cheapest one wins. Column
    subsampling at 0.5 decorrelates trees over the many correlated summaries
    (mean/std/min/max/last of each move statistic).
    """
    return XGBClassifier(
        n_estimators=3000,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.5,
        learning_rate=0.02,
        min_child_weight=3,
        tree_method="hist",
        objective="binary:logistic",
    )


def out_of_fold_scores(X, y, game_ids, train_index) -> np.ndarray:
    """Score every training game with a model fitted on the other folds.

    Min-max scaling is refitted inside each fold, as the final model does, so
    no fold sees statistics from the games it scores.
    """
    scores = np.zeros(len(train_index))
    splitter = GroupKFold(n_splits=OOF_FOLDS)
    for fit, held_out in splitter.split(train_index, groups=game_ids[train_index]):
        X_fit, X_held_out, _, _ = prepare_min_max_splits(
            X, train_index[fit], train_index[held_out]
        )
        model = xgboost_classifier().fit(X_fit, y[train_index[fit]])
        scores[held_out] = model.predict_proba(X_held_out)[:, 1]
    return scores


def main() -> None:

    dataframe = pd.read_csv(Path(__file__).with_name("chess_dataset.csv"))
    # Combine every game's moves before training so one prediction represents one whole game.
    features, labels = prepare_game_training_data(dataframe)
    game_ids = pd.Series(features.index, index=features.index, dtype="string")
    train_index, test_index = group_train_test_indices(features, labels, game_ids)
    X = features.to_numpy(dtype="float32", copy=True)
    y = labels.to_numpy(dtype="float32", copy=True)

    print("Scoring training games out of fold for consensus calibration...")
    oof = out_of_fold_scores(X, y, game_ids.to_numpy(), train_index)
    oof_path = save_oof_scores(
        "xgboost", features.index[train_index], y[train_index], oof
    )

    X_train, X_test, x_min, x_range_safe = prepare_min_max_splits(
        X, train_index, test_index
    )
    y_train, y_test = y[train_index], y[test_index]

    model = xgboost_classifier()
    print("Starting XGBoost model training...")
    model.fit(X_train, y_train)
    accuracy = (model.predict(X_test) == y_test).mean()
    print("XGBoost model accuracy: %.2f%%" % (accuracy * 100))

    save_feature_schema(features.columns.tolist())
    # The plain 0.5 cutoff until calibrate_consensus.py sets the chosen one.
    preprocessing_path = save_xgboost_preprocessing(
        features.columns.tolist(), x_min, x_range_safe
    )
    xgboost_path = model_artifact_path("xgboost_model.json")
    # Save the native XGBoost model for the live inference consumer.
    model.save_model(xgboost_path)

    tn, fp, fn, tp = confusion_matrix(y_test, model.predict(X_test).round()).ravel()

    false_positive_rate = fp / (fp + tn) if fp + tn else 0.0
    print(f"Saved XGBoost model to {xgboost_path}")
    print(f"Saved XGBoost preprocessing to {preprocessing_path}")
    print(f"Saved out-of-fold scores to {oof_path}")
    print(f"False Positive rate: {false_positive_rate}")
    print("Run calibrate_consensus.py to set the consensus decision cutoffs.")


if __name__ == "__main__":
    main()
