"""Check the player dataset before anything is trained on it.

* **Matching.** A model that sees only rating, speed, period and game count must
  not tell marked from unmarked players (AUC 0.45-0.55). Folds keep each marked
  player together with their partners: a partner left in the training data would
  otherwise give away that the similar player being tested has the other label.
* **Features.** 100 random games are recomputed from their PGN and must equal
  the stored rows exactly.
* **Leaks.** No game twice, no variants, and a count of the games that join a
  locked and a development player.

Locked players are counted, but never used in the matching model.

Usage (from ml-model/):
    ../.venv/bin/python validate_player_dataset.py
"""

import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from add_games import MOVE_FEATURES
from fetch_player_games import GAMES_PATH, read_lines
from match_players import PLAYERS_PATH, SPEEDS
from player_dataset import (
    CLOCK_COLUMNS,
    PLAYER_GAMES_PATH,
    extract,
    load_game_table,
    load_moves,
)


ALLOWED_AUC = (0.45, 0.55)
RECOMPUTED_GAMES = 100
REPEATS = 5
SEED = 0
RATING_BANDS = [0, 1800, 2000, 2200, 2400, 2600, 4000]


def usable_histories(
    players: pd.DataFrame, links: pd.DataFrame, table: pd.DataFrame
) -> pd.DataFrame:
    """Matching features of each player, from the games that are really usable."""
    games = links.merge(table, on="id", validate="many_to_one")
    games["rating"] = games["white_rating"].where(games["white_x"], games["black_rating"])
    for speed in SPEEDS:
        games[speed] = games["speed"] == speed
    summary = games.groupby("player").agg(
        games=("id", "size"),
        rating=("rating", "mean"),
        first=("date", "min"),
        middle=("date", "median"),
        last=("date", "max"),
        **{speed: (speed, "mean") for speed in SPEEDS},
    )
    return players.set_index("player")[["status", "split", "pair"]].join(summary)


def matching_auc(histories: pd.DataFrame, columns: list[str], model) -> list[float]:
    """Cross-validated AUC of marked vs unmarked, for several random foldings."""
    labels = (histories["status"] == "marked").to_numpy(dtype=int)
    aucs = []
    for seed in range(REPEATS):
        folds = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        scores = cross_val_predict(
            model, histories[columns], labels, groups=histories["pair"], cv=folds,
            method="predict_proba",
        )[:, 1]
        aucs.append(roc_auc_score(labels, scores))
    return aucs


def recomputed_mismatches(games: dict[str, dict], moves: pd.DataFrame) -> list[str]:
    """IDs of the games whose stored rows differ from a fresh computation."""
    columns = MOVE_FEATURES + CLOCK_COLUMNS
    stored = {game_id: group[columns].to_numpy() for game_id, group in moves.groupby("id")}
    wrong = []
    for game_id, game in games.items():
        result = extract(game)
        fresh = np.array([a + b for a, b in zip(result["rows"], result["clocks"], strict=True)])
        if not np.array_equal(fresh, stored[game_id]):
            wrong.append(game_id)
    return wrong


def main() -> None:
    table = load_game_table()
    links = pd.read_csv(PLAYER_GAMES_PATH, keep_default_na=False)
    players = pd.read_csv(PLAYERS_PATH, keep_default_na=False)
    histories = usable_histories(players, links, table)
    failures = []

    print(pd.crosstab(histories["status"], histories["split"], margins=True).to_string())
    print("\nUsable games per player")
    print(histories.groupby("status")["games"].describe().round(1).to_string())
    bands = pd.cut(histories["rating"], RATING_BANDS, right=False)
    print("\n" + pd.crosstab(bands, [histories["status"], histories["split"]]).to_string())
    main_speed = histories[SPEEDS].idxmax(axis=1)
    print("\n" + pd.crosstab(main_speed, [histories["status"], histories["split"]]).to_string())

    development = histories[histories["split"] == "development"]
    period = ["first", "middle", "last"]
    for name, model in {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "boosted trees": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05),
    }.items():
        aucs = matching_auc(development, ["rating", "games", *SPEEDS, *period], model)
        mean = float(np.mean(aucs))
        print(f"\nMatching check, {name}: AUC {mean:.3f} ({min(aucs):.3f}-{max(aucs):.3f})")
        for column in ["rating", "games", "blitz", *period]:
            alone = np.mean(matching_auc(development, [column], model))
            print(f"  {column} alone: {alone:.3f}")
        if not ALLOWED_AUC[0] <= mean <= ALLOWED_AUC[1]:
            failures.append(f"matching ({name})")

    chosen = set(table["id"].sample(RECOMPUTED_GAMES, random_state=SEED))
    games = {game["id"]: game for game in read_lines(GAMES_PATH) if game["id"] in chosen}
    moves = load_moves(table)
    wrong = recomputed_mismatches(games, moves[moves["id"].isin(chosen)])
    print(f"\n{len(games) - len(wrong)} of {RECOMPUTED_GAMES} recomputed games match exactly")
    if wrong or len(games) != RECOMPUTED_GAMES:
        failures.append("recomputed features")

    repeated = int(table["id"].duplicated().sum()) + int(links.duplicated(["player", "id"]).sum())
    print(f"{len(table)} games, {repeated} repeated")
    if repeated:
        failures.append("repeated games")
    print(f"{int(table['crosses_split'].sum())} games join a locked and a development player")
    no_clock = (moves.groupby("id")["clock_after"].min() < 0).sum()
    known_gap = (moves["gap"] >= 0).mean()
    print(f"{no_clock} games without clocks; gap known for {known_gap:.1%} of moves")
    sys.exit(f"FAILED: {', '.join(failures)}" if failures else 0)


if __name__ == "__main__":
    main()
