"""Retrain the per-game models with move times, on games where the help is known.

The shipped per-game models cannot learn from time: almost none of their
training games has a clock, and the two classes come from different sources, so
any clock would mostly say where a game came from. ChessFraud (Linich et al.,
KDD 2026, CC BY 4.0, https://huggingface.co/datasets/artemlepin/chess-fraud)
has 505 five-minute games with every move's thinking time and whether engine
help was followed. Helped and unhelped games come from the same tournaments, so
a clock cannot give the source away.

**Fixed before the first result.**

* A game counts as helped when either side followed help on any move.
* The same XGBoost and NNUE code as the shipped models, with the same move
  features, once without time and once with two more columns per move: seconds
  spent and seconds left. ``time only`` uses those two and the move number.
* Players are split into groups, and a game is scored by models that never saw
  a game by either of its players. A by-game split would let a model recognise
  a person's tempo and learn who cheats instead of what cheating looks like.
* The score is the consensus, the lower of the two models' scores. Compared by
  AUC and by the share of helped games caught when 5% of unhelped ones are
  flagged. Intervals resample players.
* ``shipped`` is today's saved consensus, scored on the same games.

These games have now been used for training, so they cannot test this model or
any later one built from it.

Usage (from ml-model/), with full.csv in player_data/chess_fraud/:
    ../.venv/bin/python train_timed_game_model.py
"""

import argparse
import io
import multiprocessing
import os
import shutil
from pathlib import Path

import chess.pgn
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from add_engine_features import _start_engine, analyse_game
from add_games import MOVE_FEATURES, move_feature_rows


DATA_PATH = Path(__file__).with_name("player_data") / "chess_fraud" / "full.csv"
# A new folder: the shipped models in models/ are only read.
OUTPUT_DIRECTORY = Path(__file__).with_name("models") / "timed_game"
TIME_COLUMNS = ["seconds_spent", "seconds_left"]
PLAYER_GROUPS = 7
FALSE_POSITIVE_RATE = 0.05
DRAWS, SEED = 2000, 7


def moves_frame(data: pd.DataFrame, engine_rows: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(one row per move, one row per game)`` from ChessFraud's per-side rows."""
    from evaluate_chess_fraud import as_pgn

    moves, games = [], []
    for game_id, rows in data.groupby(data["game_id"].str[:-2], sort=True):
        rows = rows.sort_values("half_move")
        game = chess.pgn.read_game(io.StringIO(as_pgn(rows)))
        features, _ = move_feature_rows(game)
        engine = engine_rows[game_id]
        if not len(features) == len(engine) == len(rows):
            raise ValueError(f"moves do not line up for game {game_id}")
        frame = pd.DataFrame(features, columns=MOVE_FEATURES).join(pd.DataFrame(engine))
        frame["seconds_spent"] = rows["move_thinking_time"].to_numpy()
        frame["seconds_left"] = rows["clock_remaining_time"].to_numpy()
        frame["GameID"] = game_id
        sides = rows.groupby("player_color")
        players = sides["player_id"].first()
        frame["Cheating"] = int(rows["is_cheating_move"].any())
        moves.append(frame)
        games.append({
            "game": game_id, "white": players["white"], "black": players["black"],
            "helped": bool(rows["is_cheating_move"].any()),
            "share": sides["is_cheating_move"].mean().max(),
        })
    return pd.concat(moves, ignore_index=True), pd.DataFrame(games)


def variant_frame(moves: pd.DataFrame, variant: str) -> pd.DataFrame:
    if variant == "with time":
        return moves
    if variant == "without time":
        return moves.drop(columns=TIME_COLUMNS)
    if variant == "time only":
        return moves[["GameID", "Cheating", "move_number", *TIME_COLUMNS]]
    raise ValueError(f"unknown variant {variant}")


def player_splits(games: pd.DataFrame, groups: int = PLAYER_GROUPS, seed: int = SEED):
    """``(train, test)`` game positions; no player is on both sides of a split.

    Players are dealt into ``groups``. A game whose two players are in groups
    ``a`` and ``b`` is tested by the split that trains on games with nobody from
    either group, so every game is tested exactly once.
    """
    players = np.unique(games[["white", "black"]].to_numpy())
    order = np.random.default_rng(seed).permutation(len(players))
    group = {player: position % groups for position, player in zip(order, players)}
    white = games["white"].map(group).to_numpy()
    black = games["black"].map(group).to_numpy()
    for low in range(groups):
        for high in range(low, groups):
            test = (np.minimum(white, black) == low) & (np.maximum(white, black) == high)
            train = ~np.isin(white, (low, high)) & ~np.isin(black, (low, high))
            if test.any():
                yield np.flatnonzero(train), np.flatnonzero(test)


def held_out_scores(frame: pd.DataFrame, games: pd.DataFrame, workers: int) -> np.ndarray:
    """Every game's consensus score from models trained without its players."""
    splits = list(player_splits(games))
    jobs = [(frame, games["game"].to_numpy(), train, test) for train, test in splits]
    scores = np.full(len(games), np.nan)
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for (_, test), result in zip(splits, pool.map(_score_split, jobs, chunksize=1)):
            scores[test] = result
    return scores


def _score_split(job) -> np.ndarray:
    frame, game_order, train, test = job
    from train_nnue import fit_nnue, load_game_move_data, score_games
    import torch

    torch.set_num_threads(1)
    data = load_game_move_data(frame)
    if list(data.game_ids) != list(game_order):
        raise ValueError("games are not in the expected order")
    ensemble, _ = fit_nnue(data, train, log=lambda _: None)
    nnue = score_games(ensemble, data, test)
    return np.minimum(_xgboost_in_subprocess(data, train, test), nnue)


def _xgboost_in_subprocess(data, train, test) -> np.ndarray:
    """XGBoost and torch each bring an OpenMP runtime, so keep them apart."""
    import subprocess
    import sys
    import tempfile

    with tempfile.TemporaryDirectory() as folder:
        inputs, outputs = Path(folder) / "in.npz", Path(folder) / "out.npy"
        np.savez(inputs, features=data.features, labels=data.labels, train=train, test=test)
        subprocess.run([sys.executable, __file__, "--xgboost", str(inputs), str(outputs)],
                       check=True)
        return np.load(outputs)


def _xgboost_worker(inputs: str, outputs: str) -> None:
    from model_preprocessing import prepare_min_max_splits
    from train_xgboost import xgboost_classifier

    with np.load(inputs) as stored:
        features, labels = stored["features"], stored["labels"]
        train, test = stored["train"], stored["test"]
    X_train, X_test, _, _ = prepare_min_max_splits(features, train, test)
    model = xgboost_classifier().set_params(n_jobs=1).fit(X_train, labels[train])
    np.save(outputs, model.predict_proba(X_test)[:, 1])


def shipped_scores(moves: pd.DataFrame) -> np.ndarray:
    """Today's saved consensus. It ignores clocks and was not trained here."""
    import torch

    from compare_engines import _saved_xgboost_scores, in_xgboost_process
    from model_artifacts import MODELS_DIRECTORY, load_feature_schema
    from nnue_model import NNUE_MODEL_FILENAME, load_ensemble
    from train_nnue import load_game_move_data, score_games

    data = load_game_move_data(variant_frame(moves, "without time"))
    schema = load_feature_schema()
    order = [data.feature_schema.index(name) for name in schema]
    xgboost = in_xgboost_process(_saved_xgboost_scores, data.features[:, order])
    checkpoint = torch.load(MODELS_DIRECTORY / NNUE_MODEL_FILENAME, map_location="cpu")
    ensemble = load_ensemble(checkpoint, schema)
    # The shipped NNUE reads move columns in its own order.
    move_order = [data.move_columns.index(name) for name in ensemble.spec.move_columns]
    data.moves = data.moves[:, move_order]
    data.features = data.features[:, order]
    data.feature_schema = schema
    return np.minimum(xgboost, score_games(ensemble, data, np.arange(len(data.labels))))


def caught_at(labels: np.ndarray, scores: np.ndarray, rate: float = FALSE_POSITIVE_RATE) -> float:
    """Share of helped games above the line that flags ``rate`` of unhelped ones."""
    labels = np.asarray(labels, dtype=bool)
    line = np.quantile(scores[~labels], 1 - rate, method="higher")
    return float((scores[labels] > line).mean())


def resamples(games: pd.DataFrame, draws: int = DRAWS, seed: int = SEED):
    """Game positions drawn by resampling players: a game follows its two players."""
    players = np.unique(games[["white", "black"]].to_numpy())
    index = {player: position for position, player in enumerate(players)}
    white = games["white"].map(index).to_numpy()
    black = games["black"].map(index).to_numpy()
    rng = np.random.default_rng(seed)
    for _ in range(draws):
        counts = np.bincount(rng.integers(len(players), size=len(players)), minlength=len(players))
        yield np.repeat(np.arange(len(games)), counts[white] + counts[black])


def report(games: pd.DataFrame, scores: dict[str, np.ndarray]) -> str:
    labels = games["helped"].to_numpy()
    samples = [s for s in resamples(games) if 0 < labels[s].sum() < len(s)]
    measures = {"AUC": roc_auc_score, f"caught at {FALSE_POSITIVE_RATE:.0%}": caught_at}
    lines = [f"{len(games)} games ({labels.sum()} helped), "
             f"{len(np.unique(games[['white', 'black']].to_numpy()))} players"]
    for name, measure in measures.items():
        lines.append(f"\n{name}")
        drawn = {}
        for variant, value in scores.items():
            drawn[variant] = np.array([measure(labels[s], value[s]) for s in samples])
            low, high = np.quantile(drawn[variant], [0.025, 0.975])
            lines.append(f"  {variant:<13} {measure(labels, value):.3f} ({low:.3f} to {high:.3f})")
        gain = drawn["with time"] - drawn["without time"]
        low, high = np.quantile(gain, [0.025, 0.975])
        lines.append(
            f"  time adds {measure(labels, scores['with time']) - measure(labels, scores['without time']):+.3f}"
            f" ({low:+.3f} to {high:+.3f})")
    for title, part in (("under half of a side's moves helped", games["share"] < 0.5),
                        ("half or more", games["share"] >= 0.5)):
        keep = ~labels | (labels & part.to_numpy())
        lines.append(f"\nAUC, {title}: " + ", ".join(
            f"{variant} {roc_auc_score(labels[keep], value[keep]):.3f}"
            for variant, value in scores.items()))
    return "\n".join(lines) + "\n"


def save_final(moves: pd.DataFrame) -> None:
    """One timed model fitted on every game, kept apart from the shipped ones."""
    import torch

    from model_artifacts import save_feature_schema
    from nnue_model import NNUE_MODEL_FILENAME, build_checkpoint
    from train_nnue import NNUETrainingConfig, fit_nnue, load_game_move_data

    data = load_game_move_data(moves)
    every = np.arange(len(data.labels))
    config = NNUETrainingConfig()
    ensemble, info = fit_nnue(data, every, config, log=lambda _: None)
    save_feature_schema(data.feature_schema, OUTPUT_DIRECTORY)
    torch.save(build_checkpoint(ensemble, config.accumulator_size, config.hidden_size,
                                {"threshold": info["threshold"]}),
               OUTPUT_DIRECTORY / NNUE_MODEL_FILENAME)
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        pool.apply(_save_xgboost, (data.features, data.labels, data.feature_schema))


def _save_xgboost(features, labels, schema) -> None:
    from model_preprocessing import prepare_min_max_splits, save_xgboost_preprocessing
    from train_xgboost import xgboost_classifier

    every = np.arange(len(labels))
    X, _, minimum, safe_range = prepare_min_max_splits(features, every, every)
    model = xgboost_classifier().fit(X, labels)
    save_xgboost_preprocessing(schema, minimum, safe_range, OUTPUT_DIRECTORY)
    model.save_model(OUTPUT_DIRECTORY / "xgboost_model.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    parser.add_argument("--xgboost", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.xgboost:
        _xgboost_worker(*args.xgboost)
        return

    data = pd.read_csv(DATA_PATH)
    jobs = [(game_id, rows.sort_values("half_move")["move_player"].tolist())
            for game_id, rows in data.groupby(data["game_id"].str[:-2], sort=True)]
    with multiprocessing.get_context("spawn").Pool(
        args.workers, initializer=_start_engine, initargs=(shutil.which("stockfish"),)
    ) as pool:
        engine = dict(pool.map(analyse_game, jobs, chunksize=2))
    # moves_frame's PGN helper loads XGBoost, which must not share this process with torch.
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        moves, games = pool.apply(moves_frame, (data, engine))
    print(f"analysed {len(games)} games, {len(moves)} moves", flush=True)

    scores = {"shipped": shipped_scores(moves)}
    for variant in ("without time", "with time", "time only"):
        scores[variant] = held_out_scores(variant_frame(moves, variant), games, args.workers)
        print(f"scored: {variant}", flush=True)

    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    games.assign(**scores).to_csv(OUTPUT_DIRECTORY / "scores.csv", index=False)
    text = report(games, scores)
    (OUTPUT_DIRECTORY / "result.txt").write_text(text, encoding="utf-8")
    print(text, flush=True)
    save_final(moves)
    print(f"saved the timed models to {OUTPUT_DIRECTORY}")


if __name__ == "__main__":
    main()
