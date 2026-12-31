"""Test the player check on games where the engine help is known.

Data: ChessFraud (Linich et al., KDD 2026), CC BY 4.0,
https://huggingface.co/datasets/artemlepin/chess-fraud -- 505 five-minute
tournament games by 49 people who could ask a plugin for Stockfish's lines, with
every followed move labelled. Nothing is trained or tuned on it here.

**Fixed before the first result.** The shipped check scores every side exactly as
``player_verdict.py`` would (same PGN reader, engine search and models).

1. Per game: AUC of helped against unhelped sides, for each per-side model and for
   the check's per-game score, by rating (to 1800, 1800-2000, over 2000).
2. Per game: the share of helped sides above the 95th percentile of the unhelped
   sides of all ratings.
3. The same as 1 and 2 split by how much was helped (under or at least half the moves).
4. Per player, as the check is used: histories of 30 sides of one rating band,
   a given share of them helped, drawn with replacement; how often they are over
   the shipped cutoff. This treats sides of different people as one player.

Intervals resample participants, because one person's games are alike.

Usage (from ml-model/), with full.csv in player_data/chess_fraud/:
    ../.venv/bin/python evaluate_chess_fraud.py
"""

import io
import os

import chess
import chess.pgn
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from player_model import load_frozen
from player_split import DATA_DIRECTORY
from player_verdict import (
    VERDICT_DIRECTORY, analyse, find_stockfish, game_inputs, lay_out, read_game,
)


FOLDER = DATA_DIRECTORY / "chess_fraud"
BANDS = {"to 1800": (0, 1800), "1800-2000": (1800, 2000), "over 2000": (2000, 9999)}
SCORES = {"xgboost": "side_xgboost", "nnue": "side_nnue", "check, one game": "score"}
HISTORY = 30
HELPED_SHARES = (0.0, 0.25, 0.5, 1.0)
HISTORIES, DRAWS, SEED = 2000, 1000, 7


def as_pgn(moves: pd.DataFrame) -> str:
    """One game as Lichess would export it, from both players' rows."""
    moves = moves.sort_values("half_move")
    game = chess.pgn.Game()
    for _, row in moves.head(2).iterrows():
        color = row["player_color"].title()
        game.headers[color] = f"p{row['player_id']}"
        game.headers[f"{color}Elo"] = str(row["player_elo"])
    game.headers["Result"] = {"0.5-0.5": "1/2-1/2"}.get(
        moves["game_result"].iloc[0], moves["game_result"].iloc[0])
    game.headers["TimeControl"] = moves["time_control"].iloc[0]
    node = game
    for move, clock in zip(moves["move_player"], moves["clock_remaining_time"], strict=True):
        node = node.add_variation(chess.Move.from_uci(move))
        node.set_clock(clock)
    return str(game)


def read_sides(data: pd.DataFrame):
    """``(chosen games, their UCI move lists by game, one row of labels per side)``."""
    chosen, labels = [], []
    for source, moves in data.groupby(data["game_id"].str[:-2], sort=True):
        text = as_pgn(moves)
        for side, own in moves.groupby("game_id", sort=True):
            name = f"p{own['player_id'].iloc[0]}"
            found = read_game(chess.pgn.read_game(io.StringIO(text)), name)
            if isinstance(found, str):
                continue
            chosen.append(found)
            labels.append({
                "game": source, "side": side, "player": name,
                "rating": own["player_elo"].iloc[0],
                "helped": bool(own["is_cheating_player_game"].iloc[0]),
                "share": own["is_cheating_move"].mean(),
            })
    return chosen, pd.DataFrame(labels)


def interval(frame: pd.DataFrame, measure) -> str:
    """95% interval over resampled participants."""
    rng = np.random.default_rng(SEED)
    parts = [part for _, part in frame.groupby("player")]
    values = []
    for _ in range(DRAWS):
        sample = pd.concat([parts[i] for i in rng.integers(len(parts), size=len(parts))])
        if sample["helped"].nunique() == 2:
            values.append(measure(sample))
    low, high = np.quantile(values, [0.025, 0.975])
    return f"{low:.3f}-{high:.3f}"


def per_game(sides: pd.DataFrame) -> list[str]:
    unhelped = sides[~sides["helped"]]
    lines = []
    for name, column in SCORES.items():
        line = unhelped[column].quantile(0.95)
        lines.append(f"\n{name}")
        for band, (low, high) in BANDS.items():
            own = sides[(sides["rating"] > low) & (sides["rating"] <= high)]
            for part, keep in (("all helped", own["share"] >= 0),
                               ("under half", own["share"] < 0.5),
                               ("half or more", own["share"] >= 0.5)):
                chosen = own[~own["helped"] | (own["helped"] & keep)]
                auc = lambda x, c=column: roc_auc_score(x["helped"], x[c])
                helped = chosen[chosen["helped"]]
                lines.append(
                    f"  {band:<10} {part:<13} {len(helped):>3} helped, "
                    f"{(~chosen['helped']).sum():>3} not: AUC {auc(chosen):.3f} "
                    f"({interval(chosen, auc)}), above the line {(helped[column] > line).mean():.1%}")
    return lines


def histories(sides: pd.DataFrame, model) -> list[str]:
    rng = np.random.default_rng(SEED)
    lines = [f"\nHistories of {HISTORY} sides: share over the shipped cutoff {model.cutoff:.3f}"]
    for band, (low, high) in BANDS.items():
        own = sides[(sides["rating"] > low) & (sides["rating"] <= high)]
        pools = {helped: np.flatnonzero(own["helped"] == helped) for helped in (False, True)}
        for share in HELPED_SHARES:
            helped = round(share * HISTORY)
            rows = np.concatenate([
                np.r_[rng.choice(pools[True], helped), rng.choice(pools[False], HISTORY - helped)]
                for _ in range(HISTORIES)
            ])
            drawn = own.iloc[rows].assign(player=np.repeat(np.arange(HISTORIES), HISTORY))
            over = (model.scores(drawn) > model.cutoff).mean()
            lines.append(f"  {band:<10} {share:>4.0%} of games helped: {over:.1%}")
    return lines


def main() -> None:
    data = pd.read_csv(FOLDER / "full.csv")
    model, times, stored = load_frozen(VERDICT_DIRECTORY)
    chosen, labels = read_sides(data)
    # One engine pass per game; both sides share it.
    first = labels.reset_index().groupby("game")["index"].first()
    engine = analyse([chosen[i] for i in first], find_stockfish(), max(1, os.cpu_count() - 2),
                     lambda done, total: None)
    of_game = dict(zip(first.index, engine, strict=True))
    sides, moves = lay_out(chosen, [of_game[game] for game in labels["game"]])
    inputs = game_inputs(sides, moves, times, stored)
    inputs = inputs[["side_xgboost", "side_nnue", "side_xgboost_by_rating",
                     "side_nnue_by_rating", "time_spread", "moves"]]
    found = labels.join(inputs, how="inner")
    found["score"] = model.game_scores(found)
    found.to_csv(FOLDER / "scores.csv", index=False)
    lines = [f"{labels['game'].nunique()} games, {len(found)} sides judged of {len(labels)}: "
             f"{found['helped'].sum()} helped, {(~found['helped']).sum()} not, "
             f"{found['player'].nunique()} people"]
    text = "\n".join(lines + per_game(found) + histories(found, model)) + "\n"
    (FOLDER / "result.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
