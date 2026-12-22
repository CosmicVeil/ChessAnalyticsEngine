"""List the games behind one player's score, so that a person can check them.

A game's contribution is how much the player's score would drop without it. The
wording stays with what was measured: how unusual the play was for this rating
and these positions. It is never a verdict, and strong honest games exist.

Only players in the dataset have scored games. Locked players are refused until
the locked set has been opened. Development players helped to fit the frozen
model, so their scores here can differ a little from the out-of-fold ones.

Usage (from ml-model/):
    ../.venv/bin/python player_report.py PLAYER --games 10
"""

import argparse

import numpy as np
import pandas as pd

from evaluate_players import LOCKED_RESULT_PATH, load_history, scored_games
from player_model import MIN_SCORED_GAMES, NOT_ENOUGH, PlayerModel, load_frozen
from side_moves import PLAYERS_PATH


def how_rare(score: float, ok_scores: list[float]) -> str:
    """Where the score lies among ok players, without claiming more than was seen."""
    above = int((np.asarray(ok_scores) >= score).sum())
    if above == 0:
        return f"higher than all {len(ok_scores)} ok players it was compared with"
    return f"reached by {above} of {len(ok_scores)} ok players ({above / len(ok_scores):.1%})"


def evidence_words(evidence: float) -> str:
    """``evidence`` is minus the base-10 logarithm of the rarity among ok sides."""
    return f"about 1 in {10 ** min(evidence, 4):,.0f} ok games" + (
        " or rarer" if evidence >= 4 else ""
    )


def describe(player: str, games: pd.DataFrame, model: PlayerModel, ok_scores, top: int) -> str:
    judged = model.judge(games).loc[player]
    lines = [f"{player}: {judged['answer']} ({judged['games']} scored games)"]
    if judged["answer"] == NOT_ENOUGH:
        return "\n".join([*lines, f"At least {MIN_SCORED_GAMES} scored games are needed."])
    lines.append(f"Score {judged['score']:.2f}, cutoff {model.cutoff:.2f}: "
                 f"{how_rare(judged['score'], ok_scores)}.")
    if games["provisional"].any():
        lines.append(
            f"Caution: {games['provisional'].sum()} games were played on a provisional rating. "
            "Underrated newcomers score higher without any help."
        )
    ranked = games.assign(part=model.contributions(games)).nlargest(top, "part")
    if judged["score"] > model.cutoff >= judged["score"] - ranked["part"].iloc[0]:
        # True of 15 of 16 flagged ok development players, but 36 of 249 marked ones.
        lines.append(
            "Caution: one game decides this. Without the first game below, the score would "
            "not pass the cutoff."
        )
    usual = model.centre[1]
    lines += ["", "Games that raise the score most (evidence to look at, not proof):"]
    for game in ranked.itertuples():
        color = "white" if game.white else "black"
        pace = "no clock times" if np.isnan(game.time_spread) else (
            f"thinking times {'more' if game.time_spread < usual else 'less'} even than average")
        lines.append(
            f"  https://lichess.org/{game.id}/{color}  {game.part:+.3f}  "
            f"move quality seen in {evidence_words(game.evidence)}; {pace}; {game.moves} moves"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("player")
    parser.add_argument("--games", type=int, default=10)
    args = parser.parse_args()
    name = args.player.lower()
    splits = pd.read_csv(PLAYERS_PATH, keep_default_na=False).set_index("player")["split"]
    if name not in splits.index:
        raise SystemExit("no scored games for this player")
    if splits[name] == "locked" and not LOCKED_RESULT_PATH.exists():
        raise SystemExit("this player is in the locked set, which has not been opened")

    model, times, stored = load_frozen()
    sides, moves = load_history(splits[name])
    wanted = (sides["player"] == name).to_numpy()
    spread = times.spread(moves[wanted[moves["side"]]], len(sides))
    games = scored_games(sides, spread)
    games = games[games["player"] == name]
    if games.empty:
        raise SystemExit("no scored games for this player")
    print(describe(name, games, model, stored["ok_scores"], args.games))


if __name__ == "__main__":
    main()
