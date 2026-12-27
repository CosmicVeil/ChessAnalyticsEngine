"""Collect games between a human and a strong engine account.

These are the only games where one side is *known* to be an engine and the
other a person: Lichess gives engine accounts the BOT title, and they play
openly. They become real one-sided labels for scoring one side of a game.

Casual games count too. People mostly play bots casually: asking for rated
games only left half of the bots without a single human opponent.

A capped number of games per bot keeps a few busy accounts from dominating, so
the next step can train on some bots and test on others.

Writes ``bot_games.jsonl`` and ``bot_fetches.jsonl``, like the player files.

Usage (from ml-model/):
    ../.venv/bin/python fetch_bot_games.py
"""

import argparse
import json

from fetch_player_games import FETCHES_PATH, GAMES_PATH, download, fetch_history, read_lines
from lichess_api import fetch


BOT_GAMES_PATH = GAMES_PATH.with_name("bot_games.jsonl")
BOT_FETCHES_PATH = FETCHES_PATH.with_name("bot_fetches.jsonl")
MIN_RATING = 2200
# Below this a rating says little about strength.
MIN_RATED_GAMES = 100
LOOK_BACK = 500  # Recent games to search for human opponents; most are bot games.
MAX_KEPT = 100
# Bots that do play people, but not often, are searched further back.
OCCASIONAL = range(4, MAX_KEPT)
DEEP_LOOK_BACK = 1500
DEEP_WINDOW_END = 1797811200000  # 2026-12-21 00:00 UTC, in milliseconds.


def strong_bots(users: list[dict]) -> list[str]:
    """BOT accounts with an established blitz or rapid rating of ``MIN_RATING``."""
    return [
        user["username"]
        for user in users
        if user.get("title") == "BOT"
        and not user.get("tosViolation")
        and any(
            perf.get("rating", 0) >= MIN_RATING and perf.get("games", 0) >= MIN_RATED_GAMES
            for perf in (user.get("perfs", {}).get(speed, {}) for speed in ("blitz", "rapid"))
        )
    ]


def bot_side(game: dict) -> str | None:
    """``"white"`` or ``"black"`` when exactly one side is a bot, else ``None``."""
    bots = [
        color
        for color, side in game["players"].items()
        if side.get("user", {}).get("title") == "BOT"
    ]
    people = [side for side in game["players"].values() if side.get("user")]
    return bots[0] if len(bots) == 1 and len(people) == 2 else None


def human_games(name: str, overrides: dict) -> list[dict]:
    """The bot's most recent standard games against people, labelled by side."""
    games = [
        game | {"bot_side": bot_side(game)}
        for game in fetch_history(name, overrides)
        if game["variant"] == "standard" and bot_side(game)
    ]
    return games[:MAX_KEPT]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--bots", type=int, default=500, help="online bots to consider")
    args = parser.parse_args()
    listing = fetch(f"/api/bot/online?nb={args.bots}", [], accept="application/x-ndjson")
    users = [json.loads(line) for line in listing.splitlines() if line.strip()]
    bots = strong_bots(users)
    print(f"{len(users)} bots online, {len(bots)} strong enough", flush=True)
    # Bots were rare in 2020, so their games are recent instead.
    jobs = {bot: {"max": LOOK_BACK, "until": None, "rated": None} for bot in bots}
    download(jobs, BOT_GAMES_PATH, BOT_FETCHES_PATH, human_games)
    found = {
        fetch["player"]: len(fetch["games"])
        for fetch in read_lines(BOT_FETCHES_PATH)
        if fetch["until"] is None
    }
    deeper = {
        bot: {"max": DEEP_LOOK_BACK, "until": DEEP_WINDOW_END, "rated": None}
        for bot, count in found.items()
        if count in OCCASIONAL
    }
    download(deeper, BOT_GAMES_PATH, BOT_FETCHES_PATH, human_games)


if __name__ == "__main__":
    main()
