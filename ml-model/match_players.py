"""Choose unmarked players who resemble the marked ones in everything but the mark.

If marked players were stronger, or played faster games, a model could separate
the groups without looking at cheating. So each marked player gets two unmarked
partners (a **matched case-control design**) from the same split, so a group
never straddles the locked test set. Within a group everyone's history is then
cut to the same shape:

* one speed, the one the marked player plays most;
* one end date, the earliest "last game" in the group;
* one number of games, at most 50.

Fetching partners up to the marked player's last game was not enough. Their own
last game is then always the earlier one, and that alone gave an AUC of 0.63.

Cutting costs games, so marked players are topped up with older ones, and
partners must have been seen playing just before the marked player's last game.
That rule favours very active players, whose 50 games span fewer days, so
partners are also chosen by activity and assigned by how long their games span.

Downloaded partners are shared: the best overall assignment is found every
time, so a player fetched for one marked player may end up with another.

Lichess decides what a partner really has, so this runs as a loop. Each run
assigns the partners downloaded so far, and writes requests for the ones still
missing to ``partner_jobs.csv``:

    ../.venv/bin/python match_players.py
    ../.venv/bin/python fetch_player_games.py --jobs player_data/partner_jobs.csv

Some marked players run out of candidates. Fitting names whose status is not
known yet are then written to ``names_to_look_up.txt``, for
``fetch_player_labels.py --names``.

``players.csv`` holds the players of every complete group so far, and
``chosen_games.csv`` the games that form their histories.

Two other modes write inputs for the fetch scripts:
``--opponents`` lists the names seen in downloaded games, to find more marked
players, and ``--top-up`` lists the older games to add for marked players.
"""

import argparse
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from fetch_player_games import FETCHES_PATH, GAMES_PATH, read_lines
from fetch_player_labels import LABELS_PATH, USERNAME
from lichess_api import excluded_names
from player_split import DATA_DIRECTORY, load_explored, player_split


SAMPLE_PATH = Path(__file__).resolve().parents[1] / "data" / "sample.pgn"
PAIRS_PATH = DATA_DIRECTORY / "pairs.csv"
JOBS_PATH = DATA_DIRECTORY / "partner_jobs.csv"
PLAYERS_PATH = DATA_DIRECTORY / "players.csv"
TOP_UP_PATH = DATA_DIRECTORY / "top_up_jobs.csv"
CHOSEN_PATH = DATA_DIRECTORY / "chosen_games.csv"
NAMES_PATH = DATA_DIRECTORY / "names_to_look_up.txt"
PARTNERS = 2
NAMES_PER_GAP = 10  # Unknown names to look up for each missing partner.
MIN_GAMES = 10
MAX_GAMES = 50
SPARE_MARKED_GAMES = 30  # To lose when the group's end date is applied.
SPARE_PARTNER_GAMES = 10
MIN_KEPT_SHARE = 0.8
MAX_SPAN_DIFFERENCE = 2.0  # In doublings of the time the games span.
SHORTEST_SPAN = 3600 * 1000  # An hour; below it, ratios of spans are noise.
MAX_RATING_DIFFERENCE = 50
SEEN_WITHIN = 2 * 24 * 3600 * 1000  # Two days, in milliseconds.
SPEEDS = ["blitz", "rapid", "classical"]
SEED = 0
HEADER = re.compile(r'\[(\w+) "(.*)"\]')


def speed_of(time_control: str) -> str:
    """Lichess's speed names, from the estimated length of a 40-move game."""
    match = re.fullmatch(r"(\d+)\+(\d+)", time_control)
    if not match:
        return ""
    seconds = int(match[1]) + 40 * int(match[2])
    return "bullet" if seconds < 180 else "blitz" if seconds < 480 else (
        "rapid" if seconds < 1500 else "classical"
    )


def sample_sightings(lines) -> list[tuple]:
    """``(player, rating, speed, date in ms, is bot)`` for both sides of each PGN game."""
    sightings, headers = [], {}

    def finish():
        rated = all(headers.get(f"{color}Elo", "").isdigit() for color in ("White", "Black"))
        if not rated or "?" in headers.get("Date", "?"):
            return
        date = pd.Timestamp(headers["Date"].replace(".", "-")).value // 10**6
        speed = speed_of(headers.get("TimeControl", ""))
        for color in ("White", "Black"):
            sightings.append(
                (headers[color].lower(), int(headers[f"{color}Elo"]), speed, date,
                 headers.get(f"{color}Title") == "BOT")
            )

    for line in lines:
        match = HEADER.match(line) if line.startswith("[") else None
        if match:
            if match[1] == "Event" and headers:
                finish()
                headers = {}
            headers[match[1]] = match[2]
    finish()
    return sightings


def game_sightings(games) -> list[tuple]:
    """The same tuples from downloaded Lichess games."""
    return [
        (side["user"]["id"], side["rating"], game["speed"], game["createdAt"],
         side["user"].get("title") == "BOT")
        for game in games
        for side in game["players"].values()
        if side.get("user") and "rating" in side
    ]


def is_usable(game: dict) -> bool:
    """A cheap version of the dataset's own checks, to count games correctly."""
    return game["variant"] == "standard" and " " in game["moves"]


def histories(fetches, sightings_by_game: dict[str, list[tuple]]) -> dict[str, pd.DataFrame]:
    """Each downloaded player's own games, newest first.

    ``sightings_by_game`` holds the usable games only.
    """
    rows = {
        (sighting[0], game_id): sighting[1:]
        for fetch in fetches
        for game_id in fetch["games"]
        for sighting in sightings_by_game.get(game_id, ())
        if sighting[0] == fetch["player"].lower()
    }
    frame = pd.DataFrame(
        [(player, game_id, *rest) for (player, game_id), rest in rows.items()],
        columns=["player", "id", "rating", "speed", "date", "bot"],
    ).sort_values("date", ascending=False, kind="stable")
    return dict(tuple(frame.groupby("player")))


def main_speed_games(games: pd.DataFrame) -> pd.DataFrame:
    """Only the games in the speed this player plays most."""
    return games[games["speed"] == games["speed"].mode()[0]]


class History:
    """A player's games in one speed as arrays, newest first, for fast matching."""

    def __init__(self, games: pd.DataFrame):
        self.dates = games["date"].to_numpy()
        self.rating_sums = np.concatenate([[0], np.cumsum(games["rating"].to_numpy())])

    def before(self, end: int) -> int:
        """How many of the newest games are too new for this end date."""
        return int(np.searchsorted(-self.dates, -end))

    def rating(self, start: int, count: int) -> float:
        return (self.rating_sums[start + count] - self.rating_sums[start]) / count

    def span(self, start: int, count: int) -> int:
        return max(SHORTEST_SPAN, int(self.dates[start] - self.dates[start + count - 1]))


def mismatch_cost(marked: History, partner: History) -> float:
    """How different two players look once cut to one shape; infinite if too much."""
    end = min(marked.dates[0], partner.dates[0])
    skip_marked, skip_partner = marked.before(end), partner.before(end)
    count = min(
        MAX_GAMES, len(marked.dates) - skip_marked, len(partner.dates) - skip_partner
    )
    kept_share = count / min(MAX_GAMES, len(marked.dates))
    if count < MIN_GAMES or kept_share < MIN_KEPT_SHARE:
        return math.inf
    rating = abs(marked.rating(skip_marked, count) - partner.rating(skip_partner, count))
    span = abs(math.log2(marked.span(skip_marked, count) / partner.span(skip_partner, count)))
    if rating > MAX_RATING_DIFFERENCE or span > MAX_SPAN_DIFFERENCE:
        return math.inf
    # Each part runs from 0 (identical) to 1 (barely allowed).
    lost = (1 - kept_share) / (1 - MIN_KEPT_SHARE)
    return rating / MAX_RATING_DIFFERENCE + span / MAX_SPAN_DIFFERENCE + lost


def assign_partners(
    marked: dict[str, History], partners: dict[str, History]
) -> dict[str, list[str]]:
    """Up to ``PARTNERS`` for each marked player, with the least total mismatch."""
    names, others = list(marked), list(partners)
    assigned = {name: [] for name in names}
    if not names or not others:
        return assigned
    costs = np.array(
        [[mismatch_cost(marked[name], partners[other]) for other in others] for name in names]
    )
    # Far above any real cost, so a possible match always beats an impossible one.
    solvable = np.where(np.isfinite(costs), costs, 1000.0)
    rows, columns = linear_sum_assignment(np.repeat(solvable, PARTNERS, axis=0))
    for row, column in zip(rows, columns, strict=True):
        if np.isfinite(costs[row // PARTNERS, column]):
            assigned[names[row // PARTNERS]].append(others[column])
    return assigned


def cut_to_one_shape(group: list[pd.DataFrame]) -> list[pd.DataFrame]:
    """Give a group the same speed, end date and number of games."""
    speed = group[0]["speed"].iloc[0]
    group = [games[games["speed"] == speed] for games in group]
    end = min(games["date"].max() for games in group)
    group = [games[games["date"] <= end] for games in group]
    count = min(MAX_GAMES, *(len(games) for games in group))
    return [games.head(count) for games in group]


def choose_partners(
    marked: pd.DataFrame, activity: float, split: str, count: int, candidates: pd.DataFrame
) -> list[str]:
    """The ``count`` nearest in rating and activity among those playing at the same time.

    ``candidates`` has one row per sighting, sorted by date. ``activity`` is
    log2 of the number of games in ``data/sample.pgn``.
    """
    last = marked["date"].max()
    start, end = candidates["date"].searchsorted([last - SEEN_WITHIN, last])
    recent = candidates.iloc[start:end]
    recent = recent[(recent["speed"] == marked["speed"].iloc[0]) & (recent["split"] == split)]
    players = recent.groupby("player").agg({"rating": "mean", "activity": "first"})
    rating = (players["rating"] - marked["rating"].head(MAX_GAMES).mean()).abs()
    distance = rating / (MAX_RATING_DIFFERENCE / 2) + (players["activity"] - activity).abs()
    return distance[rating <= MAX_RATING_DIFFERENCE].nsmallest(count).index.tolist()


def top_up_jobs(marked: dict[str, pd.DataFrame], fetches: list[dict]) -> pd.DataFrame:
    """Older games for the marked players whose only window so far was full."""
    windows = {}
    for fetch in fetches:
        windows.setdefault(fetch["player"].lower(), []).append(len(fetch["games"]))
    rows = [
        (player, int(games["date"].min()), MAX_GAMES + SPARE_MARKED_GAMES - len(games),
         games["speed"].iloc[0])
        for player, games in marked.items()
        if windows[player] == [MAX_GAMES]
    ]
    return pd.DataFrame(rows, columns=["player", "until", "max", "perfType"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--opponents", action="store_true")
    mode.add_argument("--top-up", action="store_true")
    args = parser.parse_args()

    by_game = {
        game["id"]: game_sightings([game]) for game in read_lines(GAMES_PATH) if is_usable(game)
    }
    columns = ["player", "rating", "speed", "date", "bot"]
    seen = pd.DataFrame([row for rows in by_game.values() for row in rows], columns=columns)
    if args.opponents:
        names = sorted(name for name in seen["player"].unique() if USERNAME.fullmatch(name))
        (DATA_DIRECTORY / "opponents.txt").write_text("\n".join(names) + "\n")
        print(f"{len(names)} names seen in downloaded games")
        return

    explored, excluded = load_explored(), excluded_names()
    labels = pd.read_csv(LABELS_PATH, keep_default_na=False)
    status = dict(zip(labels["player"].str.lower(), labels["status"], strict=True))
    fetches = list(read_lines(FETCHES_PATH))
    fetched = histories(fetches, by_game)
    marked = {
        player: main_speed_games(games)
        for player, games in fetched.items()
        if status[player] == "marked" and not games["bot"].any()
    }
    if args.top_up:
        jobs = top_up_jobs(marked, fetches)
        jobs.to_csv(TOP_UP_PATH, index=False)
        print(f"{len(jobs)} marked players to top up")
        return
    marked = {player: games for player, games in marked.items() if len(games) >= MIN_GAMES}
    split = {player: player_split(player, explored) for player in marked}

    pairs = pd.DataFrame(columns=["player", "marked", "until", "max", "perfType"])
    if PAIRS_PATH.exists():
        pairs = pd.read_csv(PAIRS_PATH, keep_default_na=False)
    attempted = {fetch["player"].lower() for fetch in fetches}
    waiting = pairs.loc[~pairs["player"].isin(attempted), "marked"].value_counts()
    unmarked = {
        player: games
        for player, games in fetched.items()
        if status.get(player) == "ok" and not games["bot"].any()
    }
    good = {}
    for part in ("development", "locked"):
        for speed in SPEEDS:
            good |= assign_partners(
                {
                    name: History(games)
                    for name, games in marked.items()
                    if split[name] == part and games["speed"].iloc[0] == speed
                },
                {
                    name: History(games[games["speed"] == speed])
                    for name, games in unmarked.items()
                    if player_split(name, explored) == part and (games["speed"] == speed).any()
                },
            )

    with SAMPLE_PATH.open(encoding="utf-8", errors="replace") as handle:
        sample = pd.DataFrame(sample_sightings(handle), columns=columns)
    activity = np.log2(1 + sample.groupby("player").size())
    candidates = pd.concat([sample, seen]).sort_values("date", kind="stable")
    bots = set(candidates.loc[candidates["bot"], "player"])
    used = set(pairs["player"]) | attempted | bots | excluded
    candidates = candidates[
        candidates["player"].map(status).isin(["ok", np.nan])
        & ~candidates["player"].isin(used)
        & candidates["player"].map(lambda name: bool(USERNAME.fullmatch(name)))
    ]
    splits = {name: player_split(name, explored) for name in candidates["player"].unique()}
    candidates = candidates.assign(
        split=candidates["player"].map(splits),
        activity=candidates["player"].map(activity).fillna(0),
    )
    known = candidates["player"].map(status).eq("ok")
    candidates, unknown = candidates[known], candidates[~known]

    new, taken, unknown_names = [], set(), set()
    # A fixed shuffle, so no kind of player gets first pick.
    for name in pd.Series(sorted(marked)).sample(frac=1, random_state=SEED):
        missing = PARTNERS - len(good[name]) - waiting.get(name, 0)
        if missing <= 0:
            continue
        games = marked[name]
        size = min(MAX_GAMES, len(games)) + SPARE_PARTNER_GAMES
        # Ask for more than needed, since another player may have taken them.
        nearest = choose_partners(
            games, activity.get(name, 0), split[name], missing + 20, candidates
        )
        found = [player for player in nearest if player not in taken][:missing]
        if len(found) < missing:
            wanted = NAMES_PER_GAP * (missing - len(found))
            unknown_names.update(
                choose_partners(games, activity.get(name, 0), split[name], wanted, unknown)
            )
        for player in found:
            taken.add(player)
            new.append(
                (player, name, games["date"].max() + 1, size, games["speed"].iloc[0])
            )
    # Everyone ever requested stays in the file, so nobody is requested twice.
    pairs = pd.concat([pairs, pd.DataFrame(new, columns=pairs.columns)], ignore_index=True)
    pairs.to_csv(PAIRS_PATH, index=False)
    jobs = pairs[~pairs["player"].isin(attempted)]
    jobs.to_csv(JOBS_PATH, index=False)
    NAMES_PATH.write_text("".join(f"{name}\n" for name in sorted(unknown_names)))

    players, chosen = [], []
    for name, partners in good.items():
        if len(partners) < PARTNERS:
            continue
        members = [name, *partners[:PARTNERS]]
        cut = cut_to_one_shape([marked[name], *(fetched[player] for player in members[1:])])
        if len(cut[0]) < MIN_GAMES:
            continue
        for player, games in zip(members, cut, strict=True):
            players.append((player, status[player], split[name], name))
            chosen += [(player, game_id) for game_id in games["id"]]
    players = pd.DataFrame(players, columns=["player", "status", "split", "pair"])
    chosen = pd.DataFrame(chosen, columns=["player", "id"])
    players.to_csv(PLAYERS_PATH, index=False)
    chosen.to_csv(CHOSEN_PATH, index=False)
    print(
        f"{len(marked)} marked players with {MIN_GAMES}+ games; "
        f"{sum(map(len, good.values()))} good partners, {len(jobs)} to fetch, "
        f"{len(unknown_names)} names to look up\n"
        f"{len(players)} players in complete groups, {len(chosen)} games in their histories, "
        f"median {chosen.groupby('player').size().median()}"
    )
    print(pd.crosstab(players["status"], players["split"]).to_string())


if __name__ == "__main__":
    main()
