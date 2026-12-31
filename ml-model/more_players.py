"""Collect more development players for the player check.

The first dataset left marked players without partners, mostly because
``data/sample.pgn`` holds few games below 1800. This finds partners for them in a
general Lichess dump (July 1 2020, one day after the first dataset's window),
looks up more players for further marked ones, and matches and cuts every group
as in ``match_players.py``.

Never taken: players of the first dataset, of the first final test set
(``--final``), and names in ``--reserved`` (the second final test set). The
check runs again on the finished list, so a late reservation still counts.

Everything is written to ``player_data/more_players/``, which git ignores,
because it names players Lichess marked. Each step resumes where it stopped.

Usage (from ml-model/):
    python more_players.py marked      # histories of marked players
    python more_players.py lookup      # account statuses of new names
    python more_players.py partners    # histories of unmarked candidates
    python more_players.py freeze      # match, check overlaps, write the list
"""

import argparse
import csv
import hashlib
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import match_players as match
from fetch_player_games import download, read_lines
from fetch_player_labels import BATCH_SIZE, PAUSE_SECONDS, USERNAME, account_status, fetch_users
from lichess_api import excluded_names
from player_split import DATA_DIRECTORY


OUT = DATA_DIRECTORY / "more_players"
SEED = 1
NEW_NAME_MAX_RATING = 1900  # Stronger new names are left to the final test set.
ASSIGNMENT_ROUNDS = 30
CANDIDATES = 3  # Per marked player; two are kept.
COLUMNS = ["player", "rating", "speed", "date", "bot"]


def rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as lines:
        return list(csv.DictReader(lines))


def forbidden(final: Path, reserved: Path) -> set[str]:
    """Names that may never enter this data."""
    names = {row["player"].lower() for row in rows(DATA_DIRECTORY / "players.csv")}
    names |= {row["player"].lower() for row in rows(final / "players.csv")}
    if reserved.exists():
        names |= set(reserved.read_text(encoding="utf-8").lower().split())
    return names | excluded_names()


def statuses(final: Path) -> dict[str, str]:
    """Every status known so far: first dataset, first final test, this run."""
    known = {}
    for path in (DATA_DIRECTORY / "player_labels.csv", final / "labels.csv", OUT / "labels.csv"):
        known |= {row["player"].lower(): row["status"] for row in rows(path)}
    return known


def dump_sightings(dump: Path) -> pd.DataFrame:
    """Non-bullet sightings in the dump, cached because parsing takes a minute."""
    cache = OUT / "dump_sightings.csv"
    if not cache.exists():
        with dump.open(encoding="utf-8", errors="replace") as lines:
            seen = pd.DataFrame(match.sample_sightings(lines), columns=COLUMNS)
        seen[seen["speed"].isin(match.SPEEDS)].to_csv(cache, index=False)
    return pd.read_csv(cache, keep_default_na=False)


def fetched() -> dict[str, pd.DataFrame]:
    """Histories from the first dataset's leftovers and from this run."""
    fetches, by_game = [], {}
    for prefix in ("old_", ""):
        fetches += read_lines(OUT / f"{prefix}fetches.jsonl")
        for game in read_lines(OUT / f"{prefix}games.jsonl"):
            if match.is_usable(game):
                by_game[game["id"]] = match.game_sightings([game])
    found = match.histories(fetches, by_game)
    return {name: games for name, games in found.items() if not games["bot"].any()}


def marked_histories(histories, status, banned) -> dict[str, pd.DataFrame]:
    marked = {
        name: match.main_speed_games(games) for name, games in histories.items()
        if status.get(name) == "marked" and name not in banned
    }
    return {name: games for name, games in marked.items() if len(games) >= match.MIN_GAMES}


def attempted() -> set[str]:
    return {
        record["player"].lower()
        for prefix in ("old_", "") for record in read_lines(OUT / f"{prefix}fetches.jsonl")
    }


def fetch_marked(status, banned) -> None:
    names = sorted(
        name for name, state in status.items()
        if state == "marked" and name not in banned and name not in attempted()
    )
    size = match.MAX_GAMES + match.SPARE_MARKED_GAMES
    download({name: {"max": size} for name in names}, OUT / "games.jsonl", OUT / "fetches.jsonl")


def look_up(seen: pd.DataFrame, status, banned, used: set[str], count: int) -> None:
    """Statuses of ``count`` random new names below the rating limit."""
    middle = seen.groupby("player")["rating"].median()
    skip = banned | used | set(seen.loc[seen["bot"], "player"])
    names = sorted(
        name for name in middle.index[middle < NEW_NAME_MAX_RATING]
        if name not in skip and USERNAME.fullmatch(name)
    )
    random.Random(SEED).shuffle(names)
    todo = [name for name in names[:count] if name not in status]
    print(f"{len(names)} new names, {len(todo)} to look up", flush=True)
    path = OUT / "labels.csv"
    for start in range(0, len(todo), BATCH_SIZE):
        batch = todo[start:start + BATCH_SIZE]
        users = fetch_users(batch)
        fresh = not path.exists()
        with path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            if fresh:
                writer.writerow(["player", "status"])
            writer.writerows((name, account_status(users.get(name))) for name in batch)
        time.sleep(PAUSE_SECONDS)


def daily_rate(games: pd.DataFrame) -> float:
    span = max(1.0, (games["date"].max() - games["date"].min()) / 86_400_000)
    return len(games) / span


def partner_jobs(marked, histories, candidates: pd.DataFrame, assigned) -> dict[str, dict]:
    """Nearest unfetched candidates, in rating first and then in activity.

    ``candidates`` has one row per player and speed: rating and games that day.
    """
    done, jobs = attempted(), {}
    pools = {
        speed: group.set_index("player")
        for speed, group in candidates[~candidates["player"].isin(done)].groupby("speed")
    }
    for name in pd.Series(sorted(marked)).sample(frac=1, random_state=SEED):
        # Someone with both partners needs none; the rest get spare ones too.
        missing = match.PARTNERS - len(assigned.get(name, []))
        if not missing:
            continue
        games = marked[name]
        pool = pools.get(games["speed"].iloc[0])
        if pool is None:
            continue
        own = games.head(match.MAX_GAMES)
        rating = (pool["rating"] - own["rating"].mean()).abs()
        activity = (np.log2(1 + pool["games"]) - np.log2(1 + daily_rate(own))).abs()
        distance = rating / (match.MAX_RATING_DIFFERENCE / 2) + activity
        near = distance[rating <= match.MAX_RATING_DIFFERENCE].nsmallest(60).index
        for partner in [p for p in near if p not in jobs][:missing + CANDIDATES - match.PARTNERS]:
            jobs[partner] = {
                "until": int(games["date"].max()) + 1,
                "max": min(match.MAX_GAMES, len(games)) + match.SPARE_PARTNER_GAMES,
                "perfType": games["speed"].iloc[0],
            }
    return jobs


def assign_speed(marked, unmarked) -> dict[str, list[str]]:
    """The best partners in one speed whose games still overlap as a group.

    Partners are paired one by one, but a group is cut to its earliest end date.
    A partner who stopped long before the other one can leave too few games, so
    such a pairing is ruled out and everyone is assigned again.
    """
    names, others = list(marked), list(unmarked)
    good = {name: [] for name in names}
    if not names or not others:
        return good
    own = {name: match.History(games) for name, games in marked.items()}
    theirs = {name: match.History(games) for name, games in unmarked.items()}
    costs = np.array(
        [[match.mismatch_cost(own[n], theirs[o]) for o in others] for n in names])
    for _ in range(ASSIGNMENT_ROUNDS):
        good = {name: [] for name in names}
        solvable = np.where(np.isfinite(costs), costs, 1000.0)
        found = linear_sum_assignment(np.repeat(solvable, match.PARTNERS, axis=0))
        for row, column in zip(*found, strict=True):
            if np.isfinite(costs[row // match.PARTNERS, column]):
                good[names[row // match.PARTNERS]].append(others[column])
        ruled_out = False
        for name, partners in good.items():
            if len(partners) < match.PARTNERS:
                continue
            cut = match.cut_to_one_shape([marked[name], *(unmarked[p] for p in partners)])
            if len(cut[0]) < match.MIN_GAMES:
                earliest = min(partners, key=lambda p: unmarked[p]["date"].max())
                costs[names.index(name), others.index(earliest)] = np.inf
                good[name] = [p for p in partners if p != earliest]
                ruled_out = True
        if not ruled_out:
            break
    return good


def assign(marked, unmarked) -> dict[str, list[str]]:
    """Partners per speed, scarcest speed first, so nobody serves in two speeds."""
    good, taken = {}, set()
    for speed in reversed(match.SPEEDS):
        found = assign_speed(
            {n: g for n, g in marked.items() if g["speed"].iloc[0] == speed},
            {
                n: g[g["speed"] == speed] for n, g in unmarked.items()
                if n not in taken and (g["speed"] == speed).any()
            },
        )
        taken |= {partner for partners in found.values() for partner in partners}
        good |= found
    return good


def freeze(marked, unmarked, good, status, banned, old_ids: set[str]) -> None:
    players, chosen = [], []
    for name, others in good.items():
        if len(others) < match.PARTNERS:
            continue
        members = [name, *others[:match.PARTNERS]]
        cut = match.cut_to_one_shape([marked[name], *(unmarked[p] for p in members[1:])])
        if len(cut[0]) < match.MIN_GAMES:
            continue
        for player, games in zip(members, cut, strict=True):
            players.append((player, status[player], "development", name))
            chosen += [(player, game_id) for game_id in games["id"]]
    players = pd.DataFrame(players, columns=["player", "status", "split", "pair"])
    chosen = pd.DataFrame(chosen, columns=["player", "id"])
    if players["player"].duplicated().any() or set(players["player"]) & banned:
        raise SystemExit("a player is used twice or belongs to another set; nothing written")
    players.to_csv(OUT / "players.csv", index=False)
    chosen.to_csv(OUT / "chosen_games.csv", index=False)
    digest = hashlib.sha256(
        (OUT / "players.csv").read_bytes() + (OUT / "chosen_games.csv").read_bytes()
    ).hexdigest()
    ids = set(chosen["id"])
    print(f"{players['status'].value_counts().to_dict()}, {len(ids)} distinct games, "
          f"{len(ids - old_ids)} not downloaded before\nsha256 {digest}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("step", choices=["marked", "lookup", "partners", "freeze"])
    parser.add_argument("--dump", type=Path, default=OUT / "dump.pgn")
    parser.add_argument("--final", type=Path, default=DATA_DIRECTORY / "final_test")
    parser.add_argument("--reserved", type=Path, default=OUT / "reserved_names.txt")
    parser.add_argument("--lookups", type=int, default=6000)
    parser.add_argument("--limit", type=int, help="fetch at most this many partners now")
    args = parser.parse_args()

    banned, status = forbidden(args.final, args.reserved), statuses(args.final)
    if args.step == "marked":
        fetch_marked(status, banned)
        return
    if args.step == "lookup":
        used = set((OUT / "used_names.txt").read_text(encoding="utf-8").split())
        look_up(dump_sightings(args.dump), status, banned, used, args.lookups)
        return

    histories = fetched()
    marked = marked_histories(histories, status, banned)
    unmarked = {
        name: games for name, games in histories.items()
        if status.get(name) == "ok" and name not in banned
    }
    good = assign(marked, unmarked)
    complete = sum(len(others) == match.PARTNERS for others in good.values())
    print(f"{len(marked)} marked with {match.MIN_GAMES}+ games, {complete} complete groups",
          flush=True)
    if args.step == "partners":
        seen = dump_sightings(args.dump)
        seen = seen[seen["player"].map(status).eq("ok") & ~seen["player"].isin(banned)]
        candidates = seen.groupby(["player", "speed"], as_index=False).agg(
            rating=("rating", "median"), games=("rating", "size"))
        jobs = partner_jobs(marked, histories, candidates, good)
        jobs = dict(list(jobs.items())[:args.limit])
        download(jobs, OUT / "games.jsonl", OUT / "fetches.jsonl")
    else:
        old_ids = set((OUT / "old_game_ids.txt").read_text(encoding="utf-8").split())
        freeze(marked, unmarked, good, status, banned, old_ids)


if __name__ == "__main__":
    main()
