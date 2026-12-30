"""Collect new players for a final test of the player check.

The old locked players are used up, so these must be people no model or rule has
seen. They are drawn from a later month of the public Lichess dumps, and every
name found in any earlier data is dropped. Marked players and unmarked partners
are matched and cut to one shape as in ``match_players.py``.

This only collects and freezes the list. It scores nobody: a test set can give
an honest answer once, so score it only after the check is final.

Usage (from ml-model/). ``used`` runs where the old data is (standard library
only); add every checkout or worktree that holds data:
    python3 final_test_players.py used .. ../.claude/worktrees/*
    curl -s https://database.lichess.org/standard/lichess_db_standard_rated_2020-08.pgn.zst \\
        | zstd -dc | head -n 27000000 > player_data/final_test/dump.pgn
    ../.venv/bin/python final_test_players.py collect

A second set can follow another rating mix: ``--quota`` says how many marked
players to take from each rating band, ``--exclude`` keeps an earlier set's
players out, and ``--sightings`` reads a table (name, rating, speed, date,
is bot; tab separated) that was cut from much more of a dump than fits as PGN.
"""

import argparse
import csv
import datetime
import hashlib
import json
import random
import re
import time
from pathlib import Path


DATA = Path(__file__).with_name("player_data") / "final_test"
USED_PATH = DATA / "used_names.txt"
DUMP_PATH = DATA / "dump.pgn"
STATUS_PATH = DATA / "labels.csv"
GAMES_PATH = DATA / "games.jsonl"
FETCHES_PATH = DATA / "fetches.jsonl"
PLAYERS_PATH = DATA / "players.csv"
CHOSEN_PATH = DATA / "chosen_games.csv"

SEED = 0
LOOKUPS = 12_000
MARKED = 300
CANDIDATES_PER_MARKED = 3  # Two are kept; the third covers poor matches.
MIN_SIGHTINGS = 2  # Games in the sample, so that there is a history to fetch.
DAY = 24 * 3600 * 1000

PGN_NAME = re.compile(r'\[(?:White|Black) "(.*)"\]')
GAME_ID = re.compile(r"^(.+?) vs\. (.+) #\d+ (?:Clean|Cheating)$")


def use_folder(folder: Path) -> None:
    """Keep another set apart. The list of used names stays where it is."""
    global STATUS_PATH, GAMES_PATH, FETCHES_PATH, PLAYERS_PATH, CHOSEN_PATH
    folder.mkdir(parents=True, exist_ok=True)
    STATUS_PATH = folder / STATUS_PATH.name
    GAMES_PATH = folder / GAMES_PATH.name
    FETCHES_PATH = folder / FETCHES_PATH.name
    PLAYERS_PATH = folder / PLAYERS_PATH.name
    CHOSEN_PATH = folder / CHOSEN_PATH.name


def names_in(path: Path):
    """Every player name in one data file, lowercased."""
    with path.open(encoding="utf-8", errors="replace") as lines:
        if path.suffix == ".pgn":
            for line in lines:
                if found := PGN_NAME.match(line):
                    yield found[1].lower()
        elif path.suffix == ".jsonl":
            for line in lines:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:  # An interrupted last line.
                    continue
                if not isinstance(record, dict):  # Engine results have no names.
                    continue
                if "player" in record:
                    yield record["player"].lower()
                sides = record.get("players")
                for side in sides.values() if isinstance(sides, dict) else []:
                    if side.get("user"):
                        yield side["user"]["id"].lower()
                if pgn := record.get("pgn"):
                    yield from (name.lower() for name in PGN_NAME.findall(pgn))
        elif path.suffix == ".csv":
            for row in csv.DictReader(lines):
                if name := row.get("player"):
                    yield name.lower()
                if found := GAME_ID.match(row.get("GameID") or ""):
                    yield from (name.lower() for name in found.groups())
        elif path.suffix == ".txt":
            yield from lines.read().lower().split()


def data_files(root: Path):
    """The files under one checkout that can name players."""
    yield from root.glob("data/*.pgn")
    yield from root.glob("ml-model/chess_dataset*.csv")
    for path in root.glob("ml-model/player_data/*"):
        if path.suffix in {".jsonl", ".csv", ".txt"} and path.name != "downloaded_bytes.txt":
            yield path


def collect_used(roots: list[Path]) -> None:
    names, files = set(), 0
    for root in roots:
        for path in data_files(root):
            if not path.is_file():  # A worktree's link to a file read elsewhere.
                print(f"not read: {path}")
                continue
            names.update(names_in(path))
            files += 1
    if not names:
        raise SystemExit("no earlier players found; check the folders")
    DATA.mkdir(parents=True, exist_ok=True)
    USED_PATH.write_text("".join(f"{name}\n" for name in sorted(names)), encoding="utf-8")
    print(f"{len(names)} used names from {files} files")


def eligible(sightings, used: set[str]):
    """Sightings of new, human, non-bullet players seen often enough."""
    import pandas as pd

    from fetch_player_labels import USERNAME

    seen = pd.DataFrame(sightings, columns=["player", "rating", "speed", "date", "bot"])
    bots = set(seen.loc[seen["bot"], "player"])
    seen = seen[seen["speed"].isin(["blitz", "rapid", "classical"])]
    counts = seen["player"].value_counts()
    names = {
        name for name in counts.index[counts >= MIN_SIGHTINGS]
        if name not in used and name not in bots and USERNAME.fullmatch(name)
    }
    return seen[seen["player"].isin(names)].sort_values("date", kind="stable")


def look_up(names: list[str], fetch_users, pause: float) -> dict[str, str]:
    """Account statuses, kept in ``STATUS_PATH`` so a rerun resumes."""
    from fetch_player_labels import BATCH_SIZE, account_status

    known = {}
    if STATUS_PATH.exists():
        with STATUS_PATH.open(encoding="utf-8") as lines:
            known = {row["player"]: row["status"] for row in csv.DictReader(lines)}
    todo = [name for name in names if name not in known]
    for start in range(0, len(todo), BATCH_SIZE):
        if start:
            time.sleep(pause)
        batch = todo[start:start + BATCH_SIZE]
        users = fetch_users(batch)
        new = not STATUS_PATH.exists()
        with STATUS_PATH.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            if new:
                writer.writerow(["player", "status"])
            for name in batch:
                known[name] = account_status(users.get(name))
                writer.writerow([name, known[name]])
    return known


def read_sightings(path: Path):
    """``match_players.sample_sightings`` tuples from a tab-separated table."""
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            name, rating, speed, date, bot = line.rstrip("\n").split("\t")
            # One day in milliseconds; 719163 is the ordinal of 1970-01-01.
            day = datetime.date.fromisoformat(date.replace(".", "-")).toordinal() - 719163
            yield name, int(rating), speed, day * DAY, bot == "1"


def parse_quota(text: str) -> list[tuple[int, int]]:
    """``"1500:30,1800:40"`` to ``[(1500, 30), (1800, 40)]``, lowest band first."""
    return sorted(tuple(map(int, part.split(":"))) for part in text.split(","))


def marked_by_band(names, ratings, quota, look_up_batch) -> tuple[list[str], dict]:
    """Look names up, band by band, until each band has its marked players."""
    from fetch_player_labels import BATCH_SIZE

    marked, status = [], {}
    for place, (low, wanted) in enumerate(quota):
        high = quota[place + 1][0] if place + 1 < len(quota) else float("inf")
        band = [name for name in names if low <= ratings[name] < high]
        found = []
        for start in range(0, len(band), BATCH_SIZE):
            if len(found) >= wanted:
                break
            batch = band[start:start + BATCH_SIZE]
            status |= look_up_batch(batch)
            found += [name for name in batch if status[name] == "marked"]
        print(f"rated {low}+: {min(len(found), wanted)} of {wanted} marked, "
              f"{len(band)} new players", flush=True)
        marked += found[:wanted]
    return marked, status


def collect(dump: Path, lookups: int, marked_wanted: int, *, fetch_users=None,
            history=None, pause: float | None = None, quota=None, exclude=(),
            sightings: Path | None = None) -> None:
    import numpy as np
    import pandas as pd

    import fetch_player_labels as labels
    import match_players as match
    from fetch_player_games import download, fetch_history, read_lines
    from lichess_api import excluded_names

    if PLAYERS_PATH.exists():
        raise SystemExit(f"{PLAYERS_PATH} is frozen; a new list would not be a fixed test")
    if not USED_PATH.exists():
        raise SystemExit(f"run the 'used' command first, to make {USED_PATH}")
    used = set(USED_PATH.read_text(encoding="utf-8").split()) | excluded_names()
    for path in exclude:
        with path.open(encoding="utf-8") as lines:
            used |= {row["player"].lower() for row in csv.DictReader(lines)}
    history = history or fetch_history
    fetch_users = fetch_users or labels.fetch_users
    pause = labels.PAUSE_SECONDS if pause is None else pause

    if sightings:
        seen = eligible(read_sightings(sightings), used)
    else:
        with dump.open(encoding="utf-8", errors="replace") as lines:
            seen = eligible(match.sample_sightings(lines), used)
    names = sorted(seen["player"].unique())
    random.Random(SEED).shuffle(names)
    print(f"{len(names)} new players in the dump", flush=True)
    if quota:
        def look_up_batch(batch):
            time.sleep(pause)
            return look_up(batch, fetch_users, pause)

        ratings = seen.groupby("player")["rating"].mean().to_dict()
        marked_names, status = marked_by_band(names, ratings, quota, look_up_batch)
        names = list(status)
    else:
        names = names[:lookups]
        status = look_up(names, fetch_users, pause)
        marked_names = [name for name in names if status[name] == "marked"][:marked_wanted]
    seen = seen[seen["player"].isin(names)]
    activity = np.log2(1 + seen.groupby("player").size())

    # Each marked player: the speed seen most, and a window ending on the day first
    # seen, since games long after may be from after the mark.
    own = seen[seen["player"].isin(marked_names)]
    jobs = {
        name: {
            "until": int(games["date"].min()) + DAY,
            "max": match.MAX_GAMES + match.SPARE_MARKED_GAMES,
            "perfType": games["speed"].mode()[0],
        }
        for name, games in own.groupby("player")
    }
    download(jobs, GAMES_PATH, FETCHES_PATH, history)

    def fetched():
        by_game = {
            game["id"]: match.game_sightings([game])
            for game in read_lines(GAMES_PATH) if match.is_usable(game)
        }
        return match.histories(read_lines(FETCHES_PATH), by_game)

    downloaded = fetched()
    marked = {
        name: match.main_speed_games(downloaded[name])
        for name in marked_names if name in downloaded and not downloaded[name]["bot"].any()
    }
    marked = {name: games for name, games in marked.items() if len(games) >= match.MIN_GAMES}

    candidates = seen[seen["player"].map(status).eq("ok")].assign(split="final")
    candidates = candidates.assign(activity=candidates["player"].map(activity))
    partner_jobs = {}
    for name, games in sorted(marked.items()):
        nearest = match.choose_partners(
            games, activity[name], "final", CANDIDATES_PER_MARKED + 20, candidates)
        for partner in [p for p in nearest if p not in partner_jobs][:CANDIDATES_PER_MARKED]:
            partner_jobs[partner] = {
                "until": int(games["date"].max()) + 1,
                "max": min(match.MAX_GAMES, len(games)) + match.SPARE_PARTNER_GAMES,
                "perfType": games["speed"].iloc[0],
            }
    download(partner_jobs, GAMES_PATH, FETCHES_PATH, history)

    downloaded = fetched()
    partners = {
        name: games for name, games in downloaded.items()
        if name in partner_jobs and not games["bot"].any()
    }
    good = {}
    for speed in match.SPEEDS:
        good |= match.assign_partners(
            {n: match.History(g) for n, g in marked.items() if g["speed"].iloc[0] == speed},
            {
                n: match.History(g[g["speed"] == speed])
                for n, g in partners.items() if (g["speed"] == speed).any()
            },
        )

    players, chosen = [], []
    for name, others in good.items():
        if len(others) < match.PARTNERS:
            continue
        members = [name, *others[:match.PARTNERS]]
        cut = match.cut_to_one_shape([marked[name], *(partners[p] for p in others[:match.PARTNERS])])
        if len(cut[0]) < match.MIN_GAMES:
            continue
        for player, games in zip(members, cut, strict=True):
            players.append((player, status[player], name))
            chosen += [(player, game_id) for game_id in games["id"]]
    if not players:
        raise SystemExit("no complete group; use more of the dump or more lookups")
    pd.DataFrame(chosen, columns=["player", "id"]).to_csv(CHOSEN_PATH, index=False)
    pd.DataFrame(players, columns=["player", "status", "pair"]).to_csv(PLAYERS_PATH, index=False)
    digest = hashlib.sha256(PLAYERS_PATH.read_bytes() + CHOSEN_PATH.read_bytes()).hexdigest()
    print(f"{len(players) // 3} marked and {len(players) // 3 * 2} ok players frozen\n"
          f"sha256 {digest}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    used = commands.add_parser("used", help="list every name in earlier data")
    used.add_argument("roots", nargs="+", type=Path)
    gather = commands.add_parser("collect", help="draw, fetch and freeze the new players")
    gather.add_argument("--dump", type=Path, default=DUMP_PATH)
    gather.add_argument("--lookups", type=int, default=LOOKUPS)
    gather.add_argument("--marked", type=int, default=MARKED)
    gather.add_argument("--quota", type=parse_quota, metavar="LOW:COUNT,...")
    gather.add_argument("--exclude", type=Path, nargs="*", default=[],
                        help="players.csv of earlier sets")
    gather.add_argument("--sightings", type=Path)
    gather.add_argument("--folder", type=Path, help="write the set here instead")
    args = parser.parse_args()
    if args.command == "used":
        collect_used(args.roots)
        return
    if args.folder:
        use_folder(args.folder)
    collect(args.dump, args.lookups, args.marked, quota=args.quota, exclude=args.exclude,
            sightings=args.sightings)


if __name__ == "__main__":
    main()
