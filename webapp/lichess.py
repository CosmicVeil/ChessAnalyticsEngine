"""Connector that exports a Lichess Study, or a player's recent games, as PGN."""

from __future__ import annotations

import re
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import BinaryIO
from urllib.parse import SplitResult, urlencode, urlsplit


LICHESS_HOSTS = frozenset({"lichess.org", "www.lichess.org"})
LICHESS_API_ROOT = "https://lichess.org/api/study"
LICHESS_GAMES_API_ROOT = "https://lichess.org/api/games/user"
_ID = re.compile(r"[A-Za-z0-9]{8}")
_USERNAME = re.compile(r"[A-Za-z0-9_-]{2,30}")
# Standard-chess speeds only: variants (Chess960, Crazyhouse, ...) would not
# match what the engines were trained on.
STANDARD_PERF_TYPES = "ultraBullet,bullet,blitz,rapid,classical,correspondence"
# A player check copies how the player model's training histories were chosen:
# the latest 50 rated games, without bullet.
HISTORY_PERF_TYPES = "blitz,rapid,classical"
HISTORY_MAX_GAMES = 50
DEFAULT_PLAYER_MAX_GAMES = 100
MAX_PLAYER_MAX_GAMES = 500
MAX_PLAYER_SINCE_DAYS = 3650


class LichessError(Exception):
    """Base class for connector failures surfaced to API callers."""


class InvalidStudyUrl(LichessError):
    pass


class StudyNotFound(LichessError):
    pass


class StudyForbidden(LichessError):
    pass


class LichessUnavailable(LichessError):
    pass


class InvalidPlayer(LichessError):
    pass


class InvalidPlayerFilter(LichessError):
    pass


class PlayerNotFound(LichessError):
    pass


@dataclass(frozen=True, slots=True)
class StudyRef:
    study_id: str
    chapter_id: str | None = None

    @property
    def export_url(self) -> str:
        if self.chapter_id is None:
            return f"{LICHESS_API_ROOT}/{self.study_id}.pgn"
        return f"{LICHESS_API_ROOT}/{self.study_id}/{self.chapter_id}.pgn"

    @property
    def source_name(self) -> str:
        suffix = f"-{self.chapter_id}" if self.chapter_id else ""
        return f"lichess-study-{self.study_id}{suffix}.pgn"


@dataclass(frozen=True, slots=True)
class PlayerGamesRef:
    """One player's finished standard games, newest first, inside a window."""

    username: str
    max_games: int = DEFAULT_PLAYER_MAX_GAMES
    since_days: int | None = None
    since_ms: int | None = None
    perf_types: str = STANDARD_PERF_TYPES
    rated_only: bool = False

    @property
    def export_url(self) -> str:
        query = {"max": self.max_games, "perfType": self.perf_types}
        if self.rated_only:
            query["rated"] = "true"
        if self.since_ms is not None:
            query["since"] = self.since_ms
        return f"{LICHESS_GAMES_API_ROOT}/{self.username}?{urlencode(query)}"

    @property
    def source_name(self) -> str:
        window = f"last-{self.since_days}d" if self.since_days else "all-time"
        return f"lichess-{self.username}-{window}.pgn"


def _split_lichess_url(raw_url: str, error_type: type[LichessError], message: str) -> SplitResult:
    value = raw_url.strip()
    if "://" not in value:
        value = f"https://{value}"
    try:
        parts = urlsplit(value)
        parts.port  # urlsplit validates the port lazily
    except ValueError as error:
        raise error_type(message) from error
    if parts.scheme not in {"http", "https"} or (parts.hostname or "") not in LICHESS_HOSTS:
        raise error_type(message)
    return parts


def parse_study_url(raw_url: str) -> StudyRef:
    """Accept only lichess.org/study/<id>[/<chapter>] and extract the IDs.

    The export URL is rebuilt from the IDs, so user input never chooses
    which host the server talks to.
    """

    parts = _split_lichess_url(
        raw_url, InvalidStudyUrl, "Only lichess.org Study URLs are supported."
    )
    segments = [segment for segment in parts.path.split("/") if segment]
    if not 2 <= len(segments) <= 3 or segments[0] != "study":
        raise InvalidStudyUrl("Enter a lichess.org/study/… URL.")
    ids = segments[1:]
    if not all(_ID.fullmatch(segment) for segment in ids):
        raise InvalidStudyUrl("That Study URL has an unrecognized study or chapter ID.")
    return StudyRef(ids[0], ids[1] if len(ids) == 2 else None)


def parse_player(raw_value: str) -> str:
    """Accept a bare username or a lichess.org/@/<username>[/...] profile URL."""

    value = raw_value.strip()
    if _USERNAME.fullmatch(value):
        return value
    parts = _split_lichess_url(
        value, InvalidPlayer, "Enter a Lichess username or a lichess.org/@/… profile URL."
    )
    segments = [segment for segment in parts.path.split("/") if segment]
    if len(segments) < 2 or segments[0] != "@" or not _USERNAME.fullmatch(segments[1]):
        raise InvalidPlayer("Enter a Lichess username or a lichess.org/@/… profile URL.")
    return segments[1]


def player_games_ref(
    raw_player: str,
    *,
    since_days: int | None,
    max_games: int,
    now: datetime,
) -> PlayerGamesRef:
    """Validate the player and window; ``since_days=None`` means all time."""

    username = parse_player(raw_player)
    if since_days is not None and not 1 <= since_days <= MAX_PLAYER_SINCE_DAYS:
        raise InvalidPlayerFilter(
            f"Choose a window between 1 and {MAX_PLAYER_SINCE_DAYS} days."
        )
    if not 1 <= max_games <= MAX_PLAYER_MAX_GAMES:
        raise InvalidPlayerFilter(
            f"Choose between 1 and {MAX_PLAYER_MAX_GAMES} games."
        )
    since_ms = None
    if since_days is not None:
        since_ms = int((now - timedelta(days=since_days)).timestamp() * 1000)
    return PlayerGamesRef(username, max_games, since_days, since_ms)


def player_history_ref(raw_player: str) -> PlayerGamesRef:
    """The games a player check reads, whoever the player is."""

    return PlayerGamesRef(
        parse_player(raw_player),
        HISTORY_MAX_GAMES,
        perf_types=HISTORY_PERF_TYPES,
        rated_only=True,
    )


class LichessClient:
    """Opens a PGN export as a binary stream for the spool to consume."""

    def __init__(
        self,
        api_token: str = "",
        *,
        timeout: float = 15.0,
        opener: Callable[..., BinaryIO] = urllib.request.urlopen,
    ) -> None:
        self._api_token = api_token
        self._timeout = timeout
        self._opener = opener

    def open_pgn(self, ref: StudyRef) -> BinaryIO:
        try:
            return self._open(ref.export_url)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                raise StudyNotFound("That Lichess Study was not found.") from error
            if error.code in {401, 403}:
                raise StudyForbidden(
                    "That Lichess Study is private. Make it public or unlisted and try again."
                ) from error
            raise LichessUnavailable(f"Lichess returned HTTP {error.code}.") from error

    def open_player_games(self, ref: PlayerGamesRef) -> BinaryIO:
        try:
            return self._open(ref.export_url)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                raise PlayerNotFound(
                    f"No Lichess player named {ref.username} was found."
                ) from error
            raise LichessUnavailable(f"Lichess returned HTTP {error.code}.") from error

    def _open(self, url: str) -> BinaryIO:
        """Open ``url``; HTTP errors propagate (closed) for the caller to map."""
        headers = {"Accept": "application/x-chess-pgn"}
        if self._api_token:
            headers["Authorization"] = f"Bearer {self._api_token}"
        request = urllib.request.Request(url, headers=headers)
        try:
            return self._opener(request, timeout=self._timeout)
        except urllib.error.HTTPError as error:
            error.close()
            raise
        except (urllib.error.URLError, OSError) as error:
            raise LichessUnavailable("Lichess could not be reached.") from error


__all__ = [
    "DEFAULT_PLAYER_MAX_GAMES",
    "InvalidPlayer",
    "InvalidPlayerFilter",
    "InvalidStudyUrl",
    "LichessClient",
    "LichessError",
    "LichessUnavailable",
    "MAX_PLAYER_MAX_GAMES",
    "PlayerGamesRef",
    "PlayerNotFound",
    "StudyForbidden",
    "StudyNotFound",
    "StudyRef",
    "parse_player",
    "parse_study_url",
    "player_games_ref",
    "player_history_ref",
]
