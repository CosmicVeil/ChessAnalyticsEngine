"""The only place that talks to Lichess, so its rules cannot be skipped.

* Names in ``player_data/excluded_players.txt`` are never sent. The file must
  exist, so forgetting it stops the run instead of silently excluding nobody.
* One request at a time, with a pause after each. On HTTP 429 ("too many
  requests") it waits, slows down for the rest of the run, and gives up if the
  refusals continue.
* Every response is counted against a download budget that survives restarts,
  and nothing is fetched when the disk is nearly full.
"""

import http.client
import shutil
import time
import urllib.error
import urllib.request

from player_split import DATA_DIRECTORY


API_URL = "https://lichess.org"
USER_AGENT = "python-research-script"
EXCLUDED_PATH = DATA_DIRECTORY / "excluded_players.txt"
BYTES_PATH = DATA_DIRECTORY / "downloaded_bytes.txt"
MAX_TOTAL_BYTES = 5 * 10**9
MIN_FREE_BYTES = 11 * 10**9
RATE_LIMIT_WAITS = (90, 300, 900)
NETWORK_WAITS = (10, 60, 300)
TIMEOUT_SECONDS = 120

_pause_seconds = 1.0


def excluded_names() -> set[str]:
    return set(EXCLUDED_PATH.read_text(encoding="utf-8").lower().split())


def downloaded_bytes() -> int:
    return int(BYTES_PATH.read_text()) if BYTES_PATH.exists() else 0


def check_limits() -> None:
    if downloaded_bytes() >= MAX_TOTAL_BYTES:
        raise SystemExit("download budget used up; stopping")
    if shutil.disk_usage(DATA_DIRECTORY).free < MIN_FREE_BYTES:
        raise SystemExit("too little free disk space; stopping")


def fetch(path: str, names: list[str], data: bytes | None = None, accept: str = "*/*") -> bytes:
    """GET (or POST ``data`` to) one API path about the players in ``names``."""
    global _pause_seconds
    refused = sorted({name.lower() for name in names} & excluded_names())
    if refused:
        raise ValueError(f"{len(refused)} excluded name(s) in a request; nothing sent")
    headers = {"User-Agent": USER_AGENT, "Accept": accept}
    if data is not None:
        headers["Content-Type"] = "text/plain"
    rate_limits, failures = 0, 0
    while True:
        check_limits()
        request = urllib.request.Request(API_URL + path, data=data, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                body = response.read()
        except urllib.error.HTTPError as error:
            if error.code == 429:
                waits, count = RATE_LIMIT_WAITS, rate_limits
                rate_limits += 1
                _pause_seconds *= 2
            elif error.code >= 500:
                waits, count = NETWORK_WAITS, failures
                failures += 1
            else:
                raise
            if count >= len(waits):
                raise
            print(f"HTTP {error.code}; waiting {waits[count]} s", flush=True)
            time.sleep(waits[count])
        except (OSError, http.client.HTTPException) as error:
            if failures >= len(NETWORK_WAITS):
                raise
            print(f"{type(error).__name__}; waiting {NETWORK_WAITS[failures]} s", flush=True)
            time.sleep(NETWORK_WAITS[failures])
            failures += 1
        else:
            BYTES_PATH.write_text(str(downloaded_bytes() + len(body)))
            time.sleep(_pause_seconds)
            return body
