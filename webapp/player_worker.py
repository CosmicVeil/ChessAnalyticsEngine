"""Worker that turns queued player checks into verdicts.

The only web process that loads the models, and only through ``judge``, so
Flask still never imports PyTorch or XGBoost.
"""

from __future__ import annotations

import logging
import sys
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, TextIO

from webapp.config import Settings
from webapp.database import create_session_factory
from webapp.player_checks import SqlAlchemyPlayerCheckStore


LOGGER = logging.getLogger(__name__)
MODEL_DIRECTORY = Path(__file__).resolve().parents[1] / "ml-model"
MAX_ATTEMPTS = 3
FAILED_MESSAGE = "The check could not be completed. Please try again later."

Judge = Callable[[TextIO, str, Callable[[int, int], None]], dict[str, Any]]


class UnusableSource(ValueError):
    """The user's games cannot be judged, so trying again would not help."""


class LostClaim(RuntimeError):
    """Another worker took over, so this one must stop without writing."""


class PlayerCheckWorker:
    def __init__(
        self,
        store: SqlAlchemyPlayerCheckStore,
        judge: Judge,
        *,
        worker_id: str | None = None,
        lease: timedelta = timedelta(minutes=5),
        retry_delay: timedelta = timedelta(seconds=30),
    ) -> None:
        self.store = store
        self.judge = judge
        self.worker_id = worker_id or f"player-check-{uuid.uuid4()}"
        self.lease = lease
        self.retry_delay = retry_delay

    def process_one(self) -> bool:
        claim = self.store.claim_next(self.worker_id, datetime.now(UTC), self.lease)
        if claim is None:
            return False

        def progress(done: int, total: int) -> None:
            expires = datetime.now(UTC) + self.lease
            if not self.store.report_progress(
                claim.id, self.worker_id, done, total, expires
            ):
                raise LostClaim(str(claim.id))

        try:
            # A worker that was killed never got to count its own failure.
            if claim.attempt_count > MAX_ATTEMPTS:
                raise UnusableSource(FAILED_MESSAGE)
            with claim.spool_path.open(encoding="utf-8", errors="replace") as stream:
                verdict = self.judge(stream, claim.player, progress)
            finished = self.store.complete(claim.id, self.worker_id, verdict)
        except LostClaim:
            LOGGER.warning("player check %s was taken over", claim.id)
            return True
        except UnusableSource as error:
            finished = self.store.fail(claim.id, self.worker_id, str(error))
        except Exception:
            LOGGER.exception("player check %s failed", claim.id)
            if claim.attempt_count < MAX_ATTEMPTS:
                self.store.retry(
                    claim.id, self.worker_id, datetime.now(UTC) + self.retry_delay
                )
                return True
            finished = self.store.fail(claim.id, self.worker_id, FAILED_MESSAGE)
        if finished:
            claim.spool_path.unlink(missing_ok=True)
        return True


def model_judge() -> Judge:
    """The real models. Fails at start, not at the first check, if one is missing."""
    sys.path.insert(0, str(MODEL_DIRECTORY))
    import player_verdict

    player_verdict.check_installation()

    def judge(stream: TextIO, player: str, progress) -> dict[str, Any]:
        try:
            return player_verdict.judge_player(stream, player, progress=progress).to_dict()
        except player_verdict.PlayerNotInGames as error:
            raise UnusableSource(f"{error}. Check the spelling of the name.") from error

    return judge


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    settings = Settings.from_env()
    store = SqlAlchemyPlayerCheckStore(create_session_factory(settings.database_url))
    worker = PlayerCheckWorker(store, model_judge())
    LOGGER.info("player check worker ready")
    try:
        while True:
            if not worker.process_one():
                time.sleep(0.5)
    except KeyboardInterrupt:
        LOGGER.info("player check worker stopped")


if __name__ == "__main__":
    main()
