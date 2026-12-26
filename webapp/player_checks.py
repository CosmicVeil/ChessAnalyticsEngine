"""Durable storage and queue for player checks.

The table is the queue, as for analysis jobs: a worker claims the oldest free
row with ``FOR UPDATE SKIP LOCKED`` and holds it with a lease. If the worker
dies, the lease runs out and another one takes over. Every write by a worker
also checks that it still holds the claim, so a late one cannot overwrite the
verdict of whoever took over.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import sqlalchemy as sa
from sqlalchemy.orm import Session, sessionmaker

from webapp.domain import AnalysisQuotaUsage, SpooledSource
from webapp.models import (
    CHECK_STATUS_COMPLETED,
    CHECK_STATUS_FAILED,
    CHECK_STATUS_QUEUED,
    CHECK_STATUS_RUNNING,
    PlayerCheck,
)


@dataclass(frozen=True, slots=True)
class PlayerCheckSnapshot:
    id: uuid.UUID
    owner_id: uuid.UUID
    player: str
    source_type: str
    source_name: str
    status: str
    games_done: int
    games_total: int
    verdict: dict[str, Any] | None
    error_message: str | None
    created_at: datetime

    @property
    def finished(self) -> bool:
        return self.status in (CHECK_STATUS_COMPLETED, CHECK_STATUS_FAILED)

    def to_view(self) -> dict[str, Any]:
        return {
            "id": str(self.id),
            "player": self.player,
            "source_name": self.source_name,
            "status": self.status,
            "finished": self.finished,
            "progress": {"done": self.games_done, "total": self.games_total},
            "verdict": self.verdict,
            "error": self.error_message,
            "created_at": self.created_at.isoformat(),
        }


@dataclass(frozen=True, slots=True)
class ClaimedPlayerCheck:
    id: uuid.UUID
    player: str
    spool_path: Path
    attempt_count: int


class SqlAlchemyPlayerCheckStore:
    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions

    # For Flask.

    def create(
        self, player: str, source: SpooledSource, owner_id: uuid.UUID
    ) -> PlayerCheckSnapshot:
        with self._sessions.begin() as session:
            check = PlayerCheck(
                owner_id=owner_id,
                player=player,
                source_type=source.source_type,
                source_name=source.source_name,
                spool_path=str(source.spool_path),
            )
            session.add(check)
            session.flush()
            session.refresh(check)
            return _snapshot(check)

    def get(
        self, check_id: uuid.UUID, owner_id: uuid.UUID
    ) -> PlayerCheckSnapshot | None:
        """The owner is part of the query, so no caller can forget to check it."""
        with self._sessions() as session:
            check = session.scalar(
                sa.select(PlayerCheck).where(
                    PlayerCheck.id == check_id, PlayerCheck.owner_id == owner_id
                )
            )
            return None if check is None else _snapshot(check)

    def list_for_user(
        self, owner_id: uuid.UUID, limit: int = 20
    ) -> list[PlayerCheckSnapshot]:
        with self._sessions() as session:
            checks = session.scalars(
                sa.select(PlayerCheck)
                .where(PlayerCheck.owner_id == owner_id)
                .order_by(PlayerCheck.created_at.desc())
                .limit(limit)
            )
            return [_snapshot(check) for check in checks]

    def quota_usage(self, owner_id: uuid.UUID, since: datetime) -> AnalysisQuotaUsage:
        recent = PlayerCheck.created_at >= since
        active = PlayerCheck.status.in_((CHECK_STATUS_QUEUED, CHECK_STATUS_RUNNING))
        statement = sa.select(
            sa.func.count().filter(recent),
            sa.func.count().filter(active),
            sa.func.min(PlayerCheck.created_at).filter(recent),
        ).where(PlayerCheck.owner_id == owner_id)
        with self._sessions() as session:
            return AnalysisQuotaUsage(*session.execute(statement).one())

    # For the worker.

    def claim_next(
        self, worker_id: str, now: datetime, lease: timedelta
    ) -> ClaimedPlayerCheck | None:
        free = sa.or_(
            PlayerCheck.lease_expires_at.is_(None), PlayerCheck.lease_expires_at <= now
        )
        with self._sessions.begin() as session:
            check = session.scalar(
                sa.select(PlayerCheck)
                .where(
                    PlayerCheck.status.in_((CHECK_STATUS_QUEUED, CHECK_STATUS_RUNNING)),
                    free,
                )
                .order_by(PlayerCheck.created_at, PlayerCheck.id)
                .limit(1)
                .with_for_update(skip_locked=True)
            )
            if check is None:
                return None
            check.status = CHECK_STATUS_RUNNING
            check.claimed_by = worker_id
            check.lease_expires_at = now + lease
            check.attempt_count += 1
            return ClaimedPlayerCheck(
                check.id, check.player, Path(check.spool_path or ""), check.attempt_count
            )

    def report_progress(
        self,
        check_id: uuid.UUID,
        worker_id: str,
        done: int,
        total: int,
        lease_expires_at: datetime,
    ) -> bool:
        """Also renews the lease. False means that the claim is lost."""
        return self._update(
            check_id,
            worker_id,
            games_done=done,
            games_total=total,
            lease_expires_at=lease_expires_at,
        )

    def complete(
        self, check_id: uuid.UUID, worker_id: str, verdict: dict[str, Any]
    ) -> bool:
        return self._update(
            check_id, worker_id, **_finished(CHECK_STATUS_COMPLETED), verdict=verdict
        )

    def fail(self, check_id: uuid.UUID, worker_id: str, message: str) -> bool:
        return self._update(
            check_id, worker_id, **_finished(CHECK_STATUS_FAILED), error_message=message
        )

    def retry(self, check_id: uuid.UUID, worker_id: str, retry_at: datetime) -> bool:
        return self._update(
            check_id,
            worker_id,
            status=CHECK_STATUS_QUEUED,
            claimed_by=None,
            lease_expires_at=retry_at,
        )

    def _update(self, check_id: uuid.UUID, worker_id: str, **values: Any) -> bool:
        with self._sessions.begin() as session:
            result = session.execute(
                sa.update(PlayerCheck)
                .where(
                    PlayerCheck.id == check_id,
                    PlayerCheck.claimed_by == worker_id,
                    PlayerCheck.status == CHECK_STATUS_RUNNING,
                )
                .values(**values)
            )
            return result.rowcount == 1


def _finished(status: str) -> dict[str, Any]:
    return {
        "status": status,
        "claimed_by": None,
        "lease_expires_at": None,
        "spool_path": None,
        "completed_at": datetime.now(UTC),
    }


def _snapshot(check: PlayerCheck) -> PlayerCheckSnapshot:
    return PlayerCheckSnapshot(
        id=check.id,
        owner_id=check.owner_id,
        player=check.player,
        source_type=check.source_type,
        source_name=check.source_name,
        status=check.status,
        games_done=check.games_done,
        games_total=check.games_total,
        verdict=check.verdict,
        error_message=check.error_message,
        created_at=check.created_at,
    )


__all__ = [
    "ClaimedPlayerCheck",
    "PlayerCheckSnapshot",
    "SqlAlchemyPlayerCheckStore",
]
