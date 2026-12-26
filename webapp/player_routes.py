"""Pages and API for player checks: a profile or a PGN in, a verdict out."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

from flask import (
    Blueprint,
    abort,
    current_app,
    g,
    jsonify,
    render_template,
    request,
    url_for,
)

from webapp.api import _dependencies, _error, _rate_limited, _spool_lichess_player
from webapp.auth import login_required, valid_csrf
from webapp.lichess import (
    HISTORY_MAX_GAMES,
    InvalidPlayer,
    LichessUnavailable,
    PlayerNotFound,
    player_history_ref,
)
from webapp.pgn import iter_pgn_games
from webapp.ratelimit import check_analysis_quota
from webapp.spool import SourceTooLarge, describe_byte_limit


players = Blueprint("players", __name__)
MAX_NAME_LENGTH = 100


@players.get("/players")
@login_required
def index():
    max_upload_bytes = current_app.config["MAX_PGN_UPLOAD_BYTES"]
    return render_template(
        "players.html",
        checks=_dependencies().player_check_store.list_for_user(g.current_user.id),
        history_games=HISTORY_MAX_GAMES,
        max_upload_bytes=max_upload_bytes,
        max_upload_label=describe_byte_limit(max_upload_bytes),
    )


@players.get("/players/<uuid:check_id>")
@login_required
def result(check_id: uuid.UUID):
    check = _dependencies().player_check_store.get(check_id, g.current_user.id)
    if check is None:
        abort(404)
    return render_template("player_check.html", check=check)


@players.get("/api/player-checks/<uuid:check_id>")
@login_required
def get_check(check_id: uuid.UUID):
    try:
        check = _dependencies().player_check_store.get(check_id, g.current_user.id)
    except Exception:
        return _error("database_unavailable", "PostgreSQL is unavailable.", 503)
    if check is None:
        return _error("check_not_found", "Player check was not found.", 404)
    return jsonify({"check": check.to_view()})


@players.post("/api/player-checks")
@login_required
def create_check():
    if not valid_csrf():
        return _error("invalid_csrf", "Your session expired. Refresh and try again.", 403)
    limited = _quota_response()
    if limited is not None:
        return limited

    uploaded = request.files.get("pgn_file")
    has_file = uploaded is not None and bool(uploaded.filename)
    pasted = request.form.get("pgn_text", "")
    profile = request.form.get("lichess_player", "").strip()
    if sum((has_file, bool(pasted.strip()), bool(profile))) != 1:
        return _error(
            "invalid_source_selection",
            "Enter one Lichess player, or add one PGN file or pasted PGN.",
            400,
        )
    history, player = None, request.form.get("player_name", "").strip()
    if profile:
        try:
            history = player_history_ref(profile)
        except InvalidPlayer as error:
            return _error("invalid_lichess_player", str(error), 400)
        player = history.username
    elif not 1 <= len(player) <= MAX_NAME_LENGTH:
        return _error(
            "invalid_player_name",
            "Enter the player's name as it is written in the PGN.",
            400,
        )

    dependencies = _dependencies()
    try:
        if history is not None:
            source = _spool_lichess_player(dependencies, history)
        elif has_file:
            source = dependencies.spool_service.spool_file(
                uploaded.stream, uploaded.filename
            )
        else:
            source = dependencies.spool_service.spool_text(pasted)
    except SourceTooLarge as error:
        return _error("source_too_large", str(error), 413, limit=error.limit)
    except PlayerNotFound as error:
        return _error("lichess_player_not_found", str(error), 404)
    except LichessUnavailable as error:
        return _error("lichess_unavailable", str(error), 502)

    try:
        with source.spool_path.open(encoding="utf-8") as stream:
            empty = next(iter_pgn_games(stream), None) is None
    except (OSError, UnicodeError):
        source.spool_path.unlink(missing_ok=True)
        return _error("invalid_pgn", "That file is not a readable PGN.", 422)
    if empty:
        source.spool_path.unlink(missing_ok=True)
        message = (
            f"{player} has no rated blitz, rapid or classical games."
            if profile
            else "The submitted source contains no games."
        )
        return _error("empty_pgn", message, 422)

    try:
        check = dependencies.player_check_store.create(
            player, source, g.current_user.id
        )
    except Exception:
        source.spool_path.unlink(missing_ok=True)
        return _error("database_unavailable", "PostgreSQL is unavailable.", 503)
    return jsonify(
        {
            "check": check.to_view(),
            "links": {
                "page": url_for("players.result", check_id=check.id),
                "status": url_for("players.get_check", check_id=check.id),
            },
        }
    ), 202


def _quota_response():
    """The same limits as analyses, counted separately."""
    settings = current_app.extensions["web_settings"]
    if not settings.rate_limits_enabled:
        return None
    now = datetime.now(UTC)
    try:
        usage = _dependencies().player_check_store.quota_usage(
            g.current_user.id, now - timedelta(hours=1)
        )
    except Exception:
        return _error("database_unavailable", "PostgreSQL is unavailable.", 503)
    decision = check_analysis_quota(
        usage,
        per_hour=settings.analyses_per_hour,
        max_active=settings.max_active_analyses,
        now=now,
    )
    if decision.allowed:
        return None
    return _rate_limited(decision.message, decision.retry_after)


__all__ = ["players"]
