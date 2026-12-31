"""Player checks: pages, API, worker, and the real PostgreSQL queue."""

import io
import logging
import os
import tempfile
import unittest
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest import mock

from tests.web_app.fakes import FakeAnalysisStore
from webapp import create_app
from webapp.config import Settings
from webapp.domain import AnalysisQuotaUsage, SpooledSource, WebDependencies
from webapp.lichess import PlayerNotFound
from webapp.player_checks import (
    ClaimedPlayerCheck,
    PlayerCheckSnapshot,
    SqlAlchemyPlayerCheckStore,
)
from webapp.player_worker import (
    FAILED_MESSAGE,
    MAX_ATTEMPTS,
    PlayerCheckWorker,
    UnusableSource,
)
from webapp.spool import SpoolService


PGN = '[Event "x"]\n[White "Ada"]\n[Black "Bob"]\n[Result "1-0"]\n\n1. e4 e5 1-0\n'
NOW = datetime(2026, 12, 26, 12, tzinfo=UTC)
VERDICT = {
    "player": "Ada", "answer": "strong_signs", "headline": "Strong signs of engine help",
    "scored_games": 20, "needed_games": 10, "score": 1.234, "cutoff": 0.38,
    "ordinary_players_above": 2, "ordinary_players": 1653,
    "clocked_games": 15, "rated_games": 20, "skipped": {"bullet": 3},
    "games": [{
        "opponent": "<b>Bob</b>", "color": "white", "date": "2020.01.01", "result": "1-0",
        "link": "https://lichess.org/abcdEFGH", "contribution": 0.21, "moves": 30,
    }],
}


def snapshot(owner_id, **values):
    return PlayerCheckSnapshot(**{
        "id": uuid.uuid4(), "owner_id": owner_id, "player": "Ada", "source_type": "paste",
        "source_name": "pasted-pgn", "status": "queued", "games_done": 0, "games_total": 0,
        "verdict": None, "error_message": None, "created_at": NOW,
    } | values)


class FakeCheckStore:
    def __init__(self):
        self.checks = {}
        self.sources = []
        self.usage = AnalysisQuotaUsage(0, 0, None)

    def add(self, check):
        self.checks[check.id] = check
        return check

    def create(self, player, source, owner_id):
        self.sources.append(source)
        return self.add(snapshot(owner_id, player=player, source_name=source.source_name))

    def get(self, check_id, owner_id):
        check = self.checks.get(check_id)
        return check if check and check.owner_id == owner_id else None

    def list_for_user(self, owner_id):
        return [check for check in self.checks.values() if check.owner_id == owner_id]

    def quota_usage(self, owner_id, since):
        return self.usage


class FakeLichess:
    def __init__(self):
        self.body, self.error, self.requested = PGN.encode(), None, []

    def open_player_games(self, ref):
        self.requested.append(ref)
        if self.error:
            raise self.error
        return io.BytesIO(self.body)


class RouteTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.checks, self.lichess = FakeCheckStore(), FakeLichess()
        self.app = create_app(
            Settings(database_url="postgresql+psycopg://unused",
                     pgn_spool_directory=self.folder, secret_key="test"),
            WebDependencies(
                FakeAnalysisStore(),
                SpoolService(self.folder, max_pgn_upload_bytes=512, max_pasted_pgn_bytes=512),
                object(), lichess_client=self.lichess, player_check_store=self.checks,
            ),
        )
        self.client, self.csrf, self.owner = self.sign_up("ada@example.com")

    def sign_up(self, email):
        client = self.app.test_client()
        client.get("/create-account")
        with client.session_transaction() as session:
            csrf = session["csrf_token"]
        client.post("/create-account", data={
            "csrf_token": csrf, "display_name": "Tester", "email": email,
            "password": "correct horse battery staple", "preferred_engine": "nnue",
        })
        with client.session_transaction() as session:
            return client, session["csrf_token"], uuid.UUID(session["user_id"])

    def post(self, **fields):
        return self.client.post(
            "/api/player-checks", data={"csrf_token": self.csrf} | fields,
            content_type="multipart/form-data")

    def assert_error(self, response, status, code):
        self.assertEqual((response.status_code, response.get_json()["error"]["code"]), (status, code))
        self.assertEqual(self.checks.sources, [])
        self.assertEqual(list(self.folder.iterdir()), [], "nothing may stay in the spool")

    def test_everything_needs_a_sign_in(self):
        stranger = self.app.test_client()
        check = self.checks.add(snapshot(self.owner))
        for path in ("/players", f"/players/{check.id}", f"/api/player-checks/{check.id}"):
            self.assertIn(stranger.get(path).status_code, (302, 401))
        self.assertIn(stranger.post("/api/player-checks").status_code, (302, 401))

    def test_a_check_is_only_visible_to_its_owner(self):
        check = self.checks.add(snapshot(self.owner, status="completed", verdict=VERDICT))
        other, _, _ = self.sign_up("other@example.com")
        for path in (f"/players/{check.id}", f"/api/player-checks/{check.id}"):
            self.assertEqual(self.client.get(path).status_code, 200)
            self.assertEqual(other.get(path).status_code, 404)
        self.assertIn(b"Strong signs", self.client.get("/players").data)
        self.assertNotIn(b"Strong signs", other.get("/players").data)

    def test_a_profile_link_reads_the_same_games_as_the_training_histories(self):
        response = self.post(lichess_player="https://lichess.org/@/Ada")
        self.assertEqual(response.status_code, 202)
        ref = self.lichess.requested[0]
        self.assertEqual((ref.username, ref.max_games, ref.perf_types, ref.rated_only),
                         ("Ada", 50, "blitz,rapid,classical", True))
        body = response.get_json()
        self.assertEqual(body["check"]["player"], "Ada")
        self.assertEqual(self.client.get(body["links"]["page"]).status_code, 200)
        self.assertEqual(self.client.get(body["links"]["status"]).get_json()["check"]["status"], "queued")

    def test_pasted_and_uploaded_games_need_the_players_name(self):
        for fields in ({"pgn_text": PGN}, {"pgn_file": (io.BytesIO(PGN.encode()), "g.pgn")}):
            self.assertEqual(self.post(player_name=" Ada ", **fields).status_code, 202)
        self.assertEqual({check.player for check in self.checks.checks.values()}, {"Ada"})
        self.checks.sources.clear()
        for path in self.folder.iterdir():
            path.unlink()
        for name in ("", "x" * 101):
            self.assert_error(self.post(pgn_text=PGN, player_name=name), 400, "invalid_player_name")

    def test_bad_requests_leave_nothing_behind(self):
        self.assert_error(self.post(), 400, "invalid_source_selection")
        self.assert_error(self.post(lichess_player="Ada", pgn_text=PGN), 400, "invalid_source_selection")
        self.assert_error(self.post(lichess_player="https://evil.example/@/Ada"), 400, "invalid_lichess_player")
        self.assert_error(self.post(pgn_text="   \n hello", player_name="Ada", csrf_token="x"), 403, "invalid_csrf")
        self.assert_error(self.post(pgn_text="x" * 600, player_name="Ada"), 413, "source_too_large")
        self.assert_error(self.post(pgn_file=(io.BytesIO(b"\xff\xfe\x00"), "g.pgn"), player_name="Ada"), 422, "invalid_pgn")
        self.lichess.body = b""
        self.assert_error(self.post(lichess_player="Ada"), 422, "empty_pgn")
        self.lichess.error = PlayerNotFound("No such player.")
        self.assert_error(self.post(lichess_player="Ada"), 404, "lichess_player_not_found")

    def test_the_file_is_removed_when_the_check_cannot_be_stored(self):
        with mock.patch.object(self.checks, "create", side_effect=RuntimeError):
            self.assert_error(self.post(pgn_text=PGN, player_name="Ada"), 503, "database_unavailable")

    def test_limits_come_before_any_download(self):
        self.checks.usage = AnalysisQuotaUsage(0, 3, None)
        response = self.post(lichess_player="Ada")
        self.assertEqual(response.status_code, 429)
        self.assertEqual(self.lichess.requested, [])

    def test_pages_for_every_state(self):
        few = {"answer": "not_enough_games", "headline": "Not enough games to judge", "score": None,
               "scored_games": 4, "games": [], "clocked_games": None, "rated_games": None}
        cases = [
            ({"status": "queued"}, [b"data-check-id", b"players.js"]),
            ({"status": "running"}, [b"data-progress-bar"]),
            ({"status": "failed", "error_message": "Ada is not here"}, [b"This check failed", b"Ada is not here"]),
            ({"verdict": VERDICT}, [
                b"Strong signs", b"4 of 468", b"8 to 9 in 10", b"2 of 1,653", b"5 of the counted games have no clock",
                b"3 bullet", b"not proof", b'rel="noopener noreferrer"', b"&lt;b&gt;Bob"]),
            ({"verdict": VERDICT | {"answer": "one_game_decides"}}, [b"because of one game"]),
            ({"verdict": VERDICT | {"answer": "no_strong_signs"}}, [b"does not clear the player"]),
            ({"verdict": VERDICT | few}, [b"4 of the games could be judged and 10 are needed"]),
            ({"verdict": VERDICT | few | {"answer": "outside_tested_range"}}, [b"far weaker"]),
        ]
        for values, expected in cases:
            with self.subTest(values=values):
                check = self.checks.add(snapshot(self.owner, **({"status": "completed"} | values)))
                page = self.client.get(f"/players/{check.id}")
                self.assertEqual(page.status_code, 200)
                for text in expected:
                    self.assertIn(text, page.data)
                self.assertNotIn(b"<b>Bob", page.data)
                self.assertEqual(b"data-check-id" in page.data, not check.finished)


class FakeQueue:
    """Records what the worker writes; ``held`` says whether the claim still stands."""

    def __init__(self, path, attempt=1, held=True):
        self.claim = ClaimedPlayerCheck(uuid.uuid4(), "Ada", path, attempt)
        self.held, self.calls = held, []

    def claim_next(self, worker_id, now, lease):
        claim, self.claim = self.claim, None
        return claim

    def _record(self, *call):
        self.calls.append(call)
        return self.held

    def report_progress(self, check_id, worker_id, done, total, expires):
        return self._record("progress", done, total)

    def complete(self, check_id, worker_id, verdict):
        return self._record("complete", verdict)

    def fail(self, check_id, worker_id, message):
        return self._record("fail", message)

    def retry(self, check_id, worker_id, retry_at):
        return self._record("retry")


class WorkerTests(unittest.TestCase):
    def setUp(self):
        # Alembic's logging setup, run by the PostgreSQL tests, turns it off.
        logging.getLogger("webapp.player_worker").disabled = False

    def run_one(self, judge, **queue):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "games.pgn"
            path.write_text(PGN)
            self.queue = FakeQueue(path, **queue)
            worker = PlayerCheckWorker(self.queue, judge)
            self.assertTrue(worker.process_one())
            self.assertFalse(worker.process_one())
            return self.queue.calls, path.exists()

    def test_success_stores_the_verdict_and_removes_the_games(self):
        def judge(stream, player, progress):
            self.assertEqual((stream.read(), player), (PGN, "Ada"))
            progress(1, 2)
            return VERDICT

        calls, kept = self.run_one(judge)
        self.assertEqual(calls, [("progress", 1, 2), ("complete", VERDICT)])
        self.assertFalse(kept)

    def test_a_crash_is_tried_again_and_keeps_the_games(self):
        with self.assertLogs("webapp.player_worker", "ERROR"):
            self.assertEqual(self.run_one(mock.Mock(side_effect=OSError)), ([("retry",)], True))

    def test_the_last_crash_fails_without_showing_the_error(self):
        with self.assertLogs("webapp.player_worker", "ERROR"):
            result = self.run_one(mock.Mock(side_effect=OSError("secret")), attempt=MAX_ATTEMPTS)
        self.assertEqual(result, ([("fail", FAILED_MESSAGE)], False))

    def test_games_that_kill_the_worker_are_not_tried_forever(self):
        judge = mock.Mock()
        self.assertEqual(self.run_one(judge, attempt=MAX_ATTEMPTS + 1), ([("fail", FAILED_MESSAGE)], False))
        judge.assert_not_called()

    def test_unusable_games_fail_at_once_with_the_reason(self):
        result = self.run_one(mock.Mock(side_effect=UnusableSource("no Ada")))
        self.assertEqual(result, ([("fail", "no Ada")], False))

    def test_a_worker_that_lost_its_claim_stops_and_leaves_the_games(self):
        def judge(stream, player, progress):
            progress(1, 2)
            self.fail("must stop at the first progress report")

        with self.assertLogs("webapp.player_worker", "WARNING"):
            self.assertEqual(self.run_one(judge, held=False), ([("progress", 1, 2)], True))


@unittest.skipUnless(os.environ.get("TEST_DATABASE_URL"), "PostgreSQL integration test requires TEST_DATABASE_URL")
class PostgresStoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import sqlalchemy as sa
        from alembic import command
        from alembic.config import Config
        from sqlalchemy.orm import Session, sessionmaker

        url = os.environ["TEST_DATABASE_URL"]
        config = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
        config.set_main_option("sqlalchemy.url", url)
        command.upgrade(config, "head")
        cls.sa, cls.engine = sa, sa.create_engine(url)
        cls.sessions = sessionmaker(bind=cls.engine, class_=Session, expire_on_commit=False)
        cls.store = SqlAlchemyPlayerCheckStore(cls.sessions)

    @classmethod
    def tearDownClass(cls):
        cls.engine.dispose()

    def setUp(self):
        with self.engine.begin() as connection:
            connection.execute(self.sa.text("TRUNCATE users CASCADE"))
        self.owner = self.user("ada@example.com")

    def user(self, email):
        from webapp.models import User

        with self.sessions.begin() as session:
            user = User(email=email, display_name="x", password_hash="x")
            session.add(user)
            session.flush()
            return user.id

    def create(self, name="games"):
        return self.store.create("Ada", SpooledSource("file", name, Path(f"/spool/{name}")), self.owner)

    def test_the_model_and_the_migration_describe_the_same_table(self):
        from alembic.autogenerate import compare_metadata
        from alembic.migration import MigrationContext

        from webapp.models import Base

        with self.engine.connect() as connection:
            changes = compare_metadata(MigrationContext.configure(connection), Base.metadata)
        self.assertEqual([change for change in changes if "player_checks" in str(change)], [])

    def test_a_whole_life(self):
        check, lease = self.create(), timedelta(minutes=5)
        now = datetime.now(UTC)
        claim = self.store.claim_next("a", now, lease)
        self.assertEqual((claim.id, claim.player, claim.spool_path, claim.attempt_count),
                         (check.id, "Ada", Path("/spool/games"), 1))
        self.assertIsNone(self.store.claim_next("b", now, lease))
        self.assertTrue(self.store.report_progress(check.id, "a", 3, 9, now + lease))
        running = self.store.get(check.id, self.owner)
        self.assertEqual((running.status, running.games_done, running.games_total), ("running", 3, 9))
        self.assertTrue(self.store.complete(check.id, "a", VERDICT))
        done = self.store.get(check.id, self.owner)
        self.assertEqual((done.status, done.verdict, done.finished), ("completed", VERDICT, True))
        self.assertIsNone(self.store.claim_next("b", now + 9 * lease, lease))

    def test_an_expired_claim_moves_on_and_the_late_worker_cannot_write(self):
        check, now, lease = self.create(), datetime.now(UTC), timedelta(minutes=5)
        self.store.claim_next("slow", now, lease)
        self.assertEqual(self.store.claim_next("next", now + lease, lease).attempt_count, 2)
        self.assertFalse(self.store.report_progress(check.id, "slow", 1, 2, now + 9 * lease))
        self.assertFalse(self.store.complete(check.id, "slow", VERDICT))
        self.assertTrue(self.store.fail(check.id, "next", "why"))
        self.assertEqual(self.store.get(check.id, self.owner).error_message, "why")

    def test_a_retry_waits_and_others_go_first(self):
        first, second = self.create("one"), self.create("two")
        now, lease = datetime.now(UTC), timedelta(minutes=5)
        self.assertEqual(self.store.claim_next("a", now, lease).id, first.id)
        self.store.retry(first.id, "a", now + timedelta(seconds=30))
        self.assertEqual(self.store.claim_next("a", now, lease).id, second.id)
        self.assertIsNone(self.store.claim_next("a", now, lease))
        self.assertEqual(self.store.claim_next("a", now + timedelta(seconds=30), lease).id, first.id)

    def test_two_workers_never_get_the_same_check(self):
        from webapp.models import PlayerCheck

        first, second = self.create("one"), self.create("two")
        with self.sessions.begin() as session:
            session.scalar(self.sa.select(PlayerCheck).where(PlayerCheck.id == first.id).with_for_update())
            claim = self.store.claim_next("b", datetime.now(UTC), timedelta(minutes=5))
        self.assertEqual(claim.id, second.id)

    def test_owners_are_kept_apart(self):
        check, other = self.create(), self.user("other@example.com")
        self.assertIsNone(self.store.get(check.id, other))
        self.assertEqual(self.store.list_for_user(other), [])
        self.assertEqual(self.store.list_for_user(self.owner), [check])
        since = datetime.now(UTC) - timedelta(hours=1)
        self.assertEqual(self.store.quota_usage(self.owner, since), AnalysisQuotaUsage(1, 1, check.created_at))
        self.assertEqual(self.store.quota_usage(other, since), AnalysisQuotaUsage(0, 0, None))


if __name__ == "__main__":
    unittest.main()
