"""Lichess Study/player parsing and export client behavior."""

import io
import unittest
import urllib.error
from datetime import UTC, datetime
from urllib.parse import parse_qs, urlsplit

from webapp.lichess import (
    InvalidPlayer,
    InvalidPlayerFilter,
    InvalidStudyUrl,
    LichessClient,
    LichessUnavailable,
    PlayerGamesRef,
    PlayerNotFound,
    StudyForbidden,
    StudyNotFound,
    StudyRef,
    parse_player,
    parse_study_url,
    player_games_ref,
    player_history_ref,
)


class ParseStudyUrlTests(unittest.TestCase):
    def test_accepts_study_and_chapter_urls_in_common_shapes(self):
        cases = {
            "https://lichess.org/study/abcdEFGH": StudyRef("abcdEFGH"),
            "  lichess.org/study/abcdEFGH/  ": StudyRef("abcdEFGH"),
            "https://www.lichess.org/study/abcdEFGH/Ch4pter1#23": StudyRef("abcdEFGH", "Ch4pter1"),
            "http://lichess.org/study/abcdEFGH?x=1": StudyRef("abcdEFGH"),
        }
        for url, expected in cases.items():
            with self.subTest(url=url):
                self.assertEqual(parse_study_url(url), expected)

    def test_rejects_other_hosts_paths_and_malformed_ids(self):
        for url in [
            "https://evil.example/study/abcdEFGH",
            "https://lichess.org.evil.example/study/abcdEFGH",
            "https://lichess.org@evil.example/study/abcdEFGH",
            "ftp://lichess.org/study/abcdEFGH",
            "https://lichess.org/abcdEFGH",
            "https://lichess.org/study/short",
            "https://lichess.org/study/abcdEFGH/chap1234/extra",
            "https://lichess.org/study/abcd..GH",
            "https://lichess.org:99999/study/abcdEFGH",
        ]:
            with self.subTest(url=url), self.assertRaises(InvalidStudyUrl):
                parse_study_url(url)

    def test_export_url_is_built_from_ids_only(self):
        self.assertEqual(StudyRef("abcdEFGH").export_url, "https://lichess.org/api/study/abcdEFGH.pgn")
        self.assertEqual(
            StudyRef("abcdEFGH", "chap1234").export_url,
            "https://lichess.org/api/study/abcdEFGH/chap1234.pgn",
        )


class LichessClientTests(unittest.TestCase):
    def _http_error(self, code):
        return urllib.error.HTTPError("https://lichess.org", code, "x", {}, io.BytesIO())

    def test_sends_token_only_when_configured_and_returns_stream(self):
        seen = []

        def opener(request, timeout):
            seen.append((request, timeout))
            return io.BytesIO(b"pgn")

        stream = LichessClient("secret", timeout=3, opener=opener).open_pgn(StudyRef("abcdEFGH"))
        self.assertEqual(stream.read(), b"pgn")
        request, timeout = seen[0]
        self.assertEqual(request.full_url, "https://lichess.org/api/study/abcdEFGH.pgn")
        self.assertEqual(request.get_header("Authorization"), "Bearer secret")
        self.assertEqual(timeout, 3)

        LichessClient(opener=opener).open_pgn(StudyRef("abcdEFGH"))
        self.assertIsNone(seen[1][0].get_header("Authorization"))

    def test_maps_http_and_network_failures(self):
        cases = [
            (self._http_error(404), StudyNotFound),
            (self._http_error(403), StudyForbidden),
            (self._http_error(401), StudyForbidden),
            (self._http_error(429), LichessUnavailable),
            (urllib.error.URLError("dns"), LichessUnavailable),
            (TimeoutError(), LichessUnavailable),
        ]
        for raised, expected in cases:
            def opener(request, timeout, raised=raised):
                raise raised

            with self.subTest(raised=raised), self.assertRaises(expected):
                LichessClient(opener=opener).open_pgn(StudyRef("abcdEFGH"))


NOW = datetime(2026, 12, 21, 12, 0, tzinfo=UTC)


class ParsePlayerTests(unittest.TestCase):
    def test_accepts_usernames_and_profile_urls(self):
        cases = {
            "DrNykterstein": "DrNykterstein",
            "  some_player-2 ": "some_player-2",
            "https://lichess.org/@/DrNykterstein": "DrNykterstein",
            "lichess.org/@/DrNykterstein/all": "DrNykterstein",
            "https://www.lichess.org/@/DrNykterstein/perf/blitz?x=1": "DrNykterstein",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(parse_player(raw), expected)

    def test_rejects_other_hosts_paths_and_bad_names(self):
        for raw in [
            "x",
            "a" * 31,
            "bad name",
            "https://evil.example/@/DrNykterstein",
            "https://lichess.org@evil.example/@/DrNykterstein",
            "https://lichess.org/study/abcdEFGH",
            "https://lichess.org/@/",
            "https://lichess.org/@/bad.name",
            "ftp://lichess.org/@/DrNykterstein",
        ]:
            with self.subTest(raw=raw), self.assertRaises(InvalidPlayer):
                parse_player(raw)


class PlayerGamesRefTests(unittest.TestCase):
    def test_window_becomes_since_in_epoch_milliseconds(self):
        ref = player_games_ref("lichess.org/@/Ada", since_days=7, max_games=50, now=NOW)
        query = parse_qs(urlsplit(ref.export_url).query)
        self.assertEqual(urlsplit(ref.export_url).path, "/api/games/user/Ada")
        self.assertEqual(query["max"], ["50"])
        self.assertEqual(query["since"], [str(int(datetime(2026, 12, 14, 12, 0, tzinfo=UTC).timestamp() * 1000))])
        self.assertNotIn("variant", query["perfType"][0].lower())
        self.assertIn("blitz", query["perfType"][0])
        self.assertEqual(ref.source_name, "lichess-Ada-last-7d.pgn")

    def test_all_time_sends_no_since(self):
        ref = player_games_ref("Ada", since_days=None, max_games=10, now=NOW)
        self.assertNotIn("since", parse_qs(urlsplit(ref.export_url).query))
        self.assertEqual(ref.source_name, "lichess-Ada-all-time.pgn")

    def test_rejects_out_of_range_filters(self):
        for since_days, max_games in [(0, 10), (3651, 10), (7, 0), (7, 501)]:
            with self.subTest(since_days=since_days, max_games=max_games), self.assertRaises(InvalidPlayerFilter):
                player_games_ref("Ada", since_days=since_days, max_games=max_games, now=NOW)

    def test_boundaries_are_accepted(self):
        player_games_ref("Ada", since_days=1, max_games=1, now=NOW)
        player_games_ref("Ada", since_days=3650, max_games=500, now=NOW)


class PlayerHistoryRefTests(unittest.TestCase):
    def test_asks_for_the_latest_rated_games_without_bullet(self):
        query = parse_qs(urlsplit(player_history_ref("lichess.org/@/Ada").export_url).query)
        self.assertEqual(query, {"max": ["50"], "perfType": ["blitz,rapid,classical"], "rated": ["true"]})

    def test_analyses_still_ask_for_every_standard_game(self):
        self.assertNotIn("rated", parse_qs(urlsplit(player_games_ref("Ada", since_days=None, max_games=100, now=NOW).export_url).query))


class LichessPlayerClientTests(unittest.TestCase):
    def test_opens_player_export_and_maps_failures(self):
        seen = []

        def opener(request, timeout):
            seen.append(request)
            return io.BytesIO(b"pgn")

        ref = PlayerGamesRef("Ada", 5)
        self.assertEqual(LichessClient("tok", opener=opener).open_player_games(ref).read(), b"pgn")
        self.assertEqual(seen[0].full_url, ref.export_url)
        self.assertEqual(seen[0].get_header("Authorization"), "Bearer tok")

        for raised, expected in [
            (urllib.error.HTTPError("https://lichess.org", 404, "x", {}, io.BytesIO()), PlayerNotFound),
            (urllib.error.HTTPError("https://lichess.org", 429, "x", {}, io.BytesIO()), LichessUnavailable),
            (urllib.error.URLError("dns"), LichessUnavailable),
        ]:
            def failing(request, timeout, raised=raised):
                raise raised

            with self.subTest(raised=raised), self.assertRaises(expected):
                LichessClient(opener=failing).open_player_games(ref)


if __name__ == "__main__":
    unittest.main()
