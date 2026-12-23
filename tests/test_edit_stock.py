"""Tests for editkit.stock against a local stand-in for Pexels, Pixabay and their video host. No network.
python -m unittest discover -s tests -v"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import traceback
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from editkit import stock  # noqa: E402
from vlogkit.config import ConfigError  # noqa: E402
from vlogkit.http import ApiError  # noqa: E402

PEXELS_KEY = "pexels-test-key-DO-NOT-LEAK-0123456789"
PIXABAY_KEY = "1234567-pixabay-test-DO-NOT-LEAK-abcdef"
VIDEO = b"not really an mp4 " * 500


class Server(ThreadingHTTPServer):
    def __init__(self, handler):
        super().__init__(("127.0.0.1", 0), handler)
        self.seen: list[tuple[str, dict]] = []      # (path with query, headers)
        self.reply: tuple[int, object] = (200, {})
        threading.Thread(target=self.serve_forever, args=(0.05,), daemon=True).start()

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"


class Quiet(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, code: int, body: bytes = b"", headers: dict | None = None, length: int | None = -1):
        self.send_response(code)
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        if length is not None:
            self.send_header("Content-Length", str(len(body) if length == -1 else length))
        self.end_headers()
        self.wfile.write(body)


class Api(Quiet):
    def do_GET(self):
        self.server.seen.append((self.path, dict(self.headers)))
        code, body = self.server.reply
        if callable(body):
            body = body(self.path)
        raw = body.encode() if isinstance(body, str) else json.dumps(body).encode()
        self.send(code, raw, {"Content-Type": "application/json"})


class Cdn(Quiet):
    """The host that serves the video files. The first path segment says how it behaves."""

    def do_GET(self):
        self.server.seen.append((self.path, dict(self.headers)))
        kind = urlsplit(self.path).path.split("/")[1]
        video = {"Content-Type": "video/mp4"}
        try:
            if kind == "ok":
                self.send(200, VIDEO, video)
            elif kind == "redirect":
                self.send(302, headers={"Location": "/ok/after-redirect.mp4"})
            elif kind == "to-http":
                self.send(302, headers={"Location": "http://files.example.invalid/x.mp4"})
            elif kind == "declared-huge":
                self.send(200, b"", video, length=10**12)
            elif kind == "streamed-huge":
                self.send(200, VIDEO * 3, video, length=None)
            elif kind == "cut-short":
                self.send(200, VIDEO[:100], video, length=len(VIDEO))
            elif kind == "page":
                self.send(200, b"<html>sorry</html>", {"Content-Type": "text/html"})
            else:
                self.send(404)
        except (BrokenPipeError, ConnectionError):
            pass


def pexels_video(number: int, *files: tuple[int, int, str]) -> dict:
    return {
        "id": number, "url": f"https://www.pexels.com/video/{number}/", "duration": 9,
        "user": {"name": f"Creator {number}", "url": f"https://www.pexels.com/@creator{number}"},
        "video_files": [{"quality": "hd", "file_type": "video/mp4", "width": w, "height": h, "fps": 30, "link": link}
                        for w, h, link in files],
    }


def pixabay_video(number: int, **renditions: tuple[int, int, str]) -> dict:
    return {
        "id": number, "pageURL": f"https://pixabay.com/videos/id-{number}/", "duration": 9, "user": f"User {number}",
        "videos": {size: {"url": url, "width": w, "height": h, "size": 1000 if url else 0}
                   for size, (w, h, url) in renditions.items()},
    }


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.into = self.tmp / "clips"
        self.api, self.cdn = Server(Api), Server(Cdn)
        for server in (self.api, self.cdn):
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)
        env = mock.patch.dict(os.environ, {
            "VLOG_TEST_MODE": "1",
            "VLOG_ENV_FILE": str(self.tmp / "never-read-the-real.env"),
            "PEXELS_API_ORIGIN": self.api.base,
            "PIXABAY_API_ORIGIN": self.api.base,
            "PEXELS_API_KEY": PEXELS_KEY,
            "PIXABAY_API_KEY": PIXABAY_KEY,
            "NO_PROXY": "127.0.0.1,localhost",
            "no_proxy": "127.0.0.1,localhost",
        })
        env.start()
        self.addCleanup(env.stop)
        self.said: list[str] = []

    def link(self, path: str) -> str:
        return f"{self.cdn.base}/{path}"

    def pexels(self, *videos: dict):
        self.api.reply = (200, {"videos": list(videos)})

    def pixabay(self, *videos: dict):
        self.api.reply = (200, {"total": len(videos), "hits": list(videos)})

    def fetch(self, query="neon city", **options) -> list[Path]:
        return stock.fetch(query, into=self.into, say=self.said.append, **options)

    def one(self, number=1, path="ok/a.mp4") -> dict:
        return pexels_video(number, (1080, 1920, self.link(path)))

    def credits(self) -> list:
        return json.loads((self.into / "credits.json").read_text(encoding="utf-8"))

    def assert_no_key_on_disk_or_screen(self, *extra: str):
        written = b"".join(p.read_bytes() for p in self.tmp.rglob("*") if p.is_file())
        shown = "\n".join([*self.said, *extra])
        for key in (PEXELS_KEY, PIXABAY_KEY):
            self.assertNotIn(key.encode(), written)
            self.assertNotIn(key, shown)

    def assert_video_host_never_saw_a_key(self):
        self.assertTrue(self.cdn.seen)
        for path, headers in self.cdn.seen:
            self.assertNotIn("Authorization", headers)
            for key in (PEXELS_KEY, PIXABAY_KEY):
                self.assertNotIn(key, path + str(headers))


class PexelsTest(Base):
    def test_picks_1080p_keeps_the_key_from_the_video_host_and_records_credits(self):
        self.pexels(pexels_video(
            7, (2160, 3840, self.link("ok/4k.mp4")), (720, 1280, self.link("ok/720.mp4")),
            (1080, 1920, self.link("ok/1080.mp4")), (1440, 2560, self.link("ok/1440.mp4"))), self.one(8, "redirect/b.mp4"))
        paths = self.fetch(count=2)

        self.assertEqual(paths, [self.into / "pexels-7.mp4", self.into / "pexels-8.mp4"])
        self.assertEqual([p.read_bytes() for p in paths], [VIDEO, VIDEO])
        self.assertEqual([p for p, _ in self.cdn.seen], ["/ok/1080.mp4", "/redirect/b.mp4", "/ok/after-redirect.mp4"])

        (path, headers), = self.api.seen
        self.assertEqual(headers["Authorization"], PEXELS_KEY)           # raw key, no "Bearer"
        self.assertEqual(urlsplit(path).path, "/v1/videos/search")
        self.assertEqual(parse_qs(urlsplit(path).query),
                         {"query": ["neon city"], "orientation": ["portrait"], "per_page": ["40"]})

        first = self.credits()[0]
        self.assertEqual(
            {k: first[k] for k in ("filename", "provider", "id", "author", "page_url", "license", "license_url", "query")},
            {"filename": "pexels-7.mp4", "provider": "pexels", "id": 7, "author": "Creator 7",
             "page_url": "https://www.pexels.com/video/7/", "license": "Pexels License",
             "license_url": "https://www.pexels.com/license/", "query": "neon city"})
        self.assertRegex(first["date"], r"^\d{4}-\d\d-\d\d$")
        self.assertIn("Videos from Pexels (https://www.pexels.com)", self.said[-1])
        self.assertEqual(list(self.into.glob("*.part")), [])
        self.assert_video_host_never_saw_a_key()
        self.assert_no_key_on_disk_or_screen()

    def test_4k_and_720p_are_used_only_when_there_is_nothing_better(self):
        self.pexels(pexels_video(1, (720, 1280, self.link("ok/720.mp4")), (2160, 3840, self.link("ok/4k.mp4"))),
                    pexels_video(2, (360, 640, self.link("ok/360.mp4")), (720, 1280, self.link("ok/sd.mp4"))))
        self.fetch(count=2)
        self.assertEqual([p for p, _ in self.cdn.seen], ["/ok/4k.mp4", "/ok/sd.mp4"])

    def test_a_rerun_downloads_and_searches_nothing_and_merges_credits(self):
        self.pexels(self.one(1), self.one(2))
        first = self.fetch(count=1)
        entry = self.credits()[0]
        mine = {"filename": "my-song.mp3", "author": "me"}
        (self.into / "credits.json").write_text(json.dumps([entry, mine]), encoding="utf-8")

        self.assertEqual(self.fetch(count=1), first)
        self.assertEqual((len(self.api.seen), len(self.cdn.seen)), (1, 1))
        self.assertEqual(self.credits(), [entry, mine])

        self.assertEqual(len(self.fetch(count=2)), 2)                 # only the new one is downloaded
        self.assertEqual((len(self.api.seen), len(self.cdn.seen)), (1, 2))
        self.assertEqual([c["filename"] for c in self.credits()], ["pexels-1.mp4", "my-song.mp3", "pexels-2.mp4"])

    def test_the_search_cache_expires_after_a_day(self):
        self.pexels(self.one())
        self.fetch()
        later = stock.time.time() + stock.CACHE_SECONDS + 1
        with mock.patch.object(stock.time, "time", return_value=later):
            self.fetch()
        self.assertEqual((len(self.api.seen), len(self.cdn.seen)), (2, 1))

    def test_an_unreadable_credits_file_is_not_overwritten(self):
        self.into.mkdir()
        (self.into / "credits.json").write_text("{broken", encoding="utf-8")
        self.pexels(self.one())
        with self.assertRaises(ConfigError):
            self.fetch()
        self.assertEqual((self.into / "credits.json").read_text(encoding="utf-8"), "{broken")
        self.assertEqual(self.cdn.seen, [])

    def test_count_is_capped(self):
        self.pexels(*(self.one(n) for n in range(30)))
        self.assertEqual(len(self.fetch(count=500)), stock.MAX_COUNT)
        self.assertEqual(len(self.cdn.seen), stock.MAX_COUNT)


class PixabayTest(Base):
    def test_portrait_comes_first_and_the_key_stays_with_the_api(self):
        wide = pixabay_video(1, large=(3840, 2160, self.link("ok/wide-4k.mp4")),
                             medium=(1920, 1080, self.link("ok/wide.mp4")))
        tall = pixabay_video(2, large=(0, 0, ""), medium=(1080, 1920, self.link("ok/tall.mp4")),
                             tiny=(360, 640, self.link("ok/tiny.mp4")))
        self.pixabay(wide, tall)
        paths = self.fetch(count=2, provider="pixabay")

        self.assertEqual([p.name for p in paths], ["pixabay-2.mp4", "pixabay-1.mp4"])
        self.assertEqual([p for p, _ in self.cdn.seen], ["/ok/tall.mp4", "/ok/wide.mp4"])
        (path, headers), = self.api.seen
        self.assertEqual(urlsplit(path).path, "/api/videos/")
        self.assertEqual(parse_qs(urlsplit(path).query)["key"], [PIXABAY_KEY])
        self.assertNotIn("Authorization", headers)
        self.assertTrue(any("1 of these are another shape" in line for line in self.said))
        self.assertEqual(self.credits()[0]["license_url"], "https://pixabay.com/service/license-summary/")
        self.assertEqual(self.credits()[0]["author"], "User 2")
        self.assert_video_host_never_saw_a_key()
        self.assert_no_key_on_disk_or_screen()

        self.fetch(count=2, provider="pixabay")
        self.assertEqual((len(self.api.seen), len(self.cdn.seen)), (1, 2))

    def test_errors_never_repeat_the_key_even_when_the_server_does(self):
        for reply in (lambda path: {"error": f"bad request {path}"},
                      lambda path: "x" * 380 + PIXABAY_KEY + " cut off inside the key"):
            with self.subTest(reply=reply):
                self.api.reply = (400, reply)
                with self.assertRaises(ApiError) as caught:
                    self.fetch(provider="pixabay")
                text = "".join(traceback.format_exception(caught.exception))
                self.assertIn("HTTP 400", text)
                self.assertNotIn(PIXABAY_KEY[:12], text)
                self.assert_no_key_on_disk_or_screen(text)

    def test_a_key_echoed_in_a_good_reply_is_not_cached(self):
        video = pixabay_video(3, medium=(1080, 1920, self.link("ok/a.mp4")))
        video["tags"] = f"echo {PIXABAY_KEY}"
        self.pixabay(video)
        self.fetch(provider="pixabay")
        self.assertTrue(list((self.into / ".search-cache").glob("*.json")))
        self.assert_no_key_on_disk_or_screen()


class SafetyTest(Base):
    def test_origins_outside_the_allow_list_get_nothing(self):
        for provider, variable in (("pexels", "PEXELS_API_ORIGIN"), ("pixabay", "PIXABAY_API_ORIGIN")):
            for env in ({variable: "https://api.example.invalid"}, {"VLOG_TEST_MODE": "0"}):
                with self.subTest(provider=provider, env=env), mock.patch.dict(os.environ, env):
                    with self.assertRaises(ConfigError) as caught:
                        self.fetch(provider=provider)
                    self.assert_no_key_on_disk_or_screen(str(caught.exception))
        self.assertEqual(self.api.seen, [])

    def test_downloads_are_https_only_outside_test_mode(self):
        self.assertTrue(stock._safe_url("https://videos.pexels.com/a.mp4"))
        self.assertTrue(stock._safe_url("http://127.0.0.1:8000/a.mp4"))
        for url in ("http://videos.pexels.com/a.mp4", "file:///etc/passwd", "ftp://x/a.mp4", "/a.mp4", ""):
            self.assertFalse(stock._safe_url(url), url)
        with mock.patch.dict(os.environ, {"VLOG_TEST_MODE": "0"}):
            self.assertFalse(stock._safe_url("http://127.0.0.1:8000/a.mp4"))

    def test_bad_links_and_bad_files_leave_nothing_behind(self):
        for path, reason in (("to-http/a.mp4", "not plain https"), ("declared-huge/a.mp4", "size limit"),
                             ("streamed-huge/a.mp4", "size limit"), ("cut-short/a.mp4", "network error|cut short"),
                             ("page/a.mp4", "not a video"), ("gone/a.mp4", "HTTP 404")):
            with self.subTest(path=path), mock.patch.object(stock, "MAX_BYTES", len(VIDEO)):
                self.pexels(self.one(path=path))
                with self.assertRaisesRegex(ApiError, reason):
                    self.fetch(path.split("/")[0])
                self.assertEqual([p.name for p in self.into.iterdir() if p.is_file()], [])

    def test_a_bad_clip_is_replaced_and_a_too_big_file_falls_back_to_a_smaller_one(self):
        self.pexels(self.one(1, "gone/a.mp4"),
                    pexels_video(2, (1080, 1920, self.link("declared-huge/b.mp4")), (720, 1280, self.link("ok/b.mp4"))))
        self.assertEqual([p.name for p in self.fetch(count=1)], ["pexels-2.mp4"])
        self.assertEqual([c["id"] for c in self.credits()], [2])

    def test_it_gives_up_after_several_failures_in_a_row(self):
        self.pexels(*(self.one(n, "gone/a.mp4") for n in range(10)))
        with self.assertRaises(ApiError):
            self.fetch()
        self.assertEqual(len(self.cdn.seen), stock.MAX_FAILURES_IN_A_ROW)

    def test_provider_choice_and_missing_keys(self):
        self.pixabay()
        with mock.patch.dict(os.environ, {"PEXELS_API_KEY": ""}):
            self.assertEqual(self.fetch(), [])
            with self.assertRaisesRegex(ConfigError, "https://www.pexels.com/api/"):
                self.fetch(provider="pexels")
            os.environ["PIXABAY_API_KEY"] = ""
            with self.assertRaises(ConfigError) as caught:
                self.fetch()
        for hint in ("PEXELS_API_KEY", "PIXABAY_API_KEY", "https://www.pexels.com/api/", "https://pixabay.com/api/docs/"):
            self.assertIn(hint, str(caught.exception))
        self.assertEqual([urlsplit(p).path for p, _ in self.api.seen], ["/api/videos/"])

    def test_a_mangled_key_is_refused_without_being_shown(self):
        with mock.patch.dict(os.environ, {"PEXELS_API_KEY": PEXELS_KEY + "\u201d"}):
            with self.assertRaises(ConfigError) as caught:
                self.fetch()
        self.assertNotIn(PEXELS_KEY, str(caught.exception))
        self.assertEqual(self.api.seen, [])


if __name__ == "__main__":
    unittest.main()
