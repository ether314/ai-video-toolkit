"""`shorts.py delivered`: the history of posted videos."""
from __future__ import annotations

import contextlib
import io
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from shorts import originality
from shorts.cli import main
from shorts_media import make_video


class Delivered(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.tmp.name).resolve()
        cls.video = make_video(cls.folder / "posted.mp4", size="270x480", seconds=2)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.history = self.folder / self.id().rsplit(".", 1)[-1] / "delivered.json"
        patch = mock.patch.dict(os.environ, {"SHORTS_HISTORY": str(self.history)})
        patch.start()
        self.addCleanup(patch.stop)

    def run_cli(self, *args: str) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["delivered", *args])
        return code, out.getvalue()

    def test_add_list_forget(self):
        code, said = self.run_cli("add", str(self.video), "--date", "2026-12-01")
        self.assertEqual(code, 0, said)
        self.assertIn("recorded: 2026-12-01", said)
        code, said = self.run_cli("list")
        self.assertIn(str(self.video), said)
        self.assertIn("1 delivered video(s)", said)
        code, said = self.run_cli("forget", str(self.video))
        self.assertEqual(code, 0, said)
        self.assertEqual(originality.load(), [])

    def test_the_same_bytes_are_one_post(self):
        copy = Path(shutil.copy(self.video, self.folder / "copy.mp4"))
        self.run_cli("add", str(self.video))
        code, said = self.run_cli("add", str(copy))
        self.assertEqual(code, 0)
        self.assertIn("already recorded", said)
        [post] = originality.load()
        self.assertEqual(post.paths, [str(self.video), str(copy)])
        code, _ = self.run_cli("forget", post.sha256[:10])
        self.assertEqual((code, originality.load()), (0, []))

    def test_a_bad_file_does_not_stop_the_others(self):
        junk = self.folder / "junk.mp4"
        junk.write_bytes(b"not a video")
        code, said = self.run_cli("add", str(junk), str(self.folder / "absent.mp4"), str(self.video))
        self.assertEqual(code, 2, said)
        self.assertEqual(len(originality.load()), 1)

    def test_nothing_to_forget(self):
        code, said = self.run_cli("forget", "0123456789")
        self.assertEqual(code, 2, said)

    def test_an_unreadable_history_is_never_written_over(self):
        self.history.parent.mkdir(parents=True)
        self.history.write_text("{broken", encoding="utf-8")
        code, said = self.run_cli("add", str(self.video))
        self.assertEqual(code, 2, said)
        self.assertEqual(self.history.read_text(encoding="utf-8"), "{broken")


if __name__ == "__main__":
    unittest.main()
