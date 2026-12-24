"""Tests for fitvideo.py: small generated videos and throwaway git repositories. No network, no spend.
python -m unittest discover -s tests -v"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import fitvideo as fv  # noqa: E402

LIMIT = 1200 * 1024
LIMIT_MIB = LIMIT / fv.MIB


def make_video(path: Path, seconds: int = 6, keyframe_every: int = 24, seed: int = 1) -> bytes:
    """A noisy clip (so it is big) with sound and B-frames, like a real render."""
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x568:rate=24",
                    "-f", "lavfi", "-i", "sine=frequency=330:sample_rate=48000", "-t", str(seconds),
                    "-vf", f"noise=alls=20:allf=t:all_seed={seed}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
                    "-g", str(keyframe_every), "-keyint_min", str(keyframe_every), "-sc_threshold", "0", "-bf", "2",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)], check=True, stdin=subprocess.DEVNULL)
    return path.read_bytes()


def frames(path: Path) -> list[str]:
    out = subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(path), "-map", "0:v:0", "-fps_mode", "passthrough",
                          "-f", "framemd5", "-"], capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL)
    return [line.split(",")[-1].strip() for line in out.stdout.splitlines() if not line.startswith("#")]


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shared = tempfile.TemporaryDirectory()
        cls.clip = Path(cls.shared.name) / "clip.mp4"
        cls.clip_bytes = make_video(cls.clip)
        assert len(cls.clip_bytes) > 2 * LIMIT, "the test clip should need at least three parts"

    @classmethod
    def tearDownClass(cls):
        cls.shared.cleanup()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)      # git marks its files read-only on Windows
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.said = []


class SplitJoinTest(Base):
    def split(self, src, limit=LIMIT):
        return fv.split(src, self.dir / "out.parts", limit, say=self.said.append)

    def test_parts_fit_play_alone_and_join_back_without_losing_a_frame(self):
        m = self.split(self.clip)
        self.assertEqual(m["mode"], "playable")
        parts = [self.dir / "out.parts" / p["name"] for p in m["parts"]]
        self.assertGreaterEqual(len(parts), 3)
        self.assertTrue(all(p.stat().st_size <= LIMIT for p in parts))
        original = frames(self.clip)
        self.assertEqual([f for p in parts for f in frames(p)], original)            # each part decodes by itself
        joined = fv.join(self.dir / "out.parts", self.dir / "joined.mp4")
        self.assertEqual(frames(joined), original)
        self.assertEqual(fv.stream_hashes(joined), fv.stream_hashes(self.clip))      # sound too
        self.assertTrue(fv.same_timing(fv.packets(self.clip), fv.packets(joined)))   # and nothing drifts
        self.assertEqual(self.clip.read_bytes(), self.clip_bytes)                    # the original is untouched

    def test_a_long_stretch_without_keyframes_falls_back_to_exact_raw_pieces(self):
        src = self.dir / "one-keyframe.mp4"
        data = make_video(src, seconds=4, keyframe_every=999)
        m = self.split(src)
        self.assertEqual(m["mode"], "raw")
        self.assertIn("raw pieces", self.said[0])
        self.assertTrue(all(p["bytes"] <= LIMIT for p in m["parts"]))
        self.assertEqual(fv.join(self.dir / "out.parts", self.dir / "back.mp4").read_bytes(), data)

    def test_a_file_ffmpeg_cannot_read_still_fits_and_comes_back_exactly(self):
        for name in ("broken.mp4", "old.avi"):
            src = self.dir / name
            src.write_bytes(os.urandom(LIMIT * 2))                                   # an exact multiple of the limit
            m = fv.split(src, self.dir / f"{name}.parts", LIMIT, say=self.said.append)
            self.assertEqual((m["mode"], len(m["parts"])), ("raw", 2))
            self.assertEqual(fv.join(self.dir / f"{name}.parts", self.dir / f"back-{name}").read_bytes(), src.read_bytes())

    def test_join_refuses_damage_and_never_overwrites_by_surprise(self):
        m = self.split(self.clip)
        taken = self.dir / "taken.mp4"
        taken.write_text("mine")
        with self.assertRaises(fv.FitError):
            fv.join(self.dir / "out.parts", taken)
        self.assertEqual(taken.read_text(), "mine")
        part = self.dir / "out.parts" / m["parts"][1]["name"]
        part.write_bytes(part.read_bytes()[:-1] + b"?")
        with self.assertRaisesRegex(fv.FitError, "damaged"):
            fv.join(self.dir / "out.parts", self.dir / "new.mp4")
        self.assertFalse((self.dir / "new.mp4").exists())

    def test_a_manifest_cannot_point_outside_its_folder(self):
        self.split(self.clip)
        path = self.dir / "out.parts" / fv.MANIFEST
        good = json.loads(path.read_text(encoding="utf-8"))
        for bad in ("../evil.mp4", "..", "C:evil.mp4", "a\\b.mp4", "x'\nfile 'y"):
            path.write_text(json.dumps({**good, "name": bad}), encoding="utf-8")
            with self.assertRaises(fv.FitError):
                fv.join(self.dir / "out.parts")
            path.write_text(json.dumps({**good, "parts": [{**good["parts"][0], "name": bad}]}), encoding="utf-8")
            with self.assertRaises(fv.FitError):
                fv.join(self.dir / "out.parts", self.dir / "x.mp4")

    def test_a_folder_with_other_files_in_it_is_left_alone(self):
        self.split(self.clip)
        note = self.dir / "out.parts" / "notes.txt"
        note.write_text("keep me")
        other = self.dir / "other.mp4"
        make_video(other, seconds=4, seed=2)
        with self.assertRaisesRegex(fv.FitError, "notes.txt"):
            self.split(other)
        self.assertEqual(note.read_text(), "keep me")


class CommitHookTest(Base):
    def setUp(self):
        super().setUp()
        self.repo = self.dir / "my repo"
        self.repo.mkdir()
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        self.env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t",
                        GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
        self.git("init", "-q")
        done = subprocess.run([sys.executable, str(ROOT / "fitvideo.py"), "install", "--repo", str(self.repo),
                               "--max-mib", str(LIMIT_MIB)], capture_output=True, text=True, env=self.env)
        self.assertEqual(done.returncode, 0, done.stderr)

    def git(self, *args, ok=True):
        done = subprocess.run(["git", *args], cwd=self.repo, capture_output=True, text=True, encoding="utf-8", env=self.env)
        if ok:
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        return done

    def committed(self):
        """Every file in the last commit, with its size."""
        rows = [r.split(None, 4) for r in self.git("ls-tree", "-r", "-l", "-z", "HEAD").stdout.split("\0") if r]
        return {name: int(size) for _, _, _, size, name in rows}

    def test_a_big_video_is_committed_as_parts_and_the_rest_as_it_is(self):
        folder = self.repo / "my videos"
        folder.mkdir()
        (folder / "big one.mp4").write_bytes(self.clip_bytes)
        (self.repo / "small.mp4").write_bytes(self.clip_bytes[:1000])
        (self.repo / "readme.txt").write_text("hello")
        self.git("add", ".")
        self.git("commit", "-q", "-m", "add")
        got = self.committed()
        self.assertNotIn("my videos/big one.mp4", got)
        self.assertIn("small.mp4", got)
        self.assertIn("readme.txt", got)
        self.assertIn("my videos/big one.mp4.parts/manifest.json", got)
        self.assertLessEqual(max(got.values()), LIMIT)
        self.assertEqual((folder / "big one.mp4").read_bytes(), self.clip_bytes)     # still there on disk
        self.assertEqual(fv.read_manifest(folder / "big one.mp4.parts")["mode"], "playable")
        copy = self.dir / "copy"
        self.git("clone", "-q", str(self.repo), str(copy))                           # someone else can rebuild it
        self.assertEqual(frames(fv.join(copy / "my videos" / "big one.mp4.parts")), frames(self.clip))

    def test_adding_the_same_video_again_changes_nothing_and_a_new_version_replaces_the_parts(self):
        video = self.repo / "v.mp4"
        video.write_bytes(self.clip_bytes)
        self.git("add", ".")
        self.git("commit", "-q", "-m", "one")
        first = self.committed()
        self.git("add", ".")
        again = self.git("commit", "-m", "two", ok=False)
        self.assertNotEqual(again.returncode, 0)
        self.assertIn("nothing to commit", again.stdout + again.stderr)
        self.assertEqual(self.git("rev-list", "--count", "HEAD").stdout.strip(), "1")
        make_video(video, seconds=4, seed=3)
        self.git("add", ".")
        self.git("commit", "-q", "-m", "three")
        second = self.committed()
        self.assertLess(len(second), len(first))                                     # no parts of the old version are left
        self.assertEqual(frames(fv.join(self.repo / "v.mp4.parts", self.dir / "v.mp4")), frames(video))

    def test_a_tracked_video_that_grows_over_the_limit_is_swapped_with_commit_all(self):
        video = self.repo / "grow.mp4"
        video.write_bytes(self.clip_bytes[:1000])
        self.git("add", "-f", "grow.mp4")
        self.git("commit", "-q", "-m", "small")
        self.assertIn("grow.mp4", self.committed())
        video.write_bytes(self.clip_bytes)
        self.git("commit", "-q", "-m", "big", "-a")
        got = self.committed()
        self.assertNotIn("grow.mp4", got)
        self.assertIn("grow.mp4.parts/manifest.json", got)
        self.assertLessEqual(max(got.values()), LIMIT)
        self.assertEqual(self.git("status", "--porcelain").stdout, "")                 # the index agrees with HEAD

    def test_a_commit_that_names_a_video_over_the_limit_is_refused_and_leaves_git_consistent(self):
        video = self.repo / "clip.mp4"
        video.write_bytes(self.clip_bytes)
        self.git("add", "-f", "clip.mp4")
        refused = self.git("commit", "-q", "-m", "c", "--", "clip.mp4", ok=False)
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("commit without naming paths", refused.stdout + refused.stderr)
        self.assertEqual(self.git("rev-list", "--count", "HEAD", ok=False).returncode, 128)  # no commit was made
        self.assertEqual(self.git("diff", "--cached", "--name-only", ok=True).stdout, "clip.mp4\n")  # still staged as it was
        self.assertEqual(self.git("ls-files", "--others", "--exclude-standard").stdout, "")
        self.git("commit", "-q", "-m", "c")                                          # the way the message says
        self.assertNotIn("clip.mp4", self.committed())
        self.assertIn("clip.mp4.parts/manifest.json", self.committed())
        self.assertEqual(self.git("status", "--porcelain").stdout, "")                 # no 'A clip.mp4', no 'D' parts
        self.assertEqual(frames(fv.join(self.repo / "clip.mp4.parts", self.dir / "clip.mp4")), frames(self.clip))

    def test_a_commit_of_other_paths_is_not_refused_because_of_a_video_it_does_not_name(self):
        (self.repo / "clip.mp4").write_bytes(self.clip_bytes)
        self.git("add", "-f", "clip.mp4")
        (self.repo / "notes.txt").write_text("hello")
        self.git("add", "notes.txt")
        self.git("commit", "-q", "-m", "notes", "--", "notes.txt")
        self.assertIn("notes.txt", self.committed())
        self.assertNotIn("clip.mp4", self.committed())

    def test_the_staged_version_is_the_one_committed(self):
        video = self.repo / "v.mp4"
        video.write_bytes(self.clip_bytes)
        self.git("add", ".")
        video.write_bytes(b"edited after staging")
        self.git("commit", "-q", "-m", "one")
        self.assertEqual(frames(fv.join(self.repo / "v.mp4.parts", self.dir / "v.mp4")), frames(self.clip))
        self.assertEqual(video.read_bytes(), b"edited after staging")

    def test_someone_elses_hook_is_never_replaced(self):
        path = self.repo / ".git" / "hooks" / "pre-commit"
        fv.install(self.repo, 50)                                                    # our own can be updated
        path.write_text("#!/bin/sh\necho theirs\n")
        with self.assertRaisesRegex(fv.FitError, "left alone"):
            fv.install(self.repo, 50)
        self.assertIn("theirs", path.read_text())


if __name__ == "__main__":
    unittest.main()
