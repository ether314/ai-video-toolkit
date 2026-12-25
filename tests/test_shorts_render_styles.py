"""The named text styles: each is legible, stays inside the safe zone and moves the way its name says."""
from __future__ import annotations

import importlib.util
import shutil
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

NEEDED = ("numpy", "cv2", "PIL")
READY = not [name for name in NEEDED if importlib.util.find_spec(name) is None]
FFMPEG = shutil.which("ffmpeg") and shutil.which("ffprobe")

if READY:
    import cv2
    import numpy as np

    from shorts.media import Media
    from shorts.render import draw, render, styles
    from shorts.timeline import Clip, Text, Timeline

NAMES = ("word_pop", "karaoke", "hook_card", "rank_badge", "timer", "chip")
FPS = 30
WIDTH, HEIGHT = 540, 960
ZONE = (120, 270, 940, 1248)                  # safe_zone.strict on 1080x1920
HALF = (60, 135, 470, 624)                    # the same at half size
BACK = (90, 40, 20)                           # BGR, a flat dark blue
LONG = "This is a fairly long line of words that will not fit on one line. " * 2


def drawn(text, seconds: float, back=BACK):
    """The frame `seconds` into the video with only `text` on it."""
    one = draw._Text(text, FPS, WIDTH, HEIGHT, ZONE)
    canvas = np.full((HEIGHT, WIDTH, 3), back, np.uint8)
    one.draw(canvas, round(seconds * FPS))
    return canvas


def ink(frame, back=BACK):
    """(row, column) of every pixel the text changed."""
    return np.argwhere(np.abs(frame.astype(int) - np.array(back)).max(axis=2) > 40)


def box(frame, back=BACK):
    found = ink(frame, back)
    (top, left), (bottom, right) = found.min(axis=0), found.max(axis=0)
    return int(left), int(top), int(right), int(bottom)


def yellow(frame):
    b, g, r = (frame[:, :, i].astype(int) for i in range(3))
    return np.argwhere((r > 190) & (g > 170) & (b < 120))


def timed(*words, each: float = 0.5):
    return [[word, i * each, (i + 1) * each] for i, word in enumerate(words)]


@unittest.skipUnless(READY, "needs numpy, opencv and Pillow")
class Every(unittest.TestCase):
    def test_the_named_styles_are_registered(self):
        self.assertEqual(set(NAMES) - set(styles.STYLES), set())

    def test_a_name_is_registered_once_and_the_plain_ones_are_taken(self):
        for name in ("karaoke", "box", "default"):
            with self.assertRaises(ValueError):
                styles.style(name)(styles.Style)

    def test_a_style_nobody_registered_is_an_error_not_plain_text(self):
        with self.assertRaisesRegex(ValueError, "unknown text style 'karaokee'.*karaoke"):
            drawn(Text("HI", 0, 1, style="karaokee"), 0.5)

    def test_every_style_stays_inside_the_safe_zone_at_every_moment(self):
        left, top, right, bottom = HALF
        cases = {"word_pop": "Supercalifragilisticexpialidocious", "timer": "GET READY TO GUESS " * 4,
                 "chip": "NO SIGN UP | TWO MINUTES | " * 4 + "FREE"}
        for name in NAMES:
            for position in ("top", "center", "bottom"):
                text = Text(cases.get(name, LONG), 0, 1.0, role="hook", position=position, style=name)
                for number in range(FPS):
                    x0, y0, x1, y1 = box(drawn(text, number / FPS))
                    with self.subTest(name=name, position=position, frame=number):
                        self.assertTrue(left - 1 <= x0 and x1 <= right + 1 and top - 1 <= y0 and y1 <= bottom + 1,
                                        f"{x0},{y0} to {x1},{y1}")

    def test_every_style_can_be_read_on_white_and_on_black(self):
        for name in NAMES:
            text = Text("3" if name == "timer" else "READ ME", 0, 1.0, role="title", position="center", style=name)
            on_white, on_black = drawn(text, 0.8, (255, 255, 255)), drawn(text, 0.8, (0, 0, 0))
            with self.subTest(name):
                self.assertGreater((on_white.max(axis=2) < 60).sum(), 200, "no dark outline, box or lettering")
                self.assertGreater((on_black.max(axis=2) > 200).sum(), 200, "nothing bright on black")

    def test_the_position_picks_the_height(self):
        for name in NAMES:
            tops = [box(drawn(Text("7", 0, 1.0, position=position, style=name), 0.8))[1]
                    for position in ("top", "center", "bottom")]
            with self.subTest(name):
                self.assertLess(tops[0] + 100, tops[1])
                self.assertLess(tops[1] + 100, tops[2])

    def test_a_text_that_cannot_fit_is_an_error(self):
        for name in ("karaoke", "hook_card", "rank_badge", "chip"):
            with self.subTest(name), self.assertRaisesRegex(ValueError, "too long"):
                drawn(Text("W" * 400, 0, 1.0, style=name), 0.5)


@unittest.skipUnless(READY, "needs numpy, opencv and Pillow")
class Captions(unittest.TestCase):
    def test_word_pop_shows_only_the_word_being_said(self):
        def width(text, at):
            x0, _, x1, _ = box(drawn(text, at))
            return x1 - x0

        said = Text("I WONDERFUL", 0, 1.0, style="word_pop", words=timed("I", "WONDERFUL"))
        self.assertLess(width(said, 0.4) * 3, width(said, 0.9))

    def test_word_pop_comes_in_small_passes_its_size_and_settles(self):
        said = Text("POP", 0, 1.0, style="word_pop", words=[["POP", 0.2, 0.9]])
        self.assertEqual(len(ink(drawn(said, 0.1))), 0, "nothing before the first word")
        first, over, settled = (len(ink(drawn(said, at))) for at in (0.2, 0.3, 0.8))
        self.assertLess(first, settled * 0.7)
        self.assertGreater(over, settled * 1.1)

    def test_karaoke_sweeps_through_the_word_and_said_words_stay_colored(self):
        said = Text("ALPHA BRAVO", 0, 2.0, style="karaoke", words=timed("ALPHA", "BRAVO", each=1.0))
        counts = [len(yellow(drawn(said, at))) for at in (0.0, 0.3, 0.6, 1.0, 1.5, 1.95)]
        self.assertEqual(counts[0], 0)
        self.assertEqual(counts, sorted(counts))
        self.assertLess(counts[1], counts[3] * 0.6, "the first word fills from its start, not all at once")
        self.assertLess(yellow(drawn(said, 0.6))[:, 1].max(), yellow(drawn(said, 1.95))[:, 1].max() - 30)
        self.assertEqual(box(drawn(said, 0.0)), box(drawn(said, 1.95)), "the letters do not move")

    def test_karaoke_shows_one_short_phrase_at_a_time(self):
        words = "one two three four five six seven. eight nine".split()
        self.assertEqual([[words[i] for i in page] for page in styles.phrases(words)],
                         [["one", "two", "three", "four", "five"], ["six", "seven."], ["eight", "nine"]])
        long = ["extraordinarily", "complicated", "vocabulary"]
        self.assertEqual([len(page) for page in styles.phrases(long)], [2, 1])

    def test_no_word_is_left_alone_under_a_full_line(self):
        class Font:
            def getlength(self, text):
                return 10 * len(text)

        words = "this word is being said".split()
        self.assertEqual(styles.wrap(words, Font(), 200), [[0, 1, 2, 3], [4]])
        self.assertEqual(styles.balanced(words, Font(), 200), [[0, 1, 2], [3, 4]])

    def test_without_word_times_the_words_share_the_time_evenly(self):
        said = Text("ALPHA BRAVO", 1.0, 2.0, style="karaoke")
        self.assertEqual(len(yellow(drawn(said, 1.0))), 0)
        half, full = len(yellow(drawn(said, 2.0))), len(yellow(drawn(said, 2.95)))
        self.assertTrue(0 < half < full * 0.75, f"{half} of {full}")


@unittest.skipUnless(READY, "needs numpy, opencv and Pillow")
class Cards(unittest.TestCase):
    def test_the_hook_card_is_a_light_panel_as_wide_as_the_zone(self):
        frame = drawn(Text("WAIT FOR IT", 0, 1.0, role="hook", position="upper", style="hook_card"), 0.8)
        x0, y0, x1, y1 = box(frame)
        self.assertGreater(x1 - x0, (HALF[2] - HALF[0]) * 0.97)
        panel = frame[y0:y1, x0:x1]
        self.assertGreater((panel.min(axis=2) > 220).mean(), 0.5)
        self.assertGreater((panel.max(axis=2) < 60).sum(), 500, "dark lettering on it")

    def test_the_hook_card_is_readable_from_its_first_frame(self):
        card = Text("WAIT", 0, 1.0, role="hook", style="hook_card")
        first, settled = box(drawn(card, 0.0)), box(drawn(card, 0.8))
        self.assertGreater(first[2] - first[0], (settled[2] - settled[0]) * 0.8)
        self.assertLess(first[2] - first[0], settled[2] - settled[0])


@unittest.skipUnless(READY, "needs numpy, opencv and Pillow")
class BadgesAndTimers(unittest.TestCase):
    def test_a_short_rank_is_a_round_badge_in_the_accent_color(self):
        frame = drawn(Text("#1", 0, 1.0, role="title", position="top", style="rank_badge"), 0.8)
        x0, y0, x1, y1 = box(frame)
        self.assertLess(abs((x1 - x0) - (y1 - y0)), (y1 - y0) * 0.25)
        self.assertGreater(len(yellow(frame)), (x1 - x0) * (y1 - y0) * 0.4)

    def test_every_letter_of_a_badge_of_several_lines_is_on_the_fill(self):
        for label in ("NUMBER ONE PICK", "THE MOST DANGEROUS ANIMAL ON THE WHOLE PLANET TODAY"):
            placed, center = [], styles._center

            def keep(panel, art):
                placed.append((np.asarray(panel).copy(), np.asarray(art).copy()))
                center(panel, art)

            with self.subTest(label), mock.patch.object(styles, "_center", keep):
                drawn(Text(label, 0, 1.0, role="title", position="center", style="rank_badge"), 0.8)
                panel, art = placed[-1]
                top, left = (panel.shape[0] - art.shape[0]) // 2, (panel.shape[1] - art.shape[1]) // 2
                under = panel[top:top + art.shape[0], left:left + art.shape[1]][art[:, :, 3] > 128]
                self.assertGreater(art.shape[0], 90, "more than one line")
                self.assertEqual(int((under != styles.HIGHLIGHT).any(axis=1).sum()), 0)

    def test_chips_side_by_side_are_apart(self):
        frame = drawn(Text("FREE | EASY", 0, 1.0, role="label", style="chip"), 0.8)
        columns = np.unique(ink(frame)[:, 1])
        self.assertEqual(int((np.diff(columns) > 3).sum()), 1, "two chips with a gap between them")

    def test_a_long_chip_label_wraps_at_the_role_s_letter_size(self):
        chips, center = styles._chips, styles._center
        sizes, placed = [], []

        def keep_size(parts, font_file, size, width):
            sizes.append(size)
            return chips(parts, font_file, size, width)

        def keep(panel, art):
            placed.append((np.asarray(panel).copy(), np.asarray(art).copy()))
            center(panel, art)

        for style in ("chip", "timer"):
            for label in ("save this for your", "save this for your next trip to the coast",
                          "save this for your next long weekend trip to the coast and share it"):
                sizes.clear()
                placed.clear()
                with self.subTest(style=style, label=label), mock.patch.object(styles, "_chips", keep_size), \
                        mock.patch.object(styles, "_center", keep):
                    drawn(Text(label, 0, 1.0, role="caption", position="center", style=style), 0.8)
                    self.assertEqual(len(set(sizes)), 1, f"shrunk to fit: {sizes}")
                    panel, art = placed[-1]
                    self.assertLessEqual(panel.shape[1], HALF[2] - HALF[0])
                    top, left = (panel.shape[0] - art.shape[0]) // 2, (panel.shape[1] - art.shape[1]) // 2
                    under = panel[top:top + art.shape[0], left:left + art.shape[1]][art[:, :, 3] > 128]
                    self.assertEqual(int((under != styles.HIGHLIGHT).any(axis=1).sum()), 0, "letters off the fill")

    def timer(self, text: str, duration: float):
        return draw._Text(Text(text, 0, duration, role="title", style="timer"), FPS, WIDTH, HEIGHT, ZONE).styled

    def test_a_number_is_where_the_count_starts(self):
        whole = self.timer("3", 3.0)
        self.assertEqual([whole.count(at) for at in (0.0, 0.9, 1.0, 2.0, 2.9)], [3, 3, 2, 1, 1])
        single = self.timer("2", 1.0)
        self.assertEqual([single.count(at) for at in (0.0, 0.9)], [2, 2])

    def test_other_text_counts_the_seconds_left_and_is_written_under(self):
        labelled = self.timer("GUESS", 3.0)
        self.assertEqual([labelled.count(at) for at in (0.0, 1.0, 2.5)], [3, 2, 1])
        plain = box(drawn(Text("3", 0, 3.0, role="title", position="top", style="timer"), 0.5))
        under = box(drawn(Text("GUESS", 0, 3.0, role="title", position="top", style="timer"), 0.5))
        self.assertGreater(under[3], plain[3] + 20)

    def test_the_ring_empties(self):
        clock = Text("WAIT", 0, 4.0, role="title", position="center", style="timer")
        counts = [len(yellow(drawn(clock, at))) for at in (0.0, 1.0, 2.0, 3.0)]
        chip = counts[3] - (counts[2] - counts[3])          # what stays yellow besides the ring
        ring = [count - chip for count in counts]
        self.assertTrue(ring[0] > ring[1] > ring[2] > ring[3], str(counts))
        self.assertAlmostEqual(ring[2] / ring[0], 0.5, delta=0.12)


@unittest.skipUnless(READY and FFMPEG, "needs ffmpeg, numpy, opencv and Pillow")
class Rendered(unittest.TestCase):
    def test_a_video_with_every_style_is_drawn_and_each_is_on_screen_at_its_time(self):
        with tempfile.TemporaryDirectory() as work:
            back = Path(work) / "back.png"
            cv2.imwrite(str(back), np.full((HEIGHT, WIDTH, 3), BACK, np.uint8))
            texts = [Text("3" if name == "timer" else "HELLO THERE", i * 0.5, 0.5, position="center", style=name)
                     for i, name in enumerate(NAMES)]
            timeline = Timeline(clips=[Clip(str(back), 0, len(NAMES) * 0.5)], texts=texts, width=WIDTH,
                                height=HEIGHT, fps=10)
            media = Media(render(timeline, Path(work) / "styles.mp4"))
            frames = media.frames(fps=0, width=media.video.width)[1]
            for i, name in enumerate(NAMES):
                with self.subTest(name):
                    changed = np.abs(frames[i * 5 + 3].astype(int) - np.array(BACK)).max(axis=2) > 60
                    self.assertGreater(changed.sum(), 500)


if __name__ == "__main__":
    unittest.main()
