"""Named text styles: what a Text.style other than "default" and "box" looks like. draw.py hands such a Text here.

    Text("this word pops", start=0, duration=2, style="word_pop")

word_pop    one word at a time, big and outlined, popping in as it is said
karaoke     a short phrase, outlined; the color sweeps through each word as it is said and said words stay colored
hook_card   a light card as wide as the safe zone, with an accent bar and dark lettering
rank_badge  a badge in the accent color, round for up to three letters ("#3") and a pill for more ("TOP 5"),
            a rounded rectangle when that takes more than one line
timer       a dark disc holding the seconds left, inside a ring that empties over the text's time. A whole number
            as the text is where the count starts ("3" over three seconds, or "3", "2", "1" of a second each); any
            other text is written on a chip under the disc and the count is the seconds the text has left
chip        label chips in the accent color; "|" in the text makes several, side by side

The role gives the letter size and the position the height inside the safe zone, as for the other styles. A style
stays inside that zone, also at the largest moment of its entrance. Word times come from Text.words; without them
the words share the text's time evenly, which is not synced to any speech.

A new style is a Style subclass registered with @style("name").

The sizes, timings and colors are guesses that look reasonable on a phone; none is measured.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

HIGHLIGHT = (255, 220, 40, 255)          # RGBA; the accent of every style
INK = (20, 20, 24, 255)                  # dark lettering on a light or accent fill
CARD = (248, 248, 245, 245)
DISC = (12, 12, 16, 220)
WHITE = (255, 255, 255, 255)
BLACK = (0, 0, 0, 255)

POP_S = 0.18                             # how long an entrance takes
PAGE_WORDS = 5                           # most words of a karaoke phrase
PAGE_CHARS = 28                          # most letters of a karaoke phrase, spaces included

STYLES: dict[str, type] = {}


def style(name: str):
    """Register a Style subclass as the drawing of Text.style == `name`."""
    def register(cls):
        if name in STYLES or name in ("default", "box"):
            raise ValueError(f"there is a text style called {name!r} already")
        STYLES[name] = cls
        return cls
    return register


@dataclass
class Job:
    """One Text, ready to draw: cleaned words and their times, and where it may go in the frame's own pixels."""
    words: list                          # strings
    times: list                          # (start, end) of each word, or [] when the plan gave none
    start: float
    duration: float
    size: int                            # letter height the role asks for
    zone: tuple                          # left, top, right, bottom
    height: float                        # 0 at the top of the zone .. 1 at its bottom
    font: str | None


def load_font(font_file: str | None, points: int):
    from PIL import ImageFont

    return ImageFont.truetype(font_file, points) if font_file else ImageFont.load_default(points)


def wrap(words: list[str], font, width: float) -> list[list[int]]:
    """The indices of `words` in lines no wider than `width`; a word wider than that has a line to itself."""
    lines: list[list[int]] = []
    for i, word in enumerate(words):
        joined = " ".join(words[j] for j in [*lines[-1], i]) if lines else word
        if lines and font.getlength(joined) <= width:
            lines[-1].append(i)
        else:
            lines.append([i])
    return lines


def balanced(words: list[str], font, width: float) -> list[list[int]]:
    """As few lines as wrap() needs, of much the same length, so no word is left alone under a full line."""
    lines = wrap(words, font, width)
    low, high = 0.0, width
    while high - low > 2:
        middle = (low + high) / 2
        if len(wrap(words, font, middle)) > len(lines):
            low = middle
        else:
            high = middle
    return wrap(words, font, high)


def _block(words: list[str], font, size: int, width: float, fill, stroke: int = 0):
    """The words wrapped and centered, cut close around the ink, as (RGBA image, box of each word in it). The
    layout does not depend on `fill`, so two colors of the same words lie exactly on each other."""
    from PIL import Image, ImageDraw

    lines = balanced(words, font, width - 2 * stroke)
    step, margin = round(size * 1.2), size // 2 + stroke
    widest = max(font.getlength(" ".join(words[i] for i in line)) for line in lines)
    canvas = (int(widest) + 2 * margin, step * len(lines) + 2 * margin)
    art = Image.new("RGBA", canvas, (0, 0, 0, 0))
    pen = ImageDraw.Draw(art)
    boxes: list = [None] * len(words)
    for row, line in enumerate(lines):
        x = (canvas[0] - font.getlength(" ".join(words[i] for i in line))) / 2
        y = margin + step * (row + 0.5)
        for i in line:
            pen.text((x, y), words[i], font=font, anchor="lm", fill=fill, stroke_width=stroke, stroke_fill=BLACK)
            boxes[i] = (x - stroke, y - step / 2, x + font.getlength(words[i]) + stroke, y + step / 2)
            x += font.getlength(words[i] + " ")
    ink = art.getbbox()
    if ink is None:
        raise ValueError(f"the font cannot draw {' '.join(words)!r}")
    boxes = [(a - ink[0], b - ink[1], c - ink[0], d - ink[1]) for a, b, c, d in boxes]
    return art.crop(ink), boxes


def _bgra(art) -> np.ndarray:
    return cv2.cvtColor(np.asarray(art), cv2.COLOR_RGBA2BGRA)


def _pill(size: tuple[int, int], fill, outline=None, width: int = 0, radius: int | None = None):
    """A panel with fully round ends, or corners of `radius`; with `outline`, a dark line outside it keeps it apart from a light picture."""
    from PIL import Image, ImageDraw

    art = Image.new("RGBA", size, (0, 0, 0, 0))
    pen = ImageDraw.Draw(art)
    radius = min(size) // 2 if radius is None else radius
    if outline is None:
        pen.rounded_rectangle((0, 0, size[0] - 1, size[1] - 1), radius=radius, fill=fill)
    else:
        edge = max(1, width // 2)
        pen.rounded_rectangle((0, 0, size[0] - 1, size[1] - 1), radius=radius, fill=BLACK)
        pen.rounded_rectangle((edge, edge, size[0] - 1 - edge, size[1] - 1 - edge), radius=max(1, radius - edge),
                              fill=fill, outline=outline, width=width)
    return art


def _center(panel, art) -> None:
    panel.alpha_composite(art, ((panel.width - art.width) // 2, (panel.height - art.height) // 2))


class Style:
    """Subclasses say what to show at a time (`art`); placing it, and the entrance, are done here."""

    peak = 1.0                  # the largest scale of the entrance: room is kept for it inside the zone
    enter_from = 1.0            # the scale the entrance starts at
    grow = 1.0                  # letter height as a multiple of the role's

    def __init__(self, job: Job):
        self.job = job
        self.size = max(8, round(job.size * self.grow))
        left, top, right, bottom = job.zone
        self.limit = (int((right - left) / self.peak), int((bottom - top) / self.peak))
        self.cache: dict = {}

    def art(self, now: float) -> np.ndarray | None:
        raise NotImplementedError

    def entered(self, now: float) -> float:
        """When what is on screen at `now` came in."""
        return self.job.start

    def scale(self, now: float) -> float:
        t = max(0.0, now - self.entered(now)) / POP_S
        if t >= 1 or (self.enter_from == 1.0 and self.peak == 1.0):
            return 1.0
        if self.peak == 1.0:
            return self.enter_from + (1.0 - self.enter_from) * t
        if t < 0.6:                                              # out past full size, then back
            return self.enter_from + (self.peak - self.enter_from) * t / 0.6
        return self.peak - (self.peak - 1.0) * (t - 0.6) / 0.4

    def fitted(self, paint):
        """`paint(size)` gives (width, height, result). Shrinks the letters until that fits the zone."""
        size = self.size
        while True:
            width, height, result = paint(size)
            if width <= self.limit[0] and height <= self.limit[1]:
                return result
            if size <= 8:
                raise ValueError(f"the text is too long for the safe zone: {' '.join(self.job.words)[:60]!r}")
            size = max(8, int(size * 0.9))

    def cached(self, key, make):
        if key not in self.cache:
            self.cache[key] = make()
        return self.cache[key]

    def draw(self, canvas: np.ndarray, now: float) -> None:
        from editkit.effects import overlay

        art = self.art(now)
        if art is None:
            return
        left, top, right, bottom = self.job.zone
        room = art.shape[0] * self.peak
        center = (left + (right - left) / 2, top + room / 2 + (bottom - top - room) * self.job.height)
        overlay(canvas, art, center, self.scale(now))


class _Spoken(Style):
    """A style that follows the words as they are said."""

    def __init__(self, job: Job):
        super().__init__(job)
        each = job.duration / len(job.words)
        self.times = job.times or [(job.start + i * each, job.start + (i + 1) * each) for i in range(len(job.words))]

    def current(self, now: float) -> int | None:
        """The last word that has started, or None before the first."""
        started = [i for i, (start, _) in enumerate(self.times) if start <= now + 1e-6]
        return max(started, key=lambda i: (self.times[i][0], i)) if started else None


@style("word_pop")
class WordPop(_Spoken):
    peak, enter_from, grow = 1.15, 0.6, 1.6

    def entered(self, now: float) -> float:
        i = self.current(now)
        return self.job.start if i is None else self.times[i][0]

    def art(self, now: float) -> np.ndarray | None:
        i = self.current(now)
        if i is None:
            return None

        def paint(size):
            art, _ = _block([self.job.words[i]], load_font(self.job.font, size), size, self.limit[0], WHITE,
                            max(2, round(size / 10)))
            return art.width, art.height, _bgra(art)

        return self.cached(i, lambda: self.fitted(paint))


def phrases(words: list[str]) -> list[range]:
    """`words` cut into short runs to show one at a time: by count, by length and at the end of a sentence."""
    starts, letters = [0], len(words[0])
    for i in range(1, len(words)):
        letters += 1 + len(words[i])
        if i - starts[-1] >= PAGE_WORDS or letters > PAGE_CHARS or words[i - 1].endswith((".", "!", "?")):
            starts.append(i)
            letters = len(words[i])
    return [range(a, b) for a, b in zip(starts, [*starts[1:], len(words)])]


@style("karaoke")
class Karaoke(_Spoken):
    grow = 1.15

    def __init__(self, job: Job):
        super().__init__(job)
        self.pages = phrases(job.words)

    def _page(self, page: range):
        words = [self.job.words[i] for i in page]

        def paint(size):
            font, stroke = load_font(self.job.font, size), max(2, round(size / 12))
            white, boxes = _block(words, font, size, self.limit[0], WHITE, stroke)
            lit, _ = _block(words, font, size, self.limit[0], HIGHLIGHT, stroke)
            return white.width, white.height, (_bgra(white), _bgra(lit), boxes)

        return self.fitted(paint)

    def art(self, now: float) -> np.ndarray:
        current = self.current(now)
        page = next(p for p in self.pages if (current or 0) in p)
        white, lit, boxes = self.cached(page.start, lambda: self._page(page))
        art = white.copy()
        for i, (left, top, right, bottom) in zip(page, boxes):
            if current is None or i > current:
                continue
            start, end = self.times[i]
            said = 1.0 if i < current or end <= start else min(1.0, max(0.0, (now - start) / (end - start)))
            x0, y0 = max(0, int(left)), max(0, int(top))
            x1, y1 = max(x0, int(math.ceil(left + (right - left) * said))), int(math.ceil(bottom))
            art[y0:y1, x0:x1] = lit[y0:y1, x0:x1]
        return art


@style("hook_card")
class HookCard(Style):
    enter_from = 0.85

    def _paint(self, size: int):
        from PIL import Image, ImageDraw

        pad, bar, edge = round(size * 0.5), max(3, round(size * 0.18)), max(1, round(size / 24))
        text, _ = _block(self.job.words, load_font(self.job.font, size), size, self.limit[0] - 2 * pad, INK)
        card = Image.new("RGBA", (max(self.limit[0], text.width + 2 * pad), text.height + 2 * pad + bar),
                         (0, 0, 0, 0))
        pen = ImageDraw.Draw(card)
        pen.rounded_rectangle((0, 0, card.width - 1, card.height - 1), radius=pad, fill=CARD, outline=BLACK,
                              width=edge)
        pen.rounded_rectangle((pad, pad // 2, card.width - pad, pad // 2 + bar), radius=bar // 2, fill=HIGHLIGHT,
                              outline=BLACK, width=edge)
        card.alpha_composite(text, ((card.width - text.width) // 2, pad + bar))
        return card.width, card.height, _bgra(card)

    def art(self, now: float) -> np.ndarray:
        return self.cached(None, lambda: self.fitted(self._paint))


@style("rank_badge")
class RankBadge(Style):
    peak, enter_from, grow = 1.15, 0.4, 1.4

    def _paint(self, size: int):
        pad, border = round(size * 0.55), max(2, round(size / 11))
        text, boxes = _block(self.job.words, load_font(self.job.font, size), size, self.limit[0] - 2 * pad, INK)
        width, height = text.width + 2 * pad, text.height + 2 * pad
        lines = len({top for _, top, _, _ in boxes})
        if len(" ".join(self.job.words)) <= 3:           # "#1" or "10" is round, not a stubby pill
            width = height = max(width, height)
        badge = _pill((max(width, height), height), HIGHLIGHT, WHITE, border,
                      pad if lines > 1 else None)       # round ends would cut the corners of a block of lines
        _center(badge, text)
        return badge.width, badge.height, _bgra(badge)

    def art(self, now: float) -> np.ndarray:
        return self.cached(None, lambda: self.fitted(self._paint))


def _chips(parts: list[str], font_file: str | None, size: int, width: int):
    """One chip for each part, in centered rows no wider than `width` where the chips allow it, as one image."""
    from PIL import Image

    font = load_font(font_file, size)
    pad, gap, border = round(size * 0.45), round(size * 0.3), max(1, round(size / 16))
    chips = []
    for part in parts:
        side = pad
        text, boxes = _block(part.split(), font, size, width - 2 * side, INK)
        one_line = len({top for _, top, _, _ in boxes}) == 1
        if one_line:                                     # the round ends need more room than `pad` at the sides
            side = max(pad, (text.height + pad) // 2)
            if text.width + 2 * side > width:
                text, boxes = _block(part.split(), font, size, width - 2 * side, INK)
                one_line = len({top for _, top, _, _ in boxes}) == 1
                if not one_line:
                    side = pad
        chip = _pill((text.width + 2 * side, text.height + pad), HIGHLIGHT, WHITE, border,
                     None if one_line else pad)          # round ends would cut the corners of a block of lines
        _center(chip, text)
        chips.append(chip)
    rows: list = []
    for chip in chips:
        if rows and sum(c.width for c in rows[-1]) + gap * len(rows[-1]) + chip.width <= width:
            rows[-1].append(chip)
        else:
            rows.append([chip])
    wide = [sum(c.width for c in row) + gap * (len(row) - 1) for row in rows]
    tall = [max(c.height for c in row) for row in rows]
    art = Image.new("RGBA", (max(wide), sum(tall) + gap * (len(rows) - 1)), (0, 0, 0, 0))
    top = 0
    for row, row_width, row_height in zip(rows, wide, tall):
        left = (art.width - row_width) // 2
        for chip in row:
            art.alpha_composite(chip, (left, top + (row_height - chip.height) // 2))
            left += chip.width + gap
        top += row_height + gap
    return art


@style("chip")
class Chip(Style):
    peak, enter_from = 1.1, 0.6

    def _paint(self, size: int):
        parts = [part.strip() for part in " ".join(self.job.words).split("|") if part.strip()]
        if not parts:
            raise ValueError("a chip needs a label")
        art = _chips(parts, self.job.font, size, self.limit[0])
        return art.width, art.height, _bgra(art)

    def art(self, now: float) -> np.ndarray:
        return self.cached(None, lambda: self.fitted(self._paint))


@style("timer")
class Timer(Style):
    grow = 1.2

    def __init__(self, job: Job):
        super().__init__(job)
        text = " ".join(job.words)
        self.first = int(text) if text.isdecimal() else None
        self.label = "" if self.first is not None else text

    def count(self, now: float) -> int:
        """The number on the disc."""
        elapsed = max(0.0, now - self.job.start)
        if self.first is None:
            return max(1, math.ceil(self.job.duration - elapsed - 1e-6))
        return max(min(self.first, 1), self.first - int(elapsed + 1e-6))

    def _face(self, number: int):
        """The disc with its number and the label under it, without the ring: (BGRA, center, radius, width)."""
        from PIL import Image, ImageDraw

        def paint(size):
            across = round(size * 2.6)
            ring = max(3, round(across * 0.09))
            digits = str(number)
            points = round(across * 0.5)
            while points > 8 and load_font(self.job.font, points).getlength(digits) > across - 6 * ring:
                points -= 2
            text, _ = _block([digits], load_font(self.job.font, points), points, across, WHITE, max(1, points // 20))
            disc = Image.new("RGBA", (across, across), (0, 0, 0, 0))
            ImageDraw.Draw(disc).ellipse((0, 0, across - 1, across - 1), fill=DISC, outline=WHITE,
                                         width=max(1, ring // 4))
            _center(disc, text)
            face = disc
            if self.label:
                chip = _chips([self.label], self.job.font, max(8, round(size * 0.7)), self.limit[0])
                gap = max(2, size // 6)
                face = Image.new("RGBA", (max(across, chip.width), across + gap + chip.height), (0, 0, 0, 0))
                face.alpha_composite(disc, ((face.width - across) // 2, 0))
                face.alpha_composite(chip, ((face.width - chip.width) // 2, across + gap))
            center = (face.width // 2, across // 2)
            return face.width, face.height, (_bgra(face), center, across // 2 - ring, ring)

        return self.fitted(paint)

    def art(self, now: float) -> np.ndarray:
        number = self.count(now)
        face, center, radius, ring = self.cached(number, lambda: self._face(number))
        art = face.copy()
        left = min(1.0, max(0.0, 1 - (now - self.job.start) / self.job.duration))
        accent = (HIGHLIGHT[2], HIGHLIGHT[1], HIGHLIGHT[0], 255)
        cv2.ellipse(art, center, (radius, radius), 0, 0, 360, (90, 90, 90, 255), ring, cv2.LINE_AA)
        if left > 0:                                      # from twelve o'clock, what is left of the time
            cv2.ellipse(art, center, (radius, radius), -90, 0, 360 * left, accent, ring, cv2.LINE_AA)
        return art
