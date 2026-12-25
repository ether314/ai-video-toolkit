"""Faults a viewer can see in the picture: it freezes or stutters, is soft or blocky, badly exposed, boxed in by
bars, or flashes fast enough to be a danger to people with photosensitive epilepsy.

    picture.frozen      the picture does not stand completely still for more than max_s 3
    picture.judder      moving footage does not repeat frames: max_share 0.1 of its frames, or an even rate of at
                        least min_fps 20 (30 pictures a second in a 60 fps file is smooth, 15 is not)
    picture.blur        no shot is soft: max_blur 0.55, on the sharpest tiles of each picture (so a blurred
                        background is not a soft shot). Fails when over fail_share 0.5 of the video is soft
    picture.blocking    no squares left by compression: max_ratio 1.5, the faint steps across the 8 pixel grid
                        against the faint steps elsewhere. Warns over warn_share 0.25 of the pictures sampled
    picture.exposure    under: even the brightest 1% stays below dark 90. Over: the darkest 1% stays above
                        washed 130 and the mean above bright 190 (in the pixel's weakest color, so a flat yellow is
                        not "over"). Warns over warn_share 0.1 of the video, fails over fail_share 0.8
    picture.letterbox   no black or white bars baked in, top and bottom or left and right: each at least min_bar
                        0.03 of the picture, in over warn_share 0.25 of the video. Warns, and fails when together
                        they take over fail_share 0.25 of the picture
    picture.flashing    at most max_flashes 3 in any second, over at least area 0.05 of the picture, general or
                        saturated red. Fails

The 3 flashes, what counts as a general flash (a swing of 0.1 in relative luminance, the darker side below 0.8) and
as a red one are WCAG 2.3.1's. Its area is not: WCAG says 25% of any 10 degree visual field, and area 0.05 is a guess
at what that is on a phone which fills the view. That and every other threshold is a guess to tune on real results,
and platforms.json may override each under the check's id, by the names above.

What these do not do. A still picture that is meant to be still warns as frozen: the two look the same. Blocking is
only seen on an 8 pixel grid at the file's own size, so footage that was scaled after it was compressed is missed.
Bars of another color, or with anything written in them, are not seen. The flash test adds up the area anywhere in
the frame, whether or not the flashes are close together or in step, and reads pictures 135 px wide: it is a screen,
not a certified Harding test.
"""
from __future__ import annotations

import math
import subprocess
import tempfile
from collections import deque

from shorts.checks import check, failed, passed, skipped, warned
from shorts.vision import shots

MOTION_WIDTH = 135
MAX_RATE = 60.0
SAMPLE_FPS = 2.0
PIXEL_STEP = 6           # of 255: a pixel that moved by more than this is different
SAME_SHARE = 0.002       # share of different pixels under which two pictures are the same picture
MOVING_SHARE = 0.02      # share of different pixels from which a picture is clearly moving


# ------------------------------------------------------------------ decoding
def _stream(media, filters: str, width: int, height: int, channels: int):
    """Frames one at a time, so the length of the video does not set how much memory is used."""
    import numpy as np

    size = width * height * channels
    shape = (height, width, channels) if channels > 1 else (height, width)
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-nostdin", "-i", str(media.path), "-map", "0:v:0", "-vf", filters,
             "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24" if channels == 3 else "gray", "-"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=errors)
        try:
            while len(raw := process.stdout.read(size)) == size:
                yield np.frombuffer(raw, np.uint8).reshape(shape)
        finally:
            process.stdout.close()
            if process.poll() is None:
                process.kill()
            code = process.wait()
        if code != 0:
            errors.seek(0)
            raise RuntimeError(f"ffmpeg failed: {errors.read().decode(errors='replace').strip()[-400:]}")


def _not_decoded():
    return failed("no picture frames could be decoded, so the picture was not checked", expected="at least one frame")


# ------------------------------------------------------------------ flashing
class _Swings:
    """Opposing changes of at least `step`, counted cell by cell over one second (`second` frames).

    A flash is the same place changing and changing back. Were any cells' rise answered by any others' fall, every
    moving edge would flash."""

    def __init__(self, step: float, area: float, second: int, ceiling: float | None = None):
        self.step, self.area, self.second, self.ceiling = step, area, second, ceiling
        self.most, self.at = 0, 0.0
        self.low = None

    def add(self, value, time: float) -> None:
        import numpy as np

        if self.low is None:
            self.low, self.high = value.copy(), value.copy()
            self.way = np.zeros(value.shape, np.int8)
            self.count = np.zeros(value.shape, np.int32)
            self.recent: deque = deque()
            return
        self.low = np.minimum(self.low, value)
        self.high = np.maximum(self.high, value)
        up = (self.way != 1) & (value - self.low >= self.step)
        down = (self.way != -1) & (self.high - value >= self.step)
        if self.ceiling is not None:            # WCAG: only when the darker of the two is below 0.8
            up &= self.low < self.ceiling
            down &= value < self.ceiling
        moved = up | down
        self.way[up], self.way[down] = 1, -1
        self.low[moved], self.high[moved] = value[moved], value[moved]
        self.recent.append((time, moved))
        self.count += moved
        if len(self.recent) > self.second:
            self.count -= self.recent.popleft()[1]
        cells = max(1, math.ceil(self.area * value.size))
        changes = int(np.partition(self.count, -cells, axis=None)[-cells])     # made by each of that many cells
        if changes > self.most:
            self.most = changes
            self.at = next(when for when, cell in self.recent if cell.any())

    def worst(self) -> tuple[int, float]:
        """(the most changes within one second, the time of the first change in that second)."""
        return self.most, self.at


def _cells(frame, table):
    """Linear red, green and blue of a grid of 5x5 pixel cells."""
    height, width = frame.shape[0] // 5, frame.shape[1] // 5
    linear = table[frame[: height * 5, : width * 5]]
    cells = linear.reshape(height, 5, width, 5, 3).mean(axis=(1, 3))
    return cells[..., 2], cells[..., 1], cells[..., 0]


# ------------------------------------------------------------------ one pass over every frame
def _motion(media) -> dict:
    """For each frame the share of pixels unlike the frame before, the still stretches, and the flashes."""
    def make():
        import numpy as np

        info = media.video
        rate = min(info.fps or 30.0, MAX_RATE)
        width = MOTION_WIDTH
        height = max(10, round(info.height * width / info.width / 2) * 2)
        levels = np.arange(256) / 255
        table = np.where(levels <= 0.04045, levels / 12.92, ((levels + 0.055) / 1.055) ** 2.4).astype(np.float32)
        area = media.spec.get("picture.flashing", "area", 0.05)
        second = max(1, round(rate))
        light = _Swings(0.1, area, second, ceiling=0.8)
        red = _Swings(20.0, area, second)
        changed, stills = [], []
        previous = anchor = None
        start = count = 0
        filters = f"setpts=PTS-STARTPTS,fps={rate:g},scale={width}:{height}:flags=area"

        def differs(a, b) -> float:
            return float((np.abs(a - b).max(axis=2) > PIXEL_STEP).mean())

        for frame in _stream(media, filters, width, height, 3):
            picture = frame.astype(np.int16)
            if previous is None:
                anchor = picture
            else:
                changed.append(differs(picture, previous))
                # against the frame that began the stretch, so a slow drift ends it
                if differs(picture, anchor) >= SAME_SHARE:
                    stills.append((start / rate, count / rate))
                    start, anchor = count, picture
            previous = picture
            r, g, b = _cells(frame, table)
            light.add(0.2126 * r + 0.7152 * g + 0.0722 * b, count / rate)
            saturated = r >= 0.8 * (r + g + b)
            red.add(np.where(saturated, np.maximum(r - g - b, 0) * 320, 0), count / rate)
            count += 1
        if count:
            stills.append((start / rate, count / rate))
        return {"rate": rate, "count": count, "changed": changed, "stills": stills,
                "light": light.worst(), "red": red.worst()}
    return media.cached("picture_defects.motion", make)


@check("picture.frozen", category="picture", summary="The picture never freezes")
def frozen(media):
    found = _motion(media)
    if not found["count"]:
        return _not_decoded()
    most = media.spec.get("picture.frozen", "max_s", 3.0)
    start, end = max(found["stills"], key=lambda still: still[1] - still[0])
    longest = round(end - start, 2)
    expected = f"no stretch of over {most:g} s with the picture completely still"
    if longest > most:
        return warned(f"the picture is frozen from {start:.1f}s to {end:.1f}s", measured=longest, expected=expected)
    return passed(measured=longest, expected=expected)


@check("picture.judder", category="picture", summary="No repeated frames in moving footage")
def judder(media):
    found = _motion(media)
    if not found["count"]:
        return _not_decoded()
    changed, rate = found["changed"], found["rate"]
    runs, gaps = [], []          # repeats between two moving frames, and the frames from one such run to the next
    longest = max(3, round(rate / 4))       # held a quarter second is still a stutter (4 pictures a second)
    moving = sum(share >= MOVING_SHARE for share in changed)
    i, after = 0, None
    while i < len(changed):
        end = i
        while end < len(changed) and changed[end] < SAME_SHARE:
            end += 1
        if end > i and end - i <= longest and i and end < len(changed) \
                and changed[i - 1] >= MOVING_SHARE and changed[end] >= MOVING_SHARE:
            runs.append(end - i)
            if after is not None:
                gaps.append(i - after)
            after = end
        i = max(end, i + 1)
    repeats = sum(runs)
    share = round(repeats / (repeats + moving), 3) if repeats else 0.0
    least = media.spec.get("picture.judder", "min_fps", 20.0)
    most = media.spec.get("picture.judder", "max_share", 0.1)
    expected = f"repeats in at most {most:.0%} of the moving frames, or an even {least:g} pictures a second"
    if repeats < media.spec.get("picture.judder", "min_repeats", 10) or share <= most:
        return passed(measured=share, expected=expected)
    message = f"the motion stutters: {share:.0%} of the moving frames repeat the one before"
    held = max(set(runs), key=runs.count)
    if runs.count(held) >= 0.9 * len(runs) and gaps.count(1) >= 0.9 * len(gaps):        # an even, lower frame rate
        if rate / (held + 1) >= least:
            return passed(measured=share, expected=expected)
        message += f", at {rate / (held + 1):.0f} new pictures a second"
    return warned(message, measured=share, expected=expected)


@check("picture.flashing", category="picture", summary="No more than three flashes a second (photosensitivity)",
       weight=2.0)
def flashing(media):
    found = _motion(media)
    if not found["count"]:
        return _not_decoded()
    most = media.spec.get("picture.flashing", "max_flashes", 3)
    expected = f"at most {most:g} flashes in any second"
    kind = max(("light", "red"), key=lambda name: found[name][0])
    changes, at = found[kind]
    flashes = changes // 2          # a flash is a change and the change back
    if flashes > most:
        label = "red " if kind == "red" else ""
        return failed(f"{flashes} {label}flashes within one second from {at:.1f}s: a seizure risk", measured=flashes,
                      expected=expected)
    return passed(measured=flashes, expected=expected)


# ------------------------------------------------------------------ sharpness and compression, on full pictures
def _blur(gray) -> float | None:
    """0 (sharp) to 1 (soft) for the sharpest tiles with an edge in them; None when no tile has.

    How much of the difference between neighbors survives blurring the tile again (Crete and others, 2007): a soft
    picture loses little."""
    import numpy as np

    def lost(tile, axis):
        summed = np.cumsum(np.insert(tile, 0, 0, axis=axis), axis=axis)
        size = tile.shape[axis]
        again = (summed.take(range(9, size + 1), axis) - summed.take(range(0, size - 8), axis)) / 9
        sharp = np.abs(np.diff(tile.take(range(4, size - 4), axis), axis=axis))
        total = float(sharp.sum())
        kept = float(np.maximum(sharp - np.abs(np.diff(again, axis=axis)), 0).sum())
        return total, (total - kept) / total if total else 1.0

    scores = []
    for y in range(0, gray.shape[0] - 63, 64):
        for x in range(0, gray.shape[1] - 63, 64):
            tile = gray[y:y + 64, x:x + 64]
            if tile.max() - tile.min() >= 40:
                both = lost(tile, 0), lost(tile, 1)
                most = max(total for total, _ in both)
                # a direction with next to no differences (along a stripe, the side of a panel) says nothing
                values = [value for total, value in both if total and total >= 0.25 * most]
                if values:
                    scores.append(max(values))
    return float(np.percentile(scores, 20)) if scores else None


def _blockiness(gray) -> float:
    """Faint steps across the 8 pixel grid over faint steps elsewhere: about 1 when there is no grid. The lower of
    across and down, so that stripes or a single seam are not taken for blocks."""
    import numpy as np

    ratios = []
    for axis in (0, 1):
        steps = np.abs(np.diff(gray.astype(np.int16), axis=axis))
        faint = np.where(steps <= 20, steps, 0)          # a real edge is stronger than a block's
        lines = faint.mean(axis=1 - axis)
        grid = np.arange(len(lines)) % 8 == 7
        if not grid.any():
            return 1.0
        ratios.append((lines[grid].mean() + 0.1) / (lines[~grid].mean() + 0.1))
    return float(min(ratios))


def _detail(media) -> list[tuple]:
    """(time, blur or None, blockiness) of two pictures a second."""
    def make():
        import numpy as np

        width, height = media.video.width, media.video.height
        step = max(1, round(width / 540))
        filters = f"setpts=PTS-STARTPTS,fps={SAMPLE_FPS:g}"
        found = []
        for number, gray in enumerate(_stream(media, filters, width, height, 1)):
            h, w = height // step, width // step
            small = gray[: h * step, : w * step].reshape(h, step, w, step).mean(axis=(1, 3), dtype=np.float32)
            found.append((number / SAMPLE_FPS, _blur(small), _blockiness(gray)))
        return found
    return media.cached("picture_defects.detail", make)


@check("picture.blur", category="picture", summary="No soft or out of focus shots")
def blur(media):
    import numpy as np

    samples = _detail(media)
    if not samples:
        return _not_decoded()
    most = media.spec.get("picture.blur", "max_blur", 0.55)
    expected = f"every shot sharp: blur of at most {most:g} (0 sharp, 1 soft)"
    soft, judged, worst, seconds = [], 0, 0.0, 0.0
    parts = shots.shots(media)
    for shot in parts:
        values = [value for time, value, _ in samples if shot.start <= time < shot.end and value is not None]
        if not values:
            continue
        judged += 1
        value = float(np.median(values))
        worst = max(worst, value)
        if value > most:
            soft.append(shot)
            seconds += shot.length
    if not judged:
        return skipped("nothing in the picture has an edge to judge sharpness by")
    if not soft:
        return passed(measured=round(worst, 3), expected=expected)
    where = ", ".join(f"{shot.start:.1f}-{shot.end:.1f}s" for shot in soft[:5])
    share = seconds / sum(shot.length for shot in parts)
    result = failed if share > media.spec.get("picture.blur", "fail_share", 0.5) else warned
    return result(f"soft picture at {where}", measured=round(worst, 3), expected=expected)


@check("picture.blocking", category="picture", summary="No compression blocks")
def blocking(media):
    samples = _detail(media)
    if not samples:
        return _not_decoded()
    most = media.spec.get("picture.blocking", "max_ratio", 1.5)
    expected = f"steps on the 8 pixel grid at most {most:g} times those elsewhere"
    bad = [(time, ratio) for time, _, ratio in samples if ratio > most]
    measured = round(max(ratio for _, _, ratio in samples), 2)
    if len(bad) > media.spec.get("picture.blocking", "warn_share", 0.25) * len(samples):
        return warned(f"compression blocks show from {bad[0][0]:.1f}s", measured=measured, expected=expected)
    return passed(measured=measured, expected=expected)


# ------------------------------------------------------------------ exposure and bars, on small pictures
def _pictures(media) -> list:
    """Two small pictures a second, black and flat ones left to picture.blank."""
    def make():
        frames = media.frames(fps=SAMPLE_FPS, width=MOTION_WIDTH)[1]
        return (len(frames), [frame for frame in frames
                              if frame.mean() >= 14 and frame.reshape(-1, 3).std(axis=0).max() >= 4])
    return media.cached("picture_defects.pictures", make)


@check("picture.exposure", category="picture", summary="Not under or over exposed")
def exposure(media):
    import numpy as np

    total, pictures = _pictures(media)
    if not total:
        return _not_decoded()
    if not pictures:
        return skipped("every picture is black or flat: see picture.blank")
    dark = media.spec.get("picture.exposure", "dark", 90)
    washed = media.spec.get("picture.exposure", "washed", 130)
    bright = media.spec.get("picture.exposure", "bright", 190)
    under = over = 0
    for frame in pictures:
        lowest = frame.min(axis=2)
        under += np.percentile(frame.max(axis=2), 99) < dark
        over += np.percentile(lowest, 1) > washed and lowest.mean() > bright
    kind, count = ("underexposed", under) if under >= over else ("overexposed", over)
    share = round(float(count) / total, 3)
    warn_share = media.spec.get("picture.exposure", "warn_share", 0.1)
    expected = f"at most {warn_share:.0%} of the video under or over exposed"
    if share <= warn_share:
        return passed(measured=share, expected=expected)
    result = failed if share > media.spec.get("picture.exposure", "fail_share", 0.8) else warned
    return result(f"{share:.0%} of the video is {kind}", measured=share, expected=expected)


def _leading(mask) -> int:
    """How many True values `mask` starts with."""
    return len(mask) if mask.all() else int((~mask).argmax())


def _bars(picture, least: float) -> tuple[float, str]:
    """(share of the picture the bars take, "letterbox" or "pillarbox"); (0, "") when there are none."""
    import numpy as np

    found = (0.0, "")
    for name, view in (("letterbox", picture), ("pillarbox", picture.transpose(1, 0, 2))):
        length = view.shape[0]
        for mask in (view.max(axis=2) <= 32, view.min(axis=2) >= 235):
            line = mask.mean(axis=1) >= 0.995
            first, last = _leading(line), _leading(line[::-1])
            if min(first, last) < max(2, least * length) or first + last >= length - 2:
                continue
            if abs(first - last) > 0.3 * max(first, last):         # bars sit evenly on both sides
                continue
            # where the bar ends the picture starts across most of its width: words on black do not
            edges = [np.mean([1 - mask[at].mean() for at in (index, index + step)])
                     for index, step in ((first + 1, 1), (length - last - 2, -1))]
            share = (first + last) / length
            if np.percentile(edges, 75) >= 0.5 and share > found[0]:
                found = (share, name)
    return found


@check("picture.letterbox", category="picture", summary="No bars baked into the picture")
def letterbox(media):
    import numpy as np

    total, pictures = _pictures(media)
    if not total:
        return _not_decoded()
    if not pictures:
        return skipped("every picture is black or flat: see picture.blank")
    least = media.spec.get("picture.letterbox", "min_bar", 0.03)
    # picture by picture, so that one full-frame picture does not hide the bars in all the others
    barred = [found for found in (_bars(picture, least) for picture in pictures) if found[1]]
    expected = "the picture filling the frame"
    if len(barred) <= media.spec.get("picture.letterbox", "warn_share", 0.25) * total:
        return passed(measured=0.0, expected=expected)
    names = [name for _, name in barred]
    kind = max(sorted(set(names)), key=names.count)
    share = float(np.median([size for size, name in barred if name == kind]))
    result = failed if share > media.spec.get("picture.letterbox", "fail_share", 0.25) else warned
    return result(f"{kind} bars take {share:.0%} of the picture", measured=round(share, 3), expected=expected)
