"""Defects of the picture itself: frozen or juddering motion, softness, compression blocks, bad exposure,
baked-in black bars and flashing.

Everything is computed with numpy from frames ffmpeg decodes; no model is needed. Times come from the file's own
frame timestamps, so a frame that stays up for seconds in a variable frame rate file counts for all of them.

All thresholds are guesses to tune on real results, overridable in platforms.json, except where flashing says
otherwise. A check that cannot judge the picture (no detail, no motion) says `skipped`, never `pass`.

    picture.frozen     warn_s 1.5, fail_s 3.0 (one still stretch), fail_share 0.5 (of the video, in such stretches).
                       Meant stills (a held photo, an end card) are reported too: the viewer cannot tell.
    picture.judder     warn_share 0.15 (of the frames in the worst 2 s of motion that repeat the one before),
                       fail_share 0.3 (of all of them). 24 fps shown at 30 fps repeats one frame in five. Animation
                       drawn on twos reads the same.
    picture.blur       max_blur 0.55 (0 sharp, 1 smooth; Crete et al. 2007, on the sharpest tiles at about 540 px
                       wide, so a blurred background behind a sharp subject is fine), fail_share 0.5 (of the time)
    picture.blocking   min_ratio 1.8, min_step 0.4 (how much larger the steps every 8 px are than between, both
                       across and down), fail_share 0.5. The 8 px grid is the file's own: blocks that were scaled
                       to another size before the last encode can be missed.
    picture.exposure   dark_peak 80 (98th percentile of luma below it: nothing bright in the picture),
                       clipped_share 0.35 (of pixels at white, with under 2% dark ones), min_s 1.0, fail_share 0.5.
                       Flat frames are picture.blank's matter. A white card reads as washed out: it only warns
                       unless it lasts. HDR files are skipped.
    picture.bars       min_side 0.02 (of the height or width, on both sides), fail_share 0.25 (both together)
    picture.flashing   max_area 0.25 (of the picture flashing at once)

picture.flashing follows WCAG 2.x: a flash is a rise and a fall of relative luminance of 0.1 or more where the
darker level is under 0.8, or a change to or from saturated red; more than 3 in any one second fails. Those numbers
are the standard's, the 25% of the picture is the broadcasters' screen-area rule. It is a screen, not a
certified photosensitivity analysis: it looks at areas of 1/18 by 1/32 of the picture, so fine flashing patterns can
average out.
"""
from __future__ import annotations

import subprocess
import tempfile

from shorts.checks import check, failed, passed, skipped, warned

_SIZE = (144, 256)          # every frame, for motion and flashing (the shape does not matter for either)
_GRID = (32, 18)            # rows, columns of the areas judged for flashing
_STILL_LEVEL = 8            # a pixel that moved more than this (of 255) has changed
_DETAIL_FPS = 4.0
_HDR = ("smpte2084", "arib-std-b67")


def _none_decoded():
    # Nothing was decoded, so the picture was never looked at: that is not a pass.
    return failed("no picture frames could be decoded, so the picture was not checked", expected="at least one frame")


def _stream(media, filters: str, width: int, height: int, channels: int):
    """The file's frames one at a time, so a long video does not have to fit in memory."""
    import numpy as np

    size = width * height * channels
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-nostdin", "-i", str(media.path), "-map", "0:v:0", "-vf", filters,
             "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray" if channels == 1 else "bgr24", "-"],
            stdout=subprocess.PIPE, stderr=errors)
        try:
            while True:
                raw = process.stdout.read(size)
                if len(raw) < size:
                    break
                yield np.frombuffer(raw, np.uint8).reshape((height, width) if channels == 1 else
                                                           (height, width, channels))
            if process.wait() != 0:
                errors.seek(0)
                raise RuntimeError(f"ffmpeg failed: {errors.read().decode(errors='replace').strip()[-400:]}")
        finally:
            if process.poll() is None:
                process.kill()
            process.stdout.close()
            process.wait()


def _times(media, count: int):
    """(when each decoded frame comes on screen, when the video ends), from the file's timestamps."""
    import numpy as np

    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                          "-of", "csv=p=0", str(media.path)],
                         capture_output=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
    stamps = []
    for line in out.stdout.splitlines():
        try:
            stamps.append(float(line.strip().strip(",")))
        except ValueError:
            pass
    rate = media.video.fps or 30.0
    if len(stamps) == count and count > 1:
        times = np.sort(np.array(stamps))
        times -= times[0]
        return times, float(times[-1] + np.median(np.diff(times)))
    return np.arange(count) / rate, count / rate


def _motion(media) -> dict:
    """One pass over every frame: how it differs from the one before, whether it is still the same picture, and
    where its luminance or red made a flash-sized change."""
    def make():
        import numpy as np

        level = np.arange(256) / 255.0
        linear = np.where(level <= 0.04045, level / 12.92, ((level + 0.055) / 1.055) ** 2.4).astype(np.float32)
        width, height = _SIZE
        rows, columns = _GRID

        def areas(values):
            return values.reshape(rows, height // rows, columns, width // columns).mean(axis=(1, 3))

        class Swing:
            """Follows each area's level and says where it has just turned by `step` or more."""

            def __init__(self, step, dark_below):
                self.step, self.dark_below, self.low = step, dark_below, None

            def turned(self, value):
                if self.low is None:
                    self.low, self.high, self.way = value, value, np.zeros(value.shape, np.int8)
                    return np.zeros(value.shape, bool)
                self.low, self.high = np.minimum(self.low, value), np.maximum(self.high, value)
                up = (self.way <= 0) & (value - self.low >= self.step) & (self.low < self.dark_below)
                down = (self.way >= 0) & (self.high - value >= self.step) & (value < self.dark_below) & ~up
                self.way = np.where(up, 1, np.where(down, -1, self.way)).astype(np.int8)
                turned = up | down
                self.low, self.high = np.where(turned, value, self.low), np.where(turned, value, self.high)
                return turned

        light, red = Swing(0.1, 0.8), Swing(20.0, float("inf"))
        mean, changed, same, flashes, reds = [], [], [], [], []
        previous = reference = None
        for frame in _stream(media, f"scale={width}:{height}:flags=area", width, height, 3):
            blue, green, redness = (frame[..., i].astype(np.uint16) for i in range(3))
            gray = ((29 * blue + 150 * green + 77 * redness) >> 8).astype(np.int16)
            if previous is None:
                mean.append(0.0)
                changed.append(0.0)
                same.append(False)
                reference = gray
            else:
                step = np.abs(gray - previous)
                mean.append(float(step.mean()))
                changed.append(float((step > _STILL_LEVEL).mean()))
                # Against the first frame of the stretch, not the last one, so a slow zoom is not called still.
                drift = np.abs(gray - reference)
                still = (drift > _STILL_LEVEL).mean() < 0.001 and drift.mean() < 1.0
                same.append(bool(still))
                if not still:
                    reference = gray
            previous = gray
            b, g, r = (linear[frame[..., i]] for i in range(3))
            flashes.append(light.turned(areas(0.2126 * r + 0.7152 * g + 0.0722 * b)))
            saturated = r >= 0.8 * (r + g + b)
            reds.append(red.turned(areas(np.where(saturated, np.maximum(r - g - b, 0.0) * 320, 0.0))))
        times, end = _times(media, len(mean))
        return {"times": times, "end": end, "mean": np.array(mean), "changed": np.array(changed),
                "same": np.array(same, bool), "light": np.array(flashes), "red": np.array(reds)}
    return media.cached("picture_defects.motion", make)


def _blur_of(gray) -> float | None:
    """0 (sharp) to 1 (smooth) for the sharpest detailed parts of the picture; None when nothing has detail."""
    import numpy as np

    def box(values, axis, taps=9):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (taps // 2 + 1, taps // 2)
        total = np.cumsum(np.pad(values, pad, mode="edge"), axis=axis, dtype=np.float64)
        ahead, behind = [slice(None)] * 2, [slice(None)] * 2
        ahead[axis], behind[axis] = slice(taps, None), slice(None, -taps)
        return ((total[tuple(ahead)] - total[tuple(behind)]) / taps).astype(np.float32)

    steps = []
    for axis in (0, 1):
        sharp = np.abs(np.diff(gray, axis=axis))
        steps.append((sharp, np.maximum(sharp - np.abs(np.diff(box(gray, axis), axis=axis)), 0)))
    height, width = gray.shape
    values = []
    for row in range(8):
        for column in range(6):
            tile = (slice(row * height // 8, (row + 1) * height // 8 - 1),
                    slice(column * width // 6, (column + 1) * width // 6 - 1))
            if not steps[0][0][tile].size or max(np.percentile(sharp[tile], 99) for sharp, _ in steps) < 10:
                continue
            # What a second blur cannot take away, as a share of all the steps between neighbors.
            values.append(max(1 - lost[tile].sum() / sharp[tile].sum() for sharp, lost in steps if sharp[tile].sum()))
    return float(np.percentile(values, 20)) if values else None


def _grid_of(gray) -> tuple:
    """(ratio, step) of the neighbor differences on the 8 px grid against those off it, the weaker of across and down."""
    import numpy as np

    worst = []
    for picture in (gray, gray.T):
        step = np.abs(np.diff(picture, axis=1))
        step = np.where(step > 28, 0, step)          # a real edge, not the seam of two blocks
        columns = step.mean(axis=0)
        phase = np.array([columns[k::8].mean() if len(columns[k::8]) else 0.0 for k in range(8)])
        seam = int(phase.argmax())
        rest = float(np.median(np.delete(phase, seam)))
        worst.append((float(phase[seam]) / (rest + 0.05), float(phase[seam]) - rest))
    return min(ratio for ratio, _ in worst), min(step for _, step in worst)


def _detail(media) -> list:
    """A few frames a second at the file's own size: (time, blur, grid, small copy) for each; flat ones judge nothing."""
    def make():
        import numpy as np

        width, height = media.video.width, media.video.height
        shrink = max(1, round(width / 540))

        def blocks(values, size):
            rows, columns = values.shape[0] // size, values.shape[1] // size
            return values[:rows * size, :columns * size].reshape(rows, size, columns, size).mean(axis=(1, 3))

        samples = []
        for index, frame in enumerate(_stream(media, f"fps={_DETAIL_FPS:g}", width, height, 1)):
            picture = frame.astype(np.float32)
            flat = picture.std() < 4
            samples.append((index / _DETAIL_FPS,
                            None if flat else _blur_of(blocks(picture, shrink) if shrink > 1 else picture),
                            None if flat else _grid_of(picture),
                            blocks(picture, max(1, width // 64))))
        return samples
    return media.cached("picture_defects.detail", make)


def _stretches(flags, starts, ends) -> list:
    """(start, end) of each run of flagged items."""
    found = []
    for index, flag in enumerate(flags):
        if flag:
            if index and flags[index - 1]:
                found[-1] = (found[-1][0], float(ends[index]))
            else:
                found.append((float(starts[index]), float(ends[index])))
    return found


def _spans(found: list) -> str:
    return ", ".join(f"{start:.1f}-{end:.1f}s" for start, end in found[:5])


@check("picture.frozen", category="picture", summary="No frozen stretches")
def frozen(media):
    warn_s = media.spec.get("picture.frozen", "warn_s", 1.5)
    fail_s = media.spec.get("picture.frozen", "fail_s", 3.0)
    most = media.spec.get("picture.frozen", "fail_share", 0.5)
    data = _motion(media)
    times, same, end = data["times"], data["same"], data["end"]
    if len(times) == 0:
        return _none_decoded()
    if len(times) < 2:
        return skipped("one frame only: there is no motion to judge")
    stretches, first = [], 0          # one per picture: from when it came up to when another one did
    for index in range(1, len(times) + 1):
        if index == len(times) or not same[index]:
            stretches.append((float(times[first]), float(times[index] if index < len(times) else end)))
            first = index
    held = [(start, stop) for start, stop in stretches if stop - start >= warn_s - 1e-3]
    longest = max(stop - start for start, stop in stretches)
    expected = f"no still stretch of {warn_s:g} s or more"
    if not held:
        return passed(measured=round(longest, 2), expected=expected)
    share = sum(stop - start for start, stop in held) / end
    result = failed if longest >= fail_s - 1e-3 or share >= most else warned
    return result(f"the picture stands still at {_spans(held)}", measured=round(longest, 2), expected=expected)


@check("picture.judder", category="picture", summary="No repeated frames that make motion stutter")
def judder(media):
    import numpy as np

    warn_share = media.spec.get("picture.judder", "warn_share", 0.15)
    fail_share = media.spec.get("picture.judder", "fail_share", 0.3)
    data = _motion(media)
    times, mean = data["times"], data["mean"]
    if len(times) == 0:
        return _none_decoded()
    moving = mean >= 0.6
    low = (mean < 0.35) & (data["changed"] < 0.001)
    repeated = np.zeros(len(mean), bool)
    index = 1
    while index < len(mean):
        if not low[index]:
            index += 1
            continue
        stop = index
        while stop < len(mean) and low[stop]:
            stop += 1
        # A short pause in the middle of motion, far stiller than the frames around it. A longer one is a freeze.
        if (stop < len(mean) and moving[index - 1] and moving[stop] and times[stop] - times[index] <= 0.21
                and mean[index:stop].max() < 0.25 * min(mean[index - 1], mean[stop])):
            repeated[index:stop] = True
        index = stop
    total = int(moving.sum() + repeated.sum())
    if moving.sum() < 10:
        return skipped("not enough motion to judge judder")
    share = float(repeated.sum()) / total
    worst, stutters = 0.0, []
    for start in np.flatnonzero(repeated):
        window = (times >= times[start]) & (times < times[start] + 2.0)
        count = int(repeated[window].sum())
        local = count / max(int(moving[window].sum()) + count, 1)
        if count >= 4 and local >= warn_share:
            worst = max(worst, local)
            stutters.append(window)
    expected = f"under {warn_share:.0%} repeated frames in any 2 s of motion"
    if not stutters:
        return passed(measured=round(share, 3), expected=expected)
    flags = np.logical_or.reduce(stutters)
    found = _stretches(flags & (repeated | moving), times, times)
    where = ", ".join(f"{start:.1f}s" for start, _ in found[:5])
    result = failed if share >= fail_share else warned
    return result(f"motion stutters on repeated frames from {where} ({worst:.0%} of the frames there)",
                  measured=round(share, 3), expected=expected)


def _shots(samples: list) -> list:
    """The samples grouped by shot: a new one starts where the whole picture changes at once."""
    import numpy as np

    shots = []
    for index, sample in enumerate(samples):
        if not index or np.abs(sample[3] - samples[index - 1][3]).mean() > 25:
            shots.append([])
        shots[-1].append(sample)
    return shots


@check("picture.blur", category="picture", summary="No soft or blurred shots")
def blur(media):
    import numpy as np

    limit = media.spec.get("picture.blur", "max_blur", 0.55)
    most = media.spec.get("picture.blur", "fail_share", 0.5)
    samples = _detail(media)
    if not samples:
        return _none_decoded()
    judged = []             # (start, end, blur) of each shot with something to judge
    for shot in _shots(samples):
        values = [value for _, value, _, _ in shot if value is not None]
        if values:
            # The sharper frames speak for the shot: motion blurs some frames of any good one.
            judged.append((shot[0][0], shot[-1][0] + 1 / _DETAIL_FPS, float(np.percentile(values, 25))))
    if not judged:
        return skipped("no detail in the picture to judge sharpness by")
    soft = [(start, end) for start, end, value in judged if value > limit]
    worst = round(max(value for _, _, value in judged), 3)
    expected = f"blur of {limit:g} or less in every shot"
    if not soft:
        return passed(measured=worst, expected=expected)
    share = sum(end - start for start, end in soft) / sum(end - start for start, end, _ in judged)
    result = failed if share >= most else warned
    return result(f"soft picture at {_spans(soft)}", measured=worst, expected=expected)


@check("picture.blocking", category="picture", summary="No compression blocks")
def blocking(media):
    import numpy as np

    ratio = media.spec.get("picture.blocking", "min_ratio", 1.8)
    step = media.spec.get("picture.blocking", "min_step", 0.4)
    most = media.spec.get("picture.blocking", "fail_share", 0.5)
    samples = _detail(media)
    if not samples:
        return _none_decoded()
    judged = [(time, grid) for time, _, grid, _ in samples if grid is not None]
    if not judged:
        return skipped("every sampled frame is flat: there is nothing to judge blocks by")
    flags = [grid[0] >= ratio and grid[1] >= step for _, grid in judged]
    share = sum(flags) / len(flags)
    starts = [time for time, _ in judged]
    found = _stretches(flags, starts, [time + 1 / _DETAIL_FPS for time in starts])
    held = [(start, end) for start, end in found if end - start >= 2 / _DETAIL_FPS - 1e-3]
    expected = f"no block seams {ratio:g} times the detail around them"
    measured = round(float(np.median([grid[0] for _, grid in judged])), 2)
    if not held and share < 0.25:
        return passed(measured=measured, expected=expected)
    result = failed if share >= most else warned
    return result(f"compression blocks show at {_spans(held or found)}", measured=measured, expected=expected)


@check("picture.exposure", category="picture", summary="Not too dark and not washed out")
def exposure(media):
    import numpy as np

    if media.video.color_transfer in _HDR:
        return skipped("HDR picture: its pixel values do not say how bright it looks")
    peak = media.spec.get("picture.exposure", "dark_peak", 80)
    clipped = media.spec.get("picture.exposure", "clipped_share", 0.35)
    least = media.spec.get("picture.exposure", "min_s", 1.0)
    most = media.spec.get("picture.exposure", "fail_share", 0.5)
    times, frames = media.frames(fps=4.0, width=135)
    if len(times) == 0:
        return _none_decoded()
    dark, washed, judged = [], [], []
    for frame in frames:
        flat = frame.reshape(-1, 3).std(axis=0).max() < 4
        luma = frame @ np.array([0.114, 0.587, 0.299], np.float32)
        judged.append(not flat)
        dark.append(not flat and float(np.percentile(luma, 98)) < peak)
        washed.append(not flat and float((luma >= 250).mean()) >= clipped and float((luma < 64).mean()) < 0.02)
    if not any(judged):
        return skipped("every sampled frame is flat: picture.blank judges those")
    problems, shares = [], []
    for name, flags in (("too dark", dark), ("washed out", washed)):
        found = [(start, end) for start, end in _stretches(flags, times, times + 0.25) if end - start >= least - 1e-3]
        if found:
            problems.append(f"{name} at {_spans(found)}")
            shares.append(sum(flags) / sum(judged))
    expected = f"no {least:g} s without a highlight or mostly clipped to white"
    measured = round((sum(dark) + sum(washed)) / sum(judged), 3)
    if not problems:
        return passed(measured=measured, expected=expected)
    result = failed if max(shares) >= most else warned
    return result("; ".join(problems), measured=measured, expected=expected)


@check("picture.bars", category="picture", summary="No black bars baked into the picture")
def bars(media):
    import numpy as np

    side = media.spec.get("picture.bars", "min_side", 0.02)
    most = media.spec.get("picture.bars", "fail_share", 0.25)
    times, frames = media.frames(fps=2.0, width=270)
    if len(times) == 0:
        return _none_decoded()
    dark = [frame.max(axis=2) < 28 for frame in frames]
    dark = [mask for mask in dark if mask.mean() < 0.97]
    if not dark:
        return skipped("every sampled frame is black: there is no picture to find bars around")

    def bar(masks) -> int:
        """Lines from the first edge that stay black in most frames and end where a picture begins."""
        lines = [mask.mean(axis=1) for mask in masks]
        extents = [int(np.argmax(line < 0.99)) if (line < 0.99).any() else len(line) for line in lines]
        extent = int(np.percentile(extents, 20, method="lower"))
        # Text or a small object on a black card is not a picture's edge: the next lines must be mostly lit.
        filled = sum(bool((line[extent:extent + 3] < 0.5).any()) for line in lines)
        return extent if filled >= 0.3 * len(lines) else 0

    found = []
    for name, masks in (("letterbox", dark), ("pillarbox", [mask.T for mask in dark])):
        length = masks[0].shape[0]
        first, last = bar(masks), bar([mask[::-1] for mask in masks])
        if min(first, last) >= max(2, side * length):
            found.append((name, (first + last) / length))
    expected = "a picture that fills the frame"
    if not found:
        return passed(measured=0.0, expected=expected)
    share = max(part for _, part in found)
    message = " and ".join(f"{name} bars take {part:.0%}" for name, part in found) + " of the frame"
    result = failed if share >= most else warned
    return result(message, measured=round(share, 3), expected=expected, fixes=("picture.reframe",))


@check("picture.flashing", category="picture", summary="No more than three flashes a second", weight=2.0)
def flashing(media):
    import numpy as np

    area = media.spec.get("picture.flashing", "max_area", 0.25)
    data = _motion(media)
    times = data["times"]
    if len(times) == 0:
        return _none_decoded()
    if len(times) < 2:
        return skipped("one frame only: nothing can flash")
    ends = np.searchsorted(times, times + 1.0 - 1e-4)
    shares = np.zeros(len(times))
    for turns in (data["light"], data["red"]):
        total = np.concatenate([np.zeros((1, *_GRID), np.int32), np.cumsum(turns, axis=0, dtype=np.int32)])
        # Three flashes are six turns; a fourth flash in the same second makes eight.
        shares = np.maximum(shares, ((total[ends] - total[:-1]) >= 8).mean(axis=(1, 2)))
    worst = round(float(shares.max()), 3)
    expected = f"at most 3 flashes in any second over {area:.0%} of the picture"
    flags = shares >= area
    if not flags.any():
        return passed(measured=worst, expected=expected)
    found = _stretches(flags, times, np.minimum(times + 1.0, data["end"]))
    return failed(f"flashes more than 3 times a second from {', '.join(f'{start:.1f}s' for start, _ in found[:5])}; "
                  "this can trigger seizures", measured=worst, expected=expected)
