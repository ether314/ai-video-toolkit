"""Faults a viewer can hear in the soundtrack, and a video that has no soundtrack at all.

    delivery.audio_track    the video has an audio stream
    audio.clipping          samples at full scale, or flat tops left by clipping that was turned down afterwards
    audio.dc_offset         the wave sits off center
    audio.dead_air          no stretch quieter than -50 dBFS for more than 1 s, also where the sound ends early
    audio.late_start        sound by 0.5 s
    audio.clicks            the sound does not jump to or from silence at its first and last sample
    audio.channel_balance   left and right are about as loud, and neither drops out
    audio.mono_compatible   the sound survives a phone speaker that adds left and right together
    audio.hum               no steady tone at the mains frequency (50 or 60 Hz, or twice that)
    audio.noise_floor       the quietest parts are not loud hiss

Everything is measured with numpy on `media.samples()` (48 kHz, more than two channels mixed down to two).
A silent track fails dead_air and late_start; the other checks have nothing to measure and say `skipped`.

The dead air numbers (-50 dBFS, 1 s, 0.5 s) come from docs/research/platforms.md section 7, where they are marked
as heuristics. EVERY OTHER THRESHOLD HERE IS A GUESS, to be tuned on real results. A platform may override the
thresholds in data/platforms.json under the check's id, by the key names given to `media.spec.get` below. Fixed in
the code: the sizes of the analysis windows, the -80 dBFS under which a track counts as silent, the four hum
frequencies with the neighboring bins a tone is compared to, and the band (200 to 8000 Hz) whose evenness tells
hiss from tones.

What these do not do. A lossy codec removes flat tops: in an AAC file clipping is only found where samples still
decode at full scale (dense, loud sound does), so a clipped plain tone, or clipping turned down before the
encode, can be missed. Hum is only found when it is steady through nearly the whole video: a bass note that holds one
pitch at 50, 60, 100 or 120 Hz for that long would be taken for hum. Noise is told from music by how even the
spectrum of the quietest parts is; dull rumble is not seen, and a video that never gets quiet is `skipped`, because
its noise floor cannot be heard on its own. Hum, noise and clicks only warn.
"""
from __future__ import annotations

from shorts.checks import check, failed, passed, skipped, warned
from shorts.media import SAMPLE_RATE as RATE

_SILENT_PEAK = 1e-4          # nothing above -80 dBFS: there is no sound to measure
_WINDOW = RATE // 100        # silence is judged every 10 ms
_HALF = RATE // 2            # channels are compared every half second


# ------------------------------------------------------------------ shared measuring
def _samples(media):
    """The soundtrack, (n, channels)."""
    def make():
        import numpy as np

        y = media.samples()
        if not np.isfinite(y).all():
            raise ValueError("the sound holds samples that are not numbers")
        return y
    return media.cached("audio_defects.samples", make)


def _timed_samples(media):
    """The soundtrack with the holes in its timestamps (a joined file whose parts had short sound) left as silence.

    `media.samples()` closes them up, which would move later sound earlier. A stream's late start is not padded
    here: `_silences` adds it."""
    def make():
        import numpy as np

        if media.audio is None:
            return _samples(media)
        channels = 1 if media.audio.channels == 1 else 2
        raw = media._decode(["-i", str(media.path), "-map", "0:a:0", "-af", "aresample=async=1",
                             "-ac", str(channels), "-ar", str(RATE), "-f", "f32le", "-"])
        y = np.frombuffer(raw, "<f4").reshape(-1, channels)
        if not np.isfinite(y).all():
            raise ValueError("the sound holds samples that are not numbers")
        return y
    return media.cached("audio_defects.timed_samples", make)


def _audible(media):
    """(samples, None), or (None, the result to return) when there is nothing to measure."""
    import numpy as np

    y = _samples(media)
    if not len(y):
        return None, failed("no sound could be decoded, so it was not checked")
    if np.abs(y).max() < _SILENT_PEAK:
        return None, skipped("the track is silent: nothing to measure")
    return y, None


def _db(power):
    import numpy as np

    return 10 * np.log10(np.maximum(power, 1e-12))


def _power(y, size: int):
    """Mean square of each block of `size` samples and each channel: (blocks, channels). The last may be shorter."""
    import numpy as np

    starts = np.arange(0, len(y), size)
    sums = np.add.reduceat(np.square(y, dtype=np.float64), starts, axis=0)
    return sums / np.diff(np.append(starts, len(y)))[:, None]


def _runs(mask):
    """(first, one past last) of every stretch where `mask` is true."""
    import numpy as np

    edges = np.flatnonzero(np.diff(np.concatenate([[False], mask, [False]]).astype(np.int8)))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _stream_start(media, kind: str) -> float:
    stream = next((s for s in media.probe.get("streams", []) if s.get("codec_type") == kind
                   and not s.get("disposition", {}).get("attached_pic")), {})
    try:
        return float(stream.get("start_time", 0.0))
    except ValueError:
        return 0.0


def _silences(media, threshold_db: float) -> tuple[list, float]:
    """(silent stretches in seconds of the video, where the video or the sound ends).

    The timed samples start at the first sound the stream holds, so a stream that starts after the picture is
    silence in front of them, and a picture that goes on after them is silence behind."""
    y = _timed_samples(media)
    delay, end = 0.0, len(y) / RATE
    if media.video is not None:
        delay = max(0.0, _stream_start(media, "audio") - _stream_start(media, "video"))
        end = max(delay + end, media.duration)
    quiet = _db(_power(y, _WINDOW).max(axis=1)) < threshold_db
    spans = [(delay + a * _WINDOW / RATE, delay + min(b * _WINDOW, len(y)) / RATE) for a, b in _runs(quiet)]
    spans = [(0.0, delay), *spans, (delay + len(y) / RATE, end)]
    merged: list = []
    for a, b in spans:
        if b - a <= 1e-6:
            continue
        if merged and a - merged[-1][1] <= 1e-3:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged, end


# ------------------------------------------------------------------ is there sound at all
@check("delivery.audio_track", category="delivery", summary="The video has a soundtrack")
def audio_track(media):
    if media.audio is None:
        return failed("the video has no audio stream", expected="an audio stream")
    return passed(expected="an audio stream")


# ------------------------------------------------------------------ clipping and offset
@check("audio.clipping", category="audio", summary="No clipped samples", needs=("audio",))
def clipping(media):
    import numpy as np

    y, stop = _audible(media)
    if stop:
        return stop
    limit = media.spec.get("audio.clipping", "max_share", 0.001)
    full = media.spec.get("audio.clipping", "full_scale", 0.999)
    lowest_top = media.spec.get("audio.clipping", "min_top", 0.25)
    shortest = media.spec.get("audio.clipping", "min_run", 6)
    at_full = float((np.abs(y) >= full).mean(axis=0).max())
    flat = 0.0
    for channel in y.T:
        flat_samples = 0
        for side in (channel, -channel):
            top = float(side.max())
            if top >= lowest_top:       # a run of identical samples at the very peak is a top that was cut off
                flat_samples += sum(b - a for a, b in _runs(side >= top - 1e-6) if b - a >= shortest)
        flat = max(flat, flat_samples / len(channel))
    expected = f"<= {limit:.2%} of samples"
    if at_full > limit:
        return failed(f"{at_full:.2%} of samples are clipped", measured=round(at_full, 5), expected=expected)
    if flat > limit:
        return warned(f"{flat:.2%} of samples sit on flat tops: the sound was clipped before it was turned down",
                      measured=round(flat, 5), expected=expected)
    return passed(measured=round(max(at_full, flat), 5), expected=expected)


@check("audio.dc_offset", category="audio", summary="No DC offset", needs=("audio",), weight=0.5)
def dc_offset(media):
    import numpy as np

    y, stop = _audible(media)
    if stop:
        return stop
    slight = media.spec.get("audio.dc_offset", "warn_above", 0.01)
    bad = media.spec.get("audio.dc_offset", "fail_above", 0.05)
    offset = float(np.abs(y.mean(axis=0, dtype=np.float64)).max())
    expected = f"<= {slight:g} of full scale"
    if offset <= slight:
        return passed(measured=round(offset, 4), expected=expected)
    result = failed if offset > bad else warned
    return result("the wave sits off center (DC offset)", measured=round(offset, 4), expected=expected)


# ------------------------------------------------------------------ dead air
@check("audio.dead_air", category="audio", summary="No silence over 1 s", needs=("audio",))
def dead_air(media):
    if not len(_timed_samples(media)):
        return failed("no sound could be decoded, so it was not checked")
    threshold = media.spec.get("audio.dead_air", "threshold_db", -50.0)
    longest_allowed = media.spec.get("audio.dead_air", "max_s", 1.0)
    spans, _ = _silences(media, threshold)
    longest = max((b - a for a, b in spans), default=0.0)
    expected = f"no silence below {threshold:g} dBFS over {longest_allowed:g} s"
    if longest <= longest_allowed + 1e-3:
        return passed(measured=round(longest, 2), expected=expected)
    where = [f"{a:.1f}-{b:.1f}s" for a, b in spans if b - a > longest_allowed + 1e-3]
    return failed(f"dead air at {', '.join(where[:5])}", measured=round(longest, 2), expected=expected)


@check("audio.late_start", category="audio", summary="Sound by 0.5 s", needs=("audio",))
def late_start(media):
    if not len(_timed_samples(media)):
        return failed("no sound could be decoded, so it was not checked")
    threshold = media.spec.get("audio.late_start", "threshold_db", -50.0)
    latest = media.spec.get("audio.late_start", "max_s", 0.5)
    spans, end = _silences(media, threshold)
    starts = spans[0][1] if spans and spans[0][0] <= 1e-6 else 0.0
    expected = f"sound by {latest:g} s"
    if spans and starts >= end - 1e-3:
        return failed("there is no sound at all", expected=expected)
    if starts > latest + 1e-3:
        return failed(f"the sound only starts at {starts:.2f}s", measured=round(starts, 2), expected=expected)
    return passed(measured=round(starts, 2), expected=expected)


# ------------------------------------------------------------------ clicks
@check("audio.clicks", category="audio", summary="No click at the start or end", needs=("audio",), weight=0.5)
def clicks(media):
    """A click is one step far bigger than the steps of the sound around it, to or from silence.

    A lossy codec smears the step a little and pads the end by up to a frame (21 ms for AAC), so the end is
    searched over the last 33 ms. A wave that stops where it crosses zero makes no step."""
    import numpy as np

    y, stop = _audible(media)
    if stop:
        return stop
    edge, tail, near = (int(RATE * media.spec.get("audio.clicks", key, seconds))
                        for key, seconds in (("edge_s", 0.002), ("tail_s", 1 / 30), ("near_s", 0.05)))
    if len(y) < 2 * (tail + near):
        return skipped("the sound is too short to tell a click from the sound itself")
    least = media.spec.get("audio.clicks", "min_step", 0.05)
    times_louder = media.spec.get("audio.clicks", "over_nearby", 4.0)
    silence = np.zeros((1, y.shape[1]), y.dtype)
    steps = np.abs(np.diff(np.concatenate([silence, y, silence]), axis=0))
    found, worst = [], 0.0
    for name, at_edge, around in (("start", steps[:edge], steps[edge:near]),
                                  ("end", steps[-tail:], steps[-tail - near:-tail])):
        step = at_edge.max(axis=0)
        usual = np.percentile(around, 99, axis=0)
        click = (step > least) & (step > times_louder * usual)
        if click.any():
            found.append(name)
            worst = max(worst, float(step[click].max()))
    expected = "a short fade at both ends"
    if not found:
        return passed(expected=expected)
    return warned(f"a click at the {' and the '.join(found)}", measured=round(worst, 3), expected=expected)


# ------------------------------------------------------------------ channels and phase
@check("audio.channel_balance", category="audio", summary="Left and right are balanced", needs=("audio",),
       weight=0.5)
def channel_balance(media):
    import numpy as np

    y, stop = _audible(media)
    if stop:
        return stop
    if y.shape[1] == 1:
        return passed("one channel, which plays on both sides")
    slight = media.spec.get("audio.channel_balance", "warn_db", 6.0)
    bad = media.spec.get("audio.channel_balance", "fail_db", 20.0)
    left, right = _db(np.square(y, dtype=np.float64).mean(axis=0))
    apart = float(abs(left - right))
    heard = media.spec.get("audio.channel_balance", "sound_db", -50.0)
    longest = media.spec.get("audio.channel_balance", "one_sided_s", 1.0)
    blocks = _db(_power(y, _HALF))
    one_sided = (blocks.max(axis=1) > heard) & (np.abs(blocks[:, 0] - blocks[:, 1]) > bad)
    alone = float(one_sided.sum()) * _HALF / RATE
    expected = f"left and right within {slight:g} dB"
    quieter = "left" if left < right else "right"
    if apart > bad:
        return failed(f"the {quieter} channel is all but missing", measured=round(min(apart, 99.0), 1),
                      expected=expected)
    if apart > slight:
        return warned(f"the {quieter} channel is much quieter", measured=round(apart, 1), expected=expected)
    if alone >= longest:
        return warned(f"sound on one side only for about {alone:g}s", measured=round(apart, 1), expected=expected)
    return passed(measured=round(apart, 1), expected=expected)


@check("audio.mono_compatible", category="audio", summary="Nothing is lost on a mono speaker", needs=("audio",))
def mono_compatible(media):
    """Measured: how many dB quieter (left + right) / 2 is than the two channels. Equal channels lose 0,
    unrelated ones 3, opposite ones everything."""
    import numpy as np

    y, stop = _audible(media)
    if stop:
        return stop
    if y.shape[1] == 1:
        return passed("the sound is mono already")
    slight = media.spec.get("audio.mono_compatible", "warn_loss_db", 5.0)
    bad = media.spec.get("audio.mono_compatible", "fail_loss_db", 10.0)
    both = np.square(y, dtype=np.float64).mean(axis=1, keepdims=True)
    mono = np.square(y.mean(axis=1, keepdims=True, dtype=np.float64))
    loss = float(_db(both.mean()) - _db(mono.mean()))
    starts = np.arange(0, len(y), _HALF)
    size = np.diff(np.append(starts, len(y)))
    both_blocks = np.add.reduceat(both[:, 0], starts) / size
    mono_blocks = np.add.reduceat(mono[:, 0], starts) / size
    heard = media.spec.get("audio.mono_compatible", "sound_db", -50.0)
    longest = media.spec.get("audio.mono_compatible", "lost_s", 1.0)
    lost = (_db(both_blocks) > heard) & (_db(both_blocks) - _db(mono_blocks) > bad)
    seconds = float(lost.sum()) * _HALF / RATE
    measured = round(min(max(loss, 0.0), 99.0), 1)
    expected = f"at most {slight:g} dB quieter in mono"
    if loss > bad:
        return failed("left and right cancel each other on a mono speaker", measured=measured, expected=expected)
    if loss > slight:
        return warned("the sound gets much quieter on a mono speaker", measured=measured, expected=expected)
    if seconds >= longest:
        return warned(f"about {seconds:g}s of the sound disappears on a mono speaker", measured=measured,
                      expected=expected)
    return passed(measured=measured, expected=expected)


# ------------------------------------------------------------------ hum and noise
def _hum_levels(channel, tone: int, prominence: float, min_level_db: float):
    """Per one second window: the level in dBFS of a tone at exactly `tone` Hz, or nan where none stands out."""
    import numpy as np

    taper = np.hanning(RATE)
    levels = []
    for start in range(0, len(channel) - RATE + 1, RATE // 2):
        spectrum = np.square(np.abs(np.fft.rfft(channel[start:start + RATE] * taper)[:tone + 13]))   # 1 Hz a bin
        near = spectrum[tone - 2:tone + 3]
        around = np.median(np.concatenate([spectrum[tone - 12:tone - 2], spectrum[tone + 3:tone + 13]]))
        power = float(spectrum[tone - 1:tone + 2].sum())
        level = float(_db(power / (RATE * RATE * 6 / 64) / 2))                   # RMS of that sine
        stands_out = int(np.argmax(near)) == 2 and power > prominence * around and level > min_level_db
        levels.append(level if stands_out else np.nan)
    return np.array(levels)


@check("audio.hum", category="audio", summary="No mains hum", needs=("audio",), weight=0.5)
def hum(media):
    import numpy as np

    y, stop = _audible(media)
    if stop:
        return stop
    if len(y) < 3 * RATE:
        return skipped("under 3 s of sound: too short to tell hum from a note")
    expected = "no steady tone at 50, 60, 100 or 120 Hz"
    share = media.spec.get("audio.hum", "min_share", 0.9)
    spread = media.spec.get("audio.hum", "max_spread_db", 6.0)
    prominence = media.spec.get("audio.hum", "min_prominence", 30.0)
    min_level = media.spec.get("audio.hum", "min_level_db", -60.0)
    worst = None
    for channel in y.T:
        for tone in (50, 60, 100, 120):
            levels = _hum_levels(channel, tone, prominence, min_level)
            found = levels[~np.isnan(levels)]
            if not len(found) or len(found) < share * len(levels):
                continue
            low, middle, high = np.percentile(found, (10, 50, 90))
            if high - low <= spread and (worst is None or middle > worst[1]):
                worst = (tone, float(middle))
    if worst is None:
        return passed(expected=expected)
    return warned(f"a steady {worst[0]} Hz hum at {worst[1]:.0f} dBFS", measured=round(worst[1], 1),
                  expected=expected)


@check("audio.noise_floor", category="audio", summary="No loud hiss under the sound", needs=("audio",), weight=0.5)
def noise_floor(media):
    """The floor is the level under which the quietest tenth of the 50 ms blocks stay (digital silence aside)."""
    import numpy as np

    y, stop = _audible(media)
    if stop:
        return stop
    limit = media.spec.get("audio.noise_floor", "max_db", -50.0)
    size = RATE // 20
    blocks = y[:len(y) // size * size].reshape(-1, size, y.shape[1])
    levels = _db(np.square(blocks, dtype=np.float64).mean(axis=(1, 2)))
    real = levels > media.spec.get("audio.noise_floor", "silence_db", -90.0)
    if real.sum() < 20:
        return skipped("under 1 s of sound: too short to find its noise floor")
    floor = float(np.percentile(levels[real], 10))
    expected = f"noise under {limit:g} dBFS"
    if floor <= limit:
        return passed(measured=round(floor, 1), expected=expected)
    taper = np.hanning(size)[:, None]
    spectrum = 0.0
    quiet = blocks[real & (levels <= floor + 0.5)]
    for block in quiet:
        spectrum = spectrum + np.square(np.abs(np.fft.rfft(block * taper, axis=0))).sum(axis=1)
    band = spectrum[200 * size // RATE: 8000 * size // RATE] / len(quiet) + 1e-20
    evenness = float(np.exp(np.log(band).mean()) / band.mean())      # 1 for white noise, near 0 for tones
    if evenness > media.spec.get("audio.noise_floor", "min_evenness", 0.3):
        return warned(f"loud noise under the sound: its quietest parts are hiss at {floor:.0f} dBFS",
                      measured=round(floor, 1), expected=expected)
    if (~real).mean() >= media.spec.get("audio.noise_floor", "min_silent_share", 0.1):
        return passed("the gaps in the sound are digitally silent", expected=expected)
    return skipped("the sound never gets quiet enough to hear its noise floor on its own")
