"""Story slides (docs/research/platforms.md section 4, item 4): one sentence over each photo, in the order given.

    python shorts.py make photo_slideshow --assets slides/ song.mp3 \
        --text "The door was open | Nobody had a key | Who was inside?"

One story line per photo is required (--text with "|" between them, or --option lines='["...", "..."]'): without a
story this is a bare slideshow, and words are never made up. The first line is the hook; with --title the title is
the hook and the first line follows it under the same photo, so the two are never on top of each other. A slide
lasts 2 to 4 s, longer for a longer line (the first one long enough for the title and then its line), or the slides
share --seconds. With a song the changes move to its beats (shorts/formats/_stills.py). --seed picks the motions, the
transition and which song. --option fit=cover|contain|blur overrides how every photo fills the frame.

The timings are design guesses from the research notes, not measurements.
"""
from __future__ import annotations

import random

from shorts.formats import _stills, video_format
from shorts.timeline import Text, Timeline

CHANGES = ("fade", "slide", "wipe", "zoom")
LEAST_S = 1.5


@video_format("photo_slideshow", summary="Story slides: a line on every photo, in motion, cut to music",
              needs=("image",))
def build(assets, options):
    shown = [asset.path for asset in _stills.photos(assets)]
    lines = _stills.story_lines(options)
    if len(shown) < 2:
        raise ValueError("photo_slideshow needs at least two photos")
    if len(lines) != len(shown):
        raise ValueError(f"photo_slideshow needs one story line per photo, {len(shown)} of them, not {len(lines)}: "
                         '--text "first line | second line"')
    seed = options.get("seed", 0)
    rng = random.Random(seed)
    title = str(options.get("title") or "")
    lengths = [max(2.0, _stills.reading_s(line)) for line in lines]
    if title:                                          # the title, then the first line
        lengths[0] = _stills.reading_s(title) + _stills.reading_s(lines[0])
    lengths = _stills.stretched(lengths, options, LEAST_S)
    cuts, tracks, meta = _stills.on_the_beat(lengths, assets, seed, LEAST_S)

    fits = [_stills.fit(path, options) for path in shown]
    change = rng.choice(CHANGES)
    clips = _stills.clips(shown, cuts, fits, _stills.motions(rng, fits), ["cut"] + [change] * (len(shown) - 1))
    texts = []
    for i, (line, clip) in enumerate(zip(lines, clips)):
        start, duration, hook = clip.start, clip.duration, i == 0 and not title
        if i == 0 and title:
            start = _stills.hook_time(title, line, clip.duration)
            duration = round(clip.duration - start, 4)
            texts.append(Text(title, 0.0, start, role="hook", position="upper"))
        texts.append(Text(line, start, duration, role="hook" if hook else "caption",
                          position="upper" if hook else "lower"))
    return Timeline(clips=clips, texts=texts, tracks=tracks, meta={"format": "photo_slideshow", **meta})
