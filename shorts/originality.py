"""What has been delivered before: a history of picture fingerprints, so a new video can be told from an old one.

    python shorts.py delivered add video.mp4        # after it is posted (shorts/commands/delivered.py)
    record(path)                                    # the same, from code
    found = compare(media, earlier(media))          # how much of this video is footage already delivered

The history is one JSON file: $SHORTS_HISTORY, else library/delivered.json under the current folder. It holds, per
delivered file, its SHA-256, the paths it was recorded from and, four times a second, a perceptual hash, a small
brightness grid and the mean color of the picture. Frames that repeat the one before are kept once, and flat frames
(black, one color) not at all: they look like any other flat frame.

A frame counts as delivered when some earlier frame has a near perceptual hash, about the same color and brightness,
and agrees in most of the places where either picture has detail. That is meant to survive a re-encode, a resize and
a new caption over the same footage, and to tell two text cards on one background apart. It does NOT find footage
that was mirrored, cropped hard, zoomed far or recolored.

The recorded file itself (the same bytes at a path it was recorded from) is not compared with itself, so a delivered
video can still be checked where it lies. The same bytes anywhere else are a re-upload.

All the thresholds here are guesses to tune on real results.
"""
from __future__ import annotations

import base64
import contextlib
import json
import os
import tempfile
import zlib
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

from shorts.assets import sha256
from shorts.media import Media

DEFAULT = "library/delivered.json"
VERSION = 1                  # raise when the fingerprints change
FPS = 4.0
WIDTH = 144                  # frames are decoded this wide, then averaged down to the grid
COLUMNS, ROWS = 18, 32
FLAT_STD = 8.0               # of 255: a grid that varies less says nothing about which picture it is
HASH_BITS = 14               # of 63: hashes further apart are different pictures
MEAN_GAP = 12.0              # of 255: mean difference of the grids
COLOR_GAP = 20.0             # of 255: difference of the mean color, any channel
DETAIL_EDGE = 10.0           # of 255: a cell that differs this much from its neighbor has detail
CELL_GAP = 32.0              # of 255: a cell this far off disagrees
DISAGREE = 0.3               # share of the detailed cells that may disagree (a caption, a sticker)
SAME_GAP, SAME_BITS = 3.0, 2           # a frame this near the one kept before it is not stored again
_CELLS = ROWS * COLUMNS


def history_path() -> Path:
    return Path(os.path.expanduser(os.environ.get("SHORTS_HISTORY") or DEFAULT)).absolute()


# --------------------------------------------------------------------------- fingerprints
@dataclass(frozen=True)
class Prints:
    hashes: object           # uint64 (n,)
    grids: object            # uint8 (n, ROWS, COLUMNS)
    colors: object           # uint8 (n, 3), BGR

    def __len__(self) -> int:
        return len(self.hashes)

    def take(self, where) -> "Prints":
        return Prints(self.hashes[where], self.grids[where], self.colors[where])


def _area(size: int, parts: int):
    """A (parts, size) matrix that averages `size` pixels into `parts` cells."""
    import numpy as np

    edges = np.linspace(0, size, parts + 1)
    pixel = np.arange(size)
    share = np.clip(np.minimum(pixel[None] + 1, edges[1:, None]) - np.maximum(pixel[None], edges[:-1, None]), 0, None)
    return (share / share.sum(axis=1, keepdims=True)).astype(np.float32)


def _basis(size: int):
    import numpy as np

    n = np.arange(size)
    return np.cos(np.pi * (2 * n[None] + 1) * np.arange(8)[:, None] / (2 * size)).astype(np.float32)


def _hashes(grids):
    """A 63-bit perceptual hash per grid: which low frequencies are above their median."""
    import numpy as np

    low = np.einsum("ar,nrc,bc->nab", _basis(ROWS), grids.astype(np.float32), _basis(COLUMNS))
    low = low.reshape(len(grids), 64)[:, 1:]                    # without the average brightness
    bits = low > np.median(low, axis=1, keepdims=True)
    return (bits.astype(np.uint64) << np.arange(63, dtype=np.uint64)).sum(axis=1, dtype=np.uint64)


def fingerprint(media: Media) -> Prints:
    """Every sampled frame of a video (flat ones too: `informative` tells which count)."""
    def make():
        import numpy as np

        _, frames = media.frames(fps=FPS, width=WIDTH)
        if not len(frames):
            empty = np.zeros((0, ROWS, COLUMNS), np.uint8)
            return Prints(np.zeros(0, np.uint64), empty, np.zeros((0, 3), np.uint8))
        height, width = frames.shape[1:3]
        down, across = _area(height, ROWS), _area(width, COLUMNS)
        grids, colors = [], []
        for frame in frames:
            gray = frame.astype(np.float32) @ np.array([0.114, 0.587, 0.299], np.float32)
            grids.append(np.round(down @ gray @ across.T).clip(0, 255).astype(np.uint8))
            colors.append(np.round(frame.reshape(-1, 3).mean(axis=0)).astype(np.uint8))
        grids = np.stack(grids)
        return Prints(_hashes(grids), grids, np.stack(colors))
    return media.cached("originality_prints", make)


def informative(prints: Prints):
    """Which frames have enough in them to be recognized."""
    return prints.grids.reshape(len(prints), _CELLS).std(axis=1) >= FLAT_STD


def _bits(a, b):
    """Hamming distance of every hash in `a` to every hash in `b`."""
    import numpy as np

    table = np.array([bin(i).count("1") for i in range(256)], np.uint8)
    mixed = (a[:, None] ^ b[None]).reshape(len(a), len(b), 1).view(np.uint8)
    return table[mixed].sum(axis=2, dtype=np.int16)


def _detail(grids):
    """Which cells differ from the cell to the left or above."""
    import numpy as np

    values = grids.astype(np.int16)
    across = np.abs(np.diff(values, axis=-1, prepend=values[..., :1]))
    down = np.abs(np.diff(values, axis=-2, prepend=values[..., :1, :]))
    return (across > DETAIL_EDGE) | (down > DETAIL_EDGE)


def matches(new: Prints, old: Prints):
    """For each frame of `new`: whether `old` holds the same picture."""
    import numpy as np

    found = np.zeros(len(new), bool)
    if not len(new) or not len(old):
        return found
    old_grids, old_detail = old.grids.astype(np.int16), _detail(old.grids)
    new_grids, new_detail = new.grids.astype(np.int16), _detail(new.grids)
    old_colors = old.colors.astype(np.int16)
    for start in range(0, len(new), 64):                       # in blocks, so a long history fits in memory
        distance = _bits(new.hashes[start:start + 64], old.hashes)
        for offset, row in enumerate(distance):
            i = start + offset
            near = np.flatnonzero(row <= HASH_BITS)
            near = near[np.abs(old_colors[near] - new.colors[i].astype(np.int16)).max(axis=1) <= COLOR_GAP]
            if not len(near):
                continue
            gap = np.abs(old_grids[near] - new_grids[i])
            detail = old_detail[near] | new_detail[i]
            off = ((gap > CELL_GAP) & detail).sum(axis=(1, 2))
            found[i] = bool(((gap.mean(axis=(1, 2)) <= MEAN_GAP)
                             & (off <= DISAGREE * detail.sum(axis=(1, 2)))).any())
    return found


# --------------------------------------------------------------------------- the history
@dataclass
class Post:
    sha256: str
    paths: list
    date: str
    hashes: str = ""         # base64, little-endian uint64
    grids: str = ""          # base64 of zlib, ROWS x COLUMNS bytes each
    colors: str = ""         # base64, 3 bytes each
    name: str = field(default="")

    def prints(self) -> Prints:
        import numpy as np

        hashes = np.frombuffer(base64.b64decode(self.hashes), "<u8").astype(np.uint64)
        grids = np.frombuffer(zlib.decompress(base64.b64decode(self.grids)) if self.grids else b"", np.uint8)
        colors = np.frombuffer(base64.b64decode(self.colors), np.uint8)
        return Prints(hashes, grids.reshape(len(hashes), ROWS, COLUMNS), colors.reshape(len(hashes), 3))


def load(path: Path | None = None) -> list[Post]:
    """The delivered posts, oldest first; none when there is no history yet. A file that cannot be read raises:
    starting over would forget what was delivered."""
    path = Path(path) if path else history_path()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["version"] != VERSION:
            raise ValueError(f"version {data['version']}, this program reads {VERSION}")
        return [Post(**item) for item in data["posts"]]
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError(f"{path} is not a delivery history this program can read ({error}); "
                         "move it somewhere safe and record your posts again") from error


def _save(posts: list[Post], path: Path) -> None:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, prefix=".delivered-",
                                     delete=False) as tmp:
        json.dump({"version": VERSION, "posts": [asdict(post) for post in posts]}, tmp)
    os.replace(tmp.name, path)


@contextlib.contextmanager
def _locked(path: Path):
    """The posts, while no one else writes them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_name(path.name + ".lock"), "a") as handle:     # closing it, or dying, gives the lock back
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX)
        yield load(path)


def _kept(prints: Prints) -> list[int]:
    """The informative frames worth storing: not a repeat of the one kept before."""
    import numpy as np

    kept: list[int] = []
    for i in np.flatnonzero(informative(prints)):
        if kept:
            last = kept[-1]
            gap = np.abs(prints.grids[i].astype(np.int16) - prints.grids[last]).mean()
            bits = bin(int(prints.hashes[i]) ^ int(prints.hashes[last])).count("1")
            if gap <= SAME_GAP and bits <= SAME_BITS:
                continue
        kept.append(int(i))
    return kept


def record(video: str | Path, *, day: date | None = None) -> tuple[Post, bool]:
    """Add one delivered video to the history. Returns (its post, whether it is new): the same bytes recorded
    again only add the path."""
    media = Media(video)
    if media.video is None:
        raise ValueError(f"{media.path.name} has no picture")
    digest, where = sha256(str(media.path)), str(media.path)
    prints = fingerprint(media)
    if not len(prints):
        raise ValueError(f"no picture could be decoded from {media.path.name}")
    prints = prints.take(_kept(prints))
    path = history_path()
    with _locked(path) as posts:
        post = next((post for post in posts if post.sha256 == digest), None)
        new = post is None
        if new:
            post = Post(digest, [where], (day or date.today()).isoformat(),
                        base64.b64encode(prints.hashes.astype("<u8").tobytes()).decode("ascii"),
                        base64.b64encode(zlib.compress(prints.grids.tobytes())).decode("ascii"),
                        base64.b64encode(prints.colors.tobytes()).decode("ascii"),
                        media.path.name)
            posts.append(post)
        elif where not in post.paths:
            post.paths.append(where)
        _save(posts, path)
    return post, new


def forget(wanted: str) -> list[Post]:
    """Remove the posts recorded from this path, or whose SHA-256 starts with `wanted` (8 characters or more)."""
    path = history_path()
    where = str(Path(os.path.expanduser(wanted)).resolve())
    with _locked(path) as posts:
        gone = [post for post in posts
                if where in post.paths or (len(wanted) >= 8 and post.sha256.startswith(wanted.lower()))]
        if gone:
            _save([post for post in posts if post not in gone], path)
    return gone


def earlier(media: Media) -> list[Post]:
    """The history without the checked file itself: the same bytes at a path they were recorded from."""
    posts = load()
    if not posts:
        return []
    digest, where = sha256(str(media.path)), str(media.path)
    return [post for post in posts if not (post.sha256 == digest and where in post.paths)]


@dataclass(frozen=True)
class Reuse:
    share: float             # of the recognizable frames, those already delivered
    frames: int              # recognizable frames
    source: Post | None      # the post that holds the most of them
    same_file: bool          # these very bytes were delivered


def compare(media: Media, posts: list[Post]) -> Reuse:
    import numpy as np

    prints = fingerprint(media)
    digest = sha256(str(media.path))
    same = next((post for post in posts if post.sha256 == digest), None)
    prints = prints.take(informative(prints))
    if same:
        return Reuse(1.0, len(prints), same, True)
    reused = np.zeros(len(prints), bool)
    best, source = 0, None
    for post in posts:
        found = matches(prints, post.prints())
        reused |= found
        if found.sum() > best:
            best, source = int(found.sum()), post
    return Reuse(float(reused.mean()) if len(prints) else 0.0, len(prints), source, False)
