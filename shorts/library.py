"""The library: a catalog.json of the footage, photos and songs you have, each counted once, with its credits.

    with locked("library") as library:                              # one writer at a time
        library.ingest(["inbox/"], source="my-phone", tags=["beach"])   # -> [Outcome]
        library.save()
    library.query(kind="video", tags=["beach"])                     # -> [Entry], an Asset with its measurements

Files stay where they are; the catalog records their paths (relative when inside the library folder). A file that is
the same bytes as one already known is a "duplicate"; one that looks and sounds the same after a re-encode or a resize
is a "near-duplicate". Both are kept as `copies` of the first, each with its own size, duration, fingerprint and terms,
so a query can still find the asset, and describe the file it returns, if that one is gone. Photos are measured
upright, as their EXIF orientation shows them.

What is known about a file comes from, the most specific first: <name>.meta.json beside it (source, license, credit,
url, ai_generated, tags), then the credits.json that `edit.py fetch` writes, then what the caller passes. A file
whose sidecar or credits cannot be read is rejected, never ingested without them. Re-ingesting a path updates what is
known about it; another copy of the same asset only fills in blanks of the asset, and keeps its own source, license,
credit and url, which a query that returns that file shows. An AI flag that was ever true stays true on its asset.

A file that changes in place and is no longer near what it was is another asset: it does not inherit the credits or
the AI flag, and the Outcome says so. If no copy of the old one remains, a record with credits or an AI flag is kept
with an empty path (queries leave it out); it gets a file back when that one, or a copy, is ingested.

Every "near" threshold below is a guess, chosen to prefer counting a file twice over merging two different ones.
"""
from __future__ import annotations

import base64
import contextlib
import json
import os
import tempfile
import zlib
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from shorts.assets import Asset, kind_of, sha256
from shorts.media import Media

CATALOG = "catalog.json"
VERSION = 2                      # raise when the fingerprints change
CREDITS = "credits.json"         # written by editkit/stock.py

SIDE = 32                        # pictures are hashed as SIDE x SIDE
DETAIL = {"image": 128, "video": 96}       # and compared cell by cell on a finer grid, to tell their texts apart
DETAIL_CELL = {"image": 64, "video": 40}   # of 255: no one cell of it may differ by more in brightness
VIDEO_SAMPLES = 8                # frames of a video that are compared
SAMPLE_FPS = 4
BLEND_FPS = 24                   # each compared frame averages one second at this rate: motion reads alike at any rate
HASH_BITS = 10                   # of 63: mean perceptual-hash distance that still reads as the same picture
THUMB_MEAN = 8.0                 # of 255: mean difference of the small color pictures
THUMB_FRAME = 20.0               # the same for the worst single frame of a video
THUMB_CELL = 64                  # no one cell of them may differ by more
ASPECT = 0.02                    # relative difference in width / height

SOUND_RATE = 8000
SEGMENTS, BANDS = 32, 12         # a sound is compared as its loudness per time segment and frequency band
FLOOR_DB = 48.0                  # below this under the loudest cell, everything is quiet alike
SOUND_MEAN = 2.5                 # dB
SOUND_SEGMENT = 8.0              # dB, the worst segment: a different ending is another sound
EXCERPTS = 8                     # loudness cannot tell two noises or two chords apart, so short stretches of the
EXCERPT, SLACK = 512, 512        # waveform are compared too (samples), looked for this far to either side
CORRELATION = 0.8                # every one that is heard must match at least this well
QUIET = 3.0                      # of 127: an excerpt below this level in both files is not compared

PROVENANCE = ("license", "credit", "url")
MEASURED = ("width", "height", "duration", "fingerprint")     # what belongs to one file, not to the asset


@dataclass
class Entry(Asset):
    width: int = 0
    height: int = 0
    duration: float = 0.0                              # seconds; 0 for pictures
    fingerprint: dict = field(default_factory=dict)    # "frames": [[hash, thumbnail, detail]], "sound", "wave"
    copies: list = field(default_factory=list)         # [{"path", "sha256", *MEASURED, "own"}] of the same asset
    own: dict = field(default_factory=dict)            # the source and PROVENANCE given for the file at `path`
    parked: str = ""                                   # with an empty path: where the file was


@dataclass
class Outcome:
    status: str                  # "added", "known", "duplicate", "near-duplicate" or "rejected"
    path: str
    of: str = ""                 # the file it duplicates
    reason: str = ""             # why it was rejected, or what no longer applies to a file that changed


# --------------------------------------------------------------------------- measuring
def _b64(array) -> str:
    return base64.b64encode(array.tobytes()).decode("ascii")


def _bytes(text: str):
    import numpy as np

    return np.frombuffer(base64.b64decode(text), np.uint8).astype(np.float32)


def _grid(packed: str):
    """A brightness grid back from the catalog."""
    import numpy as np

    return np.frombuffer(zlib.decompress(base64.b64decode(packed)), np.uint8).astype(np.float32)


def _picture(pixels) -> list:
    """[perceptual hash, color thumbnail, brightness grid] of one square RGBA frame, a multiple of SIDE wide."""
    import numpy as np

    color, alpha = pixels[..., :3].astype(np.float32), pixels[..., 3:].astype(np.float32)
    color = color * (alpha / 255) + 127 * (1 - alpha / 255)     # see-through parts must not hide the shape
    luma = color @ np.array([0.299, 0.587, 0.114], np.float32)
    detail = base64.b64encode(zlib.compress(np.round(luma).astype(np.uint8).tobytes())).decode("ascii")
    step = len(pixels) // SIDE
    luma = luma.reshape(SIDE, step, SIDE, step).mean(axis=(1, 3))
    n = np.arange(SIDE)
    basis = np.cos(np.pi * (2 * n[None, :] + 1) * n[:8, None] / (2 * SIDE)) * np.sqrt(2 / SIDE)
    basis[0] /= np.sqrt(2)
    low = (basis @ luma @ basis.T).ravel()[1:]                  # without the average brightness
    bits = low > np.median(low) + 2.0                           # the margin keeps flat pictures from hashing noise
    half = SIDE // 2
    cell = len(pixels) // half
    small = np.concatenate([color, alpha], axis=2).reshape(half, cell, half, cell, 4).mean(axis=(1, 3))
    return [f"{int(''.join('1' if b else '0' for b in bits), 2):016x}", _b64(np.round(small).astype(np.uint8)), detail]


def _photo(path: str | Path) -> tuple[int, int, list]:
    """Width, height and frames of a photo, turned as its EXIF orientation says. A cut-off file raises."""
    import numpy as np
    from PIL import Image, ImageOps

    try:                                    # ffmpeg only turns some formats, and reads half a file without failing
        with Image.open(path) as stored:
            image = ImageOps.exif_transpose(stored)
            if image.mode.startswith(("I", "F")):          # 16 bits and more: convert() would clip it to white
                values = np.asarray(image, np.float64)
                top = 65535 if values.max() > 255 else 255
                image = Image.fromarray(np.clip(values * 255 / top, 0, 255).astype(np.uint8))
            elif image.mode == "CMYK":
                image = image.convert("RGB")
            small = image.convert("RGBA").resize((DETAIL["image"],) * 2, Image.Resampling.BOX)
            return image.width, image.height, [_picture(np.asarray(small))]
    except Exception as error:              # Pillow raises many types for a damaged file
        raise ValueError(f"not a readable picture: {error}") from error


def _frames(media: Media) -> list:
    import numpy as np

    side = DETAIL["video"]
    blend = f"fps={BLEND_FPS},scale={side}:{side}:flags=area,tmix=frames={BLEND_FPS},fps={SAMPLE_FPS}"
    raw = media._decode(["-i", str(media.path), "-map", "0:v:0", "-vf", blend,
                         "-f", "rawvideo", "-pix_fmt", "rgba", "-"])
    count = len(raw) // (side * side * 4)
    if not count:
        raise ValueError("no picture could be decoded")
    frames = np.frombuffer(raw[: count * side * side * 4], np.uint8).reshape(count, side, side, 4)
    return [_picture(frames[int((i + 0.5) * count / VIDEO_SAMPLES)]) for i in range(VIDEO_SAMPLES)]


def _excerpts(samples) -> str:
    """EXCERPTS stretches of the waveform, evenly spread, each with SLACK samples to either side."""
    import numpy as np

    peak = float(np.abs(samples).max())
    scaled = np.round(samples * (127 / peak if peak > 1e-4 else 0)).astype(np.int8)
    padded = np.pad(scaled, SLACK + EXCERPT // 2)
    starts = ((np.arange(EXCERPTS) + 0.5) * len(samples) / EXCERPTS).astype(int)
    return _b64(np.stack([padded[s: s + EXCERPT + 2 * SLACK] for s in starts]))


def _same_wave(a: str, b: str) -> bool:
    import numpy as np

    first, second = (np.frombuffer(base64.b64decode(text), np.int8).astype(np.float32).reshape(EXCERPTS, -1)
                     for text in (a, b))
    for one, other in zip(first, second):
        part = one[SLACK: SLACK + EXCERPT]
        if max(part.std(), other[SLACK: SLACK + EXCERPT].std()) < QUIET:
            continue
        part = part - part.mean()
        windows = np.lib.stride_tricks.sliding_window_view(other, EXCERPT)
        windows = windows - windows.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(windows, axis=1) * np.linalg.norm(part)
        if (windows @ part / np.maximum(norms, 1e-9)).max() < CORRELATION:
            return False
    return True


def _sound(media: Media) -> tuple[str, str]:
    """Loudness per time segment and frequency band, and excerpts of the waveform."""
    import numpy as np

    raw = media._decode(["-i", str(media.path), "-map", "0:a:0", "-ac", "1", "-ar", str(SOUND_RATE),
                         "-f", "f32le", "-"])
    samples = np.frombuffer(raw[: len(raw) // 4 * 4], "<f4")
    if not len(samples):
        raise ValueError("no sound could be decoded")
    wave = _excerpts(samples)
    size = 512
    samples = np.pad(samples, (0, max(0, size - len(samples))))
    window = np.hanning(size).astype(np.float32)
    frequencies = np.fft.rfftfreq(size, 1 / SOUND_RATE)
    edges = np.geomspace(60, SOUND_RATE / 2 + 1, BANDS + 1)
    bands = [(frequencies >= low) & (frequencies < high) for low, high in zip(edges, edges[1:])]
    starts = np.arange(0, len(samples) - size + 1, size // 2)
    cuts = np.linspace(0, len(starts), SEGMENTS + 1).astype(int)
    energy = np.zeros((SEGMENTS, BANDS))
    for segment, (first, last) in enumerate(zip(cuts, cuts[1:])):
        part = np.stack([samples[s: s + size] for s in starts[first: max(last, first + 1)]])
        power = (np.abs(np.fft.rfft(part * window, axis=1)) ** 2).mean(axis=0)
        energy[segment] = [power[band].sum() for band in bands]
    if energy.max() < 1e-6:                                     # silence
        level = np.full(energy.shape, -FLOOR_DB)
    else:
        level = np.maximum(10 * np.log10(energy / energy.max() + 1e-12), -FLOOR_DB)
    return _b64(np.round((level + FLOOR_DB) * 255 / FLOOR_DB).astype(np.uint8)), wave


def measure(path: str | Path, kind: str) -> Entry:
    """The asset with its size, duration and fingerprint. Raises when the file is not what its name says."""
    entry = Entry(str(path), kind)
    if kind == "image":
        entry.width, entry.height, frames = _photo(path)
        entry.fingerprint = {"frames": frames, "sound": None, "wave": None}
        return entry
    media = Media(path)
    if kind == "audio":
        if media.audio is None:
            raise ValueError("no sound in this file")
    else:
        if media.video is None:
            raise ValueError("no picture in this file")
        entry.width, entry.height = media.video.width, media.video.height
    entry.duration = round(media.duration, 3)
    sound, wave = _sound(media) if media.audio is not None else (None, None)
    entry.fingerprint = {"frames": [] if kind == "audio" else _frames(media), "sound": sound, "wave": wave}
    return entry


def near(a: Entry, b: Entry) -> bool:
    """Whether two assets are the same one after a re-encode or a resize."""
    import numpy as np

    if a.kind != b.kind or abs(a.duration - b.duration) > min(max(0.3, 0.01 * a.duration), 1.0):
        return False
    if a.kind != "audio" and abs((a.width * b.height) / (a.height * b.width) - 1) > ASPECT:
        return False
    frames, others = a.fingerprint["frames"], b.fingerprint["frames"]
    if len(frames) != len(others):
        return False
    if frames:
        bits = [bin(int(x[0], 16) ^ int(y[0], 16)).count("1") for x, y in zip(frames, others)]
        gaps = [np.abs(_bytes(x[1]) - _bytes(y[1])) for x, y in zip(frames, others)]
        means = [gap.mean() for gap in gaps]
        if (np.mean(bits) > HASH_BITS or np.mean(means) > THUMB_MEAN or max(means) > THUMB_FRAME
                or max(gap.max() for gap in gaps) > THUMB_CELL):
            return False
        grids = [(_grid(x[2]), _grid(y[2])) for x, y in zip(frames, others)]
        if max(np.abs(one - two).max() for one, two in grids) > DETAIL_CELL[a.kind]:
            return False
    sound, other = a.fingerprint["sound"], b.fingerprint["sound"]
    if sound is None or other is None:
        return sound is None and other is None
    gap = np.abs(_bytes(sound) - _bytes(other)).reshape(SEGMENTS, BANDS) * FLOOR_DB / 255
    if gap.mean() > SOUND_MEAN or gap.mean(axis=1).max() > SOUND_SEGMENT:
        return False
    return _same_wave(a.fingerprint["wave"], b.fingerprint["wave"])


# --------------------------------------------------------------------------- what is known about a file
def _tags(tags) -> list:
    return sorted({" ".join(tag.lower().split()) for tag in tags} - {""})


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"{path.name} cannot be read: {error}") from error


def _sidecar(path: Path) -> dict:
    sidecar = path.with_suffix(".meta.json")
    if not sidecar.is_file():
        return {}
    data = _read_json(sidecar)
    if not isinstance(data, dict):
        raise ValueError(f"{sidecar.name} is not an object")
    for key in ("source", *PROVENANCE):
        if not isinstance(data.get(key) or "", str):
            raise ValueError(f"{sidecar.name}: {key} must be text")
    if data.get("ai_generated") not in (None, True, False):
        raise ValueError(f"{sidecar.name}: ai_generated must be true, false or null")
    tags = data.get("tags") or []
    if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
        raise ValueError(f"{sidecar.name}: tags must be a list of words")
    return data


def _stock_credit(path: Path) -> dict:
    credits = path.parent / CREDITS
    if not credits.is_file():
        return {}
    data = _read_json(credits)
    if not isinstance(data, list):
        raise ValueError(f"{CREDITS} is not a list of credits")
    for item in data:
        if isinstance(item, dict) and item.get("filename") == path.name:
            return {"source": item.get("provider"), "license": item.get("license"), "credit": item.get("author"),
                    "url": item.get("page_url"), "tags": [str(item["query"])] if item.get("query") else []}
    return {}


def _known_about(path: Path, given: dict) -> dict:
    layers = [given, _stock_credit(path), _sidecar(path)]       # later ones win
    info = {key: "" for key in ("source", *PROVENANCE)}
    info["ai_generated"], info["tags"] = None, []
    for layer in layers:
        for key in ("source", *PROVENANCE):
            info[key] = str(layer.get(key) or info[key])
        flag = layer.get("ai_generated")
        if flag is not None and info["ai_generated"] is not True:
            info["ai_generated"] = bool(flag)
        info["tags"] = _tags([*info["tags"], *(layer.get("tags") or [])])
    return info


def _merge(entry: Entry, info: dict, overwrite: bool) -> None:
    for key in PROVENANCE:
        if info[key] and (overwrite or not getattr(entry, key)):
            setattr(entry, key, info[key])
    if info["source"] and (overwrite or entry.source == "local"):
        entry.source = info["source"]
    if info["ai_generated"] is not None and entry.ai_generated is not True and (
            info["ai_generated"] or overwrite or entry.ai_generated is None):
        entry.ai_generated = info["ai_generated"]
    entry.tags = _tags([*entry.tags, *info["tags"]])


# --------------------------------------------------------------------------- the catalog
def _own(info: dict) -> dict:
    return {key: info[key] for key in ("source", *PROVENANCE) if info[key]}


def _places(entry: Entry) -> list[dict]:
    """Every file of an asset, the primary first, each with what was measured on it and its own terms."""
    first = {key: getattr(entry, key) for key in ("path", "sha256", *MEASURED, "own")}
    return [first, *entry.copies]


def _take(entry: Entry, place: dict) -> None:
    """Make this file the asset's primary one."""
    for key, value in place.items():
        setattr(entry, key, value)


def _view(entry: Entry, place: dict) -> Entry:
    """The asset as this one of its files: what was measured on it, and its own terms where it has them."""
    return replace(entry, **place, **place["own"])


def _no_longer(was: Entry, now: Entry, info: dict) -> str:
    """What was known about a changed file that its new record lacks, as a sentence; "" when nothing."""
    lost = [f'{key} "{getattr(was, key)}"' for key in PROVENANCE
            if getattr(was, key) and getattr(now, key) != getattr(was, key) and not info[key]]
    if was.ai_generated is True and now.ai_generated is not True and info["ai_generated"] is None:
        lost.append("AI flag")
    if not lost:
        return ""
    return (f"the file changed; not carried over: its earlier {', '.join(lost)} "
            "(pass --credit, --license, --url or --ai if they still apply)")


class Library:
    def __init__(self, folder: str | Path = "library"):
        self.folder = Path(os.path.abspath(os.path.expanduser(folder)))
        self.path = self.folder / CATALOG
        self.assets: list[Entry] = self._load()

    def _load(self) -> list[Entry]:
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data["version"] != VERSION:
                raise ValueError(f"version {data['version']}, this program reads {VERSION}")
            assets = [Entry(**item) for item in data["assets"]]
            for entry in assets:
                if entry.path:                                  # "" : kept for its credits, no file
                    entry.path = str(self.folder / entry.path)  # an absolute path stays as it is
                if entry.parked:
                    entry.parked = str(self.folder / entry.parked)
                for copy in entry.copies:
                    copy["path"] = str(self.folder / copy["path"])
        except (ValueError, KeyError, TypeError) as error:      # never start over: the credits are in there
            raise ValueError(f"{self.path} is not a catalog this program can read ({error}); "
                             "move it somewhere safe and run again") from error
        return assets

    def _short(self, path: str) -> str:
        inside = Path(path)
        return inside.relative_to(self.folder).as_posix() if inside.is_relative_to(self.folder) else path

    def save(self) -> None:
        assets = []
        for entry in self.assets:
            item = asdict(entry)
            item["path"] = self._short(entry.path)
            item["parked"] = self._short(entry.parked)
            for copy in item["copies"]:
                copy["path"] = self._short(copy["path"])
            assets.append(item)
        self.folder.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=self.folder, prefix=".catalog-",
                                         delete=False) as tmp:
            json.dump({"version": VERSION, "assets": assets}, tmp, indent=1)
        os.replace(tmp.name, self.path)

    def _holder(self, path: str) -> tuple[Entry, str] | None:
        """The asset that already lists this path, and the sha256 it had then."""
        for entry in self.assets:
            if entry.path == path:
                return entry, entry.sha256
            for copy in entry.copies:
                if copy["path"] == path:
                    return entry, copy["sha256"]
        return None

    def _release(self, entry: Entry, path: str) -> None:
        """The file at `path` is no longer what the catalog says it is."""
        if entry.path != path:
            entry.copies = [copy for copy in entry.copies if copy["path"] != path]
        elif entry.copies:
            place = entry.copies.pop(0)
            _take(entry, {**place, **place["own"]})
        elif entry.ai_generated is True or any(getattr(entry, key) for key in PROVENANCE):
            entry.parked, entry.path = path, ""     # half a copied file can still decode: never lose the credits to it
        else:
            self.assets.remove(entry)

    def add(self, path: str | Path, **given) -> Outcome:
        """Ingest one file. `given`: source, license, credit, url, ai_generated, tags."""
        name = os.path.abspath(os.path.expanduser(path))
        kind = kind_of(name)
        if kind is None:
            return Outcome("rejected", name, reason="not a video, photo or sound file")
        try:
            info = _known_about(Path(name), given)
            digest = sha256(name)
            old = was = None
            held = self._holder(name)
            if held:
                place = next(place for place in _places(held[0]) if place["path"] == name)
            if held and held[1] == digest:
                entry = held[0]
                place["own"].update(_own(info))
                _merge(entry, info, overwrite=entry.path == name)
                return Outcome("known", name, of=entry.path if entry.path != name else "")
            status = "duplicate"
            match, seen = next(((e, p) for e in self.assets for p in _places(e) if p["sha256"] == digest),
                               (None, None))
            if match is None:
                new = measure(name, kind)           # raises before the catalog is touched
                new.sha256 = digest
            if held:                                # this path now holds something else
                entry = held[0]
                was = _view(entry, place)
                old = was if entry.path == name else None
                self._release(entry, name)
            if match is None:
                status = "near-duplicate"
                match = next((e for e in self.assets if near(e, new)), None)
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            return Outcome("rejected", name, reason=str(error) or type(error).__name__)
        if match is not None:
            file = {**(seen or _places(new)[0]), "path": name, "own": _own(info)}
            if not match.path:      # the record was waiting for a file
                returned = match.parked == name     # another path only fills in blanks
                _take(match, file)
                match.parked = ""
                _merge(match, info, overwrite=returned)
                status, of = "added", ""
            else:
                _merge(match, info, overwrite=False)
                match.copies.append(file)
                of = match.path
            now = _view(match, file)
        else:
            new.source, new.own = "local", _own(info)
            if old is not None and old not in self.assets and near(old, new):    # re-encoded in place: keep it all
                _merge(new, {key: getattr(old, key) for key in ("source", *PROVENANCE, "ai_generated", "tags")}, True)
            _merge(new, info, overwrite=True)
            self.assets.append(new)
            status, of, now = "added", "", new
        return Outcome(status, name, of=of, reason=_no_longer(was, now, info) if was else "")

    def ingest(self, paths, **given) -> list[Outcome]:
        """Ingest files and folders (searched recursively, hidden ones left out)."""
        files, outcomes = [], []
        for item in paths:
            root = Path(os.path.abspath(os.path.expanduser(item)))
            if root.is_dir():
                def unlisted(error: OSError):       # os.walk would skip the folder without a word
                    outcomes.append(Outcome("rejected", str(error.filename or root), reason=str(error)))

                walked = set()                      # real folders: a link back up must not loop
                for folder, subfolders, names in os.walk(root, onerror=unlisted, followlinks=True):
                    real = os.path.realpath(folder)
                    if real in walked:
                        subfolders.clear()
                        continue
                    walked.add(real)
                    subfolders[:] = sorted((d for d in subfolders if not d.startswith(".")),     # linked ones last
                                           key=lambda d: (os.path.islink(os.path.join(folder, d)), d))
                    for name in sorted(n for n in names if not n.startswith(".")):
                        if kind_of(name):
                            files.append(Path(folder) / name)
                        elif name.lower().endswith((".heic", ".heif")):
                            outcomes.append(Outcome("rejected", str(Path(folder) / name),
                                                    reason="HEIC photos are not supported, export it as JPEG"))
            elif root.is_file():
                files.append(root)
            else:
                outcomes.append(Outcome("rejected", str(root), reason="not found"))
        return outcomes + [self.add(file, **given) for file in dict.fromkeys(files)]

    def query(self, kind: str | None = None, tags=()) -> list[Entry]:
        """Assets of this kind that carry every one of the tags, each with a path that exists now."""
        wanted = set(_tags(tags))
        found = []
        for entry in self.assets:
            if (kind and entry.kind != kind) or not wanted <= set(entry.tags):
                continue
            here = next((place for place in _places(entry) if os.path.isfile(place["path"])), None)
            if here:
                found.append(_view(entry, here))
        return found


@contextlib.contextmanager
def locked(folder: str | Path = "library"):
    """The library, loaded, while no one else writes it: two ingests would each save over the other's records."""
    where = Path(os.path.abspath(os.path.expanduser(folder)))
    where.mkdir(parents=True, exist_ok=True)
    with open(where / ".lock", "a") as handle:      # closing it, or dying, gives the lock back
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError(f"another ingest is writing to {where}; run this again when it has finished") from error
        yield Library(where)
