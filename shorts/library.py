"""The library: a catalog.json of the footage, photos and songs you have, each counted once, with its credits.

    library = Library("library")
    library.ingest(["inbox/"], source="my-phone", tags=["beach"])   # -> [Outcome]
    library.save()
    library.query(kind="video", tags=["beach"])                     # -> [Entry], an Asset with its measurements

Files stay where they are; the catalog records their paths (relative when inside the library folder). A file that is
the same bytes as one already known is a "duplicate"; one that looks and sounds the same after a re-encode or a resize
is a "near-duplicate". Both are kept as `copies` of the first, each with its own size, duration and fingerprint, so a
query can still find the asset, and describe the file it returns, if that one is gone. Photos are measured upright, as
their EXIF orientation shows them. When a path comes to hold something else and no copy remains, a record with credits
or an AI flag is kept with an empty path (queries leave it out) and gets them back when its file is ingested again.

What is known about a file comes from, the most specific first: <name>.meta.json beside it (source, license, credit,
url, ai_generated, tags), then the credits.json that `edit.py fetch` writes, then what the caller passes. A file
whose sidecar or credits cannot be read is rejected, never ingested without them. An AI flag that was ever true stays
true. Re-ingesting a path updates what is known about it; another copy of the same asset only fills in blanks.

Every "near" threshold below is a guess, chosen to prefer counting a file twice over merging two different ones.
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field, replace
from functools import cached_property
from pathlib import Path

from shorts.assets import Asset, kind_of, sha256
from shorts.media import Media

CATALOG = "catalog.json"
VERSION = 1                      # raise when the fingerprints change
CREDITS = "credits.json"         # written by editkit/stock.py

SIDE = 32                        # pictures are compared as SIDE x SIDE
VIDEO_SAMPLES = 8                # frames of a video that are compared
SAMPLE_FPS = 4
HASH_BITS = 10                   # of 63: mean perceptual-hash distance that still reads as the same picture
THUMB_MEAN = 8.0                 # of 255: mean difference of the small color pictures
THUMB_FRAME = 20.0               # the same for the worst single frame of a video
THUMB_CELL = {"image": 64, "video": 96}    # no one cell may differ by more (a changed caption); video leaves room for motion
ASPECT = 0.02                    # relative difference in width / height

SOUND_RATE = 8000
SEGMENTS, BANDS = 32, 12         # a sound is compared as its loudness per time segment and frequency band
FLOOR_DB = 48.0                  # below this under the loudest cell, everything is quiet alike
SOUND_MEAN = 2.5                 # dB
SOUND_SEGMENT = 8.0              # dB, the worst segment: a different ending is another sound

PROVENANCE = ("license", "credit", "url")
MEASURED = ("width", "height", "duration", "fingerprint")     # what belongs to one file, not to the asset


@dataclass
class Entry(Asset):
    width: int = 0
    height: int = 0
    duration: float = 0.0                              # seconds; 0 for pictures
    fingerprint: dict = field(default_factory=dict)    # "frames": [[hash, thumbnail]], "sound": str or None
    copies: list = field(default_factory=list)         # [{"path", "sha256", *MEASURED}] of the same asset


@dataclass
class Outcome:
    status: str                  # "added", "known", "duplicate", "near-duplicate" or "rejected"
    path: str
    of: str = ""                 # the file it duplicates
    reason: str = ""             # why it was rejected


# --------------------------------------------------------------------------- measuring
def _b64(array) -> str:
    return base64.b64encode(array.tobytes()).decode("ascii")


def _bytes(text: str):
    import numpy as np

    return np.frombuffer(base64.b64decode(text), np.uint8).astype(np.float32)


def _picture(pixels) -> list:
    """[perceptual hash, thumbnail] of one SIDE x SIDE RGBA frame."""
    import numpy as np

    color, alpha = pixels[..., :3].astype(np.float32), pixels[..., 3:].astype(np.float32)
    color = color * (alpha / 255) + 127 * (1 - alpha / 255)     # see-through parts must not hide the shape
    luma = color @ np.array([0.299, 0.587, 0.114], np.float32)
    n = np.arange(SIDE)
    basis = np.cos(np.pi * (2 * n[None, :] + 1) * n[:8, None] / (2 * SIDE)) * np.sqrt(2 / SIDE)
    basis[0] /= np.sqrt(2)
    low = (basis @ luma @ basis.T).ravel()[1:]                  # without the average brightness
    bits = low > np.median(low) + 2.0                           # the margin keeps flat pictures from hashing noise
    half = SIDE // 2
    small = np.concatenate([color, alpha], axis=2).reshape(half, 2, half, 2, 4).mean(axis=(1, 3))
    return [f"{int(''.join('1' if b else '0' for b in bits), 2):016x}", _b64(np.round(small).astype(np.uint8))]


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
            small = image.convert("RGBA").resize((SIDE, SIDE), Image.Resampling.BOX)
            return image.width, image.height, [_picture(np.asarray(small))]
    except Exception as error:              # Pillow raises many types for a damaged file
        raise ValueError(f"not a readable picture: {error}") from error


def _frames(media: Media) -> list:
    import numpy as np

    raw = media._decode(["-i", str(media.path), "-map", "0:v:0",
                         "-vf", f"fps={SAMPLE_FPS},scale={SIDE}:{SIDE}:flags=area",
                         "-f", "rawvideo", "-pix_fmt", "rgba", "-"])
    count = len(raw) // (SIDE * SIDE * 4)
    if not count:
        raise ValueError("no picture could be decoded")
    frames = np.frombuffer(raw[: count * SIDE * SIDE * 4], np.uint8).reshape(count, SIDE, SIDE, 4)
    return [_picture(frames[int((i + 0.5) * count / VIDEO_SAMPLES)]) for i in range(VIDEO_SAMPLES)]


def _sound(media: Media) -> str:
    import numpy as np

    raw = media._decode(["-i", str(media.path), "-map", "0:a:0", "-ac", "1", "-ar", str(SOUND_RATE),
                         "-f", "f32le", "-"])
    samples = np.frombuffer(raw[: len(raw) // 4 * 4], "<f4")
    if not len(samples):
        raise ValueError("no sound could be decoded")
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
    return _b64(np.round((level + FLOOR_DB) * 255 / FLOOR_DB).astype(np.uint8))


def measure(path: str | Path, kind: str) -> Entry:
    """The asset with its size, duration and fingerprint. Raises when the file is not what its name says."""
    entry = Entry(str(path), kind)
    if kind == "image":
        entry.width, entry.height, frames = _photo(path)
        entry.fingerprint = {"frames": frames, "sound": None}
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
    entry.fingerprint = {
        "frames": [] if kind == "audio" else _frames(media),
        "sound": _sound(media) if media.audio is not None else None,
    }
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
                or max(gap.max() for gap in gaps) > THUMB_CELL[a.kind]):
            return False
    sound, other = a.fingerprint["sound"], b.fingerprint["sound"]
    if sound is None or other is None:
        return sound is None and other is None
    gap = np.abs(_bytes(sound) - _bytes(other)).reshape(SEGMENTS, BANDS) * FLOOR_DB / 255
    return bool(gap.mean() <= SOUND_MEAN and gap.mean(axis=1).max() <= SOUND_SEGMENT)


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
def _places(entry: Entry) -> list[dict]:
    """Every file of an asset, the primary first, each with what was measured on it."""
    first = {key: getattr(entry, key) for key in ("path", "sha256", *MEASURED)}
    return [first, *entry.copies]


def _take(entry: Entry, place: dict) -> None:
    """Make this file the asset's primary one."""
    for key, value in place.items():
        setattr(entry, key, value)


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
            _take(entry, entry.copies.pop(0))
        elif entry.ai_generated is True or any(getattr(entry, key) for key in PROVENANCE):
            entry.path = ""         # half a copied file can still decode: never lose the credits to it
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
            old = None
            held = self._holder(name)
            if held and held[1] == digest:
                entry = held[0]
                _merge(entry, info, overwrite=entry.path == name)
                return Outcome("known", name, of=entry.path if entry.path != name else "")
            status = "duplicate"
            match, seen = next(((e, place) for e in self.assets for place in _places(e) if place["sha256"] == digest),
                               (None, None))
            if match is None:
                new = measure(name, kind)           # raises before the catalog is touched
                new.sha256 = digest
            if held:                                # this path now holds something else
                entry = held[0]
                old = replace(entry) if entry.path == name else None
                self._release(entry, name)
            if match is None:
                status = "near-duplicate"
                match = next((e for e in self.assets if near(e, new)), None)
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            return Outcome("rejected", name, reason=str(error) or type(error).__name__)
        if match is not None:
            file = {**(seen or _places(new)[0]), "path": name}
            if not match.path:      # the record was waiting for its file
                _take(match, file)
                _merge(match, info, overwrite=True)
                return Outcome("added", name)
            _merge(match, info, overwrite=False)
            match.copies.append(file)
            return Outcome(status, name, of=match.path)
        new.source = "local"
        if old is not None and old not in self.assets and near(old, new):   # re-encoded in place: keep what was known
            _merge(new, {key: getattr(old, key) for key in ("source", *PROVENANCE, "ai_generated", "tags")}, True)
        _merge(new, info, overwrite=True)
        self.assets.append(new)
        return Outcome("added", name)

    def ingest(self, paths, **given) -> list[Outcome]:
        """Ingest files and folders (searched recursively, hidden ones left out)."""
        files, outcomes = [], []
        for item in paths:
            root = Path(os.path.abspath(os.path.expanduser(item)))
            if root.is_dir():
                def unlisted(error: OSError):       # os.walk would skip the folder without a word
                    outcomes.append(Outcome("rejected", str(error.filename or root), reason=str(error)))

                for folder, subfolders, names in os.walk(root, onerror=unlisted):
                    subfolders[:] = sorted(d for d in subfolders if not d.startswith("."))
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
                found.append(replace(entry, **here))
        return found
