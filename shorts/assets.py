"""One piece of raw material, as sources bring it in and formats use it."""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

from editkit.footage import IMAGE_EXT, VIDEO_EXT

AUDIO_EXT = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus"}


def kind_of(path: str | Path) -> str | None:
    ext = Path(path).suffix.lower()
    return "video" if ext in VIDEO_EXT else "image" if ext in IMAGE_EXT else "audio" if ext in AUDIO_EXT else None


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class Asset:
    path: str
    kind: str                            # "video", "image" or "audio"
    source: str = "local"                # which source plugin brought it
    license: str = ""                    # as the provider states it; "" when unknown
    credit: str = ""
    url: str = ""                        # where it can be looked up again
    ai_generated: bool | None = None     # None: unknown
    tags: list = field(default_factory=list)
    sha256: str = ""

    def to_dict(self) -> dict:
        return asdict(self)
