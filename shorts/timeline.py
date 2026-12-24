"""The plan of one video: what formats produce and the renderer draws. Plain data that saves as JSON.

    timeline = Timeline(clips=[Clip("a.jpg", start=0, duration=2.5, motion="zoom_in")],
                        texts=[Text("WAIT FOR IT", start=0, duration=1.5, role="hook")],
                        tracks=[Track("song.wav", role="music", gain_db=-6)])
    problems = timeline.validate()         # [] when it can be drawn
    timeline.save(path) / Timeline.load(path)

Times are seconds in the finished video. Clips follow each other without gaps.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

FITS = ("cover", "contain", "blur")          # fill and crop, letterbox, or a blurred copy behind
MOTIONS = ("none", "zoom_in", "zoom_out", "pan_left", "pan_right", "pan_up", "pan_down")
TRANSITIONS = ("cut", "fade", "flash", "slide", "wipe", "zoom")
ROLES = ("hook", "caption", "label", "title", "cta")
POSITIONS = ("top", "upper", "center", "lower", "bottom")
TRACKS = ("music", "voice", "sfx", "source")
_SLACK = 0.02


@dataclass
class Clip:
    src: str                        # a video or still picture
    start: float
    duration: float
    source_in: float = 0.0          # where in the source to begin
    speed: float = 1.0
    fit: str = "cover"
    focus: tuple = (0.5, 0.5)       # the part of the source a crop keeps, 0..1 across and down
    motion: str = "none"
    transition: str = "cut"         # how this clip comes in
    region: tuple = (0.0, 0.0, 1.0, 1.0)     # x, y, width, height in the frame, for split screens


@dataclass
class Text:
    text: str
    start: float
    duration: float
    role: str = "caption"
    position: str = "lower"
    style: str = "default"
    words: list = field(default_factory=list)     # [word, start, end] for word-by-word captions


@dataclass
class Track:
    src: str
    role: str = "music"
    start: float = 0.0
    duration: float | None = None
    source_in: float = 0.0
    gain_db: float = 0.0
    duck: bool = False              # turn down while a "voice" track is speaking


@dataclass
class Timeline:
    clips: list
    texts: list = field(default_factory=list)
    tracks: list = field(default_factory=list)
    width: int = 1080
    height: int = 1920
    fps: int = 30
    meta: dict = field(default_factory=dict)      # format, theme, title, caption, hashtags, ai_generated, credits

    @property
    def duration(self) -> float:
        return max((c.start + c.duration for c in self.clips), default=0.0)

    def validate(self, *, files: bool = True) -> list[str]:
        problems = []
        if not self.clips:
            problems.append("no clips")
        full = sorted((c for c in self.clips if tuple(c.region) == (0.0, 0.0, 1.0, 1.0)), key=lambda c: c.start)
        end = 0.0
        for c in full:
            if abs(c.start - end) > _SLACK:
                problems.append(f"gap or overlap at {end:.2f}s")
            end = c.start + c.duration
        for i, c in enumerate(self.clips):
            if c.duration <= 0 or c.start < 0 or c.speed <= 0 or c.source_in < 0:
                problems.append(f"clip {i}: bad timing")
            if c.fit not in FITS or c.motion not in MOTIONS or c.transition not in TRANSITIONS:
                problems.append(f"clip {i}: unknown fit, motion or transition")
            if files and not Path(c.src).is_file():
                problems.append(f"clip {i}: missing file {c.src}")
        for i, t in enumerate(self.texts):
            if not t.text.strip() or t.duration <= 0 or t.start < 0 or t.start + t.duration > self.duration + _SLACK:
                problems.append(f"text {i}: empty or outside the video")
            if t.role not in ROLES or t.position not in POSITIONS:
                problems.append(f"text {i}: unknown role or position")
        for i, a in enumerate(self.tracks):
            if a.role not in TRACKS or a.start < 0:
                problems.append(f"track {i}: unknown role or bad start")
            if files and not Path(a.src).is_file():
                problems.append(f"track {i}: missing file {a.src}")
        return problems

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Timeline":
        rest = {k: v for k, v in data.items() if k not in ("clips", "texts", "tracks")}
        clips = [Clip(**{**c, "focus": tuple(c.get("focus", (0.5, 0.5))),
                         "region": tuple(c.get("region", (0.0, 0.0, 1.0, 1.0)))}) for c in data.get("clips", [])]
        return cls(clips=clips, texts=[Text(**t) for t in data.get("texts", [])],
                   tracks=[Track(**t) for t in data.get("tracks", [])], **rest)

    def save(self, path: Path) -> Path:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")
        return Path(path)

    @classmethod
    def load(cls, path: Path) -> "Timeline":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
