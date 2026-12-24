"""ffmpeg/ffprobe helpers plus pure-Python WAV assembly (so voice timing is exact)."""
from __future__ import annotations

import array
import json
import math
import os
import secrets
import shutil
import subprocess
import sys
import wave
from contextlib import contextmanager
from pathlib import Path

# Loudness that TikTok, Reels and Shorts all normalize toward, so the upload is not turned down.
LOUDNORM = "loudnorm=I=-14:TP=-1.5:LRA=11"
UPSCALE = 1.5   # Muse renders 720p; phones and the vertical platforms want 1080 wide


def need_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            raise SystemExit(f"\nSetup problem: `{tool}` was not found on PATH. Install ffmpeg (https://ffmpeg.org).\n")


def run(args: list[str], cwd: Path | None = None) -> None:
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr.strip()[-800:]}")


@contextmanager
def whole_file(dest: Path):
    """A temporary name to write a video under. It becomes `dest` only once it is all written, so a step that
    is stopped or fails leaves no half video there, and a video that was there stays as it was."""
    dest = Path(dest)
    # The leading dot and ".partial" keep it out of every list of a run's videos.
    part = dest.with_name(f".{dest.stem}.{secrets.token_hex(3)}.partial{dest.suffix}")
    try:
        yield part
    except BaseException:
        _discard(part)
        raise
    try:
        os.replace(part, dest)
    except PermissionError:
        # Windows will not rename over a file that something has open, such as a player or the studio page.
        # Writing into it is usually still allowed and, with the new video complete, takes only a moment.
        try:
            shutil.copy2(part, dest)
        except OSError as err:
            raise SystemExit(f"\nCould not write {dest.name} ({err.strerror}). Close whatever has it open and run the "
                             f"step again. The new video is complete and kept beside it as {part.name}.\n") from None
        _discard(part)


def _discard(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:              # still held open: a leftover hidden file must not hide what went wrong
        pass


def probe(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    info = json.loads(out)
    video = next((s for s in info["streams"] if s["codec_type"] == "video"), {})
    return {
        "duration": float(info["format"].get("duration", 0.0)),
        "width": video.get("width"),
        "height": video.get("height"),
        "has_audio": any(s["codec_type"] == "audio" for s in info["streams"]),
    }


# --------------------------------------------------------------------------- inputs
def prepare_face(src: Path, dst: Path, max_px: int = 1024) -> Path:
    """Re-encode the face photo as a modest JPEG (smaller request, EXIF rotation applied)."""
    run(["-i", str(src), "-vf", f"scale='min({max_px},iw)':-2", "-frames:v", "1", "-q:v", "2", str(dst)])
    return dst


# The voice model pads each line with up to half a second of near-silence at both ends. Trimming it
# makes a line start the moment its first sound is heard and makes every scripted pause its true
# length. A little of the tail is kept and faded, so a word's natural decay is not chopped.
# The tail threshold is lower than the lead's because words end in quiet consonants ("it", "this").
_TRIM_EDGE = "silenceremove=start_periods=1:start_duration=0:start_threshold={level}dB:start_silence={keep}"
TRIM_SILENCE = (
    f"{_TRIM_EDGE.format(level=-45, keep=0.03)},afade=t=in:d=0.008,areverse,"
    f"{_TRIM_EDGE.format(level=-50, keep=0.12)},afade=t=in:d=0.08,areverse"
)


def normalize_wav(src: Path, dst: Path, rate: int = 44100, trim: bool = False) -> Path:
    filters = ["-af", TRIM_SILENCE] if trim else []
    run(["-i", str(src), *filters, "-ar", str(rate), "-ac", "1", "-c:a", "pcm_s16le", str(dst)])
    return dst


def extract_audio(src: Path, dst: Path, rate: int = 16000) -> Path:
    """Mono speech-rate WAV of a clip's own audio, for speech-to-text."""
    run(["-i", str(src), "-vn", "-ar", str(rate), "-ac", "1", "-c:a", "pcm_s16le", str(dst)])
    return dst


def sound_levels(path: Path, hop: float = 0.01) -> tuple[float, list[float]]:
    """Speech-band loudness of an audio file in dBFS, one value every `hop` seconds."""
    rate = 8000
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path), "-vn",
         "-af", "highpass=f=200,lowpass=f=3600", "-ar", str(rate), "-ac", "1", "-f", "s16le", "-"],
        capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr.decode(errors='replace').strip()[-400:]}")
    samples = array.array("h")
    samples.frombytes(result.stdout[: len(result.stdout) // 2 * 2])
    if sys.byteorder == "big":
        samples.byteswap()
    size = int(rate * hop)
    levels = []
    for i in range(0, len(samples) - size + 1, size):
        power = sum(x * x for x in samples[i:i + size]) / size
        levels.append(10 * math.log10(max(power, 1e-6) / 32768 ** 2))
    return hop, levels


def to_mp3(src: Path, dst: Path) -> Path:
    run(["-i", str(src), "-c:a", "libmp3lame", "-b:a", "96k", str(dst)])
    return dst


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / w.getframerate()


def layout(durations: list[float], pauses: list[float], lead_in: float) -> list[tuple[float, float]]:
    """Start/end seconds of each spoken line on the master track."""
    spans, t = [], lead_in
    for dur, pause in zip(durations, pauses):
        spans.append((t, t + dur))
        t += dur + pause
    return spans


def assemble_voice(
    clips: list[Path], pauses: list[float], *, lead_in: float, total: float, out: Path
) -> list[tuple[float, float]]:
    """Concatenate line WAVs with exact silences into one master track padded to `total` seconds."""
    with wave.open(str(clips[0]), "rb") as first:
        params = first.getparams()
    rate, width, channels = params.framerate, params.sampwidth, params.nchannels

    def silence(seconds: float) -> bytes:
        return b"\x00" * (int(round(seconds * rate)) * width * channels)

    chunks = [silence(lead_in)]
    durations: list[float] = []
    for clip in clips:
        with wave.open(str(clip), "rb") as w:
            if (w.getframerate(), w.getsampwidth(), w.getnchannels()) != (rate, width, channels):
                raise ValueError(f"{clip.name} has a different audio format; re-run the voice step")
            frames = w.readframes(w.getnframes())
            durations.append(w.getnframes() / rate)
        chunks.append(frames)
        chunks.append(silence(pauses[len(durations) - 1]))
    spans = layout(durations, pauses, lead_in)
    used = lead_in + sum(durations) + sum(pauses[: len(durations)])
    if used < total:
        chunks.append(silence(total - used))
    with wave.open(str(out), "wb") as w:
        w.setparams(params)
        w.writeframes(b"".join(chunks))
    return spans


def trim_pad_audio(src: Path, dst: Path, seconds: float) -> Path:
    """Exactly `seconds` long: cut if longer, pad with silence if shorter."""
    run(["-i", str(src), "-af", f"apad=whole_dur={seconds}", "-t", str(seconds), "-c:a", "pcm_s16le", str(dst)])
    return dst


# --------------------------------------------------------------------------- mobile layout
def output_size(width: int, height: int, upscale: bool) -> tuple[int, int]:
    """720p in, 1080p out (even dimensions), or unchanged."""
    if not upscale:
        return width, height
    return int(width * UPSCALE) // 2 * 2, int(height * UPSCALE) // 2 * 2


def receipt_layout(width: int, height: int) -> dict:
    """Where the input photo (top) and the live video (bottom) sit in the split screen.

    Sized so both faces, both labels and the caption (which lands on the lower square's chest
    area) stay inside what TikTok, Reels and Shorts leave clear of their own buttons and text.
    """
    side = int(width * 0.593) // 2 * 2
    x = (width - side) // 2 // 2 * 2
    top = int(height * 0.078) // 2 * 2
    bottom = top + side + int(height * 0.016) // 2 * 2
    return {"side": side, "x": x, "top": top, "bottom": bottom, "border": 5}


# --------------------------------------------------------------------------- captions
def _ass_time(t: float) -> str:
    h, rem = divmod(max(t, 0.0), 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def _ass_text(text: str) -> str:
    return text.replace("{", "(").replace("}", ")").replace("\n", "\\N")


def write_ass(
    path: Path,
    *,
    events: list[tuple[float, float, str, str]],
    badge: str | None,
    duration: float,
    width: int,
    height: int,
    badge_from: float = 0.0,
    badge_hide: tuple[float, float] | None = None,
    labels: list[tuple[float, float, int, int, int, str]] | None = None,
) -> Path:
    """Burn-in text for a phone screen, as an ASS subtitle file sized to the output.

    Everything sits inside the platform-safe area: captions in the lower-middle (above the app's
    own caption and buttons, clear of the right-hand button column), the AI badge at top-left
    below the app's header. `events` are (start, end, text, style) with style "cap" or "punch".
    `labels` are (start, end, anchor, x, y, text) tags pinned to a point by a numpad anchor (7 is
    the tag's top-left corner, 1 its bottom-left); the split screen uses them. `badge_hide` is a
    stretch of time when the badge steps aside (the split screen carries its own AI label).
    """
    cap_size, punch_size = round(height * 0.040), round(height * 0.058)
    tag_size, label_size = round(height * 0.021), round(height * 0.024)
    margin_l, margin_r, margin_v = round(width * 0.065), round(width * 0.14), round(height * 0.28)
    lines = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {width}", f"PlayResY: {height}",
        "WrapStyle: 0", "ScaledBorderAndShadow: yes", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
        "Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Cap,Arial,{cap_size},&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,"
        f"{max(3, round(height * 0.0031))},{max(1, round(height * 0.001))},2,{margin_l},{margin_r},{margin_v},1",
        f"Style: Punch,Arial,{punch_size},&H0000E6FF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,1,0,1,"
        f"{max(4, round(height * 0.0042))},{max(1, round(height * 0.0016))},2,{margin_l},{margin_r},{margin_v},1",
        f"Style: Badge,Arial,{tag_size},&H00FFFFFF,&H000000FF,&H00000000,&H70000000,-1,0,0,0,100,100,2,0,3,"
        f"{max(3, round(height * 0.004))},0,7,{round(width * 0.06)},24,{round(height * 0.135)},1",
        f"Style: Tag,Arial,{label_size},&H00FFFFFF,&H000000FF,&H00000000,&H70000000,-1,0,0,0,100,100,2,0,3,"
        f"{max(3, round(height * 0.004))},0,7,0,0,0,1",
        "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for start, end, text, style in events:
        if style == "punch":
            # A quick scale pop, the way phone-first captions land on a beat.
            body = "{\\fscx82\\fscy82\\t(0,110,\\fscx100\\fscy100)}" + _ass_text(text)
            lines.append(f"Dialogue: 2,{_ass_time(start)},{_ass_time(end)},Punch,,0,0,0,,{body}")
        else:
            lines.append(f"Dialogue: 1,{_ass_time(start)},{_ass_time(end)},Cap,,0,0,0,,{_ass_text(text)}")
    for start, end, anchor, x, y, text in labels or []:
        lines.append(
            f"Dialogue: 3,{_ass_time(start)},{_ass_time(end)},Tag,,0,0,0,,"
            f"{{\\an{anchor}\\pos({x},{y})}}{_ass_text(text)}"
        )
    shown = [(badge_from, duration)]
    if badge_hide and badge_hide[0] < duration:
        shown = [(badge_from, badge_hide[0]), (max(badge_from, badge_hide[1]), duration)]
    for start, end in shown if badge else []:
        if end - start > 0.05:
            lines.append(f"Dialogue: 4,{_ass_time(start)},{_ass_time(end)},Badge,,0,0,0,,{_ass_text(badge)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------- outputs
def fitted_voice(src: Path, pieces: list[dict], out: Path, *, duration: float) -> Path:
    """Rebuild a voice track from cuts of `src`, each played at its own speed from its own second.

    `pieces` are {"src_start", "src_end", "tempo", "at"} in seconds (see align.fit_voice). A tempo
    of 1.25 plays a cut 25% faster at the same pitch. Every cut gets short fades, so no edit clicks.
    """
    chains = []
    for i, piece in enumerate(pieces):
        tempo = float(piece["tempo"])
        length = (piece["src_end"] - piece["src_start"]) / tempo
        fade = min(float(piece.get("fade_out", 0.012)), length / 2)
        chains.append(
            f"[s{i}]atrim=start={piece['src_start']:.4f}:end={piece['src_end']:.4f},asetpts=PTS-STARTPTS"
            + (f",atempo={tempo:.5f}" if abs(tempo - 1.0) > 0.005 else "")
            + f",afade=t=in:d=0.005,afade=t=out:st={max(length - fade, 0.0):.4f}:d={fade:.4f}"
            + f",adelay=delays={max(round(piece['at'] * 1000), 0)}:all=1[p{i}]"
        )
    count = len(pieces)
    if not count:
        run(["-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", f"{duration:.3f}", "-c:a", "pcm_s16le", str(out)])
        return out
    # The cuts are mixed onto a silent base that runs from second zero for the whole length. Without
    # it the mix would begin at the first cut, and every phrase would land early by that much.
    graph = (
        f"anullsrc=r=44100:cl=mono,atrim=end={duration:.3f}[base];"
        f"[0:a]asplit={count}" + "".join(f"[s{i}]" for i in range(count)) + ";" + ";".join(chains)
        + ";[base]" + "".join(f"[p{i}]" for i in range(count))
        + f"amix=inputs={count + 1}:normalize=0:dropout_transition=0:duration=first[out]"
    )
    run(["-i", str(src), "-filter_complex", graph, "-map", "[out]", "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le", str(out)])
    return out


# A denoiser run backwards: it keeps what it would have removed, which is the steady background
# (wind, traffic, room tone) without the voice. Measured on real Muse audio, the voice does not come through.
AMBIENCE = "afftdn=nr=40:nf=-40:tn=1:om=n"


def ambience(src: Path, dst: Path) -> Path:
    """The steady background of a clip's sound, without its voice (for measuring; see AMBIENCE)."""
    run(["-i", str(src), "-vn", "-af", AMBIENCE, "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(dst)])
    return dst


def _spoken(windows: list[tuple[float, float]], attack: float = 0.06, release: float = 0.25) -> str:
    """An ffmpeg expression that is 1 while a window is open and 0 otherwise, with soft edges."""
    terms = "+".join(
        f"clip(min((t-({start - attack:.3f}))/{attack},(({end + release:.3f})-t)/{release}),0,1)"
        for start, end in windows
    )
    return f"clip({terms},0,1)"


def finalize(
    *,
    workdir: Path,
    video: str,
    out: str,
    audio: str | None = None,
    ass: str | None = None,
    upscale: bool = True,
    receipt: dict | None = None,
    comment: str | None = None,
    bed: dict | None = None,
) -> Path:
    """Phone-ready master, built inside `workdir` with relative names (avoids Windows drive-letter
    filter quoting).

    audio=None keeps the render's own audio; otherwise `audio` replaces it (padded to video length).
    bed={"windows": [(start, end), ...], "duck_db": dB, "voice_db": dB, "ambience_db": dB or None}
    keeps the render's own sound under `audio`. During each window (while a line is spoken) it is
    turned down by `duck_db`, so the render's own voice is not heard twice, and its steady
    background alone is brought up by `ambience_db` in its place, so the room does not go dead
    under the voice. `audio` is raised or lowered by `voice_db`.
    receipt={"image": name, "start": s, "end": s} cuts, between those seconds, to a split screen:
    the input photo above, the live video below.
    """
    info = probe(workdir / video)
    width, height = output_size(info["width"], info["height"], upscale)
    inputs = ["-i", video]
    if audio:
        inputs += ["-i", audio]
    chain = f"[0:v]scale={width}:{height}:flags=lanczos,unsharp=5:5:0.45:5:5:0.0" if upscale else "[0:v]null"
    if receipt:
        inputs += ["-loop", "1", "-framerate", "24", "-i", receipt["image"]]
        image_index = 2 if audio else 1
        box = receipt_layout(width, height)
        side, edge = box["side"], box["border"]
        frame = f"pad={side + 2 * edge}:{side + 2 * edge}:{edge}:{edge}:color=white"
        graph = (
            f"{chain},split=3[full][live_src][bg_src];"
            f"[bg_src]scale=iw/12:-2,gblur=sigma=3,scale={width}:{height}:flags=bilinear,"
            f"lutyuv=y=val*0.3,setsar=1[bg];"
            f"[live_src]crop=iw:iw:0:ih*0.07,scale={side}:{side}:flags=lanczos,{frame}[live];"
            f"[{image_index}:v]crop='min(iw,ih)':'min(iw,ih)':'(iw-min(iw,ih))/2':0,"
            f"scale={side}:{side}:flags=lanczos,setsar=1,{frame}[photo];"
            f"[bg][photo]overlay={box['x'] - edge}:{box['top'] - edge}[with_photo];"
            f"[with_photo][live]overlay={box['x'] - edge}:{box['bottom'] - edge}[split];"
            f"[full][split]overlay=0:0:enable='between(t,{receipt['start']:.2f},{receipt['end']:.2f})'[picture]"
        )
    else:
        graph = f"{chain}[picture]"
    graph += f";[picture]ass={ass}[v]" if ass else ";[picture]null[v]"
    if audio and bed and info["has_audio"]:
        windows = bed.get("windows") or []
        keep = 10 ** (-float(bed.get("duck_db", 20.0)) / 20)
        under = bed.get("ambience_db") if windows else None
        spoken = _spoken(windows) if windows else "0"
        graph += (
            f";[0:a]aformat=sample_fmts=fltp,aresample=48000,asplit=2[own][steady]"
            f";[own]asetnsamples=n=256:p=0,volume=volume='1-{1 - keep:.4f}*{spoken}':eval=frame[bed]"
            f";[1:a]aformat=sample_fmts=fltp,aresample=48000,volume={float(bed.get('voice_db', 0.0)):.2f}dB,apad[voice]"
        )
        if under is not None:
            graph += (
                f";[steady]{AMBIENCE},asetnsamples=n=256:p=0,"
                f"volume=volume='{10 ** (float(under) / 20) * (1 - keep):.4f}*{spoken}':eval=frame[room]"
                f";[bed][room][voice]amix=inputs=3"
            )
        else:
            graph += ";[steady]anullsink;[bed][voice]amix=inputs=2"
        graph += f":normalize=0:duration=first:dropout_transition=0,{LOUDNORM},aresample=48000[a]"
    elif audio:
        graph += f";[1:a]apad,{LOUDNORM},aresample=48000[a]"
    elif info["has_audio"]:
        graph += f";[0:a]{LOUDNORM},aresample=48000[a]"
    args = [
        *inputs, "-filter_complex", graph, "-map", "[v]",
        "-c:v", "libx264", "-preset", os.environ.get("VLOG_X264_PRESET", "slow"), "-crf", "16",
        "-profile:v", "high", "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
    ]
    if audio or info["has_audio"]:
        args += ["-map", "[a]", "-c:a", "aac", "-b:a", "192k", "-ac", "2"]
    if comment:
        args += ["-metadata", f"comment={comment}", "-metadata", f"description={comment}"]
    args += ["-t", f"{info['duration']:.3f}", "-movflags", "+faststart"]
    with whole_file(workdir / out) as part:
        run([*args, part.name], cwd=workdir)
    return workdir / out


def extract_frames(video: Path, times: list[float], outdir: Path, max_width: int = 540) -> list[tuple[float, Path]]:
    outdir.mkdir(parents=True, exist_ok=True)
    length = probe(video)["duration"]
    frames = []
    for index, t in enumerate(times, 1):
        t = min(max(t, 0.0), max(length - 0.1, 0.0))
        dest = outdir / f"frame_{index:02d}_{t:05.1f}s.jpg"
        run(["-ss", f"{t:.2f}", "-i", str(video), "-frames:v", "1", "-vf", f"scale={max_width}:-2", "-q:v", "3", str(dest)])
        frames.append((t, dest))
    return frames
