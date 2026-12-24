"""Two-pass loudness normalization; the picture is copied untouched."""
from __future__ import annotations

import json
import subprocess

from shorts.fixes import fix
from vlogkit.media import run


@fix("audio.normalize", summary="Normalize loudness and true peak", addresses=("audio.loudness", "audio.true_peak"),
     order=80)
def normalize(media, out):
    if media.audio is None:
        return False
    target = media.spec.get("audio.loudness", "target_lufs", -14.0)
    peak = media.spec.get("audio.true_peak", "max_dbtp", -1.0) - 0.5      # room for the AAC encode
    settings = f"loudnorm=I={target}:TP={peak}:LRA=11"
    first = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-nostdin", "-i", str(media.path), "-map", "0:a:0",
         "-af", settings + ":print_format=json", "-f", "null", "-"],
        capture_output=True, encoding="utf-8", errors="replace",
    )
    if first.returncode != 0:
        return False
    found = json.loads(first.stderr[first.stderr.rindex("{"):first.stderr.rindex("}") + 1])
    if found["input_i"] == "-inf":
        return False                     # silence cannot be raised
    measured = (f":measured_I={found['input_i']}:measured_TP={found['input_tp']}:measured_LRA={found['input_lra']}"
                f":measured_thresh={found['input_thresh']}:offset={found['target_offset']}:linear=true")
    run(["-i", str(media.path), "-map", "0:v?", "-map", "0:a:0", "-c:v", "copy", "-af", settings + measured,
         "-ar", "48000", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out)])
    return True
