"""The tiny local models the pipeline may use: downloaded once from their publisher, checked against a pinned
SHA-256, cached in ~/.cache/shorts-models (or $SHORTS_MODELS). Only licenses that allow commercial use. One
exception: the small text files of a model in FOLDERS (config.json, tokenizer.json, vocabulary.txt) are checked
against their git blob id, a SHA-1, which is what the publisher lists for them.

    path = models.fetch("yunet")            # downloads on first use; raises ModelUnavailable if it cannot
    if models.have("yunet"): ...            # never downloads

A check that needs a model catches ModelUnavailable and returns `skipped(...)`, never a pass. Tests never
download: they replace `fetch`, or set SHORTS_MODELS to a folder of their own. Choices: docs/research/models.md.

A model made of several files that must sit in one directory is in FOLDERS, pinned to one commit of its
repository; fetch_folder() downloads and verifies each file and returns the directory.
"""
from __future__ import annotations

import hashlib
import http.client
import os
import shutil
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from shorts.assets import sha256


@dataclass(frozen=True)
class Model:
    name: str
    url: str
    sha256: str
    bytes: int
    license: str
    does: str
    notes: str = ""
    suffix: str = ".onnx"


_HF = "https://huggingface.co"
CATALOG = {m.name: m for m in (
    Model("silero-vad", "https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx",
          "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31", 2204103, "MIT", "where speech is",
          "16 kHz: feed 64 samples of context + 512 new samples, carry `state` (2,1,128); sr as int64"),
    Model("yunet", f"{_HF}/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
          "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4", 232589, "MIT", "faces",
          "use cv2.FaceDetectorYN"),
    Model("sface", f"{_HF}/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec_int8.onnx",
          "2b0e941e6f16cc048c20aee0c8e31f569118f65d702914540f7bfdc14048d78a", 9896933, "Apache-2.0",
          "whether two faces are the same one", "use cv2.FaceRecognizerSF; only to compare frames of one video"),
    Model("ppocr-det", f"{_HF}/PaddlePaddle/PP-OCRv6_tiny_det_onnx/resolve/main/inference.onnx",
          "193bab7a04fca699a6c82e6abb5b81bdb28177f0abd4062552b04908dafb19f8", 1780590, "Apache-2.0",
          "where text is on screen", "DB detector: threshold the probability map, then contours"),
    Model("ppocr-rec", f"{_HF}/PaddlePaddle/PP-OCRv6_tiny_rec_onnx/resolve/main/inference.onnx",
          "9ef676d6ed3c88256a2d92c640c44f25b0c40947e111b14b8be8f594091563e6", 4462639, "Apache-2.0",
          "what the text says", "CTC over lines 48 px high; the character list is ppocr-rec-chars"),
    Model("ppocr-rec-chars", f"{_HF}/PaddlePaddle/PP-OCRv6_tiny_rec_onnx/resolve/main/inference.yml",
          "66170210bad538e83fff3c4a3867e547d6bf20b50d64b20347c4b913f3034ea1", 55571, "Apache-2.0",
          "the characters ppocr-rec can read", "character_dict, in the order of the model's outputs", ".yml"),
    Model("dnsmos", "https://raw.githubusercontent.com/microsoft/DNS-Challenge/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx",
          "269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd", 1157965, "CC-BY-4.0 (Microsoft)",
          "speech quality score", "input: 144160 samples of 16 kHz speech; outputs sig, bak, ovr"),
    Model("yamnet", f"{_HF}/audiomagic/yamnet-onnx/resolve/main/yamnet.onnx",
          "d3835ffbbd4a1bb3e777f0ca217b5007907f5171dd5d17c4236b95b2af8f908e", 16093355, "Apache-2.0",
          "what is heard: speech, music, noise", "raw 16 kHz mono waveform in; 521 AudioSet classes out"),
)}


@dataclass(frozen=True)
class Folder:
    name: str
    repo: str            # on Hugging Face
    revision: str        # the commit: nothing newer is ever read
    files: tuple         # (file name, digest, bytes); the digest is a SHA-256, or for a small file the git blob
    license: str         # id (SHA-1, 40 characters), which is what the publisher lists for those
    does: str

    @property
    def bytes(self) -> int:
        return sum(size for _, _, size in self.files)


_TOKENIZER = ("tokenizer.json", "15d7bdf9ba25718ca2504eec6a8f02bc55af0a6a", 2128466)
_VOCABULARY = ("vocabulary.txt", "ee695b8d3e3c10d488304e04468efec4ca27554a", 422309)
FOLDERS = {f.name: f for f in (
    Folder("whisper-tiny.en", "Systran/faster-whisper-tiny.en", "0d3d19a32d3338f10357c0889762bd8d64bbdeba",
           (("model.bin", "1a5afae06a4db91c975c9a9d78be5cc110ee4ea022ad57d55492e4550e936b2a", 75537502),
            ("config.json", "4065bb3bed375b176d5465be117d2d202e210434", 2317), _TOKENIZER, _VOCABULARY),
           "MIT", "English speech to words with times"),
    Folder("whisper-base.en", "Systran/faster-whisper-base.en", "3d3d5dee26484f91867d81cb899cfcf72b96be6c",
           (("model.bin", "2a166925539a16005f14ff328359f9b9adb9dc4fb631bb3b227526862e93e2ef", 145216508),
            ("config.json", "594369787efe617005d199b03739ee0ead7e3ab7", 2227), _TOKENIZER, _VOCABULARY),
           "MIT", "the same, more accurate"),
)}


class ModelUnavailable(RuntimeError):
    pass


def folder() -> Path:
    return Path(os.environ.get("SHORTS_MODELS") or Path.home() / ".cache" / "shorts-models")


def path_of(name: str) -> Path:
    return folder() / f"{name}{CATALOG[name].suffix}"


def have(name: str) -> bool:
    return name in CATALOG and path_of(name).is_file()


def _matches(path: Path, digest: str) -> bool:
    if len(digest) == 64:
        return sha256(path) == digest
    blob = hashlib.sha1(b"blob %d\0" % path.stat().st_size)     # how git names a file's content
    blob.update(path.read_bytes())
    return blob.hexdigest() == digest


def _download(name: str, url: str, digest: str, dest: Path, tries: int) -> Path:
    """`dest`, holding exactly the pinned file: the one already there, or a fresh download."""
    if dest.is_file() and _matches(dest, digest):
        return dest
    if os.environ.get("SHORTS_OFFLINE"):
        raise ModelUnavailable(f"the {name} model is not downloaded and SHORTS_OFFLINE is set")
    dest.parent.mkdir(parents=True, exist_ok=True)
    handle, partial = tempfile.mkstemp(dir=dest.parent, suffix=".part")
    os.close(handle)
    try:
        for attempt in range(tries):
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "shorts-models/1.0"})
                with urllib.request.urlopen(request, timeout=60) as response, open(partial, "wb") as out:
                    shutil.copyfileobj(response, out)
                if _matches(Path(partial), digest):        # a body cut short raises nothing: only this tells
                    break
                failure, cause = f"the downloaded {name} model is not the pinned file; not used", None
            except (http.client.HTTPException, OSError) as error:    # URLError and TimeoutError are OSErrors
                failure, cause = f"could not download the {name} model: {error}", error
            if attempt == tries - 1:
                raise ModelUnavailable(failure) from cause
            time.sleep(2 ** (attempt + 1))
        os.replace(partial, dest)
    finally:
        if os.path.exists(partial):
            os.unlink(partial)
    return dest


def fetch(name: str, *, tries: int = 4) -> Path:
    model = CATALOG[name]
    return _download(name, model.url, model.sha256, path_of(name), tries)


def have_folder(name: str) -> bool:
    return name in FOLDERS and all((folder() / name / file).is_file() for file, _, _ in FOLDERS[name].files)


def fetch_folder(name: str, *, tries: int = 4) -> Path:
    """The directory of a model in FOLDERS, every file verified."""
    model = FOLDERS[name]
    for file, digest, _ in model.files:
        _download(name, f"{_HF}/{model.repo}/resolve/{model.revision}/{file}", digest, folder() / name / file, tries)
    return folder() / name
