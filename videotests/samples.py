"""Openly licensed AI-generated videos to try the checks on. They are downloaded on request, checked
against a recorded SHA-256, and never committed. See samples.json for who made each and its license."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

from . import cases

MANIFEST = Path(__file__).with_name("samples.json")
USER_AGENT = "ai-video-toolkit-samples/1.0"
MAX_BYTES = 40_000_000


def listing() -> list[dict]:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))["videos"]


def folder() -> Path:
    return cases.inbox_dir()


def download(say=print) -> int:
    failures = 0
    folder().mkdir(parents=True, exist_ok=True)
    for item in listing():
        dest = folder() / item["file"]
        if dest.is_file() and cases.file_hash(dest) == item["sha256"]:
            say(f"have  {item['file']}")
            continue
        temp = dest.with_name(dest.name + ".part")
        try:
            request = urllib.request.Request(item["url"], headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=120) as reply:
                body = reply.read(MAX_BYTES + 1)
            if len(body) > MAX_BYTES:
                raise OSError("file is larger than expected")
            temp.write_bytes(body)
            if cases.file_hash(temp) != item["sha256"]:
                raise OSError("the file is not the one that was reviewed (checksum differs)")
            temp.replace(dest)
            say(f"got   {item['file']}  ({item['license']}, {item['credit']})")
        except (OSError, urllib.error.URLError) as err:
            temp.unlink(missing_ok=True)
            failures += 1
            say(f"skip  {item['file']}: {err}")
    return 1 if failures else 0
