"""A local stand-in for OpenRouter (chat + video) and Cartesia, so the whole pipeline runs for free.

It records every request so tests can assert on what would have been sent (and billed).
"""
from __future__ import annotations

import io
import json
import math
import struct
import sys
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vlogkit import playbook as pb  # noqa: E402

OR_KEY, CARTESIA_KEY = "sk-or-test-DO-NOT-LEAK", "sk_car_test_DO_NOT_LEAK"


def make_wav(seconds: float, rate: int = 44100) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = int(seconds * rate)
        w.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * 220 * i / rate))) for i in range(frames)))
    return buf.getvalue()


class State:
    def __init__(self, video_bytes: bytes):
        self.video_bytes = video_bytes
        self.video_for = None                     # optional: seconds -> a clip of that length
        self.chat: list[str] = []
        self.chat_had_image: dict[str, bool] = {}
        self.video_payloads: list[dict] = []
        self.tts: list[dict] = []
        self.stt: list[dict] = []
        self.polls: dict[str, int] = {}
        self.bloat = True
        self.reject_audio = False
        self.refuse_credits = False   # True: video jobs are refused with 402 before anything is bought
        self.lose_reply = False       # True: a video job is taken and the connection closed without an answer
        self.price = "0.08"       # $ per second: what the model list quotes and what a finished job is billed
        self.video_pace = 1.0     # above 1: the video speaks the lines faster than the voice track
        self.bad_auth: list[str] = []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # silence
        pass

    @property
    def st(self) -> State:
        return self.server.state

    def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj) -> None:
        self._send(code, json.dumps(obj).encode())

    def _check_auth(self, expected: str) -> bool:
        if self.headers.get("Authorization") != f"Bearer {expected}":
            self.st.bad_auth.append(self.path)
            self._json(401, {"error": {"message": "bad key"}})
            return False
        return True

    def _seconds(self, job: str) -> int:
        """The length that was asked for when this job was submitted (0 for a job this server never took)."""
        number = job.removeprefix("job")
        if not (number.isdigit() and 0 < int(number) <= len(self.st.video_payloads)):
            return 0
        return self.st.video_payloads[int(number) - 1].get("duration") or 0

    def _body(self) -> dict:
        return json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    # ------------------------------------------------------------------ GET
    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/v1/videos/models":
            return self._json(200, {"data": [{"id": "meta/muse-video-2", "pricing_skus": {"video_output_seconds_720p": self.st.price}}]})
        if path == "/voices":
            if not self._check_auth(CARTESIA_KEY):
                return
            return self._json(200, {"data": [{"id": "voice-joe-123", "name": "Joe", "is_owner": True}], "has_more": False})
        if path.startswith("/api/v1/videos/") and path.endswith("/content"):
            if not self._check_auth(OR_KEY):
                return
            asked = self._seconds(path.split("/")[-2])
            clip = self.st.video_for(asked) if self.st.video_for and asked else self.st.video_bytes
            return self._send(200, clip, "video/mp4")
        if path.startswith("/api/v1/videos/"):
            if not self._check_auth(OR_KEY):
                return
            job = path.rsplit("/", 1)[1]
            self.st.polls[job] = self.st.polls.get(job, 0) + 1
            if self.st.polls[job] < 3:
                return self._json(200, {"id": job, "status": "in_progress"})
            return self._json(200, {
                "id": job, "status": "completed", "usage": {"cost": round(self._seconds(job) * float(self.st.price), 2)},
                "unsigned_urls": [f"{self.base}/api/v1/videos/{job}/content?index=0"],
            })
        self._json(404, {"error": {"message": f"no route {path}"}})

    # ------------------------------------------------------------------ POST
    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/api/v1/chat/completions":
            return self._chat()
        if path == "/api/v1/videos":
            return self._video()
        if path == "/tts/bytes":
            return self._tts()
        if path == "/stt":
            return self._stt()
        self._json(404, {"error": {"message": f"no route {path}"}})

    def _chat(self):
        if not self._check_auth(OR_KEY):
            return
        body = self._body()
        name = body["response_format"]["json_schema"]["name"]
        self.st.chat.append(name)
        user = body["messages"][1]["content"]
        self.st.chat_had_image[name] = any(part.get("type") == "image_url" for part in user)
        if name == "plan":
            plan = pb.sample_plan()
            if self.st.bloat:
                plan["lines"][1]["text"] += " " + "and honestly it is just lovely out here " * 4
                self.st.bloat = False
            out = plan
        elif name == "trim":
            out = {"lines": pb.sample_plan()["lines"], "rationale": "cut the fluff"}
        elif name == "direct":
            out = {
                "video_prompt": "MOCK DIRECTED PROMPT with @Image1",
                "frame_checks": [{"t": 2.0, "expect": "calm opening"}, {"t": 14.0, "expect": "deadpan"},
                                 {"t": 20.0, "expect": "night with snow"}, {"t": 29.0, "expect": "empty void"}],
            }
        elif name == "video_looks":
            out = {
                "findings": [{"defect": "teeth", "severity": "minor", "frame": 3,
                              "what": "MOCK finding, not a real review: teeth blur together"}],
                "summary": "MOCK review from the stand-in server, not a real model.",
            }
        else:
            out = {"scores": {"opening_realism": 8, "reveal_clarity": 7, "identity_consistency": 9, "framing": 8},
                   "verdict": "solid", "problems": ["reveal a bit slow"], "prompt_fixes": ["start the scan earlier"],
                   "revised_video_prompt": "REVISED MOCK PROMPT"}
        self._json(200, {"choices": [{"message": {"content": json.dumps(out)}}]})

    def _video(self):
        if not self._check_auth(OR_KEY):
            return
        payload = self._body()
        has_audio = any(r.get("type") == "audio_url" for r in payload.get("input_references", []))
        if has_audio and self.st.reject_audio:
            return self._json(400, {"error": {"message": "input_references: audio reference is not supported"}})
        if self.st.refuse_credits:
            return self._json(402, {"error": {"code": 402, "message": "This request's maximum cost exceeds your available credits."}})
        self.st.video_payloads.append(payload)
        if self.st.lose_reply:
            self.close_connection = True
            return
        job = f"job{len(self.st.video_payloads)}"
        self._json(202, {"id": job, "polling_url": f"{self.base}/api/v1/videos/{job}", "status": "pending"})

    def _tts(self):
        if not self._check_auth(CARTESIA_KEY):
            return
        if not self.headers.get("Cartesia-Version"):
            return self._json(400, {"error_code": "missing_version", "message": "Cartesia-Version required"})
        body = self._body()
        self.st.tts.append(body)
        speed = float(body.get("generation_config", {}).get("speed", 1.0))
        seconds = (0.25 + 0.33 * len(body["transcript"].split())) / speed
        self._send(200, make_wav(seconds), "audio/wav")


    def _stt(self):
        """Speech-to-text stand-in: 'hears' the house script at a steady pace, with word timestamps."""
        if not self._check_auth(CARTESIA_KEY):
            return
        if not self.headers.get("Cartesia-Version"):
            return self._json(400, {"error_code": "missing_version", "message": "Cartesia-Version required"})
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.st.stt.append({
            "multipart": "multipart/form-data" in self.headers.get("Content-Type", ""),
            "word_timestamps": b"timestamp_granularities" in raw and b"word" in raw,
            "model": b"ink-whisper" in raw,
            "has_wav": b"RIFF" in raw,
            "of_video": b"stt_video.wav" in raw,
        })
        pace = self.st.video_pace if b"stt_video.wav" in raw else 1.0
        words, t = [], 0.4
        for line in pb.sample_plan()["lines"]:
            for word in pb.spoken_text(line["text"]).split():
                words.append({"word": word, "start": round(t, 3), "end": round(t + 0.25 / pace, 3)})
                t += 0.33 / pace
            t += 0.4
        self._json(200, {"type": "transcript", "text": " ".join(w["word"] for w in words), "words": words})


def start(video_bytes: bytes) -> tuple[ThreadingHTTPServer, State, str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.state = State(video_bytes)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.state, f"http://127.0.0.1:{server.server_address[1]}"
