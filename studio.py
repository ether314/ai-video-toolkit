#!/usr/bin/env python3
"""A page on this computer that shows each video moving from trend to tested cut.

  python studio.py              open http://127.0.0.1:8787
  python studio.py --demo       try every step against a local stand-in: no keys, no spend

Free steps start from the page. A paid step shows its price first and needs a second click.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def start_demo(folder: Path):
    """Point everything at a scratch folder and a stand-in for the paid services. Must run before
    the toolkit is imported, so that your runs, cases and keys are never touched."""
    os.environ.update(
        VLOG_TEST_MODE="1", VLOG_RUNS_DIR=str(folder / "runs"), TRENDS_DATA_DIR=str(folder / "trends"),
        VTEST_CASES_DIR=str(folder / "testcases"), VTEST_REPORTS_DIR=str(folder / "reports"),
        VTEST_INBOX_DIR=str(folder / "inbox"), STUDIO_UPLOADS_DIR=str(folder / "uploads"),
        VLOG_ENV_FILE=str(folder / "no.env"), VLOG_POLL_INTERVAL="1", VLOG_X264_PRESET="ultrafast",
        ASSETS_DIR=str(folder / "library"), STUDIO_LOGS_DIR=str(folder / "logs"),
    )
    os.environ.pop("CARTESIA_VOICE_ID", None)
    sys.path.insert(0, str(ROOT / "tests"))
    import mock_server

    def test_clip(seconds: int) -> bytes:
        seconds = max(1, min(int(seconds), 30))
        clip = folder / f"render{seconds}.mp4"
        if not clip.is_file():
            _ffmpeg("-f", "lavfi", "-i", f"testsrc2=size=720x1280:rate=24:duration={seconds}",
                    "-f", "lavfi", "-i", f"sine=frequency=330:sample_rate=48000:duration={seconds}",
                    "-af", "volume=2.5", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", str(clip))
        return clip.read_bytes()

    server, state, base = mock_server.start(test_clip(30))
    state.bloat = False
    state.video_for = test_clip
    os.environ.update(
        OPENROUTER_API_ORIGIN=base, CARTESIA_API_ORIGIN=base,
        OPENROUTER_API_KEY=mock_server.OR_KEY, CARTESIA_API_KEY=mock_server.CARTESIA_KEY,
    )
    uploads = folder / "uploads"
    uploads.mkdir(exist_ok=True)
    face = uploads / "synthetic-test-card.png"
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=512x512:rate=1", "-frames:v", "1", str(face))
    subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "vlog.py"), "plan", "--sample", f"--face={face}"],
                   cwd=ROOT, check=True, stdout=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
    return server


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="studio.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--demo", action="store_true", help="use a stand-in for the paid services and a scratch folder")
    ap.add_argument("--no-browser", action="store_true", help="do not open the page")
    args = ap.parse_args(argv)

    scratch = mock = None
    if args.demo:
        forgiving = {"ignore_cleanup_errors": True} if sys.version_info >= (3, 10) else {}    # Python 3.9 lacks it
        scratch = tempfile.TemporaryDirectory(prefix="studio-demo-", **forgiving)
        print("Preparing the demo...", flush=True)
        mock = start_demo(Path(scratch.name))
    from webui.server import App, serve

    try:
        server = serve(App(demo=args.demo), args.port)
    except OSError as err:
        print(f"Could not use port {args.port} ({err.strerror}). Try --port {args.port + 1}.", file=sys.stderr)
        return 1
    address = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Studio: {address}" + ("   (DEMO: nothing is real or billed)" if args.demo else ""))
    print("Only this computer can reach it. Press Ctrl+C to stop.", flush=True)
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. A paid render that was still running can be collected from the page next time.")
    finally:
        server.server_close()
        if mock:
            mock.shutdown()
        if scratch:
            scratch.cleanup()
    return 0


if __name__ == "__main__":
    sys.exit(main())
