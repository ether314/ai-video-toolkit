#!/usr/bin/env python3
"""Test cases for AI videos.

  python vtest.py check clip.mp4            the free checks on one video, saved as a report
  python vtest.py check clip.mp4 --looks    also have Claude review frames (paid, asks first)
  python vtest.py sweep                     test every new video in runs/ and inbox/, keep each as a case
  python vtest.py review clip.mp4 frozen pass "why"
                                            say what one check should have answered
  python vtest.py run                       re-run every case; fails if a check disagrees with a case
  python vtest.py score                     how often each check agreed with your reviews
  python vtest.py prove                     show that every free check catches its planted defect
  python vtest.py samples                   download openly licensed AI videos to try the checks on
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from videotests import cases, checks, looks, measure, samples, synth
from vlogkit.config import Settings
from vlogkit.http import ApiError

MARK = {"pass": "ok  ", "warn": "WARN", "fail": "FAIL", "skip": "  - "}
SHAPE_MARK = dict(MARK, warn="check", fail="WRONG")       # a wrong shape or loudness is not a failure of the video
EXIT_BROKEN, EXIT_FORMAT = 1, 3                           # argparse already uses 2


def show(report: dict) -> None:
    print(f"\n{report['video']}: {checks.summary(report)}")
    yours = {r["id"]: r for r in report.get("flagged", []) if r["by_you"]}
    reviews = (cases.case_for(report["sha256"]) or {}).get("reviews", {})
    for category, label in checks.CATEGORIES.items():
        rows = [r for r in report["results"] if r["category"] == category]
        rows += [dict(r, detail="") for r in yours.values() if r["id"] == "other" and r["category"] == category]
        if category == "looks" and category in report.get("unchecked", []):
            rows = [r for r in rows if r["id"] in reviews or r["id"] == "other"]
        if rows:
            print(f"\n  {label}")
            for r in rows:
                status = reviews[r["id"]]["should_be"] if r["id"] in reviews else r["status"]
                mark = (SHAPE_MARK if category == "format" else MARK)[status]
                said = f"(you) {r['title'] if r['id'] == 'other' else r['detail']}" if r["id"] in reviews else r["detail"]
                print(f"    {mark:5} {r['id']:16} {said}")
    for category in report.get("unchecked", []):
        hint = "  (--looks, paid)" if category == "looks" else ""
        print(f"\n  {checks.CATEGORIES[category]}: NOT CHECKED{hint}")
    if report.get("looks_summary"):
        print(f"\n  Reviewer: {report['looks_summary']}")


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="vtest.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check", help="test one video")
    p.add_argument("video", type=Path)
    p.add_argument("--looks", action="store_true", help="have Claude review sampled frames (paid)")
    p.add_argument("--yes", action="store_true", help="skip the spend confirmation")
    p.add_argument("--fight", action="store_true", help="a multi-shot action clip: judge its cuts with fight-flow")
    p.add_argument("--plan", type=Path, help="fight plan to compare the cuts with")
    p.add_argument("--save", action="store_true", help="keep the result as a test case")
    p.add_argument("--report-only", action="store_true", help="exit 0 whatever the verdict; errors still exit 1")
    p.epilog = "exit status: 1 broken (or an error), 3 not broken but wrong format, 0 otherwise"
    sub.add_parser("sweep", help="test new videos and keep them as cases")
    p = sub.add_parser("review", help="correct one check's answer")
    p.add_argument("video", type=Path)
    p.add_argument("check")
    p.add_argument("should_be", choices=cases.STATUSES)
    p.add_argument("note", nargs="?", default="")
    sub.add_parser("run", help="re-run every case")
    sub.add_parser("score", help="agreement with your reviews")
    sub.add_parser("prove", help="run the checks on clips with planted defects")
    sub.add_parser("samples", help="download openly licensed sample videos")
    return ap


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parser().parse_args(argv)
    try:
        if args.cmd == "check":
            overrides = {"profile": "fight", "single_take": False, "loop": False} if args.fight else {}
            if args.plan:
                overrides["fight_plan"] = str(args.plan.resolve())
            report = cases.run_tests(args.video, overrides)
            if args.looks:
                from vlogkit.pipeline import confirm
                reference = report["spec"].get("reference")
                duration = report["info"]["duration"]
                confirm(args.yes, f"Claude review of {len(looks.frame_times(duration))} frames: about "
                                  f"${looks.estimate_usd(duration, reference=bool(reference)):.2f}.")
                found, summary = looks.judge(
                    Settings.from_env(), args.video, duration=duration,
                    reference=cases.resolve(reference) if reference else None,
                    intended=report["spec"].get("intended", ""), known_defects=report["spec"].get("known_defects"),
                )
                report = cases.add_looks(report, found, summary)
            show(report)
            if args.save:
                print(f"\nKept as case {cases.save_case(report)['id']}.")
            if args.report_only:
                return 0
            if report["verdict"] == checks.FAIL:
                return EXIT_BROKEN
            return EXIT_FORMAT if report["format_verdict"] == checks.FAIL else 0
        if args.cmd == "sweep":
            added = cases.sweep()
            print(f"{len(added)} new case(s).")
        elif args.cmd == "review":
            report = cases.load_report(args.video) or cases.run_tests(args.video)
            case = cases.review(report, args.check, args.should_be, args.note)
            print(f"Saved in case {case['id']}.")
        elif args.cmd == "run":
            outcomes = [cases.rerun_case(case) for case in cases.load_cases()]
            if not outcomes:
                print("No cases yet. `python vtest.py sweep` makes them from your videos.")
            for outcome in outcomes:
                print(f"{outcome['state']:8} {outcome['case']}")
                for check_id, wanted, got in outcome["mismatches"]:
                    print(f"           {check_id}: should be {wanted}, got {got}")
            if any(o["state"] == "missing" for o in outcomes):
                print("A missing case has no video on this computer. `python vtest.py samples` fetches the sample ones.")
            return 1 if any(o["state"] == "changed" for o in outcomes) else 0
        elif args.cmd == "score":
            rows = cases.score()
            if not rows:
                print("Nothing reviewed yet.")
            for row in rows:
                print(f"{row['check']:18} agreed {row['agreed']}/{row['reviewed']}  "
                      f"false alarms {row['false_alarms']}  missed {row['missed']}")
        elif args.cmd == "prove":
            wrong = 0
            with tempfile.TemporaryDirectory() as tmp:
                for name in synth.NAMES:
                    target = synth.target(name)
                    clip = synth.make(name, Path(tmp))
                    found = {r["id"]: r["status"] for r in checks.run_free(measure.measure(clip), synth.spec(name))}
                    bad = sorted(k for k, v in found.items() if v in ("warn", "fail"))
                    ok = (not bad) if target is None else target in bad
                    wrong += not ok
                    print(f"{'ok  ' if ok else 'FAIL'} {name:12} flagged: {', '.join(bad) or 'nothing'}")
            return 1 if wrong else 0
        elif args.cmd == "samples":
            return samples.download(print)
    except (measure.MeasureError, ApiError, ValueError, OSError) as err:
        print(err, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
