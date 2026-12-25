"""The Python tests, several at once: python3 tests/parallel.py [-j N] [-v]

Runs what `python3 -m unittest discover -s tests` runs, in separate processes. A test class stays in one
process, so its setUpClass runs once; the classes in SPLIT set up cheaply and have slow tests, so their tests
go out one at a time. The run fails when any process fails, or when the processes together did not run every
test that discovery found. Tests whose setUpClass or setUpModule raised SkipTest are the exception: they are
counted apart, and discovery passes them too.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
SPLIT = {"test_e2e.PipelineTest"}
# Started first, longest first, so that none of these is left to run alone at the end. Only the order
# depends on this list: a name that no longer matches anything costs time, never a test.
SLOW = ("test_lines_are_re_recorded", "ComposeTest", "test_finish_can_work", "test_full_run", "test_sample_plan",
        "RenderTest", "ThemedEditTest", "SoundTest")


def each_test(suite: unittest.TestSuite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from each_test(item)
        else:
            yield item


def find_units() -> tuple[list[str], int]:
    """What each process is to run, and how many tests that is in all."""
    units, count = {}, 0
    for test in each_test(unittest.defaultTestLoader.discover(str(TESTS))):
        count += 1
        cls = type(test)
        if cls.__module__ == "unittest.loader":            # a module that would not import, or skipped itself
            unit = test._testMethodName
        else:
            unit = f"{cls.__module__}.{cls.__qualname__}"
            if unit in SPLIT:
                unit += f".{test._testMethodName}"
        units[unit] = None

    def rank(unit: str) -> int:
        return next((i for i, name in enumerate(SLOW) if name in unit), len(SLOW))

    return sorted(units, key=rank), count


def skipped_in_setup(tests: list, result: unittest.TestResult) -> int:
    """How many of the tests never ran because their setUpClass or setUpModule raised SkipTest. unittest
    records one skip for the class or module, and leaves its tests out of "Ran N"."""
    skips = {holder.id() for holder, _ in result.skipped}
    return sum(f"setUpClass ({type(t).__module__}.{type(t).__qualname__})" in skips
               or f"setUpModule ({type(t).__module__})" in skips for t in tests)


def run_unit(unit: str, verbosity: int) -> int:
    """In a child process: run one module, class or test."""
    loader = unittest.defaultTestLoader
    suite = loader.loadTestsFromName(unit) if "." in unit else loader.discover(str(TESTS), pattern=f"{unit}.py")
    tests = list(each_test(suite))                           # before the run: a suite drops its tests as it goes
    result = unittest.TextTestRunner(verbosity=verbosity, warnings=None if sys.warnoptions else "default").run(suite)
    print(f"Not run, skipped in setup: {skipped_in_setup(tests, result)}", file=sys.stderr)
    return 0 if result.wasSuccessful() else 1


def spawn(unit: str, verbosity: int) -> tuple[subprocess.CompletedProcess, float]:
    env = dict(os.environ)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):     # the processes share the cores between them
        env.setdefault(name, "1")
    start = time.monotonic()
    done = subprocess.run([sys.executable, __file__, "--unit", unit, *(["-v"] if verbosity > 1 else [])], env=env,
                          stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          errors="replace")
    return done, time.monotonic() - start


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-j", "--jobs", type=int, default=min(4, os.cpu_count() or 1), help="processes at once")
    parser.add_argument("-v", "--verbose", action="store_true", help="name every test")
    parser.add_argument("--unit", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    verbosity = 2 if args.verbose else 1
    # `python3 -m unittest` has the root on its path, so finding the tests and running them both need it.
    sys.path.insert(1, str(ROOT))
    if args.unit:
        return run_unit(args.unit, verbosity)

    start = time.monotonic()
    units, expected = find_units()
    ran, skipped, unrun, failed = 0, 0, 0, []
    with ThreadPoolExecutor(max(1, args.jobs)) as pool:
        try:
            running = {pool.submit(spawn, unit, verbosity): unit for unit in units}
            for future in as_completed(running):
                unit, (done, seconds) = running[future], future.result()
                print(f"--- {unit} ({seconds:.1f} s)\n{done.stdout}", flush=True)
                # A process that died before its summary ran nothing we can count.
                counts = re.findall(r"^Ran (\d+) tests? in ", done.stdout, re.M)
                ran += int(counts[-1]) if counts else 0
                skips = re.findall(r"^(?:OK|FAILED) \(.*?skipped=(\d+)", done.stdout, re.M)
                skipped += int(skips[-1]) if skips else 0
                held = re.findall(r"^Not run, skipped in setup: (\d+)$", done.stdout, re.M)
                unrun += int(held[-1]) if held else 0
                if done.returncode:
                    failed.append(f"{unit} (exit {done.returncode})")
        except BaseException:                                # Ctrl-C: leaving the pool would run what is queued
            pool.shutdown(wait=False, cancel_futures=True)
            raise

    print(f"Ran {ran} of {expected} tests in {time.monotonic() - start:.1f} s, {skipped} skipped")
    if unrun:
        print(f"{unrun} more did not run: their class or module skipped itself in setup")
    if failed:
        print("FAILED: " + ", ".join(sorted(failed)))
    if ran + unrun != expected:
        print("FAILED: not every test ran")
    if failed or ran + unrun != expected or not expected:
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
