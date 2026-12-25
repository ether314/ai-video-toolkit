"""Tests for tests/parallel.py, on small throwaway suites: it must never pass a run that discovery would fail.
python -m unittest discover -s tests -v"""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

RUNNER = Path(__file__).resolve().parent / "parallel.py"

PASSING = """
    import unittest

    class Plain(unittest.TestCase):
        def test_one(self):
            pass

        def test_two(self):
            pass

        @unittest.skip("not today")
        def test_three(self):
            pass
"""


class ParallelRunnerTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "tests").mkdir()
        shutil.copy(RUNNER, self.root / "tests" / "parallel.py")

    def module(self, name: str, text: str):
        (self.root / "tests" / f"{name}.py").write_text(textwrap.dedent(text), encoding="utf-8")

    def run_suite(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, str(self.root / "tests" / "parallel.py"), *args], cwd=self.root,
                              capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60)

    def test_every_test_runs_and_skips_are_counted(self):
        self.module("test_plain", PASSING)
        self.module("test_away", """
            import unittest
            raise unittest.SkipTest("nothing to test here")
        """)
        out = self.run_suite("-j", "2", "-v")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("Ran 4 of 4 tests", out.stdout)
        self.assertIn("2 skipped", out.stdout)
        self.assertIn("test_two", out.stdout)

    def test_a_module_may_import_from_the_root_as_under_discovery(self):
        (self.root / "rootpkg").mkdir()
        (self.root / "rootpkg" / "__init__.py").write_text("", encoding="utf-8")
        self.module("test_aaa", "import rootpkg\n" + textwrap.dedent(PASSING))
        out = self.run_suite("-j", "2")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("Ran 3 of 3 tests", out.stdout)

    def test_a_class_or_module_that_skips_in_its_setup_passes(self):
        # What discovery does without Blender: it passes, and leaves these tests out of "Ran N".
        self.module("test_plain", PASSING)
        self.module("test_no_tool", """
            import unittest

            class NeedsTool(unittest.TestCase):
                @classmethod
                def setUpClass(cls):
                    raise unittest.SkipTest("the tool is not here")

                def test_one(self):
                    pass

                def test_two(self):
                    pass
        """)
        self.module("test_no_model", """
            import unittest

            def setUpModule():
                raise unittest.SkipTest("the model is not here")

            class First(unittest.TestCase):
                def test_one(self):
                    pass

            class Second(unittest.TestCase):
                def test_one(self):
                    pass
        """)
        out = self.run_suite("-j", "2")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("Ran 3 of 7 tests", out.stdout)
        self.assertIn("4 more did not run", out.stdout)

    def test_a_setup_that_breaks_fails_the_run(self):
        self.module("test_setup", """
            import unittest

            class Setup(unittest.TestCase):
                @classmethod
                def setUpClass(cls):
                    raise RuntimeError("no room left")

                def test_one(self):
                    pass
        """)
        out = self.run_suite()
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("no room left", out.stdout)
        self.assertIn("not every test ran", out.stdout)

    @unittest.skipUnless(os.name == "posix", "sends SIGINT to one process")
    def test_an_interrupt_starts_nothing_more(self):
        for name in ("a", "b", "c"):
            self.module(f"test_{name}", f"""
                import time
                import unittest
                from pathlib import Path

                class Slow(unittest.TestCase):
                    def test_wait(self):
                        (Path(__file__).parent / "started_{name}").touch()
                        time.sleep(2)
            """)
        # The handler is reset in case this suite itself runs with SIGINT ignored, as a background job does.
        run = subprocess.Popen([sys.executable, str(self.root / "tests" / "parallel.py"), "-j", "1"], cwd=self.root,
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
        self.addCleanup(run.kill)
        deadline = time.monotonic() + 30
        while not (self.root / "tests" / "started_a").exists():
            self.assertLess(time.monotonic(), deadline, "the first test never started")
            time.sleep(0.02)
        run.send_signal(signal.SIGINT)
        self.assertNotEqual(run.wait(timeout=60), 0)
        self.assertEqual(sorted(p.name for p in (self.root / "tests").glob("started_*")), ["started_a"])

    def test_a_failing_test_and_a_module_that_will_not_import_fail_the_run(self):
        self.module("test_plain", PASSING)
        self.module("test_wrong", """
            import unittest

            class Wrong(unittest.TestCase):
                def test_sum(self):
                    self.assertEqual(1 + 1, 3, "the sum is off")
        """)
        self.module("test_broken", "import no_such_package_here\n")
        out = self.run_suite("-j", "2")
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("the sum is off", out.stdout)
        self.assertIn("no_such_package_here", out.stdout)
        self.assertIn("FAILED: test_broken (exit 1), test_wrong.Wrong (exit 1)", out.stdout)

    def test_a_process_that_dies_quietly_fails_the_run(self):
        self.module("test_dies", """
            import os
            import unittest

            class Dies(unittest.TestCase):
                def test_exit(self):
                    os._exit(0)
        """)
        out = self.run_suite()
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("not every test ran", out.stdout)

    def test_finding_no_tests_is_not_a_pass(self):
        out = self.run_suite()
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)

    def test_split_tests_run_side_by_side(self):
        # Each test waits for the other, so both pass only if they are in two processes at the same time.
        self.module("test_e2e", """
            import time
            import unittest
            from pathlib import Path

            HERE = Path(__file__).parent

            class PipelineTest(unittest.TestCase):
                def meet(self, mine, other):
                    (HERE / mine).touch()
                    deadline = time.monotonic() + 30
                    while not (HERE / other).exists():
                        self.assertLess(time.monotonic(), deadline, "the other test never started")
                        time.sleep(0.02)

                def test_left(self):
                    self.meet("left", "right")

                def test_right(self):
                    self.meet("right", "left")
        """)
        out = self.run_suite("-j", "2")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("Ran 2 of 2 tests", out.stdout)


if __name__ == "__main__":
    unittest.main()
