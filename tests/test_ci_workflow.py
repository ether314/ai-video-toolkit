"""CI must not change colour because a package was released upstream: it installs with constraints-ci.txt, and every
package the requirements files name has an exact pin there. Reads files only."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INSTALLED_BY_CI = ("requirements.txt", "requirements-edit.txt")


def entries(name):
    """The lines of a pip file, without comments and blanks."""
    lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
    return [line.split("#")[0].strip() for line in lines if line.split("#")[0].strip()]


def canonical(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def numbers(version):
    parts = [int(part) for part in version.split(".")]
    return parts + [0] * (4 - len(parts))


class Constraints(unittest.TestCase):
    def pins(self):
        pins = {}
        for line in entries("constraints-ci.txt"):
            match = re.fullmatch(r"([A-Za-z0-9._-]+)==(\d+(?:\.\d+)*)", line)
            self.assertIsNotNone(match, f"not an exact pin: {line}")
            name = canonical(match[1])
            self.assertNotIn(name, pins, f"pinned twice: {line}")
            pins[name] = match[2]
        return pins

    def test_every_required_package_is_pinned_at_or_above_its_minimum(self):
        pins = self.pins()
        for requirements in INSTALLED_BY_CI:
            for line in entries(requirements):
                match = re.fullmatch(r"([A-Za-z0-9._-]+)\s*>=\s*(\d+(?:\.\d+)*)", line)
                self.assertIsNotNone(match, f"{requirements}: this test reads only name>=version, not: {line}")
                name = canonical(match[1])
                self.assertIn(name, pins, f"{requirements}: {name} has no pin in constraints-ci.txt")
                self.assertGreaterEqual(numbers(pins[name]), numbers(match[2]), name)


class Workflow(unittest.TestCase):
    def setUp(self):
        self.text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

    def test_the_install_uses_the_constraints(self):
        # Only the toolkit's installs: the remix tests have a virtualenv of their own, with other versions.
        installs = [line for line in self.text.splitlines()
                    if "pip install" in line and any(f"-r {name}" in line for name in INSTALLED_BY_CI)]
        self.assertTrue(installs)
        for line in installs:
            self.assertIn("-c constraints-ci.txt", line)

    def test_new_pins_make_a_new_pip_cache(self):
        block = re.search(r"cache-dependency-path: \|\n((?: {12}\S+\n)+)", self.text)
        self.assertIsNotNone(block)
        self.assertEqual(set(block[1].split()), {*INSTALLED_BY_CI, "constraints-ci.txt"})

    def test_only_pull_request_runs_are_cancelled(self):
        self.assertIn("github.event.pull_request.number || github.run_id", self.text)
        self.assertIn("cancel-in-progress: ${{ github.event_name == 'pull_request' }}", self.text)


if __name__ == "__main__":
    unittest.main()
