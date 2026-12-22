# SPDX-License-Identifier: GPL-3.0-only
"""Run the Moonshot #6 just-enough closure/variant suite from the main CI discovery.

The suite lives with its tool (tools/moonshot-just-enough/test_closure.py and
test_compose_variant.py) and is stdlib-only; this wrapper only makes
`scripts/tests` discovery run it too.
"""
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class MoonshotJustEnough(unittest.TestCase):
    def test_tools_moonshot_just_enough_suite(self):
        r = subprocess.run(
            [sys.executable, "-m", "unittest", "discover",
             "-s", "tools/moonshot-just-enough", "-p", "test_*.py"],
            cwd=ROOT, capture_output=True, text=True,
        )
        self.assertEqual(r.returncode, 0, r.stdout + "\n" + r.stderr)
        self.assertIn("OK", r.stderr)


if __name__ == "__main__":
    unittest.main()
