"""Repair session and real host adapter regressions."""

import tempfile
import unittest
from pathlib import Path

from agent_repair import preview
from agent_repair_workspace import RepairWorkspace


class Repairs(unittest.TestCase):
    def test_preview_both_apps(self):
        before = "def below(x, limit):\n    return x <= limit\n"
        cases = [([4, 4], False), ([3, 4], True), ([6, 4], False)]
        for profile in ("vegavis", "tailor"):
            self.assertEqual(
                preview(profile, before, "below", cases), before.replace("<=", "<")
            )

    def test_cache_stop_and_stale_workspace(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "calc.py"
            file.write_text("initial")
            calls = []

            def test(src):
                calls.append(src)
                return "PASS" if src == "good" else "FAIL invalid"

            w = RepairWorkspace(file, test, True)
            bad = {"path": file.name, "content": "bad"}
            good = {"path": file.name, "content": "good"}
            self.assertEqual(w.tool("try_patch", bad), "FAIL invalid")
            self.assertIn("Already tested", w.tool("write_file", bad))
            self.assertEqual(file.read_text(), "initial")
            self.assertEqual(w.tool("try_patch", good), "PASS")
            file.write_text("external")
            self.assertEqual(w.tool("write_file", good), "Source changed")
            self.assertEqual(file.read_text(), "external")
            self.assertIn("Already tested", w.tool("write_file", bad))
            self.assertIn("exhausted", w.tool("write_file", good))
            self.assertEqual(calls, ["bad", "good"])


if __name__ == "__main__":
    unittest.main()
