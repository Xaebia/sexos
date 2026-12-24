# SPDX-License-Identifier: GPL-3.0-only
import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/selfbuild"))
sys.path.insert(0, str(ROOT / "scripts"))
SPEC = importlib.util.spec_from_file_location("cargo_program_gate", ROOT / "scripts/selfbuild/cargo_program_gate.py")
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


class WholeTreeStages(unittest.TestCase):
    def test_reads_one_time_per_stage_and_the_count(self):
        stages, total = gate.stage_lines([
            "   Compiling sexinput v0.1.0",
            "[stages] build_sexinput built 12.5 s",
            "[stages] build_moan FAILED 3.0 s",
            "[stages] built 1 of 2 in 15.5 s; failed: build_moan",
        ])
        self.assertEqual(stages, [
            {"id": "build_sexinput", "built": True, "seconds": 12.5},
            {"id": "build_moan", "built": False, "seconds": 3.0},
        ])
        self.assertEqual(total, "[stages] built 1 of 2 in 15.5 s; failed: build_moan")

    def test_the_default_stages_are_rust_stages_of_the_image(self):
        spec = (ROOT / "sexos_build_spec.toml").read_text()
        for name in gate.TREE_STAGES.split():
            self.assertIn(f'id = "{name}"\naction = "cargo_manifest"', spec)

    def test_manual_runs_pack_the_tree_and_hand_it_to_the_gate(self):
        ci = (ROOT / ".github/workflows/ci.yml").read_text()
        self.assertIn('stage_whole_tree.py', ci)
        self.assertIn('tree=(--tree "$RUNNER_TEMP/b8-tree")', ci)
        self.assertIn("b8-tree/tree-*.tar", ci)


if __name__ == "__main__":
    unittest.main()
