"""Host tests for the standalone no_std sex-gamepad crate (split from #1076)."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
CRATE = ROOT / 'crates' / 'sex-gamepad'


class SexGamepadCrate(unittest.TestCase):
    def test_no_std_build_and_unit_tests(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Verify the crate builds cleanly with #![no_std] (not(test)).
            no_std = subprocess.run(
                ['rustc', '--crate-type', 'lib', '--crate-name', 'sex_gamepad',
                 '--edition=2021', '-D', 'warnings', str(CRATE / 'src' / 'lib.rs'),
                 '-o', str(Path(tmp) / 'libsex_gamepad.rlib')],
                capture_output=True, text=True)
            self.assertEqual(no_std.returncode, 0, no_std.stdout + no_std.stderr)

            # Verify the full unit test suite across all modules with overflow checks on.
            binary = Path(tmp) / 'sex_gamepad_tests'
            compile_tests = subprocess.run(
                ['rustc', '--test', '--crate-name', 'sex_gamepad',
                 '--edition=2021', '-C', 'overflow-checks=on', '-D', 'warnings',
                 str(CRATE / 'src' / 'lib.rs'), '-o', str(binary)],
                capture_output=True, text=True)
            self.assertEqual(compile_tests.returncode, 0, compile_tests.stdout + compile_tests.stderr)
            run = subprocess.run([str(binary), '-q'], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)


if __name__ == '__main__':
    unittest.main()
