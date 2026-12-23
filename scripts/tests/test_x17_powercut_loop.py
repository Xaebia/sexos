"""Self-test of the x17 power-cut loop driver (scripts/x17/powercut_loop.py) on a pretend x17."""
import subprocess, sys, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class PowercutLoop(unittest.TestCase):
    def test_self_test(self):
        r = subprocess.run([sys.executable, str(ROOT / 'scripts/x17/powercut_loop.py'), '--self-test'], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn('self-test: ok', r.stdout)


if __name__ == '__main__':
    unittest.main()
