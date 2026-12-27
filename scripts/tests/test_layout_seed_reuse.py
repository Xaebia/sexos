"""The layout-seed search in sexos_build_trace.sh reuses the seed it saved last time.

A program whose code held refused bytes at the default layout is linked again with
SEX_LAYOUT_SEED=1, 2, ... The clean seed is saved next to the binary; the next build
tries it first and keeps it while it stays clean. Only when the code holds a refused
byte at the saved seed does the search start again from the default layout.
"""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_wild_linker_flags as wild_tests  # noqa: E402
_setup_fixture = wild_tests._setup_fixture


class LayoutSeedReuseTests(unittest.TestCase):
    run_trace = wild_tests.WildLinkerFlagsTests._run_trace

    def _calls(self, root: Path):
        calls = [json.loads(line) for line in (root / 'cargo.jsonl').read_text().splitlines()]
        (root / 'cargo.jsonl').unlink()
        return [c['seed'] for c in calls]

    def test_saved_seed_is_sticky_until_it_holds_a_refused_byte(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _setup_fixture(root, fail_key_bytes_once=True)
            first = self.run_trace(root, {})
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            # kernel, then server/app/std each at the default layout and at seed 1.
            self.assertEqual(self._calls(root), [None, None, '1', None, '1', None, '1'])
            for name in ('srv_bin', 'app_bin', 'std_bin'):
                self.assertEqual((root / f'{name}.layout-seed').read_text().strip(), '1')

            # Next build: one build each at the saved seed, no search (sticky even when
            # the binary changes, as it does on almost every commit).
            cargo = root / 'bin/cargo'
            cargo.write_text(cargo.read_text() + (
                'if "servers/linen/Cargo.toml" in sys.argv:\n'
                '    open("srv_bin", "ab").write(b"x")\n'
            ))
            second = self.run_trace(root, {})
            self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
            self.assertEqual(self._calls(root), [None, '1', '1', '1'])
            self.assertIn('clean at saved SEX_LAYOUT_SEED=1', second.stdout)

            # The server's code holds a refused byte at the saved seed: its search starts
            # again from the default layout (clean there now) and saves seed 0.
            (root / 'kb_seen_srv_bin').unlink()
            third = self.run_trace(root, {})
            self.assertEqual(third.returncode, 0, third.stdout + third.stderr)
            self.assertEqual(self._calls(root), [None, '1', None, '1', '1'])
            self.assertEqual((root / 'srv_bin.layout-seed').read_text().strip(), '0')
            self.assertIn('no longer clean', third.stdout)

    def test_the_same_refused_bytes_at_eight_layouts_stop_the_search(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _setup_fixture(root)
            # The server's code holds one hit no layout moves, next to one that moves.
            (root / 'scripts/key_bytes.py').write_text(
                'import os, pathlib, sys\n'
                'path = sys.argv[1]\n'
                'if pathlib.Path(path).name != "srv_bin":\n'
                '    sys.exit(0)\n'
                'count = pathlib.Path("kb_count")\n'
                'n = int(count.read_text()) if count.exists() else 0\n'
                'count.write_text(str(n + 1))\n'
                'print(f"{path}: LOAD {0x1000 + n:#x}  c1 c3 [0f 01 ef] 89 d8")\n'
                'print(f"{path}: LOAD {0x2000 + n:#x}  e8 [0f 01 ef] {n:02x}")\n'
                'sys.exit(1)\n'
            )
            result = self.run_trace(root, {})
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('srv_bin holds the same refused bytes at 8 layouts in a row '
                          '(c1 c3 [0f 01 ef] 89 d8)', result.stdout)
            # kernel, then the server at the default layout and seeds 1 to 7: no more.
            self.assertEqual(self._calls(root), [None, None] + [str(n) for n in range(1, 8)])


if __name__ == '__main__':
    unittest.main()
