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

    def test_also_scan_searches_each_bin_independently(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _setup_fixture(root)
            spec = (root / 'spec.toml').read_text()
            spec = spec.replace(
                'source_artifact = "app_bin"',
                'source_artifact = "app_bin"\nalso_scan = "app_extra"',
            )
            (root / 'spec.toml').write_text(spec)
            (root / 'app_extra').write_bytes(b'bin')
            cargo = root / 'bin/cargo'
            cargo.write_text(
                '#!/usr/bin/env python3\nimport json, os, sys\n'
                'b = sys.argv[sys.argv.index("--bin") + 1] if "--bin" in sys.argv else None\n'
                'seed = os.environ.get("SEX_LAYOUT_SEED")\n'
                'if b:\n'
                '    open(f"seed_{b}", "w").write(seed or "0")\n'
                'with open("cargo.jsonl", "a") as f:\n'
                '    f.write(json.dumps({"bin": b, "seed": seed}) + "\\n")\n'
            )
            cargo.chmod(0o755)
            # app_bin needs seed 2; app_extra needs seed 1. Searching independently links 5 times total
            # (app_bin: None, 1, 2; app_extra: None, 1) instead of retrying both together.
            (root / 'scripts/key_bytes.py').write_text(
                'import pathlib, sys\n'
                'name = pathlib.Path(sys.argv[1]).name\n'
                'sf = pathlib.Path(f"seed_{name}")\n'
                'seed = sf.read_text() if sf.exists() else "0"\n'
                'if name == "app_bin" and seed != "2":\n'
                '    print(f"{name}: LOAD 0x1000  aa [0f 01 ef] {seed}")\n'
                '    sys.exit(1)\n'
                'if name == "app_extra" and seed != "1":\n'
                '    print(f"{name}: LOAD 0x2000  bb [0f 01 ef] {seed}")\n'
                '    sys.exit(1)\n'
                'sys.exit(0)\n'
            )
            res = self.run_trace(root, {})
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            calls = [json.loads(line) for line in (root / 'cargo.jsonl').read_text().splitlines()]
            app_calls = [(c['bin'], c['seed']) for c in calls if c['bin'] is not None]
            self.assertEqual(app_calls, [
                ('app_bin', None), ('app_bin', '1'), ('app_bin', '2'),
                ('app_extra', None), ('app_extra', '1'),
            ])
            self.assertEqual((root / 'app_bin.layout-seed').read_text().strip(), '2')
            self.assertEqual((root / 'app_extra.layout-seed').read_text().strip(), '1')


if __name__ == '__main__':
    unittest.main()
