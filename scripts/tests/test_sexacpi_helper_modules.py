"""Host tests of the standalone sexacpi helper modules (W3/W13/W18 power helpers).

Each module is plain `no_std`-compatible Rust with its own `#[cfg(test)]` suite;
this compiles the exact file with `rustc --test` and runs it.
"""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SERVER = ROOT / 'servers' / 'sexacpi' / 'src'
MODULES = ('fan_curve', 'power_profile', 'residency', 'sleep_state', 'power_governor',)


class SexacpiHelperModules(unittest.TestCase):
    def test_module_suites_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in MODULES:
                with self.subTest(module=name):
                    binary = Path(tmp) / name
                    subprocess.run(
                        ['rustc', '--edition=2021', '--test', '-C', 'overflow-checks=on',
                         str(SERVER / f'{name}.rs'), '-o', str(binary)],
                        check=True, capture_output=True, text=True)
                    run = subprocess.run([str(binary), '-q'], capture_output=True, text=True)
                    self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_sexacpi_amd_s0ix_suite_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            rlib = tmp_dir / 'libsex_amd_pm.rlib'
            subprocess.run(
                ['rustc', '--edition=2021', '--crate-type=rlib', '--crate-name=sex_amd_pm',
                 str(ROOT / 'crates' / 'sex-amd-pm' / 'src' / 'lib.rs'), '-o', str(rlib)],
                check=True, capture_output=True, text=True)
            binary = tmp_dir / 'sexacpi_amd_s0ix'
            subprocess.run(
                ['rustc', '--edition=2021', '--test', '-C', 'overflow-checks=on',
                 '--extern', f'sex_amd_pm={rlib}',
                 str(ROOT / 'tests' / 'sexacpi_amd_s0ix.rs'), '-o', str(binary)],
                check=True, capture_output=True, text=True)
            run = subprocess.run([str(binary), '-q'], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)


if __name__ == '__main__':
    unittest.main()
