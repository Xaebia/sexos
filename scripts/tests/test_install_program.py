import tempfile
import unittest
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import install_program


class SizedBytes:
    def __init__(self, n):
        self._n = n

    def __len__(self):
        return self._n


class InstallProgramStoreTests(unittest.TestCase):
    def test_expanded_store_capacity_and_boundary(self):
        self.assertEqual(install_program.LEGACY_END_LBA, 131072)
        self.assertEqual(install_program.STORE_BYTES, 128 * 1024 * 1024)
        self.assertEqual(install_program.END_LBA, 264192)
        cap = (install_program.END_LBA - install_program.DIRECTORY_LBA) * install_program.SECTOR
        self.assertEqual(cap, 128 * 1024 * 1024)
        self.assertTrue(install_program.fits([('a', SizedBytes(70 * 1024 * 1024))]))
        self.assertTrue(install_program.fits([('a', SizedBytes(cap - install_program.SECTOR))]))
        self.assertFalse(install_program.fits([('a', SizedBytes(cap - install_program.SECTOR + 1))]))
        self.assertFalse(install_program.fits(
            [('a', SizedBytes(50 * 1024 * 1024)), ('b', SizedBytes(20 * 1024 * 1024))],
            end_lba=install_program.LEGACY_END_LBA,
        ))

    def test_install_accepts_over_63_mib_and_rejects_over_128_mib(self):
        with tempfile.TemporaryDirectory() as tmp:
            disk = Path(tmp) / 'nvme.img'
            disk.write_bytes(b'')
            payload = b'P' * (70 * 1024 * 1024)
            install_program.install(disk, [('big', payload)])
            data = disk.read_bytes()
            self.assertEqual(data[2048 * 512:2048 * 512 + 8], b'SEXPROG1')
            self.assertEqual(data[2049 * 512:2049 * 512 + len(payload)], payload)
            with self.assertRaisesRegex(AssertionError, 'store holds 128 MiB'):
                install_program.install(disk, [('too_big', b'X' * (128 * 1024 * 1024))])


if __name__ == '__main__':
    unittest.main()
