# SPDX-License-Identifier: GPL-3.0-only
"""The main entry runs sexgpu-nv with the RTX parked (gpu=dormant, firmware read after WAKE);
the "SexOS with NVIDIA GPU" entry boots the main system plus sexgpu-nv and its
firmware pack (stage N4b), as does its "on demand" twin (RTX parked until woken); no other entry starts it, so they keep the dGPU off."""
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXTRA = ['MODULE_PATH=boot:///servers/sexgpu-nv', 'MODULE_PATH=boot:///firmware/NVGSP.PAK']


def entries(text):
    out, name = {}, None
    for line in text.splitlines():
        if line.startswith(':'):
            name = line[1:].strip(); out[name] = []
        elif name and line.strip() and not line.lstrip().startswith('#'):
            out[name].append(line.strip())
    return out


class NvidiaEntry(unittest.TestCase):
    def setUp(self):
        self.e = entries((ROOT / 'limine.cfg').read_text())

    def test_main_entry_runs_the_gpu_service_parked(self):
        # Hybrid graphics: the RTX driver on every boot, the card parked until woken; no
        # firmware module (read from the ESP through Files after WAKE).
        main = self.e['SexOS']
        self.assertIn('CMDLINE=gpu=dormant', main)
        self.assertIn(EXTRA[0], main)
        self.assertNotIn(EXTRA[1], main)
        self.assertEqual(list(self.e)[0], 'SexOS')

    def test_nvidia_entry_is_the_main_entry_powered_with_its_pack(self):
        nv = self.e['SexOS with NVIDIA GPU']
        self.assertIn(EXTRA[1], nv)
        self.assertNotIn('CMDLINE=gpu=dormant', nv)
        self.assertEqual([l for l in nv if l != EXTRA[1]], [l for l in self.e['SexOS'] if l != 'CMDLINE=gpu=dormant'])

    def test_on_demand_entry_is_the_main_entry(self):
        # Kept (last entry) so an x17 whose default points at it keeps booting.
        self.assertEqual(self.e['SexOS with NVIDIA GPU on demand'], self.e['SexOS'])
        self.assertEqual(list(self.e)[-1], 'SexOS with NVIDIA GPU on demand')

    def test_only_those_entries_start_the_gpu_service(self):
        for name, lines in self.e.items():
            if name not in ('SexOS', 'SexOS with NVIDIA GPU', 'SexOS with NVIDIA GPU on demand'):
                self.assertFalse(any('sexgpu-nv' in l or 'NVGSP.PAK' in l for l in lines), name)

    def test_kernel_and_pack_names_agree(self):
        pdx = (ROOT / 'crates/sex-pdx/src/nvidia_gpu.rs').read_text()
        self.assertIn('SERVICE_MODULE: &str = "/sexgpu-nv"', pdx)
        self.assertIn('FIRMWARE_MODULE: &str = "NVGSP.PAK"', pdx)
        spec = (ROOT / 'sexos_build_spec.toml').read_text()
        self.assertIn('dest_artifact = "iso_root/servers/sexgpu-nv"', spec)
        self.assertIn('artifacts = ["iso_root/firmware/NVGSP.PAK"]', spec)


if __name__ == '__main__':
    unittest.main()
