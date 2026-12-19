# SPDX-License-Identifier: GPL-3.0-only
"""scripts/self_wait_pin.py: the tree matches its pins, and `add` writes a pin file
self_wait_pins.py loads."""
import ast
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
import self_wait_pin as tool  # noqa: E402


class PinTool(unittest.TestCase):
    def test_master_tree_has_no_stale_pins(self):
        self.assertEqual(tool.stale(), [], 'run scripts/self_wait_pin.py check for the re-pin commands')

    def test_added_pin_file_has_the_loaded_shape(self):
        import self_wait_pins
        for kind, name, value in (('timed', 'servers/sexnet/src/main.rs', 'a' * 64),
                                  ('acpi', '-', ('b' * 64, 'c' * 64))):
            fname, text = tool.pin_file(kind, name, value, 'a reason\nover two lines')
            self.assertTrue(fname.startswith(kind + '-') and fname.endswith('.py'), fname)
            tup = self_wait_pins.pin_of(text)
            self.assertEqual(len(tup), 3)
            self.assertEqual(tup[0], kind)
            self.assertEqual(text.count('\n'), 3, text)

    def test_every_pin_kind_is_known(self):
        self.assertLessEqual({k for k, _, _ in tool.rows()}, {'timed', 'tree', 'observer', 'acpi'})


if __name__ == '__main__':
    unittest.main()
