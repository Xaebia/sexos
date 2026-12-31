#!/usr/bin/env python3
# GPL-3.0-only
"""Unit tests for soak_gate.py post-close quiescent memory accounting."""
import unittest

from scripts.soak_gate import (
    check_memory_bounds,
    parse_pixel_release,
    parse_swatch_sample,
)


class TestSoakGate(unittest.TestCase):
    def test_parse_swatch_sample(self):
        line = (
            "[swatch.sample] heap_used=17528976 heap_mapped=33554432 "
            "heap_blocks=2519 heap_peak=17552480 free_frames=47962 "
            "free_pages=43866 rows=4 row_pages=1680 denim_packed=0 denim_store=1"
        )
        parsed = parse_swatch_sample(line)
        self.assertEqual(
            parsed,
            {
                "heap_used": 17528976,
                "heap_blocks": 2519,
                "free_frames": 47962,
                "free_pages": 43866,
            },
        )

    def test_parse_swatch_sample_missing_raises(self):
        with self.assertRaises(ValueError):
            parse_swatch_sample("[swatch.sample] heap_used=1 heap_mapped=2 heap_blocks=3 heap_peak=4 free_frames=5")

    def test_parse_pixel_release(self):
        log = (
            "[pixel.pages.release] target=99 pages=10 free_pages=40000\n"
            "[pixel.pages.release] target=42 pages=438 free_pages=43751\n"
            "[app.private.retired] target=42 task=1073741831 pages=131 reusable=1\n"
        )
        self.assertEqual(parse_pixel_release(log, "42"), 438)
        self.assertIsNone(parse_pixel_release(log, "7"))

    def test_pixel_page_swing_passes_when_post_close_flat(self):
        # Mirrors run 52708616111: open_free_pages drops 283 (43596 -> 43313)
        # while target=42 holds 438 vs 156 pixel pages, yet post-close swatch
        # free_pages stays flat at 43867/43866.
        rounds = [
            {"n": 1, "open_free_pages": 43596, "monitor_pixel_pages": 156, "free_pages": 43867, "heap_blocks": 2519},
            {"n": 2, "open_free_pages": 43313, "monitor_pixel_pages": 438, "free_pages": 43866, "heap_blocks": 2519},
            {"n": 3, "open_free_pages": 43595, "monitor_pixel_pages": 156, "free_pages": 43866, "heap_blocks": 2519},
            {"n": 4, "open_free_pages": 43313, "monitor_pixel_pages": 438, "free_pages": 43866, "heap_blocks": 2519},
        ]
        check_memory_bounds(rounds, warmup=3, leak_pages=256, leak_blocks=256)

    def test_real_post_close_page_leak_fails(self):
        rounds = [
            {"n": 1, "free_pages": 43867, "heap_blocks": 2519},
            {"n": 2, "free_pages": 43866, "heap_blocks": 2519},
            {"n": 3, "free_pages": 43866, "heap_blocks": 2519},
            {"n": 4, "free_pages": 43584, "heap_blocks": 2519},
        ]
        with self.assertRaisesRegex(AssertionError, r"283 below the first rounds' 43867"):
            check_memory_bounds(rounds, warmup=3, leak_pages=256, leak_blocks=256)

    def test_real_heap_block_leak_fails(self):
        rounds = [
            {"n": 1, "free_pages": 43867, "heap_blocks": 2519},
            {"n": 2, "free_pages": 43867, "heap_blocks": 2520},
            {"n": 3, "free_pages": 43867, "heap_blocks": 2520},
            {"n": 4, "free_pages": 43867, "heap_blocks": 2777},
        ]
        with self.assertRaisesRegex(AssertionError, r"257 over the first rounds' 2520"):
            check_memory_bounds(rounds, warmup=3, leak_pages=256, leak_blocks=256)


if __name__ == "__main__":
    unittest.main()
