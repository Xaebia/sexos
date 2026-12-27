# Crossdress: a size the host changed is told before the call returns

vkQuake on the x17 drew nothing when its saved settings asked for a window of exactly
the host window's final size (850 by 511), and drew at 200 frames a second when it
asked for any other size.

The host window is 624 by 358 while the game makes its window and 850 by 511 a moment
later. `SetWindowPos` and `MoveWindow` in the cell's user32 made the window the host's
size without a word. SDL kept the 850 by 511 it asked for, vkQuake read 624 by 358 for
drawing, and when the host window became 850 by 511 SDL saw no change, so vkQuake
never learned the size its surface has and made no swap chain.

Both calls now send WM_WINDOWPOSCHANGED and WM_SIZE to the window's procedure before
they return when the size differs from the one asked for, as Windows does.

Test host, `CROSSDRESS_TEST_DISPLAY=624x358 CROSSDRESS_TEST_SURFACE=850x511
CROSSDRESS_TEST_DISPLAY_ASKS=6`, vkQuake with `-window -width 850 -height 511`:
0 presents and 1,567 Vulkan calls before, 9 presents and 27,841 calls after.
