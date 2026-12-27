# Crossdress: a line that says what presented frames hold

vkQuake on the x17 presents 200 frames a second into an empty window. The test host
has no window, so it cannot say whether the frames are empty or the window drops them.

`apps/crossdress-vk` now logs `[crossdress.vk.pixels]` for frames 1, 100 and every
2,000th: of a 16 by 16 grid, how many pixels differ from the first and how many have
no opacity, plus the corners and the middle. Costs 256 reads on those frames only.
