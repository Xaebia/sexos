# RTX: video memory in 64 KiB and 2 MiB pages

- The GPU looks up an address once per page, and every page was 4 KiB. Video memory now also
  gets a 64 KiB or 2 MiB page wherever the GPU address and the memory are aligned alike.
  CPU memory stays in 4 KiB pages, as in Nouveau.
- The 4 KiB entries are still all written. Large pages lie over them, so taking a part of one
  away only means clearing the large entry (`DynamicVas::large_pages`).
- A program's video memory of 2 MiB and more starts at a 2 MiB boundary while one is free.
- Programs with an older Mesa keep working; their addresses are rarely aligned, so they gain
  little. The Mesa side is "nvk: place video memory so the GPU can use 64 KiB and 2 MiB pages".
- Sources: Nouveau vmmgp100.c (a zero 64 KiB entry falls through to the 4 KiB table).
- x17 v644: every check and picture right with both tables filled for the same address, but
  no faster (scene 124 against 117 us of GPU time, Fernbank 14.4 to 15.2 against 14.6 to
  15.1 ms). The guess that lookups hold Fernbank back was wrong. Compressed video memory
  needs these pages, so they stay.
