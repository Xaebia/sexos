# NVK: compressed pictures, and a wait that needs no service call

- Every render target, depth buffer and storage image in video memory is compressed, not only
  those with memory of their own as on Linux. `NVK_DEBUG=no_compression` turns it off. It needs
  the service's 64 KiB pages: on a system without them compressed pictures may come out wrong.
- Video memory gets GPU addresses that fit 64 KiB and 2 MiB pages.
- Each batch also writes its number into the program's own memory (`sexos_nvk_ctx_use_done`).
  A wait reads that word, so it neither calls the service nor holds up other threads' submits.
- Ray tracing pipelines are kept in the pipeline cache, as #1758 did for the old Mesa.

x17:
- 32,768 triangles with depth: 24.6 us compressed, 63.5 without (v647). Fernbank Island full
  screen: 26.2 ms of GPU time a frame, 35.6 with the old driver (v648, all changes together).
- Done word: Doom 315 fps settled against 308 with a held call (v642), so a small gain.
- Pipelines: 515 ms the first time, 5 and 2 ms from the cache (v651).
- v651, this whole mix: scene check 2,479 fps with right pixels, vkQuake, Doom 326 s at about
  333 fps. No RTX fault.

Open: Fernbank's frame time fell much less than its GPU time (62 to 72 ms); program and GPU
seem to take turns. The service's `phase=time` line now has the numbers to find out why.
