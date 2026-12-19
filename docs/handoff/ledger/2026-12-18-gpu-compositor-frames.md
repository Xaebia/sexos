# GPU compositor: the GPU service's view of the frames, and a scene region (2026-12-18)

Kernel half 1 of drawing the desktop on the RTX (Organza).

- Where BOOT started the GPU service (PD 53), `boot_memory::init_display_frames` also gives
  it its own read and write view of Display's two frame spans, at
  `display_frames::GPU_SLOT` (92) in its table, region id 11 as in Display. The service
  lends the spans to its device with the existing `dma_lend::OP_LEND`; nothing reaches the
  device without that loan. Display's own grant at slot 98 is unchanged, and no other
  domain can read it there (the BOOT checks still run).
- A scene region, `SCENE_SLOT` 93 in both tables, region id 0x4214, 2 pages: Display
  writes each frame's layer list, the GPU service only reads.
- Nothing is granted when the GPU service is absent. Nothing is minted after BOOT.
- ABI: two new BOOT slots and one region id (`sex_pdx::display_frames`).
- Size: kernel/src +11 lines (budget file `2026-12-18-gpu-compositor-frames.toml`).

Next (half 2): Display offers a program's pixel pages to the GPU service
(`OP_OFFER` in region form, taken with `OP_LEND_SELF`), recorded against the program's
row so the loan ends with the run.
