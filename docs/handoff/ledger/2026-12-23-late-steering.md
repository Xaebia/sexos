# Late steering: a queued game frame takes the newest mouse state (2026-12-23)

A game records a frame with the mouse state it knows, and queues it. With a full GPU the
frame waits behind others, so the picture shows an old hand. Now the GPU can read the
mouse itself when it starts on the frame, with no frame thrown away.

- `sex_pdx::late_input`: one page per program row. Shell writes the program's newest mouse
  state there (counts before Shell's scaling as running sums, wheel, buttons, position, and
  the time stamp counter when Shell had the event); the program reads it only. Shell writes
  exactly where it also sends a pointer message, so a page tells nothing new to a program,
  except the unscaled counts, which go on at the screen's edge. Emptied when a run ends, and
  again if another run is found on it.
- ABI, new: BOOT memory region 0x4900, slot 268 in every program row (read), slot 898 in
  Shell (read and write, all 33 rows). Kernel +24 lines, `init_late_input`.
- `ports/mesa/winsys/sexos_nvk_late.{c,h}`: copies the newest sample into a buffer the
  program made for the GPU, from the driver's wait loop and from a program's own thread. The
  first work of a frame is a small compute shader that takes the sample (pattern:
  `sexos_nvk_late_check.comp`). Exported by `libvulkan_nouveau.a`.
- `nvk_sexos_late_check`: measures the age of the mouse sample in each shown picture, for
  the sample known when the frame was recorded and for the one the GPU took, in the same
  picture. Its header says what is not in the number (USB, the panel).

Measured on the x17 (v625, RTX 3070, synthetic 1000 Hz mouse, 3 frames queued): with about
15 ms of GPU work per frame the shown sample is 47.0 ms old without the latch and 16.2 ms
with it (p95 48.0 and 16.7), at 64 frames a second both ways. Light frames: 3.9 and 3.4 ms.
Under the heavy load nearly every frame used a sample made after its submit, so the RTX does see CPU
writes to pinned coherent memory without a further flush. Every picture matched its sample.

Not measured: a real mouse (Shell's stamp to the picture). Tether's pointer moves gave no
samples in three x17 runs, cause not found. `leather_gate.py` now checks that a click
reaches a program's page.

Open: the copy could go away if the GPU service mapped Shell's page into the program's GPU
address space. `sexos_nvk_window_present_bgra` drops pictures that come within 16 ms of the
last, which can add up to 16 ms; the check uses the new `sexos_nvk_window_show_bgra`.
No game uses the latch yet.

## Shell's pages, fixed after v625
`Page` was 2112 bytes, so Shell's row N started at N * 2112 instead of N * 4096: only row 0 got its samples (`source=shell measured=0` on v625; the Leather gate shows it in QEMU). `Page` is now aligned and sized to 4096, asserted, with a test.
