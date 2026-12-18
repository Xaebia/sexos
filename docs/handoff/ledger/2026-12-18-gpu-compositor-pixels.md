# GPU compositor: Display offers a program's pixels to the GPU's device (2026-12-18)

Kernel half 2 of drawing the desktop on the RTX (Organza). Stacked on half 1
(`2026-12-18-gpu-compositor-frames.md`).

- New call `dma_lend::OP_OFFER_SHOWN` (8), wrapper `offer_shown(slot, offset, bytes,
  lender)`: the service that shows a program's pixels (Display) names its own read-only
  view of that program's pixel region and offers a range of it to a large-window driver
  (the GPU service), for the device to read only. It answers the program and the address
  in the caller's view; the driver passes both to the existing `OP_LEND_SELF`, 16 MiB a
  step from the front. 0 bytes withdraws. One such offer stands per program and driver,
  beside the program's own heap offer; a new one replaces it (a resized window).
- The offer is recorded against the program (`Offer::by` says who made it), so the
  existing end of run covers it: the offer goes, loans made from it are pointed at the
  spare page and the IOTLB is flushed, all before `pixel_pages::release` gives the frames
  back. Display should withdraw before it acknowledges the exit; the kernel does not rely
  on that.
- A step is refused unless every page of it has a frame (has been drawn to) and the run is
  alive. The frames are read under the program table lock, as for heap loans. The driver
  needs no watch on the run for these loans.
- Only a view BOOT paired with a program row whose pixels the caller shows can be lent:
  any other region a caller names produces an offer that no loan can be made from.
- Rules and host tests: `sex_iommu::offer` (`Offer::shown`, `Offer::own`, `Offers::by`),
  `crates/sex-iommu/tests/iommu_host.rs`; the loan model (`tests/model_gpu_loan.rs`)
  still passes.
- ABI: one new operation on system call 90; `OP_OFFER`'s reply now also carries the
  address and program (words 1 and 2). No new call number.
- Size: kernel/src +34 lines (budget file `2026-12-18-gpu-compositor-pixels.toml`).

Known limit: an offer Display made outlives a Display restart until the program ends or
Display offers again.

Added the same day: Display's route to the GPU service for the compositor's calls,
`display_frames::GPU_ROUTE_SLOT` (91), as one row of `boot_routes::LATE` (optional, never
replaces a capability). No kernel code; the GPU service checks the sender.

## Added 2026-12-18 18:55Z: OP_LEND flag DEVICE_LARGE (ABI addition, named)

x17 v512 showed that the GPU service's loan of Display's frame spans (GPU_SLOT, 16.6 MB at
1080p) landed in its ordinary 128 MiB window, and `OP_VTD_FAULT_COUNTS` answers
`VTD_ACTIVE_LOANS` while that window has pages out, so every NVK kick failed afterwards.
`dma_lend::DEVICE_LARGE = 4` in OP_LEND's access word puts the loan in the caller's large
window (only a `LARGE_PDS` domain has one; others get `EXHAUSTED`). Rights, checks, the
loan record and OP_RETURN are unchanged. Not booted yet with the flag in use.
