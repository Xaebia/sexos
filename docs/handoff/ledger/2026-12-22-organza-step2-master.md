# Organza step 2 on master: Display's program windows composed by the RTX 2D engine

- sexdisplay feature `organza-desktop` (off by default): program window rows drawn straight
  into the frame are deferred during the body pass and handed to PD53 as one scene page
  (kernel #1532 SCENE_SLOT) over display_frames::GPU_ROUTE_SLOT (#1535); app pages are
  offered with dma_lend::offer_shown. The first 3 GPU frames are compared word by word
  with the CPU copy; any difference turns the link off. Missing answers pause the link
  1..8 s and it keeps asking (PD53 goes away on every RTX release).
- sexgpu-nv feature `organza-service` (off by default): Organza is an internal client of
  the NVK v3 lane (Service::open_internal etc.), DMA from the tail's end
  (LiveNvkV3::take_dma). Frames are lent with DEVICE_LARGE (a small-window loan stops every
  NVK wait, x17 v512). All loans go back before close_for_release; a lane rebuild under it
  returns them and Organza answers GPU_LOST.
- Internal clients don't count as NVK clients (no release busy, x17 v530).
- GPU firmware devinit (GFW) wait before PFB/WPR2 reads after a cold wake, as nouveau
  tu102_devinit_wait (x17 v516 refused a fresh card: WPR2 hi=0xe00).
- park() repeats PD53's last 6 log lines; release-busy answers logged 1 per 256.
- x17 proof (test line on the lanes-on-1539 base): v515 and v531 frames composed on the RTX,
  3x check same_all=223389; v524 cold wake + 5/5 off/on; v530 forced reset recovered.

## dGPU broker retry wait (x17 v606)
After a holder answered a release busy, mode Off asked again on every broker tick
(about 4000 driver_busy lines on x17 v606, which pushed earlier lines out of the boot log).
`Policy::kept` now sets `kept_until = now + KEPT_RETRY_MS` and `idle_over` waits for it in
every mode. Host test `mode_off_asks_a_busy_holder_again_only_a_minute_later`.
