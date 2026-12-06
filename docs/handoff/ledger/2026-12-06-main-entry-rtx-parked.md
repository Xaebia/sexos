# Main boot entry runs the RTX driver parked

- `:SexOS` gains `CMDLINE=gpu=dormant` and `servers/sexgpu-nv` (no NVGSP.PAK module: the
  service reads /EFI/SEXOS/NVGSP.PAK through Files after WAKE, 83d15e56e).
- Result on the x17: the RTX is parked and powered off at boot; HDMI plug-in (GPE 0x0f,
  v376), `gpu nvidia on` or a GPU user wakes it; Auto releases it cleanly when idle.
- Machines without an NVIDIA GPU: the kernel leases nothing (class_dma only for a leased
  NvidiaGpu), the service finds no device and exits.
- Recovery entries (no DMA protection, safe start, report, compact, 1280x800) stay without
  the GPU driver, so the discrete GPU stays off there. "SexOS with NVIDIA GPU" keeps the
  powered-at-boot path with its pack; "on demand" is now the same as the main entry and is
  kept as the last entry so a default pointing at it keeps working.
- Needs fw-on-wake-run1 to pass first.
