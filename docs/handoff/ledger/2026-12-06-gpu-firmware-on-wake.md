# 2026-12-06: GPU firmware on WAKE (no 38 MB boot module in the on-demand entry)

- The "SexOS with NVIDIA GPU on demand" entry no longer loads `firmware/NVGSP.PAK`.
  After WAKE, sexgpu-nv reads `/EFI/SEXOS/NVGSP.PAK` through Files into its own grown
  memory (`[nvidia.firmware.files]`), checks each file's pin as before, and boot copies
  the files into the DMA pool. The memory goes back when the run ends (release restarts it).
- ABI: `sex_pdx::fs::SERVICE_CLIENTS = [GPU_PD]` takes file-region index
  `SPINDLE_TARGETS.len()`; every program index moved up by one (`PROGRAM_INDEX_BASE`).
  New request kind `fs::GPU_FIRMWARE` (60; 56 is SAVE_VERSION): GPU service only, fixed ESP path, read only.
- Kernel: boot route GPU -> Files on `SLOT_STORAGE` (`boot_routes::Svc::Gpu`, `Ids` 17
  wide) and the GPU service's file region (skipped when sexgpu-nv is not spawned).
- sex-disk: `Fat::open_file` + `Fat::read_at` (ranged reads, host test).
- If the ESP has no pack, the service logs `files=pack_not_on_esp` and parks; Spindle
  `firmware nvidia` puts it there.
- Master port (2026-12-10, kernel + Files half): route, file region, Files request and the
  GPU service arena (`service_memory::reserve(sexgpu_id)`, for NVK ring loans). The
  sexgpu-nv reader and the limine entry change follow with the service PR. Proven on the
  x17 as fw-on-wake-run1 (image 378: 38,203,392 B in ~201 ms, gsp.ready ~2 s).
