# NVK on SexOS: large device-local memory in VRAM

x17 v617: Fernbank drew at ~6.5 s a frame with ~111 pins of 16 MiB (1.7 GB)
bound as system memory, while VRAM use stayed at 15 MB. The NVKMD back end
took VRAM only for objects of at most 16 MiB (the service's limit per
VRAM_ALLOC), and wgpu allocates 64-256 MiB device-local blocks, so all of
them fell back to pinned system pages read over PCIe.

`nvkmd_sexos_alloc_mem` now backs any device-local, never-mapped object with
VRAM in 16 MiB pieces, laid out like a large heap object (piece i at
i * 16 MiB), all or nothing; short of VRAM it still falls back to system
memory. Host test: `make -C ports/mesa check-mesa` (model VRAM with a budget:
40 MiB -> 3 VRAM pieces bound; a second 40 MiB over budget -> system memory,
pieces given back).
