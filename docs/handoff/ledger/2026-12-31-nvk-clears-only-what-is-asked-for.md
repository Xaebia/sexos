# NVK: an application's memory is only cleared when it asks

Date: 2026-12-31

## What happened

Since freed memory is kept for the next allocation, a background thread ("nvkwash") clears it.
In Doom on the x17 (v676, `[crossdress.vk.memory]`) that was 588 blocks of 16 MiB a second:
9,408 MiB/s, 528 ms of every second on one CPU core, and as much memory bandwidth. That thread
is the helper that slowed the game when it sat on the other half of the game's core.

Nobody needs those zeros. vkd3d-proton (libs/vkd3d/memory.c, v3.0.1) takes a 16 MiB block for
small resources, frees it when it is empty, and asks for it with
`D3D12_HEAP_FLAG_CREATE_NOT_ZEROED`: "sub-allocations are always explicitly cleared if needed on
the outside". Where it does need zeros it sets `VK_MEMORY_ALLOCATE_ZERO_INITIALIZE_BIT_EXT`.

## Change

- `NVKMD_MEM_ZERO`: `vkAllocateMemory` passes that request to the back end.
- The back end clears a freed object only if its last owner needed zeros. That is every
  allocation of NVK itself, and an application's only when it asked. Without the request an
  application may get back what the same process left there, as Vulkan allows.
- `nvkmd_mem.zeroed` tells NVK that a kept object is already zero, so it isn't cleared twice.
- `crossdress-vk` prints `[crossdress.vk.memory]` (blocks cleared, MiB, time, reused, fresh) and
  `[crossdress.vk.cores]` (the game's core and every busy core) once a second.
- `crossdress-vk --no-bind-cache` turns the bind cache of #1750 off, to compare. Its environment
  variable can't be set on SexOS: `--env` reaches only the Windows program.

## Checks

`test_nvkmd` with the address sanitizer: 50 rounds of a block without the request are never
cleared (one fresh, 49 reused), with it the block is zero at any stage of the washer, and NVK's
own memory stays zero as before.

x17: not run yet. Expected in Doom: `washes` and `wash_mib` near 0, `fresh` as before, no second
thread of the game host at 40 to 50 %, and the same picture.
