# SexOS Native NVIDIA Ampere (`GA10x` / `SM86`) Compute Integration Plan

## Goal

Extend SexOS's native NVIDIA driver stack (`crates/sex-gpu-nv` + `servers/sexgpu-nv`) from GSP-RM boot (stage N4c) to full bare-metal Ampere compute (`0xC7C0`) and DMA copy (`0xC7B5`) execution, enabling native GPU-accelerated LLM inference kernels without Linux, `nvidia.ko`, or CUDA.

The low-level, `#![no_std]`, zero-dependency building blocks derived from `alesha-pro/llm.asm` (`00-engine/baremetal/drivers/nvidia_ga10x/`, MIT) and NVIDIA's MIT/GPL open headers are now implemented and host-tested in `crates/sex-gpu-nv/src/`:

| Module | Responsibility | Key Types / APIs |
| --- | --- | --- |
| `crates/sex-gpu-nv/src/gmmu.rs` | Ampere GMMU v2 49-bit 5-level page tables (PD3/PD2/PD1/PD0/PTE) | `VaIndices`, `Pte`, `Pde`, `DualPde`, `PageTableArena` (`map_4k`, `map_2m`, `walk`) |
| `crates/sex-gpu-nv/src/pushbuf.rs` | GPFIFO ring entries (`GP_ENTRY0`/`GP_ENTRY1`) & FIFO method packets | `GpFifoEntry`, `MethodHeader`, `PushBuf` (`set_object`, `init_compute_subchannel`, `dma_copy_linear`, `launch_qmd`, `semaphore_release64`) |
| `crates/sex-gpu-nv/src/qmd.rs` | `0xC7C0` 256-byte `QMD_V03_00` compute launch descriptor | `QmdV03_00` (CTA raster/thread dims, 49-bit program VA + prefetch, SMEM/regs/barriers, CB0..7, `RELEASE0`/`RELEASE1`, `DEPENDENT_QMD0` chaining) |

---

## End-to-End Bring-Up Pipeline (`servers/sexgpu-nv` + `crates/sex-gpu-nv`)

```text
1. GSP-RM Boot (existing)
   boot::boot() -> rm::Session::new() -> static_info() -> open_device()
        │
        ▼
2. Externally-Owned VA Space + GMMU v2 (gmmu.rs)
   RM_ALLOC(FERMI_VASPACE_A = 0x90F1, IS_EXTERNALLY_OWNED, 49-bit VA)
   PageTableArena::init(dma_pool, bus_base, SysmemCoherent, UvmVolatile)
   map_4k(GPFIFO / pushbuf / QMD / code / lmem -> coherent sysmem, volatile=true)
   map_2m(VRAM tensor & KV-cache arenas        -> VideoMemory,     volatile=false)
   RPC_SET_PAGE_DIRECTORY(fn 54, pd3_bus_addr, num_entries=4, flags=SYSMEM_COH|ALL_CHANNELS)
        │
        ▼
3. Channel Group, Context Share & Engines (rm.rs extension)
   RM_ALLOC(KEPLER_CHANNEL_GROUP_A = 0xA06C, ENGINE_TYPE_GRAPHICS)
   RM_ALLOC(FERMI_CONTEXT_SHARE_A  = 0x9067, hVASpace, subctx=0 SYNC)
   RM_ALLOC(AMPERE_CHANNEL_GPFIFO_A = 0xC56F, gpFifoOffset, entries=4096, instanceMem, userdMem)
   RM_ALLOC(AMPERE_COMPUTE_B = 0xC7C0)  ──▶ subc 1
   RM_ALLOC(AMPERE_B         = 0xC797)  ──▶ required on first boot for GR golden context
   RM_ALLOC(AMPERE_DMA_COPY  = 0xC7B5)  ──▶ subc 4 (GRCE on same channel)
   RM_CONTROL(GR_CTX_BUF_INFO 0x20800A32) + map ctx buffers + RM_CONTROL(PROMOTE_CTX 0x2080012B)
   RM_CONTROL(GPFIFO_SCHEDULE 0xA06C0101, bEnable=1)
   RM_CONTROL(GET_WORK_SUBMIT_TOKEN 0xC36F0108) -> work_submit_token
   TLB invalidate (NV2080_CTRL_DMA_INVALIDATE_TLB 0x20802502 / PRI hub flush)
        │
        ▼
4. Subchannel Initialization (pushbuf.rs)
   PushBuf::init_compute_subchannel(SUBC_COMPUTE, shmem_win, lmem_win, lmem_va, lmem_sz, max_sm)
   PushBuf::set_object(SUBC_COPY, CLASS_AMPERE_DMA_COPY)
   PushBuf::semaphore_release64(sem_va, seq, wfi=true) + non_stall_intr()
   Write GpFifoEntry -> GPFIFO[put], update USERD[140] (GP_PUT), write BAR0[0x00BB_0090] = token
        │
        ▼
5. DMA Weight Staging & Compute Execution (pushbuf.rs + qmd.rs)
   Upload weights/code: PushBuf::dma_copy_linear(SUBC_COPY, vram_va, stage_sysmem_va, bytes)
   Build QmdV03_00::new_sm86(): program_address, cta_raster, cta_thread_dim, regs, shmem, CB0..7
   Optional multi-kernel graph: link QMD[i] -> QMD[i+1] via set_dependent_qmd0(),
   tail QMD sets set_release0(tail_flag_va, seq, sysmembar=true)
   Kick once: PushBuf::launch_qmd(SUBC_COMPUTE, root_qmd_va, INV_ALL_CACHES) -> BAR0 doorbell
   Poll host-coherent 64-bit semaphore until == seq
```

---

## Key Hardware Constraints & Ordering Rules (from `llm.asm` RTX 3090 / GA10x)

1. **`SET_PAGE_DIRECTORY` before `FERMI_CONTEXT_SHARE_A`**: For `IS_EXTERNALLY_OWNED` VA spaces (`0x90F1` flags `0x08`), the GMMU v2 PD3 root must be bound before allocating `FERMI_CONTEXT_SHARE_A` (`0x9067`).
2. **GR Context Promotion Order**: Query `GR_CTX_BUF_INFO` (`0x20800A32`) after channel creation, map all secondary/global buffers (`PATCH`, `BUNDLE_CB`, `PAGEPOOL`, `ATTRIBUTE_CB`, `RTV_CB_GLOBAL`, `GFXP_*`, `FECS_EVENT`, `PRIV_ACCESS_MAP`) with `16 MiB` VA stride, and place `MAIN` (`bufferId = 0`, `+2 MiB` mapped headroom) **last** in `PROMOTE_CTX` (`0x2080012B`) so FECS golden context initialization sees valid secondary pointers.
3. **GPFIFO & QMD VA Window**: `GP_ENTRY0`/`GP_ENTRY1`, `SEND_PCAS_A`, `DEPENDENT_QMD0_POINTER`, and `RELEASE0`/`RELEASE1` use 40-bit GPU VAs (`< 1 TiB`). Keep control rings, pushbuffers, QMDs, and semaphores in a low 40-bit VA region (e.g. `0x0010_0000_0000`), while large VRAM tensor/weight arenas can live at higher 2 MiB-aligned VAs (`0x0020_0000_0000+`).
4. **Coherency**: Control buffers in host RAM use `PteAperture::SysmemCoherent` with `volatile = true`; GDDR6X VRAM weight/activation buffers use `PteAperture::VideoMemory` with `volatile = false` (GPU L2 cacheable).

---

## Next Milestones for `servers/sexgpu-nv` -> Native SexOS LLM Inference

1. **RM Compute Channel Helpers (`crates/sex-gpu-nv/src/rm.rs`)**: Add typed builders for `FERMI_VASPACE_A`, `RPC_SET_PAGE_DIRECTORY` (fn 54), `KEPLER_CHANNEL_GROUP_A`, `FERMI_CONTEXT_SHARE_A`, `AMPERE_CHANNEL_GPFIFO_A`, `PROMOTE_CTX`, `GPFIFO_SCHEDULE`, and `GET_WORK_SUBMIT_TOKEN`, with host tests pinning offsets against open-gpu-kernel-modules 535.113.01.
2. **Smoke Kernel in `servers/sexgpu-nv`**: Run a minimal 256-thread SM86 SASS smoke kernel writing to a 2 MiB VRAM page, copy back via `0xC7B5` DMA into coherent sysmem, and verify output on real GA104/GA102 hardware.
3. **Zero-Copy LLM Compute Service**: Expose buffer allocation (`map_2m` VRAM + `0xC7B5` upload), kernel launch (`QmdV03_00`), and baked `DEPENDENT_QMD0` decode-chain execution over SexOS IPC so native LLM runtimes can stream a full transformer layer forward pass with a single BAR0 doorbell write.
