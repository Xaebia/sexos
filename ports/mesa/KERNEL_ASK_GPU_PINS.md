# Kernel ask from the Mesa NVK port: program memory lent to the GPU at GiB scale

For the kernel train. Asked by lane L07 (thread "Port Mesa NVK for real Vulkan"),
agreed in shape with the RTX driver thread on 2026-12-05. No kernel code is written here.

## Why

In the agreed NVK contract (`ports/mesa/NVK_SERVICE_DESIGN.md`) a Vulkan memory object is the
program's own heap memory. The GPU service (PD 53) pins it and maps it into its own IOMMU
domain, so the GPU reads and writes it with no copy. The kernel already has almost exactly
this for Files' direct reads: `iommu::lend_client` (kernel/src/iommu.rs:973-1016), with program
consent through `OP_OFFER`, frames taken through `app_resources::heap_frames` under the program
table, and `end_client` (iommu.rs:1027) pointing a dead program's device addresses at a spare page.

## What differs from the Files case

| Today (Files direct read) | Needed for NVK |
| --- | --- |
| Lender (Files) lends to another driver through a shared region `slot` | The driver itself (PD 53) lends to its own domain for a caller it is watching (`app_lifecycle::watch`) |
| Device may only write the pages (`WRITE`) | Device reads and writes; a read-only loan is useful too |
| An offer is used up by one loan, loans are short (one read) | Loans live as long as the Vulkan object: minutes to hours |
| Window 128 MiB per domain (`WINDOW_BYTES`), 64 loans (`MAX_LOANS`), 4 KiB pages | First target 1 GiB per program and several programs: a few thousand loans or large extents. RTX thread measured IOMMU table frames at 572 of 1024 used at boot; 1 GiB of 4 KiB pages needs about 512 more, so the frame cap must rise or loans must use 2 MiB pages where the heap has them |
| Loan is one contiguous device range | Same is fine; the service maps device addresses into GPU page tables page by page |

## Rules the service relies on

1. The program must have offered exactly that range (consent), and only pages `grow` gave
   its live run qualify, as today.
2. While lent, a page is not freed, shrunk away, remapped or handed to Denim. Today
   `heap_frames` refuses Denim-held pages and `iommu::lent` exists for this check; please
   confirm heap shrink and `retire` also refuse or wait.
3. When the run ends the device addresses go to the spare page until the service gives the
   loan back (after its own semaphore release proves the GPU is done). The loan record must
   outlive the program's run for that reason.
4. Quotas are per program and global, exhaustion fails closed.

## Host tests this lane can supply

A model of offer, lend, exit and give-back orderings for `fuzz/models` once the shape is
accepted, and the Mesa-side allocator that makes only page-aligned, grow-backed objects.

## Status & Resolution (2026-12-18)

1. **Core `OP_LEND_SELF` mechanism landed (`spec/kernel_budget/2026-12-06-gpu-memory-loan.toml`):**
   - `crates/sex-pdx/src/dma_lend.rs` and `kernel/src/iommu.rs` now implement `OP_LEND_SELF`
     for `LARGE_PDS = [GPU_PD]` (`PD 53`), with:
     - `LARGE_WINDOW_BYTES = 4 GiB`
     - `LARGE_LOANS = 1024`
     - `SELF_STEP = 16 MiB` (`PIN_MAX_PAGES = 4096` per `v3::MemPin`)
     - `CLIENT_BYTES = 2 GiB` per-program loan ceiling
     - `end_client` redirecting dead runs' device addresses to the BOOT-allocated sink page.
   - `crates/sex-satin/src/heap.rs` (`MultiSlabAllocator`) sub-allocates inside `16 MiB`
     `v3::MemPin` sysmem slabs and `v3::VramAlloc` VRAM slabs, staying cleanly within the
     `16 MiB` `SELF_STEP` and `2 GiB` `CLIENT_BYTES` limits.

2. **Remaining GiB-scale / 2 MiB huge-page ask (depends on `#1514` / `#1525`):**
   - `kernel/src` is currently at its exact budget (`28,553 / 28,553` lines; `scripts/kernel_size.py`),
     and `crates/sex-iommu/src/table.rs` only maps 4 KiB leaf PTEs (`512` PTE allocations per
     2 MiB). Additionally, `crates/sex-gpu-nv/src/vas_map.rs` caps `MAX_PINS = 64` (`1 GiB`
     total across `16 MiB` pins).
   - Supporting **2 MiB IOMMU superpage GPU DMA loans** (`Table::map_huge_2m` in
     `crates/sex-iommu/src/table.rs` + `kernel/src/iommu.rs` contiguous-2MiB fast path), raising
     `CLIENT_BYTES` beyond `2 GiB`, and scaling `vas_map::MAX_PINS` past `64` remain tracked on
     **#1514 / #1525** (coordinated with a kernel budget slot).
