# SexOS Non-POSIX SASOS Media Pipeline Architecture

**Status:** Architectural Blueprint & Protocol Specification (`filmcraft-gpu::sexos_gpu` v1)  
**Scope:** Splicy Studio (NLE / VJ Compositor) ↔ Moan (DAW / Audio Engine) ↔ Cabaret (Live Broadcast & Recorder) ↔ Ring-3 GPU Servers (`sexgpu-nv`, `sex-gpu-amd-accel`, `sex-gpu-intel`) ↔ `sexdisplay`  
**Reference Implementation:** [`apps/splicy-studio/shims/filmcraft-gpu/src/sexos_gpu.rs`](../../apps/splicy-studio/shims/filmcraft-gpu/src/sexos_gpu.rs)

---

## 1. Executive Summary: Why Non-POSIX SASOS Beats Linux, macOS, and Windows for Live Media

Traditional desktop operating systems (Linux, macOS, Windows) isolate media applications using **per-process virtual address spaces** (`CR3` / ASID switches), **POSIX file descriptors / pipes / sockets**, and **kernel-resident drivers**. Chaining an NLE, a DAW, a GPU compositor, and a live broadcast studio at 4K60 or 4K120 incurs a severe structural tax:

| Bottleneck | Linux / macOS / Windows (POSIX / Multi-VAS) | SexOS (Non-POSIX SASOS) |
|---|---|---|
| **Address Spaces** | Separate page tables per process; passing a 4K frame requires `shm`/`memfd`/`dma-buf`/`IOSurface` handle marshalling + page-table remapping + TLB shootdowns. | **One `GLOBAL_VAS` translation** across all cores (`SMP_SECOND_TRANSLATION_ROOT`, `ARCHITECTURE.md` §0). A 64-bit VA names the exact same byte in Splicy, Moan, Cabaret, `sexgpu-nv`, and `sexdisplay`. |
| **Domain Switching** | Full context switch + CR3/ASID reload + TLB/cache pressure (microseconds). | **Hardware PKU** (~20-cycle `WRPKRU` domain switch inside ring 0; ring-3 binaries strictly forbidden from containing `WRPKRU`/`XRSTOR`). Planned D2 adds per-core PCID permission views while keeping one translation. |
| **Storage → App Ingest** | NVMe DMA → kernel page cache → `read()` copy into user heap (or complex `O_DIRECT` + `io_uring` buffer registration). | **`SYS_DMA = 90` (`OP_OFFER` + `OP_LEND_CLIENT`)**: app offers a 4 KiB-aligned `GLOBAL_VAS` heap slice; `sexfiles` lends it through the IOMMU so NVMe writes directly into the frame ring with zero CPU copy. |
| **App → GPU Dispatch** | User space → Vulkan/Metal/DX12 validation & command-buffer serialization → `ioctl` kernel DRM/KMD → ring submission. | **`PDX_CALL` (syscall 0, opcode + 3 words)** + 96-byte `"SXGP"` v1 packet to ring-3 `sexgpu-nv` (`0xC7C0` QMD + `0xC56F` GPFIFO on coherent sysmem PD3) carrying raw `GLOBAL_VAS` pointers. |
| **NLE ↔ DAW ↔ Broadcast** | Offline WAV bounces, JACK/PipeWire/CoreAudio copies, virtual webcams, NDI/Syphon/Spout frame copies. | **Lock-free SPSC `SexMediaRing`**: 48-byte descriptors pass `GLOBAL_VAS` pointers + PKU capability slot + UiIR `sequence`/`epoch` with **zero copies and zero WAV exports**. |
| **Scheduling & Frame Pacing** | CFS/EEVDF or best-effort priorities; audio/video jitter spikes under background load. | **`SYS_SCHED = 104` (`sched::deadline(period_us)`)**: earliest-deadline-first class (500 µs–100 ms, 50% per-core 10 ms admission cap), partner handoff slot, `sexdisplay` & `sexbell` in deadline class from boot. |
| **Frame Ordering & Tearing** | Ad-hoc fence polling; dropped or out-of-order frames silently desynchronize A/V. | **UiIR Determinism (`ARCHITECTURE.md` §0 & §1.4)**: contiguous per-sender `sequence` and non-decreasing `epoch` verified at every consumer; Display commits one immutable scene per drain. |

---

## 2. End-to-End Zero-Copy `GLOBAL_VAS` Dataflow

Every frame and audio quantum stays pinned at its original 4 KiB-aligned `GLOBAL_VAS` virtual address from NVMe ingest through GPU compute, audio sync, broadcast encode, and Display scanout. Only compact descriptors (`DmaLoanSlot`, 96-byte `SexGpuComputePacket`, 48-byte `MediaRingEntry`) move between protection domains.

```mermaid
flowchart LR
    NVMe["NVMe SSD<br/>sexdrive (Domain 2)"]
    Files["sexfiles (Domain 11)<br/>SYS_DMA=90 OP_LEND_CLIENT"]
    Ring["SexDmaFrameRing<br/>GLOBAL_VAS (4 KiB aligned)<br/>128 MiB IOMMU Window / 64 Loans"]
    Splicy["Splicy Studio<br/>NLE & VJ Compositor<br/>SexRtPacer (SYS_SCHED=104)"]
    GpuNv["sexgpu-nv (Ring-3 GPU Server)<br/>0xC7C0 QMD + 0xC56F GPFIFO<br/>Coherent Sysmem PD3"]
    Moan["Moan DAW<br/>48 kHz / 128-sample (2,667 us)<br/>SexMediaRing SPSC"]
    Cabaret["Cabaret Broadcast Studio<br/>Live Encode & Recorder<br/>SexMediaRing SPSC"]
    Display["sexdisplay (Domain 1, Key 1)<br/>UiIR Immutable Scene Commit<br/>(Snapshot -> Swap -> Scanout)"]
    Bell["sexbell (Domain 10, Key 4)<br/>Deadline Audio Sink"]

    NVMe -- "IOMMU DMA Write<br/>(Zero CPU Copy)" --> Ring
    Splicy -- "OP_OFFER (VA, bytes)" --> Files
    Files -- "Device IOVA Loan" --> NVMe
    Ring -- "GLOBAL_VAS src_a/src_b/dst VAs" --> Splicy
    Splicy -- "PDX_CALL + 96B SXGP v1<br/>(PKU Badge + VAs)" --> GpuNv
    GpuNv -- "In-Place Compute Write<br/>(0xC7C0 / 0xC7B5)" --> Ring
    Splicy -- "48B MediaRingEntry<br/>(VA + Cap Slot + UiIR Seq/Epoch)" --> Cabaret
    Moan -- "48B AudioPcmBlock<br/>(Zero WAV Export)" --> Splicy
    Moan -- "Live Master Bus VA" --> Cabaret
    Moan -- "Deadline Audio Ring" --> Bell
    Splicy -- "UiIR Scene Commit" --> Display
```

---

## 3. Core Primitives (Pinned to SexOS Kernel & Crate ABIs)

### 3.1 `SexDmaFrameRing` — IOMMU DMA Lending (`crates/sex-pdx/src/dma_lend.rs`)

SexOS exposes IOMMU-enforced zero-copy DMA through **`SYS_DMA = 90`**:
- **`OP_OFFER` (5)**: Splicy offers a 4 KiB-aligned slice of its own `GLOBAL_VAS` heap (`rsi = va`, `rdx = bytes`).
- **`OP_LEND_CLIENT` (3)**: `sexfiles` lends that offered slice to `sexdrive`'s IOMMU domain, receiving a hardware `device_address` (IOVA).
- **`OP_LEND` (1) / `OP_RETURN` (2)**: GPU/storage servers map and unmap capability regions with explicit `DEVICE_READ` (1) / `DEVICE_WRITE` (2) rights.
- **Fail-Closed Quarantine (`UNCERTAIN = u64::MAX - 3`)**: If `OP_RETURN` cannot confirm the IOMMU TLB flush, `SexDmaFrameRing::mark_uncertain()` permanently quarantines the slot and its window bytes so the device address is never reused.

#### 128 MiB IOMMU Window (`DMA_WINDOW_BYTES`) & 64-Loan (`DMA_MAX_LOANS`) Slot Sizing

| Resolution & Format | Raw Frame Size | 4 KiB Page-Aligned Stride | Pages / Frame | Max Slots in 128 MiB Window | Limiting Factor |
|---|---:|---:|---:|---:|---|
| 640×360 YUV420p8 | 345,600 B | 348,160 B | 85 | **64** | `DMA_MAX_LOANS` |
| 1080p (1920×1080) YUV420p8 | 3,110,400 B | 3,112,960 B | 760 | **43** | `DMA_WINDOW_BYTES` |
| 1080p (1920×1080) RGBA8 | 8,294,400 B | 8,294,400 B | 2,025 | **16** | `DMA_WINDOW_BYTES` |
| **4K (3840×2160) YUV420p8** | 12,441,600 B | 12,443,648 B | 3,038 | **10** | `DMA_WINDOW_BYTES` |
| 4K (3840×2160) YUV420p10 (P010) | 24,883,200 B | 24,883,200 B | 6,075 | **5** | `DMA_WINDOW_BYTES` |
| **4K (3840×2160) RGBA8** | 33,177,600 B | 33,177,600 B | 8,100 | **4** | `DMA_WINDOW_BYTES` |
| 4K (3840×2160) RGBA16F (HDR10) | 66,355,200 B | 66,355,200 B | 16,200 | **2** | `DMA_WINDOW_BYTES` |

At 4K60, **10 YUV420p8 slots** give 166.7 ms of zero-copy decode lookahead, and **4 RGBA8 slots** support full quadruple-buffered compositing (1 ingesting, 1 GPU-compositing, 1 Cabaret-encoding, 1 Display-scanning) inside a single 128 MiB IOMMU window.

### 3.2 `SexGpuComputePacket` (`"SXGP"` v1) — Direct Ring-3 GPU Submission

Instead of linking a multi-megabyte Vulkan/Mesa/wgpu runtime into Splicy's ≤ 32 MiB SexOS PIE binary, `filmcraft-gpu::sexos_gpu` encodes a fixed **96-byte** `"SXGP"` v1 binary packet:

- **Header (32 B):** `magic` (`"SXGP"`), `version` (`1`), `target` (`NvidiaQmd = 1`, `AmdPm4 = 2`, `IntelBlit = 3`), `flags` (`ZERO_COPY_GLOBAL_VAS | SYNC_FENCE`), `pku_domain_badge`, `op_code` (0–8 matching `GpuOp`), `sub_mode`, `width`, `height`, and 32-bit FNV-1a `checksum`.
- **Zero-Copy `GLOBAL_VAS` Pointers (24 B):** `src_a_va`, `src_b_va`, `dst_va`.
- **Shader Uniforms & Fence (40 B):** 8 × `f32` (`p0..p3`, `rgba`) + `fence_seq: u64`.

On NVIDIA Ampere/Ada (`crates/sex-gpu-nv/src/compute_rm.rs`), `sexgpu-nv` owns an externally-managed 49-bit GMMU v2 VA space (`AMPERE_VA_SPACE_SIZE = 1 << 49`) with a coherent sysmem PD3 root (`SET_PD_FLAGS_SYSMEM_COH_ALL_CHANNELS = 0x09`). Upon receiving `"SXGP"` v1 via `PDX_CALL`, `sexgpu-nv` validates the caller's capability/PKU badge, writes the QMD (`0xC7C0` `CLASS_AMPERE_COMPUTE_B`) and optional GRCE copy (`0xC7B5` `CLASS_AMPERE_DMA_COPY_A`) into the `0xC56F` GPFIFO ring, and rings the work-submit token doorbell — with **zero kernel DRM `ioctl` overhead** and **zero staging-buffer copies**.

### 3.3 `SexMediaRing` — Splicy ↔ Moan ↔ Cabaret Live `GLOBAL_VAS` Fabric

`SexMediaRing` is a lock-free SPSC ring (power-of-two capacity `2..=256`, matching SexOS's 256-entry ring conventions) carrying 48-byte `MediaRingEntry` descriptors:
- `buffer_va: u64` (non-null `GLOBAL_VAS` pointer)
- `byte_len: u32`, `pku_cap_slot: u16` (`< 1024`), `kind` (`VideoFrame | AudioPcmBlock | ControlEvent`), `sender_domain: u32`
- `sequence: u64` (strictly contiguous per-sender `0, 1, 2, ...`)
- `epoch: u64` (monotonically non-decreasing)
- `pts_ns: u64` (drift-free rational presentation timestamp)

Both producer and consumer enforce SexOS's **UiIR determinism invariant** (`ARCHITECTURE.md` §0 & §1.4): any sequence gap or epoch regression is rejected immediately, guaranteeing deterministic frame-accurate A/V lock between Splicy's timeline, Moan's live audio stems, and Cabaret's broadcast encoder without ever exporting a WAV file or copying a single pixel over a POSIX pipe.

### 3.4 `SexRtPacer` — Deterministic Real-Time Scheduling (`crates/sex-pdx/src/sched.rs`)

`SYS_SCHED = 104` (`sched::deadline(period_us)`) places a media thread into SexOS's earliest-deadline-first (EDF) scheduler class (clamped to `500 µs ..= 100 ms`, capped at 50% of one core per 10 ms window = `5,000 µs / 10 ms`). `SexRtPacer` computes exact rational, drift-free nanosecond deadlines and tracks jitter headroom across all production cadences:

| Cadence | Exact Rational Rate | `sched::deadline(period_us)` | 10 ms Window RT Cap Check (`<= 5,000 us` & `<= 50%`) |
|---|---|---:|---|
| Cinema 23.976 fps | `24000 / 1001` Hz | `41,708 µs` | Up to `5,000 µs` CPU burst per 10 ms window |
| Cinema 24 fps | `24 / 1` Hz | `41,667 µs` | Up to `5,000 µs` CPU burst per 10 ms window |
| Broadcast 29.97 fps | `30000 / 1001` Hz | `33,367 µs` | Up to `5,000 µs` CPU burst per 10 ms window |
| Broadcast 30 fps | `30 / 1` Hz | `33,333 µs` | Up to `5,000 µs` CPU burst per 10 ms window |
| Live 60 fps | `60 / 1` Hz | `16,667 µs` | Up to `5,000 µs` CPU burst per 10 ms window |
| ProMotion / VJ 120 fps | `120 / 1` Hz | `8,333 µs` | Up to `4,166 µs` CPU work per frame |
| **Moan Audio 48 kHz / 128** | `48000 / 128` Hz (375 Hz) | `2,667 µs` | Up to `1,333 µs` DSP work per quantum |
| Moan Ultra-Low 48 kHz / 64 | `48000 / 64` Hz (750 Hz) | `1,333 µs` | Up to `666 µs` DSP work per quantum |

---

## 4. Memory-Bandwidth Analysis (4K60 & 4K120 Live Pipeline)

Workload: **1× 4K RGBA8 live composite + 1× 4K YUV420 decode ingest → GPU VJ FX → Cabaret live broadcast + Display scanout**.  
Frame sizes: 4K RGBA8 = **33.18 MB** (`1.99 GB/s` at 60 fps, `3.98 GB/s` at 120 fps); 4K YUV420p8 = **12.44 MB** (`0.75 GB/s` at 60 fps, `1.49 GB/s` at 120 fps).

| Pipeline Stage | POSIX / Linux / macOS / Windows Copies | SexOS SASOS Copies | 4K60 Bandwidth (POSIX vs SexOS) | 4K120 Bandwidth (POSIX vs SexOS) |
|---|---|---|---|---|
| 1. NVMe → App Frame Buffer | 2× (NVMe DMA → page cache → `read()` copy) | **1×** (NVMe IOMMU DMA directly into `OP_OFFER` `GLOBAL_VAS` ring) | 1.49 GB/s vs **0.75 GB/s** | 2.99 GB/s vs **1.49 GB/s** |
| 2. App → GPU Compute Input | 1× (host staging upload / `memcpy` to mapped BO) | **0×** (`sexgpu-nv` reads coherent `GLOBAL_VAS` directly via GMMU v2) | 1.99 GB/s vs **0.00 GB/s** | 3.98 GB/s vs **0.00 GB/s** |
| 3. GPU Composite Output | 1× (GPU write to VRAM + 1× readback to host) | **1×** (in-place GPU write to `dst_va` in `SexDmaFrameRing`) | 3.98 GB/s vs **1.99 GB/s** | 7.96 GB/s vs **3.98 GB/s** |
| 4. Splicy → Cabaret Handoff | 1–2× (pipe / shm / virtual cam / NDI copy) | **0×** (48-byte `SexMediaRing` pointer + PKU cap slot) | 3.98 GB/s vs **0.00 GB/s** | 7.96 GB/s vs **0.00 GB/s** |
| 5. Splicy → Compositor Scanout | 1× (Wayland/X11/DWM compositor blit copy) | **0×** (UiIR immutable scene swap to `sexdisplay`) | 1.99 GB/s vs **0.00 GB/s** | 3.98 GB/s vs **0.00 GB/s** |
| **Total DRAM Traffic** | **6–7 full-frame copies** | **2 physical touches (zero CPU copies)** | **13.43 GB/s vs 2.74 GB/s (4.9× less)** | **26.87 GB/s vs 5.47 GB/s (4.9× less)** |

---

## 5. Deterministic End-to-End Latency Budgets (4K60 & 4K120)

Target budgets assume a 3.5 GHz x86_64 host with hardware PKU, IOMMU, NVMe Gen4, and Ampere/Ada GPU running `sexgpu-nv`.

| Stage | Mechanism on SexOS | 4K60 Budget (`16,667 µs`) | 4K120 Budget (`8,333 µs`) | Audio Quantum (`2,667 µs`) |
|---|---|---:|---:|---:|
| **1. Scheduler Wakeup** | `SYS_SCHED = 104` EDF + partner handoff slot | `15 µs` | `15 µs` | `15 µs` |
| **2. NVMe Frame Ingest** | `SYS_DMA = 90` (`OP_OFFER` + `OP_LEND_CLIENT`) | `450 µs` | `450 µs` | — |
| **3. IPC + PKU Switch** | `PDX_CALL` (≤ 1,000 cycles Phase 2) + ~20-cycle `WRPKRU` | `< 1 µs` | `< 1 µs` | `< 1 µs` |
| **4. GPU Compute / FX** | `"SXGP"` v1 → `sexgpu-nv` `0xC7C0` QMD + `0xC56F` GPFIFO | `4,200 µs` | `3,100 µs` | — |
| **5. Audio DSP (Moan)** | Lock-free `SexMediaRing` 128-sample block | — | — | `850 µs` |
| **6. Splicy → Cabaret** | `SexMediaRing` SPSC 48-byte push/pop (UiIR verified) | `< 1 µs` | `< 1 µs` | `< 1 µs` |
| **7. Display Commit** | `sexdisplay` UiIR atomic drain + scanout flip | `350 µs` | `350 µs` | — |
| **Total Active Work** | | **`5,017 µs`** | **`3,917 µs`** | **`867 µs`** |
| **Jitter Headroom** | Tracked by `SexRtPacer::jitter_reserve_us` | **`11,650 µs` (69.9%)** | **`4,416 µs` (53.0%)** | **`1,800 µs` (67.5%)** |

All three pipelines sit comfortably under SexOS's kernel deadline admission cap (50% of one core per 10 ms window) while leaving >50% slack for multi-layer FX spikes.

---

## 6. Security & Isolation Invariants

1. **Address ≠ Authority (`ARCHITECTURE.md` §0):** Knowing a `GLOBAL_VAS` address in `SexGpuComputePacket` or `MediaRingEntry` grants zero access. The kernel validates the domain's capability slot on every `PDX_CALL` and `SYS_DMA` invocation.
2. **Hardware PKU Enforcement:** Ring-3 code in Splicy, Moan, Cabaret, and `sexgpu-nv` is statically verified free of `WRPKRU`/`XRSTOR` (`sex_pdx::program_code`, `scripts/key_bytes.py`). Only ring 0 transitions `PKRU`.
3. **IOMMU Containment:** `sexdrive` and `sexgpu-nv` devices can reach only actively lent 4 KiB pages within their 128 MiB window. Unreturned or `UNCERTAIN` loans fail closed and never alias freed heap pages.
4. **Memory-Safe Protocol Layer:** `apps/splicy-studio/shims/filmcraft-gpu/src/sexos_gpu.rs` enforces `#![forbid(unsafe_code)]`, deterministic checksum verification on `"SXGP"` packets, and strict UiIR sequence/epoch checking on `SexMediaRing`.

---

## 7. Implementation Milestones

| Milestone | Scope | Status |
|---|---|---|
| **M1 — Protocol & Ring Primitives** | `SexDmaFrameRing`, `"SXGP"` v1 `SexGpuComputePacket`, `SexMediaRing`, and `SexRtPacer` implemented in pure `#![forbid(unsafe_code)]` Rust in `filmcraft-gpu/src/sexos_gpu.rs` with full unit test coverage on both desktop and `target_os = "hermit"`. | **Complete** |
| **M2 — `sexgpu-nv` `"SXGP"` v1 Consumer** | Wire `servers/sexgpu-nv` to accept 96-byte `"SXGP"` v1 packets over `PDX_CALL`, translate `op_code` 0–8 into Ampere `0xC7C0` QMD dispatches using `GLOBAL_VAS` coherent sysmem PD3 addresses, and return completion fences. | Planned |
| **M3 — Live `SexMediaRing` A/V Fabric** | Pair BOOT/program-record shared ring pages between Splicy, Moan, and Cabaret; replace offline WAV bounce and frame-export paths with live 48-byte `MediaRingEntry` descriptors. | Planned |
| **M4 — `sched.rs` Deadline & UiIR Scanout** | Register Splicy's playback loop and Moan's audio engine via `sex_pdx::sched::deadline(period_us)` (`SYS_SCHED = 104`) and publish Splicy's output directly to `sexdisplay` as a UiIR stream. | Planned |
| **M5 — Kernel Redesign Uplift (D1 / D2 / Phase 2)** | Adopt runtime capability minting (D1) for dynamic Splicy↔Cabaret session grants, per-core PCID permission views (D2) for multi-core parallel program rows, and Phase 2 ≤ 1,000-cycle endpoint IPC. | Planned (tracked in `ARCHITECTURE.md`) |
