# SexOS Megawave 2 Plan (Refined Execution Roadmap)

**Date:** December 6, 2026  
**Baseline:** `origin/master` @ `71f20a827` · x17 scoreboard `image 379–380`  
**Supersedes / Refines:** `docs/sexos megawave 2`

---

## 1. Where SexOS Stands Today (Ground Truth)

SexOS is a working daily-driver candidate on the Alienware x17 R1:
- **Core OS:** Pure-Rust single-address-space microkernel with PKU protection domains, native drivers for every x17 R1 device class, Silk shell + SilkBar + Ruffle right-click menus + Spaces/tiling, ~70 native apps, C/C++ toolchain (`clang 20`, `libc++ 20`, ICU, Meson), async Rust (`tokio`/`mio`/`hyper`), self-hosting `rustc`/`cargo` (QEMU), and 2-hour x17 OTA image trains.
- **GPU (x17 proven):** RTX 3070 wakes on demand, runs shaders from loaned program memory (`v360–v375`), reads 38 MB GSP firmware from EFI (`v378`), powers off cleanly with 0 IOMMU faults (`v372`), lights an LG TV over HDMI (`v369`), and Mesa NVK (25.0.3) compiles and links cleanly for SexOS (awaiting N1 `vkCreateDevice` on x17).
- **x17 Scoreboard (`image 379–380`):** `5.2 s` OS boot (`17.9 s` incl. firmware), `76 ns` null syscall, `2.1 µs` cross-process IPC round trip, `1.1 ms` durable small save, `~520 MiB/s` direct NVMe read, `4–5 ms` full-screen desktop frame p50 (`7 ms` windowed), `86.5%` idle cores at desktop.
- **Two Critical Problems to Solve First:**
  1. **Landing Bottleneck & Tree Drift:** ~103 open PRs (~40 stale Codex GPU research drafts + ~25 finished PRs waiting on the merge queue), `#1198` hit the 150-minute queue timeout, and the x17 test tree carried 992 drifted files not yet on `master`.
  2. **Microkernel TCB Bloat:** `kernel/src/` is **`19,531` non-blank lines** (`28,687` formatted after `#1181`), and **total ring-0 privileged code including linked crates is `38,252` lines**. GPU/PCIe policy (`dgpu.rs`, RTX recovery chain, `pci_command.rs`, `pci_flr_receipt.rs`) and user-space program lifecycle policy (`app_resources.rs`, `program_*.rs`) crept into ring 0 and must be extracted back into ring-3 servers.

---

## 2. Non-Negotiable Rules for Megawave 2

1. **Two-Number Ring-0 Ceiling (`#1200`):** Track *both* `kernel/src/` formatted lines **and** total ring-0 privileged code (including linked crates like `sex-kernel-rules`). Moving code to a ring-0 crate does **not** count as shrinking the TCB; true extractions move code into **ring-3 servers**.
2. **Strict Ring-0 Mechanism vs. Ring-3 Policy Boundary:**
   - **Ring 0 keeps ONLY:** address space & frames, PKU/CET views, capabilities & revocation, PDX/IPC v2 fast path, scheduler & timers, interrupt routing, PCI BAR/config leases, IOMMU domains & DMA page loans (`#1088`/`#1169`), lease hand-over (`#1131`), minimal PD/thread exit watchdog, and panic/stop-screen/fixed reset.
   - **Ring 3 servers own ALL policy & devices:** GPU wake/power-off/FBHUB/GSP/FLR/recovery (`sexgpu-nv`), Optimus switching & ACPI policy (`sexacpi`), program lifecycle & resource accounting (`program-mgr`), drivers, filesystems, networking, and desktop.
3. **One Source of Truth (`origin/master`):** All new worktrees branch fresh from `origin/master`. No more x17-only commits once M0 closes the drift; every x17 image builds from `origin/master`.
4. **Hardware Oracle Rule:** For RTX 3070, Intel iGPU, Radeon, and hardware drivers: *cite a Ventoy capture or a Linux source line, or stop and ask*. Never guess register sequences.
5. **`WRPKRU` Binary Safety Gate (Blocking CI):** Because PKU is the isolation boundary, every compiled binary (especially C/C++ ports: Mesa NVK, FFmpeg, WebKit) must pass an automated `WRPKRU` (`0F 01 EF`) byte scan + layout-seed check in CI before running on the x17.
6. **Zero-Brick OTA Rule:** Every OTA-flashed boot slot must prove a `boot_ok` heartbeat (desktop/tether healthy within ~30 s) or the bootloader automatically reverts to the last known-good slot after 2 failed boots — no Ventoy rescue required.
7. **Honest Verification Labels:** Host-side unit/property tests are called *invariant/property suites*, not theorem-prover proofs; hardware features are marked *host-tested* until an x17 or A14 receipt exists.
8. **Small, CI-Green PRs & Disk Hygiene:** No mega-PRs. Keep Mac disk `≥ 200 GB` free by pruning worktree `target/` dirs after every batch.

---

## 3. Dedicated Ring-0 TCB Extraction Plan (`≤ 17,000` Kernel / Falling Privileged Total)

The goal is **not** to compress formatting or delete comments. The goal is to move genuine user-space and device policy out of ring 0 into capability-holding ring-3 services so both `kernel/src/` and the `38,252`-line privileged total drop steadily.

| Phase | Target Files in `kernel/src/` | Current Non-Blank Lines | Destination (Ring 3) | Ring-0 Mechanism Retained |
| :--- | :--- | ---: | :--- | :--- |
| **K-Ext 0 (M0)** | Guardrail `#1200` + Boot tables `#1201` + Shared loader `#1202` | `-350` net | Data tables (`sex_pdx::boot_routes`) | Table-driven boot loader |
| **K-Ext 1 (M0–M1)** | GPU & PCIe policy: `hal/dgpu.rs` (`251`), RTX recovery chain (`1,507` on RTX branch), `pci_command.rs` (`754` on x17), `pci_flr_receipt.rs` (`286` on x17) | `~2,800` prevented/removed | `servers/sexgpu-nv` + `servers/sexacpi` | PCIe BAR/config lease, IOMMU page loan (`#1088`/`#1169`), MSI-X route, lease hand-over (`#1131`) |
| **K-Ext 2 (M1–M2)** | Program lifecycle & resource policy: `app_resources.rs` (`1,079`), `program_records.rs` (`312`), `program_workers.rs` (`276`), `program_tenancy.rs` (`149`) | `1,816` (`~2,700` fmt) | New ring-3 **Program Manager** service | Tiny PD/thread table + exit-notice watchdog |
| **K-Ext 3 (M2–M3)** | Boot & firmware plumbing: `boot_memory.rs` (`1,084`), `hal/acpi.rs` (`831`), `init.rs` (`643`), `console.rs` (`473`) | `3,031` (`~4,400` fmt) | `sexacpi` (sleep/C-state policy) + `sexdisplay` (non-panic boot splash) + table-driven early init | FADT reset/S5, filtered firmware window, panic stop-screen only |
| **K-Ext 4 (M3)** | Legacy IPC mailbox path cleanup (once all servers use IPC v2 endpoints) | `~900` fmt | Replaced by IPC v2 endpoints | IPC v2 fast path + notifications |

**Target trajectory:**
- **M0 exit:** `kernel/src` ≤ `26,000` formatted; `#1200` CI ceiling active; **zero** GPU recovery/driver policy merged into `kernel/src`.
- **M1 exit:** `kernel/src` ≤ `22,500` formatted; GPU/PCIe policy fully in ring 3; Program Manager extraction underway.
- **M3 exit:** `kernel/src` ≤ `17,000` formatted **and** total ring-0 privileged code ≤ `22,000` formatted (unblocking clean live kernel hotswap).

---

## 4. Unclogging Landing & Single Source of Truth (M0 Priority #1)

Running 20–24 feature lanes while the merge queue clears 4–10 PRs/day multiplies rebase conflicts and drift. **M0 caps net-new feature work until landing throughput ≥ 30 PRs/day.**

1. **2-Tier Merge Queue (Fixing `#1198`'s 150-Minute Timeout):**
   - **Fast Tier (`< 10 min`):** Path-scoped PRs (docs, apps, host-only crates, A14 simulators, fuzz seeds). Runs only affected unit/build checks and skips full QEMU/image gates. Clears the backlog at 30–50 PRs/day.
   - **System Tier (`kernel/`, `servers/`, `sex-pdx`, image builds):** Runs deepest-entry-only full gates (`#1198` + `#1186` stale-group cancellation) + `x17-train` receipt where required.
   - **Zero Direct Merges Around the Queue:** Prevents resetting in-flight queue batches.
2. **PR Triage (Immediate):**
   - Close/archive the ~40 stale Codex GPU research draft PRs (preserving branches on GitHub for reference).
   - Drain the ~25 ready PRs (`#1200`, `#1198`, `#1180`, `#1187`, `#1190`, `#1192`, `#1193`, `#1194`, `#1195`, `#1199`, `#1203`, `#1205`, `#1206`, `#1207`, `#1172`, `#1169`, `#1179`).
3. **Eliminate the 992-File x17 Drift:**
   - Complete the 5-PR RTX port to `master` (`#1206` interfaces, `#1207` `sex-gpu-nv` + Satin, Part C GPU service, Part D minimal kernel leases/loans only, Part E Bell HDMI audio).
   - Rebuild the x17 image strictly from `origin/master` and retire the drifted `test/x17` tree.
4. **Promote Hardware Replay (`L13`) Into M0:**
   - Record real x17 MMIO/PCIe/IRQ traces for NVMe, Intel Wi-Fi, Realtek HDA, xHCI, touchpad, Intel iGPU, and RTX GSP.
   - Driver and kernel-extraction PRs prove themselves against x17 hardware replay in CI without blocking on the single physical laptop.

---

## 5. Refined 6-Milestone Roadmap & Exit Gates

Each milestone opens only when the previous exit gate holds.

| Milestone | Theme | Hard Exit Gate (All Must Hold) |
| :--- | :--- | :--- |
| **M0** | **Land, Stabilise & Draw the Ring-0 Line** | 2-tier merge queue clears **30+ PRs/day**; ~40 stale draft PRs archived; x17 image built cleanly from `origin/master` (zero drift); `#1200` two-number kernel ceiling live (`kernel/src` ≤ `26,000`, zero GPU policy in ring 0); `WRPKRU` binary scan blocking in CI; Zero-Brick OTA `boot_ok` fallback + persistent `sex-crash-report` bundle; Hardware Replay (`L13`) running for core x17 devices; Linux baseline filled on x17 scoreboard (`#1209`); RTX 5-PR port landed + **NVK `vkCreateDevice` (N1)** + HDMI unplug powers RTX off. |
| **M1** | **Daily-Driver Alpha + Fast IPC/Boot + Live Server Hotswap** | Andreas uses SexOS on x17 for **1 full week** without booting another OS; x17 sleep/wake passes 100 consecutive cycles; Bluetooth A2DP/HFP/LE Audio (`L16`); touchpad on GPIO interrupts; daily-driver essentials working (USB/SD `exFAT`/`FAT32`/`ext4`/`NTFS-RO` ring-3 mount, UVC webcam + mic + shutter indicator, mixed-DPI multi-monitor layout + HDMI/BT audio auto-routing, region screenshots/recording + cross-app clipboard/DnD, captive-portal Wi-Fi + NTS clock sync); Kaleidoscope UI thread decoupled + HTTP/2/3; **NVK windowed Vulkan triangle (N4)**; **OS boot `< 3 s`**; **cross-process IPC `< 1 µs`**; `sex-perf` on-device PMU/boot-timeline profiler live; **Ring-3 Live Server Hotswap (`SXSX`)** + **"Kill-a-Driver" Chaos Gate** (`sexgpu-nv`/`sexnet`/`sexbell`/`sexdisplay` recover `< 500 ms`, 0 panics); thermal/fan profiles + 80% battery charge cap in `sexacpi`; `kernel/src` ≤ `22,500`. |
| **M2** | **RTX 3070 Full Strength + 360 Hz Panel + Delta OTA + Self-Build** | Native Vulkan or DXVK game runs at **≥ 60 fps**; **HDMI 4K60 full screen** (overlapping copy-engine strips + triple buffering); Hybrid Graphics H1–H6 default (separate NVIDIA boot entry retired); Intel iGPU 360 Hz (HBR3) + direct scanout + vblank IRQs; hardware video decode (`L69`); Zebra runs an **8B model on RTX tensor cores** via Satin/Bobbin (`L54`); Intel RAPL / AMD SMU power-cap & thermal-emergency throttling proven; **binary delta OTA** (`Patchwork`) live on x17 trains (5–20 MB diffs); SexOS rebuilds its entire tree on the x17 (`L34`); Program Manager service extracted to ring 3. |
| **M3** | **A14, Laptop Breadth, Frozen ABI, Security & ≤ 17k Kernel** | ASUS TUF A14 fully proven on hardware (RTL8852CE Wi-Fi, 165 Hz DCN 3.5, ACP 7.0 + RT721 sound, s2idle, Radeon Vulkan RADV); runtime PCIe/Thunderbolt 4 hot-plug (`L27`/`L29`); Collar rights broker + Keyholders + firewall/WireGuard (`L18`/`L19`); full-disk encryption unlocked by Leeloo (`L32`) + measured boot (`L33`); **`sex-pdx` v1.0 ABI + Syscall Table + Harness Driver SDK frozen** with automated CI ABI-compat gate; Server Headless + `sexpod` + native `X9`; Steam games via Crossdress (`L83`); **`kernel/src` ≤ `17,000` formatted AND total ring-0 ≤ `22,000`**. |
| **M4** | **WebKit, Everyday Apps, Signed Supply Chain & Live Kernel Hotswap** | WebKit (built on CI, never the Mac) default in Kaleidoscope with Rust PKU host (`L39`/`L57`) + passkeys (`L58`); Office round-trip (`L40`); Photos, Maps, Presentation, Matrix apps; screen reader & magnifier (`L44`); snapshots & backups (`L64`); **M-of-N TUF-style signed manifests + key rotation + reproducible system image builds**; **Live Kernel Hotswap (`SXKC`)** demonstrated on the ≤ 17k microkernel (`L82`). |
| **M5** | **SexOS 1.0 Public Release** | Beats Linux on **every measured x17 scoreboard row** (plus "Kill-a-Driver" fault-isolation proof); installer + signed Graft Store + per-edition update channels (Deluxe, Lite, Server, Nano); outside security audit passed (PKU/CET/WRPKRU/crypto); 3+ laptop families proven on hardware; public release & docs. |

---

## 6. x17 Scoreboard Speed Targets & Deep Performance Architecture

### Speed Targets (SexOS vs. Linux on Alienware x17 R1)

| Metric | Today (`image 379–380`) | M1 Target | 1.0 Target (vs. Linux) | Primary Lever |
| :--- | :--- | :--- | :--- | :--- |
| **OS Boot to Desktop** | `5.2 s` | `< 3.0 s` | `< 1.5 s` | Parallel BOOT DAG + lazy post-desktop services + XIP pre-linked ELFs (`L65`) |
| **Null Syscall** | `76 ns` | `≤ 65 ns` | `≤ 60 ns` | Fast entry/exit path |
| **Cross-Process IPC RTT** | `2.1 µs` | `< 1.0 µs` | `200–400 ns` | SASOS+PKU direct-switch (`WRPKRU` only, 0 `CR3`/TLB flush) + batched rings |
| **Cold Big File Read** | `~520 MiB/s` | `≥ 1.5 GiB/s` | `3–6 GiB/s` | Per-core NVMe queues + 2 MiB huge pages + zero-copy PKU page flip |
| **Durable Small Save** | `1.1 ms` | `≤ 0.8 ms` | `≤ 0.5 ms` | `sexfs` v2 extents + batched WAL commit |
| **Desktop Frame p50** | `7 ms` (`4–5 ms` FS) | `≤ 4.0 ms` | `≤ 2.78 ms` (360 Hz) | GPU compositing (`L31`) + direct scanout + vblank IRQs |
| **Input-to-Photon** | unmeasured | `≤ 2 frames` | `1 frame` | Touchpad/PS2 IRQ path + vblank late-latching (`L46`) |
| **HDMI Full-Screen Video** | `~25 fps` | `60 fps` (1080p) | `60 fps` 4K / `120 fps` 1080p | Overlapping copy-engine strips + triple buffering |
| **Driver Crash Recovery** | unmeasured | `< 500 ms` | `< 200 ms` (0 panics) | Ring-3 isolation + `SXSX` live hotswap ("Kill-a-Driver" gate) |
| **Desktop RAM Usage** | unmeasured | measured | `≤ 50%` of Linux | Shared font pool + memory diet (`L45`) |
| **Idle Battery Power** | unmeasured | measured | `20%` below Linux | Tickless C-states + P/E-core routing + RTX parked (`L66`) |

*Linux column fills in as soon as `#1209` (unattended Void/Artix live baseline) runs once on the x17.*

### How SexOS Beats Linux Structurally (7 High-Leverage Speed Multipliers)

1. **SASOS + PKU Direct-Switch IPC (`2.1 µs` → `200–400 ns`):** Linux pays `CR3`/KPTI switches + TLB misses on every cross-process call. SexOS shares one address space with PKU keys — a same-core direct-switch PDX call flips `WRPKRU` (~20 cycles) and passes 6 registers directly with **zero `CR3` write, zero TLB flush, and zero runqueue touch**.
2. **Zero-Syscall Shared-Memory `io_uring`-Style IPC Rings:** For Display flips, NVMe I/O, NVK command buffers, Network RX/TX, and Audio quanta, batch 32–256 ops in lock-free SQ/CQ rings with **adaptive poll-mode** (zero-interrupt busy-poll under burst, zero-power IRQ sleep at idle).
3. **End-to-End Zero-Copy PKU Page-Flipping:** Transfer 4K video frames (`dav1d` → `sexdisplay` → `sexgpu-nv`) and 32 MiB NVMe reads (`sexdrive` → `sexfiles` → `zebra` LLM weights) by flipping PKU page ownership with **0 bytes copied**.
4. **2 MiB Huge Pages + LTO/PGO Profile-Guided Optimization:** Back kernel, core servers, display framebuffers, and LLM weight buffers with 2 MiB huge pages (up to 512× fewer dTLB misses). Collect real x17 PGO profiles via `sex-perf` and compile `sex-kernel`, `sexdisplay`, `sexfiles`, `sexnet`, `sexgpu-nv`, and `kaleidoscope` with ThinLTO + PGO (**10–25% free speedup**).
5. **Sub-1.5 s Boot (Parallel BOOT DAG + Lazy Launch + Pre-Linked XIP):** Start only the critical path to first pixels (`sexdrive`, `sexfiles`, `sexdisplay`, `silk-shell`, `sexinput`) in parallel across cores; defer Wi-Fi join, Bluetooth, audio codecs, and Patchwork by 200 ms after desktop interactive; map pre-linked initrd binaries with 2 MiB pages.
6. **Direct Scanout + Overlapping Copy-Engine Strips + Vblank Late-Latching:** Bypass the compositor completely for full-screen games/video; overlap HDMI copy-engine strips with triple buffering (`25 fps` → `4K60` / `1080p120+`); sample pointer/keyboard right before vblank for 1-frame input-to-photon latency.
7. **Heterogeneous P/E-Core Affinity + Per-Core Slabs + Lazy TLB Shootdowns:** Pin 360 Hz `sexdisplay`, `sexbell` audio (`2.67 ms`), and `sexinput` to P-cores with EDF deadlines; route indexing, `sexfs` compaction, and OTA diffs to E-cores; use per-core slab/capability caches and coalesced lazy TLB shootdowns to eliminate cross-core IPI storms.

---

## 7. Explicit Scope Fence: Post-1.0 / Stretch (Do Not Block M5)

To keep SexOS 1.0 shippable on schedule, the following items are tracked as **Post-1.0 / Stretch** and will **not** block M5 exit gates:
- Android apps in a VM (`L95`)
- Self-hosted Matrix homeserver (`L81`) and Postgres/Redis database pods (`L87`)
- Full Wine Windows compatibility parity (`L55`)
- ARM64 consumer laptop hardware bring-up beyond x86_64 x17 / TUF A14 / common Intel+AMD laptops
- Multi-generation older NVIDIA GPUs (`L85`) beyond Ampere RTX 3070

---

## 8. Immediate Takeover Execution Plan (M0 — 4 Parallel Tracks)

When execution resumes, all work runs on **fresh worktrees off `origin/master` (`71f20a827`)** in **4 focused M0 tracks** (capped WIP until M0 exit gate is green):

### Track A — Merge Queue, Zero-Brick OTA & Drift Closure
- Fix `#1198` (split into 2-tier fast/system merge queue so it completes well under the 150-min timeout) and verify `#1186` cancellation.
- Archive the ~40 stale Codex GPU draft PRs.
- Land remaining x17-to-master ports (`#1194`, `#1195`, `#1197`, `#1190`, `#1193`, `#1179`), add Zero-Brick OTA `boot_ok` fallback + `sex-crash-report`, and verify a clean x17 image build directly from `origin/master`.

### Track B — Kernel Guardrail & Ring-0 Extraction (Zero Monolithic Drift)
- Land `#1200` (two-number ring-0 CI ceiling), `#1201` (boot route tables), and `#1202` (shared boot loader).
- Audit and block any GPU recovery/FLR/driver policy from entering `kernel/src/` during the RTX 5-PR port.
- Extract `kernel/src/hal/dgpu.rs` policy into `servers/sexgpu-nv` + `servers/sexacpi`, then begin K-Ext 2 (ring-3 Program Manager extracting `app_resources.rs` & `program_*.rs`).

### Track C — RTX 3070 5-PR Port & NVK N1
- Land `#1206` (PDX ABI), `#1207` (`sex-gpu-nv` + Satin), Part C (GPU service), Part D (minimal kernel leases/loans `#1169`), and Part E (Bell HDMI audio).
- Land `#1172` (Hybrid H1–H2 wake/release), HDMI unplug teardown (step 2), and unblock **NVK N1 (`vkCreateDevice` on x17)** + HDMI overlapping copy-engine strips.

### Track D — Hardware Replay (`L13`), `WRPKRU` Gate & Scoreboard Baseline
- Expand `#1177` hardware replay traces across NVMe, Wi-Fi, HDA, xHCI, touchpad, Intel iGPU, and RTX GSP so driver PRs pass CI without waiting for an x17 train.
- Add blocking CI `WRPKRU` (`0F 01 EF`) binary scanner for C/C++ ports (Mesa, FFmpeg, WebKit).
- Land `#1209` so the Linux x17 baseline is ready for Andreas's one-time run.

---

## 9. Key Risks & Mitigations

| Risk | Impact | Concrete Mitigation |
| :--- | :--- | :--- |
| **Merge queue stays < 15 PRs/day** | Backlog piles up, x17 drifts again | 2-tier fast/system queue (`#1198` fix), WIP cap during M0, zero direct merges |
| **Ring-0 shrinkage only moves code into ring-0 crates** | TCB stays ~38k lines despite smaller `kernel/src` | `#1200` two-number CI ceiling; every K-Ext PR must move code to a **ring-3 server** |
| **Single x17 R1 serializes all hardware proof** | 2-hour trains bottleneck GPU & drivers | Promote Hardware Replay (`L13`) into M0; add A14 as second proof lane in M3 |
| **RTX register guesses hang the card** | Broken images & wasted x17 cycles | Strict oracle rule: cite Ventoy capture or Linux source line, else pause & ask |
| **C/C++ ports emit stray `WRPKRU` bytes** | PKU isolation bypass | Blocking `WRPKRU` binary scan + layout seeds in M0/M1 CI |
| **WebKit build size stalls daily-driver progress** | Browser stays unusable for months | Ship Kaleidoscope UI-thread + HTTP/2/3 in M1; build WebKit strictly on CI in M2–M4 |
| **Mac disk exhaustion** | Builds & OTA stop | Enforce `≥ 200 GB` free rule; prune `target/` after every worktree merge |
