# SexOS 10-Year Best-Case Horizon (2026–2036) & Reverse-Engineered Swarm DAG

- **Document Class:** Principal Systems Architect Specification & Execution Blueprint
- **Ground-Truth Baseline:** `origin/master` `71f20a827` (2026-12-07), 50 live PRs in flight (`#1213–#1262`), x17 R1 bare-metal baseline `test/x17-379` (`docs/perf/SCOREBOARD.md`)
- **Current Ring-0 Footprint:** `28,687` rustfmt-formatted code lines in `kernel/src/` (budget `28,735` via `spec/kernel_budget/*.toml`, after extracting 15 pure state machines into `crates/sex-kernel-rules`)
- **Binding Constraints:** `ARCHITECTURE.md`, `docs/DESIGN_GUARDRAILS.md`, `docs/BRIDGE_LEDGER.md`, `spec/*.sexspec`, `sexos_build_spec.toml`

---

## Executive Summary

SexOS is a single address space operating system (SASOS) built on a capability microkernel (`GLOBAL_VAS` + 16-key x86_64 PKU / ARMv8.9-A POE + CET/IBT + `sex-pdx` IPC v2 + native Ring-3 Rust drivers). This specification defines:

1. **Phase 1 (2026 → 2036 Horizon):** Concrete hardware-bounded performance, memory, fault-isolation, live-update, and distributed-scale ceilings; the six 1970s POSIX/monolithic assumptions retired; and the end-state topology of a `≤ 15,000`-line Ring-0 mechanism core.
2. **Phase 2 (Reverse-Engineered Mega-Wave DAG):** Wave 0 immutable contracts followed by Waves 1–6 parallel vertical slices, with explicit dependency gates from `71f20a827` to the 2036 end state.
3. **Phase 3 (Autonomous Swarm Fan-Out):** Six file-isolated, zero-overlap engineering tracks ready for immediate parallel dispatch, complete with automated CI and x17/A14 tether proof gates.

---

## Phase 1: The 10-Year Best-Case Horizon (2026 → 2036 Vision Report)

### 1.1 Core Capabilities, Latency/Throughput Budgets & Scale Ceilings

Every ceiling below is derived from hardware physics (L1/L2 cache hit latency, `WRPKRU` + `ENDBR64` cycle cost, PCIe Gen5/6 DMA bandwidth, display vblank intervals, and IOMMU TLB invalidation latency) rather than aspirational estimates.

| Capability / Dimension | Today (`71f20a827` / `test/x17-379`) | 2030 Mid-Horizon | 2036 Best-Case Ceiling | Enforcing Mechanism / Hardware Primitive |
| :--- | :--- | :--- | :--- | :--- |
| **Cross-Domain IPC Round Trip** | `2,066 ns` (`sweep ipc pdx102`, Ring-0 `SYSCALL`/`SYSRET` to `sexfiles`) | `≤ 250 ns` (`SYS_ENDPOINT` `105` + same-core handoff + register payload) | **`25–40 ns`** (`~90–140` cycles @ 3.5 GHz) | Ring-3 CET/IBT (`ENDBR64`) + verified `WRPKRU` call-gate trampoline; zero Ring-0 transition on fast path; 8-register payload |
| **Null Syscall / Trap Entry** | `76 ns` (`sweep sched` `null_sys` p50) | `≤ 55 ns` | **`≤ 45 ns`** | Minimal `SYSCALL` frame, lazy FPU/vector (kernel built without SSE), direct `SYSRET` |
| **Cold OS Boot (Kernel Entry → Ready)** | `5,207 ms` (x17 R1 OS part; `17,946 ms` incl. UEFI firmware) | `≤ 1,800 ms` desktop / `≤ 400 ms` Server v2 | **`< 1,000 ms`** desktop (`< 800 ms` target) / **`< 150 ms`** Server & Nano | Parallel `BOOT_DAG` domain bring-up, pre-relocated static `GLOBAL_VAS` layout, async PCIe/NVMe probe, zero-copy initrd |
| **Storage Sequential Throughput** | `86.5 MiB/s` (legacy 64 KiB `sexfiles` shared-region copy); `OP_OFFER` + `OP_LEND_CLIENT` landed | `≥ 85%` PCIe Gen4/5 NVMe line rate (`6–12 GB/s`) | **`≥ 95%` PCIe Gen5/6 NVMe line rate** (`14–28 GB/s`) | Zero-copy 2 MiB huge-page PKU key flipping + `SYS_DMA` (`90`) `OP_LEND_CLIENT`/`OP_RETURN_CLIENT` direct-to-client IOMMU SG |
| **Small Atomic File Save (`create`+4 KiB+`rename`+`sync`)** | `1,112 µs` (`sweep save` median on x17) | `≤ 250 µs` | **`≤ 80 µs`** (NVMe FUA / PLP media) | Direct-to-NVMe `sexfs` journal batching over `SYS_ENDPOINT` + DMA-lent log ring |
| **Display Refresh & Input-to-Photon** | `7 ms` p50 desktop frame (`sexdisplay` framebuffer / virtio-gpu) | `240 Hz` (`4.16 ms`), 1–2 frames | **`360–500 Hz` (`2.0–2.77 ms`), 1-frame input-to-photon** | `UiIR` monotonic shared-memory scene commit + direct KMS scanout (`sex-gpu-intel`/`amd`/`nv`) + `sex-satin` Vulkan + EDF deadline class (`104`) |
| **App Launch to First Frame (`jot`)** | `53.4 ms` (`[spindle.enter]` → `[jot.ready]`) | `≤ 15 ms` | **`≤ 5 ms`** | Pre-mapped RO text in `GLOBAL_VAS`, CoW-free private PKU arena allocation, zero dynamic linker relocation |
| **Driver Crash Recovery** | Partial restart (`lease_handover.rs` stage 1; manual recovery for some devices) | `< 500 ms` automatic | **`< 200 ms` zero-panic recovery** | IOMMU requester detach + BAR/IRQ park + `O(1)` reply-cap cancellation + `SXSX` respawn + `SXHR` post-mortem dump |
| **Live Server Hotswap (`SXSX`)** | `tether_host.py push-server` via `OP_HOTSWAP_PART` (prototype, seconds) | `< 20 ms` | **`< 4 ms` quiesce-to-resume** | Dual-buffered ELF slot + TLV state-capsule handoff in PKU-flipped arena + zero dropped TCP/NVMe/Display sessions |
| **Live Kernel Hotswap (`SXKC`)** | Reboot required (`x17-train` OTA) | `< 200 ms` warm swap | **`< 50 ms` zero-reboot Ring-0 swap** | In-place Ring-0 mechanism replacement preserving `GLOBAL_VAS` frames, capability tables, IOMMU roots, and parked Ring-3 tasks |
| **Ring-0 Mechanism Core Size** | `28,687` lines (`kernel/src/`) + `crates/sex-kernel-rules` | `≤ 17,000` lines (`kernel/src/`) | **`≤ 15,000` lines** (`kernel/src/`), dual-capped (`#1200`) | Strict mechanism-only TCB; policy in Ring-3 servers; pure state machines in formally verified `crates/sex-kernel-rules` |
| **Nano Appliance Edition Density** | `Server v1` `60 MiB` ISO (`spec/editions.toml`) | `Server v2` headless (`< 16 MiB` base) | **Sub-2 MiB Nano pods**, `> 10,000` pods/node, `< 5 ms` cold start | Shared `GLOBAL_VAS` immutable code/rodata + D2 PCID permission views + `sexpod` supervisor (zero container/cgroup overhead) |
| **Distributed Capability Scale (`X9`)** | Single-node `sexgate-core` / `xsh` remote shell | Multi-node LAN `X9` cluster (10–100 nodes) | **Multi-node `X9` LAN/WAN mesh** (`10,000+` nodes) | Capability-authenticated Noise/QUIC/RDMA RPC, attenuated remote capabilities, `O(1)` epoch-based distributed revocation |
| **Architecture Parity** | `x86_64` primary; `kernel-arm64` QEMU virt bring-up (`poe.rs`, `gicv3.rs`) | `x86_64` + `AArch64` Tier-1 | **Tier-1 `x86_64` + `AArch64` + `RISC-V`** | Shared `crates/sex-kernel-rules` + arch HALs: PKU/CET (`x86_64`), POE/BTI/PAC (`AArch64`), `Smmtt`/`Zicfilp`/`Zicfiss` (`RISC-V`) |

#### Engineering Mechanics of the Key Ceilings

1. **25–40 ns CET+PKU Ring-3 Call-Gate IPC:**
   - Today's `pdx102` round trip (`2,066 ns` on x17 R1) pays two `SYSCALL`/`SYSRET` mode switches, kernel stack pivots, scheduler handoff bookkeeping, and Spectre/IBRS barriers.
   - In the end state, paired domains with an established `SYS_ENDPOINT` capability receive a kernel-verified, read-only, execute-only **Ring-3 Call-Gate Trampoline** mapped into `GLOBAL_VAS`.
   - Entry is hardware-constrained by Intel CET/IBT (`ENDBR64`) or ARM BTI so callers can jump *only* to the gate's fixed entry instruction; shadow stack (`CET-SS` / `Zicfiss`) prevents return-address forgery.
   - Inside the verified trampoline (the *only* Ring-3 pages permitted to contain `WRPKRU` by `kernel/src/elf.rs` and `sex_pdx::program_code::scan_pages`), the gate atomically switches `PKRU` from caller's key mask to callee's key mask, pivots `RSP` to the callee's pre-bound call-gate stack, and passes 8 registers (`rdi..r11`) directly. Return reverses `PKRU` and `RSP`. Total cost: `2 × WRPKRU` (~40–50 cycles) + `2 × ENDBR64`/branch + register save/restore ≈ **90–140 cycles (`25–40 ns`)**.
   - Non-cooperative preemption, blocking waits, and capability minting/revocation remain on the Ring-0 `SYS_ENDPOINT` (`105`) / `SYS_NOTIFY` (`106`) slow path.

2. **≥ 95% PCIe Gen5/6 NVMe Line Rate via 2 MiB PKU Flipping:**
   - Eliminating per-4 KiB page-table walks and `memcpy` is mandatory at 14–28 GB/s.
   - Client domains allocate 2 MiB huge-page-aligned I/O arenas and invoke `OP_OFFER` + `SYS_DMA` (`90`) `OP_LEND_CLIENT`. The kernel pins the backing physical frames, installs a single 2 MiB IOMMU leaf entry for `sexdrive`'s requester ID, and flips the arena's PTE protection key (4 bits in PTE[62:59]) to `sexdrive`'s key (`2`) — or grants temporary dual-key visibility — without moving a single byte.
   - Upon NVMe completion IRQ (routed via `SYS_NOTIFY`), `sexdrive` invokes `OP_RETURN_CLIENT`; the kernel revokes the IOMMU mapping and restores the client's PKU key. Because `GLOBAL_VAS` never changes virtual addresses, the client reads its buffer in-place at raw DRAM/PCIe bandwidth.

3. **< 4 ms `SXSX` Live Server Hotswap & < 50 ms `SXKC` Live Kernel Hotswap:**
   - **`SXSX` (Server Hotswap):** New ELF is staged in a spare `GLOBAL_VAS` text window via `OP_HOTSWAP_PART` and verified (W^X, no unauthorized `WRPKRU`/`XRSTOR`, Ed25519 signature). At swap commit: (a) kernel pauses inbound `SYS_ENDPOINT` delivery for the target domain (callers queue without `EPIPE`), (b) old incarnation serializes live state (open sessions, ring cursors, lease generations) into a pre-allocated PKU-sealed **SXSX TLV State Capsule** (`magic = b"SXSX"`, version, CRC32C), (c) kernel atomically rebinds the domain's entrypoint, swaps text pages, transfers capability table + IOMMU leases untouched, and (d) resumes new incarnation from the capsule. Total pause: `< 4 ms` (sub-frame for `sexdisplay`, sub-RTO for `sexnet`).
   - **`SXKC` (Kernel Hotswap):** New Ring-0 ELF is loaded into a reserved physical window, validated against the frozen `SXKC` ABI header (`magic = b"SXKC"`, capability table layout hash, `GLOBAL_VAS` PML4 root address). Core 0 issues an NMI/IPI quiesce barrier parking APs in a 1-page relocation stub; Ring-0 serializes scheduler run queues, capability table roots, `BOOT_DAG` metadata, and active IOMMU/IDT descriptors into a fixed **SXKC Handoff Page**; jumps to new kernel's warm-entry vector; re-arms APIC/IDT/SYSCALL MSRs; releases APs. Physical RAM, `GLOBAL_VAS` mappings, and all Ring-3 domains remain completely intact across the `< 50 ms` pause.

4. **Zero-Brick `boot_ok` Fallback:**
   - Every OTA image (`flagship`, `ultralight`, `server`, `nano`) installs into the inactive A/B boot slot (`slot_a` / `slot_b`) with a hardware/UEFI watchdog armed (`boot_attempts = 1`).
   - Limine boots the candidate slot. Only after Ring-3 `silk-shell` (desktop) or `sexpod` (Server/Nano) verifies critical organs (`sexdrive`, `sexfiles`, `sexnet`, and `sexdisplay` on desktop) and emits the capability-authenticated `boot_ok` latch (`SYS_POWER` `84` `OP_BOOT_OK`) does the firmware/ESP boot counter commit the new slot as permanent. Any panic, hang, or driver-init failure before `boot_ok` automatically rolls back to the known-good slot on next reset.

---

### 1.2 Paradigm Shifts: Retiring 1970s POSIX & Monolithic Assumptions

| # | Legacy 1970s POSIX / Monolithic Assumption | Structural Cost on Modern Hardware | SexOS Native Replacement | Concrete Wire / Kernel Mechanism |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **Per-process virtual address spaces (`fork`/`exec`, CR3 switches)** | Full TLB/PCID pressure, cross-core TLB shootdowns, pointer invalidation across processes, `copy_to_user`/`copy_from_user` overhead | **Single Address Space (`GLOBAL_VAS`) + PKU/POE + D2 PCID Permission Views + CET/IBT** | One translation root (`SMP_SECOND_TRANSLATION_ROOT`); protection via 16 PKU keys (or per-organ D2 upper-table permission views without PKU); zero pointer translation between domains |
| **2** | **`read()`/`write()`/socket buffer copies & serialization** | 2–4 DRAM copies per I/O, kernel page-cache lock contention, protobuf/JSON CPU tax on local IPC | **Zero-deserialization PKU-sealed arenas & monotonic shared rings** | `OP_OFFER` + `SYS_DMA` (`90`) `OP_LEND_CLIENT` (direct NVMe/NIC → client RAM), 2 MiB PKU key flips, `UiIR` single-writer epoch rings |
| **3** | **Ambient authority (`UID 0` / root, global `/` mount tree, discretionary ACLs)** | Any compromised daemon with root owns the entire machine; confused-deputy attacks everywhere | **Capability membranes minted from `BOOT_DAG` with `O(1)` revocation** | `sex-pdx` 32-byte inline slots (`object`, `generation`, `rights`, `badge`); D1 runtime attenuation; incarnation death bumps generation, instantly revoking all transitive grants |
| **4** | **Containers (Docker, Linux namespaces, cgroups, overlayfs)** | Emulates isolation by bolting 7 kernel subsystems onto a monolithic kernel; 50–300 ms cold starts, redundant libc/runtime memory | **Native PKU Pods (`sexpod`)** | A pod is a first-class protection domain (D2 permission view + EDF deadline budget via syscall `104` + attenuated capability table + immutable `GLOBAL_VAS` text sharing); `< 2 MiB` footprint, `< 5 ms` start |
| **5** | **Reboot-on-update & mutable package managers (`apt`/`rpm`)** | Downtime for every kernel/driver/daemon patch; partial upgrade bricking | **Zero-reboot `SXSX` (`< 4 ms`) + `SXKC` (`< 50 ms`) + Zero-Brick `boot_ok`** | Atomic A/B image slots + live ELF state-capsule hotswap + hardware-watchdog-backed `boot_ok` commit |
| **6** | **Ad-hoc `printk`/`dmesg` & non-reproducible driver heisenbugs** | Race conditions disappear when logging is enabled; kernel panics destroy evidence | **Deterministic Ring-3 `SXHR` / `SXFR` Flight Recorders** | Lock-free 64-byte binary ring buffers capturing every MMIO/IRQ/DMA (`SXHR`) and PDX IPC envelope (`SXFR`); dumpable post-crash via `crash_log` (`85`) for deterministic offline host replay |

---

### 1.3 End-State Architecture (2036 Topology)

```mermaid
flowchart TD
    subgraph HW["Hardware Silicon (x86_64 PKU+CET | AArch64 POE+BTI | RISC-V Smmtt+Zicfi)"]
        CPU["Cores + PKRU / POR_EL0 + CET / BTI"]
        IOMMU["IOMMU / SMMU (Per-Driver DMA Domains)"]
        DEV["PCIe Gen5/6 NVMe | GPU | NIC | USB4 | Audio | ACPI"]
    end

    subgraph R0["Ring-0 Mechanism Core (<= 15,000 Formatted LOC, Dual-Capped #1200)"]
        ENTRY["Trap / SYSCALL / IRQ Router"]
        SCHED["Per-Core EDF & Work-Stealing Scheduler (104)"]
        CAPS["32-Byte Inline Capability Table + O(1) Gen Revocation"]
        VAS["GLOBAL_VAS + D2 PCID Permission Views + PKU/POE"]
        IPCV2["SYS_ENDPOINT (105) / SYS_NOTIFY (106) / Call-Gate Verifier"]
        DMAVM["SYS_DMA (90) IOMMU + SYS_VM (110) VT-x/SVM/EL2"]
        SXKC_CORE["SXKC Warm Kernel Swapper (< 50 ms) + Stop Screen / Crash Log (85)"]
        RULES["crates/sex-kernel-rules (Formally Verified no_std State Machines)"]
    end

    subgraph ABI["Frozen ABI & Zero-Copy Fast Path"]
        PDX["sex-pdx v1/v2 Frozen ABI (Syscalls 0, 28, 29, 53, 84-90, 100-106, 110)"]
        CG["Ring-3 CET+PKU Call-Gate Trampoline (~25-40 ns IPC)"]
        ARENA["Zero-Copy 2 MiB PKU Arenas & UiIR Monotonic Rings"]
    end

    subgraph R3["Ring-3 Capability Organs & Servers (SXSX < 4 ms Hotswappable)"]
        direction LR
        subgraph ORG_CORE["Core Organ (Key 1)"]
            DISP["sexdisplay (360-500 Hz KMS/Satin)"]
            SBAR["silkbar"]
        end
        subgraph ORG_STOR["Storage Organ (Keys 2, 11)"]
            DRV["sexdrive (NVMe/AHCI/VMD)"]
            FILES["sexfiles + sexstore (sexfs)"]
        end
        subgraph ORG_MEM["Memory Organ (Key 14)"]
            SEXT["sext (Ring-3 Pager)"]
            DENIM["denim (Compressed RAM)"]
        end
        subgraph ORG_SENS["Senses Organ (Key 4)"]
            SENS["sexinput | sexusb | sexbell | sexacpi | cufflinks | saddle"]
        end
        subgraph ORG_NET["Network & Mesh (Key 13)"]
            NET["sexnet (NIC/Wi-Fi/TCP/QUIC)"]
            X9D["sexgate / X9 Mesh Daemon"]
        end
        subgraph ORG_ORCH["Orchestration & Flight Recorders"]
            SHELL["silk-shell (Desktop) / sexpod (Server v2 & Nano)"]
            FR["SXHR (HW Flight Recorder) & SXFR (Server Flight Recorder)"]
        end
    end

    subgraph EDITIONS["Unified Single-Build Editions (spec/editions.toml)"]
        CLIENT["Flagship & Ultralight Desktop (Quil, Kaleidoscope, Moan, Crossdress)"]
        SERVER["Server v2 Headless (VMs/Drag, Zebra Inference, Storage)"]
        NANO["Nano Appliance (< 2 MiB Pods, > 10,000 Pods/Node)"]
    end

    subgraph MESH["X9 Distributed LAN/WAN Capability Mesh"]
        PEER_X86["Remote x86_64 Node"]
        PEER_ARM["Remote AArch64 Node"]
        PEER_RV["Remote RISC-V Node"]
    end

    HW --> R0
    RULES -. linked into .-> R0
    R0 <--> ABI
    ABI <--> R3
    R3 --> EDITIONS
    X9D <-->|"Noise/QUIC/RDMA + Attenuated Caps"| MESH
```

---

## Phase 2: Reverse-Engineered Mega-Wave Execution Plan (DAG & Swarm Routing)

### 2.1 Wave 0: Foundation & Immutable Contracts (Pre-Fan-Out Hard Gates)

No parallel track in Waves 1–6 may merge until Wave 0 locks these six machine-checked contracts:

1. **Frozen `sex-pdx` v1/v2 ABI (`spec/abi_inputs.sha256` & `spec/pdx.sexspec`):**
   - Freezes syscall numbers (`0` `PDX_CALL`, `28` `PDX_LISTEN`, `29` `PDX_REPLY`, `53` `PDX_WAIT_SELF`, `76` civil time, `84` power, `85` crash log, `86` device, `87` stats, `88` Denim, `90` DMA, `100/101` `CALL_WAIT`/`REPLY_WAIT`, `102/103` reg-recv, `104` EDF deadline, `105` `SYS_ENDPOINT`, `106` `SYS_NOTIFY`, `110` `SYS_VM`), fixed slot conventions (`0–37`), and the 32-byte inline capability descriptor layout (`object_id: u64`, `generation: u64`, `rights: u64`, `badge: u64`).
   - Any ABI mutation requires bumping the schema version and regenerating `spec/abi_inputs.sha256` via `bash scripts/update_abi_hashes.sh`.

2. **`#1200` Two-Number Ring-0 Ceiling (`spec/kernel_budget/` + `test_kernel_design_guardrails.py`):**
   - Tracks **two** independent budgets on every PR:
     - `KERNEL_SRC_BUDGET`: rustfmt-formatted code lines in `kernel/src/` (today `28,687` / cap `28,735`; target `≤ 15,000`).
     - `RING0_TCB_BUDGET`: total rustfmt-formatted code lines compiled into the Ring-0 binary (`kernel/src/` + `crates/sex-kernel-rules/` + any other workspace `no_std` crate linked by `kernel/Cargo.toml`).
   - Prevents "laundering" Ring-0 complexity into helper crates while still rewarding genuine Ring-3 policy extraction.

3. **`WRPKRU` / `XRSTOR` / `XRSTORS` + CET/IBT Binary Gate:**
   - Extends `scripts/key_bytes.py`, `sex_pdx::program_code::scan_pages`, and `kernel/src/elf.rs` to verify at both build time and load time:
     - Zero `WRPKRU` (`0F 01 EF`), `XRSTOR` (`0F AE /5`), or `XRSTORS` (`0F C7 /3`) byte sequences in any Ring-3 executable segment (except kernel-signed Call-Gate Trampoline pages in Wave 3).
     - Strict `W^X` enforcement and CET `ENDBR64` (`F3 0F 1E FA`) landing-pad presence on indirect call targets.

4. **2-Tier Merge Queue & Hardware Train Cadence (`docs/ci/X17_TRAIN.md`):**
   - **Tier 1 (Fast PR Gate, `< 8 min`):** `cargo test` host unit tests, `test_kernel_design_guardrails.py`, `check_root_allowlist.sh --strict`, `pku_parity_gate.py`, QEMU smoke (`P0`).
   - **Tier 2 (2-Hour Hardware Train, `x17-train` & `A14-train`):** Batches `P3` PRs into `test/x17-N` / `test/a14-N`, executes `scripts/x17/run_checks.py` over tether, advances `x17-proven` / `a14-proven` tags automatically on green. `P1`/`P2` changes validate immediately via `tether_host.py push-file` / `push-server`.

5. **`SXHR` / `SXFR` Flight Recorder Wire & Replay Contracts:**
   - Fixed 64-byte cache-line-aligned ring records (`magic: [u8; 4]` = `b"SXHR"` or `b"SXFR"`, `seq: u64`, `tsc: u64`, `domain_id: u32`, `event_kind: u16`, `flags: u16`, `payload: [u8; 36]`).
   - Zero heap allocation in the recording path; deterministic host replay runner (`crates/sex-flight-replay`) that consumes captured rings and reproduces driver/server state machines offline.

6. **`SXSX` / `SXKC` / `boot_ok` Rollback & State-Capsule Contracts:**
   - `SXSX` TLV state-capsule header (`magic = b"SXSX"`, `schema_ver: u16`, `domain_id: u32`, `payload_len: u32`, `crc32c: u32`).
   - `SXKC` Ring-0 handoff descriptor (`magic = b"SXKC"`, `abi_hash: [u8; 32]`, `pml4_phys: u64`, `cap_table_phys: u64`, `iommu_root_phys: u64`).
   - `boot_ok` ESP/UEFI latch (`attempts_remaining`, `active_slot`, `confirmed_slot`) cleared only by capability-authorized `SYS_POWER OP_BOOT_OK`.

---

### 2.2 Waves 1–6: Parallel Vertical Slices & Dependency DAG

```mermaid
flowchart TD
    BASE["Baseline: origin/master 71f20a827 + 50 Live PRs (#1213-#1262)"]

    subgraph W0["Wave 0: Foundation & Immutable Contracts (Hard Gate)"]
        W0_ABI["W0.1 Freeze sex-pdx v1/v2 ABI + 32B Cap Layout"]
        W0_BUDGET["W0.2 #1200 Two-Number Ring-0 Ceiling"]
        W0_PKUGATE["W0.3 WRPKRU/XRSTOR + CET/IBT Binary Gate"]
        W0_MQ["W0.4 2-Tier Merge Queue + x17/A14 Trains"]
        W0_FR["W0.5 SXHR/SXFR 64B Wire & Replay Contract"]
        W0_SWAP["W0.6 SXSX/SXKC Capsule + boot_ok Latch Spec"]
    end

    subgraph W1["Wave 1 (2026 Q4 - 2027 Q2): Kernel Shrink, Hardening & Native HW Parity"]
        W1_K1["W1.1 K1 Old Mailbox Removal + SMAP Fatal + D1 Minting"]
        W1_D2["W1.2 D2 Per-Core PCID Permission Views (No-PKU Isolation)"]
        W1_HW["W1.3 x17 R1 + A14 Native GPU/Audio/Wi-Fi/Touchpad Complete"]
        W1_DMA["W1.4 Zero-Copy NVMe Direct-Read Pipeline (OP_OFFER + SYS_DMA 90)"]
    end

    subgraph W2["Wave 2 (2027 Q2 - 2028 Q1): Live Hotswap, Flight Recorders & Server v2"]
        W2_SXSX["W2.1 SXSX < 4 ms Live Server Hotswap + < 200 ms Driver Recovery"]
        W2_FR["W2.2 SXHR/SXFR Ring-3 Recorders + Offline Replay Gate"]
        W2_POD["W2.3 sexpod Supervisor + Headless Server v2 Edition"]
        W2_BRICK["W2.4 Zero-Brick A/B Slot + boot_ok Watchdog Commit"]
    end

    subgraph W3["Wave 3 (2028 Q1 - 2029 Q1): Ring-3 Call-Gate IPC & 500 Hz Scanout"]
        W3_CG["W3.1 Ring-3 CET+PKU Call-Gate Trampoline (25-40 ns IPC)"]
        W3_2M["W3.2 2 MiB Huge-Page PKU Flipping (>= 95% Gen5/6 NVMe)"]
        W3_GFX["W3.3 sex-satin Vulkan + 360-500 Hz 1-Frame UiIR Direct Scanout"]
        W3_BOOT["W3.4 Parallel BOOT_DAG (< 1 s Cold OS Boot)"]
    end

    subgraph W4["Wave 4 (2029 Q1 - 2030 Q4): SXKC Kernel Hotswap & 15k LOC Freeze"]
        W4_SXKC["W4.1 SXKC < 50 ms Warm Kernel Hotswap"]
        W4_15K["W4.2 Ring-0 Pruned to <= 15,000 LOC + Formal Verification (sex-kernel-rules)"]
    end

    subgraph W5["Wave 5 (2031 - 2033): X9 Distributed Mesh & Nano Appliance Pods"]
        W5_X9["W5.1 X9 LAN/WAN Capability Mesh (Noise/QUIC/RDMA + O(1) Revocation)"]
        W5_NANO["W5.2 Nano Appliance Edition (< 2 MiB Pods, > 10k Pods/Node)"]
        W5_CD["W5.3 Crossdress Hardware-Assisted Linux/Windows Cells"]
    end

    subgraph W6["Wave 6 (2033 - 2036): Multi-Arch Tier-1 Parity & Self-Hosting"]
        W6_ARM["W6.1 AArch64 Tier-1 Parity (kernel-arm64 + ARMv8.9-A POE/BTI/PAC)"]
        W6_RV["W6.2 RISC-V Tier-1 Parity (kernel-riscv64 + Smmtt/Zicfi)"]
        W6_SELF["W6.3 Heterogeneous X9 Cluster & Self-Hosting Verification"]
    end

    END["2036 End State: <= 15k Ring-0 SASOS, 25-40 ns IPC, Zero-Reboot Mesh"]

    BASE --> W0
    W0_ABI --> W1_K1
    W0_BUDGET --> W1_K1
    W0_PKUGATE --> W1_D2
    W0_MQ --> W1_HW
    W0_ABI --> W1_DMA

    W1_K1 --> W2_SXSX
    W0_SWAP --> W2_SXSX
    W0_FR --> W2_FR
    W1_HW --> W2_FR
    W1_K1 --> W2_POD
    W1_D2 --> W2_POD
    W0_SWAP --> W2_BRICK

    W0_PKUGATE --> W3_CG
    W1_K1 --> W3_CG
    W1_DMA --> W3_2M
    W1_HW --> W3_GFX
    W2_POD --> W3_BOOT

    W2_SXSX --> W4_SXKC
    W2_BRICK --> W4_SXKC
    W3_CG --> W4_15K
    W1_K1 --> W4_15K

    W2_POD --> W5_NANO
    W3_BOOT --> W5_NANO
    W0_ABI --> W5_X9
    W2_SXSX --> W5_X9
    W1_HW --> W5_CD

    W4_15K --> W6_ARM
    W4_15K --> W6_RV
    W5_X9 --> W6_SELF
    W6_ARM --> W6_SELF
    W6_RV --> W6_SELF
    W5_NANO --> END
    W6_SELF --> END
```

---

### 2.3 Wave Exit Gates (Machine-Checked Pass/Fail Criteria)

| Wave | Mandatory Quantitative Exit Gate | Verification Command / Harness |
| :--- | :--- | :--- |
| **Wave 0** | `spec/abi_inputs.sha256` green; `#1200` dual ceiling enforced; `WRPKRU`/CET gate green; `SXHR`/`SXFR`/`SXSX`/`SXKC` schema tests pass; `root-allowlist: clean` | `python3 scripts/tests/test_kernel_design_guardrails.py && bash scripts/dev/check_root_allowlist.sh --strict && python3 scripts/key_bytes.py --verify` |
| **Wave 1** | `kernel/src/` `≤ 22,000` LOC; SMAP fatal mode passes full x17+A14 boot; D2 views pass `pku_parity_gate.py --no-pku`; NVMe direct read `≥ 3 GB/s` on x17 | `scripts/x17/run_checks.py --train test/x17-N` + `scripts/pku_parity_gate.py` |
| **Wave 2** | `SXSX` live swap of `sexnet` & `sexdisplay` `< 4 ms` with 0 dropped pings/frames; `sexdrive` forced fault recovers `< 200 ms`; Server v2 boots headless in `< 512 MiB` RAM; induced panic before `boot_ok` rolls back cleanly | `scripts/x17/run_checks.py --suite sxsx,recovery,boot-ok` + `scripts/compose_edition.py server --iso` |
| **Wave 3** | Ring-3 CET+PKU call-gate IPC `≤ 40 ns` p50 on x17/A14; 2 MiB PKU NVMe read `≥ 95%` link rate; `sexdisplay` 360 Hz direct scanout 0 dropped frames over 60 s; cold OS boot `< 1,000 ms` | `apps/bench` (`sweep ipc --callgate`, `sweep disk --2m`) + `scripts/boot_time_gate.py` |
| **Wave 4** | `SXKC` warm kernel swap `< 50 ms` under active `sexnet` + `sexdrive` load with 0 errors; `kernel/src/` `≤ 15,000` LOC; `crates/sex-kernel-rules` Kani/Verus proofs 100% green | `cargo kani -p sex-kernel-rules` + `scripts/x17/run_checks.py --suite sxkc` |
| **Wave 5** | 16-node `X9` mesh passes remote capability attenuation + `< 5 ms` cross-node revocation; `nano` edition boots `< 2 MiB` pod in `< 5 ms`, scales to `10,000` pods on 64 GiB host | `scripts/sexgate_gate.py --mesh` + `scripts/compose_edition.py nano --report` |
| **Wave 6** | `kernel-arm64` (POE+BTI) and `kernel-riscv64` (`Smmtt`+`Zicfi`) pass identical `sex-pdx` + `X9` + `SXSX` conformance suite as `x86_64`; SexOS builds itself inside SexOS | `scripts/arm64_phase5_gate.sh` + `scripts/riscv64_conformance_gate.sh` |

---

## Phase 3: Agent Fan-Out & Orchestration Specs (Next 6 Parallel Tracks)

These six tracks execute Wave 0 and early Wave 1/2 contracts in parallel immediately on top of `origin/master` `71f20a827`. **Strict file isolation is enforced:** no two tracks touch the same file, and **none** of these six tracks mutate `kernel/src/` (kernel wiring lands in a single serialized follow-up once the host-tested crates and specs freeze).

### File-Ownership Isolation Matrix

| Track | Agent ID | Exclusive Write Scope | Strictly Forbidden Paths |
| :--- | :--- | :--- | :--- |
| **Track 1** | `MW4-T1-ABI-FREEZE` | `spec/pdx_v2_abi.toml`, `crates/sex-pdx/src/cap_desc.rs`, `crates/sex-pdx/tests/abi_freeze.rs`, `docs/spec/PDX_V2_ABI_FREEZE.md` | `kernel/src/`, `spec/kernel_budget/`, `scripts/tests/test_kernel_design_guardrails.py` |
| **Track 2** | `MW4-T2-TCB-CEILING` | `scripts/tests/test_kernel_design_guardrails.py`, `spec/kernel_budget/tcb_ceiling.toml`, `scripts/check_cet_pku_binary.py`, `docs/spec/TCB_DUAL_CEILING_1200.md` | `kernel/src/`, `crates/sex-pdx/`, `spec/editions.toml` |
| **Track 3** | `MW4-T3-SXSX-PROTO` | `crates/sex-hotswap/**`, `scripts/x17/checks/sxsx_capsule.toml`, `docs/spec/SXSX_SXKC_BOOT_OK.md` | `kernel/src/`, `crates/sex-pdx/`, `servers/` |
| **Track 4** | `MW4-T4-FLIGHT-REC` | `crates/sex-flight-rec/**`, `scripts/x17/checks/flight_recorder.toml`, `docs/spec/SXHR_SXFR_WIRE.md` | `kernel/src/`, `crates/sex-pdx/`, `crates/sex-hotswap/` |
| **Track 5** | `MW4-T5-SEXPOD-V2` | `crates/sexpod-core/**`, `spec/nano_edition.toml`, `scripts/tests/test_nano_edition.py`, `docs/spec/SEXPOD_SERVER_V2_NANO.md` | `kernel/src/`, `spec/editions.toml`, `servers/silk-shell/` |
| **Track 6** | `MW4-T6-X9-MESH` | `crates/sex-mesh/src/cap_wire.rs`, `crates/sex-mesh/src/revocation.rs`, `crates/sex-mesh/tests/x9_cap_mesh.rs`, `docs/spec/X9_CAPABILITY_MESH.md` | `kernel/src/`, `crates/sexgate-core/`, `crates/sex-pdx/` |

---

### Track 1: `MW4-T1-ABI-FREEZE` — Frozen `sex-pdx` v1/v2 ABI & 32-Byte Capability Descriptor

- **Agent ID & Role:** `MW4-T1-ABI-FREEZE` — ABI & Capability Layout Architect
- **Target Scope:**
  - `spec/pdx_v2_abi.toml` (declarative frozen syscall table `0, 28, 29, 53, 76, 84-90, 100-106, 110` + slot map `0-37`)
  - `crates/sex-pdx/src/cap_desc.rs` (`#[repr(C, align(32))] pub struct CapDescriptor { pub object_id: u64, pub generation: u64, pub rights: u64, pub badge: u64 }` with `const_assert_eq!(size_of::<CapDescriptor>(), 32)`, rights bitflags, attenuation helper `attenuate(mask, badge)`)
  - `crates/sex-pdx/tests/abi_freeze.rs` (layout, alignment, attenuation monotonicity, non-escalation tests)
  - `docs/spec/PDX_V2_ABI_FREEZE.md`
- **Acceptance Criteria & Proof Gates:**
  - Proof Class: **`P0`** (host CI + ABI freeze gate; no x17 image rebuild needed)
  - `cargo test -p sex-pdx --test abi_freeze` passes 100%
  - `bash scripts/dev/check_root_allowlist.sh --strict` prints `root-allowlist: clean`
  - Zero edits to `kernel/src/` or existing public signatures in `crates/sex-pdx/src/lib.rs` (additive module export only if needed, or standalone test target)

```text
You are MW4-T1-ABI-FREEZE working in an isolated worktree on branch `mw4/t1-pdx-v2-abi-freeze` off `origin/master` `71f20a827`.
GUARDRAILS: NEVER touch `kernel/src/`, root repo, or push to remote. Only write to `spec/pdx_v2_abi.toml`, `crates/sex-pdx/src/cap_desc.rs`, `crates/sex-pdx/tests/abi_freeze.rs`, and `docs/spec/PDX_V2_ABI_FREEZE.md`.
TASK:
1. Author `spec/pdx_v2_abi.toml` freezing all existing `sex-pdx` v1/v2 syscall numbers (0, 28, 29, 53, 76, 84-90, 100-106, 110) and fixed capability slots (0-37) matching `ARCHITECTURE.md` and `crates/sex-pdx/src/lib.rs`.
2. Implement `crates/sex-pdx/src/cap_desc.rs` (`#![no_std]` compatible): `#[repr(C, align(32))] pub struct CapDescriptor` (exactly 32 bytes: `object_id: u64`, `generation: u64`, `rights: u64`, `badge: u64`), `CapRights` bitflags (`CALL`, `REPLY`, `MINT`, `REVOKE`, `DMA_LEND`, `VIEW_MAP`, `HOTSWAP`), and `pub const fn attenuate(&self, mask: u64, badge: u64) -> Option<Self>` that strictly forbids rights escalation and preserves non-zero badges.
3. Add comprehensive host tests in `crates/sex-pdx/tests/abi_freeze.rs` verifying size/alignment/field offsets, attenuation monotonicity, and TOML consistency.
4. Document wire stability rules in `docs/spec/PDX_V2_ABI_FREEZE.md`.
VERIFY: `cargo test -p sex-pdx --test abi_freeze` and `bash scripts/dev/check_root_allowlist.sh --strict`. Commit cleanly and report commit SHA + files touched.
```

---

### Track 2: `MW4-T2-TCB-CEILING` — `#1200` Two-Number Ring-0 Ceiling & `WRPKRU`/CET Binary Gate

- **Agent ID & Role:** `MW4-T2-TCB-CEILING` — TCB Governance & Binary Security Engineer
- **Target Scope:**
  - `spec/kernel_budget/tcb_ceiling.toml` (defines `RING0_TCB_BUDGET` alongside `KERNEL_SRC_BUDGET`, listing all workspace crates linked into `kernel/Cargo.toml` such as `crates/sex-kernel-rules`)
  - `scripts/tests/test_kernel_design_guardrails.py` (adds dual-number assertion: `kernel/src` formatted LOC `≤ KERNEL_SRC_BUDGET` AND `kernel/src + linked Ring-0 workspace crates` `≤ RING0_TCB_BUDGET`)
  - `scripts/check_cet_pku_binary.py` (ELF static scanner verifying zero `0F 01 EF` `WRPKRU`, `0F AE /5` `XRSTOR`, `0F C7 /3` `XRSTORS` in `PF_X` segments, strict `!(PF_W && PF_X)`, and optional `--require-endbr64` check for CET landing pads)
  - `docs/spec/TCB_DUAL_CEILING_1200.md`
- **Acceptance Criteria & Proof Gates:**
  - Proof Class: **`P0`** (CI guardrail suite)
  - `python3 scripts/tests/test_kernel_design_guardrails.py` passes with both numbers reported
  - `python3 scripts/check_cet_pku_binary.py --self-test` passes (verifies synthetic ELF with injected `0F 01 EF` fails, clean ELF passes, `PF_W|PF_X` fails)
  - `bash scripts/dev/check_root_allowlist.sh --strict` prints `root-allowlist: clean`

```text
You are MW4-T2-TCB-CEILING working in an isolated worktree on branch `mw4/t2-tcb-ceiling-cet-gate` off `origin/master` `71f20a827`.
GUARDRAILS: NEVER touch `kernel/src/`, root repo, or push to remote. Only write to `spec/kernel_budget/tcb_ceiling.toml`, `scripts/tests/test_kernel_design_guardrails.py`, `scripts/check_cet_pku_binary.py`, and `docs/spec/TCB_DUAL_CEILING_1200.md`.
TASK:
1. Implement the #1200 Two-Number Ring-0 Ceiling in `spec/kernel_budget/tcb_ceiling.toml` and `scripts/tests/test_kernel_design_guardrails.py`: measure both `kernel/src/` formatted LOC and total Ring-0 linked workspace TCB LOC (`kernel/src/` + local `path =` crates in `kernel/Cargo.toml`, e.g., `crates/sex-kernel-rules/`). Fail CI if either exceeds its ceiling.
2. Author `scripts/check_cet_pku_binary.py`: an ELF64 `PT_LOAD` `PF_X` scanner enforcing W^X, zero `WRPKRU` (`0f 01 ef`), `XRSTOR`, and `XRSTORS` opcodes, plus `--require-endbr64` (`f3 0f 1e fa`) verification and a `--self-test` mode with positive/negative synthetic ELF fixtures.
3. Document both gates in `docs/spec/TCB_DUAL_CEILING_1200.md`.
VERIFY: `python3 scripts/tests/test_kernel_design_guardrails.py`, `python3 scripts/check_cet_pku_binary.py --self-test`, and `bash scripts/dev/check_root_allowlist.sh --strict`. Commit cleanly and report SHA + files touched.
```

---

### Track 3: `MW4-T3-SXSX-PROTO` — `SXSX` `< 4 ms` Live Server Hotswap & Zero-Brick `boot_ok` Latch

- **Agent ID & Role:** `MW4-T3-SXSX-PROTO` — Live-Update & Zero-Brick Protocol Engineer
- **Target Scope:**
  - `crates/sex-hotswap/` (new `no_std` crate with zero dependencies: `SxsxHeader` (`magic = *b"SXSX"`), TLV encoder/decoder with CRC32C, `SxkcHandoff` (`magic = *b"SXKC"`), and `BootOkSlotState` A/B state machine with rollback transition proofs)
  - `scripts/x17/checks/sxsx_capsule.toml` (P2/P3 tether check spec for live server swap timing `< 4 ms` and `boot_ok` rollback)
  - `docs/spec/SXSX_SXKC_BOOT_OK.md`
- **Acceptance Criteria & Proof Gates:**
  - Proof Class: **`P0`** (crate unit/fuzz tests) → **`P2`** (`tether_host.py push-server` integration in Wave 2)
  - `cargo test --manifest-path crates/sex-hotswap/Cargo.toml` passes 100% (round-trip TLV, corrupted CRC rejection, truncated buffer rejection, `BootOkSlotState` watchdog expiry → rollback to `confirmed_slot`)
  - `bash scripts/dev/check_root_allowlist.sh --strict` prints `root-allowlist: clean`

```text
You are MW4-T3-SXSX-PROTO working in an isolated worktree on branch `mw4/t3-sxsx-sxkc-boot-ok` off `origin/master` `71f20a827`.
GUARDRAILS: NEVER touch `kernel/src/`, `Cargo.toml` (root workspace if unnecessary; keep standalone manifest or verify workspace rules), or push to remote. Only write to `crates/sex-hotswap/**`, `scripts/x17/checks/sxsx_capsule.toml`, and `docs/spec/SXSX_SXKC_BOOT_OK.md`.
TASK:
1. Create `#![no_std]` crate `crates/sex-hotswap` implementing:
   - `SxsxCapsule` (`magic = *b"SXSX"`, `schema_ver: u16`, `domain_id: u32`, `payload_len: u32`, `crc32c: u32`) + zero-alloc TLV writer/reader for `< 4 ms` server state handoff.
   - `SxkcHandoff` (`magic = *b"SXKC"`, `abi_hash: [u8; 32]`, `pml4_phys: u64`, `cap_table_phys: u64`, `iommu_root_phys: u64`, `crc32c: u32`) fixed-size descriptor for `< 50 ms` warm kernel swap.
   - `BootOkState` A/B slot state machine (`slot_a`/`slot_b`, `attempts_left`, `stage_candidate()`, `on_boot_attempt()`, `commit_boot_ok()`, automatic rollback when `attempts_left == 0`).
2. Add comprehensive host tests covering CRC corruption, schema mismatch, overflow, and every A/B rollback edge case.
3. Add `scripts/x17/checks/sxsx_capsule.toml` and `docs/spec/SXSX_SXKC_BOOT_OK.md`.
VERIFY: `cargo test --manifest-path crates/sex-hotswap/Cargo.toml` and `bash scripts/dev/check_root_allowlist.sh --strict`. Commit cleanly and report SHA + files touched.
```

---

### Track 4: `MW4-T4-FLIGHT-REC` — `SXHR`/`SXFR` Deterministic Hardware & Server Flight Recorders

- **Agent ID & Role:** `MW4-T4-FLIGHT-REC` — Observability & Deterministic Replay Engineer
- **Target Scope:**
  - `crates/sex-flight-rec/` (new `#![no_std]` crate: 64-byte cache-line-aligned `FlightRecord` with `SXHR` MMIO/IRQ/DMA and `SXFR` PDX-call/reply/UiIR variants, lock-free power-of-2 ring buffer `FlightRing<const N: usize>`, and host-side `replay` module verifying monotonic `seq`/`tsc` and reproducing a mock NVMe/IPC trace)
  - `scripts/x17/checks/flight_recorder.toml` (P1/P2 tether capture & offline replay check spec)
  - `docs/spec/SXHR_SXFR_WIRE.md`
- **Acceptance Criteria & Proof Gates:**
  - Proof Class: **`P0`** (host unit tests + wrap-around/monotonicity checks) → **`P1`/`P2`** on x17
  - `cargo test --manifest-path crates/sex-flight-rec/Cargo.toml` passes 100% (`size_of::<FlightRecord>() == 64`, `align_of::<FlightRecord>() == 64`, ring wrap-around drops oldest cleanly without panic, replay detects sequence gap/TSC regression)
  - `bash scripts/dev/check_root_allowlist.sh --strict` prints `root-allowlist: clean`

```text
You are MW4-T4-FLIGHT-REC working in an isolated worktree on branch `mw4/t4-sxhr-sxfr-flight-rec` off `origin/master` `71f20a827`.
GUARDRAILS: NEVER touch `kernel/src/`, root repo, or push to remote. Only write to `crates/sex-flight-rec/**`, `scripts/x17/checks/flight_recorder.toml`, and `docs/spec/SXHR_SXFR_WIRE.md`.
TASK:
1. Create `#![no_std]` crate `crates/sex-flight-rec` implementing:
   - `#[repr(C, align(64))] pub struct FlightRecord` (exact 64 bytes: `magic: [u8; 4]` = `b"SXHR"` or `b"SXFR"`, `seq: u64`, `tsc: u64`, `domain_id: u32`, `event_kind: u16`, `flags: u16`, `payload: [u8; 36]`).
   - Lock-free overwrite-oldest ring buffer `FlightRing<const N: usize>` with zero heap allocation, snapshot export, and `dropped_count` accounting.
   - Deterministic replay verifier validating `seq` continuity, non-decreasing `tsc`, and `SXHR` MMIO/IRQ event ordering.
2. Add host tests for 64-byte layout, wrap-around behavior, gap detection, and synthetic driver crash-dump replay.
3. Add `scripts/x17/checks/flight_recorder.toml` and `docs/spec/SXHR_SXFR_WIRE.md`.
VERIFY: `cargo test --manifest-path crates/sex-flight-rec/Cargo.toml` and `bash scripts/dev/check_root_allowlist.sh --strict`. Commit cleanly and report SHA + files touched.
```

---

### Track 5: `MW4-T5-SEXPOD-V2` — `sexpod` Headless Pod Supervisor & Nano Edition Spec

- **Agent ID & Role:** `MW4-T5-SEXPOD-V2` — Server v2 & Nano Appliance Architect
- **Target Scope:**
  - `crates/sexpod-core/` (new `#![no_std]` pure state machine crate: pod lifecycle table replacing `silk-shell`'s `RecordPool` dependency for headless Server v2 and Nano, EDF CPU budget allocator matching syscall `104`, D2 permission-view assignment, and `< 2 MiB` memory quota enforcement)
  - `spec/nano_edition.toml` (declarative `nano` edition manifest: `budget_mib = 12` image, `pod_budget_kib = 2048`, zero desktop/GUI/firmware blobs)
  - `scripts/tests/test_nano_edition.py` (validates `spec/nano_edition.toml` against `docs/EDITIONS.md` invariants: no desktop boot services, strict size budgets)
  - `docs/spec/SEXPOD_SERVER_V2_NANO.md`
- **Acceptance Criteria & Proof Gates:**
  - Proof Class: **`P0`** (host unit tests + manifest validator) → **`P3`** (headless Server v2 QEMU boot in Wave 2)
  - `cargo test --manifest-path crates/sexpod-core/Cargo.toml` passes 100% (pod spawn/restart/kill, EDF budget sum `≤ 50%` per core matching `scheduler_deadline.rs`, OOM quota rejection, capability revocation on pod death)
  - `python3 scripts/tests/test_nano_edition.py` passes
  - `bash scripts/dev/check_root_allowlist.sh --strict` prints `root-allowlist: clean`

```text
You are MW4-T5-SEXPOD-V2 working in an isolated worktree on branch `mw4/t5-sexpod-server-v2-nano` off `origin/master` `71f20a827`.
GUARDRAILS: NEVER touch `kernel/src/`, `spec/editions.toml`, `servers/silk-shell/`, or push to remote. Only write to `crates/sexpod-core/**`, `spec/nano_edition.toml`, `scripts/tests/test_nano_edition.py`, and `docs/spec/SEXPOD_SERVER_V2_NANO.md`.
TASK:
1. Create `#![no_std]` crate `crates/sexpod-core` implementing the pure pod supervisor state machine needed to decouple Server v2 and Nano from `silk-shell`: pod table (up to 10,000+ slots), `< 2 MiB` per-pod memory quota enforcement, EDF deadline budget admission control (`≤ 50%` of each 10 ms window per core, matching `scheduler_deadline.rs`), and deterministic restart backoff.
2. Author `spec/nano_edition.toml` and `scripts/tests/test_nano_edition.py` validating that the Nano Appliance edition excludes all desktop/GPU/audio/firmware modules and enforces strict size budgets.
3. Document the Server v1 -> Server v2 -> Nano migration path in `docs/spec/SEXPOD_SERVER_V2_NANO.md`.
VERIFY: `cargo test --manifest-path crates/sexpod-core/Cargo.toml`, `python3 scripts/tests/test_nano_edition.py`, and `bash scripts/dev/check_root_allowlist.sh --strict`. Commit cleanly and report SHA + files touched.
```

---

### Track 6: `MW4-T6-X9-MESH` — `X9` Distributed Capability Mesh Wire Protocol & Revocation

- **Agent ID & Role:** `MW4-T6-X9-MESH` — Distributed Systems & Capability Mesh Engineer
- **Target Scope:**
  - `crates/sex-mesh/src/cap_wire.rs` (remote capability token format: `node_id: [u8; 32]` Ed25519 pubkey, `object_id: u64`, `epoch: u64`, `rights: u64`, `attenuation_chain_hash: [u8; 32]`, `sig: [u8; 64]`; strict attenuation-only delegation verifier)
  - `crates/sex-mesh/src/revocation.rs` (`O(1)` per-node epoch table + gossip revocation delta encoding)
  - `crates/sex-mesh/tests/x9_cap_mesh.rs` (multi-hop delegation, rights-escalation rejection, epoch-bump instant revocation, replay-attack rejection)
  - `docs/spec/X9_CAPABILITY_MESH.md`
- **Acceptance Criteria & Proof Gates:**
  - Proof Class: **`P0`** (host unit/property tests) → **`P1`** (2-node Mac ↔ x17 LAN mesh test via `tether_host.py`)
  - `cargo test -p sex-mesh --test x9_cap_mesh` passes 100%
  - `bash scripts/dev/check_root_allowlist.sh --strict` prints `root-allowlist: clean`

```text
You are MW4-T6-X9-MESH working in an isolated worktree on branch `mw4/t6-x9-capability-mesh` off `origin/master` `71f20a827`.
GUARDRAILS: NEVER touch `kernel/src/`, `crates/sexgate-core/`, `crates/sex-pdx/`, or push to remote. Only write to `crates/sex-mesh/src/cap_wire.rs`, `crates/sex-mesh/src/revocation.rs`, `crates/sex-mesh/tests/x9_cap_mesh.rs`, and `docs/spec/X9_CAPABILITY_MESH.md` (plus minimal `pub mod` exports in `crates/sex-mesh/src/lib.rs` if required).
TASK:
1. Implement `crates/sex-mesh/src/cap_wire.rs`: wire-serializable `RemoteCapToken` binding `node_id`, `object_id`, `epoch`, `rights`, `badge`, and monotonic attenuation chain; verification must fail closed on any rights escalation, expired epoch, or malformed signature/MAC.
2. Implement `crates/sex-mesh/src/revocation.rs`: `O(1)` epoch-based revocation table and compact revocation delta frames for LAN/WAN propagation across `X9` peers.
3. Add `crates/sex-mesh/tests/x9_cap_mesh.rs` testing 3-hop delegation, escalation rejection, epoch-bump revocation, and replay rejection.
4. Document the `X9` capability mesh wire format and Noise/QUIC transport binding in `docs/spec/X9_CAPABILITY_MESH.md`.
VERIFY: `cargo test -p sex-mesh --test x9_cap_mesh` and `bash scripts/dev/check_root_allowlist.sh --strict`. Commit cleanly and report SHA + files touched.
```
