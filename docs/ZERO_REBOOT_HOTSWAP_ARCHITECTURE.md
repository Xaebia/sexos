# SexOS Zero-Reboot Live Hotswap & Microkernel Fast-Path Architecture

> **Status:** Architectural Reference & Honest Verification Audit (Waves 40–43)  
> **Scope:** `crates/sex-hotswap/`, `crates/sex-ipc-fast/`, `servers/patchwork/src/live_update_orchestrator.rs`, 11 server `hotswap_state.rs` capsules, and UI observability surfaces (`apps/settings/`, `apps/spindle/`, `servers/silk-shell/`).  
> **Design Invariant:** Every protocol, state machine, binary codec, and scheduler primitive described in this document is implemented in `#![no_std]` + `alloc` Rust with `#![forbid(unsafe_code)]`, zero external crate dependencies, and pure integer arithmetic (`+soft-float`-safe).

---

## 1. Architectural Vision

Traditional monolithic operating systems conflate **fault isolation** with **reboot boundaries**: updating a storage driver, network stack, or kernel scheduler requires tearing down user sessions and performing a full `Reboot`. SexOS eliminates that coupling by pairing a capability-isolated microkernel with **cryptographically verified binary state capsules** and **microkernel IPC fast paths**:

1. **Zero-Drop User-Space Server `hotswap` (Wave 40):** Core system servers export their live runtime state into integrity-checked binary capsules (`SXSX` v1 and per-server wire formats), quiesce incoming IPC in `< 4 ms` (`4_000 us`) while buffering new calls in strict FIFO order, hydrate the replacement server binary, pass a shadow canary probe, and either commit or roll back in strict reverse topological order with zero dropped clients.
2. **Zero-Reboot Live Microkernel `hotswap` (Wave 41):** The microkernel itself can be replaced in-place via an `SXKC` v1 kernel state capsule, a page-aligned ELF64 relocation plan (`KernelHandoffPlanner`), an SMP core-parking rendezvous (`SmpRendezvous`), and an IOMMU DMA lease preservation table (`SXDM` v1) within a strict `< 50 ms` (`50_000 us`) total handoff budget. Only firmware (`UEFI` capsules, bootloaders) or `SXKC`-incompatible kernel upgrades stage to `SlotB` and request a `Reboot`.
3. **High-Performance Microkernel Fast Paths (Wave 42):** `crates/sex-ipc-fast/` eliminates the historical microkernel IPC tax through register-only direct-switch synchronous IPC (`DirectSwitchEngine`), batched async `io_uring`-class rings (`IoUringIpcEngine`), heterogeneous P-core/E-core scheduling (`PeCoreScheduler`), lock-free per-core generation-tagged capability slabs (`PerCoreSlabPool`), adaptive poll-mode DMA (`AdaptivePollController` + `DmaQueuePair`), zero-copy page-flipping pipes (`ZcSplicePipe`), coalesced PCID/ASID TLB shootdowns (`TlbShootdownBatcher`), and transitive priority inheritance with hard real-time budget enforcement (`RtDeadlineGuard`).
4. **Microkernel Server Superpowers (Wave 43):** Building directly on `SXSX` capsules and capability-isolated IPC endpoints, SexOS provides six native capabilities impossible in monolithic kernels without fragile hacks: `< 2 ms` Time-Travel Snapshots (`TimeTravelRing`), live IPC filter `graft`/`prune` (`FilterPipeline`), cross-machine `X9` + `SXSX` live server migration (`MigrationSession` / `SXMG` v1), per-app virtual VFS/network/media views (`VirtualViewRegistry`), zero-side-effect Shadow A/B Driver evaluation (`ShadowAbRunner`), and O(1) bulk-revocable Capability Membranes (`MembraneRegistry`).

---

## 2. System-Wide SLA & Magic Header Reference

### 2.1 Ground-Truth SLA Constants

| Subsystem | Constant | Value | Source Module |
| :--- | :--- | :--- | :--- |
| Server Quiesce Budget | `DEFAULT_QUIESCE_BUDGET_US` | `< 4 ms` (`4_000 us`) | `crates/sex-hotswap/src/quiesce_coordinator.rs` |
| Server IPC Drain Budget | `DEFAULT_MAX_DRAIN_US` | `< 2 ms` (`2_000 us`) | `crates/sex-hotswap/src/sxsx_capsule.rs` |
| Instant Canary Rollback Budget | `INSTANT_ROLLBACK_BUDGET_US` | `< 4 ms` (`4_000 us`) | `crates/sex-hotswap/src/shadow_canary.rs` |
| Canary Probe Latency Budget | `DEFAULT_CANARY_LATENCY_BUDGET_US` | `< 2 ms` (`2_000 us`) | `crates/sex-hotswap/src/quiesce_coordinator.rs` |
| SMP Secondary Core Park Timeout | `DEFAULT_MAX_PARK_US` | `< 5 ms` (`5_000 us`) | `crates/sex-hotswap/src/kernel_handoff_plan.rs` |
| Total Live Kernel `SXKC` Handoff | `DEFAULT_HANDOFF_BUDGET_US` | `< 50 ms` (`50_000 us`) | `crates/sex-hotswap/src/kernel_handoff_plan.rs` |
| Time-Travel Snapshot Rewind | `INSTANT_REWIND_BUDGET_US` | `< 2 ms` (`2_000 us`) | `crates/sex-hotswap/src/time_travel_snapshot.rs` |
| Live Filter Cumulative Latency Cap | `DEFAULT_MAX_CUMULATIVE_LATENCY_US` | `< 2 ms` (`2_000 us`) | `crates/sex-hotswap/src/live_filter_graft.rs` |
| `X9` Cross-Machine Cutover Budget | `DEFAULT_MAX_CUTOVER_US` | `< 15 ms` (`15_000 us`) | `crates/sex-hotswap/src/x9_server_migrate.rs` |
| Hard Real-Time Admission Cap | `MAX_RT_UTIL_PERMILLE` | `800 permille` (80%) | `crates/sex-ipc-fast/src/pe_core_scheduler.rs` |
| 240 Hz Display Frame Period | `DISPLAY_240HZ_PERIOD_US` | `4_166 us` | `crates/sex-ipc-fast/src/pe_core_scheduler.rs`, `rt_deadline_guard.rs` |
| Pro-Audio Quantum Period | `AUDIO_QUANTUM_PERIOD_US` | `2_667 us` | `crates/sex-ipc-fast/src/pe_core_scheduler.rs`, `rt_deadline_guard.rs` |

### 2.2 Binary Capsule & Wire Magic Headers

| Magic | Size | Version | Owner / Scope | Source File |
| :--- | :--- | :--- | :--- | :--- |
| `SXSX` | 4 B | `v1` (`u16`) | Generic Server State Capsule (`SxsxHeader` = 72 B, SHA-256 + TLV sections) | `crates/sex-hotswap/src/sxsx_capsule.rs` |
| `SXKC` | 4 B | `v1` (`u16`) | Live Microkernel State Capsule (`SxkcHeader` = 100 B, SHA-256 + cap-table digest) | `crates/sex-hotswap/src/sxkc_kernel_capsule.rs` |
| `SXDM` | 4 B | `v1` (`u16`) | IOMMU DMAR & PCIe Device Lease Table (`DMA_TABLE_HEADER_LEN` = 48 B, SHA-256) | `crates/sex-hotswap/src/iommu_dma_preserve.rs` |
| `SXMG` | 4 B | `v1` (`u16`) | Cross-Machine `X9` Server Migration Frame (`SXMG_HEADER_LEN` = 48 B, SHA-256) | `crates/sex-hotswap/src/x9_server_migrate.rs` |
| `SXUS` | 4 B | `v1` (`u16`) | `sexusb` xHCI rings, HID reports & FIDO2 CTAPHID sessions | `servers/sexusb/src/hotswap_state.rs` |
| `SXIN` | 4 B | `v1` (`u16`) | `sexinput` pressed scancodes, keymap layers & multi-touch gestures | `servers/sexinput/src/hotswap_state.rs` |
| `SXAC` | 4 B | `v1` (`u16`) | `sexacpi` thermal zones, power profiles & fail-safe fan floors | `servers/sexacpi/src/hotswap_state.rs` |
| `SXBT` | 4 B | `v1` (`u16`) | `cufflinks` Bluetooth / LE Audio paired device leases | `servers/cufflinks/src/hotswap_state.rs` |
| `SXCLHSW1` | 8 B | `v1` (`u16`) | `collar` capability grants, monotonic taint marks & SHA-256 audit tip | `servers/collar/src/hotswap_state.rs` |
| `SXDH` | 4 B | `v1` (`u16`) | `sexdrive` NVMe namespaces, queue pairs, TRIM ranges & SMART counters | `servers/sexdrive/src/hotswap_state.rs` |
| `SXFHSW01` | 8 B | `v1` (`u32`) | `sexfiles` open FDs, POSIX byte locks, WAL txns, FDE slots & quotas | `servers/sexfiles/src/hotswap_state.rs` |
| `SXNETHS1` | 8 B | `v1` (`u32`) | `sexnet` TCP/UDP sockets, WireGuard peers/nonces, DNS cache & SSRF rules | `servers/sexnet/src/hotswap_state.rs` |
| `SBHS` | 4 B | `v1` (`u16`) | `sexbell` audio streams, Q15 crossfade splice & hardware mic shutter | `servers/sexbell/src/hotswap_state.rs` |
| `SXSX` | 4 B | `v1` (`u16`) | `sexdisplay` outputs, scanout framebuffers, cursor plane & accent cache | `servers/sexdisplay/src/hotswap_state.rs` |
| `SXHS0001` | 8 B | `v1` (`u32`) | `silk-shell` workspaces, window MRU stack, lock state, OOBE & X9 peers | `servers/silk-shell/src/hotswap_state.rs` |

---

## 3. Patchwork Live Update Orchestration

`servers/patchwork/src/live_update_orchestrator.rs` (`LiveUpdateOrchestrator`) is the entry point for all SexOS OTA bundles (`SignedOtaBundle`). Before planning any action, it enforces:

1. **M-of-N Release Signature Verification:** Domain-separated HMAC-SHA256 verification (`LIVE_BUNDLE_DOMAIN = b"SXOTA\x01LU"`, `LIVE_SIGNATURE_DOMAIN = b"SXOTA\x01LUSIG"`) against non-revoked, non-expired `TrustedReleaseKey` entries.
2. **Strict Anti-Rollback Epoch Enforcement:** Any bundle with `epoch <= current_epoch` is refused (`OrchestratorError::RollbackEpochRefused`).
3. **Automatic Strategy Classification (`UpdateStrategy`):** Classifies each `UpdateComponent` by `ComponentKind` (`App`, `CoreServer`, `Microkernel`, `Firmware`) and `sxkc_compatible` flag, computing a dependency-ordered `LiveUpdatePlan` over `boot_dag` with cycle detection.

```mermaid
flowchart TD
    Bundle["SignedOtaBundle (M-of-N Signatures + Epoch)"] --> Verify{"Verify M-of-N Keys & Epoch > Current?"}
    Verify -- "No (Revoked / Expired / Stale Epoch)" --> Reject["Refuse Update (OrchestratorError)"]
    Verify -- "Yes" --> Classify{"Classify ComponentKind"}

    Classify -- "ComponentKind::App" --> AppSwap["UpdateStrategy::ZeroRebootAppSwap<br/>TargetSlot::LiveInPlace (0 Reboot)"]
    Classify -- "ComponentKind::CoreServer" --> ServerSwap["UpdateStrategy::ZeroRebootServerSxsx<br/>boot_dag Topological Order (0 Reboot)"]
    Classify -- "ComponentKind::Microkernel<br/>(sxkc_compatible == true)" --> KernelSwap["UpdateStrategy::ZeroRebootKernelSxkc<br/>SXKC + SXDM + SMP Rendezvous (0 Reboot)"]
    Classify -- "ComponentKind::Microkernel<br/>(sxkc_compatible == false)" --> FallbackSlotB["UpdateStrategy::FirmwareRebootRequired<br/>sxkc_fallback_to_slot_b = true (SlotB)"]
    Classify -- "ComponentKind::Firmware" --> FirmwareSlotB["UpdateStrategy::FirmwareRebootRequired<br/>Stage StagedSlotBState & Schedule Reboot"]

    AppSwap --> Receipt["LiveUpdateReceipt (reboots_avoided++)"]
    ServerSwap --> Receipt
    KernelSwap --> Receipt
    FallbackSlotB --> RebootStage["StagedSlotBState -> confirm_slot_b_reboot()"]
    FirmwareSlotB --> RebootStage
```

---

## 4. Multi-Server `SXSX` Quiesce, Drain, Hydrate & Rollback Flow

Multi-server live `hotswap` is coordinated by `HotswapCoordinator` (`crates/sex-hotswap/src/quiesce_coordinator.rs`) paired with per-server `QuiesceGate` and `SxsxCapsule` (`crates/sex-hotswap/src/sxsx_capsule.rs`), and guarded by `ShadowCanaryRunner` (`crates/sex-hotswap/src/shadow_canary.rs`).

### 4.1 Canonical `boot_dag` Ordering
Servers are registered as `ServerNode` vertices in the SexOS dependency DAG:
```
collar -> sexdrive -> sexfiles -> sexnet -> sexbell -> sexdisplay -> silk-shell
```
`HotswapCoordinator` uses deterministic Kahn topological sorting with lexicographical tie-breaking, refusing cycles (`CoordinatorError::DependencyCycle`), unknown dependencies (`CoordinatorError::UnknownDependency`), and duplicate server IDs (`CoordinatorError::DuplicateServerId`).

### 4.2 Quiesce Gate & Transaction Sequence
Each server runs a `QuiesceGate` state machine (`GatePhase::Running -> Draining -> Quiesced -> Hydrating -> Running`, or `RollingBack` on fault):
- During `Draining`, in-flight IPC calls finish within `DEFAULT_MAX_DRAIN_US` (`2_000 us`), while newly arriving calls are buffered in a bounded FIFO queue (`DEFAULT_MAX_HELD_CALLS = 4_096`) rather than dropped.
- Once `Quiesced`, the server exports an integrity-checked `SxsxCapsule` (`SXSX` v1, 72-byte `SxsxHeader`, TLV `SxsxSection` records, SHA-256 payload digest, and order-independent capability-set hash that forbids capability inflation).
- The previous generation's binary digest and verified capsule are appended to `RollbackJournal`.
- After the new generation hydrates, `CanaryHealthProbe` / `ShadowCanaryRunner` validates latency (`DEFAULT_MAX_P99_US = 4_000`, `DEFAULT_MAX_P99_REGRESSION_PCT = 15`), zero faults (`DEFAULT_MAX_FAULTS = 0`), RSS growth (`DEFAULT_MAX_RSS_GROWTH_PCT = 20`), shadow response parity (`ShadowTrafficDiffer`, `DEFAULT_MAX_SHADOW_MISMATCHES = 0`), and required invariant bitmasks (`INVARIANT_IPC_RESPONSIVE | INVARIANT_CAPS_VALID | INVARIANT_STATE_HYDRATED`).
- If any server breaches the `< 4 ms` (`4_000 us`) quiesce budget, fails hydration, fails tamper verification, or triggers a canary failure, `HotswapCoordinator` atomically unwinds all previously swapped servers in **strict reverse topological order**, replaying held IPC calls in FIFO order with `total_dropped_clients == 0` and `reboot_required == false`.

```mermaid
sequenceDiagram
    participant C as HotswapCoordinator
    participant G as QuiesceGate (Per-Server)
    participant Old as Old Server Gen N
    participant New as New Server Gen N+1
    participant Canary as ShadowCanaryRunner
    participant Journal as RollbackJournal

    loop Each Server in boot_dag Topological Order
        C->>G: begin_quiesce (budget < 4 ms / 4_000 us)
        G->>Old: GatePhase::Draining (drain in-flight <= 2 ms, hold new IPC in FIFO)
        Old-->>G: in_flight == 0 -> GatePhase::Quiesced
        Old->>C: export SxsxCapsule (SXSX v1 + SHA-256 + cap-set digest)
        C->>Journal: record RollbackEntry (gen N + verified capsule)
        C->>New: swap binary + hydrate(SxsxCapsule) [GatePhase::Hydrating]
        New-->>C: verify zero cap inflation + state hydrated
        C->>Canary: soak & probe (p99 <= 4 ms, 0 faults, 0 shadow diffs, invariants)
        alt Canary Pass (CanaryVerdict::Promote)
            C->>G: commit -> GatePhase::Running (replay held FIFO IPC to Gen N+1)
        else Quiesce Overrun / Tamper / Canary Fail
            Canary-->>C: RollbackDirective (< 4 ms budget)
            loop Reverse Topological Order via RollbackJournal
                C->>G: GatePhase::RollingBack
                C->>Old: restore Gen N + re-hydrate saved SxsxCapsule
                C->>G: GatePhase::Running (replay held FIFO IPC to Gen N)
            end
            Note over C,Journal: TransactionOutcome::RolledBack (0 dropped clients, 0 Reboot)
        end
    end
```

### 4.3 The 11 Server `hotswap_state.rs` Capsules

Every core and peripheral SexOS server implements its own `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]` state capsule with domain-specific fail-closed invariants:

| Server | Magic / Ver | Key Structs | Preserved Live State & Fail-Closed Invariants |
| :--- | :--- | :--- | :--- |
| `collar` | `SXCLHSW1` / v1 | `CollarHotswapCapsule`, `PreservedCapGrant`, `PreservedTaintMark`, `PreservedAuditTip` | Zero capability inflation (`CAP_BITS_DIGEST_DOMAIN`), monotonic taint preservation, unbroken SHA-256 audit hash chain, fail-closed on tamper (`MAX_PRESERVED_GRANTS = 4_096`). |
| `sexdrive` | `SXDH` / v1 | `DriveHotswapCapsule`, `NamespaceGeometry`, `PreservedNvmeQueuePair`, `PreservedTrimRange` | Refuses export while NVMe DMA is in-flight; preserves up to `256` queue pairs, `4_096` TRIM ranges, and SMART counters with SHA-256 integrity. |
| `sexfiles` | `SXFHSW01` / v1 | `FilesHotswapCapsule`, `PreservedOpenFd`, `PreservedByteLock`, `PreservedJournalTxn`, `PreservedFdeSlot` | Zero-drop open FDs, POSIX byte-range locks, idempotent WAL journal replay (`<= 16 MiB`), FDE handle tokens (`ChaCha20-Poly1305` / `AES-256-XTS`), and origin quotas. |
| `sexnet` | `SXNETHS1` / v1 | `NetHotswapCapsule`, `PreservedTcpSocket`, `PreservedWgPeer`, `WgNonceFloor`, `PreservedSsrfPolicy` | Preserves up to `65_536` sockets, `4_096` WireGuard peers with strict monotonic TX/RX nonce floors (refuses nonce regression), DNS cache, and fail-closed SSRF allow-rules. |
| `sexbell` | `SBHS` / v1 | `BellHotswapCapsule`, `PreservedAudioStream`, `CrossfadeSpliceQ15`, `PreservedShutterState` | Preserves up to `64` 48 kHz streams with 32-sample Q15 glitchless crossfade splice; hardware mic shutter fails closed (muted + zeroed capture buffer) on corrupt/missing capsule. |
| `sexdisplay` | `SXSX` / v1 | `DisplayHotswapCapsule`, `PreservedDisplayOutput`, `PreservedSurface`, `CursorPlaneState`, `PreservedAccentCache` | Continuous scanout framebuffer physical address (4 KiB aligned) and stride (256 B aligned), triple-buffer slots, VRR/HDR10 state, WCAG AA accent contrast (`450..=2100`), `< 4 ms` swap budget. |
| `silk-shell` | `SXHS0001` / v1 | `ShellHotswapCapsule`, `PreservedWorkspace`, `PreservedWindowEntry`, `PreservedLockState`, `PreservedX9Peer` | Preserves up to `32` workspaces, `512` windows, MRU focus stack, `64` trusted X9 Continuity peers; lock screen (`session_locked`) fails closed on corrupt capsule. |
| `sexusb` | `SXUS` / v1 | `UsbHotswapState`, `XhciRingSeq`, `UsbDeviceLease`, `SessionContinuityReport` | Preserves up to `4` xHCI controller ring sequences and `32` USB device leases; enforces FIDO2 CTAPHID (`FIDO2_BROADCAST_CID = 0xFFFF_FFFF`) and HID session continuity (`verify_session_continuity`). |
| `sexinput` | `SXIN` / v1 | `InputHotswapState`, `ActiveGestureState`, `StuckKeyPolicy` | Preserves up to `16` pressed scancodes, `8` keymap layers, `5`-finger gestures, Q16 sensitivity/accel; prevents stuck keys via `StuckKeyPolicy::AutoReleaseOnHydrate` vs `PreserveHeldKeys`. |
| `sexacpi` | `SXAC` / v1 | `AcpiHotswapState`, `ThermalZoneState`, `PowerProfile` | Preserves up to `16` thermal zones and active power profile; enforces mandatory `FAILSAFE_FAN_FLOOR_PERMILLE = 250` (25%) fan floor on hydration and rejects under-floor states. |
| `cufflinks` | `SXBT` / v1 | `CufflinksHotswapState`, `BtDeviceLease` | Preserves up to `16` paired Bluetooth / LE Audio multipoint leases and battery state; fails closed by refusing discoverability when `adapter_powered == false`. |

---

## 5. Live `SXKC` Kernel Handoff, SMP Rendezvous & IOMMU `SXDM` Preservation

When `Patchwork` classifies a microkernel update as `UpdateStrategy::ZeroRebootKernelSxkc`, three modules in `crates/sex-hotswap/src/` orchestrate the live kernel replacement within `< 50 ms` (`DEFAULT_HANDOFF_BUDGET_US = 50_000`):

1. **`sxkc_kernel_capsule.rs` (`SxkcCapsule`, magic `SXKC` v1):** Serializes all live microkernel tables into a 100-byte header + fixed-wire records (`PreservedPd` up to `4_096`, `PreservedTask` up to `16_384`, `PreservedCapEntry` up to `65_536`, `ReservedPhysRange` up to `4_096`, bounded by `MAX_CAPSULE_BYTES = 16 MiB`). Protects against downgrade (`StaleEpoch` / `RollbackEpoch`), architecture mismatch (`KernelArch`), and capability forgery via an order-independent SHA-256 capability table digest (`compute_capability_table_sha256`).
2. **`kernel_handoff_plan.rs` (`KernelHandoffPlanner`, `SmpRendezvous`, `HandoffStateMachine`):**
   - Validates ELF64 `PT_LOAD` segments (`ElfLoadSegment`) and computes a collision-free bounce-pool `RelocationPlan` of 4 KiB-aligned `RelocationMove` entries guaranteed never to overlap any `ProtectedRegionKind` (active user PDs, DMA buffers, active framebuffer, `SXKC` capsule RAM, trampoline page).
   - Coordinates up to `MAX_SMP_CORES = 64` CPUs through `SmpRendezvous` (`Idle -> Parking -> AllParked`, or `AbortedUnparked` if any core exceeds `DEFAULT_MAX_PARK_US = 5_000 us`).
   - Advances `HandoffStateMachine` through `Idle -> ValidatingElf -> StagingPages -> ParkingSmp -> ExportingSxkc -> JumpingTrampoline -> Hydrated` (or `Aborted` with clean SMP unpark if any invariant or the `50_000 us` budget fails).
3. **`iommu_dma_preserve.rs` (`DmaPreservationTable`, magic `SXDM` v1):** Preserves active IOMMU translation tables (`IommuBackend::IntelVtd`, `AmdVi`, `ArmSmmuV3`), `IommuDomainEntry` mappings (up to `1_024` domains × `4_096` mappings), PCIe `PcieBdf` BARs and `MsiXVectorEntry` vectors (`PreservedDeviceLease`) so NVMe, Wi-Fi, USB, and GPU DMA engines continue uninterrupted across the kernel jump. Refuses any DMA mapping overlapping `KernelImage`/`SxkcCapsule` reserved RAM (`DmaIntoReservedMemory`) or writable cross-PD DMA overlap (`CrossPdDmaOverlap`), permitting only explicit `DmaPermissions::SharedReadOnly` sharing.

```mermaid
sequenceDiagram
    participant P as Patchwork Orchestrator
    participant Plan as KernelHandoffPlanner / FSM
    participant SMP as SmpRendezvous (<= 64 Cores)
    participant IOMMU as DmaPreservationTable (SXDM)
    participant SXKC as SxkcCapsule (SXKC v1)
    participant NewK as Replacement Microkernel

    P->>Plan: begin_handoff (ELF64 PT_LOAD + ProtectedRegions)
    Note over Plan: HandoffPhase::ValidatingElf -> StagingPages
    Plan->>Plan: compute collision-free 4 KiB RelocationPlan (0 overlap w/ FB, DMA, PDs)
    Plan->>SMP: initiate_park (max_park_us = 5_000 us)
    Note over Plan,SMP: HandoffPhase::ParkingSmp
    alt Any Secondary Core Stuck (> 5 ms)
        SMP-->>Plan: SmpParkTimeout -> AbortedUnparked (parked_mask == 0)
        Note over Plan: HandoffPhase::Aborted (old kernel stays live, 0 Reboot)
    else All Secondary Cores Parked
        SMP-->>Plan: RendezvousState::AllParked
        Plan->>IOMMU: seal SXDM v1 (verify 0 Kernel/SXKC overlap, 0 writable cross-PD overlap)
        Plan->>SXKC: seal SXKC v1 (PDs, Tasks, Caps + order-independent cap-table SHA-256)
        Note over Plan: HandoffPhase::ExportingSxkc -> JumpingTrampoline
        Plan->>NewK: execute trampoline handoff (elapsed < 50 ms budget)
        NewK->>SXKC: decode_verified (epoch > old, arch match, cap-table digest match)
        NewK->>IOMMU: decode_verified (adopt DMAR domains & PCIe leases)
        NewK->>SMP: unpark secondary cores -> HandoffPhase::Hydrated
    end
```

---

## 6. Microkernel Fast-Path Primitives (`crates/sex-ipc-fast/`)

To achieve bare-metal performance that matches or beats monolithic kernels while preserving microkernel isolation, Wave 42 introduced eight `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]` fast-path primitives in `crates/sex-ipc-fast/`, joined in Wave 43 by O(1) Capability Membranes:

| Module | Primary Types | Core Mechanism & Invariants |
| :--- | :--- | :--- |
| `direct_switch_ipc.rs` | `DirectSwitchEngine`, `Endpoint`, `ReplyCap`, `ThreadControlBlock` | Synchronous register-only 6-word (`IPC_PAYLOAD_WORDS = 6`) IPC call/reply that switches directly from caller to waiting server thread with **zero runqueue touches** (`runqueue_touches == 0`). Uses single-use, generation-tagged `ReplyCap` tokens that refuse replay (`ReplyCapAlreadyConsumed`) and cross-PD forgery (`CapOwnershipMismatch`). |
| `io_uring_ipc_ring.rs` | `IoUringIpcEngine`, `SqRing`, `CqRing`, `RegisteredBufTable` | Lock-free power-of-two submission/completion rings (`MAX_SQ_ENTRIES = 1024`, `MAX_CQ_ENTRIES = 2048`) with `MAX_REGISTERED_BUFS = 64` fixed zero-copy buffers, `IO_LINK` fail-fast chains, `DRAIN` ordering barriers, lossless CQ overflow spillover (`MAX_CQ_OVERFLOW_BACKLOG = 256`), and `SqPollState` (`ActivePolling` / `IdleSleep` with `DEFAULT_SQPOLL_IDLE_TIMEOUT_US = 1_000`). |
| `pe_core_scheduler.rs` | `PeCoreScheduler`, `SchedTask`, `SchedClass`, `TicklessIdlePlan` | Heterogeneous P-core / E-core energy-aware scheduler (`MAX_CORES = 64`, `MAX_TASKS = 256`). Routes `HardRealtime` (EDF) and `InteractiveUi` (240 Hz display / audio) to P-cores, `BackgroundEfficiency` (OTA/indexing) to E-cores, enforces `MAX_RT_UTIL_PERMILLE = 800` (80%) RT admission ceiling, supports thermal evacuation of movable tasks, and computes tickless `CStateTarget` (`C3` >= `100 us`, `C6` >= `1_000 us`). |
| `per_core_slab_cap.rs` | `PerCoreSlabPool`, `CapHandle`, `CapPayload`, `PoolConfig` | Per-core magazine-cached slab allocator (`DEFAULT_MAGAZINE_CAP = 32`, `DEFAULT_REFILL_BATCH = 16`) with lock-free local fast-path allocation/lookup, cross-core remote-free inboxes (`DEFAULT_REMOTE_INBOX_CAP = 64`), monotonic generation counters preventing ABA/use-after-revoke, and permanent slot retirement at `RETIRED_GENERATION = u32::MAX`. |
| `adaptive_poll_dma.rs` | `AdaptivePollController`, `DmaQueuePair`, `ScatterGatherList`, `PollMode` | Automatically transitions between `IrqSleep` (low load / power save), `HybridCoalesce`, and `BusyPoll` (high IOPS) with coalesced doorbells, 4 KiB-aligned `ScatterGatherList` validation (`MAX_SGL_SEGMENTS = 64`, refuses `SglError::WritableOverlap`), and live-hotswap `Quiescing -> Quiesced` drain with automatic IRQ re-arm. |
| `zc_pipe_splice.rs` | `ZcSplicePipe`, `ZcPageOwnershipTable`, `PhysPageFrame`, `RevokePolicy` | Zero-copy (`bytes_copied == 0`) 4 KiB physical page-flipping pipe between protection domains. Enforces single-writer exclusive ownership (`verify_exclusive_rw_invariant()`), two-phase atomic batch validation, and leak-free disconnect/abort (`ReturnToSource` or `QuarantineZeroed` into `KERNEL_QUARANTINE_PD = PdId(0)`). |
| `tlb_shootdown_batch.rs` | `TlbShootdownBatcher`, `TlbRange`, `AsidId`, `CommittedShootdown` | Coalesces contiguous page invalidations (`MAX_PENDING_RANGES = 32`), promotes `> 32` pages (`DEFAULT_FULL_FLUSH_THRESHOLD = 32`) to `FullAsidFlush`, supports 12-bit x86 PCID (`MAX_PCID = 0x0FFF`) and 16-bit ARM ASID (`MAX_ASID = 0xFFFF`), skips offline and lazy-idle cores (deferring flush to `on_core_wake`), and enforces bit-accurate ack barriers with zero self-IPIs. |
| `rt_deadline_guard.rs` | `RtDeadlineGuard`, `PriorityInheritanceTable`, `RtBudget` | Tracks per-task hard real-time budgets (`DISPLAY_240HZ_PERIOD_US = 4_166`, `AUDIO_QUANTUM_PERIOD_US = 2_667`), throttles budget overruns until next-period replenishment, and implements transitive priority inheritance with pre-blocking deadlock cycle rejection (`LockError::DeadlockCycleDetected`). |
| `capability_membrane.rs` | `MembraneRegistry`, `Membrane`, `DelegatedCap` | O(1) bulk capability revocation across sandboxed sub-trees (`MAX_MEMBRANES = 128`, `MAX_MEMBRANE_DEPTH = 8`). Revoking a membrane invalidates all transitively delegated capabilities in constant time with monotonic rights attenuation (`RIGHT_READ`..`RIGHT_REVOKE`). |

---

## 7. Wave 43 Server Superpowers & Observability Surfaces

Building on `SXSX` capsules and capability-isolated IPC channels, Wave 43 adds six native microkernel superpowers plus three UI observability surfaces:

1. **Time-Travel Snapshots (`crates/sex-hotswap/src/time_travel_snapshot.rs`):** `TimeTravelRing` retains up to `MAX_SNAPSHOTS = 32` integrity-checked server state checkpoints within a bounded byte budget (`DEFAULT_MAX_TOTAL_BYTES = 16 MiB`). Supports `< 2 ms` (`INSTANT_REWIND_BUDGET_US = 2_000`) rollback and forward stepping (`TimelineDirection`), emitting auditable `RewindReceipt` and `SnapshotDelta` telemetry.
2. **Live IPC Filter `graft` / `prune` (`crates/sex-hotswap/src/live_filter_graft.rs`):** `FilterPipeline` allows up to `MAX_FILTERS = 16` isolated filters (`PacketInspector`, `AudioEqVst`, `FsCompression`, `FsEncryption`, `AuditTap`, `Custom`) to be dynamically **grafted** into, **hotswapped** within, or **pruned** from a live server IPC channel without restarting the server. Enforces capability non-amplification, cumulative latency budget (`DEFAULT_MAX_CUMULATIVE_LATENCY_US = 2_000`), and explicit `FailPolicy` (`FailClosedDeny` vs `FailOpenBypass`).
3. **Cross-Machine `X9` + `SXSX` Live Server Migration (`crates/sex-hotswap/src/x9_server_migrate.rs`):** `MigrationSession` migrates a running server between SexOS nodes over `SXMG` v1 frames (`MutualAttestation -> PreCopyRounds -> QuiesceStopAndCopy -> TargetHydrate -> CutoverCommit`, or `AbortedSourceLive`). Uses replay-protected `AttestationProof`, up to `DEFAULT_MAX_PRECOPY_ROUNDS = 16` dirty-page delta rounds until `< 64 KiB` (`DEFAULT_CUTOVER_THRESHOLD_BYTES`), `< 15 ms` (`DEFAULT_MAX_CUTOVER_US = 15_000`) final cutover, and transparent `X9ProxyHandle` client rerouting.
4. **Per-App Virtual Views (`crates/sex-hotswap/src/per_app_virtual_view.rs`):** `VirtualViewRegistry` binds per-`AppPdId` isolated views combining `VfsOverlayView` (up to `32` mount rules), `NetViewPolicy` (up to `64` CIDR/protocol/direction rules), and `MediaViewBounds` (max surface dimensions/count and `ClipboardScope`) directly at the server boundary without kernel namespace sprawl.
5. **Shadow A/B Driver Runner (`crates/sex-hotswap/src/shadow_ab_driver.rs`):** `ShadowAbRunner` mirrors live primary driver requests (`MirroredRequest`) to a candidate shadow driver whose hardware writes are intercepted by `ShadowVirtualSink` (zero real hardware side effects). Tracks response parity (`MismatchRecord`) and `LatencyPercentiles` (`DEFAULT_MIN_REQUESTS = 64`, `DEFAULT_MAX_P99_RATIO_BPS = 11_500`), promoting via `hotswap` (`PromotedViaHotswap` + `HotswapPromotionReceipt`) or pruning on mismatch, latency regression, or side-effect violation.
6. **O(1) Capability Membranes (`crates/sex-ipc-fast/src/capability_membrane.rs`):** `MembraneRegistry` enables instant revocation of entire delegated capability sub-graphs for untrusted plugins, filters, or ephemeral workspaces.

### Observability & Control Surfaces (Canonical Terminology Enforced)
All user-facing control surfaces enforce canonical SexOS terminology (`graft`, `prune`, `hotswap`, `Reboot`) via automated `audit_canonical_terminology` checks:
- **SexOS Settings Hotswap Dashboard (`apps/settings/src/hotswap_dashboard.rs`):** `HotswapDashboardState` displays uptime without `Reboot`, `reboots_avoided`, `kernel_epoch`, per-server quiesce SLA badges (`< 4 ms` server / `< 50 ms` kernel `SXKC`), A/B slot status, and a 32-entry `HotswapHistoryRing`.
- **Spindle Live Inspector (`apps/spindle/src/live_inspector_ui.rs`):** `LiveInspectorState` provides three interactive tabs (`TimeTravel`, `FilterPipeline`, `ShadowAb`) for checkpoint rewind, filter `graft`/`prune`/`hotswap`, and shadow A/B promotion.
- **Silk Shell Live Migration & Hotswap HUD (`servers/silk-shell/src/live_migration_hud.rs`):** `LiveMigrationHud` renders non-blocking, auto-expiring toasts (`MAX_TOASTS = 16`) for server/kernel hotswaps, rollbacks, filter `graft`/`prune`, time-travel rewinds, and `X9` migration progress, with fail-closed lock-screen privacy redaction (`suppress_sensitive_when_locked = true`).

---

## 8. Technical Comparison vs. Linux

| Capability | SexOS (Waves 40–43) | Linux Equivalent | Architectural Difference |
| :--- | :--- | :--- | :--- |
| **Live Kernel Updates** | `SXKC` v1 state capsule + `KernelHandoffPlanner` + `SXDM` IOMMU preservation (`< 50 ms` target) | `kpatch` / `livepatch` (function-level ftrace redirection) or `kexec` (full cold kernel restart) | `kpatch` cannot change core data-structure layouts or replace the whole kernel; `kexec` tears down all user processes and resets hardware DMA. SexOS `SXKC` + `SXDM` replaces the entire kernel image while preserving user PDs, capabilities, and IOMMU DMA leases. |
| **Driver & Subsystem Updates** | Per-server `SXSX` live `hotswap` (`< 4 ms` quiesce, shadow canary, reverse-order rollback) | Monolithic `.ko` unload/reload (often blocked by refcounts) or full `Reboot` | Linux kernel modules share ring-0 memory; a crashing or leaked driver destabilizes the kernel and cannot be swapped under active FDs/sockets without dropping clients. SexOS isolates drivers in user-space servers with explicit binary state capsules. |
| **Driver Testing in Production** | `ShadowAbRunner` + `ShadowVirtualSink` (zero side effects, automated parity & p99 promotion) | None natively (requires A/B fleet rollouts or separate staging hardware) | Capability isolation allows mirroring live IPC traffic to a candidate driver with hardware writes trapped in a virtual sink before live `hotswap`. |
| **Async Batched I/O & IPC** | `IoUringIpcEngine` + `DirectSwitchEngine` + `ZcSplicePipe` | `io_uring` + `splice(2)` / `vmsplice(2)` | SexOS applies `io_uring`-style SQ/CQ batching and `SQPOLL` directly to microkernel capability IPC, paired with zero-runqueue-touch synchronous direct-switch IPC and exclusive-ownership page-flipping pipes. |
| **Per-App Isolation** | `VirtualViewRegistry` (VFS/Net/Media views) + `MembraneRegistry` (O(1) revocation) | `namespaces` + `cgroups` + `seccomp-bpf` + Landlock/LSM | Instead of ambient-authority path/syscall filters layered onto a shared kernel, SexOS enforces isolation via capability membranes and server-boundary virtual views with O(1) bulk revocation. |
| **Live Tracing / Filtering** | `FilterPipeline` (`graft` / `prune` isolated user-space filters with latency & capability caps) | `eBPF` (in-kernel bytecode verified by kernel verifier) | `eBPF` runs inside ring-0 and carries kernel-verifier complexity risk; SexOS grafts isolated user-space filters into IPC channels with explicit `FailClosedDeny`/`FailOpenBypass` policies. |
| **Live Process/Service Migration** | `MigrationSession` (`SXMG` v1 + `SXSX` + `X9ProxyHandle`, `< 15 ms` cutover) | `CRIU` (checkpoint/restore via `/proc` scraping + ptrace) | `CRIU` must reverse-engineer opaque kernel state from `/proc`; SexOS servers already serialize canonical `SXSX` state capsules, making cross-machine migration a direct transport over `X9`. |

---

## 9. Verification Status & Hardware Gap Audit (Candid Assessment)

> **Engineering Honesty Policy:** SexOS strictly separates **host-verified protocol/invariant proofs** from **bare-metal ring-0 hardware validation**. The table below states exactly what is proven today and what remains unverified until bare-metal ring-0 wiring and hardware testing on the target Alienware x17 R1 (Intel Core i7-11800H Tiger Lake-H, 8C/16T, Intel VT-d, NVMe, RTX 3080 Mobile).

### 9.1 Verified Today (Host Rust, `#![no_std]`, E2E Invariants & Fuzzing)

| Verification Layer | Exact Artifact / Command | Current Status |
| :--- | :--- | :--- |
| **Core Crate `#![no_std]` + `#![forbid(unsafe_code)]`** | `crates/sex-hotswap/src/*.rs` (11 modules, 152 unit tests), `crates/sex-ipc-fast/src/*.rs` (9 modules, 128 unit tests) | **PASS** — Zero external dependencies, pure integer math (`+soft-float`-safe), 0 warnings under `-D warnings`. |
| **Server Capsules & Orchestrator** | `servers/patchwork/src/live_update_orchestrator.rs` (12 tests) + 11 `servers/*/src/hotswap_state.rs` capsules (108 tests) + 3 UI controllers (`hotswap_dashboard`, `live_inspector_ui`, `live_migration_hud`: 40 tests) | **PASS** — All round-trip, tamper refusal, fail-closed, and canonical terminology tests pass. |
| **Wave 40 E2E Suite** | `tests/e2e_zero_reboot_hotswap.rs` | **PASS** — **143/143** passed (12 E2E multi-server `boot_dag` / rollback / tamper / fail-closed scenarios + 131 included unit tests). |
| **Wave 41 E2E Suite** | `tests/e2e_w41_live_kernel_hotswap.rs` | **PASS** — **129/129** passed (12 E2E `Patchwork` / `SXKC` / `SXDM` / `SmpRendezvous` / canary / 4 peripheral server scenarios + 117 included unit tests). |
| **Wave 42 E2E Suite** | `tests/e2e_w42_ipc_fast_invariants.rs` | **PASS** — **126/126** passed (12 E2E multi-module IPC / scheduler / PI / DMA / zero-copy splice / TLB / slab scenarios + 114 included unit tests). |
| **LibFuzzer Coverage (Waves 41–43)** | 6 dedicated fuzz targets: `fuzz_sxsx_capsule_coordinator`, `fuzz_server_hotswap_states`, `fuzz_sxkc_kernel_handoff_iommu`, `fuzz_patchwork_canary_usb_acpi`, `fuzz_direct_ipc_iouring_slab`, `fuzz_pe_sched_dma_splice_tlb_rt` | **PASS** — Registered in `fuzz/Cargo.toml` and `.github/workflows/assurance.yml` (93 CI fuzz bins, 119/119 = 100% seeded targets, `cargo check --locked` clean). |

### 9.2 Hardware & Ring-0 Wiring Gaps (NOT Yet Verified on Bare Metal)

The following components are **modeled and invariant-tested in pure Rust**, but **not yet wired into `kernel/src/` ring-0 assembly or validated on physical Alienware x17 R1 hardware**:

1. **Physical Trampoline Assembly Jump (`HandoffPhase::JumpingTrampoline`):** `KernelHandoffPlanner` proves collision-free 4 KiB physical relocation plans in Rust, but the actual identity-mapped x86_64 assembly trampoline that copies segments, disables/switches `CR3`, reloads `GDT`/`IDT`/`MSRs`, and jumps to the replacement ELF64 entry point has not been wired into `kernel/src/` or executed on real silicon.
2. **Real Intel VT-d DMAR Hardware Table Handoff (`IommuBackend::IntelVtd`):** `DmaPreservationTable` (`SXDM` v1) validates domain/BDF/BAR/MSI-X invariants and prevents cross-PD/kernel overlaps, but live handoff of physical VT-d root-table/context-table registers (`RTADDR_REG`, `GCMD_REG`) across a kernel jump while NVMe, Wi-Fi, and GPU DMA engines are actively streaming has not been tested on the Alienware x17 R1 chipset.
3. **Real x2APIC NMI / IPI Secondary Core Parking (`SmpRendezvous`):** `SmpRendezvous` enforces `< 5 ms` park timeouts and clean unpark aborts in the state machine, but physical x2APIC NMI delivery, cache-coherency barriers (`WBINVD`/MFENCE), and wall-clock `< 50 ms` total handoff timing across all 16 logical threads of the Tiger Lake-H CPU remain to be measured on bare metal.
4. **Ring-0 Trap, Page-Table & Hardware Interrupt Wiring for `crates/sex-ipc-fast/`:**
   - `DirectSwitchEngine` and `IoUringIpcEngine` require wiring into the kernel's `SYSCALL`/`SYSRET` fast-path and shared-memory ring mappings.
   - `ZcSplicePipe` requires live x86_64 PTE remap + `TlbShootdownBatcher` hardware `INVPCID` and APIC IPI delivery.
   - `PeCoreScheduler` and `RtDeadlineGuard` require hardware TSC/APIC timer preemption, MSR thermal-throttle interrupts (`IA32_THERM_STATUS`), and `MWAIT` C-state transitions (`C3`/`C6`).
   - `AdaptivePollController` and `DmaQueuePair` require binding to live NVMe/NIC PCIe BAR doorbells and MSI-X vectors.
5. **Live Multi-Node `X9` Network Transport for `MigrationSession` (`SXMG`):** `MigrationSession` verifies attestation proofs, replay nonces, dirty-page convergence, and `< 15 ms` cutover logic in-memory; end-to-end wire transport over live encrypted `X9` sockets between two physical SexOS machines has not yet been exercised.
6. **Hardware-Backed Latency & Soak Telemetry:** All latency figures verified today (`< 4 ms` quiesce, `< 50 ms` kernel handoff, `< 2 ms` rewind) are enforced as deterministic state-machine invariants and simulated timing models (`SimulatedHotswapBackend`, `TimingModel`). Real-world p99 tail latencies under load on the Alienware x17 R1 must be measured once ring-0 wiring is complete.
