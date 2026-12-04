# SexOS Waves 40–44 Zero-Reboot & `sex-ipc-fast` Engineering Scorecard

- **Date:** 2026-12-03
- **Baseline Commit:** `1080de88c` (`chore(wave-43): integrate Wave 43 server superpowers, O(1) capability membrane, W42 E2E & 93 CI fuzz bins (430 lanes)`)
- **Branch / Lane:** `next-wave/w44-l9-scoreboard-refresh` (Wave 44, Lane 9)
- **Compiler:** `rustc 1.99.0-nightly (0e29c21d9 2026-07-21)`
- **Verification Scope:** **Host-side `#![no_std]` unit, integration, and invariant tests + static resource efficiency audit.** Bare-metal x17 hardware validation and KVM `-cpu host` microbenchmarks are **pending** and explicitly separated below.

---

## 1. Executive Verification Summary

| Verification Layer | Status | Verified Result | Environment / Caveat |
| :--- | :---: | :--- | :--- |
| **`crates/sex-hotswap` unit suite** | **PASS** | `152 passed; 0 failed; 0 ignored` (`0.01s`) | Host-side `rustc --edition=2021 --test` (`#![no_std]` crate) |
| **`crates/sex-ipc-fast` unit suite** | **PASS** | `128 passed; 0 failed; 0 ignored` (`0.01s`) | Host-side `rustc --edition=2021 --test` (`#![no_std]` crate) |
| **Wave 40 E2E (`e2e_zero_reboot_hotswap.rs`)** | **PASS** | `143 passed; 0 failed; 0 ignored` (`0.01s`) — `12` E2E + `105` server/shell + `26` crate unit | Host-side integration & invariant harness |
| **Wave 41 E2E (`e2e_w41_live_kernel_hotswap.rs`)** | **PASS** | `129 passed; 0 failed; 0 ignored` (`0.00s`) — `12` E2E + `65` server/patchwork + `52` crate unit | Host-side integration & invariant harness |
| **Wave 42 E2E (`e2e_w42_ipc_fast_invariants.rs`)** | **PASS** | `126 passed; 0 failed; 0 ignored` (`0.00s`) — `12` E2E + `114` crate unit | Host-side integration & invariant harness |
| **Total Test Executions / Unique Tests** | **PASS** | **678** raw executions / **486** deduplicated unique tests (`0` failures) | `192` crate unit tests are re-executed inside the standalone E2E harnesses |
| **Resource Efficiency Audit** | **GREEN** | `OVERALL=GREEN \| Monoliths=GREEN (0 > 10000, 0 > 5000) \| Kernel=GREEN (23455/24700) \| Fonts=GREEN (0 direct, 0 sex-font, 30 shared-pool)` | Live run of `python3 scripts/resource_efficiency_audit.py` |
| **Fuzz Corpus Targets (`fuzz/Cargo.toml`)** | **INVENTORIED** | `119` total `[[bin]]` targets (`93` CI fuzz bins integrated through Wave 43) | Static manifest count; continuous fuzzing runs in CI |
| **Bare-Metal x17 Validation** | **PENDING** | *Not yet executed on physical x17 hardware* | Requires physical x17 target (live SXKC handoff, IOMMU DMA, NVMe/NIC/GPU quiesce) |
| **KVM `-cpu host` Perf Scoreboard** | **PENDING** | `0/15` KVM headline rows measured (see [`SCOREBOARD.md`](./SCOREBOARD.md)) | Requires Linux x86_64 KVM runner (`-accel kvm -cpu host`) |

---

## 2. Live-Verified Host-Side Test Matrix (Waves 40–43)

All five test binaries were compiled and executed live from the worktree root with zero failures and zero ignored tests.

### 2.1 `crates/sex-hotswap` (`152` passed)

```sh
rustc --edition=2021 --test crates/sex-hotswap/src/lib.rs -o /tmp/w44_l9_hs && /tmp/w44_l9_hs
```

| Module | Wave | Source Lines | Passing Tests | Scope |
| :--- | :---: | ---: | ---: | :--- |
| `sxsx_capsule.rs` | W40 | 1,736 | 14 | SXSX binary capsule framing, CRC/SHA integrity, schema versioning |
| `quiesce_coordinator.rs` | W40 | 1,916 | 12 | Zero-drop IPC quiesce & drain barrier coordination |
| `sxkc_kernel_capsule.rs` | W41 | 1,526 | 14 | SXKC live-kernel handoff capsule serialization & verification |
| `kernel_handoff_plan.rs` | W41 | 2,003 | 14 | Collision-free relocation plan, SMP rendezvous park/jump, 50 ms budget |
| `shadow_canary.rs` | W41 | 1,168 | 12 | Shadow canary soak & automatic rollback policy |
| `iommu_dma_preserve.rs` | W41 | 1,897 | 12 | VT-d / AMD-Vi / SMMUv3 DMA & MSI-X lease preservation invariants |
| `time_travel_snapshot.rs` | W43 | 1,500 | 16 | Deterministic server state snapshot & time-travel rollback |
| `live_filter_graft.rs` | W43 | 1,851 | 14 | Live IPC filter chain graft/prune with fail-open & fail-closed guards |
| `x9_server_migrate.rs` | W43 | 2,262 | 14 | Cross-node/cross-domain live server migration protocol |
| `per_app_virtual_view.rs` | W43 | 2,314 | 16 | Per-app VFS/net/media virtual view & monotonic capability attenuation |
| `shadow_ab_driver.rs` | W43 | 1,547 | 14 | Shadow A/B driver mirroring & divergence detection |
| `lib.rs` | W40–W43 | 22 | — | `#![no_std]` crate root & module exports |
| **Total** | | **19,742** | **152** | **100% pass (`0.01s`)** |

### 2.2 `crates/sex-ipc-fast` (`128` passed)

```sh
rustc --edition=2021 --test crates/sex-ipc-fast/src/lib.rs -o /tmp/w44_l9_ipc && /tmp/w44_l9_ipc
```

| Module | Wave | Source Lines | Passing Tests | Scope |
| :--- | :---: | ---: | ---: | :--- |
| `direct_switch_ipc.rs` | W42 | 2,305 | 14 | Zero-runqueue-touch synchronous fast-path call/reply & one-shot `ReplyCap` |
| `io_uring_ipc_ring.rs` | W42 | 2,045 | 14 | Fixed-buffer SQ/CQ ring, `IO_LINK`, `DRAIN`, lossless CQ overflow |
| `pe_core_scheduler.rs` | W42 | 1,891 | 15 | P-core/E-core placement, EDF RT admission (≤80%), thermal evacuation, tickless idle |
| `per_core_slab_cap.rs` | W42 | 1,719 | 14 | Lock-free per-core slab, cross-core remote free, ABA generation guard |
| `adaptive_poll_dma.rs` | W42 | 1,841 | 13 | Adaptive IRQ/hybrid/busy-poll controller, SGL overlap refusal, DMA quiesce |
| `zc_pipe_splice.rs` | W42 | 1,705 | 14 | Zero-copy page-flip splice (`bytes_copied == 0`), exclusive RW invariant |
| `tlb_shootdown_batch.rs` | W42 | 1,495 | 15 | 64-core range coalescing, lazy idle skip, 12-bit PCID bounds, ASID promotion |
| `rt_deadline_guard.rs` | W42 | 1,813 | 15 | 240 Hz display / pro-audio budgets, transitive PI, deadlock cycle refusal |
| `capability_membrane.rs` | W43 | 1,280 | 14 | O(1) capability membrane enforcement & attenuation |
| `lib.rs` | W42–W43 | 26 | — | `#![no_std]` crate root & module exports |
| **Total** | | **16,120** | **128** | **100% pass (`0.01s`)** |

### 2.3 Standalone E2E Integration & Invariant Suites (`398` raw / `206` non-overlapping)

```sh
rustc --edition=2021 --test tests/e2e_zero_reboot_hotswap.rs -o /tmp/w44_l9_e2e40 && /tmp/w44_l9_e2e40
rustc --edition=2021 --test tests/e2e_w41_live_kernel_hotswap.rs -o /tmp/w44_l9_e2e41 && /tmp/w44_l9_e2e41
rustc --edition=2021 --test tests/e2e_w42_ipc_fast_invariants.rs -o /tmp/w44_l9_e2e42 && /tmp/w44_l9_e2e42
```

| Suite File | Lines | Total Passing | Dedicated E2E Scenarios | Included Server / Component Tests | Included Crate Unit Tests |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `tests/e2e_zero_reboot_hotswap.rs` (W40) | 2,081 | **143** | 12 (`e2e_zero_reboot_hotswap_proofs`) | 105 (6 server capsules + `silk_shell`: 47) | 26 (`sxsx_capsule`, `quiesce_coordinator`) |
| `tests/e2e_w41_live_kernel_hotswap.rs` (W41) | 1,464 | **129** | 12 (`e2e_w41_tests`) | 65 (4 server capsules + Patchwork: 12 + Dashboard: 13) | 52 (4 W41 `sex-hotswap` modules) |
| `tests/e2e_w42_ipc_fast_invariants.rs` (W42) | 1,568 | **126** | 12 (`e2e_w42_tests`) | 0 | 114 (8 W42 `sex-ipc-fast` modules) |
| **Total** | **5,113** | **398** | **36** | **170** | **192** |

---

## 3. Server Hotswap State Capsules (11/11 Servers)

All 11 system servers implement a dedicated `hotswap_state.rs` SXSX state capsule:

| Server | Capsule Path | Lines | Verified In |
| :--- | :--- | ---: | :--- |
| `collar` | `servers/collar/src/hotswap_state.rs` | 1,543 | `e2e_zero_reboot_hotswap.rs` (`10` tests) |
| `cufflinks` | `servers/cufflinks/src/hotswap_state.rs` | 999 | `e2e_w41_live_kernel_hotswap.rs` (`10` tests) |
| `sexacpi` | `servers/sexacpi/src/hotswap_state.rs` | 1,075 | `e2e_w41_live_kernel_hotswap.rs` (`10` tests) |
| `sexbell` | `servers/sexbell/src/hotswap_state.rs` | 1,186 | `e2e_zero_reboot_hotswap.rs` (`10` tests) |
| `sexdisplay` | `servers/sexdisplay/src/hotswap_state.rs` | 1,488 | `e2e_zero_reboot_hotswap.rs` (`9` tests) |
| `sexdrive` | `servers/sexdrive/src/hotswap_state.rs` | 1,116 | `e2e_zero_reboot_hotswap.rs` (`10` tests) |
| `sexfiles` | `servers/sexfiles/src/hotswap_state.rs` | 1,484 | `e2e_zero_reboot_hotswap.rs` (`9` tests) |
| `sexinput` | `servers/sexinput/src/hotswap_state.rs` | 1,021 | `e2e_w41_live_kernel_hotswap.rs` (`10` tests) |
| `sexnet` | `servers/sexnet/src/hotswap_state.rs` | 1,608 | `e2e_zero_reboot_hotswap.rs` (`10` tests) |
| `sexusb` | `servers/sexusb/src/hotswap_state.rs` | 1,253 | `e2e_w41_live_kernel_hotswap.rs` (`10` tests) |
| `silk-shell` | `servers/silk-shell/src/hotswap_state.rs` | 1,761 | `e2e_zero_reboot_hotswap.rs` (`47` tests, shell+capsule) |
| **Total (11 servers)** | `servers/*/src/hotswap_state.rs` | **14,534** | **11/11 covered** |

### Codebase Footprint Summary (Waves 40–43 Additions)

- `crates/sex-hotswap/src/*.rs`: **19,742** lines (12 files)
- `crates/sex-ipc-fast/src/*.rs`: **16,120** lines (10 files)
- `servers/*/src/hotswap_state.rs`: **14,534** lines (11 files)
- **Subtotal (core crates + server capsules):** **50,396** lines
- `tests/e2e_{zero_reboot_hotswap,w41_live_kernel_hotswap,w42_ipc_fast_invariants}.rs`: **5,113** lines (3 files)
- **Combined verified source + E2E footprint:** **55,509** lines

---

## 4. Resource Efficiency & Kernel Budget Audit

Executed live via `python3 scripts/resource_efficiency_audit.py`:

```text
SexOS Resource Efficiency Audit: OVERALL=GREEN | Monoliths=GREEN (0 > 10000, 0 > 5000) | Kernel=GREEN (23455/24700) | Fonts=GREEN (0 direct, 0 sex-font, 30 shared-pool)
```

| Gate | Status | Measured | Budget / Rule |
| :--- | :---: | :--- | :--- |
| **Overall** | **GREEN** | All gates passing | Zero regressions |
| **Monoliths** | **GREEN** | `0` files > 10,000 LoC; `0` files > 5,000 LoC | Hard ceiling 5,000 / 10,000 LoC |
| **Kernel LoC** | **GREEN** | `23,455` / `24,700` LoC (`1,245` LoC headroom) | Microkernel ceiling 24,700 LoC |
| **Font Pool Hygiene** | **GREEN** | `0` direct, `0` `sex-font`, `30` shared-pool | Shared-pool only |

---

## 5. Honest Boundary: Verified Host-Side vs. Pending Hardware / KVM Validation

To prevent conflating deterministic host-side proofs with physical hardware measurements, this scorecard maintains a strict boundary:

### Verified Today (Host-Side `#![no_std]` Determinism & Invariants)
- **State machine & safety invariants:** SXSX/SXKC framing, SHA-256 tamper rejection, zero-overlap relocation planning, SMP rendezvous park/abort, IOMMU cross-PD writable DMA refusal, transitive priority inheritance & deadlock cycle refusal, one-shot `ReplyCap` replay/forgery refusal, zero-copy exclusive RW ownership, 64-core TLB shootdown masking, and monotonic virtual-view attenuation.
- **Zero-regression structural budgets:** Kernel LoC (`23,455 / 24,700`), monolith limits (`0 > 5,000`), and shared font pool (`30/30`).

### Still Pending (Requires Bare-Metal x17 or Linux KVM `-cpu host`)
1. **Bare-Metal x17 Live Kernel Handoff (`SXKC`):** Real CR3/IDT/GDT/LAPIC handoff, physical framebuffer preservation across kernel swap, and measured wall-clock handoff latency against the `<= 50 ms` design budget.
2. **Bare-Metal x17 IOMMU & Device Quiesce:** Live Intel VT-d / AMD-Vi / SMMUv3 root-table handoff with active NVMe, NIC, USB, and GPU (`sexgpu-nv`) DMA queues under load.
3. **KVM `-cpu host` Microbenchmarks (`sex-ipc-fast` vs. Linux):** Real cycle counts for `direct_switch_ipc`, `io_uring_ipc_ring`, `tlb_shootdown_batch`, and the 15-row headline matrix in [`docs/perf/SCOREBOARD.md`](./SCOREBOARD.md) (currently `0/15` KVM rows measured; verified TCG baselines remain isolated in their own column).
4. **Wave 44 Integration & Hardware Soak:** End-to-end live OTA server + kernel upgrade soak on physical x17 hardware with live display/audio/network sessions.
