# Cherry-Pick Roadmap to `master` (Waves 40–44 & Selected Standalone Crates)

**Target Branch:** `master` (baseline verified against `9f8ff2117` — `Ledger: master CI green`)  
**Source Branch:** `next-wave/integrated` (`1080de88c`, Wave 43 integrated / Wave 44 documentation & hygiene)  
**Goal:** Land the standalone, `#![no_std]` + `#![forbid(unsafe_code)]` crates, live orchestrator, server hotswap state capsules, and post-split UI controllers onto `master` in **small, independent, CI-green PRs** ordered from zero conflict risk to highest coordination requirement — without touching pinned `main.rs` files or importing `kernel(diet)` churn.

---

## Executive Summary & PR Sequencing

| Order | Slice | Scope | Conflict Risk vs. `master` | Prerequisites on `master` | Exact Source Footprint |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | **Slice 1** | Zero-conflict standalone `#![no_std]` crates (`sex-hotswap`, `sex-ipc-fast`, `sex-arch-aarch64`) + standalone tests, W42 E2E, & fuzz targets | **Zero** (all 3 crate directories have `0` files on `master`) | None | 27 crate `.rs` files (`42,978` lines, `334` unit tests) + 1 E2E (`1,568` lines, `126` tests) + 5 fuzz targets (`3,578` lines) |
| **2** | **Slice 2** | Standalone Patchwork live orchestrator (`servers/patchwork/`) + architecture & operator docs | **Zero** (`servers/patchwork/` has `0` files on `master`) | Slice 1 (for `sex-hotswap` conceptual alignment; compiles standalone) | 3 server `.rs` files (`3,505` lines, `22` unit tests) + 1 fuzz target (`617` lines) + 7 docs (`1,188` lines) |
| **3** | **Slice 3** | 10 unpinned server `hotswap_state.rs` capsules (`sexdisplay`, `sexnet`, `sexfiles`, `sexbell`, `collar`, `sexdrive`, `sexusb`, `sexinput`, `sexacpi`, `cufflinks`) | **Very Low** (pure new-file additions; **pinned `main.rs` untouched**) | Slice 1 | 10 `.rs` files (`12,773` lines, `98` standalone unit tests) |
| **4** | **Slice 4** | Post-`#954` Shell Split & UI Controllers (`silk-shell` capsule & HUD, `settings` dashboard, `spindle` live inspector) + full multi-server E2E & fuzz targets | **Medium** (`servers/silk-shell/` has `30` files & `apps/spindle/` has `17` files on `master`) | **`#954` (silk-shell split)**, **`#959` (self-build)**, Slices 1–3 | 4 `.rs` files (`6,420` lines, `40` standalone tests) + 2 E2E suites (`3,545` lines, `272` tests) + 2 fuzz targets (`1,564` lines) |
| **—** | **Slice 5** | **Explicitly Skip / Do Not Cherry-Pick** (`kernel(diet)` Wave 4/8/16/18 commits) | **N/A (Blocked)** | Never cherry-pick | 4 `kernel/src/` diet commits (`-1,678` packed lines) |

> **Golden Rule for Every PR:** Prefer file-level extraction (`git checkout <source-commit> -- <paths>`) into a clean branch cut from current `master` over raw `git cherry-pick` of integrated merge commits. Every module in Slices 1–3 compiles and passes `rustc --edition 2021 --test` with **zero external crates** and **zero modifications to existing `master` files** (except optional `fuzz/Cargo.toml` and `.github/workflows/assurance.yml` entries when registering fuzz targets).

---

## Slice 1 — Zero-Conflict Standalone `#![no_std]` Crates

All three crates are pure `#![cfg_attr(not(test), no_std)]`, `#![forbid(unsafe_code)]`, `extern crate alloc` libraries with `0` existing files on `master`. They can land together or as three separate single-crate PRs (`1a: sex-hotswap`, `1b: sex-ipc-fast`, `1c: sex-arch-aarch64`) with **zero merge conflict risk**.

### 1a. `crates/sex-hotswap/src/` — Zero-Reboot Hotswap & Server Superpowers (`12` files, `19,742` lines, `152` tests)

| File | Exact Lines | Role |
| :--- | ---: | :--- |
| `crates/sex-hotswap/src/lib.rs` | 22 | Crate root (`#![cfg_attr(not(test), no_std)]`, `#![forbid(unsafe_code)]`) |
| `crates/sex-hotswap/src/sxsx_capsule.rs` | 1,736 | `SXSX` v1 binary server state capsule codec & CRC/integrity checks |
| `crates/sex-hotswap/src/quiesce_coordinator.rs` | 1,916 | Multi-server dependency-ordered quiesce/drain/hydrate/rollback coordinator |
| `crates/sex-hotswap/src/sxkc_kernel_capsule.rs` | 1,526 | `SXKC` v1 live microkernel state capsule codec |
| `crates/sex-hotswap/src/kernel_handoff_plan.rs` | 2,003 | SMP live kernel handoff planner & barrier sequencing |
| `crates/sex-hotswap/src/shadow_canary.rs` | 1,168 | Shadow canary soak & automated rollback engine |
| `crates/sex-hotswap/src/iommu_dma_preserve.rs` | 1,897 | IOMMU DMAR lease preservation across live handoff |
| `crates/sex-hotswap/src/time_travel_snapshot.rs` | 1,500 | Server time-travel state snapshot & rewind ring (Wave 43) |
| `crates/sex-hotswap/src/live_filter_graft.rs` | 1,851 | Live IPC filter graft pipeline (Wave 43) |
| `crates/sex-hotswap/src/x9_server_migrate.rs` | 2,262 | Cross-node X9 server state migration protocol (Wave 43) |
| `crates/sex-hotswap/src/per_app_virtual_view.rs` | 2,314 | Per-app virtualized server view & capability scoping (Wave 43) |
| `crates/sex-hotswap/src/shadow_ab_driver.rs` | 1,547 | Live A/B shadow driver traffic mirroring & diffing (Wave 43) |
| **Subtotal** | **19,742** | **152 unit tests** |

### 1b. `crates/sex-ipc-fast/src/` — High-Performance IPC, Scheduling & Capability Membrane (`10` files, `16,120` lines, `128` tests)

| File | Exact Lines | Role |
| :--- | ---: | :--- |
| `crates/sex-ipc-fast/src/lib.rs` | 26 | Crate root (`#![cfg_attr(not(test), no_std)]`, `#![forbid(unsafe_code)]`) |
| `crates/sex-ipc-fast/src/direct_switch_ipc.rs` | 2,305 | Direct-switch synchronous IPC fast-path & `ReplyCap` delegation |
| `crates/sex-ipc-fast/src/io_uring_ipc_ring.rs` | 2,045 | Batched async `io_uring`-class SQ/CQ IPC rings |
| `crates/sex-ipc-fast/src/pe_core_scheduler.rs` | 1,891 | Heterogeneous P-core / E-core energy-aware scheduler |
| `crates/sex-ipc-fast/src/per_core_slab_cap.rs` | 1,719 | Per-core slab & generation-tagged capability cache |
| `crates/sex-ipc-fast/src/adaptive_poll_dma.rs` | 1,841 | Adaptive poll-mode & scatter-gather DMA controller |
| `crates/sex-ipc-fast/src/zc_pipe_splice.rs` | 1,705 | Zero-copy page-flipping pipe & ring splice |
| `crates/sex-ipc-fast/src/tlb_shootdown_batch.rs` | 1,495 | Coalesced IPI TLB shootdown & PCID/ASID lazy-flush manager |
| `crates/sex-ipc-fast/src/rt_deadline_guard.rs` | 1,813 | Hard real-time budget enforcer & priority inheritance |
| `crates/sex-ipc-fast/src/capability_membrane.rs` | 1,280 | O(1) capability membrane & epoch revocation (Wave 43) |
| **Subtotal** | **16,120** | **128 unit tests** |

### 1c. `crates/sex-arch-aarch64/src/` — ARMv8-A Hardware Abstraction Layer (`5` files, `7,116` lines, `54` tests)

| File | Exact Lines | Role |
| :--- | ---: | :--- |
| `crates/sex-arch-aarch64/src/lib.rs` | 13 | Crate root (`#![cfg_attr(not(test), no_std)]`, `#![forbid(unsafe_code)]`) |
| `crates/sex-arch-aarch64/src/paging_mmu.rs` | 1,875 | ARMv8-A 4-level W^X MMU & page-table builder |
| `crates/sex-arch-aarch64/src/gicv3_timer.rs` | 1,451 | GICv3 distributor/redistributor & Generic Architectural Timer |
| `crates/sex-arch-aarch64/src/virtio_mmio.rs` | 2,233 | VirtIO 1.2 MMIO transport & split virtqueues |
| `crates/sex-arch-aarch64/src/dtb_boot.rs` | 1,544 | Flattened Device Tree (FDT/DTB) parser & boot handoff |
| **Subtotal** | **7,116** | **54 unit tests** |

### 1d. Slice 1 Standalone E2E & Fuzz Targets

| File | Exact Lines | Seed Directory | Covers |
| :--- | ---: | :--- | :--- |
| `tests/e2e_w42_ipc_fast_invariants.rs` | 1,568 | — | End-to-end invariants for `crates/sex-ipc-fast/` (`126` tests) |
| `fuzz/fuzz_targets/fuzz_sxsx_capsule_coordinator.rs` | 597 | `fuzz/seeds/fuzz_sxsx_capsule_coordinator/` | `sxsx_capsule` + `quiesce_coordinator` |
| `fuzz/fuzz_targets/fuzz_sxkc_kernel_handoff_iommu.rs` | 789 | `fuzz/seeds/fuzz_sxkc_kernel_handoff_iommu/` | `sxkc_kernel_capsule` + `kernel_handoff_plan` + `iommu_dma_preserve` |
| `fuzz/fuzz_targets/fuzz_direct_ipc_iouring_slab.rs` | 613 | `fuzz/seeds/fuzz_direct_ipc_iouring_slab/` | `direct_switch_ipc` + `io_uring_ipc_ring` + `per_core_slab_cap` |
| `fuzz/fuzz_targets/fuzz_pe_sched_dma_splice_tlb_rt.rs` | 790 | `fuzz/seeds/fuzz_pe_sched_dma_splice_tlb_rt/` | `pe_core_scheduler` + `adaptive_poll_dma` + `zc_pipe_splice` + `tlb_shootdown_batch` + `rt_deadline_guard` |
| `fuzz/fuzz_targets/fuzz_aarch64_hal_mmu_dtb_virtio.rs` | 789 | `fuzz/seeds/fuzz_aarch64_hal_mmu_dtb_virtio/` | All 4 `crates/sex-arch-aarch64/` modules |

*(Note: Registering each fuzz target in `fuzz/Cargo.toml` and `.github/workflows/assurance.yml` requires only appending `[[bin]]` stanzas and target names; `fuzz/Cargo.lock` stays untouched.)*

### Slice 1 Verification Commands

```bash
# 1. Compile and run all 3 standalone crates (expected: 152 + 128 + 54 = 334 passed)
rustc --edition 2021 --test crates/sex-hotswap/src/lib.rs -o /tmp/test_sex_hotswap && /tmp/test_sex_hotswap --quiet
rustc --edition 2021 --test crates/sex-ipc-fast/src/lib.rs -o /tmp/test_sex_ipc_fast && /tmp/test_sex_ipc_fast --quiet
rustc --edition 2021 --test crates/sex-arch-aarch64/src/lib.rs -o /tmp/test_sex_arch_aarch64 && /tmp/test_sex_arch_aarch64 --quiet

# 2. Run Wave 42 sex-ipc-fast E2E invariant suite (expected: 126 passed)
rustc --edition 2021 --test tests/e2e_w42_ipc_fast_invariants.rs -o /tmp/test_e2e_w42 && /tmp/test_e2e_w42 --quiet

# 3. Verify fuzz target compilation without touching Cargo.lock
(cd fuzz && cargo check --locked \
  --bin fuzz_sxsx_capsule_coordinator \
  --bin fuzz_sxkc_kernel_handoff_iommu \
  --bin fuzz_direct_ipc_iouring_slab \
  --bin fuzz_pe_sched_dma_splice_tlb_rt \
  --bin fuzz_aarch64_hal_mmu_dtb_virtio)

# 4. Cleanup temporary binaries
rm -f /tmp/test_sex_hotswap /tmp/test_sex_ipc_fast /tmp/test_sex_arch_aarch64 /tmp/test_e2e_w42
```

---

## Slice 2 — Standalone Patchwork Live Orchestrator & Docs

`servers/patchwork/` has `0` files on `master` and compiles completely standalone (`#![cfg_attr(not(test), no_std)]`, `#![forbid(unsafe_code)]`, `extern crate alloc`).

### 2a. `servers/patchwork/src/` (`3` files, `3,505` lines, `22` tests)

| File | Exact Lines | Role |
| :--- | ---: | :--- |
| `servers/patchwork/src/lib.rs` | 10 | Library root (`#![cfg_attr(not(test), no_std)]`, `#![forbid(unsafe_code)]`) |
| `servers/patchwork/src/live_update_orchestrator.rs` | 1,865 | Zero-reboot live update state machine, canary promotion & rollback |
| `servers/patchwork/src/ota_delta_server.rs` | 1,630 | Signed OTA delta verification, staging & atomic rollback |
| **Subtotal** | **3,505** | **22 unit tests** |

### 2b. Standalone Fuzz Target & Architecture / Operator Docs

| File | Exact Lines | Role |
| :--- | ---: | :--- |
| `fuzz/fuzz_targets/fuzz_patchwork_ota_rollback.rs` | 617 | Fuzz target for `ota_delta_server.rs` (`fuzz/seeds/fuzz_patchwork_ota_rollback/`) |
| `docs/AARCH64_BRINGUP.md` | 217 | ARMv8-A HAL & QEMU bring-up guide (pairs with Slice 1c) |
| `docs/SEXOS_1_0_ARCHITECTURE.md` | 195 | High-level microkernel & server architecture overview |
| `docs/SEXOS_1_0_GA_SECURITY_POSTURE.md` | 155 | Security posture, capability model & assurance summary |
| `docs/DEVELOPER_HANDBOOK.md` | 223 | Contributor build, test & server development handbook |
| `docs/MIGRATION_GUIDE.md` | 100 | Operator & developer migration reference |
| `docs/RELEASE_NOTES_1_0_GA.md` | 196 | 1.0 GA release notes & feature summary |
| `docs/user/grafting-and-updates.md` | 102 | End-user guide to live grafting & Patchwork updates |

*(Note: `fuzz/fuzz_targets/fuzz_patchwork_canary_usb_acpi.rs` (`767` lines) also imports `apps/settings/src/hotswap_dashboard.rs` and the Slice 3 peripheral capsules, so keep it deferred to **Slice 4** unless split.)*

### Slice 2 Verification Commands

```bash
# 1. Compile and run Patchwork standalone test suite (expected: 22 passed)
rustc --edition 2021 --test servers/patchwork/src/lib.rs -o /tmp/test_patchwork && /tmp/test_patchwork --quiet

# 2. Verify Patchwork OTA fuzz target compilation
(cd fuzz && cargo check --locked --bin fuzz_patchwork_ota_rollback)

# 3. Verify YAML validity if .github/workflows/assurance.yml was updated
ruby -ryaml -e "YAML.load_file('.github/workflows/assurance.yml'); puts 'YAML OK'"

# 4. Cleanup
rm -f /tmp/test_patchwork
```

---

## Slice 3 — Unpinned Server `hotswap_state.rs` Capsules (10 Servers)

These 10 server state capsules are **pure new-file additions**. Every single one compiles and passes its embedded unit tests completely standalone via `rustc --edition 2021 --test`.

> **CRITICAL — Pinned `main.rs` Files Remain Untouched:**  
> On `master`, `servers/sexdisplay/src/main.rs`, `servers/sexnet/src/main.rs`, `servers/sexfiles/src/main.rs`, `servers/sexbell/src/main.rs`, `servers/sexdrive/`, `servers/sexusb/src/main.rs`, and `servers/sexinput/src/main.rs` are actively maintained and pinned to live QEMU/x17 boot gates. **Do NOT cherry-pick `main.rs`, `lib.rs`, or `*_pipeline.rs` wiring commits in Slice 3.** Land only the 10 `hotswap_state.rs` files first; wire `pub mod hotswap_state;` into each server's entry point only in dedicated per-server follow-up PRs after live runtime verification.

| Server | File | Exact Lines | Standalone Unit Tests | Directory Status on `master` |
| :--- | :--- | ---: | ---: | :--- |
| `sexdisplay` | `servers/sexdisplay/src/hotswap_state.rs` | 1,488 | 9 | Exists (`21` files); `main.rs` untouched |
| `sexnet` | `servers/sexnet/src/hotswap_state.rs` | 1,608 | 10 | Exists (`13` files); `main.rs` untouched |
| `sexfiles` | `servers/sexfiles/src/hotswap_state.rs` | 1,484 | 9 | Exists (`23` files); `main.rs` untouched |
| `sexbell` | `servers/sexbell/src/hotswap_state.rs` | 1,186 | 10 | Exists (`4` files); `main.rs` untouched |
| `collar` | `servers/collar/src/hotswap_state.rs` | 1,543 | 10 | New directory (`0` files on `master`) |
| `sexdrive` | `servers/sexdrive/src/hotswap_state.rs` | 1,116 | 10 | Exists (`2` files); existing files untouched |
| `sexusb` | `servers/sexusb/src/hotswap_state.rs` | 1,253 | 10 | Exists (`6` files); `main.rs` untouched |
| `sexinput` | `servers/sexinput/src/hotswap_state.rs` | 1,021 | 10 | Exists (`10` files); `main.rs` untouched |
| `sexacpi` | `servers/sexacpi/src/hotswap_state.rs` | 1,075 | 10 | New directory (`0` files on `master`) |
| `cufflinks` | `servers/cufflinks/src/hotswap_state.rs` | 999 | 10 | New directory (`0` files on `master`) |
| **Subtotal** | **10 files** | **12,773** | **98** | **Zero conflicts with `master`** |

### Slice 3 Verification Commands

```bash
# Compile and run all 10 unpinned server hotswap_state.rs capsules (expected: 98 passed total)
for f in \
  servers/sexdisplay/src/hotswap_state.rs \
  servers/sexnet/src/hotswap_state.rs \
  servers/sexfiles/src/hotswap_state.rs \
  servers/sexbell/src/hotswap_state.rs \
  servers/collar/src/hotswap_state.rs \
  servers/sexdrive/src/hotswap_state.rs \
  servers/sexusb/src/hotswap_state.rs \
  servers/sexinput/src/hotswap_state.rs \
  servers/sexacpi/src/hotswap_state.rs \
  servers/cufflinks/src/hotswap_state.rs; do
  echo "=== $f ==="
  rustc --edition 2021 --test "$f" -o /tmp/test_capsule && /tmp/test_capsule --quiet
done
rm -f /tmp/test_capsule

# Confirm no pinned server main.rs files were modified in the PR diff
git diff --name-only origin/master -- 'servers/*/src/main.rs'
# Expected: empty output
```

---

## Slice 4 — Post-`#954` Shell Split & UI Controllers

**Hard Sequencing Gate:** Do **NOT** open Slice 4 PRs until both:
1. **PR `#954` (`silk-shell` module split)** has landed on `master`, AND
2. **PR `#959` (self-build / Spindle stabilization)** has landed on `master`.

Why: `servers/silk-shell/` currently has `30` active files on `master` (and `servers/silk-shell/src/hotswap_state.rs` mounts against the `silk_shell` module harness rather than compiling completely standalone), while `apps/spindle/` has `17` active files on `master` undergoing `#959` work. Waiting for `#954` and `#959` eliminates pointless rebase churn and lets `silk-shell` and `spindle` wire their modules cleanly on the final directory layout.

### 4a. 11th Server Capsule & UI Controllers (`4` files, `6,420` lines)

| File | Exact Lines | Standalone Test Status | Notes |
| :--- | ---: | :--- | :--- |
| `servers/silk-shell/src/hotswap_state.rs` | 1,761 | Harness-tested (`tests/e2e_zero_reboot_hotswap.rs`) | 11th server capsule; sequence after `#954` |
| `servers/silk-shell/src/live_migration_hud.rs` | 1,112 | `13` standalone unit tests | Non-blocking hotswap/migration toast HUD; sequence after `#954` |
| `apps/settings/src/hotswap_dashboard.rs` | 1,456 | `13` standalone unit tests | Settings live-hotswap dashboard controller (`apps/settings/` has `0` files on `master`) |
| `apps/spindle/src/live_inspector_ui.rs` | 2,091 | `14` standalone unit tests | Live Server Superpowers Inspector UI controller; sequence after `#959` |
| **Subtotal** | **6,420** | **40 standalone + E2E harness** | |

### 4b. Multi-Server E2E Suites & Combined Fuzz Targets

Once Slices 1–4 are on `master`, land the cross-crate E2E suites and combined fuzz targets that mount all 11 server capsules + Patchwork + UI controllers together:

| File | Exact Lines | Verified Test Count / Seeds | Mounted Dependencies |
| :--- | ---: | :--- | :--- |
| `tests/e2e_zero_reboot_hotswap.rs` | 2,081 | `143` tests | `crates/sex-hotswap/`, 6 Slice 3 capsules (`sexdisplay`, `sexnet`, `sexfiles`, `sexbell`, `collar`, `sexdrive`), `servers/silk-shell/src/hotswap_state.rs` |
| `tests/e2e_w41_live_kernel_hotswap.rs` | 1,464 | `129` tests | `crates/sex-hotswap/`, `servers/patchwork/`, 4 Slice 3 peripheral capsules (`sexusb`, `sexinput`, `sexacpi`, `cufflinks`), `apps/settings/src/hotswap_dashboard.rs` |
| `fuzz/fuzz_targets/fuzz_server_hotswap_states.rs` | 797 | `fuzz/seeds/fuzz_server_hotswap_states/` | All 7 Wave 40 server capsules (including `silk-shell`) |
| `fuzz/fuzz_targets/fuzz_patchwork_canary_usb_acpi.rs` | 767 | `fuzz/seeds/fuzz_patchwork_canary_usb_acpi/` | `patchwork`, `shadow_canary`, `hotswap_dashboard`, `sexusb`, `sexinput`, `sexacpi`, `cufflinks` |

*(For completeness, the other three E2E files on `next-wave/integrated` — `tests/e2e_kaleidoscope_live_plumbing.rs` (`1,030` lines), `tests/e2e_sexos_1_0_ga.rs` (`1,344` lines), and `tests/e2e_sexos_workflows.rs` (`1,242` lines) — depend on broader pre-Wave-40 Kaleidoscope/apps trees and are outside the Waves 40–44 standalone cherry-pick scope.)*

### Slice 4 Verification Commands

```bash
# 1. Standalone UI controller unit tests (expected: 13 + 13 + 14 = 40 passed)
rustc --edition 2021 --test servers/silk-shell/src/live_migration_hud.rs -o /tmp/test_hud && /tmp/test_hud --quiet
rustc --edition 2021 --test apps/settings/src/hotswap_dashboard.rs -o /tmp/test_dash && /tmp/test_dash --quiet
rustc --edition 2021 --test apps/spindle/src/live_inspector_ui.rs -o /tmp/test_insp && /tmp/test_insp --quiet

# 2. Full multi-server E2E suites (expected: 143 + 129 = 272 passed; covers silk-shell/src/hotswap_state.rs)
rustc --edition 2021 --test tests/e2e_zero_reboot_hotswap.rs -o /tmp/test_e2e_w40 && /tmp/test_e2e_w40 --quiet
rustc --edition 2021 --test tests/e2e_w41_live_kernel_hotswap.rs -o /tmp/test_e2e_w41 && /tmp/test_e2e_w41 --quiet

# 3. Combined fuzz target compilation check
(cd fuzz && cargo check --locked \
  --bin fuzz_server_hotswap_states \
  --bin fuzz_patchwork_canary_usb_acpi)

# 4. Cleanup
rm -f /tmp/test_hud /tmp/test_dash /tmp/test_insp /tmp/test_e2e_w40 /tmp/test_e2e_w41
```

---

## Slice 5 — Explicitly Skip / Do Not Cherry-Pick

**NEVER cherry-pick the Wave 4, Wave 8, Wave 16, or Wave 18 `kernel(diet)` commits onto `master`:**

| Wave | Commit SHA | Merge Commit | Subject | Why Excluded |
| :--- | :--- | :--- | :--- | :--- |
| Wave 4 | `88f7ea1d4` | `7a2937012` | `kernel(diet,sched): reclaim 344 non-blank lines and wire live scheduler_balance` | Comment-stripping / line-packing in `kernel/src/`; conflicts heavily with `master` |
| Wave 8 | `043e8fbc4` | `983a558c7` | `kernel(diet): reclaim 335 non-blank lines and cut warnings 76 -> 30` | Comment-stripping / line-packing in `kernel/src/` |
| Wave 16 | `6be5740dd` | `777a3ebaa` | `chore(kernel): Wave 16 L1 diet pass 3 (-422 lines) and unpinned warning zeroing (30 -> 9)` | Comment-stripping / line-packing in `kernel/src/` |
| Wave 18 | `061cc2ba4` | `ceb50ace5` | `refactor(kernel): Wave 18 L1 kernel diet pass 4 (Kernel=GREEN, -577 lines)` | Comment-stripping / line-packing in `kernel/src/` |

### Policy for Any Future Ring-0 Wiring

- **Never** import line-packing or comment-stripping passes to make room in `kernel/src/`.
- Any future ring-0 mechanism (for example, wiring a minimal `SXKC` handoff hook or a `sex-ipc-fast` fast-path primitive into `kernel/src/`) must land in its **own small, dedicated PR** with:
  1. Clear justification for why the mechanism must live in ring 0 rather than a capability-holding ring-3 server,
  2. Verified **x17 bare-metal** and QEMU boot/gate test results, and
  3. If the non-blank kernel line count exceeds the current `21,500`-line cap, an explicit, justified new row in the `KERNEL_LINE_BUDGET` table in [`docs/DESIGN_GUARDRAILS.md`](DESIGN_GUARDRAILS.md) (per the guardrail rule: *"Raising it is allowed, but the PR that raises it says why in this file's table below."*).

---

## Pre-PR Checklist (Every Slice)

Before opening any PR against `master`:

1. Confirm `git diff --stat origin/master` contains **zero** touches under `kernel/src/` or `servers/sexgpu-nv/`.
2. Confirm `git diff --name-only origin/master -- 'servers/*/src/main.rs'` is empty for Slices 1–3.
3. Run the slice's exact `rustc --edition 2021 --test` commands above and record the pass counts in the PR description.
4. If fuzz targets are included in the PR, run `(cd fuzz && cargo check --locked)` and confirm `git diff fuzz/Cargo.lock` is empty.
5. Keep each PR focused on a single slice (or sub-slice `1a`/`1b`/`1c`) so CI stays fast, reviewable, and independently revertible.
