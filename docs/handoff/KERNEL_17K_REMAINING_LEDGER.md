# Kernel `≤ 17,000` Remaining Extraction Ledger

> Generated on branch `mw2/w7-l5-kernel-boot-tables-cut` (base `71f20a827`) after the MW2-W7-L5 dead-code audit.
> Metric matches `scripts/tests/test_kernel_design_guardrails.py::formatted_kernel_code_lines()` (`rustfmt --edition 2021 --config skip_children=true,max_width=100`, excluding blank lines and comments).

## 1. Exact Live Accounting (`kernel/src/`)

| Metric | Baseline (`71f20a827`) | Post MW2-W7-L5 | Delta | Target / Budget |
|---|---:|---:|---:|---|
| Rust source files | 96 | 96 | 0 | — |
| **Formatted code lines** (CI guardrail) | **28,693** | **28,648** | **-45** | Budget `28,735` / Goal `≤ 17,000` |
| Raw code lines (unformatted, no comments) | 16,466 | 16,434 | -32 | — |
| Non-blank lines (including comments) | 19,531 | 19,496 | -35 | — |
| **Remaining to cross `≤ 17,000`** | **11,693** | **11,648** | **-45** | **11,648 formatted lines** |

## 2. MW2-W7-L5 Audit Summary (`kernel/src/ipc*` & Dead Kernel Code)

Legacy IPC mailbox queues were already extracted to `crates/sex-kernel-rules/src/ipc_v2/inbox.rs` in `#1181`. The remaining files under `kernel/src/ipc/` (`mailbox.rs` 68 fmt, `recv.rs` 131 fmt, `pagefault.rs` 238 fmt, `domain_registry.rs` 53 fmt, `sender.rs` 26 fmt) and `kernel/src/ipc_v2/` (`syscall.rs` 545 fmt, `mod.rs` 2 fmt) are live and wired to syscalls `0`, `28`, `29`, `53`, `100`–`103`, `105`, `106` (with `DomainRegistry::len` exercised by `tests/domain_registry_identity.rs`).

Only proven-dead/unreachable items with zero kernel, test, script, or assembly callers were removed:

| File | Removed Dead Item | Formatted Delta |
|---|---|---:|
| `kernel/src/ipc.rs` | `BootController::require` (never called) | -4 |
| `kernel/src/capability.rs` | `CapabilityData::MessageQueue` (never constructed anywhere) | -1 |
| `kernel/src/syscalls/mod.rs` | Unreachable `CapabilityData::MessageQueue` arm in syscall 28 + unused `x86_64::VirtAddr` import | -2 |
| `kernel/src/core_local.rs` | `get_pd()`, `validate_core_state()` (never called) | -12 |
| `kernel/src/interrupts.rs` | `syscall_stub_after_swapgs`, `syscall_stub_after_kstack_switch`, `syscall_stub_before_dispatch` (orphaned debug stubs) | -14 |
| `kernel/src/scheduler.rs` | `yield_now()` (explicitly marked legacy hint, never called in kernel) | -3 |
| `kernel/src/smp.rs` | `tlb::flush_pages_local()` (never called) | -9 |
| **Total** | | **-45** |

## 3. Per-File Breakdown (Top 35 Files + Tail)

| File (`kernel/src/...`) | Formatted Code | Raw Code | Non-Blank |
|---|---:|---:|---:|
| `boot_memory.rs` | 2,180 | 932 | 1,084 |
| `app_resources.rs` | 2,166 | 887 | 1,079 |
| `scheduler.rs` | 1,836 | 1,239 | 1,517 |
| `iommu.rs` | 1,584 | 825 | 917 |
| `hal/acpi.rs` | 1,423 | 733 | 831 |
| `init.rs` | 1,331 | 550 | 643 |
| `interrupts.rs` | 1,014 | 785 | 914 |
| `vmx.rs` | 965 | 507 | 573 |
| `service_restart.rs` | 812 | 377 | 471 |
| `device_irq.rs` | 775 | 447 | 531 |
| `syscalls/mod.rs` | 685 | 493 | 546 |
| `console.rs` | 617 | 405 | 473 |
| `devmgr.rs` | 593 | 237 | 281 |
| `gate.rs` | 589 | 311 | 377 |
| `ipc_v2/syscall.rs` | 545 | 324 | 375 |
| `program_records.rs` | 535 | 280 | 312 |
| `crash_log.rs` | 531 | 297 | 338 |
| `apic.rs` | 517 | 354 | 403 |
| `hal/pci.rs` | 418 | 303 | 344 |
| `capability_table.rs` | 400 | 282 | 383 |
| `hal/dgpu.rs` | 396 | 201 | 251 |
| `paging.rs` | 395 | 210 | 244 |
| `lib.rs` | 393 | 360 | 398 |
| `program_workers.rs` | 385 | 222 | 276 |
| `svm.rs` | 376 | 200 | 241 |
| `memory/manager.rs` | 326 | 237 | 278 |
| `elf.rs` | 320 | 278 | 314 |
| `pci_command.rs` | 316 | 115 | 135 |
| `memory/allocator.rs` | 315 | 211 | 233 |
| `views.rs` | 283 | 176 | 217 |
| `smp.rs` | 255 | 161 | 202 |
| `vmd.rs` | 241 | 129 | 148 |
| `ipc/pagefault.rs` | 238 | 139 | 159 |
| `service_memory.rs` | 216 | 94 | 116 |
| `program_tenancy.rs` | 210 | 114 | 149 |
| *Remaining 61 files* | 4,067 | 2,719 | 3,363 |
| **Total (96 files)** | **28,648** | **16,434** | **19,496** |

## 4. Remaining PRs Needed to Cross `≤ 17,000` Formatted Lines

Every PR below extracts genuine policy, tables, or pure state machines out of ring-0 into `crates/sex-kernel-rules`, `crates/sex-program-rules`, `crates/sex-iommu`, or ring-3 system servers (never stripping comments or packing lines):

| PR | Scope & Target Files | Extraction Destination | Est. Cut (fmt) | Running Total |
|---|---|---|---:|---:|
| *Start* | Post MW2-W7-L5 (`mw2/w7-l5-kernel-boot-tables-cut`) | — | — | **28,648** |
| **K-EXT-1** | `hal/dgpu.rs` (396), `hal/pci.rs` (418), `pci_command.rs` (316), `pci_power.rs` (188), `vmd.rs` (241), `hotplug.rs` (80), `pci_bar_bounds.rs` (55), `virtio_boot.rs` (69), `nic_boot.rs` (20), `drivers/pci.rs` (52), `graphics/gpu_lease.rs` (58) | `crates/sex-kernel-rules` + ring-3 `sexdevmgr` | -1,550 | 27,098 |
| **K-EXT-2** | `boot_memory.rs` (2,180), `init.rs` (1,331), `boot_display*.rs` (38), `boot_network*.rs` (36), `boot_cost.rs` (57) | Static boot layout & region-plan tables to `crates/sex-kernel-rules` / userspace init | -2,600 | 24,498 |
| **K-EXT-3** | `app_resources.rs` (2,166), `service_restart.rs` (812), `program_records.rs` (535), `program_workers.rs` (385), `views.rs` (283), `service_memory.rs` (216), `program_tenancy.rs` (210), `task_exit.rs` (186), `program_frames.rs` (87) | Pure lifecycle, tenancy, restart & record state machines to `crates/sex-program-rules` / `sexshell` | -3,400 | 21,098 |
| **K-EXT-4** | `hal/acpi.rs` (1,423) | Static ACPI table parsers (FADT/MADT/DMAR/IVRS/MCFG) & sleep policy to `crates/sex-kernel-rules` / `sexacpi` | -1,100 | 19,998 |
| **K-EXT-5** | `iommu.rs` (1,584), `iommu_selftest.rs` (145), `device_irq.rs` (775), `devmgr.rs` (593), `lease_handover.rs` (161), `device_lease.rs` (75) | Pure IOMMU/lease validation & selftests to `crates/sex-iommu` / `crates/sex-kernel-rules` | -1,800 | 18,198 |
| **K-EXT-6** | `console.rs` (617), `crash_log.rs` (531), `cpu_account.rs` (145), `mesh_stats.rs` (62), `jitter.rs` (67) | Stop-screen rendering & diagnostic formatting to `crates/sex-kernel-rules` / ring-3 | -950 | 17,248 |
| **K-EXT-7** | `vmx.rs` (965), `svm.rs` (376), legacy PDX mailbox path (`ipc/mailbox.rs` 68, `ipc/recv.rs` 131, legacy `syscalls/mod.rs` arms once userspace completes IPC v2 migration) | Pure VMCS/VMCB decode tables to `crates/sex-kernel-rules` + retire legacy PDX mailbox | -850 | **16,398** |

**Result:** 7 cleanly scoped extraction PRs remove `~12,250` formatted code lines, bringing `kernel/src/` to **`~16,398` formatted code lines** (`~602` lines under the `17,000` target).
