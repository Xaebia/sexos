# Kernel Half-Size Plan — Slice 1 (`mw4/kernel-diet`)

Date: 2026-12-18

## Measured Before / After (`python3 scripts/kernel_size.py`)

| Metric | Before (`origin/master` `98df38201`) | After | Delta | Budget / Ceiling |
| --- | ---: | ---: | ---: | ---: |
| `kernel/src` (formatted lines) | 28,575 | 28,038 | -537 | 28,038 (`spec/kernel_budget/2026-12-18-mw4-kernel-half-s1.toml`) |
| `kernel-mode code` (total) | 38,814 | 38,277 | -537 | 38,578 (`spec/privileged_budget/2026-12-18-mw4-kernel-half-s1.toml`) |
| Privileged crates (`sex-*`) | 10,239 | 10,239 | 0 | Unchanged |

## Slice 1 Cuts Implemented

1. **PR #1225 port (`kernel/src/hal/dgpu.rs`, `kernel/src/pci_power.rs`)**:
   - Replaced duplicated PCI PM capability probing, D0/D3hot transitions, and config header save/restore with `sex_pcipm::{Bdf, pm, Config}` using `crate::pci_power::Hw`.
2. **Duplicate & dead code removal**:
   - Deleted orphan `kernel/src/arch/x86_64/serial.rs`.
   - Replaced `crate::drivers::pci::enumerate_display_devices()` in `kernel/src/graphics/gpu_lease.rs` with `crate::hal::pci::present_functions()`; deleted `kernel/src/drivers/pci.rs` and `kernel/src/drivers/mod.rs`.
   - Unified `kernel/src/loader/elf.rs` into `kernel/src/elf.rs` (`load_elf`, `assert_user_rip_mapped_executable`, and `load_boot_domain_elf`) and deleted `kernel/src/loader/`. The legacy `"non-BOOT caller"` check inside `ElfLoader::load_elf` (`if current_pd.id != 0 { return Err(...) }`) was unreachable because `create_boot_domain` already asserts `BOOT_PHASE == RegistryBuild` and only runs on PD 0 during BOOT genesis.
   - Deleted `console::restart()` in `kernel/src/console.rs`, delegating panic restart to `crate::hal::acpi::restart()`.
   - Deleted dead `NET_DIAG_HTTP_*` / `get_net_diag*` statics and accessors in `kernel/src/hal/pci.rs`, keeping `SYS_NET_DIAG` (52) ABI behavior (`0` for `rdi <= 9`, `u64::MAX` otherwise) in `kernel/src/syscalls/mod.rs`, and deduplicated `probe_boot_bar` / `probe_boot_bar_any` into `probe_bar_raw`.
   - Deleted unused `core_local::{get_pd, validate_core_state}`, `smp::tlb::flush_pages_local`, `interrupts::syscall_stub_*`, and temporary boot bring-up dumps `scheduler::{debug_dump_iret_frame, debug_dump_user_entry_bytes, is_canonical}` and `gdt::{debug_dump_user_selectors, debug_tss_rsp0}`.
3. **Console & crash-log policy cut (`console.rs`, `crash_log.rs`, `apps/spindle/src/main.rs`)**:
   - Extracted shared `Screen::paint_row` helper in `kernel/src/console.rs`.
   - Removed ring-0 human sentence formatting in `crash_log::fault` and `crash_log::service`; `apps/spindle/src/main.rs::crashes_command` formats human-readable fault and restart descriptions in ring 3 from `Record` fields.
4. **Boot data-table consolidation (`boot_memory.rs`, `init.rs`)**:
   - Consolidated `init_web_regions` + `init_fs_regions` via `paired_group`, `init_boot_image` + `init_font_pack` + `module_region` via `module_bytes`, `init_usb_uvc` + `init_screen_share` via `program_bank`, paired/DMA region loops via `init_pairs` and a DMA slice table, and `region_query` negative assertions via `assert_denied` + `assert_leaf_pte`.
   - Consolidated `init.rs` 15-branch service spawn dispatch, optional service spawning (`sexacpi`, `denim`, `cufflinks`, `sexuvc`, `saddle`, `sexgpu-nv`), `service_restart::capture` list, and app capability grant loops via `grant_fresh`.

## Remaining Slice Breakdown to Reach `<= 14,500` (`-13,538` from `28,038`)

| Slice | Target Area | Est. Reduction | Mechanism / Ring-3 Move |
| --- | --- | ---: | --- |
| **Slice 2** | `boot_memory.rs` (`~2,050`) + `init.rs` (`~1,100`) | ~1,900 | Declarative `BootRegionSpec` / `BootCapSpec` tables in `sex-pdx` / `boot_memory`, move boot self-tests (`document_selftest`, `negative_selftest`, `iommu_selftest`, `verify_browser_source_grants`) behind test/gate harness or host proofs |
| **Slice 3** | `hal/acpi.rs` (`1,596`) + `pci_power.rs` + `vmd.rs` + `hotplug.rs` | ~1,300 | Extract HWP/CPPC/Tiger Lake package residency telemetry, SMBIOS copy, and ACPI sensor/profile policy into `servers/sexacpi`; keep only FADT reset/S5, SCI route, and filtered firmware window in ring 0 |
| **Slice 4** | `console.rs` (`560`) + `crash_log.rs` (`495`) + `boot_cost.rs` | ~650 | Move early boot splash/scrollback rendering to `sexdisplay` / `spindle`; keep minimal panic `stop()` framebuffer + serial/pstore capture only |
| **Slice 5** | `app_resources.rs` (`2,141`) + `program_records.rs` (`512`) + `program_workers.rs` (`385`) + `views.rs` (`283`) | ~2,200 | Unify program/record lifecycle & page-table ownership helpers; move catalog auditing/accounting and non-MMU policy into `servers/silk-shell` / host proofs |
| **Slice 6** | `iommu.rs` (`1,735`) + `device_irq.rs` (`775`) + `devmgr.rs` (`602`) + `pci_command.rs` (`336`) | ~2,100 | Move PCI device census/manifest formatting (`hw.device`/`hw.warning`/`hw.census`) to `saddle` / `spindle`; unify VT-d/AMD-Vi unit/table drivers and MSI/MSI-X/line setup |
| **Slice 7** | `scheduler.rs` (`1,680`) + `service_restart.rs` (`819`) + `interrupts.rs` (`1,010`) | ~2,200 | Extract watchdog/residency diagnostics and non-mechanism service recovery policy; simplify IDT/stub dispatch and task state machine |
| **Slice 8** | `vmx.rs` (`965`) + `svm.rs` (`376`) + `gate.rs` (`589`) + `ipc/` + `ipc_v2/` (`~1,000`) | ~2,000 | Retire legacy mailbox `ipc/` once all services use `ipc_v2/`; share VMX/SVM vCPU state & EPT/NPT helpers |
| **Slice 9** | `memory/` (`804`) + `syscalls/mod.rs` (`660`) + `capability*` (`617`) | ~1,300 | Consolidate capability/region dispatch, retire legacy syscall tombstones after ABI v2 transition, unify boot-time vs runtime page table walks |
| **Total** | | **~13,650** | Target `kernel/src` **<= 14,500** (`~14,370`) |
