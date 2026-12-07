# Phase K-Ext 3: Ring-0 ACPI & Console Extraction Cut-Over Blueprint

- **Date:** 2026-12-06
- **Lane:** MW2-W3-L2 (`mw2/w3-l2-ring0-acpi-console-extraction`)
- **Ring-3 Policy Crate:** `crates/sex-acpi-policy/` (`#![no_std]`, `#![forbid(unsafe_code)]`, zero external deps, integer-only)
- **Target Ring-3 Services:** `servers/sexacpi` (domain 50) & `servers/sexdisplay`
- **Guardrail Reference:** `docs/DESIGN_GUARDRAILS.md` Section 1 (kernel keeps mechanism; servers keep policy and devices)

## Executive Summary

On `origin/master`, two ring-0 modules hold ~1,304 non-blank lines (~1,750+ rustfmt-formatted `KERNEL_CODE_BUDGET` lines) of mixed hardware mechanism and firmware/display policy:

| File | Current Lines (Raw / Non-Blank) | Ring-0 Mechanism Kept | Removable / Extracted to Ring 3 | Target Owner |
|------|--------------------------------:|----------------------:|--------------------------------:|--------------|
| `kernel/src/hal/acpi.rs` | 884 / 831 | ~260 non-blank | ~571 non-blank (~770 formatted) | `servers/sexacpi` + `crates/sex-acpi-policy` |
| `kernel/src/console.rs` | 505 / 473 | ~155 non-blank | ~318 non-blank (~430 formatted) | `servers/sexdisplay` |
| **Total** | **1,389 / 1,304** | **~415 non-blank** | **~889 non-blank (~1,200 formatted)** | **~1,000+ ring-0 budget lines removed** |

This PR lands `crates/sex-acpi-policy/` and this cut-over blueprint first with `kernel/src/` untouched so x17/A14 trains stay green. The follow-up cut-over PRs wire `servers/sexacpi` and `servers/sexdisplay` to `crates/sex-acpi-policy`, then delete the extracted ring-0 blocks below and lower `spec/kernel_budget/`.

---

## 1. `kernel/src/hal/acpi.rs` Function-by-Function Cut-Over Map

### 1.1 Mandatory Ring-0 Mechanism (KEEP)

| Line Range | Symbols | Role & Why Ring 0 Is Mandatory |
|------------|---------|--------------------------------|
| L26–L29 | `SCI_VECTOR`, `HHDM` | IDT vector constant (`0x29`) and direct-map offset for physical register access. |
| L33–L68 | `Hw`, `phys`, `pci_ecam`, `pci_read`, `pci_write`, `stall_us` | Direct ECAM / legacy PCI config and ISA POST-port stall primitives needed by FADT reset, S5, and `fw_pci`. |
| L114–L151 | `gas_bits`, `gas_read`, `gas_write`, `gas_part` | Generic Address Structure (GAS) register I/O for FADT `PM1a/b_CNT`, `SLEEP_CONTROL`, and `RESET_REG`. |
| L161–L199 | `Fixed`, `FIXED`, `S5`, `PM1_*`, `pm1_status_read`, `pm1_status_clear`, `pm1_enable` | Fixed-hardware FADT registers and PM1 status/enable helpers so S5 power-off and SCI ACK work even if `sexacpi` crashes. |
| L203–L207, L213–L244 | `FIRMWARE_PD`, `set_firmware`, `TABLES`, `memory_refused`, `mapped`, `width_ok` | Enforces the filtered firmware window (refuses RAM, kernel mappings, framebuffer, and ACPI table writes). Rules mirror `sex_acpi_policy::FirmwareWindowFilter`. |
| L285–L347 | `fw_table`, `fw_io`, `fw_mem`, `fw_pci` | Capability-checked ring-0 window (`FIRMWARE` right) executing validated table reads, port I/O, MMIO, and PCI config accesses. |
| L407–L409, L421–L454 (minimal) | `cpuid`, `max_leaf`, `max_ext_leaf`, `cpu_init_local` (MSR enable only) | Ring-0 `WRMSR` to enable Intel HWP (`0x770`) or AMD CPPC (`0xC001_02B1`); EPP value supplied by ring 3. |
| L492–L519 (minimal) | `idle` (`monitor`/`mwait`/`sti; hlt` execution + `MONITOR_LINES`) | Only ring 0 can execute `MONITOR`/`MWAIT`/`HLT`; the chosen hint and latency budget come from `CStateGovernor`. |
| L530–L603 | `init` (FADT parse, `SMI_CMD` ACPI enable, GPE clear, IOAPIC SCI route, `TABLES` list) | Must run at BOOT before ring 3 starts so SCI is routed and `S5` / `RESET_REG` are latched. |
| L673–L684 (minimal) | `sci` (PM1 status ACK + notify `sexacpi` / emergency double-press fallback) | Interrupt handler must clear `PM1_PWRBTN`/`PM1_WAK` before EOI and notify ring 3. |
| L686–L743 | `stop_everything`, `power_off`, `restart` | Last-resort fixed-hardware S5 power-off and FADT / `0xCF9` / `0x64` / triple-fault reset when everything else is dead. |
| L843–L884 (slimmed) | `invoke` (syscall 84 dispatch) | Retains capability check (`Power` grant) and mechanism-only ops (`OFF`, `RESTART`, `FW_TABLE`, `FW_IO`, `FW_MEM`, `FW_PCI`, `FW_DGPU`, `FW_HOTPLUG`, `FW_SET_S5`, `SET_EPP`, `SET_CSTATE_HINT`). |

### 1.2 Pure Policy / Ring-3 Extraction Targets (REMOVE FROM RING 0)

| Line Range | Symbols | Non-Blank Est. | Destination in Ring 3 |
|------------|---------|---------------:|-----------------------|
| L71–L110 | `impl acpi::Handler for Hw` (mutex/AML stubs & full trait shim) | ~38 | Replace with minimal FADT/DSDT/SSDT header walk at BOOT; `servers/sexacpi` already implements `acpi::Handler` over `FW_TABLE`/`FW_IO`/`FW_MEM`/`FW_PCI`. |
| L152–L157 | `gas_label` | ~6 | `servers/sexacpi/src/fadt_check.rs` (diagnostic logging only). |
| L178, L209 | `INFO` (inventory counts), `SENSOR_WORDS` | ~4 | `servers/sexacpi/src/main.rs` (served directly via PDX IPC, no kernel cache). |
| L246–L283 | `SMBIOS_COPY`, `firmware_bytes`, `smbios_copy` | ~36 | `servers/sexacpi/src/main.rs` reads SMBIOS via read-only `FW_MEM` using the 64-bit physical entry pointer passed from BOOT. |
| L349–L365 | `fw_inventory` | ~17 | `servers/sexacpi/src/main.rs` owns battery/lid/thermal/I2C-HID counts and AML quarantine flag; ring 0 keeps a 5-line `FW_SET_S5` op. |
| L369–L405 | `fw_idle`, `IDLE_STATES`, `IDLE_HISTORY`, `IDLE_USAGE`, `PROFILE_IDLE_LIMIT_US` | ~34 | `crates/sex-acpi-policy::CStateGovernor` + `servers/sexacpi/src/power_governor.rs` (per-core residency telemetry, 360 Hz display / 2.67 ms audio QoS budgets, `_CST` filtering). |
| L411–L418 | `HIGHEST_PERF`, `highest_perf`, `note_highest` | ~8 | Exported once at boot to `servers/sexacpi/src/power_governor.rs` via boot info / `FW_TABLE`. |
| L458–L488 | `PROFILE_EPP`, `PROFILE`, `EPP_MSR`, `PROFILE_EPOCH`, `PROFILE_APPLIED`, `profile_apply_local`, `set_profile` | ~30 | `crates/sex-acpi-policy::ButtonPolicy` + `servers/sexacpi/src/power_profile.rs`; kernel exposes a 10-line `SET_EPP` MSR write primitive. |
| L521–L526 | `idle_usage` | ~6 | `crates/sex-acpi-policy::CStateGovernor::telemetry` / `total_entries_for`. |
| L604–L627 (tail) | `INFO` flag assembly & verbose boot summary | ~20 | `servers/sexacpi/src/main.rs`. |
| L631–L670 | `STATE`, `KIND`, `DEADLINE`, `FLUSHED`, `FLUSHER`, `set_flusher`, `begin`, `poll` | ~38 | `servers/sexacpi/src/sleep_state.rs` coordinates `sexfiles` flush (`OP_PREPARE`) and `\_PTS` with a ring-3 deadline timer, then invokes kernel `OFF`/`RESTART`. |
| L747–L756 | `read_sensors` | ~10 | `servers/sexacpi/src/main.rs` PDX endpoint (`SENSORS` clients query `sexacpi` directly). |
| L760–L839 | `BUTTON_CLAIMED`, `BUTTON_PRESSED`, `SLEEPING`, `CONTROL_QUEUE`, `DESKTOP_PD`, `LAST_LID`, `LAST_MIC_MUTE`, `wake_desktop`, `control`, `queue_control`, `fw_control`, `sensors_reported` | ~78 | **`crates/sex-acpi-policy::SleepWakeController`** (S0ix `Awake -> PreparingDevices -> QuiescingDma -> EnteringS0ix -> ResumingDevices -> Awake \| Aborted`, inhibit leases, critical-battery override) + **`crates/sex-acpi-policy::ButtonPolicy`** (lid-close clamshell with external HDMI TV, power button, AC profile) inside `servers/sexacpi`. Eliminates the kernel `CONTROL_QUEUE` and `FW_CONTROL` polling loop entirely. |
| L850–L883 (policy arms) | `INFO`, `READY`, `SENSORS`, `CONTROL`, `FW_CONTROL`, `FW_INVENTORY`, `FW_SENSORS` arms in `invoke` | ~25 | Removed once callers speak PDX IPC to `servers/sexacpi`. |

---

## 2. `kernel/src/console.rs` Function-by-Function Cut-Over Map

### 2.1 Mandatory Ring-0 Mechanism (KEEP)

| Line Range | Symbols | Role & Why Ring 0 Is Mandatory |
|------------|---------|--------------------------------|
| L17–L53 (minimal) | `Fb` (`rgb`, `row`, `fill`, `cell` at 1x/2x scale) | Direct linear-framebuffer panic writer when `sexdisplay` is dead or wedged. |
| L57–L59, L88–L94 | `LOG`, `copy_tail` | Fixed ring buffer holding the last `LOG_TAIL_BYTES` of kernel logs for `crash_log::kernel_stop`. |
| L134, L288–L290 | `STOPPING`, `write` (append to `LOG` only) | Lock-free `try_lock` log capture on every `serial_println!`. |
| L305–L321 | `Text<N>`, `stopping` | Allocation-free panic message formatter. |
| L326–L363 | `stop`, `Log::bytes_tail` | Mandatory panic stop-screen entrypoint: disable IRQs, `apic::stop_others`, `pku::wrpkru(0)`, serial dump, `crash_log::kernel_stop`, draw stop screen, countdown, call `hal::acpi::restart()`. |
| L365–L443 | `draw_stop`, `footer`, `countdown` | Stateless panic screen renderer & PS/2 key-to-restart countdown (refactored to draw directly via `Fb` without the 51 KiB `Screen.cells` backing store). |
| L445–L460 | `TSC_PER_10MS`, `rdtsc`, `wait_10ms` | 10 ms spin delay for stop-screen countdown (falls back to `hal::acpi::stall_us(10_000)` so `pit_10ms` can be deleted). |

### 2.2 Pure Display / Boot-Console Policy (REMOVE / EXTRACT TO `servers/sexdisplay`)

| Line Range | Symbols | Non-Blank Est. | Destination in Ring 3 |
|------------|---------|---------------:|-----------------------|
| L61–L86 | `HEAD` (512 KiB static BSS), `log_head`, `log_at` | ~22 | Shared read-only log ring mapped to `sexdisplay` / `spindle` (removes 512 KiB kernel BSS and copy-out helpers). |
| L98–L133 | `MAX_COLS`, `MAX_ROWS`, `BOOT_BG`, `BOOT_FG`, `BAR_BG`, `BAR_FG`, `BAR_DIM`, `HEADER_ROWS`, `NOTE_BG`, `Screen` (51 KiB `cells` array), `SCREEN`, `SHOWING` | ~34 | `servers/sexdisplay/src/main.rs` (ring-3 boot splash & scrolling log surface). Kernel keeps only `static STOP_FB: Mutex<Option<Fb>>`. |
| L136–L183 | `Screen::{cell_w, cell_h, draw_row, put_row_text, newline, byte, redraw}`, `scale_for` | ~47 | `servers/sexdisplay/src/glyphs.rs` / boot-console surface. |
| L186–L218 | `init` (SexOS lips brand drawing via `sex_pdx::brand::draw`, title bar, boot screen) | ~33 | `servers/sexdisplay/src/wallpaper_mark.rs` & early splash; kernel `console::init` shrinks to 6 lines latching `STOP_FB`. |
| L221–L239 | `pin_note` (previous-crash banner) | ~19 | `servers/sexdisplay/src/main.rs` reads `crash_log` over PDX and renders the crash banner. |
| L242–L262 | `release`, `showing`, `draw_due`, `tick` | ~20 | Removed from ring 0 (eliminates core-0 timer tick console redraw and RDTSC throttling). |
| L267–L299 | `PER_KEY`, `per_key`, `keep`, `write` (screen-drawing branch) | ~31 | `PER_KEY` log filtering belongs in the ring-3 log viewer (`spindle` / `sexdisplay`), not in `kernel/src/console.rs`. |
| L461–L484 | `pit_10ms`, `pause_seconds` | ~23 | Duplicate PIT calibration replaced by `hal::acpi::stall_us`; `pause_seconds` unused outside boot-screen debug. |
| L488–L505 | `restart` | ~18 | Duplicate of `kernel/src/hal/acpi.rs::restart` (L719–L743); `console::stop` calls `crate::hal::acpi::restart()` directly. |

---

## 3. Staged Cut-Over Sequence (Zero-Regression Plan)

1. **Stage 1 (This PR — MW2-W3-L2):** Land `crates/sex-acpi-policy/` (`CStateGovernor`, `SleepWakeController`, `FirmwareWindowFilter`, `ButtonPolicy`) with 20 host unit tests (including 100-cycle S0ix soak, 360 Hz / 2.67 ms QoS, inhibit vs critical-battery override, RAM/BAR denial, and external HDMI TV lid-close) and this blueprint. `kernel/src/` untouched.
2. **Stage 2 (`servers/sexacpi` Adoption):** Wire `servers/sexacpi` (`power_governor.rs`, `sleep_state.rs`, `power_profile.rs`, `laptop.rs`) to `crates/sex-acpi-policy`. Route `silk-shell` / `silkbar` sensor and control queries directly to `sexacpi` over PDX IPC. Verify x17/A14 100-cycle s2idle soak and external HDMI clamshell tests pass.
3. **Stage 3 (`kernel/src/hal/acpi.rs` Slim-Down):** Delete L71–L110, L246–L283, L349–L405, L458–L488, L631–L670, L747–L839, and policy arms in `invoke`; wire `fw_io`/`fw_mem`/`fw_pci` to `sex_acpi_policy::FirmwareWindowFilter`. Add negative delta file in `spec/kernel_budget/` (~`-770` formatted lines).
4. **Stage 4 (`servers/sexdisplay` Boot Splash + `kernel/src/console.rs` Slim-Down):** Move SexOS lips splash, scrolling boot log, and `pin_note` to `servers/sexdisplay`; deduplicate `console::restart()` onto `hal::acpi::restart()`; delete `Screen.cells` (51 KiB) and `HEAD` (512 KiB) from ring 0. Add negative delta file in `spec/kernel_budget/` (~`-430` formatted lines).
