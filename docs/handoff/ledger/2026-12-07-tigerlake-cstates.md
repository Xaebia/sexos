# Tiger Lake ACPI `_OSC`/`_PDC` + AML `Load` (`_CST`) & C-State Residency Telemetry

## Problem

On the Alienware x17 R1 (Intel Core i9-11980HK, Tiger Lake-H, family `6`, model `0x8D`), `sexacpi` logged:

```text
[sexacpi.idle.fallback] idle=hlt reason=no_cst cpu=\_SB_.PR00
```

As a result, `power` reported `idle=C1(1us,hlt)` and idle cores never entered deep MWAIT C-states, keeping idle CPU package temperature at **86 °C** (spiking 99–100 °C).

## Root Cause

Upstream Linux `drivers/idle/intel_idle.c` has **no static Tiger Lake table** (`intel_idle_ids` omits TGL). On Tiger Lake laptops, Linux obtains C-states from firmware ACPI `_CST`, which Intel `CpuSsdt` firmware does not expose in the static DSDT: it dynamically loads extra SSDTs (`Cpu0Cst`, `ApCst`) via AML `Load(CST0, HCST)` only after the OS evaluates processor `_OSC` (or `_PDC`) with C-state FFH capability bits.

In SexOS:
1. `servers/sexacpi/src/main.rs` never evaluated `_OSC` or `_PDC` on processor objects (`\_SB_.PR00`).
2. `vendor/acpi-6.1.1/src/aml/mod.rs` returned `Err(AmlError::LibUnimplemented)` for `Opcode::Load`.

## Processor `_OSC` / `_PDC` Capability Bits

Cited from upstream Linux `include/acpi/proc_cap_intel.h` and `arch_acpi_set_proc_cap_bits()` in `arch/x86/include/asm/acpi.h`:

We advertise **only** `ACPI_PROC_CAP_C_CAPABILITY_SMP` (`0x031A`):
- `0x0002` — `ACPI_PROC_CAP_C_C1_HALT` (C1 via native HLT)
- `0x0008` — `ACPI_PROC_CAP_SMP_C1PT` (SMP C1)
- `0x0010` — `ACPI_PROC_CAP_SMP_C2C3` (SMP C2/C3)
- `0x0100` — `ACPI_PROC_CAP_C_C1_FFH` (C1 via MWAIT/FFH)
- `0x0200` — `ACPI_PROC_CAP_C_C2C3_FFH` (C2/C3 via MWAIT/FFH)

**Intentionally omitted** (SexOS `sexacpi` does not manage P-state, HWP, or T-state/throttling AML tables, so we must not invite firmware to load `Cpu0Ist`/`Cpu0Hwp`/`Cpu0Tst` and alter fan/turbo behavior):
- `0x0001` (`ACPI_PROC_CAP_P_FFH`), `0x0004` (`ACPI_PROC_CAP_T_FFH`), `0x0020` (`ACPI_PROC_CAP_SMP_P_SWCOORD`), `0x0040` (`ACPI_PROC_CAP_SMP_C_SWCOORD`), `0x0080` (`ACPI_PROC_CAP_SMP_T_SWCOORD`), `0x0800` (`ACPI_PROC_CAP_SMP_P_HWCOORD`), `0x1000` (`ACPI_PROC_CAP_COLLAB_PROC_PERF`).

## Changes & Panic Safety

1. **AML `Opcode::Load` (`vendor/acpi-6.1.1/src/aml/mod.rs`)**: Implements `Load(Object, DdbHandle)` (ACPI 6.5 §19.6.75) for `SystemMemory` `OperationRegion`s and `Buffer`s on an isolated context stack, cleaning up abandoned frames on error and storing `1` on success (`0` on failure) without panicking.
2. **Processor `_OSC`/`_PDC` + SSDT OEM table dump (`servers/sexacpi/src/main.rs`)**:
   - Logs all loaded DSDT/SSDT OEM Table IDs in `[sexacpi.tables] loaded=... of=... oems=[...]`.
   - Evaluates `_OSC` (UUID `4077A616-290C-47BE-9EBD-D87058713953`, rev `1`, count `2`, caps `0x031A`, with `_PDC` fallback) via `eval_result` so any error only logs `[sexacpi.cpu.osc] ... ok=0 err=...` and falls back cleanly without panicking `sexacpi`.
   - Uses firmware's real `_CST` MWAIT hints and latencies directly when loaded.
3. **Named-guess fallback (`intel_fallback_cstates()`)**: Only if `_CST` is STILL absent after `_OSC`/`_PDC`, falls back on `GenuineIntel` family `6` models `0x8C`/`0x8D` (gated on `CPUID(5,0).edx`) to an explicitly named guess (`source=intel_model_guess`) adapted from `skl_cstates[]` (`0x20 / 85 us`, `0x40 / 200 us`) and `adl_l_cstates[]` (`0x60 / 230 us`). Non-matching CPUs/VMs keep HLT.
4. **C-state residency MSR telemetry (`kernel/src/hal/acpi.rs` & `apps/spindle/src/power_command.rs`)**: Rate-limited `log_idle_residency()` on `w::INFO` reads `MSR_CORE_C6_RESIDENCY` (`0x3FD`) and `MSR_PKG_C2/C3/C6/C8/C10_RESIDENCY` (`0x60D`, `0x3F8`, `0x3F9`, `0x630`, `0x632`) strictly on `GenuineIntel` family 6 models `0x8C | 0x8D` and logs `[acpi.idle.residency]`, surfaced in `power`.

## Baseline (v387 Before Fix)

- Idle state: `idle=C1(1us,hlt)` (`[sexacpi.idle.fallback] idle=hlt reason=no_cst cpu=\_SB_.PR00`)
- Idle C6/C8/C10 MWAIT entries: `0`
- Idle CPU package temperature: `86 °C` (spiking 99–100 °C)
