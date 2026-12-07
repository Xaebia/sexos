# Tiger Lake ACPI `_OSC`/`_PDC` + AML `Load` (`_CST`) & C-State Residency Telemetry

## Problem

On the Alienware x17 R1 (Intel Core i9-11980HK, Tiger Lake-H, family `6`, model `0x8D`), `sexacpi` logged:

```text
[sexacpi.idle.fallback] idle=hlt reason=no_cst cpu=\_SB_.PR00
```

As a result, `power` reported `idle=C1(1us,hlt)` and idle cores never entered deep MWAIT C-states, keeping idle CPU package temperature at **86 °C** (spiking 99–100 °C).

## Root Cause

Upstream Linux `drivers/idle/intel_idle.c` has **no static Tiger Lake table** (`intel_idle_ids` omits TGL). On Tiger Lake laptops, Linux obtains C-states from firmware ACPI `_CST`, which Intel `CpuSsdt` firmware does not expose in the static DSDT: it dynamically loads extra SSDTs (`Cpu0Cst`, `Cpu0Ist`, `ApCst`) via AML `Load(CST0, HCST)` only after the OS evaluates processor `_OSC` (or `_PDC`) with `ACPI_PDC_C_C2C3_FFH` and related capability bits (`acpi_processor_osc`).

In SexOS:
1. `servers/sexacpi/src/main.rs` never evaluated `_OSC` or `_PDC` on processor objects (`\_SB_.PR00`).
2. `vendor/acpi-6.1.1/src/aml/mod.rs` returned `Err(AmlError::LibUnimplemented)` for `Opcode::Load`.

## Changes

1. **AML `Opcode::Load` (`vendor/acpi-6.1.1/src/aml/mod.rs`)**: Implements `Load(Object, DdbHandle)` (ACPI 6.5 §19.6.75) for `SystemMemory` `OperationRegion`s and `Buffer`s on an isolated context stack, storing `1` on success (`0` on failure).
2. **Processor `_OSC`/`_PDC` + SSDT OEM table dump (`servers/sexacpi/src/main.rs`)**:
   - Logs all loaded DSDT/SSDT OEM Table IDs in `[sexacpi.tables] loaded=... of=... oems=[...]`.
   - Evaluates `_OSC` (UUID `4077A616-290C-47BE-9EBD-D87058713953`, rev `1`, count `2`, caps `0x1BFF` matching Linux `acpi_processor_osc`, with `_PDC` fallback) on processor objects before evaluating `_CST`, logging `[sexacpi.cpu.osc]`.
   - When firmware's own `_CST` loads, `sexacpi` submits the firmware's exact MWAIT hints and latencies directly to `FW_IDLE` (nothing guessed).
3. **Named-guess fallback (`intel_fallback_cstates()`)**: Only if `_CST` is STILL absent after `_OSC`/`_PDC`, falls back on `GenuineIntel` family `6` models `0x8C`/`0x8D` (gated on `CPUID(5,0).edx`) to an explicitly named guess (`source=intel_model_guess`) adapted from `skl_cstates[]` (`0x20 / 85 us`, `0x40 / 200 us`) and `adl_l_cstates[]` (`0x60 / 230 us`). Non-matching CPUs/VMs keep HLT.
4. **C-state residency MSR telemetry (`kernel/src/hal/acpi.rs` & `apps/spindle/src/power_command.rs`)**: Rate-limited `log_idle_residency()` on `w::INFO` reads `MSR_CORE_C6_RESIDENCY` (`0x3FD`) and `MSR_PKG_C2/C3/C6/C8/C10_RESIDENCY` (`0x60D`, `0x3F8`, `0x3F9`, `0x630`, `0x632`) strictly on `GenuineIntel` family 6 models `0x8C | 0x8D` and logs `[acpi.idle.residency]`, surfaced in `power`.

## Baseline (v387 Before Fix)

- Idle state: `idle=C1(1us,hlt)` (`[sexacpi.idle.fallback] idle=hlt reason=no_cst cpu=\_SB_.PR00`)
- Idle C6/C8/C10 MWAIT entries: `0`
- Idle CPU package temperature: `86 °C` (spiking 99–100 °C)
