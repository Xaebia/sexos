# Tiger Lake MWAIT Deep C-State Fallback & Residency Telemetry

## Problem

On the Alienware x17 R1 (Intel Core i9-11980HK, Tiger Lake-H, family `6`, model `0x8D`), firmware omits ACPI `\_SB_.PR00._CST`, causing `sexacpi` to log:

```text
[sexacpi.idle.fallback] idle=hlt reason=no_cst cpu=\_SB_.PR00
```

As a result, `power` reported `idle=C1(1us,hlt)` and idle cores never entered deep MWAIT C-states (C6/C8/C10), keeping idle CPU package temperature at **86 °C** (spiking 99–100 °C).

## Linux `drivers/idle/intel_idle.c` Citations

In upstream `torvalds/linux` `drivers/idle/intel_idle.c`:
- Tiger Lake (`INTEL_TIGERLAKE_L = 0x8C`, `INTEL_TIGERLAKE = 0x8D`) does not have a dedicated static table array in `intel_idle_ids[]`; Linux matches it via `intel_mwait_ids` (`X86_FEATURE_MWAIT`) + ACPI `_CST` (or `_LPI` in `drivers/acpi/processor_idle.c`), using the Intel client MWAIT hints shared with `skl_cstates[]` (lines 736–803) and `adl_l_cstates[]` (lines 918–958).
- **C6 (`kind = 2`, MWAIT hint `0x20`):** `exit_latency = 85 us` (`skl_cstates[]` lines 760–766; matches Dell Tiger Lake-H `_CST` cited in `crates/sex-idle/src/lib.rs:103`).
- **C8 (`kind = 3`, MWAIT hint `0x40`):** `exit_latency = 200 us` (`skl_cstates[]` lines 776–782 and `adl_l_cstates[]` lines 942–948).
- **C10 (`kind = 3`, MWAIT hint `0x60`):** `exit_latency = 230 us` (`adl_l_cstates[]` lines 949–955). **Explicit choice/guess:** `skl_cstates[]` lists 890 us for C10 and Dell Tiger Lake-H `_CST` lists 253 us; we chose `adl_l_cstates[]`'s `230 us` (close to Dell's 253 us) so `residency_us() = 2 * latency_us = 460 us` fits comfortably inside the current 1 ms periodic LAPIC tick until the follow-up tickless timer PR lands.

## Safety & Fallbacks

- `servers/sexacpi/src/main.rs` (`intel_fallback_cstates()`) runs **only** on the `no_cst` path, checks `CPUID(0,0)` == `"GenuineIntel"`, `family == 6 && model in {0x8C, 0x8D}`, and filters each hint against `CPUID(5,0).edx` sub-state nibble `(edx >> ((cstate + 1) * 4)) & 0xF > substate`.
- Non-matching CPUs, VMs (QEMU), or systems without MONITOR/MWAIT/ARAT keep the existing HLT fallback unchanged.
- `kernel/src/hal/acpi.rs` (`log_idle_residency()`) reads `MSR_CORE_C6_RESIDENCY` (`0x3FD`), `MSR_PKG_C2_RESIDENCY` (`0x60D`), `MSR_PKG_C3_RESIDENCY` (`0x3F8`), `MSR_PKG_C6_RESIDENCY` (`0x3F9`), `MSR_PKG_C8_RESIDENCY` (`0x630`), `MSR_PKG_C10_RESIDENCY` (`0x632`) only on `GenuineIntel` family 6 model `0x8C | 0x8D` (rate-limited to 500 ms on `w::INFO`), and `spindle`'s `power` command displays `[acpi.idle.residency]`.

## Baseline (v387 Before Fix)

- Idle state: `idle=C1(1us,hlt)` (`[sexacpi.idle.fallback] idle=hlt reason=no_cst cpu=\_SB_.PR00`)
- Idle C6/C8/C10 MWAIT entries: `0`
- Idle CPU package temperature: `86 °C` (spiking 99–100 °C)
