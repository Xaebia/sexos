# 2026-12-18T11-16-00Z_sexos_mw3_power_suspend

- **Timestamp:** `2026-12-18T11:16:00Z`
- **Teacher:** `google/gemini-3-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-os-power-acpi`
- **Verifier:** `PASS` via `cargo check (kernel/sexacpi/sexnet/sexdrive) + cargo test + rustc --test + scheduler_model_gate.sh + test_kernel_design_guardrails.py + test_*wait*.py + test_abi*.py` (repaired=True)

## Task
Lane 5 (mw3/power-suspend): Rebase/fix PRs #1304 (K4 tickless TSC-deadline timer), #1334 (Intel Gen12 GT RC6 EI_MODE(1)=0x8804_0000), #1274 (AcpiPowerGovernor); wire PowerStateMachine & sex-suspend into CTL_SLEEP with ordered tell_drivers ACK/veto/rollback, AP park/unpark, s2idle MWAIT wake loop, ACPI S3 waking vector trampoline; real OP_DEVICE_SLEEP in sexnet & sexdrive (NVMe + AHCI ALPM); Intel/AMD RAPL, HWP/PL1 clamping, and runtime PCI D3hot.

## Context
Repo: Xaebia/sexos worktree mw3-power-suspend, kernel + crates/sex-{pdx,pcipm,suspend,kernel-rules} + servers/{sexacpi,sexnet} + apps/sexdrive

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Diagnosed PR #1304 CI failure: 13 Host regressions failed due to unpinned timed-wait sources and SCHEDULER_PROTOCOL mismatch on wait_deadline.peek in poll_self_wait_deadlines.
**Action:**
```
gh run view 47820473012 --job 146644401050 --log-failed && inspected scripts/check_self_wait.py + tests/model_scheduler_wait.rs
```
**Observation:**
```
self_wait_pins.py and SCHEDULER_PROTOCOL require explicit pins and protocol update when adding earliest-deadline peek.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Ported #1304 K4 tickless TSC-deadline (MSR 0x6E0), #1334 Gen12 RC6 with GEN6_RC_CTL_EI_MODE(1) (0x8804_0000) + skip if already RC6 (gt_status & 0x7 == 3) + forcewake guard, and #1274 AcpiPowerGovernor live in sexacpi.
**Action:**
```
Edited kernel/src/{apic.rs,interrupts.rs,hal/acpi.rs,intel_rc6.rs,devmgr.rs,scheduler.rs,program_records.rs,program_workers.rs,syscalls/mod.rs}, crates/sex-kernel-rules/src/self_wait.rs, servers/sexacpi/src/{main.rs,laptop.rs,wmi.rs}
```
**Observation:**
```
Fixed s3_trampoline_16 relative addressing, GDT TSS busy-bit clear on S3 resume (gdt::reload_bsp), and Mapper trait import in memory/manager.rs.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Implemented real suspend/resume end-to-end: ordered tell_drivers ACK/veto/rollback (OP_SLEEP_ACK), AP parking IPI (PARK_VECTOR 0xF3), s2idle MWAIT loop + wake IRQs, S3 FACS waking vector + real-to-long-mode trampoline + CPU/APIC/IOAPIC/MSR restore, real OP_DEVICE_SLEEP in sexnet & sexdrive (NVMe + AHCI ALPM), Intel/AMD RAPL (GPF-safe rdmsr_safe) + HWP/PL1 clamp, runtime PCI D3hot.
**Action:**
```
Updated crates/sex-pdx/src/{device.rs,power.rs}, crates/sex-pcipm/src/{pm.rs,tests.rs}, apps/sexdrive/src/{main.rs,apst.rs,ahci.rs}, servers/sexnet/src/main.rs, spec/{kernel_budget,privileged_budget}/2026-12-18-mw3-power-suspend.toml, scripts/self_wait_pins.py, spec/abi_inputs.sha256
```
**Observation:**
```
All checks pass: kernel/sexacpi/sexnet/sexdrive build clean, cargo test passes (sex-idle 6, sex-kernel-rules 26, sex-laptop 105, sex-pcipm 35, sex-suspend 8), standalone rustc tests pass (36), fuzz/models pass (8), scheduler_model_gate passes (11 + 10 mutants), self_wait & abi & guardrail python tests pass (12 + 49 + 12 + 19).
```

## Verifier Notes
Kernel budget +1294, privileged budget +901; physical x17/A14 hardware S0ix/S3/RC6/RAPL proof remains pending hardware test.
