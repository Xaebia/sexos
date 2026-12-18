# 2026-12-15T03-21-06Z_sexos_x17_acpi_idle_hotplug

- **Timestamp:** `2026-12-15T03:21:06Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `sexos-firmware-idle`
- **Verifier:** `PASS` via `git diff --check; bash scripts/hotplug_host_gate.sh; SEXOS_GATE_MEMORY=1G SEXOS_GATE_CORES=2 python3 scripts/pcie_hotplug_gate.py --iso /tmp/x17-acpi-idle.20261214/candidate.iso --source-disk /tmp/x17-acpi-idle.20261214/blank.img --out /tmp/x17-acpi-idle.20261214/candidate-hotplug; python3 /tmp/x17-acpi-idle.20261214/idle_acpi.py` (repaired=False)

## Task
Identify and validate the next reduction in x17 idle firmware syscalls while the exact v450 boot slot is in CI.

## Context
SexOS worktree codex/x17-acpi-idle, parent 82282d86f, change 2efae2073. Disposable QEMU NVMe images. Physical x17 still uses v449 slot A at the time of the local tests.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Preserve the firmware polling cadence while isolating redundant register reads. Slot transitions react to absence before consulting link state.
**Action:**
```
Read servers/sexacpi/src/hotplug.rs and crates/sex-hotplug/src/slot.rs. Check v449 logs for the empty root port. Skip the link read when slot presence is clear.
```
**Observation:**
```
The physical v449 boot reported one hotplug port with present=0. The candidate changed one line of behavior. The two freestanding builds used the same source except for that line and its comment.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Use the existing hardware-model runtime gate to check the full slot lifecycle and hold the QEMU topology fixed for the counter comparison.
**Action:**
```
cargo build --locked --offline --release --target x86_64-sex.json -Zbuild-std=core,alloc,compiler_builtins -Zbuild-std-features=compiler-builtins-mem -p sexacpi, once per variant. bash scripts/hotplug_host_gate.sh. SEXOS_GATE_MEMORY=1G SEXOS_GATE_CORES=2 python3 scripts/pcie_hotplug_gate.py --iso candidate.iso --source-disk blank.img --out candidate-hotplug. python3 idle_acpi.py.
```
**Observation:**
```
control pd=50 [94, 94, 94] median=94
candidate pd=50 [78, 79, 78] median=78
{'ok': True, 'port': '00:04.0', 'device': '01:00.0'}
12 host tests passed. Native x17 savings remain unmeasured.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Separate the measured read reduction from the larger event-delivery work.
**Action:**
```
Review kernel/src/hal/acpi.rs, servers/sexacpi/src/main.rs, servers/sexnet/src/web.rs and crates/sex-app/src/lib.rs. Update docs/perf/x17/idle-budget.md.
```
**Observation:**
```
BOOT disables the general-purpose event banks and the SCI handler handles fixed events. EC polling needs an identified and validated event route. SexNet already exposes TCP readiness as a poll, reports TLS readiness as unknown, and Duplex does RECEIVE plus STATE while idle.
```

## Verifier Notes
Observed after the final source edit. The hotplug test model inserted, removed and reinserted NVMe. The profiler captured three windows per image. Image digests, runtime logs, temp harness and source patch are in /tmp/x17-acpi-idle.20261214.
