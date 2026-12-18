# 2026-12-15T02-38-27Z_sexos_x17_idle_next_milestone

- **Timestamp:** `2026-12-15T02:38:27Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `sexos-x17-perf`
- **Verifier:** `PASS` via `Five SexNet IRQ model tests and IPC fast-path gate; 3 checksummed QEMU transfers per MSI-X image; 1 GiB Denim candidate and control heap-integrity gates; Input host gates and matched QEMU windows; targeted and unfiltered QEMU Spindle score commands and default physical sampler` (repaired=True)

## Task
Plan and continue the next major SexOS work toward a paired x17 desktop below 1,000 idle syscalls/s.

## Context
v448 on physical x17 is the control. Two separate local candidates branch from the v448 SexNet build.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Keep network and memory experiments isolated from the working v448 snapshot. Convert the remaining idle budget into measured, separately gated steps.
**Action:**
```
Read v448 idle plan and physical wifi-pace.json; update docs/perf/x17/idle-budget.md.
```
**Observation:**
```
v448 median 1829 syscalls/s. Largest measured domains were SexNet, SexACPI, Shell, Input, and Denim. Plan sets 1600 then 1300 on the way to under 1000.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Use the first interrupt read of a service turn to account for the completed wait. Preserve the original wait intervals and disjoint wired and wireless masks.
**Action:**
```
Commit 59804fc8887457b5c40f38c6903749d99123feb8; rustc --edition=2021 --test tests/sexnet_irq_wait.rs; freestanding cargo build --locked --offline; python3 scripts/key_bytes.py <sexnet ELF>; bash scripts/ipc_fastpath_ci_gate.sh.
```
**Observation:**
```
Five interrupt bookkeeping tests, binary build and instruction scan, and the IPC gate passed.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Verify useful network progress with MSI-X enabled and compare images where only SexNet changed.
**Action:**
```
python3 -u net-probe-repeat.py irq-wake.iso candidate-e1000e e1000e; python3 -u net-probe-repeat.py net-poll.iso control-e1000e e1000e; gh run view 49445659059.
```
**Observation:**
```
Both QEMU images armed MSI-X and completed three checksum-matched HTTP fetches. SexNet was 400 and 400 syscalls/s on the control versus 300 and 300 on the candidate. The unrelated UP-only self-wait trace checker rejected both SMP inputs, including the same pre-existing kernel/init source mismatch and 10-tick Net envelope. Started full x17 CI for the exact candidate. Run 49445659059 is in progress. No physical Net promotion was made at this checkpoint.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Reduce periodic cold-page census work only while memory pressure is normal and the compressed store is empty. Keep full scans when reclaim and pressure response depend on them.
**Action:**
```
Build and scan Denim ELF. Repack only /servers/denim. Run idle_denim.py for each ISO and SEXOS_GATE_MEMORY=512M SEXOS_GATE_CORES=2 python3 scripts/denim_double_gate.py --iso denim-quiet.iso --source-disk blank.img --out pressure-candidate.
```
**Observation:**
```
Quiet QEMU medians were 200 to 98 syscalls/s for Denim and 834 to 735 overall. A 512 MiB guest could allocate only a 573 MiB test target, below the gate requirement, so retried with 1 GiB. Both candidate and control completed a 2100 MiB heap readback with zero mismatches. Guest fill times were 112.991 s candidate and 93.293 s control, so a candidate repeat is running before any physical promotion. Boot-only CI dispatch 49447154334 also exercises the local cache fix on a successful build.
```

### Turn 5
**Reasoning Summary (CoT-Proxy):** Use the same virtual desktop for the Input comparison and retain a patch only when measurements justify a physical trial.
**Action:**
```
Build both Input ELFs with the same freestanding settings; run touchpad and USB wheel tests; run idle_input.py on both repacked images.
```
**Observation:**
```
39 touchpad tests and 11 USB wheel host tests passed. QEMU Input medians stayed at 165 syscalls/s on both images. The experiment was reversed and its patch retained under /tmp/x17-input-clock.20261214.
```

### Turn 6
**Reasoning Summary (CoT-Proxy):** Distinguish the target service rate from changes in the total, and allow a domain below the top five to be tracked.
**Action:**
```
Commit 8bef2ef13. Test tracked, zero-rate, missing, stale and default sampler fixtures; run score_profile_probe.py in QEMU; run the default sampler on physical v448.
```
**Observation:**
```
The physical repeat v448 median was 1867 with SexNet 312, versus the original 1829 with SexNet 315. QEMU Spindle returned a tracked rate for PD6, unavailable for absent PD999, and the existing unfiltered ranking. The new sampler completed an unfiltered live v448 window.
```

## Verifier Notes
Local correctness and benchmark gates passed. Linux runner boot gates and the Denim pressure performance repeat were pending. Keep the two changes separate on the x17 and compare total plus changed service rates. Artifacts and logs are under /tmp/x17-irq-wake.20261214 and /tmp/x17-denim-quiet.20261214.
