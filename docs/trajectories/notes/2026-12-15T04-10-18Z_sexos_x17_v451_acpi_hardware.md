# 2026-12-15T04-10-18Z_sexos_x17_v451_acpi_hardware

- **Timestamp:** `2026-12-15T04:10:18Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `sexos-x17-acpi-boot-ota`
- **Verifier:** `PASS` via `gh run view 49456882084 --repo Xaebia/sexos; python3 /tmp/x17-v451-acpi.20261214/upgrade.py prepare; stage; restart; after; transfer v451 (three runs); python3 /tmp/x17-v451-acpi.20261214/compare.py v450 v451 A 50` (repaired=False)

## Task
Run the ACPI optimization through CI, deploy it as a boot-only OTA and compare paired idle on the physical x17. Start Shell and Input work toward under 1,600 syscalls/s.

## Context
Xaebia/sexos. ACPI head 19e2a091954844ae75d1338ae3021d9c347e9662. Test x17 v450 slot B converted to v451 slot A with persistent format-2 data and the same configured Tether workload.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Reuse the successful boot-only CI lane and keep the ACPI-only release separate from Shell and Input.
**Action:**
```
git push origin HEAD:refs/heads/codex/x17-denim-quiet-scan; gh workflow run x17-image.yml --repo Xaebia/sexos --ref codex/x17-denim-quiet-scan -f boot_only=true; gh run watch 49456882084 --exit-status
```
**Observation:**
```
Run 49456882084 completed successfully in 18m15s at 19e2a0919. Sealed QEMU report returned GREEN_MASTER with zero fault or panic hits.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Require a fresh authenticated link as well as the booted OS health receipt. The device diagnostic ring has limited history and a new boot can connect before its event reaches the host serial stream.
**Action:**
```
Verify and sign the exact boot image, SHA-256 3555dee6928e57c9c771a21805759574afb09b521f0c1497e14e26a4fdb85d5b. Update through the boot-only route, restart, and verify using the native boot session and the production bridge peer and generation.
```
**Observation:**
```
The first readiness attempts did not find the auth text through hw or the new Spindle stream. The fresh authenticated bridge endpoint differed from the v450 control and its generation-10 accepted-session receipt matched. The new Spindle session reported healthy slot A, format-2 /data with 90,579 MiB free, and Tether started once from its saved PIN. Neither recovery required another reboot.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Measure the same foreground setup and track SexACPI directly.
**Action:**
```
tools/bench/x17/idle_syscalls.py --track-pd 50 --count 5 --interval 45 on both versions, with authenticated bridge; python3 upgrade.py transfer v451 three times; python3 compare.py v450 v451 A 50.
```
**Observation:**
```
v450 totals [1749, 1750, 1756, 1748, 1752], median 1750. v451 totals [1725, 1734, 1732, 1742, 1736], median 1734. SexACPI median 275 to 260. Shell held at 259 and Input at 199. All three 256 KiB Wi-Fi transfers matched checksum c1adf21c706e2325.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Optimize operations included in the idle counter. Tick reads can use a leaf path outside the counted kernel dispatcher, while empty try-listen calls issue an additional scheduler yield.
**Action:**
```
Inspect crates/sex-pdx/src/lib.rs and kernel/src/interrupts.rs. Stage v452 CI run 49459444949, then start the separate non-yield poll experiment from its exact source.
```
**Observation:**
```
v452 combines touchpad deadline alignment and Shell duplicate-poll cleanup. The later experiment substitutes a one-shot poll before the existing wait. Neither experiment contributed to the measured v451 gain.
```

## Verifier Notes
CI and exact release provenance passed. Native fresh slot health, both authenticated links, format-2 readback, checksum tests and five idle windows per release are directly observed. Shell and Input OTA is a subsequent trial.
