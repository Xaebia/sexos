# 2026-12-15T03-37-06Z_sexos_x17_v450_native_and_ci_cache

- **Timestamp:** `2026-12-15T03:37:06Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `sexos-x17-boot-release-performance`
- **Verifier:** `PASS` via `gh run view 49452289507 --repo Xaebia/sexos; python3 -u /tmp/x17-v450-denim.20261214/upgrade.py prepare; bash /tmp/x17-v450-denim.20261214/run-physical.sh; python3 /tmp/x17-v450-denim.20261214/verify_results.py; python3 -u scripts/laptop_power_gate.py --iso /tmp/x17-acpi-idle.20261214/candidate.iso --out /tmp/x17-acpi-idle.20261214/candidate-laptop-route` (repaired=False)

## Task
Continue the event-driven x17 desktop work, reduce CI turnaround, and verify the signed boot-only v450 trial on hardware.

## Context
Xaebia/sexos. Exact trial source 82282d86f6210c5f23560cd7e4ede92ecb80ab57. Alienware x17 R1 with v449 in slot A before the update, format-2 data, Spindle tether and one authenticated Tether window. The QEMU prototype and paired hardware results are measured separately.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Keep the scan budget for live rows and retain the eager and pressure paths. Use the boot-only CI lane for the physical gate.
**Action:**
```
git commits 66ba0a66a, 1124cf4c4 and 82282d86f on codex/x17-denim-quiet-scan; gh workflow run x17-image.yml --ref codex/x17-denim-quiet-scan -f boot_only=true; gh run view 49452289507 --log
```
**Observation:**
```
Run 49452289507 succeeded at the exact head with GREEN_MASTER and zero fault or panic hits. Restored the branch target-image cache saved by 49447154334. Total turnaround 36m47s to 22m20s, build and runtime step 32m30s to 18m08s, and Cargo Compiling records 1449 to 201. The earlier scan cap was held after two modeled pressure fills near 113s versus the 93s control.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Check the exact hardware release and preserve v449 in the other slot.
**Action:**
```
gh run download 49452289507 --repo Xaebia/sexos -n sexos-boot-image -n sexos-entrypoint-proof; python3 -u upgrade.py prepare; python3 -u upgrade.py stage; python3 -u upgrade.py restart; python3 -u upgrade.py after
```
**Observation:**
```
Verified Files reads format 2 and checked source and packaged inputs against the sealed build. Signed and verified 37,748,736-byte v450 boot payload SHA-256 1e1aee302e49412eac6488f8461b223ce9dba375a12dada3e06f74e61c3752be. Native slot B health reported trial=None version=450 ok=1, /data mounted format 2 with 90,579 MiB free, and both tethers reconnected. Raw native log session-20261214-213011.log shows saved PIN use and successful authentication.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Hold the workload fixed, select Denim explicitly after it leaves the top five, and verify transfer integrity on hardware.
**Action:**
```
python3 -u upgrade.py transfer v450 (three trials); python3 tools/bench/x17/idle_syscalls.py --label v450-denim-quiet-rows --track-pd 51 --count 5 --interval 45 (active host and bridge configured); python3 /tmp/x17-v450-denim.20261214/verify_results.py
```
**Observation:**
```
v449 total [1784, 1781, 1790, 1779, 1785] median 1784, Denim [191, 185, 191, 185, 191] median 191. v450 total [1748, 1752, 1751, 1748, 1751] median 1751, Denim [150, 155, 150, 154, 150] median 150. SexNet stayed at 271 median. All three 262,144-byte Wi-Fi transfers matched FNV c1adf21c706e2325 and the temporary fixtures were removed. Both trial sets reported 20 domains and an authenticated bridge.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Check that the empty-slot read reduction preserves PCIe and laptop behavior. The older hotkey fixture only recognized the fallback route.
**Action:**
```
bash scripts/hotplug_host_gate.sh; python3 scripts/pcie_hotplug_gate.py --iso candidate.iso --source-disk blank.img --out candidate-hotplug; compare scripts/laptop_power_gate.py on the rebuilt control and ACPI candidate; update the route assertion in commit 19e2a0919 and rerun the laptop gate on the candidate
```
**Observation:**
```
Both original laptop runs reached level=60 by=desktop and timed out waiting for by=key. The updated gate checks the input receipt, the Shell forward receipt for the desktop route, and the exact brightness and _BCM/_BQC result. The full updated gate passed, including lid sleep and wake, charge policy, power-button shutdown and thermal shutdown. PCIe insert/remove/reinsert and all 12 host cases passed. ACPI idle was 94 to 78 syscalls/s in QEMU.
```

## Verifier Notes
Verified exact signed v450 boot-only payload, native slot B healthy, format-2 data, fresh Spindle connection and authenticated Tether, fixture checksum and five matched windows. The ACPI laptop checks were QEMU tests of a follow-up and not part of physical v450.
