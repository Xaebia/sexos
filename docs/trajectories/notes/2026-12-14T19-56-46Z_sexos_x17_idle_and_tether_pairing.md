# 2026-12-14T19-56-46Z_sexos_x17_idle_and_tether_pairing

- **Timestamp:** `2026-12-14T19:56:46Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `sexos-hardware-performance`
- **Verifier:** `PASS` via `rustc --edition=2021 --test apps/tether/src/config.rs; bash scripts/sexos_pipeline.sh; bash scripts/ipc_fastpath_ci_gate.sh; python3 -u verify_pairing_boot.py session-20261214-125411.log; python3 tools/bench/x17/idle_syscalls.py --label v447-production-paired --bridge-bin ~/.config/sexos-tether/fax-parallel/tether-bridge` (repaired=True)

## Task
Measure v447 and compare it to v446, test whether the newer Tether app approaches fewer than 1,000 idle syscalls/s, permanently repair the x17's saved pairing, and plan the next major SexOS work.

## Context
Physical Alienware x17 R1 v447 slot A, v446 historical control, Spindle as a separate management tether, compiled adaptive Tether and SexNet branches.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Compare historical idle windows with the current device and hold uptime, connection and app state fixed within comparisons.
**Action:**
```
python3 -u sample.py installed --interval 45 --count 5; inspect /tmp/x17-v446-settled-power.log
```
**Observation:**
```
v446 [2278, 2303, 2315, 2324, 2298] (27 domains) median 2303; v447 reports 20 domains. [2098, 2290, 2121, 2084, 2094] syscalls/s, median 2098.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Measure the desktop floor with the GUI app closed, then change just the executable with checksum and launch receipts.
**Action:**
```
python3 -u tether_trial.py stage; python3 -u tether_trial.py close; python3 -u sample.py closed --interval 30 --count 3; python3 -u tether_trial.py install; python3 -u sample.py packaged --interval 45 --count 5
```
**Observation:**
```
Original Tether had FNV 0384146abdc5e05b; packaged Tether had FNV 3ba3ffd9777612a5. Closed [1560, 1577, 1588] syscalls/s, median 1577. Packaged [1926, 1911, 1917, 1928, 1906] syscalls/s, median 1917. The first launch observer timed out on kernel-only events. Fresh hw app.program.loaded and hw files.program.bound commands verified the launch and correct /data/tether binding.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Keep recent reconnect and instance behavior. Back off quiet polling while retaining handshake, instance and reconnect deadlines.
**Action:**
```
Build branch codex/x17-tether-adaptive-idle for x86_64-sex-app.json; python3 -u tether_trial.py adaptive; python3 -u sample.py adaptive --interval 45 --count 5
```
**Observation:**
```
Freestanding Tether built and ran on the x17. [1945, 1939, 1924, 1927, 1958] syscalls/s, median 1939. Host and app logs showed a PIN reject about every 3.4 seconds. QEMU disconnected app loaded successfully; virtual authenticated probes lacked a reliable route.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** A definitive pairing rejection needs corrected credentials; a manual reconnect still resumes the ordinary retry path.
**Action:**
```
Commit 8ce321d59; run rustc --edition=2021 --test apps/tether/src/config.rs --extern tether_proto=/tmp/x17-v447-idle.ronekN/tether-host-target/debug/libtether_proto.rlib and bash scripts/sexos_pipeline.sh; python3 -u tether_trial.py auth-guard; python3 tools/bench/x17/idle_syscalls.py --label v447-auth-guard
```
**Observation:**
```
15 host tests and IPC pipeline gates passed. After a single explicit rejection, no repeated bad-PIN loop ran. [1738, 1731, 1721, 1727, 1728] syscalls/s, median 1728.
```

### Turn 5
**Reasoning Summary (CoT-Proxy):** A paired comparison needs a matching endpoint and capability. Use a disposable Observe bridge and an app alias with separate config on the x17.
**Action:**
```
python3 bridge_fixture.py; python3 -u tether_trial.py fixture-guard; python3 -u tether_trial.py fixture-old; sample each on one Spindle session
```
**Observation:**
```
Both apps authenticated to the isolated bridge in Observe mode. Adaptive [1898, 1896, 1900, 1899, 1900] syscalls/s, median 1899. Original [1872, 1866, 1859, 1878, 1864] syscalls/s, median 1866. Static-window control [1398, 1441, 1414] syscalls/s, median 1414.
```

### Turn 6
**Reasoning Summary (CoT-Proxy):** Persist the corrected pairing on the device and confirm the credential was read from disk by a new app process launched without arguments.
**Action:**
```
python3 -u pair_live_bridge.py pair; python3 -u pair_live_bridge.py restart; python3 -u verify_pairing_boot.py
```
**Observation:**
```
Atomically moved the staged credential file into /data/tether/tether.cfg without logging the PIN. The first observer rejected a valid authentication receipt because Spindle wrapped the tick onto a second line. The upgraded observer confirmed a fresh authentication after an app restart. Full reboot was acknowledged; the first post-boot command arrived before fresh command receipts were ready. The recheck observed session-20261214-133406.log, format-2 /data, 90579 MiB free, slot A v447 trial=None with healthy unchanged=1, an automatic Tether launch with args_len=0 and the new ELF, and authenticated production bridge. The earlier Tether instance superseded itself, leaving one Tether window and zero auth errors on the new boot. Removed the isolated test executables and scratch directories. For the follow-up boot, a one-time manual restart of the app authenticated from disk, and Spindle recorded programs=0 in the restored-session file so Shell would own the next launch. The x17 acknowledged restart at 13:49 Chicago time. No fresh Spindle session arrived within six minutes, the production bridge reported disconnected, and ARP did not resolve. Both Mac listeners stayed up. Sent one wake packet to the known x17 interface, requested a screen description, and did not observe a return by the final remote check. Production paired idle [1850, 1861, 1857, 1849, 1858] syscalls/s, median 1857.
```

### Turn 7
**Reasoning Summary (CoT-Proxy):** The v447 idle floor needs work outside Tether. Park SexNet on an empty port while retaining existing bounded wait and cooperative service under bursts.
**Action:**
```
Commit 0c635db7f; bash scripts/ipc_fastpath_ci_gate.sh; python3 -u net-probe.py ISO OUT; python3 -u net-probe-repeat.py ISO OUT; gh run view 49368386410
```
**Observation:**
```
Both exact-media QEMU variants completed three 262144-byte HTTP transfers with FNV c1adf21c706e2325. Replacing only SexNet changed QEMU PD13 from 1478 and 1471 to 986 and 987 syscalls/s in matched ~18–20 s intervals. Separate emulator runs intermittently timed out on both variants. A previous production-image control also passed its 262144-byte checksum. Freestanding build and fast-path gate passed. GitHub Actions 49368386410 at 0c635db7fe508e3a25217950d44dd17005357987 passed in 42m41s. Provenance matched the commit. The gate scored GREEN_MASTER, with 0 fault/panic markers. Downloaded the 37748736-byte boot image, SHA-256 94c2f58ce701fa166f84ba45a4b0fb14cfffde1d1003fecc11978e3403e0d9a7, and verified its sexfs reads=2 marker. Wi-Fi on the physical device still uses the v447 SexNet.
```

### Turn 8
**Reasoning Summary (CoT-Proxy):** Preserve measured windows, require paired status for connected runs, and define a physical release gate.
**Action:**
```
python3 -m py_compile tools/bench/x17/idle_syscalls.py; validate paired and disconnected bridge status; git diff --check
```
**Observation:**
```
Sampler handles compact legacy and current score output, confirms fresh command receipts and a stable authenticated bridge. Mock status checks passed, and the live guarded run returned five accepted samples at about 48 s each. docs/perf/x17/idle-budget.md records measurements, QEMU results, verification plan and longer-term PDX stream wake experiment. The CI report identified expensive app compiles and an unused layout-cache step. Local workflow commit ad9b06764 saves the existing checksum-freshness target cache after successful boot-only dispatches. Ruby parsed the YAML and confirmed the save/restore key, paths, profile, and full gate contract. A warm-run timing is pending.
```

## Verifier Notes
Passed Tether config and IPC gates, confirmed disk and both tethers after reboot, and measured the paired production baseline. The under-1,000 target remains open at 1857 syscalls/s. Runtime logs are under /Users/xmacbookm5/Projects/Sex/sexwork/tether/logs/ and the run artifacts are under /tmp/x17-v447-idle.ronekN. The verifier covers the first complete reboot and measurements. The later boot-only-launch recheck is blocked awaiting the x17 to reconnect.
