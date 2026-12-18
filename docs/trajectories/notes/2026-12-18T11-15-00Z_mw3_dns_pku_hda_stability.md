# 2026-12-18T11-15-00Z_mw3_dns_pku_hda_stability

- **Timestamp:** `2026-12-18T11:15:00Z`
- **Teacher:** `openai/gpt-5.4` (`cot_access=summary`, `effort=high`)
- **Domain:** `sexos-systems-rust`
- **Verifier:** `PASS` via `cargo test -p sex-net + sound_host_gate.sh + crash_log_host_gate.sh + pku_boot_solver.py + check_architectural_truth.py + check_abi_freeze.py + x86_64-sex release checks` (repaired=True)

## Task
Fix multi-connection DNS failures (partial happy-eyeballs caching, 16-slot concurrency + dedup, EDNS0 OPT + UDP retry + TC=1 TCP fallback, wire dead modules), sync PKU Senses split & solver for PDs 50..55, name PDs 50..55 + 48-row spindle readout, and fix sexbell HDA CORB/RIRB reset + D3hot wake sound_gate regression.

## Context
Worktree: .worktrees/mw3-dns-pku-stability (branch mw3/dns-pku-stability)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Diagnosed 4 DNS causes: uncached partial happy-eyeballs early returns, global self.resolving w::BUSY lock, missing EDNS0 OPT skip / UDP retry / TC=1 TCP fallback, and dead dns_cache/doh_doq modules. Patched sex-net + sexnet web/clock_sync/dns_cache/doh_doq with 16 concurrent slots, dedup, MAX_CHAIN=8, EDNS0 OPT skip, backoff retries, and 4096B TCP fallback.
**Action:**
```
CARGO_TARGET_DIR=/tmp/sexos-mw3-sys cargo test -p sex-net && PYTHONPATH=scripts python3 scripts/tests/test_sexnet_helper_modules.py
```
**Observation:**
```
sex-net: 109 lib + 4 integration = 113 passed, 0 failed; test_sexnet_helper_modules.py: 1 test OK
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Aligned organs.rs Senses split (PDs 4/5/10 -> key 6, keeping PDs 50/52/54/55 on key 4), verified boot_memory.rs RegionGrants isolate key-4 and key-6 aliases cleanly, updated pku_boot_solver.py for PDs 54/55 (21 BOOT domains), named PDs 50..55 in crash_log.rs + updated spindle 48-row readout, and refreshed abi_inputs.sha256.
**Action:**
```
python3 scripts/pku_boot_solver.py --verify-organs && python3 scripts/tests/test_pku_boot_solver.py && bash scripts/crash_log_host_gate.sh && python3 scripts/check_abi_freeze.py
```
**Observation:**
```
PKU verification PASS (current=87540, optimal=87540), 18 solver tests OK, crash_log_host_gate 5/5 + service_peer PASS, ABI v1.0 freeze guard OK
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Ported HDA stop-all-streams + CORB/RIRB stop before CRST reset and 8-bit SD_CTL writes, plus implemented enter_d3()/wake_from_d3() detecting PCI soft-reset (CRST==0/SD_CBL==0/CORBLBASE==0) vs retained MMIO and resuming mic_start() + playback routes. Built tests/bell_hda_power.rs under cfg(device_model), caught missing GET_POWER (0xF05) verb answer in simulated HDA, added it, and wired into sound_host_gate.sh.
**Action:**
```
bash scripts/sound_host_gate.sh && CARGO_TARGET_DIR=/tmp/sexos-mw3-sys cargo check --release -p sexnet -p sexbell -p sex-kernel --target x86_64-sex.json -Z build-std=core,alloc && CARGO_TARGET_DIR=/tmp/sexos-mw3-sys cargo check --release -p spindle --target x86_64-sex-std.json -Z build-std=std,panic_abort
```
**Observation:**
```
sound_host_gate PASS (including 3/3 bell_hda_power tests); x86_64-sex.json and x86_64-sex-std.json release checks exited 0
```

## Verifier Notes
Fixed alloc::format! in tests.rs and 0xF05 GET_POWER in bell_hda_power model before final verification. Host cargo test -p sex-pdx/-p sexnet/-p sexbell/-p spindle cannot compile on aarch64-apple-darwin due to x86_64 inline asm/alloc gates in sex-pdx; QEMU sound_gate.py and physical x17 hardware tests remain hardware/VM-only receipts.
