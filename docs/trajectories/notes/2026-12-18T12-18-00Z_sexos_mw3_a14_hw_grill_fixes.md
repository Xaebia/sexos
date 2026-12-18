# 2026-12-18T12-18-00Z_sexos_mw3_a14_hw_grill_fixes

- **Timestamp:** `2026-12-18T12:18:00Z`
- **Teacher:** `openai/gpt-5.6-luna` (`cot_access=summary`, `effort=high`)
- **Domain:** `sexos-systems-rust`
- **Verifier:** `PASS` via `cargo test (11 crates, 777) + acp_host_gate.sh (61) + standalone rustc -D warnings tests (7) + x86_64-sex/x86_64-sex-std checks + python guardrails` (repaired=True)

## Task
Resolve Gap-Auditor B Grill Order on mw3/a14-hw: wire sexacpi->sexdisplay ATIF caps & sexacpi->sexbell SoundWire DisCo (fixing multi-device aggregation), wire crates/sex-wifi-mt76 into sexnet/sex-hwdb/sex-pdx, implement adaptive 802.11 power save in sex-wifi/sexnet, and remove dead code.

## Context
Worktree /Users/xmacbookm5/Projects/Sex/.worktrees/mw3-a14-hw (branch mw3/a14-hw), CARGO_TARGET_DIR=/tmp/sexos-mw3-sys

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Add SEALED Acpi->Display and Acpi->Bell boot routes in crates/sex-pdx/src/boot_routes.rs with OP_SDW_DISCO/OP_ATIF_CAPS opcodes, aggregate SoundWire DisCo properties per ACPI device in servers/sexacpi/src/amd.rs (preferring link 1), and dispatch from sexacpi to sexbell/sexdisplay with ACPI_SERVICE_PD verification.
**Action:**
```
edit crates/sex-pdx/src/{boot_routes.rs,amd_acp.rs}, kernel/src/init.rs, servers/sexacpi/src/{amd.rs,main.rs}, servers/sexbell/src/{acp.rs,sound.rs,main.rs}, servers/sexdisplay/src/{amd.rs,main.rs}
```
**Observation:**
```
Added Svc::Acpi = 16 and sealed Acpi->Display/Bell routes; verified Card::set_disco and PanelBacklight::update_caps update LUT and link frequency cleanly.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Wire crates/sex-wifi-mt76 into servers/sexnet via Kind::WifiMt76, Ring::can_push_bare/push_at TX bounce descriptors, wifi_mt76::Wifi driver (boot, scan, open/WPA2 auth/assoc/4-way handshake/CCMP data, WFDMA IRQ arm/ack, ws status), sexnet/wifi_dev.rs dispatch, and sex-hwdb NET manifest + advice.
**Action:**
```
add Ring::push_at in crates/sex-wifi-mt76/src/dma.rs; create servers/sexnet/src/wifi_mt76.rs; wire Wifi::MediaTek in wifi_dev.rs, sex-hwdb/src/{manifest.rs,lib.rs}, sex-pdx/src/lease_kind.rs, kernel/src/boot_memory.rs
```
**Observation:**
```
Initial sexnet cross-check caught missing psk_from_passphrase name, Option<Wmm>.is_some(), self.sup double-borrow, and net_irq.armed_bits; all 4 repaired.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Implement adaptive 802.11 PS in crates/sex-wifi/src/join.rs (mac_power_ps, beacon_filter_with, AdaptivePower state machine) and wire into servers/sexnet/src/wifi.rs; remove unused Intel::refresh_rates and NetIrq::armed dead code.
**Action:**
```
edit crates/sex-wifi/src/join.rs, crates/sex-wifi/tests/driver.rs, servers/sexnet/src/{wifi.rs,irq_wait.rs,main.rs}, servers/sexdisplay/src/intel.rs, tests/{bell_acp.rs,sexnet_irq_wait.rs}
```
**Observation:**
```
Fixed Target struct fields in driver.rs unit test, fixed Lut path in sexdisplay/amd.rs, pinned spec/kernel_budget/2026-12-18-mw3-a14-routes-mt76.toml, spec/abi_inputs.sha256, and scripts/self_wait_pins.py.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Run full post-edit verification across all 11 Rust crates, acp_host_gate.sh, standalone rustc -D warnings tests, x86_64-sex/x86_64-sex-std release cross-checks, and Python guardrails.
**Action:**
```
cargo test (11 crates) && bash scripts/acp_host_gate.sh && rustc -D warnings --test (sexnet_irq_wait, wifi_selection) && cargo check --release (x86_64-sex + x86_64-sex-std) && python3 guardrails
```
**Observation:**
```
107 test suites: 845 passed, 0 failed, 0 ignored; acp.host.gate PASS; test_kernel_design_guardrails 12/12 OK; architectural_truth PASS; test_restricted_helper_net 2/2 OK; self_wait_pin check OK; zero warnings in touched files.
```

## Verifier Notes
845 total passing host tests (0 failed, 0 ignored) after final edit; all cross-target checks and Python guardrails passed cleanly.
