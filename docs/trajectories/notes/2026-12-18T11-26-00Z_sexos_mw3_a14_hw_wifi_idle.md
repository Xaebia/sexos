# 2026-12-18T11-26-00Z_sexos_mw3_a14_hw_wifi_idle

- **Timestamp:** `2026-12-18T11:26:00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-os-drivers`
- **Verifier:** `PASS` via `CARGO_TARGET_DIR=/tmp/sexos-mw3-sys cargo test -p sex-wifi -p sex-wifi-rtw -p sex-wifi-mt76 -p sex-gpu-amd -p sex-acp -p sex-rt721 -p sex-amd-pm -p sex-laptop -p sex-hwdb -p sex-gpu-intel -p sex-i2c-dw && cargo check --release (x86_64-sex.json & x86_64-sex-std.json) && bell_acp + sexnet_irq_wait + wifi_selection + Python guardrails` (repaired=True)

## Task
Lane 6 Megawave 3: Port/rebase SexOS Wi-Fi PRs (#1324, #1412+#1463, #1150, #1196), Intel 360Hz DisplayID (#1120), AMD DCN 3.5 eDP AUX backlight/HDMI teardown/DP clone/IP-discovery, ACP 7.0 INTx+DisCo+sex-hwdb alignment, AMD RGPIO >=256 + AMDI0019 PSP-aware I2C, and AMD PMF v2 APTS slider.

## Context
Repo: Xaebia/sexos (.worktrees/mw3-a14-hw, branch mw3/a14-hw), host: aarch64-apple-darwin cross-checking x86_64-sex.json & x86_64-sex-std.json.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Port PRs #1196, #1150, #1412+#1463, #1324, and #1120 onto origin/master inside isolated worktree while respecting cross-lane boundaries (leaving servers/sexnet/src/web.rs, OP_DEVICE_SLEEP, kernel/src/hal/acpi.rs, sexbell/src/hda.rs, sexdisplay/src/{vk_swapchain.rs,main.rs} untouched) and add MT76 unified station scan/assoc/TX/RX seam.
**Action:**
```
Apply PR diffs, rebase sexnet/sexdisplay, add crates/sex-wifi-mt76/src/station.rs
```
**Observation:**
```
sex-wifi-mt76 tests passed (17 passed, 0 failed); sex-gpu-intel passed (39 passed, 0 failed).
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Implement DCN 3.5 eDP AUX backlight (DPCD 0x701..0x724), HDMI OTG/DIG teardown, DP/USB-C clone mode + EDID readback, ATIF Caps pack/unpack, and IP-discovery SEG3_GUESS readiness fallback; wire ACP 7.0 host IRQ binding/poll fallback and DisCo _DSD parsing; align sex-hwdb 1022:15e2 & 10ec:c852 status and add Arrow Lake, Lunar Lake, Strix Halo root IDs.
**Action:**
```
Edit crates/sex-gpu-amd, crates/sex-acp, crates/sex-hwdb, servers/sexdisplay/src/amd.rs, servers/sexbell/src/{acp.rs,sound.rs}
```
**Observation:**
```
Initial cargo test flagged missing revision field in mediatek_wifi.rs, test-helper mismatches in modeset.rs/backlight.rs, and kernel budget +11 lines from PR 1412; cargo check flagged &mut [u8] vs &mut [u8; 256] in sexdisplay/src/amd.rs.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Implement AMD RGPIO (>=256) pin offsets and service_rgpio EOI path, AMDI0019 _SEM / bus-activity / ArbitrationLost retry and PspSemaphore trait across sex-i2c-dw, sex-pdx, sexacpi, and sexinput; implement PMF_IF_V2 SliderV2Map + APTS(index) AptsOutput/AptsTable with APTS_MAX_STATES=16 bounds checks and wire into sexacpi/src/amd.rs.
**Action:**
```
Edit crates/sex-laptop/src/amd_gpio.rs, crates/sex-i2c-dw/src/lib.rs, crates/sex-pdx/src/touchpad.rs, crates/sex-amd-pm/src/{pmf.rs,pmc.rs}, servers/sexacpi/src/{amd.rs,touchpad.rs}, servers/sexinput/src/touchpad.rs, add spec/kernel_budget/2026-12-18-wifi-rtw-bar2-dma.toml, refresh spec/abi_inputs.sha256 and self_wait_pins.py.
```
**Observation:**
```
All repairs verified: 775/775 crate tests pass, 17/17 bell_acp pass, 5/5 sexnet_irq_wait pass, 2/2 wifi_selection pass, x86_64-sex/x86_64-sex-std checks succeed, and all Python guardrails (12/12 kernel guardrails, architectural truth, 2/2 restricted net, 2/2 firmware pack, self-wait pins) pass.
```

## Verifier Notes
Zero failures across all 775 crate tests, 24 standalone tests, and 16 Python checks after final edit.
