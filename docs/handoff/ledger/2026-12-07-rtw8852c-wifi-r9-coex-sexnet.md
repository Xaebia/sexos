# Realtek RTL8852CE Wi-Fi, stage R9: BT coexistence, sexnet hookup

Stacked on R8 (#1188). Every register, field, value, order and timeout is
from Linux rtw89 at 007722b8211f (`coex.c`, `coex.h`, `fw.c`, `fw.h`,
`core.c`, `mac.c`, `rtw8852c.c`, `reg.h`). Nothing here has run on the
real chip.

## R9a: BT coexistence, host side

New files:

- `src/coex.rs`: `Coex`, one bounded, allocation-free stepper. It has a
  256-entry plan and a 4096-byte arena for the command payloads.
  - Notifications: `power_on`, `init(Mode)`, `power_off`,
    `radio_state(Radio)`, `scan_start(Band)`, `scan_finish`, `switch_band`,
    `role_info(LinkInfo, RoleState)`, `act1_work`, `wl_rfk(phy_map, start)`,
    and `c2h(class, func, body)`.
  - Each one sets the state at once, then queues `_run_coex`. `advance`
    runs the queue: register programs (`prog`), scoreboard writes, coex
    host commands (OUTSRC / BTFC_SET), and `Step::LeaveLps` where Linux
    calls `rtw89_set_coex_ctrl_lps(true)`. The caller runs `ps::Op::LeaveLps`
    and calls `pass()`.
  - Builders exposed for tests: `role_payload` and `policy_payload`.
  - Tables: `S_DEF`, `CXTBL`, `MON_REG`, and the `BTC_CXP_*` policy codes.
- `src/coex_regs.rs`: the PTA, grant, PLT and scoreboard registers, the
  non-BTG BB registers, the RF LUT addresses, the WL/BT scoreboard bits, the
  TDMA / flow-control values, the C2H / H2C function numbers and the coex
  limits, all under Linux's names. `scripts/check_rtw_dm_regs.py` now also
  reads `coex.h` / `coex.c`: 1825 constants match.
- `tests/coex.rs`: 11 tests.

Changed:

- `src/prog.rs`: `Act::Mac16`, a 16-bit read-modify-write (`rtw89_write16_*`).
- `src/ps.rs`: `Request::Btc(Notice)` in place of the counters-only acts.
  - LPS enter: `Radio(FwCtrl)` before the LPS parameters.
  - LPS leave: `Radio(WlOn)` after the leave check.
  - IPS (`rtw89_core_stop`): `Radio(WlOff)` before the stop, `PowerOff`
    after it.
- `src/scan.rs`: `Step::Btc`.
  - `ScanStart(op band)` comes after the TSF-update clear and before
    `rfk_scan(true)` and the scan-address CAM.
  - `ScanFinish` comes after the address CAM and `rfk_scan(false)`, and
    before EDCCA and the TSF update. `btc_done()` resumes the scan.
- `src/join.rs`: `Step::Btc(Role(..))`.
  - `ConnStart` comes first in `sta_add`, before the channel calibrations.
  - `ConnEnd` comes after the ER capability, before the templates.
  - `DisConn` is the whole of `sta_remove`.
- `src/start.rs`: two new stages and `Step::Btc`.
  - `BtcInit` sits between the RF tables and the DM init
    (`rtw89_btc_ntfy_init(NORMAL)`).
  - `BtcWlOn` sits between the HCI start and the firmware log
    (`rtw89_btc_ntfy_radio_state(WL_ON)`).
- Tests: ps, scan, join and start check where the notices are made.
  channel, txpwr and tssi_dpk just pass them.
- `scripts/wifi_rtw_host_gate.sh`: describes coex and names `coex_regs.rs`.

### What it does

- **Firmware rows**: 0.27.130.1 and later is report v205; 0.27.97.0 and
  later is report v4. The rest of the row is shared: tdma 4, slots 2,
  mreg 2, role 101, ctrl 1, init 0, trx 107, `info_buf` 1280, 5 roles.
  Older firmware gets no coex (`Version::rtl8852c` → `None`).
- **Init** (`rtw89_btc_ntfy_init`):
  - `btc_set_rfe`: 2 antennas, shared, BT on BTG for odd RFE types or
    RFE 0. 3 antennas, dedicated, BT alone for even ones. Isolation 10.
  - `btc_init_cfg`, in this order:
    - `rtw89_mac_coex_init_v1` (BTC enable and LNA1 gain select, BT
      counters, BT CCA on, break-TXOP off, RTK mode, sample clock);
    - the WL priorities;
    - `RR_WLSEL` 0 on both paths;
    - the TRX masks through the RF LUT (0x5ff shared, 0x5df dedicated);
    - the break table;
    - the counter reset.
  - Then the scoreboard ACTIVE | ON | BTLOG.
  - `_set_init_info` sends INIT, CTRL, the slot table, the monitor
    registers and TXPWR (7 → 0xff).
  - `ntfy_init` repeats them. The TX power is unchanged, so it is not
    sent again.
  - Then the run.
- **Run** (`_run_coex`), with Linux's gates:
  - `init_ok`.
  - The RF-off / LPS "nothing changed" rule: RADIO_STATE and POWEROFF
    return.
  - `fw_scan` is always 0, because `_update_run_ctrl_info` copies
    `scan_info.fw_scan`, which nothing sets.
  - RADIO_STATE reads the BT scoreboard. A BT re-enable resets BT to 2.4
    GHz with link weight 5.
- **Binding**: TDD map = WL band ∩ BT band. The FDD map is empty.
  `rf_band` comes from the link weights against threshold 30 (TDD) or 5
  (FDD). During RFK the band is forced to the threshold.
  `wl_hwb_sel = BIT(0)`.
- **Actions** (the order of `_run_coex`):
  - WL only, WL off / LPS, INIT, BT off, WHQL, RFK, scan / linking.
  - Then by the link mode of the *previous* binding (Linux reads it before
    binding):
    - none → no-link;
    - 5G → `OFF_EQ0`;
    - 2.4G station → by BT;
    - others → `OFFB_BWB0` (shared) or `OFF_EQ0`.
  - Scan: 2.4G goes by BT, otherwise 5G. The scan band is the last
    `scan_start`'s band, so linking after a 5G scan uses 5G, as in Linux.
  - Freerun is never true on a shared antenna.
  - BT idle on a shared antenna, by state:
    - `OFF_BWB1` (idle);
    - `FIX_TD4010` / `ISO_DL` / `ISO_UL` (WL busy or scanning, BT not
      inquiring);
    - `PFIX_TD5050` (WL busy, BT inquiring);
    - `FIX_TD5050` (scanning, BT inquiring);
    - `FIX_TD7010` (linking).
  - Dedicated antenna: `OFF_EQ0`.
- **Policy** (`rtw89_btc_set_policy_v1`): OFF, OFFB, OFFE, every FIX
  entry, PFIX 3030 / 5050.
  - `_set_tdma_bind` sets the TDMA scoreboard bit and the bind byte.
  - Force (option bit 0) after a radio / scan-finish / RFK notice or an LPS
    control change.
  - `_fw_set_policy` sends the TDMA TLV `[0,4,8,tdma]` and the slot TLV
    `[1,2,9]` + `{id, dur, type, table}`, only for what changed, or all
    when forced.
  - LPS control is on when the TDMA RX flow control is NULLP / QOSNULL,
    or when the BT scoreboard asks (A2DP / HFP / PAN / WHQL, in band). If
    so, `LeaveLps` comes before the command.
- **Common part** (`_action_common`), in order:
  - BTG control.
  - Pre-AGC: in normal mode Linux writes the non-BTG registers on every
    run.
  - AFH: `SET_BT_WL_CH_INFO` `[en, ch, bw+guard]`. Linux never clears
    `wl->link_mode_chg`, so after the first link change it is sent on
    every run.
  - BT RX AGC.
  - RF TRX parameters:
    - level 1 when BTG RX and BT links (or BT only), else 0;
    - WL TX power as TXPWR v7;
    - WL RX gain (non-BTG TX + LNA2 LUT);
    - the BT LNA constraint `[7]` after a BT info;
    - S1 standby.
  - RX-scan priority bit.
  - Report enable:
    - map 0x7, | patch code, | BT version, | link bits;
    - v205: one `[0,5,4,map]`;
    - v4: 14 `[4,i,bit]`.
  - ROLE for INIT / RADIO / POWEROFF.
  - The scoreboard flush.
- **Scoreboard** (`rtw89_mac_cfg_sb`): toggle | driver bits | firmware
  byte (`0x81` powered / `0x80`, 7 bits) << 24. CTCODE / RXGAIN writes
  go at once with a 1 ms sleep. The others are flushed in the common part.
- **Antenna** (`_set_ant`): forced on POWEROFF / RADIO_STATE. Skipped while
  RFK runs unless the reason is RFK. Then the grant word, the control
  path, and PLT (CMAC check, 0xC67C = 0x111).
- **Role** (ROLE v101, 58 bytes):
  - CONN_START / DIS_CONN set "transacting" and queue the act1 work
    (`act1_pending`, 1 s).
  - CONN_END clears transacting and refreshes WL info (band map, link
    mode, role map, station link), then sends ROLE.
  - The act1 work does not clear transacting.
- **C2H**: class 0x12 only. Every event is counted. Second-BT events are
  dropped.
  - RPT: the TLVs are walked and counted.
  - BT_INFO: command 6, deduplicated over 8 bytes. Byte 2 gives connect,
    inquiry/page, HFP, HID, A2DP and PAN. Then link count / weight, LPS
    control, and the run.
  - BT_SCBD: LE u32 → `_update_bt_scbd` (enable / re-enable, mailbox,
    WHQL, profiles, LNA constraint, HI-LNA, connect, patch code), then the
    run.
- **RFK phy map** (`rfk_phy_map`): paths | BIT(phy) << 4 | band << 6. The
  start's poll stops at once ("allow").

### Tests (tests/coex.rs)

- The firmware rows.
- The 12 init commands byte for byte, with done-ack flags.
- The init registers and the RF LUT writes.
- RFE types.
- Report enable v4.
- The policy per state:
  - init → `OFF_BT`;
  - BT on with no link;
  - 5G scan → `OFF_EQ0`;
  - 2.4G scan → `FIX_TD4010ISO_UL`;
  - linking → `TD7010`;
  - connect run → no-link, then act1 → `OFF_BWB1`;
  - RFK → `OFF_WL2`;
  - an A2DP profile counted;
  - 5G station;
  - WL off out of band → `OFF_EQ0`;
  - power-off with no run.
- Only-changed / forced policy payloads.
- WHQL + `LeaveLps` before the policy command.
- C2H events.
- ROLE payload bytes and the change-bit clear.
- AFH bytes and the sticky resend.

ps / scan / join / start tests check where the notices are made.

### Deviations (R9a)

- **BT profiles are not driven.** HFP / HID / A2DP / PAN states (the
  `_action_bt_*` family, their slot tables and the 218 HID leak) are not
  implemented. A run that reaches one counts `bt_profile_unhandled` and
  sets nothing. The previous policy stays.
- **Not implemented:**
  - `rtw89_btc_ntfy_wl_sta` (traffic, RSSI): WL "busy" is never set, so the
    WBUSY states and `PFIX` are not reached from traffic.
  - the specific-packet notifications (DHCP / EAPOL / ARP);
  - `CXDRVINFO_TRX` and `SCAN` driver info;
  - BT device info, BT version / AFH / scan reports;
  - the `rfk_chk` work.

  The act1 work is a flag the caller times.
- **C2H:**
  - The BT_INFO high bytes (RSSI, TX power, AFH map) are not parsed.
  - Report contents are walked, not kept.
- **Dedicated antenna:** the RF TRX level stays 5 (levels 6 / 7 need WL
  RSSI levels). The 8852CE boards seen so far are shared (odd RFE).
- **Firmware older than 0.27.97.0:** no coex.
- **LPS:** a `LeaveLps` asked while a `ps` operation is running needs the
  caller to finish that operation first. The driver object does so.

Linux's quirks are kept on purpose:

- `fw_scan` is always 0;
- the link-mode-changed flag is sticky (AFH every run);
- the pre-AGC registers are written every run;
- the run uses the previous binding's link mode;
- the scan band is kept after the scan.

No guesses in R9a.

## R9b: sexnet hookup — stopped, kernel change needed

Nothing under `servers/sexnet`, `crates/sex-hwdb`, `crates/sex-pdx` or
`kernel` was changed. Three things stand between the driver and the Wi-Fi
lease. All three are kernel-side (or `sex-pdx` constants the kernel acts
on):

1. **The register BAR is BAR2.** Linux maps `bar_id = 2`
   (`rtw89_pci_setup_mapped_mem`). BAR0 of the RTL8852CE is an I/O BAR.
   - `sex_pdx::lease_kind::Kind::Wifi.bar()` is 0 for every Wi-Fi chip.
   - `PciDevice::probe_boot_bar_any` refuses I/O BARs, so a
     `Match::id(0x10ec, 0xc852, .., Lease::Wifi, 22)` entry would only log
     `[kernel.cap.class.skip] reason=invalid_bar`.
   - The fix: a Realtek-aware BAR choice in `class_lease` / `class_bar`, or a
     lease kind of its own.
2. **The register view is too small.**
   - `Kind::Wifi.view_max()` is 64 KiB and `registers_end()` is 0x2000.
   - The BB window starts at 0x10000 (`phy::CR_BASE`) and runs to 0x1ffff.
     The driver needs at least 128 KiB of the 1 MiB BAR2.
3. **The DMA pool is too small.**
   - `WIFI_DMA_BYTES` is 4 MiB.
   - Linux's ring sizes need more: 256 BDs per TX ring, and 256 RXQ + 256
     RPQ buffers of 11454 bytes. `pcie::Layout::standard` is 6,455,296
     bytes. With `tx::WdLayout::standard` (512 WD pages per channel) the
     end is at 7,241,728 bytes.
   - The pool needs 8 MiB, or a separate Realtek pool size. A smaller
     `Layout::plan` would depart from Linux's ring sizes.

One build-side item, not kernel: `scripts/make_wifi_firmware_pack.py` packs
only `iwlwifi-*` / `ibt-*`. `rtw89/rtw8852c_fw.bin` (and `_fw-1`, `_fw-2`
for newer cuts) must be added to `wifi.pack`. `scripts/fetch_rtw_firmware.sh`
already fetches them for the host tests.

The service-facing driver object depends on the pool decision in item 3
(its memory plan), so it was not written either. Still to do once the
kernel side is decided:

- the driver object: Boot → efuse → phycap → Start → AddInterface →
  SetChannel → HwScan → Join → keys, TX/RX, track every 2 s with RX DCK
  wrapped in `coex.wl_rfk`, LPS/IPS with the coex `LeaveLps` handshake;
- an end-to-end sim test: scan → join → EAPOL out/in → keys → data;
- the sexnet Wi-Fi driver seam: today `servers/sexnet/src/wifi.rs` is
  Intel-only, and its public surface (`open`, `pending`, `advance`,
  `link_*`, `request`) is the de-facto interface;
- the hwdb entry, moving the hwdb status/advice from Planned.

License note for that work: the shared supplicant (`sex-wifi`: `eapol`,
`sae`, `wpa3_sae`) is GPL-3.0-only, and `sex-wifi-rtw` is GPL-2.0-or-later OR
MIT. The supplicant should therefore meet the Realtek driver in sexnet
(GPL-3.0), not as a dependency of `sex-wifi-rtw`. The crate exposes raw
802.11 frames, EAPOL included.
