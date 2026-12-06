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

## R9b: sexnet hookup

This replaces the earlier "stopped, kernel change needed" note. The three
kernel-side blockers it listed (BAR2, the view size, the pool size) are
now fixed in the lease. Branch `claude/wifi-r9b-sexnet`, stacked on R9a
(PR #1210).

### Commits

1. `fcb44f6b` lease: the Realtek lease gets BAR2, its AX register map and
   an 8 MiB pool.
2. `0c0ca88e` hwdb: 10ec:c852 is leased to sexnet. Its status is now
   InProgress (it was Planned).
3. `bf8f94e2` wifi pack: carries the RTL8852C firmware Linux would load.
4. `b6005474` sex-wifi-rtw: RX DCK track re-run, with Linux's 20 tries.
5. `d20c8598` sex-wifi-rtw: the driver object over the steppers.
6. `656db623` sex-wifi: the station over the driver, plus the end-to-end
   sim test.
7. `a5c4de92` sexnet: the Realtek driver behind the Wi-Fi seam.

### Lease and kernel

- **New kind.** `sex_pdx::lease_kind::Kind::WifiRtw`, picked by
  `Kind::wifi(vendor)` / `Kind::of_device(class, vendor)` for vendor
  0x10ec. Its shape:
  - BAR2 (Linux `bar_id = 2`);
  - `registers_end` 0x40020: the CMAC table entry at
    R_AX_INDIR_ACCESS_ENTRY 0x40000, 32 bytes. This is the highest offset
    the crate touches;
  - `view_max` 512 KiB;
  - DMA `RTW_DMA_BYTES` = 8 MiB, in the same slots 22/23/24 and region id
    0x4400 as Intel;
  - wakes.
- **Kernel.** Five lines changed in place, net 0. The kernel budget is
  unchanged, so no budget file was needed. `test_kernel_design_guardrails`
  passes. The lines:
  - `devmgr.rs`: `Lease::Wifi` takes `Kind::wifi(dev.vendor_id)`;
  - `boot_memory.rs`: `class_dma` loads the firmware pack for `Wifi` and
    for `WifiRtw`;
  - `pci_command.rs`: `of_class(class)` became
    `of_device(class, vendor_id)` (×5).
- **ABI changes.** `spec/abi_inputs.sha256` was re-pinned. The changes:
  - the new lease kind `WifiRtw`;
  - a Realtek class-Wi-Fi lease now gets BAR2 (up to 512 KiB) and an 8 MiB
    pool, where it used to get BAR0 / 64 KiB / 4 MiB;
  - the command path recognises a lease by (class, vendor), not by class
    alone.
- **Allocations.** No new numbers: same slots, same region id.

### hwdb

`Match::id(0x10ec, 0xc852, Lease::Wifi, 22)` is in NET. The status is
InProgress, and the advice now points at Spindle's
`wifi join N PASSWORD`, with USB Ethernet or a USB tether as the fallback.
`docs/HARDWARE.md` and `docs/hardware.json` were regenerated.
10ec:c822 stays unclaimed.

### Firmware pack

`make_wifi_firmware_pack.py --rtw-firmware` adds the first file present
of `rtw8852c_fw-2.bin`, `-1`, then the plain one: Linux's order. The file
is stored, not compressed, and sexnet uses it in place.
`sexos_build_trace.sh` fetches it (`fetch_rtw_firmware.sh`). The Intel
files and the way they are looked up are unchanged. The pack gains one
2.7 MB entry.

### Driver object (`sex_wifi_rtw::driver`)

- **`Probe`.** Power on, the secure-boot efuse bytes (DDV 0x5EC, 2 bytes),
  power off. The caller then parses the image with `secure_boot()`.
- **`Driver`.** Bring-up runs Boot → efuse → phycap → Start (the coex
  notices where Linux makes them) → AddInterface (coex role START) → the
  first channel (coex switch_band) → `Event::Ready`.
- **Commands:**
  - `scan` (HwScan; coex scan start/finish; the operating channel
    restored);
  - `connect` (the channel when it differs, `set_bss` + `bssid_changed`,
    `sta_add` with its RfkChannel calibration);
  - `associated` (`sta_assoc`);
  - `add_key` (security CAM + address CAM; returns `hw_key_idx`);
  - `disconnect` (disassoc, disconnect, remove, BSSID cleared);
  - `set_radio` (IPS; on leave the core is started again: Boot + Start,
    SetChannel, VifInit);
  - `send`.
- **Events:** Ready, Failed, ScanFrame, ScanDone, Settled, KeyFailed,
  Frame, TxDone.
- **Periodic work:**
  - every 2 s (RTW89_TRACK_WORK_PERIOD), `Track` with its requests: LPS
    leave/enter through `ps`, the RA update through `Join`, and the RX DCK
    re-run (`rxdck::RxDckTrack`, below) with `coex.wl_rfk` START/STOP
    around it, phy_map = paths AB | PHY0 | band;
  - every 100 ms (RTW89_TRACK_PS_WORK_PERIOD), the PS track;
  - the CFO work when due.
- **Ordering.** Coex runs before anything that waits on it. Its `LeaveLps`
  runs `ps::Op::LeaveLps`, then `coex.pass()`. The RX PPDU reports feed
  `Join::rx_rssi` and `Track::on_ppdu`. OUTSRC C2H events go to
  `coex.c2h`.
- **Pool (`driver::Pool::plan`).** `pcie::Layout::standard` (6,455,296
  bytes), then `tx::WdLayout::standard` (ending at 7,241,728), then
  256 × 2 KiB TX frame buffers, which end at 7,766,016 of 8,388,608.
- **Firmware elements.** `with_container` uses `Tables::with_firmware(c, 0)`.
  `txpwr::Rfe::with_firmware` is applied once the efuse gives the RFE type.
  Chip AID 0: the 8852C sets none.
- **RX DCK track** (`rxdck.rs`, `rtw8852c_rx_dck_track`):
  1. the scheduler is stopped (`R_AX_CTN_DRV_TXEN`, CMAC guarded);
  2. `_ctrl_ch` moves both paths to `_rx_dck_channel_calc`'s channel: DAV
     through SWSI, DDV through the direct window, twice as in Linux's loop;
  3. `_rx_dck` with retry_limit 20 (`_rx_dck_rek_check`, threshold 10,
     between tries; the recovery after the last try);
  4. the channel goes back;
  5. the scheduler is resumed.

  The channel calibrations keep a retry limit of 1.

### Station (`sex_wifi::rtw_sta`) and sexnet

- **Why in `sex-wifi`.** The station sits there because the supplicant is
  GPL-3.0-only. `sex-wifi` now depends on `sex-wifi-rtw`
  (GPL-2.0-or-later OR MIT), which is compatible.
- **What the station does:**
  - scan results (`parse_bss`);
  - open authentication and association (`ieee80211::auth` /
    `assoc_request`, mac80211's 200 ms × 3);
  - WPA2-PSK with `eapol::Supplicant`. EAPOL goes out on the control port,
    unencrypted, and message 4 goes out before the keys go in;
  - the pairwise key, then the group key, into the security CAM through
    `Driver::add_key`;
  - Ethernet ↔ 802.11 (`from_ethernet` / `to_ethernet`);
  - RX: chip-decrypted frames have their CCMP header and MIC removed and
    their PN checked per key, which is mac80211 with RX_FLAG_DECRYPTED only.
- **sexnet.**
  - `wifi_dev::Wifi` = `Intel(wifi::Wifi) | Realtek(wifi_rtw::Wifi)`. `open`
    tries Intel first. `main.rs` calls `wifi_dev::Wifi::open` and
    `wifi_dev::request`.
  - `wifi_rtw` maps the lease (BAR2 view, 8 MiB pool), takes the firmware
    from the pack, runs the probe, keeps the container / image / driver in
    statics, and answers the same `wifi_status` actions as Intel. Rate and
    RSSI are on `[wifi.rtw.phase]` and `[wifi.link.now]`, and DHCP's
    address on ACTIVE_IP4.
  - The self-wait pin for sexnet `main.rs` was re-added after review.

### How x17 (Intel AX201) was kept identical

- `Kind::Wifi`, `WIFI_DMA_BYTES` and the Intel class lease are unchanged.
  `tests/lease_kind.rs` asserts the Intel shape (BAR0, 0x2000, 64 KiB,
  4 MiB) and that vendor 0x8086 maps to `Kind::Wifi`. The kernel's only
  change for Intel is `of_device`, which gives the same `Kind::Wifi` for
  vendor 0x8086.
- `wifi.rs` changed in two places only:
  - an early `return None` in `open` when the leased vendor is not 0x8086.
    For the x17's 8086 lease that line is never taken;
  - `dhcp_ack_ip` became `pub(crate)`.
- `wifi_dev::open` calls Intel's `open` first. Every Intel call is
  forwarded unchanged. `wifi_dev::request` passes `None` and Intel to
  `wifi::request` as before.
- `wifi_host_gate.sh` passes (the Intel driver core and the supplicant).
  The sexnet service / jobs / transport host gates pass.
- The wifi pack keeps the Intel files byte for byte and gains the Realtek
  entry. Intel looks files up by name.

### Tests

- `wifi_rtw_host_gate.sh` (now also runs `sex-wifi --test
  rtw_end_to_end`).
- New tests:
  - `tests/rxdck.rs` (scheduler stop/restore, the CFGCH writes to the
    calibration channel and back, DAV and DDV);
  - `tests/rfk.rs::rx_dck_retries_until_the_check_passes_or_the_limit`
    (20 tries / 19 failed checks on a bad path, 1 on a good path, the
    recovery after the last only);
  - `tests/driver.rs`:
    - the pool in 8 MiB (and not in 4);
    - probe → ready → scan → connect → auth TX acked → assoc → key in
      SEC CAM → encrypted TX → RX with RSSI → two track periods →
      disconnect → IPS off/on (second boot);
    - the RX DCK re-run on 5 GHz channel 36 through channel 100 and back,
      coex told it stopped;
  - `sex-wifi/tests/rtw_end_to_end.rs`, with the test as the AP:
    - scan (WPA2 beacon on 6);
    - join (open authentication, association with our RSN element);
    - messages 1–4 through `authenticator::*`;
    - two SEC CAM commands;
    - one data frame out (Protected, LLC/IP intact);
    - one in (CCMP header and MIC removed);
    - a replay and an undecrypted frame dropped.

### Guesses

- **G1.** The host sets the Protected bit on frames the chip encrypts. The
  8852C has hw_sec_hdr: the chip inserts the CCMP header. mac80211 itself
  is not in the pinned tree.
- **G2.** The MLME timers: authentication / association 200 ms × 3 tries
  (mac80211's IEEE80211_AUTH_TIMEOUT / ASSOC_TIMEOUT and MAX_TRIES). Taken
  from mac80211 as remembered, not from the pinned tree.
- **G3.** The 4-way handshake deadline of 10 s (wpa_supplicant's EAPOL
  timeout, as remembered).
- **G4.** `ltr_enabled: true` in sexnet. Linux reads the PCIe LTR
  capability; sexnet does not read config space here.
- **G5.** The first channel after AddInterface is 2.4 GHz channel 1
  (mac80211's default chandef: the first channel of the first band, as
  remembered).

### Deviations

- **LPS with BEACON_TRACKING firmware (0.27.129.1 and later).** There are
  no beacon statistics, so `bcn_track_can_lps` stays false and LPS is never
  entered. With older firmware, `bcn_timeout` is 80 × beacon_int / 100,
  Linux's value when it has no beacon count.
- **Legacy association only.** No HT/VHT/HE capability elements are sent,
  so `StaInfo` carries only legacy rates and the rates cap at 54 Mbit/s.
  There is no A-MPDU TX (`ampdu_factor` / `density` 0), and data goes out
  as non-QoS.
- **WPA3 / SAE is not on this path** (the Intel path only). Frames the chip
  did not decrypt are dropped: there is no software CCMP.
- **IPS:** `VifDeinit` and `SerAssert` requests are passed without action
  (counted in `report.ps_passed`). The chip is powered off right after
  `VifDeinit`, and there is no SER recovery.
- **The RA update** asked by track runs to completion inline.
- **The probe's boot cycle** is collapsed into one, as in R6a.
- **`StaInfo` capabilities** are not intersected with ours.

### Left

- A radio run on the ASUS TUF A14. Nothing here has touched the real chip.
- HT/VHT/HE association and A-MPDU.
- Beacon statistics, so that LPS works with current firmware.
- The specific-packet coex notifications (DHCP / EAPOL / ARP), as listed
  in the R9a deviations.
- SER recovery.
- Reading LTR from config space (G4).
