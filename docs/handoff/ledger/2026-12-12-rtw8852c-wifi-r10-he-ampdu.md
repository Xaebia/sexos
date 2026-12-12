# Realtek RTL8852CE Wi-Fi, stage R10: HT/VHT/HE association, QoS, A-MPDU

Stacked on R9b (#1412). Chip-side values are from Linux rtw89 at
007722b8211f (`core.c`, `mac80211.c`, `mac.c`, `fw.c`, `fw.h`, `phy.c`,
`reg.h`, `rtw8852c.c`). Station-side behaviour is from mac80211 at the same
commit (`mlme.c`, `ht.c`, `vht.c`, `he.c`, `util.c`, `parse.c`, `agg-tx.c`,
`agg-rx.c`, `rx.c`, `tx.c`, `wme.c`, `main.c`, `sta_info.h`,
`ieee80211_i.h`) and cfg80211 `util.c`. Those files were fetched from
raw.githubusercontent.com at that commit. Nothing here has run on the real
chip.

## R10a: capabilities and the channel (`sex-wifi-rtw/src/caps.rs`)

- **Our capabilities.** `Own::rtl8852c(nss)` builds the HT, VHT and HE
  capabilities as rtw89 does (`rtw89_init_ht_cap`, `rtw89_init_vht_cap`,
  `rtw89_init_he_cap` for the station interface). No EHT is built:
  `support_chanctx_num` and EHT are not used on the 8852C. The values used
  are:
  - max VHT MPDU 11454;
  - 160 MHz;
  - `SUPPORTS_VHT_EXT_NSS_BW`;
  - the chip's NSS from the HAL, or `phycap::CHIP_*` when the HAL has no
    value.
- **The AP's capabilities.** `ApElems::parse` reads these elements:
  - supported and extended rates;
  - HT capabilities and HT operation;
  - VHT capabilities and VHT operation;
  - HE capabilities and HE operation (extension IDs 35 and 36);
  - the MU EDCA parameter set (extension ID 38);
  - the WMM parameter element;
  - RSN.
- **Mode and channel.** `determine` follows the loop in
  `ieee80211_determine_chan_mode`:
  1. Start from `ieee80211_determine_our_sta_mode`.
  2. Compute the AP's mode and chandef (`ieee80211_determine_ap_chan`,
     including the VHT `ext_nss_bw` / CCFS2 rules and the HE operation's
     6 GHz-less path).
  3. If the AP's mode is lower than ours, lower ours and start again.
  4. Apply the bandwidth limit for that mode.
  5. Narrow the chandef (`ieee80211_chandef_downgrade`) until it fits.
  6. Run the HE MCS checks; if they fail, fall back to VHT.
  The result goes to the driver through `SetChannel`
  (`Chandef::chan` → `Chan::new(band, primary, bw, center)`).
  - **6 GHz:** refused with `CapError::SixGhz`, as before (the R9b list).
- **The association request.** `assoc_elems` writes the elements in
  mac80211's order:
  1. SSID, supported rates, extended rates (the AP's basic and supported
     rates intersected with ours);
  2. RSN (before HT, as wpa_supplicant puts it);
  3. HT capabilities (`ieee80211_add_ht_ie`: SMPS disabled, the 40 MHz bits
     cleared when the bandwidth limit is 20 MHz);
  4. VHT capabilities (`ieee80211_add_vht_ie`: the beamformee bits limited
     by the AP's beamformer bits, the STS count the smaller of the two);
  5. HE capabilities (`ieee80211_get_adjusted_he_cap` for the bandwidth
     limit);
  6. WMM information with `qos_info` 0.

  Other fields of the request:
  - capability ESS, plus PRIVACY when the AP sets it, plus SHORT_SLOT and
    SHORT_PREAMBLE on 2.4 GHz;
  - listen interval 5 (`main.c`: `max_listen_interval` 0 becomes 5; the
    8852C leaves it 0). R9b sent 10.
- **Agreed capabilities.** `agree()` intersects ours with the AP's
  (`ieee80211_ht_cap_ie_to_sta_ht_cap`, `ieee80211_vht_cap_ie_to_sta_vht_cap`,
  `ieee80211_he_cap_ie_to_sta_he_cap`, `ieee80211_sta_cap_rx_bw`).
  `Agreed::sta_info` fills `StaInfo`, which now carries
  `ampdu_factor` / `ampdu_density`. From there the values reach:
  - the association CMAC table;
  - the join info;
  - `ra.rs`;
  - the TX descriptor.

  `he_bss` sets the BSS color and ER SU disable.
- **The mac80211 fallbacks at association.** These are in `rtw_sta.rs`:
  - an AP that drops HT/VHT/HE elements in the response;
  - the "missing HT/VHT" safety net.

## R10b: QoS (`sex-wifi-rtw/src/qos.rs`, `sex-wifi/src/rtw_agg.rs`)

- **WMM.** `wmm_params` follows `_ieee80211_sta_wmm_params`:
  - version 1 only;
  - the ACI → AC mapping;
  - ACM bits into `wmm_acm`;
  - AIFSN below 2 becomes 2;
  - `ecw2cw`;
  - invalid parameters fall back to the defaults;
  - with HE, the MU EDCA records.

  Without valid parameters, `wmm_default` follows `ieee80211_set_wmm_default`
  with QoS enabled, and `use_11b` set on 2.4 GHz.
- **The order at association** is mac80211's:
  1. `conf_tx` for VO, VI, BE, BK with the old `use_short_slot` (false at
     first);
  2. `StaAssoc` (vif_cfg ASSOC);
  3. `BSS_CHANGED_ERP_SLOT`, which runs `rtw89_conf_tx` again when the slot
     changed. On 5 GHz the slot is always short.
- **EDCA H2C.** `rtw89_fw_h2c_set_edca`:
  - category MAC, class FW_OFLD, function USR_EDCA (0xF), 12 bytes;
  - AC through `ac_to_fw_idx` [3, 2, 0, 1];
  - the band in bit 3;
  - the parameter word TXOP[26:16] | CWMAX[15:12] | CWMIN[11:8] | AIFS[7:0].
    AIFS is AIFSN × slot (9 / 20 µs) + SIFS (10 µs on 2.4 GHz, 16 µs
    otherwise).
- **MU EDCA.** `____rtw89_conf_tx_mu_edca` writes R_AX_MUEDCA_{VO,VI,BE,BK}_PARAM_0
  with the timer << 8 in [31:16], ECW in [15:8] and AIFS in [7:0]. Then
  `rtw89_mac_set_hw_muedca_ctrl` sets bits 0 and 4 of 0xC370 with a 16-bit
  write, only when CMAC 0 is enabled.
- **Leaving PS.** `conf_tx` and the TX A-MPDU operations leave LPS first
  (`rtw89_leave_ps_mode`). The driver queue runs `LeavePsMode` before them.
- **TID.** `select_tid` follows `ieee80211_select_queue` with
  `cfg80211_classify8021d` (RFC 8325 DSCP mapping, MPLS, 802.21):
  - EAPOL uses priority 7;
  - `ieee80211_downgrade_queue` moves a TID down when its AC has ACM.

  QoS data frames use these:
  - fc subtype 0x88;
  - a QoS control field;
  - a sequence counter per TID;
  - the TX descriptor's QoS / TID fields.

## R10c: A-MPDU

- **The chip side** (`rtw89_ops_ampdu_action`, `join.rs` `Operation::Ampdu`):
  - TX_OPERATIONAL / TX_STOP update `ampdu_map` and `agg_num`, then write
    the A-MPDU limit (`rtw89_phy_ra_recalc_agg_limit`). The limit goes to
    0xC610[23:16] as the smallest `agg_num` clamped to 1..256, minus 1, or
    0x3F with no session.
  - RX_START / RX_STOP send the BA CAM H2C (`rtw89_fw_h2c_ba_cam`,
    RTW89_BACAM_V0_EXT: ENTRY_IDX_V1, STD_EN, BAND). The entries come from
    `rtw89_core_acquire_sta_ba_entry` and `rtw89_core_release_sta_ba_entry`:
    8 entries, and TIDs 0 and 5 take over when the table is full.
  - The TX descriptor sets AGG_EN and MAX_AGGNUM from `StaInfo`.
- **The station side** (`rtw_agg.rs`, `rtw_sta.rs`):
  - **TX.** rtw89's trigger (`rtw89_core_txq_check_agg`) starts a session
    after the first QoS frame of a TID, if HT or HE is negotiated and the
    forbid timer is not running. `ieee80211_send_addba_request` adds the
    ADDBA extension (element 159) for an HE AP. The buffer size requested
    is `min(max_tx_agg 128, HE 256)`, or 64 for HT. On the response:
    - wait 1 s (ADDBA_RESP_INTERVAL);
    - on decline, the 4 s forbid timer;
    - `TxOperational` with the AP's buffer size;
    - session timeouts and DELBA as in `agg-tx.c`.
  - **RX.** For an ADDBA request:
    1. `__ieee80211_start_rx_ba_session` checks it (TID < 8, HT or HE,
       immediate policy, the buffer size against the HT / HE maximum, then
       `max_rx_agg` 64).
    2. `RxStart` goes to the chip.
    3. The ADDBA response goes out with the A-MSDU bit
       (`SUPPORTS_AMSDU_IN_AMPDU`) and the extension.

    Reordering follows `ieee80211_sta_manage_reorder_buf` /
    `ieee80211_sta_reorder_release`, with the 100 ms release timeout
    (`time_after`: strictly later) and the session inactivity timer. Frames
    with block-ack policy and no session get a DELBA (unexpected BA).
  - **A-MSDU.** RX A-MSDUs are split (`ieee80211_amsdu_to_8023s` for a
    station).
  - **Disconnect.** It stops RX sessions (BA CAM release, in tid order) and
    TX sessions before `StaDisassoc`.
- **Bounded memory.** `ReorderStore` is a static in sexnet: 2 sessions ×
  64 slots × 1600 bytes, about 200 KiB of .bss. With no free store the
  request is answered REQUEST_DECLINED.

## R10d: the R9b guesses

- **G1: resolved, verified.** In `tx.c`, `ieee80211_check_fast_xmit`
  puts IEEE80211_FCTL_PROTECTED into the frame control of the fast-xmit
  header whenever a key is in use. It does this even when the hardware
  makes the IV (CCMP case, `gen_iv` / `iv_spc`). So the host setting the
  bit is what mac80211 does.
- **G2: resolved, verified; value changed.** `mlme.c`:
  - AUTH/ASSOC_TIMEOUT_LONG is HZ/2 after the frame goes out (rtw89 sets
    REPORTS_TX_ACK_STATUS);
  - once acked, the deadline becomes AUTH/ASSOC_TIMEOUT_SHORT, HZ/10;
  - not acked: retry now;
  - MAX_TRIES 3.

  The code now uses 500 ms / 100 ms / immediate / 3; R9b used 200 ms × 3.
  `round_jiffies_up` is not applied (no jiffies here).
- **G3: kept as a guess.** The 10 s 4-way handshake deadline. The
  wpa_supplicant source on w1.fi was not reachable from this environment,
  so it could not be checked. The code comment still says "G3".
- **G4: kept as a guess.** `ltr_enabled: true`. The sex-pdx PCI lease has
  no config-space reads, and adding them would grow kernel-mode code, which
  is at its ceiling.
- **G5: resolved, verified.** `rtw89_get_default_chandef`
  (`chan.c`/`core.c`): channel 1, 2412 MHz, NL80211_CHAN_NO_HT. There is a
  citation comment in sexnet.

No new guesses.

## Deviations

- No regulatory database: every channel the scan reports counts as usable,
  and `ieee80211_regulatory_limit_wmm_params` does nothing.
- 6 GHz association is refused (as in R9b).
- `round_jiffies` / `round_jiffies_relative` is not applied: the MLME
  timers and the 4 s forbid timer are exact.
- **Frames during a pending ADDBA.** Frames of a TID sent while its ADDBA
  is pending go out without aggregation. mac80211 queues them instead.
- Reorder slots hold 1600 bytes. A larger frame (an A-MSDU) in a reorder
  slot becomes a released gap, counted in `reorder_dropped`.
- At most 2 RX reorder sessions.
- rtw89's per-TID RX statistics are not kept.
- The EHT 1K-buffer bits of the ADDBA extension are ignored (no EHT).
- Probe requests still carry the legacy elements only.
- No extended capabilities element (wpa_supplicant adds one).
- No MFP; no U-APSD (`uapsd` false, `qos_info` 0).

## Tests

- **`sex-wifi-rtw/tests/caps.rs`** (6 tests):
  - our HT / VHT / HE values;
  - HT-only 2.4 GHz HT40;
  - VHT80;
  - HE80 and HE160;
  - the 80 MHz limit;
  - 6 GHz and no-WMM.

  Element bytes and agreed caps are checked exactly.
- **`sex-wifi-rtw/tests/qos.rs`** (6 tests):
  - AIFS;
  - the EDCA word, payload and header;
  - the MU EDCA register;
  - the BA CAM allocator with the TID 0 / 5 takeover;
  - the BA CAM payloads;
  - the A-MPDU limit.
- **`sex-wifi/tests/rtw_agg.rs`** (8 tests):
  - WMM defaults and parsing (ACM, MU EDCA, invalid cases);
  - DSCP → TID and ACM downgrade;
  - ADDBA request / response and DELBA bytes and parsing;
  - RX admission;
  - reordering (start, duplicates, wrap, window push, `time_after` release);
  - SN arithmetic;
  - A-MSDU split.
- **`sex-wifi/tests/rtw_end_to_end.rs::he_join_qos_and_block_ack_both_ways`:**
  1. HE80 AP on 36: `SetChannel` 36 / 42 / 80 MHz.
  2. The association request layout (HE capability 26 bytes: bw_limit
     stays 160 for an 80 MHz AP, as in mac80211).
  3. 8 EDCA H2Cs (slot 20 µs, then 9 µs) and the MU EDCA registers.
  4. The AP's ADDBA: the response bytes, then the BA CAM command.
  5. Reordering 101 / 100 / 103 with the timeout.
  6. QoS data out, then the ADDBA request bytes.
  7. The AP accepts 32: A-MPDU limit 31, and the WD's AGG_EN and
     MAX_AGGNUM 31.
  8. Leave: the BA CAM stop.
- **Gates:**
  - `wifi_rtw_host_gate.sh` (now also runs `--test rtw_agg`);
  - `wifi_host_gate.sh`;
  - `pytest -k "wifi or net"`;
  - the fuzz/drivers build;
  - the sexnet SexOS-target check;
  - `check_rtw_dm_regs.py` (1851 constants).

## Budget and other drivers

- Kernel-mode code: unchanged (38562 / 38562). No kernel, sex-pdx or
  sex-hwdb change.
- Not touched:
  - sexnet `main.rs`;
  - ABI files;
  - crate dependencies (no lockfile change).
- Intel x17: `ieee80211.rs` and the Intel driver are not touched;
  `wifi_host_gate.sh` passes.

## Left

- A radio run on the ASUS TUF A14.
- 6 GHz (regulatory and power-type rules).
- EHT is not on the 8852C. Nothing is left for EHT.
- Queueing TX frames during ADDBA instead of sending them unaggregated.
- TX A-MSDU.
- U-APSD.
- Probe requests with HT/VHT/HE elements.
- Reading LTR from config space (G4).
- Checking G3 against wpa_supplicant.
- Beacon statistics for LPS (from R9).
