# Realtek RTL8852CE Wi-Fi, stage R8: rate adaptation, DM tracking, power save

Stacked on R7 (PR #1170). Every value is from Linux rtw89 at 007722b8211f
(include/linux and include/net headers and net/wireless/util.c at the same
pin). Nothing here has run on the real chip.

## R8a: rate adaptation

New files:

- `src/ra.rs`: `Peer` (the AP as mac80211's `link_sta` describes it:
  legacy rates of the band, HT / VHT capabilities, HE PHY capabilities and
  RX MCS maps, width, RX streams), `Ctx`, `RaInfo`, `sta_update`,
  `RaInfo::assoc` / `update`, `payload` / `packet`, `mcs_ra_mask`,
  `he_ra_mask`, `ra_mask_rssi`, `ra_mask_recover`, `Peer::can_er` /
  `has_beamformer_cap`; the report: `is_report`, `parse_report` →
  `RaReport` (`Rate`, `RateBw`, bit rate, hardware rate, A-MSDU length,
  `max_agg_wait`), `bitrate_ht` / `_vht` / `_he`, `report_packet` (for the
  sim); `Ewma16` (`DECLARE_EWMA(rssi, 10, 16)`).
- `src/ra_regs.rs`: 78 constants under Linux's names (fw.h, phy.h,
  core.h), u64 masks included. `scripts/check_rtw_dm_regs.py` now also
  evaluates `GENMASK_ULL` / `BIT_ULL`, u64 constants, and enum members
  whose value is a `GENMASK(h, l)` (the old enum pattern stopped at the
  comma inside it): 1443 constants match.
- `tests/ra.rs`: 7 tests.

Changed:

- `src/join.rs`:
  - `StaInfo` gets `supp_rates`, `ht`, `vht`, `he_mcs`, `bandwidth` and
    `peer()`; `Bss` gets `he_er_su_disable`.
  - `Join` gets `chan_width`, `avg_rssi`, `er_cap`, `ra`, `ra_csi`,
    `ra_report`, `link_mode`; `ra_update(changed)`
    (`Operation::RaUpdate`), `update_sta`, `rx_rssi`.
  - The association runs `RaAssoc` right after the address CAM, then
    `ErCap` (Linux's order in `rtw89_core_sta_link_assoc`: CMAC table,
    join info, address CAM, `rtw89_phy_ra_assoc`, beamforming, then
    `er_cap` / `link_mode`, ..., general packet).
  - RA reports (OUTSRC / class RA / STS_RPT) for the AP's MAC id read in
    `advance`'s RX poll go to `ra_report`.
- `tests/join.rs`: the RA command in the association's command list; a
  new test for `ra_update`, `rx_rssi` and the report.

### What it does

- **Mask** (`rtw89_phy_ra_sta_update`): HE: the RX MCS map of the peer's
  width (160: 80+80 map when the peer's PHY cap 0 says 80+80), MCS 11 / 9
  / 7 per map value; VHT: MCS 9 (8 at 20 MHz) / 8 / 7; HT: the RX mask
  bytes at bits 12/24/36/48. Legacy: 2.4 GHz `supp_rates` as is (CCK mode
  if any of bits 0-3, OFDM if any of 4-11), 5/6 GHz `supp_rates << 4` and
  OFDM. With HT or above the mask keeps our `tx_nss` streams' rates plus
  the "sub" rates (OFDM 6M, CCK 1M/5.5M); OFDM-only keeps OFDM + sub-CCK.
  Unless CCK-only, the RSSI floor (`rtw89_phy_ra_mask_rssi` with
  `ratr_state` 0: levels 33/47/51/55/59/63/103 dB above -110, raw RSSI
  halved), then `rtw89_phy_ra_mask_recover`.
- **Fields**: width from the peer's RX width; SGI from VHT's 160/80 bits or
  HT's 40/20 bits; STBC / LDPC from HE (cap 2 bit 3, cap 1 bit 5), VHT or
  HT; DCM when HE cap 3 has any DCM RX constellation; `ss_num` =
  min(peer RX NSS, `tx_nss`) - 1; fixed GI/LTF on for HE: 4x + 0.8 µs on
  a 160 MHz channel with a peer doing SU/MU 4x + 0.8 (8852C only), else
  2x + 0.8; partial-bandwidth ER from HE cap 6; band.
- **CSI** (only `rtw89_phy_ra_assoc`, when the AP is a SU/MU beamformer by
  VHT or HE caps): W2 bit 31, band number = PHY 0, RA CSI rate on, MCS/SS
  index 5, mode by protocol (HT 1, VHT 2, HE 3), GI/LTF 4x 3.2, CSI width.
- **Association** (`rtw89_phy_ra_assoc`): initial level from `avg_rssi >> 1`
  (> 40: 1, > 20: 2, > 1: 3, else 0), "update all". ER is still off then:
  Linux sets `er_cap` after this command (`rtw89_sta_link_can_er`: HE BSS
  without ER_SU_DISABLE, and on the 8852C not for a peer with SU/MU but
  without ER-SU 4x + 0.8).
- **Update** (`rtw89_phy_ra_update_sta_link`, also the track work's
  `rtw89_phy_ra_update`): no CSI, `upd_mask` on SUPP_RATES_CHANGED,
  `upd_bw_nss_mask` on BW/NSS_CHANGED, the current `er_cap`.
- **Command**: OUTSRC (2) / RA (1) / MACIDCFG (0), no acks, 16 bytes
  (`struct rtw89_h2c_ra`, the 802.11ax layout); `giltf` stays 0 (Linux never
  sets it); bit 63 of the mask is dropped by the 31-bit high field.
- **Report** (`__rtw89_phy_c2h_ra_rpt_iter`, AX format): MAC id, rate
  (MCS/NSS 6:0), mode, GI/LTF, width. Legacy: rtw89's 12-rate table
  (outside: ignored). HT: MCS 4:0 (8852C firmware is not the old HT format,
  which is RTL8852A ≤ 0.13.29), SGI when GI/LTF ≠ 0. VHT / HE: MCS 3:0,
  NSS 6:4 + 1; HE GI 0.8 for 2x/1x 0.8, 1.6 for 2x/1x 1.6, else 3.2. Bit
  rate as cfg80211 computes it; hardware rate = mode << 7 | rate;
  fallback-legacy when MCS ≤ 2; A-MSDU length (< 55 Mbps or fallback: 1,
  < 180: 1200, < 400: 2600, < 700: 3500, else `max_amsdu_limit` 8000).

### Provenance

| Item | Linux source (007722b8211f) |
|---|---|
| RA info | phy.c `rtw89_phy_ra_sta_update`, `get_mcs_ra_mask`, `get_he_ra_mask`, `rtw89_phy_ra_mask_rssi`, `rtw89_phy_ra_mask_recover`, `rtw89_phy_ra_mask_cfg`, `rtw89_phy_ra_gi_ltf`, `rtw89_ra_mask_*_rates`; phy.h `RA_MASK_*`; core.h `struct rtw89_ra_info`, `enum rtw89_ra_mode`, `enum rtw89_ra_report_mode`, `enum rtw89_gi_ltf`, `rtw89_sta_has_beamformer_cap`, `rtw89_sta_link_has_su_mu_4xhe08`, `_er_su_4xhe08` |
| Assoc / update | phy.c `rtw89_phy_ra_assoc`, `rtw89_phy_ra_update_sta_link`, `rtw89_phy_ra_update`; mac80211.c `rtw89_ops_sta_rc_update`; core.c `rtw89_core_sta_link_assoc`, `rtw89_sta_link_can_er`, `rtw89_core_sta_link_add` (EWMA init), `rtw89_core_rx_process_phy_ppdu_iter` (`avg_rssi`) |
| Command | fw.c `rtw89_fw_h2c_ra`; fw.h `struct rtw89_h2c_ra`, `RTW89_H2C_RA_W*`, `H2C_CAT_OUTSRC`, `H2C_CL_OUTSRC_RA`, `H2C_FUNC_OUTSRC_RA_MACIDCFG` |
| Report | phy.c `__rtw89_phy_c2h_ra_rpt_iter`, `get_max_amsdu_len`, `get_max_agg_wait`, `rtw89_phy_c2h_handle`; fw.c `rtw89_fw_c2h_cmd_handle`; fw.h `struct rtw89_c2h_ra_rpt`, `RTW89_C2H_RA_RPT_*`, `RTW89_RA_RATE_MASK_*`; core.c `rtw89_bitrates`, `rtw89_legacy_rate_to_bitrate`; core.h `RTW89_HW_RATE_MASK_*`; rtw8852c.c `max_amsdu_limit`; fw.c `fw_feat_tbl` (OLD_HT_RA_FORMAT: 8852A only) |
| Bit rate | net/wireless/util.c `cfg80211_calculate_bitrate`, `_ht`, `_vht`, `_he` |
| Capability bits | include/linux/ieee80211-ht.h, -vht.h, -he.h; include/net/mac80211.h `IEEE80211_RC_*`, `enum ieee80211_sta_rx_bandwidth`; include/linux/average.h |

### Deviations

- **No user rate mask or rate pattern** (`set_bitrate_mask` is not
  implemented): `rtw89_phy_ra_mask_cfg` is all ones, the pattern off, the
  fixed GI/LTF the default rule.
- **A short RA report** (under 8 bytes after the header) is ignored; Linux
  reads the struct regardless.
- **One station**: the report is matched against the AP's MAC id only
  (Linux iterates every station). `max_agg_wait` and the A-MSDU length are
  computed (`RaReport`) but nothing applies them yet (mac80211's
  `ieee80211_sta_recalc_aggregates`).
- **`avg_rssi` is fed by the caller** (`Join::rx_rssi`) with the PPDU
  status's average RSSI, its MAC id and A1 match (since R8b `ppdu::PhyPpdu`
  carries `to_self` and `mac_id`; the caller still makes the call).

### Guesses

None for R8a.

## R8b: DM tracking

New files:

- `src/track.rs`: `Track` (the DM state kept between runs and the run in
  progress), `Inputs` (scanning, channel, `total_sta_assoc`, the AP's
  `avg_rssi`, the interface, `hal.cv`, `DpkTrack` from `dpk::DpkState`,
  thermal trims, `Lps`), `Step` / `Request`, `TrafficStats` with `EwmaTp`
  (`DECLARE_EWMA(tp, 10, 2)`), `tp_offload_packet`, `EnvState`, `DigState`,
  `CfoState`; pure helpers `bytes_to_mbps`, `traffic_level`,
  `ccx_ms_to_period_unit`, `edcca_threshold`, `rx_dck_channel`,
  `dig_ofdm_pd_low`, `dig_igi_offset`.
- `src/track_regs.rs`: 110 constants under Linux's names (reg.h, phy.h,
  core.h, txrx.h, fw.h). `scripts/check_rtw_dm_regs.py` now also reads C
  octal literals (`CFO_TRK_STOP_TH_1 (03 << 2)`) and enum members without a
  trailing comma (the last member, e.g. `RTW89_CCX_32_US = 3`): 1553
  constants match.
- `tests/track.rs`: 9 tests.

Changed:

- `src/ppdu.rs`: `PhyPpdu` gets `to_self`, `mac_id`, `rate` (from the
  report's descriptor), `hdr_2_en`, `sts_valid` (Linux's `phy_ppdu->valid`)
  and the IE01 preamble CFOs (`cfo_sum`, `cfo_cnt`); `parse` walks the PHY
  status IEs (`ie_len`). `valid` keeps its meaning (header parsed).
- `src/dm.rs`: `RfStep` and `THERMAL_READ` are `pub(crate)` (the track
  work reads the thermal meter the same way).
- `src/lib.rs`, `scripts/wifi_rtw_host_gate.sh`: `track`.

### How the service drives it

- Every 2 s: `track(now_ms, inputs)`, then `advance(m, dma, link, chip,
  now_us)` until `Step::Done`. `Step::Request(r)`: the caller does `r`
  and calls `pass()`:
  - `LeaveLps`: `rtw89_leave_lps` (R8c; nothing when not in LPS);
  - `RxDck { channel }`: the RX DCK re-run (see "What remains");
  - `RaUpdate`: `Join::ra_update(ra::RC_SUPP_RATES_CHANGED)` to its end;
  - `EnterLps`: `rtw89_enter_lps` (R8c).
- Every 100 ms: `ps_track(&inputs)` (no register access) may return
  `Request::EnterLps`.
- When `cfo_work_due(now_ms)`: `cfo_work(now_ms, inputs)`, then `advance`
  (one `Request::LeavePsMode`, then the CFO step).
- The data path feeds `on_tx_data`, `on_rx_data`, `on_trigger_frame`
  (unicast data frames, as `rtw89_traffic_stats_accu` counts them) and
  `on_ppdu` (each parsed PPDU status).
- `chip` is the `ChipState` shared with scan and join: DIG skips while
  `dig_paused`, and writes `bak_dig`.

### What it does (one run, in `rtw89_track_work`'s order)

1. **Traffic** (`rtw89_traffic_stats_track`): bytes >> 18 per 2 s
   (`* 10 >> 17` per 100 ms), `ewma_tp`, levels (at least 100 / 5 packets,
   then > 50 / 10 / 2 Mbps), average lengths, `rx_tf_periodic`. Device and
   interface statistics; the throughput offload for an infrastructure
   interface: MAC / FW_OFLD / OFLD_TP (0x20), done ack, w0 = MAC id 7:0,
   TX Mbps 17:8, RX Mbps 27:18. Then scanning ends the run.
2. **Leave LPS** (request). A changed traffic level counts a coex
   notification.
3. **Stat** (`rtw89_phy_stat_track`): both thermal meters
   (`rtw8852c_get_thermal`, trim corrected) into `ewma_thermal` (nonzero
   only), `last_thermal_max`; `rssi_min` = the AP's `avg_rssi` (255
   without a station); a change of more than 3 << 1 counts a coex
   notification.
4. **Environment monitor** (`__rtw89_phy_env_monitor_track`): IFS-CLM result
   when `R_IFSCNT` bit 16 says done: TX / EDCCA, CCA, FA (CCK 15:0, OFDM
   31:16), the four histograms, averages, CCA times, total, read in
   Linux's order; ratios and permils (`(r * score + period / 2) / period`,
   at most score - 1, 0 without a period); EDCCA-CLM when ready. Race
   released, level 1; on the first run the 1900 ms period: 32 * 1900 / 2097
   = 28 -> 32 µs unit (3), period 1900 * 250 >> 3 = 59375 into
   `R_IFS_COUNTER` 31:16 / 15:14; thresholds unchanged (the application
   stays BACKGROUND). Trigger: counter clear 0, measurement trigger 0,
   clear 1, trigger 1.
5. **DIG** (`__rtw89_phy_dig`): `igi_rssi` = `rssi_min >> 1` linked, 22
   not; nothing more while paused. On the first linked / unlinked run the
   band's parameters (2.4 GHz FA thresholds 22/44/66/88 linked, 5/6 GHz
   4/8/12/16 and forced gain code, 196/352/440/528 unlinked; dynamic PD
   on) and `igi_fa_rssi = igi_rssi`. Noise level from CCK + OFDM FA
   permil against the thresholds (-1..3), offset += level * 2 (0 at level
   -1 below 2), at most 25; `igi_min = max(igi_rssi - 10, 0)`, max = min(
   igi_min + 25, 0x5a), min = max(igi_min, 0xc), `igi_fa_rssi` clamped
   (or max). PD diag counter. No IGI writes (no `support_igi`). PD: under
   region 16 + 7 + width (0/3/6/9); OFDM bound `(clamp(min(rssi, igi), 8 +
   u, 70 + u) - u - 8) >> 1` and spatial reuse = enable into `R_SEG0R_PD`
   (`bak_dig`); CCK: limit enable, bound `max(min(rssi, igi) - u, -18) -
   110`. SDAGC follows PAGC (4 fields) when enabled and `igi_fa_rssi` >
   `igi_rssi`.
6. **RF calibration tracking** (`rtw8852c_rfk_track`):
   - DPK (`_dpk_track`), each path: TX AGC reads, KIP report select 0xf,
     the report reads; delta = (`ther_dpk` - average) / 2 when the DPK
     channel and the average are nonzero; with `R_DPK_WR` bit 29 clear,
     TX AGC nonzero and a CAV chip, `R_DPD_BND + path * 0x100 + kidx * 4`
     bits 26:18 = 0x78 - delta.
   - LCK (`rtw8852c_lck_track`): a path's average 8 or more from the LCK
     value: RR_CFGCH of A and B read, then on path A (no DBCC) RR_LCK_TRG
     bit 8 up, RR_CFGCH written back, bit 8 down; both values kept.
   - RX DCK (`rtw8852c_rx_dck_track`): not on 2.4 GHz, not scanning; a
     path 12 or more away: `Request::RxDck` with `_rx_dck_channel_calc`
     (5 GHz 36-64 -> 100, 100-144 -> +32 or +33 past 144, 149-177 -> -33;
     6 GHz > 125 -> -32 else +32). On `pass` the RX DCK values become the
     averages (as `_rx_dck` keeps them).
7. **RA update** (request) when a station is added.
8. **CFO** (`rtw89_phy_cfo_track`): NORMAL -> ENHANCE at TX >= 100 Mbps
   (the 250 ms work starts), back at <= 50; HOLD after 15 periods with
   UL-OFDMA (`rx_tf_periodic` > 300). While the work runs the track run
   skips the CFO step. The step (`rtw89_phy_cfo_dm`): no station -> one
   capacitance step toward the default; no packets or no new ones ->
   nothing; average CFO and `dcfo_avg = (sum << 12) / count`; divergence
   lock for 15 periods (stepping back), entered at the bounds (default
   ± 64, 1..127); adjust on (> 8) / off (<= 8), ±3 above 80, ±1 above 12;
   capacitance through XTAL SI (SC_XO, SC_XI, read both, SC_XI is the
   new value); `dcfo_avg ∓= 8 << 12` when it moved; DCFO compensation
   (linked, nonzero): `R_DCFO` 7:0 read, `cfo / 625 + sign * dcfo` into
   `R_DCFO_COMP_S0_V1` 13:0; statistics reset. The PPDU side
   (`rtw89_core_parse_phy_status_ie01`): IE01 of a frame to us at OFDM 6M
   or above, preamble CFO W1 31:20 sign-extended from bit 11 (the 8852C's
   `cfo_src_fd` is false), per MAC id below 64.
9. **EDCCA** (`rtw89_phy_edcca_thre_calc`): linked `max((rssi_min >> 1) -
   110 + 128 - 3, 66)`, else 249; written to `R_SEG0R_EDCCA_LVL` 7:0,
   15:8, 31:24 when it changed.
10. **LPS** (`rtw89_enter_lps_track`): LPS enabled, coex not holding it,
    not off-channel, the interface's 100 ms TX and RX levels below MID,
    `bcn_track_can_lps`: `Request::EnterLps`.

PHY status IE walk (`rtw89_core_rx_parse_phy_sts`): only for an IE page of
11 (CCK) or more; IEs start after the header (+8 with HDR_2_EN); lengths
from the 802.11ax table or the IE's own field (11:5, 8-byte units); a
length of 0 or past the end fails; with IE09 seen, a final 8 zero bytes
end it; IEs are read only for a frame to us or IE01.

### Provenance

| Item | Linux source (007722b8211f) |
|---|---|
| Track work | core.c `rtw89_track_work`, `rtw89_track_ps_work`, `rtw89_traffic_stats_track`, `rtw89_traffic_stats_calc`, `rtw89_get_traffic_level`, `rtw89_traffic_stats_accu`, `rtw89_stats_trigger_frame`, `rtw89_enter_lps_track`, `rtw89_core_bcn_track_can_lps`, `rtw89_core_proto_stats_can_lps`, `rtw89_core_rfk_track`; core.h `rtw89_bytes_to_mbps`, `DECLARE_EWMA(tp, 10, 2)`, `enum rtw89_tfc_lv`, `RTW89_TRACK_WORK_PERIOD`, `RTW89_TRACK_PS_WORK_PERIOD` |
| TP offload | fw.c `rtw89_fw_h2c_tp_offload`; fw.h `RTW89_H2C_OFLD_W0_*`, `H2C_FUNC_OFLD_TP` |
| Stat | phy.c `rtw89_phy_stat_track`, `rtw89_phy_stat_thermal_update`, `__rtw89_phy_stat_rssi_update_iter`, `rtw89_phy_thermal_protect(_vcore)`, `rtw89_phy_stat_update`; core.c (thermal_prot_th by DMI quirk); rtw8852c.c `rtw8852c_get_thermal` |
| Env monitor | phy.c `__rtw89_phy_env_monitor_track`, `rtw89_phy_ifs_clm_get_result`, `rtw89_phy_ifs_clm_get_utility`, `rtw89_phy_edcca_clm_get_result`, `rtw89_phy_ccx_get_report`, `rtw89_phy_ccx_ms_to_period_unit`, `rtw89_phy_ccx_racing_release`, `rtw89_phy_ccx_racing_ctrl`, `rtw89_phy_ifs_clm_set`, `rtw89_phy_ifs_clm_th_update_check`, `rtw89_phy_ccx_trigger`, `rtw89_phy_ccx_top_setting_init`, `rtw89_phy_ifs_clm_setting_init`, `rtw89_ccx_regs_ax`; reg.h `R_IFS_*`, `R_CLM_EDCCA_*`, `B_IFS_*` |
| DIG | phy.c `__rtw89_phy_dig`, `rtw89_phy_dig_update_rssi_info`, `rtw89_phy_dig_update_para`, `fa_th_*`, `rtw89_phy_cal_igi_fa_rssi`, `rtw89_phy_dig_igi_offset_by_env`, `IGI_OFFSET_MAX/MUL`, `IGI_RSSI_MIN`, `ABS_IGI_MIN`, `rtw89_phy_dig_diag`, `rtw89_phy_dig_config_igi`, `rtw89_phy_dig_dyn_pd_th`, `__rtw89_phy_dig_dyn_pd_th`, `rtw89_phy_dig_cal_under_region`, `rtw89_phy_dig_sdagc_follow_pagc_config`; rtw8852c.c `rtw8852c_dig_regs`; core.h `enum rtw89_dig_noisy_level` |
| RF tracking | rtw8852c.c `rtw8852c_rfk_track`; rtw8852c_rfk.c `_dpk_track`, `rtw8852c_lck_track`, `_lck`, `_lck_keep_thermal`, `RTW8852C_LCK_TH`, `rtw8852c_rx_dck_track`, `RTW8852C_RX_DCK_TH`, `_rx_dck_channel_calc`, `_rx_dck` (thermal kept) |
| CFO | phy.c `rtw89_phy_cfo_track`, `rtw89_phy_cfo_track_work`, `rtw89_phy_cfo_start_work`, `rtw89_phy_cfo_dm`, `rtw89_phy_cfo_reset`, `rtw89_phy_average_cfo_calc`, `rtw89_phy_cfo_crystal_cap_adjust`, `rtw89_phy_cfo_set_crystal_cap`, `rtw89_dcfo_comp`, `rtw89_phy_cfo_statistics_reset`, `rtw89_phy_cfo_parse`, `rtw89_phy_cfo_init`; core.c `rtw89_core_parse_phy_status_ie01`; rtw8852c.c `rtw8852c_dcfo_comp`, `dcfo_comp_sft`, `cfo_src_fd`, `cfo_hw_comp`; phy.h `CFO_*` |
| EDCCA | phy.c `rtw89_phy_edcca_track`, `rtw89_phy_edcca_thre_calc`, `rtw89_phy_edcca_get_thre_by_rssi`, `rtw89_phy_edcca_log` (debug only), `rtw89_phy_edcca_init` (`th_old` 0); rtw8852c.c `rtw8852c_edcca_regs` |
| IE walk | core.c `rtw89_core_rx_parse_phy_sts`, `rtw89_core_get_phy_status_ie_len`, `rtw89_core_process_phy_status_ie`, `rtw89_core_parse_phy_status_ie09`, `rtw89_core_update_phy_ppdu`, `rtw89_core_rx_process_ppdu_sts`; phy.c `rtw89_phy_gen_ax.physt_ie_len`; txrx.h `RTW89_PHY_STS_IEHDR_*`, `RTW89_PHY_STS_IE01_W1_PREMB_CFO` |

Constants local to .c files (not in the headers, so not checked by the
script) are in `track.rs` with their names: `fa_th_2g/5g/nolink`,
`igi_max_performance_mode`, `IGI_OFFSET_MAX` 25, `IGI_OFFSET_MUL` 2,
`IGI_RSSI_MIN` 10, `ABS_IGI_MIN` 0xc, `RTW89_DIAG_BB_PD_MAX_PERIOD` 5, the
1900 ms IFS-CLM time, `RTW8852C_LCK_TH` 8, `RTW8852C_RX_DCK_TH` 12,
`dcfo_comp_sft` 12, the initial `cfo_timer_ms` 2000, the DPK pwsf base 0x78
and mask 0x07FC0000. `enum rtw89_tfc_lv` is implicitly numbered (Rust enum).

### Deviations

- **One station, one interface, PHY 0, no MCC / MLO / DBCC.** With more
  than one station Linux averages CFO per station
  (`rtw89_phy_multi_sta_cfo_calc`); `track` uses the one-station average.
  `rtw89_chanctx_paused` is not an input (no channel contexts).
- **The per-interface protocol histogram** (TCP / UDP counts,
  `burst_active`) is not kept: only the 8852A reads it.
- **Coex notifications are counted** (`Report::btc_wl_sta`), not sent
  (coex is out of scope).
- **The thermal / CFO / LCK values come from the caller's state**:
  `Track::new` takes `dm::State` and `rfk::State`; the channel calibration
  path's RX DCK (`channel::SetChannel`) keeps its own thermal values, which
  the caller should copy into `Track::rx_dck_thermal` after a channel
  switch (Linux has one `rx_dck->thermal`), and the channel switch should
  take `Track::avg_thermal` as its thermal averages (Linux has one
  `phystat.avg_thermal`).
- **XTAL SI**: polled every 50 µs up to `power::XTAL_WAIT_US` as in `dm`; a
  read nobody answered gives 0, as Linux leaves its value.

### Guesses

None for R8b.

## Coex (BT) hooks on these paths, for the coex slice

- `rtw89_core_sta_link_assoc`: `rtw89_btc_ntfy_role_info(.., BTC_ROLE_MSTS_STA_CONN_END)`
  right after `er_cap` / `link_mode` (our `ErCap`), before the general packet.
- `rtw89_track_work`: `rtw89_btc_ntfy_wl_sta` when a traffic level changed
  (counted as `track::Report::btc_wl_sta`); the LPS gate reads
  `btc.btc_ctrl_lps` (`track::Lps::btc_ctrl_lps`, false without coex).
- `rtw89_track_ps_work`: the same `btc_ctrl_lps` gate.
- `rtw89_phy_stat_rssi_update`: `rtw89_btc_ntfy_wl_sta` when a station's
  RSSI level changed (counted with the above).
- `rtw8852c_rx_dck_track`: `rtw89_btc_ntfy_wl_rfk(.., BTC_WRFKT_RXDCK,
  BTC_WRFK_START)` before the re-run and `.., BTC_WRFK_STOP` after
  (`track::Request::RxDck` documents it; the caller runs the RX DCK).
- RA (`rtw89_phy_ra_assoc`, `rtw89_phy_ra_update`, the RA report): none.
- `rtw89_enter_lps` (`__rtw89_enter_lps_link`):
  `rtw89_btc_ntfy_radio_state(BTC_RFCTRL_FW_CTRL)` before the LPS
  parameters (`ps::Report::btc_radio_fw_ctrl`).
- `rtw89_leave_lps` (`__rtw89_leave_lps`):
  `rtw89_btc_ntfy_radio_state(BTC_RFCTRL_WL_ON)` after the leave check
  (`ps::Report::btc_radio_wl_on`).
- `rtw89_enter_ips` -> `rtw89_core_stop`:
  `rtw89_btc_ntfy_radio_state(BTC_RFCTRL_WL_OFF)` first, the btc notify
  works (EAPOL, ARP, DHCP, ICMP) cancelled, `rtw89_btc_ntfy_poweroff`
  before the flush (`ps::Report::btc_radio_wl_off`, `btc_poweroff`).
- `rtw89_leave_ips` -> `rtw89_core_start` (`ps::Request::CoreStart`):
  `rtw89_btc_ntfy_poweron` after the MAC init, `rtw89_btc_ntfy_init(BTC_MODE_NORMAL)`
  after the RF tables, `rtw89_btc_ntfy_radio_state(BTC_RFCTRL_WL_ON)` at the
  end; the power switch writes `MAC_AX_NOTIFY_TP_MAJOR` to the scoreboard
  (already in `power::RTL8852C_PCIE`), the power-off `MAC_AX_NOTIFY_PWR_MAJOR`
  (in `ps::POWER_OFF`).
- Coex itself calls into PS: `rtw89_set_coex_ctrl_lps` (from coex.c when
  `btc_ctrl_lps` turns on) runs `rtw89_leave_lps`; the btc ARP / DHCP /
  ICMP packet works run `rtw89_leave_ps_mode` (`ps::Op::LeavePsMode`).

## R8c: power save

New files:

- `src/ps.rs`: `Ps` (the PS flags LEISURE_PS, LOW_POWER_MODE,
  INACTIVE_PS, POWERON; `rpwm_seq_num`, `cpwm_seq_num`, the shared
  `c2h_counter`, `ps_hang_cnt`), `Op` (EnterLps, LeaveLps, LeavePsMode,
  EnterIps, LeaveIps), `Step` / `Request`, `Report`; `Features::rtl8852c`
  (NO_DEEP_PS <= 0.27.33.0, LPS_DACK_BY_C2H_REG >= 0.27.128.0,
  BEACON_TRACKING >= 0.27.129.1) and `ps_mode` (rtw89_update_ps_mode);
  `PsMode` with `req_pwr_state` and `with_hci`; `lps_parm_packet`,
  `pwr_lvl_packet`, `bcn_to_val`; `rpwm_request`, `check_cpwm`;
  `intr_masks`, `INTR_REGS`; `POWER_OFF`, `HCI_DEINIT_DMA`, `ltr_off`.
- `src/ps_regs.rs`: 130 constants under Linux's names (reg.h, pci.h, mac.h,
  core.h, fw.h), all checked: 1683 constants match.
- `tests/ps.rs`: 15 tests.

Changed:

- `src/pcie.rs`: `TX_IDX_LOW_POWER` / `RX_IDX_LOW_POWER`
  (rtw8852c_bd_idx_addr_low_power: ACH0-3 -> HSK_0-3, CH8 -> HSK_4, CH12 ->
  HSK_5, the others 0; RXQ -> HSK_6, RPQ -> HSK_7), `tx_idx_reg` /
  `rx_idx_reg`; `FwCmdRing` and `RxRing` get `low_power` (Linux moves
  `bd_ring.addr.idx`), used for every index read and write.
- `src/tx.rs`: `Tx::low_power` and `Tx::set_low_power` (the TX channels and
  the release queue's ring); `src/rx.rs`: the RX / release queue index
  writes follow the ring's flag; `src/boot.rs`: the ring literal.
- `tests/sim/mod.rs`: `PsSim` (RPWM answered at once through R_AX_LDM for
  deep states and R_AX_PCIE_CRPWM otherwise, R_AX_RPWM follows the
  request; LPS parameter commands logged; the PS_LEAVE_ACK register
  answer), R_AX_DRV_FW_HSK_0-7 aliasing the index registers they stand
  for, OFFMAC completing at once.
- `src/lib.rs`, `scripts/check_rtw_dm_regs.py`,
  `scripts/wifi_rtw_host_gate.sh`: `ps`, `ps_regs`.

### How the service drives it

`Ps::new(features, ltr_enabled, phycap.c2h_counter)` once the chip is
started. `begin(op)` then `advance(m, dma, link, now_us)` until `Done`;
each `Step::Request` is done by the caller, then `pass()`:

- `PauseTx` / `ResumeTx { poll_rx }`: `hci.paused` around the change (stop
  queueing, then kick what was written and, leaving, poll RX now).
- `SwitchTxRings { low_power }`: `Tx::set_low_power` (`Ps` switches the
  `Link`'s firmware-command and RX rings itself).
- `DmReinit`: `Track::dm_reinit`. `SerAssert`: SER with MAC_AX_ERR_ASSERTION.
- IPS: `VifDeinit`, `StopCore` (stop the track / track-PS / CFO works),
  `FlushTx`, `ResetRings` (drop the `Link` / `Tx` software state); leaving:
  `CoreStart` (`PowerOn`, `Boot`, `Start` again), `SetChannel`, `VifInit`.

`track::Request::EnterLps` / `LeaveLps` / `LeavePsMode` map to
`Op::EnterLps` / `LeaveLps` / `LeavePsMode`. mac80211-style callers run
`LeavePsMode` before register work (rtw89 does it in most ops), and
`LeaveLps` before a scan, a channel switch or a disassociation.

### What it does

LPS enter (`rtw89_enter_lps`), only when LEISURE_PS was clear:

1. coex FW_CTRL (counted); LPS parameters: MAC ID, LEGACY (1), last RPWM
   PS (0), RLBM / smart PS / awake interval 1, U-APSD off; MAC / PS (2) /
   LPS_PARM (0), done ack only for ACTIVE and only without
   LPS_DACK_BY_C2H_REG; no receive ack (forced on every fourth number).
2. With BEACON_TRACKING: the power level, MAC / PS / POWER_LEVEL (7), no
   acks: MAC ID, `clamp_t(u8, bcn_timeout, 4, 64)`, PS / TRX level 0,
   DTIM timeout 7.
3. RF PS info and LPS channel / ML info: 802.11be only, nothing.
4. Unless the PS mode is NONE or a P2P client: LOW_POWER_MODE set, the
   power mode change (enter).

Power mode change (`rtw89_ps_power_mode_change_with_hci` for CLK / PWR
gated, which the 8852C uses; else only the MAC part):

1. `PauseTx`; HCI pause: R_AX_PCIE_HIMR00_V1 = 0.
2. `rtw89_mac_power_mode_change`: up to RPWM_TRY_CNT (3) tries of: RPWM
   request (from R_AX_RPWM: toggle flipped, state 6 entering / 0 leaving,
   `rpwm_seq_num + 1 & 3` in 13:12, ack bit 14 below CLK_GATED) written as
   16 bits to R_AX_PCIE_HRPWM_V1; then `rtw89_mac_check_cpwm_state` polled
   every 10 us (enter) / 150 us (leave) for 15 ms (1501 / 101 reads):
   deep state wanted <=> R_AX_LDM bit 31; for a non-deep state the
   R_AX_PCIE_CRPWM response number (9:8) must be the RPWM number, then
   `cpwm_seq_num` moves on and must be 13:12, and 2:0 the state. After
   the third failed try `SerAssert` and the change goes on.
3. HCI switch: the masks (`intr_masks(true)`: HS1/HS0 indications, halt
   C2H + WDT, no DMA, GPIO18; or the defaults) and the BD index registers
   (`Link` rings, then `SwitchTxRings`).
4. HCI resume: R_AX_PCIE_HIMR00_V1, R_AX_HIMR0, R_AX_HAXI_HIMR00,
   R_AX_HIMR1 in that order; `ResumeTx { poll_rx: leaving }`.

LPS leave (`rtw89_leave_lps`), only when LEISURE_PS was set: the power
mode change (leave) if LOW_POWER_MODE was set; `DmReinit`; for a station:
LPS parameters ACTIVE (0) / last RPWM ACTIVE (6); with
LPS_DACK_BY_C2H_REG the C2H register answer (ready byte polled every 1 us
for 5 ms, 4997 reads; the four data registers, ready byte cleared, the
C2H counter nibble of R_AX_UDM1 + 1 bumped; MAC ID 31:16 of word 0 and
return code 7:0 of word 1 checked); then R_AX_PPWRBIT_SETTING &
`0xE << 4 * mac_id` polled every 1 ms for 50 ms (51 reads); each failure
bumps `ps_hang_cnt` and at RTW89_PS_HANG_MAX_CNT (3) asks `SerAssert`,
each success clears it; coex WL_ON (counted). Digital power compensation
and the TRX protect command: not on the 8852C.

`LeavePsMode` (`rtw89_leave_ps_mode`): the power mode change (leave) if
LOW_POWER_MODE was set; LEISURE_PS stays.

IPS enter (`rtw89_enter_ips`): INACTIVE_PS set; if powered:
`VifDeinit`, then `rtw89_core_stop`: coex WL_OFF, `StopCore`, coex power
off, `FlushTx`, HCI stop (R_AX_PCIE_HIMR00_V1 = 0), HCI deinit
(BIT_WAKE_CTRL cleared in R_AX_HCI_OPT_CTRL; `rtw89_pci_ltr_set_v1(false)`
when LTR is enabled: dead-register check, R_AX_LTR_DEC_CTRL with no
enables, driver index IDLE (3) and REQ_DRV, 500 us spacing, idle timer
3.2 ms, RX thresholds 0x28, the two latencies; STOP_AXI_MST set, TX/RX
HCI off; every TX / RX index cleared), the power-off (leave the
low-power mode first if set; rtw8852c_pwr_off_func: eight XTAL SI writes,
EN_WLON, AFC_AFEDIG off, BB reset, BB1 off, RFC pad, SHDN, PTA pad, GND
SHDN, APFM_OFFMAC and its 20 ms wait (1 ms polls), SW_LPS_OPTION, A-die
xtal, PWM frequency, ZCDC 3, APFM_SWLPS; the scoreboard byte
MAC_AX_NOTIFY_PWR_MAJOR), POWERON cleared, `ResetRings`.

IPS leave (`rtw89_leave_ips`): if not powered: `CoreStart`, then (as the
firmware download does) `rpwm_seq_num` / `cpwm_seq_num` 3 and the C2H
counter 0, `SetChannel`, `VifInit`, INACTIVE_PS cleared.

### Provenance

ps.c (`rtw89_enter_lps`, `rtw89_leave_lps`, `__rtw89_enter_lps_link`,
`__rtw89_leave_lps`, `rtw89_fw_receive_lps_h2c_check`,
`rtw89_fw_leave_lps_check`, `__rtw89_enter_ps_mode`,
`__rtw89_leave_ps_mode`, `rtw89_ps_power_mode_change[_with_hci]`,
`rtw89_enter_ips`, `rtw89_leave_ips`, `rtw89_set_coex_ctrl_lps`), ps.h,
mac.c (`rtw89_mac_send_rpwm`, `rtw89_mac_check_cpwm_state`,
`rtw89_mac_power_mode_change`, `rtw89_mac_get_req_pwr_state`,
`rtw89_mac_power_switch`, `rtw89_mac_pwr_off`, `rtw89_mac_update_scoreboard`,
`ps_status`), mac.h (`rtw89_mac_set_vcore_reset`), fw.c
(`rtw89_fw_h2c_lps_parm`, `rtw89_fw_h2c_pwr_lvl`, `rtw89_fw_h2c_rf_ps_info`,
`rtw89_fw_h2c_lps_ch_info`, `rtw89_fw_h2c_lps_ml_cmn_info[_v1]`,
`rtw89_fw_read_c2h_reg`, `rtw89_fw_msg_reg`, the download's counter
resets, `fw_feat_tbl`), fw.h (`SET_LPS_PARM_*`, `struct rtw89_h2c_pwr_lvl`,
`rtw89_fw_h2c_lps_ch_ml_info_routing`), core.c (`rtw89_update_ps_mode`,
`rtw89_core_start`, `rtw89_core_stop`, `rtw89_enter_lps_track`), pci.c
(`rtw89_pci_ops_pause`, `rtw89_pci_ops_switch_mode`,
`rtw89_pci_switch_bd_idx_addr`, `rtw89_pci_enable_intr_v1`,
`rtw89_pci_disable_intr_v1`, `rtw89_pci_low_power_intr_mask_v1`,
`rtw89_pci_ops_stop`, `rtw89_pci_ops_deinit`, `rtw89_pci_power_wake_ax`,
`rtw89_pci_ltr_set_v1`, `rtw89_pci_ctrl_dma_all`,
`rtw89_pci_clr_idx_all_ax`, `rtw89_pci_ops_reset`), pci.h
(`rtw89_chip_config_intr_mask`), rtw8852ce.c (`rpwm_addr`, `cpwm_addr`,
`rtw8852c_bd_idx_addr_low_power`, `init_cfg_reg`, `dma_io_stop`,
`rxbd_rwptr_clr_reg`, `txbd_rwptr_clr2_reg`, `ltr_set`), rtw8852c.c
(`rtw8852c_pwr_off_func`, `ps_mode_supported`, `low_power_hci_modes`,
`btc_sb`, `c2h_counter_reg`), mac80211.c (`rtw89_ops_config`'s IPS calls).

fw.c / ps.c-local constants (not in a header, so not in the check script)
are in `ps.rs` with their names: `H2C_LPS_PARM_LEN` 8, the power level
`RTW89_BCN_TO_VAL_MIN` 4 / `_MAX` 64 and `RTW89_DTIM_TO_VAL_MIN` 7, the
CPWM delays 10 / 150 us and timeout 15000 us, the leave-ack timeout 5000 us,
`pwr_en_bit` 0xE and the leave check's 1000 / 50000 us, the OFFMAC wait
1000 / 20000 us; the LTR RX threshold 0x28 and the latencies come from
`start_regs` (R7, same pci.c literals).

### Deviations

- **One interface, one link, PHY 0.** Linux loops over interfaces and
  links; `Op` carries the station's MAC ID. Beacon tracking's
  `bcn_timeout` is an input (Linux's `rtw89_core_bcn_track` is not
  implemented, so `track::Lps::bcn_track_can_lps` is the caller's too).
- **HCI pause/resume are caller requests**: Linux also stops the
  interrupt thread (`synchronize_irq`, NAPI) there; the service has no
  interrupt handler yet, it polls.
- **The low-power interrupt path** (`rtw89_pci_low_power_interrupt_handler`:
  RPQ then RXQ polled straight from the interrupt) is the caller's normal
  polling; nothing changes in the RX code but the index registers.
- **SER is a request**: `SerAssert` is only reported; no SER is
  implemented in the crate.
- **IPS**: `rtw89_mac_set_vcore_reset` is a no-op because
  `thermal_prot_vlv` is never raised (no thermal protection, as in R8b);
  `rtw89_tas_fw_timer_enable` is not called (no TAS); the unplugged
  power-off path is not modelled; `disabled_dm_bitmap` has no
  INACTIVE_PS bit. As in Linux, the power-off stops at its first failing
  XTAL SI write or OFFMAC timeout and leaves POWERON set, and the core stop
  still resets the rings (`Report::power_off_failed` names the step).
- **`ps_mode` follows the firmware only**: the `disable_ps_mode` module
  parameter is false.
- **The WOWLAN flag** (power change without the HCI part under WoWLAN) is
  not modelled; WoWLAN is not implemented.

### Guesses

None for R8c. (The read counts of `read_poll_timeout_atomic` use the
crate's `rfk::poll_tries`, which follows the pinned `poll_timeout_us_atomic`
as earlier stages established.)

## What remains

- RX DCK re-run for `track::Request::RxDck` (the caller has to run
  `_rx_dck` with TX stopped; `channel`'s RX DCK is the starting point).
- Beacon tracking (`rtw89_core_bcn_track`): `bcn_track_can_lps` and
  `bcn_timeout` are caller inputs; `rtw89_core_bcn_track` itself is not
  implemented.
- Multi-station CFO (`rtw89_phy_multi_sta_cfo_calc`) and anything with
  more than one interface / link (MCC, MLO, DBCC).
- Coex (BT): every hook listed above.
- SER (`SerAssert` is only reported), WoWLAN, TAS, thermal protection
  (vcore).
- `rtw89_mac_notify_wake` (RPWM with the wake notification; used by
  WoWLAN / SER paths): `ps::rpwm_request(.., true)` builds the word but no
  `Op` sends it.
- Wiring into sexnet: driving `Ps` from the track requests, mac80211-style
  `LeavePsMode` before register work, IPS on idle.
