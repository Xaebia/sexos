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
  status's average RSSI, its MAC id and A1 match (the PPDU parse does not
  carry those to `Join` by itself).

### Guesses

None for R8a.

## Coex (BT) hooks on these paths, for the coex slice

- `rtw89_core_sta_link_assoc`: `rtw89_btc_ntfy_role_info(.., BTC_ROLE_MSTS_STA_CONN_END)`
  right after `er_cap` / `link_mode` (our `ErCap`), before the general packet.
