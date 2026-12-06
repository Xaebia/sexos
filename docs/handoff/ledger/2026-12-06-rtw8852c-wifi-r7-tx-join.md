# Realtek RTL8852CE Wi-Fi, stage R7: TX path and station join

Stacked on R6c–R6e (PR #1160). Every value is from Linux rtw89 at
007722b8211f (the net/ and include/ files at the same pin). Nothing here
has run on the real chip.

## R7a: TX path

`crates/sex-wifi-rtw` now sends 802.11 frames over the data and
management TX rings the way Linux rtw89 does on PCIe:

- `rtw89_core_tx_write` → `rtw89_core_tx_update_desc_info`: the descriptor
  fields from the frame's header, the interface / peer and mac80211's
  flags (`tx::desc_info`);
- `rtw89_pci_tx_write` → `rtw89_pci_txbd_submit` → `rtw89_pci_txwd_submit`:
  a WD page with the WD body / info (`rtw89_core_fill_txdesc_v1`), the WP
  info and the address info v1 (`rtw89_pci_fill_txaddr_info_v1`), one BD
  pointing at it (`Tx::write`);
- `rtw89_pci_ops_tx_kick_off` (`Tx::kick_off`; `Tx::submit` does all
  three);
- `rtw89_pci_poll_rpq_dma` → `rtw89_pci_release_rpp` →
  `rtw89_pci_release_txwd_skb` / `rtw89_pci_reclaim_txbd`: release
  reports complete frames and recycle the pages (`Tx::poll_release`);
- `__rtw89_pci_check_and_reclaim_tx_resource` (`Tx::resources`).

No allocation: the caller owns the frame buffers in the leased DMA region
and gets each back by the `cookie` it gave (`Completion`). The WD pages
(12 rings × 512 × 128 bytes = 768 KiB) live in the same region after
`Layout::bytes` (`WdLayout`), so `Layout` is unchanged.

New files:

- `src/tx.rs`: `DescInfo`, `fill_txdesc_v1`, `fill_txaddr_info_v1`,
  `hdrlen` / `is_mgmt` / `is_any_nullfunc`, `qsel_of_tid`,
  `tid_indicate`, `qsel_mgmt`, `ch_dma`, `lowest_rate`, `first_rate`,
  `Cipher`, `TxPeer` / `TxSta` / `TxKey` / `TxMeta`, `desc_info`,
  `WdLayout`, `TxBuf`, `Completion`, `Submitted`, `TxStats`, `Tx`.
- `src/tx_regs.rs`: 123 constants under Linux's names (txrx.h, pci.h,
  core.h, reg.h). `scripts/check_rtw_dm_regs.py` checks it: 1277
  constants match.
- `tests/tx.rs`: 13 tests.

Changed:

- `src/rx.rs`: `ReleaseQueue::poll_with` hands the visitor the register
  access too (releasing a page can read the TX ring index); `poll` uses it.
- `src/lib.rs`: the two modules.
- `tests/sim/mod.rs`: `TxSim` / `SentFrame`: a host index write on ACH0-7
  or CH8-11 makes the chip take every BD (unless held, or the channel's
  STOP bit is set), check the WD page (channel, WP valid bit, BD length,
  "last" flag, packet size against the address infos), gather the frame,
  and send release reports on RPQ (or hold them for the test).
- `scripts/check_rtw_dm_regs.py`, `scripts/wifi_rtw_host_gate.sh`: the new
  file, comment and FAIL message.

### What it does

- **Management and null frames** (`rtw89_core_tx_update_mgmt_info`):
  B0_MGMT on CH8 (B0_HI on CH9 with SEND_AFTER_DTIM, the interface's
  port then), fixed rate with no fallback: the band's lowest (CCK 1M on
  2.4 GHz, OFDM 6M on 5/6 GHz, with NO_CCK or P2P), plus the first basic
  rate once the AP is a station (`rtw89_core_get_mgmt_rate`). A hardware
  key encrypts them too (`hw_mgmt_tx_encrypt`).
- **Data** (`rtw89_core_tx_update_data_info`): qsel by TID, channel by
  qsel (`rtw89_core_get_qsel`, the 8852C `get_ch_dma` table), TID
  indicate for TIDs 2/3/5/7, STBC / LDPC / ER from the station, retry
  floor = lowest + first supported rate, A-MPDU (`agg_num` or
  4 << factor, minus 1; density), EAPOL breaks aggregation (`bk`), the
  header length in 2-byte units.
- **Keys** (`rtw89_core_tx_update_sec_key`, `hw_sec_hdr`): WEP, TKIP,
  CCMP(-256), GCMP(-256) get key type / id / CAM entry, force key, and the
  PN in body words 4/5 with WP offset 1 (the chip inserts the 8-byte
  security header). BIP and others: no key (Linux warns).
- **WD page**: body (32 bytes), info (24) when enabled, WP info
  (seq | BIT 15), address infos of at most 2044 bytes each (high-address
  selector = bus bits 35:32, "last" on the final one, at most ten). BD:
  page length, LS, bus bits 39:32 in DMA_HI.
- **Recycle**: pages on a FIFO free list and a busy list. A BD the chip
  moved past takes its page off the busy list; a release report completes
  the frame; whichever comes second puts the page back on the free list.
  A report before the BD is passed reclaims first and counts "not idle".
- **Resources**: with no BD or no page left, read RPQ first and reclaim
  the BD ring.

### Provenance

| Item | Linux source (007722b8211f) |
|---|---|
| Descriptor fields | core.c `rtw89_core_tx_update_desc_info`, `_mgmt_info`, `_data_info`, `_ampdu_info`, `_sec_key`, `_llc_hdr`, `rtw89_core_get_mgmt_rate`, `_get_data_rate`, `rtw89_core_tx_get_mac_id`; core.h `rtw89_core_get_qsel`, `_tid_indicate`, `rtw89_core_get_qsel_mgmt`, `RTW89_MGMT_HW_*`, `RTW89_TX_QSEL_*`, `RTW89_HW_RATE_*` |
| WD body / info | core.c `rtw89_core_fill_txdesc_v1`, `rtw89_build_txwd_body*_v1`, `_info*`; txrx.h `RTW89_TXWD_BODY*`, `RTW89_TXWD_INFO*` |
| Channel map | rtw8852c.c `rtw8852c_chip_ops.get_ch_dma[RTW89_HCI_TYPE_PCIE]` = core.c `rtw89_core_get_ch_dma` |
| WD page, addr info, BD | pci.c `rtw89_pci_txwd_submit`, `rtw89_pci_fill_txaddr_info_v1`, `rtw89_pci_txbd_submit`, `rtw89_pci_tx_write`, `rtw89_pci_get_avail_txbd_num`, `rtw89_pci_tx_bd_ring_update`; pci.h `RTW89_PCI_TXWD_*`, `RTW89_PCI_TXBD_*`, `RTW89_PCI_TXWP_VALID`, `B_PCIADDR_*_V1_MASK`, `RTW89_TXADDR_INFO_NR_V1`, `TXADDR_INFO_LENTHG_V1_MAX` |
| Kick | pci.c `rtw89_pci_ops_tx_kick_off`, `__rtw89_pci_tx_kick_off` |
| Release | pci.c `rtw89_pci_release_tx`, `_release_rpp`, `_release_txwd_skb`, `_reclaim_txbd`, `_tx_status`, `rtw89_pci_parse_rpp`; core.h `RTW89_TX_DONE` … `RTW89_TX_MACID_DROP` |
| Resources | pci.c `__rtw89_pci_check_and_reclaim_tx_resource` |
| Cipher suites, header length | include/linux/ieee80211.h `WLAN_CIPHER_SUITE_*`; net/wireless/util.c `ieee80211_hdrlen` |

### Deviations

- **No HE HT-control insertion.** Linux inserts the BSR A-control field
  only with 4 bytes of headroom; frames here have none, so `a_ctrl_bsr`
  and the following `bk` toggle never happen.
- **Whole page written.** Linux leaves body words 4/5/6 and info word 5 of
  a reused page as they were; we write the page from zero each time.
- **Frames shorter than 24 bytes** are refused (`TxError::Length`); Linux
  reads the header regardless.
- **Report checks.** Besides Linux's `seq < 512`, a page beyond the
  planned page count is refused too (`stats.bad_report`), for
  `WdLayout::plan` with fewer pages.
- **The caller picks the PN** (`TxKey::pn`: the already incremented
  value) and checks that the key's CAM entry exists (Linux warns "sec cam
  entry is empty" and sends unkeyed).
- **No pending-frame release on stop** (`rtw89_pci_release_pending_txwd_skb`
  on power-off) yet: the caller drops its buffers when it stops the chip.

### Guesses

None for R7a.

### Skips

- TX report (`tx_rpt_enabled`, `report`/`sn` stay 0: Linux enables it only
  on USB/SDIO here), MLO / `sw_mld` effects, injected frames
  (`rtw89_core_tx_update_injection`), the H2C path for frames, low-power
  (`rtwpci->low_power`) handling, interrupt mitigation.

## R7b: station join

`crates/sex-wifi-rtw` now runs what Linux rtw89 does for a station's
connection on the 8852C, one mac80211 call at a time (`join::Join`):

| mac80211 call | Linux | `Join` | Commands (in order) |
|---|---|---|---|
| BSS_CHANGED_BSSID | `rtw89_ops_link_info_changed` → `rtw89_cam_bssid_changed`, `rtw89_fw_h2c_cam` | `bssid_changed` | address CAM |
| sta NOTEXIST→NONE | `rtw89_core_sta_link_add` (station) | `sta_add` | none; `Step::RfkChannel`, DIG paused |
| BSS_CHANGED_ASSOC | `rtw89_station_mode_sta_assoc` → `rtw89_vif_type_mapping(true)`, `rtw89_core_sta_link_assoc`; `total_sta_assoc++`; `__rtw89_ops_bss_assoc` → `rtw89_mac_port_update` | `sta_assoc` | CMAC table, join info, address CAM, 3 × packet offload add (each waited), general packet, beacon filter; DIG resumed; port registers |
| sta ASSOC→AUTH | `rtw89_core_sta_link_disassoc`; `total_sta_assoc--` | `sta_disassoc` | beacon filter off |
| sta AUTH→NONE | `rtw89_core_sta_link_disconnect` | `sta_disconnect` | 3 × packet offload delete (waited), CMAC table, join info, address CAM |
| sta NONE→NOTEXIST | `rtw89_core_sta_link_remove` (station) | `sta_remove` | none |
| SET_KEY | `rtw89_cam_sec_key_add` → `_install`, `rtw89_cam_send_sec_key_cmd`, `__rtw89_cam_attach_sec_cam` | `key_add` | security CAM (×2 for 256-bit), DMAC key fields, address CAM |
| DISABLE_KEY | `rtw89_cam_sec_key_del` → `__rtw89_cam_detach_sec_cam` | `key_del` | DMAC key fields, address CAM |

New files:

- `src/join.rs`: the builders `sec_cam_packet`, `dctl_sec_cam_packet`,
  `addr_cam_packet` (with `CamPeer`: peer address, MAC id, AID, keys,
  5-byte BSSID mask), `assoc_cmac_tbl_packet`, `he_pkt_padding`,
  `general_pkt_packet`, `bcn_fltr_packet`, `pspoll_template`,
  `nullfunc_template`, `port_update_op`; the key rules `hw_key_type`,
  `AddrCamSec::slot_for`, `SecCam::alloc` / `free`; `FwFeatures::rtl8852c`;
  the stepper `Join` with `Bss`, `StaInfo`, `Step`, `Outcome`, `Error`,
  `KeyError`, `Report`.
- `src/join_regs.rs`: 88 constants under Linux's names (fw.h, cam.h,
  core.h). The check now covers 1365 constants.
- `tests/join.rs`: 13 tests.

Changed:

- `src/scan.rs`: `ChipState::dig_ctrl` (moved from `HwScan`, same
  behaviour), `acquire_id` / `release_id` usable by `join`.
- `src/lib.rs`, `scripts/check_rtw_dm_regs.py`,
  `scripts/wifi_rtw_host_gate.sh`: the new files.

### What it does

- **Address CAM** (`rtw89_cam_fill_addr_cam_info`,
  `_fill_bssid_cam_info`): with the station, the peer is the AP's address
  and the MAC id the station's (the interface's, in station mode); the
  AID only for "infrastructure"; the key slots (mode, key ids, valid map,
  entries); BSSID CAM with the BSS colour, 5-byte mask for a
  non-transmitted BSSID.
- **CMAC table** (`rtw89_fw_h2c_assoc_cmac_tbl`): RTS/data fallback off,
  RTS retry floor (CCK 1M on 2.4 GHz, else OFDM 6M), count limits off,
  ULDL 1, port, the nominal packet padding of 20/40/80/160 MHz from the
  AP's HE PPE thresholds (`__get_sta_he_pkt_padding`, NSS = min(AP RX,
  our TX) − 1), BSR format = HE.
- **Templates** (`rtw89_fw_h2c_add_general_pkt`, mac80211
  `ieee80211_pspoll_get`, `ieee80211_nullfunc_get`): PS-Poll (AID with
  bits 15/14), null to the DS, QoS null (TID 7) when the AP does WME.
  Each add is waited for (100 ms); a failed one is deleted, its id
  released, and tried once more (`rtw89_fw_h2c_add_pkt_offload`); a
  second failure leaves the id 0xff. On disconnect each listed id is
  deleted and waited for; a delete that fails keeps its id in use
  (`rtw89_fw_release_general_pkt_list_vif`).
- **Beacon filter** (`rtw89_fw_h2c_set_bcn_fltr_cfg`): only with the
  BEACON_FILTER firmware feature and an "infrastructure" interface;
  monitoring bits = connect, mode 0, loss count 60 (15 without
  BEACON_LOSS_COUNT_V1), mac80211's CQM threshold / hysteresis or −70 dBm
  / 4, threshold sent + 110.
- **Port** (`rtw89_mac_port_update` for "infrastructure"): if the port is
  running, wait beacon interval + 1 ms, port off, TSF reset, beacon
  counter 0; then reports off, net type, beacon protection on, BSSID
  filter on, TSF update on, beacon TX off, beacon interval, high queue
  window 0, DTIM update bits + DTIM period, hiq drop off, setup 2 / hold
  200 / mask 0, TBTT early 5 / aggregation 1, BSS colour, MBSSID off, port
  on, 20 µs, beacon early 160, beacon AID = BSSID index of a
  non-transmitted BSS.
- **DIG** (`rtw89_phy_dig_suspend` / `_resume(false)`): PD lower bound 0
  and spatial reuse off when paused; on resume the bound 0 and spatial
  reuse = "a station was associated" before this one is counted.
- **Keys**: cipher → hardware type (WEP40 1, WEP104 2, TKIP 3, CCMP 6,
  CCMP-256 7 and GCMP-256 9 on two entries, GCMP 8, AES-CMAC → BIP-CCMP
  10; others are mac80211's); > 32 bytes refused; first free security CAM
  entry (two free neighbours below 127 for 256-bit keys); WEP switches the
  address CAM to "all unicast"; slots: pairwise 0–1, group 2–4, BIP 5–6
  ("normal"), all 0–6 ("all unicast"), 4-group rules too. No slot: the
  entries go back (after their security CAM command, as in Linux), outcome
  `KeyNoSlot`. Delete: every slot pointing at the entry cleared, DMAC key
  fields and address CAM sent, entries freed.

### Provenance

| Item | Linux source (007722b8211f) |
|---|---|
| mac80211 order | mac80211.c `rtw89_ops_link_info_changed`, `rtw89_ops_vif_cfg_changed`, `rtw89_station_mode_sta_assoc`, `__rtw89_ops_sta_assoc`, `__rtw89_ops_sta_disassoc`, `__rtw89_ops_bss_assoc`, `__rtw89_ops_bss_link_assoc`, `rtw89_ops_set_key` |
| Station steps | core.c `rtw89_core_sta_link_add`, `_assoc`, `_disassoc`, `_disconnect`, `_remove`, `rtw89_vif_type_mapping` |
| Address / BSSID CAM | cam.c `rtw89_cam_fill_addr_cam_info`, `rtw89_cam_fill_bssid_cam_info`, `rtw89_cam_bssid_changed`; core.h `rtw89_get_addr_cam_of`, `rtw89_get_bssid_cam_of`; fw.c `rtw89_fw_h2c_cam`; cam.h `ADDR_CAM_W*`, `RTW89_BSSID_MATCH_*` |
| Security CAM, slots, keys | cam.c `rtw89_cam_get_sec_key_cmd`, `_send_sec_key_cmd`, `_get_avail_sec_cam`, `_get_addr_cam_key_idx`, `__rtw89_cam_attach_sec_cam`, `__rtw89_cam_detach_sec_cam`, `rtw89_cam_sec_key_install`, `_add`, `_del`; fw.h `RTW89_SET_FWCMD_SEC_*`, `H2C_SEC_CAM_LEN`; cam.h `RTW89_SEC_CAM_LEN`; core.h `RTW89_SEC_CAM_IN_ADDR_CAM`, `RTW89_ADDR_CAM_SEC_*`; rtw8852c.c `scam_num`, `hw_tkip_crypto`, `hw_sec_hdr` |
| DMAC key fields | cam.c `rtw89_cam_fill_dctl_sec_cam_info_v1`; fw.c `rtw89_fw_h2c_dctl_sec_cam_v1`; cam.h `DCTLINFO_V1_*` |
| CMAC table | fw.c `rtw89_fw_h2c_assoc_cmac_tbl`, `__get_sta_he_pkt_padding`; fw.h `SET_CMC_TBL_*`; core.h `RTW89_PE_DURATION_*`, `RTW89_CHANNEL_WIDTH_*`; include/linux/ieee80211-he.h PPE / cap constants |
| Join info | fw.c `rtw89_fw_h2c_join_info` (AX format; `vif::join_info_packet`) |
| Templates | fw.c `rtw89_fw_h2c_general_pkt`, `rtw89_fw_h2c_add_general_pkt`, `rtw89_fw_h2c_add_pkt_offload`, `__rtw89_fw_h2c_add_pkt_offload`, `rtw89_fw_h2c_del_pkt_offload`, `rtw89_fw_release_general_pkt_list_vif`, `H2C_GENERAL_PKT_LEN`, `H2C_GENERAL_PKT_ID_UND`; net/mac80211/tx.c `ieee80211_pspoll_get`, `ieee80211_nullfunc_get` |
| Beacon filter | fw.c `rtw89_fw_h2c_set_bcn_fltr_cfg`, `fw_feat_tbl` (8852C BEACON_FILTER 0.27.56.10, BEACON_LOSS_COUNT_V1 0.27.128.0); fw.h `RTW89_H2C_BCNFLTR_W0_*`, `RTW89_DEFAULT_CQM_*`, `RTW89_BCN_LOSS_CNT`, `RTW89_BCN_FLTR_OFFLOAD_MODE_*`; core.h `MAX_RSSI` |
| Port | mac.c `rtw89_mac_port_update` and its `rtw89_mac_port_cfg_*` |
| DIG | phy.c `rtw89_phy_dig_suspend`, `_resume`, `rtw89_phy_dig_ctrl` |

### Deviations

- **Calibrations yielded.** `rtw89_chip_rfk_channel` at `sta_add` is
  `Step::RfkChannel`: the caller runs the calibrations and calls
  `rfk_done`. Today the crate has them only inside `channel::SetChannel`
  with `calibrate`, which also re-applies the channel; a calibration-only
  entry is left.
- **No flush before DISABLE_KEY.** Linux flushes its TX queues first
  (`rtw89_hci_flush_queues`, `rtw89_mac_flush_txq`); here the caller
  waits for `tx::Tx::pending() == 0`.
- **The station is the AP's link only** (no TDLS, no AP mode, no MLO):
  pairwise / group keys both use the interface's address CAM entry, as
  Linux does for a non-TDLS station; `key_add(.., pairwise, ..)` also
  stands for "mac80211 named a station".
- **One operation at a time** (`Error::Busy`); Linux's wiphy lock gives
  the same order.
- **Link stall is fatal** (`Error::Link`); Linux would fail that command
  and go on (e.g. clear the slot when the key's address CAM command
  fails).
- **Template ids** come from `ChipState` (shared with the scan), so the
  join and a later scan see the same `rtwdev->pkt_offload` bitmap.

### Guesses

None.

### Skips (listed for the next slices)

- `rtw89_phy_ra_assoc` (rate adaptation H2C) and the RA / beacon tracking
  work (`rtw89_core_bcn_track_assoc` is software-only bookkeeping).
- `rtw89_mac_bf_assoc` / `_disassoc`, `rtw89_mac_bf_monitor_calc`
  (beamforming), `rtw89_phy_set_bss_color` (BB), `rtw89_chip_cfg_txpwr_ul_tb_offset`,
  `rtw89_phy_ul_tb_assoc`, `rtw89_core_get_no_ul_ofdma_htc`,
  `rtw89_mac_set_he_obss_narrow_bw_ru` (needs cfg80211's BSS list on a
  radar channel; `rtw89_mac_set_he_tb` does nothing on AX chips).
- BT coexistence notifications (`rtw89_btc_ntfy_role_info`),
  `rtw89_reg_6ghz_recalc`, `rtw89_conf_tx` (EDCA on ERP slot changes),
  BA CAM (`rtw89_fw_h2c_ba_cam`: sent from `ampdu_action`, not on the
  association path), `rtw89_queue_chanctx_work`, P2P retry limits,
  `rtw89_leave_ps_mode` / IPS / LPS.

## What remains

- RA and the DM tracking (`rtw89_phy_ra_assoc`, `rtw89_phy_ra_update`,
  DIG / CFO / EDCCA tracking work, beacon tracking).
- IPS / LPS (`rtw89_leave_ps_mode`, `rtw89_recalc_lps`, the LPS H2Cs and
  the general packet ids they use).
- BT coexistence.
- A calibration-only `rtw89_chip_rfk_channel` entry for `Step::RfkChannel`.
- sexnet / supplicant integration: driving `Join` from the 802.11 state
  machine in `sex-wifi`, the TX path from sexnet's buffers, EAPOL and keys
  from the supplicant, A-MPDU sessions (`ampdu_action`, BA CAM).

## Needs the real TUF A14

- Whether the firmware accepts the WD pages, address infos and release
  reports as the simulated chip does (ring stops, RPQ layout).
- The association commands' acks and the templates the firmware uses for
  null / PS-Poll (visible once LPS is on).
- Key installation end to end (CCMP / GCMP-256 frames encrypted by the
  chip with the PN from the descriptor).
