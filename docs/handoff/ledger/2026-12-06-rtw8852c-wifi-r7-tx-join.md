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
