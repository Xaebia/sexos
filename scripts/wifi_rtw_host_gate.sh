#!/usr/bin/env bash
# Realtek RTL8852CE Wi-Fi driver core (crates/sex-wifi-rtw) on the host: chip
# table, the firmware file format (synthetic containers, plus the real
# linux-firmware rtw8852c images when they can be fetched), and the PCIe
# power-on sequence against a simulated chip, including its timeouts, the
# firmware download, and the efuse read (main and DAV maps, logical unpacking,
# MAC/RFE/crystal/TSSI/gain parse, phycap trims) against simulated efuses, and
# the BB/RF parameter tables (generated from pinned Linux rtw89, checked against
# their source when it can be fetched) walked and written to the simulated chip,
# and the MAC init after firmware ready (BB/RF enable, DMAC/CMAC, normal-mode
# packet memory, flow control, CMAC0, error masks; tests/init.rs), and the
# start sequence over all of it in Linux's order (PCIe post-init, BB/RF reset,
# tables, PPDU status, RTS threshold, interrupt masks, and the host commands
# byte for byte; tests/start.rs), and the PHY dm init in Linux's order
# (thermal meter, bb_sethw, CCX/IFS-CLM, PHY status bitmaps, DIG, CFO, EDCCA,
# TX power unit and reference, efuse trims, TX/RX path setup; RF reads and
# masked writes through SWSI; tests/dm.rs) with the RF calibrations at init
# (RCK, DACK, RX DCK with their generated tables; tests/rfk.rs), and the host
# interface above the rings (RX descriptors and packets from their segments,
# release reports, C2H events and command acks, the firmware capability report
# over the H2C/C2H registers, the station interface's port registers and host
# commands byte for byte; tests/hostif.rs), channel switching with the TX
# power setup (by-rate, limits from generated Linux tables per regulation;
# tests/channel.rs, tests/txpwr.rs), the TSSI and DPK calibrations of a
# channel switch (TSSI thermal tables from firmware element 18 or the
# generated Linux fallback, efuse DE, tssi_scan on a band change, the DPK
# stepper with its retry and soft timeouts; tests/tssi_dpk.rs), the
# firmware-offloaded hardware scan (probe-request templates, the channel
# list with 6 GHz PSC rules, scan offload start/stop byte for byte, the scan
# notify and packet-offload answers, frames with channel and PPDU-status
# signal, the restore of the operating channel and chip state, the abort,
# the world-domain default channel list; tests/scan.rs), the TX path (WD
# body/info and address infos byte for byte, queue and channel selection,
# the data/management rings with their WD pages recycled by release
# reports in either order; tests/tx.rs), joining a BSS (security CAM, DMAC
# key fields, address CAM with AID and keys, association CMAC table with HE
# padding, general packet templates, beacon filter, the port for the BSS,
# each mac80211 step's commands in Linux's order; tests/join.rs), rate
# adaptation (the RA command derived from the AP's capabilities byte for byte,
# the RA report into a rate; tests/ra.rs), the periodic DM tracking (traffic
# statistics, throughput offload, environment monitor, DIG, EDCCA, DPK / LCK /
# RX DCK tracking, CFO and the crystal, the PHY status IE walk, the LPS gate;
# tests/track.rs), power save (LPS commands byte for byte, the RPWM / CPWM
# handshake with its poll counts and retries, the low-power interrupt masks
# and index registers, the leave acknowledgement and check, the IPS
# power-off; tests/ps.rs), BT coexistence on the host side (the coex host
# commands byte for byte, the policy each WL / BT state picks, the
# scoreboard, the C2H events, the notifications where Linux makes them;
# tests/coex.rs), the driver object over all of it (probe, bring-up, scan,
# join, keys, frames, the 2 s track with the RX DCK re-run, IPS; tests/driver.rs),
# the HT/VHT/HE capabilities of the association (our elements byte for byte,
# the AP's parsed, mac80211's mode and channel choice; tests/caps.rs), EDCA /
# MU EDCA, the BA CAM and the A-MPDU limit (tests/qos.rs),
# the register
# names of all of it compared with the pinned Linux headers and the
# calibration tables with their pinned source when those can be fetched.
# No radio here: the chip itself is only proven on the ASUS TUF A14.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
FW_DIR="$ROOT_DIR/target/rtw-firmware"
if bash scripts/fetch_rtw_firmware.sh "$FW_DIR"; then
  export SEXOS_RTW_FIRMWARE_DIR="$FW_DIR"
else
  echo "[gate.wifi.rtw] note: firmware not fetched; real-image test skipped"
fi
rc=0; python3 -I scripts/gen_rtw8852c_tables.py --check || rc=$?
case "$rc" in
  0) ;;
  3) echo "[gate.wifi.rtw] note: table source not fetched; generated-table check skipped" ;;
  *) echo "[gate.wifi.rtw] FAIL generated BB/RF tables are stale" >&2; exit 1 ;;
esac
rc=0; python3 -I scripts/gen_rtw8852c_rfk_tables.py --check || rc=$?
case "$rc" in
  0) ;;
  3) echo "[gate.wifi.rtw] note: RF calibration table source not fetched; generated-table check skipped" ;;
  *) echo "[gate.wifi.rtw] FAIL generated RF calibration tables are stale" >&2; exit 1 ;;
esac
rc=0; python3 -I scripts/gen_rtw8852c_txpwr_tables.py --check || rc=$?
case "$rc" in
  0) ;;
  3) echo "[gate.wifi.rtw] note: TX power table source not fetched; generated-table check skipped" ;;
  *) echo "[gate.wifi.rtw] FAIL generated TX power tables are stale" >&2; exit 1 ;;
esac
rc=0; python3 -I scripts/check_rtw_dm_regs.py || rc=$?
case "$rc" in
  0) ;;
  3) echo "[gate.wifi.rtw] note: Linux headers not fetched; dm/rfk/hostif register check skipped" ;;
  *) echo "[gate.wifi.rtw] FAIL dm_regs.rs, rfk_regs.rs, hostif_regs.rs, channel_regs.rs, txpwr_regs.rs, tssi_dpk_regs.rs, scan_regs.rs, tx_regs.rs, join_regs.rs, ra_regs.rs, track_regs.rs, ps_regs.rs or coex_regs.rs differs from the Linux headers" >&2; exit 1 ;;
esac
cargo test -p sex-wifi-rtw --locked -- --nocapture
# The station above it with the supplicant, end to end, and its WMM / TID /
# block-ack / reorder pieces (sex-wifi, GPL-3.0-only).
cargo test -p sex-wifi --locked --test rtw_end_to_end --test rtw_agg
echo "[gate.wifi.rtw.result] PASS scope=driver_core_host_not_radio"
