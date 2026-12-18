// SPDX-License-Identifier: GPL-3.0-only
//! MediaTek MT7921/MT7922/MT7925 (`sex_wifi_mt76`) as sexnet's Wi-Fi driver.
//! Shares the exact `Wifi` + `sex_pdx::wifi_status` surface with Intel and Realtek.

use sex_pdx::lease_kind as lk;
use sex_pdx::wifi_status as ws;
use sex_pdx::{memory_region as m, pci_command as c};
use sex_wifi::ccmp;
use sex_wifi::eapol::{self, Akm, Supplicant};
use sex_wifi::ieee80211::{self as w, Bss, Security};
use sex_wifi::pack::Pack;
use sex_wifi::rtw_sta;
use sex_wifi_mt76::boot::Boot;
use sex_wifi_mt76::devices::{self, Family};
use sex_wifi_mt76::dma::{self, Dma};
use sex_wifi_mt76::mcu::TXD_BYTES;
use sex_wifi_mt76::regs as r;
use sex_wifi_mt76::seq::Progress;
use sex_wifi_mt76::station::{
    self, Band, BssConfig, ScanChannel, StaConfig, StationPhase, StationSeam, TxFrameMeta,
};

const MAX_NETWORKS: usize = 32;
const RX_FRAMES: usize = 64;
const TX_BOUNCE_SLOTS: usize = 64;
const SCAN_US: u64 = 4_000_000;
const MLME_US: u64 = 500_000;
const HANDSHAKE_US: u64 = 10_000_000;
const MLME_TRIES: u8 = 3;
const LLC_EAPOL: [u8; 8] = [0xaa, 0xaa, 0x03, 0, 0, 0, 0x88, 0x8e];
const LLC_SNAP: [u8; 6] = [0xaa, 0xaa, 0x03, 0, 0, 0];

const SCAN_CHANNELS: &[ScanChannel] = &[
    ScanChannel { band: Band::G2, hw_value: 1, freq_mhz: 2412, passive: false },
    ScanChannel { band: Band::G2, hw_value: 2, freq_mhz: 2417, passive: false },
    ScanChannel { band: Band::G2, hw_value: 3, freq_mhz: 2422, passive: false },
    ScanChannel { band: Band::G2, hw_value: 4, freq_mhz: 2427, passive: false },
    ScanChannel { band: Band::G2, hw_value: 5, freq_mhz: 2432, passive: false },
    ScanChannel { band: Band::G2, hw_value: 6, freq_mhz: 2437, passive: false },
    ScanChannel { band: Band::G2, hw_value: 7, freq_mhz: 2442, passive: false },
    ScanChannel { band: Band::G2, hw_value: 8, freq_mhz: 2447, passive: false },
    ScanChannel { band: Band::G2, hw_value: 9, freq_mhz: 2452, passive: false },
    ScanChannel { band: Band::G2, hw_value: 10, freq_mhz: 2457, passive: false },
    ScanChannel { band: Band::G2, hw_value: 11, freq_mhz: 2462, passive: false },
    ScanChannel { band: Band::G5, hw_value: 36, freq_mhz: 5180, passive: false },
    ScanChannel { band: Band::G5, hw_value: 40, freq_mhz: 5200, passive: false },
    ScanChannel { band: Band::G5, hw_value: 44, freq_mhz: 5220, passive: false },
    ScanChannel { band: Band::G5, hw_value: 48, freq_mhz: 5240, passive: false },
    ScanChannel { band: Band::G5, hw_value: 149, freq_mhz: 5745, passive: false },
    ScanChannel { band: Band::G5, hw_value: 153, freq_mhz: 5765, passive: false },
    ScanChannel { band: Band::G5, hw_value: 157, freq_mhz: 5785, passive: false },
    ScanChannel { band: Band::G5, hw_value: 161, freq_mhz: 5805, passive: false },
    ScanChannel { band: Band::G5, hw_value: 165, freq_mhz: 5825, passive: false },
];

struct Mmio {
    base: u64,
    length: u64,
}

impl Mmio {
    fn ok(&self, offset: u32, n: u64) -> bool {
        (offset as u64).checked_add(n).is_some_and(|e| e <= self.length)
    }
}

impl sex_wifi_mt76::Mmio for Mmio {
    fn read32(&mut self, offset: u32) -> u32 {
        if offset % 4 != 0 || !self.ok(offset, 4) { return u32::MAX; }
        unsafe { ((self.base + offset as u64) as *const u32).read_volatile() }
    }
    fn write32(&mut self, offset: u32, value: u32) {
        if offset % 4 != 0 || !self.ok(offset, 4) { return; }
        unsafe { ((self.base + offset as u64) as *mut u32).write_volatile(value) }
    }
}

struct Pool {
    base: u64,
    length: u64,
}

impl Dma for Pool {
    fn write(&mut self, offset: u64, bytes: &[u8]) {
        if offset.checked_add(bytes.len() as u64).is_none_or(|e| e > self.length) { return; }
        for (i, b) in bytes.iter().enumerate() {
            unsafe { ((self.base + offset + i as u64) as *mut u8).write_volatile(*b) }
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
    }
    fn read(&mut self, offset: u64, out: &mut [u8]) {
        if offset.checked_add(out.len() as u64).is_none_or(|e| e > self.length) { out.fill(0); return; }
        core::sync::atomic::fence(core::sync::atomic::Ordering::Acquire);
        for (i, b) in out.iter_mut().enumerate() {
            *b = unsafe { ((self.base + offset + i as u64) as *const u8).read_volatile() };
        }
    }
}

#[derive(Clone, Copy)]
struct Seen {
    bss: Bss,
    rssi: i8,
    frames: u16,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MlmeStep {
    None,
    Auth,
    Assoc,
    Handshake,
    Connected,
}

static mut LINK_RX: [[u8; rtw_sta::MAX_ETHERNET]; RX_FRAMES] = [[0; rtw_sta::MAX_ETHERNET]; RX_FRAMES];

pub struct Wifi {
    mmio: Mmio,
    pool: Pool,
    boot: Boot<'static>,
    seam: StationSeam,
    me: [u8; 6],
    tx_bounce_base: u64,
    tx_bounce_idx: usize,
    enabled: bool,
    failed: bool,
    why: &'static str,
    seen: [Option<Seen>; MAX_NETWORKS],
    target: Option<Seen>,
    want_join: Option<u64>,
    mlme: MlmeStep,
    tries: u8,
    deadline: u64,
    password: [u8; ws::PASSWORD_MAX],
    password_len: usize,
    sup: Option<Supplicant>,
    ptk: Option<[u8; 16]>,
    gtk: Option<[u8; 16]>,
    tx_pn: u64,
    rx_pn: u64,
    dhcp_ip: Option<[u8; 4]>,
    rx_head: usize,
    rx_count: usize,
    rx_len: [u16; RX_FRAMES],
    rx_overflow: u32,
}

fn view(slot: u64, rights: u8) -> Result<m::RegionView, u64> {
    let info = sex_pdx::memory_region_info(slot)?;
    if info.rights & rights != rights { return Err(c::DENIED); }
    sex_pdx::memory_region_full_view(slot, rights)
}

fn random32() -> Option<[u8; 32]> {
    let mut out = [0u8; 32];
    let plan = sex_pdx::browser_sources::PLANS[0];
    for chunk in out.chunks_exact_mut(8) {
        let mut word = None;
        for _ in 0..64 {
            if let Ok(w) = sex_pdx::entropy_word(plan.entropy_slot()) { word = Some(w.value); break; }
        }
        chunk.copy_from_slice(&word?.to_le_bytes());
    }
    Some(out)
}

const fn security_to_ws(s: Security) -> u8 {
    match s {
        Security::Open => ws::OPEN,
        Security::Wpa2Personal => ws::WPA2,
        Security::Wpa3Personal => ws::WPA3,
        Security::Wpa3Transition => ws::WPA2_WPA3,
        Security::Unsupported => ws::UNSUPPORTED,
    }
}

const fn band_of(channel: u8) -> Band {
    if channel <= 14 { Band::G2 } else { Band::G5 }
}

impl Wifi {
    pub fn open(_now_ticks: u64) -> Option<Wifi> {
        let id = sex_pdx::device_identity(c::SLOT_WIFI).ok()?;
        let chip = devices::identify(id.vendor, id.product)?;
        if let Some(p) = sex_wifi::pcie_ids::probe(id.vendor, id.product) {
            sex_pdx::serial_record!(
                "[wifi.mt76.probe] backend={} vendor={:#06x} device={:#06x} wifi7={} bar_min={:#x} fw={}",
                p.backend.as_str(), p.vendor, p.device, p.wifi7 as u8, p.bar0_min_bytes, p.fw_hint
            );
        }
        let bar = match view(c::SLOT_WIFI, m::QUERY_VIEW | m::READ | m::WRITE) {
            Ok(v) if v.dma_address.is_none() && v.length >= lk::MT76_REGISTERS_END => v,
            other => {
                sex_pdx::serial_record!("[wifi.mt76.lease.bad] view={}", other.is_ok() as u8);
                return None;
            }
        };
        match sex_pdx::device_command(c::SLOT_WIFI, c::NIC_BITS as u64, 0) {
            Ok(r) if r.after & c::NIC_BITS == c::NIC_BITS => {}
            other => {
                sex_pdx::serial_record!("[wifi.failed] step=command ok={}", other.is_ok() as u8);
                return None;
            }
        }
        let (patch, ram) = match view(c::SLOT_WIFI_FIRMWARE, m::QUERY_VIEW | m::READ) {
            Ok(v) => {
                let bytes: &'static [u8] = unsafe {
                    core::slice::from_raw_parts(v.virtual_address as *const u8, v.length as usize)
                };
                let pack = match Pack::parse(bytes) {
                    Ok(p) => p,
                    Err(e) => {
                        sex_pdx::serial_record!("[wifi.failed] step=firmware reason={:?}", e);
                        return None;
                    }
                };
                let Some(p) = pack.file(chip.patch).ok() else {
                    sex_pdx::serial_record!("[wifi.failed] step=firmware file={}", chip.patch);
                    return None;
                };
                let Some(r) = pack.file(chip.ram).ok() else {
                    sex_pdx::serial_record!("[wifi.failed] step=firmware file={}", chip.ram);
                    return None;
                };
                (p, r)
            }
            Err(e) => {
                sex_pdx::serial_record!("[wifi.failed] step=firmware status={}", e);
                return None;
            }
        };
        let dma = match sex_pdx::memory_region_info(c::SLOT_WIFI_DMA) {
            Ok(i) if i.region_id == c::WIFI_DMA_REGION_ID && i.length == c::RTW_DMA_BYTES && i.peer_pd.is_none() => {
                sex_pdx::memory_region_full_view(c::SLOT_WIFI_DMA, m::QUERY_VIEW | m::READ | m::WRITE | m::DMA_ADDRESS).ok()
            }
            _ => None,
        };
        let Some((dma, bus)) = dma.and_then(|v| v.dma_address.map(|a| (v, a))) else {
            sex_pdx::serial_record!("[wifi.failed] step=dma reason=no_pool");
            return None;
        };
        let need = dma::region_bytes(chip.family);
        let bounce_bytes = TX_BOUNCE_SLOTS as u64 * dma::RX_BUF_BYTES as u64;
        if need + bounce_bytes > dma.length {
            sex_pdx::serial_record!("[wifi.failed] step=dma pool={} need={}", dma.length, need + bounce_bytes);
            return None;
        }
        let boot = match Boot::new(chip, patch, ram, bus, dma.length, true) {
            Ok(b) => b,
            Err(e) => {
                sex_pdx::serial_record!("[wifi.failed] step=mt76_boot reason={:?}", e);
                return None;
            }
        };
        let dev_hi = (chip.device >> 8) as u8;
        let dev_lo = chip.device as u8;
        let me = [0x02, 0x0c, 0x43, dev_hi, dev_lo, 0x01];
        sex_pdx::serial_record!(
            "[sexnet.wifi.mt76] vendor={:#06x} device={:#06x} name={} bar_bytes={} patch={} ram={} pool={} bus={:#x}",
            id.vendor, id.product, chip.name, bar.length, patch.len(), ram.len(), dma.length, bus
        );
        Some(Wifi {
            mmio: Mmio { base: bar.virtual_address, length: bar.length },
            pool: Pool { base: dma.virtual_address, length: dma.length },
            boot,
            seam: StationSeam::new(chip.family),
            me,
            tx_bounce_base: need,
            tx_bounce_idx: 0,
            enabled: true,
            failed: false,
            why: "",
            seen: [None; MAX_NETWORKS],
            target: None,
            want_join: None,
            mlme: MlmeStep::None,
            tries: 0,
            deadline: 0,
            password: [0; ws::PASSWORD_MAX],
            password_len: 0,
            sup: None,
            ptk: None,
            gtk: None,
            tx_pn: 1,
            rx_pn: 0,
            dhcp_ip: None,
            rx_head: 0,
            rx_count: 0,
            rx_len: [0; RX_FRAMES],
            rx_overflow: 0,
        })
    }

    pub fn pending(&self) -> bool {
        self.enabled && !self.failed && (
            !self.boot.ready()
                || matches!(self.seam.phase, StationPhase::Scanning | StationPhase::Joining | StationPhase::Associated)
                || matches!(self.mlme, MlmeStep::Auth | MlmeStep::Assoc | MlmeStep::Handshake)
        )
    }

    pub fn advance(&mut self, now_ticks: u64) {
        if !self.enabled || self.failed { return; }
        let now_us = now_ticks * 1000;
        if !self.boot.ready() {
            match self.boot.advance(&mut self.mmio, &mut self.pool, now_us) {
                Ok(Progress::More { .. }) => return,
                Ok(Progress::Done) => {
                    self.seam = StationSeam::new(self.boot.chip.family);
                    self.seam.set_ready();
                    sex_pdx::serial_record!(
                        "[wifi.mt76.ready] chip={} cmds={} scatter_bytes={}",
                        self.boot.chip.name, self.boot.stats.commands, self.boot.stats.scatter_bytes
                    );
                    let _ = self.start_scan(now_us);
                }
                Err(e) => {
                    sex_pdx::serial_record!("[wifi.failed] step=mt76_boot reason={:?}", e);
                    self.failed = true;
                    self.why = "boot_failed";
                    return;
                }
            }
        }
        self.turn(now_us);
    }

    fn push_rx(&mut self, eth: &[u8]) {
        if eth.len() < 14 || eth.len() > rtw_sta::MAX_ETHERNET { return; }
        if self.rx_count == RX_FRAMES {
            self.rx_overflow += 1;
            return;
        }
        let at = (self.rx_head + self.rx_count) % RX_FRAMES;
        unsafe { (&mut *core::ptr::addr_of_mut!(LINK_RX))[at][..eth.len()].copy_from_slice(eth); }
        self.rx_len[at] = eth.len() as u16;
        self.rx_count += 1;
    }

    fn send_wm(&mut self, bytes: &[u8]) -> bool {
        if bytes.len() < TXD_BYTES { return false; }
        let ring = self.boot.rings.get(dma::TX_WM);
        ring.cleanup(&mut self.mmio);
        if !ring.can_push() { return false; }
        if ring.push(&mut self.pool, &[bytes]).is_err() { return false; }
        ring.kick(&mut self.mmio);
        true
    }

    fn send_tx_data(&mut self, meta: &TxFrameMeta, frame: &[u8]) -> bool {
        let mut txd = [0u8; 32];
        if station::encode_txd(self.boot.chip.family, meta, &mut txd).is_none() { return false; }
        if 32 + frame.len() > dma::RX_BUF_BYTES as usize { return false; }
        let slot = self.tx_bounce_idx;
        let off = self.tx_bounce_base + slot as u64 * dma::RX_BUF_BYTES as u64;
        let ring = self.boot.rings.get(dma::TX_DATA);
        ring.cleanup(&mut self.mmio);
        if !ring.can_push_bare() { return false; }
        if ring.push_at(&mut self.pool, off, &[&txd, frame]).is_err() { return false; }
        ring.kick(&mut self.mmio);
        self.tx_bounce_idx = (slot + 1) % TX_BOUNCE_SLOTS;
        true
    }

    fn start_scan(&mut self, now_us: u64) -> bool {
        let Ok(seq) = self.seam.begin_scan() else { return false };
        let mut buf = [0u8; 512];
        let Some(n) = station::encode_scan_req(
            self.boot.chip.family, seq, self.seam.scans as u8, &self.me, SCAN_CHANNELS, None, &mut buf,
        ) else {
            self.seam.finish_scan();
            return false;
        };
        if !self.send_wm(&buf[..n]) {
            self.seam.finish_scan();
            return false;
        }
        self.deadline = now_us + SCAN_US;
        true
    }

    fn record_bss(&mut self, bss: Bss, rssi: i8) {
        if bss.ssid_len == 0 { return; }
        if let Some(slot) = self.seen.iter_mut().flatten().find(|s| s.bss.bssid == bss.bssid) {
            slot.bss = bss;
            slot.rssi = rssi;
            slot.frames = slot.frames.saturating_add(1);
            return;
        }
        if let Some(empty) = self.seen.iter_mut().find(|s| s.is_none()) {
            *empty = Some(Seen { bss, rssi, frames: 1 });
        }
    }

    fn send_auth(&mut self, now_us: u64) {
        let Some(t) = self.target else { return };
        let mut frame = [0u8; 64];
        let seq = self.seam.next_tx_seq();
        let n = w::auth(&mut frame, &t.bss.bssid, &self.me, seq, w::AUTH_OPEN, 1, 0, &[]);
        let meta = TxFrameMeta {
            wlan_idx: 0,
            queue_idx: 0,
            tid: 0,
            hdr_len: 24,
            payload_len: n as u16,
            is_80211: true,
            no_ack: false,
            protect: false,
            fixed_rate: true,
        };
        let _ = self.send_tx_data(&meta, &frame[..n]);
        self.mlme = MlmeStep::Auth;
        self.deadline = now_us + MLME_US;
    }

    fn send_assoc(&mut self, now_us: u64) {
        let Some(t) = self.target else { return };
        let mut rsn = [0u8; 32];
        let rsn_len = if t.bss.security != Security::Open { w::own_rsn(false, &mut rsn) } else { 0 };
        let mut frame = [0u8; 512];
        let seq = self.seam.next_tx_seq();
        let n = w::assoc_request(&mut frame, &t.bss, &self.me, seq, &rsn[..rsn_len], &[], &[]);
        let meta = TxFrameMeta {
            wlan_idx: 0,
            queue_idx: 0,
            tid: 0,
            hdr_len: 24,
            payload_len: n as u16,
            is_80211: true,
            no_ack: false,
            protect: false,
            fixed_rate: true,
        };
        let _ = self.send_tx_data(&meta, &frame[..n]);
        self.mlme = MlmeStep::Assoc;
        self.deadline = now_us + MLME_US;
    }

    fn join(&mut self, index: u64, now_us: u64) {
        let Some(seen) = self.seen.iter().flatten().nth(index as usize).copied() else {
            self.why = "network_not_found";
            return;
        };
        if seen.bss.security != Security::Open && self.password_len == 0 {
            self.why = "needs_password";
            return;
        }
        let pw_len = self.password_len;
        let pw = self.password;
        self.password = [0; ws::PASSWORD_MAX];
        self.password_len = 0;

        if seen.bss.security != Security::Open {
            let Some(snonce) = random32() else {
                self.why = "no_entropy";
                return;
            };
            let pmk = sex_wifi::crypto::psk_from_passphrase(&pw[..pw_len], seen.bss.ssid());
            let mut own_rsn = [0u8; 32];
            let own_len = w::own_rsn(false, &mut own_rsn);
            self.sup = Some(Supplicant::new(
                Akm::Psk, pmk, seen.bss.bssid, self.me, snonce, &own_rsn[..own_len], seen.bss.rsn_element(),
            ));
        } else {
            self.sup = None;
        }
        let ch = seen.bss.channel.max(1);
        let bss_cfg = BssConfig {
            bss_idx: 0,
            own_mac_idx: 0,
            own_mac: self.me,
            bssid: seen.bss.bssid,
            channel: ch,
            band: band_of(ch),
            beacon_interval: seen.bss.beacon_interval.max(100),
            dtim_period: seen.bss.dtim_period.max(1),
            aid: 0,
            enable: true,
        };
        let sta_cfg = StaConfig {
            bss_idx: 0,
            wlan_idx: 1,
            addr: seen.bss.bssid,
            aid: 0,
            qos: seen.bss.peer.wmm.is_some(),
            he: seen.bss.peer.he.is_some(),
            is_new: true,
            enable: false,
        };
        let Ok(seq1) = self.seam.begin_join(bss_cfg, sta_cfg) else {
            self.why = "busy";
            return;
        };
        let mut cmd = [0u8; 256];
        if let Some(n) = station::encode_bss_info_update(self.boot.chip.family, seq1, &bss_cfg, &mut cmd) {
            let _ = self.send_wm(&cmd[..n]);
        }
        let seq2 = self.seam.seq.next();
        if let Some(n) = station::encode_sta_rec_update(self.boot.chip.family, seq2, &sta_cfg, &mut cmd) {
            let _ = self.send_wm(&cmd[..n]);
        }
        self.target = Some(seen);
        self.ptk = None;
        self.gtk = None;
        self.tx_pn = 1;
        self.rx_pn = 0;
        self.dhcp_ip = None;
        self.tries = 1;
        self.why = "";
        self.send_auth(now_us);
    }

    fn handle_eapol(&mut self, eapol_frame: &[u8]) {
        let Some(mut sup) = self.sup.take() else { return };
        let Some(t) = self.target else { self.sup = Some(sup); return };
        let mut reply = [0u8; eapol::MAX_FRAME];
        let res = sup.receive(eapol_frame, &mut reply);
        let sup_state = sup.state;
        self.sup = Some(sup);
        let Ok((rlen, install)) = res else { return };
        if let Some(tk) = install.pairwise { self.ptk = Some(tk); }
        if let Some(gtk) = install.group { self.gtk = Some(gtk.key); }
        if rlen > 0 {
            let mut eth = [0u8; 14 + eapol::MAX_FRAME];
            eth[0..6].copy_from_slice(&t.bss.bssid);
            eth[6..12].copy_from_slice(&self.me);
            eth[12..14].copy_from_slice(&[0x88, 0x8e]);
            eth[14..14 + rlen].copy_from_slice(&reply[..rlen]);
            let _ = self.send_80211_data(&eth[..14 + rlen], false);
        }
        if sup_state == eapol::State::Done && self.mlme == MlmeStep::Handshake {
            let _ = self.seam.set_running();
            self.mlme = MlmeStep::Connected;
            sex_pdx::serial_record!("[wifi.mt76.connected] bssid={:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}",
                t.bss.bssid[0], t.bss.bssid[1], t.bss.bssid[2], t.bss.bssid[3], t.bss.bssid[4], t.bss.bssid[5]);
        }
    }

    fn send_80211_data(&mut self, ethernet: &[u8], encrypt: bool) -> bool {
        let Some(t) = self.target else { return false };
        let mut plain = [0u8; rtw_sta::MAX_ETHERNET + 64];
        let seq = self.seam.next_tx_seq();
        let Some((hdr_len, total)) = w::from_ethernet(ethernet, &t.bss.bssid, seq, &mut plain) else {
            return false;
        };
        let mut out = [0u8; rtw_sta::MAX_ETHERNET + 80];
        let final_len = if encrypt {
            let Some(tk) = self.ptk else { return false };
            let pn = self.tx_pn;
            self.tx_pn += 1;
            let enc_len = total + ccmp::HEADER_LEN + ccmp::MIC_LEN;
            if ccmp::encrypt_frame(&tk, &plain[..total], hdr_len, pn, 0, &mut out[..enc_len]).is_err() {
                return false;
            }
            enc_len
        } else {
            out[..total].copy_from_slice(&plain[..total]);
            total
        };
        let meta = TxFrameMeta {
            wlan_idx: 1,
            queue_idx: 0,
            tid: 0,
            hdr_len: hdr_len as u8,
            payload_len: final_len as u16,
            is_80211: true,
            no_ack: false,
            protect: false,
            fixed_rate: false,
        };
        self.send_tx_data(&meta, &out[..final_len])
    }

    fn handle_rx_frame(&mut self, buf: &[u8], len: usize, now_us: u64) {
        let family = self.boot.chip.family;
        let Some(pkt) = station::parse_rxd(family, &buf[..len]) else { return };
        if !pkt.is_80211 {
            if pkt.payload.len() >= 14 { self.push_rx(pkt.payload); }
            return;
        }
        let f = pkt.payload;
        if f.len() < 24 { return; }
        let fc = u16::from_le_bytes([f[0], f[1]]);
        let kind = (fc >> 2) & 3;
        if kind == 0 {
            let sub = fc & 0x00fc;
            if sub == w::FC_MGMT_BEACON || sub == w::FC_MGMT_PROBE_RESP {
                if let Some(bss) = w::parse_bss(f) { self.record_bss(bss, -60); }
                return;
            }
            if sub == w::FC_MGMT_AUTH && self.mlme == MlmeStep::Auth {
                if let Some(a) = w::parse_auth(f) {
                    if a.status == w::STATUS_SUCCESS {
                        self.tries = 1;
                        self.send_assoc(now_us);
                    } else {
                        self.fail_join("auth_refused");
                    }
                }
                return;
            }
            if sub == w::FC_MGMT_ASSOC_RESP && self.mlme == MlmeStep::Assoc {
                if let Some(ar) = w::parse_assoc_response(f) {
                    if ar.status == w::STATUS_SUCCESS {
                        let aid = ar.aid.max(1);
                        let _ = self.seam.complete_assoc(aid);
                        if let (Some(mut bss), Some(mut sta)) = (self.seam.bss, self.seam.sta) {
                            bss.aid = aid;
                            bss.enable = true;
                            sta.aid = aid;
                            sta.enable = true;
                            sta.is_new = false;
                            let mut cmd = [0u8; 256];
                            let s1 = self.seam.seq.next();
                            if let Some(n) = station::encode_bss_info_update(family, s1, &bss, &mut cmd) {
                                let _ = self.send_wm(&cmd[..n]);
                            }
                            let s2 = self.seam.seq.next();
                            if let Some(n) = station::encode_sta_rec_update(family, s2, &sta, &mut cmd) {
                                let _ = self.send_wm(&cmd[..n]);
                            }
                        }
                        if self.target.is_some_and(|t| t.bss.security == Security::Open) {
                            let _ = self.seam.set_running();
                            self.mlme = MlmeStep::Connected;
                        } else {
                            self.mlme = MlmeStep::Handshake;
                            self.deadline = now_us + HANDSHAKE_US;
                        }
                    } else {
                        self.fail_join("assoc_refused");
                    }
                }
                return;
            }
            if w::parse_disconnect(f).is_some() {
                self.leave();
            }
            return;
        }
        if kind != 2 { return; }
        let Some(hdr_len) = w::data_header_len(f) else { return };
        let mut work = [0u8; dma::RX_BUF_BYTES as usize];
        if f.len() > work.len() { return; }
        work[..f.len()].copy_from_slice(f);
        let protected = fc & w::FC_PROTECTED != 0;
        let body_range = if protected && !pkt.decrypted {
            let group = f[4] & 1 != 0;
            let key = if group { self.gtk } else { self.ptk };
            let Some(k) = key else { return };
            let Ok((pn, range)) = ccmp::decrypt_frame(&k, &mut work[..f.len()], hdr_len) else { return };
            if !group {
                if pn <= self.rx_pn { return; }
                self.rx_pn = pn;
            }
            range
        } else if protected && f.len() >= hdr_len + 8 && f[hdr_len..hdr_len + 6] != LLC_SNAP {
            if f.len() < hdr_len + ccmp::HEADER_LEN + ccmp::MIC_LEN { return; }
            hdr_len + ccmp::HEADER_LEN..f.len() - ccmp::MIC_LEN
        } else {
            hdr_len..f.len()
        };
        let body = &work[body_range];
        if body.len() >= LLC_EAPOL.len() && body[..LLC_EAPOL.len()] == LLC_EAPOL {
            self.handle_eapol(&body[LLC_EAPOL.len()..]);
            return;
        }
        let mut eth = [0u8; rtw_sta::MAX_ETHERNET];
        if let Some(n) = w::to_ethernet(&work[..hdr_len], body, &mut eth) {
            self.push_rx(&eth[..n]);
        }
    }

    fn fail_join(&mut self, why: &'static str) {
        self.why = why;
        self.mlme = MlmeStep::None;
        self.seam.disconnect();
    }

    fn turn(&mut self, now_us: u64) {
        if !self.boot.ready() { return; }
        for tx_ring in [dma::TX_DATA, dma::TX_WM] {
            self.boot.rings.get(tx_ring).cleanup(&mut self.mmio);
        }
        let mut buf = [0u8; dma::RX_BUF_BYTES as usize];
        for mcu_ring in [dma::RX_MCU, dma::RX_MCU_WA] {
            let Some(rx) = self.boot.rings.ring[mcu_ring].as_mut() else { continue };
            while let Some((len, _more)) = rx.take(&mut self.pool, &mut buf) {
                rx.fill(&mut self.mmio, &mut self.pool);
                let _ = len;
            }
        }
        loop {
            let got = {
                let rx = self.boot.rings.get(dma::RX_DATA);
                let res = rx.take(&mut self.pool, &mut buf);
                if res.is_some() { rx.fill(&mut self.mmio, &mut self.pool); }
                res
            };
            let Some((len, _more)) = got else { break };
            self.handle_rx_frame(&buf, len.min(buf.len()), now_us);
        }
        if self.seam.phase == StationPhase::Scanning && now_us >= self.deadline {
            self.seam.finish_scan();
        }
        if let Some(idx) = self.want_join {
            if self.seam.phase == StationPhase::Idle {
                self.want_join = None;
                self.join(idx, now_us);
            }
        }
        if now_us >= self.deadline {
            match self.mlme {
                MlmeStep::Auth => {
                    if self.tries < MLME_TRIES {
                        self.tries += 1;
                        self.send_auth(now_us);
                    } else {
                        self.fail_join("auth_timeout");
                    }
                }
                MlmeStep::Assoc => {
                    if self.tries < MLME_TRIES {
                        self.tries += 1;
                        self.send_assoc(now_us);
                    } else {
                        self.fail_join("assoc_timeout");
                    }
                }
                MlmeStep::Handshake => self.fail_join("handshake_timeout"),
                MlmeStep::None | MlmeStep::Connected => {}
            }
        }
    }

    pub fn link_up(&self) -> bool { self.enabled && !self.failed && self.seam.can_tx_data() }
    pub fn link_mac(&self) -> Option<[u8; 6]> { self.link_up().then_some(self.me) }
    pub fn link_ready(&self) -> bool { self.link_up() }
    pub fn has_rx_queued(&self) -> bool { self.rx_count > 0 }

    pub fn arm_interrupts(&mut self, _msix: bool) -> bool {
        use sex_wifi_mt76::Mmio as _;
        let mask = match self.boot.chip.family {
            Family::Mt7921 => dma::IRQ_7921,
            Family::Mt7925 => dma::IRQ_7925,
        };
        let sta = self.mmio.read32(r::WFDMA0_HOST_INT_STA);
        if sta != 0 && sta != u32::MAX { self.mmio.write32(r::WFDMA0_HOST_INT_STA, sta); }
        self.mmio.write32(r::WFDMA0_HOST_INT_ENA, mask);
        true
    }

    pub fn disarm_interrupts(&mut self) {
        use sex_wifi_mt76::Mmio as _;
        self.mmio.write32(r::WFDMA0_HOST_INT_ENA, 0);
        let sta = self.mmio.read32(r::WFDMA0_HOST_INT_STA);
        if sta != 0 && sta != u32::MAX { self.mmio.write32(r::WFDMA0_HOST_INT_STA, sta); }
    }

    pub fn acknowledge_interrupts(&mut self) {
        use sex_wifi_mt76::Mmio as _;
        let sta = self.mmio.read32(r::WFDMA0_HOST_INT_STA);
        if sta != 0 && sta != u32::MAX { self.mmio.write32(r::WFDMA0_HOST_INT_STA, sta); }
    }

    pub fn link_send(&mut self, ethernet: &[u8]) -> bool {
        if !self.link_up() { return false; }
        let encrypt = self.target.is_some_and(|t| t.bss.security != Security::Open);
        self.send_80211_data(ethernet, encrypt)
    }

    pub fn link_receive(&mut self, now_ticks: u64, mut submit: impl FnMut(&[u8]) -> bool) -> bool {
        self.turn(now_ticks * 1000);
        let mut took = false;
        while self.rx_count > 0 {
            let at = self.rx_head;
            let frame = unsafe { &(&*core::ptr::addr_of!(LINK_RX))[at][..self.rx_len[at] as usize] };
            if let Some(ip) = crate::wifi::dhcp_ack_ip(frame) { self.dhcp_ip = Some(ip); }
            if !submit(frame) { break; }
            self.rx_head = (self.rx_head + 1) % RX_FRAMES;
            self.rx_count -= 1;
            took = true;
        }
        took
    }

    fn state(&self) -> ws::State {
        let networks = self.seen.iter().flatten().count().min(255) as u8;
        let scans = self.seam.scans.min(u16::MAX as u32) as u16;
        let channels = SCAN_CHANNELS.len() as u8;
        if !self.enabled { return ws::State { phase: ws::OFF, networks: 0, scans, channels: 0 }; }
        if self.failed { return ws::State { phase: ws::FAILED, networks, scans, channels }; }
        let phase = match (self.seam.phase, self.mlme) {
            (StationPhase::Off, _) => ws::STARTING,
            (StationPhase::Scanning, _) => ws::SCANNING,
            (StationPhase::Idle, _) => if self.want_join.is_some() { ws::JOINING } else if !self.why.is_empty() { ws::FAILED } else { ws::READY },
            (_, MlmeStep::Auth | MlmeStep::Assoc) => ws::ASSOCIATING,
            (_, MlmeStep::Handshake) => ws::HANDSHAKE,
            (StationPhase::Associated, _) => ws::ASSOCIATED,
            (StationPhase::Running, _) => ws::CONNECTED,
            (StationPhase::Joining, _) => ws::JOINING,
        };
        ws::State { phase, networks, scans, channels }
    }

    fn needs_password(&self, index: u64) -> bool {
        self.password_len == 0 && self.seen.iter().flatten().nth(index as usize).is_some_and(|n| n.bss.security != Security::Open)
    }

    fn rescan(&mut self, now_ticks: u64) {
        if self.enabled && self.boot.ready() { let _ = self.start_scan(now_ticks * 1000); }
    }

    fn set_enabled(&mut self, on: bool) {
        if on == self.enabled { return; }
        if !on { self.leave(); self.disarm_interrupts(); }
        self.enabled = on;
    }

    fn request_join(&mut self, index: u64, now_ticks: u64) {
        if self.seam.phase == StationPhase::Idle {
            self.join(index, now_ticks * 1000);
        } else {
            self.want_join = Some(index);
        }
    }

    fn leave(&mut self) {
        if let Some(mut bss) = self.seam.bss {
            bss.enable = false;
            let mut cmd = [0u8; 256];
            let s = self.seam.seq.next();
            if let Some(n) = station::encode_bss_info_update(self.boot.chip.family, s, &bss, &mut cmd) {
                let _ = self.send_wm(&cmd[..n]);
            }
        }
        self.mlme = MlmeStep::None;
        self.target = None;
        self.sup = None;
        self.ptk = None;
        self.gtk = None;
        self.dhcp_ip = None;
        self.seam.disconnect();
    }

    fn password_part(&mut self, a: u64, b: u64) -> bool {
        let (k, len) = ((a & 0xff) as usize, ((a >> 8) & 0xff) as usize);
        if k >= ws::PASSWORD_PARTS as usize || !(ws::PASSWORD_MIN..=ws::PASSWORD_MAX).contains(&len) { return false; }
        let mut bytes = [0u8; 7];
        ws::word_bytes(b, &mut bytes);
        let from = k * 7;
        let n = (len.saturating_sub(from)).min(7);
        self.password[from..from + n].copy_from_slice(&bytes[..n]);
        self.password_len = len;
        true
    }

    fn why_part(&self, part: u64) -> u64 {
        let why = self.why.as_bytes();
        let from = (part as usize).saturating_mul(7);
        if part >= ws::WHY_PARTS || from >= why.len() { return ws::MISSING; }
        ws::bytes_word(&why[from..why.len().min(ws::WHY_BYTES)])
    }

    fn active_info(&self) -> u64 {
        let Some(t) = self.target else { return ws::MISSING };
        if !self.enabled { return ws::MISSING; }
        ws::Info { channel: t.bss.channel, rssi: t.rssi, security: security_to_ws(t.bss.security), ssid_len: t.bss.ssid_len.min(32), beacons: t.frames }.word()
    }

    fn active_ssid_part(&self, part: u64) -> u64 {
        let Some(t) = self.target else { return ws::MISSING };
        let ssid = t.bss.ssid();
        if !self.enabled || part >= ws::SSID_PARTS { return ws::MISSING; }
        let from = (part * 7) as usize;
        if from >= ssid.len() { return ws::MISSING; }
        ws::bytes_word(&ssid[from..])
    }

    fn network(&self, index: u64, part: u64) -> u64 {
        let Some(n) = self.seen.iter().flatten().nth(index as usize) else { return ws::MISSING };
        let b = &n.bss;
        let info = ws::Info {
            channel: b.channel, rssi: n.rssi, security: security_to_ws(b.security),
            ssid_len: b.ssid().len() as u8, beacons: n.frames,
        };
        ws::network_part(info, &b.bssid, b.ssid(), part)
    }
}

pub fn request(wifi: &mut Wifi, caller: u32, action: u64, a: u64, b: u64, now_ticks: u64) -> u64 {
    let spindle = sex_pdx::app_catalog::SPINDLE_TARGETS.contains(&caller);
    if !(caller == 3 || caller == 6 || spindle) {
        sex_pdx::serial_record!("[wifi.status.denied] caller_pd={}", caller);
        return ws::REFUSED;
    }
    let w = wifi;
    match action {
        ws::STATE => w.state().word(),
        ws::SCAN if caller != 6 => { w.rescan(now_ticks); w.state().word() }
        ws::RADIO if caller != 6 => { w.set_enabled(a != 0); w.state().word() }
        ws::NETWORK => w.network(a, b),
        ws::ACTIVE => match a {
            ws::ACTIVE_INFO => w.active_info(),
            ws::ACTIVE_IP4 => ws::ip4_word(w.dhcp_ip.unwrap_or([0; 4]), w.dhcp_ip.is_some() || w.link_up()),
            p if (ws::ACTIVE_SSID..ws::ACTIVE_SSID + ws::SSID_PARTS).contains(&p) => w.active_ssid_part(p - ws::ACTIVE_SSID),
            _ => ws::MISSING,
        },
        ws::JOIN if caller != 6 => {
            if w.needs_password(a) { return ws::NEEDS_PASSWORD; }
            w.request_join(a, now_ticks);
            w.state().word()
        }
        ws::LEAVE if caller != 6 => { w.leave(); w.state().word() }
        ws::TUNE if spindle => w.state().word(),
        ws::WHY => w.why_part(a),
        ws::PASSWORD if caller != 6 => if w.password_part(a, b) { w.state().word() } else { ws::REFUSED },
        _ => ws::REFUSED,
    }
}
