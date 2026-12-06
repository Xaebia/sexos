//! A station on a Realtek RTL8852CE (`sex_wifi_rtw::driver::Driver`): what
//! mac80211 and wpa_supplicant do above rtw89, with this crate's frame
//! helpers (`ieee80211`) and supplicant (`eapol`): the scan's networks, open
//! system authentication and association, the WPA2-PSK 4-way handshake with
//! the keys put into the chip's security CAM, and the data path (Ethernet
//! to 802.11 and back, CCMP done by the chip: the header and MIC taken off
//! and the PN checked here, as mac80211 does for RX_FLAG_DECRYPTED frames).
//!
//! The chip's own driver core is `sex-wifi-rtw` (GPL-2.0-or-later OR MIT);
//! this glue sits here because the supplicant does (GPL-3.0-only).

use crate::ccmp;
use crate::crypto;
use crate::eapol::{self, Akm, Supplicant};
use crate::ieee80211::{self as w, Bss, Security};
use sex_wifi_rtw::chan::{Band, Bw, Chan};
use sex_wifi_rtw::driver::{Driver, Event, Refused};
use sex_wifi_rtw::join;
use sex_wifi_rtw::pcie::Dma;
use sex_wifi_rtw::scan::{self, ScanChannel};
use sex_wifi_rtw::tx::{Cipher, TxKey, TxMeta};
use sex_wifi_rtw::Mmio;

/// Networks kept from scans.
pub const MAX_NETWORKS: usize = 32;
/// Frames kept from one poll for the state machine (management, EAPOL).
const INBOX: usize = 4;
const INBOX_BYTES: usize = 1600;
/// The largest Ethernet frame handed up or taken.
pub const MAX_ETHERNET: usize = 1514;
/// Authentication and association: how long one try waits (us), and tries
/// (mac80211's IEEE80211_AUTH_TIMEOUT 200 ms / IEEE80211_AUTH_MAX_TRIES 3,
/// IEEE80211_ASSOC_TIMEOUT 200 ms / IEEE80211_ASSOC_MAX_TRIES 3).
const MLME_TIMEOUT_US: u64 = 200_000;
const MLME_TRIES: u8 = 3;
/// The handshake must finish within this (wpa_supplicant's 10 s EAPOL timeout).
const HANDSHAKE_US: u64 = 10_000_000;
const LLC_EAPOL: [u8; 8] = [0xaa, 0xaa, 0x03, 0, 0, 0, 0x88, 0x8e];
const FC_PROTECTED: u16 = 0x4000;
/// Probe request rates (`ieee80211_build_preq_ies` for a 2.4 / 5 GHz band
/// without HT: the band's legacy rates).
pub const BAND_IES: [&[u8]; 3] = [
    &[1, 8, 0x82, 0x84, 0x8b, 0x96, 0x0c, 0x12, 0x18, 0x24, 50, 4, 0x30, 0x48, 0x60, 0x6c],
    &[1, 8, 0x8c, 0x12, 0x98, 0x24, 0xb0, 0x48, 0x60, 0x6c],
    &[1, 8, 0x8c, 0x12, 0x98, 0x24, 0xb0, 0x48, 0x60, 0x6c],
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// The chip is coming up.
    Starting,
    Scanning,
    /// Up, not connected.
    Idle,
    /// `Driver::connect` running (channel, BSS, station, calibration).
    Joining,
    Authenticating,
    Associating,
    /// Associated, the 4-way handshake running (WPA2) or the keys going in.
    Handshake,
    Connected,
    /// The last join failed (`why`), or the chip did.
    Failed,
    /// The radio is off.
    Off,
}

#[derive(Clone, Copy, Debug)]
pub struct Seen {
    pub bss: Bss,
    pub rssi: i8,
    pub heard_on: u8,
    pub band: Band,
    pub frames: u16,
}

#[derive(Clone, Copy)]
struct Inbox { len: [u16; INBOX], bytes: [[u8; INBOX_BYTES]; INBOX], n: usize }

/// Counters for the log.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub rx_data: u32,
    pub tx_data: u32,
    pub tx_failed: u32,
    pub replays: u32,
    pub not_decrypted: u32,
    pub eapol_in: u32,
    pub eapol_out: u32,
    pub keys: u32,
    pub tx_acked: u32,
    pub tx_lost: u32,
}

pub struct Station<'a> {
    pub phase: Phase,
    me: [u8; 6],
    channels: &'a [ScanChannel],
    networks: [Option<Seen>; MAX_NETWORKS],
    pub scans: u16,
    target: Option<Seen>,
    pmk: Option<[u8; 32]>,
    snonce: [u8; 32],
    sup: Option<Supplicant>,
    seq: u16,
    tx_pn: u64,
    rx_pn: u64,
    group_rx_pn: [u64; 4],
    ptk_hw: Option<u8>,
    gtk_hw: Option<u8>,
    keys: eapol::Install,
    keys_pending: bool,
    deadline: u64,
    tries: u8,
    pub why: &'static str,
    pub aid: u16,
    inbox: Inbox,
    settled: bool,
    pub counts: Counts,
}

const fn freq_band(b: Band) -> u8 { match b { Band::G2 => 0, Band::G5 => 1, Band::G6 => 2 } }

impl<'a> Station<'a> {
    /// `channels`: what a scan visits (`scan_chan::default_channels`).
    pub fn new(me: [u8; 6], channels: &'a [ScanChannel]) -> Self {
        Self {
            phase: Phase::Starting, me, channels, networks: [None; MAX_NETWORKS], scans: 0, target: None, pmk: None,
            snonce: [0; 32], sup: None, seq: 0, tx_pn: 0, rx_pn: 0, group_rx_pn: [0; 4], ptk_hw: None, gtk_hw: None,
            keys: eapol::Install::default(), keys_pending: false, deadline: 0, tries: 0, why: "", aid: 0,
            inbox: Inbox { len: [0; INBOX], bytes: [[0; INBOX_BYTES]; INBOX], n: 0 }, settled: false,
            counts: Counts::default(),
        }
    }

    pub fn me(&self) -> [u8; 6] { self.me }
    pub fn networks(&self) -> impl Iterator<Item = &Seen> { self.networks.iter().flatten() }
    pub fn target(&self) -> Option<&Seen> { self.target.as_ref() }
    pub fn up(&self) -> bool { self.phase == Phase::Connected }
    /// Encrypted (keys in), as opposed to an open network.
    pub fn protected(&self) -> bool { self.ptk_hw.is_some() }

    /// Starts a scan of every channel (`rtw89_ops_hw_scan`, wildcard SSID).
    pub fn scan(&mut self, drv: &mut Driver<'a>) -> Result<(), Refused> {
        drv.scan(scan::Request::wildcard(self.channels, BAND_IES, &[]))?;
        self.scans = self.scans.wrapping_add(1);
        if !matches!(self.phase, Phase::Connected | Phase::Handshake) { self.phase = Phase::Scanning; }
        Ok(())
    }

    /// Joins network `index` of the scans. WPA2-PSK takes `passphrase`;
    /// `snonce` is fresh randomness for the handshake.
    pub fn join(&mut self, drv: &mut Driver<'a>, index: usize, passphrase: &[u8], snonce: [u8; 32]) -> Result<(), &'static str> {
        let n = *self.networks().nth(index).ok_or("no_such_network")?;
        let pmk = match n.bss.security {
            Security::Open => None,
            Security::Wpa2Personal | Security::Wpa3Transition => {
                if !(8..=63).contains(&passphrase.len()) { return Err("passphrase_length"); }
                if !(n.bss.rsn.pairwise_ccmp && n.bss.rsn.group_ccmp) { return Err("cipher_not_ccmp"); }
                Some(crypto::psk_from_passphrase(passphrase, n.bss.ssid()))
            }
            // SAE is done by the Intel path only.
            _ => return Err("security_unsupported"),
        };
        let ch = n.bss.channel.max(n.heard_on);
        let chan = Chan::new(n.band, ch, Bw::B20, ch).map_err(|_| "bad_channel")?;
        let basic = if n.band == Band::G2 { n.bss.basic_cck as u32 | (n.bss.basic_ofdm as u32) << 4 } else { n.bss.basic_ofdm as u32 };
        let bss = join::Bss { bssid: n.bss.bssid, aid: 0, beacon_int: n.bss.beacon_interval.max(1), dtim_period: n.bss.dtim_period.max(1),
            ..join::Bss::default() };
        drv.connect(chan, bss, self.sta_info(&n), basic).map_err(|_| "chip_busy")?;
        self.target = Some(n);
        self.pmk = pmk;
        self.snonce = snonce;
        self.sup = None;
        self.ptk_hw = None;
        self.gtk_hw = None;
        self.keys_pending = false;
        self.tx_pn = 0;
        self.rx_pn = 0;
        self.group_rx_pn = [0; 4];
        self.phase = Phase::Joining;
        self.why = "";
        self.settled = false;
        Ok(())
    }

    /// `link_sta` as mac80211 fills it for a legacy (non-HT) association:
    /// the AP's rates in the band's order.
    fn sta_info(&self, n: &Seen) -> join::StaInfo {
        let mut s = join::StaInfo::new(n.bss.bssid);
        s.wme = false;
        s.supp_rates = if n.band == Band::G2 { n.bss.rates as u32 } else { (n.bss.rates >> 4) as u32 };
        s
    }

    /// Leaves the network (deauthentication, then the chip's station down).
    pub fn leave(&mut self, drv: &mut Driver<'a>, m: &mut impl Mmio, dma: &mut impl Dma) {
        if let Some(t) = self.target {
            if matches!(self.phase, Phase::Associating | Phase::Handshake | Phase::Connected) {
                let mut f = [0u8; 26];
                f[..2].copy_from_slice(&0x00c0u16.to_le_bytes());
                f[4..10].copy_from_slice(&t.bss.bssid);
                f[10..16].copy_from_slice(&self.me);
                f[16..22].copy_from_slice(&t.bss.bssid);
                f[22..24].copy_from_slice(&(self.next_seq() << 4).to_le_bytes());
                f[24..26].copy_from_slice(&3u16.to_le_bytes()); // WLAN_REASON_DEAUTH_LEAVING
                let _ = drv.send(m, dma, &f, &TxMeta::default(), 0);
            }
        }
        let _ = drv.disconnect();
        self.down("left");
        self.phase = Phase::Idle;
    }

    fn down(&mut self, why: &'static str) {
        self.target = None;
        self.sup = None;
        self.pmk = None;
        self.ptk_hw = None;
        self.gtk_hw = None;
        self.keys_pending = false;
        self.phase = Phase::Failed;
        self.why = why;
    }

    fn next_seq(&mut self) -> u16 { self.seq = (self.seq + 1) & 0xfff; self.seq }

    /// One Ethernet frame to the AP. False when it could not be queued.
    pub fn send(&mut self, drv: &mut Driver<'a>, m: &mut impl Mmio, dma: &mut impl Dma, ethernet: &[u8]) -> bool {
        if self.phase != Phase::Connected { return false; }
        let Some(t) = self.target else { return false };
        let mut out = [0u8; MAX_ETHERNET + 32];
        let seq = self.next_seq();
        let Some((_, total)) = w::from_ethernet(ethernet, &t.bss.bssid, seq, &mut out) else { return false };
        let meta = match self.ptk_hw {
            Some(hw) => {
                // G1: the Protected bit is set by the host; the chip inserts
                // the CCMP header (hw_sec_hdr) and the MIC.
                let fc = u16::from_le_bytes([out[0], out[1]]) | FC_PROTECTED;
                out[..2].copy_from_slice(&fc.to_le_bytes());
                self.tx_pn += 1;
                TxMeta { key: Some(TxKey { cipher: Cipher::Ccmp, keyidx: 0, hw_key_idx: hw, pn: self.tx_pn }), ..TxMeta::default() }
            }
            None => TxMeta::default(),
        };
        let ok = drv.send(m, dma, &out[..total], &meta, 1).is_ok();
        if ok { self.counts.tx_data += 1 } else { self.counts.tx_failed += 1 }
        ok
    }

    fn send_eapol(&mut self, drv: &mut Driver<'a>, m: &mut impl Mmio, dma: &mut impl Dma, frame: &[u8]) {
        let Some(t) = self.target else { return };
        let mut eth = [0u8; 14 + eapol::MAX_FRAME];
        eth[..6].copy_from_slice(&t.bss.bssid);
        eth[6..12].copy_from_slice(&self.me);
        eth[12..14].copy_from_slice(&[0x88, 0x8e]);
        eth[14..14 + frame.len()].copy_from_slice(frame);
        let mut out = [0u8; 14 + eapol::MAX_FRAME + 32];
        let seq = self.next_seq();
        let Some((_, total)) = w::from_ethernet(&eth[..14 + frame.len()], &t.bss.bssid, seq, &mut out) else { return };
        // ieee80211_tx_control_port: no encryption before the pairwise key is in.
        let meta = TxMeta { port_ctrl: true, ..TxMeta::default() };
        if drv.send(m, dma, &out[..total], &meta, 2).is_ok() { self.counts.eapol_out += 1; }
    }

    fn send_mgmt(&mut self, drv: &mut Driver<'a>, m: &mut impl Mmio, dma: &mut impl Dma) {
        let Some(t) = self.target else { return };
        let mut f = [0u8; 256];
        let seq = self.next_seq();
        let n = match self.phase {
            Phase::Authenticating => w::auth(&mut f, &t.bss.bssid, &self.me, seq, 0, 1, 0, &[]),
            Phase::Associating => {
                let mut rsn = [0u8; 32];
                let rl = if self.pmk.is_some() { w::own_rsn(false, &mut rsn) } else { 0 };
                w::assoc_request(&mut f, &t.bss, &self.me, seq, &rsn[..rl], &[], &[])
            }
            _ => return,
        };
        let _ = drv.send(m, dma, &f[..n], &TxMeta::default(), 3);
    }

    /// Runs the driver and this station; Ethernet frames for the host go to
    /// `rx`. Returns how long the caller may wait.
    pub fn poll(&mut self, drv: &mut Driver<'a>, m: &mut impl Mmio, dma: &mut impl Dma, now_us: u64,
        rx: &mut impl FnMut(&[u8])) -> u32
    {
        let wait = {
            let st = &mut *self;
            drv.poll(m, dma, now_us, &mut |e| st.event(e, rx))
        };
        self.after(drv, m, dma, now_us);
        if self.inbox.n > 0 || self.settled { 0 } else { wait }
    }

    fn event(&mut self, e: Event<'_>, rx: &mut impl FnMut(&[u8])) {
        match e {
            Event::Ready => if self.phase == Phase::Starting { self.phase = Phase::Idle },
            Event::Failed(_) => self.down("chip_failed"),
            Event::ScanFrame(f) => self.heard(&f),
            Event::ScanDone(_) => if self.phase == Phase::Scanning { self.phase = Phase::Idle },
            Event::Settled => self.settled = true,
            Event::KeyFailed => self.down("key_no_slot"),
            Event::Frame(d, bytes) => self.frame(d.hw_dec && !d.sw_dec && !d.icv_err, bytes, rx),
            Event::TxDone { acked, .. } => if acked { self.counts.tx_acked += 1 } else { self.counts.tx_lost += 1 },
        }
    }

    fn heard(&mut self, f: &scan::ScanFrame<'_>) {
        if !f.is_bss() || f.bytes.len() < 4 { return; }
        let Some(bss) = w::parse_bss(&f.bytes[..f.bytes.len() - 4]) else { return };
        let rssi = f.signal.map_or(-100, |s| s.signal);
        let seen = Seen { bss, rssi, heard_on: f.channel, band: f.band, frames: 1 };
        if let Some(n) = self.networks.iter_mut().flatten().find(|n| n.bss.bssid == bss.bssid) {
            *n = Seen { frames: n.frames.saturating_add(1), ..seen };
            return;
        }
        if let Some(slot) = self.networks.iter_mut().find(|n| n.is_none()) { *slot = Some(seen); }
    }

    /// A received frame (FCS last). `decrypted`: the chip took CCMP off.
    fn frame(&mut self, decrypted: bool, bytes: &[u8], rx: &mut impl FnMut(&[u8])) {
        if bytes.len() < 28 { return; }
        let f = &bytes[..bytes.len() - 4];
        let fc = u16::from_le_bytes([f[0], f[1]]);
        let Some(t) = self.target else { return };
        if f[10..16] != t.bss.bssid && f[16..22] != t.bss.bssid { return; }
        match (fc >> 2) & 3 {
            0 => self.keep(f),
            2 => {
                let Some(h) = w::data_header_len(f) else { return };
                let body = if fc & FC_PROTECTED != 0 {
                    if !decrypted { self.counts.not_decrypted += 1; return; }
                    let Some((pn, keyid)) = ccmp::parse_ccmp_header(&f[h..]) else { return };
                    let last = if f[4] & 1 == 0 { &mut self.rx_pn } else { &mut self.group_rx_pn[keyid as usize & 3] };
                    if pn <= *last { self.counts.replays += 1; return; }
                    *last = pn;
                    if f.len() < h + 16 { return; }
                    &f[h + 8..f.len() - 8]
                } else { &f[h..] };
                if body.len() >= 8 && body[..8] == LLC_EAPOL {
                    self.counts.eapol_in += 1;
                    let mut b = [0u8; INBOX_BYTES];
                    let n = body.len().min(INBOX_BYTES - h);
                    b[..h].copy_from_slice(&f[..h]);
                    b[h..h + n].copy_from_slice(&body[..n]);
                    self.keep(&b[..h + n]);
                    return;
                }
                // Data before the port is open is dropped (the 802.1X controlled port).
                if self.phase != Phase::Connected { return; }
                let mut eth = [0u8; MAX_ETHERNET];
                if let Some(n) = w::to_ethernet(&f[..h], body, &mut eth) {
                    self.counts.rx_data += 1;
                    rx(&eth[..n]);
                }
            }
            _ => {}
        }
    }

    fn keep(&mut self, f: &[u8]) {
        if self.inbox.n == INBOX || f.len() > INBOX_BYTES { return; }
        let i = self.inbox.n;
        self.inbox.bytes[i][..f.len()].copy_from_slice(f);
        self.inbox.len[i] = f.len() as u16;
        self.inbox.n += 1;
    }

    /// The state machine, after the driver ran.
    fn after(&mut self, drv: &mut Driver<'a>, m: &mut impl Mmio, dma: &mut impl Dma, now: u64) {
        // Made before the efuse was read: the card's address once it is.
        if self.me == [0; 6] && self.phase != Phase::Starting { self.me = drv.vif.mac_addr; }
        let inbox = self.inbox;
        self.inbox.n = 0;
        for i in 0..inbox.n {
            let f = &inbox.bytes[i][..inbox.len[i] as usize];
            if self.target.is_none() { break; }
            if let Some(reason) = w::parse_disconnect(f) {
                let _ = reason;
                let _ = drv.disconnect();
                self.down("ap_disconnected");
                return;
            }
            match self.phase {
                Phase::Authenticating => if let Some(a) = w::parse_auth(f) {
                    if a.transaction != 2 { continue; }
                    if a.status != 0 { let _ = drv.disconnect(); self.down("auth_refused"); return; }
                    self.phase = Phase::Associating;
                    self.tries = 0;
                    self.deadline = 0;
                },
                Phase::Associating => if let Some(a) = w::parse_assoc_response(f) {
                    if a.status != 0 { let _ = drv.disconnect(); self.down("assoc_refused"); return; }
                    self.aid = a.aid;
                    let sta = self.sta_info(&self.target.unwrap());
                    if drv.associated(a.aid, sta).is_err() { self.down("chip_busy"); return; }
                    self.phase = Phase::Handshake;
                    self.settled = false;
                    self.deadline = now + HANDSHAKE_US;
                    if let (Some(pmk), Some(t)) = (self.pmk, self.target) {
                        let mut own = [0u8; 32];
                        let n = w::own_rsn(false, &mut own);
                        self.sup = Some(Supplicant::new(Akm::Psk, pmk, t.bss.bssid, self.me, self.snonce, &own[..n], t.bss.rsn_element()));
                    }
                },
                Phase::Handshake | Phase::Connected => {
                    let Some(h) = w::data_header_len(f) else { continue };
                    let Some(sup) = self.sup.as_mut() else { continue };
                    let mut reply = [0u8; eapol::MAX_FRAME];
                    match sup.receive(&f[h + 8..], &mut reply) {
                        Ok((n, install)) => {
                            if n > 0 { self.send_eapol(drv, m, dma, &reply[..n]); }
                            if install.pairwise.is_some() || install.group.is_some() {
                                self.keys = install;
                                self.keys_pending = true;
                            }
                        }
                        Err(_) if self.phase == Phase::Handshake => { let _ = drv.disconnect(); self.down("handshake_failed"); return; }
                        Err(_) => {}
                    }
                }
                _ => {}
            }
        }
        let settled = core::mem::replace(&mut self.settled, false);
        match self.phase {
            Phase::Joining if settled => {
                self.phase = Phase::Authenticating;
                self.tries = 0;
                self.deadline = 0;
            }
            Phase::Handshake if settled && self.pmk.is_none() => self.phase = Phase::Connected,
            _ => {}
        }
        // Keys go in once the chip is idle (one at a time: each settles).
        if self.keys_pending && !drv.busy() {
            if let Some(tk) = self.keys.pairwise.take() {
                match drv.add_key(Cipher::Ccmp, 0, true, &tk) {
                    Ok(hw) => { self.ptk_hw = Some(hw); self.counts.keys += 1; }
                    Err(_) => { let _ = drv.disconnect(); self.down("key_refused"); return; }
                }
            } else if let Some(g) = self.keys.group.take() {
                match drv.add_key(Cipher::Ccmp, g.id, false, &g.key) {
                    Ok(hw) => { self.gtk_hw = Some(hw); self.counts.keys += 1; self.group_rx_pn[g.id as usize & 3] = g.rsc; }
                    Err(_) => { let _ = drv.disconnect(); self.down("key_refused"); return; }
                }
            } else {
                self.keys_pending = false;
                if self.phase == Phase::Handshake && self.ptk_hw.is_some() { self.phase = Phase::Connected; }
            }
        }
        // Retries and timeouts.
        match self.phase {
            Phase::Authenticating | Phase::Associating if now >= self.deadline => {
                if self.tries == MLME_TRIES {
                    let _ = drv.disconnect();
                    self.down(if self.phase == Phase::Authenticating { "auth_timeout" } else { "assoc_timeout" });
                    return;
                }
                self.tries += 1;
                self.deadline = now + MLME_TIMEOUT_US;
                self.send_mgmt(drv, m, dma);
            }
            Phase::Handshake if now >= self.deadline => { let _ = drv.disconnect(); self.down("handshake_timeout"); }
            _ => {}
        }
    }

    /// The band byte of the joined channel (for status lines).
    pub fn band_index(&self) -> u8 { self.target.map_or(0, |t| freq_band(t.band)) }
}
