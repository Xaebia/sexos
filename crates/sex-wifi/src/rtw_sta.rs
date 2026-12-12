//! A station on a Realtek RTL8852CE (`sex_wifi_rtw::driver::Driver`): what
//! mac80211 and wpa_supplicant do above rtw89, with this crate's frame
//! helpers (`ieee80211`) and supplicant (`eapol`): the scan's networks, open
//! system authentication and association with the chip's HT / VHT / HE
//! capabilities (`sex_wifi_rtw::caps`: the connection mode and channel width
//! mac80211 picks, the association request's elements, the capabilities
//! agreed from the response), the AP's WMM / MU EDCA parameters for the chip,
//! the WPA2-PSK 4-way handshake with the keys put into the chip's security
//! CAM, and the data path (Ethernet to QoS data on the frame's TID and back,
//! CCMP done by the chip: the header and MIC taken off and the PN checked
//! here, as mac80211 does for RX_FLAG_DECRYPTED frames), with block-ack
//! sessions both ways and the RX reorder buffer (`rtw_agg`).
//!
//! The chip's own driver core is `sex-wifi-rtw` (GPL-2.0-or-later OR MIT);
//! this glue sits here because the supplicant does (GPL-3.0-only).

use crate::ccmp;
use crate::crypto;
use crate::eapol::{self, Akm, Supplicant};
use crate::ieee80211::{self as w, Bss, Security};
use crate::rtw_agg::{self as agg, Back, Reorder, ReorderStore, RxAgg, TxAgg, TxState};
use sex_wifi_rtw::caps::{self, Agreed, ApElems, Chandef, Conn, Own};
use sex_wifi_rtw::chan::Band;
use sex_wifi_rtw::driver::{Driver, Event, Refused};
use sex_wifi_rtw::join;
use sex_wifi_rtw::pcie::Dma;
use sex_wifi_rtw::qos::{Ampdu, TxQueueParams, NUM_ACS};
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
/// Authentication and association for a driver that reports TX status
/// (mac80211 mlme.c at 007722b8211f): a try waits IEEE80211_AUTH_TIMEOUT_LONG /
/// IEEE80211_ASSOC_TIMEOUT_LONG (HZ / 2) after it is sent, then
/// IEEE80211_AUTH_TIMEOUT_SHORT / _ASSOC_TIMEOUT_SHORT (HZ / 10) from its ACK,
/// and is tried again at once when it was not acked; IEEE80211_AUTH_MAX_TRIES /
/// IEEE80211_ASSOC_MAX_TRIES 3. (mac80211 rounds the long wait up to a whole
/// second of jiffies, `round_jiffies_up`; not done here.)
const MLME_WAIT_SENT_US: u64 = 500_000;
const MLME_WAIT_ACKED_US: u64 = 100_000;
const MLME_TRIES: u8 = 3;
/// `local->hw.conf.listen_interval`: rtw89 leaves `max_listen_interval` 0,
/// which mac80211 makes 5 (main.c `ieee80211_register_hw`).
const LISTEN_INTERVAL: u16 = 5;
/// G3: the handshake must finish within this (wpa_supplicant's EAPOL
/// timeout, not verified against its source: a guess).
const HANDSHAKE_US: u64 = 10_000_000;
/// TxDone cookies: data, EAPOL, authentication / association, block-ack actions.
const COOKIE_DATA: u32 = 1;
const COOKIE_EAPOL: u32 = 2;
const COOKIE_MLME: u32 = 3;
const COOKIE_BACK: u32 = 4;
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
    /// The HT / VHT / HE / WMM elements and rates of its last beacon or
    /// probe response, and its capability field.
    pub elems: ApElems,
    pub capab: u16,
}

/// The connection as mac80211 set it up (`link->u.mgd.conn`, the channel)
/// and what the association agreed.
#[derive(Clone, Copy, Debug)]
struct Link {
    own: Own,
    conn: Conn,
    chandef: Chandef,
    agreed: Option<Agreed>,
    /// `sdata->wmm_acm`.
    acm: u8,
}

#[derive(Clone, Copy)]
struct Inbox { len: [u16; INBOX], bytes: [[u8; INBOX_BYTES]; INBOX], n: usize }

impl Inbox {
    fn keep(&mut self, f: &[u8]) {
        if self.n == INBOX || f.len() > INBOX_BYTES { return; }
        let i = self.n;
        self.bytes[i][..f.len()].copy_from_slice(f);
        self.len[i] = f.len() as u16;
        self.n += 1;
    }
}

/// The last CCMP packet numbers received (pairwise, and per group key id).
#[derive(Clone, Copy, Debug, Default)]
struct Pn { rx: u64, group: [u64; 4] }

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
    /// Block-ack sessions set up (we as recipient / originator), and frames
    /// a reorder slot could not keep.
    pub rx_sessions: u32,
    pub tx_sessions: u32,
    pub reorder_dropped: u32,
    pub amsdu_subframes: u32,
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
    pn: Pn,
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
    link: Option<Link>,
    /// The time of the current poll (mac80211's jiffies).
    now: u64,
    /// `sta->tid_seq[tid]` (the next sequence number of QoS data per TID).
    tid_seq: [u16; 16],
    tx_agg: [TxAgg; 8],
    rx_agg: [Option<RxAgg>; 8],
    /// `ampdu_mlme.unexpected_agg`, `dialog_token_allocator`.
    unexpected: u8,
    /// TIDs owed a DELBA for block-ack data without a session (sent after
    /// the driver ran: `ieee80211_send_delba` from the RX path).
    delba_due: u8,
    dialog: u8,
    reorder: &'a mut ReorderStore,
}

const fn freq_band(b: Band) -> u8 { match b { Band::G2 => 0, Band::G5 => 1, Band::G6 => 2 } }

impl<'a> Station<'a> {
    /// `channels`: what a scan visits (`scan_chan::default_channels`);
    /// `reorder`: the frames block-ack sessions hold back (a static).
    pub fn new(me: [u8; 6], channels: &'a [ScanChannel], reorder: &'a mut ReorderStore) -> Self {
        Self {
            phase: Phase::Starting, me, channels, networks: [None; MAX_NETWORKS], scans: 0, target: None, pmk: None,
            snonce: [0; 32], sup: None, seq: 0, tx_pn: 0, pn: Pn::default(), ptk_hw: None, gtk_hw: None,
            keys: eapol::Install::default(), keys_pending: false, deadline: 0, tries: 0, why: "", aid: 0,
            inbox: Inbox { len: [0; INBOX], bytes: [[0; INBOX_BYTES]; INBOX], n: 0 }, settled: false,
            counts: Counts::default(), link: None, now: 0, tid_seq: [0; 16], tx_agg: [TxAgg::NEW; 8], rx_agg: [None; 8],
            unexpected: 0, delba_due: 0, dialog: 0, reorder,
        }
    }

    /// The connection mode and channel width in use (for status lines).
    pub fn conn(&self) -> Option<(caps::Mode, sex_wifi_rtw::chan::Bw)> { self.link.map(|l| (l.conn.mode, l.chandef.width)) }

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
        // ieee80211_prep_channel: our mode and the AP's channel, its width
        // cut to what both sides can do (6 GHz is not handled).
        let (tx_nss, rx_nss) = drv.nss();
        let own = Own::rtl8852c(n.band, tx_nss, rx_nss);
        let (conn, chandef) = caps::determine(&own, ch, &n.elems).map_err(|e| match e {
            caps::CapError::SixGhz => "six_ghz_unsupported",
            caps::CapError::Channel => "bad_channel",
        })?;
        let chan = chandef.chan().ok_or("bad_channel")?;
        let basic = if n.band == Band::G2 { n.bss.basic_cck as u32 | (n.bss.basic_ofdm as u32) << 4 } else { n.bss.basic_ofdm as u32 };
        let bss = join::Bss { bssid: n.bss.bssid, aid: 0, beacon_int: n.bss.beacon_interval.max(1), dtim_period: n.bss.dtim_period.max(1),
            ..join::Bss::default() };
        drv.connect(chan, bss, self.sta_info(&n), basic).map_err(|_| "chip_busy")?;
        self.link = Some(Link { own, conn, chandef, agreed: None, acm: 0 });
        self.tid_seq = [0; 16];
        self.tx_agg = [TxAgg::NEW; 8];
        self.drop_rx_sessions();
        self.unexpected = 0;
        self.target = Some(n);
        self.pmk = pmk;
        self.snonce = snonce;
        self.sup = None;
        self.ptk_hw = None;
        self.gtk_hw = None;
        self.keys_pending = false;
        self.tx_pn = 0;
        self.pn = Pn::default();
        self.phase = Phase::Joining;
        self.why = "";
        self.settled = false;
        Ok(())
    }

    /// `link_sta` as mac80211 adds the AP (station NONE, before the
    /// association agreed anything): the AP's rates in the band's order.
    fn sta_info(&self, n: &Seen) -> join::StaInfo {
        let mut s = join::StaInfo::new(n.bss.bssid);
        s.wme = false;
        s.supp_rates = if n.band == Band::G2 { n.bss.rates as u32 } else { (n.bss.rates >> 4) as u32 };
        s
    }

    fn drop_rx_sessions(&mut self) {
        for a in self.rx_agg.iter_mut() {
            if let Some(r) = a.take() { self.reorder.free(r.store); }
        }
    }

    /// The AP is HT, VHT or HE (block ack possible) / HE (ADDBA extension).
    fn peer_ht_or_he(&self) -> bool {
        self.link.and_then(|l| l.agreed).is_some_and(|a| a.ht.supported || a.vht.supported || a.he.has_he)
    }
    fn peer_he(&self) -> bool { self.link.and_then(|l| l.agreed).is_some_and(|a| a.he.has_he) }
    fn wme(&self) -> bool { self.link.and_then(|l| l.agreed).is_some_and(|a| a.wme) }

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
        self.link = None;
        self.drop_rx_sessions();
        self.tx_agg = [TxAgg::NEW; 8];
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
        let ok = self.send_data(drv, m, dma, ethernet, false, COOKIE_DATA);
        if ok { self.counts.tx_data += 1 } else { self.counts.tx_failed += 1 }
        ok
    }

    /// An Ethernet frame as 802.11 data (`ieee80211_subif_start_xmit`):
    /// QoS data on the frame's TID with that TID's sequence number when the
    /// AP has WMM, plain data with the interface's otherwise; CCMP by the
    /// chip once the pairwise key is in (not for the control port before
    /// it); IEEE80211_TX_CTL_AMPDU while the TID's BA session runs.
    fn send_data(&mut self, drv: &mut Driver<'a>, m: &mut impl Mmio, dma: &mut impl Dma, ethernet: &[u8], control_port: bool,
        cookie: u32) -> bool
    {
        let Some(t) = self.target else { return false };
        let mut out = [0u8; MAX_ETHERNET + 32];
        let wme = self.wme();
        let tid = agg::select_tid(wme, control_port, ethernet, self.link.map_or(0, |l| l.acm));
        let built = if wme {
            let seq = self.tid_seq[tid as usize];
            self.tid_seq[tid as usize] = (seq + 1) & agg::SN_MASK;
            w::from_ethernet_qos(ethernet, &t.bss.bssid, seq, tid, &mut out)
        } else {
            let seq = self.next_seq();
            w::from_ethernet(ethernet, &t.bss.bssid, seq, &mut out)
        };
        let Some((_, total)) = built else { return false };
        let mut meta = TxMeta { tid, port_ctrl: control_port, ..TxMeta::default() };
        if let (Some(hw), false) = (self.ptk_hw, control_port && self.ptk_hw.is_none()) {
            // G1 (verified): mac80211 sets the Protected bit when a key is used
            // (tx.c, fast-xmit header build); the chip inserts the CCMP header
            // (hw_sec_hdr) and the MIC.
            let fc = u16::from_le_bytes([out[0], out[1]]) | FC_PROTECTED;
            out[..2].copy_from_slice(&fc.to_le_bytes());
            self.tx_pn += 1;
            meta.key = Some(TxKey { cipher: Cipher::Ccmp, keyidx: 0, hw_key_idx: hw, pn: self.tx_pn });
        }
        let mut start = false;
        if wme { (meta.ampdu, start) = self.check_agg(drv, m, dma, tid, control_port); }
        let ok = drv.send(m, dma, &out[..total], &meta, cookie).is_ok();
        // rtw89_core_ba_work runs after the frame is queued.
        if start { self.start_tx(drv, m, dma, tid); }
        ok
    }

    /// rtw89_core_txq_check_agg for a QoS data frame of `tid`: EAPOL stops
    /// the TID's session and forbids a new one for 4 s; otherwise a running
    /// session aggregates the frame and an idle TID asks for one
    /// (`ieee80211_start_tx_ba_session`, the ADDBA request going out once
    /// the frame is queued). The frame's IEEE80211_TX_CTL_AMPDU, and whether
    /// to send the ADDBA request.
    fn check_agg(&mut self, drv: &mut Driver<'a>, m: &mut impl Mmio, dma: &mut impl Dma, tid: u8, eapol: bool) -> (Option<u16>, bool) {
        let i = tid as usize & 7;
        let now = self.now;
        if self.tx_agg[i].forbid_until.is_some() { return (None, false); }
        if eapol {
            if let TxState::Operational { .. } = self.tx_agg[i].state {
                self.tx_agg[i].forbid_until = Some(now + agg::FORBID_BA_TIMER_US);
                self.stop_tx(drv, m, dma, tid, true);
            }
            return (None, false);
        }
        if self.tx_agg[i].block { return (None, false); }
        if let TxState::Operational { ref mut last_tx, .. } = self.tx_agg[i].state {
            // ieee80211_refresh_tx_agg_session_timer.
            *last_tx = now;
            return (drv.tx_ampdu(tid), false);
        }
        match agg::may_start(&self.tx_agg[i], tid, self.peer_ht_or_he(), now) {
            Ok(()) => return (None, true),
            Err(agg::StartError::Inval) => self.tx_agg[i].block = true,
            Err(_) => {}
        }
        (None, false)
    }

    /// ieee80211_tx_ba_session_handle_start with rtw89's TX_START_IMMEDIATE:
    /// the ADDBA request with the next sequence number of the TID.
    fn start_tx(&mut self, drv: &mut Driver<'a>, m: &mut impl Mmio, dma: &mut impl Dma, tid: u8) {
        let Some(t) = self.target else { return };
        self.dialog = self.dialog.wrapping_add(1);
        let token = self.dialog;
        let he = self.peer_he();
        let buf = agg::request_buf_size(he);
        let ssn = self.tid_seq[tid as usize];
        let a = &mut self.tx_agg[tid as usize];
        a.state = TxState::WaitResp { token, deadline: self.now + agg::ADDBA_RESP_INTERVAL_US };
        a.last_req = self.now;
        a.addba_req_num = a.addba_req_num.saturating_add(1);
        let mut f = [0u8; 40];
        let seq = self.next_seq();
        let n = agg::addba_request(&mut f, &t.bss.bssid, &self.me, &t.bss.bssid, seq, token, tid, ssn, buf, 0, he);
        // ieee80211_tx_skb_tid: on the TID's queue.
        let _ = drv.send(m, dma, &f[..n], &TxMeta { tid, ..TxMeta::default() }, COOKIE_BACK);
    }

    /// ___ieee80211_stop_tx_ba_session for a TID that asked or runs: the
    /// driver's TX_STOP, then a DELBA as initiator when we stopped it.
    fn stop_tx(&mut self, drv: &mut Driver<'a>, m: &mut impl Mmio, dma: &mut impl Dma, tid: u8, send_delba: bool) {
        let a = &mut self.tx_agg[tid as usize & 7];
        if a.state == TxState::Idle { return; }
        a.state = TxState::Idle;
        let _ = drv.ampdu(Ampdu::TxStop { tid });
        if send_delba { self.send_delba(drv, m, dma, tid, agg::WLAN_BACK_INITIATOR, agg::WLAN_REASON_QSTA_NOT_USE); }
    }

    fn send_delba(&mut self, drv: &mut Driver<'a>, m: &mut impl Mmio, dma: &mut impl Dma, tid: u8, initiator: u16, reason: u16) {
        let Some(t) = self.target else { return };
        let mut f = [0u8; 32];
        let seq = self.next_seq();
        let n = agg::delba(&mut f, &t.bss.bssid, &self.me, &t.bss.bssid, seq, tid, initiator, reason);
        let _ = drv.send(m, dma, &f[..n], &TxMeta::default(), COOKIE_BACK);
    }

    /// __ieee80211_stop_rx_ba_session: the driver's RX_STOP (the BA CAM
    /// entry), a DELBA as recipient when we end it, the held frames dropped.
    fn stop_rx(&mut self, drv: &mut Driver<'a>, m: &mut impl Mmio, dma: &mut impl Dma, tid: u8, delba_reason: Option<u16>) {
        let Some(r) = self.rx_agg[tid as usize & 7].take() else { return };
        let _ = drv.ampdu(Ampdu::RxStop { tid });
        if let Some(reason) = delba_reason { self.send_delba(drv, m, dma, tid, agg::WLAN_BACK_RECIPIENT, reason); }
        self.reorder.free(r.store);
    }

    fn send_eapol(&mut self, drv: &mut Driver<'a>, m: &mut impl Mmio, dma: &mut impl Dma, frame: &[u8]) {
        let Some(t) = self.target else { return };
        let mut eth = [0u8; 14 + eapol::MAX_FRAME];
        eth[..6].copy_from_slice(&t.bss.bssid);
        eth[6..12].copy_from_slice(&self.me);
        eth[12..14].copy_from_slice(&[0x88, 0x8e]);
        eth[14..14 + frame.len()].copy_from_slice(frame);
        // ieee80211_tx_control_port: priority 7, no encryption before the
        // pairwise key is in.
        if self.send_data(drv, m, dma, &eth[..14 + frame.len()], true, COOKIE_EAPOL) { self.counts.eapol_out += 1; }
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
                let Some(l) = self.link else { return };
                self.assoc_request(&mut f, &t, &l, seq, &rsn[..rl])
            }
            _ => return,
        };
        let _ = drv.send(m, dma, &f[..n], &TxMeta::default(), COOKIE_MLME);
    }

    /// ieee80211_send_assoc for a non-MLO station: ESS, privacy when the AP
    /// has it, short slot and short preamble on 2.4 GHz
    /// (`ieee80211_add_link_elems`), the listen interval, the SSID, then the
    /// link's elements with the RSN element before HT, and WMM information.
    fn assoc_request(&self, out: &mut [u8; 256], t: &Seen, l: &Link, seq: u16, rsn: &[u8]) -> usize {
        const ESS: u16 = 0x0001;
        const PRIVACY: u16 = 0x0010;
        const SHORT_PREAMBLE: u16 = 0x0020;
        const SHORT_SLOT_TIME: u16 = 0x0400;
        out[..2].copy_from_slice(&0x0000u16.to_le_bytes());
        out[2..4].fill(0);
        out[4..10].copy_from_slice(&t.bss.bssid);
        out[10..16].copy_from_slice(&self.me);
        out[16..22].copy_from_slice(&t.bss.bssid);
        out[22..24].copy_from_slice(&(seq << 4).to_le_bytes());
        let mut capab = ESS | if t.capab & PRIVACY != 0 { PRIVACY } else { 0 };
        if t.band == Band::G2 { capab |= SHORT_SLOT_TIME | SHORT_PREAMBLE; }
        out[24..26].copy_from_slice(&capab.to_le_bytes());
        out[26..28].copy_from_slice(&LISTEN_INTERVAL.to_le_bytes());
        let ssid = t.bss.ssid();
        out[28] = 0;
        out[29] = ssid.len() as u8;
        out[30..30 + ssid.len()].copy_from_slice(ssid);
        let n = 30 + ssid.len();
        n + caps::assoc_elems(&mut out[n..], &l.own, &l.conn, &t.elems, rsn)
    }

    /// Runs the driver and this station; Ethernet frames for the host go to
    /// `rx`. Returns how long the caller may wait.
    pub fn poll(&mut self, drv: &mut Driver<'a>, m: &mut impl Mmio, dma: &mut impl Dma, now_us: u64,
        rx: &mut impl FnMut(&[u8])) -> u32
    {
        self.now = now_us;
        let wait = {
            let st = &mut *self;
            drv.poll(m, dma, now_us, &mut |e| st.event(e, rx))
        };
        self.after(drv, m, dma, now_us);
        self.agg_timers(drv, m, dma, now_us, rx);
        if self.inbox.n > 0 || self.settled { return 0; }
        match self.next_timer() {
            Some(t) if t <= now_us => 0,
            Some(t) => wait.min((t - now_us).min(u32::MAX as u64) as u32),
            None => wait,
        }
    }

    /// The earliest block-ack timer (ADDBA response, reorder release,
    /// session timeouts, the forbid timer).
    fn next_timer(&self) -> Option<u64> {
        let tx = self.tx_agg.iter().flat_map(|a| {
            let st = match a.state {
                TxState::WaitResp { deadline, .. } => Some(deadline),
                TxState::Operational { timeout_tu, last_tx, .. } if timeout_tu != 0 => Some(last_tx + timeout_tu as u64 * agg::TU_US + 1),
                _ => None,
            };
            [st, a.forbid_until]
        }).flatten();
        let rx = self.rx_agg.iter().flatten().flat_map(|r| {
            let s = (r.timeout_tu != 0).then(|| r.last_rx + r.timeout_tu as u64 * agg::TU_US + 1);
            [r.release_at, s]
        }).flatten();
        tx.chain(rx).min()
    }

    /// The block-ack timers that are due: the ADDBA response timer
    /// (`sta_addba_resp_timer_expired`), the session timers
    /// (`sta_tx_agg_session_timer_expired`, `sta_rx_agg_session_timer_expired`),
    /// the reorder release (`sta_rx_agg_reorder_timer_expired`) and rtw89's
    /// forbid timer (`rtw89_core_forbid_ba_work`).
    fn agg_timers(&mut self, drv: &mut Driver<'a>, m: &mut impl Mmio, dma: &mut impl Dma, now: u64, rx: &mut impl FnMut(&[u8])) {
        if self.target.is_none() { return; }
        for tid in 0..8u8 {
            let a = self.tx_agg[tid as usize];
            if a.forbid_until.is_some_and(|t| now >= t) { self.tx_agg[tid as usize].forbid_until = None; }
            match a.state {
                TxState::WaitResp { deadline, .. } if now >= deadline => self.stop_tx(drv, m, dma, tid, true),
                TxState::Operational { timeout_tu, last_tx, .. } if timeout_tu != 0 && now > last_tx + timeout_tu as u64 * agg::TU_US => {
                    self.stop_tx(drv, m, dma, tid, true);
                }
                _ => {}
            }
            let Some(r) = self.rx_agg[tid as usize] else { continue };
            if r.timeout_tu != 0 && now > r.last_rx + r.timeout_tu as u64 * agg::TU_US {
                self.stop_rx(drv, m, dma, tid, Some(agg::WLAN_REASON_QSTA_TIMEOUT));
                continue;
            }
            if r.release_at.is_some_and(|t| now >= t) {
                // ieee80211_release_reorder_timeout: what is due goes up in order.
                let mut r2 = r;
                let open = self.phase == Phase::Connected;
                let (pn, counts, inbox) = (&mut self.pn, &mut self.counts, &mut self.inbox);
                r2.release(self.reorder, now, &mut |d, f| deliver(pn, counts, inbox, open, d, f, rx));
                self.rx_agg[tid as usize] = Some(r2);
            }
        }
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
            Event::TxDone { cookie, acked } => {
                if acked { self.counts.tx_acked += 1 } else { self.counts.tx_lost += 1 }
                // ieee80211_mgd_conn_tx_status: the authentication or
                // association request was acked (wait a short while for the
                // answer) or not (try again now).
                if cookie == COOKIE_MLME && matches!(self.phase, Phase::Authenticating | Phase::Associating) {
                    self.deadline = if acked { self.now + MLME_WAIT_ACKED_US } else { self.now };
                }
            }
        }
    }

    fn heard(&mut self, f: &scan::ScanFrame<'_>) {
        if !f.is_bss() || f.bytes.len() < 4 { return; }
        let Some(bss) = w::parse_bss(&f.bytes[..f.bytes.len() - 4]) else { return };
        let rssi = f.signal.map_or(-100, |s| s.signal);
        // The elements after the header, timestamp, interval and capability.
        let body = &f.bytes[..f.bytes.len() - 4];
        let (elems, capab) = if body.len() >= 36 {
            (ApElems::parse(&body[36..]), u16::from_le_bytes([body[34], body[35]]))
        } else { (ApElems::default(), 0) };
        let seen = Seen { bss, rssi, heard_on: f.channel, band: f.band, frames: 1, elems, capab };
        if let Some(n) = self.networks.iter_mut().flatten().find(|n| n.bss.bssid == bss.bssid) {
            *n = Seen { frames: n.frames.saturating_add(1), ..seen };
            return;
        }
        if let Some(slot) = self.networks.iter_mut().find(|n| n.is_none()) { *slot = Some(seen); }
    }

    /// A received frame (FCS last). `decrypted`: the chip took CCMP off.
    /// Management frames for the state machine are kept; QoS data of a TID
    /// with a block-ack session goes through its reorder buffer
    /// (`ieee80211_rx_reorder_ampdu`) before the PN check and delivery.
    fn frame(&mut self, decrypted: bool, bytes: &[u8], rx: &mut impl FnMut(&[u8])) {
        if bytes.len() < 28 { return; }
        let f = &bytes[..bytes.len() - 4];
        let fc = u16::from_le_bytes([f[0], f[1]]);
        let Some(t) = self.target else { return };
        if f[10..16] != t.bss.bssid && f[16..22] != t.bss.bssid { return; }
        let open = self.phase == Phase::Connected;
        match (fc >> 2) & 3 {
            0 => self.inbox.keep(f),
            2 => {
                const STYPE_QOS_DATA: u16 = 0x0080;
                const STYPE_NULLFUNC: u16 = 0x0040;
                const SCTL_FRAG: u16 = 0x000f;
                let Some(h) = w::data_header_len(f) else { return };
                if fc & STYPE_QOS_DATA == 0 || f[4] & 1 != 0 {
                    return deliver(&mut self.pn, &mut self.counts, &mut self.inbox, open, decrypted, f, rx);
                }
                let qc = f[h - 2 - if fc & 0x8000 != 0 { 4 } else { 0 }];
                let tid = qc & agg::QOS_CTL_TID_MASK;
                let ack_policy = qc & agg::QOS_CTL_ACK_POLICY_MASK;
                let Some(mut r) = self.rx_agg.get(tid as usize).copied().flatten() else {
                    if ack_policy == agg::QOS_CTL_ACK_POLICY_BLOCKACK && tid < 8 && self.unexpected & (1 << tid) == 0 {
                        self.unexpected |= 1 << tid;
                        self.delba_due |= 1 << tid;
                    }
                    return deliver(&mut self.pn, &mut self.counts, &mut self.inbox, open, decrypted, f, rx);
                };
                let sc = u16::from_le_bytes([f[22], f[23]]);
                if fc & STYPE_NULLFUNC != 0 || ack_policy == agg::QOS_CTL_ACK_POLICY_NOACK {
                    return deliver(&mut self.pn, &mut self.counts, &mut self.inbox, open, decrypted, f, rx);
                }
                if r.timeout_tu != 0 { r.last_rx = self.now; }
                if sc & SCTL_FRAG != 0 {
                    self.rx_agg[tid as usize] = Some(r);
                    return deliver(&mut self.pn, &mut self.counts, &mut self.inbox, open, decrypted, f, rx);
                }
                let (pn, counts, inbox) = (&mut self.pn, &mut self.counts, &mut self.inbox);
                let res = r.manage(self.reorder, sc >> 4, decrypted, f, self.now, &mut |d, g| deliver(pn, counts, inbox, open, d, g, rx));
                if f.len() > agg::REORDER_FRAME && res == Reorder::Held { self.counts.reorder_dropped += 1; }
                self.rx_agg[tid as usize] = Some(r);
                if res == Reorder::Now { deliver(&mut self.pn, &mut self.counts, &mut self.inbox, open, decrypted, f, rx); }
            }
            _ => {}
        }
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
                    let Some(why) = self.assoc_success(drv, a.aid, &f[30.min(f.len())..]) else { return };
                    if let Err(e) = why { self.down(e); return; }
                    self.phase = Phase::Handshake;
                    self.settled = false;
                    self.deadline = now + HANDSHAKE_US;
                    if let (Some(pmk), Some(t)) = (self.pmk, self.target) {
                        let mut own = [0u8; 32];
                        let n = w::own_rsn(false, &mut own);
                        self.sup = Some(Supplicant::new(Akm::Psk, pmk, t.bss.bssid, self.me, self.snonce, &own[..n], t.bss.rsn_element()));
                    }
                },
                Phase::Handshake | Phase::Connected if u16::from_le_bytes([f[0], f[1]]) & 0x00fc == 0x00d0 => {
                    let he = self.peer_he();
                    if let Some(b) = agg::parse_back(f, he) { self.back(drv, m, dma, b); }
                }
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
                    Ok(hw) => { self.gtk_hw = Some(hw); self.counts.keys += 1; self.pn.group[g.id as usize & 3] = g.rsc; }
                    Err(_) => { let _ = drv.disconnect(); self.down("key_refused"); return; }
                }
            } else {
                self.keys_pending = false;
                if self.phase == Phase::Handshake && self.ptk_hw.is_some() { self.phase = Phase::Connected; }
            }
        }
        // DELBAs owed to block-ack data that came without a session.
        while self.delba_due != 0 {
            let tid = self.delba_due.trailing_zeros() as u8;
            self.delba_due &= !(1 << tid);
            self.send_delba(drv, m, dma, tid, agg::WLAN_BACK_RECIPIENT, agg::WLAN_REASON_QSTA_REQUIRE_SETUP);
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
                self.deadline = now + MLME_WAIT_SENT_US;
                self.send_mgmt(drv, m, dma);
            }
            Phase::Handshake if now >= self.deadline => { let _ = drv.disconnect(); self.down("handshake_timeout"); }
            _ => {}
        }
    }

    /// ieee80211_assoc_success / ieee80211_assoc_config_link: the
    /// capabilities agreed from the response (`ies`, the beacon's where the
    /// AP left some out), the WMM parameters or the defaults, then the
    /// driver's association. None when there is no link (nothing to do).
    fn assoc_success(&mut self, drv: &mut Driver<'a>, aid: u16, ies: &[u8]) -> Option<Result<(), &'static str>> {
        let t = self.target?;
        let mut l = self.link?;
        let mut resp = ApElems::parse(ies);
        let bss = t.elems;
        // The "AP bug" fallbacks: WMM parameters from the beacon when the
        // request had WMM and the response has none.
        if bss.wmm_used && resp.wmm_param.is_none() { resp.wmm_param = bss.wmm_param; }
        if l.conn.mode >= caps::Mode::Ht {
            if resp.ht_cap.is_none() { resp.ht_cap = bss.ht_cap; }
            if resp.ht_oper.is_none() { resp.ht_oper = bss.ht_oper; }
        }
        if t.band == Band::G5 && l.conn.mode >= caps::Mode::Vht {
            if resp.vht_cap.is_none() { resp.vht_cap = bss.vht_cap; }
            if resp.vht_oper.is_none() { resp.vht_oper = bss.vht_oper; }
        }
        // The safety net: an HT / VHT connection needs these.
        if l.conn.mode >= caps::Mode::Ht && (resp.wmm_param.is_none() || resp.ht_cap.is_none() || resp.ht_oper.is_none())
            || t.band == Band::G5 && l.conn.mode >= caps::Mode::Vht && (resp.vht_cap.is_none() || resp.vht_oper.is_none())
        {
            let _ = drv.disconnect();
            return Some(Err("ap_missing_ht_vht"));
        }
        let agreed = caps::agree(&l.own, &l.conn, &l.chandef, &resp, &bss);
        let supp = caps::supp_rates(t.band, &resp);
        let supp = if supp != 0 { supp } else { self.sta_info(&t).supp_rates };
        let mut sta = agreed.sta_info(t.bss.bssid, supp);
        sta.wme = agreed.wme;
        // ieee80211_sta_wmm_params, or the defaults with QoS on; a 2.4 GHz
        // link is "11b" here (`operating_11g_mode` is set after this).
        let mu = if l.conn.mode >= caps::Mode::He { resp.mu_edca.as_ref() } else { None };
        let (wmm, acm): ([TxQueueParams; NUM_ACS], u8) = match resp.wmm_param.as_ref().and_then(|p| agg::wmm_params(p, mu)) {
            Some(x) => x,
            None => (agg::wmm_default(t.band == Band::G2, true), 0),
        };
        // ieee80211_handle_bss_capability: the slot time.
        const SHORT_SLOT_TIME: u16 = 0x0400;
        let short_slot = t.band != Band::G2 || t.capab & SHORT_SLOT_TIME != 0;
        let he = caps::he_bss(&agreed, &resp);
        if drv.associated(aid, sta, he, wmm, short_slot).is_err() { return Some(Err("chip_busy")); }
        l.agreed = Some(agreed);
        l.acm = acm;
        self.link = Some(l);
        Some(Ok(()))
    }

    /// A block-ack action frame from the AP (`ieee80211_process_addba_request`,
    /// `ieee80211_process_addba_resp`, `ieee80211_process_delba`).
    fn back(&mut self, drv: &mut Driver<'a>, m: &mut impl Mmio, dma: &mut impl Dma, b: Back) {
        let Some(t) = self.target else { return };
        match b {
            Back::AddbaReq { token, policy, tid, buf_size, timeout, ssn, ext } => {
                let he = self.peer_he();
                let (mut status, buf) = agg::rx_admit(tid, policy, buf_size, self.peer_ht_or_he(), he);
                if status == agg::WLAN_STATUS_SUCCESS {
                    let i = tid as usize;
                    match self.rx_agg[i] {
                        // An update of the session: only an unchanged timeout is accepted.
                        Some(r) if r.token == token => {
                            status = if r.timeout_tu == timeout { agg::WLAN_STATUS_SUCCESS } else { agg::WLAN_STATUS_REQUEST_DECLINED };
                        }
                        other => {
                            if other.is_some() { self.stop_rx(drv, m, dma, tid, None); }
                            match self.reorder.alloc() {
                                Some(store) => {
                                    if drv.ampdu(Ampdu::RxStart { tid, ssn, buf_size: buf }).is_ok() {
                                        self.rx_agg[i] = Some(RxAgg::new(tid, token, timeout, ssn, buf, store, self.now));
                                        self.unexpected &= !(1 << tid);
                                        self.counts.rx_sessions += 1;
                                    } else {
                                        self.reorder.free(store);
                                        status = agg::WLAN_STATUS_REQUEST_DECLINED;
                                    }
                                }
                                None => status = agg::WLAN_STATUS_REQUEST_DECLINED,
                            }
                        }
                    }
                }
                let mut f = [0u8; 40];
                let seq = self.next_seq();
                let n = agg::addba_response(&mut f, &t.bss.bssid, &self.me, &t.bss.bssid, seq, token, status, tid, buf, timeout, he, ext);
                let _ = drv.send(m, dma, &f[..n], &TxMeta::default(), COOKIE_BACK);
            }
            Back::AddbaResp { token, status, tid, buf_size, timeout, .. } => {
                let i = tid as usize & 7;
                let TxState::WaitResp { token: want, .. } = self.tx_agg[i].state else { return };
                if token != want { return; }
                let buf = buf_size.min(agg::MAX_TX_AGG);
                if status == agg::WLAN_STATUS_SUCCESS && buf != 0 {
                    if drv.ampdu(Ampdu::TxOperational { tid, buf_size: buf }).is_err() { return; }
                    let a = &mut self.tx_agg[i];
                    a.state = TxState::Operational { buf_size: buf, timeout_tu: timeout, last_tx: self.now };
                    a.addba_req_num = 0;
                    self.counts.tx_sessions += 1;
                } else {
                    // AGG_STOP_DECLINED: no DELBA.
                    self.stop_tx(drv, m, dma, tid, false);
                }
            }
            Back::Delba { tid, initiator, .. } => {
                if initiator == agg::WLAN_BACK_INITIATOR {
                    self.stop_rx(drv, m, dma, tid, None);
                } else {
                    self.stop_tx(drv, m, dma, tid, false);
                }
            }
        }
    }

    /// The band byte of the joined channel (for status lines).
    pub fn band_index(&self) -> u8 { self.target.map_or(0, |t| freq_band(t.band)) }
}

/// A data frame from the AP, in order (`ieee80211_rx_h_decrypt` for a frame
/// the chip decrypted: the PN checked, the CCMP header and MIC taken off;
/// then EAPOL to the supplicant and, once the port is open, the rest to the
/// host as Ethernet, an A-MSDU split into its subframes).
fn deliver(pn: &mut Pn, counts: &mut Counts, inbox: &mut Inbox, open: bool, decrypted: bool, f: &[u8], rx: &mut impl FnMut(&[u8])) {
    let fc = u16::from_le_bytes([f[0], f[1]]);
    let Some(h) = w::data_header_len(f) else { return };
    let body = if fc & FC_PROTECTED != 0 {
        if !decrypted { counts.not_decrypted += 1; return; }
        let Some((p, keyid)) = ccmp::parse_ccmp_header(&f[h..]) else { return };
        let last = if f[4] & 1 == 0 { &mut pn.rx } else { &mut pn.group[keyid as usize & 3] };
        if p <= *last { counts.replays += 1; return; }
        *last = p;
        if f.len() < h + 16 { return; }
        &f[h + 8..f.len() - 8]
    } else { &f[h..] };
    let amsdu = fc & 0x0080 != 0 && f[h - 2 - if fc & 0x8000 != 0 { 4 } else { 0 }] & agg::QOS_CTL_A_MSDU_PRESENT != 0;
    if !amsdu && body.len() >= 8 && body[..8] == LLC_EAPOL {
        counts.eapol_in += 1;
        let mut b = [0u8; INBOX_BYTES];
        let n = body.len().min(INBOX_BYTES - h);
        b[..h].copy_from_slice(&f[..h]);
        b[h..h + n].copy_from_slice(&body[..n]);
        inbox.keep(&b[..h + n]);
        return;
    }
    // Data before the port is open is dropped (the 802.1X controlled port).
    if !open { return; }
    if amsdu {
        let mut n = 0;
        agg::amsdu_to_ethernet(body, &mut |eth| { n += 1; rx(eth) });
        counts.amsdu_subframes += n;
        counts.rx_data += n;
        return;
    }
    let mut eth = [0u8; MAX_ETHERNET];
    if let Some(n) = w::to_ethernet(&f[..h], body, &mut eth) {
        counts.rx_data += 1;
        rx(&eth[..n]);
    }
}
