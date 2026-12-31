// SPDX-License-Identifier: GPL-3.0-only
//! Stage W5e: the connection as an Ethernet link for sexnet's IP stack. Ethernet
//! frames out become to-DS data frames on the station's queue; data frames from the
//! AP become Ethernet frames again (`ieee80211_encap` / `ieee80211_decap`, with
//! `iwx_tx` and `iwx_rx_mpdu_mq`'s hardware crypto):
//! - On a WPA2 network a frame goes out with the Protected bit and without
//!   ENCRYPT_DIS: the firmware adds the CCMP header and MIC with the installed key.
//! - Frames in were decrypted by the firmware. They are kept only if it says so
//!   (CCM, DEC_DONE and MIC_OK, as `iwx_rx_hwdecrypt` checks) and their packet
//!   number is newer than the last one for that key and TID (`iwx_ccmp_decap`;
//!   pairwise and group keys count apart). The 8-byte CCMP header is removed, and
//!   the Ethernet frame is cut to the length its IP or ARP packet declares, which
//!   drops a MIC some firmware leaves at the end.
//! - Data goes at a fixed legacy rate (OFDM 12 Mb/s), as management frames do, until
//!   firmware rate control (`tlc`) is configured; then the firmware picks each
//!   frame's rate.
//!
//! - EAPOL-Key frames from the AP after the handshake (group rekeying, which APs
//!   do every hour or so, or a pairwise rekey) come protected like other data. They
//!   go to the handshake's supplicant, kept in `Rekey`, not to the IP stack; the
//!   answer goes back protected and the new keys into the firmware. A key's packet
//!   numbers start over once it is in.
//!
//! A deauthentication or disassociation from the AP ends the link, and so does the
//! firmware reporting that the AP's beacons stopped (`iwx_rx_bmiss`; iwx first
//! probes the AP, we leave rejoining to the service, which rescans).
//!
//! Once up, the link also tells the firmware to pass every multicast frame
//! (MCAST_FILTER_CMD with pass_all, as `iwx_allow_mcast` does), so IPv6 neighbour
//! discovery and mDNS arrive and not only broadcasts.
use alloc::boxed::Box;
use alloc::vec;
use crate::bringup::Bringup;
use crate::ccmp;
use crate::cmdq::CommandQueue;
use crate::context::{Dma, DmaRead, TX_SLOTS};
use crate::csr::{self, Registers};
use crate::devices::Family;
use crate::hcmd::{self as h, Packet};
use crate::ieee80211 as w;
use crate::init::Failure;
use crate::join::{MGMT_QUEUE, Target};
use crate::scan::parse_mpdu;
use crate::eapol;
use crate::rsna::{Key, Rekey};
use crate::tx::{self, TxQueue};
use crate::tlc;
use crate::cmdq;
use crate::ba;

const LLC_SNAP: [u8; 6] = [0xaa, 0xaa, 0x03, 0x00, 0x00, 0x00];
const SCRATCH_MPDU_LEN: usize = 4096;
const SCRATCH_ETH_LEN: usize = 4096;
const SCRATCH_BYTES: usize = SCRATCH_MPDU_LEN + SCRATCH_ETH_LEN + eapol::MAX_FRAME;

fn alloc_scratch() -> Box<[u8; SCRATCH_BYTES]> {
    // Heap-allocate directly so no ~8.5 KiB array is constructed on the stack,
    // and reuse across `poll_with` / `send` calls with zero per-call zeroing.
    vec![0u8; SCRATCH_BYTES]
        .into_boxed_slice()
        .try_into()
        .ok()
        .unwrap()
}

pub const MAX_ETHERNET: usize = 1514;
const CCMP_HEADER: usize = 8;
const STATUS_SEC_MASK: u32 = 7 << 8;
const STATUS_SEC_CCM: u32 = 2 << 8;
const STATUS_MIC_OK: u32 = 1 << 6;
const STATUS_DEC_DONE: u32 = 1 << 11;
const RATE_ANT_A: u32 = 1 << 14;
const RATE_LEGACY_OFDM: u32 = 1 << 8;
/// OFDM rate index 2: 12 Mb/s.
pub const DATA_RATE: u32 = RATE_ANT_A | RATE_LEGACY_OFDM | 2;

/// Firmware rate control: off (fixed rate), its command waiting to go (with the
/// command's version), sent, on, or refused (the fixed rate stays).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RateControl { Off, Wanted(u8), Sent(u64), On, Refused }
const COMMAND_US: u64 = 1_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Down { Disconnected(u16), Failed(Failure), BeaconLoss(u32) }

/// A command sent once after the link is up: waiting to go, sent, taken, or refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Setup { Wanted, Sent(u64), On, Refused }

/// Consecutive beacons missed before the link counts as lost: about two seconds
/// at the usual 102.4 ms beacon interval (net80211 probes after 7).
pub const BEACON_LOSS: u32 = 20;
pub const MCAST_FILTER_BYTES: usize = 12;

/// MCAST_FILTER_CMD (`iwx_mcast_filter_cmd`): pass all multicast, drop our own.
pub fn mcast_filter(bssid: &[u8; 6]) -> [u8; MCAST_FILTER_BYTES] {
    let mut c = [0u8; MCAST_FILTER_BYTES];
    c[0] = 1; // filter_own
    c[3] = 1; // pass_all
    c[4..10].copy_from_slice(bssid);
    c
}

/// Consecutive beacons missed since the last frame from the AP, from a missed-beacons
/// notification (both versions keep it at byte 4).
pub fn parse_missed_beacons(p: &Packet<'_>) -> Option<u32> {
    if p.is_response() { return None; }
    if !(p.is(h::LEGACY_GROUP, h::MISSED_BEACONS_NOTIFICATION) || p.is(h::MAC_CONF_GROUP, h::MISSED_BEACONS_NOTIF)) { return None; }
    p.data.get(4..8).map(|b| u32::from_le_bytes(b.try_into().unwrap()))
}

/// Frames of a block-ack session marked old in a row before the session is torn
/// down and the AP told with a DELBA. Linux does that after
/// `IWL_MVM_AMPDU_CONSEC_DROPS_DELBA` (10) A-MPDUs in a row with old frames; we
/// count frames (no air time per A-MPDU here), so two full windows.
const BA_GIVE_UP_DROPS: u32 = 2 * ba::WINDOW as u32;

/// The firmware saw this frame before (`IWX_RX_MPDU_RES_STATUS_DUPLICATE`).
const STATUS_DUPLICATE: u32 = 1 << 22;
/// How long a block-ack window may sit with holes before they are given up.
pub const BA_STUCK_US: u64 = 250_000;

/// The block-ack session's own command or frame in flight (stage X2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BaStep { Idle, Sent(u64, ba::AddbaRequest), Respond(ba::AddbaRequest, u16), Remove(u8, bool), Removing(u64), Delba(u8) }

/// The last frame the replay check accepted on a key and TID: its CCMP packet
/// number, 802.11 sequence number and A-MSDU subframe index (0 when not one).
type Accepted = (u64, u16, u8);

/// Packet numbers below the highest one accepted that the replay check still
/// takes, per TID, on the pairwise key (key id 0). The AP sends an aggregate's
/// frames in PN order, but a retried frame comes after later ones; when the
/// block-ack reordering is off (given up, or a TID without a session) those
/// frames arrive out of order. A strict "higher than the last" check dropped
/// them as replays: about 3% of a download on the x17, and TCP treats every one
/// as congestion, which held a 1.9 GB pull to 0.76 MiB/s. Each PN is still taken
/// once at most (per A-MSDU subframe), as IEEE 802.11 12.5.3.4.4 requires after
/// reordering; a PN `REPLAY_WINDOW` or more behind the highest is dropped.
pub const REPLAY_WINDOW: usize = 64;
const REPLAY_TIDS: usize = 16;

#[derive(Clone, Copy)]
pub struct Late {
    /// Low 32 bits of the PN last taken at `pn % REPLAY_WINDOW`, per TID.
    pn: [[u32; REPLAY_WINDOW]; REPLAY_TIDS],
    /// Its highest A-MSDU subframe index taken, plus one (0: none taken).
    sub: [[u8; REPLAY_WINDOW]; REPLAY_TIDS],
    /// Replays refused on the pairwise key (diagnostics): PNs
    /// `REPLAY_WINDOW` or more behind the highest, and PNs already taken.
    pub old: u32,
    pub dup: u32,
}
impl Late {
    pub const EMPTY: Late = Late { pn: [[0; REPLAY_WINDOW]; REPLAY_TIDS], sub: [[0; REPLAY_WINDOW]; REPLAY_TIDS], old: 0, dup: 0 };
    fn clear(&mut self) { *self = Late { old: self.old, dup: self.dup, ..Late::EMPTY }; }
    fn note(&mut self, tid: usize, number: u64, index: u8) {
        let (t, at) = (tid % REPLAY_TIDS, number as usize % REPLAY_WINDOW);
        self.pn[t][at] = number as u32;
        self.sub[t][at] = index.saturating_add(1);
    }
    /// Whether PN `number`, behind `high`, may be taken now for subframe `index`.
    fn fresh(&self, tid: usize, number: u64, high: u64, index: u8) -> bool {
        if high - number >= REPLAY_WINDOW as u64 { return false; }
        let (t, at) = (tid % REPLAY_TIDS, number as usize % REPLAY_WINDOW);
        let sub = self.sub[t][at];
        sub == 0 || self.pn[t][at] != number as u32 || index >= sub
    }
}

/// Decides whether a frame's packet number is a replay; takes it into account if not.
/// `late` is `None` for group keys: they are checked strictly, as before.
pub fn replay_take(high: &mut Option<Accepted>, late: Option<(&mut Late, usize)>, number: u64, seq: u16, index: u8) -> bool {
    let Some((last, last_seq, last_index)) = *high else {
        *high = Some((number, seq, index));
        if let Some((l, tid)) = late { l.note(tid, number, index); }
        return true;
    };
    let newer = number > last || (number == last && index > last_index && seq == last_seq);
    if newer {
        *high = Some((number, seq, index));
        if let Some((l, tid)) = late { l.note(tid, number, index); }
        return true;
    }
    match late {
        Some((l, tid)) if number < last && l.fresh(tid, number, last, index) => { l.note(tid, number, index); true }
        Some((l, _)) => {
            if number < last && last - number >= REPLAY_WINDOW as u64 { l.old = l.old.saturating_add(1); } else { l.dup = l.dup.saturating_add(1); }
            false
        }
        None => false,
    }
}

/// Takes frames up in order: the replay check, then EAPOL to the supplicant or
/// the frame to the stack.
struct Intake<'a> {
    pn: &'a mut [[Option<Accepted>; 16]; 4],
    late: &'a mut Late,
    bssid: [u8; 6],
    rekeying: bool,
    key_frame: &'a mut [u8; eapol::MAX_FRAME],
    key_len: &'a mut usize,
    received: u64,
    dropped: u64,
    last_drop: Option<Drop>,
    replay: bool,
    /// Frames passed up and replays dropped, per TID (0..7; 8..15 fold into 7).
    tid_in: [u32; 8],
    replays: [u32; 8],
}
impl Intake<'_> {
    /// `subframe`: the frame's sequence number and A-MSDU subframe index.
    fn take(&mut self, eth: &[u8], tid: usize, number: Option<(usize, u64)>, subframe: (u16, u8), deliver: &mut impl FnMut(&[u8])) {
        let n = eth.len();
        if let Some((key, number)) = number.filter(|_| self.replay) {
            // A-MSDU subframes after the first share the frame's packet number:
            // the same number passes only for a later subframe of the same frame,
            // so a replayed A-MSDU loses every subframe, not just the first.
            let (seq, index) = subframe;
            let late = if key == 0 { Some((&mut *self.late, tid)) } else { None };
            if !replay_take(&mut self.pn[key][tid], late, number, seq, index) {
                self.dropped += 1;
                self.last_drop = Some(Drop::Replay);
                self.replays[tid.min(7)] += 1;
                return;
            }
        }
        let key = n > 14 && eth[12..14] == eapol::ETHERTYPE.to_be_bytes() && eth[6..12] == self.bssid;
        if key && self.rekeying && n - 14 <= eapol::MAX_FRAME {
            self.key_frame[..n - 14].copy_from_slice(&eth[14..n]);
            *self.key_len = n - 14;
        } else if n > 0 && !key { self.received += 1; self.tid_in[tid.min(7)] += 1; deliver(eth); }
    }
    fn take_slot(&mut self, slots: &ba::Slots, i: usize, tid: usize, deliver: &mut impl FnMut(&[u8])) {
        let n = slots.len[i] as usize;
        self.take(&slots.data[i][..n], tid, slots.pn[i], slots.sub[i], deliver);
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Malformed { pub head: [u8; MALFORMED_HEAD], pub len: u16, pub status: u32, pub subframe: Option<u8> }

/// The last data frame dropped for a reason other than its shape (not decrypted,
/// replay), for `[wifi.link.now6]`.
#[derive(Clone, Copy)]
pub struct Dropped { pub kind: Drop, pub head: [u8; MALFORMED_HEAD], pub len: u16, pub status: u32, pub tid: u8 }

/// Receive counters by TID and by why frames were refused (`[wifi.link.now6]`).
#[derive(Clone, Copy, Default)]
pub struct RxStats {
    pub tid_in: [u32; 8],
    pub tid_not_decrypted: [u32; 8],
    pub replays: [u32; 8],
    /// Undecrypted by the firmware, then decrypted here (or refused here).
    pub sw_ok: u32,
    pub sw_fail: u32,
    pub last_other: Option<Dropped>,
}
pub const MALFORMED_HEAD: usize = 48;

/// Why a frame from the air was not passed up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Drop { NotDecrypted, Replay, Malformed }

pub struct Link {
    pub tx: TxQueue,
    target: Target,
    me: [u8; 6],
    family: Family,
    protected: bool,
    seq: u16,
    /// QoS data (stage X1): sequence numbers count per TID.
    qos: bool,
    qos_seq: [u16; 8],
    /// Last CCMP packet number per key id and TID (non-QoS frames use TID 0).
    pn: [[Option<Accepted>; 16]; 4],
    /// Reordered frames the replay check still takes (pairwise key).
    late: Late,
    pub sent: u64,
    /// TX responses from the firmware: frames it reports sent, and refused or
    /// unacknowledged ones with the last such status (`tx::Status::status`).
    pub tx_ok: u64,
    pub tx_failed: u64,
    pub tx_last_failure: u16,
    pub received: u64,
    pub dropped: u64,
    pub last_drop: Option<Drop>,
    /// The last frame dropped as malformed (diagnostics): its first bytes as
    /// they came (after the pad), its length, RX status and A-MSDU subframe.
    pub malformed: Option<Malformed>,
    pub malformed_count: u64,
    /// Frames to us the firmware flagged duplicate, and the RX status and reorder
    /// word of the last frame to us (diagnostics).
    pub dup_flagged: u64,
    pub last_unicast: Option<(u32, u32)>,
    pub rx_stats: RxStats,
    /// Field tests: hand frames up without block-ack reordering; skip the replay check.
    pub ba_bypass: bool,
    pub replay_check: bool,
    /// Sessions torn down after `BA_GIVE_UP_DROPS` old frames in a row (each
    /// ends with our DELBA, and the AP sets up a fresh one).
    pub ba_gave_up: u32,
    pub down: Option<Down>,
    rekey: Option<Rekey>,
    /// Key messages answered after the handshake, keys installed since, and the
    /// last key message refused (bad MIC, replay...).
    pub rekey_messages: u32,
    pub rekeyed: u32,
    pub rekey_error: Option<eapol::Error>,
    /// The answer to a key message, until the TX queue takes it (new keys wait for it).
    reply: Option<([u8; 14 + eapol::MAX_FRAME], usize)>,
    pub rate_control: RateControl,
    /// The data rate the firmware last reported choosing (rate_n_flags).
    pub rate: u32,
    /// MCAST_FILTER_CMD after rate control.
    pub multicast: Setup,
    /// The most consecutive beacons the firmware reported missing.
    pub missed_beacons: u32,
    /// Stage X2: the receive block-ack sessions (one per TID, `ba::SESSIONS` at
    /// most; session `n` holds its frames in the caller's `slots[n]`), the command
    /// that makes one (None: decline; 0: ADD_STA; else
    /// RX_BAID_ALLOCATION_CONFIG_CMD's version), what is in flight, the AP's
    /// requests waiting (per TID), when each window last moved, and counters.
    pub ba: [Option<ba::Session>; ba::SESSIONS],
    ba_command: Option<u8>,
    pub ba_step: BaStep,
    addba: [Option<ba::AddbaRequest>; 8],
    /// A DELBA to send for this TID once its session is removed (we gave up on it).
    ba_delba: Option<u8>,
    ba_moved: [u64; ba::SESSIONS],
    pub ba_sessions: u32,
    pub ba_declined: u32,
    pub ba_flushes: u32,
    /// Reusable RX/TX scratch storage (mpdu de-pad, eth decap, EAPOL key frame, TX framing).
    scratch: Box<[u8; SCRATCH_BYTES]>,
}

/// Core decapsulation shared by `decap` (single MSDU) and unsplit A-MSDU subframes
/// so A-MSDU subframes and padded AX210 data frames are decapsulated directly
/// without an intermediate 4 KiB de-padding or staging buffer copy.
#[inline]
fn decap_split(header: &[u8], iv: Option<&[u8]>, body: &[u8], status: u32, protected_link: bool, out: &mut [u8]) -> Result<(usize, usize, Option<(usize, u64)>), Drop> {
    let fc = u16::from_le_bytes([header[0], header[1]]);
    let tid = if fc & 0x0080 != 0 { (header[24 + if fc & 0x0300 == 0x0300 { 6 } else { 0 }] & 0x0f) as usize } else { 0 };
    let pn = if fc & w::FC_PROTECTED != 0 {
        // CCM and MIC OK is decrypted, as iwlwifi (`iwl_mvm_rx_crypto`) and iwx
        // (`iwx_rx_hwdecrypt`) take it. Bit 11 is not required: frames without it
        // (the x17's AP: the small high-priority ones, TCP ACKs) were all dropped.
        if status & STATUS_SEC_MASK != STATUS_SEC_CCM || status & STATUS_MIC_OK == 0 {
            return Err(Drop::NotDecrypted);
        }
        let iv = iv.ok_or(Drop::Malformed)?;
        if iv.len() < CCMP_HEADER || iv[3] & 0x20 == 0 { return Err(Drop::Malformed); } // ExtIV
        let pn = iv[0] as u64 | (iv[1] as u64) << 8 | (iv[4] as u64) << 16 | (iv[5] as u64) << 24 | (iv[6] as u64) << 32 | (iv[7] as u64) << 40;
        Some(((iv[3] >> 6) as usize, pn))
    } else {
        // Once keys are in, unprotected data is only EAPOL (rekeying), handled elsewhere.
        if protected_link { return Err(Drop::NotDecrypted); }
        None
    };
    let n = w::to_ethernet(header, body, out).ok_or(Drop::Malformed)?;
    Ok((declared(&out[..n]).ok_or(Drop::Malformed)?, tid, pn))
}

/// Ethernet frame out of a data frame body from the AP: checks and strips CCMP.
/// Returns the Ethernet length, the TID and the key id with the packet number, if any.
pub fn decap(frame: &[u8], status: u32, protected_link: bool, out: &mut [u8]) -> Result<(usize, usize, Option<(usize, u64)>), Drop> {
    let hdr = w::data_header_len(frame).ok_or(Drop::Malformed)?;
    let fc = u16::from_le_bytes([frame[0], frame[1]]);
    if fc & w::FC_PROTECTED != 0 {
        let iv = frame.get(hdr..hdr + CCMP_HEADER);
        let body = if frame.len() >= hdr + CCMP_HEADER { &frame[hdr + CCMP_HEADER..] } else { &[] };
        decap_split(&frame[..hdr], iv, body, status, protected_link, out)
    } else {
        decap_split(&frame[..hdr], None, &frame[hdr..], status, protected_link, out)
    }
}

/// Software CCMP decryption fallback when the firmware passed a protected
/// unicast frame up undecrypted. Kept `#[cold]` and `#[inline(never)]` so the
/// 4 KiB decryption buffer is neither allocated nor zeroed on the hot RX path.
#[cold]
#[inline(never)]
fn sw_decrypt(
    tk: &[u8; 16],
    f: &[u8],
    raw: Option<&[u8]>,
    hdr: usize,
    protected: bool,
    eth: &mut [u8],
    stats: &mut RxStats,
) -> Result<(usize, usize, Option<(usize, u64)>), Drop> {
    let mut soft = [0u8; 4096];
    if f.len() > soft.len() { return Err(Drop::NotDecrypted); }
    let tries: [Option<usize>; 2] = [Some(hdr), Some(hdr + ccmp::HEADER_LEN)];
    let count = if raw.is_some() { 2 } else { 1 };
    for k in 0..count {
        let n = match (raw, tries[k]) {
            (Some(r), Some(at)) if r.len() >= at + 2 && r.len() <= soft.len() => {
                soft[..at].copy_from_slice(&r[..at]);
                soft[at..r.len() - 2].copy_from_slice(&r[at + 2..]);
                r.len() - 2
            }
            (Some(_), _) => continue,
            (None, _) => { soft[..f.len()].copy_from_slice(f); f.len() }
        };
        if let Ok((_, plain)) = ccmp::decrypt_frame(tk, &mut soft[..n], hdr) {
            // Header, CCMP header, plaintext: the MIC is gone, as from the firmware.
            let end = hdr + ccmp::HEADER_LEN + plain.len();
            soft.copy_within(plain.start..plain.end, hdr + ccmp::HEADER_LEN);
            stats.sw_ok += 1;
            return decap(&soft[..end], STATUS_SEC_CCM | STATUS_DEC_DONE | STATUS_MIC_OK, protected, eth);
        }
    }
    stats.sw_fail += 1;
    Err(Drop::NotDecrypted)
}

/// Where the subframes of an unsplit A-MSDU sit in its frame.
#[derive(Clone, Copy)]
struct AmsduParts { hdr: usize, head: usize, count: usize, at: [(u16, u16); MAX_SUBFRAMES] }
const MAX_SUBFRAMES: usize = 16;
impl AmsduParts {
    /// First `MALFORMED_HEAD` bytes of subframe `i` for malformed-frame diagnostics.
    #[cold]
    fn diag_head(&self, f: &[u8], i: usize) -> ([u8; MALFORMED_HEAD], usize) {
        let (at, len) = (self.at[i].0 as usize, self.at[i].1 as usize);
        let mut head = [0u8; MALFORMED_HEAD];
        let h = self.head.min(MALFORMED_HEAD);
        head[..h].copy_from_slice(&f[..h]);
        let qos = 24 + if f[1] & 3 == 3 { 6 } else { 0 };
        if qos < h { head[qos] &= !0x80; }
        if self.head < MALFORMED_HEAD {
            let rem = (MALFORMED_HEAD - self.head).min(len);
            head[self.head..self.head + rem].copy_from_slice(&f[at + 14..at + 14 + rem]);
        }
        (head, self.head + len)
    }
}

/// An A-MSDU (QoS A-MSDU bit set) whose body is subframes (DA, SA, length, LLC
/// payload, padded to 4 bytes) rather than one LLC/SNAP payload. On the x17 the
/// AP's TCP ACKs to us stopped arriving mid-stream, all dropped as malformed.
#[inline]
fn amsdu_parts(f: &[u8], status: u32) -> Option<AmsduParts> {
    if f.len() < 26 || f[0] & 0x80 == 0 { return None; }
    let qos = 24 + if f[1] & 3 == 3 { 6 } else { 0 };
    if f.len() <= qos || f[qos] & 0x80 == 0 { return None; }
    amsdu_parts_slow(f, status)
}

#[cold]
#[inline(never)]
fn amsdu_parts_slow(f: &[u8], status: u32) -> Option<AmsduParts> {
    let hdr = w::data_header_len(f)?;
    let fc = u16::from_le_bytes([f[0], f[1]]);
    let protected = fc & w::FC_PROTECTED != 0 && status & STATUS_SEC_MASK == STATUS_SEC_CCM;
    let head = hdr + if protected { CCMP_HEADER } else { 0 };
    let body = f.get(head..)?;
    // Already one MSDU (the hardware split it and left the bit set).
    if body.len() >= 6 && body[..6] == [0xaa, 0xaa, 0x03, 0x00, 0x00, 0x00] { return None; }
    let mut parts = AmsduParts { hdr, head, count: 0, at: [(0, 0); MAX_SUBFRAMES] };
    let mut at = head;
    while at + 14 <= f.len() && parts.count < MAX_SUBFRAMES {
        let len = u16::from_be_bytes([f[at + 12], f[at + 13]]) as usize;
        if len < 8 || at + 14 + len > f.len() { break; }
        parts.at[parts.count] = (at as u16, len as u16);
        parts.count += 1;
        // Each subframe but the last is padded to 4 bytes, counted from the first.
        at = head + ((at + 14 + len - head + 3) & !3);
    }
    (parts.count > 0).then_some(parts)
}

/// The length of an Ethernet frame by what its packet says it holds: IPv4 total
/// length, IPv6 payload length plus its header, ARP's 28 bytes. Anything after
/// (a MIC, padding) is not the packet's. Other types keep their length.
pub fn declared(e: &[u8]) -> Option<usize> {
    if e.len() < 14 { return if e.is_empty() { Some(0) } else { None }; }
    let be = |at: usize| e.get(at..at + 2).map(|b| u16::from_be_bytes([b[0], b[1]]) as usize);
    let need = match be(12)? {
        0x0800 => 14 + be(16)?,
        0x86dd => 14 + 40 + be(18)?,
        0x0806 => 14 + 28,
        0x888e => 14 + 4 + be(16)?,
        _ => return Some(e.len()),
    };
    (need <= e.len()).then_some(need)
}

impl Link {
    /// Pairwise-key replays refused so far: (too far behind the window, already taken).
    pub fn replay_split(&self) -> (u32, u32) { (self.late.old, self.late.dup) }
    /// Over the association's (or handshake's) queue, once connected.
    pub fn new(tx: TxQueue, target: Target, me: [u8; 6], family: Family, protected: bool) -> Self {
        Self { tx, target, me, family, protected, seq: 0x400, qos: target.mode().qos, qos_seq: [0; 8], pn: [[None; 16]; 4], late: Late::EMPTY, sent: 0, tx_ok: 0, tx_failed: 0, tx_last_failure: 0, received: 0, dropped: 0, last_drop: None, malformed: None, malformed_count: 0, dup_flagged: 0, last_unicast: None, rx_stats: RxStats { tid_in: [0; 8], tid_not_decrypted: [0; 8], replays: [0; 8], sw_ok: 0, sw_fail: 0, last_other: None }, ba_bypass: false, replay_check: true, ba_gave_up: 0, down: None,
            rekey: None, rekey_messages: 0, rekeyed: 0, rekey_error: None, reply: None, rate_control: RateControl::Off, rate: DATA_RATE,
            multicast: Setup::Wanted, missed_beacons: 0,
            ba: [None; ba::SESSIONS], ba_command: None, ba_step: BaStep::Idle, addba: [None; 8], ba_delba: None, ba_moved: [0; ba::SESSIONS], ba_sessions: 0, ba_declined: 0, ba_flushes: 0,
            scratch: alloc_scratch() }
    }
    /// Answers later key messages with the handshake's state.
    pub fn with_rekey(mut self, r: Rekey) -> Self { self.rekey = Some(r); self }
    /// Hands data rates to the firmware once the link runs, with this version of
    /// TLC_MNG_CONFIG_CMD. Nothing changes when no legacy rate is shared.
    pub fn with_rate_control(mut self, version: u8) -> Self {
        if tlc::rates(&self.target) != 0 { self.rate_control = RateControl::Wanted(version); }
        self
    }
    /// Accepts block-ack sessions (stage X2) with this firmware command: 0 for
    /// ADD_STA, else RX_BAID_ALLOCATION_CONFIG_CMD's version. Legacy links decline.
    pub fn with_block_ack(mut self, command: u8) -> Self {
        if self.target.mode().ht { self.ba_command = Some(command); }
        self
    }
    pub fn me(&self) -> [u8; 6] { self.me }
    /// Which of `ba` is the session for `tid`.
    pub fn session_of(&self, tid: u8) -> Option<usize> { self.ba.iter().position(|s| s.is_some_and(|s| s.tid == tid)) }
    /// Block-ack sessions up now.
    pub fn sessions(&self) -> impl Iterator<Item = &ba::Session> { self.ba.iter().flatten() }
    pub fn up(&self) -> bool { self.down.is_none() }
    pub fn protected(&self) -> bool { self.protected }
    /// Room for another frame on the queue.
    pub fn ready(&self) -> bool { self.up() && (self.tx.queued as usize) < crate::context::TX_SLOTS }

    /// Encodes one Ethernet II frame directly into `self.scratch` as a contiguous
    /// `[cmd_header | tx_cmd | 802.11_header | pad | LLC_SNAP | payload]` buffer,
    /// avoiding a 1.5 KiB stack zero-init and double payload copy.
    fn pack_tx(&mut self, ethernet: &[u8]) -> Result<(usize, usize, usize), tx::Error> {
        if ethernet.len() < 14 || ethernet.len() > MAX_ETHERNET { return Err(tx::Error::TooLong); }
        if (self.tx.queued as usize) >= TX_SLOTS { return Err(tx::Error::Full); }
        let mut hdr_buf = [0u8; 26];
        let hdr_len = if self.qos {
            // EAPOL goes as voice, as wpa_supplicant and the kernel send it.
            let tid = if ethernet[12..14] == eapol::ETHERTYPE.to_be_bytes() { 7 } else { w::user_priority(ethernet) };
            let seq = &mut self.qos_seq[tid as usize];
            *seq = (*seq + 1) & 0xfff;
            hdr_buf[0..2].copy_from_slice(&(w::FC_QOS_DATA | w::FC_TO_DS).to_le_bytes());
            hdr_buf[4..10].copy_from_slice(&self.target.bssid);
            hdr_buf[10..16].copy_from_slice(&self.me);
            hdr_buf[16..22].copy_from_slice(&ethernet[..6]);
            hdr_buf[22..24].copy_from_slice(&(*seq << 4).to_le_bytes());
            hdr_buf[24] = tid & 7;
            26
        } else {
            self.seq = (self.seq + 1) & 0xfff;
            hdr_buf[0..2].copy_from_slice(&(w::FC_DATA | w::FC_TO_DS).to_le_bytes());
            hdr_buf[4..10].copy_from_slice(&self.target.bssid);
            hdr_buf[10..16].copy_from_slice(&self.me);
            hdr_buf[16..22].copy_from_slice(&ethernet[..6]);
            hdr_buf[22..24].copy_from_slice(&(self.seq << 4).to_le_bytes());
            24
        };
        let (rate_flag, rate) = if self.rate_control == RateControl::On { (0, 0) } else { (tx::FLAG_CMD_RATE, DATA_RATE) };
        let flags = if self.protected {
            hdr_buf[1] |= (w::FC_PROTECTED >> 8) as u8;
            rate_flag
        } else { rate_flag | tx::FLAG_ENCRYPT_DIS };
        let payload = &ethernet[12..];
        let body_len = LLC_SNAP.len() + payload.len();
        let frame_len = hdr_len + body_len;
        let buf = &mut *self.scratch;
        buf[0] = h::TX_CMD;
        buf[1] = 0;
        buf[2] = self.tx.cur as u8;
        buf[3] = MGMT_QUEUE as u8;
        let cmd_len = tx::CMD_HEADER + tx::command(&mut buf[tx::CMD_HEADER..], self.family, frame_len, &hdr_buf[..hdr_len], flags, rate);
        let total = cmd_len + body_len;
        if total > crate::context::TX_BUFFER_BYTES as usize { return Err(tx::Error::TooLong); }
        buf[cmd_len..cmd_len + LLC_SNAP.len()].copy_from_slice(&LLC_SNAP);
        buf[cmd_len + LLC_SNAP.len()..total].copy_from_slice(payload);
        Ok((cmd_len, total, frame_len))
    }

    /// Sends one Ethernet II frame to the AP.
    pub fn send<D: Dma>(&mut self, b: &Bringup, r: &mut impl Registers, dma: &mut D, ethernet: &[u8]) -> Result<(), tx::Error> {
        let (cmd_len, total, frame_len) = self.pack_tx(ethernet)?;
        self.tx.enqueue_prebuilt(dma, &b.layout, b.base, &self.scratch[..total], cmd_len, frame_len, true)?;
        self.tx.kick(r);
        self.sent += 1;
        Ok(())
    }

    /// Sends a batch of Ethernet II frames to the AP with coalesced byte-count
    /// DMA writes, a single barrier, and a single `TARG_WRPTR` MMIO doorbell.
    /// Stops when the TX ring fills and returns the number of frames sent (or
    /// `Err` if the first frame could not be queued).
    pub fn send_batch<D: Dma>(&mut self, b: &Bringup, r: &mut impl Registers, dma: &mut D, frames: &[&[u8]]) -> Result<usize, tx::Error> {
        if frames.is_empty() { return Ok(0); }
        let start = self.tx.cur;
        let mut counts = [0u16; TX_SLOTS];
        let mut queued = 0usize;
        for &ethernet in frames {
            if queued >= TX_SLOTS { break; }
            let (cmd_len, total, frame_len) = match self.pack_tx(ethernet) {
                Ok(v) => v,
                Err(e) if queued == 0 => return Err(e),
                Err(_) => break,
            };
            match self.tx.enqueue_prebuilt(dma, &b.layout, b.base, &self.scratch[..total], cmd_len, frame_len, false) {
                Ok((_, bc)) => {
                    counts[queued] = bc;
                    queued += 1;
                    self.sent += 1;
                }
                Err(e) if queued == 0 => return Err(e),
                Err(_) => break,
            }
        }
        if queued > 0 {
            TxQueue::write_byte_counts(dma, &b.layout, start, &counts[..queued]);
            self.tx.kick(r);
        }
        Ok(queued)
    }

    /// Reads the receive ring: every Ethernet frame from the AP goes to `deliver`,
    /// key messages to the supplicant. Returns false once the link is down.
    /// Block-ack requests are declined (see `poll_with`).
    pub fn poll<D: Dma + DmaRead>(&mut self, b: &mut Bringup, cmdq: &mut CommandQueue, r: &mut impl Registers, dma: &mut D,
        now: u64, deliver: impl FnMut(&[u8])) -> bool
    {
        self.poll_with(b, cmdq, r, dma, now, None, deliver)
    }

    /// `poll` with room to reorder block-ack sessions' frames (stage X2): with
    /// `slots` and `with_block_ack`, ADDBA requests are accepted, one session per
    /// TID up to `ba::SESSIONS`.
    #[allow(clippy::too_many_arguments)]
    pub fn poll_with<D: Dma + DmaRead>(&mut self, b: &mut Bringup, cmdq: &mut CommandQueue, r: &mut impl Registers, dma: &mut D,
        now: u64, mut slots: Option<&mut [ba::Slots; ba::SESSIONS]>, mut deliver: impl FnMut(&[u8])) -> bool
    {
        if self.down.is_some() { return false; }
        let cause = r.read(csr::INT);
        if cause == u32::MAX { self.down = Some(Down::Failed(Failure::Gone)); return false; }
        if cause & 0xffff_fff0 != 0xa5a5_a5a0 {
            if cause & (csr::INT_SW_ERR | csr::INT_HW_ERR) != 0 { self.down = Some(Down::Failed(Failure::Crashed { cause })); return false; }
            if cause != 0 { r.write(csr::INT, cause); }
        }
        let (family, me, bssid, protected) = (self.family, self.me, self.target.bssid, self.protected);
        let (mut freed, mut gone, mut error, mut rate) = (None, None, None, None);
        let (mut tx_ok, mut tx_failed, mut tx_failure) = (0u64, 0u64, None);
        let mut missed = 0u32;
        // A key's counters start over when the firmware takes it, in receive order:
        // frames after its answer are under the new key.
        let mut installing = self.rekey.as_ref().and_then(|k| k.keys.in_flight()).and_then(|k| match k {
            Key::Pairwise(_) => Some(0),
            Key::Group(id, _) => Some(id as usize & 3),
            Key::Integrity(..) => None,
        });
        let tk = self.rekey.as_ref().and_then(|k| k.sup.pairwise_tk());
        let rekeying = self.rekey.is_some();
        let ba_bypass = self.ba_bypass;
        let replay = self.replay_check;
        let has_slots = slots.is_some();
        let mut key_len = 0;
        let mut addba = [None; 8];
        let mut any_addba = false;
        let mut delba = None;
        // Sessions whose window moved this call (bit n: session n).
        let mut moved = 0u32;
        let mut ba_gave_up = None;
        let (scratch_mpdu, rest) = self.scratch.split_at_mut(SCRATCH_MPDU_LEN);
        let scratch: &mut [u8; 4096] = scratch_mpdu.try_into().unwrap();
        let (eth, key_rest) = rest.split_at_mut(SCRATCH_ETH_LEN);
        let key_frame: &mut [u8; eapol::MAX_FRAME] = key_rest.try_into().unwrap();
        let sessions = &mut self.ba;
        let stats = &mut self.rx_stats;
        let malformed_out = &mut self.malformed;
        let malformed_count = &mut self.malformed_count;
        let dup_flagged = &mut self.dup_flagged;
        let last_unicast = &mut self.last_unicast;
        let mut intake = Intake { pn: &mut self.pn, late: &mut self.late, bssid, rekeying, key_frame, key_len: &mut key_len, received: 0, dropped: 0, last_drop: None, replay, tid_in: [0; 8], replays: [0; 8] };
        let desc_len = if family == Family::Ax210 { 64usize } else { 48usize };
        let result = b.receive(r, dma, |p: &Packet<'_>| {
            if cmdq.on_packet(p) {
                if cmdq.answer.is_some_and(|a| !a.failed) { if let Some(id) = installing.take() { intake.pn[id] = [None; 16]; if id == 0 { intake.late.clear(); } } }
                return;
            }
            if let Some(s) = tx::parse_response(p) {
                if s.ok() { tx_ok += 1; } else { tx_failed += 1; tx_failure = Some(s.status); }
                freed = Some(s);
                return;
            }
            if let Some(r) = tlc::parse_update(p) { rate = Some(r); return; }
            if let Some(n) = parse_missed_beacons(p) { missed = missed.max(n); return; }
            if let Some((baid, nssn, tid)) = ba::parse_release(p) {
                if let Some(all) = slots.as_deref_mut() {
                    for (n, (s, sl)) in sessions.iter_mut().zip(all.iter_mut()).enumerate() {
                        let Some(s) = s.as_mut() else { continue };
                        if s.baid == baid && tid.is_none_or(|t| t == s.tid) {
                            let tid = s.tid as usize;
                            s.release(nssn, |i| intake.take_slot(sl, i, tid, &mut deliver));
                            moved |= 1 << n;
                        }
                    }
                }
                return;
            }
            // Fast path for normal single-MSDU RX data MPDUs: skip the 2-byte
            // hardware header/IV pad in place (`decap_split`) without copying the
            // entire 1.5 KiB frame through `scratch`.
            if p.is(h::LEGACY_GROUP, crate::scan::REPLY_RX_MPDU_CMD) && p.data.len() >= desc_len {
                let d = p.data;
                let len = u16::from_le_bytes([d[0], d[1]]) as usize;
                let status = u32::from_le_bytes(d[12..16].try_into().unwrap());
                if status & 3 != 3 || len < 24 || len > d.len() - desc_len { return; }
                let body = &d[desc_len..desc_len + len];
                if body[4..10] != me && body[4] & 1 == 0 { return; }
                if body[0] & 0x0c == 0x08 {
                    if body[10..16] != bssid || body[16..22] == me || body[0] & 0x40 != 0 { return; }
                    if let Some(hdr) = w::data_header_len(body) {
                        let is_qos = body[0] & 0x80 != 0;
                        let qos_off = 24 + if body[1] & 3 == 3 { 6 } else { 0 };
                        let amsdu_bit = is_qos && body[qos_off] & 0x80 != 0;
                        let prot_bit = body[1] & 0x40 != 0;
                        let ccm_ok = status & STATUS_SEC_MASK == STATUS_SEC_CCM && status & STATUS_MIC_OK != 0;
                        if !amsdu_bit && ((prot_bit && ccm_ok) || (!prot_bit && !protected)) {
                            let pad = if d[3] & 0x20 != 0 { 2usize } else { 0usize };
                            let (iv, pay_off) = if prot_bit {
                                (body.get(hdr..hdr + CCMP_HEADER), hdr + CCMP_HEADER + pad)
                            } else {
                                (None, hdr + pad)
                            };
                            if pay_off <= len {
                                if let Ok((n, tid, number)) = decap_split(&body[..hdr], iv, &body[pay_off..len], status, protected, eth) {
                                    let reorder = u32::from_le_bytes(d[16..20].try_into().unwrap());
                                    let subframe_opt = (d[3] & 0x40 != 0).then_some(d[4] & 0x7f);
                                    let last_subframe = d[4] & 0x80 != 0;
                                    let subframe = (u16::from_le_bytes([body[22], body[23]]) >> 4, subframe_opt.unwrap_or(0));
                                    let unicast = body[4] & 1 == 0;
                                    if unicast { *last_unicast = Some((status, reorder)); }
                                    let at = if has_slots { sessions.iter().position(|s| matches!(s, Some(s) if s.tid as usize == tid)) } else { None };
                                    let verdict = match (at, is_qos && unicast) {
                                        (Some(k), true) if !ba_bypass => {
                                            let s = sessions[k].as_mut().unwrap();
                                            let flagged = status & STATUS_DUPLICATE != 0;
                                            if flagged { *dup_flagged += 1; }
                                            let is_dup = flagged && body[1] & 0x08 != 0;
                                            if !is_dup && s.stored > 0 {
                                                if let Some(shift) = s.window_shift_target(reorder, tid as u8) {
                                                    let sl = &mut slots.as_deref_mut().unwrap()[k];
                                                    s.release(shift, |i| intake.take_slot(sl, i, tid, &mut deliver));
                                                    moved |= 1 << k;
                                                }
                                            }
                                            let amsdu = subframe_opt.map(|i| (i, last_subframe));
                                            let v = s.frame(reorder, tid as u8, is_dup, false, amsdu);
                                            let give_up = (2 * s.window as u32).min(BA_GIVE_UP_DROPS);
                                            if s.consecutive_drops >= give_up { ba_gave_up = Some(s.tid); s.consecutive_drops = 0; }
                                            v
                                        }
                                        _ => ba::Verdict::Outside,
                                    };
                                    match verdict {
                                        ba::Verdict::Outside | ba::Verdict::Pass => intake.take(&eth[..n], tid, number, subframe, &mut deliver),
                                        ba::Verdict::Drop => {}
                                        ba::Verdict::Hold(i) => {
                                            let k = at.unwrap();
                                            let (s, sl) = (sessions[k].as_mut().unwrap(), &mut slots.as_deref_mut().unwrap()[k]);
                                            if n <= sl.data[i].len() {
                                                sl.data[i][..n].copy_from_slice(&eth[..n]);
                                                sl.len[i] = n as u16;
                                                sl.pn[i] = number;
                                                sl.sub[i] = subframe;
                                            } else {
                                                sl.len[i] = 0;
                                                sl.pn[i] = None;
                                                sl.sub[i] = subframe;
                                                intake.dropped += 1;
                                                intake.last_drop = Some(Drop::Malformed);
                                            }
                                            s.release(ba::Session::nssn(reorder), |i| intake.take_slot(sl, i, tid, &mut deliver));
                                            moved |= 1 << k;
                                        }
                                    }
                                    return;
                                }
                            }
                        }
                    }
                }
            }
            let Some(rx) = parse_mpdu(p, family, scratch) else {
                if let Some(e) = h::parse_error(p) { error = Some(e); }
                return;
            };
            let f = rx.frame;
            if f.len() < 24 || f[4..10] != me && f[4] & 1 == 0 { return; }
            if f[0] & 0x0c == 0 {
                // Protected (robust) action frames carry a CCMP header first: not ours to parse.
                if f[16..22] == bssid && f[4..10] == me && f[1] & 0x40 == 0 {
                    if let Some(reason) = w::parse_disconnect(f) { gone = Some(reason); }
                    if let Some(req) = ba::parse_addba_request(f) { addba[req.tid as usize & 7] = Some(req); any_addba = true; }
                    if let Some((tid, _)) = ba::parse_delba(f) { delba = Some(tid); }
                }
                return;
            }
            // Data from our AP only, and not our own broadcasts relayed back.
            if f[0] & 0x0c != 0x08 || f[10..16] != bssid || f[16..22] == me { return; }
            // Null and QoS Null (subtype bit 2): no body, nothing to take or count.
            if f[0] & 0x40 != 0 { return; }
            // An A-MSDU the hardware did not split: each subframe is decapsulated
            // directly from `f` via `decap_split` with zero 4 KiB staging buffer.
            let parts = amsdu_parts(f, rx.status);
            let count = parts.map_or(1, |p| p.count);
            for part in 0..count {
                let (mut result, index, addrs) = match parts {
                    Some(p) => {
                        let (at, len) = (p.at[part].0 as usize, p.at[part].1 as usize);
                        let iv = (p.head > p.hdr).then_some(&f[p.hdr..p.head]);
                        let res = decap_split(&f[..p.hdr], iv, &f[at + 14..at + 14 + len], rx.status, protected, eth);
                        let mut a = [0u8; 12];
                        a.copy_from_slice(&f[at..at + 12]);
                        (res, part as u8, Some(a))
                    }
                    None => (decap(f, rx.status, protected, eth), rx.subframe.unwrap_or(0), None),
                };
                // The firmware passed a protected unicast frame up without decrypting it
                // (Linux's mac80211 then decrypts in software): do the same with the
                // pairwise key, then take it as if the firmware had.
                if let Err(Drop::NotDecrypted) = result {
                    if let (Some(tk), Some(hdr)) = (tk, w::data_header_len(f)) {
                        if f[1] & 0x40 != 0 && f[4] & 1 == 0 && parts.is_none() {
                            result = sw_decrypt(&tk, f, rx.raw, hdr, protected, eth, stats);
                        }
                    }
                }
                match result {
                    Ok((n, tid, number)) => {
                        // The subframe's own addresses (in an A-MSDU, address 3 is the BSSID).
                        if let Some(a) = addrs { eth[..12].copy_from_slice(&a); }
                        let subframe = (u16::from_le_bytes([f[22], f[23]]) >> 4, index);
                        let qos_unicast = f[0] & 0x80 != 0 && f[4] & 1 == 0;
                        if f[4] & 1 == 0 { *last_unicast = Some((rx.status, rx.reorder)); }
                        let at = if has_slots { sessions.iter().position(|s| matches!(s, Some(s) if s.tid as usize == tid)) } else { None };
                        let verdict = match (at, qos_unicast) {
                            (Some(k), true) if !ba_bypass => {
                                let s = sessions[k].as_mut().unwrap();
                                // A duplicate is a retry of a frame already taken. The bit
                                // alone is not trusted: on newer firmware bits 16..31 of this
                                // word are the A1 hash and filter status, and a set bit 22
                                // there dropped good frames for no reason.
                                let flagged = rx.status & STATUS_DUPLICATE != 0;
                                if flagged { *dup_flagged += 1; }
                                let is_dup = flagged && f[1] & 0x08 != 0;
                                // If `sn` jumped past `[head, head + window)`, release strictly older
                                // held frames in order first so the new frame cannot alias a slot.
                                if !is_dup && s.stored > 0 {
                                    if let Some(shift) = s.window_shift_target(rx.reorder, tid as u8) {
                                        let sl = &mut slots.as_deref_mut().unwrap()[k];
                                        s.release(shift, |i| intake.take_slot(sl, i, tid, &mut deliver));
                                        moved |= 1 << k;
                                    }
                                }
                                let amsdu = match parts {
                                    Some(_) => Some((part as u8, part + 1 == count)),
                                    None => rx.subframe.map(|i| (i, rx.last_subframe)),
                                };
                                let v = s.frame(rx.reorder, tid as u8, is_dup, false, amsdu);
                                // A firmware window out of step with the AP: every frame comes
                                // marked old and is dropped (`iwl_mvm_oldsn_workaround`). Hand
                                // frames up unordered from now on rather than lose them all.
                                let give_up = (2 * s.window as u32).min(BA_GIVE_UP_DROPS);
                                if s.consecutive_drops >= give_up { ba_gave_up = Some(s.tid); s.consecutive_drops = 0; }
                                v
                            }
                            _ => ba::Verdict::Outside,
                        };
                        match verdict {
                            ba::Verdict::Outside | ba::Verdict::Pass => intake.take(&eth[..n], tid, number, subframe, &mut deliver),
                            ba::Verdict::Drop => {}
                            ba::Verdict::Hold(i) => {
                                let k = at.unwrap();
                                let (s, sl) = (sessions[k].as_mut().unwrap(), &mut slots.as_deref_mut().unwrap()[k]);
                                if n <= sl.data[i].len() {
                                    sl.data[i][..n].copy_from_slice(&eth[..n]);
                                    sl.len[i] = n as u16;
                                    sl.pn[i] = number;
                                    sl.sub[i] = subframe;
                                } else {
                                    sl.len[i] = 0;
                                    sl.pn[i] = None;
                                    sl.sub[i] = subframe;
                                    intake.dropped += 1;
                                    intake.last_drop = Some(Drop::Malformed);
                                }
                                s.release(ba::Session::nssn(rx.reorder), |i| intake.take_slot(sl, i, tid, &mut deliver));
                                moved |= 1 << k;
                            }
                        }
                    }
                    // A frame with no payload (null data) is not an error.
                    Err(Drop::Malformed) if parts.is_none() && w::data_header_len(f) == Some(f.len()) => {}
                    Err(d) => {
                        intake.dropped += 1;
                        intake.last_drop = Some(d);
                        let (head, diag_len) = match parts {
                            Some(p) => p.diag_head(f, part),
                            None => {
                                let mut head = [0u8; MALFORMED_HEAD];
                                let k = f.len().min(MALFORMED_HEAD);
                                head[..k].copy_from_slice(&f[..k]);
                                (head, f.len())
                            }
                        };
                        if d != Drop::Malformed {
                            let tid = if f[0] & 0x80 != 0 && f.len() > 24 { f[24] & 0x0f } else { 0 };
                            if d == Drop::NotDecrypted { stats.tid_not_decrypted[(tid as usize).min(7)] += 1; }
                            stats.last_other = Some(Dropped { kind: d, head, len: diag_len as u16, status: rx.status, tid });
                        } else {
                            *malformed_out = Some(Malformed { head, len: diag_len as u16, status: rx.status, subframe: rx.subframe });
                            *malformed_count += 1;
                        }
                    }
                }
            }
        });
        let (received, dropped, last_drop, tid_in, replays) = (intake.received, intake.dropped, intake.last_drop, intake.tid_in, intake.replays);
        if received != 0 || dropped != 0 {
            for t in 0..8 {
                self.rx_stats.tid_in[t] += tid_in[t];
                self.rx_stats.replays[t] += replays[t];
            }
        }
        if let Some(tid) = ba_gave_up { if self.ba_step == BaStep::Idle { self.ba_step = BaStep::Remove(tid, true); self.ba_gave_up += 1; } }
        self.received += received;
        self.dropped += dropped;
        if last_drop.is_some() { self.last_drop = last_drop; }
        // A window the firmware stopped moving (its own release timer should
        // fire first): give up on the holes after a while.
        if has_slots {
            for n in 0..ba::SESSIONS {
                if moved & (1 << n) != 0 || self.ba[n].is_none_or(|s| s.stored == 0) { self.ba_moved[n] = now; continue; }
                if now.saturating_sub(self.ba_moved[n]) < BA_STUCK_US { continue; }
                if let (Some(s), Some(all)) = (self.ba[n].as_mut(), slots.as_deref_mut()) {
                    let sl = &mut all[n];
                    let tid = s.tid as usize;
                    let kf: &mut [u8; eapol::MAX_FRAME] = (&mut self.scratch[SCRATCH_MPDU_LEN + SCRATCH_ETH_LEN..]).try_into().unwrap();
                    let mut flush_key_len = 0;
                    let mut intake = Intake { pn: &mut self.pn, late: &mut self.late, bssid, rekeying, key_frame: kf, key_len: &mut flush_key_len, received: 0, dropped: 0, last_drop: None, replay, tid_in: [0; 8], replays: [0; 8] };
                    s.flush(|i| intake.take_slot(sl, i, tid, &mut deliver));
                    self.received += intake.received;
                    self.dropped += intake.dropped;
                    if flush_key_len > 0 { key_len = flush_key_len; }
                    self.ba_flushes += 1;
                }
                self.ba_moved[n] = now;
            }
        }
        if let Some(s) = freed { self.tx.release(dma, &b.layout, s); }
        self.tx_ok += tx_ok;
        self.tx_failed += tx_failed;
        if let Some(f) = tx_failure { self.tx_last_failure = f; }
        if let Err(id) = result { self.down = Some(Down::Failed(Failure::BadRxBuffer(id))); return false; }
        if let Some(e) = error { self.down = Some(Down::Failed(Failure::Firmware(e))); return false; }
        if let Some(reason) = gone { self.down = Some(Down::Disconnected(reason)); return false; }
        self.missed_beacons = self.missed_beacons.max(missed);
        if missed > BEACON_LOSS { self.down = Some(Down::BeaconLoss(missed)); return false; }
        if let Some(rate) = rate { self.rate = rate; }
        if key_len > 0 {
            let mut kf = [0u8; eapol::MAX_FRAME];
            kf[..key_len].copy_from_slice(&self.scratch[SCRATCH_MPDU_LEN + SCRATCH_ETH_LEN..SCRATCH_MPDU_LEN + SCRATCH_ETH_LEN + key_len]);
            self.on_key_message(&kf[..key_len]);
        }
        if any_addba {
            for (waiting, req) in self.addba.iter_mut().zip(addba) { if req.is_some() { *waiting = req; } }
        }
        if let Some(tid) = delba { if self.session_of(tid).is_some() && self.ba_step == BaStep::Idle { self.ba_step = BaStep::Remove(tid, false); } }
        // One command at a time: rate control waits for keys, keys for rate control.
        if !self.rate_control_step(b, cmdq, r, dma, now) { return true; }
        if !self.multicast_step(b, cmdq, r, dma, now) { return true; }
        // The answer to a key message goes out before its keys go in.
        if let Some((eth, n)) = self.reply {
            if self.send(b, r, dma, &eth[..n]).is_err() { return true; }
            self.reply = None;
        }
        match self.rekey.as_mut().map(|k| k.keys.install(b, cmdq, r, dma, now)) {
            Some(Ok(Some(_))) => self.rekeyed += 1,
            Some(Err(f)) => { self.down = Some(Down::Failed(f)); return false; }
            _ => {}
        }
        if self.rekey.as_ref().is_none_or(|k| k.keys.idle()) {
            let held = slots.as_deref_mut();
            self.block_ack_step(b, cmdq, r, dma, now, held, &mut deliver);
        }
        true
    }

    /// Stage X2: answers ADDBA requests (after the firmware has the session) and
    /// ends sessions the AP deletes. One command or frame per call.
    #[allow(clippy::too_many_arguments)]
    fn block_ack_step<D: Dma + DmaRead>(&mut self, b: &Bringup, cmdq: &mut CommandQueue, r: &mut impl Registers, dma: &mut D, now: u64,
        slots: Option<&mut [ba::Slots; ba::SESSIONS]>, deliver: &mut impl FnMut(&[u8]))
    {
        if !matches!(self.rate_control, RateControl::Off | RateControl::On | RateControl::Refused) { return; }
        if matches!(self.multicast, Setup::Wanted | Setup::Sent(_)) { return; }
        let can = slots.is_some() && self.ba_command.is_some();
        let he = self.target.mode().he;
        match self.ba_step {
            BaStep::Idle => {
                // Best effort first (TID 0 and 3), then the rest in TID order.
                let next = [0usize, 3, 1, 2, 4, 5, 6, 7].into_iter().find(|&t| self.addba[t].is_some());
                if let Some(mut req) = next.and_then(|t| self.addba[t].take()) {
                    let window = ba::window_for_mode(&req, he);
                    req.window = window;
                    // Already ours (a renewed request): accept at once, start over at its SSN.
                    if let Some(n) = self.session_of(req.tid).filter(|_| can) {
                        let s = self.ba[n].unwrap();
                        self.ba[n] = Some(ba::Session::new(s.tid, s.baid, req.ssn, window));
                        self.ba_step = BaStep::Respond(req, ba::STATUS_SUCCESS);
                    } else if !can || self.ba.iter().all(|s| s.is_some()) {
                        self.ba_step = BaStep::Respond(req, ba::STATUS_REQUEST_DECLINED);
                    } else if cmdq.pending.is_some() {
                        self.addba[req.tid as usize & 7] = Some(req); // after the command in flight
                        return;
                    } else {
                        let version = self.ba_command.unwrap();
                        let sent = if version > 0 {
                            let mut c = [0u8; ba::BAID_CONFIG_BYTES];
                            ba::baid_add(&mut c, req.tid, req.ssn, window);
                            cmdq.send(dma, r, &b.layout, b.base, h::DATA_PATH_GROUP, ba::RX_BAID_ALLOCATION_CONFIG_CMD, 0, &c)
                        } else {
                            let mut c = [0u8; crate::join::ADD_STA_BYTES];
                            ba::add_sta_ba(&mut c, req.tid, req.ssn, window, true);
                            cmdq.send(dma, r, &b.layout, b.base, h::LONG_GROUP, h::ADD_STA, 0, &c)
                        };
                        self.ba_step = match sent {
                            Ok(_) => BaStep::Sent(now, req),
                            Err(_) => BaStep::Respond(req, ba::STATUS_REQUEST_DECLINED),
                        };
                        return;
                    }
                }
                self.block_ack_step_respond(b, r, dma);
            }
            BaStep::Sent(since, req) => {
                if let Some(a) = cmdq.answer.take() {
                    let word = cmdq.response[..a.len.min(cmdq::RESPONSE_BYTES)].get(..4).map(|w| u32::from_le_bytes(w.try_into().unwrap()));
                    let baid = if a.failed { None } else if self.ba_command.unwrap_or(0) > 0 {
                        word.map(|w| w as u8).filter(|&b| b < ba::INVALID_BAID)
                    } else { word.and_then(ba::baid_of_add_sta) };
                    match baid {
                        Some(baid) => {
                            // A free place was checked before the command went out.
                            let n = self.ba.iter().position(|s| s.is_none()).unwrap_or(0);
                            self.ba[n] = Some(ba::Session::new(req.tid, baid, req.ssn, ba::window_for_mode(&req, he)));
                            self.ba_moved[n] = now;
                            self.ba_sessions += 1;
                            self.ba_step = BaStep::Respond(req, ba::STATUS_SUCCESS);
                        }
                        None => self.ba_step = BaStep::Respond(req, ba::STATUS_REQUEST_DECLINED),
                    }
                    self.block_ack_step_respond(b, r, dma);
                } else if now.saturating_sub(since) >= COMMAND_US {
                    cmdq.abandon();
                    self.ba_step = BaStep::Respond(req, ba::STATUS_REQUEST_DECLINED);
                }
            }
            BaStep::Respond(..) => self.block_ack_step_respond(b, r, dma),
            BaStep::Delba(tid) => {
                let mut out = [0u8; 64];
                self.seq = (self.seq + 1) & 0xfff;
                let n = ba::delba(&mut out, &self.target.bssid, &self.me, self.seq, tid, ba::REASON_UNSPECIFIED);
                let rate = tx::management_rate(&self.target);
                if self.tx.send(dma, r, &b.layout, b.base, &out[..n], w::MGMT_HEADER, tx::FLAG_CMD_RATE | tx::FLAG_ENCRYPT_DIS, rate).is_ok() {
                    self.ba_step = BaStep::Idle;
                }
            }
            BaStep::Remove(tid, tell_ap) => {
                if cmdq.pending.is_some() { return; }
                let Some(n) = self.session_of(tid) else { self.ba_step = BaStep::Idle; return };
                let mut s = self.ba[n].take().unwrap();
                // Whatever is held goes up before the session ends.
                if let Some(all) = slots {
                    let sl = &mut all[n];
                    let tid = s.tid as usize;
                    let kf: &mut [u8; eapol::MAX_FRAME] = (&mut self.scratch[SCRATCH_MPDU_LEN + SCRATCH_ETH_LEN..]).try_into().unwrap();
                    let mut key_len = 0;
                    let mut intake = Intake { pn: &mut self.pn, late: &mut self.late, bssid: self.target.bssid, rekeying: false, key_frame: kf, key_len: &mut key_len, received: 0, dropped: 0, last_drop: None, replay: self.replay_check, tid_in: [0; 8], replays: [0; 8] };
                    s.flush(|i| intake.take_slot(sl, i, tid, deliver));
                    self.received += intake.received;
                }
                let version = self.ba_command.unwrap_or(0);
                let _ = if version > 0 {
                    let mut c = [0u8; ba::BAID_CONFIG_BYTES];
                    ba::baid_remove(&mut c, version, s.tid, s.baid);
                    cmdq.send(dma, r, &b.layout, b.base, h::DATA_PATH_GROUP, ba::RX_BAID_ALLOCATION_CONFIG_CMD, 0, &c)
                } else {
                    let mut c = [0u8; crate::join::ADD_STA_BYTES];
                    ba::add_sta_ba(&mut c, s.tid, 0, 0, false);
                    cmdq.send(dma, r, &b.layout, b.base, h::LONG_GROUP, h::ADD_STA, 0, &c)
                };
                self.ba_step = BaStep::Removing(now);
                self.ba_delba = tell_ap.then_some(tid);
            }
            BaStep::Removing(since) => {
                if cmdq.answer.take().is_some() || now.saturating_sub(since) >= COMMAND_US {
                    if cmdq.pending.is_some() { cmdq.abandon(); }
                    self.ba_step = match self.ba_delba.take() { Some(tid) => BaStep::Delba(tid), None => BaStep::Idle };
                }
            }
        }
    }

    /// Sends the ADDBA response that is waiting, if the queue has room.
    fn block_ack_step_respond<D: Dma>(&mut self, b: &Bringup, r: &mut impl Registers, dma: &mut D) {
        let BaStep::Respond(req, status) = self.ba_step else { return };
        let mut out = [0u8; 64];
        // Management frames share the non-QoS sequence counter.
        self.seq = (self.seq + 1) & 0xfff;
        let n = ba::addba_response(&mut out, &self.target.bssid, &self.me, self.seq, &req, status);
        let rate = tx::management_rate(&self.target);
        if self.tx.send(dma, r, &b.layout, b.base, &out[..n], w::MGMT_HEADER, tx::FLAG_CMD_RATE | tx::FLAG_ENCRYPT_DIS, rate).is_ok() {
            if status != ba::STATUS_SUCCESS { self.ba_declined += 1; }
            self.ba_step = BaStep::Idle;
        }
    }

    /// Sends TLC_MNG_CONFIG_CMD when nothing else is in flight and takes its answer.
    /// Returns false while it is in flight (the command queue is busy).
    fn rate_control_step<D: Dma + DmaRead>(&mut self, b: &Bringup, cmdq: &mut CommandQueue, r: &mut impl Registers, dma: &mut D, now: u64) -> bool {
        match self.rate_control {
            RateControl::Wanted(version) if cmdq.pending.is_none() && self.rekey.as_ref().is_none_or(|k| k.keys.idle()) => {
                let mut c = [0u8; tlc::CONFIG_BYTES];
                tlc::config(&mut c, version, &self.target);
                match cmdq.send(dma, r, &b.layout, b.base, h::DATA_PATH_GROUP, tlc::TLC_MNG_CONFIG_CMD, 0, &c) {
                    Ok(_) => { self.rate_control = RateControl::Sent(now); false }
                    Err(cmdq::Error::Busy) => true,
                    Err(_) => { self.rate_control = RateControl::Refused; true }
                }
            }
            RateControl::Sent(since) => {
                if let Some(a) = cmdq.answer.take() {
                    self.rate_control = if a.failed { RateControl::Refused } else { RateControl::On };
                    true
                } else if now.saturating_sub(since) >= COMMAND_US {
                    cmdq.abandon();
                    self.rate_control = RateControl::Refused;
                    true
                } else { false }
            }
            _ => true,
        }
    }

    /// Sends MCAST_FILTER_CMD once rate control is settled and takes its answer.
    /// Returns false while it is in flight. A refusal leaves broadcasts working.
    fn multicast_step<D: Dma + DmaRead>(&mut self, b: &Bringup, cmdq: &mut CommandQueue, r: &mut impl Registers, dma: &mut D, now: u64) -> bool {
        match self.multicast {
            Setup::Wanted if matches!(self.rate_control, RateControl::Off | RateControl::On | RateControl::Refused)
                && cmdq.pending.is_none() && self.rekey.as_ref().is_none_or(|k| k.keys.idle()) => {
                let c = mcast_filter(&self.target.bssid);
                match cmdq.send(dma, r, &b.layout, b.base, h::LEGACY_GROUP, h::MCAST_FILTER_CMD, 0, &c) {
                    Ok(_) => { self.multicast = Setup::Sent(now); false }
                    Err(cmdq::Error::Busy) => true,
                    Err(_) => { self.multicast = Setup::Refused; true }
                }
            }
            Setup::Sent(since) => {
                if let Some(a) = cmdq.answer.take() {
                    self.multicast = if a.failed { Setup::Refused } else { Setup::On };
                    true
                } else if now.saturating_sub(since) >= COMMAND_US {
                    cmdq.abandon();
                    self.multicast = Setup::Refused;
                    true
                } else { false }
            }
            _ => true,
        }
    }

    /// A key message from the AP after the handshake: answered, its keys queued.
    fn on_key_message(&mut self, frame: &[u8]) {
        let Some(k) = self.rekey.as_mut() else { return };
        self.rekey_messages += 1;
        let mut reply = [0u8; eapol::MAX_FRAME];
        match k.sup.receive(frame, &mut reply) {
            Ok((n, install)) => {
                k.keys.queue(install);
                if n > 0 {
                    let mut eth = [0u8; 14 + eapol::MAX_FRAME];
                    eth[..6].copy_from_slice(&self.target.bssid);
                    eth[6..12].copy_from_slice(&self.me);
                    eth[12..14].copy_from_slice(&eapol::ETHERTYPE.to_be_bytes());
                    eth[14..14 + n].copy_from_slice(&reply[..n]);
                    // Sent under the current keys, before the new ones go in (`poll`
                    // retries it while the TX queue is full).
                    self.reply = Some((eth, 14 + n));
                }
            }
            Err(e) => self.rekey_error = Some(e),
        }
    }
}
