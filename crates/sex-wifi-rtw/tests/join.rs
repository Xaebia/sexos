// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Joining a BSS (`join`): the host commands byte for byte against values
//! worked out by hand from the Linux structs (rtw89 at 007722b8211f: the
//! security CAM command, `rtw89_h2c_dctlinfo_ud_v1`, `rtw89_h2c_addr_cam_v0`
//! with keys and AID, the association CMAC table with HE padding,
//! `rtw89_h2c_bcnfltr`, the general packet command, the PS-Poll / null
//! templates of mac80211), the key slot and security CAM rules, and whole
//! connections on the simulated chip: the commands of each mac80211 step
//! in Linux's order, the templates offloaded and deleted, the port set for
//! the BSS, DIG paused and resumed, keys added and removed, and the
//! failure paths (refused or unanswered templates, no free slot).
mod sim;
use sex_wifi_rtw::boot::FwChannel;
use sex_wifi_rtw::chan::Band;
use sex_wifi_rtw::h2c::Header;
use sex_wifi_rtw::hostif_regs as h;
use sex_wifi_rtw::join::{self, AddrCamSec, Bss, CamPeer, Error, FwFeatures, Join, KeyError, Outcome, SecCam, StaInfo, Step};
use sex_wifi_rtw::join_regs as j;
use sex_wifi_rtw::link::Link;
use sex_wifi_rtw::pcie::{self, FwCmdRing, Layout};
use sex_wifi_rtw::power::{PowerOn, RTL8852C_PCIE};
use sex_wifi_rtw::regs as r;
use sex_wifi_rtw::scan::ChipState;
use sex_wifi_rtw::seq::{Progress, Sequence, Step as SeqStep};
use sex_wifi_rtw::tx::Cipher;
use sex_wifi_rtw::vif::{self, Vif};
use sim::{Memory, SimChip, BUS_BASE};

const REGION: u64 = 8 << 20;
const MAC: [u8; 6] = [0x00, 0xe0, 0x4c, 0x88, 0x52, 0xc1];
const AP: [u8; 6] = [0x02, 0x11, 0x22, 0x33, 0x44, 0x55];
const BB: u32 = 0x1_0000;

fn words(b: &[u8]) -> Vec<u32> { b.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() }

// ---- byte layouts ----

#[test]
fn sec_cam_commands() {
    let mut key = [0u8; 32];
    for (i, k) in key.iter_mut().enumerate() { *k = i as u8; }
    // CCMP in entry 5, sequence 1: MAC (1) / SEC_CAM (0xa) / SEC_UPD (1),
    // receive ack only, 8 + 24 bytes. w0: index 5, offset 0, length 20;
    // w1: type 6; then key bytes 0..15.
    let p = join::sec_cam_packet(5, 6, false, &key, 1);
    let (hd, len) = Header::decode(p[..8].try_into().unwrap());
    assert_eq!((hd.cat, hd.class, hd.func, hd.rec_ack, hd.done_ack, len), (1, 0xa, 1, true, false, 32));
    assert_eq!(words(&p[8..]), [0x0014_0005, 6, 0x0302_0100, 0x0706_0504, 0x0b0a_0908, 0x0f0e_0d0c]);
    // The second half of a GCMP-256 key in entries 7/8: index 8, ext bit,
    // key bytes 16..31.
    let p = join::sec_cam_payload(7, 9, true, &key);
    assert_eq!(words(&p), [0x0014_0008, 0x19, 0x1312_1110, 0x1716_1514, 0x1b1a_1918, 0x1f1e_1d1c]);
}

#[test]
fn dctl_key_fields() {
    // Slots 0 (pairwise, CAM 3, key id 0) and 2 (group, CAM 4, key id 1).
    let s = AddrCamSec { sec_ent_mode: 2, map: 0b101, keyid: [0, 0, 1, 0, 0, 0, 0], ent: [3, 0, 4, 0, 0, 0, 0] };
    let p = join::dctl_sec_cam_packet(0, &s, 2);
    let (hd, len) = Header::decode(p[..8].try_into().unwrap());
    // MAC / FR_EXCHG (5) / DCTLINFO_UD_V1 (9), no acks (sequence 2).
    assert_eq!((hd.class, hd.func, hd.rec_ack, hd.done_ack, len), (5, 9, false, false, 76));
    let mut want = [0u32; 17];
    want[0] = 0x80;                 // c0: MAC id 0, operation
    want[5] = 1 << 22;              // w4: slot 2's key id
    want[13] = 0xfffc_0000;         // m4: the seven key id fields
    want[6] = 0x0400_0305;          // w5: valid 0b101, entries 3, 0, 4
    want[14] = 0xffff_ffff;
    want[15] = 0xffff_ffff;         // m6 (w6 all zero)
    assert_eq!(words(&p[8..]), want);
}

fn station_bssid() -> Vif { Vif { bssid: AP, ..Vif::station(MAC) } }

#[test]
fn addr_cam_with_station_and_keys() {
    // Without a station and keys it is the interface's command.
    let v = station_bssid();
    let p = CamPeer { tma: AP, mac_id: 0, aid: 0, sec: AddrCamSec::new(), nontransmitted: false };
    assert_eq!(join::addr_cam_payload(&v, &p), vif::addr_cam_payload(&v));

    // Associated (infrastructure, HE trigger, colour 5), AID 0x123, the
    // AP's address, two keys; a non-transmitted BSSID matches 5 bytes.
    let v = Vif { net_type: 2, trigger: true, bss_color: 5, ..station_bssid() };
    let s = AddrCamSec { sec_ent_mode: 2, map: 0b100001, keyid: [0, 0, 0, 0, 0, 2, 0], ent: [3, 0, 0, 0, 0, 9, 0] };
    let bssid_peer = [0x02, 0x11, 0x22, 0x33, 0x44, 0x50];
    let p = CamPeer { tma: bssid_peer, mac_id: 0, aid: 0x1123, sec: s, nontransmitted: true };
    let w = words(&join::addr_cam_payload(&v, &p));
    let hash = |a: &[u8; 6]| a.iter().fold(0u8, |x, b| x ^ b) as u32;
    assert_eq!(w[2], 1 | 2 << 1 | hash(&MAC) << 16 | hash(&bssid_peer) << 24);
    assert_eq!(w[5], u32::from_le_bytes([MAC[4], MAC[5], 0x02, 0x11]));
    assert_eq!(w[6], u32::from_le_bytes([0x22, 0x33, 0x44, 0x50]));
    assert_eq!(w[8], 1 << 14);                                  // TF_TRS; port 0, MAC id 0
    assert_eq!(w[9], 0x123 | 2 << 16 | 2 << 28);                 // AID12, mode normal, slot 5 key id 2
    assert_eq!(w[10], 0b100001 | 3 << 8);                       // valid, ent0 = 3
    assert_eq!(w[11], 9 << 16);                                 // ent5 = 9
    assert_eq!(w[13], 1 | 0x1f << 2 | 5 << 8 | 0x02 << 16 | 0x11 << 24); // BSSID CAM: 5-byte mask, colour, AP
    // AID is only written for "infrastructure".
    let v = Vif { net_type: 0, ..v };
    assert_eq!(words(&join::addr_cam_payload(&v, &p))[9], 2 << 16 | 2 << 28);
}

#[test]
fn assoc_cmac_table() {
    // MAC id 0, port 0, 2.4 GHz (CCK 1M = 0), pads 16/8/0/8 µs, HE AP.
    let p = join::assoc_cmac_tbl_packet(0, 0, 0, &[2, 1, 0, 1, 1], true, 3);
    let (hd, len) = Header::decode(p[..8].try_into().unwrap());
    assert_eq!((hd.class, hd.func, hd.done_ack, len), (5, 0xa, true, 76));
    let mut want = [0u32; 17];
    want[0] = 0x80;
    want[1] = 1 << 25 | 1 << 26;          // DISRTSFB, DISDATAFB
    want[6] = 1 << 13;                    // BSR queue size format (HE)
    want[7] = 1 << 17 | 2 | 1 << 2 | 1 << 6; // ULDL, paddings 20/40/80/160
    want[9] = 1 << 25 | 1 << 26;
    want[10] = 0xf << 28 | 1 << 11;       // RTS lowest rate, RTS TX count select
    want[11] = 1 << 6;                    // data TX count select
    want[13] = 7;                         // multi-port id
    want[14] = 1 << 13;
    want[15] = 1 << 17 | 0xff;
    assert_eq!(words(&p[8..]), want);
    // 5 GHz: the RTS floor is OFDM 6M (4); port 2; no HE.
    let w = words(&join::assoc_cmac_tbl_payload(0, 2, 4, &[0; 5], false));
    assert_eq!((w[2], w[5], w[6], w[7]), (4 << 28, 2, 0, 1 << 17));
}

#[test]
fn he_padding() {
    let mut cap = [0u8; 11];
    let mut ppe = [0u8; 25];
    // No PPE thresholds: the nominal padding (cap 9 bits 7:6) everywhere.
    cap[9] = 0x80;
    assert_eq!(join::he_pkt_padding(&cap, &ppe, 1), [2; 5]);
    // PPE thresholds for RU indexes 0 and 1, two streams (NSS index 1):
    // bit 7 + 2 RUs * 6 bits * 1 = 19 -> RU 0: PPET16 3 / PPET8 7 -> 16 µs;
    // RU 1 at bit 25: PPET16 5 / PPET8 2 -> 8 µs; RUs 2.. absent -> 1.
    cap[6] = 0x80;
    ppe[0] = 0x18 | 1;
    ppe[2] = 0xd8;
    ppe[3] = 0x2b;
    assert_eq!(join::he_pkt_padding(&cap, &ppe, 1), [2, 1, 1, 1, 1]);
    // One stream, RU 0 only: bit 7 -> PPET16 and PPET8 both 7 ("none")
    // -> 0 µs.
    let mut p0 = [0u8; 25];
    p0[0] = 0x08 | 0x80;
    p0[1] = 0x1f;
    assert_eq!(join::he_pkt_padding(&cap, &p0, 0), [0, 1, 1, 1, 1]);
}

#[test]
fn general_packet_beacon_filter_and_templates() {
    let p = join::general_pkt_packet(0, [1, 2, 3], 4);
    let (hd, len) = Header::decode(p[..8].try_into().unwrap());
    // MAC / FW_INFO (0) / GENERAL_PKT (1), done ack (and receive ack on
    // sequence 4).
    assert_eq!((hd.class, hd.func, hd.rec_ack, hd.done_ack, len), (0, 1, true, true, 14));
    assert_eq!(p[8..], [0, 0xff, 1, 2, 3, 0xff]);

    // Connect, defaults (-70 dBm, hysteresis 4), loss count 60 (v1).
    let p = join::bcn_fltr_packet(true, 0, 0, 0, true, 5);
    let (hd, len) = Header::decode(p[..8].try_into().unwrap());
    assert_eq!((hd.class, hd.func, hd.done_ack, len), (9, 0x1e, true, 12));
    assert_eq!(words(&p[8..]), [0x0028_4c67]);
    assert_eq!(join::bcn_fltr_payload(true, 0, 0, 0, false), 0x0028_4f07u32.to_le_bytes());
    assert_eq!(join::bcn_fltr_payload(false, 3, -80, 2, true), 0x031e_2c60u32.to_le_bytes());

    assert_eq!(join::pspoll_template(1, &AP, &MAC)[..], [&[0xa4, 0x00, 0x01, 0xc0][..], &AP, &MAC].concat()[..]);
    let (f, n) = join::nullfunc_template(&AP, &MAC, false);
    assert_eq!(f[..n], [&[0x48, 0x01, 0, 0][..], &AP, &MAC, &AP, &[0, 0]].concat()[..]);
    let (f, n) = join::nullfunc_template(&AP, &MAC, true);
    assert_eq!(f[..n], [&[0xc8, 0x01, 0, 0][..], &AP, &MAC, &AP, &[0, 0, 7, 0]].concat()[..]);
}

#[test]
fn key_slots_and_security_cam() {
    let bip = 10;
    let mut s = AddrCamSec::new();
    assert_eq!((s.slot_for(6, true), s.slot_for(6, false), s.slot_for(bip, false)), (Some(0), Some(2), Some(5)));
    s.map = 0b0011_1111;
    assert_eq!((s.slot_for(6, true), s.slot_for(6, false), s.slot_for(bip, false)), (None, None, Some(6)));
    s.map = 0b0111_1111;
    assert_eq!(s.slot_for(bip, false), None);
    s.sec_ent_mode = 1; // all unicast
    s.map = 0b0011_1011;
    assert_eq!(s.slot_for(6, false), Some(2));
    s.sec_ent_mode = 3; // four groups
    s.map = 0b0001_1100;
    assert_eq!((s.slot_for(6, false), s.slot_for(bip, false)), (Some(5), Some(6)));
    s.map |= 1 << 6;
    assert_eq!(s.slot_for(bip, false), None);
    s.sec_ent_mode = 0;
    assert_eq!(s.slot_for(6, true), None);

    let mut c = SecCam::default();
    assert_eq!(c.alloc(false), Some(0));
    assert_eq!(c.alloc(true), Some(1));
    assert!(c.in_use(2) && c.is_key(1) && !c.is_key(2));
    c.free(0);
    // A 256-bit key needs two free neighbours: 0 alone does not do.
    assert_eq!(c.alloc(true), Some(3));
    assert_eq!(c.alloc(false), Some(0));
    c.free(1);
    assert!(!c.in_use(1) && !c.in_use(2));
    let mut c = SecCam::default();
    for i in 0..127 { assert_eq!(c.alloc(false), Some(i)); }
    assert_eq!(c.alloc(true), None);
    assert_eq!(c.alloc(false), Some(127));
    assert_eq!(c.alloc(false), None);

    assert_eq!(join::hw_key_type(Cipher::Gcmp256), Ok((9, true)));
    assert_eq!(join::hw_key_type(Cipher::AesCmac), Ok((10, false)));
    assert_eq!(join::hw_key_type(Cipher::BipGmac128), Err(KeyError::NotSupported));
    assert_eq!(FwFeatures::rtl8852c(0, 27, 56, 9), FwFeatures { beacon_filter: false, beacon_loss_count_v1: false });
    assert_eq!(FwFeatures::rtl8852c(0, 27, 128, 0), FwFeatures { beacon_filter: true, beacon_loss_count_v1: true });
}

// ---- whole connections ----

fn run(chip: &mut SimChip, steps: &'static [SeqStep]) {
    let mut p = Sequence::for_cut(steps, 1);
    let mut now = 0u64;
    while let Progress::More { wait_us } = p.advance(chip, now).unwrap() { now += wait_us.max(1) as u64; }
}

struct Rig { chip: SimChip, mem: Memory, link: Link, now: u64, buf: Vec<u8> }

/// Rings up, firmware answering commands; the interface as
/// `AddInterface` leaves it (its port running).
fn rig() -> Rig {
    let mut chip = SimChip::new();
    let mut mem = Memory::new(REGION as usize);
    chip.attach(mem.clone());
    let l = Layout::standard(REGION).unwrap();
    let mut p = PowerOn::new(RTL8852C_PCIE);
    let mut now = 0;
    while let Progress::More { wait_us } = p.advance(&mut chip, now).unwrap() { now += wait_us as u64; }
    run(&mut chip, pcie::PRE_RINGS);
    pcie::post_rx_buffers(&mut mem, &l, BUS_BASE);
    pcie::program_rings(&mut chip, &l, BUS_BASE);
    run(&mut chip, pcie::POST_RINGS);
    chip.regs.insert(r::WCPU_FW_CTRL, 7 << r::FWDL_STS_SHIFT);
    chip.fw_acks = true;
    let link = Link::new(FwChannel { ring: FwCmdRing::new(&l), layout: l, base: BUS_BASE });
    Rig { chip, mem, link, now, buf: vec![0u8; pcie::RX_BUF_BYTES as usize] }
}

/// (class, function, payload) of the host commands sent since `from`.
fn cmds(chip: &SimChip, from: usize) -> Vec<(u8, u8, Vec<u8>)> {
    chip.fwcmds[from..].iter().map(|(_, p)| {
        let (hd, _) = Header::decode(p[..8].try_into().unwrap());
        (hd.class, hd.func, p[8..].to_vec())
    }).collect()
}
fn kinds(c: &[(u8, u8, Vec<u8>)]) -> Vec<(u8, u8)> { c.iter().map(|(a, b, _)| (*a, *b)).collect() }

const ADDR_CAM: (u8, u8) = (6, 0);
const CCTL: (u8, u8) = (5, 0xa);
const DCTL: (u8, u8) = (5, 9);
const JOIN: (u8, u8) = (8, 0);
const PKT: (u8, u8) = (9, 1);
const GENERAL: (u8, u8) = (0, 1);
const BCNFLTR: (u8, u8) = (9, 0x1e);
const SEC: (u8, u8) = (0xa, 1);
const RA: (u8, u8) = (1, 0);

/// Runs the operation started on `jn` to its end; counts `RfkChannel` asks.
fn drive(rig: &mut Rig, jn: &mut Join) -> (Outcome, u32, u64) {
    let (o, rfk, t, _) = drive_log(rig, jn);
    (o, rfk, t)
}

/// `drive`, with the order of the caller's steps ("rfk" and the coex
/// notices).
fn drive_log(rig: &mut Rig, jn: &mut Join) -> (Outcome, u32, u64, Vec<String>) {
    let (mut rfk, start, mut log) = (0, rig.now, Vec::new());
    for _ in 0..100_000 {
        let h2c_before = rig.chip.fwcmds.len();
        let step = jn.advance(&mut rig.chip, &mut rig.mem, &mut rig.link, &mut rig.buf, rig.now, |_| {}).unwrap();
        for _ in h2c_before..rig.chip.fwcmds.len() { log.push("h2c".to_string()); }
        match step {
            Step::More { wait_us } => rig.now += wait_us as u64,
            Step::RfkChannel => { rfk += 1; log.push("rfk".into()); jn.rfk_done(); }
            Step::Btc(n) => { log.push(format!("{n:?}")); jn.btc_done(); }
            Step::Done(o) => { return (o, rfk, rig.now - start, log); }
        }
    }
    panic!("operation never ended");
}

fn bss() -> Bss { Bss { bssid: AP, aid: 3, beacon_int: 100, dtim_period: 2, he_support: true, bss_color: 9, ..Bss::default() } }

fn he_sta() -> StaInfo {
    let mut s = StaInfo::new(AP);
    s.wme = true;
    s.has_he = true;
    s.rx_nss = 2;
    s.he_phy_cap[9] = 0x80; // nominal padding 16 µs
    s
}

fn joined(rig: &mut Rig) -> Join {
    let fw = FwFeatures::rtl8852c(0, 27, 128, 0);
    let mut jn = Join::new(Vif::station(MAC), Band::G5, 2, fw, ChipState::initial(0)).unwrap();
    jn.set_bss(bss());
    jn.bssid_changed(AP).unwrap();
    drive(rig, &mut jn);
    jn.sta_add(he_sta()).unwrap();
    drive(rig, &mut jn);
    jn.sta_assoc().unwrap();
    drive(rig, &mut jn);
    jn
}

#[test]
fn connect_and_disconnect_in_linux_order() {
    let mut rig = rig();
    let fw = FwFeatures::rtl8852c(0, 27, 128, 0);
    let mut jn = Join::new(Vif::station(MAC), Band::G5, 2, fw, ChipState::initial(0)).unwrap();
    jn.set_bss(bss());

    // BSSID: one address CAM command, the BSSID as peer and in the BSSID
    // CAM, still "no link".
    let n0 = rig.chip.fwcmds.len();
    jn.bssid_changed(AP).unwrap();
    assert_eq!(drive(&mut rig, &mut jn).0, Outcome::Ok);
    let c = cmds(&rig.chip, n0);
    assert_eq!(kinds(&c), [ADDR_CAM]);
    assert_eq!(c[0].2, vif::addr_cam_payload(&Vif { bssid: AP, bss_color: 9, ..Vif::station(MAC) }));

    // Station added: the channel calibrations are asked for, DIG paused,
    // nothing sent.
    let n1 = rig.chip.fwcmds.len();
    rig.chip.regs.insert(BB + j_seg0r(), 0x0000_0280 | 1 << 29);
    jn.sta_add(he_sta()).unwrap();
    let (_, rfk, _) = drive(&mut rig, &mut jn);
    assert_eq!(rfk, 1);
    assert_eq!(rig.chip.fwcmds.len(), n1);
    assert_eq!(rig.chip.reg(BB + j_seg0r()), 0);
    assert!(jn.chip.dig_paused);

    // Associated.
    let n2 = rig.chip.fwcmds.len();
    jn.sta_assoc().unwrap();
    drive(&mut rig, &mut jn);
    let c = cmds(&rig.chip, n2);
    assert_eq!(kinds(&c), [CCTL, JOIN, ADDR_CAM, RA, PKT, PKT, PKT, GENERAL, BCNFLTR]);
    // CMAC table: 5 GHz floor OFDM 6M, padding 16 µs on 20..160, HE.
    assert_eq!(c[0].2, join::assoc_cmac_tbl_payload(0, 0, 4, &[2; 5], true).to_vec());
    // Join info: connected, HE trigger, infrastructure, station, client.
    let v = jn.vif;
    assert_eq!((v.net_type, v.trigger), (2, true));
    assert_eq!(c[1].2, vif::join_info_payload(&v, false).to_vec());
    assert_eq!(words(&c[1].2)[0] >> 8 & 1, 0);
    // Address CAM: the AP, AID 3, infrastructure, trigger.
    let w = words(&c[2].2);
    assert_eq!((w[2] >> 1 & 3, w[8] >> 14 & 1, w[9] & 0xfff), (2, 1, 3));
    // The three templates (ids 0, 1, 2) and the general packet naming them.
    assert_eq!(rig.chip.scan.templates.get(&0).unwrap()[..], join::pspoll_template(3, &AP, &MAC)[..]);
    assert_eq!(rig.chip.scan.templates.get(&1).unwrap()[..], join::nullfunc_template(&AP, &MAC, false).0[..24]);
    assert_eq!(rig.chip.scan.templates.get(&2).unwrap()[..], join::nullfunc_template(&AP, &MAC, true).0[..26]);
    // RA after the address CAM: an HE AP at 20 MHz (no RSSI yet), "update all".
    assert_eq!(c[3].2, sex_wifi_rtw::ra::payload(&jn.ra, false).to_vec());
    assert!(jn.ra.upd_all && jn.ra.mode_ctrl & 0x10 != 0 && !jn.ra.er_cap);
    assert_eq!(c[7].2, [0, 0xff, 0, 1, 2, 0xff]);
    assert_eq!(c[8].2, join::bcn_fltr_payload(true, 0, 0, 0, true));
    assert_eq!(jn.general, [0, 1, 2]);
    // DIG resumed (not restored: PD bound 0; spatial reuse off, the count
    // went up after it), then one station associated.
    assert!(!jn.chip.dig_paused && jn.chip.sta_assoc);
    assert_eq!(rig.chip.reg(BB + j_seg0r()), 0);
    // The port for the BSS (it was off: no function switch).
    let cfg = rig.chip.reg(h::R_AX_PORT_CFG_P0);
    assert_eq!(cfg & h::B_AX_NET_TYPE_MASK, 2 << 10);
    let on = h::B_AX_TBTT_PROHIB_EN | h::B_AX_BRK_SETUP | h::B_AX_RX_BSSID_FIT_EN | h::B_AX_TSF_UDT_EN | h::B_AX_PORT_FUNC_EN;
    assert_eq!(cfg & on, on);
    assert_eq!(rig.chip.reg(h::R_AX_BCN_SPACE_CFG_P0) & 0xffff, 100);
    assert_eq!(rig.chip.reg(h::R_AX_DTIM_CTRL_P0 & !3) >> 16 >> 8 & 0xff, 2);
    assert_eq!(rig.chip.reg(h::R_AX_PTCL_BSS_COLOR_0) & 0x3f, 9);

    // A pairwise CCMP key and a group key.
    let n3 = rig.chip.fwcmds.len();
    let ptk = jn.key_add(Cipher::Ccmp, 0, true, &[0x11; 16]).unwrap();
    drive(&mut rig, &mut jn);
    let gtk = jn.key_add(Cipher::Ccmp, 1, false, &[0x22; 16]).unwrap();
    drive(&mut rig, &mut jn);
    assert_eq!((ptk, gtk), (0, 1));
    let c = cmds(&rig.chip, n3);
    assert_eq!(kinds(&c), [SEC, DCTL, ADDR_CAM, SEC, DCTL, ADDR_CAM]);
    assert_eq!(jn.cam, AddrCamSec { sec_ent_mode: 2, map: 0b101, keyid: [0, 0, 1, 0, 0, 0, 0], ent: [0, 0, 1, 0, 0, 0, 0] });
    assert_eq!(c[4].2, join::dctl_sec_cam_payload(0, &jn.cam).to_vec());
    let w = words(&c[5].2);
    assert_eq!((w[9] >> 16 & 3, w[9] >> 22 & 3, w[10] & 0xff, w[10] >> 24), (2, 1, 0b101, 1));
    // The group key goes.
    let n4 = rig.chip.fwcmds.len();
    jn.key_del(gtk, false).unwrap();
    drive(&mut rig, &mut jn);
    assert_eq!(kinds(&cmds(&rig.chip, n4)), [DCTL, ADDR_CAM]);
    assert_eq!(jn.cam.map, 0b001);
    assert!(!jn.sec.in_use(1));
    assert_eq!(jn.key_del(gtk, false), Err(Error::Key(KeyError::NotFound(1))));

    // Disassociated: the beacon filter off.
    let n5 = rig.chip.fwcmds.len();
    jn.sta_disassoc().unwrap();
    drive(&mut rig, &mut jn);
    let c = cmds(&rig.chip, n5);
    assert_eq!(kinds(&c), [BCNFLTR]);
    assert_eq!(c[0].2, join::bcn_fltr_payload(false, 0, 0, 0, true));
    assert!(!jn.chip.sta_assoc);

    // Disconnected: "no link", the templates deleted, the tables.
    let n6 = rig.chip.fwcmds.len();
    jn.sta_disconnect().unwrap();
    drive(&mut rig, &mut jn);
    let c = cmds(&rig.chip, n6);
    assert_eq!(kinds(&c), [PKT, PKT, PKT, CCTL, JOIN, ADDR_CAM]);
    assert!(rig.chip.scan.templates.is_empty());
    assert!((0..3).all(|i| !jn.chip.id_in_use(i)));
    assert_eq!(jn.general, [0xff; 3]);
    assert_eq!(words(&c[4].2)[0] >> 8 & 1, 1);
    assert_eq!((jn.vif.net_type, jn.vif.trigger), (0, false));
    let w = words(&c[5].2);
    assert_eq!((w[2] >> 1 & 3, w[8] >> 14 & 1, w[9] & 0xfff, w[10] & 0xff), (0, 0, 0, 1));

    // Removed: nothing; then the BSSID cleared.
    let n7 = rig.chip.fwcmds.len();
    jn.sta_remove().unwrap();
    drive(&mut rig, &mut jn);
    jn.bssid_changed([0; 6]).unwrap();
    drive(&mut rig, &mut jn);
    let c = cmds(&rig.chip, n7);
    assert_eq!(kinds(&c), [ADDR_CAM]);
    assert_eq!(words(&c[0].2)[13] >> 16, 0);
    assert_eq!(jn.sta_assoc(), Err(Error::Unsupported));
}

fn j_seg0r() -> u32 { sex_wifi_rtw::scan_regs::R_SEG0R_PD }

#[test]
fn running_port_is_switched_off_first() {
    let mut rig = rig();
    let fw = FwFeatures::rtl8852c(0, 27, 128, 0);
    let mut jn = Join::new(Vif::station(MAC), Band::G2, 2, fw, ChipState::initial(0)).unwrap();
    jn.set_bss(Bss { he_support: false, ..bss() });
    jn.bssid_changed(AP).unwrap();
    drive(&mut rig, &mut jn);
    jn.sta_add(StaInfo::new(AP)).unwrap();
    drive(&mut rig, &mut jn);
    rig.chip.regs.insert(h::R_AX_PORT_CFG_P0, h::B_AX_PORT_FUNC_EN);
    let n = rig.chip.fwcmds.len();
    rig.chip.regs.insert(h::R_AX_BCN_CNT_TMR_P0, 0x55);
    let w0 = rig.chip.writes.len();
    jn.sta_assoc().unwrap();
    let (_, _, took) = drive(&mut rig, &mut jn);
    // A beacon interval + 1 ms, then the port off and the TSF reset, then
    // the update (with its 20 µs settle).
    assert!(took >= 101_000 + 20, "{took}");
    let port_writes: Vec<(u32, u32)> = rig.chip.writes[w0..].iter().filter(|w| w.0 == h::R_AX_PORT_CFG_P0).map(|w| (w.0, w.1)).collect();
    assert_eq!(port_writes[0].1 & h::B_AX_PORT_FUNC_EN, 0);
    assert_ne!(port_writes[1].1 & h::B_AX_TSFTR_RST, 0);
    assert_eq!(rig.chip.reg(h::R_AX_BCN_CNT_TMR_P0), 0);
    assert_ne!(rig.chip.reg(h::R_AX_PORT_CFG_P0) & h::B_AX_PORT_FUNC_EN, 0);
    // A non-HE AP on 2.4 GHz: no trigger, CCK 1M floor, no BSR format,
    // the QoS-null template is a plain null (no WME).
    assert!(!jn.vif.trigger);
    let c = cmds(&rig.chip, n);
    assert_eq!(c[0].2, join::assoc_cmac_tbl_payload(0, 0, 0, &[0; 5], false).to_vec());
    assert_eq!(rig.chip.scan.templates.get(&2).unwrap().len(), 24);
}

#[test]
fn template_refused_retried_and_given_up() {
    let mut rig = rig();
    // The first add is refused: deleted, then added again with the same id.
    rig.chip.scan.refuse_adds = 1;
    let jn = joined(&mut rig);
    assert_eq!(jn.report.template_retries, 1);
    assert_eq!(jn.general, [0, 1, 2]);
    let ops: Vec<(u8, u8)> = rig.chip.scan.pkt_cmds.iter().map(|c| (c.0, c.1)).collect();
    assert_eq!(ops, [(0, 0), (0, 1), (0, 0), (1, 0), (2, 0)]);

    // Refused twice: the PS-Poll id stays undefined; the others go on.
    let mut rig = rig_fresh();
    rig.chip.scan.refuse_adds = 2;
    let jn = joined(&mut rig);
    assert_eq!(jn.general, [0xff, 0, 1]);
    assert_eq!(jn.report.template_failures, 1);
    assert_eq!(jn.general_pkt_list(), [0, 1]);

    // Firmware silent: every add and delete times out (100 ms each), the
    // general packet names none; disconnect still sends its tables.
    let mut rig = rig_fresh();
    rig.chip.scan.pkt_silent = true;
    let mut jn = joined(&mut rig);
    assert_eq!(jn.general, [0xff; 3]);
    assert_eq!(jn.report.template_failures, 3);
    assert!((0..3).all(|i| !jn.chip.id_in_use(i)));
    let n = rig.chip.fwcmds.len();
    jn.sta_disassoc().unwrap();
    drive(&mut rig, &mut jn);
    jn.sta_disconnect().unwrap();
    drive(&mut rig, &mut jn);
    assert_eq!(kinds(&cmds(&rig.chip, n)), [BCNFLTR, CCTL, JOIN, ADDR_CAM]);
}

fn rig_fresh() -> Rig { rig() }

#[test]
fn template_delete_times_out_and_keeps_the_id() {
    let mut rig = rig();
    let mut jn = joined(&mut rig);
    rig.chip.scan.pkt_silent = true;
    jn.sta_disassoc().unwrap();
    drive(&mut rig, &mut jn);
    jn.sta_disconnect().unwrap();
    let (_, _, took) = drive(&mut rig, &mut jn);
    assert!(took >= 300_000);
    assert_eq!(jn.report.del_failures, 3);
    assert!((0..3).all(|i| jn.chip.id_in_use(i)));
    assert!(jn.general_pkt_list().is_empty());
}

#[test]
fn keys_256_bit_wep_and_no_slot() {
    let mut rig = rig();
    let mut jn = joined(&mut rig);
    // GCMP-256: two security CAM entries and two commands.
    let n = rig.chip.fwcmds.len();
    let mut key = [0u8; 32];
    for (i, k) in key.iter_mut().enumerate() { *k = 0x40 + i as u8; }
    let idx = jn.key_add(Cipher::Gcmp256, 0, true, &key).unwrap();
    drive(&mut rig, &mut jn);
    let c = cmds(&rig.chip, n);
    assert_eq!(kinds(&c), [SEC, SEC, DCTL, ADDR_CAM]);
    assert_eq!(c[0].2, join::sec_cam_payload(idx, 9, false, &key).to_vec());
    assert_eq!(c[1].2, join::sec_cam_payload(idx, 9, true, &key).to_vec());
    assert!(jn.sec.in_use(1));

    // Group keys fill slots 2..4; a fourth has no slot: its entry is given
    // back after its security CAM command, nothing else sent.
    for k in 1..4 { jn.key_add(Cipher::Ccmp, k, false, &[k; 16]).unwrap(); drive(&mut rig, &mut jn); }
    assert_eq!(jn.cam.map, 0b11101);
    let n = rig.chip.fwcmds.len();
    let idx = jn.key_add(Cipher::Ccmp, 0, false, &[9; 16]).unwrap();
    assert_eq!(drive(&mut rig, &mut jn).0, Outcome::KeyNoSlot);
    assert_eq!(kinds(&cmds(&rig.chip, n)), [SEC]);
    assert!(!jn.sec.in_use(idx as usize));

    // BIP (AES-CMAC) goes to slot 5.
    jn.key_add(Cipher::AesCmac, 4, false, &[7; 16]).unwrap();
    drive(&mut rig, &mut jn);
    assert_eq!(jn.cam.map & 1 << 5, 1 << 5);

    // Not done in hardware, too long, busy.
    assert_eq!(jn.key_add(Cipher::BipGmac256, 0, false, &[0; 32]), Err(Error::Key(KeyError::NotSupported)));
    assert_eq!(jn.key_add(Cipher::Ccmp, 0, false, &[0; 33]), Err(Error::Key(KeyError::Length(33))));
    jn.key_add(Cipher::Ccmp, 0, true, &[0; 16]).unwrap();
    assert_eq!(jn.sta_disassoc(), Err(Error::Busy));
    drive(&mut rig, &mut jn);

    // WEP: the address CAM entry switches to "all unicast".
    let mut rig = rig_fresh();
    let mut jn = joined(&mut rig);
    let n = rig.chip.fwcmds.len();
    jn.key_add(Cipher::Wep104, 0, false, &[3; 13]).unwrap();
    drive(&mut rig, &mut jn);
    let c = cmds(&rig.chip, n);
    assert_eq!(words(&c[0].2)[1], 2);
    assert_eq!(words(&c[2].2)[9] >> 16 & 3, 1);
    assert_eq!(jn.cam.map, 1);
}

#[test]
fn interface_must_be_the_first() {
    let v = Vif { port: 1, ..Vif::station(MAC) };
    assert!(matches!(Join::new(v, Band::G2, 2, FwFeatures::default(), ChipState::initial(0)), Err(Error::Unsupported)));
    // No beacon filter feature: nothing sent for it.
    let mut rig = rig();
    let mut jn = Join::new(Vif::station(MAC), Band::G2, 2, FwFeatures::default(), ChipState::initial(0)).unwrap();
    jn.set_bss(bss());
    jn.bssid_changed(AP).unwrap();
    drive(&mut rig, &mut jn);
    jn.sta_add(StaInfo::new(AP)).unwrap();
    drive(&mut rig, &mut jn);
    let n = rig.chip.fwcmds.len();
    jn.sta_assoc().unwrap();
    drive(&mut rig, &mut jn);
    assert_eq!(kinds(&cmds(&rig.chip, n)), [CCTL, JOIN, ADDR_CAM, RA, PKT, PKT, PKT, GENERAL]);
    assert_eq!(jn.report.bcn_fltr_skipped, 1);
    assert_eq!(j::RTW89_SEC_CAM_LEN, 20);
}

#[test]
fn rate_adaptation_update_and_report() {
    use sex_wifi_rtw::ra;
    let mut rig = rig();
    let mut jn = joined(&mut rig);
    // After association the AP may use ER-SU (HE BSS, no 4x-LTF rule).
    assert!(jn.er_cap);
    assert_eq!(jn.link_mode, 2);
    // Frames from the AP for us at 60 dB above the floor (raw 120); others
    // (not to us, other MAC id) do not count.
    jn.rx_rssi(0, true, 120);
    jn.rx_rssi(0, false, 10);
    jn.rx_rssi(5, true, 10);
    assert_eq!(jn.avg_rssi.read(), 120);
    let n = rig.chip.fwcmds.len();
    jn.ra_update(ra::RC_SUPP_RATES_CHANGED).unwrap();
    drive(&mut rig, &mut jn);
    let c = cmds(&rig.chip, n);
    assert_eq!(kinds(&c), [RA]);
    let w = words(&c[0].2);
    // ER on, mask update, no "update all", no initial level; the RSSI's
    // sixth level leaves MCS 4.. of the 6M..: low 16 bits 0x0f00 cut.
    assert_eq!(w[0] & (1 << 17 | 1 << 31 | 1 << 20 | 3 << 18), 1 << 17 | 1 << 31);
    assert_eq!(c[0].2, ra::payload(&jn.ra, false).to_vec());
    assert_eq!(jn.ra.ra_mask & 0xffff, 0x0000);

    // The firmware's report for the AP's MAC id; one for another id is ignored.
    rig.chip.deliver_c2h(&ra::report_packet(3, 3, 0x1b, 3, 2));
    jn.advance(&mut rig.chip, &mut rig.mem, &mut rig.link, &mut rig.buf, rig.now, |_| {}).unwrap();
    assert!(jn.ra_report.is_none());
    rig.chip.deliver_c2h(&ra::report_packet(0, 3, 0x1b, 3, 2));
    jn.advance(&mut rig.chip, &mut rig.mem, &mut rig.link, &mut rig.buf, rig.now, |_| {}).unwrap();
    let r = jn.ra_report.unwrap();
    assert_eq!((r.rate, r.bit_rate), (ra::Rate::He { mcs: 11, nss: 2, he_gi: 0 }, 12009));
}

#[test]
fn coex_role_notices_where_linux_makes_them() {
    // rtw89_core_sta_link_add: CONN_START before the channel calibrations;
    // rtw89_vif_type_mapping .. rtw89_fw_h2c_ra (ER capability): CONN_END
    // after the RA command, before the templates; sta_link_remove: DIS_CONN.
    let mut rig = rig();
    let fw = FwFeatures::rtl8852c(0, 27, 128, 0);
    let mut jn = Join::new(Vif::station(MAC), Band::G5, 2, fw, ChipState::initial(0)).unwrap();
    jn.set_bss(bss());
    jn.bssid_changed(AP).unwrap();
    drive(&mut rig, &mut jn);
    jn.sta_add(he_sta()).unwrap();
    assert_eq!(drive_log(&mut rig, &mut jn).3, ["Role(ConnStart)", "rfk"]);
    jn.sta_assoc().unwrap();
    let log = drive_log(&mut rig, &mut jn).3;
    let at = log.iter().position(|s| s == "Role(ConnEnd)").unwrap();
    // CCTL, JOIN, ADDR_CAM, RA before; three templates and the general
    // packet and the beacon filter after.
    assert_eq!(log[..at].iter().filter(|s| *s == "h2c").count(), 4);
    assert_eq!(log[at + 1..].iter().filter(|s| *s == "h2c").count(), 5);
    jn.sta_disassoc().unwrap();
    drive(&mut rig, &mut jn);
    jn.sta_disconnect().unwrap();
    assert!(!drive_log(&mut rig, &mut jn).3.iter().any(|s| s.starts_with("Role")));
    jn.sta_remove().unwrap();
    assert_eq!(drive_log(&mut rig, &mut jn).3, ["Role(DisConn)"]);
}
