//! The Realtek RTL8852CE path end to end on the simulated chip: the driver
//! object (`sex_wifi_rtw::driver`) under the station (`rtw_sta`) with this
//! crate's supplicant, the test playing the access point: scan (a WPA2
//! beacon heard), join (open authentication, association), the 4-way
//! handshake (EAPOL out and in), the pairwise and group keys into the
//! chip's security CAM, then one data frame each way (out: the Protected
//! bit and the key for the chip's encryption; in: decrypted by the chip,
//! its CCMP header and MIC taken off, the PN checked).
#[path = "../../sex-wifi-rtw/tests/sim/mod.rs"]
#[allow(dead_code)]
mod sim;
use sex_wifi::eapol::{self, authenticator as ap};
use sex_wifi::ieee80211 as w;
use sex_wifi::rtw_sta::{Phase, Station};
use sex_wifi_rtw::chan::{Band, Bw, Chan};
use sex_wifi_rtw::driver::{Config, Driver, Probe};
use sex_wifi_rtw::fw::Image;
use sex_wifi_rtw::hostif_regs as h;
use sex_wifi_rtw::phy::Tables;
use sex_wifi_rtw::regs as r;
use sex_wifi_rtw::scan::ScanChannel;
use sex_wifi_rtw::scan_chan::{self, Policy};
use sex_wifi_rtw::seq::Progress;
use sex_wifi_rtw::txpwr;
use sim::{AirFrame, Memory, SimChip, BUS_BASE};

const REGION: u64 = 8 << 20;
const STA: [u8; 6] = [0x00, 0xe0, 0x4c, 0x88, 0x52, 0xc1];
const AP: [u8; 6] = [0x02, 0x11, 0x22, 0x33, 0x44, 0x55];
const SSID: &[u8] = b"home";
const PASS: &[u8] = b"correct horse";

fn image_bytes() -> Vec<u8> {
    let mut v = vec![0u8; 32];
    v[4..8].copy_from_slice(&[0, 27, 138, 1]);
    v[24..28].copy_from_slice(&(1u32 << 8).to_le_bytes());
    v.extend_from_slice(&0x0010_0000u32.to_le_bytes());
    v.extend_from_slice(&(4000u32 | 1 << 24).to_le_bytes());
    v.extend_from_slice(&[0; 8]);
    v.extend((0..4000).map(|b| (b * 7) as u8));
    v
}

fn rsn() -> Vec<u8> {
    let mut b = [0u8; 32];
    let n = w::own_rsn(false, &mut b);
    b[..n].to_vec()
}

fn beacon() -> Vec<u8> {
    let mut f = vec![0x80, 0x00, 0, 0];
    f.extend_from_slice(&[0xff; 6]);
    f.extend_from_slice(&AP);
    f.extend_from_slice(&AP);
    f.extend_from_slice(&[0, 0]);
    f.extend_from_slice(&[0; 8]);
    f.extend_from_slice(&100u16.to_le_bytes());
    f.extend_from_slice(&0x0011u16.to_le_bytes());
    f.push(0); f.push(SSID.len() as u8); f.extend_from_slice(SSID);
    f.extend_from_slice(&[1, 8, 0x82, 0x84, 0x8b, 0x96, 0x0c, 0x12, 0x18, 0x24]);
    f.extend_from_slice(&[3, 1, 6]);
    f.extend_from_slice(&rsn());
    f.extend_from_slice(&[0; 4]); // FCS
    f
}

struct Air<'a> {
    chip: SimChip,
    mem: Memory,
    drv: Driver<'a>,
    sta: Station<'a>,
    now: u64,
    up: Vec<Vec<u8>>,
    sent: usize,
}

impl Air<'_> {
    fn run(&mut self, steps: usize) {
        for _ in 0..steps {
            let Self { chip, mem, drv, sta, now, up, .. } = self;
            let wait = sta.poll(drv, chip, mem, *now, &mut |e| up.push(e.to_vec()));
            *now += (wait as u64).clamp(1, 10_000);
            chip.run_tx(8);
            chip.run_tx(0);
        }
    }

    fn until(&mut self, phase: Phase) {
        for _ in 0..200_000 {
            if self.sta.phase == phase { return; }
            self.run(1);
        }
        panic!("never reached {phase:?}: at {:?} why={}", self.sta.phase, self.sta.why);
    }

    /// The next frame the station sent (802.11, without the WD).
    fn next_sent(&mut self) -> Vec<u8> {
        for _ in 0..10_000 {
            if self.chip.tx.frames.len() > self.sent {
                self.sent += 1;
                return self.chip.tx.frames[self.sent - 1].frame.clone();
            }
            self.run(1);
        }
        panic!("nothing sent; phase {:?}", self.sta.phase);
    }

    /// A frame from the AP (FCS added), `decrypted` as the chip marks it.
    fn from_ap(&mut self, f: &[u8], decrypted: bool) {
        let mut b = f.to_vec();
        b.extend_from_slice(&[0; 4]);
        let mut d = [0u8; 16];
        d[..4].copy_from_slice(&(b.len() as u32).to_le_bytes());
        d[4..8].copy_from_slice(&(1u32 << 4).to_le_bytes());
        let d3 = h::AX_RXD_A1_MATCH | if decrypted { h::AX_RXD_HW_DEC } else { 0 };
        d[12..16].copy_from_slice(&d3.to_le_bytes());
        let mut p = d.to_vec();
        p.extend_from_slice(&b);
        assert!(self.chip.deliver(sex_wifi_rtw::pcie::RXQ, true, true, &p));
    }
}

fn mgmt(subtype_fc: u16, body: &[u8]) -> Vec<u8> {
    let mut f = subtype_fc.to_le_bytes().to_vec();
    f.extend([0, 0]);
    f.extend(STA); f.extend(AP); f.extend(AP); f.extend([0, 0]);
    f.extend_from_slice(body);
    f
}

/// A data frame from the AP (from-DS) with `body` after the header.
fn data_from_ap(body: &[u8], protected: bool) -> Vec<u8> {
    let fc: u16 = 0x0208 | if protected { 0x4000 } else { 0 };
    let mut f = fc.to_le_bytes().to_vec();
    f.extend([0, 0]);
    f.extend(STA); f.extend(AP); f.extend(AP); f.extend([0x10, 0]);
    f.extend_from_slice(body);
    f
}

/// The EAPOL body of a data frame the station sent.
fn eapol_of(frame: &[u8]) -> Vec<u8> {
    let h = w::data_header_len(frame).unwrap();
    assert_eq!(frame[h..h + 8], [0xaa, 0xaa, 3, 0, 0, 0, 0x88, 0x8e], "an EAPOL frame");
    frame[h + 8..].to_vec()
}

fn sec_cam_cmds(chip: &SimChip) -> usize {
    chip.fwcmds.iter().filter(|(w0, p)| w0 >> 24 == 13 && {
        let x = u32::from_le_bytes(p[..4].try_into().unwrap());
        ((x >> 2) & 0x3f, (x >> 8) & 0xff) == (0xa, 1)
    }).count()
}

/// The chip up under the station, idle.
fn bring_up() -> Air<'static> {
    let raw: &'static [u8] = Box::leak(image_bytes().into_boxed_slice());
    let mut chip = SimChip::new();
    chip.regs.insert(r::SYS_CFG1, 1 << 12);
    chip.rfk_ready();
    chip.fw_acks = true;
    chip.phycap = Some([3 | 4 << 8 | 2 << 16 | 0x07 << 24, 2 | 3 << 8 | 0xa5 << 16, 0x3c, 0x11 | 2 << 8 | 2 << 16 | 0x7 << 24]);
    chip.tx.report = Some(0);
    let mem = Memory::new(REGION as usize);
    chip.attach(mem.clone());
    let mut probe = Probe::new(1);
    let mut t = 0;
    while let Progress::More { wait_us } = probe.advance(&mut chip, t).unwrap() { t += wait_us.max(1) as u64; }
    let img: &'static Image<'static> = Box::leak(Box::new(Image::parse(raw, probe.secure_boot()).unwrap()));
    let cfg = Config { base: BUS_BASE, region_bytes: REGION, cut: 1, ltr_enabled: true, one_ant: false, secure_boot: false };
    let first = Chan::new(Band::G2, 1, Bw::B20, 1).unwrap();
    let drv = Driver::new(img, Tables::builtin_8852c(), txpwr::Rfe::builtin(), STA, first, cfg).unwrap();
    // The world domain's channels without 6 GHz: 2.4 GHz and 5 GHz.
    let mut list = [ScanChannel { band: Band::G2, ch: 0, no_ir: false, radar: false }; scan_chan::ALL];
    let n = scan_chan::default_channels(&scan_chan::WORLD, Policy::WORLDWIDE, &mut list);
    let chs: &'static [ScanChannel] = Box::leak(list[..n].to_vec().into_boxed_slice());
    let sta = Station::new(STA, chs, Box::leak(Box::new(sex_wifi::rtw_agg::ReorderStore::new())));
    let mut air = Air { chip, mem, drv, sta, now: t, up: Vec::new(), sent: 0 };

    air.until(Phase::Idle);
    air
}

#[test]
fn scan_join_handshake_keys_and_one_frame_each_way() {
    let mut air = bring_up();
    air.chip.scan.autorun = true;
    air.chip.scan.air = vec![AirFrame { band: 0, ch: 6, frame: beacon(), rssi: Some((0x70, 0x72)), ppdu_cnt: 1, data_rate: 0 }];
    { let Air { sta, drv, .. } = &mut air; sta.scan(drv).unwrap(); }
    air.until(Phase::Idle);
    let n = air.sta.networks().next().copied().expect("the AP heard");
    assert_eq!((n.bss.bssid, n.bss.ssid(), n.heard_on, n.bss.security), (AP, SSID, 6, w::Security::Wpa2Personal));

    // Join: the chip's station (channel 6, BSS, calibration), then auth / assoc.
    { let Air { sta, drv, .. } = &mut air; sta.join(drv, 0, PASS, [0xa5; 32]).unwrap(); }
    air.until(Phase::Authenticating);
    let auth = air.next_sent();
    assert_eq!(w::parse_auth(&auth).map(|a| (a.algorithm, a.transaction)), Some((0, 1)));
    assert_eq!(air.drv.operating_channel().map(|c| c.primary_channel), Some(6));
    air.from_ap(&mgmt(0x00b0, &[0, 0, 2, 0, 0, 0]), false);
    air.until(Phase::Associating);
    let assoc = air.next_sent();
    assert_eq!(u16::from_le_bytes([assoc[0], assoc[1]]) & 0xfc, 0x00);
    assert!(w::elements(&assoc[28..]).any(|(id, _)| id == 48), "our RSN element");
    air.from_ap(&mgmt(0x0010, &[0x11, 0, 0, 0, 0x01, 0xc0]), false);
    air.until(Phase::Handshake);
    assert_eq!(air.sta.aid, 1);

    // The 4-way handshake, the test as authenticator.
    let pmk = sex_wifi::crypto::psk_from_passphrase(PASS, SSID);
    let anonce = [0x5a; 32];
    let akm = eapol::Akm::Psk;
    let mut f = [0u8; eapol::MAX_FRAME];
    let len = ap::message1(&mut f, akm, 1, &anonce);
    let mut body = vec![0xaa, 0xaa, 3, 0, 0, 0, 0x88, 0x8e];
    body.extend_from_slice(&f[..len]);
    air.from_ap(&data_from_ap(&body, false), false);
    let m2 = air.next_sent();
    let (ptk, snonce) = ap::check_message2(&eapol_of(&m2), akm, &pmk, &AP, &STA, &anonce).unwrap();
    assert_eq!(snonce, [0xa5; 32]);
    let gtk = eapol::GroupKey { id: 1, key: [0x77; 16], rsc: 0 };
    let len = ap::message3(&mut f, akm, &ptk, 2, &anonce, &rsn(), &gtk, None);
    let mut body = vec![0xaa, 0xaa, 3, 0, 0, 0, 0x88, 0x8e];
    body.extend_from_slice(&f[..len]);
    air.from_ap(&data_from_ap(&body, false), false);
    let m4 = air.next_sent();
    ap::check_message4(&eapol_of(&m4), akm, &ptk).unwrap();
    assert!(air.chip.tx.frames[air.sent - 1].frame[1] & 0x40 == 0, "message 4 goes out in the clear");
    air.until(Phase::Connected);
    assert!(air.sta.protected());
    assert_eq!(sec_cam_cmds(&air.chip), 2, "pairwise and group key in the security CAM");
    assert_eq!(air.sta.counts.keys, 2);

    // One frame out: the Protected bit, the chip to encrypt.
    let mut eth = AP.to_vec();
    eth.extend(STA);
    eth.extend([0x08, 0x00, 0x45, 0, 0, 20]);
    eth.extend([0; 16]);
    { let Air { sta, drv, chip, mem, .. } = &mut air; assert!(sta.send(drv, chip, mem, &eth)); }
    let out = air.next_sent();
    assert_eq!(u16::from_le_bytes([out[0], out[1]]), 0x0108 | 0x4000);
    assert_eq!(&out[24..32], &[0xaa, 0xaa, 3, 0, 0, 0, 0x08, 0x00]);
    assert_eq!(&out[32..32 + eth.len() - 14], &eth[14..]);
    // The WD names the key (sec_cam_idx / encryption on): not all zero beyond the body.
    assert!(air.chip.tx.frames[air.sent - 1].wd.iter().any(|&b| b != 0));

    // One frame in, decrypted by the chip: CCMP header (PN 1, key 0) and MIC still on.
    let mut body = vec![1, 0, 0, 0x20, 0, 0, 0, 0];
    body.extend([0xaa, 0xaa, 3, 0, 0, 0, 0x08, 0x00]);
    body.extend([0x45, 0, 0, 20, 1, 2, 3, 4]);
    body.extend([0xee; 8]);
    air.from_ap(&data_from_ap(&body, true), true);
    air.run(50);
    let mut want = STA.to_vec();
    want.extend(AP);
    want.extend([0x08, 0x00, 0x45, 0, 0, 20, 1, 2, 3, 4]);
    assert_eq!(air.up, vec![want.clone()]);
    // The same PN again is a replay and is dropped.
    air.from_ap(&data_from_ap(&body, true), true);
    air.run(50);
    assert_eq!(air.up.len(), 1);
    assert_eq!(air.sta.counts.replays, 1);
    // Not decrypted by the chip: dropped (no software CCMP on this path).
    air.from_ap(&data_from_ap(&body, true), false);
    air.run(50);
    assert_eq!(air.sta.counts.not_decrypted, 1);
}

// ---- R10: an HE AP, QoS, block-ack sessions both ways ----

fn el(out: &mut Vec<u8>, id: u8, body: &[u8]) { out.push(id); out.push(body.len() as u8); out.extend_from_slice(body); }
fn ext(out: &mut Vec<u8>, id: u8, body: &[u8]) { out.push(255); out.push(body.len() as u8 + 1); out.push(id); out.extend_from_slice(body); }

/// An HE 80 MHz AP on 5 GHz channel 36 (centre 42), open, with WMM
/// (BE 3 / 4-10, BK 7 / 4-10, VI 2 / 3-4 TXOP 94, VO 2 / 2-3 TXOP 47) and
/// MU EDCA (BE AIFSN 8, BK off, VI 5, VO 5, timer 255).
fn he_ies() -> Vec<u8> {
    let mut v = Vec::new();
    el(&mut v, 1, &[0x8c, 0x12, 0x98, 0x24, 0xb0, 0x48, 0x60, 0x6c]);
    el(&mut v, 3, &[36]);
    let mut ht = [0u8; 26];
    ht[..2].copy_from_slice(&0x016fu16.to_le_bytes());
    ht[2] = 0x03 | 5 << 2;
    ht[3] = 0xff;
    ht[4] = 0xff;
    ht[15] = 1;
    el(&mut v, 45, &ht);
    let mut op = [0u8; 22];
    op[0] = 36;
    op[1] = 0x05;
    el(&mut v, 61, &op);
    let mut vht = [0u8; 12];
    vht[..4].copy_from_slice(&(0x2u32 | 0x10 | 0x20 | 0x800 | 1 << 16).to_le_bytes());
    vht[4..6].copy_from_slice(&0xfffau16.to_le_bytes());
    vht[8..10].copy_from_slice(&0xfffau16.to_le_bytes());
    el(&mut v, 191, &vht);
    el(&mut v, 192, &[1, 42, 0, 0xfc, 0xff]);
    let mut he = vec![0x01, 0, 0, 0, 0, 0, 0x04, 0x20, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    he.extend_from_slice(&[0xfa, 0xff, 0xfa, 0xff]);
    ext(&mut v, 35, &he);
    ext(&mut v, 36, &[4, 0, 0, 5, 0xfc, 0xff]);
    ext(&mut v, 38, &[0, 8, 0xa4, 0xff, 0, 0xa4, 0xff, 5, 0x43, 0xff, 5, 0x32, 0xff]);
    el(&mut v, 221, &[0x00, 0x50, 0xf2, 2, 1, 1, 0x80, 0, 0x03, 0xa4, 0, 0, 0x27, 0xa4, 0, 0, 0x42, 0x43, 94, 0, 0x62, 0x32, 47, 0]);
    v
}

fn he_beacon() -> Vec<u8> {
    let mut f = vec![0x80, 0x00, 0, 0];
    f.extend_from_slice(&[0xff; 6]);
    f.extend_from_slice(&AP);
    f.extend_from_slice(&AP);
    f.extend_from_slice(&[0, 0]);
    f.extend_from_slice(&[0; 8]);
    f.extend_from_slice(&100u16.to_le_bytes());
    f.extend_from_slice(&0x0001u16.to_le_bytes());
    f.push(0); f.push(SSID.len() as u8); f.extend_from_slice(SSID);
    f.extend_from_slice(&he_ies());
    f.extend_from_slice(&[0; 4]);
    f
}

/// The payloads of the MAC-category firmware commands of `class` / `func`.
fn h2c(chip: &SimChip, class: u32, func: u32) -> Vec<Vec<u8>> {
    chip.fwcmds.iter().filter(|(_, p)| {
        let x = u32::from_le_bytes(p[..4].try_into().unwrap());
        (x & 3, (x >> 2) & 0x3f, (x >> 8) & 0xff) == (1, class, func)
    }).map(|(_, p)| p[8..].to_vec()).collect()
}

fn words(p: &[u8]) -> Vec<u32> { p.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() }

/// QoS data from the AP (from-DS), TID 0, normal ack, sequence number `sn`.
fn qos_from_ap(sn: u16, payload: &[u8]) -> Vec<u8> {
    let mut f = 0x0288u16.to_le_bytes().to_vec();
    f.extend([0, 0]);
    f.extend(STA); f.extend(AP); f.extend(AP);
    f.extend((sn << 4).to_le_bytes());
    f.extend([0, 0]);
    f.extend([0xaa, 0xaa, 3, 0, 0, 0, 0x08, 0x00]);
    f.extend_from_slice(payload);
    f
}

#[test]
fn he_join_qos_and_block_ack_both_ways() {
    use sex_wifi_rtw::join_regs as j;
    let mut air = bring_up();
    air.chip.scan.autorun = true;
    air.chip.scan.air = vec![AirFrame { band: 1, ch: 36, frame: he_beacon(), rssi: Some((0x70, 0x72)), ppdu_cnt: 1, data_rate: 0 }];
    { let Air { sta, drv, .. } = &mut air; sta.scan(drv).unwrap(); }
    air.until(Phase::Idle);
    let idx = air.sta.networks().position(|n| n.bss.bssid == AP).expect("the HE AP heard");
    { let Air { sta, drv, .. } = &mut air; sta.join(drv, idx, b"", [0; 32]).unwrap(); }
    air.until(Phase::Authenticating);
    // The channel mac80211 picks: 80 MHz around 42, set by SetChannel.
    let ch = air.drv.operating_channel().unwrap();
    assert_eq!((ch.primary_channel, ch.channel, ch.bw), (36, 42, Bw::B80));
    assert_eq!(air.sta.conn(), Some((sex_wifi_rtw::caps::Mode::He, Bw::B80)));
    let auth = air.next_sent();
    assert_eq!(w::parse_auth(&auth).map(|a| a.transaction), Some(1));
    air.from_ap(&mgmt(0x00b0, &[0, 0, 2, 0, 0, 0]), false);
    air.until(Phase::Associating);

    // The association request: ESS, listen interval 5, SSID, rates, HT, VHT, HE, WMM info.
    let req = air.next_sent();
    assert_eq!(&req[24..28], &[0x01, 0x00, 5, 0]);
    let ids: Vec<(u8, u8)> = w::elements(&req[28..]).map(|(id, b)| (id, if id == 255 { b[0] } else { 0 })).collect();
    assert_eq!(ids, vec![(0, 0), (1, 0), (45, 0), (191, 0), (255, 35), (221, 0)]);
    let he_cap = w::elements(&req[28..]).find(|(id, _)| *id == 255).unwrap().1;
    assert_eq!(he_cap.len(), 1 + 6 + 11 + 8, "bw_limit stays 160: both MCS/NSS pairs");

    // The response with the AP's elements: WMM / MU EDCA into the chip,
    // then the association with the agreed HE capabilities.
    let before = air.chip.fwcmds.len();
    let mut body = vec![0x01, 0, 0, 0, 0x01, 0xc0];
    body.extend(he_ies());
    air.from_ap(&mgmt(0x0010, &body), false);
    air.until(Phase::Connected);
    let edca: Vec<Vec<u32>> = h2c(&air.chip, 9, 0xf).iter().map(|p| words(p)).collect();
    assert_eq!(edca, vec![
        // conf_tx with the 20 us slot bss_conf still has: VO, VI, BE, BK.
        vec![3 << 5, 47 << 16 | 3 << 12 | 2 << 8 | 56, 0],
        vec![2 << 5, 94 << 16 | 4 << 12 | 3 << 8 | 56, 0],
        vec![0, 10 << 12 | 4 << 8 | 76, 0],
        vec![1 << 5, 10 << 12 | 4 << 8 | 156, 0],
        // BSS_CHANGED_ERP_SLOT (5 GHz: short slot) runs rtw89_conf_tx again.
        vec![3 << 5, 47 << 16 | 3 << 12 | 2 << 8 | 34, 0],
        vec![2 << 5, 94 << 16 | 4 << 12 | 3 << 8 | 34, 0],
        vec![0, 10 << 12 | 4 << 8 | 43, 0],
        vec![1 << 5, 10 << 12 | 4 << 8 | 79, 0],
    ]);
    assert!(air.chip.fwcmds.len() > before + 8);
    let reg = |a: &Air, r: u32| a.chip.regs.get(&r).copied().unwrap_or(0);
    assert_eq!(reg(&air, j::R_AX_MUEDCA_BE_PARAM_0), 0xff00_0000 | 0xa4 << 8 | (8 * 9 + 16));
    assert_eq!(reg(&air, j::R_AX_MUEDCA_BK_PARAM_0), 0xff00_0000 | 0xa4 << 8);
    assert_eq!(reg(&air, j::R_AX_MUEDCA_VI_PARAM_0), 0xff00_0000 | 0x43 << 8 | (5 * 9 + 16));
    assert_eq!(reg(&air, j::R_AX_MUEDCA_VO_PARAM_0), 0xff00_0000 | 0x32 << 8 | (5 * 9 + 16));
    assert_eq!(reg(&air, j::R_AX_MUEDCA_EN) & 0x11, 0x11);
    let mac_id = air.drv.vif.mac_id as u32;

    // RX block ack: the AP's ADDBA request (TID 0, 64 frames, SSN 100).
    let mut req = vec![3, 0, 7];
    req.extend((0x0002u16 | 64 << 6).to_le_bytes());
    req.extend([0, 0]);
    req.extend((100u16 << 4).to_le_bytes());
    air.from_ap(&mgmt(0x00d0, &req), false);
    let resp = air.next_sent();
    assert_eq!(&resp[24..], &[3, 1, 7, 0, 0, 0x03, 0x10, 0, 0, 159, 1, 0x01]);
    air.run(20);
    let ba: Vec<Vec<u32>> = h2c(&air.chip, 0xc, 0).iter().map(|p| words(p)).collect();
    // The last BA CAM command: valid, INIT_REQ, TID 0, the AP's MAC id, SSN 100; entry 0, STD_EN.
    assert_eq!(ba.last().unwrap(), &vec![1 | 1 << 1 | mac_id << 8 | 100 << 20, 1 << 8]);

    // Reordering: 101 waits for 100, then both go up in order; 103 waits
    // for 102 until the 100 ms release timeout.
    air.up.clear();
    // (Each step moves the clock by the station's wait, at most 10 ms.)
    air.from_ap(&qos_from_ap(101, &[0x45, 1]), false);
    air.run(3);
    assert!(air.up.is_empty(), "101 held for 100: {:x?}", air.up);
    air.from_ap(&qos_from_ap(100, &[0x45, 0]), false);
    air.run(3);
    assert_eq!(air.up.iter().map(|e| e[15]).collect::<Vec<_>>(), vec![0, 1]);
    air.from_ap(&qos_from_ap(103, &[0x45, 3]), false);
    air.run(3);
    assert_eq!(air.up.len(), 2);
    let t0 = air.now;
    while air.now < t0 + 150_000 { air.run(1); }
    assert_eq!(air.up.iter().map(|e| e[15]).collect::<Vec<_>>(), vec![0, 1, 3]);

    // TX: the first QoS data frame (TID 0), then the ADDBA request.
    let mut eth = AP.to_vec();
    eth.extend(STA);
    eth.extend([0x08, 0x00, 0x45, 0, 0, 20]);
    eth.extend([0; 16]);
    { let Air { sta, drv, chip, mem, .. } = &mut air; assert!(sta.send(drv, chip, mem, &eth)); }
    let d = air.next_sent();
    assert_eq!(u16::from_le_bytes([d[0], d[1]]), 0x0188);
    assert_eq!((&d[22..24], &d[24..26]), (&[0u8, 0][..], &[0u8, 0][..]));
    let addba = air.next_sent();
    assert_eq!(&addba[24..], &[3, 0, 1, 0x03, 0x20, 0, 0, 0x10, 0, 159, 1, 0x01]);
    // The AP agrees on 32 frames: the A-MPDU limit becomes 31.
    let mut resp = vec![3, 1, 1, 0, 0];
    resp.extend((0x0003u16 | 32 << 6).to_le_bytes());
    resp.extend([0, 0]);
    air.from_ap(&mgmt(0x00d0, &resp), false);
    air.run(50);
    assert_eq!((reg(&air, j::R_AX_AMPDU_AGG_LIMIT) >> 16) & 0xff, 31);
    assert_eq!(air.sta.counts.tx_sessions, 1);
    { let Air { sta, drv, chip, mem, .. } = &mut air; assert!(sta.send(drv, chip, mem, &eth)); }
    let d = air.next_sent();
    assert_eq!(u16::from_le_bytes([d[22], d[23]]) >> 4, 1);
    let wd = &air.chip.tx.frames[air.sent - 1].wd;
    assert!(u32::from_le_bytes(wd[12..16].try_into().unwrap()) & 1 << 12 != 0, "AGG_EN");
    assert_eq!(u32::from_le_bytes(wd[36..40].try_into().unwrap()) & 0xff, 31, "MAX_AGGNUM");

    // Leaving stops both sessions on the chip: the BA CAM entry freed.
    let n = ba.len();
    { let Air { sta, drv, chip, mem, .. } = &mut air; sta.leave(drv, chip, mem); }
    air.run(200);
    let ba = h2c(&air.chip, 0xc, 0);
    assert_eq!(ba.len(), n + 1);
    assert_eq!(words(&ba[n]), vec![mac_id << 8, 0]);
}
