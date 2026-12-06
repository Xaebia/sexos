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

#[test]
fn scan_join_handshake_keys_and_one_frame_each_way() {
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
    let sta = Station::new(STA, chs);
    let mut air = Air { chip, mem, drv, sta, now: t, up: Vec::new(), sent: 0 };

    air.until(Phase::Idle);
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
