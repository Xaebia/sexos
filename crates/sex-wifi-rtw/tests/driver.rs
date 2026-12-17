// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The driver object (`driver::Probe`, `driver::Driver`) on the simulated
//! chip: probe, boot, efuse, phycap, start, the interface and the first
//! channel; a scan with beacons; connect (BSS, station, calibration), the
//! association, a pairwise key in the security CAM; one frame each way;
//! the 2 s track work; disconnect; the radio off and on (IPS).
mod sim;
use sex_wifi_rtw::chan::{Band, Bw, Chan};
use sex_wifi_rtw::driver::{self, Config, Driver, Event, Probe, Stage};
use sex_wifi_rtw::fw::Image;
use sex_wifi_rtw::join::{Bss, StaInfo};
use sex_wifi_rtw::phy::Tables;
use sex_wifi_rtw::regs as r;
use sex_wifi_rtw::scan::{self, ScanChannel};
use sex_wifi_rtw::seq::Progress;
use sex_wifi_rtw::tx::{Cipher, TxKey, TxMeta};
use sex_wifi_rtw::txpwr;
use sim::{AirFrame, Memory, SimChip, BUS_BASE};

const REGION: u64 = 8 << 20;
const MAC: [u8; 6] = [0x00, 0xe0, 0x4c, 0x88, 0x52, 0xc1];
const AP: [u8; 6] = [0x02, 0, 0, 0, 0, 0x07];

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

fn phycap_report() -> [u32; 4] { [3 | 4 << 8 | 2 << 16 | 0x07 << 24, 2 | 3 << 8 | 0xa5 << 16, 0x3c, 0x11 | 2 << 8 | 2 << 16 | 0x7 << 24] }

pub struct Bench<'a> {
    pub chip: SimChip,
    pub mem: Memory,
    pub drv: Driver<'a>,
    pub now: u64,
    pub log: Vec<String>,
    pub frames: Vec<Vec<u8>>,
    pub scan: Vec<(u8, Vec<u8>, Option<i8>)>,
    pub tx_done: Vec<(u32, bool)>,
}

fn chip() -> (SimChip, Memory) {
    let mut chip = SimChip::new();
    chip.regs.insert(r::SYS_CFG1, 1 << 12);
    chip.rfk_ready();
    chip.fw_acks = true;
    chip.phycap = Some(phycap_report());
    chip.tx.report = Some(0);
    let mem = Memory::new(REGION as usize);
    chip.attach(mem.clone());
    (chip, mem)
}

fn probe(chip: &mut SimChip) -> Probe {
    let mut p = Probe::new(1);
    let mut now = 0;
    while let Progress::More { wait_us } = p.advance(chip, now).unwrap() { now += wait_us.max(1) as u64; }
    p
}

fn first() -> Chan { Chan::new(Band::G2, 6, Bw::B20, 6).unwrap() }

impl<'a> Bench<'a> {
    fn new(img: &'a Image<'a>, chip: SimChip, mem: Memory) -> Self {
        let cfg = Config { base: BUS_BASE, region_bytes: REGION, cut: 1, ltr_enabled: true, one_ant: false, secure_boot: false };
        let drv = Driver::new(img, Tables::builtin_8852c(), txpwr::Rfe::builtin(), MAC, first(), cfg).unwrap();
        Self { chip, mem, drv, now: 0, log: Vec::new(), frames: Vec::new(), scan: Vec::new(), tx_done: Vec::new() }
    }

    /// Polls until `until` (by the log) or the step limit; the time moves
    /// by the waits asked for (at most `max_wait`).
    fn run_until(&mut self, until: &str, max_wait: u64) {
        for _ in 0..200_000 {
            if self.log.iter().any(|l| l == until) { return; }
            self.once(max_wait);
        }
        panic!("never saw {until}: {:?} at {:?} busy {} ps {:?} report {:?}", self.log, self.drv.stage(), self.drv.busy(),
            (self.drv.ps().busy(), self.drv.ps().leisure(), self.drv.ps().inactive()), self.drv.report);
    }

    fn once(&mut self, max_wait: u64) {
        let Self { chip, mem, drv, now, log, frames, scan, tx_done } = self;
        let w = drv.poll(chip, mem, *now, &mut |e| match e {
            Event::Ready => log.push("ready".into()),
            Event::Failed(e) => log.push(format!("failed {e:?}")),
            Event::ScanFrame(f) => scan.push((f.channel, f.bytes.to_vec(), f.signal.map(|s| s.signal))),
            Event::ScanDone(o) => log.push(format!("scan {o:?}")),
            Event::Settled => log.push("settled".into()),
            Event::KeyFailed => log.push("key failed".into()),
            Event::Frame(_, b) => frames.push(b.to_vec()),
            Event::TxDone { cookie, acked } => tx_done.push((cookie, acked)),
        });
        assert!(!log.iter().any(|l| l.starts_with("failed")), "{log:?}");
        *now += (w as u64).clamp(1, max_wait);
        chip.run_tx(8);
        chip.run_tx(0);
    }

    fn settle(&mut self) {
        self.log.retain(|l| l != "settled");
        self.run_until("settled", 10_000);
    }
}

fn beacon() -> Vec<u8> {
    let mut f = vec![0x80, 0x00, 0, 0];
    f.extend([0xff; 6]);
    f.extend(AP);
    f.extend(AP);
    f.extend([0, 0]);
    f.extend([0; 12]);
    f.extend([0, 3, b'n', b'e', b't']);
    f.extend([0xde, 0xad, 0xbe, 0xef]);
    f
}

/// The PPDU status of a frame for us (A1 matched, the AP's MAC id 0), as
/// `SimChip::deliver_air` sends it but with the match bit.
fn ppdu_to_self(chip: &mut SimChip, ppdu_cnt: u8, rssi: u8) {
    let w1 = (ppdu_cnt as u32 & 7) << 4 | 4 << 16;
    let hw0: u32 = 11 | 1 << 7 | 1 << 8 | (rssi as u32) << 24;
    let hw1: u32 = rssi as u32 | (rssi as u32) << 8;
    let mut r = [0u8; 16];
    r[..4].copy_from_slice(&(8u32 | 1 << 24).to_le_bytes());
    r[4..8].copy_from_slice(&w1.to_le_bytes());
    r[12..16].copy_from_slice(&sex_wifi_rtw::hostif_regs::AX_RXD_A1_MATCH.to_le_bytes());
    let mut b = r.to_vec();
    b.extend_from_slice(&hw0.to_le_bytes());
    b.extend_from_slice(&hw1.to_le_bytes());
    assert!(chip.deliver(sex_wifi_rtw::pcie::RXQ, true, true, &b));
}

fn bss() -> Bss { Bss { bssid: AP, aid: 0, beacon_int: 100, dtim_period: 1, ..Bss::default() } }

fn sta() -> StaInfo {
    let mut s = StaInfo::new(AP);
    s.wme = true;
    s.supp_rates = 0xff0;
    s
}

/// SEC CAM host commands (class 0xa, function 1) sent from `from` on.
fn sec_cam_cmds(chip: &SimChip, from: usize) -> usize {
    chip.fwcmds[from..].iter().filter(|(w0, p)| w0 >> 24 == 13 && {
        let w = u32::from_le_bytes(p[..4].try_into().unwrap());
        ((w >> 2) & 0x3f, (w >> 8) & 0xff) == (0xa, 1)
    }).count()
}

#[test]
fn pool_fits_the_8_mib_lease() {
    let p = driver::Pool::plan(REGION).unwrap();
    assert_eq!(p.layout.bytes, 6_455_296);
    assert_eq!(p.wd.end, 7_241_728);
    assert_eq!(p.tx_count, driver::TX_BUFS);
    assert!(p.end() <= REGION);
    // Intel's 4 MiB pool would not hold the rings.
    assert!(driver::Pool::plan(4 << 20).is_none());
}

#[test]
fn bring_up_scan_join_keys_frames_track_leave() {
    let raw = image_bytes();
    let (mut chip, mem) = chip();
    let p = probe(&mut chip);
    assert!(p.done());
    let img = Image::parse(&raw, p.secure_boot()).unwrap();
    let mut b = Bench::new(&img, chip, mem);

    b.run_until("ready", 10_000);
    assert_eq!(b.drv.stage(), Stage::Running);
    assert_eq!(b.drv.operating_channel(), Some(first()));
    assert!(b.drv.coex().is_some(), "firmware 0.27.138 has coex");

    // Scan channel 1 and 6; one beacon on 6.
    b.chip.scan.autorun = true;
    b.chip.scan.air = vec![AirFrame { band: 0, ch: 6, frame: beacon(), rssi: Some((0x60, 0x62)), ppdu_cnt: 1, data_rate: 0 }];
    static CHS: [ScanChannel; 2] = [ScanChannel { band: Band::G2, ch: 1, no_ir: false, radar: false },
        ScanChannel { band: Band::G2, ch: 6, no_ir: false, radar: false }];
    static IES: [&[u8]; 3] = [&[1, 4, 0x02, 0x04, 0x0b, 0x16], &[], &[]];
    b.drv.scan(scan::Request::wildcard(&CHS, IES, &[])).unwrap();
    b.run_until("scan Completed", 10_000);
    assert_eq!(b.scan.len(), 1);
    assert_eq!(b.scan[0].0, 6);

    // Connect: BSS, station, its channel calibration.
    let sec0 = b.chip.fwcmds.len();
    b.drv.connect(first(), bss(), sta(), 0x15f).unwrap();
    b.settle();
    assert!(b.drv.connected());

    // An authentication frame out.
    let mut auth = vec![0xb0, 0, 0, 0];
    auth.extend(AP); auth.extend(MAC); auth.extend(AP); auth.extend([0, 0]);
    auth.extend([0, 0, 1, 0, 0, 0]);
    b.drv.send(&mut b.chip, &mut b.mem, &auth, &TxMeta::default(), 77).unwrap();
    for _ in 0..50 { b.once(100); }
    assert_eq!(b.chip.tx.frames.last().map(|f| f.frame[..auth.len()].to_vec()), Some(auth.clone()));
    assert_eq!(b.tx_done, [(77, true)]);

    b.drv.associated(1, sta(), None, [sex_wifi_rtw::qos::TxQueueParams::default(); 4], false).unwrap();
    b.settle();
    let tk = [0x11u8; 16];
    let hw = b.drv.add_key(Cipher::Ccmp, 0, true, &tk).unwrap();
    b.settle();
    assert!(sec_cam_cmds(&b.chip, sec0) >= 1, "the key went into the security CAM");

    // A protected data frame out, encrypted by the chip.
    let mut data = vec![0x08, 0x41, 0, 0];
    data.extend(AP); data.extend(MAC); data.extend(AP); data.extend([0x10, 0]);
    data.extend([0xaa, 0xaa, 3, 0, 0, 0, 0x08, 0x00, 0x45]);
    let meta = TxMeta { key: Some(TxKey { cipher: Cipher::Ccmp, keyidx: 0, hw_key_idx: hw, pn: 1 }), ..TxMeta::default() };
    b.drv.send(&mut b.chip, &mut b.mem, &data, &meta, 78).unwrap();
    for _ in 0..50 { b.once(100); }
    assert_eq!(b.tx_done.last(), Some(&(78, true)));

    // A data frame in.
    let mut rx = vec![0x08, 0x02, 0, 0];
    rx.extend(MAC); rx.extend(AP); rx.extend(AP); rx.extend([0x20, 0]);
    rx.extend([0xaa, 0xaa, 3, 0, 0, 0, 0x08, 0x00, 0x45, 0, 0, 0]);
    rx.extend([1, 2, 3, 4]);
    b.chip.deliver_air(&AirFrame { band: 0, ch: 6, frame: rx.clone(), rssi: None, ppdu_cnt: 2, data_rate: 4 });
    ppdu_to_self(&mut b.chip, 2, 0x80);
    for _ in 0..20 { b.once(100); }
    assert!(b.frames.contains(&rx));
    assert!(b.drv.rssi_dbm().is_some());

    // Two track periods: the 2 s work runs.
    let tracks = b.drv.report.tracks;
    for _ in 0..200 { b.once(50_000); }
    assert!(b.drv.report.tracks >= tracks + 2, "{:?}", b.drv.report);

    b.log.push("disconnect".into());
    b.drv.disconnect().unwrap();
    b.settle();
    assert!(!b.drv.connected());
    assert!(b.drv.join().is_none());

    // IPS and back.
    b.log.push("off".into());
    b.drv.set_radio(false).unwrap();
    b.settle();
    assert_eq!(b.drv.stage(), Stage::Off);
    b.log.push("on".into());
    b.drv.set_radio(true).unwrap();
    b.settle();
    assert_eq!(b.drv.stage(), Stage::Running);
    assert_eq!(b.drv.report.boots, 2);
}

/// Up and running, the image leaked for the test's lifetime.
fn up() -> Bench<'static> {
    let raw: &'static [u8] = Box::leak(image_bytes().into_boxed_slice());
    let (mut chip, mem) = chip();
    let p = probe(&mut chip);
    let img: &'static Image<'static> = Box::leak(Box::new(Image::parse(raw, p.secure_boot()).unwrap()));
    let mut b = Bench::new(img, chip, mem);
    b.run_until("ready", 10_000);
    b
}

#[test]
fn track_reruns_rx_dck_on_5ghz_when_the_temperature_moves() {
    let mut b = up();
    let ch36 = Chan::new(Band::G5, 36, Bw::B20, 36).unwrap();
    b.drv.connect(ch36, bss(), sta(), 0x150).unwrap();
    b.settle();
    assert_eq!(b.drv.operating_channel(), Some(ch36));
    b.drv.associated(1, sta(), None, [sex_wifi_rtw::qos::TxQueueParams::default(); 4], false).unwrap();
    b.settle();
    // Path A's thermal meter reads 63 from now on: the average climbs past
    // the calibration's by RTW8852C_RX_DCK_TH within a few periods.
    b.chip.rf[0][0x42] = 63 << 1;
    let rf0 = b.chip.rf_log.len();
    for _ in 0..2000 {
        b.once(50_000);
        if b.drv.report.rx_dck_runs > 0 { break; }
    }
    assert!(b.drv.report.rx_dck_runs >= 1, "{:?}", b.drv.report);
    // _ctrl_ch to channel 100 (_rx_dck_channel_calc of 36) and back.
    let cfg: Vec<u32> = b.chip.rf_log[rf0..].iter().filter(|x| !x.0 && x.2 == 0x18).map(|x| x.4 & 0xff).collect();
    assert!(cfg.windows(2).any(|w| w == [100, 100]) && cfg.last() == Some(&36), "{cfg:?}");
    assert!(b.drv.channel_state().unwrap().rfk.rx_dck_thermal[0] > 30);
    assert!(b.drv.coex().is_some_and(|c| !c.rfk_running()), "coex told the calibration stopped");
}
