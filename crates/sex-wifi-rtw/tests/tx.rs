// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The TX path on the simulated chip: WD body / info byte for byte against
//! words worked out by hand from the Linux bit layouts (management at the
//! band's lowest rate, QoS data with a CCMP key and A-MPDU, EAPOL,
//! broadcast), the address info split, queue and channel selection, and the
//! rings: pages and BDs used and given back, the index wrapping, release
//! reports coming before or after the chip moved past the BD, the "no BD"
//! and "no WD page" cases and the resource check that reclaims.
mod sim;
use sex_wifi_rtw::chan::Band;
use sex_wifi_rtw::pcie::{self, Dma, Layout};
use sex_wifi_rtw::power::{PowerOn, RTL8852C_PCIE};
use sex_wifi_rtw::regs as r;
use sex_wifi_rtw::seq::{Progress, Sequence, Step};
use sex_wifi_rtw::tx::{
    self, Cipher, Completion, DescInfo, Tx, TxBuf, TxError, TxKey, TxMeta, TxPeer, TxSta, WdLayout,
};
use sex_wifi_rtw::tx_regs as t;
use sim::{Memory, SimChip, TxSim, BUS_BASE};

const REGION: u64 = 8 << 20;
const AP: [u8; 6] = [0x02, 0x11, 0x22, 0x33, 0x44, 0x55];
const ME: [u8; 6] = [0x00, 0xe0, 0x4c, 0x88, 0x52, 0xc1];

fn run(chip: &mut SimChip, steps: &'static [Step]) {
    let mut p = Sequence::for_cut(steps, 1);
    let mut now = 0u64;
    while let Progress::More { wait_us } = p.advance(chip, now).unwrap() { now += wait_us.max(1) as u64; }
}

/// Rings up and the TX channels opened (what `start` does after them).
fn bring_up() -> (SimChip, Memory, Layout) {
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
    let v = chip.reg(pcie::HAXI_DMA_STOP1) & !(0x3ff << 8);
    chip.regs.insert(pcie::HAXI_DMA_STOP1, v);
    chip.regs.insert(pcie::HAXI_DMA_STOP2, 0);
    (chip, mem, l)
}

fn words(b: &[u8]) -> Vec<u32> { b.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() }

/// An 802.11 header: frame control, duration 0, the three addresses, the
/// sequence control, then `extra` (QoS control etc.) and a body.
fn frame(fc: u16, a1: [u8; 6], seq_ctrl: u16, extra: &[u8], body: usize) -> Vec<u8> {
    let mut f = fc.to_le_bytes().to_vec();
    f.extend_from_slice(&[0, 0]);
    f.extend_from_slice(&a1);
    f.extend_from_slice(&ME);
    f.extend_from_slice(&AP);
    f.extend_from_slice(&seq_ctrl.to_le_bytes());
    f.extend_from_slice(extra);
    f.extend((0..body).map(|i| i as u8));
    f
}

fn peer(band: Band, sta: Option<TxSta>) -> TxPeer {
    TxPeer { mac_id: 0, port: 0, mac_idx: 0, band, p2p: false, basic_rates: 0x15, sta }
}

fn sta() -> TxSta {
    TxSta { mac_id: 0, supp_rates: 0x0ff0, er_cap: false, stbc: true, ldpc: true, ampdu_factor: 3, ampdu_density: 5 }
}

#[test]
fn management_frame_descriptor() {
    // Authentication (fc 0x00b0), sequence 0x12, 30 bytes, 5 GHz, before
    // the AP is a station: B0_MGMT (0x12) on CH8 at OFDM 6M (hw rate 4).
    let f = frame(0x00b0, AP, 0x12 << 4, &[], 6);
    let d = tx::desc_info(&f, f.len(), &peer(Band::G5, None), &TxMeta::default()).unwrap();
    assert_eq!((d.qsel, d.ch_dma, d.data_rate, d.hw_ssn_sel, d.hw_seq_mode), (0x12, 8, 4, 1, 1));
    let (b, n) = tx::fill_txdesc_v1(&d);
    assert_eq!(n, 56);
    assert_eq!(words(&b), [
        1 << 22 | 8 << 16 | 1 << 7,  // body0: WD info, CH8, WD page
        0,                           // body1: address infos come at write
        0x12 << 17 | 30,             // body2: qsel, size, mac id 0
        0x12,                        // body3: sequence
        0, 0, 0,
        1 << 31 | 4 << 16,           // body7: fixed rate OFDM 6M
        1 << 10,                     // info0: no data fallback
        0, 0, 0,
        1 << 31 | 1 << 27,           // info4: HW RTS, RTS (unicast)
        0,
    ]);

    // 2.4 GHz with the AP a station: the first basic rate (bit 0 of 0x15)
    // above CCK 1M; NO_CCK moves the base to OFDM 6M.
    let p = peer(Band::G2, Some(sta()));
    assert_eq!(tx::desc_info(&f, f.len(), &p, &TxMeta::default()).unwrap().data_rate, 0);
    let p = TxPeer { basic_rates: 0x8, ..p };
    assert_eq!(tx::desc_info(&f, f.len(), &p, &TxMeta::default()).unwrap().data_rate, 3);
    assert_eq!(tx::desc_info(&f, f.len(), &p, &TxMeta { no_cck: true, ..TxMeta::default() }).unwrap().data_rate, 7);
    // A null frame (data subtype 4) takes the management path too.
    let null = frame(0x0148, AP, 0, &[], 0);
    assert_eq!(tx::desc_info(&null, null.len(), &p, &TxMeta::default()).unwrap().ch_dma, 8);
    // SEND_AFTER_DTIM: the high queue on CH9 with the interface's port.
    let hp = TxPeer { port: 2, ..p };
    let d = tx::desc_info(&f, f.len(), &hp, &TxMeta { after_dtim: true, ..TxMeta::default() }).unwrap();
    assert_eq!((d.qsel, d.ch_dma, d.port), (0x11, 9, 2));
}

#[test]
fn qos_data_with_ccmp_and_ampdu() {
    // QoS data to the DS (fc 0x0188, header 26 bytes), TID 5, 100 bytes,
    // sequence 0x45; CCMP in security CAM entry 3, key id 0, PN
    // 0x112233445566; A-MPDU with a 64-frame session.
    let f = frame(0x0188, AP, 0x45 << 4, &[5, 0], 74);
    assert_eq!(f.len(), 100);
    let key = TxKey { cipher: Cipher::Ccmp, keyidx: 0, hw_key_idx: 3, pn: 0x1122_3344_5566 };
    let meta = TxMeta { tid: 5, ampdu: Some(64), key: Some(key), ..TxMeta::default() };
    let d = tx::desc_info(&f, f.len(), &peer(Band::G2, Some(sta())), &meta).unwrap();
    let (b, n) = tx::fill_txdesc_v1(&d);
    assert_eq!(n, 56);
    assert_eq!(words(&b), [
        1 << 24 | 1 << 22 | 2 << 16 | 13 << 11 | 1 << 7, // body0: WP offset 1, WD info, ACH2, header 13 words, WD page
        6,                                               // body1: CCMP128, key id 0
        1 << 23 | 2 << 17 | 100,                         // body2: TID indicate, VI_0, size
        1 << 12 | 0x45,                                  // body3: aggregation, sequence
        0x55 << 24 | 0x66 << 16,                         // body4: PN bytes 1, 0
        0x11 << 24 | 0x22 << 16 | 0x33 << 8 | 0x44,      // body5: PN bytes 5..2
        0,
        0,                                               // body7: rate from the RA
        1 << 12 | 1 << 11,                               // info0: STBC, LDPC
        4 << 16 | 63,                                    // info1: retry floor CCK 1M + 4 (supp bit 4), 64 - 1
        5 << 18 | 1 << 8 | 3,                            // info2: density, force key, CAM 3
        0,
        1 << 31 | 1 << 27,
        0,
    ]);
    // Without a known session size: 4 << factor.
    let meta = TxMeta { tid: 5, ampdu: Some(0), ..TxMeta::default() };
    assert_eq!(tx::desc_info(&f, f.len(), &peer(Band::G2, Some(sta())), &meta).unwrap().ampdu_num, 31);
    // A-MPDU needs a station.
    let d = tx::desc_info(&f, f.len(), &peer(Band::G2, None), &TxMeta { tid: 5, ampdu: Some(64), ..TxMeta::default() }).unwrap();
    assert!(!d.agg_en);
    // A cipher the TX path does not take leaves the frame unkeyed.
    let bip = TxKey { cipher: Cipher::AesCmac, ..key };
    let d = tx::desc_info(&f, f.len(), &peer(Band::G2, Some(sta())), &TxMeta { tid: 5, key: Some(bip), ..TxMeta::default() }).unwrap();
    assert!(!d.sec_en && d.wp_offset == 0);
}

#[test]
fn eapol_and_broadcast() {
    let f = frame(0x0188, AP, 0, &[0, 0], 40);
    let meta = TxMeta { tid: 0, port_ctrl: true, ampdu: Some(64), ..TxMeta::default() };
    let d = tx::desc_info(&f, f.len(), &peer(Band::G5, Some(sta())), &meta).unwrap();
    // EAPOL: break the aggregation, never aggregate. BE_0 on ACH0; the
    // retry floor on 5 GHz starts at OFDM 6M (4 + bit 4 of 0x0ff0).
    assert!(d.bk && !d.agg_en);
    assert_eq!((d.qsel, d.ch_dma, d.data_retry_lowest_rate, d.tid_indicate), (0, 0, 8, false));
    let (b, _) = tx::fill_txdesc_v1(&d);
    assert_eq!(words(&b)[3], 1 << 13);
    // Group-addressed: no RTS.
    let g = frame(0x0208, [0xff; 6], 0, &[], 40);
    let d = tx::desc_info(&g, g.len(), &peer(Band::G5, None), &TxMeta::default()).unwrap();
    assert!(d.is_bmc);
    assert_eq!(words(&tx::fill_txdesc_v1(&d).0)[12], 1 << 31);
    assert_eq!(d.hdr_llc_len, 12);
    // Too short for a header, too long for ten address infos.
    assert_eq!(tx::desc_info(&g[..20], 20, &peer(Band::G5, None), &TxMeta::default()), Err(TxError::Length(20)));
    assert_eq!(tx::desc_info(&g, tx::MAX_FRAME + 1, &peer(Band::G5, None), &TxMeta::default()),
        Err(TxError::Length(tx::MAX_FRAME + 1)));
}

#[test]
fn body_only_descriptor() {
    let d = DescInfo { ch_dma: 3, wd_page: true, pkt_size: 60, qsel: 3, ..DescInfo::default() };
    let (b, n) = tx::fill_txdesc_v1(&d);
    assert_eq!(n, 32);
    assert_eq!(words(&b[..32]), [3 << 16 | 1 << 7, 0, 3 << 17 | 60, 0, 0, 0, 0, 0]);
}

#[test]
fn address_info_split() {
    // 5000 bytes at 0x2_0000_1234: 2044 + 2044 + 912, high-address
    // selector 2, "last" on the third.
    let mut out = [0u8; 60];
    let (len, n) = tx::fill_txaddr_info_v1(5000, 0x2_0000_1234, &mut out);
    assert_eq!((len, n), (18, 3));
    assert_eq!(out[..18], [
        0xfc, 0x17, 0x34, 0x12, 0x00, 0x00,
        0xfc, 0x17, 0x30, 0x1a, 0x00, 0x00,
        0x90, 0x93, 0x2c, 0x22, 0x00, 0x00,
    ]);
    let (len, n) = tx::fill_txaddr_info_v1(2044, 0x1234_5678, &mut out);
    assert_eq!((len, n), (6, 1));
    assert_eq!(out[..6], [0xfc, 0x87, 0x78, 0x56, 0x34, 0x12]);
    // Longer than ten entries carry: cut at ten (Linux warns).
    let (len, n) = tx::fill_txaddr_info_v1(30000, 0, &mut out);
    assert_eq!((len, n), (60, 10));
    assert_eq!(out[54..56], [0xfc, 0x07]);
}

#[test]
fn queue_and_channel_maps() {
    let q: Vec<u8> = (0..8).map(tx::qsel_of_tid).collect();
    assert_eq!(q, [0, 1, 1, 0, 2, 2, 3, 3]);
    let ti: Vec<bool> = (0..8).map(tx::tid_indicate).collect();
    assert_eq!(ti, [false, false, true, true, false, true, false, true]);
    assert_eq!(tx::qsel_of_tid(9), 0);
    let ch: Vec<u8> = (0..16).map(tx::ch_dma).collect();
    assert_eq!(ch, [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]);
    assert_eq!([0x10, 0x11, 0x12, 0x13, 0x19, 0x1a, 0x1f].map(tx::ch_dma), [0, 9, 8, 0, 11, 10, 0]);
    assert_eq!([(false, 0), (true, 0), (false, 1), (true, 1)].map(|(h, m)| tx::qsel_mgmt(h, m)), [0x12, 0x11, 0x1a, 0x19]);
    assert_eq!(tx::hdrlen(0x0388), 32);
    assert_eq!(tx::hdrlen(0x8188), 30);
    assert_eq!(tx::hdrlen(0x0080), 24);
    assert_eq!(tx::hdrlen(0x00d4), 10);
    assert_eq!(tx::hdrlen(0x00a4), 16);
    assert_eq!(Cipher::from_suite(0x000f_ac09).tx_sec_type(), Some(t::RTW89_SEC_KEY_TYPE_GCMP256 as u8));
    assert_eq!(Cipher::from_suite(0x000f_ac0a).tx_sec_type(), Some(7));
    assert_eq!(Cipher::from_suite(0x000f_ac06).tx_sec_type(), None);
}

/// A TX path on a brought-up chip, frames placed after the WD pages.
struct Bench { chip: SimChip, mem: Memory, l: Layout, tx: Tx, next: u64 }

impl Bench {
    fn new() -> Self {
        let (chip, mem, l) = bring_up();
        let wd = WdLayout::standard(l.bytes, REGION).unwrap();
        assert_eq!(wd.end - wd.at, 12 * 512 * 128);
        let tx = Tx::new(&l, wd);
        Self { chip, mem, l, next: wd.end, tx }
    }
    fn place(&mut self, f: &[u8]) -> TxBuf {
        let off = self.next;
        self.mem.write(off, f);
        self.next += (f.len() as u64 + 63) & !63;
        TxBuf { offset: off, len: f.len() }
    }
    fn send(&mut self, f: &[u8], meta: &TxMeta, cookie: u32) -> Result<tx::Submitted, TxError> {
        let b = self.place(f);
        self.tx.submit(&mut self.chip, &mut self.mem, BUS_BASE, &self.l, &peer(Band::G5, Some(sta())), meta, b, cookie)
    }
    fn poll(&mut self) -> Vec<Completion> {
        let mut v = Vec::new();
        self.tx.poll_release(&mut self.chip, &mut self.mem, &self.l, |c| v.push(c));
        v
    }
}

#[test]
fn submit_reaches_the_chip_and_is_released() {
    let mut b = Bench::new();
    b.chip.tx.report = Some(0);
    let auth = frame(0x00b0, AP, 0, &[], 6);
    let data = frame(0x0188, AP, 0x10, &[6, 0], 3000);
    let s1 = b.send(&auth, &TxMeta::default(), 101).unwrap();
    let s2 = b.send(&data, &TxMeta { tid: 6, ..TxMeta::default() }, 102).unwrap();
    assert_eq!((s1.ch, s1.qsel, s1.seq), (8, 0x12, 0));
    assert_eq!((s2.ch, s2.qsel, s2.seq), (3, 3, 0));
    // The chip took both, gathered the frames back from the address infos.
    assert_eq!(b.chip.tx.frames.len(), 2);
    assert_eq!(b.chip.tx.frames[0].frame, auth);
    assert_eq!(b.chip.tx.frames[1].frame, data);
    let wd = &b.chip.tx.frames[1].wd;
    assert_eq!(wd.len(), 56 + 8 + 2 * 6);
    assert_eq!(words(&wd[..4])[0] >> 16 & 0xf, 3);
    assert_eq!(words(&wd[4..8])[0] >> 26, 2, "two address infos");
    assert_eq!(wd[56..64], [0x00, 0x80, 0, 0, 0, 0, 0, 0], "WP info: page 0 | valid");
    assert_eq!(b.tx.pending(), 2);
    assert_eq!((b.tx.free_pages(8), b.tx.free_pages(3)), (511, 511));
    let done = b.poll();
    assert_eq!(done, [
        Completion { ch: 8, seq: 0, cookie: 101, status: 0 },
        Completion { ch: 3, seq: 0, cookie: 102, status: 0 },
    ]);
    assert!(done[0].acked());
    assert_eq!(b.tx.pending(), 0);
    assert_eq!((b.tx.free_pages(8), b.tx.free_pages(3), b.tx.free_bds(3)), (512, 512, 255));
    assert_eq!((b.tx.stats.tx_cnt, b.tx.stats.acked, b.tx.stats.not_idle), (2, 2, 0));
    // The page freed last is used last (FIFO).
    let s = b.send(&auth, &TxMeta::default(), 103).unwrap();
    assert_eq!(s.seq, 1);
}

#[test]
fn report_before_the_bd_is_passed() {
    let mut b = Bench::new();
    b.chip.tx.hold = true;
    let f = frame(0x0188, AP, 0, &[0, 0], 50);
    let s = b.send(&f, &TxMeta::default(), 7).unwrap();
    assert_eq!(b.chip.tx.frames.len(), 0);
    // The report first: the frame completes, the page stays busy.
    b.chip.release(&[TxSim::rpp(s.seq, 1, 0, 0)]);
    let done = b.poll();
    assert_eq!(done, [Completion { ch: 0, seq: 0, cookie: 7, status: 1 }]);
    assert!(!done[0].acked());
    assert_eq!((b.tx.stats.not_idle, b.tx.stats.retry_lmt, b.tx.pending()), (1, 1, 0));
    assert_eq!(b.tx.free_pages(0), 511);
    // The chip moves past the BD: the next resource check frees the page.
    b.chip.tx.hold = false;
    b.chip.run_tx(0);
    assert_eq!(b.chip.tx.frames.len(), 1);
    // A repeat report for the page now on its way to the free list.
    b.chip.release(&[TxSim::rpp(s.seq, 0, 0, 0)]);
    assert!(b.poll().is_empty());
    assert_eq!(b.tx.stats.stale_report, 1);
    assert_eq!(b.tx.free_pages(0), 512);
    // A page past the end is dropped; a report for a free page is stale.
    b.chip.release(&[TxSim::rpp(600, 0, 0, 0), TxSim::rpp(3, 0, 0x10, 0)]);
    assert!(b.poll().is_empty());
    assert_eq!((b.tx.stats.bad_report, b.tx.stats.stale_report), (1, 2));
}

#[test]
fn bd_passed_before_the_report() {
    let mut b = Bench::new();
    let f = frame(0x0188, AP, 0, &[4, 0], 50);
    for i in 0..3 { b.send(&f, &TxMeta { tid: 4, ..TxMeta::default() }, i).unwrap(); }
    assert_eq!(b.chip.tx.held.len(), 3);
    assert_eq!(b.tx.resources(&mut b.chip, &mut b.mem, &b.l, 2, |_| {}), 252);
    // The reports, out of order and in one RPQ buffer; statuses decoded.
    let h = core::mem::take(&mut b.chip.tx.held);
    b.chip.release(&[h[2] | 2 << 13, h[0] | 3 << 13, h[1] | 5 << 13]);
    let done = b.poll();
    assert_eq!(done.iter().map(|c| (c.cookie, c.status)).collect::<Vec<_>>(), [(2, 2), (0, 3), (1, 5)]);
    let s = b.tx.stats;
    assert_eq!((s.life_time, s.macid_drop, s.bad_status, s.not_idle), (1, 1, 1, 0));
    assert_eq!((b.tx.free_pages(2), b.tx.free_bds(2)), (512, 255));
}

#[test]
fn ring_wraps_and_runs_out() {
    let mut b = Bench::new();
    b.chip.tx.hold = true;
    let f = frame(0x0188, AP, 0, &[1, 0], 30);
    let meta = TxMeta { tid: 1, ..TxMeta::default() };
    // 255 BDs (one stays empty), then "no BD".
    for i in 0..255 { b.send(&f, &meta, i).unwrap(); }
    assert_eq!(b.send(&f, &meta, 255), Err(TxError::NoBd));
    assert_eq!(b.tx.host_index(1), 255);
    assert_eq!(b.tx.resources(&mut b.chip, &mut b.mem, &b.l, 1, |_| {}), 0);
    // The chip takes them and reports each: everything back.
    b.chip.tx.hold = false;
    b.chip.tx.report = Some(0);
    b.chip.run_tx(1);
    let mut n = 0;
    assert_eq!(b.tx.resources(&mut b.chip, &mut b.mem, &b.l, 1, |_| n += 1), 255);
    assert_eq!(n, 255);
    // Around the ring end: 255 more go out and come back, index wraps.
    for i in 0..300 {
        b.send(&f, &meta, i).unwrap();
        b.poll();
    }
    assert_eq!(b.tx.host_index(1), (255 + 300) % 256);
    assert_eq!(b.chip.tx.frames.len(), 555);
    assert_eq!((b.tx.pending(), b.tx.free_pages(1), b.tx.stats.no_busy), (0, 512, 0));
    // Pages came back FIFO: the last one used was 554 % 512.
    assert_eq!(b.chip.tx.frames.last().unwrap().seq, (554 % 512) as u16);
}

#[test]
fn no_wd_page() {
    let (chip, mem, l) = bring_up();
    // A small page pool: 4 pages per ring.
    let wd = WdLayout::plan(l.bytes, 4, REGION).unwrap();
    let mut b = Bench { chip, mem, l, next: wd.end, tx: Tx::new(&l, wd) };
    b.chip.tx.hold = true;
    let f = frame(0x00b0, AP, 0, &[], 6);
    for i in 0..4 { b.send(&f, &TxMeta::default(), i).unwrap(); }
    assert_eq!(b.send(&f, &TxMeta::default(), 4), Err(TxError::NoWd));
    assert_eq!(b.tx.resources(&mut b.chip, &mut b.mem, &b.l, 8, |_| {}), 0);
    b.chip.tx.hold = false;
    b.chip.tx.report = Some(0);
    b.chip.run_tx(8);
    assert_eq!(b.tx.resources(&mut b.chip, &mut b.mem, &b.l, 8, |_| {}), 4);
    assert_eq!(b.tx.free_bds(8), 255);
    // Not a WD channel; layouts that do not fit.
    let mut d = DescInfo { ch_dma: 12, ..DescInfo::default() };
    assert_eq!(b.tx.write(&mut b.mem, BUS_BASE, &b.l, &mut d, TxBuf { offset: 0, len: 30 }, 0), Err(TxError::Channel(12)));
    assert!(WdLayout::plan(l.bytes, 513, REGION).is_err());
    assert!(WdLayout::standard(l.bytes, l.bytes + 4096).is_err());
}

#[test]
fn stopped_channel_holds_frames() {
    let mut b = Bench::new();
    let v = b.chip.reg(pcie::HAXI_DMA_STOP1) | t::B_AX_STOP_CH8;
    b.chip.regs.insert(pcie::HAXI_DMA_STOP1, v);
    let f = frame(0x00b0, AP, 0, &[], 6);
    b.send(&f, &TxMeta::default(), 0).unwrap();
    assert!(b.chip.tx.frames.is_empty());
    let v = b.chip.reg(pcie::HAXI_DMA_STOP1) & !t::B_AX_STOP_CH8;
    b.chip.regs.insert(pcie::HAXI_DMA_STOP1, v);
    b.tx.kick_off(&mut b.chip, 8);
    assert_eq!(b.chip.tx.frames.len(), 1);
}

/// The WD pages go after the rings and buffers, page-aligned.
#[test]
fn wd_pages_after_the_rings() {
    let (_, _, l) = bring_up();
    let wd = WdLayout::standard(l.bytes, REGION).unwrap();
    assert!(wd.at >= l.bytes && wd.at.is_multiple_of(4096));
    assert_eq!(wd.page(1, 2), wd.at + (512 + 2) * 128);
}
