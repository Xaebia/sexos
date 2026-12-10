// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The periodic DM tracking (`track`): traffic statistics and levels, the
//! throughput offload command byte for byte, the DIG / EDCCA / CCX / CFO
//! decisions against Linux's thresholds worked out by hand (rtw89 at
//! 007722b8211f), the PHY status IE walk and its preamble CFO, and whole
//! track runs on the simulated chip: the order of the caller's requests,
//! the register writes of the environment monitor, DIG, EDCCA, DPK
//! tracking and LCK, the RX DCK decision, the crystal and DCFO
//! compensation from received CFOs, and the LPS gate.
mod sim;
use sex_wifi_rtw::boot::FwChannel;
use sex_wifi_rtw::chan::Band;
use sex_wifi_rtw::dm::{self, Cfo, Dig, ThermalAvg};
use sex_wifi_rtw::dm_regs as d;
use sex_wifi_rtw::h2c::Header;
use sex_wifi_rtw::link::Link;
use sex_wifi_rtw::pcie::{self, FwCmdRing, Layout};
use sex_wifi_rtw::power::{PowerOn, RTL8852C_PCIE};
use sex_wifi_rtw::ppdu;
use sex_wifi_rtw::regs as r;
use sex_wifi_rtw::rfk::Rfk;
use sex_wifi_rtw::rx::RxDesc;
use sex_wifi_rtw::scan::ChipState;
use sex_wifi_rtw::scan_regs as s;
use sex_wifi_rtw::seq::{Progress, Sequence, Step as SeqStep};
use sex_wifi_rtw::track::{self, CfoStatus, DpkTrack, EnvState, Inputs, Interval, Lps, Request, Step, TfcLv, Track,
    TrafficStats, VifInfo};
use sex_wifi_rtw::track_regs as t;
use sim::{Memory, SimChip, BUS_BASE};

const REGION: u64 = 8 << 20;
const BB: u32 = 0x1_0000;

fn words(b: &[u8]) -> Vec<u32> { b.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() }
fn le(w: &[u32]) -> Vec<u8> { w.iter().flat_map(|x| x.to_le_bytes()).collect() }

// ---- pure decisions ----

#[test]
fn traffic_statistics_and_levels() {
    // bytes / 2 s >> 18 and bytes * 10 / 100 ms >> 17.
    assert_eq!(track::bytes_to_mbps(26_214_400, Interval::Sec2), 100);
    assert_eq!(track::bytes_to_mbps(200_000, Interval::Ms100), 15);
    // Levels: 100 packets per 2 s (5 per 100 ms) at least, then > 50 / 10 / 2 Mbps.
    assert_eq!(track::traffic_level(80, 99, Interval::Sec2), TfcLv::Idle);
    assert_eq!(track::traffic_level(51, 100, Interval::Sec2), TfcLv::High);
    assert_eq!(track::traffic_level(50, 100, Interval::Sec2), TfcLv::Mid);
    assert_eq!(track::traffic_level(10, 5, Interval::Ms100), TfcLv::Low);
    assert_eq!(track::traffic_level(2, 5, Interval::Ms100), TfcLv::UltraLow);
    // ewma_tp: the first sample as is, then half way.
    let mut st = TrafficStats::default();
    for _ in 0..200 { st.tx_cnt += 1; st.tx_unicast += 131_072; }
    assert!(st.calc(Interval::Sec2), "idle -> mid is a change");
    assert_eq!((st.tx_throughput_raw, st.tx_throughput, st.tx_tfc_lv, st.tx_avg_len), (100, 100, TfcLv::High, 131_072));
    assert!(st.calc(Interval::Sec2));
    assert_eq!((st.tx_throughput, st.tx_tfc_lv, st.tx_cnt), (50, TfcLv::Idle, 0));
    st.rx_tf_acc = 7;
    assert!(!st.calc(Interval::Sec2));
    assert_eq!((st.tx_throughput, st.rx_tf_periodic, st.rx_tf_acc), (25, 7, 0));
}

#[test]
fn throughput_offload_command() {
    // MAC (1) / FW_OFLD (9) / OFLD_TP (0x20), done ack only (sequence 1);
    // w0: MAC id 7:0, TX 17:8, RX 27:18 (10 bits each).
    let p = track::tp_offload_packet(3, 12, 1000, 1);
    let (hd, len) = Header::decode(p[..8].try_into().unwrap());
    assert_eq!((hd.cat, hd.class, hd.func, hd.rec_ack, hd.done_ack, len), (1, 9, 0x20, false, true, 12));
    assert_eq!(words(&p[8..]), [3 | 12 << 8 | 1000 << 18]);
    // A throughput over 1023 Mbps keeps its low 10 bits (le32_encode_bits).
    assert_eq!(words(&track::tp_offload_payload(0, 1025, 0)), [1 << 8]);
}

#[test]
fn dig_edcca_and_ccx_thresholds() {
    // 1900 ms: 32 * 1900 / 2097 = 28 -> 32 us units, 1900 * 250 >> 3.
    assert_eq!(track::ccx_ms_to_period_unit(1900), (59_375, 3));
    assert_eq!(track::ccx_ms_to_period_unit(200), (50_000, 0));
    assert_eq!(track::ccx_ms_to_period_unit(600), (37_500, 2));
    assert_eq!(track::ccx_ms_to_period_unit(5000).1, 3);
    // rtw89_phy_ccx_get_report: rounded, capped at score - 1, 0 without a period.
    let mut e = EnvState::init();
    assert_eq!(e.report(600, 1000), 0);
    e.ccx_period = 59_375;
    assert_eq!((e.report(600, 1000), e.report(1200, 1000), e.report(60_000, 100)), (10, 20, 99));
    // OFDM PD lower bound: clamp(min(rssi, igi), 8 + u, 70 + u) - u - 8, halved.
    assert_eq!(track::dig_ofdm_pd_low(60, 60, 29, true), 11);
    assert_eq!(track::dig_ofdm_pd_low(10, 60, 23, true), 0, "below the floor");
    assert_eq!(track::dig_ofdm_pd_low(127, 127, 23, true), 31, "at the ceiling");
    assert_eq!(track::dig_ofdm_pd_low(60, 60, 29, false), 0);
    // Noise levels from the false-alarm permil (5 GHz thresholds).
    let th5 = [4, 8, 12, 16];
    assert_eq!(track::dig_igi_offset(3, &th5, 1), (-1, 0));
    assert_eq!(track::dig_igi_offset(3, &th5, 6), (-1, 4));
    assert_eq!(track::dig_igi_offset(5, &th5, 6), (0, 6));
    assert_eq!(track::dig_igi_offset(30, &th5, 0), (3, 6));
    assert_eq!(track::dig_igi_offset(30, &th5, 24), (3, 25), "capped at 25");
    // EDCCA: (rssi >> 1) - 110 + 128 - 3, at least 66; 249 unlinked.
    assert_eq!(track::edcca_threshold(true, 120), 75);
    assert_eq!(track::edcca_threshold(true, 60), 66);
    assert_eq!(track::edcca_threshold(false, 120), 249);
    // _rx_dck_channel_calc.
    assert_eq!(track::rx_dck_channel(Band::G5, 36), 100);
    assert_eq!(track::rx_dck_channel(Band::G5, 100), 132);
    assert_eq!(track::rx_dck_channel(Band::G5, 116), 149);
    assert_eq!(track::rx_dck_channel(Band::G5, 149), 116);
    assert_eq!(track::rx_dck_channel(Band::G6, 37), 69);
    assert_eq!(track::rx_dck_channel(Band::G6, 129), 97);
    assert_eq!(track::rx_dck_channel(Band::G2, 6), 6);
}

#[test]
fn phy_status_ie_walk_gives_the_cfo() {
    // Header: IE map 13 (HT page), valid, 6 units (48 bytes), RSSI 0x58;
    // IE01 (32 bytes) with a preamble CFO of -100; IE04 (8 bytes).
    let cfo = (-100i32 as u32) & 0xfff;
    let mut w = vec![13 | 1 << 7 | 6 << 8 | 0x58 << 24, 0x6050, 1, cfo << 20, 0, 0, 0, 0, 0, 0, 4, 0];
    let d = RxDesc { addr1_match: true, mac_id: 2, data_rate: 0x80 | 7, ..RxDesc::default() };
    let p = ppdu::parse(&d, &le(&w));
    assert!(p.valid && p.sts_valid);
    assert_eq!((p.mac_id, p.cfo_sum, p.cfo_cnt), (2, -100, 1));
    // Not to us: IE01 is still walked, but gives no CFO.
    let p = ppdu::parse(&RxDesc { addr1_match: false, ..d }, &le(&w));
    assert!(p.sts_valid && p.cfo_cnt == 0);
    // A CCK rate (below OFDM 6): no CFO.
    assert_eq!(ppdu::parse(&RxDesc { data_rate: 0x3, ..d }, &le(&w)).cfo_cnt, 0);
    // A report page below the CCK one: the walk is not done.
    w[0] = 10 | 1 << 7 | 6 << 8;
    let p = ppdu::parse(&d, &le(&w));
    assert!(p.valid && !p.sts_valid && p.cfo_cnt == 0);
    // A variable IE of length 0 after IE01 fails the walk; the CFO stays counted.
    w[0] = 13 | 1 << 7 | 6 << 8;
    w[10] = 8;
    let p = ppdu::parse(&d, &le(&w));
    assert!(!p.sts_valid && p.cfo_cnt == 1);
    // A second header (HDR_2_EN) moves the IEs 8 bytes on.
    let mut w2 = vec![13 | 1 << 5 | 1 << 7 | 7 << 8, 0, 0, 0];
    w2.extend_from_slice(&[1, 5 << 20, 0, 0, 0, 0, 0, 0, 4, 0]);
    let p = ppdu::parse(&d, &le(&w2));
    assert!(p.sts_valid && p.hdr_2_en);
    assert_eq!(p.cfo_sum, 5);
    assert_eq!(ppdu::ie_len(8 | 3 << 5), 24, "variable IE: its own length in 8-byte units");
}

// ---- runs on the simulated chip ----

fn run_seq(chip: &mut SimChip, steps: &'static [SeqStep]) {
    let mut p = Sequence::for_cut(steps, 1);
    let mut now = 0u64;
    while let Progress::More { wait_us } = p.advance(chip, now).unwrap() { now += wait_us.max(1) as u64; }
}

struct Rig { chip: SimChip, _mem: Memory, link: Link, now: u64, cs: ChipState }

fn rig() -> Rig {
    let mut chip = SimChip::new();
    let mut mem = Memory::new(REGION as usize);
    chip.attach(mem.clone());
    let l = Layout::standard(REGION).unwrap();
    let mut p = PowerOn::new(RTL8852C_PCIE);
    let mut now = 0;
    while let Progress::More { wait_us } = p.advance(&mut chip, now).unwrap() { now += wait_us as u64; }
    run_seq(&mut chip, pcie::PRE_RINGS);
    pcie::post_rx_buffers(&mut mem, &l, BUS_BASE);
    pcie::program_rings(&mut chip, &l, BUS_BASE);
    run_seq(&mut chip, pcie::POST_RINGS);
    chip.regs.insert(r::WCPU_FW_CTRL, 7 << r::FWDL_STS_SHIFT);
    let link = Link::new(FwChannel { ring: FwCmdRing::new(&l), layout: l, base: BUS_BASE });
    // Thermal meters: path A 63, path B 20; RR_CFGCH of path A / B.
    chip.rf[0][0x42] = 63 << 1;
    chip.rf[1][0x42] = 20 << 1;
    chip.rf[0][0x18] = 0x1_2345;
    chip.rf[1][0x18] = 0x0_6789;
    // TX AGC of both paths nonzero; DCFO 1 (as its init leaves it).
    chip.regs.insert(BB + 0x1C60, 0x20);
    chip.regs.insert(BB + 0x3C60, 0x20);
    chip.regs.insert(BB + d::R_DCFO, 1);
    Rig { chip, _mem: mem, link, now, cs: ChipState::initial(0) }
}

fn dm_state() -> dm::State {
    let mut avg = ThermalAvg::default();
    avg.add(20);
    dm::State { thermal: [20; 2], avg_thermal: [avg; 2], last_thermal_max: 20, rpl_offset_base: [0; 2], dig: Dig::reset(),
        cfo: Cfo::new(0x3a) }
}

fn new_track() -> Track {
    let mut rs = Rfk::new([20, 20]).state;
    rs.lck_thermal = [20, 20];
    rs.rx_dck_thermal = [20, 20];
    Track::new(&dm_state(), &rs, inputs())
}

/// Associated on 5 GHz channel 36, 80 MHz; the AP heard at raw RSSI 120 (-50 dBm).
fn inputs() -> Inputs {
    Inputs {
        scanning: false, band: Band::G5, channel: 36, chan_width: 2, total_sta_assoc: 1, sta_rssi: Some(120),
        vif: Some(VifInfo { mac_id: 0, infra: true, offchan: false }), cv_cav: true,
        dpk: DpkTrack { kidx: [0, 0], ch: [36, 36], ther_dpk: [32, 32] }, thermal_trim: None,
        lps: Lps { enabled: false, btc_ctrl_lps: false, bcn_track_can_lps: true },
    }
}

/// Runs the started run to its end; the requests it made, in order.
fn drive(rig: &mut Rig, tr: &mut Track) -> Vec<Request> {
    let mut reqs = Vec::new();
    for _ in 0..100_000 {
        match tr.advance(&mut rig.chip, &mut rig._mem, &mut rig.link, &mut rig.cs, rig.now).unwrap() {
            Step::More { wait_us } => rig.now += wait_us.max(1) as u64,
            Step::Request(r) => { reqs.push(r); tr.pass(); }
            Step::Done => return reqs,
        }
    }
    panic!("track run never ended");
}

fn bb_field(c: &SimChip, reg: u32, mask: u32) -> u32 { (c.reg(BB + reg) & mask) >> mask.trailing_zeros() }

#[test]
fn a_track_run_in_linux_order() {
    let mut rig = rig();
    let mut tr = new_track();
    for _ in 0..100 { tr.on_tx_data(1000); }
    let cmds0 = rig.chip.fwcmds.len();
    tr.track(0, inputs()).unwrap();
    assert_eq!(tr.track(0, inputs()), Err(track::Error::Busy));
    let reqs = drive(&mut rig, &mut tr);
    assert_eq!(reqs, [Request::LeaveLps, Request::RaUpdate]);
    // Throughput offload for the infrastructure interface (100 kB / 2 s = 0 Mbps).
    let (_, p) = &rig.chip.fwcmds[cmds0];
    let (hd, _) = Header::decode(p[..8].try_into().unwrap());
    assert_eq!((hd.class, hd.func, words(&p[8..])), (9, 0x20, vec![0]));
    // The traffic level went idle -> ultra low: coex is told.
    assert_eq!(tr.report.btc_wl_sta, 1);

    // Thermal: path A 20 -> 63 averages to 30, path B stays 20.
    assert_eq!((tr.avg_thermal[0].read(), tr.avg_thermal[1].read(), tr.last_thermal_max), (30, 20, 63));
    // Environment monitor: no IFS-CLM result yet; the 1900 ms measurement set and triggered.
    assert_eq!(tr.report.env_ifs_clm_fail, 1);
    assert_eq!(bb_field(&rig.chip, d::R_IFS_COUNTER, t::B_IFS_CLM_PERIOD_MSK), 59_375);
    assert_eq!(bb_field(&rig.chip, d::R_IFS_COUNTER, t::B_IFS_CLM_COUNTER_UNIT_MSK), 3);
    assert_eq!(bb_field(&rig.chip, d::R_IFS_COUNTER, t::B_IFS_COUNTER_CLR_MSK), 1);
    assert_eq!(bb_field(&rig.chip, d::R_CCX, d::B_MEASUREMENT_TRIG_MSK), 1);
    let ifs: Vec<u32> = rig.chip.writes.iter().filter(|w| w.0 == BB + d::R_IFS_COUNTER || w.0 == BB + d::R_CCX)
        .map(|w| w.0 - BB).collect();
    assert_eq!(ifs, [d::R_IFS_COUNTER, d::R_IFS_COUNTER, d::R_IFS_COUNTER, d::R_CCX, d::R_IFS_COUNTER, d::R_CCX]);
    // DIG, first connected on 5 GHz: igi 60, offset 0, igi_fa_rssi 60; under
    // region 16 + 7 + 6 (80 MHz) = 29; PD (60 - 29 - 8) >> 1 = 11; CCK
    // 60 - 29 - 110 = -79; SDAGC does not follow (60 is not above 60).
    assert_eq!((tr.dig.dig.igi_rssi, tr.dig.igi_fa_rssi, tr.dig.dig.dyn_igi_max, tr.dig.dig.dyn_igi_min), (60, 60, 75, 50));
    assert_eq!(tr.dig.dig.fa_th, [4, 8, 12, 16]);
    assert_eq!(bb_field(&rig.chip, d::R_SEG0R_PD, d::B_SEG0R_PD_LOWER_BOUND_MSK), 11);
    assert_eq!(bb_field(&rig.chip, d::R_SEG0R_PD, d::B_SEG0R_PD_SPATIAL_REUSE_EN_MSK), 1);
    assert_eq!(bb_field(&rig.chip, d::R_BMODE_PDTH_EN_V1, d::B_BMODE_PDTH_LIMIT_EN_MSK_V1), 1);
    assert_eq!(bb_field(&rig.chip, d::R_BMODE_PDTH_V1, d::B_BMODE_PDTH_LOWER_BOUND_MSK_V1), (-79i8) as u8 as u32);
    assert_eq!(bb_field(&rig.chip, d::R_PATH0_P20_FOLLOW_BY_PAGCUGC_V1, d::B_PATH0_P20_FOLLOW_BY_PAGCUGC_EN_MSK), 0);
    assert_eq!(rig.cs.bak_dig, 11);
    // DPK: delta (32 - 30) / 2 = 1 on A, (32 - 20) / 2 = 6 on B.
    assert_eq!(bb_field(&rig.chip, t::R_DPD_BND, 0x07FC_0000), 0x77);
    assert_eq!(bb_field(&rig.chip, t::R_DPD_BND + 0x100, 0x07FC_0000), 0x72);
    assert_eq!(bb_field(&rig.chip, 0x81d4, 0x3f << 16), 0xf);
    // LCK: path A moved by 10 (>= 8): RR_CFGCH of both read, then on A the
    // trigger select up, RR_CFGCH back, trigger select down.
    assert_eq!(tr.report.lck_runs, 1);
    let lck: Vec<_> = rig.chip.rf_log.iter().filter(|e| e.2 == 0x18 || e.2 == 0xd3).copied().collect();
    assert_eq!(lck, [(true, 0, 0x18, 0xfffff, 0x1_2345), (true, 1, 0x18, 0xfffff, 0x0_6789), (false, 0, 0xd3, 1 << 8, 1 << 8),
        (false, 0, 0x18, 0xfffff, 0x1_2345), (false, 0, 0xd3, 1 << 8, 0)]);
    assert_eq!(tr.lck_thermal, [30, 20]);
    // RX DCK: 10 is below 12, no request. EDCCA: 60 + 15 = 75.
    assert_eq!(tr.report.rx_dck_requests, 0);
    assert_eq!(bb_field(&rig.chip, s::R_SEG0R_EDCCA_LVL, s::B_EDCCA_LVL_MSK0), 75);
    assert_eq!(bb_field(&rig.chip, s::R_SEG0R_EDCCA_LVL, s::B_EDCCA_LVL_MSK1), 75);
    assert_eq!(bb_field(&rig.chip, s::R_SEG0R_EDCCA_LVL, s::B_EDCCA_LVL_MSK3), 75);
    assert_eq!(tr.edcca_th_old, 75);

    // Second run: IFS-CLM reports 600 CCK and 1200 OFDM false alarms in the
    // 59375-unit period: 10 + 20 permil = 30 -> noisy level max, offset 6;
    // igi_fa_rssi 66 > 60, so SDAGC follows PAGC. Path A reaches 38: RX
    // DCK (18 >= 12) on channel 100, and LCK again (38 - 30 = 8).
    rig.chip.regs.insert(BB + t::R_IFSCNT, 1 << 16 | 1234);
    rig.chip.regs.insert(BB + t::R_IFS_CLM_FA, 1200 << 16 | 600);
    let w0 = rig.chip.writes.len();
    tr.track(2000, inputs()).unwrap();
    let reqs = drive(&mut rig, &mut tr);
    assert_eq!(reqs, [Request::LeaveLps, Request::RxDck { channel: 100 }, Request::RaUpdate]);
    assert_eq!((tr.env.ifs_clm_cck_fa_permil, tr.env.ifs_clm_ofdm_fa_permil, tr.env.ifs_clm_total_ifs), (10, 20, 1234));
    assert_eq!((tr.dig.noisy_lv, tr.dig.fa_rssi_ofst, tr.dig.igi_fa_rssi), (3, 6, 66));
    assert_eq!(bb_field(&rig.chip, d::R_PATH1_S20_FOLLOW_BY_PAGCUGC_V1, d::B_PATH1_S20_FOLLOW_BY_PAGCUGC_EN_MSK), 1);
    assert_eq!(tr.report.lck_runs, 2);
    assert_eq!(tr.rx_dck_thermal, [38, 20]);
    // The period is set once; EDCCA unchanged is not written again.
    assert!(!rig.chip.writes[w0..].iter().any(|w| w.0 == BB + s::R_SEG0R_EDCCA_LVL));
    assert_eq!(rig.chip.writes[w0..].iter().filter(|w| w.0 == BB + d::R_IFS_COUNTER).count(), 2);
}

#[test]
fn scanning_or_paused_dig() {
    let mut rig = rig();
    let mut tr = new_track();
    // Scanning: only the statistics and the throughput offload.
    let w0 = rig.chip.writes.len();
    let c0 = rig.chip.fwcmds.len();
    tr.track(0, Inputs { scanning: true, ..inputs() }).unwrap();
    assert!(drive(&mut rig, &mut tr).is_empty());
    assert_eq!(rig.chip.fwcmds.len(), c0 + 1);
    assert!(rig.chip.writes[w0..].iter().all(|w| w.0 < BB), "no BB register touched");
    // Not associated: no offload command; DIG paused leaves the PD alone,
    // EDCCA goes to 249, no RA update.
    rig.cs.dig_paused = true;
    let c0 = rig.chip.fwcmds.len();
    let i = Inputs { total_sta_assoc: 0, sta_rssi: None, vif: Some(VifInfo { mac_id: 0, infra: false, offchan: false }),
        ..inputs() };
    tr.track(2000, i).unwrap();
    assert_eq!(drive(&mut rig, &mut tr), [Request::LeaveLps]);
    assert_eq!(rig.chip.fwcmds.len(), c0);
    assert!(!rig.chip.writes.iter().any(|w| w.0 == BB + d::R_SEG0R_PD));
    assert_eq!(tr.dig.dig.igi_rssi, 22);
    assert_eq!(bb_field(&rig.chip, s::R_SEG0R_EDCCA_LVL, s::B_EDCCA_LVL_MSK0), 249);
}

#[test]
fn cfo_tracking_moves_the_crystal() {
    let mut rig = rig();
    let mut tr = new_track();
    // Ten frames from the AP with a preamble CFO of 40 each.
    let ppdu = ppdu::PhyPpdu { mac_id: 0, cfo_sum: 400, cfo_cnt: 10, ..Default::default() };
    tr.on_ppdu(&ppdu);
    tr.on_ppdu(&ppdu::PhyPpdu { mac_id: 64, ..ppdu });
    assert_eq!((tr.cfo.packet_count, tr.cfo.cfo_cnt[0], tr.cfo.cfo_tail[0]), (10, 10, 400));
    tr.track(0, inputs()).unwrap();
    drive(&mut rig, &mut tr);
    // Average 40: tracking on (> 8), one step (> 12, not > 40): 0x3a -> 0x3b,
    // written as SC_XO then SC_XI and read back.
    assert_eq!((rig.chip.xtal[d::XTAL_SI_XTAL_SC_XO as usize], rig.chip.xtal[d::XTAL_SI_XTAL_SC_XI as usize]), (0x3b, 0x3b));
    assert_eq!((tr.cfo.xtal.crystal_cap, tr.cfo.xtal.x_cap_ofst, tr.report.crystal_writes), (0x3b, 1, 1));
    // dcfo_avg = (400 << 12) / 10 - (8 << 12) = 131072; 131072 / 625 + 1 = 210.
    assert_eq!(tr.cfo.dcfo_avg, 131_072);
    assert_eq!(bb_field(&rig.chip, t::R_DCFO_COMP_S0_V1, t::B_DCFO_COMP_S0_V1_MSK), 210);
    // The statistics reset clears the previous average too.
    assert_eq!((tr.cfo.packet_count, tr.cfo.cfo_cnt[0], tr.cfo.cfo_avg_pre, tr.cfo.dcfo_avg_pre), (0, 0, 0, 163_840));
    // No new frames: nothing changes.
    let x0 = rig.chip.writes.len();
    tr.track(2000, inputs()).unwrap();
    drive(&mut rig, &mut tr);
    assert!(!rig.chip.writes[x0..].iter().any(|w| w.0 == r::WLAN_XTAL_SI_CTRL || w.0 == BB + t::R_DCFO_COMP_S0_V1));
    // Disassociated: one step back toward the default per run.
    tr.track(4000, Inputs { total_sta_assoc: 0, ..inputs() }).unwrap();
    drive(&mut rig, &mut tr);
    assert_eq!((tr.cfo.xtal.crystal_cap, tr.cfo.is_adjust), (0x3a, false));
}

#[test]
fn cfo_enhanced_mode_runs_on_its_timer() {
    let mut rig = rig();
    let mut tr = new_track();
    // 26 MB in 2 s = 100 Mbps: ENHANCE, the 250 ms work instead of the track's CFO step.
    for _ in 0..200 { tr.on_tx_data(131_072); }
    tr.on_ppdu(&ppdu::PhyPpdu { mac_id: 0, cfo_sum: 400, cfo_cnt: 10, ..Default::default() });
    tr.track(1000, inputs()).unwrap();
    drive(&mut rig, &mut tr);
    assert_eq!((tr.cfo.status, tr.cfo.timer_en, tr.cfo_work_at), (CfoStatus::Enhance, true, Some(1250)));
    assert_eq!(tr.cfo.packet_count, 10, "the track run left CFO to the work");
    assert!(!tr.cfo_work_due(1249));
    assert!(tr.cfo_work(1250, inputs()));
    assert_eq!(drive(&mut rig, &mut tr), [Request::LeavePsMode]);
    assert_eq!((tr.cfo.xtal.crystal_cap, tr.cfo.packet_count, tr.cfo_work_at), (0x3b, 0, Some(1500)));
    // Traffic stops: back to NORMAL; the queued work then stops itself.
    tr.track(3000, inputs()).unwrap();
    drive(&mut rig, &mut tr);
    tr.track(5000, inputs()).unwrap();
    drive(&mut rig, &mut tr);
    assert_eq!((tr.cfo.status, tr.cfo.timer_en), (CfoStatus::Normal, false));
    assert!(!tr.cfo_work(5001, inputs()));
    assert_eq!(tr.cfo_work_at, None);
}

#[test]
fn lps_gate_from_the_100ms_statistics() {
    let mut rig = rig();
    let mut tr = new_track();
    let on = Inputs { lps: Lps { enabled: true, btc_ctrl_lps: false, bcn_track_can_lps: true }, ..inputs() };
    // 5 frames of 40 kB in 100 ms: 15 Mbps, MID: no LPS.
    for _ in 0..5 { tr.on_tx_data(40_000); }
    assert_eq!(tr.ps_track(&on), None);
    assert_eq!(tr.vif_stats_ps.tx_tfc_lv, TfcLv::Mid);
    // Quiet 100 ms: idle, LPS.
    assert_eq!(tr.ps_track(&on), Some(Request::EnterLps));
    assert_eq!(tr.ps_track(&Inputs { scanning: true, ..on }), None);
    assert_eq!(tr.ps_track(&Inputs { lps: Lps { btc_ctrl_lps: true, ..on.lps }, ..on }), None);
    assert_eq!(tr.ps_track(&Inputs { lps: Lps { bcn_track_can_lps: false, ..on.lps }, ..on }), None);
    // The 2 s run ends with the same check.
    tr.track(0, on).unwrap();
    assert_eq!(drive(&mut rig, &mut tr), [Request::LeaveLps, Request::RaUpdate, Request::EnterLps]);
}
