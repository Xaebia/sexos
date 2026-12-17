// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! BT coexistence (`coex`), host side: the firmware version rows, the
//! coex host commands byte for byte (init, control, slots, monitor
//! registers, TX power, role, policy, report enable), the policy each
//! state picks, the scoreboard word, and the notifications on the simulated
//! chip (rtw89 at 007722b8211f).
mod sim;
use sex_wifi_rtw::boot::FwChannel;
use sex_wifi_rtw::chan::{Band, Bw};
use sex_wifi_rtw::coex::*;
use sex_wifi_rtw::coex_regs as x;
use sex_wifi_rtw::h2c::Header;
use sex_wifi_rtw::link::Link;
use sex_wifi_rtw::pcie::{self, FwCmdRing, Layout};
use sex_wifi_rtw::power::{PowerOn, RTL8852C_PCIE};
use sex_wifi_rtw::regs as r;
use sex_wifi_rtw::seq::{Progress, Sequence, Step as SeqStep};
use sim::{Memory, SimChip, BUS_BASE};

const REGION: u64 = 8 << 20;

fn run_seq(chip: &mut SimChip, steps: &'static [SeqStep]) {
    let mut s = Sequence::new(steps);
    let mut now = 0;
    while let Progress::More { wait_us } = s.advance(chip, now).unwrap() { now += wait_us.max(1) as u64; }
}

struct Rig { chip: SimChip, mem: Memory, link: Link, now: u64, sent: usize }

fn rig() -> Rig {
    let mut chip = SimChip::new();
    let mut mem = Memory::new(REGION as usize);
    chip.attach(mem.clone());
    let l = Layout::standard(REGION).unwrap();
    let mut pw = PowerOn::new(RTL8852C_PCIE);
    let mut now = 0;
    while let Progress::More { wait_us } = pw.advance(&mut chip, now).unwrap() { now += wait_us as u64; }
    run_seq(&mut chip, pcie::PRE_RINGS);
    pcie::post_rx_buffers(&mut mem, &l, BUS_BASE);
    pcie::program_rings(&mut chip, &l, BUS_BASE);
    run_seq(&mut chip, pcie::POST_RINGS);
    chip.regs.insert(r::WCPU_FW_CTRL, 7 << r::FWDL_STS_SHIFT);
    chip.fw_acks = true;
    let link = Link::new(FwChannel { ring: FwCmdRing::new(&l), layout: l, base: BUS_BASE });
    let sent = chip.fwcmds.len();
    Rig { chip, mem, link, now, sent }
}

/// Drains the queue; `LeaveLps` asks are counted and passed.
fn drain(rig: &mut Rig, cx: &mut Coex) -> u32 {
    let mut leave = 0;
    for _ in 0..1_000_000 {
        match cx.advance(&mut rig.chip, &mut rig.mem, &mut rig.link, rig.now).unwrap() {
            Step::More { wait_us } => rig.now += wait_us.max(1) as u64,
            Step::LeaveLps => { leave += 1; cx.pass(); }
            Step::Done => return leave,
        }
    }
    panic!("never done");
}

/// The coex commands sent since the last call: (function, done ack, payload).
fn sent(rig: &mut Rig) -> Vec<(u8, bool, Vec<u8>)> {
    let out = rig.chip.fwcmds[rig.sent..].iter().map(|(_, b)| {
        let (h, len) = Header::decode(b[..8].try_into().unwrap());
        assert_eq!((h.cat, h.class), (2, 0x10), "OUTSRC / BTFC_SET");
        (h.func, h.done_ack, b[8..len].to_vec())
    }).collect();
    rig.sent = rig.chip.fwcmds.len();
    out
}

fn cfg() -> Config { Config { version: Version::Rpt205, rfe_type: 1, cv: 2, scan_offload: true } }

fn init(rig: &mut Rig, c: Config) -> Coex {
    let mut cx = Coex::new(c);
    cx.power_on();
    cx.init(Mode::Normal).unwrap();
    drain(rig, &mut cx);
    cx
}

fn le16(v: u16) -> [u8; 2] { v.to_le_bytes() }
fn le32(v: u32) -> [u8; 4] { v.to_le_bytes() }
fn slot(id: u8, s: Slot) -> Vec<u8> { [vec![id], le16(s.dur).to_vec(), le16(s.cxtype).to_vec(), le32(s.cxtbl).to_vec()].concat() }

#[test]
fn firmware_version_rows() {
    assert_eq!(Version::rtl8852c(0, 27, 130, 1), Some(Version::Rpt205));
    assert_eq!(Version::rtl8852c(0, 27, 130, 0), Some(Version::Rpt4));
    assert_eq!(Version::rtl8852c(0, 27, 97, 0), Some(Version::Rpt4));
    assert_eq!(Version::rtl8852c(0, 27, 96, 9), None, "older rows are not carried");
    assert_eq!(Version::rtl8852c(1, 0, 0, 0), Some(Version::Rpt205));
}

#[test]
fn init_commands_byte_for_byte() {
    let mut rig = rig();
    let cx = init(&mut rig, cfg());
    let s = sent(&mut rig);
    // _set_init_info: INIT, CTRL, slots, monitor registers, TX power; then
    // rtw89_btc_ntfy_init again (the TX power unchanged: not sent); the run
    // for INIT: policy, report enable, ROLE.
    let funcs: Vec<u8> = s.iter().map(|c| c.0).collect();
    assert_eq!(funcs, [SET_DRV_INFO, SET_DRV_INFO, SET_SLOT_TABLE, SET_MREG_TABLE, SET_DRV_INFO, SET_MREG_TABLE,
        SET_SLOT_TABLE, SET_DRV_INFO, SET_DRV_INFO, SET_CX_POLICY, SET_REPORT_EN, SET_DRV_INFO]);
    // Driver info asks no ack; _send_fw_cmd asks "done".
    let acks: Vec<bool> = s.iter().map(|c| c.1).collect();
    assert_eq!(acks, [false, false, true, true, false, true, true, false, false, true, true, false]);
    // INIT: header (type 0, len 12), shared, 2 antennas, isolation 10, RFE
    // 1, CV 2, BT position BTG (bit 1), guard channels 6, WL init OK (bit 1).
    assert_eq!(s[0].2, [0, 12, 0, 2, 10, 0, 1, 2, 2, 0, 6, 2, 0, 0]);
    assert_eq!(s[1].2, [6, 4, 0, 0, 0, 0], "CTRL, fcxctrl 1");
    assert_eq!(s[4].2, [9, 7, 1, 0xff], "TXPWR v7: phy map 1, no BTC control");
    // Slots: type SET_SLOT_TABLE, version 2, 18 entries of the defaults.
    let mut slots = vec![1, 2, 18];
    for d in S_DEF { slots.extend(le16(d.dur)); slots.extend(le16(d.cxtype)); slots.extend(le32(d.cxtbl)); }
    assert_eq!(s[2].2, slots);
    assert_eq!(s[2].2[3..11], [100, 0, 0, 0, 0x55, 0x55, 0x55, 0x55]);
    // Monitor registers v1: version 2, 15 rows (type, bytes, offset).
    assert_eq!(s[3].2.len(), 2 + 8 * 15);
    assert_eq!(s[3].2[..10], [2, 15, 0, 0, 4, 0, 0x00, 0xda, 0, 0]);
    assert_eq!(s[3].2[2 + 8 * 11..2 + 8 * 12], [1, 0, 4, 0, 0x80, 0x09, 0, 0], "the BB rows");
    assert_eq!((s[5].2 == s[3].2, s[6].2 == s[2].2, s[7].2 == s[0].2, s[8].2 == s[1].2), (true, true, true, true));
    // Policy OFF_BT: TDMA off with the bind byte (WL HW band 0), slot OFF
    // with table 2.
    let mut pol = vec![0, 4, 8, 0, 0, 0, 1, 0, 0, 0, 0, 1, 2, 9];
    pol.extend(slot(0, Slot { dur: 100, cxtype: 0, cxtbl: 0xe5555555 }));
    assert_eq!(s[9].2, pol);
    // Report enable v205: bits 0-2, patch code (4), BT version (3).
    assert_eq!(s[10].2, [0, 5, 4, 0x1f, 0, 0, 0]);
    assert_eq!(cx.rpt_en_map(), 0x1f);
    // ROLE v101: 58 bytes, nothing linked.
    assert_eq!(s[11].2.len(), 58);
    assert_eq!(s[11].2[..2], [1, 56]);
    assert!(s[11].2[2..].iter().all(|b| *b == 0));
    assert_eq!((cx.report.last_action, cx.report.last_policy), (Some(Action::WlInit), Some(BTC_CXP_OFF_BT)));
    // Scoreboard: ACTIVE | ON | BTLOG, the toggle, firmware byte 0x81 cut to 7 bits.
    assert_eq!(cx.scbd(), 0x4003);
    assert_eq!(rig.chip.reg(0xac), 0x8100_4003);
    assert_eq!((cx.shared_antenna(), cx.ant_num(), cx.out_of_band()), (true, 2, true));
    assert_eq!((cx.report.h2c, cx.report.h2c_fail, cx.report.policy_unhandled), (12, 0, 0));
}

#[test]
fn init_cfg_registers() {
    let mut rig = rig();
    let r0 = rig.chip.rf_log.len();
    let mut cx = Coex::new(cfg());
    cx.init(Mode::Normal).unwrap();
    drain(&mut rig, &mut cx);
    // rtw89_mac_coex_init_v1: enable, BTG LNA1 gain select, RTK mode.
    let cfgv = rig.chip.reg(x::R_AX_BTC_CFG);
    assert_eq!(cfgv & (x::B_AX_BTC_EN | x::B_AX_BTG_LNA1_GAIN_SEL), x::B_AX_BTC_EN | x::B_AX_BTG_LNA1_GAIN_SEL);
    assert_eq!(cfgv & x::B_AX_BTC_MODE_MASK, x::MAC_AX_RTK_MODE << 24);
    let cca = rig.chip.reg(x::R_AX_CCA_CFG_0);
    assert_eq!(cca & (x::B_AX_BTCCA_EN | x::B_AX_BTCCA_BRK_TXOP_EN), x::B_AX_BTCCA_EN);
    // btc_set_wl_pri: TX response and beacon high.
    assert_eq!(rig.chip.reg(x::R_BTC_COEX_WL_REQ) & (x::B_BTC_RSP_ACK_HI | x::B_BTC_TX_BCN_HI),
        x::B_BTC_RSP_ACK_HI | x::B_BTC_TX_BCN_HI);
    assert_eq!(rig.chip.reg(x::R_AX_BT_BREAK_TABLE), x::BTC_BREAK_PARAM);
    assert_ne!(rig.chip.reg(x::R_AX_BT_CNT_CFG) & x::B_AX_BT_CNT_EN, 0);
    // The RF side: WL select 0 on both paths, then the TRX masks of a
    // shared antenna (SS group on A and B, TX group on A, 0x5ff each).
    let rf: Vec<(u8, u32, u32)> = rig.chip.rf_log[r0..].iter().filter(|e| !e.0).map(|e| (e.1, e.2 as u32, e.4)).collect();
    let mut want = vec![(0, x::RR_WLSEL, 0), (1, x::RR_WLSEL, 0)];
    for (path, group) in [(0u8, x::BTC_BT_SS_GROUP), (1, x::BTC_BT_SS_GROUP), (0, x::BTC_BT_TX_GROUP)] {
        want.extend([(path, 0xef, 0x20000), (path, 0x33, group), (path, 0x3f, 0x5ff), (path, 0xef, 0)]);
    }
    assert_eq!(rf[..14], want[..]);
}

#[test]
fn rfe_types_set_the_antennas() {
    for (rfe, num, ty, pos) in [(0u8, 2u8, 0u8, 2u8), (1, 2, 0, 2), (2, 3, 1, 0), (3, 2, 0, 2)] {
        let mut rig = rig();
        let cx = init(&mut rig, Config { rfe_type: rfe, ..cfg() });
        let s = sent(&mut rig);
        assert_eq!((s[0].2[2], s[0].2[3], s[0].2[6], s[0].2[8]), (ty, num, rfe, pos), "rfe {rfe}");
        assert_eq!(cx.ant_num(), num);
        // Dedicated antennas: the BT-idle policy is OFF_EQ0, not a TDMA.
        assert_eq!(cx.shared_antenna(), ty == 0);
    }
}

#[test]
fn report_enable_v4_is_one_command_per_bit() {
    let mut rig = rig();
    init(&mut rig, Config { version: Version::Rpt4, ..cfg() });
    let s = sent(&mut rig);
    let rpt: Vec<&Vec<u8>> = s.iter().filter(|c| c.0 == SET_REPORT_EN).map(|c| &c.2).collect();
    assert_eq!(rpt.len(), 14);
    for (i, p) in rpt.iter().enumerate() {
        let bit = (0x1f >> i) & 1;
        assert_eq!(**p, [vec![4], le32(i as u32).to_vec(), le32(bit).to_vec()].concat());
    }
}

/// A station on `band` / `ch`.
fn sta(band: Band, ch: u8) -> LinkInfo { LinkInfo::station(0, band, ch, Bw::B20, BTC_WL_MODE_HE) }

fn bt_on(rig: &mut Rig, cx: &mut Coex, scbd: u32) {
    cx.c2h(0x12, 2, &le32(scbd)).unwrap();
    drain(rig, cx);
}

#[test]
fn policy_by_state() {
    let mut rig = rig();
    let mut cx = init(&mut rig, cfg());
    sent(&mut rig);
    let pick = |cx: &Coex| (cx.report.last_action, cx.report.last_policy);
    // WL on right after init: nothing changed, no run (the RF-off / LPS rule).
    let runs = cx.report.runs;
    cx.radio_state(Radio::WlOn).unwrap();
    drain(&mut rig, &mut cx);
    assert_eq!(cx.report.runs, runs);
    // BT on (scoreboard C2H): BT re-enabled on 2.4 GHz; nothing linked.
    bt_on(&mut rig, &mut cx, 1 << 1 | 1 << 30);
    assert_eq!(pick(&cx), (Some(Action::WlNc), Some(BTC_CXP_OFF_BT)));
    assert_eq!((cx.bt.enable, cx.bt.reenable, cx.bt.rf_band_map), (true, 1, 1));
    // A 5 GHz scan: 5G, OFF_EQ0.
    cx.scan_start(Band::G5).unwrap();
    drain(&mut rig, &mut cx);
    assert_eq!(pick(&cx), (Some(Action::Wl5g), Some(BTC_CXP_OFF_EQ0)));
    cx.scan_finish().unwrap();
    drain(&mut rig, &mut cx);
    // A 2.4 GHz scan: BT idle, WL scanning, BT not: FIX_TD4010ISO_UL.
    cx.scan_start(Band::G2).unwrap();
    drain(&mut rig, &mut cx);
    assert_eq!(pick(&cx), (Some(Action::BtIdle), Some(BTC_CXP_FIX_TD4010ISO_UL)));
    assert_eq!(cx.state_map, BTC_WSCAN_BNOSCAN);
    assert_eq!(cx.tdma_now[0], 1, "TDMA fixed");
    cx.scan_finish().unwrap();
    drain(&mut rig, &mut cx);
    assert_eq!(pick(&cx), (Some(Action::WlNc), Some(BTC_CXP_OFF_BT)));
    // Joining on 2.4 GHz: linking, TD7010 (the scan band of the last scan
    // decides, as Linux keeps it).
    cx.role_info(sta(Band::G2, 6), RoleState::ConnStart).unwrap();
    drain(&mut rig, &mut cx);
    assert!(cx.act1_pending);
    assert_eq!(cx.state_map, BTC_WLINKING);
    assert_eq!(pick(&cx), (Some(Action::BtIdle), Some(BTC_CXP_FIX_TD7010)));
    // Connected: the run takes the link mode of the binding before it
    // (still none); the act1 work one period later sees the station on
    // 2.4 GHz, BT idle, WL idle: OFF_BWB1.
    cx.role_info(sta(Band::G2, 6), RoleState::ConnEnd).unwrap();
    drain(&mut rig, &mut cx);
    assert_eq!(cx.link_mode(), BTC_WLINK_STA);
    assert_eq!(pick(&cx), (Some(Action::WlNc), Some(BTC_CXP_OFF_BT)));
    cx.act1_work().unwrap();
    drain(&mut rig, &mut cx);
    assert!(!cx.act1_pending);
    assert_eq!(pick(&cx), (Some(Action::BtIdle), Some(BTC_CXP_OFF_BWB1)));
    assert_eq!(cx.tdma_now[0], 0);
    assert_eq!(cx.slot_now[CXST_OFF].cxtbl, CXTBL[8]);
    // An RF calibration: WL takes the antenna (OFF_WL2 on a shared one).
    cx.wl_rfk(rfk_phy_map(3, 0, Band::G2), true).unwrap();
    drain(&mut rig, &mut cx);
    assert!(cx.rfk_running());
    assert_eq!(pick(&cx), (Some(Action::WlRfk), Some(BTC_CXP_OFF_WL2)));
    cx.wl_rfk(rfk_phy_map(3, 0, Band::G2), false).unwrap();
    drain(&mut rig, &mut cx);
    assert_eq!(pick(&cx), (Some(Action::BtIdle), Some(BTC_CXP_OFF_BWB1)));
    // A BT profile: not driven by this slice, counted.
    cx.c2h(0x12, 1, &[0, 6, 0x41, 0, 0, 0, 0, 0]).unwrap();
    drain(&mut rig, &mut cx);
    assert!(cx.bt.connect && cx.bt.a2dp);
    assert_eq!(cx.report.last_action, Some(Action::BtProfile));
    assert!(cx.report.bt_profile_unhandled > 0);
    // Disconnect, a 5 GHz station: 5G.
    cx.c2h(0x12, 1, &[0, 6, 0x00, 0, 0, 0, 0, 0]).unwrap();
    cx.role_info(sta(Band::G2, 6), RoleState::DisConn).unwrap();
    drain(&mut rig, &mut cx);
    cx.role_info(sta(Band::G5, 36), RoleState::ConnEnd).unwrap();
    drain(&mut rig, &mut cx);
    assert_eq!(pick(&cx), (Some(Action::Wl5g), Some(BTC_CXP_OFF_EQ0)));
    // WL off: BT owns the antenna; WL on 5 GHz is out of BT's band: OFF_EQ0.
    assert!(cx.out_of_band());
    cx.radio_state(Radio::WlOff).unwrap();
    drain(&mut rig, &mut cx);
    assert_eq!(pick(&cx), (Some(Action::WlOff), Some(BTC_CXP_OFF_EQ0)));
    assert!(cx.rf_off());
    // Commands while off are refused once the "before" state is off too.
    let fails = cx.report.h2c_fail;
    cx.power_off().unwrap();
    drain(&mut rig, &mut cx);
    assert_eq!(cx.report.h2c_fail, fails, "no run: nothing changed");
    assert_eq!(cx.report.policy_unhandled, 0);
}

#[test]
fn policy_commands_carry_only_what_changed() {
    let mut rig = rig();
    let mut cx = init(&mut rig, cfg());
    bt_on(&mut rig, &mut cx, 1 << 1 | 1 << 30);
    cx.role_info(sta(Band::G2, 6), RoleState::ConnStart).unwrap();
    drain(&mut rig, &mut cx);
    cx.role_info(sta(Band::G2, 6), RoleState::ConnEnd).unwrap();
    drain(&mut rig, &mut cx);
    sent(&mut rig);
    cx.act1_work().unwrap();
    drain(&mut rig, &mut cx);
    let s = sent(&mut rig);
    // OFF_BT (the connect run) -> OFF_BWB1: the TDMA is the same, only
    // slot OFF goes, with table 8.
    let pol = s.iter().find(|c| c.0 == SET_CX_POLICY).unwrap();
    let mut want = vec![1, 2, 9];
    want.extend(slot(0, Slot { dur: 100, cxtype: SLOT_MIX, cxtbl: CXTBL[8] }));
    assert_eq!(pol.2, want);
    // The same policy again: nothing to send.
    let n = cx.report.h2c;
    cx.act1_work().unwrap();
    drain(&mut rig, &mut cx);
    assert!(!sent(&mut rig).iter().any(|c| c.0 == SET_CX_POLICY));
    assert!(cx.report.h2c >= n);
    // A radio notice forces the next policy whole (option bit 0, every slot).
    cx.radio_state(Radio::LpsWlOn).unwrap();
    drain(&mut rig, &mut cx);
    cx.radio_state(Radio::WlOn).unwrap();
    drain(&mut rig, &mut cx);
    let s = sent(&mut rig);
    let pol = s.iter().rev().find(|c| c.0 == SET_CX_POLICY).unwrap();
    assert_eq!(pol.2[3 + 7] & 1, 1);
    assert_eq!(pol.2.len(), 11 + 3 + 9 * CXST_MAX);
}

#[test]
fn bt_whql_holds_lps_off_before_the_policy() {
    let mut rig = rig();
    let mut cx = init(&mut rig, cfg());
    bt_on(&mut rig, &mut cx, 1 << 1 | 1 << 30);
    cx.role_info(sta(Band::G2, 6), RoleState::ConnEnd).unwrap();
    drain(&mut rig, &mut cx);
    cx.act1_work().unwrap();
    drain(&mut rig, &mut cx);
    assert!(!cx.out_of_band() && !cx.ctrl_lps());
    sent(&mut rig);
    // The WHQL test bit with WL in BT's band: BT controls LPS (the change
    // forces the policy); the policy command waits for the caller to leave
    // LPS.
    cx.c2h(0x12, 2, &le32(1 << 1 | 1 << 2 | 1 << 30)).unwrap();
    let mut order = Vec::new();
    loop {
        match cx.advance(&mut rig.chip, &mut rig.mem, &mut rig.link, rig.now).unwrap() {
            Step::More { wait_us } => rig.now += wait_us.max(1) as u64,
            Step::LeaveLps => { order.push(rig.chip.fwcmds.len() - rig.sent); cx.pass(); }
            Step::Done => break,
        }
    }
    let s = sent(&mut rig);
    let pol = s.iter().position(|c| c.0 == SET_CX_POLICY).unwrap();
    assert_eq!(order, [pol]);
    assert!(cx.ctrl_lps() && cx.bt.whql_test);
    assert_eq!(cx.report.last_action, Some(Action::BtWhql));
}

#[test]
fn c2h_events() {
    let mut rig = rig();
    let mut cx = init(&mut rig, cfg());
    let c0 = cx.report.c2h;
    // Another class: ignored; the second BT: counted only.
    cx.c2h(0x11, 1, &[0, 6, 1]).unwrap();
    cx.c2h(0x12, 0x81, &[0, 6, 1]).unwrap();
    assert_eq!(cx.report.c2h, c0 + 1);
    assert_eq!(cx.report.bt_info, 0);
    // BT info: only command 6 counts; the same bytes again are dropped.
    cx.c2h(0x12, 1, &[0, 5, 1, 0, 0, 0, 0, 0]).unwrap();
    assert!(!cx.bt.connect);
    cx.c2h(0x12, 1, &[0, 6, 0x05, 0, 0, 0, 0, 0]).unwrap();
    assert!(cx.bt.connect && cx.bt.inq_pag && !cx.bt.a2dp);
    assert_eq!(cx.bt.link_cnt, 0);
    let runs = cx.report.runs;
    drain(&mut rig, &mut cx);
    assert_eq!(cx.report.runs, runs + 1);
    cx.c2h(0x12, 1, &[0, 6, 0x05, 0, 0, 0, 0, 0]).unwrap();
    drain(&mut rig, &mut cx);
    assert_eq!(cx.report.runs, runs + 1, "unchanged BT info: no run");
    // The report TLVs are walked and counted; a short one is an error.
    cx.c2h(0x12, 0, &[1, 2, 0, 0xaa, 0xbb, 2, 1, 0, 0xcc]).unwrap();
    assert_eq!(cx.report.reports, 2);
    cx.c2h(0x12, 0, &[1, 9, 0, 0xaa]).unwrap();
    assert_eq!(cx.report.report_errors, 1);
    // BT scoreboard: LNA bits, connect, HI-LNA.
    cx.c2h(0x12, 2, &le32(1 << 1 | 1 << 8 | 1 << 10 | 1 << 13 | 1 << 16)).unwrap();
    assert_eq!((cx.bt.lna_constrain, cx.bt.hi_lna_rx, cx.bt.connect), (7, true, true));
    assert!(!cx.bt.run_patch_code);
    drain(&mut rig, &mut cx);
    assert_eq!(cx.report.bt_scbd, 1);
}

#[test]
fn rfk_phy_map_and_role_payload() {
    assert_eq!(rfk_phy_map(3, 0, Band::G2), 0x13);
    assert_eq!(rfk_phy_map(3, 0, Band::G5), 0x53);
    assert_eq!(rfk_phy_map(1, 1, Band::G6), 0xa1);
    let mut rig = rig();
    let mut cx = init(&mut rig, cfg());
    sent(&mut rig);
    cx.role_info(LinkInfo::station(0, Band::G5, 149, Bw::B80, BTC_WL_MODE_VHT), RoleState::ConnEnd).unwrap();
    drain(&mut rig, &mut cx);
    let s = sent(&mut rig);
    let p = &s.iter().find(|c| c.0 == SET_DRV_INFO && c.2[0] == 1).unwrap().2;
    // Station, 5 GHz (rf band 1), 80 MHz, channel 149; role map BIT(STATION);
    // the link mode changed.
    assert_eq!(p[..14], [1, 56, 0, BTC_WLINK_STA, 2, 0, 1 | 1 << 6, 2 << 1, RTW89_WIFI_ROLE_STATION, 149, 0, 0, 0, 0]);
    assert_eq!(p[54..], [0x10, 0, 0, 0]);
    // _action_common clears the change bit.
    assert_eq!(cx.role_payload()[54], 0);
}

#[test]
fn afh_channel_info_for_bt() {
    let mut rig = rig();
    let mut cx = init(&mut rig, cfg());
    bt_on(&mut rig, &mut cx, 1 << 1 | 1 << 30);
    sent(&mut rig);
    // A 2.4 GHz station on channel 6 at 20 MHz: AFH on, channel 6, the
    // 20 MHz width plus the guard (32).
    cx.role_info(sta(Band::G2, 6), RoleState::ConnEnd).unwrap();
    drain(&mut rig, &mut cx);
    let s = sent(&mut rig);
    let afh: Vec<&Vec<u8>> = s.iter().filter(|c| c.0 == SET_BT_WL_CH_INFO).map(|c| &c.2).collect();
    assert_eq!(afh, [&vec![1, 6, 32]]);
    // The link mode changed once: Linux keeps the flag, so every later run
    // sends it again.
    cx.act1_work().unwrap();
    drain(&mut rig, &mut cx);
    assert!(sent(&mut rig).iter().any(|c| c.0 == SET_BT_WL_CH_INFO));
}
