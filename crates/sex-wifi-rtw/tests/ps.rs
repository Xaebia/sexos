// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Power save (`ps`): the firmware features and the PS mode, the LPS
//! commands byte for byte, the RPWM request word, the low-power index
//! registers, and LPS / IPS runs on the simulated chip: the order of the
//! caller's requests, the RPWM / CPWM handshake with Linux's poll counts and
//! retries, the interrupt masks, the firmware commands through the
//! low-power index register, the leave acknowledgement in the C2H registers
//! and the hang counter, the leave check, and the IPS power-off writes
//! (rtw89 at 007722b8211f).
mod sim;
use sex_wifi_rtw::boot::FwChannel;
use sex_wifi_rtw::coex::{Notice, Radio};
use sex_wifi_rtw::h2c::Header;
use sex_wifi_rtw::link::Link;
use sex_wifi_rtw::pcie::{self, FwCmdRing, Layout};
use sex_wifi_rtw::power::{PowerOn, RTL8852C_PCIE};
use sex_wifi_rtw::ps::{self, Features, Op, Ps, PsMode, Request, Step};
use sex_wifi_rtw::ps_regs as p;
use sex_wifi_rtw::regs as r;
use sex_wifi_rtw::rfk::poll_tries;
use sex_wifi_rtw::seq::{Progress, Sequence, Step as SeqStep};
use sex_wifi_rtw::start_regs as sr;
use sim::{Memory, SimChip, BUS_BASE};

const REGION: u64 = 8 << 20;

fn words(b: &[u8]) -> Vec<u32> { b.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() }

// ---- pure parts ----

#[test]
fn firmware_features_and_ps_mode() {
    let old = Features::rtl8852c(0, 27, 33, 0);
    assert_eq!((old.no_deep_ps, old.ps_mode()), (true, PsMode::None));
    let f = Features::rtl8852c(0, 27, 56, 14);
    assert_eq!(f, Features { no_deep_ps: false, lps_dack_by_c2h_reg: false, beacon_tracking: false });
    assert_eq!(f.ps_mode(), PsMode::PwrGated);
    assert_eq!(Features::rtl8852c(0, 27, 128, 0), Features { no_deep_ps: false, lps_dack_by_c2h_reg: true, beacon_tracking: false });
    assert!(!Features::rtl8852c(0, 27, 129, 0).beacon_tracking);
    assert!(Features::rtl8852c(0, 27, 129, 1).beacon_tracking);
    // rtw89_mac_get_req_pwr_state; CLK_GATED and PWR_GATED go through the HCI.
    assert_eq!([PsMode::None, PsMode::RfOff, PsMode::ClkGated, PsMode::PwrGated].map(|m| (m.value(), m.req_pwr_state(), m.with_hci())),
        [(0, 0, false), (1, 3, false), (2, 5, true), (3, 6, true)]);
}

#[test]
fn lps_commands_byte_for_byte() {
    // Enter: LEGACY, last RPWM "PS"; MAC (1) / PS (2) / LPS_PARM (0), no acks.
    let e = ps::lps_parm_packet(3, p::RTW89_MAC_AX_PS_MODE_LEGACY, p::RTW89_LAST_RPWM_PS, false, 1);
    let (hd, len) = Header::decode(e[..8].try_into().unwrap());
    assert_eq!((hd.cat, hd.class, hd.func, hd.rec_ack, hd.done_ack, len), (1, 2, 0, false, false, 16));
    // MAC ID 7:0, PS mode 15:8, RLBM / smart PS / awake interval 1; word 1: last RPWM 15:8.
    assert_eq!(words(&e[8..]), [0x0111_0103, 0]);
    // Leave: ACTIVE, last RPWM 6, done ack asked unless the firmware answers in registers.
    let l = ps::lps_parm_packet(0, p::RTW89_MAC_AX_PS_MODE_ACTIVE, p::RTW89_LAST_RPWM_ACTIVE, false, 2);
    assert!(Header::decode(l[..8].try_into().unwrap()).0.done_ack);
    assert_eq!(words(&l[8..]), [0x0111_0000, 0x600]);
    let l = ps::lps_parm_packet(0, p::RTW89_MAC_AX_PS_MODE_ACTIVE, p::RTW89_LAST_RPWM_ACTIVE, true, 4);
    let (hd, _) = Header::decode(l[..8].try_into().unwrap());
    assert_eq!((hd.rec_ack, hd.done_ack), (true, false), "sequence 4 asks the receive ack");
    // Power level: MAC ID, clamp_t(u8, timeout, 4, 64), DTIM 7 in 31:28.
    let pl = ps::pwr_lvl_packet(2, 300, 5);
    let (hd, len) = Header::decode(pl[..8].try_into().unwrap());
    assert_eq!((hd.cat, hd.class, hd.func, hd.rec_ack, hd.done_ack, len), (1, 2, 7, false, false, 16));
    assert_eq!(words(&pl[8..]), [2 | 44 << 8 | 7 << 28, 0], "300 cut to a byte is 44");
    assert_eq!([2, 100, 321, 30].map(ps::bcn_to_val), [4, 64, 64, 30]);
}

#[test]
fn rpwm_request_word() {
    // The toggle flips; deep states ask no ack; the sequence number in 13:12.
    assert_eq!(ps::rpwm_request(0, 6, 0, false), 0x8006);
    assert_eq!(ps::rpwm_request(0x8006, 0, 1, false), 0x5000);
    assert_eq!(ps::rpwm_request(0x1234, 3, 2, false), 0xe003, "below CLK_GATED asks the ack");
    assert_eq!(ps::rpwm_request(0, 6, 2, true), 0x8106, "wake notification instead of a number");
    // read_poll_timeout_atomic reads (each failed round takes delay + 1 ns
    // off the budget): 15 ms in 10 / 150 us steps, 5 ms in 1 us, 50 ms in 1 ms.
    assert_eq!(poll_tries(ps::CPWM_ENTER_DELAY_US, ps::CPWM_TIMEOUT_US), 1501);
    assert_eq!(poll_tries(ps::CPWM_LEAVE_DELAY_US, ps::CPWM_TIMEOUT_US), 101);
    assert_eq!(poll_tries(1, ps::LEAVE_ACK_TIMEOUT_US), 4997);
    assert_eq!(poll_tries(ps::LEAVE_CHECK_POLL_US, ps::LEAVE_CHECK_TIMEOUT_US), 51);
}

#[test]
fn low_power_index_registers() {
    // rtw8852c_bd_idx_addr_low_power: ACH0-3, CH8, CH12; RXQ, RPQ.
    let tx: Vec<u32> = (0..13).map(|c| pcie::tx_idx_reg(c, true)).collect();
    assert_eq!(tx, [0x1b0, 0x1b4, 0x1b8, 0x1bc, 0, 0, 0, 0, 0x1c0, 0, 0, 0, 0x1c4]);
    assert_eq!([pcie::rx_idx_reg(0, true), pcie::rx_idx_reg(1, true)], [0x1c8, 0x1cc]);
    for c in 0..13 { assert_eq!(pcie::tx_idx_reg(c, false), pcie::TX_REGS[c].idx); }
    // Low-power interrupt masks: HS1/HS0 indications, halt C2H and WDT, no DMA, GPIO18.
    assert_eq!(ps::intr_masks(true), [0x0300_0000, 0x0060_0000, 0, 0x4]);
    assert_eq!(ps::intr_masks(false)[0], 0x2300_0000);
}

// ---- on the simulated chip ----

fn run_seq(chip: &mut SimChip, steps: &'static [SeqStep]) {
    let mut s = Sequence::new(steps);
    let mut now = 0;
    while let Progress::More { wait_us } = s.advance(chip, now).unwrap() { now += wait_us.max(1) as u64; }
}

struct Rig { chip: SimChip, mem: Memory, link: Link, now: u64 }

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
    Rig { chip, mem, link, now }
}

/// Runs the begun operation to its end; the requests made, in order, coex
/// notifications included.
fn drive_all(rig: &mut Rig, ps: &mut Ps) -> Vec<Request> {
    let mut reqs = Vec::new();
    for _ in 0..1_000_000 {
        match ps.advance(&mut rig.chip, &mut rig.mem, &mut rig.link, rig.now).unwrap() {
            Step::More { wait_us } => rig.now += wait_us.max(1) as u64,
            Step::Request(r) => { reqs.push(r); ps.pass(); }
            Step::Done => return reqs,
        }
    }
    panic!("never done");
}

fn run_all(rig: &mut Rig, ps: &mut Ps, op: Op) -> Vec<Request> {
    ps.begin(op).unwrap();
    drive_all(rig, ps)
}

/// The requests without the coex notifications.
fn run(rig: &mut Rig, ps: &mut Ps, op: Op) -> Vec<Request> {
    run_all(rig, ps, op).into_iter().filter(|r| !matches!(r, Request::Btc(_))).collect()
}

/// (class, func) of the firmware commands taken since `from`.
fn cmds(chip: &SimChip, from: usize) -> Vec<(u8, u8)> {
    chip.fwcmds[from..].iter().map(|(_, b)| { let h = Header::decode(b[..8].try_into().unwrap()).0; (h.class, h.func) }).collect()
}

fn writes_to(chip: &SimChip, from: usize, reg: u32) -> Vec<u32> {
    chip.writes[from..].iter().filter(|w| w.0 == reg).map(|w| w.1).collect()
}

const ENTER: Op = Op::EnterLps { mac_id: 0, bcn_timeout: 0, p2p_client: false };
const LEAVE: Op = Op::LeaveLps { mac_id: 0, station: true };

#[test]
fn lps_enter_and_leave_in_linux_order() {
    let mut rig = rig();
    let mut ps = Ps::new(Features::rtl8852c(0, 27, 56, 14), false, 1);
    let (f0, w0) = (rig.chip.fwcmds.len(), rig.chip.writes.len());
    let reqs = run(&mut rig, &mut ps, ENTER);
    assert_eq!(reqs, [Request::PauseTx, Request::SwitchTxRings { low_power: true }, Request::ResumeTx { poll_rx: false }]);
    assert_eq!(cmds(&rig.chip, f0), [(2, 0)], "LPS parameters only (no beacon tracking)");
    assert_eq!(rig.chip.ps.lps_parm, [[0x0111_0100, 0]]);
    // RPWM: PWR_GATED with the toggle and number 0 (3 + 1); answered through R_AX_LDM.
    assert_eq!(rig.chip.ps.rpwm, [0x8006]);
    assert_eq!((ps.rpwm_seq(), ps.cpwm_seq(), ps.report.cpwm_checks), (0, 3, 1));
    // Interrupts off, then the low-power masks in rtw89_pci_enable_intr_v1's order.
    let intr: Vec<(u32, u32)> = rig.chip.writes[w0..].iter()
        .filter(|w| ps::INTR_REGS.contains(&w.0)).map(|w| (w.0, w.1)).collect();
    assert_eq!(intr, [(sr::PCIE_HIMR00_V1, 0), (sr::PCIE_HIMR00_V1, 0x0300_0000), (sr::HIMR0, 0x0060_0000),
        (sr::HAXI_HIMR00, 0), (sr::HIMR1, 0x4)]);
    assert!(ps.leisure() && ps.low_power() && rig.link.ring.low_power && rig.link.rxq.ring.low_power);
    assert_eq!(ps.report.btc_radio_fw_ctrl, 1);

    // A command in low-power mode goes through R_AX_DRV_FW_HSK_5.
    let (f1, w1) = (rig.chip.fwcmds.len(), rig.chip.writes.len());
    let pk = ps::pwr_lvl_packet(0, 10, rig.link.seq);
    assert!(rig.link.send(&mut rig.chip, &mut rig.mem, rig.now, &pk).unwrap());
    assert_eq!(cmds(&rig.chip, f1), [(2, 7)]);
    assert_eq!(writes_to(&rig.chip, w1, p::R_AX_DRV_FW_HSK_5).len(), 1);
    assert!(writes_to(&rig.chip, w1, pcie::TX_REGS[pcie::CH12].idx).is_empty());

    // A second enter does nothing.
    assert!(run(&mut rig, &mut ps, ENTER).is_empty());

    let (f2, w2) = (rig.chip.fwcmds.len(), rig.chip.writes.len());
    let reqs = run(&mut rig, &mut ps, LEAVE);
    assert_eq!(reqs, [Request::PauseTx, Request::SwitchTxRings { low_power: false }, Request::ResumeTx { poll_rx: true },
        Request::DmReinit]);
    // ACTIVE: toggle back to 0, number 1, the ack bit; answered in R_AX_PCIE_CRPWM.
    assert_eq!(rig.chip.ps.rpwm[1], 0x5000);
    assert_eq!((ps.rpwm_seq(), ps.cpwm_seq()), (1, 0));
    assert_eq!(cmds(&rig.chip, f2), [(2, 0)]);
    assert_eq!(rig.chip.ps.lps_parm[1], [0x0111_0000, 0x600]);
    assert_eq!(writes_to(&rig.chip, w2, sr::HAXI_HIMR00), [ps::intr_masks(false)[2]]);
    assert!(!ps.leisure() && !ps.low_power() && !rig.link.ring.low_power);
    assert_eq!((ps.report.btc_radio_wl_on, ps.hang_cnt()), (1, 0));
    // And a second leave does nothing.
    assert!(run(&mut rig, &mut ps, LEAVE).is_empty());
}

#[test]
fn beacon_tracking_firmware_sends_the_power_level() {
    let mut rig = rig();
    let mut ps = Ps::new(Features::rtl8852c(0, 27, 129, 1), false, 1);
    let f0 = rig.chip.fwcmds.len();
    run(&mut rig, &mut ps, Op::EnterLps { mac_id: 0, bcn_timeout: 30, p2p_client: false });
    assert_eq!(cmds(&rig.chip, f0), [(2, 0), (2, 7)]);
    assert_eq!(words(&rig.chip.fwcmds[f0 + 1].1[8..]), [30 << 8 | 7 << 28, 0]);
}

#[test]
fn no_deep_ps_firmware_or_p2p_client_keeps_the_power_mode() {
    let mut rig = rig();
    let mut ps = Ps::new(Features::rtl8852c(0, 27, 33, 0), false, 1);
    assert!(run(&mut rig, &mut ps, ENTER).is_empty());
    assert!(rig.chip.ps.rpwm.is_empty() && ps.leisure() && !ps.low_power());
    assert_eq!(run(&mut rig, &mut ps, LEAVE), [Request::DmReinit]);
    let mut ps = Ps::new(Features::rtl8852c(0, 27, 56, 14), false, 1);
    assert!(run(&mut rig, &mut ps, Op::EnterLps { mac_id: 0, bcn_timeout: 0, p2p_client: true }).is_empty());
    assert!(!ps.low_power());
}

#[test]
fn leave_ps_mode_only_wakes_the_chip() {
    let mut rig = rig();
    let mut ps = Ps::new(Features::rtl8852c(0, 27, 56, 14), false, 1);
    run(&mut rig, &mut ps, ENTER);
    assert_eq!(run(&mut rig, &mut ps, Op::LeavePsMode).len(), 3);
    assert!(ps.leisure() && !ps.low_power());
    assert!(run(&mut rig, &mut ps, Op::LeavePsMode).is_empty());
    // The LPS leave then has no power change left to make.
    assert_eq!(run(&mut rig, &mut ps, LEAVE), [Request::DmReinit]);
    assert_eq!(rig.chip.ps.rpwm.len(), 2);
}

#[test]
fn unanswered_rpwm_is_tried_three_times_then_ser() {
    let mut rig = rig();
    rig.chip.ps.respond = false;
    let mut ps = Ps::new(Features::rtl8852c(0, 27, 56, 14), false, 1);
    let reqs = run(&mut rig, &mut ps, ENTER);
    assert_eq!(reqs, [Request::PauseTx, Request::SerAssert, Request::SwitchTxRings { low_power: true },
        Request::ResumeTx { poll_rx: false }]);
    // Three requests with numbers 0, 1, 2, each polled 1501 times.
    assert_eq!(rig.chip.ps.rpwm, [0x8006, 0x0006 | 1 << 12, 0x8006 | 2 << 12]);
    assert_eq!((ps.report.cpwm_checks, ps.report.cpwm_try_failures, ps.report.ser_asserts), (3 * 1501, 3, 1));
    assert!(ps.low_power(), "Linux goes on in low-power mode");
}

#[test]
fn cpwm_sequence_moves_on_a_matching_response() {
    // A leave answered with the right response number but a stale CPWM
    // number: every check moves the host's number on (as Linux does).
    let mut rig = rig();
    let mut ps = Ps::new(Features::rtl8852c(0, 27, 56, 14), false, 1);
    run(&mut rig, &mut ps, ENTER);
    rig.chip.ps.respond = false;
    rig.chip.regs.insert(p::R_AX_LDM, 0);
    rig.chip.regs.insert(p::R_AX_PCIE_CRPWM, 1 << 8 | 3 << 12);
    let mut seq = 3;
    assert!(!ps::check_cpwm(&mut rig.chip, 0, 1, &mut seq));
    assert_eq!(seq, 0);
    assert!(!ps::check_cpwm(&mut rig.chip, 0, 1, &mut seq));
    assert_eq!(seq, 1);
    rig.chip.regs.insert(p::R_AX_PCIE_CRPWM, 1 << 8 | 2 << 12);
    assert!(ps::check_cpwm(&mut rig.chip, 0, 1, &mut seq));
    assert!(!ps::check_cpwm(&mut rig.chip, 0, 2, &mut seq), "response number differs: no move");
    assert_eq!(seq, 2);
}

#[test]
fn leave_ack_in_the_c2h_registers_and_the_hang_counter() {
    let mut rig = rig();
    let mut ps = Ps::new(Features::rtl8852c(0, 27, 128, 0), false, 1);
    // The firmware answers MAC ID 0, return 0: the C2H counter moves on.
    rig.chip.ps.leave_ack = Some(0);
    run(&mut rig, &mut ps, ENTER);
    let f0 = rig.chip.fwcmds.len();
    assert_eq!(run(&mut rig, &mut ps, LEAVE), [Request::PauseTx, Request::SwitchTxRings { low_power: false },
        Request::ResumeTx { poll_rx: true }, Request::DmReinit]);
    let leave = Header::decode(rig.chip.fwcmds[f0].1[..8].try_into().unwrap()).0;
    assert!(!leave.done_ack, "the answer comes in the registers instead");
    use sex_wifi_rtw::phycap::{C2H_COUNTER_MASK, COUNTER_REG};
    let byte = (rig.chip.reg(COUNTER_REG & !3) >> ((COUNTER_REG & 3) * 8)) as u8;
    assert_eq!((ps.c2h_counter(), (byte & C2H_COUNTER_MASK) >> C2H_COUNTER_MASK.trailing_zeros()), (2, 2));
    assert_eq!(rig.chip.reg(h_ctrl()) & 0xff, 0, "ready byte cleared");
    // A return code: a mismatch, the hang counter at 1.
    rig.chip.ps.leave_ack = Some(1);
    run(&mut rig, &mut ps, ENTER);
    run(&mut rig, &mut ps, LEAVE);
    assert_eq!((ps.report.leave_ack_mismatches, ps.hang_cnt()), (1, 0), "the leave check clears it again");
    // No answer at all: 4997 reads of the ready byte, 1 us apart; the leave
    // check (passing) clears the counter, so no SER.
    rig.chip.ps.leave_ack = None;
    let polls0 = rig.now;
    run(&mut rig, &mut ps, ENTER);
    run(&mut rig, &mut ps, LEAVE);
    assert_eq!(ps.report.leave_ack_timeouts, 1);
    assert!(rig.now - polls0 >= 4996);
    assert_eq!(ps.report.ser_asserts, 0);
}

fn h_ctrl() -> u32 { sex_wifi_rtw::hostif_regs::R_AX_C2HREG_CTRL_V1 }

#[test]
fn leave_check_polls_the_power_bits_and_counts_hangs() {
    let mut rig = rig();
    let mut ps = Ps::new(Features::rtl8852c(0, 27, 128, 0), false, 1);
    rig.chip.ps.leave_ack = None;
    // MAC ID 0's bits 3:1 never clear: 51 reads, 1 ms apart.
    rig.chip.busy.insert(p::R_AX_PPWRBIT_SETTING, 0xE);
    let mut reqs = Vec::new();
    for _ in 0..3 {
        run(&mut rig, &mut ps, ENTER);
        reqs = run(&mut rig, &mut ps, LEAVE);
    }
    // Each leave: the ack timeout and the check timeout count; the third
    // leave's ack failure reaches RTW89_PS_HANG_MAX_CNT.
    assert_eq!(ps.report.leave_check_timeouts, 3);
    assert_eq!(reqs[4..], [Request::SerAssert, Request::SerAssert]);
    assert!(ps.hang_cnt() >= 3);
    // MAC ID 1 looks at bits 7:5: clear here.
    let mut ps = Ps::new(Features::rtl8852c(0, 27, 56, 14), false, 1);
    run(&mut rig, &mut ps, Op::EnterLps { mac_id: 1, bcn_timeout: 0, p2p_client: false });
    run(&mut rig, &mut ps, Op::LeaveLps { mac_id: 1, station: true });
    assert_eq!((ps.report.leave_check_timeouts, ps.hang_cnt()), (0, 0));
}

#[test]
fn ips_powers_off_and_leaving_asks_for_the_start() {
    let mut rig = rig();
    let mut ps = Ps::new(Features::rtl8852c(0, 27, 56, 14), true, 1);
    rig.chip.regs.insert(p::R_AX_HCI_OPT_CTRL, p::BIT_WAKE_CTRL);
    rig.chip.xtal[0x90] = 0xff;
    rig.chip.xtal[0x80] = 0x1;
    let w0 = rig.chip.writes.len();
    let reqs = run(&mut rig, &mut ps, Op::EnterIps { vif: true });
    assert_eq!(reqs, [Request::VifDeinit, Request::StopCore, Request::FlushTx, Request::ResetRings]);
    assert!(ps.inactive() && !ps.power_on());
    assert_eq!((ps.report.btc_radio_wl_off, ps.report.btc_poweroff), (1, 1));
    // core_stop's order: interrupts off, PCIe wake off, LTR idle, DMA off,
    // indexes cleared, the power-off function, the scoreboard.
    let order: Vec<u32> = rig.chip.writes[w0..].iter().map(|w| w.0)
        .filter(|o| [sr::PCIE_HIMR00_V1, p::R_AX_HCI_OPT_CTRL, p::R_AX_LTR_DEC_CTRL, p::R_AX_HAXI_INIT_CFG1,
            p::R_AX_RXBD_RWPTR_CLR_V1, p::R_AX_WLLPS_CTRL, p::R_AX_SCOREBOARD + 3].contains(o)).collect();
    assert_eq!(order, [sr::PCIE_HIMR00_V1, p::R_AX_HCI_OPT_CTRL, p::R_AX_LTR_DEC_CTRL, p::R_AX_HAXI_INIT_CFG1,
        p::R_AX_HAXI_INIT_CFG1, p::R_AX_RXBD_RWPTR_CLR_V1, p::R_AX_WLLPS_CTRL, p::R_AX_SCOREBOARD + 3]);
    assert_eq!(rig.chip.reg(p::R_AX_HCI_OPT_CTRL) & p::BIT_WAKE_CTRL, 0);
    // LTR: no enables, driver index "idle" with the request bit, 500 us spacing.
    assert_eq!(rig.chip.reg(p::R_AX_LTR_DEC_CTRL), 3 << 5 | 1 << 7 | 2);
    let cfg = rig.chip.reg(p::R_AX_HAXI_INIT_CFG1);
    assert_eq!(cfg & (p::B_AX_STOP_AXI_MST | p::B_AX_TXHCI_EN_V1 | p::B_AX_RXHCI_EN_V1), p::B_AX_STOP_AXI_MST);
    assert_eq!(writes_to(&rig.chip, w0, p::R_AX_TXBD_RWPTR_CLR1).last().map(|v| v & 0x7ff), Some(0x7ff));
    // The analog side: RFC2RF and SRAM2RFC set, the rest of ANAPAR_WL down; RF00 off.
    assert_eq!((rig.chip.xtal[0x90], rig.chip.xtal[0x80]), (0x90, 0));
    let pw = rig.chip.reg(p::R_AX_SYS_PW_CTRL);
    assert_eq!(pw & (p::B_AX_EN_WLON | p::B_AX_APFM_SWLPS | p::B_AX_XTAL_OFF_A_DIE | p::B_AX_APFM_OFFMAC),
        p::B_AX_EN_WLON | p::B_AX_APFM_SWLPS);
    assert_eq!(rig.chip.reg(p::R_AX_WLLPS_CTRL), p::SW_LPS_OPTION);
    assert_eq!(rig.chip.reg(p::R_AX_SPS_DIG_ON_CTRL0) & p::B_AX_REG_ZCDC_H_MASK, 3 << 17);
    assert_eq!(rig.chip.reg(p::R_AX_SCOREBOARD) >> 24, 0x80);
    // Entering again while off: only the flag.
    assert!(run(&mut rig, &mut ps, Op::EnterIps { vif: true }).is_empty());

    let reqs = run(&mut rig, &mut ps, Op::LeaveIps { vif: true });
    assert_eq!(reqs, [Request::CoreStart, Request::SetChannel, Request::VifInit]);
    assert!(!ps.inactive() && ps.power_on());
    assert_eq!((ps.rpwm_seq(), ps.cpwm_seq(), ps.c2h_counter()), (3, 3, 0), "as the firmware download leaves them");
    assert!(run(&mut rig, &mut ps, Op::LeaveIps { vif: true }).is_empty());
}

#[test]
fn ips_from_low_power_leaves_the_power_mode_first() {
    let mut rig = rig();
    let mut ps = Ps::new(Features::rtl8852c(0, 27, 56, 14), false, 1);
    run(&mut rig, &mut ps, ENTER);
    let reqs = run(&mut rig, &mut ps, Op::EnterIps { vif: false });
    assert_eq!(reqs, [Request::StopCore, Request::FlushTx, Request::PauseTx, Request::SwitchTxRings { low_power: false },
        Request::ResumeTx { poll_rx: true }, Request::ResetRings]);
    assert_eq!(rig.chip.ps.rpwm.len(), 2);
    assert!(!ps.low_power() && !ps.power_on());
}

#[test]
fn ips_power_off_failure_keeps_the_flags_and_resets_the_rings() {
    // An XTAL SI write nobody answers: rtw89_mac_power_switch returns at
    // once, rtw89_core_stop goes on with the ring reset.
    let mut rig = rig();
    rig.chip.xtal_reads = None;
    let mut ps = Ps::new(Features::rtl8852c(0, 27, 56, 14), false, 1);
    let reqs = run(&mut rig, &mut ps, Op::EnterIps { vif: false });
    assert_eq!(reqs, [Request::StopCore, Request::FlushTx, Request::ResetRings]);
    assert_eq!(ps.report.power_off_failed.map(|e| e.name), Some("xtal rfc2rf"));
    assert!(ps.power_on() && ps.inactive());
}

#[test]
fn coex_notifications_where_linux_makes_them() {
    // __rtw89_enter_lps_link: FW_CTRL before the LPS parameters;
    // __rtw89_leave_lps: WL_ON after the leave; rtw89_core_stop: WL_OFF
    // before the stop, POWEROFF after it.
    let mut rig = rig();
    let mut ps = Ps::new(Features::rtl8852c(0, 27, 56, 14), true, 1);
    let f0 = rig.chip.fwcmds.len();
    let reqs = run_all(&mut rig, &mut ps, ENTER);
    assert_eq!(reqs[0], Request::Btc(Notice::Radio(Radio::FwCtrl)));
    assert_eq!(cmds(&rig.chip, f0), [(2, 0)]);
    let reqs = run_all(&mut rig, &mut ps, LEAVE);
    assert_eq!(reqs.iter().filter(|r| matches!(r, Request::Btc(_))).count(), 1);
    let btc = reqs.iter().position(|r| *r == Request::Btc(Notice::Radio(Radio::WlOn))).unwrap();
    assert!(btc > reqs.iter().position(|r| matches!(r, Request::ResumeTx { .. })).unwrap());
    let reqs = run_all(&mut rig, &mut ps, Op::EnterIps { vif: true });
    assert_eq!(reqs[..4], [Request::VifDeinit, Request::Btc(Notice::Radio(Radio::WlOff)), Request::StopCore,
        Request::Btc(Notice::PowerOff)]);
    assert_eq!((ps.report.btc_radio_fw_ctrl, ps.report.btc_radio_wl_on, ps.report.btc_radio_wl_off, ps.report.btc_poweroff),
        (1, 1, 1, 1));
}
