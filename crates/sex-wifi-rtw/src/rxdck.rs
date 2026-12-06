// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The RX DC calibration the 2 s track work re-runs when the temperature
//! moved (`track::Request::RxDck`), as `rtw8852c_rx_dck_track` does after its
//! thermal check: the TX scheduler stopped (`rtw89_chip_stop_sch_tx`, all
//! queues), the RF channel of both paths moved to the calibration channel
//! (`_ctrl_ch` -> `_ch_setting`, DAV and DDV halves), `_rx_dck` with 20 tries
//! per path, the RF channel back, the scheduler resumed. Linux tells coex
//! around it (`rtw89_btc_ntfy_wl_rfk(.., BTC_WRFKT_RXDCK, START / STOP)`);
//! the caller does that (`coex::Coex::wl_rfk`) before `new` and after `Done`.
//!
//! rtw89 at 007722b8211f: rtw8852c_rfk.c `rtw8852c_rx_dck_track`, `_ctrl_ch`,
//! `_ch_setting`, `_rx_dck`; mac.c `rtw89_mac_stop_sch_tx_v1`,
//! `rtw89_mac_resume_sch_tx_v1`.

use crate::chan::Band;
use crate::channel_regs as c;
use crate::phy::RfPath;
use crate::prog::{Act, Prog, Run};
use crate::rfk::{self, Rfk, RfkStep};
use crate::Mmio;

/// `_rx_dck(.., retry_limit)` in `rtw8852c_rx_dck_track`.
pub const TRACK_RETRY_LIMIT: u8 = 20;
/// `_ch_setting`'s `fsleep(100)`.
const CH_SETTLE_US: u32 = 100;
/// `_ch_setting`'s two halves: DAV (0x18) and DDV (0x10018).
const CFGCH_DAV: u32 = c::RR_CFGCH;
const CFGCH_DDV: u32 = 0x10000 | c::RR_CFGCH;
const RFREG_MASK: u32 = 0xfffff;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// The scheduler enables read and cleared.
    Stop,
    /// `_ctrl_ch` to the calibration channel: RR_CFGCH of a path / half read.
    ToDck(u8),
    Cal,
    /// `_ctrl_ch` back to the operating channel.
    Back(u8),
    Resume,
    Done,
}

/// `_ctrl_ch`'s check: a central channel the band has (others are left).
pub const fn ctrl_ch_valid(band: Band, ch: u8) -> bool {
    match band {
        Band::G6 => !(ch > 253 || ch == 2),
        _ => !((ch > 14 && ch < 36) || (ch > 64 && ch < 100) || (ch > 144 && ch < 149) || ch > 177),
    }
}

/// `_ch_setting`'s bits for a band: (RR_CFGCH_BAND1, RR_CFGCH_BAND0).
pub const fn cfgch_band(band: Band) -> (u32, u32) {
    match band {
        Band::G2 => (c::CFGCH_BAND1_2G, c::CFGCH_BAND0_2G),
        Band::G5 => (c::CFGCH_BAND1_5G, c::CFGCH_BAND0_5G),
        Band::G6 => (c::CFGCH_BAND1_6G, c::CFGCH_BAND0_6G),
    }
}

const fn put(mask: u32, value: u32) -> u32 { (value << mask.trailing_zeros()) & mask }

/// One re-run, from the stop of the scheduler to its resume.
pub struct RxDckTrack {
    phase: Phase,
    prog: Prog,
    band: Band,
    dck_ch: u8,
    op_ch: u8,
    tx_en: u32,
    rfk: Rfk,
    /// The calibration left this (`rfk::State`, `rx_dck_thermal` updated).
    pub state: rfk::State,
}

impl RxDckTrack {
    /// `band` / `op_ch`: the operating channel (`chan->band_type`,
    /// `chan->channel`); `dck_ch` from `track::rx_dck_channel`;
    /// `avg_thermal` the running averages (`track::Track::avg_thermal`);
    /// `state` what the last calibrations left (`ChannelState::rfk`).
    pub fn new(band: Band, op_ch: u8, dck_ch: u8, avg_thermal: [u8; 2], state: rfk::State) -> Self {
        let mut me = Self { phase: Phase::Stop, prog: Prog::new(), band, dck_ch, op_ch, tx_en: 0,
            rfk: Rfk::rx_dck_retry(avg_thermal, state, TRACK_RETRY_LIMIT), state };
        // rtw89_mac_stop_sch_tx_v1(PHY 0, SEL_ALL).
        me.prog.push(Act::MacRead(c::R_AX_CTN_DRV_TXEN));
        me.prog.push(Act::CmacGuard(1));
        me.prog.push(Act::Mac(c::R_AX_CTN_DRV_TXEN, c::B_AX_CTN_TXEN_ALL_MASK_V1, 0));
        me
    }

    pub fn done(&self) -> bool { self.phase == Phase::Done }

    /// `_ch_setting(path, ch, band, is_dav)` for step `i`: path `(i / 2) % 2`,
    /// DAV for even `i`; RR_CFGCH read whole, then rewritten.
    fn ch_setting(&mut self, i: u8, ch: u8) {
        let path = if (i / 2).is_multiple_of(2) { RfPath::A } else { RfPath::B };
        let addr = if i.is_multiple_of(2) { CFGCH_DAV } else { CFGCH_DDV };
        let (b1, b0) = cfgch_band(self.band);
        self.prog.push(Act::RfRead(path, addr, RFREG_MASK));
        self.prog.push(Act::RfKept { path, addr, mask: RFREG_MASK, idx: 0,
            clear: c::RR_CFGCH_BAND1 | c::RR_CFGCH_BAND0 | c::RR_CFGCH_CH,
            set: put(c::RR_CFGCH_CH, ch as u32) | put(c::RR_CFGCH_BAND1, b1) | put(c::RR_CFGCH_BAND0, b0) });
        self.prog.push(Act::Sleep(CH_SETTLE_US));
    }

    /// `_ch_setting` step `i` of the two `_ctrl_ch` calls Linux makes (its
    /// loop over the paths calls `_ctrl_ch`, which sets both paths): A DAV,
    /// A DDV, B DAV, B DDV, twice. False past the last step, or for a channel
    /// `_ctrl_ch` leaves alone.
    fn ctrl_ch(&mut self, i: u8, ch: u8) -> bool {
        if i >= 8 || !ctrl_ch_valid(self.band, ch) { return false; }
        self.ch_setting(i, ch);
        true
    }

    /// Runs until the next wait.
    pub fn advance(&mut self, m: &mut impl Mmio, now_us: u64) -> RfkStep {
        loop {
            if !matches!(self.phase, Phase::Cal | Phase::Done) {
                if let Run::Wait(us) = self.prog.run(m, now_us) { return RfkStep::More { wait_us: us }; }
            }
            let next = match self.phase {
                Phase::Done => return RfkStep::Done,
                Phase::Stop => {
                    self.tx_en = self.prog.kept(0);
                    self.prog.clear();
                    if self.ctrl_ch(0, self.dck_ch) { Phase::ToDck(0) } else { Phase::Cal }
                }
                Phase::ToDck(i) => {
                    self.prog.clear();
                    if self.ctrl_ch(i + 1, self.dck_ch) { Phase::ToDck(i + 1) } else { Phase::Cal }
                }
                Phase::Cal => match self.rfk.advance(m, now_us) {
                    RfkStep::More { wait_us } => return RfkStep::More { wait_us },
                    RfkStep::Done => {
                        self.state = self.rfk.state;
                        self.prog.clear();
                        if self.ctrl_ch(0, self.op_ch) { Phase::Back(0) } else { self.resume() }
                    }
                },
                Phase::Back(i) => {
                    self.prog.clear();
                    if self.ctrl_ch(i + 1, self.op_ch) { Phase::Back(i + 1) } else { self.resume() }
                }
                Phase::Resume => Phase::Done,
            };
            self.phase = next;
        }
    }

    /// rtw89_mac_resume_sch_tx_v1.
    fn resume(&mut self) -> Phase {
        self.prog.clear();
        self.prog.push(Act::CmacGuard(1));
        self.prog.push(Act::Mac(c::R_AX_CTN_DRV_TXEN, c::B_AX_CTN_TXEN_ALL_MASK_V1, self.tx_en));
        Phase::Resume
    }
}
