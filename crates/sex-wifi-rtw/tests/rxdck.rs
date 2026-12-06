// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! `rtw8852c_rx_dck_track`'s re-run (`rxdck::RxDckTrack`) on the simulated
//! chip: the TX scheduler stopped, the RF channel of both paths moved to
//! the calibration channel, `_rx_dck` with 20 tries, the channel back and
//! the scheduler enables restored, in Linux's order.
mod sim;
use sex_wifi_rtw::chan::Band;
use sex_wifi_rtw::channel_regs as c;
use sex_wifi_rtw::rfk::{Rfk, RfkStep};
use sex_wifi_rtw::rxdck::{self, RxDckTrack};
use sex_wifi_rtw::phy::RfPath;
use sex_wifi_rtw::rf::direct_reg;
use sim::SimChip;

#[test]
fn rx_dck_track_moves_the_channel_calibrates_and_restores() {
    let mut chip = SimChip::new();
    chip.rfk_ready();
    // CMAC on, the scheduler enables as the driver left them.
    chip.regs.insert(sex_wifi_rtw::hostif_regs::R_AX_CMAC_FUNC_EN, sex_wifi_rtw::hostif_regs::B_AX_CMAC_EN);
    chip.regs.insert(c::R_AX_CTN_DRV_TXEN, 0x3ffff);
    // Both paths on channel 36 (5 GHz).
    for p in 0..2 { chip.rf[p][0x18] = 36 | 0x100; }
    let dck = sex_wifi_rtw::track::rx_dck_channel(Band::G5, 36);
    assert_eq!(dck, 100);
    let mut t = RxDckTrack::new(Band::G5, 36, dck, [0x22, 0x30], Rfk::new([0; 2]).state);
    let mut now = 0u64;
    let mut saw_stopped = false;
    for _ in 0..1_000_000 {
        match t.advance(&mut chip, now) {
            RfkStep::More { wait_us } => {
                if chip.reg(c::R_AX_CTN_DRV_TXEN) & c::B_AX_CTN_TXEN_ALL_MASK_V1 == 0 { saw_stopped = true; }
                now += wait_us as u64;
            }
            RfkStep::Done => break,
        }
    }
    assert!(t.done());
    assert!(saw_stopped, "the scheduler is stopped while the channel is moved");
    assert_eq!(chip.reg(c::R_AX_CTN_DRV_TXEN), 0x3ffff, "and restored after");
    // RR_CFGCH, DAV half (SWSI): A, B to 100, then A, B back to 36, each
    // twice (Linux's loop over the paths calls `_ctrl_ch`, which sets both).
    let cfg: Vec<(u8, u32)> = chip.rf_log.iter().filter(|x| !x.0 && x.2 == 0x18).map(|x| (x.1, x.4 & c::RR_CFGCH_CH)).collect();
    assert_eq!(cfg, [(0, 100), (1, 100), (0, 100), (1, 100), (0, 36), (1, 36), (0, 36), (1, 36)]);
    // The DDV half (address bit 16) goes through each path's direct window.
    for p in [RfPath::A, RfPath::B] {
        assert_eq!(chip.reg(direct_reg(p, 0x18)) & c::RR_CFGCH_CH, 36);
    }
    let (b1, b0) = rxdck::cfgch_band(Band::G5);
    let last = chip.rf[1][0x18];
    assert_eq!((last & c::RR_CFGCH_CH, (last & c::RR_CFGCH_BAND1) >> c::RR_CFGCH_BAND1.trailing_zeros(),
        (last & c::RR_CFGCH_BAND0) >> c::RR_CFGCH_BAND0.trailing_zeros()), (36, b1, b0));
    assert_eq!(t.state.rx_dck_thermal, [0x22, 0x30]);
    assert!(rxdck::ctrl_ch_valid(Band::G5, 149) && !rxdck::ctrl_ch_valid(Band::G5, 70) && !rxdck::ctrl_ch_valid(Band::G6, 2));
}
