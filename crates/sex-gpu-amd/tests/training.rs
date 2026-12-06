// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Slice A5c: DisplayPort 8b/10b link training against a simulated DPCD sink,
//! with DC's caps parsing, eDP ILR link choice, retry counts and waits.
mod common;
use common::*;
use sex_gpu_amd::training::{self, rate, Hw, Lane, LinkSettings, Outcome, Pattern};
use sex_gpu_amd::{modeset::Aux, Error};

/// The source side: what the link encoder was told, plus the sink.
struct Src { sink: Sink, dcn: Dcn, patterns: Vec<Pattern>, lanes: Vec<[Lane; 4]>, video: u32, delays: Vec<u32> }
impl Src {
    fn new(b: Behaviour) -> Src { Src { sink: Sink::edp(b), dcn: Dcn::new(), patterns: vec![], lanes: vec![], video: 0, delays: vec![] } }
}
impl Hw for Src {
    fn dpcd_read(&mut self, addr: u32, buf: &mut [u8]) -> Result<(), Error> { self.sink.read(&mut self.dcn, addr, buf) }
    fn dpcd_write(&mut self, addr: u32, data: &[u8]) -> Result<(), Error> { self.sink.write(&mut self.dcn, addr, data) }
    fn delay_us(&mut self, us: u32) { self.delays.push(us); }
    fn set_pattern(&mut self, p: Pattern) -> Result<(), Error> { self.patterns.push(p); Ok(()) }
    fn set_lanes(&mut self, _l: &LinkSettings, lanes: &[Lane; 4]) -> Result<(), Error> { self.lanes.push(*lanes); Ok(()) }
    fn set_video(&mut self) -> Result<(), Error> { self.video += 1; Ok(()) }
}

/// 2560x1600 at 165 Hz, 8 bpc: 738.71 MHz x 24 bits.
const REQ_KBPS: u32 = 738_710 * 24;

#[test]
fn caps_and_ilr_table() {
    let mut s = Src::new(Behaviour::Cooperative);
    let c = training::read_caps(&mut s, true).unwrap();
    assert_eq!((c.rev, c.max_rate, c.max_lanes, c.tps3, c.tps4, c.panel_mode_edp, c.edp_rev), (0x14, rate::HBR3, 4, true, false, true, 3));
    assert_eq!(&c.ilr[..c.ilr_count as usize], &[rate::RBR, rate::HBR, rate::HBR2, rate::RATE_8, rate::HBR3]);
}

#[test]
fn edp_link_choice_takes_the_smallest_ilr_link() {
    let mut s = Src::new(Behaviour::Cooperative);
    let c = training::read_caps(&mut s, true).unwrap();
    assert_eq!(REQ_KBPS, 17_729_040);
    // HBR2 x4 carries 17 280 000 kbps: too little. 6.75 Gbps x4 carries 21 600 000.
    let l = training::decide_edp(&c, REQ_KBPS).unwrap();
    assert_eq!(l, LinkSettings { rate: rate::RATE_8, lanes: 4, spread: 0x10, rate_set: Some(3) });
    assert_eq!(l.bandwidth_kbps(), 21_600_000);
    // 1080p60 fits RBR x4 (lanes grow before the rate does).
    assert_eq!(training::decide_edp(&c, 148_500 * 24).unwrap(), LinkSettings { rate: rate::RBR, lanes: 4, spread: 0x10, rate_set: Some(0) });
    // Without a table: the verified caps; past every table rate: nothing.
    let mut no_ilr = c;
    no_ilr.ilr_count = 0;
    assert_eq!(training::decide_edp(&no_ilr, REQ_KBPS).unwrap().rate, rate::HBR3);
    assert_eq!(training::decide_edp(&c, 30_000_000), None);
}

fn link() -> LinkSettings { LinkSettings { rate: rate::RATE_8, lanes: 4, spread: 0x10, rate_set: Some(3) } }

#[test]
fn trains_a_cooperative_sink() {
    let mut s = Src::new(Behaviour::Cooperative);
    let c = training::read_caps(&mut s, true).unwrap();
    s.sink.writes.clear();
    assert_eq!(training::train(&mut s, &c, link(), true), Outcome::Success);
    // dp_perform_link_training's DPCD sequence: exit training, 8b/10b, spread,
    // lanes with enhanced framing, ILR (0x100 cleared first for eDP <= 1.4b),
    // TPS1 burst, EQ (TPS3) burst, exit training.
    let w: Vec<(u32, Vec<u8>)> = s.sink.writes.clone();
    assert_eq!(w[0], (0x102, vec![0]));
    assert_eq!(w[1], (0x108, vec![1]));
    assert_eq!(w[2], (0x107, vec![0x10]));
    assert_eq!(w[3], (0x101, vec![0x84]));
    assert_eq!(w[4], (0x100, vec![0]));
    assert_eq!(w[5], (0x115, vec![3]));
    assert_eq!(w[6], (0x102, vec![0x21, 0, 0, 0, 0]));
    assert_eq!(w[7], (0x102, vec![0x23, 0, 0, 0, 0]));
    assert_eq!(w[8], (0x102, vec![0]));
    assert_eq!(s.patterns, vec![Pattern::Tps1, Pattern::Tps3]);
    assert_eq!(s.video, 1);
    // TRAINING_AUX_RD_INTERVAL 0: 100 us after CR, 400 us after EQ.
    assert_eq!(s.delays, vec![100, 400]);
}

#[test]
fn raises_swing_when_the_sink_asks() {
    let mut s = Src::new(Behaviour::WantsSwing(2));
    let c = training::read_caps(&mut s, true).unwrap();
    assert_eq!(training::train(&mut s, &c, link(), true), Outcome::Success);
    // First drive at swing 0, then the requested level 2 on every lane; the
    // lane set written to the sink says the same.
    assert_eq!(s.lanes[0][0].swing, 0);
    assert!(s.lanes[1].iter().all(|l| l.swing == 2 && l.pre_emphasis == 0));
    assert!(s.sink.written(0x103).iter().any(|v| v.len() == 4 && v.iter().all(|&b| b == 2)));
    assert_eq!(s.delays.iter().filter(|&&d| d == 100).count(), 2);
}

#[test]
fn fails_cleanly_on_a_dead_sink() {
    let mut s = Src::new(Behaviour::Dead);
    let c = training::read_caps(&mut s, true).unwrap();
    let r = training::train(&mut s, &c, link(), true);
    assert_eq!(r, Outcome::CrFailLane0);
    assert_eq!(r.name(), "clock_recovery_lane0");
    // The sink asks for nothing new, so DC tries the same swing five times.
    assert_eq!(s.lanes.len(), 5);
    assert_eq!(s.patterns, vec![Pattern::Tps1]);
    // Training is left (0x102 = 0) and video is not switched on.
    assert_eq!(s.sink.writes.last().unwrap(), &(0x102, vec![0]));
    assert_eq!(s.video, 0);
}

#[test]
fn lane_bytes_for_the_table_and_the_sink() {
    let l = Lane { swing: 3, pre_emphasis: 0, post_cursor2: 1 };
    // dplaneset: VS | PE << 3 | PC2 << 6 at HBR2 only; DPCD adds MAX_SWING_REACHED.
    assert_eq!(l.table(rate::HBR2), 3 | 1 << 6);
    assert_eq!(l.table(rate::HBR3), 3);
    assert_eq!(l.dpcd(), 3 | 4);
    assert_eq!(Lane { swing: 0, pre_emphasis: 3, post_cursor2: 0 }.dpcd(), 3 << 3 | 0x20);
}
