// SPDX-License-Identifier: GPL-3.0-only
//! Two sound cards side by side: a laptop's own sound (speakers, headphone jack and
//! microphones; on the ASUS TUF A14 the ACP 7.0 and its RT721, `crate::acp`) and its
//! GPU's HDMI/DisplayPort audio (the Radeon's HD Audio function, `1002:1640`, with an
//! AMD display codec). Bell mixes once and plays to one of them at a time.
//!
//! Outputs, as the mixer shows them: the laptop's two (bit 0 speakers, bit 1
//! headphones), then every monitor output of the display card (bit 2 + k). The
//! person picks one; AUTO lets Bell choose, by priority: headphones while plugged in,
//! else a monitor whose ELD is valid, else the speakers.
//!
//! Hotplug: a monitor coming or going shows on its pin's sense (presence and ELD
//! valid), as Linux's HDMI codec driver reads it (`hdmi_present_sense_via_verbs`);
//! on an AMD codec the ELD is then built from vendor verbs (`crate::hdmi::ati_eld`).
//! Bell looks twice a second, as it does for an HD Audio headphone jack, and while it
//! follows (AUTO) it moves playback the way a headphone plug does.
//!
//! Pure: both cards are traits, so `tests/bell_acp.rs` runs it against the simulated
//! ACP and a model of the AMD display codec.

use crate::hdmi::{Display, Eld};

/// Laptop outputs ahead of the monitors in the mixer's list.
pub const LAPTOP_OUTPUTS: usize = 2;
/// Monitor outputs the mixer word can still carry (`sound_mixer::MAX_OUTPUTS` is 8).
pub const MAX_MONITORS: usize = 6;
/// How often (ms) the monitors' pins are looked at.
pub const LOOK_MS: u64 = 500;

/// The laptop's card: speakers and headphones.
pub trait Laptop {
    /// Bit 0 speakers, bit 1 headphones: which one plays.
    fn on(&self) -> u32;
    /// Headphones are plugged into the jack.
    fn headphones(&self) -> bool;
    /// The person's pick (one bit). Stops the card following its jack.
    fn pick(&mut self, mask: u32) -> bool;
    /// Back to following the jack.
    fn follow(&mut self) -> bool;
    fn room(&mut self) -> bool;
    fn submit(&mut self, period: &[u8]) -> Option<u16>;
    fn done(&mut self, token: u16) -> bool;
}

/// The display card: one output per monitor pin.
pub trait Monitors {
    fn outputs(&self) -> usize;
    /// Whether output `k` is HDMI or DisplayPort (None: not a monitor pin).
    fn display(&self, k: usize) -> Option<Display>;
    /// Output `k`'s pin sense (`GET_PIN_SENSE`).
    fn sense(&mut self, k: usize) -> u32;
    /// The monitor's ELD on output `k`, when it reads.
    fn eld(&mut self, k: usize) -> Option<Eld>;
    /// Plays to output `k` only.
    fn pick(&mut self, k: usize) -> bool;
    fn room(&mut self) -> bool;
    fn submit(&mut self, period: &[u8]) -> Option<u16>;
    fn done(&mut self, token: u16) -> bool;
}

/// Where playback goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side { Laptop, Monitor(usize) }

/// A monitor came or went.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plug { pub output: usize, pub present: bool, pub eld_valid: bool, pub eld: Option<Eld> }

pub struct Pair<L: Laptop, M: Monitors> {
    pub laptop: L,
    pub monitors: M,
    pub side: Side,
    /// Bell chooses (the person has not picked an output, or asked for AUTO).
    pub auto: bool,
    /// Monitor outputs with a sink whose ELD is valid.
    pub sinks: u32,
    /// The headphone state the last choice saw.
    headphones: bool,
    next_look: u64,
}

impl<L: Laptop, M: Monitors> Pair<L, M> {
    /// Both cards up; the monitors are looked at once and Bell chooses.
    pub fn new(laptop: L, monitors: M) -> Self {
        let headphones = laptop.headphones();
        let mut p = Pair { laptop, monitors, side: Side::Laptop, auto: true, sinks: 0, headphones, next_look: 0 };
        let _ = p.look(0);
        p.choose();
        p
    }

    fn monitor_count(&self) -> usize { self.monitors.outputs().min(MAX_MONITORS) }

    /// What AUTO plays to now.
    pub fn wanted(&self) -> Side {
        if self.laptop.headphones() { return Side::Laptop; }
        if let Side::Monitor(k) = self.side { if self.sinks & 1 << k != 0 { return self.side; } }
        match self.sinks.trailing_zeros() as usize {
            k if k < self.monitor_count() => Side::Monitor(k),
            _ => Side::Laptop,
        }
    }

    /// Moves playback to `side`. True when it moved: the periods in flight were the
    /// other card's, and the caller forgets them.
    fn go(&mut self, side: Side) -> bool {
        if side == self.side { return false; }
        if let Side::Monitor(k) = side { if !self.monitors.pick(k) { return false; } }
        self.side = side;
        true
    }

    /// While Bell follows: play where [`Pair::wanted`] says.
    fn choose(&mut self) -> bool {
        self.headphones = self.laptop.headphones();
        if !self.auto { return false; }
        self.go(self.wanted())
    }

    /// Reads every monitor pin's sense (at most every [`LOOK_MS`]). Returns the
    /// first output whose sink changed.
    pub fn look(&mut self, now_ms: u64) -> Option<Plug> {
        if now_ms < self.next_look { return None; }
        self.next_look = now_ms + LOOK_MS;
        let mut first = None;
        for k in 0..self.monitor_count() {
            if self.monitors.display(k).is_none() { continue; }
            let (present, eldv) = crate::hdmi::sensed(self.monitors.sense(k));
            // Linux drops ELD valid when the ELD cannot be read.
            let eld = if eldv { self.monitors.eld(k) } else { None };
            let valid = eld.is_some();
            if valid == (self.sinks & 1 << k != 0) { continue; }
            if valid { self.sinks |= 1 << k } else { self.sinks &= !(1 << k) }
            first = first.or(Some(Plug { output: k, present, eld_valid: valid, eld }));
        }
        first
    }

    /// One turn: the monitors are looked at, and a change on either card moves
    /// playback while Bell follows. `jack_changed`: the laptop's card reported a jack
    /// change since the last turn. Returns the plug seen and whether playback moved.
    pub fn turn(&mut self, now_ms: u64) -> (Option<Plug>, bool) {
        let plug = self.look(now_ms);
        let jack = self.laptop.headphones() != self.headphones;
        let moved = if plug.is_some() || jack { self.choose() } else { false };
        (plug, moved)
    }

    /// The person's pick: one output bit, or `auto` to let Bell choose again.
    /// Returns (accepted, moved).
    pub fn select(&mut self, mask: u32, auto: bool) -> (bool, bool) {
        if auto {
            self.auto = true;
            let ok = self.laptop.follow();
            return (ok, self.choose());
        }
        let laptop = mask & ((1 << LAPTOP_OUTPUTS) - 1);
        let monitors = mask >> LAPTOP_OUTPUTS;
        if mask.count_ones() != 1 { return (false, false); }
        let side = if laptop != 0 {
            if !self.laptop.pick(laptop) { return (false, false); }
            Side::Laptop
        } else {
            let k = monitors.trailing_zeros() as usize;
            if k >= self.monitor_count() || self.monitors.display(k).is_none() { return (false, false); }
            Side::Monitor(k)
        };
        let moved = self.go(side);
        if self.side != side { return (false, false); }
        self.auto = false;
        (true, moved)
    }

    /// The mixer's outputs: each output's kind and which one plays.
    pub fn kinds(&self, out: &mut [u8; LAPTOP_OUTPUTS + MAX_MONITORS]) -> usize {
        out[0] = 1; // sound_mixer::SPEAKER
        out[1] = 2; // sound_mixer::HEADPHONES
        let n = self.monitor_count();
        for k in 0..n {
            out[LAPTOP_OUTPUTS + k] = match self.monitors.display(k) {
                Some(Display::Hdmi) => 3,        // sound_mixer::HDMI
                Some(Display::DisplayPort) => 4, // sound_mixer::DISPLAYPORT
                Some(Display::HdmiOrDisplayPort) | None => 14, // sound_mixer::OTHER
            };
        }
        LAPTOP_OUTPUTS + n
    }
    /// Bit per output: the one that plays.
    pub fn on(&self) -> u32 {
        match self.side { Side::Laptop => self.laptop.on(), Side::Monitor(k) => 1 << (LAPTOP_OUTPUTS + k) }
    }

    /// The card Bell is not playing to still runs its ring; it is advanced each time
    /// so what it last played is zeroed and it plays silence.
    pub fn room(&mut self) -> bool {
        match self.side {
            Side::Laptop => { let _ = self.monitors.room(); self.laptop.room() }
            Side::Monitor(_) => { let _ = self.laptop.room(); self.monitors.room() }
        }
    }
    pub fn submit(&mut self, period: &[u8]) -> Option<u16> {
        match self.side { Side::Laptop => self.laptop.submit(period), Side::Monitor(_) => self.monitors.submit(period) }
    }
    pub fn done(&mut self, token: u16) -> bool {
        match self.side { Side::Laptop => self.laptop.done(token), Side::Monitor(_) => self.monitors.done(token) }
    }
}

/// The ACP card as the laptop half.
impl<Mm: sex_acp::Mmio + Clone, D: crate::acp::Dma> Laptop for crate::acp::Card<Mm, D> {
    fn on(&self) -> u32 { crate::acp::Card::on(self) }
    fn headphones(&self) -> bool { self.jack & sex_rt721::JACK_HEADPHONE != 0 }
    fn pick(&mut self, mask: u32) -> bool { self.select(mask) }
    fn follow(&mut self) -> bool { crate::acp::Card::follow(self).is_ok() }
    fn room(&mut self) -> bool { crate::acp::Card::room(self) }
    fn submit(&mut self, period: &[u8]) -> Option<u16> { crate::acp::Card::submit(self, period) }
    fn done(&mut self, token: u16) -> bool { crate::acp::Card::done(self, token) }
}
