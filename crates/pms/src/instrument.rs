//! The one interface every engine in the suite implements.

use crate::wear::Wear;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlGroup {
    Performance,
    Excitation,
    Resonator,
    Mechanics,
    Space,
    Tuning,
}

/// One automatable control. Values cross the interface normalized to 0..1.
#[derive(Clone, Copy, Debug)]
pub struct ControlSpec {
    pub id: &'static str,
    pub name: &'static str,
    pub group: ControlGroup,
    /// Default MIDI CC. Every control is also reachable by NRPN (its table index).
    pub cc: Option<u8>,
    /// Centre-detented control (neutral = 64).
    pub bipolar: bool,
}

impl ControlSpec {
    pub const fn new(id: &'static str, name: &'static str, group: ControlGroup, cc: Option<u8>) -> Self {
        Self { id, name, group, cc, bipolar: false }
    }
    pub const fn bipolar(id: &'static str, name: &'static str, group: ControlGroup, cc: Option<u8>) -> Self {
        Self { id, name, group, cc, bipolar: true }
    }
}

pub trait PmsInstrument: Send {
    fn note_on(&mut self, note: u8, velocity: u8);
    fn note_off(&mut self, note: u8);
    /// Release velocity, where the physics cares (damper speed, finger lift).
    fn note_off_velocity(&mut self, note: u8, _velocity: u8) {
        self.note_off(note);
    }
    fn control_change(&mut self, cc: u8, value: u8);
    fn pitch_bend(&mut self, value_14bit: u16);
    fn set_bend_range(&mut self, _semitones: f64) {}
    /// Channel aftertouch, 0..1.
    fn channel_pressure(&mut self, _v: f64) {}
    /// Polyphonic aftertouch, 0..1.
    fn poly_pressure(&mut self, _note: u8, _v: f64) {}
    /// Per-note pitch offset in semitones (MPE).
    fn note_bend(&mut self, _note: u8, _semitones: f64) {}
    /// Per-note timbre, 0..1 (MPE CC74).
    fn note_timbre(&mut self, _note: u8, _v: f64) {}

    /// Static table. Order is the NRPN number, so only ever append.
    fn controls(&self) -> &'static [ControlSpec];
    /// Returns false when the id is unknown.
    fn set_control(&mut self, id: &str, norm: f64) -> bool;
    fn get_control(&self, id: &str) -> Option<f64>;

    fn set_wear(&mut self, wear: Wear);
    fn wear(&self) -> Wear;

    fn set_tuning_hz(&mut self, a4: f64);
    /// Cents offset per pitch class (C = 0).
    fn set_micro_tuning(&mut self, cents: [f64; 12]);

    fn panic(&mut self);
    /// Overwrites both buffers.
    fn render(&mut self, out_l: &mut [f32], out_r: &mut [f32]);
}
