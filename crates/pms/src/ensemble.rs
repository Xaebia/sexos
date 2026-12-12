//! Plays the suite's instruments through the ensemble orchestration engine.
//!
//! [`Player`] is the adapter: one monophonic instrument behind [`EnsembleVoice`].
//! [`Ensemble`] casts a preset's sections from the catalog, seats each player as a
//! slightly different individual, and puts them all in one room.

use crate::ensemble_engine::macros::MacroTarget;
use crate::ensemble_engine::{EnsembleEngine, EnsemblePreset, EnsembleVoice};
use crate::instrument::PmsInstrument;
use crate::reverb::StageAmbience;
use crate::suite::InstrumentDef;
use crate::wear::Wear;

const BLOCK: usize = 32;
/// Pitch moves this far by bend before it has to be a new note.
const BEND_ST: f64 = 2.0;
/// Conductor actions I-VIII on strings, brass and woodwinds: control ids and the "on" value.
const STRING_ACTIONS: [(&str, f64); 8] = [
    ("sordino", 1.0), ("articulation", 0.5), ("articulation", 1.0), ("bow_lift", 1.0),
    ("tremolo", 0.6), ("harmonics", 0.34), ("harmonics", 0.67), ("harmonics", 1.0),
];
const BRASS_ACTIONS: [(&str, f64); 8] = [
    ("mute", MUTE_STRAIGHT), ("mute", MUTE_HARMON), ("mute", MUTE_CUP), ("hand_stop", 1.0),
    ("flutter", 0.8), ("growl", 0.7), ("air_support", 0.1), ("fall", 0.0),
];
const WIND_ACTIONS: [(&str, f64); 8] = [
    ("bell_mute", 1.0), ("formant", 0.0), ("formant", 1.0), ("half_hole", 0.5),
    ("flutter", 0.8), ("growl", 0.7), ("subtone", 0.8), ("overblow", 0.6),
];
const MUTE_STRAIGHT: f64 = 1.0 / 8.0;
const MUTE_CUP: f64 = 2.0 / 8.0;
const MUTE_HARMON: f64 = 4.0 / 8.0;

/// First of these controls that the instrument has answers the macro.
fn macro_ids(t: MacroTarget) -> &'static [&'static str] {
    match t {
        MacroTarget::VibratoDepth => &["vibrato_depth"],
        MacroTarget::VibratoRate => &["vibrato_rate"],
        MacroTarget::BowPressureOrBreath => &["bow_pressure", "breath_noise"],
        MacroTarget::BrightnessOrMuteWah => &["bow_position", "mute_wah", "brightness", "formant_shift"],
        MacroTarget::GrowlOrFlutter => &["tremolo", "growl"],
        MacroTarget::HarmonicShift => &["harmonics", "overblow", "half_valve"],
        MacroTarget::ReleaseDamping => &["bow_lift", "staccato", "tongue"],
        MacroTarget::Custom(_) => &[],
    }
}

fn macro_slot(t: MacroTarget) -> Option<usize> {
    Some(match t {
        MacroTarget::VibratoDepth => 0,
        MacroTarget::VibratoRate => 1,
        MacroTarget::BowPressureOrBreath => 2,
        MacroTarget::BrightnessOrMuteWah => 3,
        MacroTarget::GrowlOrFlutter => 4,
        MacroTarget::HarmonicShift => 5,
        MacroTarget::ReleaseDamping => 6,
        MacroTarget::Custom(_) => return None,
    })
}

/// One seat in the ensemble.
pub struct Player {
    inst: Box<dyn PmsInstrument>,
    actions: &'static [(&'static str, f64); 8],
    /// What each action displaced, to put back when it is switched off.
    displaced: [Option<f64>; 8],
    macros: [f32; 7],
    note: Option<u8>,
    bend: u16,
    cc11: u8,
    l: [f32; BLOCK],
    r: [f32; BLOCK],
    pos: usize,
}

impl Player {
    pub fn new(def: &InstrumentDef, fs: f64, seed: u64) -> Self {
        let mut inst = def.build(fs, seed);
        inst.set_bend_range(BEND_ST);
        // The ensemble has one shared room; the player stands in it dry.
        inst.set_control("room", 0.0);
        Self {
            inst,
            actions: match def.family {
                "strings" => &STRING_ACTIONS,
                "brass" => &BRASS_ACTIONS,
                _ => &WIND_ACTIONS,
            },
            displaced: [None; 8],
            macros: [0.0; 7],
            note: None,
            bend: 8192,
            cc11: 255,
            l: [0.0; BLOCK],
            r: [0.0; BLOCK],
            pos: BLOCK,
        }
    }

    pub fn instrument_mut(&mut self) -> &mut dyn PmsInstrument {
        self.inst.as_mut()
    }

    fn midi(freq_hz: f32) -> f64 {
        69.0 + 12.0 * (freq_hz.max(8.0) as f64 / 440.0).log2()
    }

    fn bend_to(&mut self, st: f64) {
        let b = (8192.0 + st / BEND_ST * 8192.0).round().clamp(0.0, 16383.0) as u16;
        if b != self.bend {
            self.bend = b;
            self.inst.pitch_bend(b);
        }
    }
}

impl EnsembleVoice for Player {
    /// `attack_ms` is not forwarded: these engines already derive the attack from velocity.
    fn note_on(&mut self, freq_hz: f32, velocity: f32, expression: f32, _attack_ms: f32) {
        let m = Self::midi(freq_hz);
        let n = m.round().clamp(0.0, 127.0);
        if let Some(old) = self.note.take() {
            self.inst.note_off(old);
        }
        self.set_expression(expression);
        self.bend_to(m - n);
        self.inst.note_on(n as u8, (velocity * 127.0).round().clamp(1.0, 127.0) as u8);
        self.note = Some(n as u8);
    }

    fn legato_to(&mut self, freq_hz: f32, expression: f32) {
        let m = Self::midi(freq_hz);
        let n = m.round().clamp(0.0, 127.0) as u8;
        self.set_expression(expression);
        self.bend_to(m - n as f64);
        if self.note != Some(n) {
            // Overlapping notes are how every engine in the suite recognizes a slur.
            self.inst.note_on(n, 90);
            if let Some(old) = self.note.replace(n) {
                self.inst.note_off(old);
            }
        }
    }

    fn note_off(&mut self) {
        if let Some(n) = self.note.take() {
            self.inst.note_off(n);
        }
    }

    fn set_expression(&mut self, expression: f32) {
        let v = (expression * 127.0).round().clamp(0.0, 127.0) as u8;
        if v != self.cc11 {
            self.cc11 = v;
            self.inst.control_change(11, v);
        }
    }

    fn set_pitch_hz(&mut self, freq_hz: f32) {
        if let Some(n) = self.note {
            self.bend_to((Self::midi(freq_hz) - n as f64).clamp(-BEND_ST, BEND_ST));
        }
    }

    fn set_macro_target(&mut self, target: MacroTarget, value: f32) {
        let Some(slot) = macro_slot(target) else { return };
        // The matrix reports 0 for targets nothing is routed to. Those must not
        // overwrite a control's resting position, so only real changes count.
        if (self.macros[slot] - value).abs() < 1e-6 {
            return;
        }
        self.macros[slot] = value;
        for id in macro_ids(target) {
            if self.inst.set_control(id, value as f64) {
                break;
            }
        }
    }

    fn set_action(&mut self, action_index: usize, active: bool) {
        let Some(&(id, on)) = self.actions.get(action_index) else { return };
        match (active, self.displaced[action_index]) {
            (true, None) => {
                self.displaced[action_index] = self.inst.get_control(id);
                self.inst.set_control(id, on);
            }
            (false, Some(v)) => {
                self.inst.set_control(id, v);
                self.displaced[action_index] = None;
            }
            _ => {}
        }
    }

    fn next_sample(&mut self, _sample_rate: f32) -> f32 {
        if self.pos == BLOCK {
            self.inst.render(&mut self.l, &mut self.r);
            self.pos = 0;
        }
        let s = 0.5 * (self.l[self.pos] + self.r[self.pos]);
        self.pos += 1;
        s
    }
}

/// Catalog instrument for a preset's section name.
fn cast(section: &str) -> &'static str {
    match section {
        "Violins" => "solo_violin",
        "Violas" => "solo_viola",
        "Cellos" => "solo_cello",
        "Basses" | "Double Basses" => "solo_bass",
        "Tubas" => "contrabass_tuba",
        "Bass Trombones" => "bass_trombone",
        "Tenor Trombones" => "tenor_trombone",
        "Trumpets" => "bb_trumpet",
        "Piccolo Trumpets" => "piccolo_trumpet",
        "Flugelhorns" => "bb_flugelhorn",
        "Horns" | "French Horns" => "french_horn_f",
        "Contrabassoons" => "contrabassoon",
        "Bass Flutes" => "bass_flute",
        "Alto Flutes" => "alto_flute",
        "Flute" | "Flutes" => "flute",
        "Oboe" | "Oboes" => "oboe",
        "Clarinet" | "Clarinets" => "bb_clarinet",
        "Bassoon" | "Bassoons" => "bassoon",
        _ => "solo_violin",
    }
}

pub struct Ensemble {
    pub engine: EnsembleEngine<Player>,
    room: StageAmbience,
    gain: f32,
}

impl Ensemble {
    pub fn new(preset: EnsemblePreset, fs: f64, seed: u64) -> Self {
        let n = preset.num_players();
        let mut seats = vec!["solo_violin"; n];
        for g in &preset.groups {
            for &i in &g.player_indices {
                seats[i] = cast(&g.name);
            }
        }
        let players = seats
            .iter()
            .enumerate()
            .map(|(i, id)| {
                let def = InstrumentDef::find(id).expect("cast() names catalog instruments");
                let mut p = Player::new(def, fs, seed.wrapping_add(i as u64 * 0x9E37_79B9));
                // No two players own the same instrument in the same condition.
                p.instrument_mut().set_wear(Wear::new(0.06, seed.wrapping_add(i as u64 + 1)));
                p
            })
            .collect();
        let mut room = StageAmbience::new(fs);
        room.amount = 0.34;
        room.room_size = 0.95;
        room.mic_spread = 0.85;
        room.update();
        // Uncorrelated players add in power.
        let gain = 1.6 / (n as f32).sqrt();
        Self { engine: EnsembleEngine::from_preset(preset, players, fs as f32), room, gain }
    }

    /// Presets by name, in menu order.
    pub fn presets() -> [EnsemblePreset; 5] {
        [
            EnsemblePreset::chamber_strings_med(),
            EnsemblePreset::orchestral_brass_full(),
            EnsemblePreset::cinematic_flute_pad(),
            EnsemblePreset::pastoral_lead(),
            EnsemblePreset::midnight_brass(),
        ]
    }

    pub fn find_preset(name: &str) -> Option<EnsemblePreset> {
        let key = |s: &str| s.chars().filter(|c| c.is_alphanumeric()).collect::<String>().to_lowercase();
        Self::presets().into_iter().find(|p| key(p.name) == key(name))
    }

    /// Shared room: `amount` and `size` 0..1.
    pub fn set_room(&mut self, amount: f64, size: f64) {
        self.room.amount = amount.clamp(0.0, 1.0);
        self.room.room_size = 0.3 + 1.2 * size.clamp(0.0, 1.0);
        self.room.update();
    }

    pub fn set_wear(&mut self, amount: f64, seed: u64) {
        for (i, v) in self.engine.voices.iter_mut().enumerate() {
            v.instrument_mut().set_wear(Wear::new(amount, seed.wrapping_add(i as u64)));
        }
    }

    pub fn midi(&mut self, msg: &[u8]) {
        match *msg {
            [s, n, v] if s & 0xF0 == 0x90 && v > 0 => self.engine.note_on(n, v),
            [s, n, _] if matches!(s & 0xF0, 0x80 | 0x90) => self.engine.note_off(n),
            [s, c, v] if s & 0xF0 == 0xB0 => self.engine.control_change(c, v),
            _ => {}
        }
    }

    pub fn render(&mut self, l: &mut [f32], r: &mut [f32]) {
        self.engine.render_stereo(l, r);
        for (a, b) in l.iter_mut().zip(r.iter_mut()) {
            let (x, y) = self.room.process_stereo((*a * self.gain) as f64, (*b * self.gain) as f64);
            *a = limit(x as f32);
            *b = limit(y as f32);
        }
    }
}

fn limit(x: f32) -> f32 {
    let a = x.abs();
    if a <= 0.85 { x } else { x.signum() * (0.85 + 0.14 * ((a - 0.85) / 0.14).tanh()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FS: f64 = 48_000.0;

    fn run(e: &mut Ensemble, secs: f64) -> Vec<f32> {
        let n = (secs * FS) as usize;
        let (mut l, mut r) = (vec![0f32; n], vec![0f32; n]);
        for (a, b) in l.chunks_mut(256).zip(r.chunks_mut(256)) {
            e.render(a, b);
        }
        assert!(l.iter().chain(&r).all(|x| x.is_finite() && x.abs() < 1.0));
        l
    }
    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt()
    }

    #[test]
    fn every_preset_plays_a_chord_and_stops() {
        for p in Ensemble::presets() {
            let name = p.name;
            let chord: &[u8] = if name == "OrchestralBrassFull" { &[46, 58, 65, 70] } else { &[60, 64, 67] };
            let mut e = Ensemble::new(p, FS, 7);
            for &n in chord {
                e.midi(&[0x90, n, 96]);
            }
            let on = rms(&run(&mut e, 1.2)[28_800..]);
            for &n in chord {
                e.midi(&[0x80, n, 0]);
            }
            let x = run(&mut e, 3.0);
            let off = rms(&x[x.len() - 9_600..]);
            assert!(on > 0.01, "{name}: chord rms {on}");
            assert!(off < on * 0.05, "{name}: still sounding after release ({on} -> {off})");
        }
    }

    #[test]
    fn pitch_follows_in_cents_and_unrouted_macros_leave_controls_alone() {
        let def = InstrumentDef::find("solo_violin").unwrap();
        let mut p = Player::new(def, FS, 3);
        let rest = p.inst.get_control("bow_pressure").unwrap();
        p.set_macro_target(MacroTarget::BowPressureOrBreath, 0.0);
        assert_eq!(p.inst.get_control("bow_pressure").unwrap(), rest);
        p.note_on(440.0, 0.8, 0.8, 60.0);
        p.set_pitch_hz(440.0 * 2f32.powf(50.0 / 1200.0));
        assert_eq!(p.bend, 8192 + 2048);
        p.set_action(0, true);
        assert_eq!(p.inst.get_control("sordino").unwrap(), 1.0);
        p.set_action(0, false);
        assert_eq!(p.inst.get_control("sordino").unwrap(), 0.0);
    }
}
