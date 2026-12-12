#![deny(warnings)]

//! Clean-room Ensemble Orchestration Engine (`ensemble_engine`).
//!
//! Zero-dependency Rust middleware that turns a single MIDI performance stream
//! into a realistic multi-player acoustic ensemble (up to 16 virtual players),
//! implementing:
//! - [`coalescer`]: Live Input Analysis Window (chord coalescing & legato detection)
//! - [`voice_leading`]: Optimal Voice-Leading, Range/Overlap rules, Memory Affinity & Polyphony Lock
//! - [`dynamics`]: Keyboard Dynamic Translation Modes (`Classic`, `Hybrid`, `Velocity`)
//! - [`humanizer`]: Three-Axis Ensemble Humanization (`Time`, `Pitch`, `Dynamics/Timbre`)
//! - [`macros`]: Many-to-Many Macro Matrix, 8 Conductor Actions, 12-Degree Microtuning & 2D Stage

pub mod coalescer;
pub mod dynamics;
pub mod humanizer;
pub mod macros;
pub mod voice_leading;

use coalescer::InputCoalescer;
use dynamics::{DynamicTranslator, VelocityMode};
use humanizer::EnsembleHumanizer;
use macros::{
    MacroMatrix, MacroTarget, MicroTuningConfig, StageConfig, StageLayout, CC_EXPRESSION,
    CC_SOSTENUTO, CC_SUSTAIN,
};
use voice_leading::{InstrumentGroupConfig, PlayerAssignment, TransposeMode, VoiceLeadingSolver};

/// Trait implemented by any monophonic physical-modeling synth voice
/// (`StringsSynth`, `BrassSynth`, `ReedSynth`, `FluteSynth`, `BassSynth`,
/// `PianoSynth`, `PluckedSynth`) to plug directly into [`EnsembleEngine`].
pub trait EnsembleVoice {
    /// Start a new articulated note at `freq_hz` with normalized `velocity` (`0..1`),
    /// `expression` (`0..1`), and `attack_ms`.
    fn note_on(&mut self, freq_hz: f32, velocity: f32, expression: f32, attack_ms: f32);

    /// Smoothly transition pitch without re-triggering the bow/breath attack.
    fn legato_to(&mut self, freq_hz: f32, expression: f32);

    /// Release the currently sounding note.
    fn note_off(&mut self);

    /// Update continuous expression / bow pressure / breath pressure (`0..1`).
    fn set_expression(&mut self, expression: f32);

    /// Update continuous pitch (Hz) for humanization wander / vibrato / microtuning.
    fn set_pitch_hz(&mut self, freq_hz: f32);

    /// Apply a routed macro parameter value (`0..1`). Default no-op.
    fn set_macro_target(&mut self, _target: MacroTarget, _value: f32) {}

    /// Toggle one of the 8 Conductor Actions (`0..8`). Default no-op.
    fn set_action(&mut self, _action_index: usize, _active: bool) {}

    /// Render the next mono audio sample at `sample_rate`.
    fn next_sample(&mut self, sample_rate: f32) -> f32;
}

/// Scheduled delayed trigger awaiting Human Touch + Stage propagation delay.
#[derive(Debug, Clone, Copy)]
struct DelayedTrigger {
    fire_time_sec: f64,
    player_id: usize,
    pitch: u8,
    freq_hz: f32,
    velocity: f32,
    expression: f32,
    attack_ms: f32,
    is_legato: bool,
    gain_scale: f32,
    static_detune_cents: f32,
}

/// Complete preset descriptor for constructing an [`EnsembleEngine`].
#[derive(Debug, Clone)]
pub struct EnsemblePreset {
    pub name: &'static str,
    pub groups: Vec<InstrumentGroupConfig>,
    pub analysis_ms: f64,
    pub max_human_time_ms: f32,
    pub velocity_mode: VelocityMode,
    pub stage_layout: StageLayout,
}

impl EnsemblePreset {
    /// Total number of virtual players in this preset.
    pub fn num_players(&self) -> usize {
        self.groups.iter().map(|g| g.player_indices.len()).sum()
    }

    /// **Chamber Strings Med** (8 players): 4 Violins, 2 Violas, 2 Cellos,
    /// 3-semitone cross-section overlaps, 20 ms analysis window.
    pub fn chamber_strings_med() -> Self {
        Self {
            name: "ChamberStringsMed",
            groups: vec![
                InstrumentGroupConfig {
                    name: "Cellos".into(),
                    player_indices: vec![0, 1],
                    low_key: 36,  // C2
                    high_key: 69, // A4
                    low_overlap: 0,
                    high_overlap: 3,
                    max_polyphony: 2,
                    transpose: 0,
                    transpose_mode: TransposeMode::Smart,
                },
                InstrumentGroupConfig {
                    name: "Violas".into(),
                    player_indices: vec![2, 3],
                    low_key: 48,  // C3
                    high_key: 76, // E5
                    low_overlap: 3,
                    high_overlap: 3,
                    max_polyphony: 2,
                    transpose: 0,
                    transpose_mode: TransposeMode::Smart,
                },
                InstrumentGroupConfig {
                    name: "Violins".into(),
                    player_indices: vec![4, 5, 6, 7],
                    low_key: 55,   // G3
                    high_key: 100, // E7
                    low_overlap: 3,
                    high_overlap: 0,
                    max_polyphony: 4,
                    transpose: 0,
                    transpose_mode: TransposeMode::Smart,
                },
            ],
            analysis_ms: 20.0,
            max_human_time_ms: 16.0,
            velocity_mode: VelocityMode::Hybrid,
            stage_layout: StageLayout::OrchestralPosition,
        }
    }

    /// **Orchestral Brass Full** (16 players): 2 Tubas, 3 Bass Trombones,
    /// 4 Tenor Trombones, 5 Trumpets, 2 Piccolo Trumpets, 15 ms analysis window.
    pub fn orchestral_brass_full() -> Self {
        Self {
            name: "OrchestralBrassFull",
            groups: vec![
                InstrumentGroupConfig {
                    name: "Tubas".into(),
                    player_indices: vec![0, 1],
                    low_key: 28,  // E1
                    high_key: 55, // G3
                    low_overlap: 0,
                    high_overlap: 3,
                    max_polyphony: 2,
                    transpose: 0,
                    transpose_mode: TransposeMode::Smart,
                },
                InstrumentGroupConfig {
                    name: "Bass Trombones".into(),
                    player_indices: vec![2, 3, 4],
                    low_key: 34,  // Bb1
                    high_key: 62, // D4
                    low_overlap: 3,
                    high_overlap: 3,
                    max_polyphony: 3,
                    transpose: 0,
                    transpose_mode: TransposeMode::Smart,
                },
                InstrumentGroupConfig {
                    name: "Tenor Trombones".into(),
                    player_indices: vec![5, 6, 7, 8],
                    low_key: 40,  // E2
                    high_key: 72, // C5
                    low_overlap: 3,
                    high_overlap: 3,
                    max_polyphony: 4,
                    transpose: 0,
                    transpose_mode: TransposeMode::Smart,
                },
                InstrumentGroupConfig {
                    name: "Trumpets".into(),
                    player_indices: vec![9, 10, 11, 12, 13],
                    low_key: 54,  // F#3
                    high_key: 86, // D6
                    low_overlap: 3,
                    high_overlap: 3,
                    max_polyphony: 5,
                    transpose: 0,
                    transpose_mode: TransposeMode::Smart,
                },
                InstrumentGroupConfig {
                    name: "Piccolo Trumpets".into(),
                    player_indices: vec![14, 15],
                    low_key: 66,  // F#4
                    high_key: 96, // C7
                    low_overlap: 3,
                    high_overlap: 0,
                    max_polyphony: 2,
                    transpose: 0,
                    transpose_mode: TransposeMode::Smart,
                },
            ],
            analysis_ms: 15.0,
            max_human_time_ms: 10.0,
            velocity_mode: VelocityMode::Hybrid,
            stage_layout: StageLayout::Rows,
        }
    }

    /// **Cinematic Flute Pad** (14 players): 3 Contrabassoons, 3 Bass Flutes,
    /// 3 Alto Flutes, 5 Concert Flutes, 20 ms analysis window.
    pub fn cinematic_flute_pad() -> Self {
        Self {
            name: "CinematicFlutePad",
            groups: vec![
                InstrumentGroupConfig {
                    name: "Contrabassoons".into(),
                    player_indices: vec![0, 1, 2],
                    low_key: 22,  // Bb0
                    high_key: 53, // F3
                    low_overlap: 0,
                    high_overlap: 3,
                    max_polyphony: 3,
                    transpose: 0,
                    transpose_mode: TransposeMode::Smart,
                },
                InstrumentGroupConfig {
                    name: "Bass Flutes".into(),
                    player_indices: vec![3, 4, 5],
                    low_key: 48,  // C3
                    high_key: 79, // G5
                    low_overlap: 3,
                    high_overlap: 3,
                    max_polyphony: 3,
                    transpose: 0,
                    transpose_mode: TransposeMode::Smart,
                },
                InstrumentGroupConfig {
                    name: "Alto Flutes".into(),
                    player_indices: vec![6, 7, 8],
                    low_key: 55,  // G3
                    high_key: 86, // D6
                    low_overlap: 3,
                    high_overlap: 3,
                    max_polyphony: 3,
                    transpose: 0,
                    transpose_mode: TransposeMode::Smart,
                },
                InstrumentGroupConfig {
                    name: "Flutes".into(),
                    player_indices: vec![9, 10, 11, 12, 13],
                    low_key: 60,  // C4
                    high_key: 96, // C7
                    low_overlap: 3,
                    high_overlap: 0,
                    max_polyphony: 5,
                    transpose: 0,
                    transpose_mode: TransposeMode::Smart,
                },
            ],
            analysis_ms: 20.0,
            max_human_time_ms: 16.0,
            velocity_mode: VelocityMode::Hybrid,
            stage_layout: StageLayout::FullStereo,
        }
    }

    /// **Pastoral Lead** (2 players): 1 Oboe + 1 Flute, tight 12 ms window.
    pub fn pastoral_lead() -> Self {
        Self {
            name: "PastoralLead",
            groups: vec![
                InstrumentGroupConfig {
                    name: "Oboe".into(),
                    player_indices: vec![0],
                    low_key: 58,  // Bb3
                    high_key: 88, // E6
                    low_overlap: 0,
                    high_overlap: 2,
                    max_polyphony: 1,
                    transpose: 0,
                    transpose_mode: TransposeMode::Smart,
                },
                InstrumentGroupConfig {
                    name: "Flute".into(),
                    player_indices: vec![1],
                    low_key: 60,  // C4
                    high_key: 96, // C7
                    low_overlap: 2,
                    high_overlap: 0,
                    max_polyphony: 1,
                    transpose: 0,
                    transpose_mode: TransposeMode::Smart,
                },
            ],
            analysis_ms: 12.0,
            max_human_time_ms: 10.0,
            velocity_mode: VelocityMode::Hybrid,
            stage_layout: StageLayout::DryCloseStudio,
        }
    }

    /// **Midnight Brass** (6 players): 3 Tenor Trombones + 3 Flugelhorns,
    /// warm `RowsDark` stage layout, 15 ms analysis window.
    pub fn midnight_brass() -> Self {
        Self {
            name: "MidnightBrass",
            groups: vec![
                InstrumentGroupConfig {
                    name: "Tenor Trombones".into(),
                    player_indices: vec![0, 1, 2],
                    low_key: 40,  // E2
                    high_key: 72, // C5
                    low_overlap: 0,
                    high_overlap: 3,
                    max_polyphony: 3,
                    transpose: 0,
                    transpose_mode: TransposeMode::Smart,
                },
                InstrumentGroupConfig {
                    name: "Flugelhorns".into(),
                    player_indices: vec![3, 4, 5],
                    low_key: 54,  // F#3
                    high_key: 84, // C6
                    low_overlap: 3,
                    high_overlap: 0,
                    max_polyphony: 3,
                    transpose: 0,
                    transpose_mode: TransposeMode::Smart,
                },
            ],
            analysis_ms: 15.0,
            max_human_time_ms: 10.0,
            velocity_mode: VelocityMode::Hybrid,
            stage_layout: StageLayout::RowsDark,
        }
    }
}

/// Top-level clean-room Ensemble Orchestration Engine wrapping up to 16 voices.
pub struct EnsembleEngine<V: EnsembleVoice> {
    pub sample_rate: f32,
    pub coalescer: InputCoalescer,
    pub solver: VoiceLeadingSolver,
    pub dynamics: DynamicTranslator,
    pub humanizer: EnsembleHumanizer,
    pub macros: MacroMatrix,
    pub tuning: MicroTuningConfig,
    pub stage: StageConfig,
    pub voices: Vec<V>,
    /// Per-player active MIDI pitch & static humanization detune/gain.
    player_pitch: Vec<Option<u8>>,
    player_detune_cents: Vec<f32>,
    player_gain_scale: Vec<f32>,
    delayed_queue: Vec<DelayedTrigger>,
    clock_sec: f64,
}

impl<V: EnsembleVoice> EnsembleEngine<V> {
    /// Construct an [`EnsembleEngine`] from a preset and a matching list of voice instances.
    pub fn from_preset(preset: EnsemblePreset, voices: Vec<V>, sample_rate: f32) -> Self {
        let n = voices.len();
        let stage = StageConfig::from_layout(preset.stage_layout, n);
        let coalescer = InputCoalescer::new(preset.analysis_ms);
        let solver = VoiceLeadingSolver::new(preset.groups);
        let dynamics = DynamicTranslator::new(preset.velocity_mode);
        let humanizer = EnsembleHumanizer::new(n, preset.max_human_time_ms, 0x504F_4C59_5357_414D);
        Self {
            sample_rate: sample_rate.max(8000.0),
            coalescer,
            solver,
            dynamics,
            humanizer,
            macros: MacroMatrix::default(),
            tuning: MicroTuningConfig::default(),
            stage,
            voices,
            player_pitch: vec![None; n],
            player_detune_cents: vec![0.0; n],
            player_gain_scale: vec![1.0; n],
            delayed_queue: Vec::with_capacity(32),
            clock_sec: 0.0,
        }
    }

    /// Ingest a MIDI Note-On event at the current engine clock time.
    pub fn note_on(&mut self, pitch: u8, velocity: u8) {
        self.coalescer.note_on(pitch, velocity, self.clock_sec);
    }

    /// Ingest a MIDI Note-Off event at the current engine clock time.
    pub fn note_off(&mut self, pitch: u8) {
        self.coalescer.note_off(pitch, self.clock_sec);
    }

    /// Ingest a MIDI Control Change (`CC11`, `CC1`, `CC19`, `CC23..28`, `CC64`, `CC66`).
    pub fn control_change(&mut self, cc_num: u8, cc_val: u8) {
        match cc_num {
            CC_EXPRESSION => {
                let expr = self.dynamics.on_cc11(cc_val as f32 / 127.0);
                for v in &mut self.voices {
                    v.set_expression(expr);
                }
            }
            CC_SUSTAIN => {
                if let Some(frame) = self.coalescer.set_sustain_pedal(cc_val >= 64, self.clock_sec) {
                    self.apply_chord_frame(frame);
                }
            }
            CC_SOSTENUTO => {
                if let Some(frame) = self
                    .coalescer
                    .set_sostenuto_pedal(cc_val >= 64, self.clock_sec)
                {
                    self.apply_chord_frame(frame);
                }
            }
            _ => {
                if self.macros.handle_cc(cc_num, cc_val).is_some() {
                    self.push_macros_to_voices();
                }
            }
        }
    }

    /// Toggle one of the 8 Conductor Actions (`0..8`) across all voices.
    pub fn set_action(&mut self, action_index: usize, active: bool) {
        self.macros.set_action(action_index, active);
        for v in &mut self.voices {
            v.set_action(action_index, active);
        }
    }

    /// Render a stereo block (`out_l.len() == out_r.len()`) at `self.sample_rate`.
    pub fn render_stereo(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        let frames = out_l.len().min(out_r.len());
        let dt_sec = 1.0 / (self.sample_rate as f64);
        let dt_f32 = dt_sec as f32;

        // Control-rate update every 64 samples (~1.33 ms at 48 kHz)
        let mut i = 0;
        while i < frames {
            let chunk = (frames - i).min(64);
            let chunk_dt = chunk as f32 * dt_f32;

            // 1. Poll coalescer for newly completed analysis windows
            if let Some(frame) = self.coalescer.poll(self.clock_sec) {
                self.apply_chord_frame(frame);
            }

            // 2. Fire any due delayed triggers (Human Touch stagger + stage delay)
            self.dispatch_due_triggers();

            // 3. Smooth expression & continuous Ornstein-Uhlenbeck pitch wander
            let expr = self.dynamics.smooth_step(chunk_dt);
            for pid in 0..self.voices.len() {
                self.voices[pid].set_expression(expr);
                if let Some(midi_p) = self.player_pitch[pid] {
                    let wander_c = self.humanizer.step_pitch_wander(pid, chunk_dt);
                    let hz = self
                        .tuning
                        .note_to_hz(midi_p, self.player_detune_cents[pid] + wander_c);
                    self.voices[pid].set_pitch_hz(hz);
                }
            }

            // 4. Sum per-player mono voices into stereo stage bus
            for s in 0..chunk {
                let mut sum_l = 0.0_f32;
                let mut sum_r = 0.0_f32;
                for pid in 0..self.voices.len() {
                    let sample = self.voices[pid].next_sample(self.sample_rate)
                        * self.player_gain_scale[pid];
                    let (gl, gr, _) = self.stage.player_spatial_params(pid);
                    sum_l += sample * gl;
                    sum_r += sample * gr;
                }
                out_l[i + s] = sum_l;
                out_r[i + s] = sum_r;
            }

            self.clock_sec += chunk as f64 * dt_sec;
            i += chunk;
        }
    }

    fn apply_chord_frame(&mut self, frame: coalescer::ChordFrame) {
        let assignments = self
            .solver
            .solve(&frame.active_pitches, frame.is_legato, frame.flush_time_sec);

        for a in assignments {
            match a {
                PlayerAssignment::NoteOn {
                    player_id,
                    pitch,
                    velocity,
                } => {
                    if player_id >= self.voices.len() {
                        continue;
                    }
                    let dyn_t = self.dynamics.on_note_on(velocity);
                    let hum = self.humanizer.sample_note(player_id);
                    let (_, _, prop_ms) = self.stage.player_spatial_params(player_id);
                    let delay_sec = ((hum.onset_delay_ms + prop_ms) * 0.001) as f64;
                    let hz = self.tuning.note_to_hz(pitch, hum.pitch_offset_cents);
                    self.delayed_queue.push(DelayedTrigger {
                        fire_time_sec: self.clock_sec + delay_sec,
                        player_id,
                        pitch,
                        freq_hz: hz,
                        velocity: velocity as f32 / 127.0,
                        expression: (dyn_t.expression + dyn_t.attack_accent).min(1.0),
                        attack_ms: dyn_t.attack_ms,
                        is_legato: false,
                        gain_scale: hum.gain_scale,
                        static_detune_cents: hum.pitch_offset_cents,
                    });
                }
                PlayerAssignment::LegatoTo {
                    player_id,
                    pitch,
                    velocity,
                } => {
                    if player_id >= self.voices.len() {
                        continue;
                    }
                    let dyn_t = self.dynamics.on_note_on(velocity);
                    let hum = self.humanizer.sample_note(player_id);
                    let hz = self.tuning.note_to_hz(pitch, hum.pitch_offset_cents);
                    self.delayed_queue.push(DelayedTrigger {
                        fire_time_sec: self.clock_sec,
                        player_id,
                        pitch,
                        freq_hz: hz,
                        velocity: velocity as f32 / 127.0,
                        expression: dyn_t.expression,
                        attack_ms: dyn_t.attack_ms,
                        is_legato: true,
                        gain_scale: hum.gain_scale,
                        static_detune_cents: hum.pitch_offset_cents,
                    });
                }
                PlayerAssignment::Hold { .. } => {}
                PlayerAssignment::NoteOff { player_id } => {
                    if player_id < self.voices.len() {
                        self.delayed_queue.retain(|t| t.player_id != player_id);
                        self.player_pitch[player_id] = None;
                        self.voices[player_id].note_off();
                    }
                }
            }
        }
    }

    fn dispatch_due_triggers(&mut self) {
        let now = self.clock_sec;
        let mut idx = 0;
        while idx < self.delayed_queue.len() {
            if self.delayed_queue[idx].fire_time_sec <= now + 1e-9 {
                let t = self.delayed_queue.swap_remove(idx);
                self.player_pitch[t.player_id] = Some(t.pitch);
                self.player_detune_cents[t.player_id] = t.static_detune_cents;
                self.player_gain_scale[t.player_id] = t.gain_scale;
                if t.is_legato {
                    self.voices[t.player_id].legato_to(t.freq_hz, t.expression);
                } else {
                    self.voices[t.player_id].note_on(
                        t.freq_hz,
                        t.velocity,
                        t.expression,
                        t.attack_ms,
                    );
                }
            } else {
                idx += 1;
            }
        }
    }

    fn push_macros_to_voices(&mut self) {
        let targets = [
            MacroTarget::VibratoDepth,
            MacroTarget::VibratoRate,
            MacroTarget::BowPressureOrBreath,
            MacroTarget::BrightnessOrMuteWah,
            MacroTarget::GrowlOrFlutter,
            MacroTarget::HarmonicShift,
            MacroTarget::ReleaseDamping,
        ];
        for p in &self.solver.players {
            if p.player_id < self.voices.len() {
                for &tgt in &targets {
                    let val = self.macros.evaluate(p.group_id, tgt);
                    self.voices[p.player_id].set_macro_target(tgt, val);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use coalescer::InferredArticulation;
    use macros::{MacroRoute, ResponseCurve, SourceDelayMode};

    struct MockSineVoice {
        active: bool,
        freq_hz: f32,
        expr: f32,
        phase: f32,
        legato_count: usize,
        note_on_count: usize,
        last_action: Option<(usize, bool)>,
        vib_depth: f32,
    }

    impl MockSineVoice {
        fn new() -> Self {
            Self {
                active: false,
                freq_hz: 440.0,
                expr: 0.0,
                phase: 0.0,
                legato_count: 0,
                note_on_count: 0,
                last_action: None,
                vib_depth: 0.0,
            }
        }
    }

    impl EnsembleVoice for MockSineVoice {
        fn note_on(&mut self, freq_hz: f32, _velocity: f32, expression: f32, _attack_ms: f32) {
            self.active = true;
            self.freq_hz = freq_hz;
            self.expr = expression;
            self.note_on_count += 1;
        }
        fn legato_to(&mut self, freq_hz: f32, expression: f32) {
            self.active = true;
            self.freq_hz = freq_hz;
            self.expr = expression;
            self.legato_count += 1;
        }
        fn note_off(&mut self) {
            self.active = false;
        }
        fn set_expression(&mut self, expression: f32) {
            self.expr = expression;
        }
        fn set_pitch_hz(&mut self, freq_hz: f32) {
            self.freq_hz = freq_hz;
        }
        fn set_macro_target(&mut self, target: MacroTarget, value: f32) {
            if target == MacroTarget::VibratoDepth {
                self.vib_depth = value;
            }
        }
        fn set_action(&mut self, action_index: usize, active: bool) {
            self.last_action = Some((action_index, active));
        }
        fn next_sample(&mut self, sample_rate: f32) -> f32 {
            if !self.active {
                return 0.0;
            }
            let s = (self.phase * core::f32::consts::TAU).sin() * self.expr * 0.2;
            self.phase = (self.phase + self.freq_hz / sample_rate) % 1.0;
            s
        }
    }

    #[test]
    fn test_coalescer_chord_and_legato() {
        let mut c = InputCoalescer::new(20.0);
        c.note_on(60, 100, 0.100);
        c.note_on(64, 100, 0.108);
        c.note_on(67, 100, 0.115);
        assert!(c.poll(0.118).is_none());
        let f = c.poll(0.121).expect("chord should flush after 20 ms");
        assert_eq!(f.active_pitches, vec![(60, 100), (64, 100), (67, 100)]);
        assert!(!f.is_legato);

        // Single-note legato with overlap > 20 ms
        c.reset();
        c.note_on(60, 90, 0.0);
        let _ = c.poll(0.025).unwrap();
        c.note_on(64, 90, 0.100);
        // Old note 60 is still held past the 20 ms window -> legato!
        let f2 = c.poll(0.125).unwrap();
        assert!(f2.is_legato);

        assert_eq!(
            InputCoalescer::infer_articulation(40.0, 100),
            InferredArticulation::Spiccato
        );
        assert_eq!(
            InputCoalescer::infer_articulation(80.0, 100),
            InferredArticulation::Staccato
        );
        assert_eq!(
            InputCoalescer::infer_articulation(500.0, 80),
            InferredArticulation::Sostenuto
        );
    }

    #[test]
    fn test_voice_leading_common_tone_and_polyphony_lock() {
        let preset = EnsemblePreset::chamber_strings_med();
        let mut solver = VoiceLeadingSolver::new(preset.groups);
        // Play I: C4 E4 G4
        let a1 = solver.solve(&[(60, 100), (64, 100), (67, 100)], false, 0.0);
        assert_eq!(a1.len(), 8);
        let c4_players_1: Vec<usize> = solver
            .players
            .iter()
            .filter(|p| p.current_pitch == Some(60))
            .map(|p| p.player_id)
            .collect();
        assert!(!c4_players_1.is_empty());

        // Move to IV: C4 F4 A4 -> C4 must be held (common-tone retention!)
        let a2 = solver.solve(&[(60, 100), (65, 100), (69, 100)], false, 1.0);
        let held_c4 = a2
            .iter()
            .any(|a| matches!(a, PlayerAssignment::Hold { pitch: 60, .. }));
        assert!(held_c4, "Common tone C4 should be retained via Hold");

        // Enable Polyphony Lock on 3-note chord, then drop to 1-note melody
        solver.set_polyphony_lock(true);
        let _ = solver.solve(&[(72, 100)], false, 2.0);
        let active_count = solver
            .players
            .iter()
            .filter(|p| p.current_pitch.is_some())
            .count();
        assert!(
            active_count < 8,
            "Polyphony Lock must prevent jumping to all 8 players on a solo note (got {})",
            active_count
        );
    }

    #[test]
    fn test_dynamic_modes_separation() {
        let mut classic = DynamicTranslator::new(VelocityMode::Classic);
        classic.on_cc11(0.63);
        let c_lo = classic.on_note_on(16);
        let c_hi = classic.on_note_on(127);
        assert!(c_lo.attack_ms > 300.0 && c_hi.attack_ms < 75.0);
        assert!((c_hi.expression - c_lo.expression) < 0.15);

        let mut vel = DynamicTranslator::new(VelocityMode::Velocity);
        vel.on_cc11(0.63);
        let v_lo = vel.on_note_on(16);
        let v_hi = vel.on_note_on(127);
        assert!(
            v_hi.expression / v_lo.expression > 3.0,
            "Velocity mode should span >10 dB across vel 16..127"
        );
    }

    #[test]
    fn test_humanizer_bounds_and_zero_off() {
        let mut h = EnsembleHumanizer::new(8, 16.0, 42);
        h.human_time = 0.0;
        h.human_pitch = 0.0;
        h.human_dynamics = 0.0;
        let z = h.sample_note(0);
        assert_eq!(z.onset_delay_ms, 0.0);
        assert_eq!(z.pitch_offset_cents, 0.0);
        assert!((z.gain_scale - 1.0).abs() < 1e-6);

        h.human_time = 1.0;
        h.human_pitch = 0.5;
        h.human_dynamics = 1.0;
        for pid in 0..8 {
            let s = h.sample_note(pid);
            assert!((0.0..=16.0).contains(&s.onset_delay_ms));
            assert!((-5.0..=5.0).contains(&s.pitch_offset_cents));
            assert!(s.gain_scale > 0.8 && s.gain_scale < 1.25);
        }
    }

    #[test]
    fn test_macros_microtuning_and_stage() {
        let mut mm = MacroMatrix::default();
        mm.routes.push(MacroRoute {
            macro_index: 2,
            group_filter: Some(0),
            target: MacroTarget::GrowlOrFlutter,
            curve: ResponseCurve::Exponential,
            min_out: 0.0,
            max_out: 1.0,
        });
        assert_eq!(mm.handle_cc(23, 64), Some(2));
        let val = mm.evaluate(0, MacroTarget::GrowlOrFlutter);
        assert!(val > 0.2 && val < 0.3);

        let ji = MicroTuningConfig::just_intonation(0);
        let e4_ji = ji.note_to_hz(64, 0.0);
        let e4_et = MicroTuningConfig::default().note_to_hz(64, 0.0);
        assert!(e4_ji < e4_et, "Just major 3rd must be ~13.7 cents flatter than 12-TET");

        let mut st = StageConfig::from_layout(StageLayout::OrchestralPosition, 8);
        st.source_delay_mode = SourceDelayMode::RealDelay;
        let (gl, gr, delay) = st.player_spatial_params(0);
        assert!(gl > 0.0 && gr > 0.0 && delay > 10.0);
    }

    #[test]
    fn test_full_engine_presets_and_stereo_render() {
        // Verify all 5 built-in presets have exact player counts
        assert_eq!(EnsemblePreset::chamber_strings_med().num_players(), 8);
        assert_eq!(EnsemblePreset::orchestral_brass_full().num_players(), 16);
        assert_eq!(EnsemblePreset::cinematic_flute_pad().num_players(), 14);
        assert_eq!(EnsemblePreset::pastoral_lead().num_players(), 2);
        assert_eq!(EnsemblePreset::midnight_brass().num_players(), 6);

        let preset = EnsemblePreset::chamber_strings_med();
        let voices: Vec<MockSineVoice> = (0..8).map(|_| MockSineVoice::new()).collect();
        let mut eng = EnsembleEngine::from_preset(preset, voices, 48000.0);
        eng.control_change(CC_EXPRESSION, 110);
        eng.control_change(macros::CC_MACRO_1_VIBRATO_DEPTH, 127);
        eng.set_action(0, true);
        eng.note_on(60, 100);
        eng.note_on(64, 100);
        eng.note_on(67, 100);

        let mut l = vec![0.0_f32; 4800]; // 100 ms
        let mut r = vec![0.0_f32; 4800];
        eng.render_stereo(&mut l, &mut r);

        let peak_l = l.iter().fold(0.0_f32, |a, &b| a.max(b.abs()));
        let peak_r = r.iter().fold(0.0_f32, |a, &b| a.max(b.abs()));
        assert!(peak_l > 0.05 && peak_r > 0.05, "Stereo output must be active");
        assert_eq!(eng.voices[0].last_action, Some((0, true)));
        assert!((eng.voices[0].vib_depth - 1.0).abs() < 1e-5);
    }
}
