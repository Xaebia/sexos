//! SYMP / Moan Universal Host, Default Instrument Resolver, Multi-Instance Non-POSIX Rack,
//! and Adaptive Dual-Mode UI Schema (`Easy` vs `ProStudio`).
//!
//! Designed for **Sexos** (non-POSIX Rust OS):
//! - Zero external crate dependencies
//! - Zero filesystem or network calls in the audio path
//! - Arbitrary concurrent multi-instance hosting (`PmsRack`) with per-slot MIDI routing,
//!   solo/mute, pan, gain, shared studio stage reverb, and master soft limiter
//! - Default instrument resolver (`resolve_moan_default`) so when Moan selects `"guitar"`,
//!   `"drum"`, `"piano"`, `"bass"`, `"strings"`, etc., it automatically loads our best
//!   calibrated physical modeling instrument, polyphonic ensemble, or hybrid blender.

use crate::blender::{BlendLayerConfig, PresetBlender};
use crate::ensemble::Ensemble;
use crate::ensemble_engine::EnsemblePreset;
use crate::instrument::{ControlGroup, ControlSpec, PmsInstrument};
use crate::reverb::StageAmbience;
use crate::suite::{InstrumentDef, Suite, CATALOG};
use crate::wear::Wear;

const RACK_SCRATCH: usize = 1024;

/// What a Moan default instrument query resolves to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MoanTarget {
    /// A single calibrated instrument from [`CATALOG`].
    Solo(&'static str),
    /// A PolySWAM-class multi-player polyphonic [`Ensemble`].
    Ensemble(&'static str),
    /// A 2–4 layer [`PresetBlender`] hybrid.
    Blend(&'static str, &'static [&'static str]),
}

/// Resolve any natural Moan / SYMP instrument name (e.g. `"guitar"`, `"drum"`, `"strings"`)
/// to its flagship calibrated PMS default.
pub fn resolve_moan_default(query: &str) -> MoanTarget {
    let q: String = query
        .trim()
        .to_lowercase()
        .chars()
        .map(|c| if c.is_alphanumeric() { c } else { ' ' })
        .collect();
    let q = q.split_whitespace().collect::<Vec<_>>().join(" ");

    // Exact catalog ID match first
    if let Some(def) = InstrumentDef::find(&q.replace(' ', "_")) {
        return MoanTarget::Solo(def.id);
    }

    match q.as_str() {
        // Guitars & Harps
        "guitar" | "acoustic guitar" | "classical guitar" | "nylon guitar" => {
            MoanTarget::Solo("classical_guitar")
        }
        "fingerpicked guitar" | "arpeggio guitar" | "folk guitar" => {
            MoanTarget::Solo("guitar_arpeggios")
        }
        "harp" | "concert harp" => MoanTarget::Solo("concert_harp"),
        "celtic harp" | "lever harp" => MoanTarget::Solo("celtic_harp"),
        "harp guitar" | "plucked pad" => {
            MoanTarget::Blend("Harp + Guitar", &["classical_guitar", "concert_harp"])
        }

        // Drums & Percussion
        "drum" | "drums" | "drum kit" | "drumkit" | "percussion" | "kit" | "studio drums" => {
            MoanTarget::Solo("studio_kit")
        }
        "rock drums" | "rock kit" => MoanTarget::Solo("rock_kit"),
        "metal drums" | "metal kit" => MoanTarget::Solo("metal_kit"),
        "jazz drums" | "jazz kit" => MoanTarget::Solo("jazz_kit"),
        "extreme drums" | "extreme kit" | "blast drums" => MoanTarget::Solo("extreme_kit"),
        "percussion designer" | "perc designer" | "vibrational percussion" => {
            MoanTarget::Solo("percussion_designer")
        }
        "vocal" | "voice" | "singer" | "soprano" | "pop vocal" => MoanTarget::Solo("soprano_pop"),
        "alto" | "soul vocal" => MoanTarget::Solo("alto_soul"),
        "tenor" | "rock vocal" => MoanTarget::Solo("tenor_rock"),
        "opera" | "opera vocal" => MoanTarget::Solo("opera_diva"),
        "choir" | "chorus" | "vocal choir" => MoanTarget::Solo("choir_ensemble"),
        "chimera" | "chimera vocal" => MoanTarget::Solo("chimera_vocal"),

        // Pianos & Keys
        "piano" | "grand piano" | "acoustic piano" | "keys" | "keyboard" => {
            MoanTarget::Solo("concert_grand")
        }
        "upright piano" | "felt piano" => MoanTarget::Solo("felt_upright"),
        "honky tonk" | "honkytonk" | "saloon piano" => MoanTarget::Solo("honky_tonk"),
        "fortepiano" => MoanTarget::Solo("fortepiano"),
        "rhodes" | "electric piano" | "ep" | "epiano" => MoanTarget::Solo("rhodes"),
        "wurlitzer" | "wurli" => MoanTarget::Solo("wurlitzer"),
        "dream ep" | "dream electric piano" | "studio ep" => MoanTarget::Solo("dream_ep"),
        "modern keys" | "grand ep" => {
            MoanTarget::Blend("Grand + Rhodes", &["concert_grand", "rhodes"])
        }

        // Basses
        "bass" | "electric bass" | "p bass" | "pbass" => MoanTarget::Solo("p_bass"),
        "j bass" | "jbass" | "jazz bass" | "slap bass" => MoanTarget::Solo("j_bass"),
        "musicman" | "stingray" | "mm bass" => MoanTarget::Solo("musicman"),
        "fretless" | "fretless bass" => MoanTarget::Solo("fretless"),
        "upright" | "upright bass" | "standup bass" | "walking bass" | "acoustic bass" => {
            MoanTarget::Solo("upright")
        }
        "violin bass" | "hofner" => MoanTarget::Solo("violin_bass"),
        "6 string bass" | "six string bass" => MoanTarget::Solo("imperial6"),

        // Strings (Solo & PolySWAM Ensembles)
        "violin" | "solo violin" | "fiddle" => MoanTarget::Solo("solo_violin"),
        "viola" | "solo viola" => MoanTarget::Solo("solo_viola"),
        "cello" | "solo cello" => MoanTarget::Solo("solo_cello"),
        "double bass" | "contrabass" => MoanTarget::Solo("solo_bass"),
        "strings" | "string section" | "chamber strings" | "orchestra" | "orchestral strings" => {
            MoanTarget::Ensemble("ChamberStringsMed")
        }
        "violins" | "violin section" => MoanTarget::Solo("sec_violin"),
        "violas" | "viola section" => MoanTarget::Solo("sec_viola"),
        "cellos" | "cello section" => MoanTarget::Solo("sec_cello"),

        // Brass
        "trumpet" | "bb trumpet" => MoanTarget::Solo("bb_trumpet"),
        "c trumpet" => MoanTarget::Solo("c_trumpet"),
        "piccolo trumpet" => MoanTarget::Solo("piccolo_trumpet"),
        "flugelhorn" => MoanTarget::Solo("bb_flugelhorn"),
        "trombone" | "tenor trombone" => MoanTarget::Solo("tenor_trombone"),
        "bass trombone" => MoanTarget::Solo("bass_trombone"),
        "horn" | "french horn" => MoanTarget::Solo("french_horn_f"),
        "euphonium" => MoanTarget::Solo("euphonium"),
        "tuba" => MoanTarget::Solo("contrabass_tuba"),
        "brass" | "brass section" | "orchestral brass" => {
            MoanTarget::Ensemble("OrchestralBrassFull")
        }
        "midnight brass" | "dark brass" => MoanTarget::Ensemble("MidnightBrass"),

        // Woodwinds & Flutes
        "flute" | "concert flute" => MoanTarget::Solo("flute"),
        "piccolo" => MoanTarget::Solo("piccolo"),
        "alto flute" => MoanTarget::Solo("alto_flute"),
        "bass flute" => MoanTarget::Solo("bass_flute"),
        "flute pad" | "pad" | "cinematic pad" => MoanTarget::Ensemble("CinematicFlutePad"),
        "clarinet" => MoanTarget::Solo("bb_clarinet"),
        "bass clarinet" => MoanTarget::Solo("bass_clarinet"),
        "sax" | "saxophone" | "alto sax" => MoanTarget::Solo("alto_sax"),
        "soprano sax" => MoanTarget::Solo("soprano_sax"),
        "tenor sax" => MoanTarget::Solo("tenor_sax"),
        "baritone sax" | "bari sax" => MoanTarget::Solo("baritone_sax"),
        "oboe" => MoanTarget::Solo("oboe"),
        "english horn" | "cor anglais" => MoanTarget::Solo("english_horn"),
        "bassoon" => MoanTarget::Solo("bassoon"),
        "contrabassoon" => MoanTarget::Solo("contrabassoon"),
        "woodwinds" | "winds" => MoanTarget::Ensemble("PastoralLead"),

        // Free-Reeds (Accordion, Bandoneon, Harmonica, Reed Organ)
        "accordion" | "concert accordion" | "musette" => MoanTarget::Solo("accordion"),
        "bandoneon" | "tango" => MoanTarget::Solo("bandoneon"),
        "harmonica" | "blues harp" => MoanTarget::Solo("harmonica"),
        "reed organ" | "harmonium" | "pump organ" => MoanTarget::Solo("reed_organ"),

        // Organs (Tonewheel + Rotary & Pipe Organ)
        "organ" | "tonewheel" | "tonewheel organ" | "electric organ" | "b3" => {
            MoanTarget::Solo("tonewheel_organ")
        }
        "pipe organ" | "church organ" | "cathedral organ" => MoanTarget::Solo("pipe_organ"),

        // Mallets & Hand Percussion
        "marimba" => MoanTarget::Solo("marimba"),
        "vibraphone" | "vibes" => MoanTarget::Solo("vibraphone"),
        "celesta" | "celeste" => MoanTarget::Solo("celesta"),
        "tubular bells" | "bells" | "chimes" => MoanTarget::Solo("tubular_bells"),
        "steelpan" | "steel pan" | "steel drum" | "steel drums" => MoanTarget::Solo("steelpan"),
        "bongos" | "bongo" => MoanTarget::Solo("bongos"),
        "congas" | "conga" | "hand drums" => MoanTarget::Solo("congas"),

        // Didgeridoo (Acoustic Yidaki, Flared Mago, & Acid Drone)
        "didgeridoo" | "yidaki" | "didge" => MoanTarget::Solo("didgeridoo"),
        "mago" | "mago didgeridoo" => MoanTarget::Solo("mago_didgeridoo"),
        "acid didgeridoo" | "acid didge" | "electro didge" => MoanTarget::Solo("acid_didgeridoo"),

        // World & Folk Plucked
        "steel guitar" | "steel string guitar" | "dreadnought" => MoanTarget::Solo("steel_guitar"),
        "12 string" | "12-string" | "twelve string" => MoanTarget::Solo("twelve_string_guitar"),
        "banjo" => MoanTarget::Solo("banjo"),
        "mandolin" => MoanTarget::Solo("mandolin"),
        "sitar" => MoanTarget::Solo("sitar"),
        "koto" => MoanTarget::Solo("koto"),
        "guzheng" => MoanTarget::Solo("guzheng"),
        "oud" => MoanTarget::Solo("oud"),

        // World Winds, Bowed & Hand Percussion
        "bagpipes" | "bagpipe" | "pipes" => MoanTarget::Solo("bagpipes"),
        "shakuhachi" => MoanTarget::Solo("shakuhachi"),
        "pan flute" | "panflute" | "zampona" => MoanTarget::Solo("pan_flute"),
        "erhu" => MoanTarget::Solo("erhu"),
        "tabla" => MoanTarget::Solo("tabla"),
        "djembe" => MoanTarget::Solo("djembe"),

        // Historical/Funk Keys & Orchestral Mallets
        "pianet" | "pianet t" | "orion" => MoanTarget::Solo("pianet_t"),
        "harpsichord" => MoanTarget::Solo("harpsichord"),
        "clavinet" | "clav" => MoanTarget::Solo("clavinet"),
        "timpani" | "kettle drum" => MoanTarget::Solo("timpani"),
        "xylophone" => MoanTarget::Solo("xylophone"),
        "glockenspiel" | "glock" => MoanTarget::Solo("glockenspiel"),
        "kalimba" | "mbira" | "thumb piano" => MoanTarget::Solo("kalimba"),
        "handpan" | "hang" | "hang drum" => MoanTarget::Solo("handpan"),

        // Fallback: substring match against catalog names, then concert_grand
        _ => {
            if let Some(def) = CATALOG.iter().find(|d| {
                d.name.to_lowercase().contains(&q) || d.id.contains(&q.replace(' ', "_"))
            }) {
                MoanTarget::Solo(def.id)
            } else {
                MoanTarget::Solo("concert_grand")
            }
        }
    }
}

/// Adaptive UI complexity tier for SYMP.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UiMode {
    /// 6 curated, musically named macro knobs + preset & morph pad.
    Easy,
    /// Full physical-modeling parameter tree (Performance, Excitation, Resonator,
    /// Mechanics, Space, Tuning) + 5-domain Wear + MPE + PolySWAM Stage/Humanize.
    ProStudio,
}

#[derive(Clone, Debug)]
pub struct EasyMacro {
    pub label: &'static str,
    pub control_id: &'static str,
    pub default_value: f64,
}

/// Complete adaptive UI descriptor exported to SYMP for any loaded instrument.
#[derive(Clone, Debug)]
pub struct AdaptiveUiSchema {
    pub instrument_id: &'static str,
    pub instrument_name: &'static str,
    pub family: &'static str,
    pub range: (u8, u8),
    pub easy_macros: Vec<EasyMacro>,
    pub pro_controls: Vec<ControlSpec>,
}

/// Build the adaptive Easy + Pro Studio UI schema for any catalog instrument.
pub fn build_ui_schema(suite: &Suite) -> AdaptiveUiSchema {
    let def = suite.def();
    let controls = suite.engine().controls();

    // Curated Easy-mode macro candidates per instrument family (every physical effect gets its own knob)
    let wanted: &[(&'static str, &[&'static str])] = match def.family {
        "strings" => &[
            ("Expression", &["expression"]),
            ("Bow Weight", &["bow_pressure"]),
            ("Bow Position", &["bow_position"]),
            ("Vibrato", &["vibrato_depth"]),
            ("Sordino", &["sordino"]),
            ("Tremolo", &["tremolo"]),
            ("Harmonics", &["harmonics"]),
            ("Stage Room", &["room", "ambience"]),
        ],
        "brass" => &[
            ("Expression", &["expression"]),
            ("Vibrato", &["vibrato_depth"]),
            ("Flutter Tongue", &["flutter"]),
            ("Growl", &["growl"]),
            ("Breath Noise", &["breath_noise"]),
            ("Mute", &["mute", "hand_stop"]),
            ("Mute Wah", &["mute_wah"]),
            ("Stage Room", &["room"]),
        ],
        "reeds" => &[
            ("Expression", &["expression"]),
            ("Vibrato", &["vibrato_depth"]),
            ("Flutter Tongue", &["flutter"]),
            ("Growl", &["growl"]),
            ("Subtone", &["subtone"]),
            ("Breath Noise", &["breath_noise", "pad_noise"]),
            ("Formant", &["formant", "formant_shift", "brightness"]),
            ("Stage Room", &["room"]),
        ],
        "flutes" => &[
            ("Expression", &["expression"]),
            ("Vibrato", &["vibrato_depth"]),
            ("Flutter Tongue", &["flutter", "flutter_tongue"]),
            ("Breath Noise", &["breath_noise", "air"]),
            ("Overblow", &["overblow"]),
            ("Jet / Pipe", &["pipe_length", "jet"]),
            ("Stage Room", &["room"]),
        ],
        "basses" => &[
            ("Play Style", &["articulation", "slap"]),
            ("Pluck Position", &["pluck_pos", "pluck_position"]),
            ("String Tone", &["tone", "brightness"]),
            ("Palm Mute", &["muting", "mute"]),
            ("Cabinet / Amp", &["cab", "drive", "amp"]),
            ("Room", &["room"]),
        ],
        "plucked" => &[
            ("Tone / Wood", &["brightness", "tone", "body"]),
            ("Pluck Position", &["pluck_pos", "pluck_position"]),
            ("Damping", &["damping", "damp"]),
            ("Stereo Width", &["width", "stereo_width"]),
            ("Humanize", &["humanize"]),
            ("Hall Reverb", &["room"]),
        ],
        "pianos" => &[
            ("Hammer Tone", &["hammer_hardness", "brightness", "tone"]),
            ("Lid / Body", &["lid", "soundboard", "body"]),
            ("Sympathetic", &["sympathetic", "resonance"]),
            ("Action Noise", &["action_noise", "key_noise"]),
            ("Unison Detune", &["unison", "detune"]),
            ("Hall Reverb", &["room"]),
        ],
        "drums" => &[
            ("Kit Punch", &["punch", "attack", "beater"]),
            ("Snare Wires", &["snare_wires", "wires", "snare_tone"]),
            ("Cymbal Ring", &["cymbal_decay", "overhead", "brightness"]),
            ("Kit Tuning", &["tuning", "pitch"]),
            ("Room Ambience", &["room"]),
            ("Room Size", &["room_size"]),
        ],
        "freereeds" => &[
            ("Bellows Expr", &["expression"]),
            ("Musette", &["musette"]),
            ("Register", &["register"]),
            ("Vibrato", &["vibrato_depth"]),
            ("Bellows Shake", &["bellows_shake"]),
            ("Hand Wah", &["hand_wah"]),
            ("Air Noise", &["air_noise"]),
            ("Stage Room", &["room"]),
        ],
        "organs" => &[
            ("Swell Expr", &["expression"]),
            ("Rotary Speed", &["rotary_speed"]),
            ("Rotary Mix", &["rotary_mix"]),
            ("Tube Drive", &["drive"]),
            ("Drawbar 8'", &["drawbar_fund"]),
            ("Drawbar 16'", &["drawbar_sub"]),
            ("Percussion", &["percussion", "chiff"]),
            ("Hall Reverb", &["room"]),
        ],
        "mallets" => &[
            ("Mallet Tone", &["mallet_hardness"]),
            ("Strike Pos", &["strike_pos"]),
            ("Resonator", &["resonator"]),
            ("Damping", &["damping"]),
            ("Motor Speed", &["motor_speed"]),
            ("Slap / Bloom", &["slap_amount", "bloom"]),
            ("Pitch Glide", &["pitch_glide"]),
            ("Stage Room", &["room"]),
        ],
        "didgeridoo" => &[
            ("Breath", &["expression"]),
            ("Jaw / Vowel", &["jaw"]),
            ("Tongue", &["tongue"]),
            ("Voice", &["voice"]),
            ("Growl", &["growl"]),
            ("Rhythm", &["breath_pattern"]),
            ("Toot", &["toot"]),
            ("Acid Drive", &["acid_drive"]),
        ],
        "world_plucked" => &[
            ("Pick Tone", &["pick_hardness"]),
            ("Pluck Pos", &["pluck_pos"]),
            ("Body Wood", &["body_res"]),
            ("Jawari Buzz", &["jawari_buzz"]),
            ("Sympathetic", &["sympathetic"]),
            ("Course Detune", &["course_detune"]),
            ("Tremolo", &["tremolo"]),
            ("Stage Room", &["room"]),
        ],
        "world_winds" => &[
            ("Breath / Air", &["breath_noise"]),
            ("Drone Level", &["drone_level"]),
            ("Vibrato", &["vibrato_depth"]),
            ("Portamento", &["portamento"]),
            ("Bend / Meri", &["bend_depth"]),
            ("Slap / Tone", &["slap_tone"]),
            ("Brightness", &["brightness"]),
            ("Stage Room", &["room"]),
        ],
        "historic_keys" => &[
            ("Hardness", &["hardness"]),
            ("Brightness", &["brightness"]),
            ("4' Coupler", &["coupler_4ft"]),
            ("Damping", &["damping"]),
            ("Pedal Gliss", &["pedal_gliss"]),
            ("Tine Buzz", &["buzz_tine"]),
            ("Tremolo", &["tremolo"]),
            ("Stage Room", &["room"]),
        ],
        _ => &[],
    };

    let mut easy_macros = Vec::with_capacity(8);
    for &(label, candidates) in wanted {
        if let Some(spec) = candidates
            .iter()
            .find_map(|cand| controls.iter().find(|c| c.id == *cand))
        {
            let val = suite.engine().get_control(spec.id).unwrap_or(0.5);
            easy_macros.push(EasyMacro {
                label,
                control_id: spec.id,
                default_value: val,
            });
        }
    }
    // Fill up to 6 macros from remaining controls if a family has custom ids
    for c in controls {
        if easy_macros.len() >= 6 {
            break;
        }
        if easy_macros.iter().all(|m| m.control_id != c.id) {
            easy_macros.push(EasyMacro {
                label: c.name,
                control_id: c.id,
                default_value: suite.engine().get_control(c.id).unwrap_or(0.5),
            });
        }
    }

    AdaptiveUiSchema {
        instrument_id: def.id,
        instrument_name: def.name,
        family: def.family,
        range: def.range,
        easy_macros,
        pro_controls: controls.to_vec(),
    }
}

fn group_name(g: ControlGroup) -> &'static str {
    match g {
        ControlGroup::Performance => "Performance",
        ControlGroup::Excitation => "Excitation",
        ControlGroup::Resonator => "Resonator",
        ControlGroup::Mechanics => "Mechanics",
        ControlGroup::Space => "Space",
        ControlGroup::Tuning => "Tuning",
    }
}

impl AdaptiveUiSchema {
    /// Zero-dependency JSON export for SYMP / Moan UI frontends.
    pub fn to_json(&self) -> String {
        let mut s = String::with_capacity(2048);
        s.push_str("{\"id\":\"");
        s.push_str(self.instrument_id);
        s.push_str("\",\"name\":\"");
        s.push_str(self.instrument_name);
        s.push_str("\",\"family\":\"");
        s.push_str(self.family);
        s.push_str("\",\"range\":[");
        s.push_str(&self.range.0.to_string());
        s.push(',');
        s.push_str(&self.range.1.to_string());
        s.push_str("],\"easy\":[");
        for (i, m) in self.easy_macros.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str("{\"label\":\"");
            s.push_str(m.label);
            s.push_str("\",\"id\":\"");
            s.push_str(m.control_id);
            s.push_str("\",\"default\":");
            s.push_str(&format!("{:.3}", m.default_value));
            s.push('}');
        }
        s.push_str("],\"pro\":[");
        for (i, c) in self.pro_controls.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str("{\"id\":\"");
            s.push_str(c.id);
            s.push_str("\",\"name\":\"");
            s.push_str(c.name);
            s.push_str("\",\"group\":\"");
            s.push_str(group_name(c.group));
            s.push_str("\",\"nrpn\":");
            s.push_str(&i.to_string());
            s.push_str(",\"cc\":");
            match c.cc {
                Some(cc) => s.push_str(&cc.to_string()),
                None => s.push_str("null"),
            }
            s.push_str(",\"bipolar\":");
            s.push_str(if c.bipolar { "true" } else { "false" });
            s.push('}');
        }
        s.push_str("]}");
        s
    }
}

/// One hosted PMS instance inside a multi-instance [`PmsRack`].
pub enum PmsInstance {
    Solo(Suite),
    Ensemble(Ensemble),
    Blender(PresetBlender),
}

impl PmsInstance {
    pub fn midi(&mut self, msg: &[u8]) {
        match self {
            PmsInstance::Solo(s) => s.midi(msg),
            PmsInstance::Ensemble(e) => e.midi(msg),
            PmsInstance::Blender(b) => {
                let Some(&st) = msg.first() else { return };
                let d1 = msg.get(1).copied().unwrap_or(0) & 127;
                let d2 = msg.get(2).copied().unwrap_or(0) & 127;
                match st & 0xF0 {
                    0x90 if d2 > 0 => b.note_on(d1, d2),
                    0x80 | 0x90 => b.note_off_velocity(d1, d2),
                    0xB0 => b.control_change(d1, d2),
                    0xE0 => b.pitch_bend(((d2 as u16) << 7) | d1 as u16),
                    0xD0 => b.channel_pressure(d1 as f64 / 127.0),
                    _ => {}
                }
            }
        }
    }

    pub fn render(&mut self, l: &mut [f32], r: &mut [f32]) {
        match self {
            PmsInstance::Solo(s) => s.render(l, r),
            PmsInstance::Ensemble(e) => e.render(l, r),
            PmsInstance::Blender(b) => b.render(l, r),
        }
    }

    pub fn set_wear(&mut self, wear: Wear) {
        match self {
            PmsInstance::Solo(s) => s.set_wear(wear),
            PmsInstance::Ensemble(e) => e.set_wear(wear.amount, wear.seed),
            PmsInstance::Blender(b) => b.set_wear(wear),
        }
    }

    pub fn panic(&mut self) {
        match self {
            PmsInstance::Solo(s) => s.panic(),
            PmsInstance::Ensemble(e) => {
                for note in 0..128u8 {
                    e.engine.note_off(note);
                }
            }
            PmsInstance::Blender(b) => b.panic(),
        }
    }
}

pub struct RackSlot {
    pub name: String,
    /// `None` = Omni (receives all channels), `Some(0..=15)` = specific MIDI channel.
    pub midi_channel: Option<u8>,
    pub gain: f32,
    pub pan: f32,
    pub mute: bool,
    pub solo: bool,
    pub room_send: f32,
    pub instance: PmsInstance,
}

/// Multi-instance, non-POSIX studio rack for SYMP / Moan on Sexos.
///
/// Hosts arbitrary concurrent solo instruments, polyphonic ensembles, and blended hybrids,
/// routing MIDI by channel, mixing through a shared master studio stage, and soft-limiting
/// with zero heap allocations in `render()`.
pub struct PmsRack {
    fs: f64,
    seed: u64,
    slots: Vec<RackSlot>,
    master_room: StageAmbience,
    master_gain: f32,
    tmp_l: [f32; RACK_SCRATCH],
    tmp_r: [f32; RACK_SCRATCH],
    send_l: [f32; RACK_SCRATCH],
    send_r: [f32; RACK_SCRATCH],
}

impl PmsRack {
    pub fn new(fs: f64, seed: u64) -> Self {
        let mut master_room = StageAmbience::new(fs);
        master_room.amount = 1.0; // wet-only bus send
        master_room.room_size = 0.85;
        master_room.mic_spread = 0.80;
        master_room.update();
        Self {
            fs,
            seed,
            slots: Vec::new(),
            master_room,
            master_gain: 1.0,
            tmp_l: [0.0; RACK_SCRATCH],
            tmp_r: [0.0; RACK_SCRATCH],
            send_l: [0.0; RACK_SCRATCH],
            send_r: [0.0; RACK_SCRATCH],
        }
    }

    /// Spawn the default PMS instrument for any Moan query (`"guitar"`, `"drum"`, `"strings"`, etc.)
    /// and attach it to a new rack slot. Returns the slot index.
    pub fn add_moan_default(&mut self, query: &str, midi_channel: Option<u8>) -> usize {
        let idx = self.slots.len();
        let slot_seed = self.seed.wrapping_add((idx as u64 + 1) * 0x517C_C1B7);
        let instance = match resolve_moan_default(query) {
            MoanTarget::Solo(id) => {
                PmsInstance::Solo(Suite::new(id, self.fs, slot_seed).expect("valid catalog id"))
            }
            MoanTarget::Ensemble(name) => {
                let preset = Ensemble::find_preset(name)
                    .unwrap_or_else(EnsemblePreset::chamber_strings_med);
                PmsInstance::Ensemble(Ensemble::new(preset, self.fs, slot_seed))
            }
            MoanTarget::Blend(_, ids) => {
                let cfgs: Vec<BlendLayerConfig> =
                    ids.iter().map(|&id| BlendLayerConfig::new(id)).collect();
                PmsInstance::Blender(
                    PresetBlender::new(&cfgs, self.fs, slot_seed).expect("valid blend layers"),
                )
            }
        };
        self.slots.push(RackSlot {
            name: query.to_string(),
            midi_channel,
            gain: 1.0,
            pan: 0.0,
            mute: false,
            solo: false,
            room_send: 0.12,
            instance,
        });
        idx
    }

    pub fn add_slot(&mut self, slot: RackSlot) -> usize {
        let idx = self.slots.len();
        self.slots.push(slot);
        idx
    }

    pub fn slot(&self, idx: usize) -> Option<&RackSlot> {
        self.slots.get(idx)
    }

    pub fn slot_mut(&mut self, idx: usize) -> Option<&mut RackSlot> {
        self.slots.get_mut(idx)
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Dispatch a raw MIDI message to every matching slot (by channel or omni).
    pub fn midi(&mut self, msg: &[u8]) {
        let Some(&st) = msg.first() else { return };
        let ch = st & 0x0F;
        for slot in &mut self.slots {
            if slot.midi_channel.is_none() || slot.midi_channel == Some(ch) {
                slot.instance.midi(msg);
            }
        }
    }

    pub fn panic_all(&mut self) {
        for slot in &mut self.slots {
            slot.instance.panic();
        }
    }

    /// Render all active rack instances into stereo output buffers (zero heap allocations).
    pub fn render(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        let total = out_l.len().min(out_r.len());
        out_l[..total].fill(0.0);
        out_r[..total].fill(0.0);

        let any_solo = self.slots.iter().any(|s| s.solo);
        let mut offset = 0;
        while offset < total {
            let chunk = RACK_SCRATCH.min(total - offset);
            self.send_l[..chunk].fill(0.0);
            self.send_r[..chunk].fill(0.0);

            for slot in &mut self.slots {
                if slot.mute || (any_solo && !slot.solo) {
                    continue;
                }
                slot.instance.render(&mut self.tmp_l[..chunk], &mut self.tmp_r[..chunk]);
                let pan = slot.pan.clamp(-1.0, 1.0);
                let g_l = slot.gain * (1.0 - 0.5 * pan.max(0.0));
                let g_r = slot.gain * (1.0 + 0.5 * pan.min(0.0));
                let send = slot.room_send.clamp(0.0, 1.0);
                for i in 0..chunk {
                    let sl = self.tmp_l[i] * g_l;
                    let sr = self.tmp_r[i] * g_r;
                    out_l[offset + i] += sl;
                    out_r[offset + i] += sr;
                    if send > 1e-4 {
                        self.send_l[i] += sl * send;
                        self.send_r[i] += sr * send;
                    }
                }
            }

            // Shared master stage return + soft limiter
            for i in 0..chunk {
                let (wl, wr) = self
                    .master_room
                    .process_stereo(self.send_l[i] as f64, self.send_r[i] as f64);
                // StageAmbience returns dry+wet; subtract dry send so bus adds pure ambience
                let wet_l = (wl as f32 - self.send_l[i]) * 0.5;
                let wet_r = (wr as f32 - self.send_r[i]) * 0.5;
                out_l[offset + i] = limit((out_l[offset + i] + wet_l) * self.master_gain);
                out_r[offset + i] = limit((out_r[offset + i] + wet_r) * self.master_gain);
            }
            offset += chunk;
        }
    }
}

#[inline]
fn limit(x: f32) -> f32 {
    let a = x.abs();
    if a <= 0.88 {
        x
    } else {
        x.signum() * (0.88 + 0.11 * ((a - 0.88) / 0.11).tanh())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FS: f64 = 48_000.0;

    #[test]
    fn moan_defaults_resolve_everyday_names() {
        assert_eq!(resolve_moan_default("guitar"), MoanTarget::Solo("classical_guitar"));
        assert_eq!(resolve_moan_default("drum"), MoanTarget::Solo("studio_kit"));
        assert_eq!(resolve_moan_default("piano"), MoanTarget::Solo("concert_grand"));
        assert_eq!(resolve_moan_default("bass"), MoanTarget::Solo("p_bass"));
        assert_eq!(resolve_moan_default("strings"), MoanTarget::Ensemble("ChamberStringsMed"));
        assert_eq!(resolve_moan_default("brass"), MoanTarget::Ensemble("OrchestralBrassFull"));
    }

    #[test]
    fn multi_instance_rack_plays_guitar_drums_and_strings_simultaneously() {
        let mut rack = PmsRack::new(FS, 2026);
        let g = rack.add_moan_default("guitar", Some(0));
        let d = rack.add_moan_default("drum", Some(9));
        let s = rack.add_moan_default("strings", Some(1));
        assert_eq!((g, d, s), (0, 1, 2));

        rack.midi(&[0x90, 64, 100]); // ch 0: guitar E4
        rack.midi(&[0x99, 36, 110]); // ch 9: studio kick
        rack.midi(&[0x91, 60, 96]);  // ch 1: chamber strings C4

        let (mut l, mut r) = (vec![0.0_f32; 14_400], vec![0.0_f32; 14_400]);
        rack.render(&mut l, &mut r);
        assert!(l.iter().chain(&r).all(|x| x.is_finite() && x.abs() <= 1.0));
        let rms = (l.iter().map(|x| x * x).sum::<f32>() / l.len() as f32).sqrt();
        assert!(rms > 0.01, "multi-instance rack too quiet: {rms}");
        rack.panic_all();
    }

    #[test]
    fn adaptive_ui_schema_builds_for_every_catalog_instrument() {
        for def in CATALOG {
            let suite = Suite::new(def.id, FS, 1).unwrap();
            let schema = build_ui_schema(&suite);
            assert!(!schema.easy_macros.is_empty(), "{} has no easy macros", def.id);
            assert!(!schema.pro_controls.is_empty(), "{} has no pro controls", def.id);
            let json = schema.to_json();
            assert!(json.starts_with("{\"id\":\"") && json.ends_with("]}"));
        }
    }
}
