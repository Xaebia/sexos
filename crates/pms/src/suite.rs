//! The whole suite as one instrument: catalog, program changes and the MIDI layer
//! that every engine shares.
//!
//! MIDI layer, in order:
//!   - `learn` remaps (any CC -> any control id of the loaded instrument)
//!   - universal CCs (below), identical on every instrument
//!   - NRPN: MSB 0 = control table index; MSB 1 = universal slot (14-bit values)
//!   - RPN 0/1/2 bend range, fine and coarse tuning
//!   - everything else goes to the engine's own CC map
//!   - MPE (lower zone): per-channel bend, pressure and timbre
//!
//! | CC  | Universal control          | CC  | Universal control               |
//! |-----|----------------------------|-----|---------------------------------|
//! | 102 | Wear (master)              | 108 | Which individual (wear seed)    |
//! | 103 | Wear: tuning trim          | 109 | Velocity curve (64 = linear)    |
//! | 104 | Wear: exciter trim         | 110 | A4 tuning 392..466 Hz           |
//! | 105 | Wear: loss trim            | 111 | Temperament preset              |
//! | 106 | Wear: noise trim           | 112 | Aftertouch target               |
//! | 107 | Wear: structure trim       |     |                                 |

use crate::bass::{BassKind, BassSynth};
use crate::bowed_string::{InstrumentKind, MicroTuningPreset};
use crate::didgeridoo::{DidgeridooKind, DidgeridooSynth};
use crate::drums::{DrumKitPreset, DrumKitSynth};
use crate::flute::{FluteKind, FluteSynth};
use crate::freereed::{FreeReedKind, FreeReedSynth};
use crate::historic_keys::{HistoricKeyKind, HistoricKeySynth};
use crate::instrument::PmsInstrument;
use crate::mallet::{MalletKind, MalletSynth};
use crate::midi::StringsSynth;
use crate::organ::{OrganKind, OrganSynth};
use crate::percussion_designer::{PercDesignerPreset, PercussionDesigner};
use crate::piano::{PianoKind, PianoSynth};
use crate::plucked::{PluckedKind, PluckedSynth};
use crate::reed::{ReedKind, ReedSynth};
use crate::trumpet::{BrassKind, TrumpetSynth};
use crate::vocal::{VocalSynth, VocalVoiceKind};
use crate::wear::{Wear, WEAR_DOMAINS};
use crate::world_plucked::{WorldPluckedKind, WorldPluckedSynth};
use crate::world_winds::{WorldWindKind, WorldWindSynth};

#[derive(Clone, Copy, Debug)]
enum Make {
    Strings(InstrumentKind, bool),
    Brass(BrassKind),
    Reed(ReedKind),
    Flute(FluteKind),
    Bass(BassKind),
    Plucked(PluckedKind),
    Piano(PianoKind),
    Drums(DrumKitPreset),
    FreeReed(FreeReedKind),
    Organ(OrganKind),
    Mallet(MalletKind),
    Didgeridoo(DidgeridooKind),
    WorldPlucked(WorldPluckedKind),
    WorldWind(WorldWindKind),
    HistoricKey(HistoricKeyKind),
    PercussionDesigner(PercDesignerPreset),
    Vocal(VocalVoiceKind),
}

#[derive(Clone, Copy, Debug)]
pub struct InstrumentDef {
    pub id: &'static str,
    pub name: &'static str,
    pub family: &'static str,
    /// Sounding MIDI range.
    pub range: (u8, u8),
    make: Make,
}

const fn d(id: &'static str, name: &'static str, family: &'static str, lo: u8, hi: u8, make: Make) -> InstrumentDef {
    InstrumentDef { id, name, family, range: (lo, hi), make }
}

/// Catalog order is the MIDI program number, so only ever append.
pub static CATALOG: &[InstrumentDef] = &[
    d("solo_violin", "Solo Violin", "strings", 55, 103, Make::Strings(InstrumentKind::Violin, false)),
    d("solo_viola", "Solo Viola", "strings", 48, 91, Make::Strings(InstrumentKind::Viola, false)),
    d("solo_cello", "Solo Cello", "strings", 36, 84, Make::Strings(InstrumentKind::Cello, false)),
    d("solo_bass", "Solo Double Bass", "strings", 28, 67, Make::Strings(InstrumentKind::Bass, false)),
    d("sec_violin", "Violin Section", "strings", 55, 103, Make::Strings(InstrumentKind::Violin, true)),
    d("sec_viola", "Viola Section", "strings", 48, 91, Make::Strings(InstrumentKind::Viola, true)),
    d("sec_cello", "Cello Section", "strings", 36, 84, Make::Strings(InstrumentKind::Cello, true)),
    d("sec_bass", "Bass Section", "strings", 28, 67, Make::Strings(InstrumentKind::Bass, true)),
    d("bb_trumpet", "Bb Trumpet", "brass", 52, 86, Make::Brass(BrassKind::BbTrumpet)),
    d("c_trumpet", "C Trumpet", "brass", 54, 88, Make::Brass(BrassKind::CTrumpet)),
    d("piccolo_trumpet", "Piccolo Trumpet", "brass", 62, 93, Make::Brass(BrassKind::PiccoloTrumpet)),
    d("bb_flugelhorn", "Bb Flugelhorn", "brass", 52, 84, Make::Brass(BrassKind::BbFlugelhorn)),
    d("eb_flugelhorn", "Eb Flugelhorn", "brass", 55, 89, Make::Brass(BrassKind::EbFlugelhorn)),
    d("alto_trombone", "Alto Trombone", "brass", 45, 77, Make::Brass(BrassKind::AltoTrombone)),
    d("tenor_trombone", "Tenor Trombone", "brass", 34, 74, Make::Brass(BrassKind::TenorTrombone)),
    d("tenor_bass_trombone", "Tenor-Bass Trombone", "brass", 34, 72, Make::Brass(BrassKind::TenorBassTrombone)),
    d("bass_trombone", "Bass Trombone", "brass", 29, 70, Make::Brass(BrassKind::BassTrombone)),
    d("double_bass_trombone", "Contrabass Trombone", "brass", 24, 65, Make::Brass(BrassKind::DoubleBassTrombone)),
    d("french_horn_f", "French Horn in F", "brass", 35, 77, Make::Brass(BrassKind::FrenchHornF)),
    d("french_horn_bb", "French Horn in Bb", "brass", 35, 81, Make::Brass(BrassKind::FrenchHornBb)),
    d("euphonium", "Euphonium", "brass", 34, 74, Make::Brass(BrassKind::Euphonium)),
    d("bass_tuba", "Tuba in Eb", "brass", 24, 65, Make::Brass(BrassKind::BassTuba)),
    d("contrabass_tuba", "Bass Tuba", "brass", 22, 60, Make::Brass(BrassKind::ContrabassTuba)),
    d("bb_clarinet", "Bb Clarinet", "reeds", 50, 94, Make::Reed(ReedKind::BbClarinet)),
    d("eb_clarinet", "Eb Clarinet", "reeds", 55, 99, Make::Reed(ReedKind::EbClarinet)),
    d("bass_clarinet", "Bass Clarinet", "reeds", 34, 79, Make::Reed(ReedKind::BassClarinet)),
    d("soprano_sax", "Soprano Sax", "reeds", 56, 88, Make::Reed(ReedKind::SopranoSax)),
    d("alto_sax", "Alto Sax", "reeds", 49, 83, Make::Reed(ReedKind::AltoSax)),
    d("tenor_sax", "Tenor Sax", "reeds", 44, 78, Make::Reed(ReedKind::TenorSax)),
    d("baritone_sax", "Baritone Sax", "reeds", 36, 71, Make::Reed(ReedKind::BaritoneSax)),
    d("oboe", "Oboe", "reeds", 58, 91, Make::Reed(ReedKind::Oboe)),
    d("english_horn", "English Horn", "reeds", 52, 84, Make::Reed(ReedKind::EnglishHorn)),
    d("bassoon", "Bassoon", "reeds", 34, 76, Make::Reed(ReedKind::Bassoon)),
    d("contrabassoon", "Contrabassoon", "reeds", 22, 58, Make::Reed(ReedKind::Contrabassoon)),
    d("flute", "Concert Flute", "flutes", 59, 98, Make::Flute(FluteKind::Concert)),
    d("piccolo", "Piccolo", "flutes", 74, 108, Make::Flute(FluteKind::Piccolo)),
    d("alto_flute", "Alto Flute", "flutes", 55, 91, Make::Flute(FluteKind::Alto)),
    d("bass_flute", "Bass Flute", "flutes", 48, 84, Make::Flute(FluteKind::Bass)),
    d("variflute", "Borealis Flute", "flutes", 55, 98, Make::Flute(FluteKind::VariFlute)),
    d("p_bass", "P-Bass", "basses", 28, 67, Make::Bass(BassKind::PBass)),
    d("j_bass", "J-Bass", "basses", 28, 67, Make::Bass(BassKind::JBass)),
    d("musicman", "MM Bass", "basses", 28, 67, Make::Bass(BassKind::MusicMan)),
    d("fretless", "Fretless Bass", "basses", 28, 67, Make::Bass(BassKind::Fretless)),
    d("upright", "Upright Bass", "basses", 28, 67, Make::Bass(BassKind::Upright)),
    d("violin_bass", "Violin Bass", "basses", 28, 67, Make::Bass(BassKind::ViolinBass)),
    d("imperial6", "6-String Bass", "basses", 23, 72, Make::Bass(BassKind::Imperial6)),
    d("concert_harp", "Concert Harp", "plucked", 23, 103, Make::Plucked(PluckedKind::ConcertHarp)),
    d("celtic_harp", "Celtic Harp", "plucked", 36, 93, Make::Plucked(PluckedKind::CelticHarp)),
    d("classical_guitar", "Classical Guitar", "plucked", 40, 83, Make::Plucked(PluckedKind::ClassicalGuitar)),
    d("guitar_arpeggios", "Fingerpicked Guitar", "plucked", 40, 83, Make::Plucked(PluckedKind::GuitarArpeggios)),
    d("concert_grand", "Concert Grand", "pianos", 21, 108, Make::Piano(PianoKind::ConcertGrand)),
    d("felt_upright", "Felt Upright", "pianos", 21, 108, Make::Piano(PianoKind::FeltUpright)),
    d("honky_tonk", "Honky-Tonk", "pianos", 21, 108, Make::Piano(PianoKind::HonkyTonk)),
    d("fortepiano", "Fortepiano", "pianos", 29, 89, Make::Piano(PianoKind::Fortepiano)),
    d("rhodes", "Tine Electric Piano", "pianos", 28, 100, Make::Piano(PianoKind::Rhodes)),
    d("wurlitzer", "Reed Electric Piano", "pianos", 33, 96, Make::Piano(PianoKind::Wurlitzer)),
    d("studio_kit", "Studio Maple Kit", "drums", 35, 59, Make::Drums(DrumKitPreset::StudioMaple)),
    d("rock_kit", "Rock Birch Kit", "drums", 35, 59, Make::Drums(DrumKitPreset::RockBirch)),
    d("metal_kit", "Metal Kit", "drums", 35, 59, Make::Drums(DrumKitPreset::MetalPunch)),
    d("jazz_kit", "Jazz Bop Kit", "drums", 35, 59, Make::Drums(DrumKitPreset::JazzBop)),
    d("extreme_kit", "Extreme Kit", "drums", 35, 59, Make::Drums(DrumKitPreset::ExtremeBlast)),
    d("accordion", "Concert Accordion", "freereeds", 41, 89, Make::FreeReed(FreeReedKind::Accordion)),
    d("bandoneon", "Tango Bandoneon", "freereeds", 36, 84, Make::FreeReed(FreeReedKind::Bandoneon)),
    d("harmonica", "Chromatic Harmonica", "freereeds", 60, 96, Make::FreeReed(FreeReedKind::Harmonica)),
    d("reed_organ", "Pump Reed Organ", "freereeds", 36, 84, Make::FreeReed(FreeReedKind::ReedOrgan)),
    d("tonewheel_organ", "Tonewheel Organ", "organs", 36, 96, Make::Organ(OrganKind::TonewheelOrgan)),
    d("pipe_organ", "Cathedral Pipe Organ", "organs", 24, 96, Make::Organ(OrganKind::PipeOrgan)),
    d("marimba", "Rosewood Marimba", "mallets", 45, 96, Make::Mallet(MalletKind::Marimba)),
    d("vibraphone", "Motor Vibraphone", "mallets", 53, 89, Make::Mallet(MalletKind::Vibraphone)),
    d("celesta", "Concert Celesta", "mallets", 60, 108, Make::Mallet(MalletKind::Celesta)),
    d("tubular_bells", "Tubular Bells", "mallets", 60, 79, Make::Mallet(MalletKind::TubularBells)),
    d("steelpan", "Steelpan Drums", "mallets", 60, 84, Make::Mallet(MalletKind::Steelpan)),
    d("bongos", "Acoustic Bongos", "mallets", 60, 67, Make::Mallet(MalletKind::Bongos)),
    d("congas", "Acoustic Congas", "mallets", 55, 64, Make::Mallet(MalletKind::Congas)),
    d("didgeridoo", "Yidaki Didgeridoo", "didgeridoo", 31, 55, Make::Didgeridoo(DidgeridooKind::Yidaki)),
    d("mago_didgeridoo", "Mago Flared Didgeridoo", "didgeridoo", 34, 58, Make::Didgeridoo(DidgeridooKind::Mago)),
    d("acid_didgeridoo", "Acid Resonant Didgeridoo", "didgeridoo", 28, 59, Make::Didgeridoo(DidgeridooKind::AcidDidge)),
    // World & Folk Plucked (8)
    d("steel_guitar", "Steel-String Acoustic Guitar", "world_plucked", 40, 84, Make::WorldPlucked(WorldPluckedKind::SteelGuitar)),
    d("twelve_string_guitar", "12-String Acoustic Guitar", "world_plucked", 40, 84, Make::WorldPlucked(WorldPluckedKind::TwelveString)),
    d("banjo", "5-String Bluegrass Banjo", "world_plucked", 50, 86, Make::WorldPlucked(WorldPluckedKind::Banjo)),
    d("mandolin", "Bluegrass Mandolin", "world_plucked", 55, 93, Make::WorldPlucked(WorldPluckedKind::Mandolin)),
    d("sitar", "Concert Sitar", "world_plucked", 45, 84, Make::WorldPlucked(WorldPluckedKind::Sitar)),
    d("koto", "Japanese 13-String Koto", "world_plucked", 48, 86, Make::WorldPlucked(WorldPluckedKind::Koto)),
    d("guzheng", "Chinese 21-String Guzheng", "world_plucked", 43, 91, Make::WorldPlucked(WorldPluckedKind::Guzheng)),
    d("oud", "Middle-Eastern Oud", "world_plucked", 41, 79, Make::WorldPlucked(WorldPluckedKind::Oud)),
    // World Winds, Bowed & Hand Percussion (6)
    d("bagpipes", "Great Highland Bagpipes", "world_winds", 55, 81, Make::WorldWind(WorldWindKind::Bagpipes)),
    d("shakuhachi", "Japanese Shakuhachi", "world_winds", 60, 91, Make::WorldWind(WorldWindKind::Shakuhachi)),
    d("pan_flute", "Andean Pan Flute", "world_winds", 55, 91, Make::WorldWind(WorldWindKind::PanFlute)),
    d("erhu", "Chinese Erhu", "world_winds", 62, 96, Make::WorldWind(WorldWindKind::Erhu)),
    d("tabla", "Indian Tabla", "world_winds", 36, 72, Make::WorldWind(WorldWindKind::Tabla)),
    d("djembe", "West African Djembe", "world_winds", 36, 72, Make::WorldWind(WorldWindKind::Djembe)),
    // Historical/Funk Keys & Orchestral Mallets (8)
    d("pianet_t", "Pianet T (Orion)", "historic_keys", 36, 96, Make::HistoricKey(HistoricKeyKind::PianetT)),
    d("harpsichord", "French Harpsichord", "historic_keys", 29, 89, Make::HistoricKey(HistoricKeyKind::Harpsichord)),
    d("clavinet", "Funk Clavinet D6", "historic_keys", 36, 96, Make::HistoricKey(HistoricKeyKind::Clavinet)),
    d("timpani", "Orchestral Timpani", "historic_keys", 36, 57, Make::HistoricKey(HistoricKeyKind::Timpani)),
    d("xylophone", "Concert Xylophone", "historic_keys", 53, 96, Make::HistoricKey(HistoricKeyKind::Xylophone)),
    d("glockenspiel", "Orchestral Glockenspiel", "historic_keys", 67, 103, Make::HistoricKey(HistoricKeyKind::Glockenspiel)),
    d("kalimba", "African Kalimba", "historic_keys", 55, 88, Make::HistoricKey(HistoricKeyKind::Kalimba)),
    d("handpan", "Handpan / Hang Drum", "historic_keys", 50, 74, Make::HistoricKey(HistoricKeyKind::Handpan)),
    d("dream_ep", "Dream Electric Piano", "pianos", 21, 108, Make::Piano(PianoKind::DreamEp)),
    d("percussion_designer", "Percussion Designer", "drums", 24, 96, Make::PercussionDesigner(PercDesignerPreset::Snare1)),
    // Human Voice Physical Modeling (Chimera V2 / Reference Vocal Engine Parity)
    d("soprano_pop", "Soprano Pop Vocal", "vocals", 55, 88, Make::Vocal(VocalVoiceKind::SopranoPop)),
    d("alto_soul", "Alto Soul Vocal", "vocals", 50, 81, Make::Vocal(VocalVoiceKind::AltoSoul)),
    d("tenor_rock", "Tenor Rock Vocal", "vocals", 45, 76, Make::Vocal(VocalVoiceKind::TenorRock)),
    d("opera_diva", "Opera Diva Vocal", "vocals", 57, 91, Make::Vocal(VocalVoiceKind::OperaDiva)),
    d("choir_ensemble", "Choir Ensemble", "vocals", 40, 84, Make::Vocal(VocalVoiceKind::ChoirEnsemble)),
    d("chimera_vocal", "Chimera V2 Vocal Synth", "vocals", 36, 91, Make::Vocal(VocalVoiceKind::ChimeraHybrid)),
];

impl InstrumentDef {
    pub fn find(id: &str) -> Option<&'static InstrumentDef> {
        CATALOG.iter().find(|x| x.id == id)
    }

    pub fn build(&self, fs: f64, seed: u64) -> Box<dyn PmsInstrument> {
        let engine = self.engine(fs, seed);
        match crate::voicing::table(self.id) {
            Some(v) => Box::new(crate::voicing::Voiced::wrap(engine, v, fs, seed)),
            None => engine,
        }
    }

    /// The bare physics, without its voicing.
    pub fn engine(&self, fs: f64, seed: u64) -> Box<dyn PmsInstrument> {
        match self.make {
            Make::Strings(k, section) => {
                let n = if section { k.default_section_players() } else { 1 };
                Box::new(StringsSynth::new(k, fs, n, seed))
            }
            Make::Brass(k) => Box::new(TrumpetSynth::new(k, fs, seed)),
            Make::Reed(k) => Box::new(ReedSynth::new(k, fs, seed)),
            Make::Flute(k) => Box::new(FluteSynth::with_kind(k, fs, seed)),
            Make::Bass(k) => Box::new(BassSynth::new(k, fs, seed)),
            Make::Plucked(k) => Box::new(PluckedSynth::new(fs, k, seed)),
            Make::Piano(k) => Box::new(PianoSynth::new(k, fs, 32, seed)),
            Make::Drums(k) => Box::new(DrumKitSynth::new(k, fs, seed)),
            Make::FreeReed(k) => Box::new(FreeReedSynth::new(k, fs, seed)),
            Make::Organ(k) => Box::new(OrganSynth::new(k, fs, seed)),
            Make::Mallet(k) => Box::new(MalletSynth::new(k, fs, seed)),
            Make::Didgeridoo(k) => Box::new(DidgeridooSynth::with_kind(k, fs, seed)),
            Make::WorldPlucked(k) => Box::new(WorldPluckedSynth::new(k, fs, seed)),
            Make::WorldWind(k) => Box::new(WorldWindSynth::new(k, fs)),
            Make::HistoricKey(k) => Box::new(HistoricKeySynth::new(k, fs, seed)),
            Make::PercussionDesigner(p) => Box::new(PercussionDesigner::new(p, fs, seed)),
            Make::Vocal(v) => Box::new(VocalSynth::new(v, fs, seed)),
        }
    }
}

pub const CC_WEAR: u8 = 102;
pub const CC_WEAR_TRIM0: u8 = 103;
pub const CC_WEAR_SEED: u8 = 108;
pub const CC_VELOCITY_CURVE: u8 = 109;
pub const CC_TUNING_A4: u8 = 110;
pub const CC_TEMPERAMENT: u8 = 111;
pub const CC_PRESSURE_TARGET: u8 = 112;

const TEMPERAMENTS: [MicroTuningPreset; 6] = [
    MicroTuningPreset::Equal,
    MicroTuningPreset::JustMajor,
    MicroTuningPreset::Pythagorean,
    MicroTuningPreset::MaqamRast,
    MicroTuningPreset::MaqamBayati,
    MicroTuningPreset::MaqamHijaz,
];

#[derive(Clone, Copy, PartialEq)]
enum ParamSel {
    None,
    Rpn(u16),
    Nrpn(u16),
}

pub struct Suite {
    fs: f64,
    seed: u64,
    def: &'static InstrumentDef,
    external: bool,
    engine: Box<dyn PmsInstrument>,
    wear: Wear,
    a4: f64,
    fine_cents: f64,
    coarse_st: i32,
    temperament: usize,
    vel_gamma: f64,
    /// None = the engine's native aftertouch response.
    pressure_target: Option<usize>,
    learn: [Option<&'static str>; 128],
    sel: ParamSel,
    data_msb: u8,
    mpe_members: u8,
    mpe_note: [Option<u8>; 16],
    mpe_bend: [f64; 16],
    mpe_bend_range: f64,
    bend_range: f64,
    /// True once external CC2 (breath) or CC11 (expression) is received.
    seen_expr_cc: bool,
}

impl Suite {
    pub fn new(id: &str, fs: f64, seed: u64) -> Option<Self> {
        let def = InstrumentDef::find(id)?;
        Some(Self {
            fs,
            seed,
            def,
            external: false,
            engine: def.build(fs, seed),
            wear: Wear::default(),
            a4: 440.0,
            fine_cents: 0.0,
            coarse_st: 0,
            temperament: 0,
            vel_gamma: 1.0,
            pressure_target: None,
            learn: [None; 128],
            sel: ParamSel::None,
            data_msb: 0,
            mpe_members: 0,
            mpe_note: [None; 16],
            mpe_bend: [0.0; 16],
            mpe_bend_range: 48.0,
            bend_range: 2.0,
            seen_expr_cc: false,
        })
    }

    pub fn def(&self) -> &'static InstrumentDef {
        self.def
    }
    pub fn engine(&self) -> &dyn PmsInstrument {
        self.engine.as_ref()
    }
    pub fn engine_mut(&mut self) -> &mut dyn PmsInstrument {
        self.engine.as_mut()
    }
    pub fn wear(&self) -> Wear {
        self.wear
    }

    /// Swap the loaded instrument, keeping wear, tuning and velocity settings.
    pub fn load(&mut self, def: &'static InstrumentDef) {
        self.def = def;
        self.external = false;
        self.engine = def.build(self.fs, self.seed);
        self.learn = [None; 128];
        self.pressure_target = None;
        self.mpe_note = [None; 16];
        self.seen_expr_cc = false;
        self.engine.set_bend_range(self.bend_range);
        if !self.wear.is_mint() {
            self.engine.set_wear(self.wear);
        }
        self.apply_tuning();
        if self.temperament != 0 {
            self.engine.set_micro_tuning(TEMPERAMENTS[self.temperament].cents());
        }
    }

    /// Swap the loaded instrument for an external [`PmsInstrument`] (such as `pms-choir`),
    /// keeping wear, tuning, temperament and velocity settings.
    pub fn load_external(&mut self, engine: Box<dyn PmsInstrument>) {
        self.external = true;
        self.engine = engine;
        self.learn = [None; 128];
        self.pressure_target = None;
        self.mpe_note = [None; 16];
        self.seen_expr_cc = false;
        self.engine.set_bend_range(self.bend_range);
        if !self.wear.is_mint() {
            self.engine.set_wear(self.wear);
        }
        self.apply_tuning();
        if self.temperament != 0 {
            self.engine.set_micro_tuning(TEMPERAMENTS[self.temperament].cents());
        }
    }

    pub fn set_wear(&mut self, w: Wear) {
        self.wear = w;
        self.engine.set_wear(w);
    }

    /// Apply a curated preset from [`crate::presets::FACTORY_PRESETS`] by index.
    /// Zero heap allocations when the preset targets the currently loaded instrument.
    pub fn apply_factory_preset(&mut self, idx: usize) -> bool {
        let Some(preset) = crate::presets::FACTORY_PRESETS.get(idx) else {
            return false;
        };
        let Some(target) = CATALOG.get(preset.instrument_idx) else {
            return false;
        };
        if self.def.id != target.id {
            self.load(target);
        }
        self.vel_gamma = preset.velocity_curve.clamp(0.4, 2.5);
        self.temperament = preset.temperament.min(TEMPERAMENTS.len() - 1);
        self.engine
            .set_micro_tuning(TEMPERAMENTS[self.temperament].cents());
        self.set_wear(preset.wear());
        self.engine.set_control("room", preset.room_mix);
        true
    }

    /// Route a CC to a control of the current instrument. False if the id is unknown.
    pub fn learn(&mut self, cc: u8, id: &str) -> bool {
        match self.engine.controls().iter().find(|c| c.id == id) {
            Some(c) => {
                self.learn[(cc & 127) as usize] = Some(c.id);
                true
            }
            None => false,
        }
    }

    /// Enable an MPE lower zone with `members` channels (0 = off).
    pub fn set_mpe(&mut self, members: u8) {
        self.mpe_members = members.min(15);
        self.mpe_note = [None; 16];
        self.mpe_bend = [0.0; 16];
    }

    fn apply_tuning(&mut self) {
        let hz = self.a4 * 2f64.powf(self.fine_cents / 1200.0);
        // Engines with a historical default pitch keep it until tuning is touched.
        if (hz - 440.0).abs() > 1e-9 {
            self.engine.set_tuning_hz(hz);
        }
    }

    fn shape_velocity(&self, v: u8) -> u8 {
        if v == 0 || self.vel_gamma == 1.0 {
            return v;
        }
        ((v as f64 / 127.0).powf(self.vel_gamma) * 127.0).round().clamp(1.0, 127.0) as u8
    }

    fn transpose(&self, note: u8) -> u8 {
        (note as i32 + self.coarse_st).clamp(0, 127) as u8
    }

    /// Feed one complete channel message (status byte included).
    pub fn midi(&mut self, msg: &[u8]) {
        let Some(&st) = msg.first() else { return };
        let (d1, d2) = (
            msg.get(1).copied().unwrap_or(0) & 127,
            msg.get(2).copied().unwrap_or(0) & 127,
        );
        let ch = (st & 15) as usize;
        let mpe = self.mpe_members > 0 && (1..=self.mpe_members as usize).contains(&ch);
        match st & 0xF0 {
            0x90 if d2 > 0 => {
                let n = self.transpose(d1);
                if mpe {
                    self.mpe_note[ch] = Some(n);
                    self.engine.note_bend(n, self.mpe_bend[ch]);
                }
                let v = self.shape_velocity(d2);
                if !self.seen_expr_cc
                    && !self.external
                    && matches!(
                        self.def.family,
                        "brass" | "reeds" | "flutes" | "strings" | "world_winds"
                    )
                {
                    let vn = (v as f64 / 127.0).clamp(0.02, 1.0);
                    let expr = (0.24 + 0.76 * vn.powf(0.85)).clamp(0.0, 1.0);
                    self.engine
                        .control_change(11, (expr * 127.0).round().clamp(1.0, 127.0) as u8);
                }
                self.engine.note_on(n, v);
            }
            0x80 | 0x90 => {
                let n = self.transpose(d1);
                if mpe && self.mpe_note[ch] == Some(n) {
                    self.mpe_note[ch] = None;
                }
                let rel = if st & 0xF0 == 0x80 { d2 } else { 64 };
                self.engine.note_off_velocity(n, rel);
            }
            0xA0 => {
                let n = self.transpose(d1);
                self.engine.poly_pressure(n, d2 as f64 / 127.0);
            }
            0xB0 => match (mpe, d1, self.mpe_note[ch]) {
                (true, 74, Some(n)) => self.engine.note_timbre(n, d2 as f64 / 127.0),
                _ => self.cc(d1, d2),
            },
            0xC0 => {
                if let Some(def) = CATALOG.get(d1 as usize) {
                    self.load(def);
                }
            }
            0xD0 => {
                let v = d1 as f64 / 127.0;
                match (mpe, self.mpe_note[ch]) {
                    (true, Some(n)) => self.engine.poly_pressure(n, v),
                    (true, None) => {}
                    _ => match self.pressure_target {
                        Some(i) => {
                            let id = self.engine.controls()[i].id;
                            self.engine.set_control(id, v);
                        }
                        None => self.engine.channel_pressure(v),
                    },
                }
            }
            0xE0 => {
                let v14 = (d2 as u16) << 7 | d1 as u16;
                if mpe {
                    let st = (v14 as f64 - 8192.0) / 8192.0 * self.mpe_bend_range;
                    self.mpe_bend[ch] = st;
                    if let Some(n) = self.mpe_note[ch] {
                        self.engine.note_bend(n, st);
                    }
                } else {
                    self.engine.pitch_bend(v14);
                }
            }
            _ => {}
        }
    }

    fn universal(&mut self, cc: u8, v: f64) -> bool {
        match cc {
            CC_WEAR => {
                let mut w = self.wear;
                w.amount = v;
                self.set_wear(w);
            }
            c if (CC_WEAR_TRIM0..CC_WEAR_TRIM0 + WEAR_DOMAINS as u8).contains(&c) => {
                let mut w = self.wear;
                w.trim[(c - CC_WEAR_TRIM0) as usize] = 2.0 * v;
                self.set_wear(w);
            }
            CC_WEAR_SEED => {
                let mut w = self.wear;
                w.seed = 1 + (v * 127.0).round() as u64;
                self.set_wear(w);
            }
            CC_VELOCITY_CURVE => self.vel_gamma = 2f64.powf((64.0 - v * 127.0) / 40.0),
            CC_TUNING_A4 => {
                self.a4 = 392.0 + 74.0 * v;
                let hz = self.a4 * 2f64.powf(self.fine_cents / 1200.0);
                self.engine.set_tuning_hz(hz);
            }
            CC_TEMPERAMENT => {
                self.temperament =
                    ((v * 127.0) as usize * TEMPERAMENTS.len() / 128).min(TEMPERAMENTS.len() - 1);
                self.engine.set_micro_tuning(TEMPERAMENTS[self.temperament].cents());
            }
            CC_PRESSURE_TARGET => {
                let i = (v * 127.0).round() as usize;
                self.pressure_target = (i > 0 && i <= self.engine.controls().len()).then(|| i - 1);
            }
            _ => return false,
        }
        true
    }

    fn data_entry(&mut self, value14: u16) {
        let v = value14 as f64 / 16383.0;
        match self.sel {
            ParamSel::Rpn(0) => {
                self.bend_range = (value14 >> 7) as f64 + (value14 & 127) as f64 / 100.0;
                self.engine.set_bend_range(self.bend_range);
            }
            ParamSel::Rpn(1) => {
                self.fine_cents = (value14 as f64 - 8192.0) / 8192.0 * 100.0;
                let hz = self.a4 * 2f64.powf(self.fine_cents / 1200.0);
                self.engine.set_tuning_hz(hz);
            }
            ParamSel::Rpn(2) => {
                self.engine.panic();
                self.coarse_st = (value14 >> 7) as i32 - 64;
            }
            ParamSel::Rpn(6) => self.set_mpe((value14 >> 7) as u8),
            ParamSel::Nrpn(n) if n < 128 => {
                if let Some(c) = self.engine.controls().get(n as usize) {
                    self.engine.set_control(c.id, v);
                }
            }
            ParamSel::Nrpn(n) if n >> 7 == 1 => {
                self.universal(CC_WEAR + (n & 127) as u8, v);
            }
            _ => {}
        }
    }

    pub fn cc(&mut self, cc: u8, value: u8) {
        let v = value as f64 / 127.0;
        if let Some(id) = self.learn[(cc & 127) as usize] {
            self.engine.set_control(id, v);
            return;
        }
        match cc {
            99 => self.sel = ParamSel::Nrpn((value as u16) << 7 | 127),
            98 => {
                let msb = match self.sel {
                    ParamSel::Nrpn(n) => n & 0x3F80,
                    _ => 0,
                };
                self.sel = ParamSel::Nrpn(msb | value as u16);
            }
            101 => self.sel = ParamSel::Rpn((value as u16) << 7 | 127),
            100 => {
                let msb = match self.sel {
                    ParamSel::Rpn(n) => n & 0x3F80,
                    _ => 0,
                };
                self.sel = ParamSel::Rpn(msb | value as u16);
            }
            6 if self.sel != ParamSel::None => {
                self.data_msb = value;
                self.data_entry((value as u16) << 7);
            }
            38 if self.sel != ParamSel::None => {
                self.data_entry((self.data_msb as u16) << 7 | value as u16);
            }
            CC_WEAR..=CC_PRESSURE_TARGET => {
                self.universal(cc, v);
            }
            _ => {
                if cc == 2 || cc == 11 {
                    self.seen_expr_cc = true;
                }
                self.engine.control_change(cc, value);
            }
        }
    }

    pub fn note_on(&mut self, note: u8, velocity: u8) {
        self.midi(&[0x90, note, velocity]);
    }
    pub fn note_off(&mut self, note: u8) {
        self.midi(&[0x80, note, 64]);
    }
    pub fn pitch_bend(&mut self, v14: u16) {
        self.midi(&[0xE0, (v14 & 127) as u8, (v14 >> 7) as u8]);
    }
    pub fn panic(&mut self) {
        self.engine.panic();
        self.mpe_note = [None; 16];
    }
    pub fn render(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        self.engine.render(out_l, out_r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FS: f64 = 48_000.0;

    fn rms(s: &mut Suite, n: usize) -> f64 {
        let (mut l, mut r) = (vec![0f32; n], vec![0f32; n]);
        s.render(&mut l, &mut r);
        assert!(l.iter().chain(&r).all(|x| x.is_finite() && x.abs() <= 1.0), "{}", s.def().id);
        (l.iter().map(|x| (x * x) as f64).sum::<f64>() / n as f64).sqrt()
    }

    #[test]
    fn catalog_is_consistent_and_everything_speaks() {
        assert_eq!(CATALOG.len(), 107);
        for (i, def) in CATALOG.iter().enumerate() {
            assert!(CATALOG[..i].iter().all(|o| o.id != def.id), "duplicate {}", def.id);
            let mut s = Suite::new(def.id, FS, 1).unwrap();
            let note = if def.family == "drums" { 38 } else { (def.range.0 + def.range.1) / 2 };
            s.note_on(note, 100);
            assert!(rms(&mut s, 14_400) > 1e-4, "{} is silent", def.id);
            s.panic();
        }
    }

    #[test]
    fn control_tables_are_sound() {
        for def in CATALOG {
            let mut s = Suite::new(def.id, FS, 1).unwrap();
            let t = s.engine().controls();
            for (i, c) in t.iter().enumerate() {
                assert!(t[..i].iter().all(|o| o.id != c.id), "{}: duplicate control {}", def.id, c.id);
                if let Some(cc) = c.cc {
                    assert!(
                        !(CC_WEAR..=CC_PRESSURE_TARGET).contains(&cc) && ![6, 38, 98, 99, 100, 101].contains(&cc) && cc < 120,
                        "{}: {} uses reserved CC {cc}", def.id, c.id
                    );
                    assert!(t[..i].iter().all(|o| o.cc != c.cc), "{}: CC {cc} used twice", def.id);
                }
                let v = s.engine().get_control(c.id).unwrap_or_else(|| panic!("{}: cannot read {}", def.id, c.id));
                assert!((0.0..=1.0).contains(&v), "{}: {} = {v}", def.id, c.id);
                assert!(s.engine_mut().set_control(c.id, v), "{}: cannot set {}", def.id, c.id);
                let v2 = s.engine().get_control(c.id).unwrap();
                assert!((v - v2).abs() < 1e-6, "{}: {} drifts {v} -> {v2}", def.id, c.id);
            }
            assert!(!s.engine_mut().set_control("no_such_control", 0.5));
        }
    }

    #[test]
    fn large_buffers_behave_like_small_ones() {
        // anything that moves slowly has to keep its own time, whatever the host asks for at once
        for id in ["alto_sax", "solo_violin", "celtic_harp", "classical_guitar", "flute", "tenor_trombone"] {
            let level = |block: usize| {
                let mut s = Suite::new(id, FS, 5).unwrap();
                s.note_on(64, 90);
                let (mut e, mut top) = (0.0, 0f32);
                for _ in 0..(96_000 / block) {
                    let (mut l, mut r) = (vec![0f32; block], vec![0f32; block]);
                    s.render(&mut l, &mut r);
                    e += l.iter().chain(&r).map(|x| (x * x) as f64).sum::<f64>();
                    top = l.iter().chain(&r).fold(top, |a, x| a.max(x.abs()));
                }
                (10.0 * e.log10(), top)
            };
            let (a, b) = (level(32), level(4_800));
            assert!((a.0 - b.0).abs() < 1.5 && (a.1 / b.1 - 1.0).abs() < 0.35, "{id}: {a:?} {b:?}");
        }
    }

    #[test]
    fn zero_wear_is_bit_identical_and_wear_survives_program_change() {
        for def in CATALOG {
            let render = |wear: Option<Wear>| {
                let mut s = Suite::new(def.id, FS, 5).unwrap();
                if let Some(w) = wear {
                    s.set_wear(w);
                }
                s.note_on(if def.family == "drums" { 38 } else { (def.range.0 + def.range.1) / 2 }, 90);
                let (mut l, mut r) = (vec![0f32; 9_600], vec![0f32; 9_600]);
                s.render(&mut l, &mut r);
                l
            };
            let mint = render(None);
            assert!(mint == render(Some(Wear::new(0.0, 9))), "{}: wear 0 changes the sound", def.id);
            assert!(mint != render(Some(Wear::new(0.7, 9))), "{}: wear does nothing", def.id);
        }
        let mut s = Suite::new("flute", FS, 1).unwrap();
        s.cc(CC_WEAR, 127);
        s.midi(&[0xC0, 50]);
        assert_eq!(s.def().id, "concert_grand");
        assert_eq!(s.engine().wear().amount, 1.0);
    }

    fn pitch(s: &mut Suite) -> f64 {
        // Period from upward crossings of the low-passed signal.
        let n = 24_000;
        let (mut l, mut r) = (vec![0f32; n], vec![0f32; n]);
        s.render(&mut l, &mut r);
        s.render(&mut l, &mut r);
        let best = (40..500)
            .map(|k| (k, (0..n - 500).map(|i| (l[i] * l[i + k]) as f64).sum::<f64>()))
            .collect::<Vec<_>>();
        let top = best.iter().map(|b| b.1).fold(0.0, f64::max);
        let i = (1..best.len() - 1)
            .find(|&i| best[i].1 > 0.93 * top && best[i].1 >= best[i - 1].1 && best[i].1 >= best[i + 1].1)
            .unwrap();
        let (a, b, c) = (best[i - 1].1, best[i].1, best[i + 1].1);
        FS / (best[i].0 as f64 + 0.5 * (a - c) / (a - 2.0 * b + c))
    }

    #[test]
    fn rpn_bend_range_tuning_and_velocity_curve() {
        for id in ["bb_clarinet", "solo_violin", "flute", "j_bass", "concert_grand", "classical_guitar"] {
            let mut s = Suite::new(id, FS, 1).unwrap();
            let n = if id == "j_bass" { 55 } else { 60 };
            let cents = |s: &mut Suite| {
                s.note_on(n, 90);
                let c = 1200.0 * (pitch(s) / (440.0 * 2f64.powf((n as f64 - 69.0) / 12.0))).log2();
                s.note_off(n);
                s.panic();
                rms(s, 96_000);
                c
            };
            for (cc, v) in [(101, 0), (100, 0), (6, 12)] {
                s.cc(cc, v);
            }
            s.pitch_bend(8192 + 4096);
            let up = cents(&mut s);
            assert!((up - 600.0).abs() < 25.0, "{id}: +6 st bend gave {up} cents");
            s.pitch_bend(8192);
            for (cc, v) in [(101, 0), (100, 1), (6, 96)] {
                s.cc(cc, v); // +50 cents fine tuning
            }
            let fine = cents(&mut s);
            assert!((fine - 50.0).abs() < 20.0, "{id}: +50 cent fine tune gave {fine}");
        }
        let mut s = Suite::new("concert_grand", FS, 1).unwrap();
        s.cc(CC_VELOCITY_CURVE, 127);
        assert!(s.shape_velocity(40) > 60 && s.shape_velocity(127) == 127 && s.shape_velocity(0) == 0);
    }

    #[test]
    fn nrpn_learn_and_mpe_route() {
        let mut s = Suite::new("alto_sax", FS, 1).unwrap();
        let t = s.engine().controls();
        let (i, id) = t.iter().enumerate().map(|(i, c)| (i, c.id)).nth(2).unwrap();
        for (cc, v) in [(99, 0), (98, i as u8), (6, 127), (38, 127)] {
            s.cc(cc, v);
        }
        assert!((s.engine().get_control(id).unwrap() - 1.0).abs() < 1e-3);
        assert!(s.learn(14, id) && !s.learn(14, "nope"));
        s.cc(14, 0);
        assert!(s.engine().get_control(id).unwrap() < 1e-6);

        // Two MPE notes on one piano: only one of them bends.
        let mut s = Suite::new("concert_grand", FS, 1).unwrap();
        s.set_mpe(5);
        s.midi(&[0xE1, 0, 64 + 5]);
        s.midi(&[0x91, 60, 100]);
        let bent = 1200.0 * (pitch(&mut s) / 261.6256).log2();
        assert!((bent - 375.0).abs() < 30.0, "MPE bend gave {bent} cents");
    }
}
