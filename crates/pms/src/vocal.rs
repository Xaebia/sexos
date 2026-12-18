//! Pure-Rust Physical Modeling Human Voice Synthesizer.
//!
//! Zero external dependencies, zero audio-thread heap allocations, 2× oversampled
//! physiological glottal excitation + coupled Kelly-Lochbaum vocal & nasal tract
//! waveguide + ZDF formant reinforcer + full IPA/ARPAbet coarticulation +
//! Reference Vocal Engine expressive parameter parity + vocal channel FX strip.

use crate::dsp::{midi_to_hz, Decimator2x, PinkNoise, Rng, TWO_PI};
use crate::instrument::{ControlGroup, ControlSpec, PmsInstrument};
use crate::wear::{Wear, WearDomain};
use std::f64::consts::PI;

// ───────────────────────── Physical Constants
const C_AIR_CM: f64 = 34_300.0; // speed of sound in cm/s
const NS: usize = 48; // canonical vocal tract sections
const MAX_WG: usize = 128; // max oversampled waveguide sections (supports 96 kHz -> 192 kHz & 20.5 cm)
const MAX_NASAL: usize = 64; // max oversampled nasal branch sections
const MAX_VOICES: usize = 8; // polyphonic voice slots
const MAX_CHOIR_EXTRA: usize = 7; // up to 8 total choir voices (1 primary + 7 choir strands)
const PHONEME_QUEUE_CAP: usize = 32;

// ───────────────────────── Voice Archetypes (12)
/// 12 calibrated human voice archetypes spanning pop, soul, rock, crooner,
/// bass choir, anime, opera, ASMR whisper, choir ensemble, rap/chant,
/// ethereal falsetto, and hybrid chimera.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VocalVoiceKind {
    SopranoPop,
    AltoSoul,
    TenorRock,
    BaritoneCrooner,
    BassChoir,
    AnimeSoprano,
    OperaDiva,
    WhisperASMR,
    ChoirEnsemble,
    RapChant,
    FalsettoEthereal,
    ChimeraHybrid,
}

impl VocalVoiceKind {
    pub const ALL: [VocalVoiceKind; 12] = [
        Self::SopranoPop,
        Self::AltoSoul,
        Self::TenorRock,
        Self::BaritoneCrooner,
        Self::BassChoir,
        Self::AnimeSoprano,
        Self::OperaDiva,
        Self::WhisperASMR,
        Self::ChoirEnsemble,
        Self::RapChant,
        Self::FalsettoEthereal,
        Self::ChimeraHybrid,
    ];

    pub const NAMES: [&'static str; 12] = [
        "Soprano Pop",
        "Alto Soul",
        "Tenor Rock",
        "Baritone Crooner",
        "Bass Choir",
        "Anime Soprano",
        "Opera Diva",
        "Whisper ASMR",
        "Choir Ensemble",
        "Rap Chant",
        "Falsetto Ethereal",
        "Chimera Hybrid",
    ];

    /// Comfortable tessitura center MIDI note for this voice archetype.
    pub const fn default_midi_note(self) -> u8 {
        match self {
            Self::SopranoPop => 72,       // C5
            Self::AltoSoul => 64,         // E4
            Self::TenorRock => 62,        // D4
            Self::BaritoneCrooner => 55,  // G3
            Self::BassChoir => 48,        // C3
            Self::AnimeSoprano => 76,     // E5
            Self::OperaDiva => 74,        // D5
            Self::WhisperASMR => 64,      // E4
            Self::ChoirEnsemble => 60,    // C4
            Self::RapChant => 57,         // A3
            Self::FalsettoEthereal => 74, // D5
            Self::ChimeraHybrid => 60,    // C4
        }
    }

    const fn spec(self) -> VoiceArchetypeSpec {
        match self {
            // Calibrated to Reference Vocal Engine: Avela
            Self::SopranoPop => VoiceArchetypeSpec {
                tract_cm: 14.69,
                base_rd: 1.821,
                base_breath: 0.14,
                base_voicing: 0.96,
                singer_formant: 0.08,
                nasality: 0.06,
                vib_rate_hz: 4.59,
                vib_depth_cents: 28.0,
                default_mode: VocalMode::Natural,
                default_choir: 1,
                rap_default: 0.0,
                gain_trim: 1.672,
                locus_bilabial: LocusCoeffs { slope_k: 0.731, intercept_c_hz: 559.6 },
                locus_alveolar: LocusCoeffs { slope_k: 0.367, intercept_c_hz: 1196.8 },
                locus_velar: LocusCoeffs { slope_k: 0.727, intercept_c_hz: 433.6 },
                post_voiceless_delta_rd: 0.12,
                post_voiceless_tau_ms: 35.0,
                calibrated_vowels: Some(&VOWELS_AVELA),
                body_eq: BODY_EQ_AVELA,
            },
            // Calibrated to Reference Vocal Engine: Veyra
            Self::AltoSoul => VoiceArchetypeSpec {
                tract_cm: 14.46,
                base_rd: 1.85,
                base_breath: 0.16,
                base_voicing: 0.96,
                singer_formant: 0.04,
                nasality: 0.06,
                vib_rate_hz: 4.88,
                vib_depth_cents: 32.0,
                default_mode: VocalMode::Natural,
                default_choir: 1,
                rap_default: 0.0,
                gain_trim: 1.712,
                locus_bilabial: LocusCoeffs::DEFAULT_BILABIAL,
                locus_alveolar: LocusCoeffs::DEFAULT_ALVEOLAR,
                locus_velar: LocusCoeffs::DEFAULT_VELAR,
                post_voiceless_delta_rd: 0.156,
                post_voiceless_tau_ms: 55.0,
                calibrated_vowels: Some(&VOWELS_VEYRA),
                body_eq: BODY_EQ_VEYRA,
            },
            // Calibrated to Reference Vocal Engine: Corven
            Self::TenorRock => VoiceArchetypeSpec {
                tract_cm: 15.72,
                base_rd: 1.544,
                base_breath: 0.14,
                base_voicing: 0.97,
                singer_formant: 0.10,
                nasality: 0.06,
                vib_rate_hz: 4.59,
                vib_depth_cents: 30.0,
                default_mode: VocalMode::Natural,
                default_choir: 1,
                rap_default: 0.0,
                gain_trim: 2.505,
                locus_bilabial: LocusCoeffs { slope_k: 1.032, intercept_c_hz: -165.5 },
                locus_alveolar: LocusCoeffs { slope_k: 0.466, intercept_c_hz: 958.6 },
                locus_velar: LocusCoeffs { slope_k: 0.804, intercept_c_hz: 450.9 },
                post_voiceless_delta_rd: 0.391,
                post_voiceless_tau_ms: 48.4,
                calibrated_vowels: Some(&VOWELS_CORVEN),
                body_eq: BODY_EQ_CORVEN,
            },
            // Calibrated to Reference Vocal Engine: Tavren
            Self::BaritoneCrooner => VoiceArchetypeSpec {
                tract_cm: 15.11,
                base_rd: 2.181,
                base_breath: 0.12,
                base_voicing: 0.97,
                singer_formant: 0.14,
                nasality: 0.06,
                vib_rate_hz: 4.69,
                vib_depth_cents: 30.0,
                default_mode: VocalMode::Natural,
                default_choir: 1,
                rap_default: 0.0,
                gain_trim: 3.049,
                locus_bilabial: LocusCoeffs::DEFAULT_BILABIAL,
                locus_alveolar: LocusCoeffs::DEFAULT_ALVEOLAR,
                locus_velar: LocusCoeffs::DEFAULT_VELAR,
                post_voiceless_delta_rd: 0.15,
                post_voiceless_tau_ms: 45.0,
                calibrated_vowels: Some(&VOWELS_TAVREN),
                body_eq: BODY_EQ_TAVREN,
            },
            // Calibrated to Reference Vocal Engine: Ordan
            Self::BassChoir => VoiceArchetypeSpec {
                tract_cm: 16.68,
                base_rd: 2.009,
                base_breath: 0.12,
                base_voicing: 0.97,
                singer_formant: 0.10,
                nasality: 0.08,
                vib_rate_hz: 5.03,
                vib_depth_cents: 24.0,
                default_mode: VocalMode::Natural,
                default_choir: 3,
                rap_default: 0.0,
                gain_trim: 9.536,
                locus_bilabial: LocusCoeffs::DEFAULT_BILABIAL,
                locus_alveolar: LocusCoeffs { slope_k: 0.905, intercept_c_hz: 234.3 },
                locus_velar: LocusCoeffs::DEFAULT_VELAR,
                post_voiceless_delta_rd: 0.044,
                post_voiceless_tau_ms: 35.0,
                calibrated_vowels: Some(&VOWELS_ORDAN),
                body_eq: BODY_EQ_ORDAN,
            },
            // Calibrated to Reference Vocal Engine: Mireli
            Self::AnimeSoprano => VoiceArchetypeSpec {
                tract_cm: 14.51,
                base_rd: 1.48,
                base_breath: 0.14,
                base_voicing: 0.96,
                singer_formant: 0.08,
                nasality: 0.08,
                vib_rate_hz: 3.52,
                vib_depth_cents: 22.0,
                default_mode: VocalMode::Natural,
                default_choir: 1,
                rap_default: 0.0,
                gain_trim: 0.932,
                locus_bilabial: LocusCoeffs::DEFAULT_BILABIAL,
                locus_alveolar: LocusCoeffs { slope_k: 0.707, intercept_c_hz: 393.7 },
                locus_velar: LocusCoeffs { slope_k: 0.494, intercept_c_hz: 815.4 },
                post_voiceless_delta_rd: 0.088,
                post_voiceless_tau_ms: 35.0,
                calibrated_vowels: Some(&VOWELS_MIRELI),
                body_eq: BODY_EQ_MIRELI,
            },
            // Calibrated to Reference Vocal Engine: Liora
            Self::OperaDiva => VoiceArchetypeSpec {
                tract_cm: 14.54,
                base_rd: 2.000,
                base_breath: 0.12,
                base_voicing: 0.97,
                singer_formant: 0.12,
                nasality: 0.05,
                vib_rate_hz: 5.08,
                vib_depth_cents: 44.0,
                default_mode: VocalMode::Natural,
                default_choir: 1,
                rap_default: 0.0,
                gain_trim: 0.161,
                locus_bilabial: LocusCoeffs { slope_k: 0.696, intercept_c_hz: 397.9 },
                locus_alveolar: LocusCoeffs { slope_k: 0.382, intercept_c_hz: 1370.6 },
                locus_velar: LocusCoeffs::DEFAULT_VELAR,
                post_voiceless_delta_rd: 0.12,
                post_voiceless_tau_ms: 35.0,
                calibrated_vowels: Some(&VOWELS_LIORA),
                body_eq: BODY_EQ_LIORA,
            },
            Self::WhisperASMR => VoiceArchetypeSpec {
                tract_cm: 15.6,
                base_rd: 2.30,
                base_breath: 0.88,
                base_voicing: 0.16,
                singer_formant: 0.0,
                nasality: 0.06,
                vib_rate_hz: 4.5,
                vib_depth_cents: 8.0,
                default_mode: VocalMode::Airy,
                default_choir: 1,
                rap_default: 0.0,
                gain_trim: 32.00,
                locus_bilabial: LocusCoeffs::DEFAULT_BILABIAL,
                locus_alveolar: LocusCoeffs::DEFAULT_ALVEOLAR,
                locus_velar: LocusCoeffs::DEFAULT_VELAR,
                post_voiceless_delta_rd: 0.35,
                post_voiceless_tau_ms: 55.0,
                calibrated_vowels: None,
                body_eq: BodyEqSpec::NEUTRAL,
            },
            Self::ChoirEnsemble => VoiceArchetypeSpec {
                tract_cm: 16.8,
                base_rd: 1.45,
                base_breath: 0.16,
                base_voicing: 0.95,
                singer_formant: 0.15,
                nasality: 0.08,
                vib_rate_hz: 5.3,
                vib_depth_cents: 26.0,
                default_mode: VocalMode::Natural,
                default_choir: 6,
                rap_default: 0.0,
                gain_trim: 2.65,
                locus_bilabial: LocusCoeffs::DEFAULT_BILABIAL,
                locus_alveolar: LocusCoeffs::DEFAULT_ALVEOLAR,
                locus_velar: LocusCoeffs::DEFAULT_VELAR,
                post_voiceless_delta_rd: 0.35,
                post_voiceless_tau_ms: 55.0,
                calibrated_vowels: None,
                body_eq: BodyEqSpec::NEUTRAL,
            },
            // Calibrated to Reference Vocal Engine: Rasko
            Self::RapChant => VoiceArchetypeSpec {
                tract_cm: 15.36,
                base_rd: 2.095,
                base_breath: 0.12,
                base_voicing: 0.96,
                singer_formant: 0.06,
                nasality: 0.08,
                vib_rate_hz: 5.03,
                vib_depth_cents: 12.0,
                default_mode: VocalMode::Natural,
                default_choir: 1,
                rap_default: 0.0,
                gain_trim: 5.256,
                locus_bilabial: LocusCoeffs { slope_k: 0.605, intercept_c_hz: 805.7 },
                locus_alveolar: LocusCoeffs { slope_k: 0.247, intercept_c_hz: 1302.1 },
                locus_velar: LocusCoeffs { slope_k: 0.903, intercept_c_hz: 244.8 },
                post_voiceless_delta_rd: 0.10,
                post_voiceless_tau_ms: 35.0,
                calibrated_vowels: Some(&VOWELS_RASKO),
                body_eq: BODY_EQ_RASKO,
            },
            Self::FalsettoEthereal => VoiceArchetypeSpec {
                tract_cm: 15.2,
                base_rd: 2.05,
                base_breath: 0.42,
                base_voicing: 0.82,
                singer_formant: 0.05,
                nasality: 0.08,
                vib_rate_hz: 5.5,
                vib_depth_cents: 32.0,
                default_mode: VocalMode::Airy,
                default_choir: 2,
                rap_default: 0.0,
                gain_trim: 2.60,
                locus_bilabial: LocusCoeffs::DEFAULT_BILABIAL,
                locus_alveolar: LocusCoeffs::DEFAULT_ALVEOLAR,
                locus_velar: LocusCoeffs::DEFAULT_VELAR,
                post_voiceless_delta_rd: 0.35,
                post_voiceless_tau_ms: 55.0,
                calibrated_vowels: None,
                body_eq: BodyEqSpec::NEUTRAL,
            },
            Self::ChimeraHybrid => VoiceArchetypeSpec {
                tract_cm: 16.5,
                base_rd: 1.35,
                base_breath: 0.18,
                base_voicing: 0.94,
                singer_formant: 0.25,
                nasality: 0.10,
                vib_rate_hz: 5.7,
                vib_depth_cents: 34.0,
                default_mode: VocalMode::Natural,
                default_choir: 2,
                rap_default: 0.0,
                gain_trim: 3.40,
                locus_bilabial: LocusCoeffs::DEFAULT_BILABIAL,
                locus_alveolar: LocusCoeffs::DEFAULT_ALVEOLAR,
                locus_velar: LocusCoeffs::DEFAULT_VELAR,
                post_voiceless_delta_rd: 0.35,
                post_voiceless_tau_ms: 55.0,
                calibrated_vowels: None,
                body_eq: BodyEqSpec::NEUTRAL,
            },
        }
    }
}

#[derive(Clone, Copy)]
struct LocusCoeffs {
    slope_k: f64,
    intercept_c_hz: f64,
}

impl LocusCoeffs {
    const DEFAULT_BILABIAL: Self = Self { slope_k: 0.72, intercept_c_hz: 450.0 };
    const DEFAULT_ALVEOLAR: Self = Self { slope_k: 0.42, intercept_c_hz: 1150.0 };
    const DEFAULT_VELAR: Self = Self { slope_k: 0.85, intercept_c_hz: 300.0 };
}

/// Per-vowel measured formants (F1..F5 in Hz) and bandwidths (B1..B5 in Hz) at calibrated VTL.
#[derive(Clone, Copy)]
struct VowelSpec {
    f: [f64; 5],
    bw: [f64; 5],
}

/// Per-voice measured vowel formant & bandwidth table (F1..F5, B1..B5 in Hz at calibrated VTL).
/// Adding a new captured voice (e.g. Mireli, Veyra) requires only defining one `const` table!
#[derive(Clone, Copy)]
struct CalibratedVowelTable {
    aa: VowelSpec, // "ah"
    ae: VowelSpec, // "ae"
    ah: VowelSpec, // "uh"
    eh: VowelSpec, // "eh"
    er: VowelSpec, // "er"
    iy: VowelSpec, // "ee"
    ow: VowelSpec, // "oh"
    uw: VowelSpec, // "oo"
}

impl CalibratedVowelTable {
    const fn vowel_for(&self, p: Phoneme) -> Option<VowelSpec> {
        match p {
            Phoneme::AA => Some(self.aa),
            Phoneme::AE => Some(self.ae),
            Phoneme::AH => Some(self.ah),
            Phoneme::EH => Some(self.eh),
            Phoneme::ER => Some(self.er),
            Phoneme::IY => Some(self.iy),
            Phoneme::OW => Some(self.ow),
            Phoneme::UW => Some(self.uw),
            _ => None,
        }
    }
}

/// Calibrated Vocal-Tract Radiation, Piriform Antiformant, Pitch-Register & Body Resonance Filter Bank parameters.
#[derive(Clone, Copy)]
struct BodyEqSpec {
    low_shelf_hz: f64,
    low_shelf_db: f64,
    warm_hz: f64,
    warm_q: f64,
    warm_db: f64,
    mud_hz: f64,
    mud_q: f64,
    mud_db: f64,
    body_hz: f64,
    body_q: f64,
    body_db: f64,
    pres_hz: f64,
    pres_q: f64,
    pres_db: f64,
    bril_hz: f64,
    bril_q: f64,
    bril_db: f64,
    air_shelf_hz: f64,
    air_shelf_db: f64,
    asp_air_gain: f64,
    sub_hz: f64,
    sub_rumble: f64,
    tilt_fa_scale: f64,
    wg_blend: f64,
    bw_scale: f64,
    chest_breath: f64,
    // Physical piriform-fossa antiformant spectral zero (Dang & Honda 1997; 4.2-5.2 kHz)
    piriform_hz: f64,
    piriform_q: f64,
    piriform_db: f64,
    // Pitch-dependent vocal register physics (chest -> mix -> head/belt)
    ref_f0_hz: f64,
    rd_pitch_slope: f64,
    tilt_pitch_slope_db: f64,
    air_pitch_slope_db: f64,
    chest_rolloff_exp: f64,
    fine_hz: [f64; 6],
    fine_q: [f64; 6],
    fine_db: [f64; 6],
}

impl BodyEqSpec {
    const DEFAULT_FINE_HZ: [f64; 6] = [160.0, 315.0, 800.0, 1250.0, 2500.0, 6300.0];
    const DEFAULT_FINE_Q: [f64; 6] = [2.8, 2.8, 2.8, 2.8, 2.8, 2.8];

    const NEUTRAL: Self = Self {
        low_shelf_hz: 160.0,
        low_shelf_db: 0.0,
        warm_hz: 170.0,
        warm_q: 0.85,
        warm_db: 0.0,
        mud_hz: 360.0,
        mud_q: 0.90,
        mud_db: 0.0,
        body_hz: 900.0,
        body_q: 0.80,
        body_db: 0.0,
        pres_hz: 2500.0,
        pres_q: 0.75,
        pres_db: 0.0,
        bril_hz: 5600.0,
        bril_q: 0.75,
        bril_db: 0.0,
        air_shelf_hz: 11500.0,
        air_shelf_db: 0.0,
        asp_air_gain: 0.14,
        sub_hz: 52.0,
        sub_rumble: 0.0,
        tilt_fa_scale: 1.0,
        wg_blend: 0.10,
        bw_scale: 1.95,
        chest_breath: 0.0,
        piriform_hz: 4650.0,
        piriform_q: 3.0,
        piriform_db: -6.5,
        ref_f0_hz: 220.0,
        rd_pitch_slope: -0.18,
        tilt_pitch_slope_db: 3.5,
        air_pitch_slope_db: 3.0,
        chest_rolloff_exp: 2.0,
        fine_hz: Self::DEFAULT_FINE_HZ,
        fine_q: Self::DEFAULT_FINE_Q,
        fine_db: [0.0; 6],
    };
}

// Measured Reference Vocal Engine Vowel Formant & Bandwidth Tables (tract-matched harmonic-envelope fit)
const VOWELS_AVELA: CalibratedVowelTable = CalibratedVowelTable {
    aa: VowelSpec { f: [869.3, 1449.5, 3550.0, 4550.0, 5192.4], bw: [88.0, 107.8, 150.0, 210.0, 272.8] },
    ae: VowelSpec { f: [896.5, 1752.8, 3550.0, 4550.0, 5022.8], bw: [69.2, 95.0, 150.0, 210.0, 264.8] },
    ah: VowelSpec { f: [724.0, 1447.5, 3550.0, 4550.0, 5114.8], bw: [65.6, 77.0, 150.0, 210.0, 269.2] },
    eh: VowelSpec { f: [676.5, 1927.1, 3271.9, 4528.1, 4847.4], bw: [68.0, 124.2, 150.0, 210.0, 277.2] },
    er: VowelSpec { f: [498.8, 1128.8, 2650.0, 4400.0, 5171.0], bw: [130.0, 161.4, 267.2, 210.0, 272.0] },
    iy: VowelSpec { f: [347.3, 2569.8, 3425.5, 4537.5, 4919.0], bw: [90.0, 105.0, 150.0, 210.0, 270.8] },
    ow: VowelSpec { f: [627.5, 1162.1, 3550.0, 4500.0, 5117.0], bw: [87.2, 65.0, 150.0, 210.0, 269.2] },
    uw: VowelSpec { f: [333.5, 1212.0, 3450.0, 4500.0, 5354.0], bw: [63.6, 122.6, 150.0, 210.0, 280.0] },
};

const VOWELS_CORVEN: CalibratedVowelTable = CalibratedVowelTable {
    aa: VowelSpec { f: [704.8, 1327.1, 2628.6, 4550.0, 5192.4], bw: [67.6, 122.6, 201.6, 210.0, 272.0] },
    ae: VowelSpec { f: [666.8, 1546.6, 2575.0, 4550.0, 5192.4], bw: [72.8, 127.4, 234.4, 210.0, 272.0] },
    ah: VowelSpec { f: [680.0, 1386.7, 3550.0, 4550.0, 5321.8], bw: [69.2, 94.2, 150.0, 210.0, 280.0] },
    eh: VowelSpec { f: [532.1, 1735.9, 2668.8, 4550.0, 5155.0], bw: [71.6, 127.0, 216.4, 210.0, 269.2] },
    er: VowelSpec { f: [552.9, 1328.6, 2387.5, 4400.0, 5129.0], bw: [65.2, 138.6, 204.8, 210.0, 269.2] },
    iy: VowelSpec { f: [368.6, 2358.4, 3750.0, 4700.0, 5321.0], bw: [85.2, 105.0, 150.0, 210.0, 280.0] },
    ow: VowelSpec { f: [558.1, 990.0, 2825.0, 4500.0, 5150.0], bw: [85.6, 69.4, 227.2, 210.0, 269.2] },
    uw: VowelSpec { f: [314.2, 1000.0, 2569.1, 4500.0, 5096.0], bw: [74.8, 105.0, 240.8, 210.0, 268.0] },
};

const VOWELS_RASKO: CalibratedVowelTable = CalibratedVowelTable {
    aa: VowelSpec { f: [792.9, 1358.2, 3303.6, 4550.0, 5321.8], bw: [105.6, 155.4, 150.0, 210.0, 280.0] },
    ae: VowelSpec { f: [659.7, 1825.0, 2987.8, 4550.0, 5270.0], bw: [90.8, 147.8, 186.4, 210.0, 275.6] },
    ah: VowelSpec { f: [631.0, 1236.6, 3350.9, 4550.0, 5264.2], bw: [86.4, 137.8, 150.0, 210.0, 275.6] },
    eh: VowelSpec { f: [430.5, 2065.2, 3012.5, 4315.6, 5215.4], bw: [40.0, 105.0, 180.8, 210.0, 273.6] },
    er: VowelSpec { f: [498.8, 1456.4, 2471.5, 4400.0, 5018.0], bw: [47.2, 151.0, 223.6, 210.0, 265.2] },
    iy: VowelSpec { f: [230.0, 2683.8, 3370.5, 4700.0, 5261.0], bw: [40.0, 105.0, 150.0, 210.0, 276.4] },
    ow: VowelSpec { f: [375.0, 680.0, 3278.1, 4152.2, 5204.0], bw: [40.0, 60.6, 150.0, 210.0, 272.0] },
    uw: VowelSpec { f: [240.0, 650.0, 3450.0, 4500.0, 5348.0], bw: [40.0, 162.6, 150.0, 210.0, 280.0] },
};

const VOWELS_MIRELI: CalibratedVowelTable = CalibratedVowelTable {
    aa: VowelSpec { f: [757.5, 1449.5, 3327.2, 4550.0, 5212.5], bw: [94.8, 139.4, 150.0, 210.0, 274.8] },
    ae: VowelSpec { f: [734.5, 1863.2, 3403.8, 4550.0, 5318.9], bw: [76.4, 129.8, 150.0, 210.0, 280.0] },
    ah: VowelSpec { f: [698.0, 1398.1, 3550.0, 4550.0, 5192.4], bw: [69.6, 122.6, 150.0, 210.0, 272.0] },
    eh: VowelSpec { f: [465.6, 2152.4, 3259.4, 4550.0, 5114.8], bw: [56.4, 105.0, 150.0, 210.0, 269.2] },
    er: VowelSpec { f: [438.9, 1341.2, 2650.0, 4400.0, 5129.0], bw: [74.4, 177.8, 240.8, 210.0, 269.2] },
    iy: VowelSpec { f: [341.0, 2676.6, 3719.8, 4700.0, 5186.0], bw: [56.8, 105.0, 150.0, 210.0, 272.8] },
    ow: VowelSpec { f: [470.2, 1123.3, 3550.0, 4500.0, 5204.0], bw: [78.4, 59.4, 150.0, 210.0, 272.0] },
    uw: VowelSpec { f: [325.2, 1250.0, 3450.0, 4500.0, 5039.0], bw: [40.0, 137.8, 150.0, 210.0, 265.2] },
};

const VOWELS_VEYRA: CalibratedVowelTable = CalibratedVowelTable {
    aa: VowelSpec { f: [765.0, 1698.5, 3212.5, 4443.8, 5370.6], bw: [62.0, 89.8, 150.0, 210.0, 280.0] },
    ae: VowelSpec { f: [736.5, 1897.2, 3335.5, 4550.0, 5500.0], bw: [56.4, 99.8, 150.0, 210.0, 280.0] },
    ah: VowelSpec { f: [732.0, 1590.0, 3550.0, 4550.0, 5350.5], bw: [50.0, 87.0, 150.0, 210.0, 280.0] },
    eh: VowelSpec { f: [567.2, 1997.2, 3203.1, 4550.0, 5419.5], bw: [72.0, 105.0, 150.0, 210.0, 280.0] },
    er: VowelSpec { f: [612.8, 1701.2, 2650.0, 4400.0, 5207.0], bw: [59.2, 133.4, 194.8, 210.0, 272.8] },
    iy: VowelSpec { f: [368.6, 2676.6, 3076.2, 4581.2, 5336.0], bw: [86.0, 105.0, 173.2, 210.0, 280.0] },
    ow: VowelSpec { f: [554.4, 1098.5, 3550.0, 4376.5, 5450.0], bw: [133.2, 132.6, 150.0, 210.0, 280.0] },
    uw: VowelSpec { f: [304.9, 1086.0, 2913.5, 4500.0, 5198.0], bw: [69.6, 145.0, 182.8, 210.0, 272.8] },
};

const VOWELS_TAVREN: CalibratedVowelTable = CalibratedVowelTable {
    aa: VowelSpec { f: [689.8, 1341.6, 3512.9, 4293.8, 5500.0], bw: [47.6, 99.0, 150.0, 210.0, 280.0] },
    ae: VowelSpec { f: [671.0, 1665.6, 2900.0, 4431.2, 5318.9], bw: [40.0, 89.4, 206.4, 210.0, 280.0] },
    ah: VowelSpec { f: [635.0, 1301.2, 3489.2, 4237.5, 5500.0], bw: [42.8, 69.0, 150.0, 210.0, 280.0] },
    eh: VowelSpec { f: [515.0, 1886.8, 3528.1, 4550.0, 5500.0], bw: [47.6, 100.6, 150.0, 210.0, 280.0] },
    er: VowelSpec { f: [485.5, 1280.0, 2096.1, 4400.0, 5036.0], bw: [47.2, 67.8, 208.0, 210.0, 264.8] },
    iy: VowelSpec { f: [359.4, 2375.0, 3750.0, 4700.0, 5450.0], bw: [40.0, 105.0, 150.0, 210.0, 280.0] },
    ow: VowelSpec { f: [510.0, 1031.8, 3310.8, 4298.5, 5450.0], bw: [69.2, 79.8, 194.0, 210.0, 280.0] },
    uw: VowelSpec { f: [337.3, 1118.0, 2337.1, 4500.0, 5117.0], bw: [40.0, 60.6, 222.8, 210.0, 269.2] },
};

const VOWELS_ORDAN: CalibratedVowelTable = CalibratedVowelTable {
    aa: VowelSpec { f: [718.8, 1327.1, 2905.4, 4550.0, 5500.0], bw: [76.4, 99.0, 186.4, 210.0, 280.0] },
    ae: VowelSpec { f: [674.0, 1714.5, 2695.2, 4550.0, 5448.2], bw: [61.6, 89.8, 176.4, 210.0, 280.0] },
    ah: VowelSpec { f: [662.0, 1413.3, 3236.1, 4550.0, 5413.8], bw: [72.8, 112.2, 150.0, 210.0, 280.0] },
    eh: VowelSpec { f: [502.6, 1784.8, 2656.2, 4550.0, 5356.2], bw: [61.2, 93.4, 194.8, 210.0, 280.0] },
    er: VowelSpec { f: [490.2, 1460.0, 2531.9, 4400.0, 5225.0], bw: [65.6, 109.4, 191.2, 210.0, 274.8] },
    iy: VowelSpec { f: [384.1, 2289.5, 2699.5, 4700.0, 5165.0], bw: [63.6, 105.0, 218.4, 210.0, 272.0] },
    ow: VowelSpec { f: [379.6, 875.3, 2596.6, 4500.0, 5252.0], bw: [110.8, 100.6, 174.4, 210.0, 275.6] },
    uw: VowelSpec { f: [284.0, 1060.0, 2536.5, 4500.0, 5264.0], bw: [72.8, 163.4, 166.4, 210.0, 275.6] },
};

const VOWELS_LIORA: CalibratedVowelTable = CalibratedVowelTable {
    aa: VowelSpec { f: [853.1, 1358.2, 3097.8, 4493.8, 4899.1], bw: [76.8, 140.6, 150.0, 210.0, 266.4] },
    ae: VowelSpec { f: [815.5, 1893.0, 3247.8, 4528.1, 4945.1], bw: [45.2, 124.2, 150.0, 210.0, 274.4] },
    ah: VowelSpec { f: [753.0, 1363.9, 3273.2, 4321.9, 5479.9], bw: [54.0, 131.4, 150.0, 210.0, 280.0] },
    eh: VowelSpec { f: [627.1, 2099.2, 3259.4, 4387.5, 5155.0], bw: [72.0, 119.8, 150.0, 210.0, 280.0] },
    er: VowelSpec { f: [520.6, 1141.4, 2440.0, 4231.0, 5339.0], bw: [77.2, 161.4, 204.8, 210.0, 280.0] },
    iy: VowelSpec { f: [410.5, 2693.2, 3530.0, 4493.8, 5048.0], bw: [87.2, 105.0, 150.0, 210.0, 270.0] },
    ow: VowelSpec { f: [623.8, 1145.0, 3550.0, 4321.2, 5450.0], bw: [70.4, 60.6, 150.0, 210.0, 280.0] },
    uw: VowelSpec { f: [336.2, 1050.0, 2797.5, 4314.4, 5345.0], bw: [75.6, 73.0, 213.2, 210.0, 280.0] },
};

// Calibrated Vocal-Tract Radiation & Chest/Head Body Resonance Filter Bank presets
// Fitted closed-loop against real Reference Vocal Engine captures (7-band Studio EQ + 1/3-Oct + H1..H16)
const BODY_EQ_AVELA: BodyEqSpec = BodyEqSpec {
    low_shelf_hz: 150.0,
    low_shelf_db: -1.1391,
    warm_hz: 175.0,
    warm_q: 0.90,
    warm_db: 11.1604,
    mud_hz: 360.0,
    mud_q: 0.90,
    mud_db: 6.1812,
    body_hz: 900.0,
    body_q: 0.80,
    body_db: -2.8266,
    pres_hz: 2500.0,
    pres_q: 0.70,
    pres_db: 10.8204,
    bril_hz: 5600.0,
    bril_q: 0.70,
    bril_db: 13.7074,
    air_shelf_hz: 11500.0,
    air_shelf_db: 15.1610,
    asp_air_gain: 0.5500,
    sub_hz: 52.0,
    sub_rumble: 0.0040,
    tilt_fa_scale: 2.6500,
    wg_blend: 0.08,
    bw_scale: 2.0000,
    chest_breath: 0.0000,
    piriform_hz: 5379.0,
    piriform_q: 3.6,
    piriform_db: -9.1,
    ref_f0_hz: 392.0,
    rd_pitch_slope: -0.12,
    tilt_pitch_slope_db: 0.0000,
    air_pitch_slope_db: 2.0,
    chest_rolloff_exp: 2.2,
    fine_hz: [315.0, 630.0, 1250.0, 2500.0, 4000.0, 6300.0],
    fine_q: [3.00, 3.00, 3.00, 3.00, 2.60, 2.60],
    fine_db: [-11.0154, -0.3257, 2.5114, -10.5617, -8.8961, 2.2451],
};

const BODY_EQ_CORVEN: BodyEqSpec = BodyEqSpec {
    low_shelf_hz: 85.0,
    low_shelf_db: -10.4693,
    warm_hz: 165.0,
    warm_q: 0.90,
    warm_db: 1.4337,
    mud_hz: 360.0,
    mud_q: 0.90,
    mud_db: -7.9265,
    body_hz: 900.0,
    body_q: 0.80,
    body_db: 3.2123,
    pres_hz: 2500.0,
    pres_q: 0.70,
    pres_db: 8.4108,
    bril_hz: 5600.0,
    bril_q: 0.70,
    bril_db: 18.0000,
    air_shelf_hz: 11500.0,
    air_shelf_db: 14.6336,
    asp_air_gain: 0.2200,
    sub_hz: 52.0,
    sub_rumble: 0.0025,
    tilt_fa_scale: 1.8500,
    wg_blend: 0.08,
    bw_scale: 2.0000,
    chest_breath: 0.0000,
    piriform_hz: 5391.0,
    piriform_q: 5.7,
    piriform_db: -13.5,
    ref_f0_hz: 196.0,
    rd_pitch_slope: -0.35,
    tilt_pitch_slope_db: 0.0000,
    air_pitch_slope_db: 3.5,
    chest_rolloff_exp: 3.2,
    fine_hz: [315.0, 630.0, 1250.0, 3150.0, 5000.0, 10000.0],
    fine_q: [3.00, 3.00, 3.00, 3.00, 2.60, 2.60],
    fine_db: [3.3013, 1.7204, -1.0830, -7.9067, 3.8298, 3.3759],
};

const BODY_EQ_RASKO: BodyEqSpec = BodyEqSpec {
    low_shelf_hz: 140.0,
    low_shelf_db: -8.2047,
    warm_hz: 165.0,
    warm_q: 0.90,
    warm_db: -2.1506,
    mud_hz: 360.0,
    mud_q: 0.90,
    mud_db: 1.4428,
    body_hz: 900.0,
    body_q: 0.80,
    body_db: -1.1287,
    pres_hz: 2500.0,
    pres_q: 0.70,
    pres_db: 11.8197,
    bril_hz: 5600.0,
    bril_q: 0.70,
    bril_db: 13.0542,
    air_shelf_hz: 11500.0,
    air_shelf_db: 9.3748,
    asp_air_gain: 0.2000,
    sub_hz: 52.0,
    sub_rumble: 0.0021,
    tilt_fa_scale: 1.9500,
    wg_blend: 0.08,
    bw_scale: 1.9000,
    chest_breath: 0.0000,
    piriform_hz: 5180.0,
    piriform_q: 3.8,
    piriform_db: -9.1,
    ref_f0_hz: 196.0,
    rd_pitch_slope: -0.10,
    tilt_pitch_slope_db: 0.0000,
    air_pitch_slope_db: 1.0,
    chest_rolloff_exp: 3.4,
    fine_hz: [315.0, 1000.0, 1600.0, 4000.0, 6300.0, 10000.0],
    fine_q: [3.00, 3.00, 3.00, 2.60, 2.60, 2.60],
    fine_db: [-3.7283, 4.7099, 1.6055, 12.0000, 0.0014, 1.8518],
};

const BODY_EQ_MIRELI: BodyEqSpec = BodyEqSpec {
    low_shelf_hz: 140.0,
    low_shelf_db: -6.5754,
    warm_hz: 165.0,
    warm_q: 0.90,
    warm_db: -1.4860,
    mud_hz: 360.0,
    mud_q: 0.90,
    mud_db: -4.3216,
    body_hz: 900.0,
    body_q: 0.80,
    body_db: 2.7177,
    pres_hz: 2500.0,
    pres_q: 0.70,
    pres_db: 6.0038,
    bril_hz: 5600.0,
    bril_q: 0.70,
    bril_db: 7.7092,
    air_shelf_hz: 11500.0,
    air_shelf_db: 12.8267,
    asp_air_gain: 0.2200,
    sub_hz: 52.0,
    sub_rumble: 0.0035,
    tilt_fa_scale: 1.8500,
    wg_blend: 0.08,
    bw_scale: 2.0000,
    chest_breath: 0.0040,
    piriform_hz: 4031.0,
    piriform_q: 3.0,
    piriform_db: -6.8,
    ref_f0_hz: 196.0,
    rd_pitch_slope: -0.28,
    tilt_pitch_slope_db: 0.0000,
    air_pitch_slope_db: 5.5,
    chest_rolloff_exp: 1.6,
    fine_hz: [315.0, 800.0, 1250.0, 3150.0, 5000.0, 8000.0],
    fine_q: [3.00, 3.00, 3.00, 3.00, 2.60, 2.60],
    fine_db: [-2.1958, -4.0960, 1.0051, 4.6766, 7.3227, 6.7255],
};

const BODY_EQ_VEYRA: BodyEqSpec = BodyEqSpec {
    low_shelf_hz: 140.0,
    low_shelf_db: -0.3599,
    warm_hz: 165.0,
    warm_q: 0.90,
    warm_db: 9.1588,
    mud_hz: 360.0,
    mud_q: 0.90,
    mud_db: -1.2296,
    body_hz: 900.0,
    body_q: 0.80,
    body_db: 7.1372,
    pres_hz: 2500.0,
    pres_q: 0.70,
    pres_db: 6.0879,
    bril_hz: 5600.0,
    bril_q: 0.70,
    bril_db: 14.5775,
    air_shelf_hz: 11500.0,
    air_shelf_db: 18.0000,
    asp_air_gain: 0.3000,
    sub_hz: 52.0,
    sub_rumble: 0.0033,
    tilt_fa_scale: 1.5500,
    wg_blend: 0.08,
    bw_scale: 2.0000,
    chest_breath: 0.0080,
    piriform_hz: 4828.0,
    piriform_q: 3.4,
    piriform_db: -14.5,
    ref_f0_hz: 196.0,
    rd_pitch_slope: -0.35,
    tilt_pitch_slope_db: 0.0000,
    air_pitch_slope_db: 5.0,
    chest_rolloff_exp: 1.3,
    fine_hz: [315.0, 800.0, 1250.0, 2000.0, 3150.0, 5000.0],
    fine_q: [3.00, 3.00, 3.00, 3.00, 3.00, 2.60],
    fine_db: [2.6599, -2.3052, -5.0459, 0.2415, 0.8242, -7.9562],
};

const BODY_EQ_TAVREN: BodyEqSpec = BodyEqSpec {
    low_shelf_hz: 140.0,
    low_shelf_db: -16.0000,
    warm_hz: 165.0,
    warm_q: 0.90,
    warm_db: -4.0120,
    mud_hz: 360.0,
    mud_q: 0.90,
    mud_db: -9.6373,
    body_hz: 900.0,
    body_q: 0.80,
    body_db: 18.0000,
    pres_hz: 2500.0,
    pres_q: 0.70,
    pres_db: 17.5260,
    bril_hz: 5600.0,
    bril_q: 0.70,
    bril_db: 18.0000,
    air_shelf_hz: 11500.0,
    air_shelf_db: 18.0000,
    asp_air_gain: 0.1600,
    sub_hz: 52.0,
    sub_rumble: 0.0027,
    tilt_fa_scale: 1.7500,
    wg_blend: 0.08,
    bw_scale: 2.0000,
    chest_breath: 0.0020,
    piriform_hz: 4840.0,
    piriform_q: 6.5,
    piriform_db: -15.0,
    ref_f0_hz: 196.0,
    rd_pitch_slope: -0.25,
    tilt_pitch_slope_db: 2.2000,
    air_pitch_slope_db: 2.0,
    chest_rolloff_exp: 3.4,
    fine_hz: [315.0, 630.0, 1000.0, 2000.0, 3150.0, 10000.0],
    fine_q: [3.00, 3.00, 3.00, 3.00, 3.00, 2.60],
    fine_db: [12.0000, -3.9348, -12.0000, -6.2518, -1.2119, -10.5039],
};

const BODY_EQ_ORDAN: BodyEqSpec = BodyEqSpec {
    low_shelf_hz: 140.0,
    low_shelf_db: -2.5362,
    warm_hz: 165.0,
    warm_q: 0.90,
    warm_db: -1.6643,
    mud_hz: 360.0,
    mud_q: 0.90,
    mud_db: -0.6645,
    body_hz: 900.0,
    body_q: 0.80,
    body_db: 3.1551,
    pres_hz: 2500.0,
    pres_q: 0.70,
    pres_db: 8.3748,
    bril_hz: 5600.0,
    bril_q: 0.70,
    bril_db: 18.0000,
    air_shelf_hz: 11500.0,
    air_shelf_db: 13.0401,
    asp_air_gain: 0.2400,
    sub_hz: 52.0,
    sub_rumble: 0.0010,
    tilt_fa_scale: 1.8500,
    wg_blend: 0.08,
    bw_scale: 2.0000,
    chest_breath: 0.0020,
    piriform_hz: 4055.0,
    piriform_q: 2.3,
    piriform_db: -14.5,
    ref_f0_hz: 196.0,
    rd_pitch_slope: -0.30,
    tilt_pitch_slope_db: 0.5000,
    air_pitch_slope_db: 3.5,
    chest_rolloff_exp: 3.6,
    fine_hz: [315.0, 1000.0, 1600.0, 2500.0, 5000.0, 10000.0],
    fine_q: [3.00, 3.00, 3.00, 3.00, 2.60, 2.60],
    fine_db: [-3.5108, -0.1902, 3.8816, 3.3200, -3.5725, -3.9985],
};

const BODY_EQ_LIORA: BodyEqSpec = BodyEqSpec {
    low_shelf_hz: 140.0,
    low_shelf_db: -3.3087,
    warm_hz: 165.0,
    warm_q: 0.90,
    warm_db: 17.7617,
    mud_hz: 360.0,
    mud_q: 0.90,
    mud_db: -3.0944,
    body_hz: 900.0,
    body_q: 0.80,
    body_db: 18.0000,
    pres_hz: 2500.0,
    pres_q: 0.70,
    pres_db: 7.3814,
    bril_hz: 5600.0,
    bril_q: 0.70,
    bril_db: 18.0000,
    air_shelf_hz: 11500.0,
    air_shelf_db: 15.2434,
    asp_air_gain: 0.2400,
    sub_hz: 52.0,
    sub_rumble: 0.0284,
    tilt_fa_scale: 2.2000,
    wg_blend: 0.08,
    bw_scale: 1.9000,
    chest_breath: 0.0050,
    piriform_hz: 5356.0,
    piriform_q: 5.6,
    piriform_db: -15.0,
    ref_f0_hz: 196.0,
    rd_pitch_slope: -0.45,
    tilt_pitch_slope_db: 0.0000,
    air_pitch_slope_db: 6.5,
    chest_rolloff_exp: 2.6,
    fine_hz: [315.0, 500.0, 2500.0, 4000.0, 6300.0, 10000.0],
    fine_q: [3.00, 3.00, 3.00, 2.60, 2.60, 2.60],
    fine_db: [12.0000, 5.0783, 5.6035, 9.2442, 6.6315, 12.0000],
};

#[derive(Clone, Copy)]
struct VoiceArchetypeSpec {
    tract_cm: f64,
    base_rd: f64,
    base_breath: f64,
    base_voicing: f64,
    singer_formant: f64,
    nasality: f64,
    vib_rate_hz: f64,
    vib_depth_cents: f64,
    default_mode: VocalMode,
    default_choir: usize,
    rap_default: f64,
    gain_trim: f64,
    locus_bilabial: LocusCoeffs,
    locus_alveolar: LocusCoeffs,
    locus_velar: LocusCoeffs,
    post_voiceless_delta_rd: f64,
    post_voiceless_tau_ms: f64,
    calibrated_vowels: Option<&'static CalibratedVowelTable>,
    body_eq: BodyEqSpec,
}

// ───────────────────────── Vocal Modes (8 Reference Vocal Engine Modes)
/// 8 Reference Vocal Engine Vocal Modes with independent pitch, timbre, and
/// pronunciation blend weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VocalMode {
    Natural,
    Power,
    Soft,
    Bright,
    Airy,
    Dark,
    Opera,
    Growl,
}

impl VocalMode {
    pub const ALL: [VocalMode; 8] = [
        Self::Natural,
        Self::Power,
        Self::Soft,
        Self::Bright,
        Self::Airy,
        Self::Dark,
        Self::Opera,
        Self::Growl,
    ];

    pub const fn to_norm(self) -> f64 {
        match self {
            Self::Natural => 0.0 / 7.0,
            Self::Power => 1.0 / 7.0,
            Self::Soft => 2.0 / 7.0,
            Self::Bright => 3.0 / 7.0,
            Self::Airy => 4.0 / 7.0,
            Self::Dark => 5.0 / 7.0,
            Self::Opera => 6.0 / 7.0,
            Self::Growl => 7.0 / 7.0,
        }
    }

    pub fn from_norm(v: f64) -> Self {
        let idx = ((v.clamp(0.0, 1.0) * 7.0).round() as usize).min(7);
        Self::ALL[idx]
    }

    const fn profile(self) -> ModeProfile {
        match self {
            Self::Natural => ModeProfile {
                rd_delta: 0.0,
                breath_delta: 0.0,
                tilt_delta: 0.0,
                singer_formant_delta: 0.0,
                growl: 0.0,
                vib_scale: 1.0,
                overshoot: 0.25,
                consonant_scale: 1.0,
                mouth_delta: 0.0,
            },
            Self::Power => ModeProfile {
                rd_delta: -0.45,
                breath_delta: -0.08,
                tilt_delta: 0.28,
                singer_formant_delta: 0.45,
                growl: 0.12,
                vib_scale: 1.15,
                overshoot: 0.40,
                consonant_scale: 1.30,
                mouth_delta: 0.22,
            },
            Self::Soft => ModeProfile {
                rd_delta: 0.55,
                breath_delta: 0.18,
                tilt_delta: -0.25,
                singer_formant_delta: -0.20,
                growl: 0.0,
                vib_scale: 0.80,
                overshoot: 0.15,
                consonant_scale: 0.72,
                mouth_delta: -0.15,
            },
            Self::Bright => ModeProfile {
                rd_delta: -0.18,
                breath_delta: 0.04,
                tilt_delta: 0.45,
                singer_formant_delta: 0.22,
                growl: 0.0,
                vib_scale: 1.05,
                overshoot: 0.28,
                consonant_scale: 1.25,
                mouth_delta: 0.18,
            },
            Self::Airy => ModeProfile {
                rd_delta: 0.90,
                breath_delta: 0.42,
                tilt_delta: 0.10,
                singer_formant_delta: -0.25,
                growl: 0.0,
                vib_scale: 0.75,
                overshoot: 0.12,
                consonant_scale: 0.85,
                mouth_delta: -0.05,
            },
            Self::Dark => ModeProfile {
                rd_delta: 0.15,
                breath_delta: -0.05,
                tilt_delta: -0.48,
                singer_formant_delta: -0.10,
                growl: 0.0,
                vib_scale: 0.95,
                overshoot: 0.20,
                consonant_scale: 0.82,
                mouth_delta: -0.22,
            },
            Self::Opera => ModeProfile {
                rd_delta: -0.32,
                breath_delta: -0.10,
                tilt_delta: 0.18,
                singer_formant_delta: 0.85,
                growl: 0.0,
                vib_scale: 1.65,
                overshoot: 0.35,
                consonant_scale: 1.15,
                mouth_delta: 0.28,
            },
            Self::Growl => ModeProfile {
                rd_delta: -0.52,
                breath_delta: 0.16,
                tilt_delta: 0.32,
                singer_formant_delta: 0.35,
                growl: 0.85,
                vib_scale: 0.90,
                overshoot: 0.45,
                consonant_scale: 1.35,
                mouth_delta: 0.15,
            },
        }
    }
}

#[derive(Clone, Copy)]
struct ModeProfile {
    rd_delta: f64,
    breath_delta: f64,
    tilt_delta: f64,
    singer_formant_delta: f64,
    growl: f64,
    vib_scale: f64,
    overshoot: f64,
    consonant_scale: f64,
    mouth_delta: f64,
}

// ───────────────────────── IPA / ARPAbet Phonemes (33)
/// Full IPA/ARPAbet phoneme set: 12 vowels, 3 nasals, 4 liquids/glides,
/// 7 fricatives, 6 plosives, and breath intake (`BR`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phoneme {
    // 12 Core Vowels
    AA, // /ɑ/ "ah"
    AE, // /æ/ "cat"
    AH, // /ʌ/ "but"
    AO, // /ɔ/ "caught"
    EH, // /ɛ/ "bet"
    ER, // /ɝ/ "bird"
    EY, // /eɪ/ "bay"
    IH, // /ɪ/ "bit"
    IY, // /i/ "ee"
    OW, // /oʊ/ "boat"
    UH, // /ʊ/ "book"
    UW, // /u/ "oo"
    // 3 Nasals
    M,
    N,
    NG,
    // 4 Liquids / Glides
    L,
    R,
    W,
    Y,
    // 7 Fricatives
    S,
    SH,
    F,
    TH,
    H,
    Z,
    V,
    // 6 Plosives
    P,
    T,
    K,
    B,
    D,
    G,
    // Breath intake
    BR,
}

/// Place of articulation for Lindblom (1963) / Sussman (1991) locus equations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaceOfArticulation {
    Bilabial,
    Alveolar,
    Velar,
}

impl Phoneme {
    pub const ALL: [Phoneme; 33] = [
        Self::AA, Self::AE, Self::AH, Self::AO, Self::EH, Self::ER, Self::EY, Self::IH,
        Self::IY, Self::OW, Self::UH, Self::UW,
        Self::M, Self::N, Self::NG,
        Self::L, Self::R, Self::W, Self::Y,
        Self::S, Self::SH, Self::F, Self::TH, Self::H, Self::Z, Self::V,
        Self::P, Self::T, Self::K, Self::B, Self::D, Self::G,
        Self::BR,
    ];

    pub fn from_norm(v: f64) -> Self {
        let idx = ((v.clamp(0.0, 1.0) * (Self::ALL.len() - 1) as f64).round() as usize)
            .min(Self::ALL.len() - 1);
        Self::ALL[idx]
    }

    pub const fn to_norm(self) -> f64 {
        let idx = self as usize;
        idx as f64 / (Self::ALL.len() - 1) as f64
    }

    /// True if this phoneme is one of the 12 core vowels.
    pub const fn is_vowel(self) -> bool {
        matches!(
            self,
            Self::AA | Self::AE | Self::AH | Self::AO | Self::EH | Self::ER
                | Self::EY | Self::IH | Self::IY | Self::OW | Self::UH | Self::UW
        )
    }

    /// True if this phoneme is a rounded vowel (`/u, o, ao/`) that induces
    /// anticipatory lip-rounding on a preceding fricative (Öhman 1966).
    pub const fn is_rounded_vowel(self) -> bool {
        matches!(self, Self::UW | Self::OW | Self::AO)
    }

    /// Anticipatory lip-rounding frequency multiplier for a fricative preceding this phoneme.
    /// Lowers fricative constriction resonance by `-12%` to `-18%` before `/u, o, ao/`.
    pub const fn anticipatory_rounding_scale(self) -> f64 {
        match self {
            Self::UW => 0.82, // -18%
            Self::OW => 0.85, // -15%
            Self::AO => 0.88, // -12%
            _ => 1.0,
        }
    }

    /// True if this phoneme is a fricative susceptible to anticipatory lip-rounding.
    pub const fn is_fricative(self) -> bool {
        matches!(self, Self::S | Self::SH | Self::F | Self::TH | Self::Z | Self::V)
    }

    /// True if this phoneme is a voiceless stop or fricative (`P, T, K, S, SH, F, TH, H`)
    /// that induces consonant-triggered glottal abduction breathiness (Löfqvist & McGowan 1992).
    pub const fn is_voiceless_obstruent(self) -> bool {
        matches!(
            self,
            Self::P | Self::T | Self::K | Self::S | Self::SH | Self::F | Self::TH | Self::H
        )
    }

    /// True if this phoneme is a voiceless plosive (`P, T, K`).
    pub const fn is_voiceless_stop(self) -> bool {
        matches!(self, Self::P | Self::T | Self::K)
    }

    /// True if this phoneme is a voiced plosive (`B, D, G`).
    pub const fn is_voiced_stop(self) -> bool {
        matches!(self, Self::B | Self::D | Self::G)
    }

    /// Place of articulation for locus-equation F2 onset modeling.
    pub const fn place_of_articulation(self) -> Option<PlaceOfArticulation> {
        match self {
            Self::P | Self::B | Self::M => Some(PlaceOfArticulation::Bilabial),
            Self::T | Self::D | Self::N | Self::L | Self::S | Self::Z => {
                Some(PlaceOfArticulation::Alveolar)
            }
            Self::K | Self::G | Self::NG => Some(PlaceOfArticulation::Velar),
            _ => None,
        }
    }

    /// Sussman (1991) / Lindblom (1963) locus equation `F2_onset = k * F2_vowel + c`
    /// for transitioning from this consonant into `vowel`, using voice-calibrated locus coefficients.
    fn locus_f2_onset_for_spec(self, vowel: Phoneme, spec: &VoiceArchetypeSpec) -> Option<f64> {
        if !vowel.is_vowel() {
            return None;
        }
        let place = self.place_of_articulation()?;
        let f2_vowel = vowel.target_for_spec(spec).formants[1];
        let lc = match place {
            PlaceOfArticulation::Bilabial => spec.locus_bilabial,
            PlaceOfArticulation::Alveolar => spec.locus_alveolar,
            PlaceOfArticulation::Velar => spec.locus_velar,
        };
        Some((lc.slope_k * f2_vowel + lc.intercept_c_hz).clamp(500.0, 3200.0))
    }

    /// Acoustic & articulatory target normalized to 17.0 cm reference tract length,
    /// overriding F1..F5 and B1..B5 with measured Reference Vocal Engine formants when calibrated for `spec`.
    fn target_for_spec(self, spec: &VoiceArchetypeSpec) -> PhonemeTarget {
        let mut t = self.target();
        if let Some(table) = spec.calibrated_vowels {
            if let Some(v_meas) = table.vowel_for(self) {
                // Normalize measured formants at `spec.tract_cm` back to 17.0 cm reference
                // so `length_scale = 17.0 / tract_cm` reproduces exact measured Hz at neutral gender.
                let inv_scale = spec.tract_cm / 17.0;
                for i in 0..5 {
                    t.formants[i] = v_meas.f[i] * inv_scale;
                    t.bandwidths[i] = v_meas.bw[i];
                }
            }
        }
        t
    }

    /// Sussman (1991) / Lindblom (1963) locus equation `F2_onset = k * F2_vowel + c`
    /// for transitioning from this consonant into `vowel`.
    /// - Bilabial (`P, B, M`): `k = 0.72, c = 450 Hz`
    /// - Alveolar (`T, D, N, L, S, Z`): `k = 0.42, c = 1150 Hz`
    /// - Velar (`K, G, NG`): `k = 0.85, c = 300 Hz`
    pub fn locus_f2_onset(self, vowel: Phoneme) -> Option<f64> {
        if !vowel.is_vowel() {
            return None;
        }
        let place = self.place_of_articulation()?;
        let f2_vowel = vowel.target().formants[1];
        let (k, c) = match place {
            PlaceOfArticulation::Bilabial => (0.72, 450.0),
            PlaceOfArticulation::Alveolar => (0.42, 1150.0),
            PlaceOfArticulation::Velar => (0.85, 300.0),
        };
        Some((k * f2_vowel + c).clamp(500.0, 3200.0))
    }

    /// Intrinsic vowel F0 micro-prosody shift in cents (House & Fairbanks 1953):
    /// `+18 cents` for high vowels (`/i, u/`), `-8 cents` for low vowels (`/a, ae/`).
    pub const fn intrinsic_f0_cents(self) -> f64 {
        match self {
            Self::IY | Self::UW => 18.0,
            Self::IH | Self::UH => 10.0,
            Self::AA | Self::AE => -8.0,
            _ => 0.0,
        }
    }

    /// Acoustic & articulatory target at neutral 17.0 cm vocal tract length.
    const fn target(self) -> PhonemeTarget {
        let mut t = match self {
            // Vowels (Peterson & Barney / Hillenbrand neutral 17 cm calibration)
            Self::AA => PhonemeTarget::vowel([730.0, 1090.0, 2440.0, 3400.0, 4300.0], [85.0, 105.0, 145.0, 210.0, 280.0], 0.24, 0.38, 0.85),
            Self::AE => PhonemeTarget::vowel([660.0, 1720.0, 2410.0, 3450.0, 4350.0], [80.0, 110.0, 150.0, 210.0, 280.0], 0.56, 0.34, 0.72),
            Self::AH => PhonemeTarget::vowel([620.0, 1220.0, 2550.0, 3400.0, 4300.0], [80.0, 100.0, 145.0, 210.0, 280.0], 0.34, 0.42, 0.62),
            Self::AO => PhonemeTarget::vowel([570.0, 840.0, 2410.0, 3300.0, 4250.0], [75.0, 95.0, 140.0, 200.0, 270.0], 0.30, 0.30, 0.44),
            Self::EH => PhonemeTarget::vowel([530.0, 1840.0, 2480.0, 3500.0, 4400.0], [70.0, 105.0, 145.0, 210.0, 280.0], 0.66, 0.32, 0.58),
            Self::ER => PhonemeTarget::vowel([490.0, 1350.0, 1690.0, 3350.0, 4250.0], [75.0, 100.0, 130.0, 200.0, 270.0], 0.52, 0.32, 0.48),
            Self::EY => PhonemeTarget::vowel([440.0, 2050.0, 2650.0, 3500.0, 4450.0], [65.0, 105.0, 150.0, 210.0, 280.0], 0.72, 0.26, 0.50),
            Self::IH => PhonemeTarget::vowel([390.0, 1990.0, 2550.0, 3500.0, 4450.0], [60.0, 100.0, 150.0, 210.0, 280.0], 0.70, 0.25, 0.44),
            Self::IY => PhonemeTarget::vowel([270.0, 2290.0, 3010.0, 3550.0, 4500.0], [55.0, 105.0, 165.0, 220.0, 290.0], 0.76, 0.16, 0.38),
            Self::OW => PhonemeTarget::vowel([450.0, 900.0, 2400.0, 3300.0, 4250.0], [70.0, 90.0, 140.0, 200.0, 270.0], 0.40, 0.26, 0.28),
            Self::UH => PhonemeTarget::vowel([440.0, 1020.0, 2240.0, 3300.0, 4200.0], [70.0, 95.0, 140.0, 200.0, 270.0], 0.44, 0.28, 0.34),
            Self::UW => PhonemeTarget::vowel([300.0, 870.0, 2240.0, 3200.0, 4200.0], [58.0, 85.0, 140.0, 200.0, 270.0], 0.50, 0.18, 0.16),

            // Nasals (oral closure + open velum)
            Self::M  => PhonemeTarget::nasal([260.0, 1100.0, 2150.0, 3200.0, 4100.0], 0.94, 0.04, 0.92),
            Self::N  => PhonemeTarget::nasal([270.0, 1550.0, 2300.0, 3300.0, 4200.0], 0.80, 0.05, 0.92),
            Self::NG => PhonemeTarget::nasal([280.0, 1250.0, 2200.0, 3200.0, 4150.0], 0.56, 0.05, 0.94),

            // Liquids & Glides
            Self::L => PhonemeTarget::vowel([360.0, 1050.0, 2650.0, 3450.0, 4350.0], [75.0, 110.0, 160.0, 220.0, 280.0], 0.82, 0.22, 0.42),
            Self::R => PhonemeTarget::vowel([420.0, 1280.0, 1620.0, 3300.0, 4200.0], [75.0, 110.0, 140.0, 210.0, 280.0], 0.60, 0.22, 0.40),
            Self::W => PhonemeTarget::vowel([310.0, 760.0, 2200.0, 3200.0, 4150.0], [65.0, 90.0, 145.0, 210.0, 270.0], 0.50, 0.16, 0.14),
            Self::Y => PhonemeTarget::vowel([290.0, 2220.0, 2950.0, 3550.0, 4450.0], [60.0, 105.0, 165.0, 220.0, 290.0], 0.74, 0.15, 0.36),

            // Fricatives (turbulent constriction noise)
            Self::S  => PhonemeTarget::fricative([350.0, 1700.0, 2650.0, 3600.0, 4600.0], 0.84, 0.08, 0.0, 1.05, 7800.0, 2.2),
            Self::SH => PhonemeTarget::fricative([360.0, 1850.0, 2550.0, 3450.0, 4400.0], 0.74, 0.10, 0.0, 1.42, 4350.0, 1.9),
            Self::F  => PhonemeTarget::fricative([400.0, 1300.0, 2400.0, 3400.0, 4300.0], 0.94, 0.09, 0.0, 0.62, 4800.0, 0.9),
            Self::TH => PhonemeTarget::fricative([380.0, 1500.0, 2500.0, 3450.0, 4350.0], 0.89, 0.09, 0.0, 0.55, 5200.0, 1.0),
            Self::H  => PhonemeTarget::fricative([550.0, 1400.0, 2500.0, 3450.0, 4350.0], 0.45, 0.40, 0.08, 0.68, 2200.0, 0.8),
            Self::Z  => PhonemeTarget::fricative([330.0, 1680.0, 2600.0, 3550.0, 4550.0], 0.84, 0.08, 0.68, 0.72, 5800.0, 2.0),
            Self::V  => PhonemeTarget::fricative([360.0, 1280.0, 2380.0, 3380.0, 4280.0], 0.94, 0.09, 0.72, 0.48, 4200.0, 0.9),

            // Plosives (closure + burst release)
            Self::P => {
                let mut p = PhonemeTarget::plosive([400.0, 1100.0, 2200.0, 3300.0, 4200.0], 0.95, 0.0, 8.80, 420.0, 0.75);
                p.frication = 2.10;
                p
            }
            Self::T => {
                let mut t_p = PhonemeTarget::plosive([380.0, 1750.0, 2600.0, 3500.0, 4450.0], 0.83, 0.0, 3.35, 6500.0, 1.9);
                t_p.frication = 0.95;
                t_p
            }
            Self::K => {
                let mut k = PhonemeTarget::plosive([420.0, 1450.0, 2350.0, 3400.0, 4300.0], 0.56, 0.0, 2.10, 1850.0, 1.5);
                k.frication = 0.65;
                k
            }
            Self::B => PhonemeTarget::plosive([380.0, 1080.0, 2180.0, 3280.0, 4180.0], 0.95, 0.62, 0.72, 850.0, 1.1),
            Self::D => PhonemeTarget::plosive([360.0, 1720.0, 2580.0, 3480.0, 4400.0], 0.83, 0.62, 0.76, 3400.0, 1.6),
            Self::G => PhonemeTarget::plosive([400.0, 1420.0, 2320.0, 3380.0, 4280.0], 0.56, 0.62, 0.74, 1850.0, 1.5),

            // Breath intake
            Self::BR => PhonemeTarget {
                formants: [580.0, 1450.0, 2500.0, 3450.0, 4350.0],
                bandwidths: [140.0, 180.0, 220.0, 260.0, 320.0],
                constriction_pos: 0.45,
                constriction_area: 0.55,
                lip_open: 0.55,
                velum: 0.25,
                voicing: 0.0,
                frication: 0.42,
                fric_freq: 1900.0,
                fric_q: 0.7,
                plosive: false,
                burst_strength: 0.0,
                intrinsic_f0_cents: 0.0,
            },
        };
        t.intrinsic_f0_cents = self.intrinsic_f0_cents();
        t
    }
}

#[derive(Clone, Copy)]
struct PhonemeTarget {
    formants: [f64; 5],
    bandwidths: [f64; 5],
    constriction_pos: f64,  // 0 (glottis) .. 1 (lips)
    constriction_area: f64, // 0 (closed) .. 1 (open)
    lip_open: f64,          // 0 (rounded/closed) .. 1 (wide open)
    velum: f64,             // 0 (oral) .. 1 (nasal)
    voicing: f64,           // 0 (unvoiced) .. 1 (voiced)
    frication: f64,         // turbulent noise level
    fric_freq: f64,         // constriction noise center Hz
    fric_q: f64,            // constriction noise Q
    plosive: bool,
    burst_strength: f64,
    intrinsic_f0_cents: f64, // House & Fairbanks (1953) intrinsic vowel F0 shift
}

impl PhonemeTarget {
    const fn vowel(
        formants: [f64; 5],
        bandwidths: [f64; 5],
        constriction_pos: f64,
        constriction_area: f64,
        lip_open: f64,
    ) -> Self {
        Self {
            formants,
            bandwidths,
            constriction_pos,
            constriction_area,
            lip_open,
            velum: 0.0,
            voicing: 1.0,
            frication: 0.0,
            fric_freq: 3000.0,
            fric_q: 1.0,
            plosive: false,
            burst_strength: 0.0,
            intrinsic_f0_cents: 0.0,
        }
    }

    const fn nasal(
        formants: [f64; 5],
        constriction_pos: f64,
        constriction_area: f64,
        velum: f64,
    ) -> Self {
        Self {
            formants,
            bandwidths: [85.0, 140.0, 190.0, 240.0, 300.0],
            constriction_pos,
            constriction_area,
            lip_open: 0.12,
            velum,
            voicing: 0.96,
            frication: 0.0,
            fric_freq: 2500.0,
            fric_q: 1.0,
            plosive: false,
            burst_strength: 0.0,
            intrinsic_f0_cents: 0.0,
        }
    }

    const fn fricative(
        formants: [f64; 5],
        constriction_pos: f64,
        constriction_area: f64,
        voicing: f64,
        frication: f64,
        fric_freq: f64,
        fric_q: f64,
    ) -> Self {
        Self {
            formants,
            bandwidths: [90.0, 130.0, 180.0, 230.0, 290.0],
            constriction_pos,
            constriction_area,
            lip_open: 0.32,
            velum: 0.0,
            voicing,
            frication,
            fric_freq,
            fric_q,
            plosive: false,
            burst_strength: 0.0,
            intrinsic_f0_cents: 0.0,
        }
    }

    const fn plosive(
        formants: [f64; 5],
        constriction_pos: f64,
        voicing: f64,
        burst_strength: f64,
        fric_freq: f64,
        fric_q: f64,
    ) -> Self {
        Self {
            formants,
            bandwidths: [90.0, 130.0, 180.0, 230.0, 290.0],
            constriction_pos,
            constriction_area: 0.02,
            lip_open: 0.15,
            velum: 0.0,
            voicing,
            frication: 0.35,
            fric_freq,
            fric_q,
            plosive: true,
            burst_strength,
            intrinsic_f0_cents: 0.0,
        }
    }

    /// Bilinear interpolation across the continuous vowel quadrilateral:
    /// `vowel_x`: 0 = back (/u/, /ɑ/), 1 = front (/i/, /æ/)
    /// `vowel_y`: 0 = close (/u/, /i/), 1 = open (/ɑ/, /æ/)
    fn from_vowel_morph(vowel_x: f64, vowel_y: f64) -> Self {
        let x = vowel_x.clamp(0.0, 1.0);
        let y = vowel_y.clamp(0.0, 1.0);
        let uw = Phoneme::UW.target(); // (0, 0) back-close
        let iy = Phoneme::IY.target(); // (1, 0) front-close
        let aa = Phoneme::AA.target(); // (0, 1) back-open
        let ae = Phoneme::AE.target(); // (1, 1) front-open
        let top = Self::lerp(&uw, &iy, x);
        let bot = Self::lerp(&aa, &ae, x);
        Self::lerp(&top, &bot, y)
    }

    #[inline]
    fn lerp(a: &Self, b: &Self, t: f64) -> Self {
        let u = t.clamp(0.0, 1.0);
        let m = 1.0 - u;
        let mut formants = [0.0; 5];
        let mut bandwidths = [0.0; 5];
        for i in 0..5 {
            formants[i] = a.formants[i] * m + b.formants[i] * u;
            bandwidths[i] = a.bandwidths[i] * m + b.bandwidths[i] * u;
        }
        Self {
            formants,
            bandwidths,
            constriction_pos: a.constriction_pos * m + b.constriction_pos * u,
            constriction_area: a.constriction_area * m + b.constriction_area * u,
            lip_open: a.lip_open * m + b.lip_open * u,
            velum: a.velum * m + b.velum * u,
            voicing: a.voicing * m + b.voicing * u,
            frication: a.frication * m + b.frication * u,
            fric_freq: a.fric_freq * m + b.fric_freq * u,
            fric_q: a.fric_q * m + b.fric_q * u,
            plosive: if u >= 0.5 { b.plosive } else { a.plosive },
            burst_strength: a.burst_strength * m + b.burst_strength * u,
            intrinsic_f0_cents: a.intrinsic_f0_cents * m + b.intrinsic_f0_cents * u,
        }
    }
}

/// One queued phoneme event for coarticulated lyrical singing or rap-chant.
#[derive(Clone, Copy, Debug)]
pub struct PhonemeEvent {
    pub phoneme: Phoneme,
    pub duration_s: f64,
    pub strength: f64,
}

// ───────────────────────── Controls Table (39 controls)
macro_rules! controls {
    ($( $i:ident $id:literal $name:literal $g:ident $cc:expr, $bip:literal $def:literal; )*) => {
        #[allow(non_camel_case_types, dead_code)]
        #[derive(Clone, Copy)]
        #[repr(usize)]
        enum K { $($i,)* N }
        static CONTROLS: &[ControlSpec] = &[
            $( ControlSpec { id: $id, name: $name, group: ControlGroup::$g, cc: $cc, bipolar: $bip }, )*
        ];
        const DEFAULTS: [f64; K::N as usize] = [ $($def,)* ];
    };
}

controls! {
    // 9 Reference Vocal Engine Base Vocal Parameters
    PITCH_DELTA "pitch_delta" "Pitch delta (-2..+2 semitones)" Tuning None, true 0.5;
    VIB_ENV "vibrato_env" "Vibrato envelope (CC 1)" Performance Some(1), false 0.35;
    LOUDNESS "loudness" "Loudness / vocal effort (CC 11)" Performance Some(11), false 0.70;
    TENSION "tension" "Glottal tension (-1..+1)" Excitation Some(14), true 0.5;
    BREATHINESS "breathiness" "Breathiness / glottal aspiration" Excitation Some(15), false 0.15;
    VOICING "voicing" "Voicing (whisper to modal)" Excitation Some(16), false 0.95;
    GENDER "gender" "Gender / vocal tract length (-1..+1)" Resonator Some(17), true 0.5;
    TONE_SHIFT "tone_shift" "Tone shift / chest-head balance (-1..+1)" Resonator Some(18), true 0.5;
    MOUTH_OPEN "mouth_opening" "Mouth opening / lip aperture (CC 74)" Resonator Some(74), false 0.55;

    // 8 Vocal Modes + independent Pitch / Timbre / Pronunciation blends
    VOCAL_MODE "vocal_mode" "Vocal mode (8 modes)" Performance Some(20), false 0.0;
    MODE_PITCH "mode_pitch" "Vocal mode pitch weight" Performance Some(21), false 0.65;
    MODE_TIMBRE "mode_timbre" "Vocal mode timbre weight" Excitation Some(22), false 0.75;
    MODE_PRON "mode_pronunciation" "Vocal mode pronunciation weight" Mechanics Some(23), false 0.70;

    // Articulation, Vowel Morph & Rap-Chant
    VOWEL_X "vowel_x" "Vowel morph X (back to front)" Resonator Some(24), false 0.25;
    VOWEL_Y "vowel_y" "Vowel morph Y (close to open)" Resonator Some(25), false 0.85;
    PHONEME_SEL "phoneme" "Active phoneme selector" Mechanics Some(26), false 0.0;
    CONS_STR "consonant_strength" "Consonant strength" Mechanics Some(27), false 0.65;
    PHON_TIME "phoneme_timing" "Phoneme coarticulation speed" Mechanics Some(28), false 0.50;
    RAP_MODE "rap_mode" "Sing to Rap-Chant mode" Performance Some(29), false 0.0;

    // Vibrato Rate & Portamento
    VIB_RATE "vibrato_rate" "Vibrato rate (3.5..8.5 Hz)" Performance Some(76), false 0.42;
    PORTAMENTO "portamento" "Legato portamento time" Performance Some(5), false 0.25;

    // Choir Mode & Expressive Retakes
    CHOIR_VOICES "choir_voices" "Choir voices (1..8)" Space Some(30), false 0.0;
    CHOIR_SEP "choir_seating_separation" "Choir seating stereo separation" Space Some(31), false 0.60;
    SEED_DUR "seed_duration" "Expressive retake seed (duration)" Performance None, false 0.1;
    SEED_PITCH "seed_pitch" "Expressive retake seed (pitch)" Performance None, false 0.2;
    SEED_TIMBRE "seed_timbre" "Expressive retake seed (timbre)" Performance None, false 0.3;

    // Reference Vocal Engine .svp Vocal Channel FX Strip
    ROOM_X "room_position_x" "Room position X (-1..+1)" Space None, true 0.5;
    ROOM_Y "room_position_y" "Room position Y (near to far)" Space None, false 0.25;
    ROOM_SIZE "room_size" "Room size" Space Some(90), false 0.45;
    ROOM_GAIN "room_reflection_gain" "Room reflection gain" Space None, false 0.22;
    EQ_LSHELF "eq_low_shelf" "Post-room EQ low shelf" Space None, true 0.5;
    EQ_LOW "eq_low" "Post-room EQ low band" Space None, true 0.5;
    EQ_MID "eq_mid" "Post-room EQ mid band" Space None, true 0.5;
    EQ_HIGH "eq_high" "Post-room EQ high band" Space None, true 0.5;
    COMP_AMT "comp_amount" "Vocal compressor amount" Mechanics None, false 0.35;
    REV_PRE "reverb_pre_delay" "Studio reverb pre-delay" Space None, false 0.20;
    REV_DECAY "reverb_decay" "Studio reverb decay" Space None, false 0.40;
    REV_WET "reverb_dry_wet" "Studio reverb dry/wet" Space Some(91), false 0.18;
    VOLUME "volume" "Master output volume (CC 7)" Performance Some(7), false 0.80;
}

const NC: usize = K::N as usize;

/// All normalized 0..1 vocal parameters in `controls()` order.
#[derive(Clone, Copy, Debug)]
pub struct VocalParams {
    pub values: [f64; NC],
}

impl VocalParams {
    pub fn for_kind(kind: VocalVoiceKind) -> Self {
        let mut v = DEFAULTS;
        let sp = kind.spec();
        v[K::BREATHINESS as usize] = sp.base_breath;
        v[K::VOICING as usize] = sp.base_voicing;
        v[K::VOCAL_MODE as usize] = sp.default_mode.to_norm();
        v[K::VIB_RATE as usize] = ((sp.vib_rate_hz - 3.5) / 5.0).clamp(0.0, 1.0);
        v[K::VIB_ENV as usize] = (sp.vib_depth_cents / 80.0).clamp(0.0, 1.0);
        v[K::CHOIR_VOICES as usize] = ((sp.default_choir.saturating_sub(1)) as f64 / 7.0).clamp(0.0, 1.0);
        v[K::RAP_MODE as usize] = sp.rap_default;
        // Neutral gender = 0.5 (each archetype already has its own calibrated tract_cm)
        v[K::GENDER as usize] = 0.5;
        if kind == VocalVoiceKind::WhisperASMR {
            v[K::ROOM_Y as usize] = 0.08;
            v[K::REV_WET as usize] = 0.10;
            v[K::COMP_AMT as usize] = 0.45;
        } else if kind == VocalVoiceKind::OperaDiva {
            v[K::REV_WET as usize] = 0.28;
            v[K::REV_DECAY as usize] = 0.58;
            v[K::MOUTH_OPEN as usize] = 0.72;
        } else if kind == VocalVoiceKind::ChoirEnsemble {
            v[K::CHOIR_SEP as usize] = 0.85;
            v[K::REV_WET as usize] = 0.30;
            v[K::REV_DECAY as usize] = 0.62;
        }
        Self { values: v }
    }

    pub fn get(&self, id: &str) -> Option<f64> {
        CONTROLS.iter().position(|c| c.id == id).map(|i| self.values[i])
    }

    pub fn set(&mut self, id: &str, val: f64) -> bool {
        if let Some(i) = CONTROLS.iter().position(|c| c.id == id) {
            self.values[i] = val.clamp(0.0, 1.0);
            true
        } else {
            false
        }
    }

    #[inline]
    fn v(&self, k: K) -> f64 {
        self.values[k as usize]
    }

    #[inline]
    fn bipolar(&self, k: K) -> f64 {
        self.values[k as usize] * 2.0 - 1.0
    }
}

impl Default for VocalParams {
    fn default() -> Self {
        Self::for_kind(VocalVoiceKind::SopranoPop)
    }
}

// ───────────────────────── Lightweight ZDF & Biquad DSP Primitives
/// Zero-Delay-Feedback State-Variable Filter (Andrew Simper / Vadim Zavalishin).
#[derive(Clone, Copy, Default)]
struct ZdfSvf {
    ic1eq: f64,
    ic2eq: f64,
    g: f64,
    k: f64,
    a1: f64,
    a2: f64,
    a3: f64,
}

impl ZdfSvf {
    #[inline]
    fn set(&mut self, fs: f64, fc: f64, q: f64) {
        let fc = fc.clamp(30.0, fs * 0.44);
        let q = q.clamp(0.4, 32.0);
        self.g = (PI * fc / fs).tan();
        self.k = 1.0 / q;
        self.a1 = 1.0 / (1.0 + self.g * (self.g + self.k));
        self.a2 = self.g * self.a1;
        self.a3 = self.g * self.a2;
    }

    #[inline]
    fn process_bp(&mut self, x: f64) -> f64 {
        let v3 = x - self.ic2eq;
        let v1 = self.a1 * self.ic1eq + self.a2 * v3;
        let v2 = self.ic2eq + self.a2 * self.ic1eq + self.a3 * v3;
        self.ic1eq = 2.0 * v1 - self.ic1eq;
        self.ic2eq = 2.0 * v2 - self.ic2eq;
        v1
    }

    /// Zero-Delay-Feedback 2-pole all-pole lowpass resonator (unity DC gain, peak = Q at fc).
    #[inline]
    fn process_lp(&mut self, x: f64) -> f64 {
        let v3 = x - self.ic2eq;
        let v1 = self.a1 * self.ic1eq + self.a2 * v3;
        let v2 = self.ic2eq + self.a2 * self.ic1eq + self.a3 * v3;
        self.ic1eq = 2.0 * v1 - self.ic1eq;
        self.ic2eq = 2.0 * v2 - self.ic2eq;
        v2
    }

    fn reset(&mut self) {
        self.ic1eq = 0.0;
        self.ic2eq = 0.0;
    }
}

/// Direct Form II Transposed Biquad for EQ & tilt shaping.
#[derive(Clone, Copy)]
struct BiquadEq {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Default for BiquadEq {
    fn default() -> Self {
        Self { b0: 1.0, b1: 0.0, b2: 0.0, a1: 0.0, a2: 0.0, z1: 0.0, z2: 0.0 }
    }
}

impl BiquadEq {
    fn set_peaking(&mut self, fs: f64, fc: f64, q: f64, gain_db: f64) {
        let fc = fc.clamp(25.0, fs * 0.45);
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w0 = TWO_PI * fc / fs;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.2));
        let b0 = 1.0 + alpha * a;
        let b1 = -2.0 * cos_w0;
        let b2 = 1.0 - alpha * a;
        let a0 = 1.0 + alpha / a;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha / a;
        let inv = 1.0 / a0;
        self.b0 = b0 * inv;
        self.b1 = b1 * inv;
        self.b2 = b2 * inv;
        self.a1 = a1 * inv;
        self.a2 = a2 * inv;
    }

    fn set_low_shelf(&mut self, fs: f64, fc: f64, gain_db: f64) {
        let fc = fc.clamp(25.0, fs * 0.45);
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w0 = TWO_PI * fc / fs;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / 2.0 * 1.41421356;
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let b0 = a * ((a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha);
        let b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0);
        let b2 = a * ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha);
        let a0 = (a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        let a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cos_w0);
        let a2 = (a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha;
        let inv = 1.0 / a0;
        self.b0 = b0 * inv;
        self.b1 = b1 * inv;
        self.b2 = b2 * inv;
        self.a1 = a1 * inv;
        self.a2 = a2 * inv;
    }

    fn set_high_shelf(&mut self, fs: f64, fc: f64, gain_db: f64) {
        let fc = fc.clamp(25.0, fs * 0.45);
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w0 = TWO_PI * fc / fs;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / 2.0 * 1.41421356;
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let b0 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha);
        let b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0);
        let b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha);
        let a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        let a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0);
        let a2 = (a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha;
        let inv = 1.0 / a0;
        self.b0 = b0 * inv;
        self.b1 = b1 * inv;
        self.b2 = b2 * inv;
        self.a1 = a1 * inv;
        self.a2 = a2 * inv;
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

#[derive(Clone, Copy, Default)]
struct DcBlocker {
    x1: f64,
    y1: f64,
    r: f64,
}

impl DcBlocker {
    fn new(fs: f64, fc: f64) -> Self {
        let r = 1.0 - (TWO_PI * fc / fs).min(0.25);
        Self { x1: 0.0, y1: 0.0, r }
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = x - self.x1 + self.r * self.y1;
        self.x1 = x;
        self.y1 = y;
        y
    }

    fn reset(&mut self) {
        self.x1 = 0.0;
        self.y1 = 0.0;
    }
}

#[inline]
fn hash_f64(seed: u64, salt: u64) -> f64 {
    let mut z = seed
        .wrapping_add(salt.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

#[inline]
fn smoothstep_c2(u: f64) -> f64 {
    let t = u.clamp(0.0, 1.0);
    t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)
}

// ───────────────────────── Physiological Glottal Source (2× Oversampled)
/// Liljencrants-Fant (LF) glottal flow derivative model parameterized by Fant's
/// `Rd` (`0.30` pressed belt ↔ `1.0` modal ↔ `2.50` breathy/falsetto), with
/// 1/f pink-filtered micro-jitter/shimmer, vocal fry / diplophonia, and
/// glottal-cycle-modulated turbulent aspiration noise.
#[derive(Clone)]
struct GlottalSource {
    phase: f64,
    cycle_parity: bool,
    cycle_jitter: f64,
    cycle_shimmer: f64,
    pink_jit: PinkNoise,
    pink_shim: PinkNoise,
    asp_rng: Rng,
    // 3-band D4C-style HNR(f): <1.5 kHz harmonic, 1.8-4 kHz mid_asp, 4.5-12 kHz air_asp
    asp_mid_bp: ZdfSvf,
    asp_air_bp: ZdfSvf,
    asp_hp_x1: f64,
    whisper_lp: f64,
    dc: DcBlocker,
    // Smoothed LF spectral tilt for high-Rd softness
    tilt_lp: f64,
}

impl GlottalSource {
    fn new(fs2: f64, seed: u64) -> Self {
        let mut asp_mid_bp = ZdfSvf::default();
        asp_mid_bp.set(fs2, 2800.0, 1.15);
        let mut asp_air_bp = ZdfSvf::default();
        asp_air_bp.set(fs2, 7200.0, 0.85);
        Self {
            phase: 0.0,
            cycle_parity: false,
            cycle_jitter: 0.0,
            cycle_shimmer: 1.0,
            pink_jit: PinkNoise::new(seed ^ 0x1111_2222_3333_4444),
            pink_shim: PinkNoise::new(seed ^ 0x5555_6666_7777_8888),
            asp_rng: Rng::new(seed ^ 0x9999_AAAA_BBBB_CCCC),
            asp_mid_bp,
            asp_air_bp,
            asp_hp_x1: 0.0,
            whisper_lp: 0.0,
            dc: DcBlocker::new(fs2, 24.0),
            tilt_lp: 0.0,
        }
    }

    fn reset(&mut self) {
        self.phase = 0.0;
        self.cycle_parity = false;
        self.cycle_jitter = 0.0;
        self.cycle_shimmer = 1.0;
        self.asp_mid_bp.reset();
        self.asp_air_bp.reset();
        self.asp_hp_x1 = 0.0;
        self.whisper_lp = 0.0;
        self.dc.reset();
        self.tilt_lp = 0.0;
    }

    /// Evaluates one 2×-oversampled glottal flow derivative sample.
    /// Returns `(glottal_excitation, air_aspiration)`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        fs2: f64,
        f0_hz: f64,
        rd: f64,
        voicing: f64,
        breathiness: f64,
        growl: f64,
        jitter_amt: f64,
        shimmer_amt: f64,
        tilt_fa_scale: f64,
    ) -> (f64, f64) {
        let rd = rd.clamp(0.30, 2.50);

        // Vocal fry / diplophonia at low F0 (< 95 Hz) or high growl
        let fry = ((95.0 - f0_hz) / 45.0).clamp(0.0, 1.0) * 0.45 + growl * 0.65;
        let diplo_pitch = if self.cycle_parity { 1.0 + 0.09 * fry } else { 1.0 - 0.09 * fry };
        let diplo_amp = if self.cycle_parity { 1.0 + 0.24 * fry } else { (1.0 - 0.28 * fry).max(0.25) };

        let eff_f0 = (f0_hz * (1.0 + self.cycle_jitter) * diplo_pitch).clamp(35.0, fs2 * 0.18);
        let inc = eff_f0 / fs2;
        self.phase += inc;

        if self.phase >= 1.0 {
            self.phase -= 1.0;
            self.cycle_parity = !self.cycle_parity;
            // 1/f pink-filtered micro-jitter & shimmer sampled once per glottal cycle
            let pj = self.pink_jit.next();
            let ps = self.pink_shim.next();
            self.cycle_jitter = (pj * 0.012 * jitter_amt).clamp(-0.04, 0.04);
            self.cycle_shimmer = (1.0 + ps * 0.08 * shimmer_amt).clamp(0.75, 1.25);
        }

        let t = self.phase;

        // Fant (1995) Rd -> LF shape parameters
        let ra = ((-1.0 + 4.8 * rd) * 0.01).clamp(0.005, 0.145);
        let rk = ((22.4 + 11.8 * rd) * 0.01).clamp(0.22, 0.56);
        let te = (0.44 + 0.13 * rd).clamp(0.34, 0.78);
        let tp = te / (1.0 + rk);
        let ta = ra;

        // Open-phase glottal flow envelope u_g(t) in [0, 1] for cycle-modulated aspiration
        let open_env = if t < te {
            let s = (PI * t / te).sin();
            s * s
        } else {
            let dt = (t - te) / ta.max(0.004);
            (-dt * 1.4).exp() * 0.25
        };

        // LF glottal flow derivative E(t)
        let lf_raw = if t < te {
            let wg = PI / tp;
            // Growth factor alpha decreases with Rd (sharper negative peak at low Rd)
            let alpha = (2.8 / (rd + 0.35) - 0.55).clamp(0.2, 4.2);
            let e_te = (alpha * te).exp() * (wg * te).sin();
            let norm = if e_te.abs() > 1e-4 { -1.0 / e_te } else { 1.0 };
            let val = (alpha * t).exp() * (wg * t).sin() * norm;
            val.clamp(-1.8, 1.8)
        } else {
            // Exponential return phase from -1.0 to 0.0 over [te, 1.0]
            let eps = 1.0 / ta.max(0.004);
            let span = (1.0 - te).max(0.05);
            let e_end = (-eps * span).exp();
            let denom = (1.0 - e_end).max(1e-6);
            -((-eps * (t - te)).exp() - e_end) / denom
        };

        // Fant (1995) return-phase spectral tilt corner frequency: F_a = f0 / (2 * pi * Ra)
        // High Rd -> lower F_a -> smooth natural glottal rolloff and realistic H1*-H2* (9.5..11.6 dB)
        let fa_hz = (eff_f0 / (TWO_PI * ra) * tilt_fa_scale).clamp(180.0, fs2 * 0.40);
        let a_tilt = (-TWO_PI * fa_hz / fs2).exp();
        self.tilt_lp = (1.0 - a_tilt) * lf_raw + a_tilt * self.tilt_lp;
        let voiced_sig = self.dc.process(self.tilt_lp) * self.cycle_shimmer * diplo_amp;

        // 3-Band Glottal-Cycle-Modulated Aperiodicity (D4C-style HNR(f)):
        // - < 1.5 kHz: clean harmonic core with natural pink jitter/shimmer
        // - 1.8–4.0 kHz (mid_asp): tightly cycle-modulated glottal breathiness
        // - 4.5–12.0 kHz (air_asp): cycle-modulated high-band air turbulence
        let white = self.asp_rng.next_bipolar();
        let hp = white - 0.72 * self.asp_hp_x1;
        self.asp_hp_x1 = white;
        let mid_asp = self.asp_mid_bp.process_bp(hp);
        let hi_asp = self.asp_air_bp.process_bp(hp);
        let mid_mod = 0.18 + 0.82 * open_env;
        let air_mod = 0.28 + 0.72 * open_env;

        let whisper_gain = (1.0 - voicing).clamp(0.0, 1.0);
        let voiced_scale = (voicing / 0.95).clamp(0.0, 1.0);
        let base_w = whisper_gain.min(0.05) * voiced_scale;
        let deep_w = (whisper_gain - 0.05).max(0.0);

        let breath_glot = (0.38 * mid_asp * mid_mod + 0.55 * hi_asp * air_mod + 0.14 * hp * air_mod)
            * (breathiness * 0.24 * voiced_scale);
        let breath_air = (0.20 * mid_asp * mid_mod + 0.85 * hi_asp * air_mod + 0.18 * hp * air_mod)
            * (breathiness * 0.26 * voiced_scale);
        let shaped_w = 0.48 * mid_asp + 0.72 * hi_asp + 0.22 * hp;
        let base_w_sig = shaped_w * (base_w * 0.065);
        let deep_w_sig = if deep_w > 1e-6 {
            let a_w = (-TWO_PI * 5200.0 / fs2).exp();
            self.whisper_lp = (1.0 - a_w) * shaped_w + a_w * self.whisper_lp;
            self.whisper_lp * (deep_w * 0.015)
        } else {
            self.whisper_lp *= 0.99;
            0.0
        };
        let glot_asp = breath_glot + base_w_sig + deep_w_sig;
        let air_asp = breath_air + base_w_sig + deep_w_sig * 0.85;

        let out = voiced_sig * voicing + glot_asp;
        (out, air_asp)
    }
}

// ───────────────────────── Coupled 48-Section Kelly-Lochbaum Vocal Tract + Nasal Branch
/// 2×-oversampled 1D acoustic tube waveguide with:
/// - Fractional-length continuous Kelly-Lochbaum scattering (`13.5..20.5 cm`)
/// - Visco-thermal wall losses
/// - Coupled parallel nasal tract branch via 3-way velopharyngeal scattering junction
/// - Levine-Schwinger lip radiation filter
/// - Epilaryngeal Singer's Formant (`2.8–3.2 kHz`) + 5-band ZDF formant precision reinforcer
#[derive(Clone)]
struct VocalTract {
    fs2: f64,
    // Oral/pharyngeal waveguide traveling waves
    wg_f: [f64; MAX_WG],
    wg_b: [f64; MAX_WG],
    wg_k: [f64; MAX_WG],
    wg_loss: [f64; MAX_WG],
    n_sec: usize,
    frac_end: f64,
    lip_prev_f: f64,
    // Coupled nasal tract branch
    ns_f: [f64; MAX_NASAL],
    ns_b: [f64; MAX_NASAL],
    ns_k: [f64; MAX_NASAL],
    n_nasal: usize,
    vp_idx: usize,
    // Velopharyngeal 3-way junction admittance ratios
    vp_alpha_p: f64,
    vp_alpha_o: f64,
    vp_alpha_n: f64,
    // Levine-Schwinger lip & nasal radiation states
    lip_lp: f64,
    lip_rad_a: f64,
    lip_prev_rad: f64,
    nasal_lp: f64,
    // Canonical 48-section area profile (cm^2) for visualizer
    areas_48: [f64; NS],
    // Hybrid ZDF cascade all-pole formant resonators (F1..F5 + Singer's Formant)
    formants: [ZdfSvf; 5],
    // Fant (1960) Higher-Pole Correction (2-stage high-shelf compensating infinite higher poles F6+)
    hpc_eq: [BiquadEq; 2],
    // Physical piriform-fossa antiformant spectral zero (Dang & Honda 1997; 4.0-5.4 kHz)
    piriform_notch: BiquadEq,
    // Pitch-register chest-to-head spectral tilt shelf
    pitch_tilt_eq: BiquadEq,
    pitch_air_scale: f64,
    chest_reg_scale: f64,
    singer_svf: ZdfSvf,
    singer_gain: f64,
    // Calibrated 13-Band Vocal-Tract Radiation & Fine-Coloration Filter Bank (zero-alloc)
    body_eq: [BiquadEq; 13],
    air_lp_state: f64,
    air_lp_a: f64,
    asp_air_gain: f64,
    sub_hz: f64,
    sub_rumble: f64,
    chest_breath: f64,
    sub_svf: ZdfSvf,
    sub_svf2: ZdfSvf,
    chest_svf: ZdfSvf,
    chest_svf2: ZdfSvf,
    sub_rng: Rng,
    wg_blend: f64,
    // Tone shift tilt, tension upper-harmonic shelf & output DC blocker
    tilt_eq: BiquadEq,
    tension_eq: BiquadEq,
    tension_active: bool,
    // Nasal murmur low-pass damping (strictly inactive on oral vowels where target.velum == 0)
    nasal_murmur_amt: f64,
    nasal_murmur_lp1: f64,
    nasal_murmur_lp2: f64,
    nasal_murmur_a: f64,
    dc_out: DcBlocker,
    // Cached geometry to avoid redundant trig updates
    ctrl_countdown: u32,
}

impl VocalTract {
    fn new(fs2: f64) -> Self {
        let mut hpc0 = BiquadEq::default();
        let mut hpc1 = BiquadEq::default();
        hpc0.set_high_shelf(fs2, 1600.0, 19.5);
        hpc1.set_high_shelf(fs2, 4200.0, 19.5);
        let mut sub_svf = ZdfSvf::default();
        sub_svf.set(fs2, 52.0, 1.4);
        let mut chest_svf = ZdfSvf::default();
        chest_svf.set(fs2, 152.0, 2.2);
        let mut t = Self {
            fs2,
            wg_f: [0.0; MAX_WG],
            wg_b: [0.0; MAX_WG],
            wg_k: [0.0; MAX_WG],
            wg_loss: [0.996; MAX_WG],
            n_sec: 48,
            frac_end: 0.0,
            lip_prev_f: 0.0,
            ns_f: [0.0; MAX_NASAL],
            ns_b: [0.0; MAX_NASAL],
            ns_k: [0.0; MAX_NASAL],
            n_nasal: 24,
            vp_idx: 24,
            vp_alpha_p: 0.5,
            vp_alpha_o: 0.5,
            vp_alpha_n: 0.0,
            lip_lp: 0.0,
            lip_rad_a: 0.72,
            lip_prev_rad: 0.0,
            nasal_lp: 0.0,
            areas_48: [2.5; NS],
            formants: [ZdfSvf::default(); 5],
            hpc_eq: [hpc0, hpc1],
            piriform_notch: BiquadEq::default(),
            pitch_tilt_eq: BiquadEq::default(),
            pitch_air_scale: 1.0,
            chest_reg_scale: 1.0,
            singer_svf: ZdfSvf::default(),
            singer_gain: 0.0,
            body_eq: [BiquadEq::default(); 13],
            air_lp_state: 0.0,
            air_lp_a: (-TWO_PI * 15_500.0 / fs2).exp(),
            asp_air_gain: 0.14,
            sub_hz: 52.0,
            sub_rumble: 0.0,
            chest_breath: 0.0,
            sub_svf,
            sub_svf2: sub_svf,
            chest_svf,
            chest_svf2: chest_svf,
            sub_rng: Rng::new(0x55BB_1234_CAFE_7788),
            wg_blend: 0.10,
            tilt_eq: BiquadEq::default(),
            tension_eq: BiquadEq::default(),
            tension_active: false,
            nasal_murmur_amt: 0.0,
            nasal_murmur_lp1: 0.0,
            nasal_murmur_lp2: 0.0,
            nasal_murmur_a: (-TWO_PI * 260.0 / fs2).exp(),
            dc_out: DcBlocker::new(fs2, 22.0),
            ctrl_countdown: 0,
        };
        t.singer_svf.set(fs2, 3000.0, 6.5);
        t.update_geometry(
            &Phoneme::AA.target(),
            17.0,
            0.55,
            0.55,
            0.0,
            0.0,
            0.2,
            0.0,
            220.0,
            &BodyEqSpec::NEUTRAL,
            0.0,
            0.0,
            1,
        );
        t
    }

    fn reset(&mut self) {
        self.wg_f.fill(0.0);
        self.wg_b.fill(0.0);
        self.ns_f.fill(0.0);
        self.ns_b.fill(0.0);
        self.lip_prev_f = 0.0;
        self.lip_lp = 0.0;
        self.lip_prev_rad = 0.0;
        self.nasal_lp = 0.0;
        for f in &mut self.formants {
            f.reset();
        }
        for eq in &mut self.hpc_eq {
            eq.reset();
        }
        self.piriform_notch.reset();
        self.pitch_tilt_eq.reset();
        self.pitch_air_scale = 1.0;
        self.chest_reg_scale = 1.0;
        self.singer_svf.reset();
        for eq in &mut self.body_eq {
            eq.reset();
        }
        self.air_lp_state = 0.0;
        self.sub_svf.reset();
        self.sub_svf2.reset();
        self.chest_svf.reset();
        self.chest_svf2.reset();
        self.tilt_eq.reset();
        self.tension_eq.reset();
        self.tension_active = false;
        self.nasal_murmur_amt = 0.0;
        self.nasal_murmur_lp1 = 0.0;
        self.nasal_murmur_lp2 = 0.0;
        self.dc_out.reset();
        self.ctrl_countdown = 0;
    }

    #[allow(clippy::too_many_arguments)]
    fn update_geometry(
        &mut self,
        target: &PhonemeTarget,
        tract_cm: f64,
        mouth_opening: f64,
        base_mouth_open: f64,
        tone_shift: f64,
        tension: f64,
        singer_formant_amt: f64,
        extra_nasality: f64,
        f0_hz: f64,
        body_spec: &BodyEqSpec,
        wear_loss: f64,
        wear_struct: f64,
        wear_seed: u64,
    ) {
        let tract_cm = tract_cm.clamp(12.5, 22.0);
        let eff_len = (tract_cm * self.fs2 / C_AIR_CM).clamp(24.0, (MAX_WG - 3) as f64);
        self.n_sec = eff_len.floor() as usize;
        self.frac_end = eff_len - self.n_sec as f64;
        self.vp_idx = (self.n_sec / 2).clamp(8, self.n_sec - 4);

        // Build canonical 48-section vocal tract area function (cm^2)
        // x = 0: glottis/epilarynx, x = 0.3: pharynx, x = 0.5: velum, x = 0.7: palate, x = 1.0: lips
        let epi_narrow = 0.45 + 0.35 * singer_formant_amt;
        let jaw_factor = 0.55 + 1.15 * mouth_opening;
        let phar_bal = 1.0 - 0.28 * tone_shift; // negative tone_shift -> wider pharynx (chest)
        let oral_bal = 1.0 + 0.28 * tone_shift; // positive tone_shift -> brighter oral cavity (head)

        for i in 0..NS {
            let x = (i as f64 + 0.5) / NS as f64;
            // Base anatomical vocal tract profile
            let mut a = 2.6;
            // Epilarynx tube (x in 0..0.12)
            let g_epi = (-((x - 0.05) / 0.055).powi(2)).exp();
            a *= 1.0 - epi_narrow * g_epi;
            // Pharyngeal cavity (x in 0.15..0.48)
            let g_phar = (-((x - 0.30) / 0.16).powi(2)).exp();
            a *= 1.0 + (phar_bal - 1.0) * g_phar;
            // Oral cavity & front jaw (x in 0.55..1.0)
            let g_oral = (-((x - 0.80) / 0.20).powi(2)).exp();
            a *= (1.0 + (oral_bal - 1.0) * g_oral) * (1.0 + (jaw_factor - 1.0) * 0.65 * g_oral);
            // Primary articulatory constriction (tongue body / tip / lips)
            let g_cons = (-((x - target.constriction_pos) / 0.11).powi(2)).exp();
            let cons_depth = (1.0 - target.constriction_area).clamp(0.0, 0.96);
            a *= 1.0 - cons_depth * g_cons;
            // Lip rounding / aperture at x = 0.95..1.0
            let g_lip = (-((x - 0.98) / 0.065).powi(2)).exp();
            let lip_scale = (0.28 + 1.45 * target.lip_open * (0.45 + 0.95 * mouth_opening)).clamp(0.18, 2.8);
            a *= 1.0 + (lip_scale - 1.0) * g_lip;
            // Structural wear irregularity (bit-identical when wear_struct == 0)
            if wear_struct > 0.0 {
                let irr = hash_f64(wear_seed, 100 + i as u64);
                a *= 1.0 + 0.14 * wear_struct * irr;
            }
            self.areas_48[i] = a.clamp(0.08, 12.0);
        }

        // Resample canonical 48-section profile onto active waveguide length `n_sec`
        let base_loss = 0.0028 * (1.0 + 1.3 * wear_loss);
        let mut sec_area = [2.5; MAX_WG];
        for i in 0..self.n_sec {
            let pos = (i as f64 / (self.n_sec.saturating_sub(1).max(1)) as f64) * (NS - 1) as f64;
            let i0 = (pos.floor() as usize).min(NS - 1);
            let i1 = (i0 + 1).min(NS - 1);
            let fr = pos - i0 as f64;
            let area = self.areas_48[i0] * (1.0 - fr) + self.areas_48[i1] * fr;
            sec_area[i] = area;
            // Visco-thermal wall losses increase in narrow constrictions
            self.wg_loss[i] = (1.0 - base_loss / area.sqrt().max(0.35)).clamp(0.95, 0.9995);
        }
        for i in 0..self.n_sec.saturating_sub(1) {
            let a0 = sec_area[i];
            let a1 = sec_area[i + 1];
            self.wg_k[i] = ((a1 - a0) / (a1 + a0)).clamp(-0.92, 0.92);
        }

        // Parallel nasal tract (~12.5 cm fixed anatomical length)
        let n_nas = ((12.5 * self.fs2 / C_AIR_CM).round() as usize).clamp(12, MAX_NASAL - 2);
        self.n_nasal = n_nas;
        let velum = (target.velum + extra_nasality * (1.0 - target.velum)).clamp(0.0, 0.98);
        let a_velum = 0.02 + 2.8 * velum * velum;
        let mut nas_area = [2.0; MAX_NASAL];
        for i in 0..n_nas {
            let x = i as f64 / (n_nas - 1).max(1) as f64;
            // Velum port -> wide nasal cavity -> narrower nostrils
            let a = if x < 0.15 {
                a_velum + (3.2 - a_velum) * (x / 0.15)
            } else {
                3.2 - 2.1 * ((x - 0.15) / 0.85).powf(1.3)
            };
            nas_area[i] = a.max(0.08);
        }
        for i in 0..n_nas.saturating_sub(1) {
            let a0 = nas_area[i];
            let a1 = nas_area[i + 1];
            self.ns_k[i] = ((a1 - a0) / (a1 + a0)).clamp(-0.90, 0.90);
        }

        // 3-way velopharyngeal scattering junction admittances
        let ap = sec_area[self.vp_idx.saturating_sub(1)].max(0.1);
        let ao = sec_area[self.vp_idx].max(0.1);
        let an = if velum > 0.01 { a_velum } else { 0.0 };
        let sum = ap + ao + an;
        self.vp_alpha_p = ap / sum;
        self.vp_alpha_o = ao / sum;
        self.vp_alpha_n = an / sum;

        // Levine-Schwinger lip radiation reflection cutoff scales with lip radius
        let lip_radius_cm = (sec_area[self.n_sec - 1] / PI).sqrt().clamp(0.25, 2.2);
        let fc_lip = (C_AIR_CM / (2.0 * PI * lip_radius_cm * 1.25)).clamp(1400.0, 9500.0);
        self.lip_rad_a = (-TWO_PI * fc_lip / self.fs2).exp().clamp(0.35, 0.92);

        // Hybrid ZDF Cascade All-Pole Formant Tract (Klatt 1980 / Fant 1960):
        // Physically scales formants inversely with vocal tract length (17.0 / tract_cm)
        let length_scale = 17.0 / tract_cm;
        // Mouth opening centered at default 0.55 raises F1 & gently brightens F2..F5
        let m_dev = mouth_opening - 0.55;
        let mouth_f1_scale = (1.0 + 0.42 * m_dev).clamp(0.75, 1.35);
        let mouth_hi_scale = (1.0 + 0.14 * m_dev).clamp(0.90, 1.15);
        let bw_wear = 1.0 + 0.35 * wear_loss;

        for i in 0..5 {
            let mut f_hz = target.formants[i] * length_scale;
            if i == 0 {
                f_hz *= mouth_f1_scale;
                // Soprano F0 > F1 formant tuning: real sopranos open jaw to track F1 >= F0 * 1.04
                if f0_hz > f_hz * 0.92 && f0_hz < 1200.0 {
                    f_hz = f_hz.max(f0_hz * 1.04);
                }
            } else {
                f_hz *= mouth_hi_scale;
            }
            if wear_struct > 0.0 {
                let df = hash_f64(wear_seed, 300 + i as u64);
                f_hz *= 1.0 + 0.06 * wear_struct * df;
            }
            let bw = (target.bandwidths[i] * body_spec.bw_scale * bw_wear).max(55.0);
            let q = (f_hz / bw).clamp(1.3, 9.5);
            self.formants[i].set(self.fs2, f_hz, q);
        }

        // Epilaryngeal Singer's Formant cluster (2.8–3.2 kHz)
        let sf_hz = (2950.0 * (0.90 + 0.10 * length_scale)).clamp(2750.0, 3250.0);
        self.singer_svf.set(self.fs2, sf_hz, 6.2);
        self.singer_gain = singer_formant_amt.clamp(0.0, 1.2) * 0.45;

        // Physical Piriform-Fossa Antiformant Spectral Zero (4.0–5.4 kHz)
        let pf_hz = (body_spec.piriform_hz * (0.85 + 0.15 * length_scale)).clamp(3600.0, 6200.0);
        self.piriform_notch.set_peaking(self.fs2, pf_hz, body_spec.piriform_q, body_spec.piriform_db);

        // Pitch-Dependent Vocal Register Physics (chest -> mix -> head/belt)
        let oct = (f0_hz.max(50.0) / body_spec.ref_f0_hz.max(80.0)).log2().clamp(-1.8, 1.8);
        let pitch_tilt_db = (body_spec.tilt_pitch_slope_db * oct).clamp(-14.0, 14.0);
        self.pitch_tilt_eq.set_high_shelf(self.fs2, 1800.0, pitch_tilt_db);
        self.pitch_air_scale = 10.0_f64.powf((body_spec.air_pitch_slope_db * oct).clamp(-14.0, 14.0) / 20.0);
        self.chest_reg_scale = (body_spec.ref_f0_hz.max(80.0) / f0_hz.max(65.0))
            .powf(body_spec.chest_rolloff_exp)
            .clamp(0.02, 2.5);

        // Calibrated 13-Band Vocal-Tract Radiation & Fine-Coloration Filter Bank
        self.body_eq[0].set_low_shelf(self.fs2, body_spec.low_shelf_hz, body_spec.low_shelf_db);
        self.body_eq[1].set_peaking(self.fs2, body_spec.warm_hz, body_spec.warm_q, body_spec.warm_db);
        self.body_eq[2].set_peaking(self.fs2, body_spec.mud_hz, body_spec.mud_q, body_spec.mud_db);
        self.body_eq[3].set_peaking(self.fs2, body_spec.body_hz, body_spec.body_q, body_spec.body_db);
        self.body_eq[4].set_peaking(self.fs2, body_spec.pres_hz, body_spec.pres_q, body_spec.pres_db);
        self.body_eq[5].set_peaking(self.fs2, body_spec.bril_hz, body_spec.bril_q, body_spec.bril_db);
        self.body_eq[6].set_peaking(self.fs2, body_spec.air_shelf_hz, 0.72, body_spec.air_shelf_db);
        for i in 0..6 {
            self.body_eq[7 + i].set_peaking(
                self.fs2,
                body_spec.fine_hz[i],
                body_spec.fine_q[i],
                body_spec.fine_db[i],
            );
        }
        self.asp_air_gain = body_spec.asp_air_gain;
        self.sub_hz = body_spec.sub_hz;
        self.sub_rumble = body_spec.sub_rumble;
        self.chest_breath = body_spec.chest_breath;
        let sub_q = if body_spec.sub_hz > 100.0 { 14.0 } else { 1.4 };
        self.sub_svf.set(self.fs2, body_spec.sub_hz, sub_q);
        self.sub_svf2.set(self.fs2, body_spec.sub_hz, sub_q);
        self.chest_svf.set(self.fs2, 152.0, 2.2);
        self.chest_svf2.set(self.fs2, 152.0, 2.2);
        self.wg_blend = body_spec.wg_blend;

        // Tone shift & mouth opening lip-radiation tilt shelf
        // Preserves bit-identical baseline for every voice at its default mouth_opening (e.g. 0.55 or OperaDiva 0.72)
        let tilt_db = tone_shift * 5.5 + m_dev * 3.5 + (mouth_opening - base_mouth_open) * 6.5;
        self.tilt_eq.set_high_shelf(self.fs2, 1600.0, tilt_db);

        // Tension upper-harmonic brightness shelf (strictly 0.0 dB / bypassed at tension == 0.0)
        if tension.abs() > 1e-4 {
            self.tension_eq.set_high_shelf(self.fs2, 2200.0, 7.5 * tension);
            self.tension_active = true;
        } else {
            self.tension_active = false;
        }

        // Nasal murmur LP amount (strictly 0.0 for all oral vowels where target.velum == 0)
        self.nasal_murmur_amt = ((target.velum - 0.45) * 2.2).clamp(0.0, 1.0);
    }

    #[inline]
    fn process_sample(
        &mut self,
        glottal_in: f64,
        asp_air: f64,
        fric_in: f64,
        fric_pos: f64,
        breathiness: f64,
        voicing: f64,
    ) -> f64 {
        let n = self.n_sec;
        let vp = self.vp_idx;

        // 1. Glottal boundary injection with lossy glottal reflection
        let r_glot = (0.70 - 0.18 * breathiness).clamp(0.35, 0.80);
        let f_in = glottal_in + r_glot * self.wg_b[0];

        // 2. Kelly-Lochbaum scattering through oral/pharyngeal tube
        let mut next_f = [0.0; MAX_WG];
        let mut next_b = [0.0; MAX_WG];
        next_f[0] = f_in * self.wg_loss[0];

        // Constriction turbulence injection index
        let fric_idx = ((fric_pos * (n as f64 - 1.0)).round() as usize).clamp(1, n - 1);

        for i in 0..n - 1 {
            if i == vp && self.vp_alpha_n > 0.001 {
                // 3-way velopharyngeal junction scattering (volume velocity conservation)
                let p_inc = self.wg_f[i];
                let o_inc = self.wg_b[i + 1];
                let n_inc = self.ns_b[0];
                let p_j = 2.0 * (self.vp_alpha_p * p_inc + self.vp_alpha_o * o_inc + self.vp_alpha_n * n_inc);
                next_b[i] = (p_j - p_inc) * self.wg_loss[i];
                next_f[i + 1] = (p_j - o_inc) * self.wg_loss[i + 1];
                self.ns_f[0] = (p_j - n_inc) * 0.992;
            } else {
                let k = self.wg_k[i];
                let fi = self.wg_f[i];
                let bi1 = self.wg_b[i + 1];
                let w = k * (fi - bi1);
                next_f[i + 1] = (fi + w) * self.wg_loss[i + 1];
                next_b[i] = (bi1 + w) * self.wg_loss[i];
            }
            if i + 1 == fric_idx {
                next_f[i + 1] += fric_in * 0.12;
            }
        }

        // Fractional lip-end interpolation for continuous tract length (zero zipper noise)
        let f_end = self.wg_f[n - 1] * (1.0 - self.frac_end) + self.lip_prev_f * self.frac_end;
        self.lip_prev_f = self.wg_f[n - 1];

        // Levine-Schwinger lip radiation: low frequencies reflect with phase inversion,
        // high frequencies radiate out as acoustic pressure
        self.lip_lp = (1.0 - self.lip_rad_a) * f_end + self.lip_rad_a * self.lip_lp;
        let lip_refl = -0.82 * self.lip_lp;
        next_b[n - 1] = lip_refl;
        let lip_rad = (f_end + lip_refl) - 0.65 * self.lip_prev_rad;
        self.lip_prev_rad = f_end + lip_refl;

        self.wg_f[..n].copy_from_slice(&next_f[..n]);
        self.wg_b[..n].copy_from_slice(&next_b[..n]);

        // 3. Coupled nasal tract scattering (only active when velum open)
        let mut nasal_rad = 0.0;
        if self.vp_alpha_n > 0.001 {
            let nn = self.n_nasal;
            let mut nf = [0.0; MAX_NASAL];
            let mut nb = [0.0; MAX_NASAL];
            nf[0] = self.ns_f[0];
            for i in 0..nn - 1 {
                let k = self.ns_k[i];
                let fi = self.ns_f[i];
                let bi1 = self.ns_b[i + 1];
                let w = k * (fi - bi1);
                nf[i + 1] = (fi + w) * 0.990;
                nb[i] = (bi1 + w) * 0.990;
            }
            let n_end = self.ns_f[nn - 1];
            self.nasal_lp = 0.28 * n_end + 0.72 * self.nasal_lp;
            nb[nn - 1] = -0.78 * self.nasal_lp;
            nasal_rad = (n_end - 0.78 * self.nasal_lp) * 0.65;
            self.ns_f[..nn].copy_from_slice(&nf[..nn]);
            self.ns_b[..nn].copy_from_slice(&nb[..nn]);
        }

        let wg_out = (lip_rad + nasal_rad).clamp(-6.0, 6.0);

        // 4. Hybrid ZDF Cascade All-Pole Formant Tract (F1 -> F2 -> F3 -> F4 -> F5)
        //    GlottalSource already outputs LF flow derivative E(t) (includes lip radiation),
        //    so a 5-stage all-pole cascade naturally preserves Warm/Mud fundamentals while
        //    shaping exact vocal tract formant resonances!
        let mut fmt_sig = glottal_in;
        for i in 0..5 {
            fmt_sig = self.formants[i].process_lp(fmt_sig);
        }
        // Apply Fant (1960) Higher-Pole Correction for F6+ infinite tract poles
        let hpc0 = self.hpc_eq[0].process(fmt_sig);
        let hpc_sig = self.hpc_eq[1].process(hpc0);
        // Physical piriform-fossa antiformant notch immediately after formant cascade
        let pf_sig = self.piriform_notch.process(hpc_sig);
        let mut tract_sig = pf_sig.clamp(-16.0, 16.0) * 0.36;
        if self.singer_gain > 0.001 {
            tract_sig += self.singer_svf.process_bp(glottal_in) * self.singer_gain;
        }

        // Blend cascade formant precision with physical Kelly-Lochbaum waveguide + high-band aspiration
        let mut blended = (1.0 - self.wg_blend) * tract_sig
            + self.wg_blend * wg_out
            + asp_air * self.asp_air_gain * self.pitch_air_scale;

        // 5. Calibrated Vocal-Tract Radiation & Chest/Head Body Resonance Filter Bank
        for eq in &mut self.body_eq {
            blended = eq.process(blended);
        }
        // Pitch-register chest-to-head spectral tilt
        blended = self.pitch_tilt_eq.process(blended);
        // Anterior constriction frication/plosive burst radiates downstream of chest/pharynx body_eq
        // (strictly 0.0 on sustained vowels -> bit-identical!)
        if fric_in != 0.0 {
            blended += fric_in * 0.42;
        }
        // Nasal murmur low-pass damping above ~260 Hz with murmur gain boost (strictly 0.0 on all oral vowels)
        if self.nasal_murmur_amt > 1e-4 {
            let a = self.nasal_murmur_a;
            self.nasal_murmur_lp1 = (1.0 - a) * blended + a * self.nasal_murmur_lp1;
            self.nasal_murmur_lp2 = (1.0 - a) * self.nasal_murmur_lp1 + a * self.nasal_murmur_lp2;
            let m = self.nasal_murmur_amt;
            blended = blended * (1.0 - m) + self.nasal_murmur_lp2 * m * 2.25;
        }
        // Gentle studio 15.5 kHz ultrasonic air rolloff (matches real vocal radiation & Reference Vocal Engine)
        self.air_lp_state = (1.0 - self.air_lp_a) * blended + self.air_lp_a * self.air_lp_state;
        blended = self.air_lp_state;
        // Voiced chest/sub-glottal rumble scales with voicing AND chest register (attenuates at high F0!)
        let voiced_scale = (voicing / 0.95).clamp(0.0, 1.0);
        let chest_scale = voiced_scale * self.chest_reg_scale;
        if self.sub_rumble > 1e-4 && chest_scale > 1e-4 {
            let mut sub_n = self.sub_svf.process_bp(self.sub_rng.next_bipolar());
            if self.sub_hz > 100.0 {
                sub_n = self.sub_svf2.process_bp(sub_n);
            }
            blended += sub_n * self.sub_rumble * chest_scale;
        }
        if self.chest_breath > 1e-4 && chest_scale > 1e-4 {
            let chest_n = self.chest_svf.process_bp(self.sub_rng.next_bipolar());
            let chest_n = self.chest_svf2.process_bp(chest_n);
            blended += chest_n * self.chest_breath * chest_scale;
        }
        let mut tilted = self.tilt_eq.process(blended);
        if self.tension_active {
            tilted = self.tension_eq.process(tilted);
        }
        self.dc_out.process(tilted)
    }

    /// Downsamples the live 48-section canonical area profile into 16 normalized
    /// values in `[0.0, 1.0]` for the VRIL/Chimera midsagittal head visualizer.
    fn profile_16(&self) -> [f32; 16] {
        let mut out = [0.0_f32; 16];
        for (k, slot) in out.iter_mut().enumerate() {
            let i0 = k * 3;
            let avg = (self.areas_48[i0] + self.areas_48[i0 + 1] + self.areas_48[i0 + 2]) / 3.0;
            // Normalize typical area range 0.1..7.5 cm^2 -> 0..1
            *slot = ((avg / 6.5).clamp(0.0, 1.0)) as f32;
        }
        out
    }
}

// ───────────────────────── Lightweight Choir Unison Strand
#[derive(Clone)]
struct ChoirStrand {
    glottis: GlottalSource,
    formants: [ZdfSvf; 3],
    pan_l: f64,
    pan_r: f64,
    detune_ratio: f64,
    tract_scale: f64,
    vib_phase: f64,
}

impl ChoirStrand {
    fn new(fs: f64, idx: usize, seed: u64) -> Self {
        let s = seed ^ ((idx as u64 + 1).wrapping_mul(0xD1B5_4A32_D192_ED03));
        let detune_cents = hash_f64(s, 11) * 14.0;
        let tract_scale = 1.0 + hash_f64(s, 22) * 0.065;
        let vib_phase = (hash_f64(s, 33) + 1.0) * 0.5;
        Self {
            glottis: GlottalSource::new(fs, s),
            formants: [ZdfSvf::default(); 3],
            pan_l: 0.707,
            pan_r: 0.707,
            detune_ratio: 2.0_f64.powf(detune_cents / 1200.0),
            tract_scale,
            vib_phase,
        }
    }

    fn reset(&mut self) {
        self.glottis.reset();
        for f in &mut self.formants {
            f.reset();
        }
    }
}

// ───────────────────────── Vocal Voice (Polyphonic / Legato)
#[derive(Clone)]
struct VocalVoice {
    active: bool,
    gate: bool,
    sustain_held: bool,
    note: u8,
    vel: f64,
    age: u64,
    // Pitch glide with natural underdamped human overshoot
    pitch_midi: f64,
    pitch_vel: f64,
    pitch_target_midi: f64,
    // Envelopes
    amp_env: f64,
    vib_delay_env: f64,
    vib_phase: f64,
    note_time: f64,
    // Phoneme & C² coarticulation state
    cur_phoneme: Option<Phoneme>,
    cur_target: PhonemeTarget,
    prev_target: PhonemeTarget,
    next_target: PhonemeTarget,
    coart_t: f64,
    coart_dur: f64,
    phoneme_elapsed: f64,
    phoneme_dur: f64,
    // Coarticulation, glottal-abduction & micro-prosody physics state
    last_locus_f2_onset: f64,
    abduction_env: f64,
    abduction_tau: f64,
    f0_perturb_cents: f64,
    f0_perturb_tau: f64,
    release_time: f64,
    last_f0_hz: f64,
    // Fixed-capacity phoneme queue (zero heap allocation!)
    queue: [PhonemeEvent; PHONEME_QUEUE_CAP],
    q_head: usize,
    q_len: usize,
    using_phoneme_override: bool,
    // Frication & plosive burst noise generator
    cons_rng: Rng,
    cons_svf: ZdfSvf,
    speech_body: BiquadEq,
    // Core 2×-oversampled synthesis blocks
    glottis: GlottalSource,
    tract: VocalTract,
    decimator: Decimator2x,
    // Choir unison strands (for choir_voices > 1)
    choir: [ChoirStrand; MAX_CHOIR_EXTRA],
    choir_ctrl_cd: u32,
    // Retake deterministic micro-offsets per note
    retake_pitch_cents: f64,
    retake_rd_offset: f64,
    retake_dur_scale: f64,
    // MPE per-note modulation
    note_bend_semis: f64,
    note_timbre_v: f64,
    poly_pressure_v: f64,
}

impl VocalVoice {
    fn new(fs: f64, voice_idx: usize, seed: u64) -> Self {
        let fs2 = fs * 2.0;
        let v_seed = seed ^ ((voice_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let default_target = Phoneme::AA.target();
        let default_ev = PhonemeEvent { phoneme: Phoneme::AA, duration_s: 0.25, strength: 0.7 };
        let choir = std::array::from_fn(|i| ChoirStrand::new(fs, i + voice_idx * 8, v_seed));
        Self {
            active: false,
            gate: false,
            sustain_held: false,
            note: 60,
            vel: 0.8,
            age: 0,
            pitch_midi: 60.0,
            pitch_vel: 0.0,
            pitch_target_midi: 60.0,
            amp_env: 0.0,
            vib_delay_env: 0.0,
            vib_phase: 0.0,
            note_time: 0.0,
            cur_phoneme: None,
            cur_target: default_target,
            prev_target: default_target,
            next_target: default_target,
            coart_t: 1.0,
            coart_dur: 0.06,
            phoneme_elapsed: 0.0,
            phoneme_dur: 0.25,
            last_locus_f2_onset: 0.0,
            abduction_env: 0.0,
            abduction_tau: 0.052,
            f0_perturb_cents: 0.0,
            f0_perturb_tau: 0.040,
            release_time: 0.0,
            last_f0_hz: 261.63,
            queue: [default_ev; PHONEME_QUEUE_CAP],
            q_head: 0,
            q_len: 0,
            using_phoneme_override: false,
            cons_rng: Rng::new(v_seed ^ 0xCAFE_BABE_1234_5678),
            cons_svf: ZdfSvf::default(),
            speech_body: BiquadEq::default(),
            glottis: GlottalSource::new(fs2, v_seed),
            tract: VocalTract::new(fs2),
            decimator: Decimator2x::new(fs2),
            choir,
            choir_ctrl_cd: 0,
            retake_pitch_cents: 0.0,
            retake_rd_offset: 0.0,
            retake_dur_scale: 1.0,
            note_bend_semis: 0.0,
            note_timbre_v: 0.5,
            poly_pressure_v: 0.0,
        }
    }

    fn reset(&mut self) {
        self.active = false;
        self.gate = false;
        self.sustain_held = false;
        self.amp_env = 0.0;
        self.vib_delay_env = 0.0;
        self.note_time = 0.0;
        self.pitch_vel = 0.0;
        self.cur_phoneme = None;
        self.last_locus_f2_onset = 0.0;
        self.abduction_env = 0.0;
        self.f0_perturb_cents = 0.0;
        self.release_time = 0.0;
        self.q_head = 0;
        self.q_len = 0;
        self.glottis.reset();
        self.tract.reset();
        self.decimator.reset();
        self.cons_svf.reset();
        self.speech_body.reset();
        for c in &mut self.choir {
            c.reset();
        }
    }

    fn push_phoneme(&mut self, ev: PhonemeEvent) {
        if self.q_len < PHONEME_QUEUE_CAP {
            let idx = (self.q_head + self.q_len) % PHONEME_QUEUE_CAP;
            self.queue[idx] = ev;
            self.q_len += 1;
            // Anticipatory lip-rounding (Öhman 1966): if the voice is currently on a
            // fricative and the newly queued first upcoming phoneme is a rounded vowel
            // (/u, o, ao/), lower the fricative constriction resonance by -12%..-18%.
            if self.q_len == 1 {
                if let Some(cur_p) = self.cur_phoneme {
                    if cur_p.is_fricative() && ev.phoneme.is_rounded_vowel() {
                        let base_f = cur_p.target().fric_freq;
                        let scaled = base_f * ev.phoneme.anticipatory_rounding_scale();
                        self.next_target.fric_freq = scaled;
                        self.cur_target.fric_freq = scaled;
                    }
                }
            }
        }
    }

    fn peek_phoneme(&self) -> Option<PhonemeEvent> {
        if self.q_len == 0 {
            None
        } else {
            Some(self.queue[self.q_head])
        }
    }

    fn pop_phoneme(&mut self) -> Option<PhonemeEvent> {
        if self.q_len == 0 {
            return None;
        }
        let ev = self.queue[self.q_head];
        self.q_head = (self.q_head + 1) % PHONEME_QUEUE_CAP;
        self.q_len -= 1;
        Some(ev)
    }

    /// Transition articulatory target from `self.cur_phoneme` to `phoneme`, applying:
    /// 1. Locus equations (`Lindblom 1963; Sussman 1991`) on C->V transitions (`35–55 ms` ramp).
    /// 2. Anticipatory lip-rounding (`Öhman 1966`) on fricatives preceding rounded vowels (`/u, o, ao/`).
    /// 3. Consonant-induced glottal abduction breathiness (`Löfqvist & McGowan 1992`) after voiceless obstruents.
    /// 4. Post-stop micro-prosody F0 perturbation (`House & Fairbanks 1953`): `+25c` after `P/T/K`, `-12c` after `B/D/G`.
    fn transition_to_phoneme(
        &mut self,
        phoneme: Phoneme,
        coart_dur: f64,
        upcoming: Option<Phoneme>,
        spec: &VoiceArchetypeSpec,
    ) {
        let prev_p = self.cur_phoneme;
        let prev_tgt = self.cur_target;
        self.last_locus_f2_onset = 0.0;
        let mut next_tgt = phoneme.target_for_spec(spec);
        let mut eff_coart = coart_dur.clamp(0.015, 0.25);

        // 1. Anticipatory lip-rounding: lower fricative constriction resonance by -12%..-18%
        //    when the upcoming phoneme is a rounded vowel (/u, o, ao/).
        if phoneme.is_fricative() {
            if let Some(up) = upcoming {
                if up.is_rounded_vowel() {
                    next_tgt.fric_freq *= up.anticipatory_rounding_scale();
                }
            }
        }

        if let Some(pp) = prev_p {
            // 2. Locus equations for consonant -> vowel F2 onset transition (35–55 ms)
            if let Some(f2_onset) = pp.locus_f2_onset_for_spec(phoneme, spec) {
                self.last_locus_f2_onset = f2_onset;
                eff_coart = eff_coart.clamp(0.035, 0.055);
            }

            // 3. Glottal abduction breathiness following voiceless obstruents (calibrated tau_ms)
            if pp.is_voiceless_obstruent() && !phoneme.is_voiceless_obstruent() && phoneme != Phoneme::BR {
                self.abduction_env = 1.0;
                let base_tau = (spec.post_voiceless_tau_ms * 0.001).clamp(0.025, 0.080);
                self.abduction_tau = if pp.is_voiceless_stop() { base_tau } else { base_tau * 0.82 };
            }

            // 4. Post-stop F0 micro-prosody perturbation (40 ms decay)
            if phoneme.is_vowel() {
                if pp.is_voiceless_stop() {
                    self.f0_perturb_cents = 25.0;
                    self.f0_perturb_tau = 0.040;
                } else if pp.is_voiced_stop() {
                    self.f0_perturb_cents = -12.0;
                    self.f0_perturb_tau = 0.040;
                }
            }
        }

        self.prev_target = prev_tgt;
        self.next_target = next_tgt;
        self.cur_phoneme = Some(phoneme);
        self.coart_t = 0.0;
        self.coart_dur = eff_coart;
        self.phoneme_elapsed = 0.0;
        self.using_phoneme_override = true;
    }

    fn set_immediate_phoneme(&mut self, phoneme: Phoneme, coart_dur: f64, spec: &VoiceArchetypeSpec) {
        let upcoming = self.peek_phoneme().map(|e| e.phoneme);
        self.transition_to_phoneme(phoneme, coart_dur, upcoming, spec);
    }

    #[allow(clippy::too_many_arguments)]
    fn trigger(
        &mut self,
        note: u8,
        vel: f64,
        age: u64,
        legato: bool,
        params: &VocalParams,
        wear: &Wear,
        active_phoneme: Option<Phoneme>,
        spec: &VoiceArchetypeSpec,
    ) {
        self.active = true;
        self.gate = true;
        self.sustain_held = false;
        self.note = note;
        self.vel = vel.clamp(0.05, 1.0);
        self.age = age;
        let prev_midi = self.pitch_midi;
        self.pitch_target_midi = note as f64;
        self.note_bend_semis = 0.0;
        self.poly_pressure_v = 0.0;
        self.release_time = 0.0;

        // Deterministic expressive retake variations from seed_duration, seed_pitch, seed_timbre
        let sd = (params.v(K::SEED_DUR) * 1000.0).round() as u64;
        let sp = (params.v(K::SEED_PITCH) * 1000.0).round() as u64;
        let st = (params.v(K::SEED_TIMBRE) * 1000.0).round() as u64;
        let note_salt = note as u64 * 31 + 7;
        self.retake_pitch_cents = hash_f64(sp.wrapping_mul(0x517C_C1B7_2722_0A95), note_salt) * 18.0;
        self.retake_rd_offset = hash_f64(st.wrapping_mul(0x9E37_79B9_7F4A_7C15), note_salt) * 0.16;
        self.retake_dur_scale = 1.0 + hash_f64(sd.wrapping_mul(0xBF58_476D_1CE4_E5B9), note_salt) * 0.18;

        // Wear tuning offset (bit-identical when wear.is_mint())
        if !wear.is_mint() {
            let wt = wear.level(WearDomain::Tuning);
            self.retake_pitch_cents += wear.part_gauss(note as u32, 17) * 18.0 * wt;
        }

        if !legato {
            // Natural singing preparation scoop from slightly below pitch (Sundberg 1987)
            let mode = VocalMode::from_norm(params.v(K::VOCAL_MODE)).profile();
            let rap = params.v(K::RAP_MODE);
            let scoop = -0.35 * mode.overshoot * params.v(K::MODE_PITCH) * (1.0 - 0.85 * rap);
            self.pitch_midi = note as f64 + scoop;
            self.pitch_vel = 0.0;
            self.vib_delay_env = 0.0;
            self.vib_phase = (hash_f64(sd ^ 0x4444, note_salt) + 1.0) * 0.5;
            self.note_time = 0.0;
            self.abduction_env = 0.0;
            self.f0_perturb_cents = 0.0;
            self.glottis.reset();
            self.tract.reset();
            self.decimator.reset();
            self.speech_body.reset();
        } else {
            // Sundberg (1987) melodic leap overshoot impulse on wide legato intervals (>= 3 semis)
            let leap = note as f64 - prev_midi;
            if leap.abs() >= 3.0 {
                let mode = VocalMode::from_norm(params.v(K::VOCAL_MODE)).profile();
                let impulse = leap.signum() * (leap.abs().min(12.0) / 12.0) * 1.8 * mode.overshoot * params.v(K::MODE_PITCH);
                self.pitch_vel += impulse;
            }
            self.vib_delay_env *= 0.4;
        }

        if let Some(p) = active_phoneme {
            let coart = 0.035 + 0.07 * (1.0 - params.v(K::PHON_TIME));
            self.set_immediate_phoneme(p, coart * self.retake_dur_scale, spec);
            // At a fresh onset the constriction is already in place. Do not
            // interpolate from a stale vowel into the first consonant.
            if !legato && !p.is_vowel() {
                self.cur_target = self.next_target;
                self.prev_target = self.next_target;
                self.coart_t = 1.0;
            }
        } else {
            let tgt = PhonemeTarget::from_vowel_morph(params.v(K::VOWEL_X), params.v(K::VOWEL_Y));
            self.cur_phoneme = None;
            self.cur_target = tgt;
            self.prev_target = tgt;
            self.next_target = tgt;
            self.coart_t = 1.0;
            self.using_phoneme_override = false;
        }
    }
}

// ───────────────────────── Vocal Channel FX Strip (.svp Mixer Parity)
/// Built-in Reference Vocal Engine `.svp` Vocal Channel FX Strip:
/// 1. Room Early Reflections (`position_x`, `position_y`, `size`, `reflection_gain`)
/// 2. Post-Room 3-Band EQ + Low Shelf
/// 3. Soft-Knee Vocal Compressor
/// 4. Studio FDN Reverb (`pre_delay`, `decay`, `dry_wet`)
struct VocalFxStrip {
    fs: f64,
    // Room early reflections delay buffers
    room_buf_l: Vec<f64>,
    room_buf_r: Vec<f64>,
    room_pos: usize,
    // Post-room 3-band EQ + low shelf (L/R)
    eq_ls_l: BiquadEq,
    eq_ls_r: BiquadEq,
    eq_lo_l: BiquadEq,
    eq_lo_r: BiquadEq,
    eq_mi_l: BiquadEq,
    eq_mi_r: BiquadEq,
    eq_hi_l: BiquadEq,
    eq_hi_r: BiquadEq,
    // Vocal compressor state
    comp_env: f64,
    // Studio reverb pre-delay + 4-channel Hadamard FDN
    pre_l: Vec<f64>,
    pre_r: Vec<f64>,
    pre_pos: usize,
    fdn_buf: [Vec<f64>; 4],
    fdn_pos: [usize; 4],
    fdn_lp: [f64; 4],
    ctrl_cd: u32,
}

impl VocalFxStrip {
    fn new(fs: f64) -> Self {
        let room_len = ((fs * 0.08) as usize).max(64).next_power_of_two();
        let pre_len = ((fs * 0.09) as usize).max(64).next_power_of_two();
        // Mutually prime FDN delay lengths (~29, 37, 43, 53 ms)
        let fdn_ms = [0.0293, 0.0371, 0.0437, 0.0531];
        let fdn_buf = std::array::from_fn(|i| vec![0.0; ((fs * fdn_ms[i]) as usize).max(32)]);
        Self {
            fs,
            room_buf_l: vec![0.0; room_len],
            room_buf_r: vec![0.0; room_len],
            room_pos: 0,
            eq_ls_l: BiquadEq::default(),
            eq_ls_r: BiquadEq::default(),
            eq_lo_l: BiquadEq::default(),
            eq_lo_r: BiquadEq::default(),
            eq_mi_l: BiquadEq::default(),
            eq_mi_r: BiquadEq::default(),
            eq_hi_l: BiquadEq::default(),
            eq_hi_r: BiquadEq::default(),
            comp_env: 0.0,
            pre_l: vec![0.0; pre_len],
            pre_r: vec![0.0; pre_len],
            pre_pos: 0,
            fdn_buf,
            fdn_pos: [0; 4],
            fdn_lp: [0.0; 4],
            ctrl_cd: 0,
        }
    }

    fn reset(&mut self) {
        self.room_buf_l.fill(0.0);
        self.room_buf_r.fill(0.0);
        self.room_pos = 0;
        self.eq_ls_l.reset();
        self.eq_ls_r.reset();
        self.eq_lo_l.reset();
        self.eq_lo_r.reset();
        self.eq_mi_l.reset();
        self.eq_mi_r.reset();
        self.eq_hi_l.reset();
        self.eq_hi_r.reset();
        self.comp_env = 0.0;
        self.pre_l.fill(0.0);
        self.pre_r.fill(0.0);
        self.pre_pos = 0;
        for b in &mut self.fdn_buf {
            b.fill(0.0);
        }
        self.fdn_pos = [0; 4];
        self.fdn_lp = [0.0; 4];
        self.ctrl_cd = 0;
    }

    fn update_eq(&mut self, p: &VocalParams) {
        let ls = p.bipolar(K::EQ_LSHELF) * 9.0;
        let lo = p.bipolar(K::EQ_LOW) * 9.0;
        let mi = p.bipolar(K::EQ_MID) * 9.0;
        let hi = p.bipolar(K::EQ_HIGH) * 9.0;
        self.eq_ls_l.set_low_shelf(self.fs, 160.0, ls);
        self.eq_ls_r.set_low_shelf(self.fs, 160.0, ls);
        self.eq_lo_l.set_peaking(self.fs, 320.0, 1.1, lo);
        self.eq_lo_r.set_peaking(self.fs, 320.0, 1.1, lo);
        self.eq_mi_l.set_peaking(self.fs, 1800.0, 1.2, mi);
        self.eq_mi_r.set_peaking(self.fs, 1800.0, 1.2, mi);
        self.eq_hi_l.set_high_shelf(self.fs, 6500.0, hi);
        self.eq_hi_r.set_high_shelf(self.fs, 6500.0, hi);
    }

    #[inline]
    fn process(&mut self, in_l: f64, in_r: f64, p: &VocalParams) -> (f64, f64) {
        if self.ctrl_cd == 0 {
            self.update_eq(p);
            self.ctrl_cd = 64;
        }
        self.ctrl_cd -= 1;

        // 1. Room Early Reflections & Position X/Y
        let pos_x = p.bipolar(K::ROOM_X); // -1..+1
        let pos_y = p.v(K::ROOM_Y); // 0 = close, 1 = far
        let room_size = 0.35 + 0.65 * p.v(K::ROOM_SIZE);
        let refl_gain = p.v(K::ROOM_GAIN) * (0.45 + 0.85 * pos_y);

        let pan_ang = (pos_x * 0.5 + 0.5) * (PI * 0.5);
        let direct_g = 1.0 - 0.30 * pos_y;
        let dl = in_l * (pan_ang.cos() * 1.4142).clamp(0.25, 1.25) * direct_g;
        let dr = in_r * (pan_ang.sin() * 1.4142).clamp(0.25, 1.25) * direct_g;

        let rmask = self.room_buf_l.len() - 1;
        self.room_buf_l[self.room_pos] = dl;
        self.room_buf_r[self.room_pos] = dr;

        let tap = |buf: &[f64], pos: usize, ms: f64, fs: f64, mask: usize| -> f64 {
            let d = ((ms * 0.001 * fs) as usize).clamp(1, mask - 1);
            buf[pos.wrapping_sub(d) & mask]
        };
        let er_l = 0.42 * tap(&self.room_buf_l, self.room_pos, 7.3 * room_size, self.fs, rmask)
            + 0.33 * tap(&self.room_buf_r, self.room_pos, 13.7 * room_size, self.fs, rmask)
            + 0.25 * tap(&self.room_buf_l, self.room_pos, 21.1 * room_size, self.fs, rmask);
        let er_r = 0.42 * tap(&self.room_buf_r, self.room_pos, 8.1 * room_size, self.fs, rmask)
            + 0.33 * tap(&self.room_buf_l, self.room_pos, 14.9 * room_size, self.fs, rmask)
            + 0.25 * tap(&self.room_buf_r, self.room_pos, 22.9 * room_size, self.fs, rmask);
        self.room_pos = (self.room_pos + 1) & rmask;

        let mut xl = dl + er_l * refl_gain;
        let mut xr = dr + er_r * refl_gain;

        // 2. Post-Room 3-Band EQ + Low Shelf
        xl = self.eq_hi_l.process(self.eq_mi_l.process(self.eq_lo_l.process(self.eq_ls_l.process(xl))));
        xr = self.eq_hi_r.process(self.eq_mi_r.process(self.eq_lo_r.process(self.eq_ls_r.process(xr))));

        // 3. Soft-Knee Vocal Compressor
        let comp = p.v(K::COMP_AMT);
        if comp > 0.001 {
            let det = xl.abs().max(xr.abs());
            let atk = 1.0 - (-1.0 / (0.008 * self.fs)).exp();
            let rel = 1.0 - (-1.0 / (0.095 * self.fs)).exp();
            let coeff = if det > self.comp_env { atk } else { rel };
            self.comp_env += (det - self.comp_env) * coeff;

            let thresh = 0.42 - 0.26 * comp; // 0.42 down to 0.16
            let ratio = 1.0 + 4.0 * comp;
            let gr = if self.comp_env > thresh {
                let over = self.comp_env / thresh.max(1e-4);
                over.powf(1.0 / ratio - 1.0)
            } else {
                1.0
            };
            let makeup = 1.0 + 0.35 * comp;
            let g = gr * makeup;
            xl *= g;
            xr *= g;
        }

        // 4. Studio FDN Reverb (pre-delay + 4-channel Hadamard FDN)
        let wet = p.v(K::REV_WET);
        if wet > 0.001 {
            let pmask = self.pre_l.len() - 1;
            self.pre_l[self.pre_pos] = xl;
            self.pre_r[self.pre_pos] = xr;
            let pre_samps = ((p.v(K::REV_PRE) * 0.08 * self.fs) as usize).clamp(1, pmask - 1);
            let pl = self.pre_l[self.pre_pos.wrapping_sub(pre_samps) & pmask];
            let pr = self.pre_r[self.pre_pos.wrapping_sub(pre_samps) & pmask];
            self.pre_pos = (self.pre_pos + 1) & pmask;

            let rt60 = 0.35 + 4.0 * p.v(K::REV_DECAY);
            let mut r = [0.0; 4];
            for i in 0..4 {
                let len = self.fdn_buf[i].len();
                let raw = self.fdn_buf[i][self.fdn_pos[i]];
                // Air absorption damping
                self.fdn_lp[i] = 0.68 * raw + 0.32 * self.fdn_lp[i];
                let fb = 10.0_f64.powf(-3.0 * (len as f64 / self.fs) / rt60).min(0.96);
                r[i] = self.fdn_lp[i] * fb;
            }
            // Orthogonal 4x4 Hadamard mixing matrix (scale 0.5)
            let m0 = 0.5 * (r[0] + r[1] + r[2] + r[3]);
            let m1 = 0.5 * (r[0] - r[1] + r[2] - r[3]);
            let m2 = 0.5 * (r[0] + r[1] - r[2] - r[3]);
            let m3 = 0.5 * (r[0] - r[1] - r[2] + r[3]);
            let ins = [pl * 0.5, pr * 0.5, pl * 0.5, pr * 0.5];
            let mixed = [m0 + ins[0], m1 + ins[1], m2 + ins[2], m3 + ins[3]];
            for i in 0..4 {
                self.fdn_buf[i][self.fdn_pos[i]] = mixed[i];
                self.fdn_pos[i] += 1;
                if self.fdn_pos[i] >= self.fdn_buf[i].len() {
                    self.fdn_pos[i] = 0;
                }
            }
            let rev_l = 0.45 * (r[0] + r[2]);
            let rev_r = 0.45 * (r[1] + r[3]);
            xl = xl * (1.0 - 0.35 * wet) + rev_l * wet;
            xr = xr * (1.0 - 0.35 * wet) + rev_r * wet;
        }

        (xl, xr)
    }
}

// ───────────────────────── VocalSynth
/// Pure-Rust Physical Modeling Human Voice Synthesizer implementing `PmsInstrument`.
pub struct VocalSynth {
    fs: f64,
    kind: VocalVoiceKind,
    pub params: VocalParams,
    wear: Wear,
    a4_hz: f64,
    micro_cents: [f64; 12],
    pitch_bend_semis: f64,
    bend_range: f64,
    sustain_pedal: bool,
    channel_pressure_v: f64,
    active_phoneme: Option<Phoneme>,
    voices: Vec<VocalVoice>,
    speech_trim: f64,
    voice_age_counter: u64,
    fx: VocalFxStrip,
    last_tract_profile: [f32; 16],
}

impl VocalSynth {
    pub fn new(kind: VocalVoiceKind, sample_rate: f64, seed: u64) -> Self {
        let fs = sample_rate.clamp(22_050.0, 192_000.0);
        let params = VocalParams::for_kind(kind);
        // Broad F1/F2/upper-harmonic emphasis for the more projected speech register.
        // Coefficients stay fixed per preset. Blend continuously with rap mode.
        let (speech_hz, speech_db, trim_db, is_shelf) = match kind {
            VocalVoiceKind::SopranoPop => (900.0, 14.0, 6.0, true),
            VocalVoiceKind::AnimeSoprano => (1100.0, 4.5, 2.0, false),
            VocalVoiceKind::AltoSoul => (700.0, 13.0, 5.5, true),
            VocalVoiceKind::BassChoir => (940.0, 16.0, 6.5, false),
            VocalVoiceKind::BaritoneCrooner => (520.0, 5.5, 2.5, false),
            VocalVoiceKind::TenorRock => (1450.0, 8.0, 3.5, false),
            VocalVoiceKind::RapChant => (480.0, 5.5, 2.5, false),
            VocalVoiceKind::OperaDiva => (1100.0, 11.0, 5.0, true),
            _ => (1000.0, 0.0, 0.0, false),
        };
        let speech_trim = 10.0_f64.powf(-trim_db / 20.0);
        let voices = (0..MAX_VOICES)
            .map(|i| {
                let mut voice = VocalVoice::new(fs, i, seed);
                if speech_db > 0.0 {
                    if is_shelf {
                        voice.speech_body.set_high_shelf(fs, speech_hz, speech_db);
                    } else {
                        voice.speech_body.set_peaking(fs, speech_hz, 1.15, speech_db);
                    }
                }
                voice
            })
            .collect();
        let mut s = Self {
            fs,
            kind,
            params,
            wear: Wear::default(),
            a4_hz: 440.0,
            micro_cents: [0.0; 12],
            pitch_bend_semis: 0.0,
            bend_range: 2.0,
            sustain_pedal: false,
            channel_pressure_v: 0.0,
            active_phoneme: None,
            voices,
            speech_trim,
            voice_age_counter: 0,
            fx: VocalFxStrip::new(fs),
            last_tract_profile: [0.35; 16],
        };
        s.last_tract_profile = s.voices[0].tract.profile_16();
        s
    }

    pub fn kind(&self) -> VocalVoiceKind {
        self.kind
    }

    /// Select a vocal mode directly.
    pub fn set_vocal_mode(&mut self, mode: VocalMode) {
        self.params.values[K::VOCAL_MODE as usize] = mode.to_norm();
    }

    pub fn vocal_mode(&self) -> VocalMode {
        VocalMode::from_norm(self.params.v(K::VOCAL_MODE))
    }

    /// Set the active phoneme for immediate articulation & coarticulation.
    pub fn set_phoneme(&mut self, phoneme: Phoneme) {
        self.active_phoneme = Some(phoneme);
        self.params.values[K::PHONEME_SEL as usize] = phoneme.to_norm();
        let coart = 0.035 + 0.07 * (1.0 - self.params.v(K::PHON_TIME));
        let spec = self.kind.spec();
        for v in &mut self.voices {
            if v.active {
                v.set_immediate_phoneme(phoneme, coart, &spec);
            }
        }
    }

    /// Set the active phoneme with an explicit duration (seconds) before advancing to queued phonemes.
    pub fn set_phoneme_for(&mut self, phoneme: Phoneme, duration_s: f64) {
        self.set_phoneme(phoneme);
        let dur = duration_s.clamp(0.03, 4.0);
        for v in &mut self.voices {
            if v.active {
                v.phoneme_dur = dur;
            }
        }
    }

    /// Return to continuous `vowel_x` / `vowel_y` morph mode.
    pub fn clear_phoneme_override(&mut self) {
        self.active_phoneme = None;
        for v in &mut self.voices {
            v.using_phoneme_override = false;
        }
    }

    /// Enqueue a sequence of phonemes onto active voices (zero audio-thread heap allocation).
    pub fn queue_phoneme(&mut self, event: PhonemeEvent) {
        self.active_phoneme = Some(event.phoneme);
        for v in &mut self.voices {
            if v.active {
                v.using_phoneme_override = true;
                v.push_phoneme(event);
            }
        }
    }

    /// Live 16-point normalized vocal tract area profile `[0.0..1.0]` from glottis
    /// (`[0]`) to lips (`[15]`) for the VRIL/Chimera animated midsagittal head visualizer.
    pub fn tract_profile(&self) -> [f32; 16] {
        self.last_tract_profile
    }

    /// Most recent Lindblom/Sussman locus-equation F2 onset frequency (Hz) computed on the lead voice.
    pub fn last_locus_f2_onset(&self) -> f64 {
        self.voices
            .iter()
            .filter(|v| v.active)
            .max_by_key(|v| v.age)
            .map(|v| v.last_locus_f2_onset)
            .unwrap_or(0.0)
    }

    /// Current consonant-induced glottal abduction breathiness envelope `[0..1]` on the lead voice.
    pub fn current_abduction_env(&self) -> f64 {
        self.voices
            .iter()
            .filter(|v| v.active)
            .max_by_key(|v| v.age)
            .map(|v| v.abduction_env)
            .unwrap_or(0.0)
    }

    /// Current instantaneous F0 (Hz) including micro-prosody on the lead voice.
    pub fn current_f0_hz(&self) -> f64 {
        self.voices
            .iter()
            .filter(|v| v.active)
            .max_by_key(|v| v.age)
            .map(|v| v.last_f0_hz)
            .unwrap_or(0.0)
    }

    /// Current fricative constriction resonance frequency (Hz) on the lead voice.
    pub fn current_fric_freq(&self) -> f64 {
        self.voices
            .iter()
            .filter(|v| v.active)
            .max_by_key(|v| v.age)
            .map(|v| v.cur_target.fric_freq)
            .unwrap_or(0.0)
    }

    /// Compute effective vocal tract length (cm) from voice archetype + `Gender` (`-1..+1`).
    pub fn effective_tract_cm(&self) -> f64 {
        let base = self.kind.spec().tract_cm;
        let gender = self.params.bipolar(K::GENDER); // -1 -> shorter (-3.5 cm), +1 -> longer (+3.5 cm)
        (base + gender * 3.5).clamp(13.0, 21.5)
    }

    fn apply_phoneme_target(&mut self, phoneme: Phoneme) {
        self.active_phoneme = Some(phoneme);
        let coart = 0.035 + 0.07 * (1.0 - self.params.v(K::PHON_TIME));
        let spec = self.kind.spec();
        for v in &mut self.voices {
            if v.active {
                v.set_immediate_phoneme(phoneme, coart, &spec);
            }
        }
    }

    fn find_voice_slot(&self, note: u8) -> usize {
        // Reuse same note if already active
        if let Some(i) = self.voices.iter().position(|v| v.active && v.note == note) {
            return i;
        }
        // Use first inactive voice
        if let Some(i) = self.voices.iter().position(|v| !v.active) {
            return i;
        }
        // Steal oldest voice
        self.voices
            .iter()
            .enumerate()
            .min_by_key(|(_, v)| v.age)
            .map(|(i, _)| i)
            .unwrap_or(0)
    }
}

impl PmsInstrument for VocalSynth {
    fn note_on(&mut self, note: u8, velocity: u8) {
        if velocity == 0 {
            self.note_off(note);
            return;
        }
        self.voice_age_counter += 1;
        let vel = velocity as f64 / 127.0;
        let legato_mode = self.params.v(K::RAP_MODE) > 0.5 || self.params.v(K::PORTAMENTO) > 0.35;
        let existing_gated = self.voices.iter().position(|v| v.active && v.gate);

        let (idx, legato) = if legato_mode {
            if let Some(i) = existing_gated {
                (i, true)
            } else {
                (self.find_voice_slot(note), false)
            }
        } else {
            (self.find_voice_slot(note), false)
        };

        let spec = self.kind.spec();
        self.voices[idx].trigger(
            note,
            vel,
            self.voice_age_counter,
            legato,
            &self.params,
            &self.wear,
            self.active_phoneme,
            &spec,
        );
    }

    fn note_off(&mut self, note: u8) {
        for v in &mut self.voices {
            if v.active && v.note == note && v.gate {
                if self.sustain_pedal {
                    v.sustain_held = true;
                } else {
                    v.gate = false;
                }
            }
        }
    }

    fn control_change(&mut self, cc: u8, value: u8) {
        let norm = (value as f64 / 127.0).clamp(0.0, 1.0);
        match cc {
            64 => {
                let down = value >= 64;
                if self.sustain_pedal && !down {
                    for v in &mut self.voices {
                        if v.sustain_held {
                            v.sustain_held = false;
                            v.gate = false;
                        }
                    }
                }
                self.sustain_pedal = down;
            }
            120 | 123 => self.panic(),
            _ => {
                if let Some(i) = CONTROLS.iter().position(|c| c.cc == Some(cc)) {
                    self.params.values[i] = norm;
                    if i == K::PHONEME_SEL as usize {
                        let p = Phoneme::from_norm(norm);
                        self.apply_phoneme_target(p);
                    }
                }
            }
        }
    }

    fn pitch_bend(&mut self, value_14bit: u16) {
        let norm = (value_14bit.min(16383) as f64 - 8192.0) / 8192.0;
        self.pitch_bend_semis = norm * self.bend_range;
    }

    fn set_bend_range(&mut self, semitones: f64) {
        self.bend_range = semitones.clamp(0.5, 24.0);
    }

    fn channel_pressure(&mut self, v: f64) {
        self.channel_pressure_v = v.clamp(0.0, 1.0);
    }

    fn poly_pressure(&mut self, note: u8, v: f64) {
        for voice in &mut self.voices {
            if voice.active && voice.note == note {
                voice.poly_pressure_v = v.clamp(0.0, 1.0);
            }
        }
    }

    fn note_bend(&mut self, note: u8, semitones: f64) {
        for voice in &mut self.voices {
            if voice.active && voice.note == note {
                voice.note_bend_semis = semitones;
            }
        }
    }

    fn note_timbre(&mut self, note: u8, v: f64) {
        for voice in &mut self.voices {
            if voice.active && voice.note == note {
                voice.note_timbre_v = v.clamp(0.0, 1.0);
            }
        }
    }

    fn controls(&self) -> &'static [ControlSpec] {
        CONTROLS
    }

    fn set_control(&mut self, id: &str, norm: f64) -> bool {
        let ok = self.params.set(id, norm);
        if ok {
            if id == "phoneme" {
                let p = Phoneme::from_norm(norm);
                self.apply_phoneme_target(p);
            } else if id == "vowel_x" || id == "vowel_y" {
                self.clear_phoneme_override();
            }
        }
        ok
    }

    fn get_control(&self, id: &str) -> Option<f64> {
        self.params.get(id)
    }

    fn set_wear(&mut self, wear: Wear) {
        self.wear = wear;
    }

    fn wear(&self) -> Wear {
        self.wear
    }

    fn set_tuning_hz(&mut self, a4: f64) {
        self.a4_hz = a4.clamp(380.0, 500.0);
    }

    fn set_micro_tuning(&mut self, cents: [f64; 12]) {
        self.micro_cents = cents;
    }

    fn panic(&mut self) {
        self.sustain_pedal = false;
        for v in &mut self.voices {
            v.reset();
        }
        self.fx.reset();
    }

    fn render(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        let n_frames = out_l.len().min(out_r.len());
        if n_frames == 0 {
            return;
        }

        let fs = self.fs;
        let fs2 = fs * 2.0;
        let dt = 1.0 / fs;

        let spec = self.kind.spec();
        let mode = VocalMode::from_norm(self.params.v(K::VOCAL_MODE)).profile();
        let w_pitch = self.params.v(K::MODE_PITCH);
        let w_timbre = self.params.v(K::MODE_TIMBRE);
        let w_pron = self.params.v(K::MODE_PRON);

        // Reference Vocal Engine base vocal parameters
        let pitch_delta_semis = self.params.bipolar(K::PITCH_DELTA) * 2.0;
        let vib_env_ctrl = self.params.v(K::VIB_ENV);
        let loudness = self.params.v(K::LOUDNESS);
        let tension = self.params.bipolar(K::TENSION); // -1..+1
        let breath_ctrl = self.params.v(K::BREATHINESS);
        let voicing_ctrl = self.params.v(K::VOICING);
        let tone_shift = (self.params.bipolar(K::TONE_SHIFT) + mode.tilt_delta * w_timbre).clamp(-1.0, 1.0);
        let mouth_open = (self.params.v(K::MOUTH_OPEN) + mode.mouth_delta * w_pron).clamp(0.05, 1.0);
        let rap_mode = self.params.v(K::RAP_MODE);
        let cons_str = (self.params.v(K::CONS_STR) * (1.0 + (mode.consonant_scale - 1.0) * w_pron) * (1.0 + 0.35 * rap_mode))
            .clamp(0.1, 1.6);
        // Preserve score seconds at the midpoint and the original endpoint speeds.
        let timing = self.params.bipolar(K::PHON_TIME);
        let phon_speed = 1.0 + timing * if timing < 0.0 { 0.45 } else { 1.0 };

        // Effective vocal tract length (Gender physically scales 13.5..20.5 cm around archetype)
        let tract_cm = self.effective_tract_cm();

        // Wear domains (0.0 when mint -> bit-identical!)
        let wear_exc = if self.wear.is_mint() { 0.0 } else { self.wear.level(WearDomain::Exciter) };
        let wear_loss = if self.wear.is_mint() { 0.0 } else { self.wear.level(WearDomain::Loss) };
        let wear_noise = if self.wear.is_mint() { 0.0 } else { self.wear.level(WearDomain::Noise) };
        let wear_struct = if self.wear.is_mint() { 0.0 } else { self.wear.level(WearDomain::Structure) };
        let wear_seed = self.wear.seed;

        // Glottal LF Rd coupled to Tension (-1..+1), Loudness, Vocal Mode, and Wear
        // High tension / loudness -> lower Rd (pressed belt, richer upper harmonics)
        // Low tension -> higher Rd (relaxed/breathy)
        let rd_base = (spec.base_rd
            - 1.05 * tension
            - 0.38 * tone_shift
            + 0.28 * (breath_ctrl - spec.base_breath)
            - 0.22 * (loudness - 0.5)
            + mode.rd_delta * w_timbre
            + 0.45 * wear_exc)
            .clamp(0.30, 2.50);

        let breath_eff = (breath_ctrl + mode.breath_delta * w_timbre + 0.25 * wear_noise).clamp(0.0, 1.0);
        let growl_eff = (mode.growl * w_timbre + 0.22 * wear_exc).clamp(0.0, 1.0);
        let singer_fmt_eff = (spec.singer_formant + mode.singer_formant_delta * w_timbre + 0.45 * tension.max(0.0))
            .clamp(0.0, 1.15);

        let vib_rate_hz = 3.5 + 5.0 * self.params.v(K::VIB_RATE);
        let port_time = 0.006 + 0.28 * self.params.v(K::PORTAMENTO).powi(2);

        // Choir configuration (1..8 voices)
        let choir_total = (1.0 + self.params.v(K::CHOIR_VOICES) * 7.0).round() as usize;
        let choir_extras = choir_total.saturating_sub(1).min(MAX_CHOIR_EXTRA);
        let choir_sep = self.params.v(K::CHOIR_SEP);

        // Physically couple vocal effort (Tension) and breathy glottal leakage (Breathiness) into RMS
        // (equals 1.0 at default tension=0.0 and breath_ctrl=spec.base_breath!)
        let effort_gain = (2.0_f64.powf(0.85 * tension)) * (1.0 - 0.74 * (breath_ctrl - spec.base_breath).max(0.0));
        let base_mouth_open = if self.kind == VocalVoiceKind::OperaDiva { 0.72 } else { 0.55 };
        let vol_gain = self.params.v(K::VOLUME)
            * (0.28 + 0.92 * loudness)
            * spec.gain_trim
            * effort_gain
            * (1.0 - 0.42 * rap_mode)
            * 0.165;
        // Anterior turbulence bypasses the voiced body EQ. These linear
        // gains are calibrated on isolated consonants and the connected phrase.
        let (jet_gain, jet_attack) = match self.kind {
            VocalVoiceKind::SopranoPop => (1.35, 2.2),
            VocalVoiceKind::TenorRock => (1.55, 2.0),
            VocalVoiceKind::RapChant => (2.05, 3.2),
            VocalVoiceKind::AnimeSoprano => (0.78, 1.0),
            VocalVoiceKind::AltoSoul => (1.35, 0.8),
            VocalVoiceKind::BaritoneCrooner => (2.40, 2.6),
            VocalVoiceKind::BassChoir => (2.05, 1.6),
            VocalVoiceKind::OperaDiva => (5.6, 2.4),
            _ => (1.0, 0.0),
        };
        let jet = (3.0 / spec.gain_trim).sqrt().clamp(0.4, 2.0) * jet_gain;
        let morph_target = PhonemeTarget::from_vowel_morph(self.params.v(K::VOWEL_X), self.params.v(K::VOWEL_Y));

        let mut lead_voice_idx: Option<usize> = None;
        let mut newest_age = 0u64;

        for frame in 0..n_frames {
            let mut mix_l = 0.0_f64;
            let mut mix_r = 0.0_f64;

            for v_idx in 0..self.voices.len() {
                if !self.voices[v_idx].active {
                    continue;
                }

                // Compute base frequency via helper before mutably borrowing voice
                let voice_age = self.voices[v_idx].age;
                if voice_age >= newest_age {
                    newest_age = voice_age;
                    lead_voice_idx = Some(v_idx);
                }

                let a4_ratio = self.a4_hz / 440.0;
                let micro = self.micro_cents;
                let global_bend = self.pitch_bend_semis + pitch_delta_semis;
                let ch_press = self.channel_pressure_v;

                let v = &mut self.voices[v_idx];
                v.note_time += dt;

                // 1. Amplitude envelope (natural vocal onset & release) + phrase-final tail timer
                let atk_tau = if rap_mode > 0.5 { 0.008 } else { 0.022 };
                let rel_tau = if rap_mode > 0.5 { 0.035 } else { 0.085 };
                if v.gate {
                    v.release_time = 0.0;
                    v.amp_env += (1.0 - v.amp_env) * (1.0 - (-dt / atk_tau).exp());
                } else {
                    v.release_time += dt;
                    v.amp_env *= (-dt / rel_tau).exp();
                    if v.amp_env < 1e-4 {
                        v.active = false;
                        continue;
                    }
                }

                // 2. Phoneme Queue, Locus Equations, Anticipatory Lip-Rounding & C² Coarticulation
                if v.using_phoneme_override {
                    v.phoneme_elapsed += dt * phon_speed;
                    if v.q_len > 0 && v.phoneme_elapsed >= v.phoneme_dur {
                        if let Some(next_ev) = v.pop_phoneme() {
                            let upcoming = v.peek_phoneme().map(|e| e.phoneme);
                            let coart = (0.045 / phon_speed * v.retake_dur_scale).clamp(0.015, 0.20);
                            // Retake variation shapes the transition, leaving the beat grid intact.
                            let overshoot = v.phoneme_elapsed - v.phoneme_dur;
                            v.transition_to_phoneme(next_ev.phoneme, coart, upcoming, &spec);
                            v.phoneme_elapsed = overshoot;
                            v.phoneme_dur = next_ev.duration_s.clamp(0.03, 4.0);
                        }
                    }
                    if v.coart_t < 1.0 {
                        v.coart_t = (v.coart_t + dt / v.coart_dur).min(1.0);
                        let s = smoothstep_c2(v.coart_t);
                        v.cur_target = PhonemeTarget::lerp(&v.prev_target, &v.next_target, s);
                        // Approach the F2 locus over the first 8 ms. A step on a
                        // voiced stop excites the cascade as an audible click.
                        if v.last_locus_f2_onset > 0.0 {
                            let onset = smoothstep_c2((v.coart_t * v.coart_dur / 0.008).min(1.0));
                            v.cur_target.formants[1] += (1.0 - s) * onset
                                * (v.last_locus_f2_onset - v.prev_target.formants[1]);
                        }
                    } else {
                        v.cur_target = v.next_target;
                    }
                } else {
                    // Smoothly track continuous vowel_x / vowel_y morph
                    let k_m = 1.0 - (-dt / 0.020).exp();
                    v.cur_target = PhonemeTarget::lerp(&v.cur_target, &morph_target, k_m);
                }

                // Decay consonant-induced glottal abduction breathiness (40–65 ms) & post-stop F0 perturbation (40 ms)
                if v.abduction_env > 1e-4 {
                    v.abduction_env *= (-dt / v.abduction_tau).exp();
                } else {
                    v.abduction_env = 0.0;
                }
                if v.f0_perturb_cents.abs() > 1e-3 {
                    v.f0_perturb_cents *= (-dt / v.f0_perturb_tau).exp();
                } else {
                    v.f0_perturb_cents = 0.0;
                }

                // 3. Pitch glide with natural underdamped human overshoot (Sundberg 1987)
                let omega_p = (2.5 / port_time).clamp(6.0, 260.0);
                let zeta = (0.95 - 0.25 * mode.overshoot * w_pitch).clamp(0.62, 0.98);
                let acc = omega_p * omega_p * (v.pitch_target_midi - v.pitch_midi)
                    - 2.0 * zeta * omega_p * v.pitch_vel;
                v.pitch_vel += acc * dt;
                v.pitch_midi += v.pitch_vel * dt;

                // 4. Natural delayed vibrato (180 ms ramp, suppressed in Rap-Chant mode)
                let vib_target = if v.note_time > 0.18 { 1.0 } else { v.note_time / 0.18 };
                v.vib_delay_env += (vib_target - v.vib_delay_env) * (1.0 - (-dt / 0.12).exp());
                v.vib_phase = (v.vib_phase + vib_rate_hz * dt) % 1.0;
                let vib_depth_semis = (vib_env_ctrl + 0.35 * (ch_press + v.poly_pressure_v))
                    * 0.55
                    * (1.0 + (mode.vib_scale - 1.0) * w_pitch)
                    * (1.0 - 0.85 * rap_mode);
                let vib_semis = (TWO_PI * v.vib_phase).sin() * vib_depth_semis * v.vib_delay_env;

                // Rap-chant speech intonation: slight downward prosodic declination over syllable
                let rap_declin = -rap_mode * (v.note_time * 1.4).min(1.6);

                // Micro-prosody (House & Fairbanks 1953): intrinsic vowel F0 + post-stop F0 onset shift
                let micro_prosody_semis = (v.cur_target.intrinsic_f0_cents + v.f0_perturb_cents) / 100.0;

                let midi_now = v.pitch_midi
                    + global_bend
                    + v.note_bend_semis
                    + vib_semis
                    + rap_declin
                    + micro_prosody_semis
                    + v.retake_pitch_cents / 100.0;
                let pc = (midi_now.round() as i32).rem_euclid(12) as usize;
                let f0_hz = midi_to_hz(midi_now + micro[pc] / 100.0) * a4_ratio;
                v.last_f0_hz = f0_hz;

                // Keep resonator state continuous through closure. A stop starts with
                // the new articulation, even while the tract is still interpolating.
                let mut plosive_gate = 1.0;
                let mut plosive_burst = 0.0;
                let mut leak = 1.0;
                if v.using_phoneme_override && v.next_target.plosive {
                    let t = v.phoneme_elapsed;
                    let close = smoothstep_c2((t / 0.010).min(1.0));
                    let release = smoothstep_c2(((t - 0.028) / 0.010).clamp(0.0, 1.0));
                    let sealed = close * (1.0 - release);
                    plosive_gate = 1.0 - 0.95 * sealed;
                    leak = 0.72 * release;
                    if t >= 0.028 && t < 0.075 {
                        let age = t - 0.028;
                        let rise = smoothstep_c2((age / 0.002).min(1.0));
                        plosive_burst = v.next_target.burst_strength * cons_str * rise * (-age / 0.012).exp();
                    }
                }

                // 5. Update vocal tract geometry every 32 samples (control rate)
                if v.tract.ctrl_countdown == 0 {
                    let m_open = (mouth_open + (v.note_timbre_v - 0.5) * 0.35).clamp(0.05, 1.0);
                    v.tract.update_geometry(
                        &v.cur_target,
                        tract_cm,
                        m_open,
                        base_mouth_open,
                        tone_shift,
                        tension,
                        singer_fmt_eff,
                        spec.nasality,
                        f0_hz,
                        &spec.body_eq,
                        wear_loss,
                        wear_struct,
                        wear_seed,
                    );
                    v.cons_svf.set(fs2, v.cur_target.fric_freq, v.cur_target.fric_q);
                    v.tract.ctrl_countdown = 32;
                }
                v.tract.ctrl_countdown -= 1;

                // 6. 2× Oversampled Glottal Source + Vocal Tract Waveguide + Decimation
                //    Includes consonant-induced glottal abduction (calibrated delta_rd & tau)
                //    and subtle phrase-final breathiness/creak onset during release tails.
                let rel_frac = if v.gate {
                    0.0
                } else {
                    (v.release_time / (rel_tau * 1.4)).clamp(0.0, 1.0)
                };
                let oct_rd = (f0_hz.max(50.0) / spec.body_eq.ref_f0_hz.max(80.0)).log2().clamp(-1.8, 1.8);
                let rd_v = (rd_base
                    + spec.body_eq.rd_pitch_slope * oct_rd
                    + v.retake_rd_offset
                    - 0.18 * (v.vel - 0.7)
                    + (spec.post_voiceless_delta_rd * 1.8 + 0.45) * v.abduction_env
                    + 0.22 * rel_frac)
                    .clamp(0.30, 2.50);
                let breath_v = (breath_eff + 0.28 * v.abduction_env + 0.16 * rel_frac).clamp(0.0, 1.0);
                // Scale excess breathiness aspiration by 0.48x while keeping base_breath bit-identical
                let breath_asp_v = breath_v.min(spec.base_breath) + (breath_v - spec.base_breath).max(0.0) * 0.48;
                let growl_v = (growl_eff + 0.18 * rel_frac).clamp(0.0, 1.0);
                let voicing_v = (voicing_ctrl * v.cur_target.voicing).clamp(0.0, 1.0);
                // An initial jet is driven by oral pressure before the glottal
                // attack reaches full strength. Connected rapid rap lenites stop bursts
                // relative to isolated hyper-articulated CV syllables.
                let onset_pressure = 1.0 + jet_attack * (1.0 - smoothstep_c2((v.note_time / 0.110).min(1.0)));
                let rap_lenition = 1.0 - 0.80 * rap_mode;
                let fric_lvl = ((v.cur_target.frication * cons_str * leak + plosive_burst)
                    * jet * onset_pressure * rap_lenition).clamp(0.0, 9.5);
                let jit_amt = 0.55 + 0.65 * wear_exc + 0.35 * growl_v;
                let shim_amt = 0.45 + 0.70 * wear_exc + 0.45 * growl_v;
                let tilt_fa_scale = spec.body_eq.tilt_fa_scale;

                let (g0, a0) = v.glottis.step(fs2, f0_hz, rd_v, voicing_v, breath_asp_v, growl_v, jit_amt, shim_amt, tilt_fa_scale);
                let f0_n = if fric_lvl > 0.001 {
                    v.cons_svf.process_bp(v.cons_rng.next_bipolar()) * fric_lvl * 0.55
                } else {
                    0.0
                };
                let s0 = v.tract.process_sample(g0 * plosive_gate, a0, f0_n, v.cur_target.constriction_pos, breath_v, voicing_v);

                let (g1, a1) = v.glottis.step(fs2, f0_hz, rd_v, voicing_v, breath_asp_v, growl_v, jit_amt, shim_amt, tilt_fa_scale);
                let f1_n = if fric_lvl > 0.001 {
                    v.cons_svf.process_bp(v.cons_rng.next_bipolar()) * fric_lvl * 0.55
                } else {
                    0.0
                };
                let s1 = v.tract.process_sample(g1 * plosive_gate, a1, f1_n, v.cur_target.constriction_pos, breath_v, voicing_v);

                let dry = v.decimator.decimate(s0, s1);
                let oral = if self.speech_trim != 1.0 {
                    let projected = v.speech_body.process(dry) * self.speech_trim;
                    dry + rap_mode * (projected - dry)
                } else {
                    dry
                };
                // Natural post-stop Voice Onset Time (VOT) voicing ramp in connected Rap-Chant mode:
                // after a stop closure, glottal amplitude builds smoothly over ~26 ms instead of an instant step.
                let rap_env = if rap_mode > 1e-4 && v.using_phoneme_override {
                    if v.next_target.plosive {
                        0.65 + 0.35 * (1.0 - rap_mode)
                    } else {
                        let vot_ramp = smoothstep_c2((v.phoneme_elapsed / 0.026).min(1.0));
                        1.0 - rap_mode * (1.0 - vot_ramp) * 0.85
                    }
                } else {
                    1.0
                };
                let primary = oral * v.amp_env * (0.45 + 0.55 * v.vel) * rap_env;

                // 7. Optional Choir Ensemble Strands (choir_voices 2..8 with stereo seating separation)
                if choir_extras == 0 {
                    mix_l += primary;
                    mix_r += primary;
                } else {
                    let norm_choir = 1.0 / ((1.0 + choir_extras as f64).sqrt());
                    mix_l += primary * norm_choir;
                    mix_r += primary * norm_choir;

                    let update_choir_filters = v.choir_ctrl_cd == 0;
                    if update_choir_filters {
                        v.choir_ctrl_cd = 32;
                    }
                    v.choir_ctrl_cd -= 1;

                    let len_scale = 17.0 / tract_cm;
                    for c_i in 0..choir_extras {
                        let strand = &mut v.choir[c_i];
                        if update_choir_filters {
                            // Seat singers symmetrically left & right according to choir_seating_separation
                            let sign = if c_i % 2 == 0 { -1.0 } else { 1.0 };
                            let rank = ((c_i / 2) + 1) as f64 / ((choir_extras + 1) / 2).max(1) as f64;
                            let pan = (sign * rank * choir_sep).clamp(-1.0, 1.0);
                            let ang = (pan * 0.5 + 0.5) * (PI * 0.5);
                            strand.pan_l = ang.cos() * 1.4142;
                            strand.pan_r = ang.sin() * 1.4142;

                            let sc = len_scale * strand.tract_scale;
                            for f_k in 0..3 {
                                let fh = (v.cur_target.formants[f_k] * sc).clamp(180.0, fs * 0.42);
                                let q = (fh / v.cur_target.bandwidths[f_k].max(50.0)).clamp(2.2, 14.0);
                                strand.formants[f_k].set(fs, fh, q);
                            }
                        }

                        strand.vib_phase = (strand.vib_phase + (vib_rate_hz * (0.92 + 0.03 * c_i as f64)) * dt) % 1.0;
                        let cvib = (TWO_PI * strand.vib_phase).sin() * vib_depth_semis * 0.85 * v.vib_delay_env;
                        let cf0 = f0_hz * strand.detune_ratio * 2.0_f64.powf(cvib / 12.0);
                        let (cg, _) = strand.glottis.step(fs, cf0, rd_v, voicing_v, breath_eff, growl_eff * 0.5, 0.6, 0.5, tilt_fa_scale);
                        let cs = (strand.formants[0].process_bp(cg)
                            + 0.70 * strand.formants[1].process_bp(cg)
                            + 0.38 * strand.formants[2].process_bp(cg))
                            * v.amp_env
                            * (0.45 + 0.55 * v.vel)
                            * norm_choir
                            * 0.85;
                        mix_l += cs * strand.pan_l;
                        mix_r += cs * strand.pan_r;
                    }
                }
            }

            // Apply master gain & Reference Vocal Engine Channel FX Strip
            let (fx_l, fx_r) = self.fx.process(mix_l * vol_gain, mix_r * vol_gain, &self.params);

            // Transparent soft safety limiter above 0.82 (0 clips)
            let soft = |x: f64| -> f32 {
                let y = if x.abs() > 0.82 {
                    x.signum() * (0.82 + 0.16 * ((x.abs() - 0.82) / 0.16).tanh())
                } else {
                    x
                };
                y.clamp(-0.99, 0.99) as f32
            };
            out_l[frame] = soft(fx_l);
            out_r[frame] = soft(fx_r);
        }

        // Update live 16-point vocal tract profile for midsagittal visualizer
        if let Some(idx) = lead_voice_idx {
            self.last_tract_profile = self.voices[idx].tract.profile_16();
        }
    }
}

// ───────────────────────── Unit Tests & Acoustic Verification
#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::fft_in_place;

    /// Render a sustained note and return `(left, right)` stereo buffers.
    fn render_note(synth: &mut VocalSynth, note: u8, dur_s: f64) -> (Vec<f32>, Vec<f32>) {
        let n = (synth.fs * dur_s) as usize;
        let mut l = vec![0.0_f32; n];
        let mut r = vec![0.0_f32; n];
        synth.note_on(note, 108);
        // Render in 256-sample real-time blocks
        for chunk_start in (0..n).step_by(256) {
            let end = (chunk_start + 256).min(n);
            synth.render(&mut l[chunk_start..end], &mut r[chunk_start..end]);
        }
        (l, r)
    }

    /// Compute magnitude spectrum (Hann-windowed 4096-pt FFT) from the steady tail of a signal.
    fn spectrum_mag(sig: &[f32], fs: f64) -> (Vec<f64>, Vec<f64>) {
        let n = 4096usize;
        let start = sig.len().saturating_sub(n + 512);
        let mut re = vec![0.0_f64; n];
        let mut im = vec![0.0_f64; n];
        for i in 0..n {
            let w = 0.5 * (1.0 - (TWO_PI * i as f64 / (n - 1) as f64).cos());
            re[i] = sig.get(start + i).copied().unwrap_or(0.0) as f64 * w;
        }
        fft_in_place(&mut re, &mut im);
        let half = n / 2;
        let mut freqs = Vec::with_capacity(half);
        let mut mags = Vec::with_capacity(half);
        for k in 0..half {
            freqs.push(k as f64 * fs / n as f64);
            mags.push(re[k].hypot(im[k]));
        }
        (freqs, mags)
    }

    fn spectral_centroid(sig: &[f32], fs: f64, f_lo: f64, f_hi: f64) -> f64 {
        let (freqs, mags) = spectrum_mag(sig, fs);
        let mut num = 0.0;
        let mut den = 0.0;
        for (&f, &m) in freqs.iter().zip(mags.iter()) {
            if f >= f_lo && f <= f_hi {
                let p = m * m;
                num += f * p;
                den += p;
            }
        }
        if den > 1e-18 { num / den } else { 0.0 }
    }

    fn band_energy_ratio(sig: &[f32], fs: f64, f_lo: f64, f_hi: f64) -> f64 {
        let (freqs, mags) = spectrum_mag(sig, fs);
        let mut band = 0.0;
        let mut total = 0.0;
        for (&f, &m) in freqs.iter().zip(mags.iter()) {
            let p = m * m;
            total += p;
            if f >= f_lo && f <= f_hi {
                band += p;
            }
        }
        if total > 1e-18 { band / total } else { 0.0 }
    }

    #[test]
    fn all_12_voices_render_clean_gain_staged_at_48k_and_96k() {
        for &fs in &[48_000.0, 96_000.0] {
            for &kind in &VocalVoiceKind::ALL {
                let mut synth = VocalSynth::new(kind, fs, 42);
                let note = kind.default_midi_note();
                let (l, r) = render_note(&mut synth, note, 0.35);

                let mut peak = 0.0_f32;
                let mut max_step = 0.0_f32;
                for i in 0..l.len() {
                    assert!(l[i].is_finite() && r[i].is_finite(), "{kind:?}@{fs} produced non-finite");
                    peak = peak.max(l[i].abs()).max(r[i].abs());
                    if i > 0 {
                        max_step = max_step.max((l[i] - l[i - 1]).abs());
                    }
                }
                let peak_db = 20.0 * (peak as f64).max(1e-9).log10();
                if fs == 48_000.0 {
                    eprintln!("[vocal] {:18?} note={:2} peak={:.4} ({:5.1} dBFS) max_step={:.4}", kind, note, peak, peak_db, max_step);
                }
                assert!(
                    (-14.5..=-5.5).contains(&peak_db),
                    "{kind:?}@{fs}: peak={peak:.4} ({peak_db:.1} dBFS) out of -14..-6 dBFS target"
                );
                assert!(
                    max_step < 0.45,
                    "{kind:?}@{fs}: click detected, max_step={max_step:.4}"
                );
                let prof = synth.tract_profile();
                assert!(prof.iter().all(|&x| x.is_finite() && (0.0..=1.0).contains(&x)));
            }
        }
    }

    #[test]
    fn vowel_intelligibility_ee_ah_oo_distinct_formants() {
        let fs = 48_000.0;
        let measure = |p: Phoneme| -> (f64, f64, f64) {
            let mut s = VocalSynth::new(VocalVoiceKind::BaritoneCrooner, fs, 7);
            s.set_control("reverb_dry_wet", 0.0);
            s.set_control("room_reflection_gain", 0.0);
            s.set_control("vibrato_env", 0.0);
            s.set_phoneme(p);
            let (l, _) = render_note(&mut s, 50, 0.40); // D3 (~146.8 Hz) gives dense harmonic grid
            let c_all = spectral_centroid(&l, fs, 150.0, 4000.0);
            let c_low = spectral_centroid(&l, fs, 150.0, 1200.0);
            let e_f2_hi = band_energy_ratio(&l, fs, 1800.0, 3200.0);
            (c_all, c_low, e_f2_hi)
        };

        let (c_ee, f1_ee, hi_ee) = measure(Phoneme::IY);
        let (c_ah, f1_ah, hi_ah) = measure(Phoneme::AA);
        let (c_oo, f1_oo, hi_oo) = measure(Phoneme::UW);
        eprintln!(
            "[vowels] /i/ c={c_ee:.1}Hz f1={f1_ee:.1}Hz hi={hi_ee:.4} | /a/ c={c_ah:.1}Hz f1={f1_ah:.1}Hz hi={hi_ah:.4} | /u/ c={c_oo:.1}Hz f1={f1_oo:.1}Hz hi={hi_oo:.4}"
        );

        // Real human vowel acoustics (matching Peterson & Barney / Reference Vocal Engine):
        // - /a/ ("ah") has open jaw high F1 (~650-925 Hz) -> highest low-band centroid & > /u/ overall
        // - /i/ ("ee") has close F1 (~270-370 Hz) + high front F2 (~1675-2550 Hz) -> 1.8-3.2 kHz energy >> /u/
        // - /u/ ("oo") has close F1 + low back F2 -> lowest overall centroid
        assert!(
            c_ah > c_oo + 100.0 && c_ee > c_oo,
            "Expected /a/ and /i/ centroids > /u/, got ee={c_ee:.1} Hz, ah={c_ah:.1} Hz, oo={c_oo:.1} Hz"
        );
        assert!(
            f1_ah > f1_oo + 120.0 && f1_ah > f1_ee + 120.0,
            "Expected open /a/ low-band centroid > close /u/ and /i/, got ah={f1_ah:.1} Hz, ee={f1_ee:.1} Hz, oo={f1_oo:.1} Hz"
        );
        assert!(
            hi_ee > hi_oo * 2.2,
            "Expected /i/ F2/F3 band energy >> /u/, got ee={hi_ee:.4} vs oo={hi_oo:.4}"
        );
    }

    #[test]
    fn parameter_physics_gender_tension_breathiness_mouth_choir() {
        let fs = 48_000.0;

        // 1. Gender: shorter tract (gender = -1 -> norm 0.0) shifts centroid upward vs longer tract (gender = +1 -> norm 1.0)
        let mut s_short = VocalSynth::new(VocalVoiceKind::AltoSoul, fs, 11);
        s_short.set_control("reverb_dry_wet", 0.0);
        s_short.set_control("gender", 0.0); // 13.5 cm
        let (l_short, _) = render_note(&mut s_short, 60, 0.35);

        let mut s_long = VocalSynth::new(VocalVoiceKind::AltoSoul, fs, 11);
        s_long.set_control("reverb_dry_wet", 0.0);
        s_long.set_control("gender", 1.0); // 20.5 cm
        let (l_long, _) = render_note(&mut s_long, 60, 0.35);

        let c_short = spectral_centroid(&l_short, fs, 150.0, 5000.0);
        let c_long = spectral_centroid(&l_long, fs, 150.0, 5000.0);
        assert!(
            c_short > c_long * 1.12,
            "Shorter tract should shift centroid upward: short={c_short:.1} Hz vs long={c_long:.1} Hz"
        );

        // 2. Tension: increases upper-harmonic energy (2–6 kHz)
        let mut s_lax = VocalSynth::new(VocalVoiceKind::TenorRock, fs, 12);
        s_lax.set_control("reverb_dry_wet", 0.0);
        s_lax.set_control("tension", 0.0);
        let (l_lax, _) = render_note(&mut s_lax, 57, 0.35);

        let mut s_tense = VocalSynth::new(VocalVoiceKind::TenorRock, fs, 12);
        s_tense.set_control("reverb_dry_wet", 0.0);
        s_tense.set_control("tension", 1.0);
        let (l_tense, _) = render_note(&mut s_tense, 57, 0.35);

        let e_lax = band_energy_ratio(&l_lax, fs, 2000.0, 6000.0);
        let e_tense = band_energy_ratio(&l_tense, fs, 2000.0, 6000.0);
        assert!(
            e_tense > e_lax * 1.3,
            "Tension should boost 2-6 kHz harmonic energy: tense={e_tense:.4} vs lax={e_lax:.4}"
        );

        // 3. Breathiness: raises high-band aspiration energy (3–10 kHz)
        let mut s_clean = VocalSynth::new(VocalVoiceKind::SopranoPop, fs, 13);
        s_clean.set_control("reverb_dry_wet", 0.0);
        s_clean.set_control("breathiness", 0.0);
        let (l_clean, _) = render_note(&mut s_clean, 64, 0.35);

        let mut s_breathy = VocalSynth::new(VocalVoiceKind::SopranoPop, fs, 13);
        s_breathy.set_control("reverb_dry_wet", 0.0);
        s_breathy.set_control("breathiness", 0.95);
        let (l_breathy, _) = render_note(&mut s_breathy, 64, 0.35);

        let b_clean = band_energy_ratio(&l_clean, fs, 3000.0, 10000.0);
        let b_breathy = band_energy_ratio(&l_breathy, fs, 3000.0, 10000.0);
        assert!(
            b_breathy > b_clean * 1.25,
            "Breathiness should raise 3-10 kHz aspiration energy: breathy={b_breathy:.4} vs clean={b_clean:.4}"
        );

        // 4. Mouth Opening: brightens F1 & upper band
        let mut s_closed = VocalSynth::new(VocalVoiceKind::AltoSoul, fs, 14);
        s_closed.set_control("reverb_dry_wet", 0.0);
        s_closed.set_control("mouth_opening", 0.05);
        let (l_closed, _) = render_note(&mut s_closed, 60, 0.35);

        let mut s_open = VocalSynth::new(VocalVoiceKind::AltoSoul, fs, 14);
        s_open.set_control("reverb_dry_wet", 0.0);
        s_open.set_control("mouth_opening", 0.98);
        let (l_open, _) = render_note(&mut s_open, 60, 0.35);

        let c_closed = spectral_centroid(&l_closed, fs, 200.0, 5000.0);
        let c_open = spectral_centroid(&l_open, fs, 200.0, 5000.0);
        assert!(
            c_open > c_closed * 1.08,
            "Mouth opening should brighten spectrum: open={c_open:.1} Hz vs closed={c_closed:.1} Hz"
        );

        // 5. Choir widens stereo Side/Mid ratio
        let sm_ratio = |l: &[f32], r: &[f32]| -> f64 {
            let mut m2 = 0.0;
            let mut s2 = 0.0;
            for (&a, &b) in l.iter().zip(r.iter()) {
                let m = 0.5 * (a as f64 + b as f64);
                let s = 0.5 * (a as f64 - b as f64);
                m2 += m * m;
                s2 += s * s;
            }
            (s2 / m2.max(1e-12)).sqrt()
        };

        let mut s_solo = VocalSynth::new(VocalVoiceKind::AltoSoul, fs, 15);
        s_solo.set_control("reverb_dry_wet", 0.0);
        s_solo.set_control("room_reflection_gain", 0.0);
        s_solo.set_control("choir_voices", 0.0);
        let (ls, rs) = render_note(&mut s_solo, 60, 0.35);

        let mut s_choir = VocalSynth::new(VocalVoiceKind::AltoSoul, fs, 15);
        s_choir.set_control("reverb_dry_wet", 0.0);
        s_choir.set_control("room_reflection_gain", 0.0);
        s_choir.set_control("choir_voices", 1.0); // 8 voices
        s_choir.set_control("choir_seating_separation", 0.95);
        let (lc, rc) = render_note(&mut s_choir, 60, 0.35);

        let sm_solo = sm_ratio(&ls, &rs);
        let sm_choir = sm_ratio(&lc, &rc);
        assert!(
            sm_choir > sm_solo + 0.10,
            "Choir mode should widen stereo S/M: choir={sm_choir:.4} vs solo={sm_solo:.4}"
        );
    }

    #[test]
    fn controls_roundtrip_modes_retakes_and_wear_contract() {
        let fs = 48_000.0;
        let mut synth = VocalSynth::new(VocalVoiceKind::OperaDiva, fs, 99);

        // 1. controls() round-trip
        for c in synth.controls() {
            assert!(synth.set_control(c.id, 0.42), "Failed to set {}", c.id);
            let got = synth.get_control(c.id).expect("Missing control");
            assert!((got - 0.42).abs() < 1e-9, "Round-trip mismatch on {}", c.id);
        }
        assert!(!synth.set_control("nonexistent_param", 0.5));
        assert!(synth.get_control("nonexistent_param").is_none());

        // 2. VocalMode switching
        for &m in &VocalMode::ALL {
            synth.set_vocal_mode(m);
            assert_eq!(synth.vocal_mode(), m);
        }

        // 3. Retake determinism: same seeds -> bit-identical; different seeds -> audible difference
        let run_retake = |sp: f64, st: f64| -> Vec<f32> {
            let mut s = VocalSynth::new(VocalVoiceKind::SopranoPop, fs, 77);
            s.set_control("seed_pitch", sp);
            s.set_control("seed_timbre", st);
            render_note(&mut s, 69, 0.25).0
        };
        let r_a1 = run_retake(0.25, 0.40);
        let r_a2 = run_retake(0.25, 0.40);
        let r_b = run_retake(0.85, 0.90);
        assert_eq!(r_a1, r_a2, "Identical retake seeds must be bit-identical");
        let retake_diff: f64 = r_a1.iter().zip(r_b.iter()).map(|(&a, &b)| (a as f64 - b as f64).abs()).sum();
        assert!(retake_diff > 1.0, "Different retake seeds must produce variation");

        // 4. Wear(0.0) bit-identity & Wear(0.7) audible difference
        let mut s_mint1 = VocalSynth::new(VocalVoiceKind::TenorRock, fs, 123);
        let mut s_mint2 = VocalSynth::new(VocalVoiceKind::TenorRock, fs, 123);
        s_mint2.set_wear(Wear::new(0.0, 999));
        let (lm1, rm1) = render_note(&mut s_mint1, 62, 0.25);
        let (lm2, rm2) = render_note(&mut s_mint2, 62, 0.25);
        assert_eq!(lm1, lm2, "Wear(0.0) left channel must be bit-identical");
        assert_eq!(rm1, rm2, "Wear(0.0) right channel must be bit-identical");

        let mut s_worn = VocalSynth::new(VocalVoiceKind::TenorRock, fs, 123);
        s_worn.set_wear(Wear::new(0.7, 999));
        let (lw, _) = render_note(&mut s_worn, 62, 0.25);
        let wear_diff: f64 = lm1.iter().zip(lw.iter()).map(|(&a, &b)| (a as f64 - b as f64).abs()).sum();
        assert!(wear_diff > 1.0, "Wear(0.7) must produce clear audible difference, diff={wear_diff}");
    }

    #[test]
    fn fresh_fricative_starts_at_its_constriction() {
        let mut synth = VocalSynth::new(VocalVoiceKind::SopranoPop, 48000.0, 77);
        synth.set_phoneme(Phoneme::S);
        synth.note_on(60, 108);
        assert_eq!(synth.current_fric_freq(), Phoneme::S.target().fric_freq);
    }

    #[test]
    fn neutral_queue_preserves_score_time_across_retakes() {
        for fs in [44100.0, 48000.0] {
            for seed in [0.1, 0.8] {
                let mut synth = VocalSynth::new(VocalVoiceKind::SopranoPop, fs, 77);
                synth.set_control("seed_duration", seed);
                synth.set_phoneme(Phoneme::P);
                synth.note_on(55, 108);
                synth.set_phoneme_for(Phoneme::P, 0.065);
                for (phoneme, duration_s) in [(Phoneme::AA, 0.1225), (Phoneme::K, 0.065)] {
                    synth.queue_phoneme(PhonemeEvent { phoneme, duration_s, strength: 0.9 });
                }
                let n = (fs * 0.1875).floor() as usize - 1;
                synth.render(&mut vec![0.0; n], &mut vec![0.0; n]);
                let current = |s: &VocalSynth| s.voices.iter().find(|v| v.active).unwrap().cur_phoneme;
                assert_eq!(current(&synth), Some(Phoneme::AA));
                synth.render(&mut [0.0; 3], &mut [0.0; 3]);
                assert_eq!(current(&synth), Some(Phoneme::K));
            }
        }
    }

    #[test]
    fn phoneme_sequence_coarticulation_and_consonants() {
        let fs = 48_000.0;
        let mut s = VocalSynth::new(VocalVoiceKind::RapChant, fs, 55);
        s.note_on(57, 110);
        for &p in &[Phoneme::S, Phoneme::AA, Phoneme::T, Phoneme::IY, Phoneme::M, Phoneme::UW, Phoneme::BR] {
            s.queue_phoneme(PhonemeEvent { phoneme: p, duration_s: 0.08, strength: 0.85 });
        }
        let mut l = vec![0.0_f32; (fs * 0.65) as usize];
        let mut r = vec![0.0_f32; l.len()];
        for start in (0..l.len()).step_by(256) {
            let end = (start + 256).min(l.len());
            s.render(&mut l[start..end], &mut r[start..end]);
        }
        let peak = l.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
        assert!(peak > 0.05 && peak < 0.99 && l.iter().all(|x| x.is_finite()), "Phoneme sequence peak={peak}");
    }

    #[test]
    fn locus_equations_and_anticipatory_lip_rounding() {
        let fs = 48_000.0;

        // 1. Verify exact Lindblom/Sussman locus equation values
        let f2_aa = Phoneme::AA.target().formants[1]; // 1090 Hz
        let f2_iy = Phoneme::IY.target().formants[1]; // 2290 Hz
        let p_aa = Phoneme::P.locus_f2_onset(Phoneme::AA).unwrap();
        let t_aa = Phoneme::T.locus_f2_onset(Phoneme::AA).unwrap();
        let k_iy = Phoneme::K.locus_f2_onset(Phoneme::IY).unwrap();
        assert!((p_aa - (0.72 * f2_aa + 450.0)).abs() < 1e-6);
        assert!((t_aa - (0.42 * f2_aa + 1150.0)).abs() < 1e-6);
        assert!((k_iy - (0.85 * f2_iy + 300.0)).abs() < 1e-6);
        assert!(t_aa > p_aa + 300.0, "Alveolar T->AA locus ({t_aa}) must exceed bilabial P->AA ({p_aa})");

        // 2. Verify live engine applies voice-calibrated locus F2 onset during C -> V transition
        let mut s = VocalSynth::new(VocalVoiceKind::BaritoneCrooner, fs, 21);
        let expected_baritone_t_aa = Phoneme::T
            .locus_f2_onset_for_spec(Phoneme::AA, &VocalVoiceKind::BaritoneCrooner.spec())
            .unwrap();
        s.set_phoneme(Phoneme::T);
        s.note_on(55, 100);
        let mut l = vec![0.0_f32; 2048];
        let mut r = vec![0.0_f32; 2048];
        s.render(&mut l, &mut r);
        s.set_phoneme(Phoneme::AA);
        s.render(&mut l, &mut r);
        assert!(
            (s.last_locus_f2_onset() - expected_baritone_t_aa).abs() < 1e-6,
            "Expected live locus F2 onset {expected_baritone_t_aa}, got {}",
            s.last_locus_f2_onset()
        );

        // 3. Verify anticipatory lip-rounding (Öhman 1966): /s/ before /u/ has -18% lower frication freq than /s/ before /i/
        let mut s_unrounded = VocalSynth::new(VocalVoiceKind::SopranoPop, fs, 31);
        s_unrounded.set_control("reverb_dry_wet", 0.0);
        s_unrounded.set_phoneme(Phoneme::S);
        s_unrounded.note_on(67, 100);
        s_unrounded.queue_phoneme(PhonemeEvent { phoneme: Phoneme::IY, duration_s: 0.25, strength: 0.9 });
        let mut lu = vec![0.0_f32; 4096];
        let mut ru = vec![0.0_f32; 4096];
        s_unrounded.render(&mut lu, &mut ru);
        let fric_unrounded = s_unrounded.current_fric_freq();

        let mut s_rounded = VocalSynth::new(VocalVoiceKind::SopranoPop, fs, 31);
        s_rounded.set_control("reverb_dry_wet", 0.0);
        s_rounded.set_phoneme(Phoneme::S);
        s_rounded.note_on(67, 100);
        s_rounded.queue_phoneme(PhonemeEvent { phoneme: Phoneme::UW, duration_s: 0.25, strength: 0.9 });
        let mut lr = vec![0.0_f32; 4096];
        let mut rr = vec![0.0_f32; 4096];
        s_rounded.render(&mut lr, &mut rr);
        let fric_rounded = s_rounded.current_fric_freq();

        assert!(
            (fric_rounded / fric_unrounded - 0.82).abs() < 0.02,
            "Expected -18% anticipatory rounding on S->UW: rounded={fric_rounded:.1} Hz vs unrounded={fric_unrounded:.1} Hz"
        );
    }

    #[test]
    fn post_voiceless_glottal_abduction_breathiness_spike() {
        let fs = 48_000.0;

        // Compare P -> AA (voiceless stop -> vowel) vs B -> AA (voiced stop -> vowel)
        let mut s_voiceless = VocalSynth::new(VocalVoiceKind::AltoSoul, fs, 41);
        s_voiceless.set_control("reverb_dry_wet", 0.0);
        s_voiceless.set_control("breathiness", 0.05);
        s_voiceless.set_phoneme(Phoneme::P);
        s_voiceless.note_on(60, 105);
        let mut l0 = vec![0.0_f32; 1024];
        let mut r0 = vec![0.0_f32; 1024];
        s_voiceless.render(&mut l0, &mut r0);

        s_voiceless.set_phoneme(Phoneme::AA);
        let abd_onset = s_voiceless.current_abduction_env();
        assert!(abd_onset > 0.99, "Expected abduction spike=1.0 after P->AA, got {abd_onset}");

        // Render 45 ms of post-release vowel (capturing the glottal re-adduction breathiness window)
        let n_win = (fs * 0.045) as usize;
        let mut l_vl = vec![0.0_f32; n_win];
        let mut r_vl = vec![0.0_f32; n_win];
        s_voiceless.render(&mut l_vl, &mut r_vl);
        let abd_after_45ms = s_voiceless.current_abduction_env();
        assert!(
            (0.30..=0.55).contains(&abd_after_45ms),
            "Expected exponential abduction decay (~0.44 at 45 ms with tau=55 ms), got {abd_after_45ms:.4}"
        );

        // Compare with voiced B -> AA (no voiceless abduction spike)
        let mut s_voiced = VocalSynth::new(VocalVoiceKind::AltoSoul, fs, 41);
        s_voiced.set_control("reverb_dry_wet", 0.0);
        s_voiced.set_control("breathiness", 0.05);
        s_voiced.set_phoneme(Phoneme::B);
        s_voiced.note_on(60, 105);
        s_voiced.render(&mut l0, &mut r0);
        s_voiced.set_phoneme(Phoneme::AA);
        assert!(
            s_voiced.current_abduction_env() < 0.01,
            "Voiced stop B->AA should not trigger voiceless abduction spike"
        );
    }

    #[test]
    fn micro_prosody_intrinsic_vowel_f0_and_post_stop_perturbation() {
        let fs = 48_000.0;

        // 1. Intrinsic vowel F0 (House & Fairbanks 1953): /i/ (+18c) and /u/ (+18c) > /a/ (-8c)
        let measure_f0 = |p: Phoneme| -> f64 {
            let mut s = VocalSynth::new(VocalVoiceKind::BaritoneCrooner, fs, 61);
            s.set_control("vibrato_env", 0.0);
            s.set_control("mode_pitch", 0.0);
            s.set_phoneme(p);
            s.note_on(60, 100);
            let mut l = vec![0.0_f32; (fs * 0.25) as usize];
            let mut r = vec![0.0_f32; l.len()];
            s.render(&mut l, &mut r);
            s.current_f0_hz()
        };

        let f0_iy = measure_f0(Phoneme::IY);
        let f0_uw = measure_f0(Phoneme::UW);
        let f0_aa = measure_f0(Phoneme::AA);
        let cents_iy_aa = 1200.0 * (f0_iy / f0_aa).log2();
        let cents_uw_aa = 1200.0 * (f0_uw / f0_aa).log2();
        assert!(
            (22.0..=30.0).contains(&cents_iy_aa) && (22.0..=30.0).contains(&cents_uw_aa),
            "Expected ~26c intrinsic vowel F0 lift for /i, u/ over /a/, got iy={cents_iy_aa:.2}c, uw={cents_uw_aa:.2}c"
        );

        // 2. Post-voiceless stop (T->EH: +25c) vs post-voiced stop (D->EH: -12c) F0 onset perturbation
        //    (using neutral mid vowel EH with 0c intrinsic shift to isolate the stop F0 perturbation)
        let measure_post_stop_f0 = |stop: Phoneme| -> (f64, f64) {
            let mut s = VocalSynth::new(VocalVoiceKind::BaritoneCrooner, fs, 62);
            s.set_control("vibrato_env", 0.0);
            s.set_control("mode_pitch", 0.0);
            s.set_phoneme(stop);
            s.note_on(60, 100);
            let mut l = vec![0.0_f32; (fs * 0.15) as usize];
            let mut r = vec![0.0_f32; l.len()];
            s.render(&mut l, &mut r);
            s.set_phoneme(Phoneme::EH);
            let mut l_onset = vec![0.0_f32; 64];
            let mut r_onset = vec![0.0_f32; 64];
            s.render(&mut l_onset, &mut r_onset);
            let f0_onset = s.current_f0_hz();
            let mut l_tail = vec![0.0_f32; (fs * 0.25) as usize];
            let mut r_tail = vec![0.0_f32; l_tail.len()];
            s.render(&mut l_tail, &mut r_tail);
            let f0_settled = s.current_f0_hz();
            (f0_onset, f0_settled)
        };

        let (f0_t_on, f0_t_set) = measure_post_stop_f0(Phoneme::T);
        let (f0_d_on, f0_d_set) = measure_post_stop_f0(Phoneme::D);
        let t_lift_cents = 1200.0 * (f0_t_on / f0_t_set).log2();
        let d_dip_cents = 1200.0 * (f0_d_on / f0_d_set).log2();
        assert!(
            (20.0..=27.0).contains(&t_lift_cents) && (-14.0..=-8.0).contains(&d_dip_cents),
            "Expected post-T F0 lift (+25c) and post-D dip (-12c), got T={t_lift_cents:.2}c, D={d_dip_cents:.2}c"
        );
    }
}
