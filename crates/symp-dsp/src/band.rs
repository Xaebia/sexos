//! Project SYMP — SYMP Band: Generative 4-Part Band-in-a-Box Synthesizer.
//!
//! Pure-Rust, zero-external-dependency, hard-real-time port of `Kaikani/klp-music-bank` (MPL-2.0):
//! - Deterministic 16-bit seed (`u16`) generating a complete 4-part arrangement (drums, bass, chords, lead)
//! - 8 musical styles (`Phonk`, `HeavyMetal`, `Goth`, `Vaporwave`, `DreamPop`, `HyperPop`, `Schranz`, `Reggae`)
//! - 19-wave additive band-limited mip-mapped wavetable bank built once at boot (zero samples)
//! - 6-voice polyphonic Lead, 4-voice polyphonic Chords, mono Bass, and 13 real-time synthesized Drum voices
//! - Phrase rotation (`RotateAAAB`, `HoldA`, `HoldB`), `reroll_melody()`, and `LeadAuto` vs `LeadYours` jam mode
//! - 4 dry pre-FX stems (`BandStems`) + stereo master mix with tempo-synced ping-pong Delay & `PlateReverb`
//! - Optional 4-channel `BandMidiEvent` emission (Ch 1 Lead, Ch 2 Bass, Ch 3 Chords, Ch 10 Drums GM map)
//! - Strictly zero heap allocations, zero locks, zero syscalls inside `process()` / `process_stems()`.

use alloc::{boxed::Box, vec};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::TAU;
use crate::no_std_math::OnceCell;

use symp_model::{SympEvent, SympEventKind};

use crate::primitives::{Adaa1Tanh, CytomicSvf, SrDcBlocker, SvfMode};
use crate::rng::DetRng;
use crate::space::soft_limit;

// ---------------------------------------------------------------------------
// Public API Types
// ---------------------------------------------------------------------------

/// The 8 generative musical styles supported by SYMP Band.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BandStyle {
    Phonk = 0,
    HeavyMetal = 1,
    Goth = 2,
    Vaporwave = 3,
    DreamPop = 4,
    HyperPop = 5,
    Schranz = 6,
    Reggae = 7,
}

impl BandStyle {
    pub const ALL: [BandStyle; 8] = [
        BandStyle::Phonk,
        BandStyle::HeavyMetal,
        BandStyle::Goth,
        BandStyle::Vaporwave,
        BandStyle::DreamPop,
        BandStyle::HyperPop,
        BandStyle::Schranz,
        BandStyle::Reggae,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        STYLES[self as usize].name
    }

    #[inline]
    pub const fn default_bpm(self) -> f32 {
        STYLES[self as usize].tempo as f32
    }
}

/// 4-bar phrase rotation mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PhraseMode {
    /// 4-bar cycle: A, A, A, B (with a snare/clap fill at the end of bar 4).
    RotateAAAB,
    /// Stay locked on phrase A.
    HoldA,
    /// Stay locked on phrase B.
    HoldB,
}

/// Lead voice control mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LeadMode {
    /// Sequencer plays the generated lead melody (incoming MIDI can still layer on top).
    LeadAuto,
    /// Generated lead is muted; incoming `SympEvent::NoteOn`/`NoteOff` plays the 6-voice lead synth.
    LeadYours,
}

/// Full real-time parameter set for `SympBandEngine`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BandParams {
    pub seed: u16,
    pub style: BandStyle,
    pub bpm: f32,
    /// Root pitch class `0..=11` (`0 = C`, `9 = A`).
    pub key_root: u8,
    pub phrase_mode: PhraseMode,
    pub lead_mode: LeadMode,
    pub playing: bool,
    pub lead_level: f32,
    pub bass_level: f32,
    pub chord_level: f32,
    pub drum_level: f32,
    pub delay_mix: f32,
    pub delay_feedback: f32,
    pub reverb_mix: f32,
    pub reverb_decay: f32,
    pub master_gain: f32,
}

impl Default for BandParams {
    fn default() -> Self {
        Self {
            seed: 0x2A57,
            style: BandStyle::Phonk,
            bpm: BandStyle::Phonk.default_bpm(),
            key_root: 9, // A
            phrase_mode: PhraseMode::RotateAAAB,
            lead_mode: LeadMode::LeadAuto,
            playing: true,
            lead_level: 10.0 / 16.0,
            bass_level: 12.0 / 16.0,
            chord_level: 9.0 / 16.0,
            drum_level: 12.0 / 16.0,
            delay_mix: 0.18,
            delay_feedback: 0.35,
            reverb_mix: 0.28,
            reverb_decay: 0.65,
            master_gain: 0.85,
        }
    }
}

/// Named factory preset for SYMP Band.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SympBandPreset {
    pub name: &'static str,
    pub params: BandParams,
    /// Delay subdivision in beats (e.g., `0.5` = 1/8, `0.75` = dotted 1/8).
    pub delay_beats: f32,
    /// Reverb high-frequency damping (`0.0..=1.0`).
    pub reverb_damp: f32,
    /// Optional lo-fi bit/rate crush amount (`0..=100`) applied to lead.
    pub lead_crush: u8,
}

impl SympBandPreset {
    pub fn phonk_tape() -> Self {
        Self {
            name: "Phonk Tape",
            params: BandParams {
                seed: 0x2A57,
                style: BandStyle::Phonk,
                bpm: 70.0,
                key_root: 9, // A
                delay_mix: 0.16,
                delay_feedback: 0.34,
                reverb_mix: 0.24,
                reverb_decay: 0.58,
                ..BandParams::default()
            },
            delay_beats: 0.5,
            reverb_damp: 0.48,
            lead_crush: 14,
        }
    }

    pub fn heavy_metal_riff() -> Self {
        Self {
            name: "Heavy Metal Riff",
            params: BandParams {
                seed: 0x6661,
                style: BandStyle::HeavyMetal,
                bpm: 168.0,
                key_root: 4, // E
                lead_level: 0.68,
                bass_level: 0.78,
                chord_level: 0.62,
                drum_level: 0.82,
                delay_mix: 0.10,
                delay_feedback: 0.22,
                reverb_mix: 0.16,
                reverb_decay: 0.38,
                ..BandParams::default()
            },
            delay_beats: 0.5,
            reverb_damp: 0.55,
            lead_crush: 0,
        }
    }

    pub fn goth_postpunk() -> Self {
        Self {
            name: "Goth Post-Punk",
            params: BandParams {
                seed: 0x1983,
                style: BandStyle::Goth,
                bpm: 124.0,
                key_root: 9, // A
                lead_level: 0.65,
                bass_level: 0.78,
                chord_level: 0.62,
                drum_level: 0.74,
                delay_mix: 0.26,
                delay_feedback: 0.42,
                reverb_mix: 0.38,
                reverb_decay: 0.76,
                ..BandParams::default()
            },
            delay_beats: 0.75,
            reverb_damp: 0.38,
            lead_crush: 0,
        }
    }

    pub fn vaporwave_plaza() -> Self {
        Self {
            name: "Vaporwave Plaza",
            params: BandParams {
                seed: 0x1995,
                style: BandStyle::Vaporwave,
                bpm: 68.0,
                key_root: 5, // F
                lead_level: 0.62,
                bass_level: 0.72,
                chord_level: 0.68,
                drum_level: 0.66,
                delay_mix: 0.30,
                delay_feedback: 0.48,
                reverb_mix: 0.45,
                reverb_decay: 0.84,
                ..BandParams::default()
            },
            delay_beats: 0.75,
            reverb_damp: 0.52,
            lead_crush: 8,
        }
    }

    pub fn dream_pop_haze() -> Self {
        Self {
            name: "Dream Pop Haze",
            params: BandParams {
                seed: 0x4D50,
                style: BandStyle::DreamPop,
                bpm: 104.0,
                key_root: 2, // D
                lead_level: 0.64,
                bass_level: 0.70,
                chord_level: 0.70,
                drum_level: 0.68,
                delay_mix: 0.28,
                delay_feedback: 0.44,
                reverb_mix: 0.42,
                reverb_decay: 0.82,
                ..BandParams::default()
            },
            delay_beats: 0.5,
            reverb_damp: 0.32,
            lead_crush: 0,
        }
    }

    pub fn hyper_pop_glitch() -> Self {
        Self {
            name: "Hyper Pop Glitch",
            params: BandParams {
                seed: 0xFF09,
                style: BandStyle::HyperPop,
                bpm: 158.0,
                key_root: 1, // C#
                lead_level: 0.70,
                bass_level: 0.76,
                chord_level: 0.60,
                drum_level: 0.80,
                delay_mix: 0.22,
                delay_feedback: 0.36,
                reverb_mix: 0.22,
                reverb_decay: 0.52,
                ..BandParams::default()
            },
            delay_beats: 0.25,
            reverb_damp: 0.25,
            lead_crush: 20,
        }
    }

    pub fn schranz_warehouse() -> Self {
        Self {
            name: "Schranz Warehouse",
            params: BandParams {
                seed: 0x9090,
                style: BandStyle::Schranz,
                bpm: 138.0,
                key_root: 6, // F#
                lead_level: 0.64,
                bass_level: 0.80,
                chord_level: 0.56,
                drum_level: 0.86,
                delay_mix: 0.18,
                delay_feedback: 0.38,
                reverb_mix: 0.30,
                reverb_decay: 0.72,
                ..BandParams::default()
            },
            delay_beats: 0.375,
            reverb_damp: 0.42,
            lead_crush: 10,
        }
    }

    pub fn reggae_dub() -> Self {
        Self {
            name: "Reggae Dub",
            params: BandParams {
                seed: 0x0420,
                style: BandStyle::Reggae,
                bpm: 78.0,
                key_root: 7, // G
                lead_level: 0.62,
                bass_level: 0.82,
                chord_level: 0.64,
                drum_level: 0.72,
                delay_mix: 0.38,
                delay_feedback: 0.62,
                reverb_mix: 0.34,
                reverb_decay: 0.74,
                ..BandParams::default()
            },
            delay_beats: 0.75,
            reverb_damp: 0.45,
            lead_crush: 0,
        }
    }

    pub fn all() -> [SympBandPreset; 8] {
        [
            Self::phonk_tape(),
            Self::heavy_metal_riff(),
            Self::goth_postpunk(),
            Self::vaporwave_plaza(),
            Self::dream_pop_haze(),
            Self::hyper_pop_glitch(),
            Self::schranz_warehouse(),
            Self::reggae_dub(),
        ]
    }
}

/// Dry pre-FX, pre-master stem output buffers (`drums`, `bass`, `chords`, `lead`).
pub struct BandStems<'a> {
    pub drums: &'a mut [f32],
    pub bass: &'a mut [f32],
    pub chords: &'a mut [f32],
    pub lead: &'a mut [f32],
}

/// MIDI event kind emitted by `SympBandEngine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BandMidiKind {
    NoteOn,
    NoteOff,
}

/// 4-channel MIDI event emitted by the sequencer for driving a DAW or other SYMP instruments.
///
/// Channel convention (1-based):
/// - `1` = Lead
/// - `2` = Bass
/// - `3` = Chords
/// - `10` = Drums (General MIDI drum map)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BandMidiEvent {
    pub sample_offset: u32,
    pub channel: u8,
    pub kind: BandMidiKind,
    pub note: u8,
    pub velocity: u8,
}

pub const MIDI_CH_LEAD: u8 = 1;
pub const MIDI_CH_BASS: u8 = 2;
pub const MIDI_CH_CHORDS: u8 = 3;
pub const MIDI_CH_DRUMS: u8 = 10;

// ---------------------------------------------------------------------------
// 19-Wave Harmonic-Recipe Mip-Mapped Wavetable Bank
// ---------------------------------------------------------------------------

const NWAVE: usize = 19;
const WT_MIPS: usize = 8;
const WT_TOTAL: usize = 1020;
const WT_LEN: [usize; WT_MIPS] = [512, 256, 128, 64, 32, 16, 8, 4];
const WT_OFF: [usize; WT_MIPS] = [0, 512, 768, 896, 960, 992, 1008, 1016];

const WV_SINE: u8 = 0;
const WV_TRI: u8 = 1;
const WV_SAW: u8 = 2;
const WV_SQUARE: u8 = 3;
const WV_PULSE25: u8 = 4;
const WV_PULSE12: u8 = 5;
const WV_SUBGROWL: u8 = 6;
const WV_REZ: u8 = 7;
const WV_BUZZ: u8 = 8;
const WV_BRASS: u8 = 9;
const WV_HOLLOW: u8 = 10;
const WV_ORGAN: u8 = 11;
const WV_STRINGS: u8 = 12;
const WV_VOX: u8 = 13;
const WV_GLASS: u8 = 14;
const WV_BELL: u8 = 15;
const WV_METAL: u8 = 16;
const WV_SYNCSAW: u8 = 17;
const WV_FOLD: u8 = 18;

#[derive(Clone, Copy)]
struct WCoef {
    h: u16,
    a: f32,
    b: f32,
}

const WC_SYNCSAW: &[WCoef] = &[
    WCoef { h: 1, a: -0.01814, b: 0.21023 }, WCoef { h: 2, a: -0.07966, b: 0.39219 },
    WCoef { h: 3, a: 0.17277, b: -0.37292 }, WCoef { h: 4, a: 0.08204, b: -0.03524 },
    WCoef { h: 5, a: 0.26130, b: 0.16430 }, WCoef { h: 6, a: -0.05366, b: -0.02871 },
    WCoef { h: 7, a: -0.04548, b: 0.02486 }, WCoef { h: 8, a: 0.16358, b: -0.10213 },
    WCoef { h: 9, a: 0.03624, b: 0.01658 }, WCoef { h: 10, a: 0.05163, b: 0.11205 },
    WCoef { h: 11, a: -0.01454, b: -0.07128 }, WCoef { h: 12, a: -0.00115, b: -0.01708 },
    WCoef { h: 13, a: 0.12732, b: 0.00044 }, WCoef { h: 14, a: -0.00161, b: 0.01540 },
    WCoef { h: 15, a: -0.01058, b: 0.05231 }, WCoef { h: 16, a: 0.03252, b: -0.06981 },
    WCoef { h: 17, a: 0.01941, b: -0.00781 }, WCoef { h: 18, a: 0.07246, b: 0.04589 },
    WCoef { h: 19, a: -0.01714, b: -0.00897 }, WCoef { h: 20, a: -0.01574, b: 0.00879 },
    WCoef { h: 21, a: 0.06242, b: -0.03870 }, WCoef { h: 22, a: 0.01474, b: 0.00716 },
    WCoef { h: 23, a: 0.02236, b: 0.04880 }, WCoef { h: 24, a: -0.00669, b: -0.03266 },
    WCoef { h: 25, a: -0.00038, b: -0.00798 }, WCoef { h: 26, a: 0.06366, b: 0.00044 },
    WCoef { h: 27, a: -0.00100, b: 0.00818 }, WCoef { h: 28, a: -0.00565, b: 0.02804 },
    WCoef { h: 29, a: 0.01801, b: -0.03846 }, WCoef { h: 30, a: 0.01106, b: -0.00415 },
    WCoef { h: 31, a: 0.04201, b: 0.02679 }, WCoef { h: 32, a: -0.01029, b: -0.00527 },
    WCoef { h: 33, a: -0.00943, b: 0.00538 }, WCoef { h: 34, a: 0.03861, b: -0.02377 },
    WCoef { h: 35, a: 0.00921, b: 0.00473 }, WCoef { h: 36, a: 0.01423, b: 0.03123 },
    WCoef { h: 37, a: -0.00436, b: -0.02118 }, WCoef { h: 38, a: -0.00014, b: -0.00511 },
    WCoef { h: 39, a: 0.04244, b: 0.00044 }, WCoef { h: 40, a: -0.00079, b: 0.00565 },
    WCoef { h: 41, a: -0.00384, b: 0.01916 }, WCoef { h: 42, a: 0.01248, b: -0.02651 },
    WCoef { h: 43, a: 0.00776, b: -0.00270 }, WCoef { h: 44, a: 0.02955, b: 0.01898 },
    WCoef { h: 45, a: -0.00740, b: -0.00371 }, WCoef { h: 46, a: -0.00669, b: 0.00390 },
    WCoef { h: 47, a: 0.02798, b: -0.01710 }, WCoef { h: 48, a: 0.00667, b: 0.00362 },
    WCoef { h: 49, a: 0.01041, b: 0.02298 }, WCoef { h: 50, a: -0.00324, b: -0.01567 },
    WCoef { h: 52, a: 0.03183, b: 0.00044 }, WCoef { h: 53, a: -0.00068, b: 0.00437 },
    WCoef { h: 54, a: -0.00291, b: 0.01455 }, WCoef { h: 55, a: 0.00957, b: -0.02022 },
    WCoef { h: 56, a: 0.00599, b: -0.00193 }, WCoef { h: 57, a: 0.02277, b: 0.01473 },
    WCoef { h: 58, a: -0.00581, b: -0.00285 }, WCoef { h: 59, a: -0.00515, b: 0.00307 },
    WCoef { h: 60, a: 0.02195, b: -0.01332 }, WCoef { h: 61, a: 0.00521, b: 0.00299 },
    WCoef { h: 62, a: 0.00820, b: 0.01819 }, WCoef { h: 63, a: -0.00258, b: -0.01243 },
    WCoef { h: 65, a: 0.02546, b: 0.00044 }, WCoef { h: 67, a: -0.00234, b: 0.01173 },
    WCoef { h: 68, a: 0.00777, b: -0.01633 }, WCoef { h: 69, a: 0.00489, b: -0.00144 },
    WCoef { h: 70, a: 0.01851, b: 0.01206 }, WCoef { h: 71, a: -0.00480, b: -0.00230 },
    WCoef { h: 72, a: -0.00418, b: 0.00254 }, WCoef { h: 73, a: 0.01807, b: -0.01089 },
    WCoef { h: 74, a: 0.00427, b: 0.00257 }, WCoef { h: 75, a: 0.00675, b: 0.01506 },
    WCoef { h: 76, a: -0.00215, b: -0.01030 }, WCoef { h: 78, a: 0.02122, b: 0.00044 },
    WCoef { h: 80, a: -0.00195, b: 0.00983 }, WCoef { h: 81, a: 0.00654, b: -0.01369 },
    WCoef { h: 82, a: 0.00413, b: -0.00111 }, WCoef { h: 83, a: 0.01558, b: 0.01022 },
    WCoef { h: 84, a: -0.00410, b: -0.00193 }, WCoef { h: 86, a: 0.01536, b: -0.00919 },
    WCoef { h: 88, a: 0.00573, b: 0.01286 }, WCoef { h: 89, a: -0.00185, b: -0.00879 },
    WCoef { h: 91, a: 0.01819, b: 0.00044 }, WCoef { h: 93, a: -0.00167, b: 0.00846 },
    WCoef { h: 94, a: 0.00566, b: -0.01178 }, WCoef { h: 96, a: 0.01345, b: 0.00888 },
    WCoef { h: 99, a: 0.01337, b: -0.00794 }, WCoef { h: 101, a: 0.00497, b: 0.01122 },
    WCoef { h: 102, a: -0.00162, b: -0.00767 }, WCoef { h: 104, a: 0.01591, b: 0.00044 },
    WCoef { h: 106, a: -0.00146, b: 0.00743 }, WCoef { h: 107, a: 0.00499, b: -0.01033 },
    WCoef { h: 109, a: 0.01183, b: 0.00787 }, WCoef { h: 112, a: 0.01183, b: -0.00698 },
    WCoef { h: 114, a: 0.00438, b: 0.00996 }, WCoef { h: 115, a: -0.00144, b: -0.00680 },
    WCoef { h: 117, a: 0.01415, b: 0.00044 }, WCoef { h: 119, a: -0.00130, b: 0.00662 },
    WCoef { h: 120, a: 0.00446, b: -0.00920 }, WCoef { h: 122, a: 0.01055, b: 0.00707 },
    WCoef { h: 125, a: 0.01062, b: -0.00622 }, WCoef { h: 127, a: 0.00392, b: 0.00895 },
    WCoef { h: 128, a: -0.00130, b: -0.00611 }, WCoef { h: 130, a: 0.01273, b: 0.00044 },
    WCoef { h: 132, a: -0.00117, b: 0.00597 }, WCoef { h: 133, a: 0.00404, b: -0.00829 },
    WCoef { h: 135, a: 0.00952, b: 0.00642 }, WCoef { h: 138, a: 0.00963, b: -0.00560 },
    WCoef { h: 140, a: 0.00354, b: 0.00814 }, WCoef { h: 141, a: -0.00119, b: -0.00555 },
    WCoef { h: 143, a: 0.01157, b: 0.00044 }, WCoef { h: 145, a: -0.00106, b: 0.00544 },
    WCoef { h: 146, a: 0.00369, b: -0.00754 }, WCoef { h: 148, a: 0.00867, b: 0.00589 },
    WCoef { h: 151, a: 0.00882, b: -0.00509 }, WCoef { h: 153, a: 0.00322, b: 0.00746 },
    WCoef { h: 154, a: -0.00110, b: -0.00508 }, WCoef { h: 156, a: 0.01061, b: 0.00044 },
    WCoef { h: 158, a: -0.00097, b: 0.00500 }, WCoef { h: 159, a: 0.00340, b: -0.00691 },
    WCoef { h: 161, a: 0.00795, b: 0.00544 }, WCoef { h: 164, a: 0.00813, b: -0.00466 },
    WCoef { h: 166, a: 0.00296, b: 0.00689 }, WCoef { h: 167, a: -0.00102, b: -0.00468 },
    WCoef { h: 169, a: 0.00979, b: 0.00044 }, WCoef { h: 171, a: -0.00090, b: 0.00462 },
    WCoef { h: 172, a: 0.00316, b: -0.00638 }, WCoef { h: 174, a: 0.00734, b: 0.00506 },
    WCoef { h: 177, a: 0.00755, b: -0.00429 }, WCoef { h: 179, a: 0.00273, b: 0.00640 },
    WCoef { h: 180, a: -0.00095, b: -0.00434 }, WCoef { h: 182, a: 0.00909, b: 0.00044 },
    WCoef { h: 184, a: -0.00083, b: 0.00430 }, WCoef { h: 185, a: 0.00294, b: -0.00592 },
    WCoef { h: 187, a: 0.00682, b: 0.00473 }, WCoef { h: 190, a: 0.00704, b: -0.00398 },
    WCoef { h: 192, a: 0.00253, b: 0.00597 }, WCoef { h: 193, a: -0.00089, b: -0.00405 },
    WCoef { h: 195, a: 0.00849, b: 0.00044 }, WCoef { h: 197, a: -0.00078, b: 0.00402 },
    WCoef { h: 198, a: 0.00276, b: -0.00553 }, WCoef { h: 200, a: 0.00637, b: 0.00445 },
    WCoef { h: 203, a: 0.00660, b: -0.00370 }, WCoef { h: 205, a: 0.00236, b: 0.00561 },
    WCoef { h: 208, a: 0.00795, b: 0.00044 }, WCoef { h: 211, a: 0.00260, b: -0.00518 },
    WCoef { h: 213, a: 0.00597, b: 0.00420 }, WCoef { h: 216, a: 0.00621, b: -0.00346 },
    WCoef { h: 218, a: 0.00221, b: 0.00528 }, WCoef { h: 221, a: 0.00749, b: 0.00044 },
    WCoef { h: 224, a: 0.00245, b: -0.00487 }, WCoef { h: 226, a: 0.00561, b: 0.00398 },
    WCoef { h: 229, a: 0.00587, b: -0.00324 }, WCoef { h: 231, a: 0.00208, b: 0.00499 },
    WCoef { h: 234, a: 0.00707, b: 0.00044 }, WCoef { h: 237, a: 0.00233, b: -0.00460 },
    WCoef { h: 239, a: 0.00530, b: 0.00378 }, WCoef { h: 242, a: 0.00556, b: -0.00305 },
    WCoef { h: 244, a: 0.00196, b: 0.00473 }, WCoef { h: 247, a: 0.00670, b: 0.00044 },
    WCoef { h: 250, a: 0.00221, b: -0.00435 }, WCoef { h: 252, a: 0.00502, b: 0.00360 },
    WCoef { h: 255, a: 0.00529, b: -0.00288 },
];

const WC_FOLD: &[WCoef] = &[
    WCoef { h: 1, a: 0.35845, b: 0.0 },
    WCoef { h: 3, a: 0.74678, b: 0.0 },
    WCoef { h: 5, a: 0.14357, b: 0.0 },
    WCoef { h: 7, a: 0.01126, b: 0.0 },
];

fn wave_harm(w: u8, h: usize) -> f32 {
    let fh = h as f32;
    match w {
        WV_SINE => if h == 1 { 1.0 } else { 0.0 },
        WV_TRI => {
            if h & 1 != 0 {
                let g = 1.0 / (fh * fh);
                if ((h - 1) / 2) & 1 != 0 { -g } else { g }
            } else {
                0.0
            }
        }
        WV_SAW => 1.0 / fh,
        WV_SQUARE => if h & 1 != 0 { 1.0 / fh } else { 0.0 },
        WV_PULSE25 => (0.25 * fh * 0.5 * TAU).sin() / fh,
        WV_PULSE12 => (0.125 * fh * 0.5 * TAU).sin() / fh,
        WV_SUBGROWL => match h {
            1 => 1.0,
            2 => 0.28,
            3 => 0.14,
            5 => 0.05,
            _ => 0.0,
        },
        WV_REZ => {
            let d = (fh - 16.0) * 0.5;
            1.0 / fh + 0.9 * (-d * d).exp()
        }
        WV_BUZZ => {
            let mut g = 1.0 / fh;
            if (7..=24).contains(&h) {
                g *= 1.9;
            }
            g
        }
        WV_BRASS => {
            let d = (fh - 9.0) / 2.5;
            let mut g = 1.0 / fh;
            if (2..=6).contains(&h) {
                g *= 1.75;
            }
            g + 0.25 * (-d * d).exp()
        }
        WV_HOLLOW => {
            if h & 1 != 0 {
                let mut g = 1.0 / fh;
                if (5..=11).contains(&h) {
                    g *= 0.25;
                }
                g
            } else {
                0.0
            }
        }
        WV_ORGAN => match h {
            1 => 0.9,
            2 => 1.0,
            3 => 0.45,
            4 => 0.55,
            6 => 0.30,
            8 => 0.25,
            12 => 0.12,
            _ => 0.0,
        },
        WV_STRINGS => {
            let mut g = (1.0 / fh) * (-fh / 22.0).exp();
            if h % 7 == 0 {
                g *= 0.4;
            }
            g
        }
        WV_VOX => {
            let d1 = (fh - 1.0) / 1.2;
            let d2 = (fh - 7.0) / 1.6;
            let d3 = (fh - 15.0) / 2.2;
            (1.0 / fh) * 0.2 + (-d1 * d1).exp() + 0.9 * (-d2 * d2).exp() + 0.55 * (-d3 * d3).exp()
        }
        WV_GLASS => match h {
            1 => 0.5,
            4 => 1.0,
            7 => 0.7,
            11 => 0.5,
            18 => 0.35,
            27 => 0.22,
            36 => 0.12,
            _ => 0.0,
        },
        WV_BELL => match h {
            1 => 1.0,
            3 => 0.6,
            5 => 0.42,
            8 => 0.30,
            13 => 0.18,
            19 => 0.10,
            _ => 0.0,
        },
        WV_METAL => match h {
            1 => 0.7,
            6 => 1.0,
            10 => 0.75,
            17 => 0.55,
            23 => 0.40,
            31 => 0.30,
            41 => 0.20,
            _ => 0.0,
        },
        _ => 0.0,
    }
}

struct WavetableBank {
    data: [[f32; WT_TOTAL]; NWAVE],
}

impl WavetableBank {
    fn build() -> Box<Self> {
        let mut bank = Box::new(Self {
            data: [[0.0; WT_TOTAL]; NWAVE],
        });
        for w in 0..NWAVE {
            let wc: Option<&[WCoef]> = if w as u8 == WV_SYNCSAW {
                Some(WC_SYNCSAW)
            } else if w as u8 == WV_FOLD {
                Some(WC_FOLD)
            } else {
                None
            };
            for m in 0..WT_MIPS {
                let len = WT_LEN[m];
                let off = WT_OFF[m];
                let nh = len / 2 - 1;
                let t = &mut bank.data[w][off..off + len];
                t.fill(0.0);
                if let Some(coefs) = wc {
                    for c in coefs {
                        let hh = c.h as usize;
                        if hh > nh {
                            break;
                        }
                        for (i, slot) in t.iter_mut().enumerate() {
                            let ph = ((hh * i) & (len - 1)) as f32 / len as f32;
                            let rad = ph * TAU;
                            *slot += c.a * rad.sin() + c.b * rad.cos();
                        }
                    }
                } else {
                    for h in 1..=nh {
                        let a = wave_harm(w as u8, h);
                        if a.abs() < 0.0005 {
                            continue;
                        }
                        for (i, slot) in t.iter_mut().enumerate() {
                            let ph = ((h * i) & (len - 1)) as f32 / len as f32;
                            *slot += a * (ph * TAU).sin();
                        }
                    }
                }
                let mut peak = 0.0_f32;
                for &v in t.iter() {
                    peak = peak.max(v.abs());
                }
                let inv = if peak > 0.0001 { 1.0 / peak } else { 0.0 };
                for slot in t.iter_mut() {
                    *slot *= inv;
                }
            }
        }
        bank
    }

    #[inline]
    fn read(&self, w: usize, m: usize, ph: f32) -> f32 {
        let len = WT_LEN[m];
        let off = WT_OFF[m];
        let t = &self.data[w % NWAVE][off..off + len];
        let x = ph * len as f32;
        let i = x as usize;
        let fr = x - i as f32;
        let mask = len - 1;
        let i0 = i & mask;
        let i1 = (i + 1) & mask;
        t[i0] + (t[i1] - t[i0]) * fr
    }

    #[inline]
    fn mip(inc: f32) -> usize {
        for (m, &len) in WT_LEN.iter().enumerate().take(WT_MIPS - 1) {
            if len as f32 * inc <= 1.0 {
                return m;
            }
        }
        WT_MIPS - 1
    }
}

static WT_BANK: OnceCell<Box<WavetableBank>> = OnceCell::new();

#[inline]
fn wt_bank() -> &'static WavetableBank {
    WT_BANK.get_or_init(WavetableBank::build)
}

// ---------------------------------------------------------------------------
// Synth Patch, ADSR, Crusher & Voices
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct Patch {
    wa: u8,
    wb: u8,
    semi_b: i8,
    fine_b: i8,
    lvl_a: u8,
    lvl_b: u8,
    ftype: u8, // 0 LP, 1 BP, 2 HP
    cutoff: u8,
    reso: u8,
    fenv: i8,
    fa: u8,
    fd: u8,
    fs: u8,
    fr: u8,
    aa: u8,
    ad: u8,
    asus: u8,
    ar: u8,
    lfo_dest: u8, // 0 off, 1 pitch, 2 filter, 3 amp
    lfo_rate: u8,
    lfo_depth: u8,
    glide: u8,
    drive: u8,
    noise: u8,
    vel_amp: u8,
    crush: u8,
}

#[derive(Debug, Clone, Copy)]
struct Adsr {
    stage: u8, // 0 off, 1 attack, 2 decay, 3 sustain, 4 release
    v: f32,
    a: f32,
    d: f32,
    s: f32,
    r: f32,
}

impl Adsr {
    const fn new() -> Self {
        Self {
            stage: 0,
            v: 0.0,
            a: 1.0,
            d: 1.0,
            s: 1.0,
            r: 1.0,
        }
    }

    #[inline]
    fn secs_from(p: u8) -> f32 {
        0.002 * (p as f32 * 0.0724).exp()
    }

    #[inline]
    fn rate_from(p: u8, dt: f32) -> f32 {
        1.0 - (-dt / Self::secs_from(p)).exp()
    }

    fn set(&mut self, a: u8, d: u8, su: u8, r: u8, dt: f32) {
        self.a = Self::rate_from(a, dt);
        self.d = Self::rate_from(d, dt);
        self.r = Self::rate_from(r, dt);
        self.s = su as f32 / 100.0;
    }

    #[inline]
    fn gate(&mut self, on: bool) {
        self.stage = if on { 1 } else { 4 };
    }

    fn reset(&mut self) {
        self.stage = 0;
        self.v = 0.0;
    }

    #[inline]
    fn run(&mut self) -> f32 {
        match self.stage {
            1 => {
                self.v += (1.08 - self.v) * self.a;
                if self.v >= 1.0 {
                    self.v = 1.0;
                    self.stage = 2;
                }
            }
            2 => {
                self.v += (self.s - self.v) * self.d;
                if (self.v - self.s).abs() < 0.001 {
                    self.v = self.s;
                    self.stage = 3;
                }
            }
            3 => {
                self.v = self.s;
            }
            4 => {
                self.v -= self.v * self.r;
                if self.v < 0.0004 {
                    self.v = 0.0;
                    self.stage = 0;
                }
            }
            _ => {
                self.v = 0.0;
            }
        }
        self.v
    }
}

#[derive(Debug, Clone, Copy)]
struct CrushState {
    hold: f32,
    q: f32,
    iq: f32,
    cnt: u16,
    step: u16,
    amt: u8,
    sr_scale: u16,
}

impl CrushState {
    fn new(sample_rate: f32) -> Self {
        Self {
            hold: 0.0,
            q: 1.0,
            iq: 1.0,
            cnt: 0,
            step: 1,
            amt: 0,
            sr_scale: ((sample_rate / 44_100.0).round() as u16).max(1),
        }
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sr_scale = ((sample_rate / 44_100.0).round() as u16).max(1);
        self.amt = 0; // force recompute on next run
    }

    fn reset(&mut self) {
        self.hold = 0.0;
        self.cnt = 0;
    }

    #[inline]
    fn run(&mut self, x: f32, amt: u8) -> f32 {
        if amt == 0 {
            return x;
        }
        if amt != self.amt {
            self.amt = amt;
            let base_step = 1u16 + (amt as u16) / 12;
            self.step = base_step.saturating_mul(self.sr_scale);
            self.iq = 1.0 + amt as f32 * 0.6;
            self.q = 1.0 / self.iq;
        }
        self.cnt = self.cnt.wrapping_add(1);
        if self.cnt >= self.step {
            self.cnt = 0;
            self.hold = self.q * (x * self.iq + 0.5).floor();
        }
        self.hold
    }
}

#[derive(Debug, Clone, Copy)]
struct SynthVoice {
    pha: f32,
    phb: f32,
    inc_cur: f32,
    inc_tgt: f32,
    ratio_b: f32,
    glide_k: f32,
    wa: usize,
    wb: usize,
    ma: usize,
    mb: usize,
    lva: f32,
    lvb: f32,
    vel: f32,
    drive: f32,
    noise_amt: f32,
    amp: Adsr,
    flt: Adsr,
    svf: CytomicSvf,
    shaper: Adaa1Tanh,
    lfo_ph: f32,
    lfo_inc: f32,
    lfo_depth: f32,
    lfo_s: f32,
    lfo_dest: u8,
    ftype: u8,
    cut_base: f32,
    fenv_amt: f32,
    q: f32,
    tick: u32,
}

impl SynthVoice {
    const fn new() -> Self {
        Self {
            pha: 0.0,
            phb: 0.0,
            inc_cur: 0.0,
            inc_tgt: 0.0,
            ratio_b: 1.0,
            glide_k: 1.0,
            wa: 0,
            wb: 0,
            ma: 0,
            mb: 0,
            lva: 0.8,
            lvb: 0.0,
            vel: 1.0,
            drive: 1.0,
            noise_amt: 0.0,
            amp: Adsr::new(),
            flt: Adsr::new(),
            svf: CytomicSvf::new(),
            shaper: Adaa1Tanh::new(),
            lfo_ph: 0.0,
            lfo_inc: 0.0,
            lfo_depth: 0.0,
            lfo_s: 0.0,
            lfo_dest: 0,
            ftype: 0,
            cut_base: 0.5,
            fenv_amt: 0.0,
            q: 0.707,
            tick: 0,
        }
    }

    fn reset(&mut self) {
        self.pha = 0.0;
        self.phb = 0.0;
        self.inc_cur = 0.0;
        self.inc_tgt = 0.0;
        self.amp.reset();
        self.flt.reset();
        self.svf.clear();
        self.shaper.clear();
        self.lfo_ph = 0.0;
        self.lfo_s = 0.0;
        self.tick = 0;
    }

    fn apply_patch(&mut self, p: &Patch, dt: f32) {
        self.wa = p.wa as usize;
        self.wb = p.wb as usize;
        self.lva = p.lvl_a as f32 / 100.0;
        self.lvb = p.lvl_b as f32 / 100.0;
        self.ratio_b = 2.0_f32.powf((p.semi_b as f32 + p.fine_b as f32 / 100.0) / 12.0);
        self.amp.set(p.aa, p.ad, p.asus, p.ar, dt);
        self.flt.set(p.fa, p.fd, p.fs, p.fr, dt);
        self.ftype = p.ftype;
        self.cut_base = p.cutoff as f32 / 100.0;
        self.fenv_amt = p.fenv as f32 / 100.0;
        self.q = 0.62 + p.reso as f32 * 0.085;
        self.drive = 1.0 + p.drive as f32 * 0.09;
        self.noise_amt = (p.noise as f32 / 100.0) * 0.25;
        self.lfo_dest = p.lfo_dest;
        self.lfo_inc = (0.05 + p.lfo_rate as f32 * 0.2) * dt;
        self.lfo_depth = p.lfo_depth as f32 / 100.0;
        self.lfo_s = 0.0;
        self.glide_k = if p.glide != 0 {
            1.0 - (-dt / (0.004 * p.glide as f32)).exp()
        } else {
            1.0
        };
        self.tick = 0;
    }

    fn note_on(&mut self, p: &Patch, note: i32, vel: u8, dt: f32) {
        let ia = 440.0 * 2.0_f32.powf((note - 69) as f32 / 12.0) * dt;
        self.inc_tgt = ia;
        if self.amp.stage == 0 {
            self.inc_cur = ia;
        }
        self.ma = WavetableBank::mip(ia);
        self.mb = WavetableBank::mip(ia * self.ratio_b);
        let va = p.vel_amp as f32 / 100.0;
        self.vel = 1.0 - va + va * (vel as f32 / 127.0);
        self.amp.gate(true);
        self.flt.gate(true);
    }

    #[inline]
    fn run(&mut self, bank: &WavetableBank, rng: &mut DetRng, pitch_mul: f32, sample_rate: f32) -> f32 {
        if self.amp.stage == 0 {
            return 0.0;
        }
        let mut lfo = 0.0_f32;
        if self.lfo_dest != 0 {
            self.lfo_ph += self.lfo_inc;
            if self.lfo_ph >= 1.0 {
                self.lfo_ph -= 1.0;
            }
            self.lfo_s = (self.lfo_ph * TAU).sin();
            lfo = self.lfo_s * self.lfo_depth;
        }
        self.inc_cur += (self.inc_tgt - self.inc_cur) * self.glide_k;
        let mut ia = self.inc_cur * pitch_mul;
        let mut ib = ia * self.ratio_b;
        if self.lfo_dest == 1 {
            let m = 2.0_f32.powf(lfo * 0.17);
            ia *= m;
            ib *= m;
        }
        self.pha += ia;
        if self.pha >= 1.0 {
            self.pha -= self.pha.floor();
        }
        self.phb += ib;
        if self.phb >= 1.0 {
            self.phb -= self.phb.floor();
        }
        let mut ae = self.amp.run();
        let fe = self.flt.run();
        if ae <= 0.0002 {
            return 0.0;
        }
        let mut o = bank.read(self.wa, self.ma, self.pha) * self.lva
            + bank.read(self.wb, self.mb, self.phb) * self.lvb;
        if self.noise_amt > 0.0 {
            o += rng.next_bipolar() * self.noise_amt;
        }
        self.tick = self.tick.wrapping_add(1);
        let oct = (self.cut_base * 9.0
            + self.fenv_amt * fe * 6.0
            + if self.lfo_dest == 2 { lfo * 4.0 } else { 0.0 })
            .clamp(0.0, 9.1);
        let fc = 30.0 * 2.0_f32.powf(oct);
        let mode = match self.ftype {
            0 => SvfMode::Lp12,
            1 => SvfMode::Bp12,
            _ => SvfMode::Hp12,
        };
        o = self.svf.process(o, fc, self.q, mode, sample_rate);
        o = self.shaper.process(o * self.drive);
        if self.lfo_dest == 3 {
            ae *= 1.0 - self.lfo_depth * 0.5 * (1.0 - self.lfo_s);
        }
        o * ae * self.vel
    }
}

// ---------------------------------------------------------------------------
// Synthesized Drum Voices (Zero Samples!)
// ---------------------------------------------------------------------------

const NDVOICE: usize = 6;

const DR_KICK8: u8 = 0;
const DR_KICK9: u8 = 1;
const DR_KICKHARD: u8 = 2;
const DR_SNARE9: u8 = 3;
const DR_CLAP: u8 = 4;
const DR_SNAP: u8 = 5;
const DR_HATC: u8 = 6;
const DR_HATO: u8 = 7;
const DR_RIM: u8 = 8;
#[allow(dead_code)]
const DR_ZAP: u8 = 9;
#[allow(dead_code)]
const DR_IMPACT: u8 = 10;
#[allow(dead_code)]
const DR_CRASH: u8 = 11;
const DR_COWBELL: u8 = 12;
const DR_NUM: usize = 13;

#[derive(Clone, Copy)]
enum DrumType {
    Kick,
    Snare,
    Clap,
    Hat,
    Rim,
    Zap,
    Cym,
    Snap,
    Impact,
    Cowbell,
}

#[derive(Clone, Copy)]
struct DrumDef {
    kind: DrumType,
    a: f32,
    b: f32,
    c: f32,
    d: f32,
    e: f32,
    f: f32,
    trim: f32,
    gm_note: u8,
}

const DRUMS: [DrumDef; DR_NUM] = [
    // KICK: f0, f1, drop_s, amp_decay_s, drive, click
    DrumDef { kind: DrumType::Kick, a: 160.0, b: 46.0, c: 0.035, d: 0.30, e: 1.4, f: 0.10, trim: 0.95, gm_note: 36 },
    DrumDef { kind: DrumType::Kick, a: 300.0, b: 52.0, c: 0.020, d: 0.16, e: 3.2, f: 0.35, trim: 0.95, gm_note: 36 },
    DrumDef { kind: DrumType::Kick, a: 420.0, b: 48.0, c: 0.012, d: 0.11, e: 6.0, f: 0.55, trim: 0.95, gm_note: 36 },
    // SNARE: f1, f2, tone_decay, noise_decay, noise_mix
    DrumDef { kind: DrumType::Snare, a: 220.0, b: 390.0, c: 0.05, d: 0.20, e: 0.75, f: 0.0, trim: 0.70, gm_note: 38 },
    DrumDef { kind: DrumType::Clap, a: 0.0, b: 0.0, c: 0.0, d: 0.0, e: 0.0, f: 0.0, trim: 0.55, gm_note: 39 },
    DrumDef { kind: DrumType::Snap, a: 0.0, b: 0.0, c: 0.0, d: 0.0, e: 0.0, f: 0.0, trim: 0.60, gm_note: 39 },
    // HAT: decay_s
    DrumDef { kind: DrumType::Hat, a: 0.030, b: 0.0, c: 0.0, d: 0.0, e: 0.0, f: 0.0, trim: 0.55, gm_note: 42 },
    DrumDef { kind: DrumType::Hat, a: 0.190, b: 0.0, c: 0.0, d: 0.0, e: 0.0, f: 0.0, trim: 0.50, gm_note: 46 },
    DrumDef { kind: DrumType::Rim, a: 0.0, b: 0.0, c: 0.0, d: 0.0, e: 0.0, f: 0.0, trim: 0.60, gm_note: 37 },
    DrumDef { kind: DrumType::Zap, a: 0.0, b: 0.0, c: 0.0, d: 0.0, e: 0.0, f: 0.0, trim: 0.55, gm_note: 53 },
    DrumDef { kind: DrumType::Impact, a: 0.0, b: 0.0, c: 0.0, d: 0.0, e: 0.0, f: 0.0, trim: 0.70, gm_note: 41 },
    // CYM: decay_s, noise_amt
    DrumDef { kind: DrumType::Cym, a: 0.9, b: 0.5, c: 0.0, d: 0.0, e: 0.0, f: 0.0, trim: 0.45, gm_note: 49 },
    // COWBELL (classic 808 540 Hz + 800 Hz metallic bandpass for Phonk!)
    DrumDef { kind: DrumType::Cowbell, a: 540.0, b: 800.0, c: 0.015, d: 0.16, e: 0.0, f: 0.0, trim: 0.50, gm_note: 56 },
];

const HAT_F: [f32; 6] = [2637.0, 3830.0, 4370.0, 5310.0, 6420.0, 8100.0];
const CYM_F: [f32; 8] = [1930.0, 2450.0, 3170.0, 3990.0, 5230.0, 6710.0, 8420.0, 10370.0];

#[derive(Debug, Clone, Copy)]
struct DrumVoice {
    busy: bool,
    id: u8,
    t: f32,
    env: f32,
    env2: f32,
    f: f32,
    fk: f32,
    lvl: f32,
    norm: f32,
    k1: f32,
    k2: f32,
    ph: [f32; 8],
    lp: f32,
    hp: f32,
    bp1: f32,
    bp2: f32,
    cb: f32,
    ct: f32,
    cn: u8,
    ctail: bool,
}

impl DrumVoice {
    const fn new() -> Self {
        Self {
            busy: false,
            id: 0,
            t: 0.0,
            env: 0.0,
            env2: 0.0,
            f: 0.0,
            fk: 0.0,
            lvl: 0.0,
            norm: 1.0,
            k1: 1.0,
            k2: 1.0,
            ph: [0.0; 8],
            lp: 0.0,
            hp: 0.0,
            bp1: 0.0,
            bp2: 0.0,
            cb: 0.0,
            ct: 0.0,
            cn: 0,
            ctail: false,
        }
    }

    #[inline]
    fn decay_k(secs: f32, dt: f32) -> f32 {
        (-dt / secs.max(0.0001)).exp()
    }

    fn trigger(&mut self, id: u8, lvl: f32, dt: f32) {
        let d = &DRUMS[id as usize];
        self.ph = [0.0; 8];
        self.busy = true;
        self.id = id;
        self.t = 0.0;
        self.env = 1.0;
        self.env2 = 1.0;
        self.lp = 0.0;
        self.hp = 0.0;
        self.bp1 = 0.0;
        self.bp2 = 0.0;
        self.lvl = lvl * d.trim;
        self.norm = 1.0;
        self.cb = 0.0;
        self.ct = 0.0;
        self.cn = 0;
        self.ctail = false;
        self.k1 = 1.0;
        self.k2 = 1.0;
        self.f = 0.0;
        self.fk = 0.0;

        match d.kind {
            DrumType::Kick => {
                self.f = d.a;
                self.fk = 1.0 - Self::decay_k(d.c, dt);
                self.k1 = Self::decay_k(d.d, dt);
                self.k2 = Self::decay_k(0.004, dt);
                self.norm = 1.0 / d.e.tanh().max(1e-4);
            }
            DrumType::Snare => {
                self.k1 = Self::decay_k(d.c, dt);
                self.k2 = Self::decay_k(d.d, dt);
            }
            DrumType::Clap => {
                self.k1 = Self::decay_k(0.006, dt);
                self.k2 = Self::decay_k(0.09, dt);
            }
            DrumType::Hat | DrumType::Cym => {
                self.k1 = Self::decay_k(d.a, dt);
            }
            DrumType::Rim => {
                self.k1 = Self::decay_k(0.012, dt);
                self.k2 = Self::decay_k(0.002, dt);
            }
            DrumType::Zap => {
                self.f = 3860.0;
                self.fk = 1.0 - Self::decay_k(0.03, dt);
                self.k1 = Self::decay_k(0.12, dt);
            }
            DrumType::Snap => {
                self.k1 = Self::decay_k(0.035, dt);
                self.k2 = Self::decay_k(0.014, dt);
            }
            DrumType::Impact => {
                self.f = 298.0;
                self.fk = 1.0 - Self::decay_k(0.02, dt);
                self.k1 = Self::decay_k(0.5, dt);
                self.k2 = Self::decay_k(0.06, dt);
            }
            DrumType::Cowbell => {
                self.k1 = Self::decay_k(d.c, dt);
                self.k2 = Self::decay_k(d.d, dt);
            }
        }
    }

    #[inline]
    fn run(
        &mut self,
        dt: f32,
        k_hat: f32,
        k_cym: f32,
        k_imp: f32,
        a_snare: f32,
        a_clap: f32,
        a_snap: f32,
        a_cow: f32,
        rng: &mut DetRng,
    ) -> f32 {
        let d = &DRUMS[self.id as usize];
        self.t += dt;
        let s: f32 = match d.kind {
            DrumType::Kick => {
                self.f += (d.b - self.f) * self.fk;
                self.ph[0] += self.f * dt;
                if self.ph[0] >= 1.0 {
                    self.ph[0] -= self.ph[0].floor();
                }
                self.env *= self.k1;
                self.env2 *= self.k2;
                let out = (d.e
                    * ((self.ph[0] * TAU).sin() * self.env + rng.next_bipolar() * d.f * self.env2))
                    .tanh()
                    * self.norm;
                if self.env < 0.0006 {
                    self.busy = false;
                }
                out
            }
            DrumType::Snare => {
                self.ph[0] += d.a * dt;
                self.ph[1] += d.b * dt;
                if self.ph[0] >= 1.0 {
                    self.ph[0] -= 1.0;
                }
                if self.ph[1] >= 1.0 {
                    self.ph[1] -= 1.0;
                }
                self.env *= self.k1;
                self.env2 *= self.k2;
                let tone =
                    (0.6 * (self.ph[0] * TAU).sin() + 0.4 * (self.ph[1] * TAU).sin()) * self.env;
                let n = rng.next_bipolar();
                self.bp1 += a_snare * (n - self.bp1);
                self.bp2 += a_snare * (self.bp1 - self.bp2);
                let out = (tone * (1.0 - d.e) + (self.bp1 - self.bp2) * 4.0 * self.env2 * d.e)
                    .tanh();
                if self.env2 < 0.0006 {
                    self.busy = false;
                }
                out
            }
            DrumType::Clap => {
                while self.cn < 3 && self.t >= self.cn as f32 * 0.011 {
                    self.cb += 1.0;
                    self.cn += 1;
                }
                self.cb *= self.k1;
                if self.t >= 0.033 {
                    if !self.ctail {
                        self.ctail = true;
                        self.ct = 1.1;
                    }
                    self.ct *= self.k2;
                }
                let e = self.cb + self.ct;
                let n = rng.next_bipolar();
                self.bp1 += a_clap * (n - self.bp1);
                self.bp2 += a_clap * (self.bp1 - self.bp2);
                let out = ((self.bp1 - self.bp2) * 6.0 * e).tanh();
                if self.t > 0.55 {
                    self.busy = false;
                }
                out
            }
            DrumType::Hat => {
                let mut acc = 0.0_f32;
                for k in 0..6 {
                    self.ph[k] += HAT_F[k] * dt;
                    if self.ph[k] >= 1.0 {
                        self.ph[k] -= self.ph[k].floor();
                    }
                    acc += if self.ph[k] < 0.5 { 1.0 } else { -1.0 };
                }
                acc *= 1.0 / 6.0;
                self.hp = k_hat * self.hp + (1.0 - k_hat) * acc;
                self.env *= self.k1;
                let out = ((acc - self.hp) * 2.2 * self.env).tanh();
                if self.env < 0.0006 {
                    self.busy = false;
                }
                out
            }
            DrumType::Rim => {
                self.ph[0] += 1750.0 * dt;
                if self.ph[0] >= 1.0 {
                    self.ph[0] -= self.ph[0].floor();
                }
                self.env *= self.k1;
                self.env2 *= self.k2;
                let out = (1.8
                    * ((self.ph[0] * TAU).sin() * self.env + 0.5 * rng.next_bipolar() * self.env2))
                    .tanh();
                if self.t > 0.12 {
                    self.busy = false;
                }
                out
            }
            DrumType::Zap => {
                self.f += (60.0 - self.f) * self.fk;
                self.ph[0] += self.f * dt;
                if self.ph[0] >= 1.0 {
                    self.ph[0] -= self.ph[0].floor();
                }
                self.env *= self.k1;
                let out = (2.2 * (self.ph[0] * TAU).sin() * self.env).tanh();
                if self.env < 0.0006 {
                    self.busy = false;
                }
                out
            }
            DrumType::Cym => {
                let mut acc = 0.0_f32;
                for k in 0..8 {
                    self.ph[k] += CYM_F[k] * dt;
                    if self.ph[k] >= 1.0 {
                        self.ph[k] -= self.ph[k].floor();
                    }
                    acc += if self.ph[k] < 0.5 { 1.0 } else { -1.0 };
                }
                acc = acc * (1.0 / 8.0) + d.b * rng.next_bipolar();
                self.hp = k_cym * self.hp + (1.0 - k_cym) * acc;
                self.env *= self.k1;
                let out = ((acc - self.hp) * 2.4 * self.env).tanh();
                if self.env < 0.0004 {
                    self.busy = false;
                }
                out
            }
            DrumType::Snap => {
                let n = rng.next_bipolar();
                self.bp1 += a_snap * (n - self.bp1);
                self.bp2 += a_snap * (self.bp1 - self.bp2);
                self.ph[0] += 820.0 * dt;
                if self.ph[0] >= 1.0 {
                    self.ph[0] -= 1.0;
                }
                self.env *= self.k1;
                self.env2 *= self.k2;
                let out = ((self.bp1 - self.bp2) * 5.0 * self.env
                    + (self.ph[0] * TAU).sin() * self.env2 * 0.6)
                    .tanh();
                if self.env < 0.0006 {
                    self.busy = false;
                }
                out
            }
            DrumType::Impact => {
                self.f += (38.0 - self.f) * self.fk;
                self.ph[0] += self.f * dt;
                if self.ph[0] >= 1.0 {
                    self.ph[0] -= 1.0;
                }
                self.env *= self.k1;
                self.env2 *= self.k2;
                self.lp = k_imp * self.lp + (1.0 - k_imp) * rng.next_bipolar();
                let out = (1.8
                    * ((self.ph[0] * TAU).sin() * self.env + self.lp * 2.0 * self.env2))
                    .tanh();
                if self.env < 0.0004 {
                    self.busy = false;
                }
                out
            }
            DrumType::Cowbell => {
                self.ph[0] += d.a * dt;
                self.ph[1] += d.b * dt;
                if self.ph[0] >= 1.0 {
                    self.ph[0] -= 1.0;
                }
                if self.ph[1] >= 1.0 {
                    self.ph[1] -= 1.0;
                }
                let sq = (if self.ph[0] < 0.5 { 0.5 } else { -0.5 })
                    + (if self.ph[1] < 0.5 { 0.5 } else { -0.5 });
                self.bp1 += a_cow * (sq - self.bp1);
                self.bp2 += a_cow * (self.bp1 - self.bp2);
                self.env *= self.k1;
                self.env2 *= self.k2;
                let e = 0.65 * self.env + 0.35 * self.env2;
                let out = ((self.bp1 - self.bp2) * 3.2 * e).tanh();
                if self.env2 < 0.0006 {
                    self.busy = false;
                }
                out
            }
        };
        s * self.lvl
    }
}

// ---------------------------------------------------------------------------
// 8 Musical Styles, Scales & Chord Progressions
// ---------------------------------------------------------------------------

const MB_STEPS: usize = 16;
const REST: i8 = -128;

const FOUR: u16 = (1 << 0) | (1 << 4) | (1 << 8) | (1 << 12);
const EIGHT: u16 = FOUR | (1 << 2) | (1 << 6) | (1 << 10) | (1 << 14);
const ALL16: u16 = 0xFFFF;
const BACKBEAT: u16 = (1 << 4) | (1 << 12);
const OFFBEAT: u16 = (1 << 2) | (1 << 6) | (1 << 10) | (1 << 14);

#[derive(Clone, Copy)]
struct StyleDef {
    name: &'static str,
    tempo: u8,
    scale: u8,
    density: u8,
    step: u8,
    octave: u8,
    kick: u16,
    snare: u16,
    hat: u16,
    kick_id: u8,
    snare_id: u8,
    hat_id: u8,
    kick_add: u8,
    snare_add: u8,
    hat_den: u8,
    bass_den: u8,
    swing: u8,
    note_len: u8,
    chord_mask: u16,
    chord_len: u8,
    lead: Patch,
    bass: Patch,
    chord: Patch,
}

#[allow(clippy::too_many_arguments)]
const fn patch(
    wa: u8, wb: u8, semi_b: i8, fine_b: i8, lvl_a: u8, lvl_b: u8,
    ftype: u8, cutoff: u8, reso: u8, fenv: i8,
    fa: u8, fd: u8, fs: u8, fr: u8,
    aa: u8, ad: u8, asus: u8, ar: u8,
    lfo_dest: u8, lfo_rate: u8, lfo_depth: u8,
    glide: u8, drive: u8, noise: u8, vel_amp: u8, crush: u8,
) -> Patch {
    Patch {
        wa, wb, semi_b, fine_b, lvl_a, lvl_b,
        ftype, cutoff, reso, fenv,
        fa, fd, fs, fr,
        aa, ad, asus, ar,
        lfo_dest, lfo_rate, lfo_depth,
        glide, drive, noise, vel_amp, crush,
    }
}

const STYLES: [StyleDef; 8] = [
    // 0: PHONK
    StyleDef {
        name: "Phonk",
        tempo: 70, scale: 1, density: 55, step: 3, octave: 1,
        kick: (1 << 0) | (1 << 6) | (1 << 10), snare: BACKBEAT, hat: OFFBEAT,
        kick_id: DR_KICK9, snare_id: DR_SNARE9, hat_id: DR_HATC,
        kick_add: 10, snare_add: 8, hat_den: 85, bass_den: 25,
        swing: 22, note_len: 88, chord_mask: (1 << 0) | (1 << 8), chord_len: 7,
        lead:  patch(WV_SQUARE, WV_METAL, 0, 4, 78, 34, 0, 72, 26, 18, 0, 30, 10, 30, 0, 34, 20, 34, 0, 0, 0, 0, 28, 0, 72, 0),
        bass:  patch(WV_SINE, WV_SUBGROWL, 0, 0, 92, 48, 0, 26, 14, 10, 0, 40, 60, 44, 2, 70, 86, 56, 0, 0, 0, 26, 34, 0, 70, 0),
        chord: patch(WV_HOLLOW, WV_VOX, 0, 7, 56, 40, 0, 40, 16, 12, 30, 60, 60, 56, 46, 60, 80, 62, 2, 10, 12, 0, 8, 0, 50, 0),
    },
    // 1: HEAVY METAL
    StyleDef {
        name: "Heavy Metal",
        tempo: 168, scale: 1, density: 85, step: 2, octave: 0,
        kick: 0x5555, snare: BACKBEAT, hat: ALL16,
        kick_id: DR_KICKHARD, snare_id: DR_SNARE9, hat_id: DR_HATC,
        kick_add: 20, snare_add: 10, hat_den: 95, bass_den: 60,
        swing: 0, note_len: 32, chord_mask: FOUR, chord_len: 3,
        lead:  patch(WV_SYNCSAW, WV_SAW, 0, -6, 84, 62, 0, 58, 24, 30, 0, 18, 14, 16, 0, 16, 18, 14, 0, 0, 0, 0, 66, 0, 84, 0),
        bass:  patch(WV_SAW, WV_SQUARE, -12, 5, 88, 54, 0, 34, 18, 16, 0, 30, 50, 30, 0, 36, 80, 30, 0, 0, 0, 0, 66, 0, 72, 0),
        chord: patch(WV_SQUARE, WV_SAW, 0, 3, 70, 52, 0, 50, 14, 14, 0, 40, 56, 44, 2, 40, 76, 40, 0, 0, 0, 0, 48, 0, 60, 0),
    },
    // 2: GOTH
    StyleDef {
        name: "Goth",
        tempo: 124, scale: 0, density: 45, step: 2, octave: 0,
        kick: (1 << 0) | (1 << 8), snare: BACKBEAT, hat: EIGHT,
        kick_id: DR_KICK8, snare_id: DR_SNARE9, hat_id: DR_HATC,
        kick_add: 12, snare_add: 6, hat_den: 80, bass_den: 55,
        swing: 0, note_len: 92, chord_mask: 1 << 0, chord_len: 15,
        lead:  patch(WV_STRINGS, WV_VOX, 0, 9, 74, 52, 0, 48, 20, 20, 10, 50, 54, 52, 20, 54, 84, 58, 1, 16, 10, 0, 14, 0, 60, 0),
        bass:  patch(WV_SAW, WV_SQUARE, 0, 4, 86, 40, 0, 30, 22, 18, 0, 34, 56, 36, 0, 40, 82, 38, 0, 0, 0, 6, 30, 0, 68, 0),
        chord: patch(WV_ORGAN, WV_STRINGS, 0, 6, 60, 46, 0, 42, 12, 10, 30, 60, 62, 58, 44, 62, 86, 64, 2, 12, 14, 0, 10, 0, 50, 0),
    },
    // 3: VAPORWAVE
    StyleDef {
        name: "Vaporwave",
        tempo: 68, scale: 2, density: 35, step: 4, octave: 1,
        kick: (1 << 0) | (1 << 8), snare: BACKBEAT, hat: FOUR,
        kick_id: DR_KICK8, snare_id: DR_SNAP, hat_id: DR_HATC,
        kick_add: 6, snare_add: 4, hat_den: 70, bass_den: 15,
        swing: 16, note_len: 96, chord_mask: 1 << 0, chord_len: 15,
        lead:  patch(WV_GLASS, WV_BELL, 0, 10, 70, 46, 0, 56, 10, 14, 20, 58, 50, 60, 30, 60, 76, 66, 1, 10, 14, 0, 6, 0, 54, 0),
        bass:  patch(WV_SINE, WV_TRI, 0, 3, 90, 40, 0, 24, 10, 8, 0, 40, 60, 46, 4, 60, 84, 56, 0, 0, 0, 14, 10, 0, 60, 0),
        chord: patch(WV_STRINGS, WV_VOX, 0, 12, 62, 54, 0, 38, 10, 10, 40, 62, 66, 62, 56, 64, 88, 70, 2, 8, 18, 0, 6, 0, 46, 0),
    },
    // 4: DREAM POP
    StyleDef {
        name: "Dream Pop",
        tempo: 104, scale: 2, density: 40, step: 3, octave: 1,
        kick: (1 << 0) | (1 << 6) | (1 << 8), snare: BACKBEAT, hat: EIGHT,
        kick_id: DR_KICK8, snare_id: DR_SNAP, hat_id: DR_HATC,
        kick_add: 10, snare_add: 6, hat_den: 75, bass_den: 20,
        swing: 8, note_len: 96, chord_mask: 1 << 0, chord_len: 15,
        lead:  patch(WV_GLASS, WV_STRINGS, 0, 7, 72, 50, 0, 54, 12, 16, 18, 56, 54, 58, 32, 58, 82, 62, 2, 12, 10, 0, 8, 0, 56, 0),
        bass:  patch(WV_SINE, WV_TRI, 0, 2, 88, 38, 0, 26, 10, 8, 0, 40, 58, 44, 2, 56, 84, 54, 0, 0, 0, 10, 8, 0, 58, 0),
        chord: patch(WV_VOX, WV_STRINGS, 0, 9, 60, 52, 0, 40, 10, 10, 38, 62, 64, 60, 52, 62, 88, 68, 2, 10, 14, 0, 6, 0, 46, 0),
    },
    // 5: HYPER POP
    StyleDef {
        name: "Hyper Pop",
        tempo: 158, scale: 3, density: 90, step: 5, octave: 1,
        kick: (1 << 0) | (1 << 3) | (1 << 8) | (1 << 11), snare: BACKBEAT, hat: ALL16,
        kick_id: DR_KICKHARD, snare_id: DR_CLAP, hat_id: DR_HATC,
        kick_add: 25, snare_add: 15, hat_den: 90, bass_den: 35,
        swing: 0, note_len: 70, chord_mask: (1 << 0) | (1 << 8), chord_len: 7,
        lead:  patch(WV_SYNCSAW, WV_SAW, 0, 14, 82, 66, 0, 78, 28, 22, 0, 30, 46, 32, 0, 28, 72, 30, 0, 0, 0, 0, 40, 0, 74, 0),
        bass:  patch(WV_SQUARE, WV_SUBGROWL, 0, 6, 88, 46, 0, 32, 16, 14, 0, 28, 52, 30, 0, 32, 78, 30, 0, 0, 0, 0, 44, 0, 70, 0),
        chord: patch(WV_SAW, WV_SYNCSAW, 0, 11, 66, 58, 0, 60, 14, 12, 10, 44, 58, 46, 8, 44, 80, 44, 0, 0, 0, 0, 26, 0, 56, 0),
    },
    // 6: SCHRANZ
    StyleDef {
        name: "Schranz",
        tempo: 138, scale: 1, density: 70, step: 1, octave: 0,
        kick: FOUR, snare: BACKBEAT, hat: OFFBEAT,
        kick_id: DR_KICKHARD, snare_id: DR_CLAP, hat_id: DR_HATO,
        kick_add: 0, snare_add: 12, hat_den: 95, bass_den: 45,
        swing: 0, note_len: 45, chord_mask: OFFBEAT, chord_len: 1,
        lead:  patch(WV_REZ, WV_BUZZ, 0, 3, 84, 60, 0, 58, 40, 30, 0, 26, 30, 26, 0, 24, 60, 24, 2, 30, 18, 0, 76, 0, 80, 0),
        bass:  patch(WV_SQUARE, WV_SAW, 0, 2, 90, 50, 0, 28, 20, 16, 0, 24, 44, 24, 0, 26, 70, 24, 0, 0, 0, 0, 70, 0, 74, 0),
        chord: patch(WV_BUZZ, WV_REZ, 0, 4, 64, 56, 0, 54, 22, 18, 0, 30, 36, 30, 0, 30, 54, 30, 0, 0, 0, 0, 60, 0, 62, 0),
    },
    // 7: REGGAE
    StyleDef {
        name: "Reggae",
        tempo: 78, scale: 6, density: 18, step: 2, octave: 1,
        kick: 1 << 8, snare: 1 << 8, hat: OFFBEAT,
        kick_id: DR_KICK8, snare_id: DR_RIM, hat_id: DR_HATC,
        kick_add: 8, snare_add: 10, hat_den: 85, bass_den: 65,
        swing: 26, note_len: 90, chord_mask: OFFBEAT, chord_len: 1,
        lead:  patch(WV_ORGAN, WV_SQUARE, 0, 4, 76, 42, 0, 50, 14, 12, 0, 36, 48, 36, 0, 32, 70, 34, 0, 0, 0, 0, 12, 0, 60, 0),
        bass:  patch(WV_SINE, WV_TRI, 0, 0, 94, 44, 0, 22, 10, 8, 0, 38, 62, 42, 2, 50, 88, 48, 0, 0, 0, 8, 14, 0, 64, 0),
        chord: patch(WV_ORGAN, WV_HOLLOW, 0, 5, 62, 48, 0, 44, 10, 10, 0, 40, 40, 38, 0, 26, 60, 28, 0, 0, 0, 0, 8, 0, 52, 0),
    },
];

// Scales: aeolian, phrygian, major, lydian, major pent, minor 9th, minor pent
const SCALES: [[i8; 7]; 7] = [
    [0, 2, 3, 5, 7, 8, 10],
    [0, 1, 3, 5, 7, 8, 10],
    [0, 2, 4, 5, 7, 9, 11],
    [0, 2, 4, 6, 7, 9, 11],
    [0, 2, 4, 7, 9, 0, 0],
    [0, 2, 3, 5, 7, 10, 0],
    [0, 3, 5, 7, 10, 0, 0],
];
const SCALE_N: [usize; 7] = [7, 7, 7, 7, 5, 6, 5];

const Q_MIN: u8 = 0;
const Q_MAJ: u8 = 1;
const Q_MIN7: u8 = 2;
const Q_MAJ7: u8 = 3;
const Q_DOM7: u8 = 4;

// 3-note core intervals (used for snapping & bass chord tones) and 4-note voicings for 4-voice chords
const QUAL_CORE: [[i8; 3]; 5] = [
    [0, 3, 7],
    [0, 4, 7],
    [0, 3, 10],
    [0, 4, 11],
    [0, 4, 10],
];

const QUAL_VOICING: [[i8; 4]; 5] = [
    [0, 3, 7, 12],
    [0, 4, 7, 12],
    [0, 3, 7, 10],
    [0, 4, 7, 11],
    [0, 4, 7, 10],
];

const QUAL_COUNT: [usize; 5] = [3, 3, 4, 4, 4];

#[derive(Clone, Copy)]
struct Chord {
    root: u8,
    qual: u8,
}

const fn ch(root: u8, qual: u8) -> Chord {
    Chord { root, qual }
}

const PROGS: [[[Chord; 4]; 4]; 8] = [
    // PHONK
    [
        [ch(0, Q_MIN), ch(8, Q_MAJ), ch(3, Q_MAJ), ch(10, Q_MAJ)],
        [ch(0, Q_MIN), ch(10, Q_MAJ), ch(8, Q_MAJ), ch(10, Q_MAJ)],
        [ch(0, Q_MIN), ch(5, Q_MIN), ch(8, Q_MAJ), ch(7, Q_MAJ)],
        [ch(0, Q_MIN), ch(3, Q_MAJ), ch(10, Q_MAJ), ch(8, Q_MAJ)],
    ],
    // HEAVY METAL
    [
        [ch(0, Q_MIN), ch(1, Q_MAJ), ch(0, Q_MIN), ch(10, Q_MAJ)],
        [ch(0, Q_MIN), ch(8, Q_MAJ), ch(10, Q_MAJ), ch(0, Q_MIN)],
        [ch(0, Q_MIN), ch(0, Q_MIN), ch(1, Q_MAJ), ch(10, Q_MAJ)],
        [ch(0, Q_MIN), ch(10, Q_MAJ), ch(8, Q_MAJ), ch(1, Q_MAJ)],
    ],
    // GOTH
    [
        [ch(0, Q_MIN), ch(8, Q_MAJ), ch(5, Q_MIN), ch(7, Q_MAJ)],
        [ch(0, Q_MIN), ch(5, Q_MIN), ch(10, Q_MAJ), ch(3, Q_MAJ)],
        [ch(0, Q_MIN), ch(8, Q_MAJ), ch(3, Q_MAJ), ch(10, Q_MAJ)],
        [ch(0, Q_MIN), ch(7, Q_MIN), ch(8, Q_MAJ), ch(5, Q_MIN)],
    ],
    // VAPORWAVE
    [
        [ch(0, Q_MAJ7), ch(9, Q_MIN7), ch(2, Q_MIN7), ch(7, Q_DOM7)],
        [ch(0, Q_MAJ7), ch(5, Q_MAJ7), ch(4, Q_MIN7), ch(9, Q_MIN7)],
        [ch(2, Q_MIN7), ch(7, Q_DOM7), ch(0, Q_MAJ7), ch(9, Q_MIN7)],
        [ch(0, Q_MAJ7), ch(9, Q_MIN7), ch(5, Q_MAJ7), ch(7, Q_DOM7)],
    ],
    // DREAM POP
    [
        [ch(0, Q_MAJ7), ch(5, Q_MAJ7), ch(9, Q_MIN7), ch(7, Q_MAJ)],
        [ch(9, Q_MIN7), ch(5, Q_MAJ7), ch(0, Q_MAJ7), ch(7, Q_MAJ)],
        [ch(0, Q_MAJ7), ch(4, Q_MIN7), ch(5, Q_MAJ7), ch(5, Q_MAJ7)],
        [ch(5, Q_MAJ7), ch(7, Q_MAJ), ch(9, Q_MIN7), ch(0, Q_MAJ7)],
    ],
    // HYPER POP
    [
        [ch(0, Q_MIN), ch(5, Q_MAJ), ch(7, Q_MAJ), ch(8, Q_MAJ)],
        [ch(8, Q_MAJ), ch(10, Q_MAJ), ch(0, Q_MIN), ch(0, Q_MIN)],
        [ch(0, Q_MIN), ch(8, Q_MAJ), ch(10, Q_MAJ), ch(7, Q_MAJ)],
        [ch(5, Q_MAJ), ch(8, Q_MAJ), ch(0, Q_MIN), ch(10, Q_MAJ)],
    ],
    // SCHRANZ
    [
        [ch(0, Q_MIN), ch(0, Q_MIN), ch(0, Q_MIN), ch(1, Q_MAJ)],
        [ch(0, Q_MIN), ch(0, Q_MIN), ch(0, Q_MIN), ch(10, Q_MAJ)],
        [ch(0, Q_MIN), ch(0, Q_MIN), ch(8, Q_MAJ), ch(10, Q_MAJ)],
        [ch(0, Q_MIN), ch(0, Q_MIN), ch(0, Q_MIN), ch(0, Q_MIN)],
    ],
    // REGGAE
    [
        [ch(0, Q_MIN), ch(5, Q_MIN), ch(0, Q_MIN), ch(7, Q_MIN)],
        [ch(0, Q_MIN), ch(0, Q_MIN), ch(5, Q_MIN), ch(10, Q_MAJ)],
        [ch(0, Q_MIN), ch(8, Q_MAJ), ch(5, Q_MIN), ch(10, Q_MAJ)],
        [ch(0, Q_MIN), ch(7, Q_MIN), ch(5, Q_MIN), ch(0, Q_MIN)],
    ],
];

// ---------------------------------------------------------------------------
// Stereo Tempo-Synced Ping-Pong Delay (Pre-allocated Ring Buffer)
// ---------------------------------------------------------------------------

const DELAY_BUF_LEN: usize = 262_144; // > 2.7 s @ 96 kHz, > 1.36 s @ 192 kHz
const DELAY_MASK: usize = DELAY_BUF_LEN - 1;

struct StereoDelay {
    buf_l: Box<[f32]>,
    buf_r: Box<[f32]>,
    w: usize,
    lp_l: f32,
    lp_r: f32,
    lp_a: f32,
}

impl StereoDelay {
    fn new(sample_rate: f32) -> Self {
        let mut d = Self {
            buf_l: vec![0.0; DELAY_BUF_LEN].into_boxed_slice(),
            buf_r: vec![0.0; DELAY_BUF_LEN].into_boxed_slice(),
            w: 0,
            lp_l: 0.0,
            lp_r: 0.0,
            lp_a: 0.5,
        };
        d.set_sample_rate(sample_rate);
        d
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.lp_a = (-TAU * 6200.0 / sample_rate.max(8000.0)).exp().clamp(0.05, 0.98);
    }

    fn clear(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.w = 0;
        self.lp_l = 0.0;
        self.lp_r = 0.0;
    }

    #[inline]
    fn process(&mut self, in_l: f32, in_r: f32, delay_samples: usize, feedback: f32) -> (f32, f32) {
        let dl = delay_samples.clamp(32, DELAY_BUF_LEN - 32);
        let dr = ((delay_samples as f32 * 0.75) as usize).clamp(32, DELAY_BUF_LEN - 32);
        let rl = self.w.wrapping_sub(dl) & DELAY_MASK;
        let rr = self.w.wrapping_sub(dr) & DELAY_MASK;

        let out_l = self.buf_l[rl];
        let out_r = self.buf_r[rr];

        self.lp_l = (1.0 - self.lp_a) * out_l + self.lp_a * self.lp_l;
        self.lp_r = (1.0 - self.lp_a) * out_r + self.lp_a * self.lp_r;

        let fb = feedback.clamp(0.0, 0.88);
        // Cross-coupled ping-pong feedback with soft-limit protection
        self.buf_l[self.w] = soft_limit(in_l + self.lp_r * fb);
        self.buf_r[self.w] = soft_limit(in_r + self.lp_l * fb);
        self.w = (self.w + 1) & DELAY_MASK;

        (out_l, out_r)
    }
}

// ---------------------------------------------------------------------------
// Modulated All-Pass Plate Reverb (Heap-backed Once at Init, Zero Stack/RT Alloc)
// ---------------------------------------------------------------------------

const PLATE_BUF: usize = 16_384;
const PLATE_MASK: usize = PLATE_BUF - 1;

struct PlateAllpass {
    buf: Box<[f32]>,
    idx: usize,
    delay: usize,
}

impl PlateAllpass {
    fn new(delay_samples: usize) -> Self {
        Self {
            buf: vec![0.0; PLATE_BUF].into_boxed_slice(),
            idx: 0,
            delay: delay_samples.clamp(4, PLATE_BUF - 8),
        }
    }

    fn set_delay(&mut self, delay_samples: usize) {
        self.delay = delay_samples.clamp(4, PLATE_BUF - 8);
    }

    fn clear(&mut self) {
        self.buf.fill(0.0);
        self.idx = 0;
    }

    #[inline]
    fn process(&mut self, x: f32, gain: f32) -> f32 {
        let r = self.idx.wrapping_sub(self.delay) & PLATE_MASK;
        let d = self.buf[r];
        let v = x + gain * d;
        self.buf[self.idx] = v;
        self.idx = (self.idx + 1) & PLATE_MASK;
        d - gain * v
    }
}

struct PlateDelay {
    buf: Box<[f32]>,
    idx: usize,
}

impl PlateDelay {
    fn new() -> Self {
        Self {
            buf: vec![0.0; PLATE_BUF].into_boxed_slice(),
            idx: 0,
        }
    }

    fn clear(&mut self) {
        self.buf.fill(0.0);
        self.idx = 0;
    }

    #[inline]
    fn push(&mut self, x: f32) {
        self.buf[self.idx] = x;
        self.idx = (self.idx + 1) & PLATE_MASK;
    }

    #[inline]
    fn read_linear(&self, delay: f32) -> f32 {
        let d = delay.clamp(2.0, (PLATE_BUF - 4) as f32);
        let fl = d.floor();
        let i0 = self.idx.wrapping_sub(fl as usize) & PLATE_MASK;
        let i1 = self.idx.wrapping_sub(fl as usize + 1) & PLATE_MASK;
        let frac = d - fl;
        self.buf[i0] + frac * (self.buf[i1] - self.buf[i0])
    }
}

struct BandPlateReverb {
    sample_rate: f32,
    in_diff: [PlateAllpass; 4],
    tank_ap_l: PlateAllpass,
    tank_ap_r: PlateAllpass,
    tank_d_l: PlateDelay,
    tank_d_r: PlateDelay,
    tank_len_l: f32,
    tank_len_r: f32,
    lp_l: f32,
    lp_r: f32,
    lfo_phase: f32,
    denormal_flip: f32,
}

impl BandPlateReverb {
    fn new(sample_rate: f32) -> Self {
        let mut p = Self {
            sample_rate: 48_000.0,
            in_diff: [
                PlateAllpass::new(210),
                PlateAllpass::new(158),
                PlateAllpass::new(561),
                PlateAllpass::new(410),
            ],
            tank_ap_l: PlateAllpass::new(992),
            tank_ap_r: PlateAllpass::new(1341),
            tank_d_l: PlateDelay::new(),
            tank_d_r: PlateDelay::new(),
            tank_len_l: 4217.0,
            tank_len_r: 4453.0,
            lp_l: 0.0,
            lp_r: 0.0,
            lfo_phase: 0.0,
            denormal_flip: 1e-20,
        };
        p.set_sample_rate(sample_rate);
        p
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate = sample_rate.max(8000.0);
        let s = self.sample_rate / 48_000.0;
        self.in_diff[0].set_delay((210.0 * s) as usize);
        self.in_diff[1].set_delay((158.0 * s) as usize);
        self.in_diff[2].set_delay((561.0 * s) as usize);
        self.in_diff[3].set_delay((410.0 * s) as usize);
        self.tank_ap_l.set_delay((992.0 * s) as usize);
        self.tank_ap_r.set_delay((1341.0 * s) as usize);
        self.tank_len_l = (4217.0 * s).clamp(64.0, (PLATE_BUF - 32) as f32);
        self.tank_len_r = (4453.0 * s).clamp(64.0, (PLATE_BUF - 32) as f32);
    }

    fn clear(&mut self) {
        for d in &mut self.in_diff {
            d.clear();
        }
        self.tank_ap_l.clear();
        self.tank_ap_r.clear();
        self.tank_d_l.clear();
        self.tank_d_r.clear();
        self.lp_l = 0.0;
        self.lp_r = 0.0;
        self.lfo_phase = 0.0;
        self.denormal_flip = 1e-20;
    }

    #[inline]
    fn process(&mut self, in_l: f32, in_r: f32, size: f32, damp: f32) -> (f32, f32) {
        self.denormal_flip = -self.denormal_flip;
        let mono = 0.5 * (in_l + in_r) + self.denormal_flip;

        let mut x = self.in_diff[0].process(mono, 0.72);
        x = self.in_diff[1].process(x, 0.72);
        x = self.in_diff[2].process(x, 0.62);
        x = self.in_diff[3].process(x, 0.62);

        self.lfo_phase += 0.55 / self.sample_rate;
        if self.lfo_phase >= 1.0 {
            self.lfo_phase -= 1.0;
        }
        let mod_samps = 0.16 * (self.lfo_phase * TAU).sin() * 0.001 * self.sample_rate;

        let decay = 0.45 + 0.46 * size.clamp(0.0, 1.0);
        let damp_fc = 12_000.0 * (1500.0 / 12_000.0_f32).powf(damp.clamp(0.0, 1.0));
        let damp_a = (-TAU * damp_fc / self.sample_rate).exp().clamp(0.05, 0.98);

        let fb_l = self.tank_d_r.read_linear(self.tank_len_r - mod_samps);
        let fb_r = self.tank_d_l.read_linear(self.tank_len_l + mod_samps);

        self.lp_l = (1.0 - damp_a) * fb_l + damp_a * self.lp_l;
        self.lp_r = (1.0 - damp_a) * fb_r + damp_a * self.lp_r;

        let tl = self.tank_ap_l.process(x + decay * self.lp_l, 0.55);
        let tr = self.tank_ap_r.process(x + decay * self.lp_r, 0.55);

        self.tank_d_l.push(tl);
        self.tank_d_r.push(tr);

        let out_l = 0.55 * self.tank_d_l.read_linear(self.tank_len_l * 0.31)
            + 0.45 * self.tank_d_r.read_linear(self.tank_len_r * 0.67);
        let out_r = 0.55 * self.tank_d_r.read_linear(self.tank_len_r * 0.29)
            + 0.45 * self.tank_d_l.read_linear(self.tank_len_l * 0.71);
        (out_l, out_r)
    }
}

// ---------------------------------------------------------------------------
// Generative Pattern Sequencer State (Exact 16-bit Seed Port)
// ---------------------------------------------------------------------------

struct Xorshift32 {
    st: u32,
}

impl Xorshift32 {
    const fn new() -> Self {
        Self { st: 1 }
    }

    #[inline]
    fn next(&mut self) -> u32 {
        self.st ^= self.st << 13;
        self.st ^= self.st >> 17;
        self.st ^= self.st << 5;
        self.st
    }

    fn reseed(&mut self, v: u32) {
        self.st = 0x9E37_79B9 ^ v.wrapping_mul(2_654_435_761);
        if self.st == 0 {
            self.st = 1;
        }
        let _ = self.next();
        let _ = self.next();
    }
}

const NLEAD: usize = 6;
const NCHORD: usize = 4;
const LEAD_SCALE: [f32; NLEAD + 1] = [1.0, 1.0, 0.707, 0.577, 0.5, 0.447, 0.408];
const CHORD_PAN: [f32; NCHORD] = [-0.35, 0.35, -0.20, 0.20];

// ---------------------------------------------------------------------------
// SympBandEngine
// ---------------------------------------------------------------------------

/// Hard-real-time generative 4-part band-in-a-box synthesizer (`SYMP Band`).
pub struct SympBandEngine {
    sample_rate: f32,
    dt: f32,
    params: BandParams,
    delay_beats: f32,
    reverb_damp: f32,
    lead_crush_override: Option<u8>,

    // Sequencer pattern arrays (generated deterministically from `params.seed` & `params.style`)
    prog: usize,
    mel: [i8; MB_STEPS],
    mel_raw: [i8; MB_STEPS],
    mel_len: [u8; MB_STEPS],
    bas: [i8; MB_STEPS],
    chd: [u8; MB_STEPS],
    drm: [u8; MB_STEPS],
    drm_base: [u8; MB_STEPS],

    // Transport state
    step: usize,
    bar: usize,
    phrase: u8,
    step_acc: f32,
    first_step_pending: bool,

    // Active patches
    lead_patch: Patch,
    bass_patch: Patch,
    chord_patch: Patch,

    // Synth voices
    lead_voices: [SynthVoice; NLEAD],
    lead_notes: [i16; NLEAD],
    lead_ages: [u32; NLEAD],
    lead_age_ctr: u32,
    lead_scale: f32,
    lead_scale_k: f32,
    pitch_bend_mul: f32,

    chord_voices: [SynthVoice; NCHORD],
    chord_notes: [i16; NCHORD],

    bass_voice: SynthVoice,
    bass_note: i16,

    // Drum voices & sample-rate-invariant filter coefficients
    drum_voices: [DrumVoice; NDVOICE],
    drum_pend: [i16; 4],
    k_hat: f32,
    k_cym: f32,
    k_imp: f32,
    a_snare: f32,
    a_clap: f32,
    a_snap: f32,
    a_cow: f32,

    // Gate counters (in samples)
    mel_gate: i32,
    mel_note: i16,
    chord_gate: i32,
    bass_gate: i32,

    // Crushers
    cr_lead: CrushState,
    cr_bass: CrushState,

    // Master FX & output conditioning
    delay: StereoDelay,
    reverb: BandPlateReverb,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    gain_now: f32,
    gain_k: f32,

    // Deterministic audio-rate noise PRNG
    noise_rng: DetRng,
    // Deterministic reroll counter
    reroll_ctr: u32,
}

impl SympBandEngine {
    /// Create a new `SympBandEngine` with default parameters (`Phonk`, seed `0x2A57`).
    pub fn new(sample_rate: f32) -> Self {
        Self::from_preset(sample_rate, SympBandPreset::phonk_tape())
    }

    /// Create a new `SympBandEngine` initialized from a named `SympBandPreset`.
    pub fn from_preset(sample_rate: f32, preset: SympBandPreset) -> Self {
        let _ = wt_bank(); // Ensure immutable wavetable bank is built before audio thread!
        let sr = sample_rate.max(8000.0);
        let dt = 1.0 / sr;
        let style_def = &STYLES[preset.params.style.index()];

        let mut eng = Self {
            sample_rate: sr,
            dt,
            params: preset.params,
            delay_beats: preset.delay_beats,
            reverb_damp: preset.reverb_damp,
            lead_crush_override: if preset.lead_crush > 0 { Some(preset.lead_crush) } else { None },

            prog: 0,
            mel: [REST; MB_STEPS],
            mel_raw: [REST; MB_STEPS],
            mel_len: [1; MB_STEPS],
            bas: [REST; MB_STEPS],
            chd: [0; MB_STEPS],
            drm: [0; MB_STEPS],
            drm_base: [0; MB_STEPS],

            step: 0,
            bar: 0,
            phrase: 0,
            step_acc: 0.0,
            first_step_pending: true,

            lead_patch: style_def.lead,
            bass_patch: style_def.bass,
            chord_patch: style_def.chord,

            lead_voices: [SynthVoice::new(); NLEAD],
            lead_notes: [-1; NLEAD],
            lead_ages: [0; NLEAD],
            lead_age_ctr: 0,
            lead_scale: 1.0,
            lead_scale_k: 1.0 - (-dt / 0.015).exp(),
            pitch_bend_mul: 1.0,

            chord_voices: [SynthVoice::new(); NCHORD],
            chord_notes: [-1; NCHORD],

            bass_voice: SynthVoice::new(),
            bass_note: -1,

            drum_voices: [DrumVoice::new(); NDVOICE],
            drum_pend: [-1; 4],
            k_hat: 0.0,
            k_cym: 0.0,
            k_imp: 0.0,
            a_snare: 0.0,
            a_clap: 0.0,
            a_snap: 0.0,
            a_cow: 0.0,

            mel_gate: 0,
            mel_note: -1,
            chord_gate: 0,
            bass_gate: 0,

            cr_lead: CrushState::new(sr),
            cr_bass: CrushState::new(sr),

            delay: StereoDelay::new(sr),
            reverb: BandPlateReverb::new(sr),
            dc_l: SrDcBlocker::new(sr, 15.0),
            dc_r: SrDcBlocker::new(sr, 15.0),
            gain_now: preset.params.master_gain.clamp(0.0, 2.0),
            gain_k: 1.0 - (-dt / 0.006).exp(),

            noise_rng: DetRng::new(0x4B4C_5021_u64),
            reroll_ctr: 0,
        };

        eng.update_sr_coeffs();
        eng.apply_style_patches();
        eng.reset();
        eng
    }

    /// Update sample rate (zero allocations).
    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate = sample_rate.max(8000.0);
        self.dt = 1.0 / self.sample_rate;
        self.update_sr_coeffs();
        self.apply_style_patches();
        self.cr_lead.set_sample_rate(self.sample_rate);
        self.cr_bass.set_sample_rate(self.sample_rate);
        self.delay.set_sample_rate(self.sample_rate);
        self.reverb.set_sample_rate(self.sample_rate);
        self.dc_l.set_sample_rate(self.sample_rate, 15.0);
        self.dc_r.set_sample_rate(self.sample_rate, 15.0);
    }

    fn update_sr_coeffs(&mut self) {
        let dt = self.dt;
        self.k_hat = (-TAU * 7000.0 * dt).exp();
        self.k_cym = (-TAU * 5200.0 * dt).exp();
        self.k_imp = (-TAU * 900.0 * dt).exp();
        self.a_snare = 1.0 - (-TAU * 1900.0 * dt).exp();
        self.a_clap = 1.0 - (-TAU * 1200.0 * dt).exp();
        self.a_snap = 1.0 - (-TAU * 1600.0 * dt).exp();
        self.a_cow = 1.0 - (-TAU * 720.0 * dt).exp();
        self.lead_scale_k = 1.0 - (-dt / 0.015).exp();
        self.gain_k = 1.0 - (-dt / 0.006).exp();
    }

    /// Reset playback, voices, FX tails, and PRNGs for bit-identical deterministic replay.
    pub fn reset(&mut self) {
        self.step = 0;
        self.bar = 0;
        self.phrase = match self.params.phrase_mode {
            PhraseMode::HoldB => 1,
            PhraseMode::RotateAAAB | PhraseMode::HoldA => 0,
        };
        self.step_acc = 0.0;
        self.first_step_pending = self.params.playing;

        for v in &mut self.lead_voices {
            v.reset();
        }
        self.lead_notes = [-1; NLEAD];
        self.lead_ages = [0; NLEAD];
        self.lead_age_ctr = 0;
        self.lead_scale = 1.0;
        self.pitch_bend_mul = 1.0;

        for v in &mut self.chord_voices {
            v.reset();
        }
        self.chord_notes = [-1; NCHORD];

        self.bass_voice.reset();
        self.bass_note = -1;

        for dv in &mut self.drum_voices {
            *dv = DrumVoice::new();
        }
        self.drum_pend = [-1; 4];

        self.mel_gate = 0;
        self.mel_note = -1;
        self.chord_gate = 0;
        self.bass_gate = 0;

        self.cr_lead.reset();
        self.cr_bass.reset();
        self.delay.clear();
        self.reverb.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.gain_now = self.params.master_gain.clamp(0.0, 2.0);

        self.noise_rng = DetRng::new(
            0x4B4C_5021_u64
                ^ ((self.params.seed as u64) << 16)
                ^ (self.params.style.index() as u64),
        );
        self.reroll_ctr = 0;

        self.apply_style_patches();
        self.generate_all();
    }

    /// Read current parameters.
    #[inline]
    pub fn params(&self) -> BandParams {
        self.params
    }

    /// Update parameters in real time (zero allocations).
    pub fn set_params(&mut self, mut next: BandParams) {
        next.bpm = next.bpm.clamp(40.0, 240.0);
        next.key_root %= 12;
        next.lead_level = next.lead_level.clamp(0.0, 1.5);
        next.bass_level = next.bass_level.clamp(0.0, 1.5);
        next.chord_level = next.chord_level.clamp(0.0, 1.5);
        next.drum_level = next.drum_level.clamp(0.0, 1.5);
        next.delay_mix = next.delay_mix.clamp(0.0, 1.0);
        next.delay_feedback = next.delay_feedback.clamp(0.0, 0.92);
        next.reverb_mix = next.reverb_mix.clamp(0.0, 1.0);
        next.reverb_decay = next.reverb_decay.clamp(0.0, 1.0);
        next.master_gain = next.master_gain.clamp(0.0, 2.0);

        let style_changed = next.style != self.params.style;
        let seed_changed = next.seed != self.params.seed;
        let phrase_changed = next.phrase_mode != self.params.phrase_mode;
        let lead_muted_now =
            next.lead_mode == LeadMode::LeadYours && self.params.lead_mode == LeadMode::LeadAuto;
        let stopped_now = !next.playing && self.params.playing;
        let started_now = next.playing && !self.params.playing;

        self.params = next;

        if style_changed {
            self.lead_crush_override = None;
            self.apply_style_patches();
            self.generate_all();
        } else if seed_changed {
            self.generate_all();
        }

        if phrase_changed {
            let target_ph = match self.params.phrase_mode {
                PhraseMode::HoldA => 0,
                PhraseMode::HoldB => 1,
                PhraseMode::RotateAAAB => if (self.bar & 3) == 3 { 1 } else { 0 },
            };
            if target_ph != self.phrase {
                self.phrase = target_ph;
                self.generate_melody();
            }
        }

        if lead_muted_now && self.mel_note >= 0 {
            self.lead_voice_off(self.mel_note as i32);
            self.mel_note = -1;
            self.mel_gate = 0;
        }

        if stopped_now {
            self.release_sequencer_voices();
        } else if started_now {
            self.step = 0;
            self.step_acc = 0.0;
            self.first_step_pending = true;
        }
    }

    /// Load a named factory preset (zero allocations).
    pub fn load_preset(&mut self, preset: SympBandPreset) {
        self.delay_beats = preset.delay_beats;
        self.reverb_damp = preset.reverb_damp;
        self.lead_crush_override = if preset.lead_crush > 0 {
            Some(preset.lead_crush)
        } else {
            None
        };
        self.set_params(preset.params);
    }

    /// Generate a fresh lead melody over the EXACT same drums, bassline, and chord progression.
    ///
    /// Modifies only the low byte of `params.seed` (preserving the high byte that controls the bed)
    /// and returns the new `u16` seed.
    pub fn reroll_melody(&mut self) -> u16 {
        let prev_mel = self.mel_raw;
        let hi = self.params.seed & 0xFF00;
        let mut lo = (self.params.seed & 0x00FF) as u8;

        for _ in 0..16 {
            self.reroll_ctr = self.reroll_ctr.wrapping_add(1);
            lo = lo.wrapping_mul(73).wrapping_add(41).wrapping_add((self.reroll_ctr & 0xFF) as u8);
            let candidate = hi | (lo as u16);
            if candidate == self.params.seed {
                lo = lo.wrapping_add(1);
            }
            self.params.seed = hi | (lo as u16);
            self.generate_melody();
            if self.mel_raw != prev_mel {
                break;
            }
        }
        self.params.seed
    }

    /// Current 16-step pattern inspection (useful for UI/debugging).
    pub fn current_step(&self) -> usize {
        self.step
    }

    /// Current bar index within the 4-bar cycle (`0..=3`).
    pub fn current_bar(&self) -> usize {
        self.bar & 3
    }

    /// Render stereo master mix (`out_l`, `out_r`). Zero heap allocations.
    pub fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        self.process_internal(events, None, None, out_l, out_r);
    }

    /// Render 4 dry pre-FX stems (`BandStems`) AND stereo master mix (`mix_l`, `mix_r`). Zero heap allocations.
    pub fn process_stems(
        &mut self,
        events: &[SympEvent],
        stems: &mut BandStems<'_>,
        mix_l: &mut [f32],
        mix_r: &mut [f32],
    ) {
        self.process_internal(events, Some(stems), None, mix_l, mix_r);
    }

    /// Render stereo master mix and emit 4-channel `BandMidiEvent`s into `midi_out`.
    /// Returns the number of MIDI events written to `midi_out`.
    pub fn process_with_midi(
        &mut self,
        events: &[SympEvent],
        midi_out: &mut [BandMidiEvent],
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) -> usize {
        self.process_internal(events, None, Some(midi_out), out_l, out_r)
    }

    /// Full render entry point: optional dry stems + optional 4-channel MIDI out + stereo master mix.
    pub fn process_stems_with_midi(
        &mut self,
        events: &[SympEvent],
        stems: Option<&mut BandStems<'_>>,
        midi_out: Option<&mut [BandMidiEvent]>,
        mix_l: &mut [f32],
        mix_r: &mut [f32],
    ) -> usize {
        self.process_internal(events, stems, midi_out, mix_l, mix_r)
    }

    // -----------------------------------------------------------------------
    // Internal Synthesis & Sequencer Core
    // -----------------------------------------------------------------------

    fn apply_style_patches(&mut self) {
        let st = &STYLES[self.params.style.index()];
        self.lead_patch = st.lead;
        if let Some(crush) = self.lead_crush_override {
            self.lead_patch.crush = crush;
        }
        self.bass_patch = st.bass;
        self.chord_patch = st.chord;

        let dt = self.dt;
        for v in &mut self.lead_voices {
            v.apply_patch(&self.lead_patch, dt);
        }
        self.bass_voice.apply_patch(&self.bass_patch, dt);
        for v in &mut self.chord_voices {
            v.apply_patch(&self.chord_patch, dt);
        }
    }

    fn release_sequencer_voices(&mut self) {
        for dv in &mut self.drum_voices {
            dv.busy = false;
        }
        self.bass_voice.amp.gate(false);
        self.bass_voice.flt.gate(false);
        self.bass_gate = 0;
        self.bass_note = -1;

        for k in 0..NCHORD {
            if self.chord_notes[k] >= 0 {
                self.chord_voices[k].amp.gate(false);
                self.chord_voices[k].flt.gate(false);
                self.chord_notes[k] = -1;
            }
        }
        self.chord_gate = 0;

        if self.mel_note >= 0 {
            self.lead_voice_off(self.mel_note as i32);
            self.mel_note = -1;
            self.mel_gate = 0;
        }
        self.drum_pend = [-1; 4];
    }

    fn snap_to_chord(want: i32, chord: &Chord) -> i32 {
        let mut best = want;
        let mut bd = 99i32;
        let mut o = -12i32;
        while o <= 24 {
            for &iv in &QUAL_CORE[chord.qual as usize] {
                let c = chord.root as i32 + iv as i32 + o;
                let d = (c - want).abs();
                if d < bd {
                    bd = d;
                    best = c;
                }
            }
            o += 12;
        }
        best
    }

    fn fit_melody_to_bar(&mut self) {
        let chord = &PROGS[self.params.style.index()][self.prog][self.bar & 3];
        for i in 0..MB_STEPS {
            if self.mel_raw[i] == REST {
                self.mel[i] = REST;
                continue;
            }
            self.mel[i] = if (i & 3) == 0 || self.mel_len[i] > 1 {
                Self::snap_to_chord(self.mel_raw[i] as i32, chord) as i8
            } else {
                self.mel_raw[i]
            };
        }
    }

    fn generate_melody(&mut self) {
        let st = &STYLES[self.params.style.index()];
        let sc = &SCALES[st.scale as usize];
        let n = SCALE_N[st.scale as usize];
        let mut deg = n as i32;
        let mut rng = Xorshift32::new();
        rng.reseed(0xBEEF_0000 | (self.params.seed as u32) | ((self.phrase as u32) << 24));

        for i in 0..MB_STEPS {
            let r = rng.next();
            if (r % 100) >= st.density as u32 && i != 0 {
                self.mel_raw[i] = REST;
                self.mel[i] = REST;
                self.mel_len[i] = 1;
                continue;
            }
            let span = (st.step as u32) * 2 + 1;
            deg += ((r >> 7) % span) as i32 - st.step as i32;
            deg = deg.clamp(0, (n * 2) as i32);
            let pitch = sc[(deg as usize) % n] as i32
                + 12 * (deg / n as i32)
                + (st.octave as i32) * 12;
            let mut len = if ((r >> 17) & 3) == 0 { 2u8 } else { 1u8 };
            if i + (len as usize) > MB_STEPS {
                len = 1;
            }
            self.mel_len[i] = len;
            self.mel_raw[i] = pitch as i8;
        }
        self.fit_melody_to_bar();
    }

    fn generate_bed(&mut self) {
        let st_idx = self.params.style.index();
        let st = &STYLES[st_idx];
        self.prog = ((self.params.seed >> 10) & 3) as usize;
        let mut rng = Xorshift32::new();
        rng.reseed(0xC0DE_0000 | ((self.params.seed >> 8) as u32));

        for i in 0..MB_STEPS {
            let r = rng.next();
            let mut kick = (st.kick >> i) & 1;
            let mut snare = (st.snare >> i) & 1;
            let mut hat = (st.hat >> i) & 1;
            if kick == 0 && (r % 100) < st.kick_add as u32 {
                kick = 1;
            }
            if snare == 0 && ((r >> 7) % 100) < st.snare_add as u32 && (i & 1) != 0 {
                snare = 1;
            }
            if hat != 0 && ((r >> 14) % 100) >= st.hat_den as u32 {
                hat = 0;
            }
            // Bit 3: subtle Memphis Phonk cowbell perc accent on off-beats
            let cowbell = if self.params.style == BandStyle::Phonk
                && (i == 2 || i == 6 || i == 10 || i == 14)
                && ((r >> 29) & 1) != 0
            {
                1u16
            } else {
                0u16
            };
            self.drm_base[i] = (kick | (snare << 1) | (hat << 2) | (cowbell << 3)) as u8;
            self.drm[i] = self.drm_base[i];
            self.chd[i] = ((st.chord_mask >> i) & 1) as u8;

            if kick != 0 || ((r >> 21) % 100) < st.bass_den as u32 {
                let chord = &PROGS[st_idx][self.prog][(i / 4) & 3];
                let mut root = chord.root as i32;
                if kick == 0 && ((r >> 27) & 1) != 0 {
                    let pick = 1 + (((r >> 28) & 1) as usize);
                    root += QUAL_CORE[chord.qual as usize][pick] as i32;
                }
                self.bas[i] = (root % 24) as i8;
            } else {
                self.bas[i] = REST;
            }
        }
    }

    fn generate_all(&mut self) {
        self.generate_bed();
        self.generate_melody();
    }

    fn drum_hit(&mut self, id: u8, lvl: f32) {
        if (id as usize) >= DR_NUM {
            return;
        }
        let mut pick = 0usize;
        let mut oldest = -1.0_f32;
        for (i, dv) in self.drum_voices.iter().enumerate() {
            if !dv.busy {
                pick = i;
                break;
            }
            if dv.t > oldest {
                oldest = dv.t;
                pick = i;
            }
        }
        self.drum_voices[pick].trigger(id, lvl, self.dt);
    }

    fn lead_voice_on(&mut self, note: i32, vel: u8) {
        if !(0..=127).contains(&note) {
            return;
        }
        let p = self.lead_patch;
        if p.glide != 0 {
            for k in 1..NLEAD {
                if self.lead_notes[k] >= 0 {
                    self.lead_notes[k] = -1;
                    self.lead_voices[k].amp.gate(false);
                    self.lead_voices[k].flt.gate(false);
                }
            }
            self.lead_notes[0] = note as i16;
            self.lead_age_ctr = self.lead_age_ctr.wrapping_add(1);
            self.lead_ages[0] = self.lead_age_ctr;
            self.lead_voices[0].note_on(&p, note, vel, self.dt);
            return;
        }

        let mut pick = 0usize;
        let mut best_c = 9u32;
        let mut best_age = u32::MAX;

        for k in 0..NLEAD {
            if self.lead_notes[k] == note as i16 {
                pick = k;
                best_c = 0;
                break;
            }
        }
        if best_c != 0 {
            for k in 0..NLEAD {
                let c = match self.lead_voices[k].amp.stage {
                    0 => 0,
                    4 => 1,
                    _ => 2,
                };
                if c < best_c || (c == best_c && self.lead_ages[k] < best_age) {
                    best_c = c;
                    best_age = self.lead_ages[k];
                    pick = k;
                }
            }
        }
        self.lead_notes[pick] = note as i16;
        self.lead_age_ctr = self.lead_age_ctr.wrapping_add(1);
        self.lead_ages[pick] = self.lead_age_ctr;
        self.lead_voices[pick].note_on(&p, note, vel, self.dt);
    }

    fn lead_voice_off(&mut self, note: i32) {
        for k in 0..NLEAD {
            if self.lead_notes[k] == note as i16 {
                self.lead_notes[k] = -1;
                self.lead_voices[k].amp.gate(false);
                self.lead_voices[k].flt.gate(false);
            }
        }
    }

    #[inline]
    fn push_midi(
        midi_out: &mut Option<&mut [BandMidiEvent]>,
        midi_count: &mut usize,
        sample_offset: u32,
        channel: u8,
        kind: BandMidiKind,
        note: u8,
        velocity: u8,
    ) {
        if let Some(buf) = midi_out.as_deref_mut() {
            if *midi_count < buf.len() {
                buf[*midi_count] = BandMidiEvent {
                    sample_offset,
                    channel,
                    kind,
                    note,
                    velocity,
                };
                *midi_count += 1;
            }
        }
    }

    fn step_fire(
        &mut self,
        step_len: f32,
        sample_offset: u32,
        midi_out: &mut Option<&mut [BandMidiEvent]>,
        midi_count: &mut usize,
    ) {
        let st_idx = self.params.style.index();
        let st = &STYLES[st_idx];
        let s = self.step;

        if s == 0 {
            let nph = match self.params.phrase_mode {
                PhraseMode::HoldA => 0u8,
                PhraseMode::HoldB => 1u8,
                PhraseMode::RotateAAAB => if (self.bar & 3) == 3 { 1u8 } else { 0u8 },
            };
            if nph != self.phrase {
                self.phrase = nph;
                self.generate_melody();
            } else {
                self.fit_melody_to_bar();
            }
            let is_fill_bar = self.params.phrase_mode == PhraseMode::RotateAAAB && (self.bar & 3) == 3;
            for i in 0..MB_STEPS {
                let fill_bit = if is_fill_bar && i >= 12 && (i & 1) != 0 { 2u8 } else { 0u8 };
                self.drm[i] = self.drm_base[i] | fill_bit;
            }
        }

        // End previous step's drum MIDI notes
        for i in 0..4 {
            if self.drum_pend[i] >= 0 {
                Self::push_midi(
                    midi_out,
                    midi_count,
                    sample_offset,
                    MIDI_CH_DRUMS,
                    BandMidiKind::NoteOff,
                    self.drum_pend[i] as u8,
                    0,
                );
                self.drum_pend[i] = -1;
            }
        }

        let dmask = self.drm[s];
        if (dmask & 1) != 0 {
            self.drum_hit(st.kick_id, 1.0);
            let gm = DRUMS[st.kick_id as usize].gm_note;
            self.drum_pend[0] = gm as i16;
            Self::push_midi(midi_out, midi_count, sample_offset, MIDI_CH_DRUMS, BandMidiKind::NoteOn, gm, 118);
        }
        if (dmask & 2) != 0 {
            self.drum_hit(st.snare_id, 0.86);
            let gm = DRUMS[st.snare_id as usize].gm_note;
            self.drum_pend[1] = gm as i16;
            Self::push_midi(midi_out, midi_count, sample_offset, MIDI_CH_DRUMS, BandMidiKind::NoteOn, gm, 102);
        }
        if (dmask & 4) != 0 {
            self.drum_hit(st.hat_id, 0.42);
            let gm = DRUMS[st.hat_id as usize].gm_note;
            self.drum_pend[2] = gm as i16;
            Self::push_midi(midi_out, midi_count, sample_offset, MIDI_CH_DRUMS, BandMidiKind::NoteOn, gm, 64);
        }
        if (dmask & 8) != 0 {
            self.drum_hit(DR_COWBELL, 0.36);
            let gm = DRUMS[DR_COWBELL as usize].gm_note;
            self.drum_pend[3] = gm as i16;
            Self::push_midi(midi_out, midi_count, sample_offset, MIDI_CH_DRUMS, BandMidiKind::NoteOn, gm, 76);
        }

        // Bass
        if self.bas[s] != REST {
            let bn = (36 + self.params.key_root as i32 + self.bas[s] as i32).clamp(12, 72);
            if self.bass_note >= 0 {
                Self::push_midi(
                    midi_out,
                    midi_count,
                    sample_offset,
                    MIDI_CH_BASS,
                    BandMidiKind::NoteOff,
                    self.bass_note as u8,
                    0,
                );
            }
            let bp = self.bass_patch;
            self.bass_voice.note_on(&bp, bn, 112, self.dt);
            self.bass_note = bn as i16;
            Self::push_midi(midi_out, midi_count, sample_offset, MIDI_CH_BASS, BandMidiKind::NoteOn, bn as u8, 112);
            self.bass_gate = (step_len * 0.9) as i32;
        }

        // Chords (4-voice polyphonic)
        if self.chd[s] != 0 {
            let chord = &PROGS[st_idx][self.prog][self.bar & 3];
            let count = QUAL_COUNT[chord.qual as usize];
            let iv = &QUAL_VOICING[chord.qual as usize];
            let root = 48 + self.params.key_root as i32 + chord.root as i32;
            let cp = self.chord_patch;

            for k in 0..NCHORD {
                if self.chord_notes[k] >= 0 {
                    self.chord_voices[k].amp.gate(false);
                    self.chord_voices[k].flt.gate(false);
                    Self::push_midi(
                        midi_out,
                        midi_count,
                        sample_offset,
                        MIDI_CH_CHORDS,
                        BandMidiKind::NoteOff,
                        self.chord_notes[k] as u8,
                        0,
                    );
                    self.chord_notes[k] = -1;
                }
                if k < count {
                    let cn = (root + iv[k] as i32).clamp(24, 96);
                    self.chord_notes[k] = cn as i16;
                    self.chord_voices[k].note_on(&cp, cn, 88, self.dt);
                    Self::push_midi(
                        midi_out,
                        midi_count,
                        sample_offset,
                        MIDI_CH_CHORDS,
                        BandMidiKind::NoteOn,
                        cn as u8,
                        88,
                    );
                }
            }
            self.chord_gate = (step_len * st.chord_len as f32) as i32;
        }

        // Lead (only when LeadAuto)
        if self.params.lead_mode == LeadMode::LeadAuto && self.mel[s] != REST {
            let n = (48 + self.params.key_root as i32 + self.mel[s] as i32).clamp(24, 108);
            if self.mel_note >= 0 {
                self.lead_voice_off(self.mel_note as i32);
                Self::push_midi(
                    midi_out,
                    midi_count,
                    sample_offset,
                    MIDI_CH_LEAD,
                    BandMidiKind::NoteOff,
                    self.mel_note as u8,
                    0,
                );
            }
            self.lead_voice_on(n, 104);
            Self::push_midi(midi_out, midi_count, sample_offset, MIDI_CH_LEAD, BandMidiKind::NoteOn, n as u8, 104);
            self.mel_note = n as i16;
            self.mel_gate =
                (step_len * self.mel_len[s] as f32 * st.note_len as f32 * 0.01).max(1.0) as i32;
        }
    }

    fn handle_event(&mut self, kind: SympEventKind) {
        match kind {
            SympEventKind::NoteOn { note, velocity } => {
                if velocity <= 0.0 {
                    self.lead_voice_off(note as i32);
                } else {
                    let vel = (velocity.clamp(0.0, 1.0) * 127.0).round() as u8;
                    self.lead_voice_on(note as i32, vel.max(1));
                }
            }
            SympEventKind::NoteOff { note } => {
                self.lead_voice_off(note as i32);
            }
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_mul = 2.0_f32.powf(semitones.clamp(-24.0, 24.0) / 12.0);
            }
            SympEventKind::ControlChange { cc: 123, .. } => {
                for k in 0..NLEAD {
                    self.lead_notes[k] = -1;
                    self.lead_voices[k].amp.gate(false);
                    self.lead_voices[k].flt.gate(false);
                }
            }
            _ => {}
        }
    }

    fn process_internal(
        &mut self,
        events: &[SympEvent],
        mut stems: Option<&mut BandStems<'_>>,
        mut midi_out: Option<&mut [BandMidiEvent]>,
        mix_l: &mut [f32],
        mix_r: &mut [f32],
    ) -> usize {
        let bank = wt_bank();
        let mut n = mix_l.len().min(mix_r.len());
        if let Some(ref s) = stems {
            n = n
                .min(s.drums.len())
                .min(s.bass.len())
                .min(s.chords.len())
                .min(s.lead.len());
        }

        let bpm = self.params.bpm.clamp(40.0, 240.0);
        let step_len = self.sample_rate * 15.0 / bpm;
        let delay_samples = ((60.0 / bpm) * self.delay_beats * self.sample_rate) as usize;
        let swing_frac = STYLES[self.params.style.index()].swing as f32 * 0.006;

        let dl = self.params.drum_level;
        let bl = self.params.bass_level;
        let cl = self.params.chord_level;
        let ll = self.params.lead_level;
        let delay_mix = self.params.delay_mix;
        let delay_fb = self.params.delay_feedback;
        let reverb_mix = self.params.reverb_mix;
        let reverb_decay = self.params.reverb_decay;
        let reverb_damp = self.reverb_damp;
        let target_gain = self.params.master_gain;

        let mut ev_idx = 0usize;
        let mut midi_count = 0usize;

        for i in 0..n {
            // Sample-accurate incoming MIDI/event dispatch
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= i {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }

            // Transport & 16th-note sequencer clock
            if self.params.playing {
                if self.first_step_pending {
                    self.first_step_pending = false;
                    self.step = 0;
                    self.step_acc = 0.0;
                    self.step_fire(step_len, i as u32, &mut midi_out, &mut midi_count);
                } else {
                    let sl = step_len
                        * if (self.step & 1) != 0 {
                            1.0 - swing_frac
                        } else {
                            1.0 + swing_frac
                        };
                    self.step_acc += 1.0;
                    if self.step_acc >= sl {
                        self.step_acc -= sl;
                        self.step = (self.step + 1) & 15;
                        if self.step == 0 {
                            self.bar = (self.bar + 1) & 3;
                        }
                        self.step_fire(step_len, i as u32, &mut midi_out, &mut midi_count);
                    }
                }
            }

            // Gate timers
            if self.mel_gate > 0 {
                self.mel_gate -= 1;
                if self.mel_gate == 0 && self.mel_note >= 0 {
                    let mn = self.mel_note as u8;
                    self.lead_voice_off(self.mel_note as i32);
                    Self::push_midi(
                        &mut midi_out,
                        &mut midi_count,
                        i as u32,
                        MIDI_CH_LEAD,
                        BandMidiKind::NoteOff,
                        mn,
                        0,
                    );
                    self.mel_note = -1;
                }
            }
            if self.chord_gate > 0 {
                self.chord_gate -= 1;
                if self.chord_gate == 0 {
                    for k in 0..NCHORD {
                        if self.chord_notes[k] >= 0 {
                            let cn = self.chord_notes[k] as u8;
                            self.chord_voices[k].amp.gate(false);
                            self.chord_voices[k].flt.gate(false);
                            Self::push_midi(
                                &mut midi_out,
                                &mut midi_count,
                                i as u32,
                                MIDI_CH_CHORDS,
                                BandMidiKind::NoteOff,
                                cn,
                                0,
                            );
                            self.chord_notes[k] = -1;
                        }
                    }
                }
            }
            if self.bass_gate > 0 {
                self.bass_gate -= 1;
                if self.bass_gate == 0 {
                    self.bass_voice.amp.gate(false);
                    self.bass_voice.flt.gate(false);
                    if self.bass_note >= 0 {
                        let bn = self.bass_note as u8;
                        Self::push_midi(
                            &mut midi_out,
                            &mut midi_count,
                            i as u32,
                            MIDI_CH_BASS,
                            BandMidiKind::NoteOff,
                            bn,
                            0,
                        );
                        self.bass_note = -1;
                    }
                }
            }

            // 1. Drums
            let mut dmix = 0.0_f32;
            let mut dmix_l = 0.0_f32;
            let mut dmix_r = 0.0_f32;
            for dv in &mut self.drum_voices {
                if dv.busy {
                    let s = dv.run(
                        self.dt,
                        self.k_hat,
                        self.k_cym,
                        self.k_imp,
                        self.a_snare,
                        self.a_clap,
                        self.a_snap,
                        self.a_cow,
                        &mut self.noise_rng,
                    ) * dl;
                    dmix += s;
                    // Subtle stereo placement: hats/cowbell slightly off-center, kick/snare dead center
                    let pan = match dv.id {
                        DR_HATC | DR_HATO => 0.18,
                        DR_COWBELL => -0.22,
                        DR_CLAP | DR_SNAP => -0.10,
                        _ => 0.0,
                    };
                    dmix_l += s * (1.0 - pan);
                    dmix_r += s * (1.0 + pan);
                }
            }

            // 2. Bass (mono low-end, dry from reverb)
            let b_raw = self.bass_voice.run(bank, &mut self.noise_rng, 1.0, self.sample_rate);
            let bmix = self.cr_bass.run(b_raw, self.bass_patch.crush) * bl;

            // 3. Chords (4-voice stereo spread)
            let mut cmix = 0.0_f32;
            let mut cmix_l = 0.0_f32;
            let mut cmix_r = 0.0_f32;
            for k in 0..NCHORD {
                let c = self.chord_voices[k].run(bank, &mut self.noise_rng, 1.0, self.sample_rate)
                    * cl
                    * 0.55;
                cmix += c;
                let p = CHORD_PAN[k];
                cmix_l += c * (1.0 - p);
                cmix_r += c * (1.0 + p);
            }

            // 4. Lead (6-voice poly with equal-power scaling)
            let mut live_lead = 0usize;
            let mut l_raw = 0.0_f32;
            for v in &mut self.lead_voices {
                if v.amp.stage != 0 {
                    live_lead += 1;
                    l_raw += v.run(bank, &mut self.noise_rng, self.pitch_bend_mul, self.sample_rate);
                }
            }
            let target_scale = LEAD_SCALE[live_lead.min(NLEAD)];
            self.lead_scale += (target_scale - self.lead_scale) * self.lead_scale_k;
            let lmix = self.cr_lead.run(l_raw, self.lead_patch.crush) * (ll * self.lead_scale);

            // Write dry pre-FX stems (normalized to match master headroom)
            if let Some(ref mut s) = stems {
                s.drums[i] = soft_limit(dmix * 0.45);
                s.bass[i] = soft_limit(bmix * 0.45);
                s.chords[i] = soft_limit(cmix * 0.45);
                s.lead[i] = soft_limit(lmix * 0.45);
            }

            // Send FX: Tempo-synced ping-pong delay (lead + light chord) & Plate Reverb (lead + chords + light drums)
            let (dly_l, dly_r) = self.delay.process(
                lmix * 0.85 + cmix_l * 0.20,
                lmix * 0.85 + cmix_r * 0.20,
                delay_samples,
                delay_fb,
            );
            let (rev_l, rev_r) = self.reverb.process(
                lmix * 0.70 + cmix_l * 0.55 + dmix_l * 0.16,
                lmix * 0.70 + cmix_r * 0.55 + dmix_r * 0.16,
                reverb_decay,
                reverb_damp,
            );

            // Stereo master bus + DC block + smoothed master gain + safety soft-limiter
            self.gain_now += (target_gain - self.gain_now) * self.gain_k;
            let sum_l = (dmix_l + bmix + cmix_l + lmix + dly_l * delay_mix + rev_l * reverb_mix)
                * 0.36
                * self.gain_now;
            let sum_r = (dmix_r + bmix + cmix_r + lmix + dly_r * delay_mix + rev_r * reverb_mix)
                * 0.36
                * self.gain_now;

            mix_l[i] = soft_limit(self.dc_l.process(sum_l));
            mix_r[i] = soft_limit(self.dc_r.process(sum_r));
        }

        // Flush any events with sample_offset >= n
        while ev_idx < events.len() {
            self.handle_event(events[ev_idx].kind);
            ev_idx += 1;
        }

        midi_count
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use std::{vec};
    use super::*;

    fn rms(buf: &[f32]) -> f32 {
        let e: f32 = buf.iter().map(|&s| s * s).sum();
        (e / buf.len().max(1) as f32).sqrt()
    }

    #[test]
    fn all_eight_styles_render_finite_bounded_audible_stereo_and_stems() {
        let sr = 48_000.0;
        let frames = 48_000; // 1.0 s — covers multiple 16th steps in every style (even 68 BPM)
        let block = 256;

        for preset in SympBandPreset::all() {
            let mut eng = SympBandEngine::from_preset(sr, preset);
            let mut mix_l = vec![0.0_f32; frames];
            let mut mix_r = vec![0.0_f32; frames];
            let mut drums = vec![0.0_f32; frames];
            let mut bass = vec![0.0_f32; frames];
            let mut chords = vec![0.0_f32; frames];
            let mut lead = vec![0.0_f32; frames];

            for pos in (0..frames).step_by(block) {
                let end = (pos + block).min(frames);
                let mut stems = BandStems {
                    drums: &mut drums[pos..end],
                    bass: &mut bass[pos..end],
                    chords: &mut chords[pos..end],
                    lead: &mut lead[pos..end],
                };
                eng.process_stems(&[], &mut stems, &mut mix_l[pos..end], &mut mix_r[pos..end]);
            }

            let mut peak = 0.0_f32;
            for (&l, &r) in mix_l.iter().zip(mix_r.iter()) {
                assert!(l.is_finite() && r.is_finite(), "Non-finite output in {}", preset.name);
                peak = peak.max(l.abs()).max(r.abs());
            }
            assert!(peak <= 1.0, "Limiter violated in {}: peak={peak}", preset.name);

            let rms_l = rms(&mix_l);
            let rms_r = rms(&mix_r);
            assert!(rms_l > 0.02 && rms_r > 0.02, "Master too quiet in {}: L={rms_l}, R={rms_r}", preset.name);

            assert!(rms(&drums) > 0.005, "Drums silent in {}", preset.name);
            assert!(rms(&bass) > 0.005, "Bass silent in {}", preset.name);
            assert!(rms(&chords) > 0.005, "Chords silent in {}", preset.name);
            assert!(rms(&lead) > 0.005, "Lead silent in {}", preset.name);
        }
    }

    #[test]
    fn seed_determinism_across_instances_and_after_reset() {
        let sr = 48_000.0;
        let frames = 8192;
        let preset = SympBandPreset::goth_postpunk();

        let mut a = SympBandEngine::from_preset(sr, preset);
        let mut b = SympBandEngine::from_preset(sr, preset);

        let mut al = vec![0.0_f32; frames];
        let mut ar = vec![0.0_f32; frames];
        let mut bl = vec![0.0_f32; frames];
        let mut br = vec![0.0_f32; frames];

        a.process(&[], &mut al, &mut ar);
        b.process(&[], &mut bl, &mut br);
        assert_eq!(al, bl, "Left channel diverged between identical (style, seed) instances");
        assert_eq!(ar, br, "Right channel diverged between identical (style, seed) instances");

        // Reset `a` and replay: must be bit-identical
        a.reset();
        let mut rl = vec![0.0_f32; frames];
        let mut rr = vec![0.0_f32; frames];
        a.process(&[], &mut rl, &mut rr);
        assert_eq!(al, rl, "Left channel diverged after reset()");
        assert_eq!(ar, rr, "Right channel diverged after reset()");
    }

    #[test]
    fn reroll_melody_changes_lead_while_preserving_drums_bass_and_chords() {
        let sr = 48_000.0;
        let frames = 24_000; // 0.5 s
        let preset = SympBandPreset::hyper_pop_glitch();

        let mut a = SympBandEngine::from_preset(sr, preset);
        let mut d1 = vec![0.0_f32; frames];
        let mut b1 = vec![0.0_f32; frames];
        let mut c1 = vec![0.0_f32; frames];
        let mut l1 = vec![0.0_f32; frames];
        let mut ml1 = vec![0.0_f32; frames];
        let mut mr1 = vec![0.0_f32; frames];
        {
            let mut stems = BandStems { drums: &mut d1, bass: &mut b1, chords: &mut c1, lead: &mut l1 };
            a.process_stems(&[], &mut stems, &mut ml1, &mut mr1);
        }

        let old_seed = a.params().seed;
        let new_seed = a.reroll_melody();
        assert_eq!(new_seed & 0xFF00, old_seed & 0xFF00, "High byte (bed) must stay unchanged");
        assert_ne!(new_seed & 0x00FF, old_seed & 0x00FF, "Low byte (melody) must change");

        // Verify bed arrays are bit-for-bit identical against an un-rerolled instance
        let b = SympBandEngine::from_preset(sr, preset);
        assert_eq!(a.drm_base, b.drm_base, "Drum pattern must be untouched by reroll_melody()");
        assert_eq!(a.bas, b.bas, "Bassline must be untouched by reroll_melody()");
        assert_eq!(a.chd, b.chd, "Chord rhythm must be untouched by reroll_melody()");
        assert_eq!(a.prog, b.prog, "Chord progression must be untouched by reroll_melody()");

        a.reset();
        let mut d2 = vec![0.0_f32; frames];
        let mut b2 = vec![0.0_f32; frames];
        let mut c2 = vec![0.0_f32; frames];
        let mut l2 = vec![0.0_f32; frames];
        let mut ml2 = vec![0.0_f32; frames];
        let mut mr2 = vec![0.0_f32; frames];
        {
            let mut stems = BandStems { drums: &mut d2, bass: &mut b2, chords: &mut c2, lead: &mut l2 };
            a.process_stems(&[], &mut stems, &mut ml2, &mut mr2);
        }

        // Bass and chords have 0 noise in Hyper Pop, so they are literally bit-identical!
        assert_eq!(b1, b2, "Bass stem changed after reroll_melody()");
        assert_eq!(c1, c2, "Chord stem changed after reroll_melody()");

        // Lead stem must measurably differ!
        let lead_diff: f32 = l1.iter().zip(l2.iter()).map(|(x, y)| (x - y).abs()).sum();
        assert!(lead_diff > 1.0, "Lead stem did not change after reroll_melody(): diff={lead_diff}");
    }

    #[test]
    fn lead_yours_mutes_auto_lead_and_plays_incoming_midi() {
        let sr = 48_000.0;
        let frames = 16_384;
        let mut preset = SympBandPreset::phonk_tape();
        preset.params.lead_mode = LeadMode::LeadYours;

        // 1. With no incoming MIDI, lead stem must be completely silent while bed plays
        let mut eng = SympBandEngine::from_preset(sr, preset);
        let mut drums = vec![0.0_f32; frames];
        let mut bass = vec![0.0_f32; frames];
        let mut chords = vec![0.0_f32; frames];
        let mut lead = vec![0.0_f32; frames];
        let mut ml = vec![0.0_f32; frames];
        let mut mr = vec![0.0_f32; frames];
        {
            let mut stems = BandStems {
                drums: &mut drums,
                bass: &mut bass,
                chords: &mut chords,
                lead: &mut lead,
            };
            eng.process_stems(&[], &mut stems, &mut ml, &mut mr);
        }
        assert_eq!(rms(&lead), 0.0, "Auto lead must be silent in LeadYours mode");
        assert!(rms(&drums) > 0.01 && rms(&bass) > 0.01, "Backing band must still play in LeadYours");

        // 2. With incoming MIDI NoteOn chord, lead stem plays loudly!
        eng.reset();
        let evs = [
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 69, velocity: 0.9 } },
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 72, velocity: 0.85 } },
            SympEvent { sample_offset: 8192, kind: SympEventKind::NoteOff { note: 69 } },
        ];
        {
            let mut stems = BandStems {
                drums: &mut drums,
                bass: &mut bass,
                chords: &mut chords,
                lead: &mut lead,
            };
            eng.process_stems(&evs, &mut stems, &mut ml, &mut mr);
        }
        assert!(rms(&lead) > 0.03, "Incoming MIDI notes must sound on lead stem in LeadYours mode");
    }

    #[test]
    fn emits_four_channel_band_midi_events() {
        let sr = 48_000.0;
        let frames = 48_000;
        let mut eng = SympBandEngine::from_preset(sr, SympBandPreset::schranz_warehouse());
        let mut out_l = vec![0.0_f32; frames];
        let mut out_r = vec![0.0_f32; frames];
        let mut midi_buf = [BandMidiEvent {
            sample_offset: 0,
            channel: 0,
            kind: BandMidiKind::NoteOff,
            note: 0,
            velocity: 0,
        }; 512];

        let count = eng.process_with_midi(&[], &mut midi_buf, &mut out_l, &mut out_r);
        assert!(count > 16, "Expected sequencer MIDI events, got {count}");

        let emitted = &midi_buf[..count];
        assert!(emitted.iter().any(|e| e.channel == MIDI_CH_LEAD && e.kind == BandMidiKind::NoteOn));
        assert!(emitted.iter().any(|e| e.channel == MIDI_CH_BASS && e.kind == BandMidiKind::NoteOn));
        assert!(emitted.iter().any(|e| e.channel == MIDI_CH_CHORDS && e.kind == BandMidiKind::NoteOn));
        assert!(emitted.iter().any(|e| e.channel == MIDI_CH_DRUMS && e.kind == BandMidiKind::NoteOn));
    }

    #[test]
    fn sample_rate_invariance_48k_and_96k_and_prime_block_invariance() {
        let preset = SympBandPreset::dream_pop_haze();

        // 48 kHz vs 96 kHz over identical 0.5 s wall-clock duration
        let mut e48 = SympBandEngine::from_preset(48_000.0, preset);
        let mut l48 = vec![0.0_f32; 24_000];
        let mut r48 = vec![0.0_f32; 24_000];
        e48.process(&[], &mut l48, &mut r48);

        let mut e96 = SympBandEngine::from_preset(96_000.0, preset);
        let mut l96 = vec![0.0_f32; 48_000];
        let mut r96 = vec![0.0_f32; 48_000];
        e96.process(&[], &mut l96, &mut r96);

        let rms48 = rms(&l48);
        let rms96 = rms(&l96);
        let ratio = (rms96 / rms48).max(rms48 / rms96);
        assert!(
            ratio < 1.25,
            "RMS diverged across 48k ({rms48}) vs 96k ({rms96}), ratio={ratio}"
        );
        assert_eq!(
            e48.current_step(),
            e96.current_step(),
            "Sequencer step clock drifted between 48 kHz and 96 kHz"
        );

        // Prime block-size invariance at 48 kHz
        let total = 4096usize;
        let mut ref_eng = SympBandEngine::from_preset(48_000.0, preset);
        let mut ref_l = vec![0.0_f32; total];
        let mut ref_r = vec![0.0_f32; total];
        ref_eng.process(&[], &mut ref_l, &mut ref_r);

        let primes = [1usize, 3, 7, 13, 37, 113, 257, 512];
        let mut chunk_eng = SympBandEngine::from_preset(48_000.0, preset);
        let mut chunk_l = vec![0.0_f32; total];
        let mut chunk_r = vec![0.0_f32; total];
        let mut pos = 0;
        let mut pi = 0;
        while pos < total {
            let len = primes[pi % primes.len()].min(total - pos);
            pi += 1;
            chunk_eng.process(&[], &mut chunk_l[pos..pos + len], &mut chunk_r[pos..pos + len]);
            pos += len;
        }
        assert_eq!(ref_l, chunk_l, "Prime block-size invariance violated on L");
        assert_eq!(ref_r, chunk_r, "Prime block-size invariance violated on R");
    }
}
