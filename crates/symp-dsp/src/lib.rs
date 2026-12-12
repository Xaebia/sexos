// SPDX-License-Identifier: GPL-3.0-only
//! Project SYMP — Zero-dependency, zero-allocation physical & modal modeling DSP core.

#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;
#[cfg(test)]
extern crate std;

pub mod no_std_math;

pub mod acoustic_v2;
pub mod analog;
pub mod apex;
pub mod band;
pub mod body_ir;
pub mod bow;
pub mod bowed_v3;
pub mod bowed_v6;
pub mod brass;
pub mod chip_fm4;
pub mod chipbox;
pub mod cinema_westcoast;
pub mod coupled_bodies;
pub mod ddsp_neural;
pub mod fami8;
pub mod fdtd_plate;
pub mod fm6_pro;
pub mod fm_drums;
pub mod freyja;
pub mod freyja_presets;
pub mod fx_bubblegum;
pub mod fx_dynamics;
pub mod fx_filter;
pub mod fx_modulation;
pub mod fx_presets_imported;
pub mod fx_rack;
pub mod fx_reverb;
pub mod fx_spatial;
pub mod fx_studio_analog;
pub mod granular_world;
pub mod keys_strings;
pub mod md_fm;
pub mod modal;
pub mod modal_physics;
pub mod obx;
pub mod opl3;
pub mod piano_pluck_v3;
pub mod poly5_pro;
pub mod poly5_pro_presets;
pub mod poly5_sysex;
pub mod presets_imported;
pub mod primitives;
pub mod rng;
pub mod sax;
pub mod semimod;
pub mod semimod_presets;
pub mod simd_core;
pub mod smoother;
pub mod sms;
pub mod sms_v5;
pub mod space;
pub mod strings_bass;
pub mod swtd_drums_fx;
pub mod swtd_poly;
pub mod swtd_spectral;
pub mod swtd_wave2;
pub mod swtd_wave3;
pub mod violin;
pub mod vocal_chaos_fx;
pub mod waveguide;
pub mod wavetable;
pub mod winds;
pub mod winds_v3;

#[cfg(test)]
mod gauntlet;

pub use acoustic_v2::{
    AcousticV2Model, AcousticV2Preset, SympAcousticV2Engine, ACOUSTIC_V2_PARAM_SPECS,
    CELLO_V2_MODEL, TROMBONE_V2_MODEL, TRUMPET_V2_MODEL, VIOLIN_V2_MODEL,
};
pub use analog::{
    MonoDOscSpec, MonoDPreset, MonoDWave, Poly5Preset, Poly5Revision, Poly5Wave, Poly60ChorusMode,
    Poly60HpfMode, Poly60Preset, SympMonoDEngine, SympPoly5Engine, SympPoly60Engine,
    TransistorLadder,
};
pub use apex::{
    ApexFilterModel, ApexOscAWave, ApexOscBMode, ApexPreset, SympApexEngine, APEX_FACTORY_PRESETS,
    APEX_MAX_VOICES, APEX_PARAM_COUNT, APEX_PARAM_SPECS, APEX_PRESET_COUNT,
};
pub use band::{
    BandMidiEvent, BandMidiKind, BandParams, BandStems, BandStyle, LeadMode, PhraseMode,
    SympBandEngine, SympBandPreset, MIDI_CH_BASS, MIDI_CH_CHORDS, MIDI_CH_DRUMS, MIDI_CH_LEAD,
};
pub use bowed_v6::{
    BowedV6Kind, SympBowedV6Engine, BOWED_V6_PARAM_COUNT, BOWED_V6_PARAM_SPECS,
    BOWED_V6_PRESET_COUNT,
};
pub use brass::{BrassEngine, BrassProfile, BrassVoice};
pub use chip_fm4::{
    parse_tfi_patch_bytes, Fm4ConsoleFilter, Fm4DacMode, Fm4LayerPreset, Fm4OpPreset, Fm4Preset,
    SympFm4Engine, FM4_FACTORY_PRESETS, FM4_MAX_VOICES, FM4_PARAM_COUNT, FM4_PARAM_SPECS,
    FM4_PRESET_COUNT,
};
pub use chipbox::{
    ChipArch, ChipArpMode, ChipBoxPreset, SympChipBoxEngine, CHIPBOX_MAX_VOICES,
    CHIPBOX_PARAM_COUNT, CHIPBOX_PARAM_SPECS, CHIPBOX_PRESETS, CHIPBOX_PRESET_COUNT,
};
pub use cinema_westcoast::{
    SympChoirEngine, SympDreadEngine, SympImpactEngine, SympWestCoastEngine,
};
pub use coupled_bodies::{
    Coupled4Preset, CoupledBodyKind, CouplingGraph, SympCoupled4Engine, COUPLED4_PARAM_COUNT,
    COUPLED4_PARAM_SPECS, COUPLED4_PRESETS, COUPLED4_PRESET_COUNT,
};
pub use fami8::{
    mix_2a03_dac, Fami8ArpMode, Fami8DpcmProgram, Fami8Duty, Fami8NoiseMode, Fami8Preset,
    Fami8SfxMacro, SympFami8Engine, FAMI8_CPU_CLOCK_HZ, FAMI8_PARAM_COUNT, FAMI8_PARAM_SPECS,
    FAMI8_PRESETS, FAMI8_PRESET_COUNT,
};
pub use fm6_pro::*;
pub use fm_drums::{
    DrumKitPreset, Fm6Algorithm, Fm6OpParams, Fm6Preset, SympDrumsEngine, SympFm6Engine,
};
pub use freyja::{
    parse_odin_patch_bytes, FreyjaFilterMode, FreyjaModDest, FreyjaModSlot, FreyjaModSource,
    FreyjaOscMode, FreyjaPreset, SympFreyjaEngine,
};
pub use fx_bubblegum::{
    BubblegumMode, BubblegumPreset, LfoShape, SympBubblegum, BUBBLEGUM_PARAM_COUNT,
    BUBBLEGUM_PARAM_SPECS, BUBBLEGUM_PRESETS, BUBBLEGUM_PRESET_COUNT,
};
pub use fx_dynamics::{
    DynamicsMode, DynamicsPreset, SympDynamics, DYNAMICS_PARAM_COUNT, DYNAMICS_PARAM_SPECS,
    DYNAMICS_PRESETS, DYNAMICS_PRESET_COUNT,
};
pub use fx_filter::{
    FilterLabPreset, FilterLabType, FilterRouting, SympFilterLab, FILTERLAB_PARAM_COUNT,
    FILTERLAB_PARAM_SPECS, FILTERLAB_PRESETS, FILTERLAB_PRESET_COUNT, FILTERLAB_SLOTS,
};
pub use fx_modulation::{
    SwirlMode, SwirlPreset, SympSwirl, SWIRL_MAX_PHASER_STAGES, SWIRL_PARAM_COUNT,
    SWIRL_PARAM_SPECS, SWIRL_PRESETS, SWIRL_PRESET_COUNT,
};
pub use fx_presets_imported::{
    ImportedFxPreset, IMPORTED_DYNAMICS_PRESETS, IMPORTED_FILTERLAB_PRESETS,
    IMPORTED_GATEVERB_PRESETS, IMPORTED_SWARM_PRESETS, IMPORTED_SWIRL_PRESETS,
    IMPORTED_THR_GUITAR_PRESETS,
};
pub use fx_rack::{
    FxReverbMode, SympConsoleStrip, SympFxRack, SympGrainDelay, SympHallReverb, SympSpace16,
};
pub use fx_reverb::{
    GateVerbMode, GateVerbPreset, SympGateVerb, GATEVERB_PARAM_COUNT, GATEVERB_PARAM_SPECS,
    GATEVERB_PRESETS, GATEVERB_PRESET_COUNT,
};
pub use fx_spatial::{
    SwarmMode, SwarmParam, SwarmPreset, SympSwarm, MAX_SWARM_VOICES, SWARM_PARAMS,
    SWARM_PARAM_COUNT, SWARM_PRESETS, SWARM_PRESET_COUNT,
};
pub use fx_studio_analog::*;
pub use obx::{
    ObxLfoTarget, ObxPreset, ObxWave, SympObxEngine, OBX_FACTORY_PRESETS, OBX_MAX_VOICES,
    OBX_PARAM_COUNT, OBX_PARAM_SPECS, OBX_PRESET_COUNT,
};
pub use opl3::*;
pub use granular_world::{
    CloudPreset, CloudSource, SympCloudEngine, SympWorldEngine, WorldInstrument, WorldPreset,
    MAX_GRAINS,
};
pub use keys_strings::{
    AmpHead, ElecBassPreset, ElecBassStyle, GrandPreset, GuitarArticulation, GuitarPreset,
    PickupPosition, SympElecBassEngine, SympGrandEngine, SympGuitarEngine, SympTineEngine,
    TinePreset,
};
pub use md_fm::{
    apply_dac_revision, eval_log_fm_op, BoardFilter, ClockRegion, ConsoleFmOp, ConsoleFmPreset,
    DacRevision, PsgNoiseMode, PsgNoiseRate, SnPsg, SympConsoleFmEngine, CONSOLE_FM_MAX_VOICES,
    CONSOLE_FM_NTSC_RATE_HZ, CONSOLE_FM_PAL_RATE_HZ, CONSOLE_FM_PARAM_COUNT,
    CONSOLE_FM_PARAM_SPECS, CONSOLE_FM_PRESETS, CONSOLE_FM_PRESET_COUNT, EXP_POW_TABLE,
    LOG_SIN_TABLE,
};
pub use modal_physics::{
    CollideParams, CollidePreset, CollideScale, CouplingMode, ModalBodyModel, ResonatorParams,
    ResonatorPreset, SympCollideEngine, SympResonatorEngine,
};
pub use primitives::{
    Adaa1Tanh, Adaa2Tanh, CytomicSvf, MacroBank, MacroRoute, MsegEnv, MsegPoint, PlateReverb,
    PolyBlepOsc, SrDcBlocker, SvfMode, MACRO_BANK_COUNT, MACRO_BANK_MAX_ROUTES, MSEG_MAX_POINTS,
};
pub use sax::{SaxEngine, SaxProfile, SaxVoice};
pub use semimod::*;
pub use simd_core::{
    AdaptiveOversampler2x, F32x4, F32x8, SimdCytomicSvf4, SimdCytomicSvf8, SimdModalBank64,
    SimdPolyBlep4, VoiceSleepGate,
};
pub use sms::{SmsEngine, SmsModelData, SmsVoice, TENOR_SAX_MODEL};
pub use sms_v5::{
    SmsV5Instrument, SympSmsV5Engine, SMS_V5_PARAM_COUNT, SMS_V5_PARAM_SPECS, SMS_V5_PRESET_COUNT,
};
pub use strings_bass::{
    BassPlayStyle, BassPreset, StringModel, StringPlayMode, StringsPreset, SympBassEngine,
    SympBassModel, SympStringsEngine,
};
pub use swtd_drums_fx::{
    SympChaosDrumsEngine, SympPump, SympSteamPercEngine, SympTapeCat, SympTimeZone,
};
pub use swtd_poly::{
    SympAcid101Engine, SympBinauralGEngine, SympMuse8Engine, SympOffworldEngine, SympSub37Engine,
    SympSupersaw98Engine,
};
pub use swtd_spectral::{
    SympChordRunEngine, SympDigital990Engine, SympGrainPianoEngine, SympMonsoonEngine,
    SympVoidDroneEngine,
};
pub use swtd_wave2::{
    SympHydrateEngine, SympParaphonic4Engine, SympRewind, SympSlideXY, SympSyncopEngine,
};
pub use swtd_wave3::{
    SympHarmonicXYEngine, SympHypersawEngine, SympNordicA1Engine, SympOaseEngine,
    SympSolariumEngine, SympSuperlovaEngine,
};
pub use symp_model::{
    ParamId, ParamSpec, ParamValues, PresetMeta, SympEffect, SympEvent, SympEventKind,
    SympInstrument, SympTelemetry,
};
pub use violin::{BowedViolinVoice, SympEngine};
pub use wavetable::{SympWaveEngine, WarpMode, WavePreset, WaveTableKind, Wavetable};
pub use winds::{
    BrassMuteMode, SaxPreset, SympBrassParams, SympSaxEngine, SympSaxParams, SympTromboneEngine,
    SympTrumpetEngine, TrombonePreset, TrumpetPreset,
};
pub use bowed_v3::{
    BowedArticulation, BowedInstrument, BowedV3Preset, SympBowedV3Engine, BOWED_V3_PARAM_COUNT,
    BOWED_V3_PARAM_SPECS, BOWED_V3_PRESET_COUNT,
};
pub use piano_pluck_v3::{
    PipaPluckPreset, SympPipaPluckEngine, SympUnsampledGrandEngine, UnsampledGrandPreset,
    PIPA_PLUCK_PARAM_SPECS, PIPA_PLUCK_PRESETS, UNSAMPLED_GRAND_PARAM_SPECS,
    UNSAMPLED_GRAND_PRESETS,
};
pub use vocal_chaos_fx::{
    GutterChaosPreset, IronInductorPreset, SympGutterChaosEngine, SympIronInductor,
    SympVocalTractEngine, VocalTractPreset, GUTTER_CHAOS_PARAM_COUNT, GUTTER_CHAOS_PARAM_SPECS,
    GUTTER_CHAOS_PRESETS, GUTTER_CHAOS_PRESET_COUNT, IRON_INDUCTOR_PARAM_COUNT,
    IRON_INDUCTOR_PARAM_SPECS, IRON_INDUCTOR_PRESETS, IRON_INDUCTOR_PRESET_COUNT,
    VOCAL_TRACT_PARAM_COUNT, VOCAL_TRACT_PARAM_SPECS, VOCAL_TRACT_PRESETS,
    VOCAL_TRACT_PRESET_COUNT,
};
pub use winds_v3::{
    BoreGeometry, BoreProfile, SympWindsV3Engine, WindsV3Exciter, WindsV3Model, WindsV3Mute,
    WindsV3Preset, WINDS_V3_PARAM_COUNT, WINDS_V3_PARAM_SPECS, WINDS_V3_PRESET_COUNT,
};
pub use body_ir::{
    bowed_acoustic_profile, bowed_body_ir_48k, ddsp_preset_profile, grand_piano_acoustic_profile,
    grand_piano_ir_48k, winds_acoustic_profile, winds_body_ir_48k, AcousticTargetProfile,
    BodyIrConvolver, PitchSyncResidualShaper, ResidualShaperParams, DDSP_ATTACK_KNOTS,
    DDSP_RESIDUAL_BANDS, DDSP_TILT_BANDS, DEFAULT_IR_TAPS_48K, MAX_ACTIVE_IR_TAPS,
    MAX_IR_TAPS_48K,
};
pub use ddsp_neural::{
    parse_sympddsp_v2_into, parse_sympddsp_weights, preset_mlp_weights, DdspMlpDecoder,
    DdspMlpWeights, DdspPreset, DdspV2Profile, DdspWeightError, SympDdspEngine, DDSP_HARMONICS,
    DDSP_MAX_VOICES, DDSP_NOISE_BANDS, DDSP_PARAM_COUNT, DDSP_PARAM_SPECS, DDSP_PRESET_COUNT,
    SYMPDDSP_BYTE_LEN, SYMPDDSP_MAGIC, SYMPDDSP_V2_ATTACK_KNOTS, SYMPDDSP_V2_FIXED_FLOATS,
    SYMPDDSP_V2_HEADER_LEN, SYMPDDSP_V2_MAGIC, SYMPDDSP_V2_MAX_IR_TAPS, SYMPDDSP_V2_MIN_IR_TAPS,
    SYMPDDSP_V2_RESIDUAL_BANDS, SYMPDDSP_V2_TILT_BANDS, SYMPDDSP_V2_VERSION, SYMPDDSP_VERSION,
};
pub use fdtd_plate::{
    FdtdBoundary, FdtdExciterKind, FdtdGrid16x16, FdtdPlatePreset, FdtdStepParams,
    SympFdtdPlateEngine, FDTD_GRID_CELLS, FDTD_GRID_N, FDTD_MAX_VOICES, FDTD_PLATE_PARAM_COUNT,
    FDTD_PLATE_PARAM_SPECS, FDTD_PLATE_PRESETS, FDTD_PLATE_PRESET_COUNT,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    /// Thread-local counting global allocator used to enforce hard zero-allocation
    /// on the audio thread inside `SympEngine::process()`.
    struct CountingAlloc;

    std::thread_local! {
        static TRACKING: Cell<bool> = const { Cell::new(false) };
        static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    }

    unsafe impl GlobalAlloc for CountingAlloc {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            TRACKING.with(|t| {
                if t.get() {
                    ALLOC_COUNT.with(|c| c.set(c.get() + 1));
                }
            });
            System.alloc(layout)
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            TRACKING.with(|t| {
                if t.get() {
                    ALLOC_COUNT.with(|c| c.set(c.get() + 1));
                }
            });
            System.dealloc(ptr, layout)
        }
    }

    #[global_allocator]
    static GLOBAL: CountingAlloc = CountingAlloc;

    pub(crate) fn assert_zero_allocs(label: &str, f: impl FnOnce()) {
        ALLOC_COUNT.with(|c| c.set(0));
        TRACKING.with(|t| t.set(true));
        f();
        TRACKING.with(|t| t.set(false));
        let allocs = ALLOC_COUNT.with(|c| c.get());
        assert_eq!(allocs, 0, "{label} performed {allocs} heap allocations!");
    }

    #[test]
    fn bowed_violin_oscillates_cleanly_with_zero_audio_thread_allocations() {
        let mut engine = SympEngine::new(48_000.0);
        let mut out_l = [0.0_f32; 64];
        let mut out_r = [0.0_f32; 64];

        let note_on = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note: 69, // A4 = 440 Hz
                velocity: 0.85,
            },
        }];

        // Engage strict zero-allocation tracking on this thread across 500 blocks (~667 ms)
        ALLOC_COUNT.with(|c| c.set(0));
        TRACKING.with(|t| t.set(true));

        let mut peak = 0.0_f32;
        let mut energy = 0.0_f32;
        for blk in 0..500 {
            let evs: &[SympEvent] = if blk == 0 { &note_on } else { &[] };
            engine.process(evs, &mut out_l, &mut out_r);
            for &s in &out_l {
                assert!(s.is_finite(), "Non-finite sample detected!");
                peak = peak.max(s.abs());
                energy += s * s;
            }
        }

        TRACKING.with(|t| t.set(false));
        let allocs = ALLOC_COUNT.with(|c| c.get());

        assert_eq!(allocs, 0, "Audio thread performed {} heap allocations!", allocs);
        let rms = (energy / (500.0 * 64.0)).sqrt();
        assert!(rms > 0.02, "Expected audible bowed oscillation, got RMS={rms}");
        assert!(peak <= 1.0, "Limiter violated: peak={peak}");
    }

    #[test]
    fn engine_is_bit_deterministic_across_replays() {
        let mut a = SympEngine::new(48_000.0);
        let mut b = SympEngine::new(48_000.0);
        let events = [
            SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn {
                    note: 62,
                    velocity: 0.78,
                },
            },
            SympEvent {
                sample_offset: 32,
                kind: SympEventKind::ControlChange {
                    cc: 11,
                    value: 0.9,
                },
            },
        ];

        let mut al = [0.0_f32; 128];
        let mut ar = [0.0_f32; 128];
        let mut bl = [0.0_f32; 128];
        let mut br = [0.0_f32; 128];

        a.process(&events, &mut al, &mut ar);
        b.process(&events, &mut bl, &mut br);

        assert_eq!(al, bl, "Left channel diverged between identical deterministic runs");
        assert_eq!(ar, br, "Right channel diverged between identical deterministic runs");
    }

    #[test]
    fn french_horn_oscillates_cleanly_with_zero_audio_thread_allocations() {
        let mut horn = BrassEngine::new(48_000.0, BrassProfile::FrenchHorn);
        let mut out_l = [0.0_f32; 64];
        let mut out_r = [0.0_f32; 64];

        let note_on = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note: 60, // C4
                velocity: 0.85,
            },
        }];

        ALLOC_COUNT.with(|c| c.set(0));
        TRACKING.with(|t| t.set(true));

        let mut peak = 0.0_f32;
        let mut energy = 0.0_f32;
        for blk in 0..500 {
            let evs: &[SympEvent] = if blk == 0 { &note_on } else { &[] };
            horn.process(evs, &mut out_l, &mut out_r);
            for &s in &out_l {
                assert!(s.is_finite(), "Non-finite horn sample detected!");
                peak = peak.max(s.abs());
                energy += s * s;
            }
        }

        TRACKING.with(|t| t.set(false));
        let allocs = ALLOC_COUNT.with(|c| c.get());
        assert_eq!(allocs, 0, "Horn audio thread performed {allocs} allocations!");
        let rms = (energy / (500.0 * 64.0)).sqrt();
        assert!(rms > 0.015, "Expected audible horn oscillation, got RMS={rms}");
        assert!(peak <= 1.0, "Limiter violated: peak={peak}");
    }

    #[test]
    fn tenor_sax_oscillates_cleanly_with_zero_audio_thread_allocations() {
        let mut sax = SaxEngine::new(48_000.0, SaxProfile::TenorSax);
        let mut out_l = [0.0_f32; 64];
        let mut out_r = [0.0_f32; 64];

        let note_on = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note: 58, // Bb3
                velocity: 0.82,
            },
        }];

        ALLOC_COUNT.with(|c| c.set(0));
        TRACKING.with(|t| t.set(true));

        let mut peak = 0.0_f32;
        let mut energy = 0.0_f32;
        for blk in 0..500 {
            let evs: &[SympEvent] = if blk == 0 { &note_on } else { &[] };
            sax.process(evs, &mut out_l, &mut out_r);
            for &s in &out_l {
                assert!(s.is_finite(), "Non-finite sax sample detected!");
                peak = peak.max(s.abs());
                energy += s * s;
            }
        }

        TRACKING.with(|t| t.set(false));
        let allocs = ALLOC_COUNT.with(|c| c.get());
        assert_eq!(allocs, 0, "Sax audio thread performed {allocs} allocations!");
        let rms = (energy / (500.0 * 64.0)).sqrt();
        assert!(rms > 0.015, "Expected audible sax oscillation, got RMS={rms}");
        assert!(peak <= 1.0, "Limiter violated: peak={peak}");
    }

    #[test]
    fn sms_tenor_sax_renders_cleanly_with_zero_audio_thread_allocations() {
        let mut sms = SmsEngine::tenor_sax(48_000.0);
        let mut out_l = [0.0_f32; 64];
        let mut out_r = [0.0_f32; 64];

        let note_on = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note: 62, // D4
                velocity: 0.85,
            },
        }];

        ALLOC_COUNT.with(|c| c.set(0));
        TRACKING.with(|t| t.set(true));

        let mut peak = 0.0_f32;
        let mut energy = 0.0_f32;
        for blk in 0..500 {
            let evs: &[SympEvent] = if blk == 0 { &note_on } else { &[] };
            sms.process(evs, &mut out_l, &mut out_r);
            for &s in &out_l {
                assert!(s.is_finite(), "Non-finite SMS sample detected!");
                peak = peak.max(s.abs());
                energy += s * s;
            }
        }

        TRACKING.with(|t| t.set(false));
        let allocs = ALLOC_COUNT.with(|c| c.get());
        assert_eq!(allocs, 0, "SMS audio thread performed {allocs} allocations!");
        let rms = (energy / (500.0 * 64.0)).sqrt();
        assert!(rms > 0.02, "Expected audible SMS sax, got RMS={rms}");
        assert!(peak <= 1.0, "Limiter violated: peak={peak}");
    }

    #[test]
    fn gate5_symp_wave_zero_audio_thread_allocations() {
        let mut wt = SympWaveEngine::new(48_000.0, WavePreset::cyber_lead());
        let mut out_l = [0.0_f32; 64];
        let mut out_r = [0.0_f32; 64];

        let chord = [
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 60, velocity: 0.85 } },
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 64, velocity: 0.80 } },
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 67, velocity: 0.80 } },
        ];

        ALLOC_COUNT.with(|c| c.set(0));
        TRACKING.with(|t| t.set(true));

        let mut peak = 0.0_f32;
        let mut energy = 0.0_f32;
        for blk in 0..500 {
            let evs: &[SympEvent] = if blk == 0 { &chord } else { &[] };
            wt.process(evs, &mut out_l, &mut out_r);
            for (&l, &r) in out_l.iter().zip(out_r.iter()) {
                assert!(l.is_finite() && r.is_finite());
                peak = peak.max(l.abs()).max(r.abs());
                energy += l * l + r * r;
            }
        }

        TRACKING.with(|t| t.set(false));
        let allocs = ALLOC_COUNT.with(|c| c.get());
        assert_eq!(allocs, 0, "SYMP Wave audio thread performed {allocs} allocations!");
        let rms = (energy / (500.0 * 128.0)).sqrt();
        assert!(rms > 0.03, "Expected audible SYMP Wave chord, got RMS={rms}");
        assert!(peak <= 1.0, "Limiter violated: peak={peak}");
    }

    #[test]
    fn all_16_symp_instruments_control_surface_presets_and_zero_trademarks() {
        const SR: f32 = 48_000.0_f32;
        macro_rules! check_engine {
            ($name:ident, $ctor:expr) => {{
                #[inline(never)]
                fn $name() {
                    let mut eng = $ctor;
                    verify_instrument_surface_and_trademarks(&mut eng);
                }
                $name();
            }};
        }
        check_engine!(check_wave, SympWaveEngine::new(SR, WavePreset::cyber_lead()));
        check_engine!(check_poly60, SympPoly60Engine::new(SR, Poly60Preset::synthwave_pluck()));
        check_engine!(check_monod, SympMonoDEngine::new(SR, MonoDPreset::sub_bass_1971()));
        check_engine!(check_poly5, SympPoly5Engine::new(SR, Poly5Preset::blade_swell()));
        check_engine!(check_tine, SympTineEngine::new(SR, TinePreset::neo_soul_butter()));
        check_engine!(check_grand, SympGrandEngine::new(SR, GrandPreset::concert_grand()));
        check_engine!(check_guitar, SympGuitarEngine::new(SR, GuitarPreset::humbucker_vintage()));
        check_engine!(check_bass, SympBassEngine::new(SR, BassPreset::split_coil_70s()));
        check_engine!(check_fm6, SympFm6Engine::new(SR, Fm6Preset::epiano_1()));
        check_engine!(check_drums, SympDrumsEngine::new(SR, DrumKitPreset::studio_maple()));
        check_engine!(check_cloud, SympCloudEngine::new(SR, CloudPreset::glass_cathedral()));
        check_engine!(check_world, SympWorldEngine::new(SR, WorldPreset::samurai_shakuhachi()));
        check_engine!(check_trombone, SympTromboneEngine::new(SR, TrombonePreset::orchestral_tenor()));
        check_engine!(check_trumpet, SympTrumpetEngine::new(SR, TrumpetPreset::concert_bb()));
        check_engine!(check_sax, SympSaxEngine::new(SR, SaxPreset::tenor_jazz()));
        check_engine!(check_strings, SympStringsEngine::new(SR, StringsPreset::solo_violin()));
    }

    #[inline(never)]
    fn verify_instrument_surface_and_trademarks(inst: &mut dyn SympInstrument) {
        const FORBIDDEN: &[&str] = &[
            "swam", "modo", "stradivari", "guarneri", "steinway", "yamaha", "selmer",
            "vincent bach", "bach", "c.g. conn", "conn", "spitfire", "vsl", "kontakt",
            "pianoteq", "juno", "moog", "prophet", "rhodes", "dx7", "fender",
            "les paul", "p-bass", "j-bass", "miles", "wurlitzer", "marshall",
            "ampeg", "suitcase",
        ];

        fn contains_forbidden_token(text: &str, bad: &str) -> bool {
            let lower = text.to_ascii_lowercase();
            let bad_lower = bad.to_ascii_lowercase();
            let text_tokens: std::vec::Vec<&str> = lower
                .split(|c: char| !c.is_ascii_alphanumeric())
                .filter(|s| !s.is_empty())
                .collect();
            let bad_tokens: std::vec::Vec<&str> = bad_lower
                .split(|c: char| !c.is_ascii_alphanumeric())
                .filter(|s| !s.is_empty())
                .collect();
            if bad_tokens.is_empty() || text_tokens.len() < bad_tokens.len() {
                return false;
            }
            text_tokens
                .windows(bad_tokens.len())
                .any(|w| w == bad_tokens.as_slice())
        }

        // Verify ASCII word-bounded matching avoids false positives like "connect" for "conn"
        assert!(!contains_forbidden_token("Harmonic Connect Disconnect", "conn"));
        assert!(contains_forbidden_token("C.G. Conn Trumpet", "conn"));
        assert!(contains_forbidden_token("C.G. Conn Trumpet", "c.g. conn"));
        assert!(contains_forbidden_token("Vincent Bach Brass", "vincent bach"));
        assert!(!contains_forbidden_token("Playback Engine", "bach"));

        let check_clean = |label: &str, text: &str| {
            for &bad in FORBIDDEN {
                assert!(
                    !contains_forbidden_token(text, bad),
                    "Forbidden trademark '{bad}' found in {label}: '{text}'"
                );
            }
        };

        let mut out_l = [0.0_f32; 64];
        let mut out_r = [0.0_f32; 64];
        let note_on = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn { note: 36, velocity: 0.85 },
        }];
        let note_mid = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn { note: 60, velocity: 0.85 },
        }];

        let id = inst.instrument_id();
        let name = inst.display_name();
        check_clean("instrument_id", id);
        check_clean("display_name", name);
        check_clean("category", inst.category());

        let specs = inst.param_specs();
        assert!(
            specs.len() >= 10,
            "{name} has only {} params (< 10)",
            specs.len()
        );

        // Verify every parameter round-trips cleanly with 0 heap allocations
        ALLOC_COUNT.with(|c| c.set(0));
        TRACKING.with(|t| t.set(true));
        for spec in specs {
            let test_val = if spec.is_stepped {
                spec.clamp((spec.min + spec.max) * 0.5)
            } else {
                spec.clamp(spec.min + (spec.max - spec.min) * 0.37)
            };
            inst.set_param(spec.id, test_val);
            let got = inst.get_param(spec.id);
            assert!(
                (got - test_val).abs() <= 1e-3,
                "{name} param {} ('{}') round-trip failed: set={test_val}, got={got}",
                spec.id,
                spec.name
            );
        }
        TRACKING.with(|t| t.set(false));
        let param_allocs = ALLOC_COUNT.with(|c| c.get());
        assert_eq!(param_allocs, 0, "{name} set_param/get_param performed {param_allocs} allocations");

        for spec in specs {
            check_clean("param_name", spec.name);
        }

        // Verify every factory preset loads with 0 allocs and renders finite, bounded audio
        let pcount = inst.preset_count();
        assert!(pcount >= 8, "{name} has only {pcount} presets (< 8)");

        for idx in 0..pcount {
            let meta = inst.preset_meta(idx);
            check_clean("preset_name", meta.name);
            check_clean("preset_category", meta.category);
            check_clean("preset_author", meta.author);

            ALLOC_COUNT.with(|c| c.set(0));
            TRACKING.with(|t| t.set(true));

            inst.load_preset(idx);
            let evs = if id == "org.symp.drums" || id == "org.symp.bass" {
                &note_on
            } else {
                &note_mid
            };
            let mut peak = 0.0_f32;
            for blk in 0..16 {
                let e: &[SympEvent] = if blk == 0 { evs } else { &[] };
                inst.process(e, &mut out_l, &mut out_r);
                for (&l, &r) in out_l.iter().zip(out_r.iter()) {
                    assert!(
                        l.is_finite() && r.is_finite(),
                        "{name} preset '{}' produced non-finite output",
                        meta.name
                    );
                    peak = peak.max(l.abs()).max(r.abs());
                }
            }

            TRACKING.with(|t| t.set(false));
            let allocs = ALLOC_COUNT.with(|c| c.get());
            assert_eq!(
                allocs, 0,
                "{name} preset '{}' load_preset/process performed {allocs} allocations!",
                meta.name
            );
            assert!(
                peak <= 1.0,
                "{name} preset '{}' exceeded peak 1.0: peak={peak}",
                meta.name
            );
        }
    }

    #[test]
    fn v3_and_ddsp_engines_control_surface_presets_and_zero_trademarks() {
        let sr = 48_000.0_f32;
        #[inline(never)]
        fn check_bowed(sr: f32) {
            let mut eng = std::boxed::Box::new(SympBowedV3Engine::new(sr, BowedInstrument::Violin));
            verify_instrument_surface_and_trademarks(eng.as_mut());
        }
        #[inline(never)]
        fn check_winds(sr: f32) {
            let mut eng = std::boxed::Box::new(SympWindsV3Engine::new(sr));
            verify_instrument_surface_and_trademarks(eng.as_mut());
        }
        #[inline(never)]
        fn check_grand(sr: f32) {
            let mut eng = std::boxed::Box::new(SympUnsampledGrandEngine::new(
                sr,
                UnsampledGrandPreset::concert_grand_9ft(),
            ));
            verify_instrument_surface_and_trademarks(eng.as_mut());
        }
        #[inline(never)]
        fn check_ddsp(sr: f32) {
            let mut eng = std::boxed::Box::new(SympDdspEngine::new(sr, DdspPreset::SoloViolinNeural));
            verify_instrument_surface_and_trademarks(eng.as_mut());
        }
        check_bowed(sr);
        check_winds(sr);
        check_grand(sr);
        check_ddsp(sr);
    }
}
