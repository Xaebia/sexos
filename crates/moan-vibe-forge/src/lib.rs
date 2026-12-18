// SPDX-License-Identifier: GPL-3.0-only
//! Runtime AI plugin & synth forge for Moan Studio and SexOS SASOS.
//!
//! - **100% `#![no_std]` Core (`opcodes`, `vm`, `watchdog`):** Register/DAG bytecode
//!   DSP VM with bounded forward-only jumps, per-frame fuel enforcement, denormal
//!   and non-finite sanitization, `16_000..=192_000` Hz sample-rate safety, and
//!   SexOS SASOS PKU arena integration (`VibeForgePkuHost`).
//! - **Host Traits (`host`, `std`):** `VibeForgeInstrument` (`BlockInstrument`,
//!   16-voice polyphonic) and `VibeForgeEffect` (`BlockEffect`, `PLUGIN_BLOCK = 128`,
//!   64 parameters, `takes_settings() == false`).
//! - **Closed-Loop Refinement (`analyzer`, `refine`, `std`):** Offline RIFF WAV
//!   preview rendering, radix-2 FFT, 32-band log spectrogram, `TimbreMetrics`,
//!   `match_audio` / `match_partials` / `match_harmonics`, and `refine_params`.
//! - **Live 8-Slot A/B Test Bin (`test_bin`, `std`):** Lock-free atomic slot
//!   switching with 10 ms equal-power crossfades and zero audio-thread allocations.
//! - **Portable `.moanforge` Bundles & Prompt Compiler (`bundle`, `compiler`, `std`).**

#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

extern crate alloc;

#[cfg(test)]
extern crate std;

pub mod opcodes;
pub mod vm;
pub mod watchdog;

#[cfg(feature = "std")]
pub mod engine_traits {
    //! Clean-room SexOS-compatible host block traits matching `prowave_engine::{BlockEffect, BlockInstrument}`.

    /// Frames a hosted effect processes per block (`128` frames = 2.67 ms at 48 kHz).
    pub const PLUGIN_BLOCK: usize = 128;
    /// Synthetic controller number for 14-bit MIDI pitch bend (`0..=16383`, center `8192`).
    pub const PITCH_BEND_CONTROL: u8 = 128;

    /// Real-time stereo audio effect trait (zero heap allocations in `process` / `set_param`).
    pub trait BlockEffect: Send {
        fn set_param(&mut self, index: usize, norm: f32);
        fn process(&mut self, in_l: &[f32], in_r: &[f32], out_l: &mut [f32], out_r: &mut [f32]);
        fn latency_samples(&self) -> usize {
            0
        }
        fn reset(&mut self);
        fn takes_settings(&self) -> bool {
            true
        }
        fn boxed_clone(&self) -> Option<alloc::boxed::Box<dyn BlockEffect>> {
            None
        }
        fn set_offline(&mut self, _offline: bool) {}
    }

    /// Real-time polyphonic software instrument trait (zero heap allocations in callbacks).
    pub trait BlockInstrument: Send {
        fn note_on(&mut self, pitch: u8, vel: u8);
        fn note_off(&mut self, pitch: u8);
        fn control(&mut self, number: u8, value: u16);
        fn set_param(&mut self, index: usize, value: f32);
        fn load_preset(&mut self, preset: usize);
        fn all_notes_off(&mut self);
        fn reset(&mut self);
        fn render_block(&mut self, left: &mut [f32], right: &mut [f32]);
    }
}

#[cfg(feature = "std")]
pub mod analyzer;
#[cfg(feature = "std")]
pub mod bundle;
#[cfg(feature = "std")]
pub mod compiler;
#[cfg(feature = "std")]
pub mod host;
#[cfg(feature = "std")]
pub mod refine;
#[cfg(feature = "std")]
pub mod test_bin;

pub use opcodes::{
    validate_program, ForgeKind, ForgeOp, ForgeParamSpec, ForgePreset, ForgeProgram,
    ForgeSvfMode, OscWaveform, ParamCurve, ValidationError, VmParamBounds, DEFAULT_FUEL_LIMIT,
    MAX_DELAYS, MAX_DELAY_SAMPLES, MAX_ENVS, MAX_FILTERS, MAX_OPS, MAX_OSCS, MAX_SAMPLE_RATE,
    MIN_SAMPLE_RATE, NUM_PARAMS, NUM_REGS,
};
pub use vm::{
    midi_note_to_hz, ProcessOutcome, VibeForgeVm, VmDelayLine, VmEnvState, VmFilterState,
    VmOscState,
};
pub use watchdog::{StandaloneCycleWatchdog, VibeForgePkuHost, ARENA_EVENTS, ARENA_FRAMES};

#[cfg(feature = "std")]
pub use analyzer::{
    analyze_timbre, compute_spectrogram_32, encode_stereo_wav_i16, fft_radix2, match_audio,
    match_harmonics, match_partials, render_preview_f32, render_preview_wav, HarmonicMatchReport,
    MatchReport, PartialMatchReport, Spectrogram32, TimbreMetrics,
};
#[cfg(feature = "std")]
pub use bundle::{
    fnv1a_64, BundleError, MoanForgeBundle, MAX_BUNDLE_BYTES, MOANFORGE_FORMAT_VERSION,
};
#[cfg(feature = "std")]
pub use compiler::{compile_prompt, compile_prompt_with_presets};
#[cfg(feature = "std")]
pub use engine_traits::{BlockEffect, BlockInstrument, PITCH_BEND_CONTROL, PLUGIN_BLOCK};
#[cfg(feature = "std")]
pub use host::{VibeForgeEffect, VibeForgeInstrument, MAX_VOICES};
#[cfg(feature = "std")]
pub use refine::{refine_params, RefinementResult, RefinementTarget};
#[cfg(feature = "std")]
pub use test_bin::{TestBin, VibeForgeSlot, TEST_BIN_SLOTS};

#[cfg(test)]
mod tests {
    use super::*;
    use core::cell::Cell;
    use moan_core::sasos_sandbox::{CycleCounter, DomainCallOutcome, DomainFault, FaultPolicy};
    use crate::engine_traits::{BlockEffect, BlockInstrument, PITCH_BEND_CONTROL, PLUGIN_BLOCK};
    use std::alloc::{GlobalAlloc, Layout, System};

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

    fn assert_zero_allocs(label: &str, f: impl FnOnce()) {
        ALLOC_COUNT.with(|c| c.set(0));
        TRACKING.with(|t| t.set(true));
        f();
        TRACKING.with(|t| t.set(false));
        let count = ALLOC_COUNT.with(|c| c.get());
        assert_eq!(count, 0, "{label} performed {count} heap allocations!");
    }

    struct MockClock {
        cycles: Cell<u64>,
    }

    impl MockClock {
        const fn new(start: u64) -> Self {
            Self {
                cycles: Cell::new(start),
            }
        }
        fn advance(&self, delta: u64) {
            self.cycles.set(self.cycles.get().wrapping_add(delta));
        }
    }

    impl CycleCounter for MockClock {
        fn read_cycles(&self) -> u64 {
            self.cycles.get()
        }
    }

    #[test]
    fn static_validator_rejects_invalid_programs() {
        let valid = compile_prompt("warm wavefolded West Coast pluck");
        assert!(validate_program(&valid).is_ok());

        // 1. Backward jump rejected
        let mut back_jump = valid.clone();
        back_jump.ops.push(ForgeOp::JumpForwardIfGate {
            gate_reg: 0,
            target_pc: 0,
        });
        assert!(matches!(
            validate_program(&back_jump),
            Err(ValidationError::BackwardOrOobJump { .. })
        ));

        // 2. OOB register rejected
        let mut oob_reg = valid.clone();
        oob_reg.ops[0] = ForgeOp::LoadConst {
            dst: 32,
            value: 1.0,
        };
        assert!(matches!(
            validate_program(&oob_reg),
            Err(ValidationError::InvalidRegister { reg: 32, .. })
        ));

        // 3. NaN constant rejected
        let mut nan_const = valid.clone();
        nan_const.ops[0] = ForgeOp::LoadConst {
            dst: 0,
            value: f32::NAN,
        };
        assert!(matches!(
            validate_program(&nan_const),
            Err(ValidationError::NonFiniteConstant { .. })
        ));

        // 4. Exceeding MAX_OPS rejected
        let mut too_long = valid.clone();
        too_long.ops = vec![ForgeOp::LoadConst { dst: 0, value: 0.0 }; MAX_OPS + 1];
        assert!(matches!(
            validate_program(&too_long),
            Err(ValidationError::ProgramTooLong { .. })
        ));

        // 5. Zero fuel limit rejected
        let mut zero_fuel = valid;
        zero_fuel.fuel_limit = 0;
        assert_eq!(
            validate_program(&zero_fuel),
            Err(ValidationError::ZeroFuelLimit)
        );
    }

    #[test]
    fn forward_jump_executes_and_terminates_cleanly() {
        let program = ForgeProgram {
            id: "test.jump".to_string(),
            name: "Jump Test".to_string(),
            kind: ForgeKind::Effect,
            param_meta: Vec::new(),
            ops: vec![
                ForgeOp::LoadMidiGate { dst: 0 },
                ForgeOp::LoadConst { dst: 1, value: 0.25 },
                ForgeOp::JumpForwardIfGate {
                    gate_reg: 0,
                    target_pc: 4,
                },
                ForgeOp::LoadConst { dst: 1, value: 0.75 },
                ForgeOp::MixOutL { src: 1 },
                ForgeOp::MixOutR { src: 1 },
            ],
            fuel_limit: 32,
        };
        assert!(validate_program(&program).is_ok());

        let mut vm = VibeForgeVm::new(48_000.0);
        let in_l = [0.0_f32; 16];
        let in_r = [0.0_f32; 16];
        let mut out_l = [0.0_f32; 16];
        let mut out_r = [0.0_f32; 16];

        // Gate low -> executes pc 3 (0.75)
        vm.set_gate(false);
        vm.process_quantum(&program, &in_l, &in_r, &mut out_l, &mut out_r);
        assert!((out_l[0] - 0.75).abs() < 1e-6);

        // Gate high -> jumps to pc 4 (keeps 0.25)
        vm.set_gate(true);
        vm.process_quantum(&program, &in_l, &in_r, &mut out_l, &mut out_r);
        assert!((out_l[0] - 0.25).abs() < 1e-6);
    }

    #[test]
    fn zero_alloc_audio_paths_with_counting_alloc() {
        let inst_prog = compile_prompt("acid resonant ladder bass");
        let fx_prog = compile_prompt("tape saturator");

        let mut inst = VibeForgeInstrument::new(inst_prog.clone(), 48_000.0).unwrap();
        let mut fx = VibeForgeEffect::new(fx_prog.clone(), 48_000.0).unwrap();
        let mut bin = TestBin::new(48_000.0);
        bin.load_slot(0, compile_prompt("warm tape saturator")).unwrap();
        bin.load_slot(1, compile_prompt("resonant ladder filter fx")).unwrap();

        let mut pku = VibeForgePkuHost::new(1, 500_000, FaultPolicy::DryPass);
        let mut vm = VibeForgeVm::new(48_000.0);
        vm.load_program_meta(&fx_prog);
        vm.snap_params();

        let in_l = [0.2_f32; PLUGIN_BLOCK];
        let in_r = [-0.2_f32; PLUGIN_BLOCK];
        let mut out_l = [0.0_f32; PLUGIN_BLOCK];
        let mut out_r = [0.0_f32; PLUGIN_BLOCK];

        assert_zero_allocs("VibeForge audio callbacks", || {
            inst.note_on(48, 110);
            inst.control(PITCH_BEND_CONTROL, 10_000);
            inst.set_param(0, 0.45);
            for _ in 0..8 {
                inst.render_block(&mut out_l, &mut out_r);
            }
            inst.note_off(48);
            inst.render_block(&mut out_l, &mut out_r);

            fx.set_param(0, 0.6);
            fx.process(&in_l, &in_r, &mut out_l, &mut out_r);

            bin.select_slot(1);
            for _ in 0..8 {
                bin.process(&in_l, &in_r, &mut out_l, &mut out_r);
            }

            let clock = MockClock::new(0);
            let _ = pku.process_sandboxed(&mut vm, &fx_prog, &in_l, &in_r, &mut out_l, &mut out_r, &clock);
        });
    }

    #[test]
    fn fuel_watchdog_and_pku_fault_isolation() {
        let mut prog = compile_prompt("tape saturator");
        prog.fuel_limit = 3; // too small for the full program

        let mut vm = VibeForgeVm::new(48_000.0);
        let in_l = [0.5_f32; 64];
        let in_r = [-0.5_f32; 64];
        let mut out_l = [0.0_f32; 64];
        let mut out_r = [0.0_f32; 64];

        let outcome = vm.process_quantum(&prog, &in_l, &in_r, &mut out_l, &mut out_r);
        assert!(outcome.fuel_tripped);
        assert!(vm.fuel_exhausted_count() >= 64);

        // PKU host catches fuel exhaustion and trips FaultPolicy::DryPass
        let mut pku = VibeForgePkuHost::new(7, 100_000, FaultPolicy::DryPass);
        let clock = MockClock::new(0);
        let dom_out = pku.process_sandboxed(&mut vm, &prog, &in_l, &in_r, &mut out_l, &mut out_r, &clock);
        assert_eq!(dom_out, DomainCallOutcome::Faulted(DomainFault::PluginError(-1)));
        assert!(pku.domain().is_bypassed());
        assert!((out_l[0] - 0.5).abs() < 1e-6);
        assert!((out_r[0] + 0.5).abs() < 1e-6);

        // NaN output injection caught by arena.output_is_finite()
        let ok_prog = compile_prompt("tape saturator");
        let mut pku2 = VibeForgePkuHost::new(8, 100_000, FaultPolicy::Quarantine);
        let dom_nan = pku2.process_sandboxed_checked(
            &mut vm,
            &ok_prog,
            &in_l,
            &in_r,
            &mut out_l,
            &mut out_r,
            &clock,
            |arena| {
                arena.out_left[3] = f32::NAN;
                Ok(())
            },
        );
        assert_eq!(dom_nan, DomainCallOutcome::Faulted(DomainFault::NonFiniteOutput));
        assert!(pku2.domain().is_quarantined());
        assert!(!pku2.reset_bypass());
        assert!(out_l.iter().all(|&s| s == 0.0));

        // Cycle budget overrun trips soft-bypass after consecutive overruns
        let mut pku3 = VibeForgePkuHost::new(9, 1_000, FaultPolicy::DryPass);
        let slow_clock = MockClock::new(0);
        for _ in 0..2 {
            let _ = pku3.process_sandboxed_checked(
                &mut vm,
                &ok_prog,
                &in_l,
                &in_r,
                &mut out_l,
                &mut out_r,
                &slow_clock,
                |_| {
                    slow_clock.advance(5_000);
                    Ok(())
                },
            );
        }
        assert!(pku3.domain().is_bypassed());
    }

    #[test]
    fn sample_rate_clamping_and_delay_safety() {
        let prog = compile_prompt("stereo feedback delay fx");
        let mut vm = VibeForgeVm::new(48_000.0);
        vm.load_program_meta(&prog);
        vm.snap_params();

        for sr in [8_000.0, 16_000.0, 44_100.0, 48_000.0, 96_000.0, 192_000.0, 384_000.0] {
            vm.set_sample_rate(sr);
            assert!(vm.sample_rate() >= MIN_SAMPLE_RATE);
            assert!(vm.sample_rate() <= MAX_SAMPLE_RATE);
            // Set huge delay tap normalized to 1.0 -> must stay safely within MAX_DELAY_SAMPLES
            vm.set_param(0, 1.0);
            vm.set_param(1, 1.0);
            let in_l = [0.3_f32; 128];
            let in_r = [-0.3_f32; 128];
            let mut out_l = [0.0_f32; 128];
            let mut out_r = [0.0_f32; 128];
            let res = vm.process_quantum(&prog, &in_l, &in_r, &mut out_l, &mut out_r);
            assert!(!res.fuel_tripped);
            assert!(out_l.iter().chain(out_r.iter()).all(|s| s.is_finite()));
        }
    }

    #[test]
    fn block_instrument_and_effect_contracts() {
        let (prog, presets) = compile_prompt_with_presets("warm wavefolded West Coast pluck");
        let mut inst = VibeForgeInstrument::new(prog, 48_000.0)
            .unwrap()
            .with_presets(presets);
        inst.set_bpm(135.0);
        inst.load_preset(1);

        // Trigger 16 simultaneous polyphonic voices
        for n in 48..64 {
            inst.note_on(n, 100);
        }
        assert_eq!(inst.active_voice_count(), 16);

        let mut l = [0.0_f32; PLUGIN_BLOCK];
        let mut r = [0.0_f32; PLUGIN_BLOCK];
        inst.render_block(&mut l, &mut r);
        assert!(l.iter().chain(r.iter()).all(|s| s.is_finite()));
        let rms = (l.iter().map(|x| x * x).sum::<f32>() / PLUGIN_BLOCK as f32).sqrt();
        assert!(rms > 1e-4, "expected audible polyphonic output, got rms={rms}");

        // Effect contract: 64 params, takes_settings == false, boxed_clone == Some
        let fx_prog = compile_prompt("tape saturator");
        let mut fx = VibeForgeEffect::new(fx_prog, 48_000.0)
            .unwrap()
            .with_latency(4);
        assert!(!fx.takes_settings());
        assert_eq!(fx.latency_samples(), 4);
        assert!(fx.boxed_clone().is_some());
        fx.set_param(63, 0.5);
        let in_l = [0.4_f32; PLUGIN_BLOCK];
        let in_r = [0.4_f32; PLUGIN_BLOCK];
        fx.process(&in_l, &in_r, &mut l, &mut r);
        assert!(l.iter().all(|s| s.is_finite() && s.abs() > 0.01));
    }

    #[test]
    fn analyzer_wav_metrics_and_refinement() {
        let mut prog = compile_prompt("acid resonant ladder bass");
        let wav = render_preview_wav(&prog, &[45], 0.35, 48_000);
        assert!(wav.len() > 44);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");

        // Self-similarity & partial matching on synthetic reference
        let sr = 48_000u32;
        let len = 24_000usize;
        let f0 = 220.0_f32;
        let reference: Vec<f32> = (0..len)
            .map(|i| {
                let t = i as f32 / sr as f32;
                0.5 * (std::f32::consts::TAU * f0 * t).sin()
                    + 0.25 * (std::f32::consts::TAU * 2.0 * f0 * t).sin()
                    + 0.125 * (std::f32::consts::TAU * 3.0 * f0 * t).sin()
            })
            .collect();

        let self_match = match_audio(&reference, &reference, sr);
        assert!(self_match.similarity > 0.99, "self_match={}", self_match.similarity);

        let partial_rep = match_partials(&reference, &[(220.0, 0.5), (440.0, 0.25), (660.0, 0.125)], sr);
        assert!(partial_rep.score > 0.75, "partial_rep={:?}", partial_rep);
        assert_eq!(partial_rep.matched_partials, 3);

        let harm_rep = match_harmonics(&reference, f0, &[1.0, 0.5, 0.25], sr);
        assert!(harm_rep.score > 0.75, "harm_rep={:?}", harm_rep);

        let spec = compute_spectrogram_32(&reference, sr);
        assert!(!spec.frames.is_empty());

        let metrics = analyze_timbre(&reference, sr);
        assert!(metrics.spectral_centroid_hz > 150.0);
        assert!(metrics.harmonicity_ratio > 0.5);

        // Refinement target: push program cutoff/drive toward brighter reference metrics
        let target = RefinementTarget::Harmonics {
            f0_hz: 110.0,
            harmonic_amps: vec![1.0, 0.7, 0.5, 0.35, 0.25],
            sample_rate: 48_000,
            midi_note: 45,
            duration_secs: 0.25,
        };
        let res = refine_params(&mut prog, &target, 16);
        assert!(res.final_score >= res.initial_score);
        assert!(res.iterations > 0);
    }

    #[test]
    fn test_bin_8_slots_click_free_crossfade() {
        let mut bin = TestBin::new(48_000.0);
        let p0 = compile_prompt("tape saturator");
        let p1 = compile_prompt("resonant ladder filter fx");
        bin.load_slot(0, p0).unwrap();
        bin.load_slot(1, p1).unwrap();
        bin.load_slot(7, compile_prompt("stereo delay fx")).unwrap();
        assert!(bin.slot(7).is_some());

        let handle = bin.active_slot_handle();
        let in_l = [0.35_f32; 128];
        let in_r = [-0.35_f32; 128];
        let mut out_l = [0.0_f32; 128];
        let mut out_r = [0.0_f32; 128];

        // Warm up slot 0
        for _ in 0..4 {
            bin.process(&in_l, &in_r, &mut out_l, &mut out_r);
        }
        let pre_switch_last = out_l[127];

        // Switch atomically to slot 1 -> triggers 10ms (480 samples) equal-power crossfade
        handle.store(1, std::sync::atomic::Ordering::Release);
        bin.process(&in_l, &in_r, &mut out_l, &mut out_r);
        assert!(bin.is_crossfading());
        let first_xfade_sample = out_l[0];
        assert!(
            (first_xfade_sample - pre_switch_last).abs() < 0.15,
            "crossfade start jumped too much: {pre_switch_last} -> {first_xfade_sample}"
        );

        // Finish crossfade (384 more samples >= 480)
        for _ in 0..4 {
            bin.process(&in_l, &in_r, &mut out_l, &mut out_r);
        }
        assert!(!bin.is_crossfading());
        assert!(out_l.iter().all(|s| s.is_finite()));
    }

    #[test]
    fn moanforge_bundle_roundtrip_and_malformed_rejection() {
        let (prog, presets) = compile_prompt_with_presets("warm dual osc pad");
        let bundle = MoanForgeBundle::from_program(&prog, "warm dual osc pad", presets).unwrap();
        let bytes = bundle.to_json_bytes().unwrap();
        let decoded = MoanForgeBundle::from_json_bytes(&bytes).unwrap();
        assert_eq!(bundle, decoded);

        // 1. Payload > MAX_BUNDLE_BYTES rejected
        let oversized = vec![b' '; MAX_BUNDLE_BYTES + 1];
        assert!(matches!(
            MoanForgeBundle::from_json_bytes(&oversized),
            Err(BundleError::TooLarge { .. })
        ));

        // 2. Checksum tampering rejected
        let mut tampered = bundle.clone();
        tampered.checksum_fnv64 ^= 0xDEAD_BEEF;
        let tampered_bytes = serde_json::to_vec(&tampered).unwrap();
        assert!(matches!(
            MoanForgeBundle::from_json_bytes(&tampered_bytes),
            Err(BundleError::ChecksumMismatch { .. })
        ));

        // 3. Unsupported version rejected
        let mut bad_ver = bundle.clone();
        bad_ver.format_version = 99;
        bad_ver.checksum_fnv64 = bad_ver.compute_checksum().unwrap();
        let bad_ver_bytes = serde_json::to_vec(&bad_ver).unwrap();
        assert!(matches!(
            MoanForgeBundle::from_json_bytes(&bad_ver_bytes),
            Err(BundleError::UnsupportedVersion(99))
        ));

        // 4. Too many params (> 64) rejected
        let mut too_many_params = bundle.clone();
        too_many_params.params = vec![ForgeParamSpec::default(); NUM_PARAMS + 1];
        too_many_params.checksum_fnv64 = too_many_params.compute_checksum().unwrap();
        let tmp_bytes = serde_json::to_vec(&too_many_params).unwrap();
        assert!(matches!(
            MoanForgeBundle::from_json_bytes(&tmp_bytes),
            Err(BundleError::Validation(ValidationError::TooManyParams { .. }))
        ));

        // 5. Invalid bytecode inside bundle rejected
        let mut bad_ops = bundle;
        bad_ops.bytecode.push(ForgeOp::JumpForwardIfGate {
            gate_reg: 0,
            target_pc: 0,
        });
        bad_ops.checksum_fnv64 = bad_ops.compute_checksum().unwrap();
        let bad_ops_bytes = serde_json::to_vec(&bad_ops).unwrap();
        assert!(matches!(
            MoanForgeBundle::from_json_bytes(&bad_ops_bytes),
            Err(BundleError::Validation(ValidationError::BackwardOrOobJump { .. }))
        ));
    }

    #[test]
    fn zero_trademark_strings_in_compiler_and_sources() {
        let forbidden = [
            "buchla",
            "serge",
            "moog",
            "ableton",
            "vital",
            "vcv",
            "plogue",
            "bidule",
            "mutable instruments",
            "plaits",
            "braids",
            "rings",
            "clouds",
            "beads",
            "elements",
        ];

        let prompts = [
            "warm wavefolded West Coast pluck",
            "acid resonant ladder bass",
            "tape saturator",
            "west coast wavefolder fx",
            "resonant ladder filter fx",
            "stereo delay fx",
            "harmonic fm bell",
            "warm analog pad",
        ];

        for p in prompts {
            let (prog, presets) = compile_prompt_with_presets(p);
            let mut haystacks = vec![prog.id.to_lowercase(), prog.name.to_lowercase()];
            for spec in &prog.param_meta {
                haystacks.push(spec.name.to_lowercase());
                haystacks.push(spec.unit.to_lowercase());
            }
            for pr in &presets {
                haystacks.push(pr.name.to_lowercase());
            }
            for h in &haystacks {
                for term in forbidden {
                    assert!(
                        !h.contains(term),
                        "forbidden trademark term '{term}' found in '{h}'"
                    );
                }
            }
        }

        // Also scan all Rust source files in crates/moan-vibe-forge/src/
        let src_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        for entry in std::fs::read_dir(src_dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|e| e.to_str()) == Some("rs")
                && path.file_name().and_then(|n| n.to_str()) != Some("lib.rs")
            {
                let text = std::fs::read_to_string(&path).unwrap().to_lowercase();
                for term in forbidden {
                    // Note: "strings" contains "rings", so check word boundaries for short terms like "rings"
                    let found = if term == "rings" {
                        text.split(|c: char| !c.is_ascii_alphanumeric())
                            .any(|w| w == "rings")
                    } else {
                        text.contains(term)
                    };
                    assert!(
                        !found,
                        "forbidden trademark term '{term}' found in {}",
                        path.display()
                    );
                }
            }
        }
    }
}
