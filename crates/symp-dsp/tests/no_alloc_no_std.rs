// SPDX-License-Identifier: GPL-3.0-only
//! Integration test enforcing zero heap allocations in SYMP audio paths under
//! BOTH `assert_no_alloc` (debug builds) and `CountingAlloc` (release builds),
//! verified with both default `std` and `--no-default-features` (`#![no_std]`),
//! plus sample-rate (`44.1 / 48 / 96 / 192 kHz`) and prime-block-size invariance.

use symp_dsp::body_ir::{
    grand_piano_ir_48k, BodyIrConvolver, PitchSyncResidualShaper, ResidualShaperParams,
    VIOLIN_BODY_IR_48K,
};
use symp_dsp::ddsp_neural::{
    parse_sympddsp_v2_into, parse_sympddsp_weights, preset_mlp_weights, DdspPreset,
    DdspV2Profile, SympDdspEngine,
};
use symp_dsp::{
    BowedInstrument, SympBowedV3Engine, SympInstrument, SympUnsampledGrandEngine,
    SympWindsV3Engine, UnsampledGrandPreset,
};
use symp_model::{midi_note_to_hz, CurveMap, ParamId, ParamSpec, ParamValues, SympEvent, SympEventKind, SympTelemetry};

#[cfg(debug_assertions)]
#[global_allocator]
static DEBUG_ALLOC: assert_no_alloc::AllocDisabler = assert_no_alloc::AllocDisabler;

#[cfg(not(debug_assertions))]
mod release_alloc {
    use core::cell::Cell;
    use std::alloc::{GlobalAlloc, Layout, System};

    pub struct CountingAlloc;

    std::thread_local! {
        pub static TRACKING: Cell<bool> = const { Cell::new(false) };
        pub static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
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
    pub static RELEASE_ALLOC: CountingAlloc = CountingAlloc;
}

fn run_no_alloc(label: &str, f: impl FnOnce()) {
    #[cfg(debug_assertions)]
    {
        let _ = label;
        assert_no_alloc::assert_no_alloc(f);
    }
    #[cfg(not(debug_assertions))]
    {
        release_alloc::ALLOC_COUNT.with(|c| c.set(0));
        release_alloc::TRACKING.with(|t| t.set(true));
        f();
        release_alloc::TRACKING.with(|t| t.set(false));
        let count = release_alloc::ALLOC_COUNT.with(|c| c.get());
        assert_eq!(count, 0, "{label} performed {count} heap allocations!");
    }
}

#[test]
fn symp_model_types_zero_alloc_and_deterministic() {
    run_no_alloc("symp_model_types", || {
        let mut params = ParamValues::solo_violin();
        params.set(ParamId::BowPressure, 0.71);
        assert!((params.get(ParamId::BowPressure) - 0.71).abs() < 1e-6);

        let cello = ParamValues::solo_cello();
        assert!(cello.get(ParamId::BodySize) > 0.8);

        let curve = CurveMap {
            gamma: 1.8,
            min_out: 0.1,
            max_out: 0.9,
        };
        let mapped = curve.map(0.5);
        assert!(mapped.is_finite() && (0.1..=0.9).contains(&mapped));

        let spec = ParamSpec::new(0, "Test", "Group", 0.0, 10.0, 5.0, "ms", false);
        assert!((spec.clamp(12.0) - 10.0).abs() < 1e-6);

        let mut telem = SympTelemetry::default();
        telem.active = true;
        telem.current_freq_hz = midi_note_to_hz(69.0);
        assert!((telem.current_freq_hz - 440.0).abs() < 1e-3);
    });
}

#[test]
fn body_ir_and_residual_shaper_zero_alloc_sr_and_block_invariance() {
    let mut conv = Box::new(BodyIrConvolver::new(48_000.0));
    let mut shaper = PitchSyncResidualShaper::new(48_000.0);
    let res_params = ResidualShaperParams::default();

    let mut blk_64 = [0.0_f32; 64];
    for (i, s) in blk_64.iter_mut().enumerate() {
        *s = (i as f32 * 0.09).sin() * 0.4;
    }

    run_no_alloc("BodyIrConvolver + PitchSyncResidualShaper", || {
        for &sr in &[44_100.0_f32, 48_000.0, 96_000.0, 192_000.0] {
            conv.load_ir_48k(&VIOLIN_BODY_IR_48K, sr);
            conv.clear();
            shaper.set_sample_rate(sr);
            shaper.clear();

            let mut buf = blk_64;
            conv.process_block(&mut buf);
            for (i, &y) in buf.iter().enumerate() {
                assert!(y.is_finite(), "Non-finite IR sample at sr={sr}");
                let r = shaper.process(
                    ((i as f32) * 0.37).sin(),
                    440.0,
                    i as f32 * 0.05,
                    0.35,
                    if i < 8 { 0.8 } else { 0.0 },
                    0.8,
                    &res_params,
                    sr,
                );
                assert!(r.is_finite(), "Non-finite residual sample at sr={sr}");
            }
        }
    });

    // Verify prime-block-size invariance (<= 1e-6) and sample-rate passband RMS invariance
    let primes = [1usize, 3, 7, 13, 37, 113, 257, 512];
    let mut ref_conv = Box::new(BodyIrConvolver::with_ir_48k(&VIOLIN_BODY_IR_48K, 48_000.0));
    let mut input = [0.0_f32; 512];
    for (i, s) in input.iter_mut().enumerate() {
        *s = (i as f32 * 0.137).sin() * 0.5;
    }
    let mut ref_out = input;
    ref_conv.process_block(&mut ref_out);

    for &bs in &primes {
        let mut c = Box::new(BodyIrConvolver::with_ir_48k(&VIOLIN_BODY_IR_48K, 48_000.0));
        let mut out = input;
        let mut pos = 0;
        while pos < 512 {
            let n = bs.min(512 - pos);
            c.process_block(&mut out[pos..pos + n]);
            pos += n;
        }
        for i in 0..512 {
            assert!(
                (out[i] - ref_out[i]).abs() <= 1e-6,
                "BodyIrConvolver prime block {bs} diverged at {i}"
            );
        }
    }

    // Verify continuous-time impulse-invariance across 44.1 / 48 / 96 / 192 kHz
    let mut rms_48k = 0.0_f32;
    for &sr in &[48_000.0_f32, 44_100.0, 96_000.0, 192_000.0] {
        conv.load_ir_48k(grand_piano_ir_48k(), sr);
        conv.clear();
        let total = (sr * 0.20) as usize;
        let skip = (sr * 0.08) as usize;
        let mut energy = 0.0_f32;
        let mut cnt = 0usize;
        for n in 0..total {
            let x = (core::f32::consts::TAU * 220.0 * (n as f32) / sr).sin() * 0.5;
            let y = conv.process_sample(x);
            assert!(y.is_finite());
            if n >= skip {
                energy += y * y;
                cnt += 1;
            }
        }
        let rms = (energy / cnt as f32).sqrt();
        if (sr - 48_000.0).abs() < 1.0 {
            rms_48k = rms;
        } else {
            let ratio = rms / rms_48k.max(1e-6);
            assert!(
                (0.90..=1.10).contains(&ratio),
                "BodyIrConvolver passband RMS drift at sr={sr}: ratio={ratio}"
            );
        }
    }
}

#[test]
fn ddsp_neural_zero_alloc_v1_v2_and_invariants() {
    let mut eng = Box::new(SympDdspEngine::new(48_000.0, DdspPreset::SoloViolinNeural));
    let v1_bytes = preset_mlp_weights(DdspPreset::SoloCelloNeural).to_bytes();

    let v2_prof = DdspV2Profile::from_preset(DdspPreset::TenorSaxNeural);
    let mut v2_bytes = vec![0u8; DdspV2Profile::byte_len_for_taps(v2_prof.body_ir_len)];
    v2_prof
        .write_bytes(&mut v2_bytes)
        .expect("v2 serialization must succeed");
    let mut parsed_v2 = DdspV2Profile::zeroed();

    let events = [
        SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note: 64,
                velocity: 0.85,
            },
        },
        SympEvent {
            sample_offset: 16,
            kind: SympEventKind::ControlChange {
                cc: 11,
                value: 0.90,
            },
        },
    ];
    let note_off = [SympEvent {
        sample_offset: 0,
        kind: SympEventKind::NoteOff { note: 64 },
    }];
    let mut out_l = [0.0_f32; 64];
    let mut out_r = [0.0_f32; 64];

    run_no_alloc("SympDdspEngine audio & weight paths", || {
        let _ = parse_sympddsp_weights(&v1_bytes).expect("v1 parse");
        parse_sympddsp_v2_into(&v2_bytes, &mut parsed_v2).expect("v2 parse");

        eng.load_sympddsp_bytes(&v1_bytes).expect("v1 dispatch");
        eng.load_sympddsp_v2_bytes(&v2_bytes).expect("v2 load");
        eng.load_sympddsp_bytes(&v2_bytes).expect("v2 dispatch");

        for &sr in &[44_100.0_f32, 48_000.0, 96_000.0, 192_000.0] {
            eng.set_sample_rate(sr);
            eng.load_preset(0);
            eng.set_param(5, 0.28);
            eng.set_param(6, 0.55);
            eng.reset();

            for blk in 0..16 {
                let evs: &[SympEvent] = match blk {
                    0 => &events,
                    12 => &note_off,
                    _ => &[],
                };
                eng.process(evs, &mut out_l, &mut out_r);
                for (&l, &r) in out_l.iter().zip(out_r.iter()) {
                    assert!(
                        l.is_finite() && r.is_finite() && l.abs() <= 1.0 && r.abs() <= 1.0,
                        "Invalid DDSP sample at sr={sr}: ({l}, {r})"
                    );
                }
            }
        }
    });

    // Prime block size invariance across 1..512 for SympDdspEngine
    let primes = [1usize, 3, 7, 13, 37, 113, 257, 512];
    let mut ref_eng = Box::new(SympDdspEngine::new(48_000.0, DdspPreset::JazzTrumpetNeural));
    let mut ref_l = [0.0_f32; 512];
    let mut ref_r = [0.0_f32; 512];
    ref_eng.process(&events[..1], &mut ref_l, &mut ref_r);

    for &bs in &primes {
        let mut e = Box::new(SympDdspEngine::new(48_000.0, DdspPreset::JazzTrumpetNeural));
        let mut l = [0.0_f32; 512];
        let mut r = [0.0_f32; 512];
        let mut pos = 0;
        while pos < 512 {
            let n = bs.min(512 - pos);
            let evs: &[SympEvent] = if pos == 0 { &events[..1] } else { &[] };
            e.process(evs, &mut l[pos..pos + n], &mut r[pos..pos + n]);
            pos += n;
        }
        for i in 0..512 {
            assert!(
                (l[i] - ref_l[i]).abs() <= 1e-6 && (r[i] - ref_r[i]).abs() <= 1e-6,
                "SympDdspEngine prime block {bs} diverged at {i}"
            );
        }
    }
}

#[inline(never)]
fn verify_engine_zero_alloc(label: &str, eng: &mut dyn SympInstrument) {
    let note_on = [SympEvent {
        sample_offset: 0,
        kind: SympEventKind::NoteOn {
            note: 60,
            velocity: 0.84,
        },
    }];
    let note_off = [SympEvent {
        sample_offset: 0,
        kind: SympEventKind::NoteOff { note: 60 },
    }];
    let mut out_l = [0.0_f32; 64];
    let mut out_r = [0.0_f32; 64];

    run_no_alloc(label, || {
        for &sr in &[44_100.0_f32, 48_000.0, 96_000.0, 192_000.0] {
            eng.set_sample_rate(sr);
            eng.load_preset(0);
            if label == "SympWindsV3Engine" {
                // Switch between TenorSax (preset 0) and Trumpet (preset 7)
                eng.load_preset(7);
            }
            eng.set_param(0, 0.72);
            eng.reset();

            for blk in 0..16 {
                let evs: &[SympEvent] = match blk {
                    0 => &note_on,
                    12 => &note_off,
                    _ => &[],
                };
                eng.process(evs, &mut out_l, &mut out_r);
                for (&l, &r) in out_l.iter().zip(out_r.iter()) {
                    assert!(
                        l.is_finite() && r.is_finite() && l.abs() <= 1.0 && r.abs() <= 1.0,
                        "{label} invalid sample at sr={sr}: ({l}, {r})"
                    );
                }
            }
        }
    });
}

#[test]
fn bowed_v3_zero_alloc_on_audio_thread() {
    #[inline(never)]
    fn run_inst(label: &str, inst: BowedInstrument) {
        let mut eng = Box::new(SympBowedV3Engine::new(48_000.0, inst));
        verify_engine_zero_alloc(label, eng.as_mut());
    }
    run_inst("SympBowedV3Engine(Violin)", BowedInstrument::Violin);
    run_inst("SympBowedV3Engine(Cello)", BowedInstrument::Cello);
}

#[test]
fn winds_v3_zero_alloc_on_audio_thread() {
    let mut eng = Box::new(SympWindsV3Engine::new(48_000.0));
    verify_engine_zero_alloc("SympWindsV3Engine", eng.as_mut());
}

#[test]
fn unsampled_grand_zero_alloc_on_audio_thread() {
    // Construct off the audio thread (SympUnsampledGrandEngine allocates internal buffers in new()).
    let mut eng = Box::new(SympUnsampledGrandEngine::new(
        48_000.0,
        UnsampledGrandPreset::concert_grand_9ft(),
    ));
    verify_engine_zero_alloc("SympUnsampledGrandEngine", eng.as_mut());
}
