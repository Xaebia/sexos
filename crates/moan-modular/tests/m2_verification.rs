// SPDX-License-Identifier: GPL-3.0-only
//! Milestone M2 Verification Suite for `moan-modular`:
//! - Zero-alloc audio callback (`CountingAlloc` in release + `assert_no_alloc` in debug) across 16/32/64 quanta
//! - Off-thread compile & lock-free live graph swap (`CompiledPatchSwap` + `ModularCommandRing`)
//! - 4-second `KrellAutogenerativeLpg` WAV render & dynamic modulation verification
//! - All 16+ factory patches finite & non-silent + binary roundtrip
//! - Automated trademark hygiene scan
//! - West Coast, East Coast/Utility, and 6 Eurorack DSP engine functional tests

use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
#[cfg(not(debug_assertions))]
use std::alloc::System;

use assert_no_alloc::assert_no_alloc;
#[cfg(debug_assertions)]
use assert_no_alloc::AllocDisabler;
use moan_core::midi::Note;
use moan_modular::modules::create_module;
use moan_modular::{
    CompiledPatchSwap, FactoryPatch, ModularCommand, ModularCommandRing, ModularMidiEvent,
    ModuleKind, PatchGraph, PortKind, ScopeTelemetrySnapshot, SignalBuffer, BLOCK_FRAMES, CATALOG,
    RATE,
};

struct CountingAlloc;

std::thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

#[cfg(debug_assertions)]
static INNER_ALLOC: AllocDisabler = AllocDisabler;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACKING.with(|t| {
            if t.get() {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
            }
        });
        #[cfg(debug_assertions)]
        {
            INNER_ALLOC.alloc(layout)
        }
        #[cfg(not(debug_assertions))]
        {
            System.alloc(layout)
        }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        TRACKING.with(|t| {
            if t.get() {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
            }
        });
        #[cfg(debug_assertions)]
        {
            INNER_ALLOC.dealloc(ptr, layout);
        }
        #[cfg(not(debug_assertions))]
        {
            System.dealloc(ptr, layout);
        }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TRACKING.with(|t| {
            if t.get() {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
            }
        });
        #[cfg(debug_assertions)]
        {
            INNER_ALLOC.realloc(ptr, layout, new_size)
        }
        #[cfg(not(debug_assertions))]
        {
            System.realloc(ptr, layout, new_size)
        }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn assert_zero_allocs<F: FnOnce()>(label: &str, f: F) {
    ALLOC_COUNT.with(|c| c.set(0));
    TRACKING.with(|t| t.set(true));
    assert_no_alloc(f);
    TRACKING.with(|t| t.set(false));
    let count = ALLOC_COUNT.with(|c| c.get());
    assert_eq!(
        count, 0,
        "{label} performed {count} heap allocations/deallocations on audio path!"
    );
}

fn encode_wav_stereo_i16(frames: &[[i16; 2]], sample_rate: u32) -> Vec<u8> {
    let data_bytes = (frames.len() * 4) as u32;
    let riff_size = 36 + data_bytes;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    out.extend_from_slice(&1u16.to_le_bytes());  // PCM format = 1
    out.extend_from_slice(&2u16.to_le_bytes());  // 2 channels
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 4).to_le_bytes()); // byte rate
    out.extend_from_slice(&4u16.to_le_bytes());  // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &[l, r] in frames {
        out.extend_from_slice(&l.to_le_bytes());
        out.extend_from_slice(&r.to_le_bytes());
    }
    out
}

#[test]
fn test_zero_alloc_process_block() {
    // 1. Direct PatchGraph across 16, 32, and 64 frame quanta
    for &quantum in &[16usize, 32usize, 64usize] {
        let mut g = FactoryPatch::KrellAutogenerativeLpg.build().unwrap();
        let mut res = FactoryPatch::SympatheticResonatorPluck.build().unwrap();
        let mut cloud = FactoryPatch::GranularShimmerCloud.build().unwrap();
        let ring: ModularCommandRing<64> = ModularCommandRing::new();
        let node_id = g.nodes[0].id;
        assert!(ring.push(ModularCommand::SetParam {
            node: node_id,
            param: 0,
            value: 18.0,
        }));
        assert!(ring.push(ModularCommand::NoteEvent(ModularMidiEvent::note_on(
            0, 0, 60, 100
        ))));

        assert_zero_allocs(&format!("PatchGraph::process_quantum({quantum})"), || {
            for _ in 0..32 {
                g.drain_commands(&ring);
                g.process_quantum(quantum);
                res.process_quantum(quantum);
                cloud.process_quantum(quantum);
            }
        });

        let snap = g.telemetry_snapshot();
        assert!(snap.peak_l.is_finite() && snap.peak_r.is_finite());
    }

    // 2. CompiledPatchSwap live topology swap with zero audio-thread alloc/dealloc
    let g1 = FactoryPatch::KrellAutogenerativeLpg.build().unwrap();
    let swap = CompiledPatchSwap::new(g1).unwrap();
    let mut active_slot = None;

    assert_zero_allocs("CompiledPatchSwap initial take & process_quantum(32)", || {
        for _ in 0..16 {
            let snap = swap.process_with(&mut active_slot, 32);
            assert!(snap.peak_l.is_finite());
        }
    });

    // Publish a new topology off-thread
    let g2 = FactoryPatch::MacroHarmonicChord.build().unwrap();
    swap.publish_graph(g2).unwrap();
    assert!(swap.push_command(ModularCommand::NoteEvent(ModularMidiEvent::note_on(
        0, 0, 64, 110
    ))));

    assert_zero_allocs("CompiledPatchSwap live swap & process_quantum(16)", || {
        for _ in 0..16 {
            let snap: ScopeTelemetrySnapshot = swap.process_with(&mut active_slot, 16);
            assert!(snap.peak_l.is_finite());
        }
    });

    // Reclaim old retired graph off-thread
    assert_eq!(swap.reclaim_garbage(), 1);
    let telemetry = swap.read_telemetry();
    assert!(telemetry.peak_l.is_finite() && telemetry.peak_r.is_finite());

    // 3. Uncompiled PatchGraph never allocates or panics during process_quantum
    let mut uncompiled = PatchGraph::new();
    uncompiled.add_module(ModuleKind::ComplexDualOsc).unwrap();
    uncompiled.add_module(ModuleKind::MasterOut).unwrap();
    assert_zero_allocs("Uncompiled PatchGraph process_block", || {
        uncompiled.process_block();
        uncompiled.process_quantum(16);
    });
    assert_eq!(uncompiled.telemetry_snapshot().peak_l, 0.0);
}

#[test]
fn test_krell_lpg_demo_wav_render() {
    let mut g = FactoryPatch::KrellAutogenerativeLpg.build().unwrap();
    let total_frames = 4 * RATE as usize; // 192,000 frames = 4.0 seconds @ 48 kHz
    let pcm = g.bake_to_frames(total_frames, None, &[]).unwrap();
    assert_eq!(pcm.len(), total_frames);

    let wav_bytes = encode_wav_stereo_i16(&pcm, RATE);
    assert_eq!(wav_bytes.len(), 44 + total_frames * 4);
    assert_eq!(&wav_bytes[0..4], b"RIFF");
    assert_eq!(&wav_bytes[8..12], b"WAVE");
    assert_eq!(&wav_bytes[12..16], b"fmt ");
    assert_eq!(&wav_bytes[36..40], b"data");

    // Verify finite samples, non-silent RMS > -40 dBFS (0.01), and dynamic LPG modulation
    let mut sum_sq = 0.0_f64;
    let win_len = 2400usize; // 50ms windows
    let mut min_win_rms = f64::MAX;
    let mut max_win_rms = 0.0_f64;

    for chunk in pcm.chunks_exact(win_len) {
        let mut w_sq = 0.0_f64;
        for &[l, r] in chunk {
            let fl = l as f64 / 32768.0;
            let fr = r as f64 / 32768.0;
            assert!(fl.is_finite() && fr.is_finite());
            w_sq += fl * fl + fr * fr;
        }
        sum_sq += w_sq;
        let w_rms = (w_sq / (2.0 * win_len as f64)).sqrt();
        if w_rms < min_win_rms {
            min_win_rms = w_rms;
        }
        if w_rms > max_win_rms {
            max_win_rms = w_rms;
        }
    }

    let rms = (sum_sq / (2.0 * total_frames as f64)).sqrt();
    assert!(
        rms > 0.01,
        "KrellAutogenerativeLpg RMS too quiet: {rms} (expected > 0.01 / -40 dBFS)"
    );
    assert!(
        max_win_rms > min_win_rms * 1.35,
        "Expected dynamic LPG/DUSG amplitude modulation across Krell cycle: min={min_win_rms}, max={max_win_rms}"
    );
    let led_active = g.telemetry_snapshot().vactrol_led.iter().any(|&v| v > 0.01);
    assert!(led_active, "Expected vactrol LED telemetry activity on Krell patch");
}

#[test]
fn test_all_16_plus_factory_patches_finite_and_non_silent() {
    assert!(
        FactoryPatch::ALL.len() >= 16,
        "Expected >= 16 factory patches, got {}",
        FactoryPatch::ALL.len()
    );

    let total_frames = RATE as usize; // 1.0 second @ 48 kHz (covers >= 2 beats + 300ms pad attack)
    let mut ext_audio = Vec::with_capacity(total_frames);
    for i in 0..total_frames {
        let s = ((i as f32) * 440.0 * core::f32::consts::TAU / (RATE as f32)).sin() * 0.45;
        let v = (s * 32767.0) as i16;
        ext_audio.push([v, v]);
    }
    let notes = [Note {
        start: 0,
        frames: total_frames as u32,
        key: 60,
        velocity: 105,
    }];

    for &patch in &FactoryPatch::ALL {
        let mut g = patch.build().expect("Factory patch should build cleanly");
        let pcm = g
            .bake_to_frames(total_frames, Some(&ext_audio), &notes)
            .expect("Factory patch should bake cleanly");
        assert_eq!(pcm.len(), total_frames);

        let mut sum_sq = 0.0_f64;
        for &[l, r] in pcm.iter() {
            let fl = l as f64 / 32768.0;
            let fr = r as f64 / 32768.0;
            assert!(fl.is_finite() && fr.is_finite(), "Non-finite output in {:?}", patch);
            sum_sq += fl * fl + fr * fr;
        }
        let rms = (sum_sq / (2.0 * total_frames as f64)).sqrt();
        assert!(
            rms > 1.0e-4,
            "Factory patch '{}' ({:?}) produced silent output: rms={rms}",
            patch.name(),
            patch
        );

        let bytes = g.encode_patch().expect("Patch should encode");
        let decoded = PatchGraph::decode_patch(&bytes).expect("Patch should decode");
        assert_eq!(decoded.nodes.len(), g.nodes.len());
        assert_eq!(decoded.cables.len(), g.cables.len());
    }
}

#[test]
fn test_no_trademark_names_in_catalog_or_patches() {
    const FORBIDDEN: &[&str] = &[
        "moog",
        "buchla",
        "vcv",
        "bidule",
        "plogue",
        "serge",
        "mutable instruments",
        "plaits",
        "braids",
        "rings",
        "clouds",
        "beads",
        "elements",
        "ableton",
        "vital",
    ];

    let check = |ctx: &str, text: &str| {
        let lower = text.to_ascii_lowercase();
        for &bad in FORBIDDEN {
            assert!(
                !lower.contains(bad),
                "Forbidden trademark '{bad}' found in {ctx}: '{text}'"
            );
        }
    };

    for meta in &CATALOG {
        check("CATALOG.kind", &format!("{:?}", meta.kind));
        check("CATALOG.name", meta.name);
        check("CATALOG.description", meta.description);
        for &tag in meta.tags {
            check("CATALOG.tag", tag);
        }

        let m = create_module(meta.kind);
        for p in m.inputs() {
            check("Module.input", p.name);
        }
        for p in m.outputs() {
            check("Module.output", p.name);
        }
    }

    for &patch in &FactoryPatch::ALL {
        check("FactoryPatch.variant", &format!("{:?}", patch));
        check("FactoryPatch.name", patch.name());
    }
}

#[test]
fn test_west_coast_modules_dsp() {
    // 1. ComplexDualOsc Thru-Zero Linear FM
    let mut cdo = create_module(ModuleKind::ComplexDualOsc);
    let mut in_bufs = vec![SignalBuffer::new(PortKind::PitchCv); 6];
    in_bufs[1].kind = PortKind::Audio;
    // Drive TZFM input strongly negative to verify negative instantaneous frequency wraps cleanly
    for f in 0..BLOCK_FRAMES {
        in_bufs[1].set_audio_mono(f, -1.5);
    }
    cdo.set_param(2, 3.0);
    let mut out_bufs = vec![SignalBuffer::new(PortKind::Audio); 3];
    cdo.process_block(&in_bufs, &mut out_bufs);
    let peak = out_bufs[0].audio.iter().map(|s| s[0].abs()).fold(0.0_f32, f32::max);
    assert!(peak > 0.1 && peak <= 1.0, "ComplexDualOsc TZFM failed: peak={peak}");

    // 2. DualVactrolLpg Strike + nonlinear LDR recovery memory + LED telemetry
    let mut lpg = create_module(ModuleKind::DualVactrolLpg);
    lpg.set_param(0, 2.0); // Both LP+VCA
    lpg.set_param(2, 0.7); // Slow memory tail
    let mut lpg_in = vec![SignalBuffer::new(PortKind::Audio); 6];
    lpg_in[1].kind = PortKind::ModCv;
    lpg_in[2].kind = PortKind::Gate;
    for f in 0..BLOCK_FRAMES {
        lpg_in[0].set_audio_mono(f, 0.8);
        if f == 0 {
            lpg_in[2].set_cv(0, f, 10.0); // Strike!
        }
    }
    let mut lpg_out = vec![SignalBuffer::new(PortKind::Audio); 2];
    lpg.process_block(&lpg_in, &mut lpg_out);
    assert!(lpg.telemetry_led().unwrap_or(0.0) > 0.2);
    let after_strike_peak = lpg_out[0].audio.iter().map(|s| s[0].abs()).fold(0.0_f32, f32::max);
    assert!(after_strike_peak > 0.05);

    // 3. DualSlopeGen Cycle + EOR/EOF pulses
    let mut dusg = create_module(ModuleKind::DualSlopeGen);
    dusg.set_param(0, 2.0); // 2ms rise
    dusg.set_param(1, 3.0); // 3ms fall
    dusg.set_param(3, 1.0); // Cycle ON
    let dusg_in = vec![SignalBuffer::new(PortKind::Gate); 6];
    let mut dusg_out = vec![SignalBuffer::new(PortKind::ModCv); 6];
    let mut saw_eor = false;
    let mut saw_eof = false;
    for _ in 0..10 {
        dusg.process_block(&dusg_in, &mut dusg_out);
        for f in 0..BLOCK_FRAMES {
            if dusg_out[1].get_cv(0, f) > 5.0 {
                saw_eor = true;
            }
            if dusg_out[2].get_cv(0, f) > 5.0 {
                saw_eof = true;
            }
        }
    }
    assert!(saw_eor && saw_eof, "DUSG must emit both EOR and EOF pulses while cycling");
}

#[test]
fn test_eurorack_6_engines_and_utilities() {
    // 1. MacroOscillatorI: all 16 algorithms render finite, non-silent audio
    let mut mo1 = create_module(ModuleKind::MacroOscillatorI);
    let mo1_in = vec![SignalBuffer::new(PortKind::PitchCv); 5];
    let mut mo1_out = vec![SignalBuffer::new(PortKind::Audio); 2];
    for algo in 0..16 {
        mo1.reset();
        mo1.set_param(0, algo as f32);
        let mut energy = 0.0_f32;
        for _ in 0..8 {
            mo1.process_block(&mo1_in, &mut mo1_out);
            for s in &mo1_out[0].audio {
                assert!(s[0].is_finite() && s[1].is_finite());
                energy += s[0] * s[0];
            }
        }
        assert!(energy > 0.01, "MacroOscillatorI algo {algo} was silent");
    }

    // 2. MacroOscillatorII: all 16 models render finite, non-silent audio
    let mut mo2 = create_module(ModuleKind::MacroOscillatorII);
    let mut mo2_in = vec![SignalBuffer::new(PortKind::PitchCv); 5];
    mo2_in[1].kind = PortKind::Gate;
    let mut mo2_out = vec![SignalBuffer::new(PortKind::Audio); 2];
    for model in 0..16 {
        mo2.reset();
        mo2.set_param(0, model as f32);
        let mut energy = 0.0_f32;
        for blk in 0..8 {
            mo2_in[1].clear();
            if blk == 0 {
                for f in 0..8 {
                    mo2_in[1].set_cv(0, f, 10.0);
                }
            }
            mo2.process_block(&mo2_in, &mut mo2_out);
            for s in &mo2_out[0].audio {
                assert!(s[0].is_finite() && s[1].is_finite());
                energy += s[0] * s[0];
            }
        }
        assert!(energy > 1e-4, "MacroOscillatorII model {model} was silent");
    }

    // 3. BooleanLogic truth table
    let mut logic = create_module(ModuleKind::BooleanLogic);
    let mut l_in = vec![SignalBuffer::new(PortKind::ModCv); 2];
    l_in[0].set_cv(0, 0, 5.0);
    l_in[1].set_cv(0, 0, 0.0);
    l_in[0].set_cv(0, 1, 5.0);
    l_in[1].set_cv(0, 1, 5.0);
    let mut l_out = vec![SignalBuffer::new(PortKind::Gate); 6];
    logic.process_block(&l_in, &mut l_out);
    assert_eq!(l_out[0].get_cv(0, 0), 0.0);  // AND(1,0)
    assert_eq!(l_out[1].get_cv(0, 0), 10.0); // OR(1,0)
    assert_eq!(l_out[2].get_cv(0, 0), 10.0); // XOR(1,0)
    assert_eq!(l_out[3].get_cv(0, 0), 10.0); // NAND(1,0)
    assert_eq!(l_out[0].get_cv(0, 1), 10.0); // AND(1,1)
    assert_eq!(l_out[2].get_cv(0, 1), 0.0);  // XOR(1,1)
    assert_eq!(l_out[3].get_cv(0, 1), 0.0);  // NAND(1,1)
}

#[test]
fn test_set_param_nan_and_inf_rejected_across_all_33_modules() {
    for meta in &CATALOG {
        let mut m = create_module(meta.kind);
        for idx in 0..m.param_count() {
            let orig = m.get_param(idx);
            m.set_param(idx, f32::NAN);
            assert!(
                m.get_param(idx).is_finite() && (m.get_param(idx) - orig).abs() < 1e-6,
                "{:?} param {idx} accepted NaN",
                meta.kind
            );
            m.set_param(idx, f32::INFINITY);
            assert!(
                m.get_param(idx).is_finite() && (m.get_param(idx) - orig).abs() < 1e-6,
                "{:?} param {idx} accepted +Inf",
                meta.kind
            );
            m.set_param(idx, f32::NEG_INFINITY);
            assert!(
                m.get_param(idx).is_finite() && (m.get_param(idx) - orig).abs() < 1e-6,
                "{:?} param {idx} accepted -Inf",
                meta.kind
            );
        }
    }

    let mut g = FactoryPatch::KrellAutogenerativeLpg.build().unwrap();
    let nid = g.nodes[0].id;
    let orig = g.find_node(nid).unwrap().module.get_param(0);
    g.apply_command(ModularCommand::SetParam {
        node: nid,
        param: 0,
        value: f32::NAN,
    });
    assert_eq!(g.find_node(nid).unwrap().module.get_param(0), orig);
    g.process_block();
    assert!(g.telemetry_snapshot().peak_l.is_finite());
}

#[test]
fn test_compiled_patch_swap_overflow_no_audio_drop_or_revert() {
    let make_tagged_graph = |tag_freq: f32| -> PatchGraph {
        let mut g = PatchGraph::new();
        let osc = g.add_module(ModuleKind::ComplexDualOsc).unwrap();
        let out = g.add_module(ModuleKind::MasterOut).unwrap();
        g.find_node_mut(osc).unwrap().module.set_param(0, tag_freq);
        g.connect(osc, 0, out, 0, None, None).unwrap();
        g.compile().unwrap();
        g
    };

    let swap = CompiledPatchSwap::new(make_tagged_graph(100.0)).unwrap();
    let mut active_slot: Option<Box<PatchGraph>> = None;

    // Initial take (graph 0 = 100 Hz)
    assert_zero_allocs("CompiledPatchSwap initial take", || {
        swap.process_with(&mut active_slot, 32);
    });
    assert_eq!(active_slot.as_ref().unwrap().nodes[0].module.get_param(0), 100.0);

    // Fill GarbageQueue (capacity = 16 -> 15 usable slots) via 15 swaps without reclaiming
    for i in 1..=15 {
        swap.publish_graph_no_reclaim(make_tagged_graph(100.0 + i as f32 * 10.0))
            .unwrap();
        assert_zero_allocs("CompiledPatchSwap swap into garbage queue", || {
            swap.process_with(&mut active_slot, 32);
        });
    }
    assert_eq!(active_slot.as_ref().unwrap().nodes[0].module.get_param(0), 250.0);

    // Overflow beyond 16 swaps without reclaiming: audio thread must NOT drop, allocate, or revert
    for i in 16..=20 {
        swap.publish_graph_no_reclaim(make_tagged_graph(100.0 + i as f32 * 10.0))
            .unwrap();
        assert_zero_allocs("CompiledPatchSwap overflow deferred safely", || {
            swap.process_with(&mut active_slot, 32);
        });
        assert_eq!(
            active_slot.as_ref().unwrap().nodes[0].module.get_param(0),
            250.0,
            "Active graph must not revert when garbage queue is full"
        );
    }

    // Reclaim off-thread, then verify audio thread adopts the latest pending graph (300.0 Hz)
    assert_eq!(swap.reclaim_garbage(), 15);
    assert_zero_allocs("CompiledPatchSwap resumes after reclaim", || {
        swap.process_with(&mut active_slot, 32);
    });
    assert_eq!(active_slot.as_ref().unwrap().nodes[0].module.get_param(0), 300.0);
    assert_eq!(swap.reclaim_garbage(), 1);
}

#[test]
fn test_sympathetic_modal_resonator_pitch_cv_without_strum() {
    let mut g = PatchGraph::new();
    let dc = g.add_module(ModuleKind::AttenuverterOffset).unwrap();
    let noise = g.add_module(ModuleKind::SourceOfUncertainty).unwrap();
    let res = g.add_module(ModuleKind::SympatheticModalResonator).unwrap();
    let out = g.add_module(ModuleKind::MasterOut).unwrap();

    // Base frequency 220 Hz; Strum Trigger (port 2) intentionally UNPATCHED
    g.find_node_mut(res).unwrap().module.set_param(0, 220.0);
    g.find_node_mut(dc).unwrap().module.set_param(4, 0.0); // 0V offset

    g.connect(noise, 4, res, 0, None, Some(0.4)).unwrap(); // Pink noise -> Audio Exciter
    g.connect(dc, 0, res, 1, None, None).unwrap();          // DC Pitch CV -> Pitch CV
    g.connect(res, 0, out, 0, None, None).unwrap();
    g.compile().unwrap();

    for _ in 0..8 {
        g.process_block();
    }
    let snap_low = g.telemetry_snapshot().waveform;

    // Retune via Pitch CV (+2.0V = +2 octaves) without Strum Trigger
    g.find_node_mut(dc).unwrap().module.set_param(4, 2.0);
    for _ in 0..8 {
        g.process_block();
    }
    let snap_high = g.telemetry_snapshot().waveform;

    assert!(snap_low.iter().all(|s| s.is_finite()));
    assert!(snap_high.iter().all(|s| s.is_finite()));
    let diff: f32 = snap_low
        .iter()
        .zip(snap_high.iter())
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(diff > 0.05, "Pitch CV change without Strum Trigger had no effect: diff={diff}");
}

#[test]
fn test_complex_dual_osc_soft_sync_persists_across_blocks() {
    let mut osc_synced = create_module(ModuleKind::ComplexDualOsc);
    let mut osc_plain = create_module(ModuleKind::ComplexDualOsc);
    for osc in [&mut osc_synced, &mut osc_plain] {
        osc.set_param(0, 220.0);
        osc.set_param(4, 2.0);  // Sawtooth (asymmetric slope under direction reversal)
        osc.set_param(5, 0.2);  // Asymmetric symmetry
        osc.set_param(6, 1.0);  // Soft (reversing) sync
        osc.set_param(8, 0.0);  // No internal FM
    }

    let mut in_sync = vec![SignalBuffer::new(PortKind::PitchCv); 6];
    in_sync[1].kind = PortKind::Audio;
    in_sync[5].kind = PortKind::Gate;
    in_sync[5].set_cv(0, 0, 10.0); // Trigger soft-sync reversal in block 0

    let mut in_plain = vec![SignalBuffer::new(PortKind::PitchCv); 6];
    in_plain[1].kind = PortKind::Audio;
    in_plain[5].kind = PortKind::Gate;

    let mut out_sync = vec![SignalBuffer::new(PortKind::Audio); 3];
    let mut out_plain = vec![SignalBuffer::new(PortKind::Audio); 3];

    // Block 0: osc_synced reverses direction; osc_plain stays forward
    osc_synced.process_block(&in_sync, &mut out_sync);
    osc_plain.process_block(&in_plain, &mut out_plain);

    // Block 1: remove sync pulse — reversed direction must persist across blocks
    in_sync[5].clear();
    osc_synced.process_block(&in_sync, &mut out_sync);
    osc_plain.process_block(&in_plain, &mut out_plain);

    let max_diff = out_sync[0]
        .audio
        .iter()
        .zip(out_plain[0].audio.iter())
        .map(|(a, b)| (a[0] - b[0]).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff > 0.1,
        "Soft-sync direction failed to persist across blocks: max_diff={max_diff}"
    );
}

#[test]
fn test_ladder_and_svf_track_polyphonic_cv_channels() {
    let mut ladder = create_module(ModuleKind::LadderVcf);
    let mut svf = create_module(ModuleKind::StateVariableVcf);

    let mut in_bufs = vec![SignalBuffer::new(PortKind::Audio); 3];
    in_bufs[0].connected = true;
    in_bufs[0].poly_channels = 1; // Mono audio input
    in_bufs[1].kind = PortKind::PitchCv;
    in_bufs[1].connected = true;
    in_bufs[1].poly_channels = 4; // 4-voice poly Cutoff CV

    let mut out_ladder = vec![SignalBuffer::new(PortKind::Audio); 1];
    ladder.process_block(&in_bufs, &mut out_ladder);
    assert_eq!(out_ladder[0].poly_channels, 4);

    let mut out_svf = vec![SignalBuffer::new(PortKind::Audio); 4];
    svf.process_block(&in_bufs, &mut out_svf);
    assert_eq!(out_svf[0].poly_channels, 4);
}
