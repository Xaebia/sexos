// SPDX-License-Identifier: GPL-3.0-only
//! Deterministic natural-language prompt compiler producing validated
//! [`ForgeProgram`] bytecode and named parameter metadata.

use crate::opcodes::{
    validate_program, ForgeKind, ForgeOp, ForgeParamSpec, ForgePreset, ForgeProgram, ForgeSvfMode,
    OscWaveform, ParamCurve, DEFAULT_FUEL_LIMIT,
};

/// Compiles a natural-language prompt into a validated [`ForgeProgram`].
pub fn compile_prompt(prompt: &str) -> ForgeProgram {
    compile_prompt_with_presets(prompt).0
}

/// Compiles a prompt into a validated [`ForgeProgram`] and matching presets.
pub fn compile_prompt_with_presets(prompt: &str) -> (ForgeProgram, Vec<ForgePreset>) {
    let lower = prompt.to_ascii_lowercase();
    let is_effect = lower.contains("effect")
        || lower.contains("fx")
        || lower.contains("saturat")
        || lower.contains("tape")
        || lower.contains("distort")
        || lower.contains("overdrive")
        || lower.contains("delay")
        || lower.contains("echo")
        || lower.contains("filter fx")
        || (lower.contains("filter") && !lower.contains("bass") && !lower.contains("synth") && !lower.contains("pad"));

    let (program, presets) = if is_effect {
        if lower.contains("delay") || lower.contains("echo") || lower.contains("dub") {
            build_stereo_delay_fx(prompt)
        } else if lower.contains("ladder") || lower.contains("filter") || lower.contains("sweep") {
            build_ladder_filter_fx(prompt)
        } else if lower.contains("fold") {
            build_wavefolder_fx(prompt)
        } else {
            build_tape_saturator_fx(prompt)
        }
    } else if lower.contains("acid") || lower.contains("bass") || lower.contains("sub") || lower.contains("squelch") {
        build_acid_ladder_bass(prompt)
    } else if lower.contains("west") || lower.contains("fold") || lower.contains("pluck") || lower.contains("perc") {
        build_west_coast_pluck(prompt)
    } else if lower.contains("bell") || lower.contains("fm") || lower.contains("chime") || lower.contains("keys") {
        build_fm_bell(prompt)
    } else {
        let slow_pad = lower.contains("pad") || lower.contains("ambient") || lower.contains("strings");
        build_warm_dual_synth(prompt, slow_pad)
    };

    debug_assert!(validate_program(&program).is_ok());
    (program, presets)
}

fn slug_from_prompt(prefix: &str, prompt: &str) -> String {
    let mut slug = String::from(prefix);
    slug.push('.');
    let mut count = 0usize;
    for ch in prompt.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            count += 1;
        } else if (ch.is_whitespace() || ch == '-' || ch == '_') && !slug.ends_with('_') && count > 0 {
            slug.push('_');
        }
        if count >= 24 {
            break;
        }
    }
    if count == 0 {
        slug.push_str("default");
    }
    slug
}

fn build_west_coast_pluck(prompt: &str) -> (ForgeProgram, Vec<ForgePreset>) {
    let param_meta = vec![
        ForgeParamSpec::new("Mod Ratio", 0.5, 6.0, 2.0, ParamCurve::Linear, "x"),
        ForgeParamSpec::new("FM Index", 0.0, 1.2, 0.35, ParamCurve::Linear, ""),
        ForgeParamSpec::new("Fold Drive", 0.5, 6.0, 2.4, ParamCurve::Linear, "x"),
        ForgeParamSpec::new("Cutoff", 120.0, 14_000.0, 4_200.0, ParamCurve::Exponential, "Hz"),
        ForgeParamSpec::new("Resonance", 0.5, 8.0, 1.4, ParamCurve::Linear, "Q"),
        ForgeParamSpec::new("Attack", 0.001, 0.5, 0.003, ParamCurve::Exponential, "s"),
        ForgeParamSpec::new("Decay", 0.02, 2.5, 0.28, ParamCurve::Exponential, "s"),
        ForgeParamSpec::new("Sustain", 0.0, 1.0, 0.12, ParamCurve::Linear, ""),
        ForgeParamSpec::new("Release", 0.02, 2.5, 0.22, ParamCurve::Exponential, "s"),
        ForgeParamSpec::new("Level", 0.0, 1.0, 0.75, ParamCurve::Linear, ""),
    ];

    // Regs:
    // r0: pitch_hz, r1: gate, r2: vel, r3: env
    // r4..r9: scratch params
    // r10: mod_osc, r11: carrier, r12: folded, r13: filtered, r14: out
    let ops = vec![
        ForgeOp::LoadMidiPitchHz { dst: 0 },
        ForgeOp::LoadMidiGate { dst: 1 },
        ForgeOp::LoadMidiVel { dst: 2 },
        ForgeOp::LoadParam { dst: 4, param: 5 }, // Attack
        ForgeOp::LoadParam { dst: 5, param: 6 }, // Decay
        ForgeOp::LoadParam { dst: 6, param: 7 }, // Sustain
        ForgeOp::LoadParam { dst: 7, param: 8 }, // Release
        ForgeOp::Env {
            dst: 3,
            env: 0,
            gate_reg: 1,
            attack_reg: 4,
            decay_reg: 5,
            sustain_reg: 6,
            release_reg: 7,
        },
        ForgeOp::LoadParam { dst: 4, param: 0 }, // Mod Ratio
        ForgeOp::Mul { dst: 5, a: 0, b: 4 },     // mod_freq = pitch * ratio
        ForgeOp::LoadConst { dst: 6, value: 0.0 },
        ForgeOp::Osc {
            dst: 10,
            osc: 0,
            freq_reg: 5,
            mod_reg: 6,
            waveform: OscWaveform::Sine,
        },
        ForgeOp::LoadParam { dst: 4, param: 1 }, // FM Index
        ForgeOp::Mul { dst: 5, a: 10, b: 4 },
        ForgeOp::Mul { dst: 5, a: 5, b: 3 },     // env-scaled FM depth
        ForgeOp::Osc {
            dst: 11,
            osc: 1,
            freq_reg: 0,
            mod_reg: 5,
            waveform: OscWaveform::FmSine,
        },
        ForgeOp::LoadParam { dst: 4, param: 2 }, // Fold Drive
        ForgeOp::Mul { dst: 12, a: 11, b: 4 },
        ForgeOp::Fold { dst: 12, src: 12, stages: 3 },
        ForgeOp::LoadParam { dst: 4, param: 3 }, // Cutoff
        ForgeOp::LoadParam { dst: 5, param: 4 }, // Q
        ForgeOp::MulAdd { dst: 6, a: 4, b: 3, c: 4 }, // dynamic filter sweep
        ForgeOp::Svf {
            dst: 13,
            filter: 0,
            input_reg: 12,
            cutoff_reg: 6,
            q_reg: 5,
            mode: ForgeSvfMode::Lp12,
        },
        ForgeOp::Mul { dst: 14, a: 13, b: 3 },
        ForgeOp::Mul { dst: 14, a: 14, b: 2 },
        ForgeOp::LoadParam { dst: 4, param: 9 }, // Level
        ForgeOp::Mul { dst: 14, a: 14, b: 4 },
        ForgeOp::MixOutL { src: 14 },
        ForgeOp::MixOutR { src: 14 },
    ];

    let program = ForgeProgram {
        id: slug_from_prompt("org.vibe.west_coast_pluck", prompt),
        name: "West Coast Wavefolded Pluck".to_string(),
        kind: ForgeKind::Instrument,
        param_meta,
        ops,
        fuel_limit: DEFAULT_FUEL_LIMIT,
    };

    let presets = vec![
        ForgePreset {
            name: "Warm Pluck".to_string(),
            params: vec![0.27, 0.29, 0.34, 0.65, 0.12, 0.18, 0.48, 0.12, 0.42, 0.75],
        },
        ForgePreset {
            name: "Metallic Strike".to_string(),
            params: vec![0.58, 0.68, 0.72, 0.82, 0.32, 0.05, 0.35, 0.0, 0.30, 0.78],
        },
    ];

    (program, presets)
}

fn build_acid_ladder_bass(prompt: &str) -> (ForgeProgram, Vec<ForgePreset>) {
    let param_meta = vec![
        ForgeParamSpec::new("Cutoff", 60.0, 10_000.0, 380.0, ParamCurve::Exponential, "Hz"),
        ForgeParamSpec::new("Resonance", 0.0, 3.6, 2.1, ParamCurve::Linear, ""),
        ForgeParamSpec::new("Env Mod", 0.0, 8_000.0, 3_400.0, ParamCurve::Linear, "Hz"),
        ForgeParamSpec::new("Drive", 0.5, 4.0, 1.6, ParamCurve::Linear, "x"),
        ForgeParamSpec::new("Attack", 0.001, 0.2, 0.002, ParamCurve::Exponential, "s"),
        ForgeParamSpec::new("Decay", 0.03, 2.0, 0.32, ParamCurve::Exponential, "s"),
        ForgeParamSpec::new("Sustain", 0.0, 1.0, 0.25, ParamCurve::Linear, ""),
        ForgeParamSpec::new("Release", 0.02, 1.5, 0.12, ParamCurve::Exponential, "s"),
        ForgeParamSpec::new("Sub Mix", 0.0, 1.0, 0.35, ParamCurve::Linear, ""),
        ForgeParamSpec::new("Level", 0.0, 1.0, 0.80, ParamCurve::Linear, ""),
    ];

    let ops = vec![
        ForgeOp::LoadMidiPitchHz { dst: 0 },
        ForgeOp::LoadMidiGate { dst: 1 },
        ForgeOp::LoadMidiVel { dst: 2 },
        ForgeOp::LoadParam { dst: 4, param: 4 },
        ForgeOp::LoadParam { dst: 5, param: 5 },
        ForgeOp::LoadParam { dst: 6, param: 6 },
        ForgeOp::LoadParam { dst: 7, param: 7 },
        ForgeOp::Env {
            dst: 3,
            env: 0,
            gate_reg: 1,
            attack_reg: 4,
            decay_reg: 5,
            sustain_reg: 6,
            release_reg: 7,
        },
        ForgeOp::LoadConst { dst: 6, value: 0.0 },
        ForgeOp::Osc {
            dst: 10,
            osc: 0,
            freq_reg: 0,
            mod_reg: 6,
            waveform: OscWaveform::Saw,
        },
        ForgeOp::LoadConst { dst: 7, value: 0.5 },
        ForgeOp::Mul { dst: 8, a: 0, b: 7 },
        ForgeOp::Osc {
            dst: 11,
            osc: 1,
            freq_reg: 8,
            mod_reg: 6,
            waveform: OscWaveform::Sine,
        },
        ForgeOp::LoadParam { dst: 4, param: 8 },
        ForgeOp::MulAdd { dst: 12, a: 11, b: 4, c: 10 },
        ForgeOp::LoadParam { dst: 4, param: 3 },
        ForgeOp::Mul { dst: 12, a: 12, b: 4 },
        ForgeOp::Tanh { dst: 12, src: 12 },
        ForgeOp::LoadParam { dst: 4, param: 0 }, // Cutoff
        ForgeOp::LoadParam { dst: 5, param: 2 }, // Env Mod
        ForgeOp::MulAdd { dst: 6, a: 5, b: 3, c: 4 },
        ForgeOp::LoadParam { dst: 7, param: 1 }, // Resonance
        ForgeOp::Ladder {
            dst: 13,
            filter: 0,
            input_reg: 12,
            cutoff_reg: 6,
            res_reg: 7,
        },
        ForgeOp::Mul { dst: 14, a: 13, b: 3 },
        ForgeOp::Mul { dst: 14, a: 14, b: 2 },
        ForgeOp::LoadParam { dst: 4, param: 9 },
        ForgeOp::Mul { dst: 14, a: 14, b: 4 },
        ForgeOp::MixOutL { src: 14 },
        ForgeOp::MixOutR { src: 14 },
    ];

    let program = ForgeProgram {
        id: slug_from_prompt("org.vibe.acid_ladder_bass", prompt),
        name: "Acid Resonant Ladder Bass".to_string(),
        kind: ForgeKind::Instrument,
        param_meta,
        ops,
        fuel_limit: DEFAULT_FUEL_LIMIT,
    };

    let presets = vec![ForgePreset {
        name: "Resonant Squelch".to_string(),
        params: vec![0.35, 0.65, 0.55, 0.45, 0.1, 0.45, 0.25, 0.3, 0.35, 0.8],
    }];

    (program, presets)
}

fn build_fm_bell(prompt: &str) -> (ForgeProgram, Vec<ForgePreset>) {
    let param_meta = vec![
        ForgeParamSpec::new("Mod Ratio", 1.0, 7.0, 3.5, ParamCurve::Linear, "x"),
        ForgeParamSpec::new("FM Index", 0.0, 1.5, 0.55, ParamCurve::Linear, ""),
        ForgeParamSpec::new("Brightness", 400.0, 16_000.0, 7_500.0, ParamCurve::Exponential, "Hz"),
        ForgeParamSpec::new("Attack", 0.001, 0.3, 0.002, ParamCurve::Exponential, "s"),
        ForgeParamSpec::new("Decay", 0.05, 4.0, 0.9, ParamCurve::Exponential, "s"),
        ForgeParamSpec::new("Sustain", 0.0, 1.0, 0.15, ParamCurve::Linear, ""),
        ForgeParamSpec::new("Release", 0.05, 4.0, 0.85, ParamCurve::Exponential, "s"),
        ForgeParamSpec::new("Level", 0.0, 1.0, 0.72, ParamCurve::Linear, ""),
    ];

    let ops = vec![
        ForgeOp::LoadMidiPitchHz { dst: 0 },
        ForgeOp::LoadMidiGate { dst: 1 },
        ForgeOp::LoadMidiVel { dst: 2 },
        ForgeOp::LoadParam { dst: 4, param: 3 },
        ForgeOp::LoadParam { dst: 5, param: 4 },
        ForgeOp::LoadParam { dst: 6, param: 5 },
        ForgeOp::LoadParam { dst: 7, param: 6 },
        ForgeOp::Env {
            dst: 3,
            env: 0,
            gate_reg: 1,
            attack_reg: 4,
            decay_reg: 5,
            sustain_reg: 6,
            release_reg: 7,
        },
        ForgeOp::LoadParam { dst: 4, param: 0 },
        ForgeOp::Mul { dst: 5, a: 0, b: 4 },
        ForgeOp::LoadConst { dst: 6, value: 0.0 },
        ForgeOp::Osc {
            dst: 10,
            osc: 0,
            freq_reg: 5,
            mod_reg: 6,
            waveform: OscWaveform::Sine,
        },
        ForgeOp::LoadParam { dst: 4, param: 1 },
        ForgeOp::Mul { dst: 5, a: 10, b: 4 },
        ForgeOp::Mul { dst: 5, a: 5, b: 3 },
        ForgeOp::Osc {
            dst: 11,
            osc: 1,
            freq_reg: 0,
            mod_reg: 5,
            waveform: OscWaveform::FmSine,
        },
        ForgeOp::LoadParam { dst: 4, param: 2 },
        ForgeOp::LoadConst { dst: 5, value: 0.9 },
        ForgeOp::Svf {
            dst: 12,
            filter: 0,
            input_reg: 11,
            cutoff_reg: 4,
            q_reg: 5,
            mode: ForgeSvfMode::Lp12,
        },
        ForgeOp::Mul { dst: 13, a: 12, b: 3 },
        ForgeOp::Mul { dst: 13, a: 13, b: 2 },
        ForgeOp::LoadParam { dst: 4, param: 7 },
        ForgeOp::Mul { dst: 13, a: 13, b: 4 },
        ForgeOp::MixOutL { src: 13 },
        ForgeOp::MixOutR { src: 13 },
    ];

    let program = ForgeProgram {
        id: slug_from_prompt("org.vibe.fm_bell", prompt),
        name: "Harmonic FM Chime".to_string(),
        kind: ForgeKind::Instrument,
        param_meta,
        ops,
        fuel_limit: DEFAULT_FUEL_LIMIT,
    };

    let presets = vec![ForgePreset {
        name: "Glass Bell".to_string(),
        params: vec![0.41, 0.36, 0.78, 0.1, 0.65, 0.15, 0.6, 0.72],
    }];

    (program, presets)
}

fn build_warm_dual_synth(prompt: &str, slow_pad: bool) -> (ForgeProgram, Vec<ForgePreset>) {
    let atk_def = if slow_pad { 0.35 } else { 0.01 };
    let rel_def = if slow_pad { 0.85 } else { 0.25 };
    let sus_def = if slow_pad { 0.8 } else { 0.65 };

    let param_meta = vec![
        ForgeParamSpec::new("Detune", 0.985, 1.015, 1.004, ParamCurve::Bipolar, "x"),
        ForgeParamSpec::new("Pulse Width", -0.8, 0.8, 0.15, ParamCurve::Bipolar, ""),
        ForgeParamSpec::new("Cutoff", 100.0, 16_000.0, 2_800.0, ParamCurve::Exponential, "Hz"),
        ForgeParamSpec::new("Resonance", 0.5, 10.0, 1.6, ParamCurve::Linear, "Q"),
        ForgeParamSpec::new("Attack", 0.002, 3.0, atk_def, ParamCurve::Exponential, "s"),
        ForgeParamSpec::new("Decay", 0.05, 3.0, 0.45, ParamCurve::Exponential, "s"),
        ForgeParamSpec::new("Sustain", 0.0, 1.0, sus_def, ParamCurve::Linear, ""),
        ForgeParamSpec::new("Release", 0.05, 4.0, rel_def, ParamCurve::Exponential, "s"),
        ForgeParamSpec::new("Level", 0.0, 1.0, 0.70, ParamCurve::Linear, ""),
    ];

    let ops = vec![
        ForgeOp::LoadMidiPitchHz { dst: 0 },
        ForgeOp::LoadMidiGate { dst: 1 },
        ForgeOp::LoadMidiVel { dst: 2 },
        ForgeOp::LoadParam { dst: 4, param: 4 },
        ForgeOp::LoadParam { dst: 5, param: 5 },
        ForgeOp::LoadParam { dst: 6, param: 6 },
        ForgeOp::LoadParam { dst: 7, param: 7 },
        ForgeOp::Env {
            dst: 3,
            env: 0,
            gate_reg: 1,
            attack_reg: 4,
            decay_reg: 5,
            sustain_reg: 6,
            release_reg: 7,
        },
        ForgeOp::LoadConst { dst: 6, value: 0.0 },
        ForgeOp::Osc {
            dst: 10,
            osc: 0,
            freq_reg: 0,
            mod_reg: 6,
            waveform: OscWaveform::Saw,
        },
        ForgeOp::LoadParam { dst: 4, param: 0 }, // Detune
        ForgeOp::Mul { dst: 5, a: 0, b: 4 },
        ForgeOp::LoadParam { dst: 7, param: 1 }, // PW
        ForgeOp::Osc {
            dst: 11,
            osc: 1,
            freq_reg: 5,
            mod_reg: 7,
            waveform: OscWaveform::Pulse,
        },
        ForgeOp::Add { dst: 12, a: 10, b: 11 },
        ForgeOp::LoadConst { dst: 6, value: 0.5 },
        ForgeOp::Mul { dst: 12, a: 12, b: 6 },
        ForgeOp::LoadParam { dst: 4, param: 2 }, // Cutoff
        ForgeOp::LoadParam { dst: 5, param: 3 }, // Q
        ForgeOp::Svf {
            dst: 13,
            filter: 0,
            input_reg: 12,
            cutoff_reg: 4,
            q_reg: 5,
            mode: ForgeSvfMode::Lp24,
        },
        ForgeOp::Mul { dst: 14, a: 13, b: 3 },
        ForgeOp::Mul { dst: 14, a: 14, b: 2 },
        ForgeOp::LoadParam { dst: 4, param: 8 },
        ForgeOp::Mul { dst: 14, a: 14, b: 4 },
        ForgeOp::MixOutL { src: 14 },
        ForgeOp::MixOutR { src: 14 },
    ];

    let program = ForgeProgram {
        id: slug_from_prompt("org.vibe.analog_poly", prompt),
        name: if slow_pad {
            "Warm Dual-Osc Pad".to_string()
        } else {
            "Dual-Osc Poly Synth".to_string()
        },
        kind: ForgeKind::Instrument,
        param_meta,
        ops,
        fuel_limit: DEFAULT_FUEL_LIMIT,
    };

    let presets = vec![ForgePreset {
        name: "Default".to_string(),
        params: vec![0.63, 0.59, 0.65, 0.12, 0.35, 0.5, sus_def, 0.45, 0.7],
    }];

    (program, presets)
}

fn build_tape_saturator_fx(prompt: &str) -> (ForgeProgram, Vec<ForgePreset>) {
    let param_meta = vec![
        ForgeParamSpec::new("Drive", 1.0, 10.0, 2.5, ParamCurve::Linear, "x"),
        ForgeParamSpec::new("Tone", 600.0, 16_000.0, 8_500.0, ParamCurve::Exponential, "Hz"),
        ForgeParamSpec::new("Mix", 0.0, 1.0, 1.0, ParamCurve::Linear, ""),
        ForgeParamSpec::new("Output", 0.1, 2.0, 0.85, ParamCurve::Linear, "x"),
    ];

    let ops = vec![
        ForgeOp::LoadInputL { dst: 0 },
        ForgeOp::LoadInputR { dst: 1 },
        ForgeOp::LoadParam { dst: 4, param: 0 }, // Drive
        ForgeOp::LoadParam { dst: 5, param: 1 }, // Tone
        ForgeOp::LoadParam { dst: 6, param: 2 }, // Mix
        ForgeOp::LoadParam { dst: 7, param: 3 }, // Output
        ForgeOp::LoadConst { dst: 8, value: 0.707 },
        ForgeOp::LoadConst { dst: 9, value: 1.0 },
        ForgeOp::Sub { dst: 10, a: 9, b: 6 },    // dry_mix = 1 - Mix
        // Left channel
        ForgeOp::Mul { dst: 11, a: 0, b: 4 },
        ForgeOp::Tanh { dst: 11, src: 11 },
        ForgeOp::Svf {
            dst: 11,
            filter: 0,
            input_reg: 11,
            cutoff_reg: 5,
            q_reg: 8,
            mode: ForgeSvfMode::Lp12,
        },
        ForgeOp::Mul { dst: 11, a: 11, b: 6 },
        ForgeOp::MulAdd { dst: 11, a: 0, b: 10, c: 11 },
        ForgeOp::Mul { dst: 11, a: 11, b: 7 },
        ForgeOp::MixOutL { src: 11 },
        // Right channel
        ForgeOp::Mul { dst: 12, a: 1, b: 4 },
        ForgeOp::Tanh { dst: 12, src: 12 },
        ForgeOp::Svf {
            dst: 12,
            filter: 1,
            input_reg: 12,
            cutoff_reg: 5,
            q_reg: 8,
            mode: ForgeSvfMode::Lp12,
        },
        ForgeOp::Mul { dst: 12, a: 12, b: 6 },
        ForgeOp::MulAdd { dst: 12, a: 1, b: 10, c: 12 },
        ForgeOp::Mul { dst: 12, a: 12, b: 7 },
        ForgeOp::MixOutR { src: 12 },
    ];

    let program = ForgeProgram {
        id: slug_from_prompt("org.vibe.fx.tape_saturator", prompt),
        name: "Warm Tape Saturator".to_string(),
        kind: ForgeKind::Effect,
        param_meta,
        ops,
        fuel_limit: DEFAULT_FUEL_LIMIT,
    };

    let presets = vec![ForgePreset {
        name: "Warm Console".to_string(),
        params: vec![0.16, 0.80, 1.0, 0.40],
    }];

    (program, presets)
}

fn build_wavefolder_fx(prompt: &str) -> (ForgeProgram, Vec<ForgePreset>) {
    let param_meta = vec![
        ForgeParamSpec::new("Drive", 0.5, 8.0, 2.2, ParamCurve::Linear, "x"),
        ForgeParamSpec::new("Symmetry", -0.5, 0.5, 0.0, ParamCurve::Bipolar, ""),
        ForgeParamSpec::new("Tone", 500.0, 16_000.0, 9_000.0, ParamCurve::Exponential, "Hz"),
        ForgeParamSpec::new("Mix", 0.0, 1.0, 0.85, ParamCurve::Linear, ""),
    ];

    let ops = vec![
        ForgeOp::LoadInputL { dst: 0 },
        ForgeOp::LoadInputR { dst: 1 },
        ForgeOp::LoadParam { dst: 4, param: 0 },
        ForgeOp::LoadParam { dst: 5, param: 1 },
        ForgeOp::LoadParam { dst: 6, param: 2 },
        ForgeOp::LoadParam { dst: 7, param: 3 },
        ForgeOp::LoadConst { dst: 8, value: 0.707 },
        ForgeOp::LoadConst { dst: 9, value: 1.0 },
        ForgeOp::Sub { dst: 10, a: 9, b: 7 },
        ForgeOp::MulAdd { dst: 11, a: 0, b: 4, c: 5 },
        ForgeOp::Fold { dst: 11, src: 11, stages: 3 },
        ForgeOp::Svf {
            dst: 11,
            filter: 0,
            input_reg: 11,
            cutoff_reg: 6,
            q_reg: 8,
            mode: ForgeSvfMode::Lp12,
        },
        ForgeOp::Mul { dst: 11, a: 11, b: 7 },
        ForgeOp::MulAdd { dst: 11, a: 0, b: 10, c: 11 },
        ForgeOp::MixOutL { src: 11 },
        ForgeOp::MulAdd { dst: 12, a: 1, b: 4, c: 5 },
        ForgeOp::Fold { dst: 12, src: 12, stages: 3 },
        ForgeOp::Svf {
            dst: 12,
            filter: 1,
            input_reg: 12,
            cutoff_reg: 6,
            q_reg: 8,
            mode: ForgeSvfMode::Lp12,
        },
        ForgeOp::Mul { dst: 12, a: 12, b: 7 },
        ForgeOp::MulAdd { dst: 12, a: 1, b: 10, c: 12 },
        ForgeOp::MixOutR { src: 12 },
    ];

    let program = ForgeProgram {
        id: slug_from_prompt("org.vibe.fx.wavefolder", prompt),
        name: "West Coast Wavefolder FX".to_string(),
        kind: ForgeKind::Effect,
        param_meta,
        ops,
        fuel_limit: DEFAULT_FUEL_LIMIT,
    };

    (program, Vec::new())
}

fn build_ladder_filter_fx(prompt: &str) -> (ForgeProgram, Vec<ForgePreset>) {
    let param_meta = vec![
        ForgeParamSpec::new("Cutoff", 60.0, 16_000.0, 1_800.0, ParamCurve::Exponential, "Hz"),
        ForgeParamSpec::new("Resonance", 0.0, 3.6, 1.2, ParamCurve::Linear, ""),
        ForgeParamSpec::new("LFO Rate", 0.05, 8.0, 0.8, ParamCurve::Exponential, "Hz"),
        ForgeParamSpec::new("LFO Depth", 0.0, 4_000.0, 600.0, ParamCurve::Linear, "Hz"),
        ForgeParamSpec::new("Mix", 0.0, 1.0, 1.0, ParamCurve::Linear, ""),
    ];

    let ops = vec![
        ForgeOp::LoadInputL { dst: 0 },
        ForgeOp::LoadInputR { dst: 1 },
        ForgeOp::LoadParam { dst: 4, param: 0 },
        ForgeOp::LoadParam { dst: 5, param: 1 },
        ForgeOp::LoadParam { dst: 6, param: 2 },
        ForgeOp::LoadParam { dst: 7, param: 3 },
        ForgeOp::LoadParam { dst: 8, param: 4 },
        ForgeOp::LoadConst { dst: 9, value: 0.0 },
        ForgeOp::Osc {
            dst: 10,
            osc: 0,
            freq_reg: 6,
            mod_reg: 9,
            waveform: OscWaveform::Sine,
        },
        ForgeOp::MulAdd { dst: 11, a: 10, b: 7, c: 4 },
        ForgeOp::LoadConst { dst: 12, value: 1.0 },
        ForgeOp::Sub { dst: 13, a: 12, b: 8 },
        ForgeOp::Ladder {
            dst: 14,
            filter: 0,
            input_reg: 0,
            cutoff_reg: 11,
            res_reg: 5,
        },
        ForgeOp::Mul { dst: 14, a: 14, b: 8 },
        ForgeOp::MulAdd { dst: 14, a: 0, b: 13, c: 14 },
        ForgeOp::MixOutL { src: 14 },
        ForgeOp::Ladder {
            dst: 15,
            filter: 1,
            input_reg: 1,
            cutoff_reg: 11,
            res_reg: 5,
        },
        ForgeOp::Mul { dst: 15, a: 15, b: 8 },
        ForgeOp::MulAdd { dst: 15, a: 1, b: 13, c: 15 },
        ForgeOp::MixOutR { src: 15 },
    ];

    let program = ForgeProgram {
        id: slug_from_prompt("org.vibe.fx.ladder_filter", prompt),
        name: "Resonant Ladder Filter".to_string(),
        kind: ForgeKind::Effect,
        param_meta,
        ops,
        fuel_limit: DEFAULT_FUEL_LIMIT,
    };

    (program, Vec::new())
}

fn build_stereo_delay_fx(prompt: &str) -> (ForgeProgram, Vec<ForgePreset>) {
    let param_meta = vec![
        ForgeParamSpec::new("Time L", 240.0, 48_000.0, 12_000.0, ParamCurve::Linear, "smp"),
        ForgeParamSpec::new("Time R", 240.0, 48_000.0, 16_000.0, ParamCurve::Linear, "smp"),
        ForgeParamSpec::new("Feedback", 0.0, 0.88, 0.45, ParamCurve::Linear, ""),
        ForgeParamSpec::new("Damping", 600.0, 14_000.0, 5_500.0, ParamCurve::Exponential, "Hz"),
        ForgeParamSpec::new("Mix", 0.0, 1.0, 0.4, ParamCurve::Linear, ""),
    ];

    let ops = vec![
        ForgeOp::LoadInputL { dst: 0 },
        ForgeOp::LoadInputR { dst: 1 },
        ForgeOp::LoadParam { dst: 4, param: 0 },
        ForgeOp::LoadParam { dst: 5, param: 1 },
        ForgeOp::LoadParam { dst: 6, param: 2 },
        ForgeOp::LoadParam { dst: 7, param: 3 },
        ForgeOp::LoadParam { dst: 8, param: 4 },
        ForgeOp::LoadConst { dst: 9, value: 0.707 },
        ForgeOp::LoadConst { dst: 10, value: 1.0 },
        ForgeOp::Sub { dst: 11, a: 10, b: 8 },
        // Left delay loop
        ForgeOp::DelayRead {
            dst: 12,
            delay: 0,
            time_samples_reg: 4,
        },
        ForgeOp::Svf {
            dst: 12,
            filter: 0,
            input_reg: 12,
            cutoff_reg: 7,
            q_reg: 9,
            mode: ForgeSvfMode::Lp12,
        },
        ForgeOp::MulAdd { dst: 13, a: 12, b: 6, c: 0 },
        ForgeOp::DelayWrite {
            delay: 0,
            input_reg: 13,
        },
        ForgeOp::Mul { dst: 14, a: 12, b: 8 },
        ForgeOp::MulAdd { dst: 14, a: 0, b: 11, c: 14 },
        ForgeOp::MixOutL { src: 14 },
        // Right delay loop
        ForgeOp::DelayRead {
            dst: 15,
            delay: 1,
            time_samples_reg: 5,
        },
        ForgeOp::Svf {
            dst: 15,
            filter: 1,
            input_reg: 15,
            cutoff_reg: 7,
            q_reg: 9,
            mode: ForgeSvfMode::Lp12,
        },
        ForgeOp::MulAdd { dst: 16, a: 15, b: 6, c: 1 },
        ForgeOp::DelayWrite {
            delay: 1,
            input_reg: 16,
        },
        ForgeOp::Mul { dst: 17, a: 15, b: 8 },
        ForgeOp::MulAdd { dst: 17, a: 1, b: 11, c: 17 },
        ForgeOp::MixOutR { src: 17 },
    ];

    let program = ForgeProgram {
        id: slug_from_prompt("org.vibe.fx.stereo_delay", prompt),
        name: "Stereo Damped Delay".to_string(),
        kind: ForgeKind::Effect,
        param_meta,
        ops,
        fuel_limit: DEFAULT_FUEL_LIMIT,
    };

    (program, Vec::new())
}
