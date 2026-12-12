//! SysEx importer for SYMP Poly-5: reads Sequential Prophet-5 / Prophet-10 (rev 4) and
//! Prophet-6 (`0x2D`) program dumps that the user downloaded themselves and maps each
//! program onto Poly-5's panel.
//!
//! Nothing here ships third-party sounds: files are read from the user's disk at run time.
//! Format sources:
//! - Sequential "Prophet-5 MIDI Implementation":
//!   `F0 01 31|32 02 <group> <program> <152 packed bytes> F7` (parameters in NRPN order).
//! - Sequential "Prophet-6 MIDI Implementation":
//!   `F0 01 2D 02 <bank> <program> <1171 packed bytes> F7` (unpacks to 1,024 bytes).

use alloc::vec::Vec;

use crate::poly5_pro::{p, POLY5_PARAM_COUNT, POLY5_PARAM_SPECS};

/// One program pulled out of a .syx file.
#[derive(Debug, Clone)]
pub struct ImportedPatch {
    /// e.g. "P5 3-17", "P10 1-04", or "P6 2-42" (group/bank-program, as on the hardware).
    pub label: [u8; 12],
    pub label_len: usize,
    pub values: [f32; POLY5_PARAM_COUNT],
}

impl ImportedPatch {
    pub fn label(&self) -> &str {
        core::str::from_utf8(&self.label[..self.label_len]).unwrap_or("P5")
    }
}

/// Unpack Sequential's "packed MS bit" format: every 8 MIDI bytes carry 7 data bytes, the first
/// byte holding the stripped top bits (bit 0 = first data byte).
pub fn unpack_ms_bit(packed: &[u8], out: &mut Vec<u8>) {
    for chunk in packed.chunks(8) {
        let msbs = chunk[0];
        for (i, &b) in chunk.iter().skip(1).enumerate() {
            out.push((b & 0x7f) | (((msbs >> i) & 1) << 7));
        }
    }
}

/// Parse every Prophet-5/10 rev 4 (`0x31`/`0x32`) and Prophet-6 (`0x2D`) program dump found in
/// `data` (a .syx file may hold one program or a whole bank of back-to-back messages). Messages
/// from other instruments are skipped.
pub fn parse_prophet5_syx(data: &[u8]) -> Vec<ImportedPatch> {
    let mut out = Vec::new();
    let mut i = 0usize;
    let mut raw = Vec::with_capacity(1024);
    while i < data.len() {
        if data[i] != 0xF0 {
            i += 1;
            continue;
        }
        let end = match data[i..].iter().position(|&b| b == 0xF7) {
            Some(e) => i + e,
            None => break,
        };
        let msg = &data[i..end];
        i = end + 1;
        // F0 01 <2D = Prophet-6 | 31 = Prophet-5 | 32 = Prophet-10> 02 <bank/group> <program> <packed...>
        if msg.len() < 6 + 8 || msg[1] != 0x01 || msg[3] != 0x02 {
            continue;
        }
        let model = msg[2];
        if !(model == 0x2D || model == 0x31 || model == 0x32) {
            continue;
        }
        let group = msg[4];
        let program = msg[5];
        raw.clear();
        unpack_ms_bit(&msg[6..], &mut raw);
        let mut patch = ImportedPatch {
            label: [b' '; 12],
            label_len: 0,
            values: [0.0; POLY5_PARAM_COUNT],
        };
        if model == 0x2D {
            if raw.len() < 1024 {
                continue;
            }
            write_label(&mut patch, model, group, program);
            map_prophet6(&raw, &mut patch.values);
        } else {
            if raw.len() < 54 {
                continue;
            }
            write_label(&mut patch, model, group, program);
            map_prophet5(&raw, &mut patch.values);
        }
        out.push(patch);
    }
    out
}

fn write_label(p: &mut ImportedPatch, model: u8, group: u8, program: u8) {
    let mut buf = [b' '; 12];
    let mut n = 0;
    let prefix: &[u8] = match model {
        0x32 => b"P10 ",
        0x2D => b"P6 ",
        _ => b"P5 ",
    };
    for &c in prefix.iter() {
        buf[n] = c;
        n += 1;
    }
    let g = group.min(9);
    buf[n] = b'0' + g;
    n += 1;
    buf[n] = b'-';
    n += 1;
    let pr = program.min(99);
    buf[n] = b'0' + pr / 10;
    buf[n + 1] = b'0' + pr % 10;
    n += 2;
    p.label = buf;
    p.label_len = n;
}

/// Map rev-4 program bytes (NRPN order, mostly 0..120) onto Poly-5's 0..100 panel.
fn map_prophet5(b: &[u8], v: &mut [f32; POLY5_PARAM_COUNT]) {
    for spec in POLY5_PARAM_SPECS.iter() {
        v[spec.id as usize] = spec.default;
    }
    let k120 = |x: u8| (x.min(120) as f32) * (100.0 / 120.0);
    let k127 = |x: u8| (x.min(127) as f32) * (100.0 / 127.0);
    let sw = |x: u8| if x != 0 { 1.0 } else { 0.0 };
    let set = |v: &mut [f32; POLY5_PARAM_COUNT], id: u32, x: f32| v[id as usize] = x;

    set(v, p::OSC_A_FREQ, k120(b[0]));
    set(v, p::OSC_B_FREQ, k120(b[1]));
    set(v, p::OSC_B_FINE, k127(b[2]));
    set(v, p::OSC_A_SAW, sw(b[3]));
    set(v, p::OSC_A_PULSE, sw(b[4]));
    set(v, p::OSC_B_SAW, sw(b[5]));
    set(v, p::OSC_B_TRI, sw(b[6]));
    set(v, p::OSC_B_PULSE, sw(b[7]));
    set(v, p::OSC_A_PW, k120(b[8]));
    set(v, p::OSC_B_PW, k120(b[9]));
    set(v, p::OSC_A_SYNC, sw(b[10]));
    set(v, p::OSC_B_LOW_FREQ, sw(b[11]));
    set(v, p::OSC_B_KEYBOARD, sw(b[12]));
    set(v, p::GLIDE, k120(b[13]));
    set(v, p::MIX_OSC_A, k120(b[14]));
    set(v, p::MIX_OSC_B, k120(b[15]));
    set(v, p::MIX_NOISE, k120(b[16]));
    set(v, p::FILTER_CUTOFF, k120(b[17]));
    set(v, p::FILTER_RES, k120(b[18]));
    set(v, p::FILTER_KEYBOARD, (b[19].min(2) as f32) * 50.0);
    // Rev 1/2 (SSM) filter selected -> the OTA ladder model; rev 3/4 -> the classic model.
    set(v, p::FILTER_VERSION, if b[20] != 0 { 1.0 } else { 0.0 });
    set(v, p::LFO_FREQ, k120(b[21]));
    // Rev 4's "initial amount" works like a parked mod wheel.
    set(v, p::MOD_WHEEL, k120(b[22]));
    set(v, p::LFO_SAW, sw(b[23]));
    set(v, p::LFO_TRI, sw(b[24]));
    set(v, p::LFO_PULSE, sw(b[25]));
    set(v, p::WHEEL_LFO_NOISE, k120(b[26]));
    set(v, p::WHEEL_FREQ_A, sw(b[27]));
    set(v, p::WHEEL_FREQ_B, sw(b[28]));
    set(v, p::WHEEL_PW_A, sw(b[29]));
    set(v, p::WHEEL_PW_B, sw(b[30]));
    set(v, p::WHEEL_FILTER, sw(b[31]));
    set(v, p::POLYMOD_FILTER_ENV, k127(b[32]));
    set(v, p::POLYMOD_OSC_B, k120(b[33]));
    set(v, p::POLYMOD_FREQ_A, sw(b[34]));
    set(v, p::POLYMOD_PW_A, sw(b[35]));
    set(v, p::POLYMOD_FILT, sw(b[36]));
    set(v, p::ANALOG, k127(b[37]));
    set(v, p::FILTER_ENV_AMT, k120(b[40]));
    set(v, p::VELOCITY, if b[41] != 0 || b[42] != 0 { 1.0 } else { 0.0 });
    set(v, p::FILTER_ATTACK, k120(b[43]));
    set(v, p::AMP_ATTACK, k120(b[44]));
    set(v, p::FILTER_DECAY, k120(b[45]));
    set(v, p::AMP_DECAY, k120(b[46]));
    set(v, p::FILTER_SUSTAIN, k120(b[47]));
    set(v, p::AMP_SUSTAIN, k120(b[48]));
    set(v, p::FILTER_RELEASE, k120(b[49]));
    set(v, p::AMP_RELEASE, k120(b[50]));
    set(v, p::RELEASE, sw(b[51]));
    set(v, p::UNISON, sw(b[52]));
    // The hardware has no delay; start imported programs dry.
    set(v, p::DELAY_ON, 0.0);
    set(v, p::ACTIVE_VOICES, 5.0);
}

/// Map Sequential Prophet-6 (`0x2D`) 1,024-byte unpacked program data onto Poly-5's 0..100 panel.
fn map_prophet6(b: &[u8], v: &mut [f32; POLY5_PARAM_COUNT]) {
    for spec in POLY5_PARAM_SPECS.iter() {
        v[spec.id as usize] = spec.default;
    }
    let k60 = |x: u8| (x.min(60) as f32) * (100.0 / 60.0);
    let k127 = |x: u8| (x.min(127) as f32) * (100.0 / 127.0);
    let k164 = |x: u8| (x.min(164) as f32) * (100.0 / 164.0);
    let k254 = |x: u8| (x.min(254) as f32) * (100.0 / 254.0);
    let k255 = |x: u8| (x as f32) * (100.0 / 255.0);
    let sw = |x: u8| if x != 0 { 1.0 } else { 0.0 };
    let set = |v: &mut [f32; POLY5_PARAM_COUNT], id: u32, x: f32| v[id as usize] = x;

    // VCO 1 (NRPN 0..4)
    set(v, p::OSC_A_FREQ, k60(b[0]));
    set(v, p::OSC_A_SYNC, sw(b[1]));
    set(v, p::MIX_OSC_A, k127(b[2]));
    let shape1 = b[3].min(254);
    set(v, p::OSC_A_SAW, if shape1 < 170 { 1.0 } else { 0.0 });
    set(v, p::OSC_A_PULSE, if shape1 >= 128 { 1.0 } else { 0.0 });
    set(v, p::OSC_A_PW, k255(b[4]));

    // VCO 2 (NRPN 5..11)
    set(v, p::OSC_B_FREQ, k60(b[5]));
    set(v, p::OSC_B_FINE, k254(b[6]));
    set(v, p::MIX_OSC_B, k127(b[7]));
    let shape2 = b[8].min(254);
    set(v, p::OSC_B_TRI, if shape2 < 85 { 1.0 } else { 0.0 });
    set(v, p::OSC_B_SAW, if (85..170).contains(&shape2) { 1.0 } else { 0.0 });
    set(v, p::OSC_B_PULSE, if shape2 >= 170 { 1.0 } else { 0.0 });
    set(v, p::OSC_B_PW, k255(b[9]));
    set(v, p::OSC_B_LOW_FREQ, sw(b[10]));
    set(v, p::OSC_B_KEYBOARD, sw(b[11]));

    // Mixer Noise, Slop, Glide, Unison (NRPN 13..17)
    set(v, p::MIX_NOISE, k127(b[13]));
    set(v, p::ANALOG, k127(b[14]));
    set(v, p::GLIDE, if b[15] != 0 { k127(b[16]) } else { 0.0 });
    set(v, p::UNISON, sw(b[17]));

    // Low-Pass & High-Pass Filters (NRPN 45..52)
    set(v, p::FILTER_CUTOFF, k164(b[45]));
    set(v, p::FILTER_RES, k255(b[46]));
    set(v, p::FILTER_KEYBOARD, (b[47].min(2) as f32) * 50.0);
    // Engage Poly-5 HPF mode when Prophet-6 HPF cutoff is raised past midpoint.
    set(v, p::FILTER_HPF, if b[49] >= 82 { 1.0 } else { 0.0 });
    // Prophet-6 uses a discrete 4-pole resonant ladder/OTA LPF.
    set(v, p::FILTER_VERSION, 1.0);

    // Filter Envelope (NRPN 53..57, bipolar amount centered at 127)
    let f_env_signed = b[53].min(254) as f32 - 127.0;
    set(v, p::FILTER_INVERT_ENV, if f_env_signed < 0.0 { 1.0 } else { 0.0 });
    set(v, p::FILTER_ENV_AMT, (f_env_signed.abs() / 127.0) * 100.0);
    set(v, p::FILTER_ATTACK, k127(b[54]));
    set(v, p::FILTER_DECAY, k127(b[55]));
    set(v, p::FILTER_SUSTAIN, k127(b[56]));
    set(v, p::FILTER_RELEASE, k127(b[57]));

    // Amp Envelope & Velocity (NRPN 48, 59..63)
    set(v, p::VELOCITY, if b[48] != 0 || b[59] != 0 { 1.0 } else { 0.0 });
    set(v, p::AMP_ATTACK, k127(b[60]));
    set(v, p::AMP_DECAY, k127(b[61]));
    set(v, p::AMP_SUSTAIN, k127(b[62]));
    set(v, p::AMP_RELEASE, k127(b[63]));
    set(v, p::RELEASE, 1.0);

    // LFO (NRPN 64..71)
    set(v, p::LFO_FREQ, k255(b[64]));
    set(v, p::MOD_WHEEL, k255(b[65]));
    let lfo_shape = b[66];
    set(v, p::LFO_TRI, if lfo_shape == 0 || lfo_shape == 4 { 1.0 } else { 0.0 });
    set(v, p::LFO_SAW, if lfo_shape == 1 || lfo_shape == 2 || lfo_shape == 4 { 1.0 } else { 0.0 });
    set(v, p::LFO_PULSE, if lfo_shape == 3 || lfo_shape == 4 { 1.0 } else { 0.0 });
    set(v, p::WHEEL_LFO_NOISE, 0.0);
    set(v, p::WHEEL_FREQ_A, sw(b[67]));
    set(v, p::WHEEL_FREQ_B, sw(b[68]));
    set(v, p::WHEEL_PW_A, sw(b[69]));
    set(v, p::WHEEL_PW_B, sw(b[69]));
    set(v, p::WHEEL_FILTER, sw(b[71]));

    // Poly-Mod (NRPN 75..80)
    set(v, p::POLYMOD_FILTER_ENV, k254(b[75]));
    let pm_osc2 = ((b[76].min(254) as f32 - 127.0).abs() / 127.0) * 100.0;
    set(v, p::POLYMOD_OSC_B, pm_osc2);
    set(v, p::POLYMOD_FREQ_A, sw(b[77]));
    set(v, p::POLYMOD_PW_A, sw(b[79]));
    set(v, p::POLYMOD_FILT, sw(b[80]));

    set(v, p::DELAY_ON, 0.0);
    set(v, p::ACTIVE_VOICES, 6.0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use symp_model::{SympEvent, SympEventKind, SympInstrument};

    fn pack(data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        for chunk in data.chunks(7) {
            let mut msbs = 0u8;
            for (i, &b) in chunk.iter().enumerate() {
                msbs |= (b >> 7) << i;
            }
            out.push(msbs);
            out.extend(chunk.iter().map(|b| b & 0x7f));
        }
        out
    }

    #[test]
    fn round_trips_a_synthetic_program_dump() {
        let mut prog = [0u8; 128];
        prog[0] = 60; // Osc A mid
        prog[3] = 1; // saw A
        prog[17] = 120; // cutoff full
        prog[19] = 2; // full keyboard tracking
        prog[51] = 1; // release on
        let mut msg = vec![0xF0, 0x01, 0x31, 0x02, 3, 17];
        msg.extend(pack(&prog));
        msg.push(0xF7);
        // Garbage and a message from another device around it.
        let mut file = vec![0x00, 0xF0, 0x43, 0x00, 0xF7];
        file.extend(&msg);
        let got = parse_prophet5_syx(&file);
        assert_eq!(got.len(), 1);
        let p0 = &got[0];
        assert_eq!(p0.label(), "P5 3-17");
        assert!((p0.values[p::OSC_A_FREQ as usize] - 50.0).abs() < 1e-3);
        assert_eq!(p0.values[p::OSC_A_SAW as usize], 1.0);
        assert!((p0.values[p::FILTER_CUTOFF as usize] - 100.0).abs() < 1e-3);
        assert_eq!(p0.values[p::FILTER_KEYBOARD as usize], 100.0);
        assert_eq!(p0.values[p::RELEASE as usize], 1.0);

        let mut eng = crate::poly5_pro::SympPoly5ProEngine::new(48_000.0);
        eng.load_patch(&p0.values);
    }

    #[test]
    fn round_trips_a_synthetic_prophet6_program_dump() {
        let mut prog = [0u8; 1024];
        prog[0] = 30; // VCO 1 Freq mid (50%)
        prog[2] = 127; // VCO 1 Level full
        prog[3] = 100; // VCO 1 Shape -> Saw
        prog[4] = 128; // VCO 1 PW ~50%
        prog[5] = 30; // VCO 2 Freq mid (50%)
        prog[6] = 135; // VCO 2 Fine slight detune
        prog[7] = 100; // VCO 2 Level
        prog[8] = 200; // VCO 2 Shape -> Pulse
        prog[9] = 128; // VCO 2 PW ~50%
        prog[11] = 1; // VCO 2 Keyboard on
        prog[14] = 32; // Slop
        prog[15] = 1; // Glide on
        prog[16] = 40; // Glide rate
        prog[45] = 140; // LPF Cutoff bright
        prog[46] = 80; // LPF Res moderate
        prog[47] = 2; // LPF Kbd full
        prog[49] = 0; // HPF off
        prog[53] = 200; // Filter Env Amt positive
        prog[54] = 5; // Filter Attack fast
        prog[55] = 60; // Filter Decay
        prog[56] = 70; // Filter Sustain
        prog[57] = 40; // Filter Release
        prog[60] = 2; // Amp Attack fast
        prog[61] = 50; // Amp Decay
        prog[62] = 100; // Amp Sustain strong
        prog[63] = 40; // Amp Release
        prog[64] = 90; // LFO Freq
        prog[65] = 20; // LFO Init Amt
        prog[66] = 0; // LFO Tri
        prog[67] = 1; // LFO -> Freq 1
        prog[75] = 180; // Poly-Mod Filter Env
        prog[76] = 160; // Poly-Mod Osc 2
        prog[80] = 1; // Poly-Mod -> LPF

        let packed = pack(&prog);
        assert_eq!(packed.len(), 1171, "1024 bytes must pack to 1171 MIDI bytes");

        let mut msg = vec![0xF0, 0x01, 0x2D, 0x02, 2, 42];
        msg.extend(&packed);
        msg.push(0xF7);
        assert_eq!(msg.len(), 1178, "Prophet-6 program dump must be 1178 bytes");

        let got = parse_prophet5_syx(&msg);
        assert_eq!(got.len(), 1);
        let p0 = &got[0];
        assert_eq!(p0.label(), "P6 2-42");
        assert!((p0.values[p::OSC_A_FREQ as usize] - 50.0).abs() < 1e-3);
        assert_eq!(p0.values[p::OSC_A_SAW as usize], 1.0);
        assert_eq!(p0.values[p::OSC_B_PULSE as usize], 1.0);
        assert_eq!(p0.values[p::FILTER_KEYBOARD as usize], 100.0);
        assert_eq!(p0.values[p::FILTER_HPF as usize], 0.0);
        assert_eq!(p0.values[p::FILTER_INVERT_ENV as usize], 0.0);
        assert!(p0.values[p::GLIDE as usize] > 30.0);
        assert_eq!(p0.values[p::ACTIVE_VOICES as usize], 6.0);
        assert_eq!(p0.values[p::POLYMOD_FILT as usize], 1.0);

        let mut eng = crate::poly5_pro::SympPoly5ProEngine::new(48_000.0);
        eng.load_patch(&p0.values);
        let evs = [
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 60, velocity: 0.85 } },
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 64, velocity: 0.85 } },
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 67, velocity: 0.85 } },
        ];
        let mut l = vec![0.0_f32; 12_000];
        let mut r = vec![0.0_f32; 12_000];
        eng.process(&evs, &mut l, &mut r);
        let mut peak = 0.0_f32;
        for (&a, &b) in l.iter().zip(r.iter()) {
            assert!(a.is_finite() && b.is_finite());
            peak = peak.max(a.abs()).max(b.abs());
        }
        assert!(peak > 0.01 && peak <= 1.0, "Prophet-6 decoded patch must be audible & bounded, peak={peak}");
    }
}
