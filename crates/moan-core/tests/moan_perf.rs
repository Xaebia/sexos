// SPDX-License-Identifier: GPL-3.0-only
//! Performance benchmarks and parity/edge-case verification for `moan_core::stem_arena`
//! and `moan_core::voice_cleanup` (AMOK19-S15).

use core::hint::black_box;
use std::time::Instant;

use moan_core::{
    stem_arena::{
        crc32_ieee, crc32_pcm_frames, AudioStemArena, AudioStemArenaConfig, AudioStemDescriptor,
        StemBusRole, StemPublishMeta,
    },
    voice_cleanup::{DeEsser, SpeechLeveler, VoiceCleanupChain, VoiceDenoise, VoicePreset},
    Frame, RATE,
};

const CRC_POLY: u32 = 0xEDB8_8320;

fn reference_crc32_bitwise(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ CRC_POLY;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

fn make_test_bytes(len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    let mut x = 0x9E37_79B9u32;
    for i in 0..len {
        x = x.wrapping_mul(1664525).wrapping_add(1013904223 ^ (i as u32));
        out.push((x >> 24) as u8);
    }
    out
}

fn make_test_pcm_frames(frame_count: usize) -> Vec<Frame> {
    let mut out = Vec::with_capacity(frame_count);
    let mut x = 0x1234_5678u32;
    for i in 0..frame_count {
        x = x.wrapping_mul(1664525).wrapping_add(1013904223);
        let l = ((x >> 16) as i16).wrapping_add((i & 0xFF) as i16);
        x = x.wrapping_mul(1664525).wrapping_add(1013904223);
        let r = ((x >> 16) as i16).wrapping_sub((i & 0x7F) as i16);
        out.push([l, r]);
    }
    out
}

fn make_voice_signal_48k(len: usize) -> Vec<[f32; 2]> {
    let mut seed = 0xA5A5_5A5Au32;
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let t = i as f32 / RATE as f32;
        // Speech formants + sibilance burst + mild room noise
        let speech = 0.22 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
            + 0.14 * (2.0 * std::f32::consts::PI * 660.0 * t).sin()
            + 0.10 * (2.0 * std::f32::consts::PI * 1950.0 * t).sin()
            + 0.18 * (2.0 * std::f32::consts::PI * 6500.0 * t).sin();
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let noise = (((seed >> 8) as f32) / 16_777_216.0 * 2.0 - 1.0) * 0.015;
        let l = speech + noise;
        let r = 0.9 * speech - noise;
        out.push([l, r]);
    }
    out
}

fn compute_snr_db_and_max_err(reference: &[[f32; 2]], candidate: &[[f32; 2]]) -> (f64, f64) {
    assert_eq!(reference.len(), candidate.len());
    let mut sig_pow = 0.0f64;
    let mut err_pow = 0.0f64;
    let mut max_err = 0.0f64;
    for (r, c) in reference.iter().zip(candidate.iter()) {
        for ch in 0..2 {
            let rv = r[ch] as f64;
            let cv = c[ch] as f64;
            let diff = (rv - cv).abs();
            if diff > max_err {
                max_err = diff;
            }
            sig_pow += rv * rv;
            err_pow += diff * diff;
        }
    }
    let snr_db = if err_pow == 0.0 {
        f64::INFINITY
    } else if sig_pow == 0.0 {
        0.0
    } else {
        10.0 * (sig_pow / err_pow).log10()
    };
    (snr_db, max_err)
}

// ============================================================================
// Exact std-math Reference Implementations for Voice DSP Parity Verification
// ============================================================================

#[inline]
fn ref_sanitize(x: f32) -> f32 {
    if x.is_finite() {
        x
    } else {
        0.0
    }
}

#[inline]
fn ref_db_to_lin(db: f32) -> f32 {
    if !db.is_finite() || db <= -120.0 {
        0.0
    } else {
        10.0f32.powf(db / 20.0)
    }
}

#[inline]
fn ref_lin_to_db(lin: f32) -> f32 {
    let a = lin.abs();
    if !a.is_finite() || a <= 1e-6 {
        -120.0
    } else {
        20.0 * a.log10()
    }
}

#[inline]
fn ref_time_coeff(ms: f32, sr: f32) -> f32 {
    let denom = ms.max(0.05) * 0.001 * sr.max(1.0);
    moan_core::dsp_math::exp_f32(-1.0 / denom)
}

#[derive(Clone)]
struct RefBiquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: [f64; 2],
    z2: [f64; 2],
}

impl RefBiquad {
    fn lowpass(freq_hz: f32, q: f32, sample_rate: f32) -> Self {
        let sr = (sample_rate as f64).max(1000.0);
        let fc = (freq_hz as f64).clamp(5.0, sr * 0.45);
        let q = (q as f64).clamp(0.25, 20.0);
        let w0 = std::f64::consts::TAU * fc / sr;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        let b1 = 1.0 - cos_w0;
        Self {
            b0: (0.5 * b1) / a0,
            b1: b1 / a0,
            b2: (0.5 * b1) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            z1: [0.0; 2],
            z2: [0.0; 2],
        }
    }

    fn highpass(freq_hz: f32, q: f32, sample_rate: f32) -> Self {
        let sr = (sample_rate as f64).max(1000.0);
        let fc = (freq_hz as f64).clamp(5.0, sr * 0.45);
        let q = (q as f64).clamp(0.25, 20.0);
        let w0 = std::f64::consts::TAU * fc / sr;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        let b0 = 0.5 * (1.0 + cos_w0);
        Self {
            b0: b0 / a0,
            b1: -(1.0 + cos_w0) / a0,
            b2: b0 / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            z1: [0.0; 2],
            z2: [0.0; 2],
        }
    }

    #[inline]
    fn process(&mut self, input: [f32; 2]) -> [f32; 2] {
        let mut out = [0.0f32; 2];
        for c in 0..2 {
            let x = ref_sanitize(input[c]) as f64;
            let y = self.b0 * x + self.z1[c];
            self.z1[c] = self.b1 * x - self.a1 * y + self.z2[c];
            self.z2[c] = self.b2 * x - self.a2 * y;
            out[c] = y as f32;
        }
        out
    }
}

#[derive(Clone)]
struct RefAllpass1 {
    coeff: f64,
    x1: [f64; 2],
    y1: [f64; 2],
}

impl RefAllpass1 {
    fn new(freq_hz: f32, sample_rate: f32) -> Self {
        let sr = (sample_rate as f64).max(1000.0);
        let fc = (freq_hz as f64).clamp(5.0, sr * 0.45);
        let k = (std::f64::consts::PI * fc / sr).tan();
        Self {
            coeff: (k - 1.0) / (k + 1.0),
            x1: [0.0; 2],
            y1: [0.0; 2],
        }
    }

    #[inline]
    fn process(&mut self, input: [f32; 2]) -> [f32; 2] {
        let mut out = [0.0f32; 2];
        for c in 0..2 {
            let x = ref_sanitize(input[c]) as f64;
            let y = self.coeff * x + self.x1[c] - self.coeff * self.y1[c];
            self.x1[c] = x;
            self.y1[c] = y;
            out[c] = y as f32;
        }
        out
    }
}

#[derive(Clone)]
struct RefLr2 {
    lp: RefBiquad,
    hp: RefBiquad,
}

impl RefLr2 {
    fn new(freq_hz: f32, sr: f32) -> Self {
        Self {
            lp: RefBiquad::lowpass(freq_hz, 0.5, sr),
            hp: RefBiquad::highpass(freq_hz, 0.5, sr),
        }
    }
    fn split(&mut self, input: [f32; 2]) -> ([f32; 2], [f32; 2]) {
        let low = self.lp.process(input);
        let high = self.hp.process(input);
        (low, [-high[0], -high[1]])
    }
}

struct RefVoiceDenoise {
    reduction_db: f32,
    min_gain: f32,
    sensitivity: f32,
    split_1500: RefLr2,
    split_400: RefLr2,
    split_5000: RefLr2,
    split_180: RefLr2,
    split_800: RefLr2,
    split_2800: RefLr2,
    split_8500: RefLr2,
    ap_l_5000: RefAllpass1,
    ap_l_2800: RefAllpass1,
    ap_l_8500: RefAllpass1,
    ap_h_400: RefAllpass1,
    ap_h_180: RefAllpass1,
    ap_h_800: RefAllpass1,
    ap_ll_800: RefAllpass1,
    ap_lh_180: RefAllpass1,
    ap_hl_8500: RefAllpass1,
    ap_hh_2800: RefAllpass1,
    band_env: [f32; 8],
    noise_floor: [f32; 8],
    band_gain: [f32; 8],
    calibrated_frames: u64,
    warm_up_frames: u64,
    env_attack: f32,
    env_release: f32,
    floor_down: f32,
    floor_up: f32,
    gain_attack: f32,
    gain_release: f32,
}

impl RefVoiceDenoise {
    fn new() -> Self {
        let sr = RATE as f32;
        Self {
            reduction_db: 16.0,
            min_gain: ref_db_to_lin(-16.0),
            sensitivity: 1.6,
            split_1500: RefLr2::new(1500.0, sr),
            split_400: RefLr2::new(400.0, sr),
            split_5000: RefLr2::new(5000.0, sr),
            split_180: RefLr2::new(180.0, sr),
            split_800: RefLr2::new(800.0, sr),
            split_2800: RefLr2::new(2800.0, sr),
            split_8500: RefLr2::new(8500.0, sr),
            ap_l_5000: RefAllpass1::new(5000.0, sr),
            ap_l_2800: RefAllpass1::new(2800.0, sr),
            ap_l_8500: RefAllpass1::new(8500.0, sr),
            ap_h_400: RefAllpass1::new(400.0, sr),
            ap_h_180: RefAllpass1::new(180.0, sr),
            ap_h_800: RefAllpass1::new(800.0, sr),
            ap_ll_800: RefAllpass1::new(800.0, sr),
            ap_lh_180: RefAllpass1::new(180.0, sr),
            ap_hl_8500: RefAllpass1::new(8500.0, sr),
            ap_hh_2800: RefAllpass1::new(2800.0, sr),
            band_env: [0.0; 8],
            noise_floor: [1e-4; 8],
            band_gain: [1.0; 8],
            calibrated_frames: 0,
            warm_up_frames: (sr * 0.015) as u64,
            env_attack: ref_time_coeff(4.0, sr),
            env_release: ref_time_coeff(55.0, sr),
            floor_down: ref_time_coeff(35.0, sr),
            floor_up: ref_time_coeff(2500.0, sr),
            gain_attack: ref_time_coeff(8.0, sr),
            gain_release: ref_time_coeff(85.0, sr),
        }
    }

    fn process_frame(&mut self, frame: [f32; 2]) -> [f32; 2] {
        let (l, h) = self.split_1500.split(frame);
        let l = self.ap_l_8500.process(self.ap_l_2800.process(self.ap_l_5000.process(l)));
        let h = self.ap_h_800.process(self.ap_h_180.process(self.ap_h_400.process(h)));
        let (ll, lh) = self.split_400.split(l);
        let (hl, hh) = self.split_5000.split(h);
        let ll = self.ap_ll_800.process(ll);
        let lh = self.ap_lh_180.process(lh);
        let hl = self.ap_hl_8500.process(hl);
        let hh = self.ap_hh_2800.process(hh);
        let (b0, b1) = self.split_180.split(ll);
        let (b2, b3) = self.split_800.split(lh);
        let (b4, b5) = self.split_2800.split(hl);
        let (b6, b7) = self.split_8500.split(hh);
        let bands = [b0, b1, b2, b3, b4, b5, b6, b7];

        self.calibrated_frames = self.calibrated_frames.saturating_add(1);
        let init_phase = self.calibrated_frames <= self.warm_up_frames;

        let mut out = [0.0f32; 2];
        for b in 0..8 {
            let level = (0.5 * (bands[b][0] * bands[b][0] + bands[b][1] * bands[b][1])).sqrt();
            let ec = if level > self.band_env[b] {
                self.env_attack
            } else {
                self.env_release
            };
            self.band_env[b] = ec * self.band_env[b] + (1.0 - ec) * level;

            if self.calibrated_frames == self.warm_up_frames / 2 + 1 {
                self.noise_floor[b] = self.band_env[b].max(1e-6);
            } else if !init_phase {
                let fc = if self.band_env[b] < self.noise_floor[b] {
                    self.floor_down
                } else {
                    self.floor_up
                };
                self.noise_floor[b] = (fc * self.noise_floor[b] + (1.0 - fc) * self.band_env[b]).max(1e-6);
            }

            let target_gain = if init_phase || self.reduction_db <= 0.0 {
                1.0
            } else {
                let env_sq = self.band_env[b] * self.band_env[b];
                let thresh = self.noise_floor[b] * self.sensitivity;
                let thresh_sq = thresh * thresh;
                if env_sq <= 1e-12 {
                    self.min_gain
                } else {
                    let snr_excess = (env_sq - thresh_sq).max(0.0) / (env_sq + 1e-12);
                    let wiener = snr_excess.sqrt();
                    self.min_gain + (1.0 - self.min_gain) * wiener
                }
            };

            let gc = if target_gain > self.band_gain[b] {
                self.gain_attack
            } else {
                self.gain_release
            };
            self.band_gain[b] = gc * self.band_gain[b] + (1.0 - gc) * target_gain;
            out[0] += bands[b][0] * self.band_gain[b];
            out[1] += bands[b][1] * self.band_gain[b];
        }
        out
    }
}

struct RefDeEsser {
    threshold_db: f32,
    threshold_lin: f32,
    ratio: f32,
    max_reduction_db: f32,
    lp1: RefBiquad,
    lp2: RefBiquad,
    hp1: RefBiquad,
    hp2: RefBiquad,
    sc_lp_10k: RefBiquad,
    env: f32,
    attack_coeff: f32,
    release_coeff: f32,
}

impl RefDeEsser {
    fn new() -> Self {
        let sr = RATE as f32;
        let q = 0.70710678;
        Self {
            threshold_db: -24.0,
            threshold_lin: ref_db_to_lin(-24.0),
            ratio: 5.5,
            max_reduction_db: 12.0,
            lp1: RefBiquad::lowpass(4500.0, q, sr),
            lp2: RefBiquad::lowpass(4500.0, q, sr),
            hp1: RefBiquad::highpass(4500.0, q, sr),
            hp2: RefBiquad::highpass(4500.0, q, sr),
            sc_lp_10k: RefBiquad::lowpass(10_000.0, q, sr),
            env: 0.0,
            attack_coeff: ref_time_coeff(0.8, sr),
            release_coeff: ref_time_coeff(45.0, sr),
        }
    }

    fn process_frame(&mut self, frame: [f32; 2]) -> [f32; 2] {
        let low = self.lp2.process(self.lp1.process(frame));
        let high = self.hp2.process(self.hp1.process(frame));
        let sib_band = self.sc_lp_10k.process(high);

        let sib_peak = sib_band[0].abs().max(sib_band[1].abs());
        let c = if sib_peak > self.env {
            self.attack_coeff
        } else {
            self.release_coeff
        };
        self.env = c * self.env + (1.0 - c) * sib_peak;

        let gain = if self.env > self.threshold_lin {
            let env_db = ref_lin_to_db(self.env);
            let over_db = (env_db - self.threshold_db).max(0.0);
            let red_db = (over_db * (1.0 - 1.0 / self.ratio)).min(self.max_reduction_db);
            ref_db_to_lin(-red_db)
        } else {
            1.0
        };
        [low[0] + high[0] * gain, low[1] + high[1] * gain]
    }
}

struct RefSpeechLeveler {
    target_db: f32,
    gate_db: f32,
    max_boost_db: f32,
    max_cut_db: f32,
    rms_sq: f32,
    rms_coeff: f32,
    gain_lin: f32,
    gain_attack: f32,
    gain_release: f32,
    peak_ceiling: f32,
}

impl RefSpeechLeveler {
    fn new() -> Self {
        let sr = RATE as f32;
        Self {
            target_db: -16.0,
            gate_db: -48.0,
            max_boost_db: 12.0,
            max_cut_db: 18.0,
            rms_sq: 0.0,
            rms_coeff: ref_time_coeff(120.0, sr),
            gain_lin: 1.0,
            gain_attack: ref_time_coeff(18.0, sr),
            gain_release: ref_time_coeff(220.0, sr),
            peak_ceiling: ref_db_to_lin(-1.0),
        }
    }

    fn process_frame(&mut self, frame: [f32; 2]) -> [f32; 2] {
        let x0 = ref_sanitize(frame[0]);
        let x1 = ref_sanitize(frame[1]);
        let energy = 0.5 * (x0 * x0 + x1 * x1);
        self.rms_sq = self.rms_coeff * self.rms_sq + (1.0 - self.rms_coeff) * energy;
        let rms = self.rms_sq.sqrt();
        let rms_db = ref_lin_to_db(rms);

        let desired_gain = if rms_db < self.gate_db {
            1.0
        } else {
            let delta_db = (self.target_db - rms_db).clamp(-self.max_cut_db, self.max_boost_db);
            ref_db_to_lin(delta_db * 0.9)
        };

        let gc = if desired_gain < self.gain_lin {
            self.gain_attack
        } else {
            self.gain_release
        };
        self.gain_lin = gc * self.gain_lin + (1.0 - gc) * desired_gain;

        let mut y0 = x0 * self.gain_lin;
        let mut y1 = x1 * self.gain_lin;
        let peak = y0.abs().max(y1.abs());
        if peak > self.peak_ceiling {
            let scale = self.peak_ceiling / peak;
            y0 *= scale;
            y1 *= scale;
        }
        [y0, y1]
    }
}

// ============================================================================
// Correctness, Parity & Edge-Case Tests
// ============================================================================

#[test]
fn crc32_ieee_and_pcm_frames_exact_parity_across_odd_and_unaligned_lengths() {
    assert_eq!(crc32_ieee(b""), 0x0000_0000);
    assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);

    let big = make_test_bytes(4096 + 64);
    for len in 0..=129 {
        for offset in 0..=8 {
            if offset + len <= big.len() {
                let slice = &big[offset..offset + len];
                assert_eq!(
                    crc32_ieee(slice),
                    reference_crc32_bitwise(slice),
                    "mismatch at offset={offset}, len={len}"
                );
            }
        }
    }
    for len in [255, 256, 257, 1023, 1024, 1025, 4095, 4096, 4097] {
        let slice = &big[..len];
        assert_eq!(crc32_ieee(slice), reference_crc32_bitwise(slice));
    }

    // Odd and even PCM frame slices compared against canonical LE byte stream
    for frame_len in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 257, 1025] {
        let frames = make_test_pcm_frames(frame_len);
        let mut raw = Vec::with_capacity(frame_len * 4);
        for &[l, r] in &frames {
            raw.extend_from_slice(&l.to_le_bytes());
            raw.extend_from_slice(&r.to_le_bytes());
        }
        assert_eq!(
            crc32_pcm_frames(&frames),
            crc32_ieee(&raw),
            "pcm parity mismatch at frame_len={frame_len}"
        );
        assert_eq!(crc32_pcm_frames(&frames), reference_crc32_bitwise(&raw));
    }
}

#[test]
fn stem_arena_sxst_slot_roundtrip_odd_lengths() {
    let mut arena = AudioStemArena::new(AudioStemArenaConfig {
        base_va: 0x0000_6000_0000_0000,
        slot_count: 3,
        slot_frames: 4099,
        owner_pd: 13,
        consumer_pd: 12,
        pku_key: 5,
        cap_slot: 42,
        initial_epoch: 0,
    })
    .unwrap();

    for (idx, &count) in [1usize, 3, 7, 127, 1025, 4099].iter().enumerate() {
        let src = make_test_pcm_frames(count);
        let res = arena.begin_write_slot().unwrap();
        {
            let dst = arena.write_frames_mut(res).unwrap();
            dst[..count].copy_from_slice(&src);
        }
        let desc = arena
            .commit_write_slot(res, count, StemPublishMeta::new(StemBusRole::Voiceover, idx as u64 * 100))
            .unwrap();
        let wire = desc.to_wire_bytes();
        let decoded = AudioStemDescriptor::from_wire_bytes(&wire).unwrap();
        assert_eq!(decoded, desc);

        let lease = arena.acquire_slot(desc.slot_index as usize).unwrap();
        assert_eq!(lease.frames(), src.as_slice());
        assert!(lease.verify_integrity().is_ok());
    }
}

#[test]
fn voice_cleanup_high_snr_parity_vs_exact_std_reference() {
    let input = make_voice_signal_48k(RATE as usize);

    // 1. VoiceDenoise parity
    let mut ref_dn = RefVoiceDenoise::new();
    let mut fast_dn = VoiceDenoise::new();
    let ref_dn_out: Vec<[f32; 2]> = input.iter().map(|&f| ref_dn.process_frame(f)).collect();
    let fast_dn_out: Vec<[f32; 2]> = input.iter().map(|&f| fast_dn.process_frame_f32(f)).collect();
    let (dn_snr, dn_err) = compute_snr_db_and_max_err(&ref_dn_out, &fast_dn_out);
    println!("Parity VoiceDenoise:  SNR={dn_snr:.2} dB, max_err={dn_err:.3e}");
    assert!(
        dn_snr >= 60.0 && dn_err <= 1e-4,
        "VoiceDenoise parity regression: SNR={dn_snr:.2} dB, max_err={dn_err:.3e}"
    );

    // 2. DeEsser parity
    let mut ref_de = RefDeEsser::new();
    let mut fast_de = DeEsser::new();
    let ref_de_out: Vec<[f32; 2]> = input.iter().map(|&f| ref_de.process_frame(f)).collect();
    let fast_de_out: Vec<[f32; 2]> = input.iter().map(|&f| fast_de.process_frame_f32(f)).collect();
    let (de_snr, de_err) = compute_snr_db_and_max_err(&ref_de_out, &fast_de_out);
    println!("Parity DeEsser:       SNR={de_snr:.2} dB, max_err={de_err:.3e}");
    assert!(
        de_snr >= 60.0 && de_err <= 1e-4,
        "DeEsser parity regression: SNR={de_snr:.2} dB, max_err={de_err:.3e}"
    );

    // 3. SpeechLeveler parity
    let mut ref_sl = RefSpeechLeveler::new();
    let mut fast_sl = SpeechLeveler::new();
    let ref_sl_out: Vec<[f32; 2]> = input.iter().map(|&f| ref_sl.process_frame(f)).collect();
    let fast_sl_out: Vec<[f32; 2]> = input.iter().map(|&f| fast_sl.process_frame_f32(f)).collect();
    let (sl_snr, sl_err) = compute_snr_db_and_max_err(&ref_sl_out, &fast_sl_out);
    println!("Parity SpeechLeveler: SNR={sl_snr:.2} dB, max_err={sl_err:.3e}");
    assert!(
        sl_snr >= 60.0 && sl_err <= 1e-4,
        "SpeechLeveler parity regression: SNR={sl_snr:.2} dB, max_err={sl_err:.3e}"
    );

    // 4. VoiceDenoise locked noise profile + 0 dB all-pass unity magnitude sanity
    let mut dn_locked = VoiceDenoise::with_config(20.0, 1.5, RATE as f32);
    dn_locked.learn_noise_f32(&input[..RATE as usize / 8]);
    let mut locked_out = input[..RATE as usize / 4].to_vec();
    dn_locked.process_f32(&mut locked_out);
    assert!(locked_out.iter().all(|f| f[0].is_finite() && f[1].is_finite()));

    let mut dn_bypass = VoiceDenoise::with_config(0.0, 1.5, RATE as f32);
    let mut bypass_out = input[..RATE as usize / 4].to_vec();
    dn_bypass.process_f32(&mut bypass_out);
    let rms = |buf: &[[f32; 2]]| -> f64 {
        let s: f64 = buf.iter().map(|f| 0.5 * ((f[0] as f64).powi(2) + (f[1] as f64).powi(2))).sum();
        (s / buf.len() as f64).sqrt()
    };
    let in_rms = rms(&input[1000..RATE as usize / 4]);
    let out_rms = rms(&bypass_out[1000..]);
    assert!(
        (out_rms - in_rms).abs() / in_rms < 0.005,
        "0 dB reduction allpass magnitude drifted: in_rms={in_rms:.6}, out_rms={out_rms:.6}"
    );
}

#[test]
fn voice_cleanup_silence_denormal_nan_inf_stability() {
    let mut dn = VoiceDenoise::new();
    let mut de = DeEsser::new();
    let mut sl = SpeechLeveler::new();
    let mut chain = VoiceCleanupChain::from_preset(VoicePreset::NoisyRoom);

    // Digital silence
    for _ in 0..2048 {
        let a = dn.process_frame_f32([0.0, 0.0]);
        let b = de.process_frame_f32([0.0, 0.0]);
        let c = sl.process_frame_f32([0.0, 0.0]);
        let d = chain.process_frame_f32([0.0, 0.0]);
        assert_eq!(a, [0.0, 0.0]);
        assert_eq!(b, [0.0, 0.0]);
        assert_eq!(c, [0.0, 0.0]);
        assert_eq!(d, [0.0, 0.0]);
    }

    // Denormals + NaN + Inf + -Inf injection followed by normal audio recovery
    let bad = [
        [1e-42f32, -1e-42f32],
        [f32::NAN, f32::INFINITY],
        [f32::NEG_INFINITY, f32::NAN],
        [1e-38f32, -1e-38f32],
    ];
    for &sample in &bad {
        for out in [
            dn.process_frame_f32(sample),
            de.process_frame_f32(sample),
            sl.process_frame_f32(sample),
            chain.process_frame_f32(sample),
        ] {
            assert!(out[0].is_finite() && out[1].is_finite(), "non-finite output: {out:?}");
        }
    }
    for _ in 0..256 {
        for out in [
            dn.process_frame_f32([0.1, -0.1]),
            de.process_frame_f32([0.1, -0.1]),
            sl.process_frame_f32([0.1, -0.1]),
            chain.process_frame_f32([0.1, -0.1]),
        ] {
            assert!(out[0].is_finite() && out[1].is_finite());
        }
    }
}

// ============================================================================
// Release Microbenchmarks (run with: cargo test -p moan-core --release --test moan_perf -- --ignored --nocapture)
// ============================================================================

fn bench_ns<F: FnMut()>(iters: usize, warmup: usize, mut f: F) -> f64 {
    for _ in 0..warmup {
        f();
    }
    let mut best_ns = f64::INFINITY;
    for _ in 0..12 {
        let t0 = Instant::now();
        for _ in 0..iters {
            f();
        }
        let elapsed = t0.elapsed().as_secs_f64() * 1e9 / (iters as f64);
        if elapsed < best_ns {
            best_ns = elapsed;
        }
    }
    best_ns
}

#[test]
#[ignore]
fn bench_amok19_moan_perf() {
    println!("=== AMOK19-S15 moan-core benchmark (arch={}) ===", std::env::consts::ARCH);

    for (label, len, iters) in [
        ("16 KiB", 16 * 1024usize, 200usize),
        ("1 MiB", 1024 * 1024usize, 4usize),
        ("4 MiB", 4 * 1024 * 1024usize, 1usize),
    ] {
        let bytes = make_test_bytes(len);
        let ns_ieee = bench_ns(iters, 3, || {
            let c = crc32_ieee(black_box(&bytes));
            black_box(c);
        });
        let gbps_ieee = (len as f64) / ns_ieee; // bytes / ns == GB/s

        let frames = make_test_pcm_frames(len / 4);
        let ns_pcm = bench_ns(iters, 3, || {
            let c = crc32_pcm_frames(black_box(&frames));
            black_box(c);
        });
        let gbps_pcm = (len as f64) / ns_pcm;
        println!(
            "crc32_ieee[{label}]: {:>9.1} ns ({:.2} GB/s) | crc32_pcm_frames[{label}]: {:>9.1} ns ({:.2} GB/s)",
            ns_ieee, gbps_ieee, ns_pcm, gbps_pcm
        );
    }

    for (label, frame_count, iters) in [("16 KiB (4096f)", 4096usize, 100usize), ("1 MiB (262144f)", 262_144usize, 2usize)] {
        let mut arena = AudioStemArena::new(AudioStemArenaConfig {
            base_va: 0x0000_6000_0000_0000,
            slot_count: 2,
            slot_frames: frame_count,
            owner_pd: 13,
            consumer_pd: 12,
            pku_key: 6,
            cap_slot: 318,
            initial_epoch: 0,
        })
        .unwrap();
        let src = make_test_pcm_frames(frame_count);
        for _s in 0..2 {
            let res = arena.begin_write_slot().unwrap();
            arena.write_frames_mut(res).unwrap()[..frame_count].copy_from_slice(&src);
            arena.commit_write_slot(res, frame_count, StemPublishMeta::new(StemBusRole::Master, 0)).unwrap();
        }
        let meta = StemPublishMeta::new(StemBusRole::Master, 0);
        let mut best_commit = f64::INFINITY;
        let mut best_acquire = f64::INFINITY;
        for _ in 0..3 {
            let res = arena.begin_write_slot().unwrap();
            let desc = arena.commit_write_slot(res, frame_count, meta).unwrap();
            let lease = arena.acquire_slot(desc.slot_index as usize).unwrap();
            black_box(lease.frames().len());
        }
        for _ in 0..5 {
            let mut commit_ns_acc = 0.0f64;
            let mut acquire_ns_acc = 0.0f64;
            for _ in 0..iters {
                let res = arena.begin_write_slot().unwrap();
                let t0 = Instant::now();
                let desc = arena.commit_write_slot(res, black_box(frame_count), meta).unwrap();
                let t1 = Instant::now();
                let lease = arena.acquire_slot(desc.slot_index as usize).unwrap();
                let t2 = Instant::now();
                black_box(lease.frames().len());
                commit_ns_acc += t1.duration_since(t0).as_secs_f64() * 1e9;
                acquire_ns_acc += t2.duration_since(t1).as_secs_f64() * 1e9;
            }
            best_commit = best_commit.min(commit_ns_acc / iters as f64);
            best_acquire = best_acquire.min(acquire_ns_acc / iters as f64);
        }
        println!(
            "arena[{label}]: commit_write_slot={:>9.1} ns | acquire_slot={:>9.1} ns | total={:>9.1} ns",
            best_commit,
            best_acquire,
            best_commit + best_acquire
        );
    }

    let sig = make_voice_signal_48k(RATE as usize);
    let mut dn = VoiceDenoise::new();
    let ns_dn = bench_ns(1, 2, || {
        dn.reset();
        let mut acc = [0.0f32; 2];
        for &f in &sig {
            let y = dn.process_frame_f32(black_box(f));
            acc[0] += y[0];
            acc[1] += y[1];
        }
        black_box(acc);
    });

    let mut de = DeEsser::new();
    let ns_de = bench_ns(1, 3, || {
        de.reset();
        let mut acc = [0.0f32; 2];
        for &f in &sig {
            let y = de.process_frame_f32(black_box(f));
            acc[0] += y[0];
            acc[1] += y[1];
        }
        black_box(acc);
    });

    let mut sl = SpeechLeveler::new();
    let ns_sl = bench_ns(1, 3, || {
        sl.reset();
        let mut acc = [0.0f32; 2];
        for &f in &sig {
            let y = sl.process_frame_f32(black_box(f));
            acc[0] += y[0];
            acc[1] += y[1];
        }
        black_box(acc);
    });

    println!(
        "VoiceDenoise 48k frames: {:>8.3} ms ({:.1} ns/frame, {:.1}x RT)",
        ns_dn / 1e6,
        ns_dn / 48_000.0,
        1e9 / ns_dn
    );
    println!(
        "DeEsser      48k frames: {:>8.3} ms ({:.1} ns/frame, {:.1}x RT)",
        ns_de / 1e6,
        ns_de / 48_000.0,
        1e9 / ns_de
    );
    println!(
        "SpeechLeveler 48k frames:{:>8.3} ms ({:.1} ns/frame, {:.1}x RT)",
        ns_sl / 1e6,
        ns_sl / 48_000.0,
        1e9 / ns_sl
    );
}
