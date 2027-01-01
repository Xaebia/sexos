extern crate alloc;

use alloc::format;
use alloc::string::ToString;
use alloc::vec;
use alloc::vec::Vec;
use core::f32::consts::{PI, TAU};
use std::hint::black_box;
use std::time::Instant;

use serenade_core::edit::{AudioClip, FadeCurve, Marker};
use serenade_core::meter::{
    dbfs_to_linear, linear_to_dbfs, linear_to_dbfs_approx, LevelMeter, MIN_DBFS,
};
use serenade_core::polish::{
    clean_hum, de_ess, measure_loudness, normalize_podcast_lufs, polish_podcast_voice,
    suppress_background_noise, PODCAST_TARGET_LUFS, TRUE_PEAK_CEILING_DBTP,
};
use serenade_core::recorder::{CaptureSession, RecorderConfig, VoxConfig};
use serenade_core::wav::{decode_wav, encode_wav, WavFormat, WavMetadata};
use serenade_core::waveform::WaveformMipmap;
use serenade_core::SerenadeError;

fn gen_speech_like(ch: u16, sr: u32, secs: usize) -> AudioClip {
    let frames = sr as usize * secs;
    let mut samples = Vec::with_capacity(frames * ch as usize);
    let mut seed: u32 = 0x1234_5678;
    for i in 0..frames {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let noise = (((seed >> 8) as f32) / 16_777_216.0 * 2.0 - 1.0) * 0.015;
        let t = i as f32 / sr as f32;
        let phase_sec = (i / (sr as usize / 2).max(1)) % 2;
        let env = if phase_sec == 1 { 1.0 } else { 0.0 };
        let sig = env
            * (0.22 * libm::sinf(TAU * 220.0 * t)
                + 0.14 * libm::sinf(TAU * 660.0 * t)
                + 0.12 * libm::sinf(TAU * 7200.0 * t));
        let hum = 0.04 * libm::sinf(TAU * 60.0 * t) + 0.02 * libm::sinf(TAU * 120.0 * t);
        let spike = if phase_sec == 1 && i % 4096 == 100 {
            0.78
        } else {
            0.0
        };
        let l = 0.03 + sig + hum + noise + spike;
        samples.push(l);
        if ch == 2 {
            let r = -0.02 + sig * 0.92 + hum + noise * 0.8 + spike * 0.95;
            samples.push(r);
        }
    }
    AudioClip::new(ch, sr, samples, Vec::new()).unwrap()
}

#[test]
fn parity_dbfs_conversions_vs_libm_reference() {
    let mut max_db_err = 0.0f32;
    let mut max_lin_rel_err = 0.0f32;

    for i in 0..100_000u32 {
        let lin = 1e-6_f32 + (i as f32 / 100_000.0) * 4.0;
        let ref_db = if lin <= 1e-6 {
            MIN_DBFS
        } else {
            20.0 * libm::log10f(lin)
        };
        let got_db = linear_to_dbfs(lin);
        let err = (got_db - ref_db).abs();
        if err > max_db_err {
            max_db_err = err;
        }
        assert_eq!(got_db, linear_to_dbfs(-lin));

        let db = -120.0_f32 + (i as f32 / 100_000.0) * 144.0;
        let ref_lin = if db <= MIN_DBFS {
            0.0
        } else {
            libm::powf(10.0, db / 20.0)
        };
        let got_lin = dbfs_to_linear(db);
        let rel = if ref_lin > 0.0 {
            (got_lin - ref_lin).abs() / ref_lin
        } else {
            (got_lin - ref_lin).abs()
        };
        if rel > max_lin_rel_err {
            max_lin_rel_err = rel;
        }
    }

    assert!(
        max_db_err <= 1e-5,
        "linear_to_dbfs max error exceeded 1e-5: {max_db_err:.3e}"
    );
    assert!(
        max_lin_rel_err <= 1e-5,
        "dbfs_to_linear max rel error exceeded 1e-5: {max_lin_rel_err:.3e}"
    );
}

#[test]
fn parity_cosine_fade_oscillator_vs_libm_cosf() {
    for &ch in &[1u16, 2u16] {
        for &n in &[1usize, 2, 3, 7, 1024, 20_000] {
            let frames = n + 37;
            let orig_samples: Vec<f32> = (0..frames * ch as usize)
                .map(|i| ((i as f32 * 0.0137).sin()) * 0.85)
                .collect();

            let mut fast_clip = AudioClip::new(ch, 48_000, orig_samples.clone(), Vec::new()).unwrap();
            fast_clip.fade_in(n, FadeCurve::Cosine).unwrap();
            fast_clip.fade_out(n, FadeCurve::Cosine).unwrap();

            // Exact reference using per-sample libm::cosf
            let mut ref_samples = orig_samples;
            let denom = if n > 1 { (n - 1) as f32 } else { 1.0 };
            let c_usize = ch as usize;
            for f in 0..n {
                let t = f as f32 / denom;
                let fac = 0.5 * (1.0 - libm::cosf(PI * t));
                for c in 0..c_usize {
                    ref_samples[f * c_usize + c] *= fac;
                }
            }
            let start = frames - n;
            for step in 0..n {
                let t = 1.0 - (step as f32 / denom);
                let fac = 0.5 * (1.0 - libm::cosf(PI * t));
                for c in 0..c_usize {
                    ref_samples[(start + step) * c_usize + c] *= fac;
                }
            }

            let mut max_err = 0.0f32;
            for (&a, &b) in fast_clip.samples.iter().zip(ref_samples.iter()) {
                let d = (a - b).abs();
                if d > max_err {
                    max_err = d;
                }
            }
            assert!(
                max_err <= 1e-5,
                "Cosine fade parity ch={ch} n={n} failed: max_err={max_err:.3e}"
            );
        }
    }
}

#[test]
fn parity_level_meter_block_vs_frame() {
    for &ch in &[1u16, 2u16] {
        let clip = gen_speech_like(ch, 48_000, 2);
        let mut m_frame = LevelMeter::new(ch, 48_000, 150, 20.0);
        let mut m_block = LevelMeter::new(ch, 48_000, 150, 20.0);

        for chunk in clip.samples.chunks(777 * ch as usize) {
            for frame in chunk.chunks_exact(ch as usize) {
                m_frame.process_frame(frame);
            }
            m_block.process_block(chunk);
            let sf = m_frame.snapshot();
            let sb = m_block.snapshot();
            for c in 0..2 {
                assert_eq!(sf[c].clip_count, sb[c].clip_count);
                assert_eq!(sf[c].peak_dbfs_approx, sb[c].peak_dbfs_approx);
                assert!((sf[c].peak - sb[c].peak).abs() <= 1e-6);
                assert!(
                    (sf[c].held_peak - sb[c].held_peak).abs() <= 1e-5,
                    "held_peak mismatch ch={ch} c={c}: {} vs {}",
                    sf[c].held_peak,
                    sb[c].held_peak
                );
                assert!((sf[c].rms - sb[c].rms).abs() <= 1e-5);
            }
        }
    }
}

#[test]
fn parity_waveform_mipmap_block_vs_frame() {
    for &ch in &[1u16, 2u16] {
        let clip = gen_speech_like(ch, 48_000, 1);
        let mut wf_frame = WaveformMipmap::new(ch);
        let mut wf_block = WaveformMipmap::new(ch);

        // Feed irregular chunk sizes to exercise partial accumulator + aligned 64-frame + tail paths
        let chunk_lens = [13usize, 64, 199, 512, 3, 1025];
        let mut off = 0usize;
        let mut ci = 0usize;
        while off < clip.samples.len() {
            let take = (chunk_lens[ci % chunk_lens.len()] * ch as usize).min(clip.samples.len() - off);
            let slice = &clip.samples[off..off + take];
            for frame in slice.chunks_exact(ch as usize) {
                wf_frame.feed_frame(frame);
            }
            wf_block.feed_block(slice);
            off += take;
            ci += 1;
        }

        assert_eq!(wf_frame.total_frames(), wf_block.total_frames());
        let qf = wf_frame.query_range(0, wf_frame.total_frames(), 333);
        let qb = wf_block.query_range(0, wf_block.total_frames(), 333);
        assert_eq!(qf.len(), qb.len());
        for (a, b) in qf.iter().zip(qb.iter()) {
            assert!((a.min_left - b.min_left).abs() <= 1e-6);
            assert!((a.max_left - b.max_left).abs() <= 1e-6);
            assert!((a.rms_left - b.rms_left).abs() <= 1e-6);
            assert!((a.min_right - b.min_right).abs() <= 1e-6);
            assert!((a.max_right - b.max_right).abs() <= 1e-6);
            assert!((a.rms_right - b.rms_right).abs() <= 1e-6);
        }
    }
}

#[test]
fn parity_split_at_markers_and_wav_marker_matching() {
    // Out-of-order, duplicate-position, and out-of-range markers
    let markers = vec![
        Marker { id: 30, name: "Late".to_string(), frame_index: 700, timestamp_ms: 14 },
        Marker { id: 10, name: "EarlyA".to_string(), frame_index: 200, timestamp_ms: 4 },
        Marker { id: 20, name: "EarlyB".to_string(), frame_index: 200, timestamp_ms: 4 },
        Marker { id: 40, name: "Zero".to_string(), frame_index: 0, timestamp_ms: 0 },
        Marker { id: 50, name: "End".to_string(), frame_index: 1000, timestamp_ms: 20 },
    ];
    let samples: Vec<f32> = (0..2000).map(|i| (i as f32 * 0.001) - 1.0).collect();
    let clip = AudioClip::new(2, 48_000, samples, markers).unwrap();

    // Reference split using repeated trim()
    let mut pts: Vec<usize> = clip
        .markers
        .iter()
        .map(|m| (m.frame_index as usize).min(clip.frame_count()))
        .collect();
    pts.sort_unstable();
    pts.dedup();
    let mut expected = Vec::new();
    let mut cur = 0;
    for &pt in &pts {
        if pt > cur {
            expected.push(clip.trim(cur, pt).unwrap());
            cur = pt;
        }
    }
    if cur < clip.frame_count() {
        expected.push(clip.trim(cur, clip.frame_count()).unwrap());
    }

    let got = clip.split_at_markers().unwrap();
    assert_eq!(got, expected);

    // WAV roundtrip with many out-of-order markers preserves every label identically
    let mut many_markers = Vec::with_capacity(512);
    for i in 0..512u32 {
        let id = ((i * 73) % 512) + 1;
        many_markers.push(Marker {
            id,
            name: format!("Cue-{id}"),
            frame_index: (i as u64) * 2,
            timestamp_ms: (i as u64 * 2000) / 48_000,
        });
    }
    let wav_clip = AudioClip::new(1, 48_000, vec![0.25; 2048], many_markers).unwrap();
    let encoded = encode_wav(&wav_clip, WavFormat::Pcm16, &WavMetadata::default()).unwrap();
    let decoded = decode_wav(&encoded).unwrap();
    assert_eq!(decoded.clip.markers.len(), 512);
    for (orig, dec) in wav_clip.markers.iter().zip(decoded.clip.markers.iter()) {
        assert_eq!(orig.id, dec.id);
        assert_eq!(orig.name, dec.name);
        assert_eq!(orig.frame_index, dec.frame_index);
    }
}

#[test]
fn parity_recorder_vox_preroll_wraparound_and_buffer_full() {
    // Wrap pre-roll ring buffer multiple times before triggering VOX, verify exact chronological order
    let cfg = RecorderConfig {
        channels: 2,
        sample_rate: 1000,
        max_samples: 1000,
        vox: Some(VoxConfig {
            threshold_dbfs: -20.0, // ~0.1 linear
            hold_ms: 5,
            pre_roll_ms: 4, // 4 stereo frames = 8 samples
        }),
    };
    let mut sess = CaptureSession::new(cfg).unwrap();
    sess.start().unwrap();

    // Feed 11 quiet stereo frames with distinct values so ring buffer wraps twice (write_pos != 0)
    let mut quiet = Vec::new();
    for i in 0..11 {
        let v = (i as f32 + 1.0) * 0.001;
        quiet.push(v);
        quiet.push(-v);
    }
    let st = sess.feed_f32(&quiet).unwrap();
    assert_eq!(st.frames_recorded, 0);
    assert_eq!(st.frames_gated, 11);

    // Trigger with 2 loud frames
    let loud = [0.5f32, -0.5, 0.4, -0.4];
    sess.feed_f32(&loud).unwrap();
    let clip = sess.stop().unwrap();
    // Should contain last 4 quiet frames (indices 7,8,9,10 -> 0.008..0.011) followed by 2 loud frames
    assert_eq!(clip.frame_count(), 6);
    assert!((clip.samples[0] - 0.008).abs() < 1e-6);
    assert!((clip.samples[2] - 0.009).abs() < 1e-6);
    assert!((clip.samples[4] - 0.010).abs() < 1e-6);
    assert!((clip.samples[6] - 0.011).abs() < 1e-6);
    assert!((clip.samples[8] - 0.5).abs() < 1e-6);

    // Mid-block BufferFull on non-VOX fast path preserves partial frames + exact error
    let cfg_cap = RecorderConfig {
        channels: 2,
        sample_rate: 48_000,
        max_samples: 10,
        vox: None,
    };
    let mut sess2 = CaptureSession::new(cfg_cap).unwrap();
    sess2.start().unwrap();
    let err = sess2.feed_f32(&[0.2f32; 16]).unwrap_err();
    assert!(matches!(
        err,
        SerenadeError::BufferFull {
            current_samples: 10,
            max_samples: 10
        }
    ));
    assert_eq!(sess2.frame_count(), 5);
}

#[test]
fn edge_cases_nan_inf_denormal_silence_tiny_and_extreme_rates() {
    // 1. Scalar dBFS edge cases
    assert_eq!(linear_to_dbfs(f32::NAN), MIN_DBFS);
    assert_eq!(linear_to_dbfs(f32::INFINITY), MIN_DBFS);
    assert_eq!(linear_to_dbfs(f32::NEG_INFINITY), MIN_DBFS);
    assert_eq!(linear_to_dbfs(0.0), MIN_DBFS);
    assert_eq!(linear_to_dbfs(1e-42), MIN_DBFS);
    assert_eq!(dbfs_to_linear(f32::NAN), 0.0);
    assert_eq!(dbfs_to_linear(f32::NEG_INFINITY), 0.0);
    assert_eq!(dbfs_to_linear(f32::INFINITY), 0.0);
    assert_eq!(linear_to_dbfs_approx(f32::NAN), -120);
    assert_eq!(linear_to_dbfs_approx(f32::INFINITY), -120);

    // 2. NaN / Inf / subnormal injection across every AudioClip & polish DSP path
    let poisoned = vec![
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1e-42,
        -1e-42,
        0.0,
        0.25,
        -0.25,
        0.5,
        -0.5,
        f32::NAN,
        0.1,
    ];
    for &ch in &[1u16, 2u16] {
        let mut clip = AudioClip::new(ch, 48_000, poisoned.clone(), Vec::new()).unwrap();
        let l = measure_loudness(&clip).unwrap();
        assert!(l.integrated_lufs.is_finite());
        assert!(l.true_peak_linear.is_finite());

        clean_hum(&mut clip, 60.0).unwrap();
        assert!(clip.samples.iter().all(|s| s.is_finite()));

        clip.samples = poisoned.clone();
        suppress_background_noise(&mut clip, 18.0).unwrap();
        assert!(clip.samples.iter().all(|s| s.is_finite()));

        clip.samples = poisoned.clone();
        de_ess(&mut clip, -24.0, 12.0).unwrap();
        assert!(clip.samples.iter().all(|s| s.is_finite()));

        clip.samples = poisoned.clone();
        let r = polish_podcast_voice(&mut clip, 50.0).unwrap();
        assert!(r.integrated_lufs.is_finite() && r.true_peak_dbtp.is_finite());
        assert!(clip.samples.iter().all(|s| s.is_finite()));

        let mut dc_clip = AudioClip::new(ch, 48_000, poisoned.clone(), Vec::new()).unwrap();
        dc_clip.remove_dc_offset();
        // Finite elements must remain finite (not poisoned by NaN mean)
        assert!(dc_clip.samples[6].is_finite() && dc_clip.samples[7].is_finite());

        let mut m = LevelMeter::new(ch, 48_000, 100, 20.0);
        m.process_block(&poisoned);
        let snap = m.snapshot();
        assert!(snap[0].peak.is_finite() && snap[0].rms.is_finite());
        assert!(snap[1].peak.is_finite() && snap[1].rms.is_finite());

        let mut wf = WaveformMipmap::new(ch);
        wf.feed_block(&poisoned);
        for b in wf.query_range(0, wf.total_frames(), 8) {
            assert!(b.min_left.is_finite() && b.max_left.is_finite() && b.rms_left.is_finite());
            assert!(b.min_right.is_finite() && b.max_right.is_finite() && b.rms_right.is_finite());
        }

        let wav_clip = AudioClip::new(ch, 48_000, poisoned.clone(), Vec::new()).unwrap();
        for &fmt in &[WavFormat::Pcm16, WavFormat::Pcm24, WavFormat::Float32] {
            let enc = encode_wav(&wav_clip, fmt, &WavMetadata::default()).unwrap();
            let dec = decode_wav(&enc).unwrap();
            assert_eq!(dec.clip.frame_count(), wav_clip.frame_count());
        }
    }

    // 3. Tiny lengths (0, 1, 2, 3, 5 frames) and extreme sample rates (8 kHz .. 192 kHz)
    for &sr in &[8_000u32, 22_050, 44_100, 96_000, 192_000] {
        for &frames in &[0usize, 1, 2, 5] {
            let mut c = AudioClip::new(2, sr, vec![0.15; frames * 2], Vec::new()).unwrap();
            let _ = measure_loudness(&c).unwrap();
            clean_hum(&mut c, 50.0).unwrap();
            suppress_background_noise(&mut c, 12.0).unwrap();
            de_ess(&mut c, -20.0, 6.0).unwrap();
            let _ = normalize_podcast_lufs(&mut c, PODCAST_TARGET_LUFS).unwrap();
            assert!(c.samples.iter().all(|s| s.is_finite()));
        }
    }

    // 4. Pure silence through full polish chain stays exact zero
    let mut sil = AudioClip::new(2, 48_000, vec![0.0; 24_000], Vec::new()).unwrap();
    let res = polish_podcast_voice(&mut sil, 60.0).unwrap();
    assert_eq!(res.true_peak_linear, 0.0);
    assert!(sil.samples.iter().all(|&s| s == 0.0));
}

#[test]
fn serenade_perf_bench_smoke() {
    let clip_2s = gen_speech_like(2, 48_000, 2);
    let mono_2s = AudioClip::new(
        1,
        48_000,
        clip_2s.samples.iter().step_by(2).copied().collect(),
        Vec::new(),
    )
    .unwrap();

    let t0 = Instant::now();
    let l = measure_loudness(black_box(&clip_2s)).unwrap();
    let dt_lufs = t0.elapsed();
    assert!(l.integrated_lufs.is_finite() && l.true_peak_linear > 0.0);

    let mut c_hum = clip_2s.clone();
    let t0 = Instant::now();
    clean_hum(black_box(&mut c_hum), 60.0).unwrap();
    let dt_hum = t0.elapsed();
    black_box(c_hum.samples[0]);

    let mut c_nr = clip_2s.clone();
    let t0 = Instant::now();
    suppress_background_noise(black_box(&mut c_nr), 16.0).unwrap();
    let dt_nr = t0.elapsed();
    black_box(c_nr.samples[0]);

    let mut c_de = clip_2s.clone();
    let t0 = Instant::now();
    de_ess(black_box(&mut c_de), -24.0, 12.0).unwrap();
    let dt_de = t0.elapsed();
    black_box(c_de.samples[0]);

    let mut c_pol = mono_2s.clone();
    let t0 = Instant::now();
    let pol = polish_podcast_voice(black_box(&mut c_pol), 60.0).unwrap();
    let dt_pol = t0.elapsed();
    assert!(pol.true_peak_dbtp <= TRUE_PEAK_CEILING_DBTP + 0.05);

    let mut c_fade = clip_2s.clone();
    let t0 = Instant::now();
    c_fade.fade_in(96_000, FadeCurve::Cosine).unwrap();
    let dt_fade = t0.elapsed();
    black_box(c_fade.samples[100]);

    let t0 = Instant::now();
    let mut m = LevelMeter::new(2, 48_000, 1500, 20.0);
    m.process_block(black_box(&clip_2s.samples));
    let snap = m.snapshot();
    let dt_meter = t0.elapsed();
    black_box(snap);

    let t0 = Instant::now();
    let wav_bytes = encode_wav(black_box(&clip_2s), WavFormat::Pcm24, &WavMetadata::default()).unwrap();
    let decoded = decode_wav(black_box(&wav_bytes)).unwrap();
    let dt_wav = t0.elapsed();
    assert_eq!(decoded.clip.frame_count(), clip_2s.frame_count());

    let _ = (dt_lufs, dt_hum, dt_nr, dt_de, dt_pol, dt_fade, dt_meter, dt_wav);
}
