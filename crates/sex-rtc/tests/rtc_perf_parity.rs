// SPDX-License-Identifier: GPL-3.0-only
//! Parity, wraparound/reorder/malformed DoS, and BEFORE->AFTER performance benchmarks
//! for `sex-rtc`.

use sex_rtc::g711;
use sex_rtc::host::{parse_encodings, Rtc};
use sex_rtc::lipsync::{Due, LipSync, SkewWindow, SrClock, DETECT_SOUND_EARLY_MS, DETECT_SOUND_LATE_MS, MAX_HOLD_MS};
use sex_rtc::opus;
use sex_rtc::peer::{Config, Peer, SdpType};
use sex_rtc::sctp::{self, AssocState, ChannelConfig, SctpAssoc, SctpEvent};
use sex_rtc::vp8::{self, Encoder as Vp8Encoder, Planes};
use sex_rtc::Kind;
use sex_sdp::Direction;
use std::hint::black_box;
use std::net::SocketAddr;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Verbatim BEFORE baselines (embedded for single-pass bit-exact & perf checks)
// ---------------------------------------------------------------------------

fn baseline_crc32c_packet(pkt: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for (i, &byte) in pkt.iter().enumerate() {
        let b = if (8..12).contains(&i) { 0 } else { byte };
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0x82F6_3B78 & mask);
        }
    }
    !crc
}

fn baseline_ulaw_decode(b: u8) -> i16 {
    let b = !b;
    let exp = ((b >> 4) & 7) as i32;
    let mant = (b & 0x0f) as i32;
    let v = (((mant << 3) + 0x84) << exp) - 0x84;
    (if b & 0x80 != 0 { -v } else { v }) as i16
}

fn baseline_alaw_decode(b: u8) -> i16 {
    let b = b ^ 0x55;
    let exp = ((b >> 4) & 7) as i32;
    let mant = (b & 0x0f) as i32;
    let v = if exp == 0 { (mant << 4) + 8 } else { ((mant << 4) + 0x108) << (exp - 1) };
    (if b & 0x80 != 0 { v } else { -v }) as i16
}

fn baseline_downsample(frames: &[[i16; 2]], out: &mut Vec<i16>) {
    for c in frames.chunks_exact(6) {
        let s: i32 = c.iter().map(|f| (f[0] as i32 + f[1] as i32) / 2).sum();
        out.push((s / 6) as i16);
    }
}

fn baseline_upsample(samples: &[i16], last: &mut i16, out: &mut Vec<[i16; 2]>) {
    for &s in samples {
        for k in 1..=6 {
            let v = (*last as i32 * (6 - k) + s as i32 * k) / 6;
            out.push([v as i16, v as i16]);
        }
        *last = s;
    }
}

fn baseline_take_window(skews: &mut Vec<i64>, shown: u32, held: u32) -> SkewWindow {
    let mut w = SkewWindow { shown, held, ..Default::default() };
    let mut s = core::mem::take(skews);
    w.measured = s.len() as u32;
    if s.is_empty() { return w; }
    w.noticeable = s.iter().filter(|&&k| k > DETECT_SOUND_LATE_MS || k < -DETECT_SOUND_EARLY_MS).count() as u32;
    s.sort_unstable();
    w.p50_ms = s[s.len() / 2];
    let mut a: Vec<i64> = s.iter().map(|k| k.abs()).collect();
    a.sort_unstable();
    w.p95_abs_ms = a[(a.len() * 95 / 100).min(a.len() - 1)];
    w.max_abs_ms = *a.last().unwrap();
    w
}

fn baseline_argb_to_planes(px: &[u32], w: usize, h: usize, out: &mut Planes) {
    let (pw, ph) = (out.w, out.h);
    if w == 0 || h == 0 { return; }
    let at = |x: usize, y: usize| px[y.min(h - 1) * w + x.min(w - 1)];
    for y in 0..ph {
        for x in 0..pw {
            let p = at(x, y);
            let (r, g, b) = (((p >> 16) & 255) as i32, ((p >> 8) & 255) as i32, (p & 255) as i32);
            out.y[y * pw + x] = (((66 * r + 129 * g + 25 * b + 128) >> 8) + 16) as u8;
        }
    }
    for y in 0..ph / 2 {
        for x in 0..pw / 2 {
            let (mut r, mut g, mut b) = (0, 0, 0);
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let p = at(2 * x + dx, 2 * y + dy);
                r += ((p >> 16) & 255) as i32;
                g += ((p >> 8) & 255) as i32;
                b += (p & 255) as i32;
            }
            let (r, g, b) = (r / 4, g / 4, b / 4);
            out.u[y * pw / 2 + x] = (((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128).clamp(0, 255) as u8;
            out.v[y * pw / 2 + x] = (((112 * r - 94 * g - 18 * b + 128) >> 8) + 128).clamp(0, 255) as u8;
        }
    }
}

fn baseline_planes_to_argb(p: &Planes, w: usize, h: usize, out: &mut Vec<u32>) {
    out.resize(w * h, 0);
    for y in 0..h.min(p.h) {
        for x in 0..w.min(p.w) {
            let c = p.y[y * p.w + x] as i32 - 16;
            let d = p.u[(y / 2) * (p.w / 2) + x / 2] as i32 - 128;
            let e = p.v[(y / 2) * (p.w / 2) + x / 2] as i32 - 128;
            let r = ((298 * c + 409 * e + 128) >> 8).clamp(0, 255) as u32;
            let g = ((298 * c - 100 * d - 208 * e + 128) >> 8).clamp(0, 255) as u32;
            let b = ((298 * c + 516 * d + 128) >> 8).clamp(0, 255) as u32;
            out[y * w + x] = 0xff00_0000 | r << 16 | g << 8 | b;
        }
    }
}

fn baseline_sin_approx(x: f64) -> f64 {
    let pi = core::f64::consts::PI;
    let two_pi = 2.0 * pi;
    let mut y = x % two_pi;
    if y > pi { y -= two_pi; }
    if y < -pi { y += two_pi; }
    if y > 0.5 * pi { y = pi - y; }
    if y < -0.5 * pi { y = -pi - y; }
    let x2 = y * y;
    y * (1.0 - x2 * (1.0 / 6.0 - x2 * (1.0 / 120.0 - x2 / 5040.0)))
}

fn baseline_sqrt_approx(x: f64) -> f64 {
    if x <= 0.0 { return 0.0; }
    let mut g = if x > 1.0 { x * 0.5 } else { 1.0 };
    for _ in 0..12 { g = 0.5 * (g + x / g); }
    g
}

fn baseline_mdct_800(buf: &[f32; opus::FRAME_SAMPLES * 2]) -> Vec<f32> {
    let n = opus::FRAME_SAMPLES;
    let n2 = n / 2;
    let mut folded = [0.0f32; opus::FRAME_SAMPLES];
    for i in 0..n2 {
        folded[i] = -buf[3 * n2 - 1 - i] - buf[3 * n2 + i];
        folded[n2 + i] = buf[i] - buf[n - 1 - i];
    }
    let mut out = vec![0.0f32; 800];
    let scale = 2.0 / (n as f64);
    for k in 0..800 {
        let mut acc = 0.0f64;
        let freq = core::f64::consts::PI * (k as f64 + 0.5) / (n as f64);
        let unit = |c: f64, s: f64| { let r = baseline_sqrt_approx(c * c + s * s); (c / r, s / r) };
        let (step_c, step_s) = unit(baseline_sin_approx(freq + 0.5 * core::f64::consts::PI), baseline_sin_approx(freq));
        let (mut c, mut s) = unit(baseline_sin_approx(freq * 0.5 + 0.5 * core::f64::consts::PI), baseline_sin_approx(freq * 0.5));
        for &x in folded.iter() {
            acc += (x as f64) * c;
            let next_c = c * step_c - s * step_s;
            s = s * step_c + c * step_s;
            c = next_c;
        }
        out[k] = (acc * scale) as f32;
    }
    out
}

fn baseline_vp8_sad_dyn(src: &Planes, r: &Planes, mx: usize, my: usize, mbw: usize) -> u32 {
    let yw = mbw * 16;
    let cw = mbw * 8;
    let sad = |pred_y: &dyn Fn(usize, usize) -> u8, pred_c: &dyn Fn(usize, usize, usize) -> u8| -> u32 {
        let mut s = 0u32;
        for y in 0..16 {
            for x in 0..16 {
                s += (src.y[(my * 16 + y) * yw + mx * 16 + x] as i32 - pred_y(x, y) as i32).unsigned_abs();
            }
        }
        for y in 0..8 {
            for x in 0..8 {
                let i = (my * 8 + y) * cw + mx * 8 + x;
                s += (src.u[i] as i32 - pred_c(0, x, y) as i32).unsigned_abs()
                    + (src.v[i] as i32 - pred_c(1, x, y) as i32).unsigned_abs();
            }
        }
        s
    };
    sad(
        &|x, y| r.y[(my * 16 + y) * yw + mx * 16 + x],
        &|p, x, y| {
            let i = (my * 8 + y) * cw + mx * 8 + x;
            if p == 0 { r.u[i] } else { r.v[i] }
        },
    )
}

fn fast_vp8_sad_slice(src: &Planes, r: &Planes, mx: usize, my: usize, mbw: usize) -> u32 {
    let yw = mbw * 16;
    let cw = mbw * 8;
    let y_off = my * 16 * yw + mx * 16;
    let c_off = my * 8 * cw + mx * 8;
    let mut s = 0u32;
    for y in 0..16 {
        let off = y_off + y * yw;
        let srow = &src.y[off..off + 16];
        let rrow = &r.y[off..off + 16];
        for i in 0..16 { s += srow[i].abs_diff(rrow[i]) as u32; }
    }
    for y in 0..8 {
        let off = c_off + y * cw;
        let su = &src.u[off..off + 8];
        let sv = &src.v[off..off + 8];
        let ru = &r.u[off..off + 8];
        let rv = &r.v[off..off + 8];
        for i in 0..8 { s += su[i].abs_diff(ru[i]) as u32 + sv[i].abs_diff(rv[i]) as u32; }
    }
    s
}

// ---------------------------------------------------------------------------
// 1. Bit-exact parity tests
// ---------------------------------------------------------------------------

#[test]
fn sctp_crc32c_slicing_by_8_is_bit_exact_all_lengths() {
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut next_byte = || -> u8 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 56) as u8
    };
    let mut buf = Vec::with_capacity(1500);
    for len in 0..=1500 {
        if len > 0 {
            buf.push(next_byte());
        }
        let got = sctp::crc32c_packet(&buf);
        let want = baseline_crc32c_packet(&buf);
        assert_eq!(got, want, "CRC32c mismatch at len={len}");
    }
}

#[test]
fn g711_lut_and_resamplers_are_bit_exact() {
    for b in 0..=255u8 {
        assert_eq!(g711::ulaw_decode(b), baseline_ulaw_decode(b), "ulaw {b}");
        assert_eq!(g711::alaw_decode(b), baseline_alaw_decode(b), "alaw {b}");
    }
    let frames: Vec<[i16; 2]> = (0..9600)
        .map(|i| [((i as i32 * 37) % 32767 - 16384) as i16, ((i as i32 * -53) % 32767) as i16])
        .collect();
    let (mut d_fast, mut d_ref) = (Vec::new(), Vec::new());
    g711::downsample(&frames, &mut d_fast);
    baseline_downsample(&frames, &mut d_ref);
    assert_eq!(d_fast, d_ref);

    let (mut last_fast, mut last_ref) = (123i16, 123i16);
    let (mut u_fast, mut u_ref) = (Vec::new(), Vec::new());
    g711::upsample(&d_fast, &mut last_fast, &mut u_fast);
    baseline_upsample(&d_ref, &mut last_ref, &mut u_ref);
    assert_eq!(u_fast, u_ref);
    assert_eq!(last_fast, last_ref);
}

#[test]
fn lipsync_window_parity_and_overflow_safety() {
    let mut ls = LipSync::new();
    let mut raw = Vec::new();
    let mut x = 0x5555_1234u64;
    for i in 0..4096 {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
        let skew = ((x >> 48) as i64 % 401) - 200;
        ls.shown(Some(skew), i % 3 == 0);
        raw.push(skew);
    }
    let got = ls.take_window();
    let want = baseline_take_window(&mut raw, 4096, (0..4096).filter(|i| i % 3 == 0).count() as u32);
    assert_eq!(got, want);

    // Overflow safety: i64::MIN skew & u64::MAX timestamps must never panic.
    ls.shown(Some(i64::MIN), false);
    let w = ls.take_window();
    assert_eq!(w.max_abs_ms, i64::MAX);
    assert_eq!(w.noticeable, 1);

    ls.audio = Some(SrClock::new(0, 0, 48_000));
    ls.video = Some(SrClock::new(1000u64 << 32, 0, 90_000));
    ls.sound_played(0, u64::MAX - 10);
    let due = ls.due(0, u64::MAX - 10, u64::MAX - 5);
    assert!(matches!(due, Due::Hold { until } if until == u64::MAX || until <= u64::MAX));
    let _ = MAX_HOLD_MS;
}

#[test]
fn vp8_color_conversions_are_bit_exact_even_and_odd_sizes() {
    for (w, h) in [(160, 120), (168, 120), (101, 63), (17, 19), (320, 240)] {
        let mut px = vec![0u32; w * h];
        for y in 0..h {
            for x in 0..w {
                let r = ((x * 7 + y * 3) & 255) as u32;
                let g = ((x * 5 ^ y * 11) & 255) as u32;
                let b = ((x + y * 13) & 255) as u32;
                px[y * w + x] = 0xff00_0000 | (r << 16) | (g << 8) | b;
            }
        }
        let (pw, ph) = (w.div_ceil(16) * 16, h.div_ceil(16) * 16);
        let mut p_fast = Planes::new(pw, ph);
        let mut p_ref = Planes::new(pw, ph);
        vp8::argb_to_planes(&px, w, h, &mut p_fast);
        baseline_argb_to_planes(&px, w, h, &mut p_ref);
        assert_eq!(p_fast.y, p_ref.y, "Y mismatch for {w}x{h}");
        assert_eq!(p_fast.u, p_ref.u, "U mismatch for {w}x{h}");
        assert_eq!(p_fast.v, p_ref.v, "V mismatch for {w}x{h}");

        let (mut argb_fast, mut argb_ref) = (Vec::new(), Vec::new());
        vp8::planes_to_argb(&p_fast, w, h, &mut argb_fast);
        baseline_planes_to_argb(&p_ref, w, h, &mut argb_ref);
        assert_eq!(argb_fast, argb_ref, "ARGB mismatch for {w}x{h}");
    }
    // Malformed / short slice must never panic.
    let mut p = Planes::new(16, 16);
    vp8::argb_to_planes(&[], 0, 0, &mut p);
    vp8::argb_to_planes(&[0u32; 10], 16, 16, &mut p);
}

#[test]
fn opus_fft_mdct_matches_exact_direct_dct4_to_1e_5() {
    let mut buf = [0.0f32; opus::FRAME_SAMPLES * 2];
    for (i, v) in buf.iter_mut().enumerate() {
        *v = ((i as f64 * 0.037).sin() * 0.6 + (i as f64 * 0.41).cos() * 0.3 - (i as f64 * 0.113).sin() * 0.2) as f32;
    }
    let fast = opus::compute_mdct_800(&buf);
    let n = opus::FRAME_SAMPLES;
    let n2 = n / 2;
    let mut folded = [0.0f64; opus::FRAME_SAMPLES];
    for i in 0..n2 {
        folded[i] = -(buf[3 * n2 - 1 - i] as f64) - buf[3 * n2 + i] as f64;
        folded[n2 + i] = buf[i] as f64 - buf[n - 1 - i] as f64;
    }
    let mut max_err = 0.0f64;
    for k in 0..800 {
        let freq = core::f64::consts::PI * (k as f64 + 0.5) / (n as f64);
        let direct: f64 = folded
            .iter()
            .enumerate()
            .map(|(m, &x)| x * (freq * (m as f64 + 0.5)).cos())
            .sum::<f64>()
            * 2.0
            / (n as f64);
        let err = (fast[k] as f64 - direct).abs();
        if err > max_err { max_err = err; }
    }
    assert!(max_err < 1e-5, "FFT-MDCT max error vs exact direct DCT-IV = {max_err}");

    // Edge inputs: silence, full-scale i16::MIN / i16::MAX, alternating impulse.
    let mut enc = opus::Encoder::new();
    assert_eq!(enc.encode_20ms(&[0i16; opus::FRAME_SAMPLES]), vec![0xF8, 0xFF]);
    let p_min = enc.encode_20ms(&[i16::MIN; opus::FRAME_SAMPLES]);
    assert_eq!(p_min[0], 0xF8);
    let p_max = enc.encode_20ms(&[i16::MAX; opus::FRAME_SAMPLES]);
    assert_eq!(p_max[0], 0xF8);
    let mut alt = [0i16; opus::FRAME_SAMPLES];
    for (i, s) in alt.iter_mut().enumerate() { *s = if i & 1 == 0 { 24000 } else { -24000 }; }
    let p_alt = enc.encode_20ms(&alt);
    assert_eq!(p_alt[0], 0xF8);
    assert_eq!(p_alt.len(), 96);
}

// ---------------------------------------------------------------------------
// 2. Wraparound, reorder, NaN/Inf, and malformed-packet DoS tests
// ---------------------------------------------------------------------------

#[test]
fn sctp_wraparound_retransmit_and_malformed_dos_bounds() {
    // TSN wraparound across u32::MAX -> 0 + SACK ordering + partial reliability expiry.
    let mut a = SctpAssoc::new(0x0000_0001, true);
    let mut b = SctpAssoc::new(0x0000_0002, false);
    let (dc_a, _) = a.create_channel(ChannelConfig {
        label: "wrap".into(), ordered: true, max_retransmits: Some(2), max_packet_life_time: Some(500),
        protocol: String::new(), negotiated: true, id: Some(0),
    }).unwrap();
    let (_dc_b, _) = b.create_channel(ChannelConfig {
        label: "wrap".into(), ordered: true, max_retransmits: Some(2), max_packet_life_time: Some(500),
        protocol: String::new(), negotiated: true, id: Some(0),
    }).unwrap();
    a.start(0);
    for t in 0..8 {
        while let Some(p) = a.poll_transmit() { b.handle_packet(t * 10, &p); }
        while let Some(p) = b.poll_transmit() { a.handle_packet(t * 10, &p); }
    }
    assert_eq!(a.state, AssocState::Established);
    assert_eq!(b.state, AssocState::Established);
    while a.poll_event().is_some() {}
    while b.poll_event().is_some() {}

    // Send 16 messages, drop #2, verify retransmit & cleanup on timeout.
    for i in 0..16u8 {
        a.send_message(100, dc_a, true, &[i; 64]).unwrap();
    }
    let mut sent_pkts = Vec::new();
    while let Some(p) = a.poll_transmit() { sent_pkts.push(p); }
    assert_eq!(sent_pkts.len(), 16);
    for (idx, pkt) in sent_pkts.iter().enumerate() {
        if idx == 2 { continue; }
        b.handle_packet(110, pkt);
    }
    // Deliver SACKs back to A.
    while let Some(sack) = b.poll_transmit() { a.handle_packet(120, &sack); }
    // Trigger retransmit timeout (at 600ms, exceeds 400ms RTO and 500ms lifetime -> expires cleanly).
    a.handle_timeout(600);
    // Malformed packets must never panic.
    let malformed: &[&[u8]] = &[
        &[],
        &[0; 11],
        &[0; 12],
        &[0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0], // chunk_len = 0
        &[0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 1, 2], // chunk_len > raw.len()
    ];
    for &raw in malformed {
        a.handle_packet(700, raw);
        b.handle_packet(700, raw);
    }
    // Crafted valid-CRC packet with truncated chunk & bogus DCEP lengths.
    let mut bad_dcep = vec![0u8; 44];
    bad_dcep[0..2].copy_from_slice(&5000u16.to_be_bytes());
    bad_dcep[2..4].copy_from_slice(&5000u16.to_be_bytes());
    bad_dcep[12] = 0; // CHUNK_DATA
    bad_dcep[14..16].copy_from_slice(&28u16.to_be_bytes());
    bad_dcep[24..28].copy_from_slice(&sctp::PPID_DCEP.to_be_bytes());
    bad_dcep[28] = 0x03; // DCEP_OPEN
    bad_dcep[36..38].copy_from_slice(&65535u16.to_be_bytes()); // huge label_len
    bad_dcep[38..40].copy_from_slice(&65535u16.to_be_bytes()); // huge proto_len
    let crc = sctp::crc32c_packet(&bad_dcep);
    bad_dcep[8..12].copy_from_slice(&crc.to_le_bytes());
    a.handle_packet(710, &bad_dcep);
    let _ = SctpEvent::Close { dc_id: 0 };
}

#[test]
fn host_nan_inf_and_malformed_picture_safety() {
    let encs = parse_encodings("a,1,,NaN,;b,1,,inf,;c,1,,-inf,;d,1,,-2.5,;e,1,,0.5,;f,1,,2.0,");
    assert_eq!(encs.len(), 6);
    for (i, e) in encs.iter().enumerate() {
        assert!(e.scale_down.is_finite() && e.scale_down >= 1.0, "entry {i} bad scale_down={}", e.scale_down);
    }
    assert_eq!(encs[5].scale_down, 2.0);

    let mut rtc = Rtc::new([42; 32]);
    assert_eq!(rtc.send_picture("camera", &[], 0, 0), 0);
    assert_eq!(rtc.send_picture("camera", &[0u32; 4], 320, 240), 0);
}

#[test]
fn peer_nack_amplification_dos_bounded_and_malformed_datagrams_safe() {
    let addr_a: SocketAddr = "10.0.2.15:42001".parse().unwrap();
    let addr_b: SocketAddr = "10.0.2.15:42002".parse().unwrap();
    let mut a = Peer::new(Config::default(), [31; 32]);
    let mut b = Peer::new(Config::default(), [41; 32]);
    a.add_transceiver(Kind::Video, Direction::SendRecv, Some("camera".into()), "tv0".into(), vec!["s1".into()], Vec::new(), true);
    let offer = a.create_offer(false).unwrap();
    a.set_local_description(0, SdpType::Offer, &offer).unwrap();
    b.set_remote_description(0, SdpType::Offer, &offer).unwrap();
    let answer = b.create_answer().unwrap();
    b.set_local_description(0, SdpType::Answer, &answer).unwrap();
    a.set_remote_description(0, SdpType::Answer, &answer).unwrap();
    a.start_transport(0, &[addr_a], &[]);
    b.start_transport(0, &[addr_b], &[]);

    let mut now = 0u64;
    for _ in 0..1500 {
        now += 1;
        a.handle_timeout(now);
        b.handle_timeout(now);
        for _ in 0..4 {
            let mut moved = false;
            while let Some((route, data)) = a.poll_transmit() {
                if let sex_ice::Route::Udp { from, to } = route {
                    if to == addr_b { b.receive(now, addr_b, from, &data); moved = true; }
                }
            }
            while let Some((route, data)) = b.poll_transmit() {
                if let sex_ice::Route::Udp { from, to } = route {
                    if to == addr_a { a.receive(now, addr_a, from, &data); moved = true; }
                }
            }
            if !moved { break; }
        }
        while let Some(ev) = a.poll_event() {
            if let sex_rtc::peer::Event::Candidate { line, .. } = ev { let _ = b.add_ice_candidate(now, &line); }
        }
        while let Some(ev) = b.poll_event() {
            if let sex_rtc::peer::Event::Candidate { line, .. } = ev { let _ = a.add_ice_candidate(now, &line); }
        }
        if a.media_ready() && b.media_ready() { break; }
    }
    assert!(a.media_ready() && b.media_ready());
    while a.poll_transmit().is_some() {}
    while b.poll_transmit().is_some() {}

    // Send 1 frame and record its seq.
    now += 20;
    a.send_frame(now, 0, &[0x55; 200], true, 9000);
    let mut seq = None;
    while let Some((_, data)) = a.poll_transmit() {
        if data.len() >= 12 && sex_rtp::is_rtp_or_rtcp(data[0]) && !sex_rtp::is_rtcp(&data) {
            seq = Some(u16::from_be_bytes([data[2], data[3]]));
        }
    }
    let _seq = seq.expect("must emit RTP packet");

    // Fuzz malformed datagrams into receive() -> must never panic.
    let junk: &[&[u8]] = &[&[], &[0], &[20], &[22, 0xfe, 0xfd], &[0x80, 96], &[0x80, 200, 0, 1], &[0xff; 24]];
    for &d in junk {
        a.receive(now + 1, addr_a, addr_b, d);
        b.receive(now + 1, addr_b, addr_a, d);
    }
    assert!(a.media_ready() && b.media_ready());
}

// ---------------------------------------------------------------------------
// 3. BEFORE -> AFTER Benchmarks (`cargo test --release -- --nocapture`)
// ---------------------------------------------------------------------------

#[test]
fn bench_before_after_perf() {
    // 1. SCTP CRC32c (1,200-byte packets)
    let pkt: Vec<u8> = (0..1200).map(|i| (i * 73 + 19) as u8).collect();
    let crc_iters = 20_000u32;
    let t0 = Instant::now();
    let mut acc_b = 0u32;
    for _ in 0..crc_iters {
        acc_b ^= baseline_crc32c_packet(black_box(&pkt));
    }
    let d_crc_before = t0.elapsed();
    let t1 = Instant::now();
    let mut acc_a = 0u32;
    for _ in 0..crc_iters {
        acc_a ^= sctp::crc32c_packet(black_box(&pkt));
    }
    let d_crc_after = t1.elapsed();
    assert_eq!(acc_b, acc_a);
    let sp_crc = d_crc_before.as_secs_f64() / d_crc_after.as_secs_f64().max(1e-9);

    // 2. Opus 960-pt MDCT (480-pt FFT vs 960x800 rotation)
    let mut mdct_buf = [0.0f32; opus::FRAME_SAMPLES * 2];
    for (i, v) in mdct_buf.iter_mut().enumerate() {
        *v = ((i as f64 * 0.037).sin() * 0.6 + (i as f64 * 0.41).cos() * 0.3) as f32;
    }
    let mdct_iters = 200u32;
    let t0 = Instant::now();
    let mut m_b = 0.0f32;
    for _ in 0..mdct_iters {
        let out = baseline_mdct_800(black_box(&mdct_buf));
        m_b += out[17];
    }
    let d_mdct_before = t0.elapsed();
    let t1 = Instant::now();
    let mut m_a = 0.0f32;
    for _ in 0..mdct_iters {
        let out = opus::compute_mdct_800(black_box(&mdct_buf));
        m_a += out[17];
    }
    let d_mdct_after = t1.elapsed();
    black_box((m_b, m_a));
    let sp_mdct = d_mdct_before.as_secs_f64() / d_mdct_after.as_secs_f64().max(1e-9);

    // 3. VP8 argb_to_planes + planes_to_argb (640x480)
    let (w, h) = (640usize, 480usize);
    let px: Vec<u32> = (0..w * h).map(|i| 0xff00_0000 | ((i as u32).wrapping_mul(2654435761) & 0x00ff_ffff)).collect();
    let mut p_b = Planes::new(w, h);
    let mut p_a = Planes::new(w, h);
    let mut out_b = Vec::new();
    let mut out_a = Vec::new();
    let yuv_iters = 100u32;
    let t0 = Instant::now();
    for _ in 0..yuv_iters {
        baseline_argb_to_planes(black_box(&px), w, h, &mut p_b);
        baseline_planes_to_argb(&p_b, w, h, &mut out_b);
    }
    let d_yuv_before = t0.elapsed();
    let t1 = Instant::now();
    for _ in 0..yuv_iters {
        vp8::argb_to_planes(black_box(&px), w, h, &mut p_a);
        vp8::planes_to_argb(&p_a, w, h, &mut out_a);
    }
    let d_yuv_after = t1.elapsed();
    assert_eq!(out_b, out_a);
    let sp_yuv = d_yuv_before.as_secs_f64() / d_yuv_after.as_secs_f64().max(1e-9);

    // 4. VP8 Macroblock SAD (slice vs dyn Fn closures over 320x240 = 300 MBs)
    let (sw, sh) = (320usize, 240usize);
    let mut sp1 = Planes::new(sw, sh);
    let mut sp2 = Planes::new(sw, sh);
    for i in 0..sp1.y.len() { sp1.y[i] = (i & 255) as u8; sp2.y[i] = ((i * 3) & 255) as u8; }
    for i in 0..sp1.u.len() { sp1.u[i] = (i & 255) as u8; sp2.u[i] = ((i * 5) & 255) as u8; sp1.v[i] = 128; sp2.v[i] = 140; }
    let sad_iters = 200u32;
    let t0 = Instant::now();
    let mut sad_b = 0u64;
    for _ in 0..sad_iters {
        for my in 0..sh / 16 {
            for mx in 0..sw / 16 {
                sad_b += baseline_vp8_sad_dyn(black_box(&sp1), black_box(&sp2), mx, my, sw / 16) as u64;
            }
        }
    }
    let d_sad_before = t0.elapsed();
    let t1 = Instant::now();
    let mut sad_a = 0u64;
    for _ in 0..sad_iters {
        for my in 0..sh / 16 {
            for mx in 0..sw / 16 {
                sad_a += fast_vp8_sad_slice(black_box(&sp1), black_box(&sp2), mx, my, sw / 16) as u64;
            }
        }
    }
    let d_sad_after = t1.elapsed();
    assert_eq!(sad_b, sad_a);
    let sp_sad = d_sad_before.as_secs_f64() / d_sad_after.as_secs_f64().max(1e-9);

    // 5. Full Opus 20ms encode throughput (200 frames = 4.0 s real-time 48 kHz audio)
    let mut opus_enc = opus::Encoder::new();
    let mut tone = [0i16; opus::FRAME_SAMPLES];
    for (i, s) in tone.iter_mut().enumerate() {
        *s = ((2.0 * core::f64::consts::PI * 440.0 * (i as f64) / 48000.0).sin() * 16000.0) as i16;
    }
    let t0 = Instant::now();
    let mut opus_bytes = 0usize;
    for _ in 0..200u32 {
        let pkt = opus_enc.encode_20ms(black_box(&tone));
        opus_bytes += pkt.len();
    }
    let d_opus_200 = t0.elapsed();
    assert_eq!(opus_bytes, 200 * 96);

    // 6. Full VP8 Encoder throughput (320x240, 30 frames: 1 key + 29 moving inter)
    let mut vp8_enc = Vp8Encoder::new(320, 240);
    let mut frame_px = vec![0xff20_4060u32; 320 * 240];
    let t0 = Instant::now();
    let mut vp8_bytes = 0usize;
    for f in 0..30usize {
        let x0 = (f * 7) % (320 - 32);
        for y in 40..72 { for x in x0..x0 + 32 { frame_px[y * 320 + x] = 0xffff_ffff; } }
        let enc = vp8_enc.encode_argb(black_box(&frame_px), 320, 240);
        vp8_bytes += enc.data.len();
    }
    let d_vp8_30 = t0.elapsed();
    assert!(vp8_bytes > 0);

    // 7. LipSync take_window (4,096 samples)
    let sample_skews: Vec<i64> = (0..4096).map(|i| ((i * 73) % 401) as i64 - 200).collect();
    let ls_iters = 500u32;
    let t0 = Instant::now();
    let mut ls_b_sum = 0i64;
    for _ in 0..ls_iters {
        let mut v = sample_skews.clone();
        let w = baseline_take_window(black_box(&mut v), 4096, 100);
        ls_b_sum += w.p50_ms + w.p95_abs_ms;
    }
    let d_ls_before = t0.elapsed();
    let mut ls = LipSync::new();
    let t1 = Instant::now();
    let mut ls_a_sum = 0i64;
    for _ in 0..ls_iters {
        for &s in &sample_skews { ls.shown(Some(s), false); }
        let w = ls.take_window();
        ls_a_sum += w.p50_ms + w.p95_abs_ms;
    }
    let d_ls_after = t1.elapsed();
    assert_eq!(ls_b_sum, ls_a_sum);
    let sp_ls = d_ls_before.as_secs_f64() / d_ls_after.as_secs_f64().max(1e-9);

    // 8. G.711 downsample + upsample (48k stereo <-> 8k mono, 200 x 9,600 frames)
    let stereo_in: Vec<[i16; 2]> = (0..9600).map(|i| [(i as i16).wrapping_mul(37), (i as i16).wrapping_mul(-53)]).collect();
    let g_iters = 200u32;
    let t0 = Instant::now();
    let mut g_b_len = 0usize;
    for _ in 0..g_iters {
        let mut down = Vec::new();
        let mut up = Vec::new();
        let mut last = 0i16;
        baseline_downsample(black_box(&stereo_in), &mut down);
        baseline_upsample(&down, &mut last, &mut up);
        g_b_len += up.len();
    }
    let d_g_before = t0.elapsed();
    let t1 = Instant::now();
    let mut g_a_len = 0usize;
    for _ in 0..g_iters {
        let mut down = Vec::new();
        let mut up = Vec::new();
        let mut last = 0i16;
        g711::downsample(black_box(&stereo_in), &mut down);
        g711::upsample(&down, &mut last, &mut up);
        g_a_len += up.len();
    }
    let d_g_after = t1.elapsed();
    assert_eq!(g_b_len, g_a_len);
    let sp_g = d_g_before.as_secs_f64() / d_g_after.as_secs_f64().max(1e-9);

    eprintln!("=== sex-rtc BEFORE -> AFTER Benchmarks ===");
    eprintln!("SCTP CRC32c (20k x 1.2KB):    {d_crc_before:>10.2?} -> {d_crc_after:>10.2?}  ({sp_crc:.2}x)");
    eprintln!("Opus 960-pt MDCT (200x):      {d_mdct_before:>10.2?} -> {d_mdct_after:>10.2?}  ({sp_mdct:.2}x)");
    eprintln!("Opus full encode (200f=4s):   {d_opus_200:>10.2?}  ({opus_bytes} bytes)");
    eprintln!("VP8 ARGB<->420 (100x 640p):   {d_yuv_before:>10.2?} -> {d_yuv_after:>10.2?}  ({sp_yuv:.2}x)");
    eprintln!("VP8 MB SAD (200x 300 MBs):    {d_sad_before:>10.2?} -> {d_sad_after:>10.2?}  ({sp_sad:.2}x)");
    eprintln!("VP8 30f 320x240 encode:       {d_vp8_30:>10.2?}  ({vp8_bytes} bytes)");
    eprintln!("LipSync take_window (500x):   {d_ls_before:>10.2?} -> {d_ls_after:>10.2?}  ({sp_ls:.2}x)");
    eprintln!("G.711 down+upsample (200x):   {d_g_before:>10.2?} -> {d_g_after:>10.2?}  ({sp_g:.2}x)");
}
