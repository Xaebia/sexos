// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Comprehensive parity, overflow/NaN/Inf/zero-Hz/huge-timestamp hardening, O(1) VRR &
//! jitter-window verification, and `--release` `black_box` BEFORE->AFTER benchmarks
//! for `sex-scanout-pacing`.

use core::hint::black_box;
use std::collections::VecDeque;
use std::time::Instant;

use sex_scanout_pacing::{
    blit_contained_fast, downscale_2x2_bgr0, nv12_downscale_2x2_to_pixel, nv12_to_bgr0_fast,
    nv12_to_pixel_reference, refresh_hz_to_period_ns, sanitize_refresh_hz_f64,
    yuv420p_downscale_2x2_to_bgr0, yuv420p_to_bgr0_fast, FramePacer, HwDecodeBackend,
    JitterWindowStats, PaceDecision, PresentAction, SharedPresentGate, VrrDeadlinePredictor,
    VrrRange, JITTER_WINDOW_CAP, MAX_JITTER_VARIANCE_SAMPLE_NS, MAX_REFRESH_HZ, MAX_SKIP_GAP_US,
};

// ---------------------------------------------------------------------------
// Reference BEFORE implementations for parity & BEFORE->AFTER benchmarking
// ---------------------------------------------------------------------------

struct RefVecDequeFpsWindow {
    last_present_us: Option<i64>,
    frames_presented: u64,
    frames_late: u64,
    present_jitter_us_sum: u64,
    present_jitter_us_max: u64,
    window: VecDeque<i64>,
    measured_fps_x100: u32,
}

impl RefVecDequeFpsWindow {
    fn new() -> Self {
        Self {
            last_present_us: None,
            frames_presented: 0,
            frames_late: 0,
            present_jitter_us_sum: 0,
            present_jitter_us_max: 0,
            window: VecDeque::with_capacity(128),
            measured_fps_x100: 0,
        }
    }

    #[inline(never)]
    fn record(&mut self, wall_us: i64, late_us: i64) {
        self.last_present_us = Some(wall_us);
        let jitter = late_us.unsigned_abs();
        self.frames_presented += 1;
        if late_us > 2_000 {
            self.frames_late += 1;
        }
        self.present_jitter_us_sum += jitter;
        if jitter > self.present_jitter_us_max {
            self.present_jitter_us_max = jitter;
        }
        self.window.push_back(wall_us);
        while self.window.front().is_some_and(|&t| wall_us - t > 1_000_000) {
            self.window.pop_front();
        }
        if self.window.len() >= 2 {
            let span_us = (wall_us - *self.window.front().unwrap()).max(1) as u64;
            let intervals = (self.window.len() - 1) as u64;
            self.measured_fps_x100 =
                ((intervals * 100_000_000) / span_us).min(u32::MAX as u64) as u32;
        }
    }
}

struct RefScanJitterWindow {
    samples: VecDeque<u64>,
    count: u64,
    ewma_ns: u64,
    ewma_dev_ns: u64,
}

impl RefScanJitterWindow {
    fn new() -> Self {
        Self {
            samples: VecDeque::with_capacity(JITTER_WINDOW_CAP),
            count: 0,
            ewma_ns: 0,
            ewma_dev_ns: 0,
        }
    }

    fn record(&mut self, sample_ns: u64) {
        if self.count == 0 {
            self.ewma_ns = sample_ns;
            self.ewma_dev_ns = 0;
        } else {
            let err = sample_ns.abs_diff(self.ewma_ns);
            self.ewma_ns = (((self.ewma_ns as u128) * 7 + (sample_ns as u128) + 4) >> 3) as u64;
            self.ewma_dev_ns = (((self.ewma_dev_ns as u128) * 3 + (err as u128) + 2) >> 2) as u64;
        }
        self.count += 1;
        if self.samples.len() == JITTER_WINDOW_CAP {
            self.samples.pop_front();
        }
        self.samples.push_back(sample_ns);
    }

    fn stats(&self) -> (u64, u128, u64) {
        if self.samples.is_empty() {
            return (0, 0, 0);
        }
        let n = self.samples.len() as u128;
        let sum: u128 = self.samples.iter().map(|&v| v as u128).sum();
        let sum_sq: u128 = self
            .samples
            .iter()
            .map(|&v| {
                let c = v.min(MAX_JITTER_VARIANCE_SAMPLE_NS) as u128;
                c * c
            })
            .sum();
        let max_v = self.samples.iter().copied().max().unwrap_or(0);
        let mean = sum / n;
        let var = if self.samples.len() <= 1 {
            0
        } else {
            let cmean = mean.min(MAX_JITTER_VARIANCE_SAMPLE_NS as u128);
            (sum_sq / n).saturating_sub(cmean * cmean)
        };
        (mean as u64, var, max_v)
    }
}

#[inline(always)]
fn ref_yuv_pixel(y: u8, r_add: i32, g_add: i32, b_add: i32, alpha_mask: u32) -> u32 {
    let c = i32::from(y.saturating_sub(16)) * 298;
    let r = ((c + r_add) >> 8).clamp(0, 255) as u32;
    let g = ((c + g_add) >> 8).clamp(0, 255) as u32;
    let b = ((c + b_add) >> 8).clamp(0, 255) as u32;
    alpha_mask | (r << 16) | (g << 8) | b
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn ref_yuv420p_to_bgr0_scalar(
    y_plane: &[u8],
    y_stride: usize,
    u_plane: &[u8],
    u_stride: usize,
    v_plane: &[u8],
    v_stride: usize,
    width: usize,
    height: usize,
    dst: &mut [u32],
    dst_stride: usize,
) {
    let pairs_w = width / 2;
    let pairs_h = height / 2;
    for by in 0..pairs_h {
        let y0_row = by * 2;
        let y1_row = y0_row + 1;
        let y0_slice = &y_plane[y0_row * y_stride..y0_row * y_stride + width];
        let y1_slice = &y_plane[y1_row * y_stride..y1_row * y_stride + width];
        let u_slice = &u_plane[by * u_stride..by * u_stride + pairs_w];
        let v_slice = &v_plane[by * v_stride..by * v_stride + pairs_w];
        let (d0_part, d1_part) = dst[y0_row * dst_stride..y1_row * dst_stride + width].split_at_mut(dst_stride);
        let d0_slice = &mut d0_part[..width];
        let d1_slice = &mut d1_part[..width];
        for bx in 0..pairs_w {
            let cb = i32::from(u_slice[bx]) - 128;
            let cr = i32::from(v_slice[bx]) - 128;
            let r_add = 459 * cr + 128;
            let g_add = -55 * cb - 136 * cr + 128;
            let b_add = 541 * cb + 128;
            let x = bx * 2;
            d0_slice[x] = ref_yuv_pixel(y0_slice[x], r_add, g_add, b_add, 0);
            d0_slice[x + 1] = ref_yuv_pixel(y0_slice[x + 1], r_add, g_add, b_add, 0);
            d1_slice[x] = ref_yuv_pixel(y1_slice[x], r_add, g_add, b_add, 0);
            d1_slice[x + 1] = ref_yuv_pixel(y1_slice[x + 1], r_add, g_add, b_add, 0);
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn ref_nv12_downscale_2x2_scalar(
    y_plane: &[u8],
    y_stride: usize,
    uv_plane: &[u8],
    uv_stride: usize,
    src_w: usize,
    src_h: usize,
    dst: &mut [u32],
    dst_stride: usize,
    alpha_mask: u32,
) {
    let dst_w = src_w / 2;
    let dst_h = src_h / 2;
    let usable_src_w = dst_w * 2;
    for dy in 0..dst_h {
        let y0 = &y_plane[(dy * 2) * y_stride..(dy * 2) * y_stride + usable_src_w];
        let y1 = &y_plane[(dy * 2 + 1) * y_stride..(dy * 2 + 1) * y_stride + usable_src_w];
        let uv = &uv_plane[dy * uv_stride..dy * uv_stride + usable_src_w];
        let out = &mut dst[dy * dst_stride..dy * dst_stride + dst_w];
        for dx in 0..dst_w {
            let sx = dx * 2;
            let y_avg = ((u32::from(y0[sx])
                + u32::from(y0[sx + 1])
                + u32::from(y1[sx])
                + u32::from(y1[sx + 1])
                + 2)
                >> 2) as u8;
            let cb = i32::from(uv[sx]) - 128;
            let cr = i32::from(uv[sx + 1]) - 128;
            let r_add = 459 * cr + 128;
            let g_add = -55 * cb - 136 * cr + 128;
            let b_add = 541 * cb + 128;
            out[dx] = ref_yuv_pixel(y_avg, r_add, g_add, b_add, alpha_mask);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn ref_yuv420p_downscale_2x2_scalar(
    y_plane: &[u8],
    y_stride: usize,
    u_plane: &[u8],
    u_stride: usize,
    v_plane: &[u8],
    v_stride: usize,
    src_w: usize,
    src_h: usize,
    dst: &mut [u32],
    dst_stride: usize,
) {
    let dst_w = src_w / 2;
    let dst_h = src_h / 2;
    for dy in 0..dst_h {
        let y0 = &y_plane[(dy * 2) * y_stride..(dy * 2) * y_stride + src_w];
        let y1 = &y_plane[(dy * 2 + 1) * y_stride..(dy * 2 + 1) * y_stride + src_w];
        let u = &u_plane[dy * u_stride..dy * u_stride + dst_w];
        let v = &v_plane[dy * v_stride..dy * v_stride + dst_w];
        let out = &mut dst[dy * dst_stride..dy * dst_stride + dst_w];
        for dx in 0..dst_w {
            let sx = dx * 2;
            let y_avg = ((u32::from(y0[sx])
                + u32::from(y0[sx + 1])
                + u32::from(y1[sx])
                + u32::from(y1[sx + 1])
                + 2)
                >> 2) as u8;
            let cb = i32::from(u[dx]) - 128;
            let cr = i32::from(v[dx]) - 128;
            let r_add = 459 * cr + 128;
            let g_add = -55 * cb - 136 * cr + 128;
            let b_add = 541 * cb + 128;
            out[dx] = ref_yuv_pixel(y_avg, r_add, g_add, b_add, 0);
        }
    }
}

#[inline(never)]
fn ref_downscale_2x2_bgr0_scalar(
    src: &[u32],
    src_w: usize,
    src_h: usize,
    dst: &mut [u32],
    dst_stride: usize,
    dst_x: usize,
    dst_y: usize,
) {
    let dst_w = src_w / 2;
    let dst_h = src_h / 2;
    for row in 0..dst_h {
        let s0 = &src[(row * 2) * src_w..(row * 2) * src_w + dst_w * 2];
        let s1 = &src[(row * 2 + 1) * src_w..(row * 2 + 1) * src_w + dst_w * 2];
        let out = &mut dst[(dst_y + row) * dst_stride + dst_x..(dst_y + row) * dst_stride + dst_x + dst_w];
        for col in 0..dst_w {
            let x = col * 2;
            let p00 = s0[x] & 0x00ff_ffff;
            let p01 = s0[x + 1] & 0x00ff_ffff;
            let p10 = s1[x] & 0x00ff_ffff;
            let p11 = s1[x + 1] & 0x00ff_ffff;
            let top = ((p00 & 0x00fe_fefe) >> 1) + ((p01 & 0x00fe_fefe) >> 1) + (p00 & p01 & 0x0001_0101);
            let bot = ((p10 & 0x00fe_fefe) >> 1) + ((p11 & 0x00fe_fefe) >> 1) + (p10 & p11 & 0x0001_0101);
            out[col] = ((top & 0x00fe_fefe) >> 1) + ((bot & 0x00fe_fefe) >> 1) + (top & bot & 0x0001_0101);
        }
    }
}

#[test]
fn frame_pacer_zero_alloc_ring_exact_parity_with_vecdeque() {
    for hz in [30u32, 60, 120, 144, 240, 360] {
        let mut pacer = FramePacer::new(hz, 1);
        let mut ref_win = RefVecDequeFpsWindow::new();
        let step = 1_000_000i64 / i64::from(hz);
        let mut ts = 10_000i64;
        for frame in 0..800i64 {
            // Mix steady cadence, slight jitter, and a >1s pause at frame 400.
            if frame == 400 {
                ts += 2_500_000;
            } else {
                ts += step + ((frame % 5) - 2) * 17;
            }
            pacer.record_present(ts, (frame % 7) * 50);
            ref_win.record(ts, (frame % 7) * 50);
            assert_eq!(
                pacer.telemetry.measured_fps_x100, ref_win.measured_fps_x100,
                "fps mismatch hz={hz} frame={frame}"
            );
        }
    }
}

#[test]
fn frame_pacer_and_gate_extreme_timestamp_and_overflow_hardening() {
    // 1. Extreme fps_num/fps_den combinations never divide-by-zero or overflow.
    for (num, den) in [(0, 0), (0, 1), (1, 0), (u32::MAX, u32::MAX), (1, u32::MAX), (u32::MAX, 1)] {
        let p = FramePacer::new(num, den);
        assert!(p.frame_period_us() >= 2_777 && p.frame_period_us() <= 100_000);
    }

    // 2. Evaluate at i64::MIN / i64::MAX never overflows.
    let mut p = FramePacer::new(120, 1);
    assert_eq!(
        p.evaluate(i64::MIN, i64::MAX, None),
        PaceDecision::Wait { sleep_us: u64::MAX }
    );
    assert_eq!(
        p.evaluate(i64::MAX, i64::MIN, Some(0)),
        PaceDecision::DropStale { late_us: i64::MAX }
    );

    // 3. Record present with extreme timestamps, backwards jump, and 10,000 duplicate-timestamp flood.
    p.record_present(i64::MIN, i64::MIN);
    p.record_present(i64::MAX, i64::MAX);
    // Forced present after huge jump:
    assert_eq!(
        p.evaluate(i64::MAX, 0, Some(1)),
        PaceDecision::DropStale { late_us: i64::MAX }
    );
    p.record_present(500_000, 0); // backwards jump resets window cleanly
    for _ in 0..10_000 {
        p.record_present(500_000, 100);
    }
    assert_eq!(p.telemetry.frames_presented, 10_003);

    // 4. SharedPresentGate at extreme timestamps never overflows.
    let mut gate = SharedPresentGate::with_panel_hz(120, 1, 120, HwDecodeBackend::SoftwareFallback);
    assert_eq!(gate.evaluate_present(i64::MIN, 0, false, true), PresentAction::Present);
    assert_eq!(
        gate.evaluate_present(i64::MIN + MAX_SKIP_GAP_US - 1, 100, true, true),
        PresentAction::SkipLate
    );
    assert_eq!(gate.evaluate_present(i64::MAX, 0, true, true), PresentAction::Present);
}

#[test]
fn vrr_nan_inf_zero_hz_and_huge_timestamp_hardening() {
    // 1. Float refresh sanitization rejects NaN, +/-Inf, negative, 0, subnormals.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -120.0, -0.0, 0.0, f64::MIN_POSITIVE, 0.5] {
        assert_eq!(sanitize_refresh_hz_f64(bad, 60), 60, "bad={bad:?}");
        assert_eq!(refresh_hz_to_period_ns(bad), None, "bad={bad:?}");
    }
    assert_eq!(sanitize_refresh_hz_f64(120.0, 60), 120);
    assert_eq!(sanitize_refresh_hz_f64(59.94, 60), 60);
    assert_eq!(sanitize_refresh_hz_f64(1000.0, 60), MAX_REFRESH_HZ);
    assert_eq!(sanitize_refresh_hz_f64(120.0, 0), 120);
    assert_eq!(sanitize_refresh_hz_f64(f64::NAN, 0), 1);

    // Fractional broadcast rates converted to accurate ns periods.
    let p_5994 = refresh_hz_to_period_ns(59.94).unwrap();
    assert!((16_683_000..=16_684_000).contains(&p_5994), "p_5994={p_5994}");
    let p_11988 = refresh_hz_to_period_ns(119.88).unwrap();
    assert!((8_341_000..=8_342_000).contains(&p_11988), "p_11988={p_11988}");

    // 2. VrrRange validation & LFC.
    assert_eq!(VrrRange::new(0, 120), None);
    assert_eq!(VrrRange::new(144, 60), None);
    assert_eq!(VrrRange::from_f64(f64::NAN, 120.0), None);
    assert_eq!(VrrRange::from_f64(48.0, f64::INFINITY), None);
    assert_eq!(VrrRange::from_f64(120.0, 48.0), None);

    let vrr = VrrRange::new(48, 120).unwrap();
    assert!(vrr.is_vrr());
    assert_eq!(vrr.min_period_ns, 1_000_000_000 / 120);
    assert_eq!(vrr.max_period_ns, 1_000_000_000 / 48);
    // 90 Hz (~11.11ms) passes through directly inside 48..=120 Hz.
    assert_eq!(vrr.lfc_period_ns(11_111_111), 11_111_111);
    // 24 fps (~41.67ms > 20.83ms max) triggers 2x LFC -> ~20.83ms (48 Hz).
    let lfc_24 = vrr.lfc_period_ns(41_666_666);
    assert!(lfc_24 >= vrr.min_period_ns && lfc_24 <= vrr.max_period_ns);
    // 200 fps (5ms < 8.33ms min) clamps to 120 Hz min_period_ns.
    assert_eq!(vrr.lfc_period_ns(5_000_000), vrr.min_period_ns);

    // 3. VrrDeadlinePredictor handles fixed-Hz, VRR, NaN/zero-Hz, and huge u64::MAX timestamps.
    let mut pred_bad = VrrDeadlinePredictor::from_f64_hz(f64::NAN, 500_000);
    assert_eq!(pred_bad.vrr_range().min_hz, 60);
    pred_bad.on_vblank(u64::MAX - 100);
    assert_eq!(pred_bad.predict_next_present_ns(u64::MAX - 50, 0), u64::MAX);
    assert_eq!(pred_bad.predict_next_present_ns(u64::MAX, u64::MAX), u64::MAX);
    // Backwards vblank never panics:
    pred_bad.on_vblank(100);
    assert!(pred_bad.predict_render_deadline_ns(1_000_000) <= 1_000_000);

    // Fixed 120 Hz vblank snapping + render deadline prediction.
    let mut p120 = VrrDeadlinePredictor::new_fixed_hz(120, 500_000);
    let p_ns = p120.vrr_range().min_period_ns; // 8_333_333 ns
    p120.on_vblank(100_000_000);
    p120.on_vblank(100_000_000 + p_ns);
    p120.on_frame_complete(2_000_000, 100_000);
    p120.on_frame_complete(2_100_000, 120_000);
    let next_p = p120.predict_next_present_ns(100_000_000 + p_ns + 1_000_000, 0);
    assert_eq!(next_p, 100_000_000 + 2 * p_ns);
    let deadline = p120.predict_render_deadline_ns(next_p);
    assert!(deadline < next_p && deadline > 100_000_000 + p_ns);

    // VRR 48..=120 Hz present prediction tracks desired period smoothly.
    let mut pvrr = VrrDeadlinePredictor::new_vrr(vrr, 400_000);
    pvrr.on_vblank(1_000_000_000);
    let target = pvrr.predict_next_present_ns(1_005_000_000, 11_111_111);
    assert_eq!(target, 1_011_111_111);
}

#[test]
fn jitter_window_stats_o1_exact_parity_with_reference() {
    let mut fast = JitterWindowStats::new();
    let mut slow = RefScanJitterWindow::new();

    let mut state = 0xDEAD_BEEF_CAFE_BABEu64;
    for i in 0..512usize {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let sample = match i {
            100 => 0,
            200 => MAX_JITTER_VARIANCE_SAMPLE_NS * 3,
            300 => u64::MAX / 128,
            _ => (state >> 42) & 0x3F_FFFF,
        };
        fast.record(sample);
        slow.record(sample);

        let (ref_mean, ref_var, ref_max) = slow.stats();
        assert_eq!(fast.ewma_ns(), slow.ewma_ns, "ewma mismatch at i={i}");
        assert_eq!(fast.ewma_dev_ns(), slow.ewma_dev_ns, "dev mismatch at i={i}");
        assert_eq!(fast.window_mean_ns(), ref_mean, "mean mismatch at i={i}");
        assert_eq!(fast.window_variance_ns2(), ref_var, "var mismatch at i={i}");
        assert_eq!(fast.window_max_ns(), ref_max, "max mismatch at i={i}");
    }
    assert_eq!(fast.sample_count(), 512);
    assert_eq!(fast.window_len(), JITTER_WINDOW_CAP);
}

#[test]
fn pixel_pipelines_simd_parity_and_huge_stride_hardening() {
    for (w, h) in [(32usize, 16usize), (34, 18), (22, 10)] {
        let y_stride = w + 6;
        let uv_stride = w + 8;
        let u_stride = w / 2 + 4;
        let v_stride = w / 2 + 5;
        let dst_stride = w + 4;

        let mut y_plane = vec![0u8; y_stride * h];
        let mut uv_plane = vec![0u8; uv_stride * (h / 2)];
        let mut u_plane = vec![0u8; u_stride * (h / 2)];
        let mut v_plane = vec![0u8; v_stride * (h / 2)];
        for r in 0..h {
            for c in 0..w {
                y_plane[r * y_stride + c] = ((r * 23 + c * 17 + 16) % 240) as u8;
            }
        }
        for r in 0..(h / 2) {
            for c in 0..(w / 2) {
                let u = ((r * 31 + c * 13 + 40) % 256) as u8;
                let v = ((r * 41 + c * 19 + 90) % 256) as u8;
                uv_plane[r * uv_stride + c * 2] = u;
                uv_plane[r * uv_stride + c * 2 + 1] = v;
                u_plane[r * u_stride + c] = u;
                v_plane[r * v_stride + c] = v;
            }
        }

        // yuv420p_to_bgr0_fast vs scalar reference
        let mut fast = vec![0xAAAA_AAAAu32; dst_stride * h];
        let mut ref_out = vec![0xAAAA_AAAAu32; dst_stride * h];
        yuv420p_to_bgr0_fast(&y_plane, y_stride, &u_plane, u_stride, &v_plane, v_stride, w, h, &mut fast, dst_stride);
        ref_yuv420p_to_bgr0_scalar(&y_plane, y_stride, &u_plane, u_stride, &v_plane, v_stride, w, h, &mut ref_out, dst_stride);
        assert_eq!(fast, ref_out, "yuv420p_to_bgr0_fast mismatch {w}x{h}");

        // nv12_downscale_2x2_to_pixel vs scalar reference
        let ds_stride = w / 2 + 3;
        let mut fast_ds = vec![0x5555_5555u32; ds_stride * (h / 2)];
        let mut ref_ds = vec![0x5555_5555u32; ds_stride * (h / 2)];
        nv12_downscale_2x2_to_pixel(&y_plane, y_stride, &uv_plane, uv_stride, w, h, &mut fast_ds, ds_stride, 0xFF00_0000);
        ref_nv12_downscale_2x2_scalar(&y_plane, y_stride, &uv_plane, uv_stride, w, h, &mut ref_ds, ds_stride, 0xFF00_0000);
        assert_eq!(fast_ds, ref_ds, "nv12_downscale_2x2 mismatch {w}x{h}");

        // yuv420p_downscale_2x2_to_bgr0 vs scalar reference
        let mut fast_yds = vec![0x3333_3333u32; ds_stride * (h / 2)];
        let mut ref_yds = vec![0x3333_3333u32; ds_stride * (h / 2)];
        yuv420p_downscale_2x2_to_bgr0(&y_plane, y_stride, &u_plane, u_stride, &v_plane, v_stride, w, h, &mut fast_yds, ds_stride);
        ref_yuv420p_downscale_2x2_scalar(&y_plane, y_stride, &u_plane, u_stride, &v_plane, v_stride, w, h, &mut ref_yds, ds_stride);
        assert_eq!(fast_yds, ref_yds, "yuv420p_downscale_2x2 mismatch {w}x{h}");

        // downscale_2x2_bgr0 vs scalar reference
        let src_rgb: Vec<u32> = (0..(w * h))
            .map(|i| (((i * 19) & 0xFF) << 16 | ((i * 37) & 0xFF) << 8 | ((i * 53) & 0xFF)) as u32)
            .collect();
        let mut fast_bds = vec![0x7777_7777u32; ds_stride * (h / 2 + 2)];
        let mut ref_bds = vec![0x7777_7777u32; ds_stride * (h / 2 + 2)];
        downscale_2x2_bgr0(&src_rgb, w, h, &mut fast_bds, ds_stride, 1, 1);
        ref_downscale_2x2_bgr0_scalar(&src_rgb, w, h, &mut ref_bds, ds_stride, 1, 1);
        assert_eq!(fast_bds, ref_bds, "downscale_2x2_bgr0 mismatch {w}x{h}");
    }

    // Hostile huge strides / bounds never panic or overflow.
    let small_u8 = [0u8; 64];
    let mut small_u32 = [0u32; 64];
    nv12_to_bgr0_fast(&small_u8, usize::MAX, &small_u8, usize::MAX, 16, 16, &mut small_u32, usize::MAX);
    nv12_to_pixel_reference(&small_u8, usize::MAX, &small_u8, usize::MAX, 16, 16, &mut small_u32, usize::MAX, 0);
    nv12_downscale_2x2_to_pixel(&small_u8, usize::MAX, &small_u8, usize::MAX, 16, 16, &mut small_u32, usize::MAX, 0);
    yuv420p_to_bgr0_fast(&small_u8, usize::MAX, &small_u8, usize::MAX, &small_u8, usize::MAX, 16, 16, &mut small_u32, usize::MAX);
    yuv420p_downscale_2x2_to_bgr0(&small_u8, usize::MAX, &small_u8, usize::MAX, &small_u8, usize::MAX, 16, 16, &mut small_u32, usize::MAX);
    downscale_2x2_bgr0(&small_u32, usize::MAX, 4, &mut small_u32.clone(), usize::MAX, usize::MAX, usize::MAX);
    blit_contained_fast(&mut small_u32, 8, 8, usize::MAX, 0, 8, 8, &[1u32; 4], 2, 2);
}

#[test]
fn bench_scanout_pacing_before_vs_after() {
    // 1. FramePacer::record_present at 360 Hz: VecDeque BEFORE vs zero-alloc delta ring AFTER
    let pacer_iters: usize = if cfg!(debug_assertions) { 5_000 } else { 1_000_000 };
    let t0 = Instant::now();
    let mut ref_win = RefVecDequeFpsWindow::new();
    let mut ts = 0i64;
    for i in 0..pacer_iters {
        ts += 2_777 + ((i & 3) as i64);
        ref_win.record(black_box(ts), black_box(100));
    }
    let pacer_before_ns = t0.elapsed().as_nanos() as f64 / pacer_iters as f64;

    let t1 = Instant::now();
    let mut pacer = FramePacer::new(360, 1);
    let mut ts2 = 0i64;
    for i in 0..pacer_iters {
        ts2 += 2_777 + ((i & 3) as i64);
        pacer.record_present(black_box(ts2), black_box(100));
    }
    let pacer_after_ns = t1.elapsed().as_nanos() as f64 / pacer_iters as f64;
    assert_eq!(pacer.telemetry.measured_fps_x100, ref_win.measured_fps_x100);
    assert_eq!(pacer.telemetry.frames_presented, ref_win.frames_presented);
    assert_eq!(pacer.telemetry.present_jitter_us_sum, ref_win.present_jitter_us_sum);

    // 1b. FramePacer::new + 360 frames (includes heap VecDeque alloc/realloc BEFORE vs zero-alloc AFTER)
    let cycle_iters: usize = if cfg!(debug_assertions) { 20 } else { 2_000 };
    let t0 = Instant::now();
    let mut c_before = 0u64;
    for _ in 0..cycle_iters {
        let mut rw = RefVecDequeFpsWindow::new();
        for f in 0..360i64 {
            rw.record(black_box(f * 2_777), 100);
        }
        c_before += rw.measured_fps_x100 as u64;
    }
    let alloc_before_us = t0.elapsed().as_nanos() as f64 / (cycle_iters as f64 * 1000.0);

    let t1 = Instant::now();
    let mut c_after = 0u64;
    for _ in 0..cycle_iters {
        let mut fp = FramePacer::new(360, 1);
        for f in 0..360i64 {
            fp.record_present(black_box(f * 2_777), 100);
        }
        c_after += fp.telemetry.measured_fps_x100 as u64;
    }
    let alloc_after_us = t1.elapsed().as_nanos() as f64 / (cycle_iters as f64 * 1000.0);
    assert_eq!(c_before, c_after);

    // 2. Sliding-window jitter stats (64-sample O(N) scan BEFORE vs O(1) JitterWindowStats AFTER)
    let jitter_iters: usize = if cfg!(debug_assertions) { 2_000 } else { 500_000 };
    let t0 = Instant::now();
    let mut slow_j = RefScanJitterWindow::new();
    let mut sum_before = 0u128;
    for i in 0..jitter_iters {
        let s = ((i.wrapping_mul(2654435761)) & 0xFFFFF) as u64;
        slow_j.record(black_box(s));
        let (m, v, mx) = slow_j.stats();
        sum_before = sum_before.wrapping_add(m as u128 + v + mx as u128);
    }
    let jitter_before_ns = t0.elapsed().as_nanos() as f64 / jitter_iters as f64;

    let t1 = Instant::now();
    let mut fast_j = JitterWindowStats::new();
    let mut sum_after = 0u128;
    for i in 0..jitter_iters {
        let s = ((i.wrapping_mul(2654435761)) & 0xFFFFF) as u64;
        fast_j.record(black_box(s));
        let (m, v, mx) = (fast_j.window_mean_ns(), fast_j.window_variance_ns2(), fast_j.window_max_ns());
        sum_after = sum_after.wrapping_add(m as u128 + v + mx as u128);
    }
    let jitter_after_ns = t1.elapsed().as_nanos() as f64 / jitter_iters as f64;
    assert_eq!(sum_before, sum_after);

    // 3. VrrDeadlinePredictor hot path (on_vblank + on_frame_complete + predict_next_present + deadline)
    // BEFORE: O(N) jitter scan + VecDeque + float period math vs AFTER: O(1) integer u64/u128 VrrDeadlinePredictor
    let vrr_iters: usize = if cfg!(debug_assertions) { 2_000 } else { 500_000 };
    let vrr_range = VrrRange::new(48, 120).unwrap();
    let t0 = Instant::now();
    let mut ref_render = RefScanJitterWindow::new();
    let mut ref_present = RefScanJitterWindow::new();
    let mut vrr_before_acc = 0u64;
    let mut vb = 1_000_000_000u64;
    for i in 0..vrr_iters {
        vb = vb.wrapping_add(8_333_333);
        let rt = 2_000_000u64 + ((i & 63) as u64) * 10_000;
        let pe = 50_000u64 + ((i & 31) as u64) * 2_000;
        ref_render.record(black_box(rt));
        ref_present.record(black_box(pe));
        let (rm, _, _) = ref_render.stats();
        let (pm, _, _) = ref_present.stats();
        let target = vb + 8_333_333;
        vrr_before_acc = vrr_before_acc.wrapping_add(target.saturating_sub(rm + pm + 500_000));
    }
    let vrr_before_ns = t0.elapsed().as_nanos() as f64 / vrr_iters as f64;

    let t1 = Instant::now();
    let mut pred = VrrDeadlinePredictor::new_vrr(vrr_range, 500_000);
    let mut vrr_after_acc = 0u64;
    let mut vb2 = 1_000_000_000u64;
    for i in 0..vrr_iters {
        vb2 = vb2.wrapping_add(8_333_333);
        let rt = 2_000_000u64 + ((i & 63) as u64) * 10_000;
        let pe = 50_000u64 + ((i & 31) as u64) * 2_000;
        pred.on_vblank(black_box(vb2));
        pred.on_frame_complete(black_box(rt), black_box(pe));
        let target = pred.predict_next_present_ns(vb2 + 1_000_000, 8_333_333);
        vrr_after_acc = vrr_after_acc.wrapping_add(pred.predict_render_deadline_ns(target));
    }
    let vrr_after_ns = t1.elapsed().as_nanos() as f64 / vrr_iters as f64;
    black_box((vrr_before_acc, vrr_after_acc));

    // 4. downscale_2x2_bgr0 1080p->540p: scalar index loop BEFORE vs chunks_exact(2) SWAR AFTER
    let (w, h) = (black_box(1920usize), black_box(1080usize));
    let src_bgr0 = vec![0x0044_88CCu32; w * h];
    let mut ds_before = vec![0u32; (w / 2) * (h / 2)];
    let mut ds_after = vec![0u32; (w / 2) * (h / 2)];
    let px_iters: usize = if cfg!(debug_assertions) { 2 } else { 30 };

    let t0 = Instant::now();
    for _ in 0..px_iters {
        ref_downscale_2x2_bgr0_scalar(black_box(&src_bgr0), w, h, &mut ds_before, w / 2, 0, 0);
    }
    let bds_before_ms = t0.elapsed().as_secs_f64() * 1000.0 / px_iters as f64;

    let t1 = Instant::now();
    for _ in 0..px_iters {
        downscale_2x2_bgr0(black_box(&src_bgr0), w, h, &mut ds_after, w / 2, 0, 0);
    }
    let bds_after_ms = t1.elapsed().as_secs_f64() * 1000.0 / px_iters as f64;
    assert_eq!(ds_before, ds_after);

    eprintln!(
        "[bench.pacing] record_present_360hz: BEFORE={pacer_before_ns:.2}ns AFTER={pacer_after_ns:.2}ns ({:.2}x)",
        pacer_before_ns / pacer_after_ns.max(0.01)
    );
    eprintln!(
        "[bench.pacing] pacer_360f_lifecycle_noalloc: BEFORE={alloc_before_us:.2}us AFTER={alloc_after_us:.2}us ({:.2}x)",
        alloc_before_us / alloc_after_us.max(0.01)
    );
    eprintln!(
        "[bench.pacing] jitter_window_64_stats: BEFORE={jitter_before_ns:.2}ns AFTER={jitter_after_ns:.2}ns ({:.2}x)",
        jitter_before_ns / jitter_after_ns.max(0.01)
    );
    eprintln!(
        "[bench.pacing] vrr_deadline_predict_step: BEFORE={vrr_before_ns:.2}ns AFTER={vrr_after_ns:.2}ns ({:.2}x)",
        vrr_before_ns / vrr_after_ns.max(0.01)
    );
    eprintln!(
        "[bench.pacing] downscale_2x2_bgr0_1080p: BEFORE={bds_before_ms:.3}ms AFTER={bds_after_ms:.3}ms ({:.2}x)",
        bds_before_ms / bds_after_ms.max(0.001)
    );
}
