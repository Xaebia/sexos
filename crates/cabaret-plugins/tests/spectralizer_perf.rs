//! Parity, edge-case, zero-allocation, and `--release` micro-benchmark suite
//! for `cabaret_plugins::spectralizer`.
//!
//! Host caveat: benchmarks executed on Apple M5 (`aarch64-apple-darwin`) rather than
//! `x86_64-sex`; relative speedups and zero-allocation elimination transfer directly.

use core::f32::consts::{FRAC_1_SQRT_2, PI};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use cabaret_core::compositor::{blend_pixel, BlendMode, FrameBuffer, LinearRgba, MixColorSpace};
use cabaret_plugins::spectralizer::{
    compute_stereo_correlation, fft_radix2, hann_window, render_bar_spectrum,
    render_circular_spectrum, render_goniometer, BarSpectrumConfig, CircularSpectrumConfig,
    GoniometerConfig, SpectrumAnalyzer, SpectrumConfig,
};

// =========================================================================
// Thread-scoped allocation counter (safe under parallel test execution)
// =========================================================================

struct CountingAlloc;

static MEASURED_ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static MEASURED_ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

std::thread_local! {
    static ALLOC_SCOPE_DEPTH: Cell<u32> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if ALLOC_SCOPE_DEPTH.try_with(|d| d.get() > 0).unwrap_or(false) {
            MEASURED_ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            MEASURED_ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if ALLOC_SCOPE_DEPTH.try_with(|d| d.get() > 0).unwrap_or(false) {
            MEASURED_ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            MEASURED_ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

static ALLOC_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn measure_allocs<F: FnOnce()>(f: F) -> (usize, usize) {
    let _guard = ALLOC_LOCK.lock().unwrap();
    MEASURED_ALLOC_COUNT.store(0, Ordering::SeqCst);
    MEASURED_ALLOC_BYTES.store(0, Ordering::SeqCst);
    ALLOC_SCOPE_DEPTH.with(|d| d.set(d.get() + 1));
    f();
    ALLOC_SCOPE_DEPTH.with(|d| d.set(d.get() - 1));
    (
        MEASURED_ALLOC_COUNT.load(Ordering::SeqCst),
        MEASURED_ALLOC_BYTES.load(Ordering::SeqCst),
    )
}

// =========================================================================
// Exact reference implementation of the original algorithm
// =========================================================================

fn ref_clamp01(x: f32) -> f32 {
    if x.is_nan() {
        0.0
    } else {
        x.clamp(0.0, 1.0)
    }
}

fn ref_lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn ref_fft_radix2(re: &mut [f32], im: &mut [f32], inverse: bool) {
    let n = re.len().min(im.len());
    if n <= 1 || !n.is_power_of_two() {
        return;
    }

    let mut j = 0_usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let sign = if inverse { 1.0_f32 } else { -1.0_f32 };
    let mut len = 2_usize;
    while len <= n {
        let ang = sign * 2.0 * PI / len as f32;
        let wlen_r = libm::cosf(ang);
        let wlen_i = libm::sinf(ang);
        let half = len >> 1;

        for start in (0..n).step_by(len) {
            let mut wr = 1.0_f32;
            let mut wi = 0.0_f32;
            for k in 0..half {
                let i0 = start + k;
                let i1 = i0 + half;
                let tr = re[i1] * wr - im[i1] * wi;
                let ti = re[i1] * wi + im[i1] * wr;
                re[i1] = re[i0] - tr;
                im[i1] = im[i0] - ti;
                re[i0] += tr;
                im[i0] += ti;

                let next_wr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = next_wr;
            }
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / n as f32;
        for i in 0..n {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

struct RefAnalyzer {
    config: SpectrumConfig,
    window: Vec<f32>,
    window_sum: f32,
    levels_mono: Vec<f32>,
    levels_left: Vec<f32>,
    levels_right: Vec<f32>,
    peak_caps: Vec<f32>,
    peak_velocities: Vec<f32>,
    peak_hold_timers: Vec<f32>,
}

impl RefAnalyzer {
    fn new(mut config: SpectrumConfig) -> Self {
        let fft_size = config
            .fft_size
            .clamp(64, 4096)
            .next_power_of_two()
            .min(4096);
        config.fft_size = fft_size;
        config.num_bins = config.num_bins.max(4);
        config.sample_rate_hz = config.sample_rate_hz.max(8000);
        let window = hann_window(fft_size);
        let window_sum = window.iter().sum::<f32>().max(1e-6);
        let n = config.num_bins;
        Self {
            config,
            window,
            window_sum,
            levels_mono: vec![0.0; n],
            levels_left: vec![0.0; n],
            levels_right: vec![0.0; n],
            peak_caps: vec![0.0; n],
            peak_velocities: vec![0.0; n],
            peak_hold_timers: vec![0.0; n],
        }
    }

    fn compute_log_bands(&self, time_domain: &[f32]) -> Vec<f32> {
        let n = self.config.fft_size;
        let mut re = vec![0.0_f32; n];
        let mut im = vec![0.0_f32; n];
        for i in 0..n {
            re[i] = time_domain[i] * self.window[i];
        }
        ref_fft_radix2(&mut re, &mut im, false);

        let half = n / 2;
        let bin_hz = self.config.sample_rate_hz as f32 / n as f32;
        let f_min = self.config.min_freq_hz.max(10.0);
        let nyquist = self.config.sample_rate_hz as f32 * 0.49;
        let f_max = self.config.max_freq_hz.clamp(f_min + 10.0, nyquist);
        let ratio = f_max / f_min;
        let db_span = (self.config.max_db - self.config.min_db).max(1.0);

        let mut bands = vec![0.0_f32; self.config.num_bins];
        for b in 0..self.config.num_bins {
            let t0 = b as f32 / self.config.num_bins as f32;
            let t1 = (b + 1) as f32 / self.config.num_bins as f32;
            let flo = f_min * libm::powf(ratio, t0);
            let fhi = f_min * libm::powf(ratio, t1);
            let k_lo_f = flo / bin_hz;
            let k_hi_f = fhi / bin_hz;

            let k_lo = (libm::floorf(k_lo_f) as usize).clamp(1, half.saturating_sub(1));
            let k_hi = (libm::floorf(k_hi_f) as usize).clamp(k_lo, half.saturating_sub(1));

            let mut max_mag = 0.0_f32;
            for k in k_lo..=k_hi {
                let mag =
                    2.0 * libm::sqrtf((re[k] * re[k] + im[k] * im[k]).max(0.0)) / self.window_sum;
                max_mag = max_mag.max(mag);
            }
            if k_lo == k_hi && k_lo + 1 < half {
                let frac = k_lo_f - libm::floorf(k_lo_f);
                let mag0 = 2.0 * libm::sqrtf((re[k_lo] * re[k_lo] + im[k_lo] * im[k_lo]).max(0.0))
                    / self.window_sum;
                let mag1 = 2.0
                    * libm::sqrtf(
                        (re[k_lo + 1] * re[k_lo + 1] + im[k_lo + 1] * im[k_lo + 1]).max(0.0),
                    )
                    / self.window_sum;
                max_mag = max_mag.max(ref_lerp(mag0, mag1, ref_clamp01(frac)));
            }

            let db = 20.0 * libm::log10f(max_mag.max(1e-7));
            bands[b] = ref_clamp01((db - self.config.min_db) / db_span);
        }
        bands
    }

    fn analyze(&mut self, stereo_samples: &[[f32; 2]], dt_ms: f32) {
        let n_fft = self.config.fft_size;
        let mut mono_in = vec![0.0_f32; n_fft];
        let mut left_in = vec![0.0_f32; n_fft];
        let mut right_in = vec![0.0_f32; n_fft];

        let take = stereo_samples.len().min(n_fft);
        let offset = n_fft - take;
        for i in 0..take {
            let [l, r] = stereo_samples[stereo_samples.len() - take + i];
            left_in[offset + i] = l;
            right_in[offset + i] = r;
            mono_in[offset + i] = 0.5 * (l + r);
        }

        let raw_mono = self.compute_log_bands(&mono_in);
        let raw_left = self.compute_log_bands(&left_in);
        let raw_right = self.compute_log_bands(&right_in);

        let sm = self.config.smoothing.clamp(0.0, 0.96);
        let dt_s = dt_ms.max(0.0) / 1000.0;

        for i in 0..self.config.num_bins {
            self.levels_mono[i] = ref_lerp(raw_mono[i], self.levels_mono[i], sm);
            self.levels_left[i] = ref_lerp(raw_left[i], self.levels_left[i], sm);
            self.levels_right[i] = ref_lerp(raw_right[i], self.levels_right[i], sm);

            let lvl = self.levels_mono[i];
            if lvl >= self.peak_caps[i] {
                self.peak_caps[i] = lvl;
                self.peak_velocities[i] = 0.0;
                self.peak_hold_timers[i] = self.config.peak_hold_ms;
            } else if self.peak_hold_timers[i] > 0.0 {
                self.peak_hold_timers[i] = (self.peak_hold_timers[i] - dt_ms.max(0.0)).max(0.0);
            } else {
                self.peak_velocities[i] += self.config.gravity * dt_s;
                self.peak_caps[i] = (self.peak_caps[i] - self.peak_velocities[i] * dt_s).max(lvl);
            }
        }
    }
}

fn ref_blend_over(fb: &mut FrameBuffer, x: i32, y: i32, src: LinearRgba) {
    if x < 0 || y < 0 {
        return;
    }
    let ux = x as u32;
    let uy = y as u32;
    if let Some(dst) = fb.get_pixel(ux, uy) {
        let out = blend_pixel(dst, src, BlendMode::Normal, 1.0, MixColorSpace::Linear);
        fb.set_pixel(ux, uy, out);
    }
}

fn ref_fill_rect(fb: &mut FrameBuffer, x: i32, y: i32, w: i32, h: i32, color: LinearRgba) {
    if w <= 0 || h <= 0 || color[3] <= 0.0 {
        return;
    }
    let x0 = x.max(0);
    let y0 = y.max(0);
    let x1 = (x + w).min(fb.width as i32);
    let y1 = (y + h).min(fb.height as i32);
    for py in y0..y1 {
        for px in x0..x1 {
            ref_blend_over(fb, px, py, color);
        }
    }
}

fn ref_fill_rounded_rect(
    fb: &mut FrameBuffer,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    radius: f32,
    color: LinearRgba,
) {
    if w <= 0.0 || h <= 0.0 || color[3] <= 0.0 {
        return;
    }
    let r = radius.clamp(0.0, 0.5 * w.min(h));
    let x0 = (libm::floorf(x) as i32).max(0);
    let y0 = (libm::floorf(y) as i32).max(0);
    let x1 = (libm::ceilf(x + w) as i32).min(fb.width as i32);
    let y1 = (libm::ceilf(y + h) as i32).min(fb.height as i32);
    let cx = x + w * 0.5;
    let cy = y + h * 0.5;
    let hx = w * 0.5 - r;
    let hy = h * 0.5 - r;
    for py in y0..y1 {
        let fy = py as f32 + 0.5;
        let qy = (libm::fabsf(fy - cy) - hy).max(0.0);
        for px in x0..x1 {
            let fx = px as f32 + 0.5;
            let qx = (libm::fabsf(fx - cx) - hx).max(0.0);
            let dist = libm::sqrtf((qx * qx + qy * qy).max(0.0)) - r;
            let cov = ref_clamp01(0.5 - dist);
            if cov > 0.0 {
                let mut c = color;
                c[3] *= cov;
                ref_blend_over(fb, px, py, c);
            }
        }
    }
}

fn ref_fill_circle(fb: &mut FrameBuffer, cx: f32, cy: f32, radius: f32, color: LinearRgba) {
    if radius <= 0.0 || color[3] <= 0.0 {
        return;
    }
    let x0 = (libm::floorf(cx - radius - 1.0) as i32).max(0);
    let y0 = (libm::floorf(cy - radius - 1.0) as i32).max(0);
    let x1 = (libm::ceilf(cx + radius + 1.0) as i32).min(fb.width as i32);
    let y1 = (libm::ceilf(cy + radius + 1.0) as i32).min(fb.height as i32);
    for py in y0..y1 {
        let dy = (py as f32 + 0.5) - cy;
        for px in x0..x1 {
            let dx = (px as f32 + 0.5) - cx;
            let dist = libm::sqrtf((dx * dx + dy * dy).max(0.0)) - radius;
            let cov = ref_clamp01(0.5 - dist);
            if cov > 0.0 {
                let mut c = color;
                c[3] *= cov;
                ref_blend_over(fb, px, py, c);
            }
        }
    }
}

fn ref_draw_line(
    fb: &mut FrameBuffer,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    thickness: f32,
    color: LinearRgba,
) {
    if color[3] <= 0.0 {
        return;
    }
    let half_t = (thickness * 0.5).max(0.5);
    let min_x = (libm::floorf(x0.min(x1) - half_t - 1.0) as i32).max(0);
    let min_y = (libm::floorf(y0.min(y1) - half_t - 1.0) as i32).max(0);
    let max_x = (libm::ceilf(x0.max(x1) + half_t + 1.0) as i32).min(fb.width as i32);
    let max_y = (libm::ceilf(y0.max(y1) + half_t + 1.0) as i32).min(fb.height as i32);
    let vx = x1 - x0;
    let vy = y1 - y0;
    let len2 = vx * vx + vy * vy;
    for py in min_y..max_y {
        let fy = py as f32 + 0.5;
        for px in min_x..max_x {
            let fx = px as f32 + 0.5;
            let dist = if len2 <= 1e-6 {
                let dx = fx - x0;
                let dy = fy - y0;
                libm::sqrtf((dx * dx + dy * dy).max(0.0))
            } else {
                let t = ref_clamp01(((fx - x0) * vx + (fy - y0) * vy) / len2);
                let dx = fx - (x0 + t * vx);
                let dy = fy - (y0 + t * vy);
                libm::sqrtf((dx * dx + dy * dy).max(0.0))
            };
            let cov = ref_clamp01(half_t + 0.5 - dist);
            if cov > 0.0 {
                let mut c = color;
                c[3] *= cov;
                ref_blend_over(fb, px, py, c);
            }
        }
    }
}

fn ref_render_bar_spectrum(analyzer: &SpectrumAnalyzer, cfg: &BarSpectrumConfig) -> FrameBuffer {
    let mut fb = FrameBuffer::filled(cfg.width, cfg.height, cfg.bg_color).unwrap();
    let n = analyzer.levels_mono.len();
    if n == 0 {
        return fb;
    }
    let gap = cfg.bar_gap_px as f32;
    let total_gap = gap * (n.saturating_sub(1)) as f32;
    let bar_w = ((cfg.width as f32 - total_gap) / n as f32).max(1.0);
    let hf = cfg.height as f32;
    for i in 0..n {
        let bx = i as f32 * (bar_w + gap);
        let t_bin = if n > 1 { i as f32 / (n - 1) as f32 } else { 0.0 };
        let col = [
            ref_lerp(cfg.bar_color_low[0], cfg.bar_color_high[0], t_bin),
            ref_lerp(cfg.bar_color_low[1], cfg.bar_color_high[1], t_bin),
            ref_lerp(cfg.bar_color_low[2], cfg.bar_color_high[2], t_bin),
            ref_lerp(cfg.bar_color_low[3], cfg.bar_color_high[3], t_bin),
        ];
        if cfg.stereo_mirror {
            let mid = hf * 0.5;
            let lh = ref_clamp01(analyzer.levels_left[i]) * (mid - 2.0);
            let rh = ref_clamp01(analyzer.levels_right[i]) * (mid - 2.0);
            if lh > 0.5 {
                ref_fill_rounded_rect(&mut fb, bx, mid - lh, bar_w, lh, cfg.corner_radius_px, col);
            }
            if rh > 0.5 {
                ref_fill_rounded_rect(&mut fb, bx, mid, bar_w, rh, cfg.corner_radius_px, col);
            }
            if cfg.show_peak_caps {
                let p = ref_clamp01(analyzer.peak_caps[i]) * (mid - 2.0);
                ref_fill_rect(&mut fb, bx as i32, (mid - p - 2.0) as i32, bar_w.max(1.0) as i32, 2, cfg.peak_cap_color);
                ref_fill_rect(&mut fb, bx as i32, (mid + p) as i32, bar_w.max(1.0) as i32, 2, cfg.peak_cap_color);
            }
        } else {
            let h_bar = ref_clamp01(analyzer.levels_mono[i]) * (hf - 4.0);
            if h_bar > 0.5 {
                ref_fill_rounded_rect(&mut fb, bx, hf - h_bar, bar_w, h_bar, cfg.corner_radius_px, col);
            }
            if cfg.show_peak_caps {
                let py = (hf - ref_clamp01(analyzer.peak_caps[i]) * (hf - 4.0) - 2.0).clamp(0.0, hf - 2.0);
                ref_fill_rect(&mut fb, bx as i32, py as i32, bar_w.max(1.0) as i32, 2, cfg.peak_cap_color);
            }
        }
    }
    fb
}

fn ref_render_circular_spectrum(
    analyzer: &SpectrumAnalyzer,
    cfg: &CircularSpectrumConfig,
) -> FrameBuffer {
    let mut fb = FrameBuffer::filled(cfg.width, cfg.height, cfg.bg_color).unwrap();
    let n = analyzer.levels_mono.len();
    if n == 0 {
        return fb;
    }
    let cx = cfg.width as f32 * 0.5;
    let cy = cfg.height as f32 * 0.5;
    let rot = cfg.rotation_deg * (PI / 180.0);
    for i in 0..n {
        let ang = rot + (2.0 * PI * i as f32) / n as f32;
        let dx = libm::cosf(ang);
        let dy = libm::sinf(ang);
        let r0 = cfg.inner_radius_px.max(2.0);
        let len = ref_clamp01(analyzer.levels_mono[i]) * cfg.max_bar_length_px.max(2.0);
        let r1 = r0 + len.max(1.5);
        ref_draw_line(&mut fb, cx + dx * r0, cy + dy * r0, cx + dx * r1, cy + dy * r1, cfg.bar_thickness_px, cfg.bar_color);
        if cfg.show_peak_caps {
            let rp = r0 + ref_clamp01(analyzer.peak_caps[i]) * cfg.max_bar_length_px.max(2.0) + 2.0;
            ref_fill_circle(&mut fb, cx + dx * rp, cy + dy * rp, (cfg.bar_thickness_px * 0.55).max(1.5), cfg.peak_color);
        }
    }
    fb
}

fn ref_render_goniometer(
    stereo_samples: &[[f32; 2]],
    cfg: &GoniometerConfig,
    prev_frame: Option<&FrameBuffer>,
) -> FrameBuffer {
    let mut fb = if let Some(prev) = prev_frame {
        if prev.width == cfg.width && prev.height == cfg.height {
            let mut decayed = prev.clone();
            let d = ref_clamp01(cfg.persistence_decay);
            for dst in &mut decayed.pixels {
                dst[0] = ref_lerp(cfg.bg_color[0], dst[0], d);
                dst[1] = ref_lerp(cfg.bg_color[1], dst[1], d);
                dst[2] = ref_lerp(cfg.bg_color[2], dst[2], d);
            }
            decayed
        } else {
            FrameBuffer::filled(cfg.width, cfg.height, cfg.bg_color).unwrap()
        }
    } else {
        FrameBuffer::filled(cfg.width, cfg.height, cfg.bg_color).unwrap()
    };

    let cx = cfg.width as f32 * 0.5;
    let cy = cfg.height as f32 * 0.5;
    let rad = (cfg.width.min(cfg.height) as f32) * 0.42;

    if cfg.show_reticle {
        ref_draw_line(&mut fb, cx - rad, cy, cx + rad, cy, 1.0, cfg.reticle_color);
        ref_draw_line(&mut fb, cx, cy - rad, cx, cy + rad, 1.0, cfg.reticle_color);
        let d = rad * FRAC_1_SQRT_2;
        ref_draw_line(&mut fb, cx - d, cy - d, cx + d, cy + d, 1.0, cfg.reticle_color);
        ref_draw_line(&mut fb, cx + d, cy - d, cx - d, cy + d, 1.0, cfg.reticle_color);
    }

    let project = |l: f32, r: f32| -> (f32, f32) {
        let sx = ((r - l) * FRAC_1_SQRT_2).clamp(-1.0, 1.0);
        let sy = ((l + r) * FRAC_1_SQRT_2).clamp(-1.0, 1.0);
        (cx + sx * rad, cy - sy * rad)
    };

    if stereo_samples.len() == 1 {
        let (px, py) = project(stereo_samples[0][0], stereo_samples[0][1]);
        ref_fill_circle(&mut fb, px, py, cfg.trace_thickness_px, cfg.trace_color);
    } else if stereo_samples.len() >= 2 {
        let (mut prev_x, mut prev_y) = project(stereo_samples[0][0], stereo_samples[0][1]);
        for &[l, r] in &stereo_samples[1..] {
            let (nx, ny) = project(l, r);
            ref_draw_line(&mut fb, prev_x, prev_y, nx, ny, cfg.trace_thickness_px, cfg.trace_color);
            prev_x = nx;
            prev_y = ny;
        }
    }
    fb
}

fn gen_stereo_signal(n: usize, sr: f32, seed: u64) -> Vec<[f32; 2]> {
    let mut state = seed;
    let mut next_f = || -> f32 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state & 0xFFFF) as f32 / 32768.0) - 1.0
    };
    (0..n)
        .map(|i| {
            let t = i as f32 / sr;
            let l = 0.45 * libm::sinf(2.0 * PI * 110.0 * t)
                + 0.30 * libm::sinf(2.0 * PI * 987.0 * t + 0.4)
                + 0.15 * libm::sinf(2.0 * PI * 6400.0 * t)
                + 0.05 * next_f();
            let r = 0.40 * libm::sinf(2.0 * PI * 240.0 * t + 1.1)
                + 0.32 * libm::sinf(2.0 * PI * 3200.0 * t)
                + 0.18 * libm::sinf(2.0 * PI * 11500.0 * t + 0.8)
                + 0.05 * next_f();
            [l, r]
        })
        .collect()
}

fn max_slice_err(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn max_fb_err(a: &FrameBuffer, b: &FrameBuffer) -> f32 {
    assert_eq!(a.width, b.width);
    assert_eq!(a.height, b.height);
    a.pixels
        .iter()
        .zip(b.pixels.iter())
        .flat_map(|(pa, pb)| (0..4).map(move |c| (pa[c] - pb[c]).abs()))
        .fold(0.0_f32, f32::max)
}

// =========================================================================
// Parity tests
// =========================================================================

#[test]
fn test_parity_multi_config_and_multi_frame_against_reference() {
    let configs = [
        SpectrumConfig {
            sample_rate_hz: 48_000,
            fft_size: 512,
            num_bins: 24,
            smoothing: 0.45,
            ..Default::default()
        },
        SpectrumConfig {
            sample_rate_hz: 48_000,
            fft_size: 1024,
            num_bins: 32,
            smoothing: 0.5,
            ..Default::default()
        },
        SpectrumConfig {
            sample_rate_hz: 44_100,
            fft_size: 1024,
            num_bins: 64,
            smoothing: 0.3,
            ..Default::default()
        },
        SpectrumConfig {
            sample_rate_hz: 96_000,
            fft_size: 2048,
            num_bins: 48,
            min_freq_hz: 40.0,
            max_freq_hz: 20_000.0,
            smoothing: 0.6,
            ..Default::default()
        },
    ];

    for (idx, &cfg) in configs.iter().enumerate() {
        let mut dut = SpectrumAnalyzer::new(cfg);
        let mut reference = RefAnalyzer::new(cfg);
        let sig1 = gen_stereo_signal(cfg.fft_size + 137, cfg.sample_rate_hz as f32, 0x1234_5678 + idx as u64);
        let sig2 = gen_stereo_signal(cfg.fft_size / 2 + 13, cfg.sample_rate_hz as f32, 0x9988_7766 + idx as u64);
        let silence = vec![[0.0_f32; 2]; cfg.fft_size];

        for (step, frame) in [sig1.as_slice(), sig2.as_slice(), silence.as_slice(), silence.as_slice()]
            .into_iter()
            .enumerate()
        {
            dut.analyze(frame, 16.6667);
            reference.analyze(frame, 16.6667);

            let e_m = max_slice_err(&dut.levels_mono, &reference.levels_mono);
            let e_l = max_slice_err(&dut.levels_left, &reference.levels_left);
            let e_r = max_slice_err(&dut.levels_right, &reference.levels_right);
            let e_p = max_slice_err(&dut.peak_caps, &reference.peak_caps);
            assert!(
                e_m <= 1e-4 && e_l <= 1e-4 && e_r <= 1e-4 && e_p <= 1e-4,
                "cfg {idx} step {step}: e_m={e_m}, e_l={e_l}, e_r={e_r}, e_p={e_p}"
            );
        }
    }
}

#[test]
fn test_stereo_l_r_m_separation_and_phase_cancellation() {
    let cfg = SpectrumConfig {
        sample_rate_hz: 48_000,
        fft_size: 1024,
        num_bins: 32,
        smoothing: 0.0,
        ..Default::default()
    };

    // 1. Pure Left tone (1200 Hz)
    let left_only: Vec<[f32; 2]> = (0..1024)
        .map(|i| {
            let l = 0.8 * libm::sinf(2.0 * PI * 1200.0 * i as f32 / 48_000.0);
            [l, 0.0]
        })
        .collect();
    let mut a = SpectrumAnalyzer::new(cfg);
    a.analyze(&left_only, 16.0);
    let max_l = a.levels_left.iter().copied().fold(0.0_f32, f32::max);
    let max_r = a.levels_right.iter().copied().fold(0.0_f32, f32::max);
    let max_m = a.levels_mono.iter().copied().fold(0.0_f32, f32::max);
    assert!(max_l > 0.85, "max_l={max_l}");
    assert!(max_r < 1e-4, "left leaked to right: max_r={max_r}");
    assert!(max_m < max_l && max_m > 0.7, "mono should be ~6dB below L: max_m={max_m}");

    // 2. Pure Right tone (4800 Hz)
    let right_only: Vec<[f32; 2]> = (0..1024)
        .map(|i| {
            let r = 0.8 * libm::sinf(2.0 * PI * 4800.0 * i as f32 / 48_000.0);
            [0.0, r]
        })
        .collect();
    a.analyze(&right_only, 16.0);
    let max_l = a.levels_left.iter().copied().fold(0.0_f32, f32::max);
    let max_r = a.levels_right.iter().copied().fold(0.0_f32, f32::max);
    assert!(max_r > 0.85, "max_r={max_r}");
    assert!(max_l < 1e-4, "right leaked to left: max_l={max_l}");

    // 3. Anti-phase L = -R -> L & R equal, Mono cancels completely!
    let anti_phase: Vec<[f32; 2]> = (0..1024)
        .map(|i| {
            let s = 0.75 * libm::sinf(2.0 * PI * 2000.0 * i as f32 / 48_000.0);
            [s, -s]
        })
        .collect();
    a.analyze(&anti_phase, 16.0);
    let max_l = a.levels_left.iter().copied().fold(0.0_f32, f32::max);
    let max_r = a.levels_right.iter().copied().fold(0.0_f32, f32::max);
    let max_m = a.levels_mono.iter().copied().fold(0.0_f32, f32::max);
    assert!((max_l - max_r).abs() < 1e-4, "max_l={max_l}, max_r={max_r}");
    assert!(max_m < 1e-4, "anti-phase mono did not cancel: max_m={max_m}");
}

#[test]
fn test_render_pixel_parity_against_reference() {
    let mut a = SpectrumAnalyzer::new(SpectrumConfig {
        fft_size: 1024,
        num_bins: 32,
        smoothing: 0.0,
        ..Default::default()
    });
    let sig = gen_stereo_signal(1024, 48_000.0, 42);
    a.analyze(&sig, 16.0);

    for stereo_mirror in [false, true] {
        let bar_cfg = BarSpectrumConfig {
            width: 320,
            height: 120,
            stereo_mirror,
            ..Default::default()
        };
        let dut_fb = render_bar_spectrum(&a, &bar_cfg).unwrap();
        let ref_fb = ref_render_bar_spectrum(&a, &bar_cfg);
        let err = max_fb_err(&dut_fb, &ref_fb);
        assert!(err <= 1e-5, "bar stereo_mirror={stereo_mirror} err={err}");
    }

    for rot in [-90.0_f32, 0.0, 33.5] {
        let circ_cfg = CircularSpectrumConfig {
            width: 200,
            height: 200,
            rotation_deg: rot,
            ..Default::default()
        };
        let dut_fb = render_circular_spectrum(&a, &circ_cfg).unwrap();
        let ref_fb = ref_render_circular_spectrum(&a, &circ_cfg);
        let err = max_fb_err(&dut_fb, &ref_fb);
        assert!(err <= 1e-4, "circular rot={rot} err={err}");
    }

    let g_cfg = GoniometerConfig::default();
    let g_dut_0 = render_goniometer(&sig[..128], &g_cfg, None).unwrap();
    let g_ref_0 = ref_render_goniometer(&sig[..128], &g_cfg, None);
    let err_g0 = max_fb_err(&g_dut_0, &g_ref_0);
    assert!(err_g0 <= 1e-5, "goniometer fresh err={err_g0}");

    let g_dut_1 = render_goniometer(&sig[128..256], &g_cfg, Some(&g_dut_0)).unwrap();
    let g_ref_1 = ref_render_goniometer(&sig[128..256], &g_cfg, Some(&g_ref_0));
    let err_g1 = max_fb_err(&g_dut_1, &g_ref_1);
    assert!(err_g1 <= 1e-4, "goniometer persist err={err_g1}");
}

#[test]
fn test_config_mutation_rebuilds_cached_bounds_and_fft_plan() {
    let mut dut = SpectrumAnalyzer::new(SpectrumConfig {
        sample_rate_hz: 48_000,
        fft_size: 512,
        num_bins: 16,
        smoothing: 0.0,
        ..Default::default()
    });
    let sig = gen_stereo_signal(2048, 44_100.0, 77);
    dut.analyze(&sig[..512], 16.0);

    // Mutate config directly (different sample rate, FFT size, band count).
    dut.config.sample_rate_hz = 44_100;
    dut.config.fft_size = 2048;
    dut.config.num_bins = 40;
    dut.analyze(&sig, 16.0);

    let mut fresh = SpectrumAnalyzer::new(dut.config);
    fresh.analyze(&sig, 16.0);

    assert_eq!(dut.levels_mono.len(), 40);
    assert!(max_slice_err(&dut.levels_mono, &fresh.levels_mono) <= 1e-5);
    assert!(max_slice_err(&dut.levels_left, &fresh.levels_left) <= 1e-5);
    assert!(max_slice_err(&dut.levels_right, &fresh.levels_right) <= 1e-5);
}

#[test]
fn test_edge_cases_zero_nan_inf_non_pow2_zero_bands_zero_sr() {
    // 1. 0 samples
    let mut a = SpectrumAnalyzer::new(SpectrumConfig::default());
    a.analyze(&[], 16.0);
    assert!(a.levels_mono.iter().all(|v| v.is_finite() && *v == 0.0));

    // 2. NaN / +Inf / -Inf audio samples
    let bad = vec![
        [f32::NAN, 0.5],
        [f32::INFINITY, f32::NEG_INFINITY],
        [0.25, f32::NAN],
        [f32::NEG_INFINITY, 0.1],
    ];
    a.analyze(&bad, 16.0);
    assert!(a.levels_mono.iter().all(|v| v.is_finite()));
    assert!(a.levels_left.iter().all(|v| v.is_finite()));
    assert!(a.levels_right.iter().all(|v| v.is_finite()));
    assert!(a.peak_caps.iter().all(|v| v.is_finite()));
    assert!(compute_stereo_correlation(&bad).is_finite());
    let g_bad = render_goniometer(&bad, &GoniometerConfig::default(), None).unwrap();
    assert!(g_bad.pixels.iter().flatten().all(|v| v.is_finite()));

    // 3. Non-power-of-two config (via new and via direct mutation) + direct fft_radix2
    let mut np2 = SpectrumAnalyzer::new(SpectrumConfig {
        fft_size: 1000,
        num_bins: 12,
        ..Default::default()
    });
    assert!(np2.config.fft_size.is_power_of_two());
    np2.config.fft_size = 777;
    let tone = gen_stereo_signal(1024, 48_000.0, 9);
    np2.analyze(&tone, 16.0);
    assert!(np2.levels_mono.iter().all(|v| v.is_finite()));
    let mut re3 = [1.0_f32, 2.0, 3.0];
    let mut im3 = [0.0_f32, 0.0, 0.0];
    fft_radix2(&mut re3, &mut im3, false);
    assert_eq!(re3, [1.0, 2.0, 3.0]);

    // 4. 0 bands (mutated) and 0 bands passed to new()
    let mut z_bands_new = SpectrumAnalyzer::new(SpectrumConfig {
        num_bins: 0,
        ..Default::default()
    });
    z_bands_new.analyze(&tone, 16.0);
    assert!(z_bands_new.levels_mono.iter().all(|v| v.is_finite()));

    let mut z_bands = SpectrumAnalyzer::new(SpectrumConfig::default());
    z_bands.config.num_bins = 0;
    z_bands.analyze(&tone, 16.0);
    assert!(z_bands.levels_mono.is_empty());
    assert!(z_bands.bin_center_freq_hz(0).is_finite());
    let _ = render_bar_spectrum(&z_bands, &BarSpectrumConfig::default()).unwrap();
    let _ = render_circular_spectrum(&z_bands, &CircularSpectrumConfig::default()).unwrap();

    // 5. sample_rate == 0 (mutated) and NaN config fields
    let mut z_sr = SpectrumAnalyzer::new(SpectrumConfig {
        sample_rate_hz: 0,
        ..Default::default()
    });
    z_sr.analyze(&tone, 16.0);
    assert!(z_sr.levels_mono.iter().all(|v| v.is_finite()));
    z_sr.config.sample_rate_hz = 0;
    z_sr.analyze(&tone, 16.0);
    assert!(z_sr.levels_mono.iter().all(|v| v.is_finite()));
    assert!(z_sr.bin_center_freq_hz(0).is_finite());

    z_sr.config.sample_rate_hz = 48_000;
    z_sr.config.min_freq_hz = f32::NAN;
    z_sr.config.max_freq_hz = f32::INFINITY;
    z_sr.config.min_db = f32::NAN;
    z_sr.config.max_db = f32::NEG_INFINITY;
    z_sr.analyze(&tone, f32::NAN);
    assert!(z_sr.levels_mono.iter().all(|v| v.is_finite()));
    assert!(z_sr.bin_center_freq_hz(0).is_finite());
}

#[test]
fn test_render_tiny_canvases_extreme_configs_and_sub_half_px_circle() {
    let mut a = SpectrumAnalyzer::new(SpectrumConfig {
        fft_size: 256,
        num_bins: 16,
        smoothing: 0.0,
        ..Default::default()
    });
    let sig = gen_stereo_signal(256, 48_000.0, 555);
    a.analyze(&sig, 16.0);

    // 1. Tiny canvases (1x1, 64x1, 1x64) across all renderers and option combinations.
    for (w, h) in [(1, 1), (64, 1), (1, 64)] {
        for stereo_mirror in [false, true] {
            for show_peak_caps in [false, true] {
                let fb = render_bar_spectrum(
                    &a,
                    &BarSpectrumConfig {
                        width: w,
                        height: h,
                        stereo_mirror,
                        show_peak_caps,
                        ..Default::default()
                    },
                )
                .unwrap();
                assert_eq!((fb.width, fb.height), (w, h));
                assert!(fb.pixels.iter().flatten().all(|v| v.is_finite()));
            }
        }
        for show_peak_caps in [false, true] {
            let fb = render_circular_spectrum(
                &a,
                &CircularSpectrumConfig {
                    width: w,
                    height: h,
                    show_peak_caps,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!((fb.width, fb.height), (w, h));
            assert!(fb.pixels.iter().flatten().all(|v| v.is_finite()));
        }
        let g = render_goniometer(
            &sig[..16],
            &GoniometerConfig {
                width: w,
                height: h,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        assert_eq!((g.width, g.height), (w, h));
        assert!(g.pixels.iter().flatten().all(|v| v.is_finite()));
    }

    // 2. Extreme values: huge bar_gap_px, Inf radius/thickness, NaN corner_radius_px.
    let bar_extreme = render_bar_spectrum(
        &a,
        &BarSpectrumConfig {
            width: 128,
            height: 64,
            bar_gap_px: u32::MAX,
            corner_radius_px: f32::NAN,
            stereo_mirror: false,
            show_peak_caps: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(bar_extreme.pixels.iter().flatten().all(|v| v.is_finite()));
    // With NaN corner_radius_px sanitized to 0.0, bar 0 should still render (not dropped!).
    assert!(bar_extreme.get_pixel(0, 32).unwrap()[1] > 0.1 || bar_extreme.get_pixel(0, 62).unwrap()[1] > 0.1);

    let bar_huge_gap_mirror = render_bar_spectrum(
        &a,
        &BarSpectrumConfig {
            width: 128,
            height: 64,
            bar_gap_px: u32::MAX / 2,
            corner_radius_px: f32::INFINITY,
            stereo_mirror: true,
            show_peak_caps: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(bar_huge_gap_mirror.pixels.iter().flatten().all(|v| v.is_finite()));

    let circ_inf = render_circular_spectrum(
        &a,
        &CircularSpectrumConfig {
            width: 64,
            height: 64,
            inner_radius_px: f32::INFINITY,
            max_bar_length_px: f32::MAX,
            bar_thickness_px: f32::INFINITY,
            rotation_deg: f32::NAN,
            show_peak_caps: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(circ_inf.pixels.iter().flatten().all(|v| v.is_finite()));

    let g_inf = render_goniometer(
        &[[0.0, 0.0], [0.5, -0.5]],
        &GoniometerConfig {
            width: 64,
            height: 64,
            trace_thickness_px: f32::INFINITY,
            show_reticle: true,
            ..Default::default()
        },
        None,
    )
    .unwrap();
    assert!(g_inf.pixels.iter().flatten().all(|v| v.is_finite()));

    let g_single_inf = render_goniometer(
        &[[0.0, 0.0]],
        &GoniometerConfig {
            width: 64,
            height: 64,
            trace_thickness_px: f32::INFINITY,
            show_reticle: false,
            ..Default::default()
        },
        None,
    )
    .unwrap();
    assert!(g_single_inf.pixels.iter().flatten().all(|v| v.is_finite()));

    // 3. Sub-0.5px circle parity (radius = 0.25 at exact pixel center 16.5, 16.5 on 33x33).
    let sub_cfg = GoniometerConfig {
        width: 33,
        height: 33,
        trace_thickness_px: 0.25,
        show_reticle: false,
        ..Default::default()
    };
    let sub_dut = render_goniometer(&[[0.0, 0.0]], &sub_cfg, None).unwrap();
    let sub_ref = ref_render_goniometer(&[[0.0, 0.0]], &sub_cfg, None);
    let err_sub = max_fb_err(&sub_dut, &sub_ref);
    assert!(err_sub <= 1e-6, "sub-0.5px circle parity err={err_sub}");
}

#[test]
fn test_steady_state_analyze_zero_alloc() {
    let mut a = SpectrumAnalyzer::new(SpectrumConfig {
        sample_rate_hz: 48_000,
        fft_size: 1024,
        num_bins: 64,
        ..Default::default()
    });
    let sig = gen_stereo_signal(1024, 48_000.0, 101);
    // Warmup frame
    a.analyze(&sig, 16.6667);

    let (allocs, bytes) = measure_allocs(|| {
        for _ in 0..8 {
            a.analyze(black_box(&sig), 16.6667);
        }
    });
    assert_eq!(
        allocs, 0,
        "steady-state analyze allocated {allocs} times ({bytes} bytes) across 8 frames"
    );
}

// =========================================================================
// Release micro-benchmark (BEFORE / AFTER)
// =========================================================================

fn median_ns_per_iter<F: FnMut()>(iters: usize, trials: usize, mut f: F) -> f64 {
    for _ in 0..(iters / 5).max(2) {
        f();
    }
    let mut samples = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        for _ in 0..iters {
            f();
        }
        let dt: Duration = t0.elapsed();
        samples.push(dt.as_nanos() as f64 / iters as f64);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples[samples.len() / 2]
}

#[test]
fn bench_spectralizer_release() {
    let is_release = !cfg!(debug_assertions);
    let trials = if is_release { 9 } else { 3 };
    let iters_analyze = if is_release { 400 } else { 15 };
    let iters_render = if is_release { 80 } else { 6 };

    let sig512 = gen_stereo_signal(512, 48_000.0, 1);
    let sig1024 = gen_stereo_signal(1024, 48_000.0, 2);
    let sig2048 = gen_stereo_signal(2048, 48_000.0, 3);

    for (fft_size, num_bins, sig) in [
        (512usize, 32usize, &sig512),
        (1024, 32, &sig1024),
        (1024, 64, &sig1024),
        (2048, 32, &sig2048),
    ] {
        let mut a = SpectrumAnalyzer::new(SpectrumConfig {
            sample_rate_hz: 48_000,
            fft_size,
            num_bins,
            ..Default::default()
        });
        a.analyze(sig, 16.6667);
        let (allocs, bytes) = measure_allocs(|| {
            a.analyze(black_box(sig), 16.6667);
        });
        let ns = median_ns_per_iter(iters_analyze, trials, || {
            a.analyze(black_box(sig), 16.6667);
            black_box(a.levels_mono[0]);
        });
        println!(
            "BENCH analyze fft={fft_size} bins={num_bins}: {:.2} us/frame ({:.1}x 60fps_budget) allocs={allocs} bytes={bytes}",
            ns / 1000.0,
            (16_666_667.0 / ns),
        );
    }

    let mut a = SpectrumAnalyzer::new(SpectrumConfig {
        sample_rate_hz: 48_000,
        fft_size: 1024,
        num_bins: 32,
        ..Default::default()
    });
    a.analyze(&sig1024, 16.6667);

    let bar_cfg = BarSpectrumConfig::default();
    let bar_mirror_cfg = BarSpectrumConfig {
        stereo_mirror: true,
        ..Default::default()
    };
    let circ_cfg = CircularSpectrumConfig::default();
    let gonio_cfg = GoniometerConfig::default();
    let prev_gonio = render_goniometer(&sig1024[..256], &gonio_cfg, None).unwrap();

    let ns_bar = median_ns_per_iter(iters_render, trials, || {
        black_box(render_bar_spectrum(black_box(&a), black_box(&bar_cfg)).unwrap());
    });
    let ns_bar_mirror = median_ns_per_iter(iters_render, trials, || {
        black_box(render_bar_spectrum(black_box(&a), black_box(&bar_mirror_cfg)).unwrap());
    });
    let ns_circ = median_ns_per_iter(iters_render, trials, || {
        black_box(render_circular_spectrum(black_box(&a), black_box(&circ_cfg)).unwrap());
    });
    let ns_gonio = median_ns_per_iter(iters_render, trials, || {
        black_box(
            render_goniometer(
                black_box(&sig1024[..256]),
                black_box(&gonio_cfg),
                Some(&prev_gonio),
            )
            .unwrap(),
        );
    });
    let ns_full_frame = median_ns_per_iter(iters_render, trials, || {
        a.analyze(black_box(&sig1024), 16.6667);
        black_box(render_bar_spectrum(black_box(&a), black_box(&bar_cfg)).unwrap());
        black_box(render_circular_spectrum(black_box(&a), black_box(&circ_cfg)).unwrap());
        black_box(
            render_goniometer(
                black_box(&sig1024[..256]),
                black_box(&gonio_cfg),
                Some(&prev_gonio),
            )
            .unwrap(),
        );
        black_box(compute_stereo_correlation(black_box(&sig1024)));
    });

    println!("BENCH render_bar_640x200_32: {:.2} us/frame", ns_bar / 1000.0);
    println!("BENCH render_bar_mirror_640x200_32: {:.2} us/frame", ns_bar_mirror / 1000.0);
    println!("BENCH render_circular_320x320_32: {:.2} us/frame", ns_circ / 1000.0);
    println!("BENCH render_goniometer_256x256_256: {:.2} us/frame", ns_gonio / 1000.0);
    println!(
        "BENCH full_60fps_frame (analyze1024+bars+circ+gonio+corr): {:.2} us/frame ({:.1}x 60fps_budget)",
        ns_full_frame / 1000.0,
        16_666_667.0 / ns_full_frame,
    );
    let _ = FRAC_1_SQRT_2;
}
