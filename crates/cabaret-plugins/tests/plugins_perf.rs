// SPDX-License-Identifier: GPL-3.0-only
//! Parity, edge-case, and `--release` `black_box` micro-benchmark suite for
//! `cabaret_plugins::{spectralizer, shader_filter}` and the internal `util` raster/blend helpers.

use core::f32::consts::PI;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::{Duration, Instant};

use cabaret_core::compositor::{sample_linear, FrameBuffer, LinearRgba, Scaler};
use cabaret_plugins::shader_filter::{
    apply_shader_preset, eval_shader_program, ShaderExpr, ShaderPreset, ShaderProgram,
    ShaderUniforms,
};
use cabaret_plugins::spectralizer::{
    fft_radix2, render_bar_spectrum, render_circular_spectrum, render_goniometer,
    BarSpectrumConfig, CircularSpectrumConfig, GoniometerConfig, SpectrumAnalyzer, SpectrumConfig,
};

// =========================================================================
// Reference oracles copied verbatim from origin/master before optimization
// =========================================================================

#[inline]
fn ref_clamp01(x: f32) -> f32 {
    if x.is_nan() {
        0.0
    } else {
        x.clamp(0.0, 1.0)
    }
}

#[inline]
fn ref_lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn ref_fract(x: f32) -> f32 {
    x - libm::floorf(x)
}

#[inline]
fn ref_smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let span = edge1 - edge0;
    if libm::fabsf(span) < 1e-7 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ref_clamp01((x - edge0) / span);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn ref_rec709_luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

#[inline]
fn ref_hash2d(x: i32, y: i32) -> f32 {
    let mut h = (x as u32).wrapping_mul(374_761_393) ^ (y as u32).wrapping_mul(668_265_263);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    (h & 0x00FF_FFFF) as f32 / 16_777_215.0
}

#[inline]
fn ref_deg_to_rad(deg: f32) -> f32 {
    deg * (PI / 180.0)
}

#[inline]
fn ref_sqrtf(x: f32) -> f32 {
    libm::sqrtf(x.max(0.0))
}

/// Verbatim `origin/master` radix-2 `fft_radix2`.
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

    for (rc, ic) in re[..n].chunks_exact_mut(2).zip(im[..n].chunks_exact_mut(2)) {
        let tr = rc[1];
        let ti = ic[1];
        rc[1] = rc[0] - tr;
        ic[1] = ic[0] - ti;
        rc[0] += tr;
        ic[0] += ti;
    }

    if n >= 4 {
        let sign4 = if inverse { 1.0_f32 } else { -1.0_f32 };
        for (rc, ic) in re[..n].chunks_exact_mut(4).zip(im[..n].chunks_exact_mut(4)) {
            let tr0 = rc[2];
            let ti0 = ic[2];
            rc[2] = rc[0] - tr0;
            ic[2] = ic[0] - ti0;
            rc[0] += tr0;
            ic[0] += ti0;

            let tr1 = -sign4 * ic[3];
            let ti1 = sign4 * rc[3];
            rc[3] = rc[1] - tr1;
            ic[3] = ic[1] - ti1;
            rc[1] += tr1;
            ic[1] += ti1;
        }
    }

    let sign = if inverse { 1.0_f64 } else { -1.0_f64 };
    let mut len = 8_usize;
    while len <= n {
        let ang = sign * 2.0_f64 * core::f64::consts::PI / len as f64;
        let wlen_r = libm::cos(ang) as f32;
        let wlen_i = libm::sin(ang) as f32;
        let half = len >> 1;

        for (rc, ic) in re[..n].chunks_exact_mut(len).zip(im[..n].chunks_exact_mut(len)) {
            let (re0, re1) = rc.split_at_mut(half);
            let (im0, im1) = ic.split_at_mut(half);
            let mut wr = 1.0_f32;
            let mut wi = 0.0_f32;
            for k in 0..half {
                let o_re = re1[k];
                let o_im = im1[k];
                let tr = o_re * wr - o_im * wi;
                let ti = o_re * wi + o_im * wr;
                let e_re = re0[k];
                let e_im = im0[k];
                re1[k] = e_re - tr;
                im1[k] = e_im - ti;
                re0[k] = e_re + tr;
                im0[k] = e_im + ti;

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

/// Verbatim `origin/master` `sample_uv_bilinear`.
#[inline]
fn ref_sample_uv_bilinear(fb: &FrameBuffer, u: f32, v: f32) -> LinearRgba {
    sample_linear(
        fb,
        ref_clamp01(u) * fb.width as f32,
        ref_clamp01(v) * fb.height as f32,
        1.0,
        1.0,
        Scaler::Bilinear,
    )
}

#[inline]
fn ref_thermal_ramp(t: f32) -> [f32; 3] {
    let t = ref_clamp01(t);
    if t < 0.25 {
        let k = t / 0.25;
        [
            ref_lerp(0.02, 0.15, k),
            ref_lerp(0.02, 0.02, k),
            ref_lerp(0.15, 0.65, k),
        ]
    } else if t < 0.5 {
        let k = (t - 0.25) / 0.25;
        [
            ref_lerp(0.15, 0.82, k),
            ref_lerp(0.02, 0.08, k),
            ref_lerp(0.65, 0.18, k),
        ]
    } else if t < 0.75 {
        let k = (t - 0.5) / 0.25;
        [
            ref_lerp(0.82, 0.98, k),
            ref_lerp(0.08, 0.65, k),
            ref_lerp(0.18, 0.02, k),
        ]
    } else {
        let k = (t - 0.75) / 0.25;
        [
            ref_lerp(0.98, 1.0, k),
            ref_lerp(0.65, 1.0, k),
            ref_lerp(0.02, 0.85, k),
        ]
    }
}

/// Verbatim `origin/master` `apply_shader_preset`.
fn ref_apply_shader_preset(
    input: &FrameBuffer,
    preset: &ShaderPreset,
    time_s: f32,
    audio_rms: f32,
) -> FrameBuffer {
    let w = input.width;
    let h = input.height;
    let mut out = FrameBuffer::new(w, h).unwrap();
    let wf = w as f32;
    let hf = h as f32;
    let audio_boost = 1.0 + ref_clamp01(audio_rms) * 0.5;

    match *preset {
        ShaderPreset::CrtScanline {
            scanline_density,
            scanline_intensity,
            curvature,
            phosphor_mask,
        } => {
            let curv = curvature.max(0.0);
            let intens = ref_clamp01(scanline_intensity);
            let mask_amt = ref_clamp01(phosphor_mask);
            let dens = scanline_density.max(8.0);
            for y in 0..h {
                let v = (y as f32 + 0.5) / hf;
                for x in 0..w {
                    let u = (x as f32 + 0.5) / wf;
                    let cu = u * 2.0 - 1.0;
                    let cv = v * 2.0 - 1.0;
                    let r2 = cu * cu + cv * cv;
                    let wu = (cu * (1.0 + curv * r2)) * 0.5 + 0.5;
                    let wv = (cv * (1.0 + curv * r2)) * 0.5 + 0.5;
                    if wu < 0.0 || wu > 1.0 || wv < 0.0 || wv > 1.0 {
                        out.set_pixel(x, y, [0.0, 0.0, 0.0, 1.0]);
                        continue;
                    }
                    let mut p = ref_sample_uv_bilinear(input, wu, wv);
                    let scan = 0.5 + 0.5 * libm::sinf(wv * dens * PI * 2.0);
                    let scan_mul = 1.0 - intens * (1.0 - scan);
                    let triad = x % 3;
                    let m = [
                        if triad == 0 {
                            1.0 + mask_amt
                        } else {
                            1.0 - mask_amt * 0.5
                        },
                        if triad == 1 {
                            1.0 + mask_amt
                        } else {
                            1.0 - mask_amt * 0.5
                        },
                        if triad == 2 {
                            1.0 + mask_amt
                        } else {
                            1.0 - mask_amt * 0.5
                        },
                    ];
                    p[0] = (p[0] * scan_mul * m[0]).max(0.0);
                    p[1] = (p[1] * scan_mul * m[1]).max(0.0);
                    p[2] = (p[2] * scan_mul * m[2]).max(0.0);
                    out.set_pixel(x, y, p);
                }
            }
        }
        ShaderPreset::ChromaticAberration { offset_px, radial } => {
            let off = offset_px * audio_boost;
            for y in 0..h {
                let v = (y as f32 + 0.5) / hf;
                for x in 0..w {
                    let u = (x as f32 + 0.5) / wf;
                    let (du, dv) = if radial {
                        ((u - 0.5) * 2.0 * (off / wf), (v - 0.5) * 2.0 * (off / hf))
                    } else {
                        (off / wf, 0.0)
                    };
                    let pr = ref_sample_uv_bilinear(input, u + du, v + dv);
                    let pg = ref_sample_uv_bilinear(input, u, v);
                    let pb = ref_sample_uv_bilinear(input, u - du, v - dv);
                    out.set_pixel(x, y, [pr[0], pg[1], pb[2], pg[3]]);
                }
            }
        }
        ShaderPreset::GlitchBlock {
            block_size_px,
            intensity,
            seed,
        } => {
            let bs = block_size_px.max(2.0);
            let t_tick = libm::floorf(time_s * 12.0) as i32;
            let intens = ref_clamp01(intensity) * audio_boost;
            for y in 0..h {
                let v = (y as f32 + 0.5) / hf;
                let by = libm::floorf(y as f32 / bs) as i32;
                for x in 0..w {
                    let u = (x as f32 + 0.5) / wf;
                    let bx = libm::floorf(x as f32 / bs) as i32;
                    let hval = ref_hash2d(bx ^ seed as i32, by.wrapping_add(t_tick * 31));
                    let active = hval > (1.0 - intens * 0.45);
                    if active {
                        let shift_u = (ref_hash2d(by + t_tick, seed as i32) - 0.5) * 0.18 * intens;
                        let pr = ref_sample_uv_bilinear(input, ref_fract(u + shift_u + 0.015), v);
                        let pg = ref_sample_uv_bilinear(input, ref_fract(u + shift_u), v);
                        let pb = ref_sample_uv_bilinear(input, ref_fract(u + shift_u - 0.015), v);
                        out.set_pixel(x, y, [pr[0], pg[1], pb[2], pg[3]]);
                    } else {
                        out.set_pixel(x, y, input.get_pixel(x, y).unwrap_or([0.0; 4]));
                    }
                }
            }
        }
        ShaderPreset::Halftone {
            cell_size_px,
            angle_deg,
            contrast,
        } => {
            let cell = cell_size_px.max(2.0);
            let rad = ref_deg_to_rad(angle_deg);
            let c = libm::cosf(rad);
            let s = libm::sinf(rad);
            let cont = contrast.max(0.2);
            for y in 0..h {
                for x in 0..w {
                    let px = input.get_pixel(x, y).unwrap_or([0.0; 4]);
                    let rx = (x as f32) * c - (y as f32) * s;
                    let ry = (x as f32) * s + (y as f32) * c;
                    let gx = ref_fract(rx / cell) - 0.5;
                    let gy = ref_fract(ry / cell) - 0.5;
                    let dist = ref_sqrtf(gx * gx + gy * gy) * 1.414_213_5;
                    let luma = ref_clamp01((ref_rec709_luma([px[0], px[1], px[2]]) - 0.5) * cont + 0.5);
                    let dot_r = ref_sqrtf(luma);
                    let mask = ref_smoothstep(dot_r - 0.08, dot_r + 0.08, dist);
                    let k = 1.0 - mask;
                    out.set_pixel(x, y, [px[0] * k, px[1] * k, px[2] * k, px[3]]);
                }
            }
        }
        ShaderPreset::FrostedGlass { radius_px, jitter } => {
            let rad = radius_px.max(0.5);
            let jit = ref_clamp01(jitter);
            let offsets = [
                [-0.7, -0.7],
                [0.7, -0.7],
                [-0.7, 0.7],
                [0.7, 0.7],
                [0.0, 0.0],
            ];
            for y in 0..h {
                for x in 0..w {
                    let n1 = ref_hash2d(x as i32, y as i32) - 0.5;
                    let n2 =
                        ref_hash2d((x as i32).wrapping_add(19), (y as i32).wrapping_add(73)) - 0.5;
                    let mut acc = [0.0_f32; 4];
                    for &[ox, oy] in &offsets {
                        let sx = x as f32 + 0.5 + (ox * rad + n1 * rad * jit * 2.0);
                        let sy = y as f32 + 0.5 + (oy * rad + n2 * rad * jit * 2.0);
                        let p = sample_linear(input, sx, sy, 1.0, 1.0, Scaler::Bilinear);
                        for ch in 0..4 {
                            acc[ch] += p[ch];
                        }
                    }
                    let inv = 1.0 / offsets.len() as f32;
                    out.set_pixel(x, y, [acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv]);
                }
            }
        }
        ShaderPreset::Pixelate { pixel_size } => {
            let ps = pixel_size.max(1);
            for y in 0..h {
                let by = (y / ps) * ps + (ps / 2).min(h - 1 - (y / ps) * ps);
                for x in 0..w {
                    let bx = (x / ps) * ps + (ps / 2).min(w - 1 - (x / ps) * ps);
                    let p = input.get_pixel(bx.min(w - 1), by.min(h - 1)).unwrap_or([0.0; 4]);
                    out.set_pixel(x, y, p);
                }
            }
        }
        ShaderPreset::Vignette {
            radius,
            softness,
            strength,
        } => {
            let rad = radius.max(0.05);
            let soft = softness.max(0.01);
            let str_k = ref_clamp01(strength);
            for y in 0..h {
                let ny = (y as f32 + 0.5) / hf - 0.5;
                for x in 0..w {
                    let nx = (x as f32 + 0.5) / wf - 0.5;
                    let d = ref_sqrtf(nx * nx + ny * ny) * 2.0;
                    let vig = 1.0 - str_k * ref_smoothstep(rad - soft * 0.5, rad + soft * 0.5, d);
                    let mut p = input.get_pixel(x, y).unwrap_or([0.0; 4]);
                    p[0] *= vig;
                    p[1] *= vig;
                    p[2] *= vig;
                    out.set_pixel(x, y, p);
                }
            }
        }
        ShaderPreset::FilmGrain {
            amount,
            grain_size,
            luma_response,
        } => {
            let gs = grain_size.max(1.0);
            let amt = amount.max(0.0) * audio_boost;
            let lr = ref_clamp01(luma_response);
            let frame_seed = libm::floorf(time_s * 24.0) as i32;
            for y in 0..h {
                let gy = libm::floorf(y as f32 / gs) as i32;
                for x in 0..w {
                    let gx = libm::floorf(x as f32 / gs) as i32;
                    let mut p = input.get_pixel(x, y).unwrap_or([0.0; 4]);
                    let n = (ref_hash2d(
                        gx.wrapping_add(frame_seed * 131),
                        gy.wrapping_add(frame_seed * 17),
                    ) - 0.5)
                        * 2.0;
                    let y_val = ref_clamp01(ref_rec709_luma([p[0], p[1], p[2]]));
                    let weight = ref_lerp(1.0, 1.0 - 0.6 * libm::fabsf(y_val - 0.5) * 2.0, lr);
                    let delta = n * amt * weight;
                    p[0] = (p[0] + delta).max(0.0);
                    p[1] = (p[1] + delta).max(0.0);
                    p[2] = (p[2] + delta).max(0.0);
                    out.set_pixel(x, y, p);
                }
            }
        }
        ShaderPreset::EdgeGlow {
            threshold,
            intensity,
            glow_color,
        } => {
            let thresh = threshold.max(0.0);
            let intens = intensity.max(0.0) * audio_boost;
            let luma_at = |ix: i32, iy: i32| -> f32 {
                let p = input.sample_clamped(ix, iy);
                ref_rec709_luma([p[0], p[1], p[2]])
            };
            for y in 0..h as i32 {
                for x in 0..w as i32 {
                    let tl = luma_at(x - 1, y - 1);
                    let t = luma_at(x, y - 1);
                    let tr = luma_at(x + 1, y - 1);
                    let l = luma_at(x - 1, y);
                    let r = luma_at(x + 1, y);
                    let bl = luma_at(x - 1, y + 1);
                    let b = luma_at(x, y + 1);
                    let br = luma_at(x + 1, y + 1);
                    let gx = (tr + 2.0 * r + br) - (tl + 2.0 * l + bl);
                    let gy = (bl + 2.0 * b + br) - (tl + 2.0 * t + tr);
                    let mag = ref_sqrtf(gx * gx + gy * gy);
                    let edge = ref_smoothstep(thresh, thresh + 0.15, mag) * intens;
                    let base = input.get_pixel(x as u32, y as u32).unwrap_or([0.0; 4]);
                    out.set_pixel(
                        x as u32,
                        y as u32,
                        [
                            base[0] + glow_color[0] * edge,
                            base[1] + glow_color[1] * edge,
                            base[2] + glow_color[2] * edge,
                            base[3],
                        ],
                    );
                }
            }
        }
        ShaderPreset::KaleidoscopeMirror {
            segments,
            rotation_deg,
            zoom,
        } => {
            let segs = segments.max(2) as f32;
            let sector = (2.0 * PI) / segs;
            let rot = ref_deg_to_rad(rotation_deg) + time_s * 0.25;
            let zm = zoom.max(0.1);
            for y in 0..h {
                let ny = ((y as f32 + 0.5) / hf - 0.5) / zm;
                for x in 0..w {
                    let nx = ((x as f32 + 0.5) / wf - 0.5) / zm;
                    let r = ref_sqrtf(nx * nx + ny * ny);
                    let mut ang = libm::atan2f(ny, nx) + rot;
                    if ang < 0.0 {
                        ang += 2.0 * PI * (libm::floorf(-ang / (2.0 * PI)) + 1.0);
                    }
                    let idx = libm::floorf(ang / sector) as i32;
                    let mut local = ang - (idx as f32) * sector;
                    if (idx & 1) != 0 {
                        local = sector - local;
                    }
                    let su = 0.5 + r * libm::cosf(local);
                    let sv = 0.5 + r * libm::sinf(local);
                    out.set_pixel(x, y, ref_sample_uv_bilinear(input, su, sv));
                }
            }
        }
        ShaderPreset::ThermalVision {
            contrast,
            palette_shift,
        } => {
            let cont = contrast.max(0.2);
            for y in 0..h {
                for x in 0..w {
                    let p = input.get_pixel(x, y).unwrap_or([0.0; 4]);
                    let luma = ref_rec709_luma([p[0], p[1], p[2]]);
                    let t = ref_clamp01((luma - 0.5) * cont + 0.5 + palette_shift);
                    let rgb = ref_thermal_ramp(t);
                    out.set_pixel(x, y, [rgb[0], rgb[1], rgb[2], p[3]]);
                }
            }
        }
        ShaderPreset::VhsTracking {
            wobble_px,
            band_y,
            noise_amount,
            chroma_bleed_px,
        } => {
            let wobble = wobble_px * audio_boost;
            let band_center = ref_fract(band_y + time_s * 0.15);
            let bleed_u = chroma_bleed_px / wf;
            let tick = libm::floorf(time_s * 30.0) as i32;
            for y in 0..h {
                let v = (y as f32 + 0.5) / hf;
                let dist_band = libm::fabsf(v - band_center).min(1.0 - libm::fabsf(v - band_center));
                let band_mask = 1.0 - ref_smoothstep(0.0, 0.08, dist_band);
                let row_jitter =
                    (libm::sinf(v * 60.0 + time_s * 18.0) * 0.4 + (ref_hash2d(y as i32, tick) - 0.5) * 1.2)
                        * (wobble / wf)
                        * (0.25 + 0.75 * band_mask);
                for x in 0..w {
                    let u = (x as f32 + 0.5) / wf;
                    let pr = ref_sample_uv_bilinear(input, u + row_jitter + bleed_u, v);
                    let pg = ref_sample_uv_bilinear(input, u + row_jitter, v);
                    let pb = ref_sample_uv_bilinear(input, u + row_jitter - bleed_u, v);
                    let snow = (ref_hash2d(x as i32, (y as i32).wrapping_add(tick * 97)) - 0.5)
                        * noise_amount
                        * band_mask;
                    out.set_pixel(
                        x,
                        y,
                        [
                            (pr[0] + snow).max(0.0),
                            (pg[1] + snow).max(0.0),
                            (pb[2] + snow).max(0.0),
                            pg[3],
                        ],
                    );
                }
            }
        }
    }

    out
}

// =========================================================================
// Deterministic generators & timing helpers
// =========================================================================

fn next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn gen_complex_signal(n: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let mut s = seed;
    let mut re = Vec::with_capacity(n);
    let mut im = Vec::with_capacity(n);
    for _ in 0..n {
        let a = ((next_u64(&mut s) & 0x00FF_FFFF) as f32 / 16_777_215.0) * 2.0 - 1.0;
        let b = ((next_u64(&mut s) & 0x00FF_FFFF) as f32 / 16_777_215.0) * 2.0 - 1.0;
        re.push(a);
        im.push(b);
    }
    (re, im)
}

fn gen_stereo_signal(n: usize, sr: f32, seed: u64) -> Vec<[f32; 2]> {
    let mut s = seed;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f32 / sr;
        let n_l = ((next_u64(&mut s) & 0xFFFF) as f32 / 65535.0 - 0.5) * 0.05;
        let n_r = ((next_u64(&mut s) & 0xFFFF) as f32 / 65535.0 - 0.5) * 0.05;
        let l = 0.45 * libm::sinf(2.0 * PI * 110.0 * t)
            + 0.30 * libm::sinf(2.0 * PI * 440.0 * t)
            + 0.15 * libm::sinf(2.0 * PI * 2700.0 * t)
            + n_l;
        let r = 0.40 * libm::sinf(2.0 * PI * 110.0 * t)
            + 0.25 * libm::sinf(2.0 * PI * 880.0 * t)
            + 0.18 * libm::sinf(2.0 * PI * 5200.0 * t)
            + n_r;
        out.push([l, r]);
    }
    out
}

fn gen_frame(w: u32, h: u32, translucent: bool) -> FrameBuffer {
    let mut fb = FrameBuffer::new(w, h).unwrap();
    let wf = w as f32;
    let hf = h as f32;
    for y in 0..h {
        let v = (y as f32 + 0.5) / hf;
        for x in 0..w {
            let u = (x as f32 + 0.5) / wf;
            let checker = if ((x / 7) ^ (y / 5)) & 1 == 0 {
                0.85
            } else {
                0.15
            };
            let a = if translucent {
                0.15 + 0.85 * ((u + v) * 0.5)
            } else {
                1.0
            };
            fb.set_pixel(
                x,
                y,
                [
                    (u * 0.8 + checker * 0.2).clamp(0.0, 1.0),
                    (v * 0.7 + (1.0 - checker) * 0.3).clamp(0.0, 1.0),
                    (0.5 + 0.4 * libm::sinf(u * 12.0 + v * 9.0)).clamp(0.0, 1.0),
                    a,
                ],
            );
        }
    }
    fb
}

fn max_fb_err(a: &FrameBuffer, b: &FrameBuffer) -> f32 {
    assert_eq!(a.width, b.width);
    assert_eq!(a.height, b.height);
    let mut m = 0.0_f32;
    for (pa, pb) in a.pixels.iter().zip(b.pixels.iter()) {
        for c in 0..4 {
            assert!(pa[c].is_finite(), "non-finite output pixel: {pa:?}");
            m = m.max((pa[c] - pb[c]).abs());
        }
    }
    m
}

struct Stats {
    min_us: f64,
    p50_us: f64,
    p99_us: f64,
}

fn bench_pair<F: FnMut(), G: FnMut()>(
    warmup: usize,
    iters: usize,
    mut f_ref: F,
    mut f_opt: G,
) -> (Stats, Stats) {
    for _ in 0..warmup {
        f_ref();
        f_opt();
    }
    let mut s_ref: Vec<Duration> = Vec::with_capacity(iters);
    let mut s_opt: Vec<Duration> = Vec::with_capacity(iters);
    for i in 0..iters {
        if (i & 1) == 0 {
            let t0 = Instant::now();
            f_ref();
            s_ref.push(t0.elapsed());
            let t1 = Instant::now();
            f_opt();
            s_opt.push(t1.elapsed());
        } else {
            let t1 = Instant::now();
            f_opt();
            s_opt.push(t1.elapsed());
            let t0 = Instant::now();
            f_ref();
            s_ref.push(t0.elapsed());
        }
    }
    s_ref.sort_unstable();
    s_opt.sort_unstable();
    let to_us = |d: Duration| d.as_secs_f64() * 1_000_000.0;
    let p99_idx = ((iters - 1) * 99) / 100;
    (
        Stats {
            min_us: to_us(s_ref[0]),
            p50_us: to_us(s_ref[iters / 2]),
            p99_us: to_us(s_ref[p99_idx]),
        },
        Stats {
            min_us: to_us(s_opt[0]),
            p50_us: to_us(s_opt[iters / 2]),
            p99_us: to_us(s_opt[p99_idx]),
        },
    )
}

fn print_row(name: &str, before: &Stats, after: &Stats) {
    let p50_x = before.p50_us / after.p50_us.max(1e-9);
    let min_x = before.min_us / after.min_us.max(1e-9);
    println!(
        "{:<34} | ref p50={:8.1}us (min={:7.1} p99={:8.1}) | opt p50={:8.1}us (min={:7.1} p99={:8.1}) | p50={:5.2}x min={:5.2}x",
        name,
        before.p50_us,
        before.min_us,
        before.p99_us,
        after.p50_us,
        after.min_us,
        after.p99_us,
        p50_x,
        min_x
    );
}

// =========================================================================
// Parity & edge-case tests
// =========================================================================

#[test]
fn test_fft_radix4_parity_and_roundtrip_16_to_4096() {
    for &n in &[2_usize, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096] {
        let (orig_re, orig_im) = gen_complex_signal(n, 0xCAFE_BABE ^ n as u64);

        for inverse in [false, true] {
            let mut r_ref = orig_re.clone();
            let mut i_ref = orig_im.clone();
            ref_fft_radix2(&mut r_ref, &mut i_ref, inverse);

            let mut r_opt = orig_re.clone();
            let mut i_opt = orig_im.clone();
            fft_radix2(&mut r_opt, &mut i_opt, inverse);

            let mut max_err = 0.0_f32;
            for k in 0..n {
                assert!(r_opt[k].is_finite() && i_opt[k].is_finite());
                max_err = max_err
                    .max((r_opt[k] - r_ref[k]).abs())
                    .max((i_opt[k] - i_ref[k]).abs());
            }
            // Larger N accumulates minor f32 recurrence drift in the old reference;
            // scale bound gently with N while staying well below 1e-3 relative.
            let tol = 1e-4_f32 * (n as f32).sqrt();
            assert!(
                max_err <= tol,
                "fft_radix2 n={n} inverse={inverse} max_err={max_err} > tol={tol}"
            );
        }

        // Round-trip: inverse(forward(x)) == x.
        let mut r_rt = orig_re.clone();
        let mut i_rt = orig_im.clone();
        fft_radix2(&mut r_rt, &mut i_rt, false);
        fft_radix2(&mut r_rt, &mut i_rt, true);
        let mut rt_err = 0.0_f32;
        for k in 0..n {
            rt_err = rt_err
                .max((r_rt[k] - orig_re[k]).abs())
                .max((i_rt[k] - orig_im[k]).abs());
        }
        assert!(rt_err < 1e-4, "fft round-trip n={n} rt_err={rt_err}");
    }
}

#[test]
fn test_fft_edge_cases_empty_len1_nonpow2_mismatch_nan_inf() {
    // Empty & len-1.
    let mut e_re: Vec<f32> = vec![];
    let mut e_im: Vec<f32> = vec![];
    fft_radix2(&mut e_re, &mut e_im, false);
    assert!(e_re.is_empty());

    let mut one_re = [3.5_f32];
    let mut one_im = [-1.25_f32];
    fft_radix2(&mut one_re, &mut one_im, false);
    assert_eq!(one_re, [3.5]);
    assert_eq!(one_im, [-1.25]);

    // Non-power-of-two no-op.
    let mut np2_re = [1.0, 2.0, 3.0];
    let mut np2_im = [0.0, 0.0, 0.0];
    fft_radix2(&mut np2_re, &mut np2_im, true);
    assert_eq!(np2_re, [1.0, 2.0, 3.0]);

    // Mismatched lengths use min(len) without panic.
    let mut m_re = [1.0, 0.0, 0.0, 0.0, 99.0];
    let mut m_im = [0.0, 0.0, 0.0, 0.0];
    fft_radix2(&mut m_re, &mut m_im, false);
    assert_eq!(m_re[4], 99.0);
    assert_eq!(&m_re[..4], &[1.0, 1.0, 1.0, 1.0]);

    // NaN/Inf do not panic.
    let mut bad_re = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0];
    let mut bad_im = [0.0; 4];
    fft_radix2(&mut bad_re, &mut bad_im, false);
    assert_eq!(bad_re.len(), 4);
}

#[test]
fn test_spectrum_analyzer_sizes_and_edge_cases() {
    for &fft_size in &[64_usize, 256, 512, 1024, 2048, 4096] {
        let mut a = SpectrumAnalyzer::new(SpectrumConfig {
            fft_size,
            num_bins: 32,
            smoothing: 0.0,
            ..Default::default()
        });
        let sig = gen_stereo_signal(fft_size, 48_000.0, 0x1234 ^ fft_size as u64);
        a.analyze(&sig, 16.6);
        assert!(a.levels_mono.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        assert!(a.levels_left.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        assert!(a.levels_right.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));

        // Single-sample and empty inputs stay finite and decay cleanly.
        a.analyze(&[[f32::NAN, f32::INFINITY]], 16.6);
        assert!(a.levels_mono.iter().all(|v| v.is_finite()));
        a.analyze(&[], 16.6);
        assert!(a.levels_mono.iter().all(|v| v.is_finite()));
    }

    // Smoke-check all three renderers with opaque and translucent backgrounds.
    let mut a = SpectrumAnalyzer::new(SpectrumConfig::default());
    let sig = gen_stereo_signal(1024, 48_000.0, 99);
    a.analyze(&sig, 16.6);
    for bg_a in [0.0_f32, 0.5, 1.0] {
        let bar = render_bar_spectrum(
            &a,
            &BarSpectrumConfig {
                width: 128,
                height: 64,
                bg_color: [0.02, 0.03, 0.05, bg_a],
                stereo_mirror: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(bar.pixels.iter().flatten().all(|v| v.is_finite()));
        let circ = render_circular_spectrum(
            &a,
            &CircularSpectrumConfig {
                width: 96,
                height: 96,
                bg_color: [0.02, 0.03, 0.05, bg_a],
                ..Default::default()
            },
        )
        .unwrap();
        assert!(circ.pixels.iter().flatten().all(|v| v.is_finite()));
        let gonio = render_goniometer(
            &sig[..64],
            &GoniometerConfig {
                width: 96,
                height: 96,
                bg_color: [0.02, 0.03, 0.05, bg_a],
                ..Default::default()
            },
            None,
        )
        .unwrap();
        assert!(gonio.pixels.iter().flatten().all(|v| v.is_finite()));
    }
}

#[test]
fn test_all_12_shader_presets_parity_opaque_translucent_and_tiny() {
    let presets = ShaderPreset::all_defaults();
    let cases = [
        (64_u32, 48_u32, false),
        (64, 48, true),
        (17, 13, false),
        (1, 1, false),
        (1, 9, true),
        (9, 1, false),
    ];

    for &(w, h, translucent) in &cases {
        let frame = gen_frame(w, h, translucent);
        for preset in &presets {
            let expected = ref_apply_shader_preset(&frame, preset, 1.37, 0.42);
            let actual = apply_shader_preset(&frame, preset, 1.37, 0.42).unwrap();
            let err = max_fb_err(&actual, &expected);
            assert!(
                err <= 1e-4,
                "preset={preset:?} {w}x{h} translucent={translucent} max_err={err}"
            );
        }
    }

    // Extra variants: CrtScanline curvature=0, ChromaticAberration non-radial,
    // GlitchBlock non-integer block size, Pixelate larger than frame.
    let frame = gen_frame(47, 31, false);
    let extras = [
        ShaderPreset::CrtScanline {
            scanline_density: 120.0,
            scanline_intensity: 0.4,
            curvature: 0.0,
            phosphor_mask: 0.25,
        },
        ShaderPreset::ChromaticAberration {
            offset_px: 3.5,
            radial: false,
        },
        ShaderPreset::GlitchBlock {
            block_size_px: 13.7,
            intensity: 0.9,
            seed: 42,
        },
        ShaderPreset::Pixelate { pixel_size: 99 },
        ShaderPreset::Vignette {
            radius: 0.6,
            softness: 0.01,
            strength: 1.0,
        },
        ShaderPreset::VhsTracking {
            wobble_px: 5.0,
            band_y: 0.1,
            noise_amount: 0.4,
            chroma_bleed_px: 2.5,
        },
    ];
    for preset in &extras {
        let expected = ref_apply_shader_preset(&frame, preset, 2.5, 0.8);
        let actual = apply_shader_preset(&frame, preset, 2.5, 0.8).unwrap();
        let err = max_fb_err(&actual, &expected);
        assert!(err <= 1e-4, "extra preset={preset:?} max_err={err}");
    }

    // Regression: Vignette with edge0 < 0.0 on odd-dimension frames (exact center r2 == 0.0).
    let vig_neg_edge0 = ShaderPreset::Vignette {
        radius: 0.05,
        softness: 2.0,
        strength: 1.0,
    };
    for (w, h) in [(1_u32, 1_u32), (3, 3), (17, 13)] {
        let odd_frame = gen_frame(w, h, false);
        let expected = ref_apply_shader_preset(&odd_frame, &vig_neg_edge0, 0.0, 0.0);
        let actual = apply_shader_preset(&odd_frame, &vig_neg_edge0, 0.0, 0.0).unwrap();
        let err = max_fb_err(&actual, &expected);
        assert!(
            err <= 1e-5,
            "vignette edge0<0 {w}x{h} max_err={err}"
        );
    }

    // Regression: FrostedGlass with huge finite radius must not overflow i32 or wrap edge pixels.
    let frosted_huge = ShaderPreset::FrostedGlass {
        radius_px: 1e10,
        jitter: 0.0,
    };
    let small = gen_frame(8, 8, false);
    let actual = apply_shader_preset(&small, &frosted_huge, 0.0, 0.0).unwrap();
    let p_tl = small.get_pixel(0, 0).unwrap();
    let p_tr = small.get_pixel(7, 0).unwrap();
    let p_bl = small.get_pixel(0, 7).unwrap();
    let p_br = small.get_pixel(7, 7).unwrap();
    for y in 0..8 {
        for x in 0..8 {
            let p_c = small.get_pixel(x, y).unwrap();
            let got = actual.get_pixel(x, y).unwrap();
            for c in 0..4 {
                let want = (p_tl[c] + p_tr[c] + p_bl[c] + p_br[c] + p_c[c]) * 0.2;
                assert!(
                    got[c].is_finite() && (got[c] - want).abs() <= 1e-5,
                    "frosted huge radius ({x},{y})[{c}]: got={} want={want}",
                    got[c]
                );
            }
        }
    }
}

#[test]
fn test_shader_presets_nan_inf_inputs_and_ast_eval() {
    let mut bad = FrameBuffer::new(16, 16).unwrap();
    for (i, p) in bad.pixels.iter_mut().enumerate() {
        *p = match i % 4 {
            0 => [f32::NAN, 0.5, 0.2, 1.0],
            1 => [0.2, f32::INFINITY, 0.1, f32::NAN],
            2 => [-1.0, 2.5, 0.5, 0.0],
            _ => [0.5, 0.5, 0.5, 1.0],
        };
    }
    for preset in &ShaderPreset::all_defaults() {
        let out = apply_shader_preset(&bad, preset, f32::NAN, f32::INFINITY).unwrap();
        assert_eq!((out.width, out.height), (16, 16));
    }

    // AST eval smoke + fuel exhaustion check.
    let prog = ShaderProgram::new(
        "sample_tint",
        ShaderExpr::Mul(
            Box::new(ShaderExpr::Sample(
                Box::new(ShaderExpr::Channel(Box::new(ShaderExpr::Uv), 0)),
                Box::new(ShaderExpr::Channel(Box::new(ShaderExpr::Uv), 1)),
            )),
            Box::new(ShaderExpr::Lit(0.5)),
        ),
    );
    let fb = gen_frame(16, 16, false);
    let uniforms = ShaderUniforms {
        time_s: 0.5,
        audio_rms: 0.2,
        params: BTreeMap::new(),
    };
    let out = eval_shader_program(&prog, &fb, &uniforms).unwrap();
    assert!(out.fuel_consumed > 0);
    assert!(out.frame.pixels.iter().flatten().all(|v| v.is_finite()));
}

#[test]
fn bench_cabaret_fx_suite() {
    println!("\n=== cabaret-fx micro-benchmarks (release, black_box, interleaved) ===");

    // 1. FFT radix-2/radix-4 benchmarks.
    for &n in &[1024_usize, 4096] {
        let (orig_re, orig_im) = gen_complex_signal(n, 0xABCD ^ n as u64);
        let mut r_ref = orig_re.clone();
        let mut i_ref = orig_im.clone();
        let mut r_opt = orig_re.clone();
        let mut i_opt = orig_im.clone();

        for inverse in [false, true] {
            let (b_ref, b_opt) = bench_pair(
                20,
                120,
                || {
                    r_ref.copy_from_slice(&orig_re);
                    i_ref.copy_from_slice(&orig_im);
                    ref_fft_radix2(black_box(&mut r_ref), black_box(&mut i_ref), inverse);
                    black_box(r_ref[0]);
                },
                || {
                    r_opt.copy_from_slice(&orig_re);
                    i_opt.copy_from_slice(&orig_im);
                    fft_radix2(black_box(&mut r_opt), black_box(&mut i_opt), inverse);
                    black_box(r_opt[0]);
                },
            );
            let dir = if inverse { "inv" } else { "fwd" };
            print_row(&format!("fft_radix2 {dir} n={n}"), &b_ref, &b_opt);
        }
    }

    // 2. Shader presets (256x144 for quick deterministic CI/local timing).
    let frame = gen_frame(256, 144, false);
    let preset_names = [
        "CrtScanline",
        "ChromaticAberration",
        "GlitchBlock",
        "Halftone",
        "FrostedGlass",
        "Pixelate",
        "Vignette",
        "FilmGrain",
        "EdgeGlow",
        "KaleidoscopeMirror",
        "ThermalVision",
        "VhsTracking",
    ];
    let presets = ShaderPreset::all_defaults();
    let mut total_ref_p50 = 0.0_f64;
    let mut total_opt_p50 = 0.0_f64;
    let mut total_ref_min = 0.0_f64;
    let mut total_opt_min = 0.0_f64;
    for (name, preset) in preset_names.iter().zip(presets.iter()) {
        let (b_ref, b_opt) = bench_pair(
            4,
            30,
            || {
                let fb = ref_apply_shader_preset(black_box(&frame), black_box(preset), 1.37, 0.42);
                black_box(fb.pixels[0]);
            },
            || {
                let fb =
                    apply_shader_preset(black_box(&frame), black_box(preset), 1.37, 0.42).unwrap();
                black_box(fb.pixels[0]);
            },
        );
        total_ref_p50 += b_ref.p50_us;
        total_opt_p50 += b_opt.p50_us;
        total_ref_min += b_ref.min_us;
        total_opt_min += b_opt.min_us;
        print_row(&format!("preset {name}"), &b_ref, &b_opt);
    }
    println!(
        "TOTAL 12 presets sum: p50 {:.1}us -> {:.1}us ({:.2}x) | min {:.1}us -> {:.1}us ({:.2}x)",
        total_ref_p50,
        total_opt_p50,
        total_ref_p50 / total_opt_p50.max(1e-9),
        total_ref_min,
        total_opt_min,
        total_ref_min / total_opt_min.max(1e-9),
    );
}
