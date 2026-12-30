//! Pure-Rust port of **obs-shaderfilter** with a safe, fuel-bounded procedural shader AST
//! evaluator (`ShaderExpr`) and 12 built-in studio preset shaders operating directly on
//! [`cabaret_core::compositor::FrameBuffer`].

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::String;
use core::f32::consts::PI;

use cabaret_core::compositor::{CompositorError, FrameBuffer, LinearRgba};

use crate::util::{
    absf, atan2f, clamp01, cosf, deg_to_rad, floorf, fract, hash2d, lerp, powf, rec709_luma, sinf,
    smoothstep, smoothstep_inv, sqrtf,
};

/// Default instruction/node fuel limit per shader frame invocation.
pub const DEFAULT_SHADER_FUEL: u64 = 20_000_000;

/// Maximum AST recursion depth to guarantee stack safety.
pub const MAX_SHADER_AST_DEPTH: usize = 64;

/// Errors returned by [`eval_shader_program`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShaderError {
    FuelExhausted { used: u64, limit: u64 },
    AstDepthExceeded,
    UnknownParam(String),
    Compositor(CompositorError),
}

impl From<CompositorError> for ShaderError {
    fn from(e: CompositorError) -> Self {
        Self::Compositor(e)
    }
}

/// Value produced by evaluating a [`ShaderExpr`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ShaderVal {
    Float(f32),
    Vec2([f32; 2]),
    Vec3([f32; 3]),
    Vec4([f32; 4]),
}

impl ShaderVal {
    #[inline]
    pub fn as_f32(self) -> f32 {
        match self {
            Self::Float(v) => v,
            Self::Vec2(v) => v[0],
            Self::Vec3(v) => v[0],
            Self::Vec4(v) => v[0],
        }
    }

    #[inline]
    pub fn as_vec4(self) -> [f32; 4] {
        match self {
            Self::Float(x) => [x, x, x, 1.0],
            Self::Vec2(v) => [v[0], v[1], 0.0, 1.0],
            Self::Vec3(v) => [v[0], v[1], v[2], 1.0],
            Self::Vec4(v) => v,
        }
    }

    #[inline]
    fn lanes(self) -> usize {
        match self {
            Self::Float(_) => 1,
            Self::Vec2(_) => 2,
            Self::Vec3(_) => 3,
            Self::Vec4(_) => 4,
        }
    }

    #[inline]
    fn to_array(self) -> [f32; 4] {
        match self {
            Self::Float(x) => [x, x, x, x],
            Self::Vec2(v) => [v[0], v[1], 0.0, 0.0],
            Self::Vec3(v) => [v[0], v[1], v[2], 0.0],
            Self::Vec4(v) => v,
        }
    }

    #[inline]
    fn from_lanes(lanes: usize, arr: [f32; 4]) -> Self {
        match lanes {
            1 => Self::Float(arr[0]),
            2 => Self::Vec2([arr[0], arr[1]]),
            3 => Self::Vec3([arr[0], arr[1], arr[2]]),
            _ => Self::Vec4(arr),
        }
    }

    #[inline]
    fn map_unary(self, f: impl Fn(f32) -> f32) -> Self {
        match self {
            Self::Float(x) => Self::Float(f(x)),
            Self::Vec2(v) => Self::Vec2([f(v[0]), f(v[1])]),
            Self::Vec3(v) => Self::Vec3([f(v[0]), f(v[1]), f(v[2])]),
            Self::Vec4(v) => Self::Vec4([f(v[0]), f(v[1]), f(v[2]), f(v[3])]),
        }
    }

    #[inline]
    fn map_binary(self, rhs: Self, f: impl Fn(f32, f32) -> f32) -> Self {
        let lanes = self.lanes().max(rhs.lanes());
        let a = self.to_array();
        let b = rhs.to_array();
        Self::from_lanes(lanes, [f(a[0], b[0]), f(a[1], b[1]), f(a[2], b[2]), f(a[3], b[3])])
    }
}

/// Safe procedural shader AST over `uv`, `time`, `pixel`, `audio_rms`, and source sampling.
#[derive(Clone, Debug, PartialEq)]
pub enum ShaderExpr {
    Lit(f32),
    Vec2(Box<ShaderExpr>, Box<ShaderExpr>),
    Vec3(Box<ShaderExpr>, Box<ShaderExpr>, Box<ShaderExpr>),
    Vec4(
        Box<ShaderExpr>,
        Box<ShaderExpr>,
        Box<ShaderExpr>,
        Box<ShaderExpr>,
    ),
    /// Normalized pixel coordinates `[u, v]` in `[0..1]^2`.
    Uv,
    /// Elapsed shader time in seconds.
    Time,
    /// Current input linear RGBA pixel `[r, g, b, a]`.
    Pixel,
    /// Live audio RMS level in `[0..1+]`.
    AudioRms,
    /// Named uniform parameter (`UnknownParam` if absent).
    Param(String),
    /// Samples the input frame buffer at `(u, v)`.
    Sample(Box<ShaderExpr>, Box<ShaderExpr>),
    /// Extracts component `0..=3` (`r/x, g/y, b/z, a/w`).
    Channel(Box<ShaderExpr>, u8),
    Neg(Box<ShaderExpr>),
    Abs(Box<ShaderExpr>),
    Sin(Box<ShaderExpr>),
    Cos(Box<ShaderExpr>),
    Floor(Box<ShaderExpr>),
    Fract(Box<ShaderExpr>),
    Sqrt(Box<ShaderExpr>),
    Length(Box<ShaderExpr>),
    Add(Box<ShaderExpr>, Box<ShaderExpr>),
    Sub(Box<ShaderExpr>, Box<ShaderExpr>),
    Mul(Box<ShaderExpr>, Box<ShaderExpr>),
    Div(Box<ShaderExpr>, Box<ShaderExpr>),
    Mod(Box<ShaderExpr>, Box<ShaderExpr>),
    Min(Box<ShaderExpr>, Box<ShaderExpr>),
    Max(Box<ShaderExpr>, Box<ShaderExpr>),
    Pow(Box<ShaderExpr>, Box<ShaderExpr>),
    Dot(Box<ShaderExpr>, Box<ShaderExpr>),
    Step(Box<ShaderExpr>, Box<ShaderExpr>),
    Clamp {
        val: Box<ShaderExpr>,
        min: Box<ShaderExpr>,
        max: Box<ShaderExpr>,
    },
    Lerp {
        a: Box<ShaderExpr>,
        b: Box<ShaderExpr>,
        t: Box<ShaderExpr>,
    },
    Smoothstep {
        edge0: Box<ShaderExpr>,
        edge1: Box<ShaderExpr>,
        x: Box<ShaderExpr>,
    },
    Select {
        cond_gt_zero: Box<ShaderExpr>,
        if_true: Box<ShaderExpr>,
        if_false: Box<ShaderExpr>,
    },
    /// Bounded loop running `count` iterations, updating accumulator via `body`.
    Repeat {
        count: u32,
        init: Box<ShaderExpr>,
        body: Box<ShaderExpr>,
    },
    /// Current accumulator value inside [`ShaderExpr::Repeat`].
    LoopAcc,
    /// Current 0-based loop iteration index inside [`ShaderExpr::Repeat`].
    LoopIndex,
}

/// Complete shader AST program + fuel budget.
#[derive(Clone, Debug, PartialEq)]
pub struct ShaderProgram {
    pub name: String,
    pub root: ShaderExpr,
    pub max_fuel: u64,
}

impl ShaderProgram {
    pub fn new(name: impl Into<String>, root: ShaderExpr) -> Self {
        Self {
            name: name.into(),
            root,
            max_fuel: DEFAULT_SHADER_FUEL,
        }
    }
}

/// Uniform inputs passed into [`eval_shader_program`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ShaderUniforms {
    pub time_s: f32,
    pub audio_rms: f32,
    pub params: BTreeMap<String, f32>,
}

/// Result of running a fuel-metered [`ShaderProgram`].
#[derive(Clone, Debug, PartialEq)]
pub struct ShaderEvalOutput {
    pub frame: FrameBuffer,
    pub fuel_consumed: u64,
}

struct EvalEnv<'a> {
    input: &'a FrameBuffer,
    uniforms: &'a ShaderUniforms,
    uv: [f32; 2],
    pixel: LinearRgba,
    loop_acc: ShaderVal,
    loop_idx: f32,
    fuel_remaining: u64,
    fuel_limit: u64,
}

impl<'a> EvalEnv<'a> {
    #[inline]
    fn spend(&mut self) -> Result<(), ShaderError> {
        if self.fuel_remaining == 0 {
            return Err(ShaderError::FuelExhausted {
                used: self.fuel_limit,
                limit: self.fuel_limit,
            });
        }
        self.fuel_remaining -= 1;
        Ok(())
    }

    fn eval(&mut self, expr: &ShaderExpr, depth: usize) -> Result<ShaderVal, ShaderError> {
        if depth > MAX_SHADER_AST_DEPTH {
            return Err(ShaderError::AstDepthExceeded);
        }
        self.spend()?;

        match expr {
            ShaderExpr::Lit(v) => Ok(ShaderVal::Float(*v)),
            ShaderExpr::Vec2(x, y) => {
                let vx = self.eval(x, depth + 1)?.as_f32();
                let vy = self.eval(y, depth + 1)?.as_f32();
                Ok(ShaderVal::Vec2([vx, vy]))
            }
            ShaderExpr::Vec3(x, y, z) => {
                let vx = self.eval(x, depth + 1)?.as_f32();
                let vy = self.eval(y, depth + 1)?.as_f32();
                let vz = self.eval(z, depth + 1)?.as_f32();
                Ok(ShaderVal::Vec3([vx, vy, vz]))
            }
            ShaderExpr::Vec4(r, g, b, a) => {
                let vr = self.eval(r, depth + 1)?.as_f32();
                let vg = self.eval(g, depth + 1)?.as_f32();
                let vb = self.eval(b, depth + 1)?.as_f32();
                let va = self.eval(a, depth + 1)?.as_f32();
                Ok(ShaderVal::Vec4([vr, vg, vb, va]))
            }
            ShaderExpr::Uv => Ok(ShaderVal::Vec2(self.uv)),
            ShaderExpr::Time => Ok(ShaderVal::Float(self.uniforms.time_s)),
            ShaderExpr::Pixel => Ok(ShaderVal::Vec4(self.pixel)),
            ShaderExpr::AudioRms => Ok(ShaderVal::Float(self.uniforms.audio_rms)),
            ShaderExpr::Param(name) => self
                .uniforms
                .params
                .get(name)
                .copied()
                .map(ShaderVal::Float)
                .ok_or_else(|| ShaderError::UnknownParam(name.clone())),
            ShaderExpr::Sample(u_e, v_e) => {
                let u = clamp01(self.eval(u_e, depth + 1)?.as_f32());
                let v = clamp01(self.eval(v_e, depth + 1)?.as_f32());
                let sx = u * self.input.width as f32;
                let sy = v * self.input.height as f32;
                Ok(ShaderVal::Vec4(sample_bilinear_fast(self.input, sx, sy)))
            }
            ShaderExpr::Channel(e, ch) => {
                let arr = self.eval(e, depth + 1)?.as_vec4();
                let idx = (*ch as usize).min(3);
                Ok(ShaderVal::Float(arr[idx]))
            }
            ShaderExpr::Neg(e) => Ok(self.eval(e, depth + 1)?.map_unary(|x| -x)),
            ShaderExpr::Abs(e) => Ok(self.eval(e, depth + 1)?.map_unary(absf)),
            ShaderExpr::Sin(e) => Ok(self.eval(e, depth + 1)?.map_unary(sinf)),
            ShaderExpr::Cos(e) => Ok(self.eval(e, depth + 1)?.map_unary(cosf)),
            ShaderExpr::Floor(e) => Ok(self.eval(e, depth + 1)?.map_unary(floorf)),
            ShaderExpr::Fract(e) => Ok(self.eval(e, depth + 1)?.map_unary(fract)),
            ShaderExpr::Sqrt(e) => Ok(self.eval(e, depth + 1)?.map_unary(sqrtf)),
            ShaderExpr::Length(e) => {
                let v = self.eval(e, depth + 1)?;
                let sum2 = match v {
                    ShaderVal::Float(x) => x * x,
                    ShaderVal::Vec2(a) => a[0] * a[0] + a[1] * a[1],
                    ShaderVal::Vec3(a) => a[0] * a[0] + a[1] * a[1] + a[2] * a[2],
                    ShaderVal::Vec4(a) => a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3],
                };
                Ok(ShaderVal::Float(sqrtf(sum2)))
            }
            ShaderExpr::Add(a, b) => {
                let va = self.eval(a, depth + 1)?;
                let vb = self.eval(b, depth + 1)?;
                Ok(va.map_binary(vb, |x, y| x + y))
            }
            ShaderExpr::Sub(a, b) => {
                let va = self.eval(a, depth + 1)?;
                let vb = self.eval(b, depth + 1)?;
                Ok(va.map_binary(vb, |x, y| x - y))
            }
            ShaderExpr::Mul(a, b) => {
                let va = self.eval(a, depth + 1)?;
                let vb = self.eval(b, depth + 1)?;
                Ok(va.map_binary(vb, |x, y| x * y))
            }
            ShaderExpr::Div(a, b) => {
                let va = self.eval(a, depth + 1)?;
                let vb = self.eval(b, depth + 1)?;
                Ok(va.map_binary(vb, |x, y| if absf(y) < 1e-7 { 0.0 } else { x / y }))
            }
            ShaderExpr::Mod(a, b) => {
                let va = self.eval(a, depth + 1)?;
                let vb = self.eval(b, depth + 1)?;
                Ok(va.map_binary(vb, |x, y| if absf(y) < 1e-7 { 0.0 } else { x - y * floorf(x / y) }))
            }
            ShaderExpr::Min(a, b) => {
                let va = self.eval(a, depth + 1)?;
                let vb = self.eval(b, depth + 1)?;
                Ok(va.map_binary(vb, f32::min))
            }
            ShaderExpr::Max(a, b) => {
                let va = self.eval(a, depth + 1)?;
                let vb = self.eval(b, depth + 1)?;
                Ok(va.map_binary(vb, f32::max))
            }
            ShaderExpr::Pow(a, b) => {
                let va = self.eval(a, depth + 1)?;
                let vb = self.eval(b, depth + 1)?;
                Ok(va.map_binary(vb, |x, y| powf(x.max(0.0), y)))
            }
            ShaderExpr::Dot(a, b) => {
                let va = self.eval(a, depth + 1)?;
                let vb = self.eval(b, depth + 1)?;
                let lanes = va.lanes().max(vb.lanes());
                let aa = va.to_array();
                let bb = vb.to_array();
                let mut sum = 0.0_f32;
                for i in 0..lanes {
                    sum += aa[i] * bb[i];
                }
                Ok(ShaderVal::Float(sum))
            }
            ShaderExpr::Step(edge, x) => {
                let ve = self.eval(edge, depth + 1)?;
                let vx = self.eval(x, depth + 1)?;
                Ok(ve.map_binary(vx, |e, v| if v < e { 0.0 } else { 1.0 }))
            }
            ShaderExpr::Clamp { val, min, max } => {
                let vv = self.eval(val, depth + 1)?;
                let vmin = self.eval(min, depth + 1)?.as_f32();
                let vmax = self.eval(max, depth + 1)?.as_f32().max(vmin);
                Ok(vv.map_unary(|x| x.clamp(vmin, vmax)))
            }
            ShaderExpr::Lerp { a, b, t } => {
                let va = self.eval(a, depth + 1)?;
                let vb = self.eval(b, depth + 1)?;
                let vt = self.eval(t, depth + 1)?.as_f32();
                Ok(va.map_binary(vb, |x, y| lerp(x, y, vt)))
            }
            ShaderExpr::Smoothstep { edge0, edge1, x } => {
                let e0 = self.eval(edge0, depth + 1)?.as_f32();
                let e1 = self.eval(edge1, depth + 1)?.as_f32();
                let vx = self.eval(x, depth + 1)?;
                Ok(vx.map_unary(|v| smoothstep(e0, e1, v)))
            }
            ShaderExpr::Select {
                cond_gt_zero,
                if_true,
                if_false,
            } => {
                let c = self.eval(cond_gt_zero, depth + 1)?.as_f32();
                if c > 0.0 {
                    self.eval(if_true, depth + 1)
                } else {
                    self.eval(if_false, depth + 1)
                }
            }
            ShaderExpr::Repeat { count, init, body } => {
                let saved_acc = self.loop_acc;
                let saved_idx = self.loop_idx;
                let mut acc = self.eval(init, depth + 1)?;
                for idx in 0..*count {
                    self.spend()?;
                    self.loop_acc = acc;
                    self.loop_idx = idx as f32;
                    acc = self.eval(body, depth + 1)?;
                }
                self.loop_acc = saved_acc;
                self.loop_idx = saved_idx;
                Ok(acc)
            }
            ShaderExpr::LoopAcc => Ok(self.loop_acc),
            ShaderExpr::LoopIndex => Ok(ShaderVal::Float(self.loop_idx)),
        }
    }
}

/// Evaluates a procedural [`ShaderProgram`] per pixel over `input`, strictly enforcing `max_fuel`.
pub fn eval_shader_program(
    program: &ShaderProgram,
    input: &FrameBuffer,
    uniforms: &ShaderUniforms,
) -> Result<ShaderEvalOutput, ShaderError> {
    let w_u = input.width as usize;
    let h_u = input.height as usize;
    let mut out = FrameBuffer::new(input.width, input.height)?;
    let expected = w_u * h_u;
    if input.pixels.len() < expected {
        return Err(CompositorError::PixelCountMismatch {
            expected,
            actual: input.pixels.len(),
        }
        .into());
    }
    let inv_w = 1.0 / input.width as f32;
    let inv_h = 1.0 / input.height as f32;

    let mut env = EvalEnv {
        input,
        uniforms,
        uv: [0.0, 0.0],
        pixel: [0.0; 4],
        loop_acc: ShaderVal::Float(0.0),
        loop_idx: 0.0,
        fuel_remaining: program.max_fuel,
        fuel_limit: program.max_fuel,
    };

    for y in 0..h_u {
        let v = (y as f32 + 0.5) * inv_h;
        let row_start = y * w_u;
        let in_row = &input.pixels[row_start..row_start + w_u];
        let out_row = &mut out.pixels[row_start..row_start + w_u];
        for x in 0..w_u {
            let u = (x as f32 + 0.5) * inv_w;
            env.uv = [u, v];
            env.pixel = in_row[x];
            let val = env.eval(&program.root, 0)?.as_vec4();
            out_row[x] = [
                val[0].max(0.0),
                val[1].max(0.0),
                val[2].max(0.0),
                clamp01(val[3]),
            ];
        }
    }

    Ok(ShaderEvalOutput {
        frame: out,
        fuel_consumed: program.max_fuel.saturating_sub(env.fuel_remaining),
    })
}

/// All 12 built-in studio preset shaders for `obs-shaderfilter`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ShaderPreset {
    CrtScanline {
        scanline_density: f32,
        scanline_intensity: f32,
        curvature: f32,
        phosphor_mask: f32,
    },
    ChromaticAberration {
        offset_px: f32,
        radial: bool,
    },
    GlitchBlock {
        block_size_px: f32,
        intensity: f32,
        seed: u32,
    },
    Halftone {
        cell_size_px: f32,
        angle_deg: f32,
        contrast: f32,
    },
    FrostedGlass {
        radius_px: f32,
        jitter: f32,
    },
    Pixelate {
        pixel_size: u32,
    },
    Vignette {
        radius: f32,
        softness: f32,
        strength: f32,
    },
    FilmGrain {
        amount: f32,
        grain_size: f32,
        luma_response: f32,
    },
    EdgeGlow {
        threshold: f32,
        intensity: f32,
        glow_color: LinearRgba,
    },
    KaleidoscopeMirror {
        segments: u8,
        rotation_deg: f32,
        zoom: f32,
    },
    ThermalVision {
        contrast: f32,
        palette_shift: f32,
    },
    VhsTracking {
        wobble_px: f32,
        band_y: f32,
        noise_amount: f32,
        chroma_bleed_px: f32,
    },
}

impl ShaderPreset {
    /// Returns canonical default instances of all 12 built-in studio presets.
    pub fn all_defaults() -> [Self; 12] {
        [
            Self::CrtScanline {
                scanline_density: 240.0,
                scanline_intensity: 0.35,
                curvature: 0.12,
                phosphor_mask: 0.2,
            },
            Self::ChromaticAberration {
                offset_px: 4.0,
                radial: true,
            },
            Self::GlitchBlock {
                block_size_px: 16.0,
                intensity: 0.5,
                seed: 1337,
            },
            Self::Halftone {
                cell_size_px: 8.0,
                angle_deg: 30.0,
                contrast: 1.2,
            },
            Self::FrostedGlass {
                radius_px: 4.0,
                jitter: 0.75,
            },
            Self::Pixelate { pixel_size: 8 },
            Self::Vignette {
                radius: 0.72,
                softness: 0.45,
                strength: 0.65,
            },
            Self::FilmGrain {
                amount: 0.12,
                grain_size: 1.5,
                luma_response: 0.5,
            },
            Self::EdgeGlow {
                threshold: 0.15,
                intensity: 1.4,
                glow_color: [0.1, 0.85, 1.0, 1.0],
            },
            Self::KaleidoscopeMirror {
                segments: 6,
                rotation_deg: 0.0,
                zoom: 1.0,
            },
            Self::ThermalVision {
                contrast: 1.2,
                palette_shift: 0.0,
            },
            Self::VhsTracking {
                wobble_px: 6.0,
                band_y: 0.78,
                noise_amount: 0.25,
                chroma_bleed_px: 3.0,
            },
        ]
    }
}

#[inline(always)]
fn sample_bilinear_fast(fb: &FrameBuffer, sx: f32, sy: f32) -> LinearRgba {
    let w = fb.width as i32;
    let h = fb.height as i32;
    if w <= 0 || h <= 0 || fb.pixels.len() < (w as usize) * (h as usize) {
        return [0.0, 0.0, 0.0, 0.0];
    }
    let w_max = w - 1;
    let h_max = h - 1;
    let wf = w as f32;
    let hf = h as f32;
    let fx = if sx.is_finite() { sx.clamp(0.0, wf) - 0.5 } else { 0.0 };
    let fy = if sy.is_finite() { sy.clamp(0.0, hf) - 0.5 } else { 0.0 };
    let x0 = floorf(fx) as i32;
    let y0 = floorf(fy) as i32;
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let stride = w as usize;
    let pixels = &fb.pixels;

    let (p00, p10, p01, p11) = if x0 >= 0 && x0 < w_max && y0 >= 0 && y0 < h_max {
        let r0 = (y0 as usize) * stride + (x0 as usize);
        let r1 = r0 + stride;
        (pixels[r0], pixels[r0 + 1], pixels[r1], pixels[r1 + 1])
    } else {
        let cx0 = x0.clamp(0, w_max) as usize;
        let cx1 = x0.saturating_add(1).clamp(0, w_max) as usize;
        let cy0 = (y0.clamp(0, h_max) as usize) * stride;
        let cy1 = (y0.saturating_add(1).clamp(0, h_max) as usize) * stride;
        (
            pixels[cy0 + cx0],
            pixels[cy0 + cx1],
            pixels[cy1 + cx0],
            pixels[cy1 + cx1],
        )
    };

    // Opaque fast path (skip 4x to_premul, alpha lerp, and from_premul division).
    if p00[3] >= 1.0 && p10[3] >= 1.0 && p01[3] >= 1.0 && p11[3] >= 1.0 {
        let top0 = lerp(p00[0], p10[0], tx);
        let bot0 = lerp(p01[0], p11[0], tx);
        let top1 = lerp(p00[1], p10[1], tx);
        let bot1 = lerp(p01[1], p11[1], tx);
        let top2 = lerp(p00[2], p10[2], tx);
        let bot2 = lerp(p01[2], p11[2], tx);
        return [
            lerp(top0, bot0, ty).max(0.0),
            lerp(top1, bot1, ty).max(0.0),
            lerp(top2, bot2, ty).max(0.0),
            1.0,
        ];
    }

    let a00 = clamp01(p00[3]);
    let a10 = clamp01(p10[3]);
    let a01 = clamp01(p01[3]);
    let a11 = clamp01(p11[3]);
    let top_a = lerp(a00, a10, tx);
    let bot_a = lerp(a01, a11, tx);
    let a = clamp01(lerp(top_a, bot_a, ty));
    if a <= 1e-6 {
        return [0.0, 0.0, 0.0, 0.0];
    }
    let inv_a = 1.0 / a;
    let r = lerp(lerp(p00[0] * a00, p10[0] * a10, tx), lerp(p01[0] * a01, p11[0] * a11, tx), ty);
    let g = lerp(lerp(p00[1] * a00, p10[1] * a10, tx), lerp(p01[1] * a01, p11[1] * a11, tx), ty);
    let b = lerp(lerp(p00[2] * a00, p10[2] * a10, tx), lerp(p01[2] * a01, p11[2] * a11, tx), ty);
    [(r * inv_a).max(0.0), (g * inv_a).max(0.0), (b * inv_a).max(0.0), a]
}

#[inline(always)]
fn sample_uv_bilinear_fast(fb: &FrameBuffer, wf: f32, hf: f32, u: f32, v: f32) -> LinearRgba {
    sample_bilinear_fast(fb, clamp01(u) * wf, clamp01(v) * hf)
}

#[inline(always)]
fn center_pixel_as_bilinear(p: LinearRgba) -> LinearRgba {
    let a = clamp01(p[3]);
    if a <= 1e-6 {
        [0.0, 0.0, 0.0, 0.0]
    } else {
        [p[0].max(0.0), p[1].max(0.0), p[2].max(0.0), a]
    }
}

/// Applies one of the 12 built-in studio preset shaders directly to a [`FrameBuffer`].
pub fn apply_shader_preset(
    input: &FrameBuffer,
    preset: &ShaderPreset,
    time_s: f32,
    audio_rms: f32,
) -> Result<FrameBuffer, ShaderError> {
    let w = input.width;
    let h = input.height;
    let w_u = w as usize;
    let h_u = h as usize;
    let mut out = FrameBuffer::new(w, h)?;
    let expected = w_u * h_u;
    if input.pixels.len() < expected {
        return Err(CompositorError::PixelCountMismatch {
            expected,
            actual: input.pixels.len(),
        }
        .into());
    }
    let wf = w as f32;
    let hf = h as f32;
    let inv_w = 1.0 / wf;
    let inv_h = 1.0 / hf;
    let audio_boost = 1.0 + clamp01(audio_rms) * 0.5;
    let in_px = &input.pixels[..expected];
    let out_px = &mut out.pixels[..expected];

    match *preset {
        ShaderPreset::CrtScanline {
            scanline_density,
            scanline_intensity,
            curvature,
            phosphor_mask,
        } => {
            let curv = curvature.max(0.0);
            let intens = clamp01(scanline_intensity);
            let mask_amt = clamp01(phosphor_mask);
            let dens_omega = scanline_density.max(8.0) * (PI * 2.0);
            let m_hi = 1.0 + mask_amt;
            let m_lo = 1.0 - mask_amt * 0.5;
            let triads = [
                [m_hi, m_lo, m_lo],
                [m_lo, m_hi, m_lo],
                [m_lo, m_lo, m_hi],
            ];

            if curv == 0.0 {
                for y in 0..h_u {
                    let v = (y as f32 + 0.5) * inv_h;
                    let scan = 0.5 + 0.5 * sinf(v * dens_omega);
                    let scan_mul = 1.0 - intens * (1.0 - scan);
                    let row_start = y * w_u;
                    let in_row = &in_px[row_start..row_start + w_u];
                    let out_row = &mut out_px[row_start..row_start + w_u];
                    let mut triad = 0_usize;
                    for x in 0..w_u {
                        let p = center_pixel_as_bilinear(in_row[x]);
                        let m = triads[triad];
                        out_row[x] = [
                            (p[0] * scan_mul * m[0]).max(0.0),
                            (p[1] * scan_mul * m[1]).max(0.0),
                            (p[2] * scan_mul * m[2]).max(0.0),
                            p[3],
                        ];
                        triad += 1;
                        if triad == 3 {
                            triad = 0;
                        }
                    }
                }
            } else {
                for y in 0..h_u {
                    let v = (y as f32 + 0.5) * inv_h;
                    let cv = v * 2.0 - 1.0;
                    let cv2 = cv * cv;
                    let row_start = y * w_u;
                    let out_row = &mut out_px[row_start..row_start + w_u];
                    let mut triad = 0_usize;
                    for x in 0..w_u {
                        let u = (x as f32 + 0.5) * inv_w;
                        let cu = u * 2.0 - 1.0;
                        let warp = 1.0 + curv * (cu * cu + cv2);
                        let wu = (cu * warp) * 0.5 + 0.5;
                        let wv = (cv * warp) * 0.5 + 0.5;
                        if wu < 0.0 || wu > 1.0 || wv < 0.0 || wv > 1.0 {
                            out_row[x] = [0.0, 0.0, 0.0, 1.0];
                        } else {
                            let p = sample_uv_bilinear_fast(input, wf, hf, wu, wv);
                            let scan = 0.5 + 0.5 * sinf(wv * dens_omega);
                            let scan_mul = 1.0 - intens * (1.0 - scan);
                            let m = triads[triad];
                            out_row[x] = [
                                (p[0] * scan_mul * m[0]).max(0.0),
                                (p[1] * scan_mul * m[1]).max(0.0),
                                (p[2] * scan_mul * m[2]).max(0.0),
                                p[3],
                            ];
                        }
                        triad += 1;
                        if triad == 3 {
                            triad = 0;
                        }
                    }
                }
            }
        }
        ShaderPreset::ChromaticAberration { offset_px, radial } => {
            let off = offset_px * audio_boost;
            let off_w = off * inv_w;
            let off_h = off * inv_h;
            if radial {
                let scale_u = 2.0 * off_w;
                let scale_v = 2.0 * off_h;
                for y in 0..h_u {
                    let v = (y as f32 + 0.5) * inv_h;
                    let dv = (v - 0.5) * scale_v;
                    let vr = v + dv;
                    let vb = v - dv;
                    let row_start = y * w_u;
                    let in_row = &in_px[row_start..row_start + w_u];
                    let out_row = &mut out_px[row_start..row_start + w_u];
                    for x in 0..w_u {
                        let u = (x as f32 + 0.5) * inv_w;
                        let du = (u - 0.5) * scale_u;
                        let pr = sample_uv_bilinear_fast(input, wf, hf, u + du, vr);
                        let pg = center_pixel_as_bilinear(in_row[x]);
                        let pb = sample_uv_bilinear_fast(input, wf, hf, u - du, vb);
                        out_row[x] = [pr[0], pg[1], pb[2], pg[3]];
                    }
                }
            } else {
                for y in 0..h_u {
                    let v = (y as f32 + 0.5) * inv_h;
                    let row_start = y * w_u;
                    let in_row = &in_px[row_start..row_start + w_u];
                    let out_row = &mut out_px[row_start..row_start + w_u];
                    for x in 0..w_u {
                        let u = (x as f32 + 0.5) * inv_w;
                        let pr = sample_uv_bilinear_fast(input, wf, hf, u + off_w, v);
                        let pg = center_pixel_as_bilinear(in_row[x]);
                        let pb = sample_uv_bilinear_fast(input, wf, hf, u - off_w, v);
                        out_row[x] = [pr[0], pg[1], pb[2], pg[3]];
                    }
                }
            }
        }
        ShaderPreset::GlitchBlock {
            block_size_px,
            intensity,
            seed,
        } => {
            let bs = block_size_px.max(2.0);
            let t_tick = floorf(time_s * 12.0) as i32;
            let t_tick_31 = t_tick.wrapping_mul(31);
            let intens = clamp01(intensity) * audio_boost;
            let thresh = 1.0 - intens * 0.45;
            let shift_scale = 0.18 * intens;
            let seed_i = seed as i32;

            for y in 0..h_u {
                let v = (y as f32 + 0.5) * inv_h;
                let by = floorf(y as f32 / bs) as i32;
                let by_key = by.wrapping_add(t_tick_31);
                let row_start = y * w_u;
                let in_row = &in_px[row_start..row_start + w_u];
                let out_row = &mut out_px[row_start..row_start + w_u];

                let mut x = 0_usize;
                while x < w_u {
                    let bx = floorf(x as f32 / bs) as i32;
                    let mut x_end = (((bx as f32 + 1.0) * bs) as i64).clamp((x + 1) as i64, w_u as i64) as usize;
                    while x_end > x + 1 && floorf((x_end - 1) as f32 / bs) as i32 != bx {
                        x_end -= 1;
                    }
                    while x_end < w_u && floorf(x_end as f32 / bs) as i32 == bx {
                        x_end += 1;
                    }

                    let hval = hash2d(bx ^ seed_i, by_key);
                    if hval > thresh {
                        let shift_u = (hash2d(by.wrapping_add(t_tick), seed_i) - 0.5) * shift_scale;
                        for px in x..x_end {
                            let u = (px as f32 + 0.5) * inv_w;
                            let us = u + shift_u;
                            let pr = sample_uv_bilinear_fast(input, wf, hf, fract(us + 0.015), v);
                            let pg = sample_uv_bilinear_fast(input, wf, hf, fract(us), v);
                            let pb = sample_uv_bilinear_fast(input, wf, hf, fract(us - 0.015), v);
                            out_row[px] = [pr[0], pg[1], pb[2], pg[3]];
                        }
                    } else {
                        out_row[x..x_end].copy_from_slice(&in_row[x..x_end]);
                    }
                    x = x_end;
                }
            }
        }
        ShaderPreset::Halftone {
            cell_size_px,
            angle_deg,
            contrast,
        } => {
            let cell = cell_size_px.max(2.0);
            let inv_cell = 1.0 / cell;
            let rad = deg_to_rad(angle_deg);
            let c_inv = cosf(rad) * inv_cell;
            let s_inv = sinf(rad) * inv_cell;
            let cont = contrast.max(0.2);
            const INV_HALFTONE_SPAN: f32 = 1.0 / 0.16;

            for y in 0..h_u {
                let yf = y as f32;
                let mut rxc = -yf * s_inv;
                let mut ryc = yf * c_inv;
                let row_start = y * w_u;
                let in_row = &in_px[row_start..row_start + w_u];
                let out_row = &mut out_px[row_start..row_start + w_u];
                for x in 0..w_u {
                    let px = in_row[x];
                    let gx = fract(rxc) - 0.5;
                    let gy = fract(ryc) - 0.5;
                    rxc += c_inv;
                    ryc += s_inv;
                    let dist = sqrtf(gx * gx + gy * gy) * 1.414_213_5;
                    let luma = clamp01((rec709_luma([px[0], px[1], px[2]]) - 0.5) * cont + 0.5);
                    let dot_r = sqrtf(luma);
                    let mask = smoothstep_inv(dot_r - 0.08, INV_HALFTONE_SPAN, dist);
                    let k = 1.0 - mask;
                    out_row[x] = [px[0] * k, px[1] * k, px[2] * k, px[3]];
                }
            }
        }
        ShaderPreset::FrostedGlass { radius_px, jitter } => {
            let rad = radius_px.max(0.5);
            let jit_rad = rad * clamp01(jitter) * 2.0;
            let d = 0.7 * rad;
            for y in 0..h_u {
                let yi = y as i32;
                let yi73 = yi.wrapping_add(73);
                let base_y = y as f32 + 0.5;
                let row_start = y * w_u;
                let out_row = &mut out_px[row_start..row_start + w_u];
                for x in 0..w_u {
                    let xi = x as i32;
                    let n1 = (hash2d(xi, yi) - 0.5) * jit_rad;
                    let n2 = (hash2d(xi.wrapping_add(19), yi73) - 0.5) * jit_rad;
                    let cx = (x as f32 + 0.5) + n1;
                    let cy = base_y + n2;
                    let p0 = sample_bilinear_fast(input, cx - d, cy - d);
                    let p1 = sample_bilinear_fast(input, cx + d, cy - d);
                    let p2 = sample_bilinear_fast(input, cx - d, cy + d);
                    let p3 = sample_bilinear_fast(input, cx + d, cy + d);
                    let p4 = sample_bilinear_fast(input, cx, cy);
                    out_row[x] = [
                        (p0[0] + p1[0] + p2[0] + p3[0] + p4[0]) * 0.2,
                        (p0[1] + p1[1] + p2[1] + p3[1] + p4[1]) * 0.2,
                        (p0[2] + p1[2] + p2[2] + p3[2] + p4[2]) * 0.2,
                        (p0[3] + p1[3] + p2[3] + p3[3] + p4[3]) * 0.2,
                    ];
                }
            }
        }
        ShaderPreset::Pixelate { pixel_size } => {
            let ps = pixel_size.max(1) as usize;
            let half_ps = ps / 2;
            let mut y0 = 0_usize;
            while y0 < h_u {
                let y1 = (y0 + ps).min(h_u);
                let by = (y0 + half_ps).min(h_u - 1);
                let src_row = &in_px[by * w_u..by * w_u + w_u];

                for y in y0..y1 {
                    let out_row = &mut out_px[y * w_u..y * w_u + w_u];
                    let mut x0 = 0_usize;
                    while x0 < w_u {
                        let x1 = (x0 + ps).min(w_u);
                        let bx = (x0 + half_ps).min(w_u - 1);
                        out_row[x0..x1].fill(src_row[bx]);
                        x0 = x1;
                    }
                }
                y0 = y1;
            }
        }
        ShaderPreset::Vignette {
            radius,
            softness,
            strength,
        } => {
            let rad = radius.max(0.05);
            let soft = softness.max(0.01);
            let inv_span = 1.0 / soft;
            let str_k = clamp01(strength);
            let edge0 = rad - soft * 0.5;
            let edge1 = rad + soft * 0.5;
            // d = 2 * sqrt(nx^2 + ny^2), so compare r^2 against (edge * 0.5)^2 to skip sqrtf outside transition.
            let e0_sq = if edge0 > 0.0 {
                let h = edge0 * 0.5;
                h * h
            } else {
                -1.0
            };
            let e1_half = edge1.max(0.0) * 0.5;
            let e1_sq = e1_half * e1_half;
            let vig_min = 1.0 - str_k;

            for y in 0..h_u {
                let ny = (y as f32 + 0.5) * inv_h - 0.5;
                let ny2 = ny * ny;
                let row_start = y * w_u;
                let in_row = &in_px[row_start..row_start + w_u];
                let out_row = &mut out_px[row_start..row_start + w_u];
                for x in 0..w_u {
                    let nx = (x as f32 + 0.5) * inv_w - 0.5;
                    let r2 = nx * nx + ny2;
                    let p = in_row[x];
                    let vig = if r2 <= e0_sq {
                        1.0
                    } else if r2 >= e1_sq {
                        vig_min
                    } else {
                        let d = sqrtf(r2) * 2.0;
                        1.0 - str_k * smoothstep_inv(edge0, inv_span, d)
                    };
                    out_row[x] = [p[0] * vig, p[1] * vig, p[2] * vig, p[3]];
                }
            }
        }
        ShaderPreset::FilmGrain {
            amount,
            grain_size,
            luma_response,
        } => {
            let gs = grain_size.max(1.0);
            let amt = amount.max(0.0) * audio_boost * 2.0;
            let lr = clamp01(luma_response);
            let frame_seed = floorf(time_s * 24.0) as i32;
            let seed_x = frame_seed.wrapping_mul(131);
            let seed_y = frame_seed.wrapping_mul(17);
            let inv_gs = 1.0 / gs;

            for y in 0..h_u {
                let gy = (floorf(y as f32 * inv_gs) as i32).wrapping_add(seed_y);
                let row_start = y * w_u;
                let in_row = &in_px[row_start..row_start + w_u];
                let out_row = &mut out_px[row_start..row_start + w_u];
                for x in 0..w_u {
                    let gx = (floorf(x as f32 * inv_gs) as i32).wrapping_add(seed_x);
                    let p = in_row[x];
                    let n = hash2d(gx, gy) - 0.5;
                    let y_val = clamp01(rec709_luma([p[0], p[1], p[2]]));
                    let weight = lerp(1.0, 1.0 - 0.6 * absf(y_val - 0.5) * 2.0, lr);
                    let delta = n * amt * weight;
                    out_row[x] = [
                        (p[0] + delta).max(0.0),
                        (p[1] + delta).max(0.0),
                        (p[2] + delta).max(0.0),
                        p[3],
                    ];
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
            const INV_EDGE_SPAN: f32 = 1.0 / 0.15;

            // Rolling 3-row luma ring buffer computes rec709_luma 1x per pixel instead of 8x.
            let mut row_prev = alloc::vec![0.0_f32; w_u];
            let mut row_curr = alloc::vec![0.0_f32; w_u];
            let mut row_next = alloc::vec![0.0_f32; w_u];
            let fill_luma = |y_idx: usize, dst: &mut [f32]| {
                let row = &in_px[y_idx * w_u..y_idx * w_u + w_u];
                for (d, p) in dst.iter_mut().zip(row.iter()) {
                    *d = rec709_luma([p[0], p[1], p[2]]);
                }
            };
            fill_luma(0, &mut row_curr);
            row_prev.copy_from_slice(&row_curr);
            fill_luma(1.min(h_u - 1), &mut row_next);

            for y in 0..h_u {
                let row_start = y * w_u;
                let in_row = &in_px[row_start..row_start + w_u];
                let out_row = &mut out_px[row_start..row_start + w_u];
                let last_x = w_u - 1;
                for x in 0..w_u {
                    let xl = x.saturating_sub(1);
                    let xr = (x + 1).min(last_x);
                    let tl = row_prev[xl];
                    let t = row_prev[x];
                    let tr = row_prev[xr];
                    let l = row_curr[xl];
                    let r = row_curr[xr];
                    let bl = row_next[xl];
                    let b = row_next[x];
                    let br = row_next[xr];

                    let gx = (tr + 2.0 * r + br) - (tl + 2.0 * l + bl);
                    let gy = (bl + 2.0 * b + br) - (tl + 2.0 * t + tr);
                    let mag = sqrtf(gx * gx + gy * gy);
                    let edge = smoothstep_inv(thresh, INV_EDGE_SPAN, mag) * intens;
                    let base = in_row[x];
                    out_row[x] = [
                        base[0] + glow_color[0] * edge,
                        base[1] + glow_color[1] * edge,
                        base[2] + glow_color[2] * edge,
                        base[3],
                    ];
                }

                if y + 1 < h_u {
                    core::mem::swap(&mut row_prev, &mut row_curr);
                    core::mem::swap(&mut row_curr, &mut row_next);
                    let next_y = (y + 2).min(h_u - 1);
                    if y + 2 < h_u {
                        fill_luma(next_y, &mut row_next);
                    } else {
                        row_next.copy_from_slice(&row_curr);
                    }
                }
            }
        }
        ShaderPreset::KaleidoscopeMirror {
            segments,
            rotation_deg,
            zoom,
        } => {
            let segs = segments.max(2) as f32;
            const TWO_PI: f32 = 2.0 * PI;
            const INV_TWO_PI: f32 = 1.0 / (2.0 * PI);
            let sector = TWO_PI / segs;
            let inv_sector = segs * INV_TWO_PI;
            let rot = deg_to_rad(rotation_deg) + time_s * 0.25;
            let inv_zm = 1.0 / zoom.max(0.1);
            let step_u = inv_w * inv_zm;

            for y in 0..h_u {
                let ny = ((y as f32 + 0.5) * inv_h - 0.5) * inv_zm;
                let ny2 = ny * ny;
                let mut nx = (0.5 * inv_w - 0.5) * inv_zm;
                let row_start = y * w_u;
                let out_row = &mut out_px[row_start..row_start + w_u];
                for x in 0..w_u {
                    let r = sqrtf(nx * nx + ny2);
                    let mut ang = atan2f(ny, nx) + rot;
                    nx += step_u;
                    if ang < 0.0 {
                        ang += TWO_PI * (floorf(-ang * INV_TWO_PI) + 1.0);
                    }
                    let idx = floorf(ang * inv_sector) as i32;
                    let mut local = ang - (idx as f32) * sector;
                    if (idx & 1) != 0 {
                        local = sector - local;
                    }
                    let su = 0.5 + r * cosf(local);
                    let sv = 0.5 + r * sinf(local);
                    out_row[x] = sample_uv_bilinear_fast(input, wf, hf, su, sv);
                }
            }
        }
        ShaderPreset::ThermalVision {
            contrast,
            palette_shift,
        } => {
            let cont = contrast.max(0.2);
            let bias = 0.5 + palette_shift;
            for (&p, dst) in in_px.iter().zip(out_px.iter_mut()) {
                let luma = rec709_luma([p[0], p[1], p[2]]);
                let t = clamp01((luma - 0.5) * cont + bias);
                let rgb = thermal_ramp(t);
                *dst = [rgb[0], rgb[1], rgb[2], p[3]];
            }
        }
        ShaderPreset::VhsTracking {
            wobble_px,
            band_y,
            noise_amount,
            chroma_bleed_px,
        } => {
            let wobble = wobble_px * audio_boost * inv_w;
            let band_center = fract(band_y + time_s * 0.15);
            let bleed_u = chroma_bleed_px * inv_w;
            let tick = floorf(time_s * 30.0) as i32;
            let tick_97 = tick.wrapping_mul(97);
            let time_phase = time_s * 18.0;
            const INV_BAND_SPAN: f32 = 1.0 / 0.08;

            for y in 0..h_u {
                let v = (y as f32 + 0.5) * inv_h;
                let dv_band = absf(v - band_center);
                let dist_band = dv_band.min(1.0 - dv_band);
                let band_mask = 1.0 - smoothstep_inv(0.0, INV_BAND_SPAN, dist_band);
                let row_jitter =
                    (sinf(v * 60.0 + time_phase) * 0.4 + (hash2d(y as i32, tick) - 0.5) * 1.2)
                        * wobble
                        * (0.25 + 0.75 * band_mask);
                let noise_mul = noise_amount * band_mask;
                let row_start = y * w_u;
                let out_row = &mut out_px[row_start..row_start + w_u];

                if noise_mul == 0.0 {
                    for x in 0..w_u {
                        let u = (x as f32 + 0.5) * inv_w + row_jitter;
                        let pr = sample_uv_bilinear_fast(input, wf, hf, u + bleed_u, v);
                        let pg = sample_uv_bilinear_fast(input, wf, hf, u, v);
                        let pb = sample_uv_bilinear_fast(input, wf, hf, u - bleed_u, v);
                        out_row[x] = [pr[0].max(0.0), pg[1].max(0.0), pb[2].max(0.0), pg[3]];
                    }
                } else {
                    let y_seed = (y as i32).wrapping_add(tick_97);
                    for x in 0..w_u {
                        let u = (x as f32 + 0.5) * inv_w + row_jitter;
                        let pr = sample_uv_bilinear_fast(input, wf, hf, u + bleed_u, v);
                        let pg = sample_uv_bilinear_fast(input, wf, hf, u, v);
                        let pb = sample_uv_bilinear_fast(input, wf, hf, u - bleed_u, v);
                        let snow = (hash2d(x as i32, y_seed) - 0.5) * noise_mul;
                        out_row[x] = [
                            (pr[0] + snow).max(0.0),
                            (pg[1] + snow).max(0.0),
                            (pb[2] + snow).max(0.0),
                            pg[3],
                        ];
                    }
                }
            }
        }
    }

    Ok(out)
}

#[inline(always)]
fn thermal_ramp(t: f32) -> [f32; 3] {
    let t = clamp01(t);
    if t < 0.25 {
        let k = t * 4.0;
        [lerp(0.02, 0.15, k), 0.02, lerp(0.15, 0.65, k)]
    } else if t < 0.5 {
        let k = (t - 0.25) * 4.0;
        [lerp(0.15, 0.82, k), lerp(0.02, 0.08, k), lerp(0.65, 0.18, k)]
    } else if t < 0.75 {
        let k = (t - 0.5) * 4.0;
        [lerp(0.82, 0.98, k), lerp(0.08, 0.65, k), lerp(0.18, 0.02, k)]
    } else {
        let k = (t - 0.75) * 4.0;
        [lerp(0.98, 1.0, k), lerp(0.65, 1.0, k), lerp(0.02, 0.85, k)]
    }
}
