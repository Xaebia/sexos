// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Minimal 3D vector math, orthonormal basis, microfacet GGX, Fresnel, and ACES tonemapping.

use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub};

pub const PI: f32 = std::f32::consts::PI;
pub const INV_PI: f32 = std::f32::consts::FRAC_1_PI;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    #[inline]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub const fn splat(v: f32) -> Self {
        Self { x: v, y: v, z: v }
    }

    pub const ZERO: Self = Self::new(0.0, 0.0, 0.0);
    pub const ONE: Self = Self::new(1.0, 1.0, 1.0);

    #[inline]
    pub fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    #[inline]
    pub fn cross(self, rhs: Self) -> Self {
        Self::new(
            self.y * rhs.z - self.z * rhs.y,
            self.z * rhs.x - self.x * rhs.z,
            self.x * rhs.y - self.y * rhs.x,
        )
    }

    #[inline]
    pub fn len_sq(self) -> f32 {
        self.dot(self)
    }

    #[inline]
    pub fn len(self) -> f32 {
        self.len_sq().sqrt()
    }

    #[inline]
    pub fn normalize(self) -> Self {
        let l = self.len();
        if l > 1e-8 {
            self * (1.0 / l)
        } else {
            Self::ZERO
        }
    }

    #[inline]
    pub fn hadamard(self, rhs: Self) -> Self {
        Self::new(self.x * rhs.x, self.y * rhs.y, self.z * rhs.z)
    }

    #[inline]
    pub fn min(self, rhs: Self) -> Self {
        Self::new(self.x.min(rhs.x), self.y.min(rhs.y), self.z.min(rhs.z))
    }

    #[inline]
    pub fn max(self, rhs: Self) -> Self {
        Self::new(self.x.max(rhs.x), self.y.max(rhs.y), self.z.max(rhs.z))
    }

    #[inline]
    pub fn max_component(self) -> f32 {
        self.x.max(self.y).max(self.z)
    }

    #[inline]
    pub fn luminance(self) -> f32 {
        0.2126 * self.x + 0.7152 * self.y + 0.0722 * self.z
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }

    #[inline]
    pub fn component(self, axis: usize) -> f32 {
        match axis {
            0 => self.x,
            1 => self.y,
            _ => self.z,
        }
    }

    #[inline]
    pub fn reflect(self, n: Self) -> Self {
        self - n * (2.0 * self.dot(n))
    }

    #[inline]
    pub fn refract(uv: Self, n: Self, etai_over_etat: f32) -> Option<Self> {
        let cos_theta = (-uv).dot(n).min(1.0);
        let r_out_perp = (uv + n * cos_theta) * etai_over_etat;
        let k = 1.0 - r_out_perp.len_sq();
        if k < 0.0 {
            None
        } else {
            let r_out_parallel = n * (-k.sqrt());
            Some((r_out_perp + r_out_parallel).normalize())
        }
    }
}

impl Add for Vec3 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl AddAssign for Vec3 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
        self.z += rhs.z;
    }
}

impl Sub for Vec3 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}

impl Mul<f32> for Vec3 {
    type Output = Self;
    #[inline]
    fn mul(self, s: f32) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }
}

impl Div<f32> for Vec3 {
    type Output = Self;
    #[inline]
    fn div(self, s: f32) -> Self {
        let inv = 1.0 / s;
        self * inv
    }
}

impl Neg for Vec3 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Ray {
    pub orig: Vec3,
    pub dir: Vec3,
    pub inv_dir: Vec3,
}

impl Ray {
    #[inline]
    pub fn new(orig: Vec3, dir: Vec3) -> Self {
        let d = dir.normalize();
        let inv_dir = Vec3::new(
            if d.x.abs() > 1e-8 { 1.0 / d.x } else { f32::INFINITY.copysign(d.x) },
            if d.y.abs() > 1e-8 { 1.0 / d.y } else { f32::INFINITY.copysign(d.y) },
            if d.z.abs() > 1e-8 { 1.0 / d.z } else { f32::INFINITY.copysign(d.z) },
        );
        Self { orig, dir: d, inv_dir }
    }

    #[inline]
    pub fn at(self, t: f32) -> Vec3 {
        self.orig + self.dir * t
    }
}

/// Branchless Duff-et-al. orthonormal basis from unit normal `n`.
#[inline]
pub fn onb(n: Vec3) -> (Vec3, Vec3) {
    let sign = 1.0f32.copysign(n.z);
    let a = -1.0 / (sign + n.z);
    let b = n.x * n.y * a;
    let t = Vec3::new(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x);
    let bt = Vec3::new(b, sign + n.y * n.y * a, -n.y);
    (t, bt)
}

#[inline]
pub fn cosine_sample_hemisphere(n: Vec3, u1: f32, u2: f32) -> (Vec3, f32) {
    let r = u1.sqrt();
    let phi = 2.0 * PI * u2;
    let lx = r * phi.cos();
    let ly = r * phi.sin();
    let lz = (1.0 - u1).max(0.0).sqrt();
    let (t, b) = onb(n);
    let dir = (t * lx + b * ly + n * lz).normalize();
    let pdf = (lz * INV_PI).max(1e-6);
    (dir, pdf)
}

#[inline]
pub fn schlick_fresnel_scalar(cos_theta: f32, ior: f32) -> f32 {
    let mut r0 = (1.0 - ior) / (1.0 + ior);
    r0 *= r0;
    let x = (1.0 - cos_theta.clamp(0.0, 1.0)).max(0.0);
    let x2 = x * x;
    r0 + (1.0 - r0) * x2 * x2 * x
}

#[inline]
pub fn schlick_fresnel_rgb(cos_theta: f32, f0: Vec3) -> Vec3 {
    let x = (1.0 - cos_theta.clamp(0.0, 1.0)).max(0.0);
    let x2 = x * x;
    let p5 = x2 * x2 * x;
    f0 + (Vec3::ONE - f0) * p5
}

#[inline]
pub fn ggx_d(ndh: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    a2 / (PI * denom * denom).max(1e-8)
}

#[inline]
pub fn smith_g1(ndx: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let ndx_c = ndx.max(1e-5);
    (2.0 * ndx_c) / (ndx_c + (a2 + (1.0 - a2) * ndx_c * ndx_c).sqrt()).max(1e-6)
}

/// Importance-sample GGX half-vector around `n`.
#[inline]
pub fn sample_ggx_half(n: Vec3, alpha: f32, u1: f32, u2: f32) -> Vec3 {
    let a2 = alpha * alpha;
    let phi = 2.0 * PI * u1;
    let cos_theta = ((1.0 - u2) / (1.0 + (a2 - 1.0) * u2)).max(0.0).sqrt();
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    let (t, b) = onb(n);
    (t * (sin_theta * phi.cos()) + b * (sin_theta * phi.sin()) + n * cos_theta).normalize()
}

#[inline]
pub fn ggx_pdf_wi(n: Vec3, wo: Vec3, wi: Vec3, alpha: f32) -> f32 {
    let h = (wo + wi).normalize();
    let ndh = n.dot(h).max(0.0);
    let vdh = wo.dot(h).max(1e-5);
    (ggx_d(ndh, alpha) * ndh) / (4.0 * vdh).max(1e-6)
}

/// Power-heuristic MIS weight (`beta = 2`) for two PDFs.
#[inline]
pub fn mis_power_heuristic(pdf_a: f32, pdf_b: f32) -> f32 {
    let a2 = pdf_a * pdf_a;
    let b2 = pdf_b * pdf_b;
    let d = a2 + b2;
    if d > 1e-12 {
        a2 / d
    } else {
        0.0
    }
}

/// Narkowicz ACES filmic approximation followed by sRGB OETF.
#[inline]
pub fn tonemap_aces_srgb(rgb: Vec3, exposure: f32) -> [u8; 3] {
    fn channel(x: f32) -> u8 {
        let v = x.max(0.0);
        let mapped = ((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14)).clamp(0.0, 1.0);
        let srgb = if mapped <= 0.003_130_8 {
            12.92 * mapped
        } else {
            1.055 * mapped.powf(1.0 / 2.4) - 0.055
        };
        (srgb * 255.0 + 0.5).clamp(0.0, 255.0) as u8
    }
    [
        channel(rgb.x * exposure),
        channel(rgb.y * exposure),
        channel(rgb.z * exposure),
    ]
}

#[inline]
pub fn rgb_to_srgb_bytes(rgb: Vec3) -> [u8; 3] {
    [
        (rgb.x.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (rgb.y.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (rgb.z.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
    ]
}
