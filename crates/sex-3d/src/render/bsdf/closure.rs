// SPDX-License-Identifier: GPL-3.0-only
//! BSDF closures produced by shader node trees, after Cycles' closure set
//! (`kernel/closure/bsdf_*.h`): Lambert/Oren-Nayar diffuse, translucent,
//! anisotropic GGX reflection with dielectric, F82-tint conductor or constant
//! Fresnel (plus energy compensation for multiple scattering), rough and
//! smooth dielectric glass/refraction, Charlie sheen, toon, and transparency.
//!
//! A [`ClosureBsdf`] is a weighted sum of lobes. It is sampled with one-sample
//! MIS over the lobes: a lobe is picked in proportion to its estimated albedo
//! times its weight, a direction is drawn from it, and the result is weighted
//! by the full sum of all smooth lobes' values over the sum of their pdfs.
//! `eval` returns `f * |cos|`, so lobes may each have their own normal.
use super::{fresnel_dielectric, reflect, BsdfSample, L_DIFFUSE, L_GLOSSY, L_REFLECT, L_SINGULAR, L_TRANSMIT, L_TRANSPARENT};
use crate::math::Vec3;
use crate::render::luminance;
use crate::render::rng::Rng;
use crate::render::sampling::{cosine_hemisphere, onb};
use core::f32::consts::{FRAC_1_PI, PI, TAU};
use core::ops::{Deref, DerefMut};
use std::sync::OnceLock;

/// Below this alpha a glass or refraction lobe is a perfect (delta) interface.
const SINGULAR_ALPHA: f32 = 2e-3;
/// Reflection lobes never go below this alpha (they stay non-delta, like the
/// legacy material).
const MIN_ALPHA: f32 = 1e-3;
/// Inline capacity for lobe lists (covers full Principled BSDF with zero heap
/// allocations per shading hit).
pub(crate) const INLINE_LOBES: usize = 6;

/// Thin-film interference over a lobe's Fresnel term.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ThinFilm {
    /// Nanometres.
    pub thickness: f32,
    pub ior: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Fresnel {
    /// No Fresnel: the lobe weight is the reflectance (Glossy BSDF).
    Constant,
    /// Dielectric reflection for relative IOR `eta`, tinted.
    Dielectric { eta: f32, tint: Vec3 },
    /// Conductor with Cycles' F82-tint model: Schlick from `f0`, less `b`.
    Conductor { f0: Vec3, b: Vec3 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum LobeKind {
    /// Oren-Nayar with `a`, `b` (Lambert when `b` is 0).
    Diffuse { a: f32, b: f32 },
    Translucent,
    /// GGX reflection; `t` is the anisotropy tangent.
    Reflection { t: Vec3, ax: f32, ay: f32, fresnel: Fresnel, film: Option<ThinFilm>, energy: Vec3 },
    /// GGX dielectric interface: reflection and refraction (or refraction
    /// only). `eta` = IOR behind / IOR in front of the normal.
    Glass { alpha: f32, eta: f32, tint_r: Vec3, tint_t: Vec3, refract_only: bool },
    /// Charlie sheen with alpha `r`.
    Sheen { r: f32 },
    /// Toon: hard-edged cone around the normal or the mirror direction.
    Toon { max_angle: f32, smooth: f32, glossy: bool },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Lobe {
    pub weight: Vec3,
    /// Unit normal facing the outgoing direction's side.
    pub n: Vec3,
    pub kind: LobeKind,
}

const EMPTY_LOBE: Lobe = Lobe { weight: Vec3::ZERO, n: Vec3::Z, kind: LobeKind::Translucent };

/// Stack-allocated small list of [`Lobe`]s (spills to heap only above
/// [`INLINE_LOBES`]). Eliminates per-hit `Vec<Lobe>` heap allocation.
#[derive(Clone, Debug)]
pub(crate) enum LobeList {
    Inline { data: [Lobe; INLINE_LOBES], len: u8 },
    Heap(Vec<Lobe>),
}

impl Default for LobeList {
    #[inline(always)]
    fn default() -> Self {
        LobeList::Inline { data: [EMPTY_LOBE; INLINE_LOBES], len: 0 }
    }
}

impl LobeList {
    #[inline(always)]
    pub fn push(&mut self, lobe: Lobe) {
        match self {
            LobeList::Inline { data, len } => {
                let n = *len as usize;
                if n < INLINE_LOBES {
                    data[n] = lobe;
                    *len = (n + 1) as u8;
                } else {
                    let mut v = Vec::with_capacity(INLINE_LOBES * 2);
                    v.extend_from_slice(&data[..n]);
                    v.push(lobe);
                    *self = LobeList::Heap(v);
                }
            }
            LobeList::Heap(v) => v.push(lobe),
        }
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[Lobe] {
        match self {
            LobeList::Inline { data, len } => &data[..*len as usize],
            LobeList::Heap(v) => v.as_slice(),
        }
    }

    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [Lobe] {
        match self {
            LobeList::Inline { data, len } => &mut data[..*len as usize],
            LobeList::Heap(v) => v.as_mut_slice(),
        }
    }
}

impl Deref for LobeList {
    type Target = [Lobe];
    #[inline(always)]
    fn deref(&self) -> &[Lobe] {
        self.as_slice()
    }
}

impl DerefMut for LobeList {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [Lobe] {
        self.as_mut_slice()
    }
}

impl<'a> IntoIterator for &'a LobeList {
    type Item = &'a Lobe;
    type IntoIter = core::slice::Iter<'a, Lobe>;
    #[inline(always)]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl From<Vec<Lobe>> for LobeList {
    #[inline]
    fn from(v: Vec<Lobe>) -> Self {
        if v.len() <= INLINE_LOBES {
            let mut data = [EMPTY_LOBE; INLINE_LOBES];
            data[..v.len()].copy_from_slice(&v);
            LobeList::Inline { data, len: v.len() as u8 }
        } else {
            LobeList::Heap(v)
        }
    }
}

/// Stack-allocated small selection-weight list matching [`LobeList`].
#[derive(Clone, Debug)]
enum SelList {
    Inline { data: [f32; INLINE_LOBES], len: u8 },
    Heap(Vec<f32>),
}

impl Default for SelList {
    #[inline(always)]
    fn default() -> Self {
        SelList::Inline { data: [0.0; INLINE_LOBES], len: 0 }
    }
}

impl Deref for SelList {
    type Target = [f32];
    #[inline(always)]
    fn deref(&self) -> &[f32] {
        match self {
            SelList::Inline { data, len } => &data[..*len as usize],
            SelList::Heap(v) => v.as_slice(),
        }
    }
}

// ---------------------------------------------------------------------------
// Microfacet helpers (anisotropic and isotropic GGX)

#[inline(always)]
fn schlick5(m: f32) -> f32 {
    let m2 = m * m;
    m2 * m2 * m
}

#[inline(always)]
fn d_aniso(h: Vec3, ax: f32, ay: f32) -> f32 {
    if h.z <= 0.0 {
        return 0.0;
    }
    let hx = h.x / ax;
    let hy = h.y / ay;
    let t = hx * hx + hy * hy + h.z * h.z;
    1.0 / (PI * ax * ay * t * t)
}

#[inline(always)]
fn d_iso(hz: f32, a2: f32) -> f32 {
    if hz <= 0.0 {
        return 0.0;
    }
    let d = hz * hz * (a2 - 1.0) + 1.0;
    a2 / (PI * d * d)
}

#[inline(always)]
fn lambda_aniso(w: Vec3, ax: f32, ay: f32) -> f32 {
    let z2 = w.z * w.z;
    if z2 <= 0.0 {
        return f32::INFINITY;
    }
    let wx = ax * w.x;
    let wy = ay * w.y;
    let t = (wx * wx + wy * wy) / z2;
    0.5 * ((1.0 + t).sqrt() - 1.0)
}

#[inline(always)]
fn lambda_iso(z: f32, a2: f32) -> f32 {
    let z2 = z * z;
    if z2 <= 0.0 {
        return f32::INFINITY;
    }
    let t = a2 * (1.0 - z2).max(0.0) / z2;
    0.5 * ((1.0 + t).sqrt() - 1.0)
}

/// Visible-normal sample (Heitz 2018) for `wo` with `wo.z > 0`.
#[inline]
fn sample_vndf_aniso(wo: Vec3, ax: f32, ay: f32, u1: f32, u2: f32) -> Vec3 {
    let vh = Vec3::new(ax * wo.x, ay * wo.y, wo.z).normalize();
    let lensq = vh.x * vh.x + vh.y * vh.y;
    let t1 = if lensq > 0.0 { Vec3::new(-vh.y, vh.x, 0.0) * (1.0 / lensq.sqrt()) } else { Vec3::X };
    let t2 = vh.cross(t1);
    let r = u1.sqrt();
    let (sin_phi, cos_phi) = (TAU * u2).sin_cos();
    let p1 = r * cos_phi;
    let s = 0.5 * (1.0 + vh.z);
    let p2 = (1.0 - s) * (1.0 - p1 * p1).max(0.0).sqrt() + s * r * sin_phi;
    let nh = t1 * p1 + t2 * p2 + vh * (1.0 - p1 * p1 - p2 * p2).max(0.0).sqrt();
    Vec3::new(ax * nh.x, ay * nh.y, nh.z.max(1e-6)).normalize()
}

#[inline(always)]
fn schlick_f82(cos: f32, f0: Vec3, b: Vec3) -> Vec3 {
    let m = (1.0 - cos).clamp(0.0, 1.0);
    let m5 = schlick5(m);
    let fs = f0 + (Vec3::ONE - f0) * m5;
    let v = fs - b * (cos * m5 * m);
    Vec3::new(v.x.clamp(0.0, 1.0), v.y.clamp(0.0, 1.0), v.z.clamp(0.0, 1.0))
}

const F82_F: f32 = 6.0 / 7.0;
const F82_F5: f32 = F82_F * F82_F * F82_F * F82_F * F82_F;
const F82_INV_SCALE: f32 = 7.0 / (F82_F5 * F82_F);

/// Cycles' F82-tint factor `b` for base colour `f0` and tint.
#[inline(always)]
pub(crate) fn f82_tint_b(f0: Vec3, tint: Vec3) -> Vec3 {
    let fs = f0 + (Vec3::ONE - f0) * F82_F5;
    fs.mul_elem(Vec3::ONE - tint) * F82_INV_SCALE
}

/// Hemispherical average of the dielectric Fresnel term (Kulla-Conty fit).
#[inline(always)]
pub(crate) fn fresnel_avg(eta: f32) -> f32 {
    if eta >= 1.0 {
        (eta - 1.0) / (4.08567 + 1.00071 * eta)
    } else {
        let e = 1.0 / eta;
        1.0 - (1.0 - (e - 1.0) / (4.08567 + 1.00071 * e)) / (e * e)
    }
}

const INV_LAMBDA_R: f32 = 1.0 / 650.0;
const INV_LAMBDA_G: f32 = 1.0 / 510.0;
const INV_LAMBDA_B: f32 = 1.0 / 475.0;

#[inline(always)]
fn airy_combine(r12s: f32, r12s2: f32, r12p: f32, r12p2: f32, r23s: f32, r23p: f32, c: f32) -> f32 {
    let r23s2 = r23s * r23s;
    let r23p2 = r23p * r23p;
    let ab_s = 2.0 * r12s * r23s * c;
    let ab_p = 2.0 * r12p * r23p * c;
    let rs = (r12s2 + r23s2 + ab_s) / (1.0 + r12s2 * r23s2 + ab_s);
    let rp = (r12p2 + r23p2 + ab_p) / (1.0 + r12p2 * r23p2 + ab_p);
    0.5 * (rs + rp)
}

/// Thin-film reflectance in RGB (sampled at 650, 510 and 475 nm), with
/// air/film Fresnel and optical path hoisted once across all 3 wavelengths.
pub(crate) fn thin_film_rgb(cos_i: f32, film: &ThinFilm, substrate: Vec3) -> Vec3 {
    let n2 = film.ior;
    let sin2 = (1.0 - cos_i * cos_i).max(0.0);
    let st2 = sin2 / (n2 * n2);
    if st2 >= 1.0 {
        return Vec3::ONE;
    }
    let ct = (1.0 - st2).sqrt();
    let n2_ct = n2 * ct;
    let n2_ci = n2 * cos_i;
    let r12s = (cos_i - n2_ct) / (cos_i + n2_ct);
    let r12p = (n2_ci - ct) / (n2_ci + ct);
    let r12s2 = r12s * r12s;
    let r12p2 = r12p * r12p;
    let phase = 4.0 * PI * n2_ct * film.thickness;

    if substrate.x == substrate.y && substrate.y == substrate.z {
        let n3 = substrate.x;
        let ss2 = sin2 / (n3 * n3);
        if ss2 >= 1.0 {
            return Vec3::ONE;
        }
        let cs = (1.0 - ss2).sqrt();
        let n3_cs = n3 * cs;
        let n3_ct = n3 * ct;
        let n2_cs = n2 * cs;
        let r23s = (n2_ct - n3_cs) / (n2_ct + n3_cs);
        let r23p = (n3_ct - n2_cs) / (n3_ct + n2_cs);
        let r23s2 = r23s * r23s;
        let r23p2 = r23p * r23p;
        let s_num = r12s2 + r23s2;
        let s_den = 1.0 + r12s2 * r23s2;
        let s_2ab = 2.0 * r12s * r23s;
        let p_num = r12p2 + r23p2;
        let p_den = 1.0 + r12p2 * r23p2;
        let p_2ab = 2.0 * r12p * r23p;
        let eval_ch = |inv_lambda: f32| {
            let c = (phase * inv_lambda).cos();
            let ab_s = s_2ab * c;
            let ab_p = p_2ab * c;
            0.5 * ((s_num + ab_s) / (s_den + ab_s) + (p_num + ab_p) / (p_den + ab_p))
        };
        return Vec3::new(eval_ch(INV_LAMBDA_R), eval_ch(INV_LAMBDA_G), eval_ch(INV_LAMBDA_B));
    }

    let eval_n3 = |n3: f32, inv_lambda: f32| {
        let ss2 = sin2 / (n3 * n3);
        if ss2 >= 1.0 {
            return 1.0;
        }
        let cs = (1.0 - ss2).sqrt();
        let r23s = (n2_ct - n3 * cs) / (n2_ct + n3 * cs);
        let r23p = (n3 * ct - n2 * cs) / (n3 * ct + n2 * cs);
        airy_combine(r12s, r12s2, r12p, r12p2, r23s, r23p, (phase * inv_lambda).cos())
    };
    Vec3::new(eval_n3(substrate.x, INV_LAMBDA_R), eval_n3(substrate.y, INV_LAMBDA_G), eval_n3(substrate.z, INV_LAMBDA_B))
}

/// IOR of a dielectric with normal reflectance `f0`.
#[inline(always)]
fn ior_from_f0(f0: f32) -> f32 {
    let s = f0.clamp(0.0, 0.99).sqrt();
    (1.0 + s) / (1.0 - s)
}

// ---------------------------------------------------------------------------
// Albedo tables (computed once, deterministically)

const TABLE_N: usize = 32;

struct Tables {
    /// Directional albedo of white GGX reflection, [alpha][mu].
    ggx: Box<[f32; TABLE_N * TABLE_N]>,
    /// Directional albedo of the Charlie sheen lobe, [r][mu].
    sheen: Box<[f32; TABLE_N * TABLE_N]>,
}

fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let n = TABLE_N;
        let mut ggx = Box::new([0.0f32; TABLE_N * TABLE_N]);
        let mut sheen = Box::new([0.0f32; TABLE_N * TABLE_N]);
        let strata = 16;
        for ai in 0..n {
            let a = ((ai as f32 + 0.5) / n as f32).max(MIN_ALPHA);
            let a2 = a * a;
            for mi in 0..n {
                let mu = (mi as f32 + 0.5) / n as f32;
                let wo = Vec3::new((1.0 - mu * mu).sqrt(), 0.0, mu);
                let lo = lambda_iso(mu, a2);
                let (mut e, mut s) = (0.0f64, 0.0f64);
                for sy in 0..strata {
                    for sx in 0..strata {
                        let (u1, u2) = ((sx as f32 + 0.5) / strata as f32, (sy as f32 + 0.5) / strata as f32);
                        let h = sample_vndf_aniso(wo, a, a, u1, u2);
                        let wi = reflect(wo, h);
                        if wi.z > 0.0 {
                            e += ((1.0 + lo) / (1.0 + lo + lambda_iso(wi.z, a2))) as f64;
                        }
                        let wi = cosine_hemisphere(u1, u2);
                        let (f, _) = sheen_eval_local(wo, wi, a);
                        s += (f / (wi.z * FRAC_1_PI).max(1e-8)) as f64;
                    }
                }
                let k = (strata * strata) as f64;
                ggx[ai * n + mi] = (e / k) as f32;
                sheen[ai * n + mi] = (s / k).min(1.0) as f32;
            }
        }
        Tables { ggx, sheen }
    })
}

#[inline(always)]
fn lookup(t: &[f32; TABLE_N * TABLE_N], a: f32, mu: f32) -> f32 {
    let n = TABLE_N as f32;
    let x = (mu * n - 0.5).clamp(0.0, n - 1.0);
    let y = (a * n - 0.5).clamp(0.0, n - 1.0);
    let x0 = (x as usize).min(TABLE_N - 1);
    let y0 = (y as usize).min(TABLE_N - 1);
    let x1 = (x0 + 1).min(TABLE_N - 1);
    let y1 = (y0 + 1).min(TABLE_N - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let row0 = y0 * TABLE_N;
    let row1 = y1 * TABLE_N;
    let v00 = t[row0 + x0];
    let v01 = t[row0 + x1];
    let v10 = t[row1 + x0];
    let v11 = t[row1 + x1];
    (v00 * (1.0 - fx) + v01 * fx) * (1.0 - fy) + (v10 * (1.0 - fx) + v11 * fx) * fy
}

/// Directional albedo of white single-scattering GGX.
#[inline]
pub(crate) fn ggx_albedo(alpha: f32, mu: f32) -> f32 {
    lookup(&tables().ggx, alpha, mu).max(1e-3)
}

/// Energy compensation for multiple scattering (Turquin 2019): the factor
/// that brings a GGX lobe with average Fresnel `f_avg` up to its
/// multiple-scattering energy.
#[inline]
pub(crate) fn ms_compensation(alpha: f32, mu: f32, f_avg: Vec3) -> Vec3 {
    let e = ggx_albedo(alpha, mu);
    Vec3::ONE + f_avg * ((1.0 - e) / e)
}

#[inline]
fn sheen_albedo(r: f32, mu: f32) -> f32 {
    lookup(&tables().sheen, r, mu)
}

// ---------------------------------------------------------------------------
// Lobes

#[inline(always)]
fn sheen_eval_dot(oz: f32, iz: f32, h_len2: f32, r: f32) -> (f32, f32) {
    if oz <= 0.0 || iz <= 0.0 {
        return (0.0, 0.0);
    }
    let hz2 = if h_len2 > 0.0 {
        let s = oz + iz;
        (s * s) / h_len2
    } else {
        0.0
    };
    let inv_r = 1.0 / r.max(1e-3);
    let sin2 = (1.0 - hz2).max(0.0);
    let d = (2.0 + inv_r) * sin2.powf(0.5 * inv_r) * (0.5 * FRAC_1_PI);
    let v = 0.25 / (iz + oz - iz * oz);
    (d * v * iz, iz * FRAC_1_PI)
}

#[inline(always)]
fn sheen_eval_local(o: Vec3, i: Vec3, r: f32) -> (f32, f32) {
    sheen_eval_dot(o.z, i.z, (o + i).length_squared(), r)
}

#[inline(always)]
fn toon_intensity(max_angle: f32, smooth: f32, angle: f32) -> f32 {
    if angle < max_angle {
        1.0
    } else if angle < max_angle + smooth && smooth != 0.0 {
        1.0 - (angle - max_angle) / smooth
    } else {
        0.0
    }
}

impl Lobe {
    /// Tangent frame (t, b, n).
    #[inline]
    fn frame(&self) -> (Vec3, Vec3, Vec3) {
        let n = self.n;
        if let LobeKind::Reflection { t, .. } = self.kind {
            let t = t - n * n.dot(t);
            let l2 = t.length_squared();
            if l2 > 1e-12 {
                let t = t * (1.0 / l2.sqrt());
                return (t, n.cross(t), n);
            }
        }
        let (t, b) = onb(n);
        (t, b, n)
    }

    #[inline(always)]
    pub fn is_delta(&self) -> bool {
        matches!(self.kind, LobeKind::Glass { alpha, .. } if alpha < SINGULAR_ALPHA)
    }

    /// Counts as diffuse for the light passes (Cycles' diffuse label).
    #[inline(always)]
    pub fn is_diffuse(&self) -> bool {
        matches!(self.kind, LobeKind::Diffuse { .. } | LobeKind::Translucent | LobeKind::Sheen { .. } | LobeKind::Toon { glossy: false, .. })
    }

    /// Rough albedo estimate seen from `wo` (for picking lobes and layering).
    #[inline]
    pub fn albedo(&self, wo: Vec3) -> Vec3 {
        let mu = self.n.dot(wo).clamp(1e-4, 1.0);
        match self.kind {
            LobeKind::Diffuse { .. } | LobeKind::Translucent | LobeKind::Toon { .. } => Vec3::ONE,
            LobeKind::Reflection { fresnel, ax, ay, energy, .. } => {
                let a = if ax == ay { ax } else { (ax * ay).sqrt() };
                let e = ggx_albedo(a, mu);
                let f = match fresnel {
                    Fresnel::Constant => Vec3::ONE,
                    Fresnel::Dielectric { eta, tint } => tint * dielectric_albedo(mu, a, eta),
                    Fresnel::Conductor { f0, b } => schlick_f82(mu, f0, b),
                };
                (f * e).mul_elem(energy)
            }
            LobeKind::Glass { eta, tint_r, tint_t, refract_only, .. } => {
                let f = fresnel_dielectric(mu, eta);
                if refract_only {
                    tint_t * (1.0 - f)
                } else {
                    tint_r * f + tint_t * (1.0 - f)
                }
            }
            LobeKind::Sheen { r } => Vec3::splat(sheen_albedo(r, mu)),
        }
    }

    /// `f * |cos|` and the pdf of sampling `wi` (zero for delta lobes).
    /// Rotation-invariant lobes (Diffuse, Translucent, Sheen, Toon, Glass, and
    /// isotropic Reflection) evaluate directly in world space without building
    /// an orthonormal basis.
    fn eval(&self, wo: Vec3, wi: Vec3) -> (Vec3, f32) {
        let n = self.n;
        let oz = wo.dot(n);
        if oz <= 0.0 {
            return (Vec3::ZERO, 0.0);
        }
        match self.kind {
            LobeKind::Diffuse { a, b } => {
                let iz = wi.dot(n);
                if iz <= 0.0 {
                    return (Vec3::ZERO, 0.0);
                }
                if b == 0.0 {
                    return (Vec3::splat(iz * a), iz * FRAC_1_PI);
                }
                let mut s = wi.dot(wo) - iz * oz;
                if s > 0.0 {
                    s /= iz.max(oz) + f32::MIN_POSITIVE;
                }
                (Vec3::splat(iz * (a + b * s)), iz * FRAC_1_PI)
            }
            LobeKind::Translucent => {
                let iz = wi.dot(n);
                if iz >= 0.0 {
                    return (Vec3::ZERO, 0.0);
                }
                let v = -iz * FRAC_1_PI;
                (Vec3::splat(v), v)
            }
            LobeKind::Reflection { ax, ay, fresnel, film, energy, .. } => {
                let iz = wi.dot(n);
                if iz <= 0.0 {
                    return (Vec3::ZERO, 0.0);
                }
                if ax == ay {
                    // Isotropic GGX: no ONB frame needed.
                    let sum = wo + wi;
                    let sum_l2 = sum.length_squared();
                    if sum_l2 <= 0.0 {
                        return (Vec3::ZERO, 0.0);
                    }
                    let h = sum * (1.0 / sum_l2.sqrt());
                    let hz = h.dot(n);
                    if hz <= 0.0 {
                        return (Vec3::ZERO, 0.0);
                    }
                    let a2 = ax * ax;
                    let d = d_iso(hz, a2);
                    let lo = lambda_iso(oz, a2);
                    let li = lambda_iso(iz, a2);
                    let g = 1.0 / (1.0 + lo + li);
                    let ih = wi.dot(h).max(0.0);
                    let oh = wo.dot(h).max(0.0);
                    let f = reflection_fresnel(fresnel, film, ih);
                    let inv_4oz = 0.25 / oz;
                    let fc = f.mul_elem(energy) * (d * g * inv_4oz);
                    let base_pdf = d * inv_4oz / (1.0 + lo);
                    let pdf = if oh >= 1e-8 { base_pdf } else { base_pdf * (oh * 1e8) };
                    return (fc, pdf);
                }
                let (t, b, n) = self.frame();
                let o = Vec3::new(wo.dot(t), wo.dot(b), oz);
                let i = Vec3::new(wi.dot(t), wi.dot(b), iz);
                let _ = n;
                let h = (o + i).normalize();
                let d = d_aniso(h, ax, ay);
                let lo = lambda_aniso(o, ax, ay);
                let li = lambda_aniso(i, ax, ay);
                let g = 1.0 / (1.0 + lo + li);
                let f = reflection_fresnel(fresnel, film, i.dot(h).max(0.0));
                let inv_4oz = 0.25 / oz;
                let fc = f.mul_elem(energy) * (d * g * inv_4oz);
                let oh = o.dot(h).max(0.0);
                let base_pdf = d * inv_4oz / (1.0 + lo);
                let pdf = if oh >= 1e-8 { base_pdf } else { base_pdf * (oh * 1e8) };
                (fc, pdf)
            }
            LobeKind::Glass { alpha, eta, tint_r, tint_t, refract_only } => {
                let iz = wi.dot(n);
                if alpha < SINGULAR_ALPHA || iz == 0.0 {
                    return (Vec3::ZERO, 0.0);
                }
                let reflect = iz > 0.0;
                if reflect && refract_only {
                    return (Vec3::ZERO, 0.0);
                }
                let etap = if reflect { 1.0 } else { eta };
                let mut h = wi * etap + wo;
                let hl2 = h.length_squared();
                if hl2 == 0.0 {
                    return (Vec3::ZERO, 0.0);
                }
                h = h * (1.0 / hl2.sqrt());
                let mut hz = h.dot(n);
                if hz < 0.0 {
                    h = -h;
                    hz = -hz;
                }
                let ih = h.dot(wi);
                let oh = h.dot(wo);
                if ih * iz < 0.0 || oh * oz < 0.0 {
                    return (Vec3::ZERO, 0.0);
                }
                let fr = fresnel_dielectric(oh, eta);
                let a2 = alpha * alpha;
                let d = d_iso(hz, a2);
                let lo = lambda_iso(oz, a2);
                let li = lambda_iso(iz.abs(), a2);
                let g = 1.0 / (1.0 + lo + li);
                let (pr, pt) = if refract_only { (0.0, 1.0) } else { (fr, 1.0 - fr) };
                let g1_o = 1.0 / (1.0 + lo);
                if reflect {
                    let inv_4oz = 0.25 / oz;
                    let f = tint_r * (d * g * fr * inv_4oz);
                    let pdf = g1_o * d * inv_4oz * pr;
                    (f, pdf)
                } else {
                    let vpdf = g1_o * oh.max(0.0) * d / oz;
                    let d_term = ih + oh / etap;
                    let denom = d_term * d_term;
                    if !(denom > 1e-30) || !denom.is_finite() {
                        return (Vec3::ZERO, 0.0);
                    }
                    let ft = d * (1.0 - fr) * g * (ih * oh).abs() / (denom * oz);
                    let t = if refract_only { ft / (1.0 - fr).max(1e-6) } else { ft };
                    (tint_t * t, vpdf * ih.abs() / denom * pt)
                }
            }
            LobeKind::Sheen { r } => {
                let iz = wi.dot(n);
                let (f, pdf) = sheen_eval_dot(oz, iz, (wo + wi).length_squared(), r);
                (Vec3::splat(f), pdf)
            }
            LobeKind::Toon { max_angle, smooth, glossy } => {
                let iz = wi.dot(n);
                if iz <= 0.0 {
                    return (Vec3::ZERO, 0.0);
                }
                let axis = if glossy { reflect(wo, n) } else { n };
                let angle = axis.dot(wi).clamp(-1.0, 1.0).acos();
                let is = toon_intensity(max_angle, smooth, angle);
                if is <= 0.0 {
                    return (Vec3::ZERO, 0.0);
                }
                let sa = (max_angle + smooth).min(core::f32::consts::FRAC_PI_2);
                let pdf = 0.5 * FRAC_1_PI / (1.0 - sa.cos()).max(1e-6);
                (Vec3::splat(pdf * is), pdf)
            }
        }
    }

    /// Draw `wi`; returns (wi, value `f * |cos|`, pdf, delta, label). For a
    /// delta lobe the value is the sample weight and the pdf is 0.
    /// Evaluates directly in the already-built local frame without rebuilding
    /// the ONB or re-computing sampled half-vectors / Fresnel.
    fn sample(&self, wo: Vec3, u: [f32; 3]) -> Option<(Vec3, Vec3, f32, bool, u8)> {
        let (t, b, n) = self.frame();
        let oz = wo.dot(n);
        if oz <= 0.0 {
            return None;
        }
        let o = Vec3::new(wo.dot(t), wo.dot(b), oz);
        let world = |v: Vec3| t * v.x + b * v.y + n * v.z;
        match self.kind {
            LobeKind::Diffuse { a, b: ob } => {
                let i = cosine_hemisphere(u[0], u[1]);
                if i.z <= 0.0 {
                    return None;
                }
                let f = if ob == 0.0 {
                    Vec3::splat(i.z * a)
                } else {
                    let mut s = i.dot(o) - i.z * oz;
                    if s > 0.0 {
                        s /= i.z.max(oz) + f32::MIN_POSITIVE;
                    }
                    Vec3::splat(i.z * (a + ob * s))
                };
                let pdf = i.z * FRAC_1_PI;
                if pdf <= 0.0 {
                    return None;
                }
                Some((world(i), f, pdf, false, L_DIFFUSE | L_REFLECT))
            }
            LobeKind::Sheen { r } => {
                let i = cosine_hemisphere(u[0], u[1]);
                let (f, pdf) = sheen_eval_local(o, i, r);
                if pdf <= 0.0 {
                    return None;
                }
                Some((world(i), Vec3::splat(f), pdf, false, L_GLOSSY | L_REFLECT))
            }
            LobeKind::Translucent => {
                let c = cosine_hemisphere(u[0], u[1]);
                if c.z <= 0.0 {
                    return None;
                }
                let v = c.z * FRAC_1_PI;
                let wi = world(Vec3::new(c.x, c.y, -c.z));
                Some((wi, Vec3::splat(v), v, false, L_DIFFUSE | L_TRANSMIT))
            }
            LobeKind::Reflection { ax, ay, fresnel, film, energy, .. } => {
                let h = sample_vndf_aniso(o, ax, ay, u[0], u[1]);
                let i = reflect(o, h);
                if i.z <= 0.0 || h.z <= 0.0 {
                    return None;
                }
                let (d, lo, li) = if ax == ay {
                    let a2 = ax * ax;
                    (d_iso(h.z, a2), lambda_iso(oz, a2), lambda_iso(i.z, a2))
                } else {
                    (d_aniso(h, ax, ay), lambda_aniso(o, ax, ay), lambda_aniso(i, ax, ay))
                };
                let g = 1.0 / (1.0 + lo + li);
                let ih = i.dot(h).max(0.0);
                let oh = o.dot(h).max(0.0);
                let f = reflection_fresnel(fresnel, film, ih);
                let inv_4oz = 0.25 / oz;
                let fc = f.mul_elem(energy) * (d * g * inv_4oz);
                let base_pdf = d * inv_4oz / (1.0 + lo);
                let pdf = if oh >= 1e-8 { base_pdf } else { base_pdf * (oh * 1e8) };
                if pdf <= 0.0 {
                    return None;
                }
                Some((world(i), fc, pdf, false, L_GLOSSY | L_REFLECT))
            }
            LobeKind::Toon { max_angle, smooth, glossy } => {
                let axis = if glossy { reflect(o, Vec3::Z) } else { Vec3::Z };
                let sa = (max_angle + smooth).min(core::f32::consts::FRAC_PI_2);
                let cos_max = sa.cos();
                let z = 1.0 - u[0] * (1.0 - cos_max);
                let r = (1.0 - z * z).max(0.0).sqrt();
                let (sin_phi, cos_phi) = (TAU * u[1]).sin_cos();
                let (at, ab) = onb(axis);
                let i = at * (r * cos_phi) + ab * (r * sin_phi) + axis * z;
                if i.z <= 0.0 {
                    return None;
                }
                let angle = z.clamp(-1.0, 1.0).acos();
                let is = toon_intensity(max_angle, smooth, angle);
                if is <= 0.0 {
                    return None;
                }
                let pdf = 0.5 * FRAC_1_PI / (1.0 - cos_max).max(1e-6);
                let label = if glossy { L_GLOSSY } else { L_DIFFUSE } | L_REFLECT;
                Some((world(i), Vec3::splat(pdf * is), pdf, false, label))
            }
            LobeKind::Glass { alpha, eta, tint_r, tint_t, refract_only } => {
                let smooth = alpha < SINGULAR_ALPHA;
                let h = if smooth { Vec3::Z } else { sample_vndf_aniso(o, alpha, alpha, u[0], u[1]) };
                let oh = o.dot(h);
                let fr = fresnel_dielectric(oh, eta);
                let pick_reflect = !refract_only && u[2] < fr;
                let (i, reflected) = if pick_reflect {
                    (reflect(o, h), true)
                } else {
                    match refract_dir(o, h, eta) {
                        Some(tr) => (tr, false),
                        None if !refract_only => (reflect(o, h), true),
                        None => return None,
                    }
                };
                if (reflected && i.z <= 0.0) || (!reflected && i.z >= 0.0) {
                    return None;
                }
                let lab = if reflected { L_REFLECT } else { L_TRANSMIT };
                if smooth {
                    let w = if reflected { tint_r } else { tint_t };
                    return Some((world(i), w, 0.0, true, lab | L_SINGULAR));
                }
                if h.z <= 0.0 {
                    return None;
                }
                let ih = h.dot(i);
                if ih * i.z < 0.0 || oh * oz < 0.0 {
                    return None;
                }
                let a2 = alpha * alpha;
                let d = d_iso(h.z, a2);
                let lo = lambda_iso(oz, a2);
                let li = lambda_iso(i.z.abs(), a2);
                let g = 1.0 / (1.0 + lo + li);
                let (pr, pt) = if refract_only { (0.0, 1.0) } else { (fr, 1.0 - fr) };
                let g1_o = 1.0 / (1.0 + lo);
                let (f, pdf) = if reflected {
                    let inv_4oz = 0.25 / oz;
                    (tint_r * (d * g * fr * inv_4oz), g1_o * d * inv_4oz * pr)
                } else {
                    let vpdf = g1_o * oh.max(0.0) * d / oz;
                    let d_term = ih + oh / eta;
                    let denom = d_term * d_term;
                    if !(denom > 1e-30) || !denom.is_finite() {
                        return None;
                    }
                    let ft = d * (1.0 - fr) * g * (ih * oh).abs() / (denom * oz);
                    let tr = if refract_only { ft / (1.0 - fr).max(1e-6) } else { ft };
                    (tint_t * tr, vpdf * ih.abs() / denom * pt)
                };
                if !(pdf > 0.0) || !pdf.is_finite() {
                    return None;
                }
                Some((world(i), f, pdf, false, lab | L_GLOSSY))
            }
        }
    }
}

#[inline]
fn refract_dir(o: Vec3, h: Vec3, eta: f32) -> Option<Vec3> {
    let c = o.dot(h);
    let inv_eta = 1.0 / eta;
    let sin2_t = (1.0 - c * c).max(0.0) * (inv_eta * inv_eta);
    if sin2_t >= 1.0 {
        return None;
    }
    let cos_t = (1.0 - sin2_t).sqrt();
    Some((-o * inv_eta + h * (c * inv_eta - cos_t)).normalize())
}

#[inline]
fn reflection_fresnel(fresnel: Fresnel, film: Option<ThinFilm>, cos: f32) -> Vec3 {
    match (fresnel, film) {
        (Fresnel::Constant, _) => Vec3::ONE,
        (Fresnel::Dielectric { eta, tint }, None) => tint * fresnel_dielectric(cos, eta),
        (Fresnel::Dielectric { eta, tint }, Some(f)) => tint.mul_elem(thin_film_rgb(cos, &f, Vec3::splat(eta))),
        (Fresnel::Conductor { f0, b }, None) => schlick_f82(cos, f0, b),
        (Fresnel::Conductor { f0, b }, Some(f)) => {
            // Treat the metal as a dielectric of matching normal reflectance
            // under the film, blended by how much the film changes things.
            let sub = Vec3::new(ior_from_f0(f0.x), ior_from_f0(f0.y), ior_from_f0(f0.z));
            let base = schlick_f82(cos, f0, b);
            let filmed = thin_film_rgb(cos, &f, sub);
            let plain = Vec3::new(fresnel_dielectric(cos, sub.x), fresnel_dielectric(cos, sub.y), fresnel_dielectric(cos, sub.z));
            let r = |a: f32, p: f32, q: f32| if p > 1e-4 { (a * q / p).clamp(0.0, 1.0) } else { q };
            Vec3::new(r(base.x, plain.x, filmed.x), r(base.y, plain.y, filmed.y), r(base.z, plain.z, filmed.z))
        }
    }
}

/// Approximate directional albedo of a dielectric GGX reflection layer.
#[inline(always)]
pub(crate) fn dielectric_albedo(mu: f32, alpha: f32, eta: f32) -> f32 {
    let t = alpha.sqrt().min(1.0);
    fresnel_dielectric(mu, eta) * (1.0 - t) + fresnel_avg(eta) * t
}

/// A sum of lobes plus transparency: the surface part of a closure list.
#[derive(Clone, Debug, Default)]
pub(crate) struct ClosureBsdf {
    pub lobes: LobeList,
    /// Selection weight of each lobe (same order); then transparency.
    sel: SelList,
    pub transparent: Vec3,
    sel_transparent: f32,
    sel_total: f32,
    inv_sel_total: f32,
    smooth_total: f32,
    /// Geometric normal facing the outgoing direction.
    ng: Vec3,
}

impl ClosureBsdf {
    pub fn new(lobes: impl Into<LobeList>, transparent: Vec3, ng: Vec3, wo: Vec3) -> ClosureBsdf {
        let lobes: LobeList = lobes.into();
        let n = lobes.len();
        let mut smooth_total = 0.0f32;
        let mut sel_sum = 0.0f32;
        let sel = if n <= INLINE_LOBES {
            let mut data = [0.0f32; INLINE_LOBES];
            for (i, l) in lobes.iter().enumerate() {
                let s = luminance(l.weight.mul_elem(l.albedo(wo))).max(0.0) + 1e-6 * l.weight.max_elem().max(0.0);
                data[i] = s;
                sel_sum += s;
                if !l.is_delta() {
                    smooth_total += s;
                }
            }
            SelList::Inline { data, len: n as u8 }
        } else {
            let mut v = Vec::with_capacity(n);
            for l in &lobes {
                let s = luminance(l.weight.mul_elem(l.albedo(wo))).max(0.0) + 1e-6 * l.weight.max_elem().max(0.0);
                v.push(s);
                sel_sum += s;
                if !l.is_delta() {
                    smooth_total += s;
                }
            }
            SelList::Heap(v)
        };
        let sel_transparent = luminance(transparent).max(0.0);
        let sel_total = sel_sum + sel_transparent;
        let inv_sel_total = if sel_total > 0.0 { 1.0 / sel_total } else { 0.0 };
        ClosureBsdf { lobes, sel, transparent, sel_transparent, sel_total, inv_sel_total, smooth_total, ng }
    }

    #[inline(always)]
    pub fn has_smooth_lobes(&self) -> bool {
        self.smooth_total > 0.0
    }

    /// Light arriving from `wi`: (`f * |cos|`, pdf) over the smooth lobes.
    #[allow(dead_code)]
    #[inline]
    pub fn eval(&self, wo: Vec3, wi: Vec3) -> (Vec3, f32) {
        let (f, _, pdf) = self.eval_split(wo, wi);
        (f, pdf)
    }

    /// `eval` of the lobes other than Lambert/Oren-Nayar diffuse and
    /// translucent (EEVEE integrates those over area lights exactly).
    pub fn eval_non_lambert(&self, wo: Vec3, wi: Vec3) -> Vec3 {
        let above = wi.dot(self.ng) > 0.0;
        let mut f = Vec3::ZERO;
        for l in &self.lobes {
            if l.is_delta() || matches!(l.kind, LobeKind::Diffuse { .. } | LobeKind::Translucent) || (l.n.dot(wi) > 0.0) != above {
                continue;
            }
            f += l.weight.mul_elem(l.eval(wo, wi).0);
        }
        f
    }

    /// `eval` with the diffuse lobes' share of `f` separately.
    pub fn eval_split(&self, wo: Vec3, wi: Vec3) -> (Vec3, Vec3, f32) {
        if self.sel_total <= 0.0 {
            return (Vec3::ZERO, Vec3::ZERO, 0.0);
        }
        let above = wi.dot(self.ng) > 0.0;
        let lobes = self.lobes.as_slice();
        let sel = &*self.sel;
        // Single-lobe fast path (common for Diffuse, Metal, Glass, Glossy, Sheen).
        if lobes.len() == 1 {
            let l = &lobes[0];
            if l.is_delta() || (l.n.dot(wi) > 0.0) != above {
                return (Vec3::ZERO, Vec3::ZERO, 0.0);
            }
            let (lf, lp) = l.eval(wo, wi);
            let c = l.weight.mul_elem(lf);
            let fd = if l.is_diffuse() { c } else { Vec3::ZERO };
            return (c, fd, sel[0] * self.inv_sel_total * lp);
        }
        let mut f = Vec3::ZERO;
        let mut fd = Vec3::ZERO;
        let mut pdf_w = 0.0f32;
        for (l, &s) in lobes.iter().zip(sel) {
            // Reflection must stay above, transmission below the true surface.
            if l.is_delta() || (l.n.dot(wi) > 0.0) != above {
                continue;
            }
            let (lf, lp) = l.eval(wo, wi);
            let c = l.weight.mul_elem(lf);
            f += c;
            if l.is_diffuse() {
                fd += c;
            }
            pdf_w += s * lp;
        }
        (f, fd, pdf_w * self.inv_sel_total)
    }

    pub fn sample(&self, wo: Vec3, rng: &mut Rng) -> Option<BsdfSample> {
        let (pick, u1, u2, u3) = (rng.f32(), rng.f32(), rng.f32(), rng.f32());
        if self.sel_total <= 0.0 {
            return None;
        }
        let lobes = self.lobes.as_slice();
        let sel = &*self.sel;
        let mut x = pick * self.sel_total;
        let mut chosen = None;
        for (k, &s) in sel.iter().enumerate() {
            if x < s {
                chosen = Some(k);
                break;
            }
            x -= s;
        }
        let Some(k) = chosen else {
            // Transparency: straight through, not a bounce.
            if self.sel_transparent <= 0.0 {
                return None;
            }
            let p = self.sel_transparent * self.inv_sel_total;
            return Some(BsdfSample { wi: -wo, weight: self.transparent / p, pdf: 0.0, delta: true, label: L_TRANSPARENT });
        };
        let l = &lobes[k];
        let (wi, f, pdf, delta, label) = l.sample(wo, [u1, u2, u3])?;
        let reflected = label & L_REFLECT != 0;
        let above = wi.dot(self.ng) > 0.0;
        if above != reflected {
            return None; // leaks through the true surface
        }
        if delta {
            let p = sel[k] * self.inv_sel_total;
            return Some(BsdfSample { wi, weight: l.weight.mul_elem(f) / p, pdf: 0.0, delta: true, label });
        }
        // Reuse the sampled lobe's `(f, pdf)` directly instead of re-evaluating lobe `k`.
        let mut ft = l.weight.mul_elem(f);
        let mut pdf_w = sel[k] * pdf;
        if lobes.len() > 1 {
            for (j, (other, &s)) in lobes.iter().zip(sel).enumerate() {
                if j == k || other.is_delta() || (other.n.dot(wi) > 0.0) != above {
                    continue;
                }
                let (lf, lp) = other.eval(wo, wi);
                ft += other.weight.mul_elem(lf);
                pdf_w += s * lp;
            }
        }
        let pt = pdf_w * self.inv_sel_total;
        if !(pt > 0.0) || !pt.is_finite() || ft == Vec3::ZERO {
            return None;
        }
        Some(BsdfSample { wi, weight: ft / pt, pdf: pt, delta: false, label })
    }

    /// Sum of lobe weights times albedo (the denoising albedo).
    pub fn albedo(&self, wo: Vec3) -> Vec3 {
        self.lobes.iter().fold(self.transparent, |a, l| a + l.weight.mul_elem(l.albedo(wo)))
    }
}

// ---------------------------------------------------------------------------
// Lobe constructors used by the shader VM

/// Oren-Nayar parameters for roughness `sigma` (Lambert at 0).
#[inline(always)]
pub(crate) fn diffuse(weight: Vec3, n: Vec3, roughness: f32) -> Lobe {
    let sigma = roughness.clamp(0.0, 1.0);
    let div = 1.0 / (PI + ((3.0 * PI - 4.0) / 6.0) * sigma);
    Lobe { weight, n, kind: LobeKind::Diffuse { a: div, b: sigma * div } }
}

/// Cycles' anisotropic alphas from roughness and anisotropy in [-1, 1].
#[inline(always)]
pub(crate) fn aniso_alphas(roughness: f32, anisotropy: f32) -> (f32, f32) {
    let r = roughness.clamp(0.0, 1.0);
    let a = (r * r).max(MIN_ALPHA);
    if anisotropy == 0.0 {
        return (a, a);
    }
    let an = anisotropy.clamp(-0.99, 0.99);
    let (ax, ay) = if an < 0.0 { (a / (1.0 + an), a * (1.0 + an)) } else { (a * (1.0 - an), a / (1.0 - an)) };
    (ax.max(MIN_ALPHA), ay.max(MIN_ALPHA))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn furnace(b: &ClosureBsdf, wo: Vec3, n: usize) -> Vec3 {
        let mut rng = Rng::new(11, 5);
        let mut sum = Vec3::ZERO;
        for _ in 0..n {
            if let Some(s) = b.sample(wo, &mut rng) {
                sum += s.weight;
            }
        }
        sum / n as f32
    }

    #[test]
    fn lobes_sample_consistently_with_eval() {
        let n = Vec3::Z;
        let wo = Vec3::new(0.4, 0.1, 0.9).normalize();
        let lobes = vec![
            diffuse(Vec3::splat(0.3), n, 0.5),
            Lobe { weight: Vec3::splat(0.5), n, kind: LobeKind::Reflection { t: Vec3::X, ax: 0.2, ay: 0.4, fresnel: Fresnel::Constant, film: None, energy: Vec3::ONE } },
            Lobe { weight: Vec3::splat(0.2), n, kind: LobeKind::Sheen { r: 0.25 } },
        ];
        let b = ClosureBsdf::new(lobes, Vec3::ZERO, n, wo);
        let mut rng = Rng::new(2, 3);
        for _ in 0..200 {
            if let Some(s) = b.sample(wo, &mut rng) {
                let (f, pdf) = b.eval(wo, s.wi);
                assert!((pdf - s.pdf).abs() < 1e-3 * pdf.max(1.0), "{pdf} {}", s.pdf);
                assert!((f / pdf).approx_eq(s.weight, 1e-3 * s.weight.max_elem().max(1.0)));
            }
        }
    }

    #[test]
    fn single_and_multi_lobe_sample_matches_eval_across_all_lobe_kinds() {
        let n = Vec3::new(0.2, -0.3, 0.93).normalize();
        let wo = Vec3::new(0.5, 0.2, 0.84).normalize();
        let film = Some(ThinFilm { thickness: 380.0, ior: 1.38 });
        let all_lobes = vec![
            diffuse(Vec3::splat(0.4), n, 0.0),
            diffuse(Vec3::splat(0.4), n, 0.7),
            Lobe { weight: Vec3::splat(0.5), n, kind: LobeKind::Translucent },
            Lobe { weight: Vec3::splat(0.6), n, kind: LobeKind::Reflection { t: Vec3::X, ax: 0.25, ay: 0.25, fresnel: Fresnel::Dielectric { eta: 1.5, tint: Vec3::ONE }, film, energy: Vec3::ONE } },
            Lobe { weight: Vec3::splat(0.7), n, kind: LobeKind::Reflection { t: Vec3::X, ax: 0.15, ay: 0.45, fresnel: Fresnel::Conductor { f0: Vec3::new(0.9, 0.6, 0.3), b: f82_tint_b(Vec3::new(0.9, 0.6, 0.3), Vec3::new(0.7, 0.8, 0.9)) }, film, energy: Vec3::ONE } },
            Lobe { weight: Vec3::splat(0.8), n, kind: LobeKind::Glass { alpha: 0.2, eta: 1.5, tint_r: Vec3::ONE, tint_t: Vec3::new(0.9, 0.95, 1.0), refract_only: false } },
            Lobe { weight: Vec3::splat(0.3), n, kind: LobeKind::Sheen { r: 0.35 } },
            Lobe { weight: Vec3::splat(0.5), n, kind: LobeKind::Toon { max_angle: 0.7, smooth: 0.2, glossy: true } },
        ];
        // Verify each single-lobe fast path matches eval.
        for lobe in &all_lobes {
            let b = ClosureBsdf::new(vec![*lobe], Vec3::ZERO, n, wo);
            let mut rng = Rng::new(19, 7);
            for _ in 0..80 {
                if let Some(s) = b.sample(wo, &mut rng) {
                    let (f, pdf) = b.eval(wo, s.wi);
                    assert!((pdf - s.pdf).abs() < 1e-4 * pdf.max(1.0), "{lobe:?}: {pdf} vs {}", s.pdf);
                    assert!((f / pdf).approx_eq(s.weight, 1e-3 * s.weight.max_elem().max(1.0)), "{lobe:?}");
                }
            }
        }
        // Verify > INLINE_LOBES heap spill (8 lobes) matches eval.
        let b_heap = ClosureBsdf::new(all_lobes, Vec3::ZERO, n, wo);
        assert_eq!(b_heap.lobes.len(), 8);
        let mut rng = Rng::new(23, 11);
        for _ in 0..100 {
            if let Some(s) = b_heap.sample(wo, &mut rng) {
                let (f, pdf) = b_heap.eval(wo, s.wi);
                assert!((pdf - s.pdf).abs() < 1e-3 * pdf.max(1.0), "{pdf} vs {}", s.pdf);
                assert!((f / pdf).approx_eq(s.weight, 1e-3 * s.weight.max_elem().max(1.0)));
            }
        }
    }

    #[test]
    fn white_lobes_conserve_energy() {
        let n = Vec3::Z;
        let wo = Vec3::new(0.3, 0.0, 0.95).normalize();
        let lam = ClosureBsdf::new(vec![diffuse(Vec3::ONE, n, 0.0)], Vec3::ZERO, n, wo);
        assert!((furnace(&lam, wo, 20000).y - 1.0).abs() < 0.01);
        // Compensated rough metal stays close to 1 (white F0).
        let (ax, ay) = aniso_alphas(0.8, 0.0);
        let mu = n.dot(wo);
        let energy = ms_compensation((ax * ay).sqrt(), mu, Vec3::ONE);
        let metal = Lobe { weight: Vec3::ONE, n, kind: LobeKind::Reflection { t: Vec3::X, ax, ay, fresnel: Fresnel::Conductor { f0: Vec3::ONE, b: Vec3::ZERO }, film: None, energy } };
        let m = furnace(&ClosureBsdf::new(vec![metal], Vec3::ZERO, n, wo), wo, 40000).y;
        assert!((m - 1.0).abs() < 0.04, "{m}");
        // Rough glass reflects plus transmits about everything.
        let glass = Lobe { weight: Vec3::ONE, n, kind: LobeKind::Glass { alpha: 0.3, eta: 1.5, tint_r: Vec3::ONE, tint_t: Vec3::ONE, refract_only: false } };
        let g = furnace(&ClosureBsdf::new(vec![glass], Vec3::ZERO, n, wo), wo, 40000).y;
        assert!(g > 0.85 && g < 1.05, "{g}");
        // Transparency passes straight through with full weight.
        let tb = ClosureBsdf::new(Vec::new(), Vec3::splat(0.5), n, wo);
        let s = tb.sample(wo, &mut Rng::new(1, 1)).unwrap();
        assert!(s.wi.approx_eq(-wo, 1e-6) && s.label == L_TRANSPARENT && (s.weight.x - 0.5).abs() < 1e-6);
    }

    #[test]
    fn f82_tint_reduces_to_schlick() {
        let f0 = Vec3::new(0.9, 0.6, 0.3);
        let b = f82_tint_b(f0, Vec3::ONE);
        assert_eq!(b, Vec3::ZERO);
        // With a tint the value at cos = 1/7 is Schlick times the tint.
        let tint = Vec3::new(0.5, 0.8, 1.0);
        let b = f82_tint_b(f0, tint);
        let c = 1.0 / 7.0;
        let s = schlick_f82(c, f0, Vec3::ZERO);
        assert!(schlick_f82(c, f0, b).approx_eq(s.mul_elem(tint), 1e-5));
    }

    #[test]
    fn rough_glass_eta_one_never_produces_nan_or_inf() {
        let n = Vec3::Z;
        let wo = Vec3::new(0.4, 0.2, 0.89).normalize();
        for refract_only in [false, true] {
            let lobe = Lobe {
                weight: Vec3::ONE,
                n,
                kind: LobeKind::Glass { alpha: 0.25, eta: 1.0, tint_r: Vec3::ONE, tint_t: Vec3::ONE, refract_only },
            };
            let b = ClosureBsdf::new(vec![lobe], Vec3::ZERO, n, wo);
            let mut rng = Rng::new(77, 13);
            for _ in 0..500 {
                if let Some(s) = b.sample(wo, &mut rng) {
                    assert!(s.pdf.is_finite() && s.pdf > 0.0, "bad pdf: {}", s.pdf);
                    assert!(s.weight.x.is_finite() && s.weight.y.is_finite() && s.weight.z.is_finite(), "bad weight: {:?}", s.weight);
                }
            }
            // Direct eval with wi = -wo (collinear zero half-vector) also returns zero cleanly.
            let (f, pdf) = b.eval(wo, -wo);
            assert_eq!(f, Vec3::ZERO);
            assert_eq!(pdf, 0.0);
        }
    }

    #[test]
    fn thin_film_without_film_is_fresnel() {
        let f = ThinFilm { thickness: 0.0, ior: 1.33 };
        for c in [1.0, 0.7, 0.3] {
            let r = thin_film_rgb(c, &f, Vec3::splat(1.5));
            assert!((r.x - fresnel_dielectric(c, 1.5)).abs() < 1e-4, "{c} {r:?}");
        }
        let film = ThinFilm { thickness: 300.0, ior: 1.33 };
        let r = thin_film_rgb(1.0, &film, Vec3::splat(1.5));
        assert!(r.x != r.z, "film colours the reflection");
        // Non-uniform substrate (conductor) matches uniform formula per channel.
        let sub = Vec3::new(1.4, 1.6, 1.8);
        let rm = thin_film_rgb(0.65, &film, sub);
        assert!((rm.x - thin_film_rgb(0.65, &film, Vec3::splat(1.4)).x).abs() < 1e-6);
        assert!((rm.y - thin_film_rgb(0.65, &film, Vec3::splat(1.6)).y).abs() < 1e-6);
        assert!((rm.z - thin_film_rgb(0.65, &film, Vec3::splat(1.8)).z).abs() < 1e-6);
    }
}
