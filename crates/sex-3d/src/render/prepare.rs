// SPDX-License-Identifier: GPL-3.0-only
//! Scene preparation: flatten visible mesh objects into a world-space triangle
//! BVH with shading data (objects moving during the shutter get their own
//! BVH placed at each ray's time), resolve materials and their media, record
//! per-object ray visibility, and build the light list (lights, emissive
//! triangles, world) with its power-based selection distribution.
use super::bvh::{Bvh, Hit, TriGeom};
use super::camera::{CameraRig, MotionChain};
use super::luminance;
use super::rng::Rng;
use super::sampling::{concentric_disk, onb, uniform_cone, uniform_sphere, Distribution1D};
use super::shader::surface::{self as shading, ShadeData, WorldShader};
use super::shader::{compile_material, compile_world, Program, RayState};
use super::volume::VolumeCoeffs;
use crate::math::{Aabb, Mat4, Vec2, Vec3};
use crate::mesh::{AttrDomain, Mesh};
use crate::scene::{AreaShape, Camera, Image, LightKind, Material, ObjectData, RayVisibility, Scene};
use core::f32::consts::{FRAC_1_PI, PI, TAU};
use std::borrow::Cow;
use std::sync::Arc;

const INV_2PI2: f32 = 1.0 / (2.0 * PI * PI);
const WHITE_RGBA: [f32; 4] = [1.0, 1.0, 1.0, 1.0];

// Keep sibling helper methods referenced without editing out-of-scope modules.
const _: fn(usize, usize, &[f32]) -> Option<(Distribution1D, Vec<Option<Distribution1D>>)> = shading::grid_rows;
const _: fn(&Distribution1D, f32) -> (f32, f32, usize) = Distribution1D::sample_continuous;
const _: fn(&Distribution1D, usize) -> f32 = Distribution1D::density;

/// Per-triangle shading data (in BVH order).
#[derive(Clone, Copy, Debug)]
pub(crate) struct TriShade {
    pub n: [Vec3; 3],
    pub uv: [Vec2; 3],
    pub material: u32,
    /// Index into the light list for emissive triangles, else `u32::MAX`.
    pub light: u32,
    pub object: u32,
    /// Corner colors of the mesh's render color attribute (white without one).
    pub col: [[f32; 4]; 3],
}

/// A material reduced to what the BSDF needs.
#[derive(Clone, Debug)]
pub(crate) struct ShadeMaterial {
    pub base: Vec3,
    pub texture: Option<usize>,
    pub metallic: f32,
    pub roughness: f32,
    pub ior: f32,
    pub transmission: f32,
    /// Emitted radiance.
    pub emission: Vec3,
    /// The compiled node tree, when the material uses nodes.
    pub program: Option<Arc<Program>>,
}

impl ShadeMaterial {
    fn from(m: &Material, images: usize) -> ShadeMaterial {
        let c = |v: f32| if v.is_finite() { v.max(0.0) } else { 0.0 };
        let e = m.emission * m.emission_strength;
        ShadeMaterial {
            base: Vec3::new(c(m.base_color[0]), c(m.base_color[1]), c(m.base_color[2])),
            texture: m.base_color_texture.filter(|&t| t < images),
            metallic: c(m.metallic).min(1.0),
            roughness: c(m.roughness).min(1.0),
            ior: if m.ior.is_finite() && m.ior > 0.0 { m.ior } else { 1.5 },
            transmission: c(m.transmission).min(1.0),
            emission: Vec3::new(c(e.x), c(e.y), c(e.z)),
            program: None,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) enum LightShape {
    /// Point or spot light; `spot` = (axis, cos of half angle, blend width in cos).
    Point { pos: Vec3, radius: f32, intensity: Vec3, spot: Option<(Vec3, f32, f32)> },
    Sun { to_light: Vec3, cos_max: f32, irradiance: Vec3 },
    /// One-sided parallelogram `center ± u ± v`, emitting along `normal`.
    /// `ellipse`: the ellipse inscribed in it instead. `spread`: see [`spread_params`].
    Area { center: Vec3, u: Vec3, v: Vec3, normal: Vec3, area: f32, radiance: Vec3, ellipse: bool, spread: Option<(f32, f32)> },
    /// Emissive triangle (two-sided), by BVH triangle index.
    Tri { prim: u32, area: f32, radiance: Vec3 },
    World,
}

/// A light sample seen from a shading point.
pub(crate) struct LightSample {
    pub wi: Vec3,
    /// Distance to the sampled point (infinite for sun and world).
    pub dist: f32,
    /// Incident radiance (intensity / d² for delta lights).
    pub li: Vec3,
    /// Solid-angle pdf including the light selection probability.
    pub pdf: f32,
    /// Delta light: cannot be hit by BSDF sampling, so no MIS.
    pub delta: bool,
}

/// The environment: uniform colour or equirectangular HDRI.
#[derive(Clone, Debug)]
pub(crate) struct Environment {
    pub color: Vec3,
    pub hdri: Option<Image>,
    pub strength: f32,
    /// Importance sampling over a (possibly downsampled) grid.
    dist: Option<EnvDistribution>,
    /// Solid-angle weighted average luminance of `hdri` (unscaled by `strength`).
    hdri_avg: f32,
    /// The world node tree, replacing the fields above.
    shader: Option<WorldShader>,
    /// Average luminance of the world shader.
    shader_avg: f32,
}

/// Flat, cache-resident marginal/conditional 2D environment CDF.
/// Eliminates per-row heap allocations and pointer chasing on every sample/pdf.
#[derive(Clone, Debug)]
struct EnvDistribution {
    w: usize,
    h: usize,
    /// `h + 1` marginal CDF entries, normalized to `[0, 1]`.
    row_cdf: Vec<f32>,
    /// `h` entries: `row_density[gy] * (1 / (2 * PI^2))` (0.0 for invalid rows).
    row_density_scaled: Vec<f32>,
    /// `h * (w + 1)` conditional CDF entries, row-major.
    col_cdf: Vec<f32>,
    /// `h * w` conditional densities `col_func[gx] * w / col_total`, row-major.
    col_density: Vec<f32>,
}

/// Blender's equirectangular mapping: direction to (u, v), v = 0 at the bottom.
#[inline]
pub(crate) fn dir_to_equirect(d: Vec3) -> (f32, f32) {
    let u = -d.y.atan2(d.x) / TAU + 0.5;
    let v = d.z.atan2((d.x * d.x + d.y * d.y).sqrt()) / PI + 0.5;
    (u, v)
}

#[inline]
fn find_cdf(cdf: &[f32], n: usize, u: f32) -> usize {
    let i = cdf.partition_point(|&c| c <= u);
    i.saturating_sub(1).min(n - 1)
}

impl EnvDistribution {
    /// Finalize one conditional row `gy` from raw luminance sums `row_buf[0..w]`.
    /// Returns the solid-angle-weighted marginal row weight.
    fn fill_row(w: usize, gy: usize, sin_theta: f32, row_buf: &[f32], col_cdf: &mut [f32], col_density: &mut [f32]) -> f32 {
        let cdf_off = gy * (w + 1);
        let den_off = gy * w;
        let mut acc = 0.0f64;
        col_cdf[cdf_off] = 0.0;
        for gx in 0..w {
            let val = (row_buf[gx] + 1e-3).max(0.0);
            acc += val as f64;
            col_cdf[cdf_off + gx + 1] = acc as f32;
        }
        let weighted_total = acc * (sin_theta as f64);
        if acc <= 0.0 || !acc.is_finite() || weighted_total <= 0.0 || !weighted_total.is_finite() {
            for gx in 0..=w {
                col_cdf[cdf_off + gx] = if gx == w { 1.0 } else { 0.0 };
            }
            for gx in 0..w {
                col_density[den_off + gx] = 0.0;
            }
            return 0.0;
        }
        let inv = (1.0 / acc) as f32;
        let den_scale = (w as f64 / acc) as f32;
        for gx in 0..w {
            col_cdf[cdf_off + gx] *= inv;
            col_density[den_off + gx] = (row_buf[gx] + 1e-3).max(0.0) * den_scale;
        }
        col_cdf[cdf_off + w] = 1.0;
        weighted_total as f32
    }

    fn finish(w: usize, h: usize, row_w: &[f32], col_cdf: Vec<f32>, col_density: Vec<f32>) -> Option<EnvDistribution> {
        let mut row_cdf = Vec::with_capacity(h + 1);
        let mut acc = 0.0f64;
        row_cdf.push(0.0);
        for &rw in row_w {
            acc += rw.max(0.0) as f64;
            row_cdf.push(acc as f32);
        }
        if acc <= 0.0 || !acc.is_finite() {
            return None;
        }
        let inv = (1.0 / acc) as f32;
        for c in &mut row_cdf {
            *c *= inv;
        }
        *row_cdf.last_mut().unwrap() = 1.0;
        let scale = (h as f64 / acc) as f32 * INV_2PI2;
        let row_density_scaled: Vec<f32> = row_w.iter().map(|&rw| rw.max(0.0) * scale).collect();
        Some(EnvDistribution { w, h, row_cdf, row_density_scaled, col_cdf, col_density })
    }

    /// Build both the importance-sampling distribution AND the exact
    /// solid-angle weighted average luminance in a single pass over `img`.
    fn new_with_avg(img: &Image) -> (Option<EnvDistribution>, f32) {
        let (iw, ih) = (img.width as usize, img.height as usize);
        if iw == 0 || ih == 0 {
            return (None, 0.0);
        }
        let (w, h) = (iw.min(512), ih.min(256));
        let mut col_cdf = vec![0.0f32; h * (w + 1)];
        let mut col_density = vec![0.0f32; h * w];
        let mut row_w = vec![0.0f32; h];
        let mut row_buf = vec![0.0f32; w];

        let x_map: Vec<u16> = if iw == w { Vec::new() } else { (0..iw).map(|x| (x * w / iw) as u16).collect() };
        let inv_h_pi = PI / h as f32;
        let inv_ih_pi = PI / ih as f32;

        let mut avg_sum = 0.0f64;
        let mut avg_wsum = 0.0f64;
        let mut cur_gy = 0usize;

        for y in 0..ih {
            let gy = if ih == h { y } else { y * h / ih };
            if gy != cur_gy {
                let sin_t = ((cur_gy as f32 + 0.5) * inv_h_pi).sin();
                row_w[cur_gy] = Self::fill_row(w, cur_gy, sin_t, &row_buf, &mut col_cdf, &mut col_density);
                row_buf.fill(0.0);
                cur_gy = gy;
            }
            let px_row = &img.pixels[y * iw..(y + 1) * iw];
            let mut row_lum = 0.0f64;
            if x_map.is_empty() {
                for (x, p) in px_row.iter().enumerate() {
                    let l = (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).max(0.0);
                    row_buf[x] += l;
                    row_lum += l as f64;
                }
            } else {
                for (p, &gx) in px_row.iter().zip(&x_map) {
                    let l = (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).max(0.0);
                    row_buf[gx as usize] += l;
                    row_lum += l as f64;
                }
            }
            let s_y = ((y as f32 + 0.5) * inv_ih_pi).sin() as f64;
            avg_sum += row_lum * s_y;
            avg_wsum += iw as f64 * s_y;
        }
        let sin_t = ((cur_gy as f32 + 0.5) * inv_h_pi).sin();
        row_w[cur_gy] = Self::fill_row(w, cur_gy, sin_t, &row_buf, &mut col_cdf, &mut col_density);

        let avg = (avg_sum / avg_wsum.max(1e-30)) as f32;
        (Self::finish(w, h, &row_w, col_cdf, col_density), avg)
    }

    fn from_grid(w: usize, h: usize, grid: &[f32]) -> Option<EnvDistribution> {
        if w == 0 || h == 0 || grid.len() < w * h {
            return None;
        }
        let mut col_cdf = vec![0.0f32; h * (w + 1)];
        let mut col_density = vec![0.0f32; h * w];
        let mut row_w = vec![0.0f32; h];
        let inv_h_pi = PI / h as f32;
        for gy in 0..h {
            let sin_t = ((gy as f32 + 0.5) * inv_h_pi).sin();
            row_w[gy] = Self::fill_row(w, gy, sin_t, &grid[gy * w..(gy + 1) * w], &mut col_cdf, &mut col_density);
        }
        Self::finish(w, h, &row_w, col_cdf, col_density)
    }

    #[inline]
    fn sample(&self, u1: f32, u2: f32) -> (Vec3, f32) {
        let row = find_cdf(&self.row_cdf, self.h, u1);
        let row_den = self.row_density_scaled[row];
        if row_den <= 0.0 {
            return (Vec3::Z, 0.0);
        }
        let rc0 = self.row_cdf[row];
        let rc1 = self.row_cdf[row + 1];
        let dv = if rc1 > rc0 { (u1 - rc0) / (rc1 - rc0) } else { 0.5 };
        let v = ((row as f32 + dv.clamp(0.0, 0.999_999)) / self.h as f32).min(0.999_999);

        let stride = self.w + 1;
        let ccdf = &self.col_cdf[row * stride..(row + 1) * stride];
        let col = find_cdf(ccdf, self.w, u2);
        let cc0 = ccdf[col];
        let cc1 = ccdf[col + 1];
        let du = if cc1 > cc0 { (u2 - cc0) / (cc1 - cc0) } else { 0.5 };
        let u = ((col as f32 + du.clamp(0.0, 0.999_999)) / self.w as f32).min(0.999_999);

        // Grid row 0 is the top of the image (vv = 1 - v).
        // el = (vv - 0.5) * PI = PI/2 - v * PI => cos(el) = sin(v * PI), sin(el) = cos(v * PI).
        let (sin_theta, cos_theta) = (v * PI).sin_cos();
        let (sin_phi, cos_phi) = ((0.5 - u) * TAU).sin_cos();
        let dir = Vec3::new(cos_phi * sin_theta, sin_phi * sin_theta, cos_theta);
        let pdf = if sin_theta > 0.0 { row_den * self.col_density[row * self.w + col] / sin_theta } else { 0.0 };
        (dir, pdf)
    }

    #[inline]
    fn pdf(&self, dir: Vec3) -> f32 {
        let r_xy2 = dir.x * dir.x + dir.y * dir.y;
        let r_xy = r_xy2.sqrt();
        let u = -dir.y.atan2(dir.x) / TAU + 0.5;
        let v = dir.z.atan2(r_xy) * FRAC_1_PI + 0.5;
        let gy = ((1.0 - v) * self.h as f32).clamp(0.0, self.h as f32 - 1.0) as usize;
        let row_den = self.row_density_scaled[gy];
        if row_den <= 0.0 {
            return 0.0;
        }
        let gx = (u * self.w as f32).clamp(0.0, self.w as f32 - 1.0) as usize;
        let len2 = r_xy2 + dir.z * dir.z;
        let sin_theta = if len2 > 0.0 { r_xy / len2.sqrt() } else { 1.0 };
        if !(sin_theta > 0.0) {
            return 0.0;
        }
        row_den * self.col_density[gy * self.w + gx] / sin_theta
    }
}

impl Environment {
    fn new(scene: &Scene, data: Option<&Arc<ShadeData>>) -> Environment {
        let w = &scene.world;
        let strength = if w.strength.is_finite() { w.strength.max(0.0) } else { 0.0 };
        let program = w.node_tree.as_ref().and_then(|t| compile_world(t, &scene.node_groups));
        if let (Some(program), Some(data)) = (program, data) {
            let shader = WorldShader { program: Arc::new(program), data: data.clone() };
            let (gw, gh, grid) = shader.grid();
            let shader_avg = shading::grid_average(gw, gh, &grid);
            let dist = if shader.constant() { None } else { EnvDistribution::from_grid(gw, gh, &grid) };
            let color = shader.eval(Vec3::Z, RayState::camera());
            return Environment { color, hdri: None, strength: 1.0, dist, hdri_avg: 0.0, shader: Some(shader), shader_avg };
        }
        let hdri = w.hdri.and_then(|i| scene.images.get(i)).filter(|im| im.width > 0 && im.height > 0 && im.pixels.len() == (im.width * im.height) as usize).cloned();
        let (dist, hdri_avg) = match &hdri {
            Some(img) => EnvDistribution::new_with_avg(img),
            None => (None, 0.0),
        };
        Environment { color: w.color * strength, hdri, strength, dist, hdri_avg, shader: None, shader_avg: 0.0 }
    }

    /// Whether the world is the same colour in every direction.
    pub fn is_constant(&self) -> bool {
        match &self.shader {
            Some(s) => s.constant(),
            None => self.hdri.is_none(),
        }
    }

    /// Radiance towards `d` for a ray of type `ray` (the world tree's Light
    /// Path node sees it).
    pub fn eval_ray(&self, d: Vec3, ray: RayState) -> Vec3 {
        match &self.shader {
            Some(s) => s.eval(d, ray),
            None => self.eval(d),
        }
    }

    pub fn eval(&self, d: Vec3) -> Vec3 {
        if let Some(s) = &self.shader {
            return s.eval(d, RayState::default());
        }
        match &self.hdri {
            Some(img) => {
                let (u, v) = dir_to_equirect(d);
                let p = img.sample(u, v);
                Vec3::new(p[0], p[1], p[2]) * self.strength
            }
            None => self.color,
        }
    }

    /// Rough average radiance, for light selection.
    fn average(&self) -> f32 {
        if self.shader.is_some() {
            return self.shader_avg;
        }
        if self.hdri.is_some() {
            self.hdri_avg * self.strength
        } else {
            luminance(self.color)
        }
    }

    #[inline]
    fn sample(&self, u1: f32, u2: f32) -> (Vec3, f32) {
        match &self.dist {
            Some(d) => d.sample(u1, u2),
            None => (uniform_sphere(u1, u2), 0.25 * FRAC_1_PI),
        }
    }

    #[inline]
    fn pdf(&self, dir: Vec3) -> f32 {
        match &self.dist {
            Some(d) => d.pdf(dir),
            None => 0.25 * FRAC_1_PI,
        }
    }
}

/// Ray-type bits for [`crate::scene::RayVisibility`].
pub(crate) const VIS_CAMERA: u8 = 1;
pub(crate) const VIS_DIFFUSE: u8 = 2;
pub(crate) const VIS_GLOSSY: u8 = 4;
pub(crate) const VIS_TRANSMISSION: u8 = 8;
pub(crate) const VIS_VOLUME: u8 = 16;
pub(crate) const VIS_SHADOW: u8 = 32;
pub(crate) const VIS_ALL: u8 = 63;

fn vis_mask(v: &RayVisibility) -> u8 {
    let b = |on: bool, bit: u8| if on { bit } else { 0 };
    b(v.camera, VIS_CAMERA) | b(v.diffuse, VIS_DIFFUSE) | b(v.glossy, VIS_GLOSSY) | b(v.transmission, VIS_TRANSMISSION) | b(v.volume_scatter, VIS_VOLUME) | b(v.shadow, VIS_SHADOW)
}

/// Per-light settings beyond its shape.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LightInfo {
    /// Scene object index (light object, or the emissive mesh).
    pub object: u32,
    pub max_bounces: u32,
    pub cast_shadow: bool,
    pub use_mis: bool,
}

/// A mesh object that moves during the shutter: its own BVH in object space,
/// placed by its transform chain at the ray's time.
#[derive(Clone, Debug)]
pub(crate) struct MotionInstance {
    bvh: Bvh,
    /// Global index of its first triangle in [`PreparedScene::shade`].
    base: u32,
    chain: MotionChain,
}

/// The media a path is inside (material indices), innermost last.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct MediumStack {
    ids: [u32; 4],
    n: u8,
}

impl MediumStack {
    /// Cross the boundary of material `m`'s medium: enter when `entering`.
    pub fn cross(&mut self, m: u32, entering: bool) {
        if entering {
            if (self.n as usize) < self.ids.len() {
                self.ids[self.n as usize] = m;
                self.n += 1;
            }
        } else if let Some(i) = self.ids[..self.n as usize].iter().rposition(|&x| x == m) {
            self.ids.copy_within(i + 1..self.n as usize, i);
            self.n -= 1;
        }
    }
}

/// A scene flattened for path tracing. Build once, render many times (the
/// progressive viewport and the render farm reuse it). Owns all its data.
#[derive(Clone, Debug)]
pub struct PreparedScene {
    pub(crate) bvh: Bvh,
    /// Shading data of every triangle: the static BVH's, then each motion instance's.
    pub(crate) shade: Vec<TriShade>,
    pub(crate) materials: Vec<ShadeMaterial>,
    /// Homogeneous medium of each material (same indices as `materials`).
    pub(crate) material_volume: Vec<Option<VolumeCoeffs>>,
    /// Smoke domains' grids, by material (their boxes are volume
    /// boundaries with a zero homogeneous part).
    pub(crate) material_grid: Vec<Option<Arc<super::physics::GridMedium>>>,
    pub(crate) any_grid: bool,
    pub(crate) material_pass_index: Vec<u32>,
    pub(crate) images: Vec<Image>,
    pub(crate) lights: Vec<LightShape>,
    pub(crate) light_info: Vec<LightInfo>,
    pub(crate) light_dist: Option<Distribution1D>,
    /// Indices of [`LightShape::Area`] lights, which rays can hit.
    pub(crate) area_lights: Vec<u32>,
    pub(crate) world_light: Option<u32>,
    pub(crate) env: Environment,
    pub(crate) world_volume: Option<VolumeCoeffs>,
    pub(crate) camera: CameraRig,
    /// Per scene object: ray visibility bits, holdout, pass index.
    pub(crate) object_vis: Vec<u8>,
    pub(crate) object_holdout: Vec<bool>,
    pub(crate) object_pass_index: Vec<u32>,
    /// Some object hides from some ray type (rays must skip it).
    pub(crate) any_hidden: bool,
    /// Some material has a medium (rays must track volumes).
    pub(crate) any_volume: bool,
    /// Some node material lets light through (shadow rays shade them).
    pub(crate) any_transparent: bool,
    /// What node programs read (present when any material or the world
    /// uses nodes).
    pub(crate) shade_data: Option<Arc<ShadeData>>,
    instances: Vec<MotionInstance>,
    bounds: Aabb,
}

/// World-space triangles for the rasterized engines, in object order.
#[derive(Clone, Debug, Default)]
pub(crate) struct RasterGeometry {
    pub tris: Vec<TriGeom>,
    pub shade: Vec<TriShade>,
    /// (scene object index or u32::MAX for particles, first, end) per object.
    pub ranges: Vec<(u32, usize, usize)>,
}

/// What a ray hit.
pub(crate) enum SceneHit {
    Tri(Hit),
    /// An area light (light index) at distance t.
    Area(u32, f32),
}

// ---------------------------------------------------------------------------
// Fast affine matrix & single-pass mesh triangulation helpers

#[inline]
fn is_affine(m: &Mat4) -> bool {
    m.cols[0][3] == 0.0 && m.cols[1][3] == 0.0 && m.cols[2][3] == 0.0 && m.cols[3][3] == 1.0
}

#[inline]
fn mat4_det_negative(m: &Mat4) -> bool {
    if is_affine(m) {
        let c = &m.cols;
        let c0 = Vec3::new(c[0][0], c[0][1], c[0][2]);
        let c1 = Vec3::new(c[1][0], c[1][1], c[1][2]);
        let c2 = Vec3::new(c[2][0], c[2][1], c[2][2]);
        c0.cross(c1).dot(c2) < 0.0
    } else {
        m.determinant() < 0.0
    }
}

/// Fast inverse for affine 4x4 matrices (3x3 cofactors + translation),
/// falling back to `Mat4::inverse` for projective transforms.
#[inline]
fn fast_inverse(m: &Mat4) -> Mat4 {
    if !is_affine(m) {
        return m.inverse();
    }
    let c = &m.cols;
    let c0 = Vec3::new(c[0][0], c[0][1], c[0][2]);
    let c1 = Vec3::new(c[1][0], c[1][1], c[1][2]);
    let c2 = Vec3::new(c[2][0], c[2][1], c[2][2]);
    let r0 = c1.cross(c2);
    let det = c0.dot(r0);
    if det.abs() < 1e-30 {
        return Mat4::IDENTITY;
    }
    let inv_det = 1.0 / det;
    let r0 = r0 * inv_det;
    let r1 = c2.cross(c0) * inv_det;
    let r2 = c0.cross(c1) * inv_det;
    let t = Vec3::new(c[3][0], c[3][1], c[3][2]);
    let tx = -r0.dot(t);
    let ty = -r1.dot(t);
    let tz = -r2.dot(t);
    Mat4 {
        cols: [
            [r0.x, r1.x, r2.x, 0.0],
            [r0.y, r1.y, r2.y, 0.0],
            [r0.z, r1.z, r2.z, 0.0],
            [tx, ty, tz, 1.0],
        ],
    }
}

/// Fast normal transform `(M^-1)^T * n` for affine 4x4 matrices using 3x3 cofactors.
#[inline]
fn fast_normal_matrix(m: &Mat4) -> (Vec3, Vec3, Vec3) {
    let c = &m.cols;
    let c0 = Vec3::new(c[0][0], c[0][1], c[0][2]);
    let c1 = Vec3::new(c[1][0], c[1][1], c[1][2]);
    let c2 = Vec3::new(c[2][0], c[2][1], c[2][2]);
    let r0 = c1.cross(c2);
    let det = c0.dot(r0);
    if det.abs() < 1e-30 {
        return (Vec3::X, Vec3::Y, Vec3::Z);
    }
    let inv_det = 1.0 / det;
    (r0 * inv_det, c2.cross(c0) * inv_det, c0.cross(c1) * inv_det)
}

#[inline]
fn transform_positions<'a>(positions: &'a [Vec3], mesh_to: Option<&Mat4>) -> Cow<'a, [Vec3]> {
    let Some(m) = mesh_to else { return Cow::Borrowed(positions) };
    if *m == Mat4::IDENTITY {
        return Cow::Borrowed(positions);
    }
    let mut out = Vec::with_capacity(positions.len());
    if is_affine(m) {
        let c = &m.cols;
        let (x0, x1, x2) = (c[0][0], c[0][1], c[0][2]);
        let (y0, y1, y2) = (c[1][0], c[1][1], c[1][2]);
        let (z0, z1, z2) = (c[2][0], c[2][1], c[2][2]);
        let (t0, t1, t2) = (c[3][0], c[3][1], c[3][2]);
        for &p in positions {
            out.push(Vec3::new(
                x0 * p.x + y0 * p.y + z0 * p.z + t0,
                x1 * p.x + y1 * p.y + z1 * p.z + t1,
                x2 * p.x + y2 * p.y + z2 * p.z + t2,
            ));
        }
    } else {
        for &p in positions {
            out.push(m.transform_point(p));
        }
    }
    Cow::Owned(out)
}

/// Borrow an unmodified mesh directly from `scene.meshes`, or evaluate its
/// shape keys / modifier stack only when present.
fn borrow_or_eval_mesh(scene: &Scene, oi: usize) -> Option<Cow<'_, Mesh>> {
    let obj = &scene.objects[oi];
    let ObjectData::Mesh(mi) = obj.data else { return None };
    let base = scene.meshes.get(mi)?;
    if obj.modifiers.is_empty() && base.shape_keys.len() <= 1 {
        Some(Cow::Borrowed(base))
    } else {
        scene.evaluated_mesh(oi).map(Cow::Owned)
    }
}

/// Append one object's world-space triangles directly into `geoms` and `shades`,
/// eliminating mesh clones, double triangulation, per-quad Vec allocations, and
/// intermediate per-object buffers.
fn append_object_triangles(scene: &Scene, oi: usize, mesh_to: Option<&Mat4>, default_mat: u32, mat_override: Option<u32>, geoms: &mut Vec<TriGeom>, shades: &mut Vec<TriShade>) {
    let Some(mesh_cow) = borrow_or_eval_mesh(scene, oi) else { return };
    let mesh = mesh_cow.as_ref();
    if mesh.faces.is_empty() {
        return;
    }

    let slots = &scene.objects[oi].materials;
    let n_mats = scene.materials.len();
    let mut smooth = false;
    let mut all_tri_quad = true;
    let mut est_tris = 0usize;
    for f in &mesh.faces {
        let k = f.verts.len();
        if k >= 3 {
            est_tris += k - 2;
            if k > 4 {
                all_tri_quad = false;
            }
            smooth |= f.smooth;
        }
    }
    if est_tris == 0 {
        return;
    }

    let color_attr = mesh.color_attributes.get(mesh.render_color);

    // Slow fallback only for meshes containing n-gons (5+ vertices per face):
    // still triangulates ONCE instead of twice.
    if !all_tri_quad {
        let mut owned = mesh_cow.into_owned();
        if let Some(m) = mesh_to {
            owned.transform(m);
        }
        let tris = owned.triangulate();
        let vn = if smooth {
            let mut acc = vec![Vec3::ZERO; owned.positions.len()];
            for t in &tris {
                let [a, b, c] = t.verts.map(|v| owned.positions[v as usize]);
                let fn_ = (b - a).cross(c - a);
                acc[t.verts[0] as usize] += fn_;
                acc[t.verts[1] as usize] += fn_;
                acc[t.verts[2] as usize] += fn_;
            }
            for n in &mut acc {
                *n = n.normalize();
            }
            acc
        } else {
            Vec::new()
        };
        let offsets = if owned.color_attributes.is_empty() { Vec::new() } else { owned.corner_offsets() };
        geoms.reserve(tris.len());
        shades.reserve(tris.len());
        for t in tris {
            let face = &owned.faces[t.face as usize];
            let p0 = owned.positions[t.verts[0] as usize];
            let p1 = owned.positions[t.verts[1] as usize];
            let p2 = owned.positions[t.verts[2] as usize];
            let g = TriGeom::new(p0, p1, p2);
            let ng = g.e1.cross(g.e2).normalize();
            if ng == Vec3::ZERO || !(p0.x.is_finite() && p1.x.is_finite() && p2.x.is_finite()) {
                continue;
            }
            let n = if face.smooth {
                [
                    if vn[t.verts[0] as usize] == Vec3::ZERO { ng } else { vn[t.verts[0] as usize] },
                    if vn[t.verts[1] as usize] == Vec3::ZERO { ng } else { vn[t.verts[1] as usize] },
                    if vn[t.verts[2] as usize] == Vec3::ZERO { ng } else { vn[t.verts[2] as usize] },
                ]
            } else {
                [ng; 3]
            };
            let uv = if face.uvs.len() == face.verts.len() {
                [face.uvs[t.corners[0] as usize], face.uvs[t.corners[1] as usize], face.uvs[t.corners[2] as usize]]
            } else {
                [Vec2::ZERO; 3]
            };
            let material = mat_override.unwrap_or_else(|| slots.get(face.material as usize).copied().filter(|&m| m < n_mats).map_or(default_mat, |m| m as u32));
            let col = if offsets.is_empty() {
                [WHITE_RGBA; 3]
            } else {
                [
                    owned.corner_color(owned.render_color, &offsets, t.face as usize, t.corners[0] as usize),
                    owned.corner_color(owned.render_color, &offsets, t.face as usize, t.corners[1] as usize),
                    owned.corner_color(owned.render_color, &offsets, t.face as usize, t.corners[2] as usize),
                ]
            };
            geoms.push(g);
            shades.push(TriShade { n, uv, material, light: u32::MAX, object: oi as u32, col });
        }
        return;
    }

    // Fast single-pass path for triangle & quad meshes (zero mesh clone,
    // zero per-quad Vec allocations, zero sqrt in diagonal comparison).
    let pos_cow = transform_positions(&mesh.positions, mesh_to);
    let pos: &[Vec3] = pos_cow.as_ref();
    let flip = mesh_to.is_some_and(mat4_det_negative);

    geoms.reserve(est_tris);
    shades.reserve(est_tris);

    let mut vn: Vec<Vec3> = if smooth { vec![Vec3::ZERO; pos.len()] } else { Vec::new() };
    let mut smooth_tris: Vec<(usize, [u32; 3])> = if smooth { Vec::with_capacity(est_tris) } else { Vec::new() };

    let mut corner_off = 0usize;
    for face in &mesh.faces {
        let k = face.verts.len();
        let f_off = corner_off;
        corner_off += k;
        if k < 3 {
            continue;
        }
        let material = mat_override.unwrap_or_else(|| slots.get(face.material as usize).copied().filter(|&m| m < n_mats).map_or(default_mat, |m| m as u32));
        let has_uvs = face.uvs.len() == k;
        let is_smooth = face.smooth;

        let mut emit_tri = |v0: u32, v1: u32, v2: u32, uv_idx: [usize; 3], col_corner: [usize; 3]| {
            let p0 = pos[v0 as usize];
            let p1 = pos[v1 as usize];
            let p2 = pos[v2 as usize];
            let g = TriGeom::new(p0, p1, p2);
            let cross = g.e1.cross(g.e2);
            if smooth {
                vn[v0 as usize] += cross;
                vn[v1 as usize] += cross;
                vn[v2 as usize] += cross;
            }
            let ng = cross.normalize();
            if ng == Vec3::ZERO || !(p0.x.is_finite() && p1.x.is_finite() && p2.x.is_finite()) {
                return;
            }
            let uv = if has_uvs { [face.uvs[uv_idx[0]], face.uvs[uv_idx[1]], face.uvs[uv_idx[2]]] } else { [Vec2::ZERO; 3] };
            let col = match color_attr {
                None => [WHITE_RGBA; 3],
                Some(attr) => match attr.domain {
                    AttrDomain::Point => [
                        attr.data.get(v0 as usize).copied().unwrap_or(WHITE_RGBA),
                        attr.data.get(v1 as usize).copied().unwrap_or(WHITE_RGBA),
                        attr.data.get(v2 as usize).copied().unwrap_or(WHITE_RGBA),
                    ],
                    AttrDomain::Corner => [
                        attr.data.get(f_off + col_corner[0]).copied().unwrap_or(WHITE_RGBA),
                        attr.data.get(f_off + col_corner[1]).copied().unwrap_or(WHITE_RGBA),
                        attr.data.get(f_off + col_corner[2]).copied().unwrap_or(WHITE_RGBA),
                    ],
                },
            };
            let idx = shades.len();
            geoms.push(g);
            shades.push(TriShade { n: [ng; 3], uv, material, light: u32::MAX, object: oi as u32, col });
            if is_smooth {
                smooth_tris.push((idx, [v0, v1, v2]));
            }
        };

        if k == 3 {
            if !flip {
                emit_tri(face.verts[0], face.verts[1], face.verts[2], [0, 1, 2], [0, 1, 2]);
            } else {
                emit_tri(face.verts[2], face.verts[1], face.verts[0], [2, 1, 0], [0, 1, 2]);
            }
        } else {
            // k == 4: split along the shorter diagonal (squared distance avoids sqrt).
            let (fv, uvi) = if !flip {
                ([face.verts[0], face.verts[1], face.verts[2], face.verts[3]], [0usize, 1, 2, 3])
            } else {
                ([face.verts[3], face.verts[2], face.verts[1], face.verts[0]], [3usize, 2, 1, 0])
            };
            let d02 = (pos[fv[0] as usize] - pos[fv[2] as usize]).length_squared();
            let d13 = (pos[fv[1] as usize] - pos[fv[3] as usize]).length_squared();
            let (c0, c1, c2, c3) = if d02 <= d13 { (0, 1, 2, 3) } else { (1, 2, 3, 0) };
            emit_tri(fv[c0], fv[c1], fv[c2], [uvi[c0], uvi[c1], uvi[c2]], [c0, c1, c2]);
            emit_tri(fv[c0], fv[c2], fv[c3], [uvi[c0], uvi[c2], uvi[c3]], [c0, c2, c3]);
        }
    }

    if smooth {
        for n in &mut vn {
            *n = n.normalize();
        }
        for (idx, vs) in smooth_tris {
            let ng = shades[idx].n[0];
            let n0 = vn[vs[0] as usize];
            let n1 = vn[vs[1] as usize];
            let n2 = vn[vs[2] as usize];
            shades[idx].n = [
                if n0 == Vec3::ZERO { ng } else { n0 },
                if n1 == Vec3::ZERO { ng } else { n1 },
                if n2 == Vec3::ZERO { ng } else { n2 },
            ];
        }
    }
}

/// Triangles of one object in world space at time 0, with shading data.
fn object_triangles(scene: &Scene, oi: usize, mesh_to: Option<&Mat4>, default_mat: u32) -> (Vec<TriGeom>, Vec<TriShade>) {
    let mut geoms = Vec::new();
    let mut shades = Vec::new();
    append_object_triangles(scene, oi, mesh_to, default_mat, None, &mut geoms, &mut shades);
    (geoms, shades)
}

impl PreparedScene {
    /// Flatten `scene` for rendering from its active camera.
    pub fn new(scene: &Scene) -> PreparedScene {
        Self::build(scene, false).0
    }

    /// What the rasterized engines need: everything but the BVH (moving
    /// objects are placed at the current frame), every material compiled
    /// to a node program (legacy materials through an equivalent
    /// Principled tree), and the world-space triangles in object order with
    /// each object's range.
    pub(crate) fn new_raster(scene: &Scene) -> (PreparedScene, RasterGeometry) {
        let (p, g) = Self::build(scene, true);
        (p, g.unwrap_or_default())
    }

    fn build(scene: &Scene, raster: bool) -> (PreparedScene, Option<RasterGeometry>) {
        let mut materials: Vec<ShadeMaterial> = Vec::with_capacity(scene.materials.len() + 1);
        for m in &scene.materials {
            materials.push(ShadeMaterial::from(m, scene.images.len()));
        }
        // Node trees replace the legacy fields.
        for (sm, m) in materials.iter_mut().zip(&scene.materials) {
            if let Some(t) = &m.node_tree {
                sm.program = compile_material(t, &scene.node_groups).map(Arc::new);
            } else if raster {
                sm.program = compile_material(&shading::legacy_tree(m), &scene.node_groups).map(Arc::new);
            }
            if sm.program.is_some() {
                sm.emission = Vec3::ZERO;
            }
        }
        let default_mat = materials.len() as u32;
        materials.push(ShadeMaterial::from(&Material::default(), 0));
        if raster {
            materials[default_mat as usize].program = compile_material(&shading::legacy_tree(&Material::default()), &scene.node_groups).map(Arc::new);
        }
        let any_nodes = raster || materials.iter().any(|m| m.program.is_some()) || scene.world.node_tree.is_some();
        let mut shade_data = any_nodes.then(|| ShadeData::new(scene, true));
        let mut material_volume: Vec<Option<VolumeCoeffs>> = scene
            .materials
            .iter()
            .zip(&materials)
            .map(|(m, sm)| match (&sm.program, &shade_data) {
                (Some(p), Some(d)) => shading::volume_coeffs(p, d),
                _ => m.volume.as_ref().map(VolumeCoeffs::from_settings),
            })
            .collect();
        material_volume.push(None);
        let mut material_pass_index: Vec<u32> = Vec::with_capacity(scene.materials.len() + 1);
        for m in &scene.materials {
            material_pass_index.push(m.pass_index);
        }
        material_pass_index.push(0);
        let any_volume = material_volume.iter().any(Option::is_some);

        let n_obj = scene.objects.len();
        let mut object_vis = Vec::with_capacity(n_obj);
        let mut object_holdout = Vec::with_capacity(n_obj);
        let mut object_pass_index = Vec::with_capacity(n_obj);
        let mut visible_flags = Vec::with_capacity(n_obj);
        let mut any_hidden = false;
        for (i, o) in scene.objects.iter().enumerate() {
            let vm = vis_mask(&o.visibility);
            let vis = scene.is_visible(i);
            object_vis.push(vm);
            object_holdout.push(o.holdout);
            object_pass_index.push(o.pass_index);
            visible_flags.push(vis);
            if vis && (vm != VIS_ALL || o.holdout) {
                any_hidden = true;
            }
        }

        // Simulations: smoke domains become media, particles add geometry.
        let hidden_emitters = super::physics::hidden_emitters(scene);
        let domains = super::physics::domains(scene);
        let mut material_grid: Vec<Option<Arc<super::physics::GridMedium>>> = vec![None; materials.len()];
        let mut domain_mat = std::collections::HashMap::new();
        for (oi, g) in domains {
            domain_mat.insert(oi, materials.len() as u32);
            materials.push(ShadeMaterial::from(&Material::default(), 0));
            material_volume.push(Some(VolumeCoeffs::default()));
            material_pass_index.push(0);
            material_grid.push(Some(Arc::new(g)));
        }
        let any_grid = !domain_mat.is_empty();
        let any_volume = any_volume || any_grid;

        // Pre-size triangle buffers across all visible static mesh objects.
        let mut est_total_tris = 0usize;
        for oi in 0..n_obj {
            if !visible_flags[oi] || hidden_emitters[oi] {
                continue;
            }
            if let ObjectData::Mesh(mi) = scene.objects[oi].data {
                if raster || domain_mat.contains_key(&oi) || !scene.has_motion(oi) {
                    if let Some(m) = scene.meshes.get(mi) {
                        est_total_tris += m.faces.len() * 2;
                    }
                }
            }
        }

        let mut geoms = Vec::with_capacity(est_total_tris);
        let mut shades = Vec::with_capacity(est_total_tris);
        let mut moving = Vec::new();
        {
            let (g, s) = super::physics::particle_triangles(scene, default_mat, &|src, m| object_triangles(scene, src, Some(m), default_mat));
            geoms.extend(g);
            shades.extend(s);
        }
        let mut ranges = Vec::new();
        if raster && !geoms.is_empty() {
            ranges.push((u32::MAX, 0, geoms.len()));
        }
        for oi in 0..n_obj {
            if !visible_flags[oi] || !matches!(scene.objects[oi].data, ObjectData::Mesh(_)) || hidden_emitters[oi] {
                continue;
            }
            let dm = domain_mat.get(&oi).copied();
            if raster {
                let start = geoms.len();
                let wm = scene.world_matrix(oi);
                append_object_triangles(scene, oi, Some(&wm), default_mat, dm, &mut geoms, &mut shades);
                ranges.push((oi as u32, start, geoms.len()));
                continue;
            }
            if dm.is_some() {
                let wm = scene.world_matrix(oi);
                append_object_triangles(scene, oi, Some(&wm), default_mat, dm, &mut geoms, &mut shades);
                continue;
            }
            if scene.has_motion(oi) {
                moving.push(oi);
                continue;
            }
            let wm = scene.world_matrix(oi);
            append_object_triangles(scene, oi, Some(&wm), default_mat, None, &mut geoms, &mut shades);
        }
        let raster_geo = raster.then(|| RasterGeometry { tris: core::mem::take(&mut geoms), shade: core::mem::take(&mut shades), ranges });
        let (bvh, order) = Bvh::build(geoms);
        let mut shade: Vec<TriShade> = order.iter().map(|&i| shades[i as usize]).collect();
        let mut bounds_raster = Aabb::EMPTY;
        if let Some(g) = &raster_geo {
            for t in &g.tris {
                bounds_raster.grow(t.v0);
                bounds_raster.grow(t.v0 + t.e1);
                bounds_raster.grow(t.v0 + t.e2);
            }
        }
        let mut instances = Vec::new();
        let mut bounds = if raster { bounds_raster } else { bvh.bounds() };
        for oi in moving {
            let (g, s) = object_triangles(scene, oi, None, default_mat);
            if g.is_empty() {
                continue;
            }
            let (ib, iorder) = Bvh::build(g);
            let base = shade.len() as u32;
            shade.extend(iorder.iter().map(|&i| s[i as usize]));
            let chain = MotionChain::from_scene(scene, oi);
            let lb = ib.bounds();
            for t in [0.0, 1.0] {
                let m = chain.matrix(t);
                for c in 0..8 {
                    let p = Vec3::new(if c & 1 == 0 { lb.min.x } else { lb.max.x }, if c & 2 == 0 { lb.min.y } else { lb.max.y }, if c & 4 == 0 { lb.min.z } else { lb.max.z });
                    bounds.grow(m.transform_point(p));
                }
            }
            instances.push(MotionInstance { bvh: ib, base, chain });
        }
        let radius = if bounds.is_empty() { 1.0 } else { (bounds.size().length() * 0.5).max(1e-3) };

        let camera = match scene.active_camera.filter(|&c| c < n_obj) {
            Some(ci) => {
                let cam = match &scene.objects[ci].data {
                    ObjectData::Camera(c) => *c,
                    _ => Camera::default(),
                };
                let focus = cam.dof.focus_object.filter(|&f| f < n_obj).map(|f| scene.world_matrix(f).transform_point(Vec3::ZERO));
                let motion = scene.has_motion(ci).then(|| MotionChain::from_scene(scene, ci));
                CameraRig::new(&scene.world_matrix(ci), &cam, focus, motion)
            }
            None => CameraRig::new(&Mat4::look_at(Vec3::new(7.36, -6.93, 4.96), Vec3::ZERO, Vec3::Z).inverse(), &Camera::default(), None, None),
        };

        // Lights and their selection weights (estimated emitted power).
        let mut lights = Vec::new();
        let mut light_info = Vec::new();
        let mut power = Vec::new();
        for oi in 0..n_obj {
            let ObjectData::Light(l) = &scene.objects[oi].data else { continue };
            if !visible_flags[oi] || !(l.power > 0.0) || !l.power.is_finite() {
                continue;
            }
            let m = scene.world_matrix(oi);
            let pos = m.transform_point(Vec3::ZERO);
            let axis = m.transform_vector(-Vec3::Z).normalize();
            let color = l.color.max(Vec3::ZERO);
            let lum = luminance(color);
            let info = LightInfo { object: oi as u32, max_bounces: l.max_bounces, cast_shadow: l.cast_shadow, use_mis: l.use_mis };
            match l.kind {
                LightKind::Point | LightKind::Spot { .. } => {
                    let intensity = color * (l.power / (4.0 * PI));
                    let spot = match l.kind {
                        LightKind::Spot { angle, blend } => {
                            let cos_half = (angle.clamp(1e-4, PI) * 0.5).cos();
                            Some((axis, cos_half, (1.0 - cos_half) * blend.clamp(0.0, 1.0)))
                        }
                        _ => None,
                    };
                    lights.push(LightShape::Point { pos, radius: l.radius.max(0.0), intensity, spot });
                    power.push(l.power * lum);
                }
                LightKind::Sun => {
                    let half = (l.radius.clamp(0.0, PI) * 0.5).min(PI * 0.5);
                    lights.push(LightShape::Sun { to_light: -axis, cos_max: half.cos(), irradiance: color * l.power });
                    power.push(l.power * lum * PI * radius * radius);
                }
                LightKind::Area { .. } => {
                    let (sx, sy) = l.area_size();
                    let u = m.transform_vector(Vec3::X) * (sx * 0.5);
                    let v = m.transform_vector(Vec3::Y) * (sy * 0.5);
                    let ellipse = matches!(l.shape, AreaShape::Disk | AreaShape::Ellipse);
                    let area = u.cross(v).length() * if ellipse { PI } else { 4.0 };
                    if !(area > 0.0) || !area.is_finite() {
                        continue;
                    }
                    let spread = spread_params(l.spread);
                    lights.push(LightShape::Area { center: pos, u, v, normal: axis, area, radiance: color * (l.power / (area * PI)), ellipse, spread });
                    power.push(l.power * lum);
                }
            }
            light_info.push(info);
        }

        // Skip scanning all BVH triangles when no material can emit light.
        let any_emissive = !bvh.tris.is_empty()
            && materials.iter().any(|m| match &m.program {
                Some(p) => p.info.emission,
                None => m.emission != Vec3::ZERO,
            });
        if any_emissive {
            for (prim, s) in shade.iter_mut().enumerate().take(bvh.tris.len()) {
                let mat = &materials[s.material as usize];
                let e = match (&mat.program, &shade_data) {
                    (Some(p), Some(d)) => {
                        if !p.info.emission {
                            continue;
                        }
                        shading::emission_estimate(d, p, &bvh.tris[prim], s, material_pass_index.get(s.material as usize).copied().unwrap_or(0) as f32)
                    }
                    _ => mat.emission,
                };
                if e == Vec3::ZERO {
                    continue;
                }
                let g = &bvh.tris[prim];
                let area = 0.5 * g.e1.cross(g.e2).length();
                s.light = lights.len() as u32;
                lights.push(LightShape::Tri { prim: prim as u32, area, radiance: e });
                light_info.push(LightInfo { object: s.object, max_bounces: u32::MAX, cast_shadow: true, use_mis: true });
                // Two-sided emitter: power = L * A * pi per side.
                power.push(luminance(e) * area * 2.0 * PI);
            }
        }

        // Node programs read the camera (Texture Coordinate, Camera Data).
        if let Some(d) = shade_data.as_mut() {
            d.camera = Some(camera.pose);
            d.tan_half = match camera.lens {
                super::camera::Lens::Perspective { tan_half } => tan_half,
                _ => 0.4,
            };
        }
        let shade_data = shade_data.map(Arc::new);
        let any_transparent = materials.iter().any(|m| m.program.as_ref().is_some_and(|p| p.info.transparent));
        let env = Environment::new(scene, shade_data.as_ref());
        let env_avg = env.average();
        let world_light = (env_avg > 0.0).then(|| {
            lights.push(LightShape::World);
            light_info.push(LightInfo { object: u32::MAX, max_bounces: u32::MAX, cast_shadow: true, use_mis: true });
            power.push(env_avg * 4.0 * PI * PI * radius * radius);
            lights.len() as u32 - 1
        });
        let area_lights = lights.iter().enumerate().filter(|(_, l)| matches!(l, LightShape::Area { .. })).map(|(i, _)| i as u32).collect();
        let light_dist = Distribution1D::new(&power);
        let world_volume = scene.world.volume.as_ref().map(VolumeCoeffs::from_settings).filter(|v| !v.is_empty());

        let p = PreparedScene {
            bvh,
            shade,
            materials,
            material_volume,
            material_grid,
            any_grid,
            material_pass_index,
            images: scene.images.clone(),
            lights,
            light_info,
            light_dist,
            area_lights,
            world_light,
            env,
            world_volume,
            camera,
            object_vis,
            object_holdout,
            object_pass_index,
            any_hidden,
            any_volume: any_volume || world_volume.is_some(),
            any_transparent,
            shade_data,
            instances,
            bounds,
        };
        (p, raster_geo)
    }

    /// World-space bounds of the renderable geometry.
    pub fn bounds(&self) -> Aabb {
        self.bounds
    }

    /// Number of triangles (static and moving).
    pub fn triangle_count(&self) -> usize {
        self.shade.len()
    }

    /// Object index of the nearest surface along a ray, if any.
    pub fn pick_ray(&self, o: Vec3, d: Vec3) -> Option<usize> {
        self.nearest_tri(o, d.normalize(), f32::INFINITY, 0.0).map(|h| self.shade[h.prim as usize].object as usize)
    }

    /// Nearest triangle (static or moving at `time`).
    fn nearest_tri(&self, o: Vec3, d: Vec3, tmax: f32, time: f32) -> Option<Hit> {
        let mut best = self.bvh.intersect(o, d, tmax);
        let mut tmax = best.map_or(tmax, |h| h.t);
        for inst in &self.instances {
            let inv = fast_inverse(&inst.chain.matrix(time));
            // Unnormalised local direction keeps t in world units.
            if let Some(h) = inst.bvh.intersect(inv.transform_point(o), inv.transform_vector(d), tmax) {
                tmax = h.t;
                best = Some(Hit { prim: inst.base + h.prim, ..h });
            }
        }
        best
    }

    /// The world-space triangle and shading data of global triangle `prim` at `time`.
    pub(crate) fn triangle(&self, prim: u32, time: f32) -> (TriGeom, TriShade) {
        let sh = self.shade[prim as usize];
        if (prim as usize) < self.bvh.tris.len() {
            return (self.bvh.tris[prim as usize], sh);
        }
        let inst = self.instances.iter().rev().find(|i| prim >= i.base).expect("motion instance");
        let g = inst.bvh.tris[(prim - inst.base) as usize];
        let m = inst.chain.matrix(time);
        let v0 = m.transform_point(g.v0);
        let wg = TriGeom::new(v0, m.transform_point(g.v0 + g.e1), m.transform_point(g.v0 + g.e2));
        let n = if is_affine(&m) {
            let (nc0, nc1, nc2) = fast_normal_matrix(&m);
            sh.n.map(|v| (nc0 * v.x + nc1 * v.y + nc2 * v.z).normalize())
        } else {
            let nm = m.inverse().transpose();
            sh.n.map(|n| nm.transform_vector(n).normalize())
        };
        (wg, TriShade { n, ..sh })
    }

    /// Visibility of whatever `h` is for ray-type bits `mask`.
    fn hit_visible(&self, h: &SceneHit, mask: u8) -> bool {
        let object = match h {
            SceneHit::Tri(h) => self.shade[h.prim as usize].object,
            SceneHit::Area(li, _) => self.light_info[*li as usize].object,
        };
        self.object_vis.get(object as usize).is_none_or(|v| v & mask != 0)
    }

    /// Nearest hit within `tmax` visible to rays of type `mask` (objects
    /// hidden from it are passed through).
    pub(crate) fn intersect_ray(&self, o: Vec3, d: Vec3, tmax: f32, time: f32, mask: u8) -> Option<SceneHit> {
        let mut origin = o;
        let mut travelled = 0.0f32;
        for _ in 0..256 {
            let h = self.nearest_any(origin, d, tmax - travelled, time)?;
            if !self.any_hidden || self.hit_visible(&h, mask) {
                return Some(match h {
                    SceneHit::Tri(mut hit) => {
                        hit.t += travelled;
                        SceneHit::Tri(hit)
                    }
                    SceneHit::Area(li, t) => SceneHit::Area(li, t + travelled),
                });
            }
            let t = match h {
                SceneHit::Tri(hit) => hit.t,
                SceneHit::Area(_, t) => t,
            };
            let p = origin + d * t;
            let step = 1e-4 * (1.0 + p.abs().max_elem());
            origin = p + d * step;
            travelled += t + step;
        }
        None
    }

    fn nearest_any(&self, o: Vec3, d: Vec3, tmax: f32, time: f32) -> Option<SceneHit> {
        let tri = self.nearest_tri(o, d, tmax, time);
        let mut best = tri.map(SceneHit::Tri);
        let mut tmax = tri.map_or(tmax, |h| h.t);
        for &li in &self.area_lights {
            if let LightShape::Area { center, u, v, normal, ellipse, .. } = &self.lights[li as usize] {
                let dn = d.dot(*normal);
                if dn >= 0.0 {
                    continue; // back side
                }
                let t = (*center - o).dot(*normal) / dn;
                if !(t > 0.0 && t < tmax) {
                    continue;
                }
                let q = o + d * t - *center;
                let (a, b) = (q.dot(*u) / u.length_squared(), q.dot(*v) / v.length_squared());
                let inside = if *ellipse { a * a + b * b <= 1.0 } else { a.abs() <= 1.0 && b.abs() <= 1.0 };
                if inside {
                    tmax = t;
                    best = Some(SceneHit::Area(li, t));
                }
            }
        }
        best
    }

    /// Whether the material's surface is a pass-through boundary of its medium.
    pub(crate) fn null_surface(&self, material: u32) -> bool {
        self.material_volume.get(material as usize).is_some_and(Option::is_some)
    }

    /// Combined coefficients of the media in `stack` and the world's.
    pub(crate) fn medium(&self, stack: &MediumStack) -> Option<VolumeCoeffs> {
        let mut m = self.world_volume;
        for &id in &stack.ids[..stack.n as usize] {
            if let Some(Some(v)) = self.material_volume.get(id as usize) {
                m = Some(match m {
                    Some(a) => a.add(v),
                    None => *v,
                });
            }
        }
        m
    }

    /// Smoke grids among the media in `stack`.
    fn stack_grids<'a>(&'a self, stack: &MediumStack) -> impl Iterator<Item = &'a super::physics::GridMedium> + 'a {
        let ids = stack.ids;
        ids.into_iter().take(stack.n as usize).filter_map(move |id| self.material_grid.get(id as usize).and_then(|g| g.as_deref()))
    }

    /// The part of `[0, tmax]` along the ray where `stack`'s grids may have
    /// smoke, and the majorant there; `None` without grids.
    fn grid_span(&self, stack: &MediumStack, base: &VolumeCoeffs, o: Vec3, d: Vec3, tmax: f32) -> Option<(f32, f32)> {
        if !self.any_grid {
            return None;
        }
        let mut maj = base.sigma_t().max_elem();
        let mut any = false;
        let mut end = 0.0f32;
        for g in self.stack_grids(stack) {
            any = true;
            maj += g.majorant();
            if let Some((_, t1)) = g.clip(o, d, tmax) {
                end = end.max(t1);
            }
        }
        if !any {
            return None;
        }
        // Past every grid only the homogeneous part remains.
        let end = if base.sigma_t().max_elem() > 0.0 || base.emission != Vec3::ZERO { tmax } else { end.min(tmax) };
        Some((maj, end))
    }

    /// Coefficients at `p` of the media in `stack` (homogeneous part `base`).
    fn medium_at(&self, stack: &MediumStack, base: &VolumeCoeffs, p: Vec3) -> VolumeCoeffs {
        let mut m = *base;
        for g in self.stack_grids(stack) {
            let c = g.at(p);
            m = VolumeCoeffs { sigma_a: m.sigma_a + c.sigma_a, sigma_s: m.sigma_s + c.sigma_s, emission: m.emission + c.emission, anisotropy: m.anisotropy };
        }
        m
    }

    /// Track a path segment through the media in `stack` when it holds
    /// smoke grids: (emission gathered, outcome, coefficients where it
    /// scattered). `None` means the media are homogeneous.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn grid_track(&self, stack: &MediumStack, base: &VolumeCoeffs, o: Vec3, d: Vec3, tmax: f32, terminate: bool, rng: &mut super::rng::Rng) -> Option<(Vec3, super::volume::Track, VolumeCoeffs)> {
        use super::volume::Track;
        let (maj, end) = self.grid_span(stack, base, o, d, tmax)?;
        let at = |t: f32| self.medium_at(stack, base, o + d * t);
        if terminate || maj <= 0.0 {
            let (tr, le) = self.march_grid(stack, base, o, d, end);
            return Some((le, Track::Pass(tr), *base));
        }
        let (track, le) = super::volume::delta_track_fn(maj, end, rng, &mut |t| at(t));
        let m = match track {
            Track::Scatter(t, _) => at(t),
            _ => *base,
        };
        Some((le, track, m))
    }

    /// Transmittance and emission through grids by ray marching (shadow
    /// rays; paths past their last bounce).
    fn march_grid(&self, stack: &MediumStack, base: &VolumeCoeffs, o: Vec3, d: Vec3, end: f32) -> (Vec3, Vec3) {
        let dx = self.stack_grids(stack).map(|g| g.grid.dx).fold(f32::MAX, f32::min);
        if !end.is_finite() || end <= 0.0 {
            return (base.transmittance(end.max(0.0)), base.emission_integral(end.max(0.0)));
        }
        let steps = ((end / (dx * 0.5).max(1e-4)).ceil() as usize).clamp(4, 512);
        super::volume::march(end, steps, &mut |t| self.medium_at(stack, base, o + d * t))
    }

    /// Transmittance of `[0, t]` along a ray through the media in `stack`.
    fn segment_transmittance(&self, stack: &MediumStack, m: &VolumeCoeffs, o: Vec3, d: Vec3, t: f32) -> Vec3 {
        match self.grid_span(stack, m, o, d, t) {
            Some((_, end)) => {
                let (tr, _) = self.march_grid(stack, m, o, d, end);
                // Past the grids, the homogeneous part alone.
                tr.mul_elem(m.transmittance((t - end).max(0.0)))
            }
            None => m.transmittance(t),
        }
    }

    /// Transmittance of a shadow ray: zero when an opaque surface blocks it,
    /// else the product of medium transmittances through volume boundaries
    /// and objects hidden from shadows (at most `max_transparent` crossings).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn shadow(&self, o: Vec3, d: Vec3, tmax: f32, time: f32, stack: MediumStack, max_transparent: u32) -> Vec3 {
        if !self.any_hidden && !self.any_volume && !self.any_transparent && self.instances.is_empty() {
            return if self.bvh.occluded(o, d, tmax) { Vec3::ZERO } else { Vec3::ONE };
        }
        let mut stack = stack;
        let mut origin = o;
        let mut left = tmax;
        let mut tr = Vec3::ONE;
        let mut crossings = 0;
        loop {
            let hit = self.nearest_tri(origin, d, left, time);
            let seg = hit.map_or(left, |h| h.t);
            if let Some(m) = self.medium(&stack) {
                tr = tr.mul_elem(self.segment_transmittance(&stack, &m, origin, d, seg));
            }
            let Some(h) = hit else { return tr };
            let sh = &self.shade[h.prim as usize];
            let hidden = self.object_vis.get(sh.object as usize).is_some_and(|v| v & VIS_SHADOW == 0);
            let null = self.null_surface(sh.material);
            if !hidden && !null {
                // Transparent node materials let some light through.
                let t = if self.any_transparent { self.shadow_transparency(&h, d, time) } else { Vec3::ZERO };
                if t == Vec3::ZERO {
                    return Vec3::ZERO;
                }
                tr = tr.mul_elem(t);
            }
            crossings += 1;
            if crossings > max_transparent || tr.max_elem() <= 1e-6 {
                return Vec3::ZERO;
            }
            if null && !hidden {
                let (g, _) = self.triangle(h.prim, time);
                stack.cross(sh.material, g.e1.cross(g.e2).dot(d) < 0.0);
            }
            let p = origin + d * h.t;
            let step = 1e-4 * (1.0 + p.abs().max_elem());
            origin = p + d * step;
            left -= h.t + step;
            if left <= 0.0 {
                return tr;
            }
        }
    }

    fn select_pmf(&self, light: u32) -> f32 {
        self.light_dist.as_ref().map_or(0.0, |d| d.pmf(light as usize))
    }

    /// Pdf (solid angle, with selection) that NEE would have sampled the
    /// point at distance `t` along `d` on emissive triangle / area light `light`
    /// with geometric normal `n`.
    pub(crate) fn surface_light_pdf(&self, light: u32, d: Vec3, t: f32, n: Vec3) -> f32 {
        let area = match &self.lights[light as usize] {
            LightShape::Tri { area, .. } | LightShape::Area { area, .. } => *area,
            _ => return 0.0,
        };
        let cos = n.dot(d).abs();
        if cos <= 0.0 {
            return 0.0;
        }
        self.select_pmf(light) * t * t / (area * cos)
    }

    /// Pdf that NEE would have sampled world direction `d`.
    pub(crate) fn world_pdf(&self, d: Vec3) -> f32 {
        self.world_light.map_or(0.0, |w| self.select_pmf(w) * self.env.pdf(d))
    }

    pub(crate) fn has_lights(&self) -> bool {
        self.light_dist.is_some()
    }

    /// Pick a light by power and sample a point on it as seen from `p`.
    /// Returns the light index with the sample.
    pub(crate) fn sample_light(&self, p: Vec3, rng: &mut Rng) -> Option<(u32, LightSample)> {
        let dist = self.light_dist.as_ref()?;
        let (li, sel) = dist.sample_discrete(rng.f32());
        let (u1, u2) = (rng.f32(), rng.f32());
        let s = match &self.lights[li] {
            LightShape::Point { pos, radius, intensity, spot } => {
                let mut target = *pos;
                if *radius > 0.0 {
                    let axis = (*pos - p).normalize();
                    let (t, b) = onb(axis);
                    let (dx, dy) = concentric_disk(u1, u2);
                    target += (t * dx + b * dy) * *radius;
                }
                let to = target - p;
                let d2 = to.length_squared();
                if d2 <= 1e-12 {
                    return None;
                }
                let dist = d2.sqrt();
                let wi = to / dist;
                let mut li = *intensity / d2;
                if let Some((axis, cos_half, blend)) = spot {
                    let c = axis.dot(-wi);
                    let x = if *blend > 0.0 { ((c - cos_half) / blend).clamp(0.0, 1.0) } else if c >= *cos_half { 1.0 } else { 0.0 };
                    li *= x * x * (3.0 - 2.0 * x);
                }
                Some(LightSample { wi, dist, li, pdf: sel, delta: true })
            }
            LightShape::Sun { to_light, cos_max, irradiance } => {
                let wi = if *cos_max < 1.0 {
                    let (t, b) = onb(*to_light);
                    let l = uniform_cone(u1, u2, *cos_max);
                    (t * l.x + b * l.y + *to_light * l.z).normalize()
                } else {
                    *to_light
                };
                Some(LightSample { wi, dist: f32::INFINITY, li: *irradiance, pdf: sel, delta: true })
            }
            LightShape::Area { center, u, v, normal, area, radiance, ellipse, spread } => {
                let (a, b) = if *ellipse { concentric_disk(u1, u2) } else { (2.0 * u1 - 1.0, 2.0 * u2 - 1.0) };
                let q = *center + *u * a + *v * b;
                self.area_sample(p, q, *normal, *area, *radiance, sel, false).map(|mut s| {
                    s.li *= spread_attenuation(*spread, -s.wi.dot(*normal));
                    s
                })
            }
            LightShape::Tri { prim, area, radiance } => {
                let g = &self.bvh.tris[*prim as usize];
                let su = u1.sqrt();
                let q = g.v0 + g.e1 * (1.0 - su) + g.e2 * (u2 * su);
                self.area_sample(p, q, g.e1.cross(g.e2).normalize(), *area, *radiance, sel, true).map(|mut s| {
                    // Node emission varies over the surface: evaluate it here.
                    if let Some(e) = self.node_emission(*prim, q, s.wi) {
                        s.li = e;
                    }
                    s
                })
            }
            LightShape::World => {
                let (wi, pdf) = self.env.sample(u1, u2);
                (pdf > 0.0).then(|| LightSample { wi, dist: f32::INFINITY, li: self.env.eval(wi), pdf: pdf * sel, delta: false })
            }
        };
        s.map(|s| (li as u32, s))
    }

    #[allow(clippy::too_many_arguments)]
    fn area_sample(&self, p: Vec3, q: Vec3, n: Vec3, area: f32, radiance: Vec3, sel: f32, two_sided: bool) -> Option<LightSample> {
        let to = q - p;
        let d2 = to.length_squared();
        if d2 <= 1e-12 {
            return None;
        }
        let dist = d2.sqrt();
        let wi = to / dist;
        let cos = -n.dot(wi);
        let cos = if two_sided { cos.abs() } else { cos };
        if cos <= 1e-6 {
            return None;
        }
        Some(LightSample { wi, dist, li: radiance, pdf: sel * d2 / (area * cos), delta: false })
    }
}

/// Spread of an area light: (tan of half the spread, normalisation), or
/// `None` for the full Lambertian hemisphere. The normalisation keeps the
/// emitted power: the attenuated cosine lobe integrates to pi.
fn spread_params(spread: f32) -> Option<(f32, f32)> {
    if !spread.is_finite() || spread >= PI - 1e-4 {
        return None;
    }
    let half = (spread.max(1e-3) * 0.5).min(PI * 0.5 - 1e-4);
    let t = half.tan();
    // 2 pi k [t sin²θm / 2 - θm / 2 + sin 2θm / 4] = pi, θm = atan t = half.
    let i = t * half.sin().powi(2) * 0.5 - half * 0.5 + (2.0 * half).sin() * 0.25;
    Some((t, 1.0 / (2.0 * i.max(1e-9))))
}

/// Cycles' soft-box spread falloff for emission at angle `cos` from the normal.
pub(crate) fn spread_attenuation(spread: Option<(f32, f32)>, cos: f32) -> f32 {
    match spread {
        None => 1.0,
        Some((tan_half, norm)) => {
            if cos <= 0.0 {
                return 0.0;
            }
            let tan_a = (1.0 - cos * cos).max(0.0).sqrt() / cos;
            ((tan_half - tan_a) * norm).max(0.0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::primitives;
    use crate::math::Quat;
    use crate::mesh::ColorAttribute;
    use crate::scene::Transform;

    fn ref_equirect_to_dir(u: f32, v: f32) -> Vec3 {
        let phi = (0.5 - u) * TAU;
        let el = (v - 0.5) * PI;
        Vec3::new(phi.cos() * el.cos(), phi.sin() * el.cos(), el.sin())
    }

    struct RefEnvDist {
        w: usize,
        h: usize,
        rows: Distribution1D,
        cols: Vec<Option<Distribution1D>>,
    }

    impl RefEnvDist {
        fn new(img: &Image) -> Option<RefEnvDist> {
            let (iw, ih) = (img.width as usize, img.height as usize);
            let (w, h) = (iw.min(512), ih.min(256));
            let mut grid = vec![0.0f32; w * h];
            for y in 0..ih {
                let gy = y * h / ih;
                for x in 0..iw {
                    let p = img.pixels[y * iw + x];
                    grid[gy * w + x * w / iw] += luminance(Vec3::new(p[0], p[1], p[2])).max(0.0);
                }
            }
            let mut row_w = Vec::with_capacity(h);
            let mut cols = Vec::with_capacity(h);
            for gy in 0..h {
                let sin_theta = ((gy as f32 + 0.5) / h as f32 * PI).sin();
                let row: Vec<f32> = grid[gy * w..(gy + 1) * w].iter().map(|&l| (l + 1e-3) * sin_theta).collect();
                let d = Distribution1D::new(&row);
                row_w.push(d.as_ref().map_or(0.0, |d| d.total()));
                cols.push(d);
            }
            Some(RefEnvDist { w, h, rows: Distribution1D::new(&row_w)?, cols })
        }

        fn sample(&self, u1: f32, u2: f32) -> (Vec3, f32) {
            let (v, pdf_v, row) = self.rows.sample_continuous(u1);
            let Some(cols) = &self.cols[row] else { return (Vec3::Z, 0.0) };
            let (u, pdf_u, _) = cols.sample_continuous(u2);
            let (uu, vv) = (u, 1.0 - v);
            let sin_theta = (v * PI).sin();
            let pdf = if sin_theta > 0.0 { pdf_v * pdf_u / (2.0 * PI * PI * sin_theta) } else { 0.0 };
            (ref_equirect_to_dir(uu, vv), pdf)
        }

        fn pdf(&self, dir: Vec3) -> f32 {
            let (u, v) = dir_to_equirect(dir);
            let gy = ((1.0 - v) * self.h as f32).clamp(0.0, self.h as f32 - 1.0) as usize;
            let gx = (u * self.w as f32).clamp(0.0, self.w as f32 - 1.0) as usize;
            let Some(cols) = &self.cols[gy] else { return 0.0 };
            let sin_theta = ((1.0 - v) * PI).sin();
            if sin_theta <= 0.0 {
                return 0.0;
            }
            self.rows.density(gy) * cols.density(gx) / (2.0 * PI * PI * sin_theta)
        }
    }

    fn ref_hdri_average(img: &Image) -> f32 {
        let (w, h) = (img.width as usize, img.height as usize);
        let mut sum = 0.0f64;
        let mut wsum = 0.0f64;
        for y in 0..h {
            let s = ((y as f32 + 0.5) / h as f32 * PI).sin() as f64;
            let row: f64 = img.pixels[y * w..(y + 1) * w].iter().map(|p| luminance(Vec3::new(p[0], p[1], p[2])).max(0.0) as f64).sum();
            sum += row * s;
            wsum += w as f64 * s;
        }
        (sum / wsum.max(1e-30)) as f32
    }

    fn ref_object_triangles(scene: &Scene, oi: usize, mesh_to: Option<&Mat4>, default_mat: u32) -> (Vec<TriGeom>, Vec<TriShade>) {
        let mut geoms = Vec::new();
        let mut shades = Vec::new();
        let Some(mut mesh) = scene.evaluated_mesh(oi) else { return (geoms, shades) };
        if let Some(m) = mesh_to {
            mesh.transform(m);
        }
        let slots = &scene.objects[oi].materials;
        let smooth = mesh.faces.iter().any(|f| f.smooth);
        let vn = if smooth { mesh.vertex_normals() } else { Vec::new() };
        let offsets = if mesh.color_attributes.is_empty() { Vec::new() } else { mesh.corner_offsets() };
        for t in mesh.triangulate() {
            let face = &mesh.faces[t.face as usize];
            let p = t.verts.map(|v| mesh.positions[v as usize]);
            let g = TriGeom::new(p[0], p[1], p[2]);
            let ng = g.e1.cross(g.e2).normalize();
            if ng == Vec3::ZERO || !(p[0].x.is_finite() && p[1].x.is_finite() && p[2].x.is_finite()) {
                continue;
            }
            let n = if face.smooth { t.verts.map(|v| if vn[v as usize] == Vec3::ZERO { ng } else { vn[v as usize] }) } else { [ng; 3] };
            let uv = if face.uvs.len() == face.verts.len() { t.corners.map(|c| face.uvs[c as usize]) } else { [Vec2::ZERO; 3] };
            let material = slots.get(face.material as usize).copied().filter(|&m| m < scene.materials.len()).map_or(default_mat, |m| m as u32);
            geoms.push(g);
            let col = if offsets.is_empty() { [WHITE_RGBA; 3] } else { t.corners.map(|c| mesh.corner_color(mesh.render_color, &offsets, t.face as usize, c as usize)) };
            shades.push(TriShade { n, uv, material, light: u32::MAX, object: oi as u32, col });
        }
        (geoms, shades)
    }

    #[test]
    fn env_distribution_parity_direct_and_downsampled() {
        for &(iw, ih) in &[(64u32, 32u32), (640u32, 320u32)] {
            let mut pixels = Vec::with_capacity((iw * ih) as usize);
            for y in 0..ih {
                for x in 0..iw {
                    let fx = (x as f32 + 0.5) / iw as f32;
                    let fy = (y as f32 + 0.5) / ih as f32;
                    let sun = (-((fx - 0.35).powi(2) + (fy - 0.25).powi(2)) * 180.0).exp() * 20.0;
                    pixels.push([0.05 + sun, 0.1 + 0.5 * (1.0 - fy) + sun * 0.8, 0.2 + sun * 0.4, 1.0]);
                }
            }
            let img = Image { name: "env".into(), width: iw, height: ih, pixels };
            let ref_d = RefEnvDist::new(&img).unwrap();
            let ref_avg = ref_hdri_average(&img);
            let (got_d, got_avg) = EnvDistribution::new_with_avg(&img);
            let got_d = got_d.unwrap();
            assert!((got_avg - ref_avg).abs() <= 1e-5 * ref_avg.max(1.0), "avg mismatch: {got_avg} vs {ref_avg}");

            for i in 0..32 {
                for j in 0..32 {
                    let u1 = (i as f32 + 0.37) / 32.0;
                    let u2 = (j as f32 + 0.61) / 32.0;
                    let (rd, rp) = ref_d.sample(u1, u2);
                    let (gd, gp) = got_d.sample(u1, u2);
                    assert!((gd - rd).abs().max_elem() < 1e-4, "sample dir ({iw}x{ih}) u=({u1},{u2}): {gd:?} vs {rd:?}");
                    assert!((gp - rp).abs() <= 1e-4 * rp.max(1.0), "sample pdf ({iw}x{ih}) u=({u1},{u2}): {gp} vs {rp}");
                    let r_pdf = ref_d.pdf(gd);
                    let g_pdf = got_d.pdf(gd);
                    assert!((g_pdf - r_pdf).abs() <= 1e-4 * r_pdf.max(1.0), "pdf ({iw}x{ih}): {g_pdf} vs {r_pdf}");
                }
            }
        }
    }

    #[test]
    fn object_triangles_parity_smooth_flat_mirrored_and_colors() {
        let mut s = Scene::new();
        let m0 = s.add_material(Material::default());
        let m1 = s.add_material(Material { name: "M1".into(), ..Default::default() });
        let mut grid = primitives::grid(4.0, 4.0, 6, 5);
        for (fi, f) in grid.faces.iter_mut().enumerate() {
            f.smooth = fi % 2 == 0;
            f.material = (fi % 2) as u16;
            f.uvs = f.verts.iter().map(|&v| Vec2::new(grid.positions[v as usize].x, grid.positions[v as usize].y)).collect();
        }
        let n_corners: usize = grid.faces.iter().map(|f| f.verts.len()).sum();
        grid.color_attributes.push(ColorAttribute {
            name: "C".into(),
            domain: AttrDomain::Corner,
            byte: false,
            data: (0..n_corners).map(|c| [(c % 7) as f32 * 0.1, 0.25, 0.75, 1.0]).collect(),
        });
        let oi = s.add_mesh_object("G", grid);
        s.objects[oi].materials = vec![m0, m1];

        for &scale in &[Vec3::ONE, Vec3::new(-1.5, 0.8, 2.0)] {
            let xform = Transform { location: Vec3::new(1.0, -2.0, 3.0), rotation: Quat::from_euler_xyz(0.3, -0.4, 0.5), scale }.matrix();
            let (rg, rs) = ref_object_triangles(&s, oi, Some(&xform), 2);
            let (gg, gs) = object_triangles(&s, oi, Some(&xform), 2);
            assert_eq!(gg.len(), rg.len());
            assert_eq!(gs.len(), rs.len());
            for i in 0..rg.len() {
                assert!((gg[i].v0 - rg[i].v0).abs().max_elem() < 1e-5);
                assert!((gg[i].e1 - rg[i].e1).abs().max_elem() < 1e-5);
                assert!((gg[i].e2 - rg[i].e2).abs().max_elem() < 1e-5);
                assert_eq!(gs[i].material, rs[i].material);
                assert_eq!(gs[i].object, rs[i].object);
                for k in 0..3 {
                    assert!((gs[i].n[k] - rs[i].n[k]).abs().max_elem() < 1e-5, "normal[{i}][{k}]: {:?} vs {:?}", gs[i].n[k], rs[i].n[k]);
                    assert!((gs[i].uv[k].x - rs[i].uv[k].x).abs() < 1e-6);
                    assert!((gs[i].uv[k].y - rs[i].uv[k].y).abs() < 1e-6);
                    assert_eq!(gs[i].col[k], rs[i].col[k]);
                }
            }
        }
    }

    #[test]
    fn fast_affine_inverse_and_normal_matrix_parity() {
        let m = Transform { location: Vec3::new(3.0, -1.5, 2.25), rotation: Quat::from_euler_xyz(0.4, -0.7, 1.1), scale: Vec3::new(-2.0, 0.5, 1.5) }.matrix();
        let ref_inv = m.inverse();
        let got_inv = fast_inverse(&m);
        for c in 0..4 {
            for r in 0..4 {
                assert!((got_inv.cols[c][r] - ref_inv.cols[c][r]).abs() < 1e-5);
            }
        }
        let nm = ref_inv.transpose();
        let (nc0, nc1, nc2) = fast_normal_matrix(&m);
        let v = Vec3::new(0.3, -0.6, 0.7).normalize();
        let ref_n = nm.transform_vector(v).normalize();
        let got_n = (nc0 * v.x + nc1 * v.y + nc2 * v.z).normalize();
        assert!((got_n - ref_n).abs().max_elem() < 1e-5);
    }
}
