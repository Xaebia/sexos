// SPDX-License-Identifier: GPL-3.0-only
//! Particle systems: emitters (Newtonian particles with collisions and
//! fields, cached frame by frame) and static hair, with Simple and
//! Interpolated children, rendered as halos, lines, object or collection
//! instances, or strands.
//!
//! Everything random comes from the system's seed and the particle index,
//! so a system emits the same particles every time. Births are spread
//! evenly between Frame Start and End (Blender's default timing).
use super::cache::SimFrame;
use super::collision::colliders;
use super::field::{Effector, Effectors};
use super::rigid::shape::{overlap, TriMesh};
use super::settings::*;
use super::PhysicsModifier;
use crate::math::{Aabb, Mat4, Quat, Vec3};
use crate::mesh::Mesh;
use crate::modifiers::Modifier;
use crate::scene::{ObjectData, Scene};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Alive {
    Unborn,
    Alive,
    Dead,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Particle {
    pub pos: Vec3,
    pub vel: Vec3,
    pub rot: Quat,
    pub ang: Vec3,
    pub size: f32,
    pub birth: f32,
    pub die: f32,
    pub state: Alive,
}

/// A cached frame: every particle (unborn ones at their emitter).
#[derive(Clone, Debug, Default)]
pub struct ParticlesFrame {
    pub particles: Vec<Particle>,
    /// The emitter's world matrix at this frame (object velocity).
    pub emitter: Option<Mat4>,
}

impl ParticlesFrame {
    pub fn bytes(&self) -> usize {
        self.particles.len() * std::mem::size_of::<Particle>() + 80
    }
    pub fn alive(&self) -> usize {
        self.particles.iter().filter(|p| p.state == Alive::Alive).count()
    }
}

#[inline]
fn finite_vec3(v: Vec3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

/// Deterministic random numbers per (seed, particle, purpose).
#[inline]
pub fn rand(seed: i32, i: u32, salt: u32) -> f32 {
    let mut z = (seed as u32 as u64) << 32 ^ (i as u64).wrapping_mul(0x9E37_79B9) ^ (salt as u64) << 48;
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 40) as f32 / (1u64 << 24) as f32
}

#[inline]
fn rand_unit(seed: i32, i: u32, salt: u32) -> Vec3 {
    let z = rand(seed, i, salt) * 2.0 - 1.0;
    let a = rand(seed, i, salt + 1) * std::f32::consts::TAU;
    let r = (1.0 - z * z).max(0.0).sqrt();
    let (sa, ca) = a.sin_cos();
    Vec3::new(r * ca, r * sa, z)
}

pub fn key(obj: &str, slot: usize) -> String {
    format!("{obj}/particles{slot}")
}

/// Where a particle comes from on the emitter, in object space.
#[derive(Clone, Copy, Debug)]
pub struct Source {
    pub pos: Vec3,
    pub normal: Vec3,
    pub tangent: Vec3,
}

/// Precomputed face triangle for fast particle emission without redundant cross/normalize.
#[derive(Clone, Copy)]
struct FaceTri {
    a: Vec3,
    ab: Vec3,
    ac: Vec3,
    normal: Vec3,
    tangent: Vec3,
}

/// Precomputed volume triangle with tight YZ bounds for fast +X parity ray rejection.
#[derive(Clone, Copy)]
struct VolTri {
    a: Vec3,
    e1: Vec3,
    e2: Vec3,
    max_x: f32,
    min_y: f32,
    max_y: f32,
    min_z: f32,
    max_z: f32,
}

#[inline]
fn ray_tri_precomp(o: Vec3, d: Vec3, vt: &VolTri) -> Option<f32> {
    let h = d.cross(vt.e2);
    let det = vt.e1.dot(h);
    if det.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    let s = o - vt.a;
    let u = s.dot(h) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(vt.e1);
    let v = d.dot(q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    Some(vt.e2.dot(q) * inv)
}

/// Emission sources for a specific slice of particle indices `indices` within `0..count`.
fn sources_for(m: &Mesh, s: &ParticleSettings, seed: i32, count: usize, salt: u32, indices: &[usize]) -> Vec<Source> {
    let mut out = Vec::with_capacity(indices.len());
    if m.positions.is_empty() || count == 0 || indices.is_empty() {
        return out;
    }
    let emit_from = match s.emit_from {
        EmitFrom::Face | EmitFrom::Volume if m.faces.is_empty() => EmitFrom::Vert,
        other => other,
    };
    match emit_from {
        EmitFrom::Vert => {
            let vn = m.vertex_normals();
            let nv = m.positions.len();
            for &i in indices {
                let v = if s.use_emit_random { (rand(seed, i as u32, salt) * nv as f32) as usize % nv } else { i % nv };
                let n = vn[v];
                out.push(Source { pos: m.positions[v], normal: n, tangent: n.any_orthonormal() });
            }
        }
        EmitFrom::Face => {
            let raw_tris = m.triangulate();
            if raw_tris.is_empty() {
                let vn = m.vertex_normals();
                let nv = m.positions.len();
                for &i in indices {
                    let v = if s.use_emit_random { (rand(seed, i as u32, salt) * nv as f32) as usize % nv } else { i % nv };
                    let n = vn[v];
                    out.push(Source { pos: m.positions[v], normal: n, tangent: n.any_orthonormal() });
                }
                return out;
            }
            let mut face_tris = Vec::with_capacity(raw_tris.len());
            let mut area = Vec::with_capacity(raw_tris.len());
            let mut total = 0.0f32;
            for t in &raw_tris {
                let [a, b, c] = t.verts.map(|v| m.positions[v as usize]);
                let ab = b - a;
                let ac = c - a;
                let cross = ab.cross(ac);
                let l2 = cross.length_squared();
                let (w, normal) = if l2 > 0.0 {
                    let l = l2.sqrt();
                    (if s.use_even_distribution { 0.5 * l } else { 1.0 }, cross / l)
                } else {
                    (if s.use_even_distribution { 0.0 } else { 1.0 }, Vec3::Z)
                };
                total += w;
                area.push(w);
                face_tris.push(FaceTri { a, ab, ac, normal, tangent: ab.normalize() });
            }
            let inv_total = 1.0 / total.max(1e-12);
            let mut cdf = Vec::with_capacity(area.len());
            let mut acc = 0.0;
            for a in &area {
                acc += a * inv_total;
                cdf.push(acc);
            }
            let last_ti = face_tris.len() - 1;
            let inv_count = 1.0 / count as f32;
            let jitter = s.jitter_factor.min(1.0);
            for &i in indices {
                let u = match s.distribution {
                    Distribution::Random => rand(seed, i as u32, salt),
                    _ => {
                        let k = if s.use_emit_random { (rand(seed, i as u32, salt + 9) * count as f32) as usize % count } else { i };
                        (k as f32 + 0.5 + (rand(seed, i as u32, salt) - 0.5) * jitter) * inv_count
                    }
                };
                let ti = cdf.partition_point(|&c| c < u).min(last_ti);
                let ft = face_tris[ti];
                let (mut r1, mut r2) = (rand(seed, i as u32, salt + 2), rand(seed, i as u32, salt + 3));
                if r1 + r2 > 1.0 {
                    r1 = 1.0 - r1;
                    r2 = 1.0 - r2;
                }
                let p = ft.a + ft.ab * r1 + ft.ac * r2;
                out.push(Source { pos: p, normal: ft.normal, tangent: ft.tangent });
            }
        }
        EmitFrom::Volume => {
            let b = m.bounds();
            let raw_tris = m.triangulate();
            if raw_tris.is_empty() {
                let vn = m.vertex_normals();
                let nv = m.positions.len();
                for &i in indices {
                    let v = if s.use_emit_random { (rand(seed, i as u32, salt) * nv as f32) as usize % nv } else { i % nv };
                    let n = vn[v];
                    out.push(Source { pos: m.positions[v], normal: n, tangent: n.any_orthonormal() });
                }
                return out;
            }
            let vol_tris: Vec<VolTri> = raw_tris
                .iter()
                .map(|t| {
                    let [a, bb, c] = t.verts.map(|v| m.positions[v as usize]);
                    VolTri {
                        a,
                        e1: bb - a,
                        e2: c - a,
                        max_x: a.x.max(bb.x).max(c.x),
                        min_y: a.y.min(bb.y).min(c.y),
                        max_y: a.y.max(bb.y).max(c.y),
                        min_z: a.z.min(bb.z).min(c.z),
                        max_z: a.z.max(bb.z).max(c.z),
                    }
                })
                .collect();
            let bvh = if raw_tris.len() > 24 {
                let tri_idx: Vec<[u32; 3]> = raw_tris.iter().map(|t| t.verts).collect();
                Some(TriMesh::new(m.positions.clone(), tri_idx))
            } else {
                None
            };
            let ray_dir = Vec3::new(1.0, 0.0013, 0.0007);
            let mut scratch = Vec::new();
            let bsize = b.max - b.min;
            let bcenter = b.center();
            for &i in indices {
                let mut p = bcenter;
                for k in 0..64u32 {
                    let q = Vec3::new(
                        b.min.x + bsize.x * rand(seed, i as u32, salt + 10 + 3 * k),
                        b.min.y + bsize.y * rand(seed, i as u32, salt + 11 + 3 * k),
                        b.min.z + bsize.z * rand(seed, i as u32, salt + 12 + 3 * k),
                    );
                    let dx = (b.max.x - q.x).max(0.0);
                    let eps = 1e-4 + dx * 1e-5;
                    let y_hi = q.y + dx * 0.0013 + eps;
                    let z_hi = q.z + dx * 0.0007 + eps;
                    let mut hits = 0u32;
                    if let Some(tree) = &bvh {
                        scratch.clear();
                        let ray_aabb = Aabb {
                            min: Vec3::new(q.x - eps, q.y - eps, q.z - eps),
                            max: Vec3::new(b.max.x + eps, y_hi, z_hi),
                        };
                        tree.query(&ray_aabb, &mut scratch);
                        for &ti in &scratch {
                            let vt = &vol_tris[ti];
                            if vt.max_x < q.x - eps || vt.max_y < q.y - eps || vt.min_y > y_hi || vt.max_z < q.z - eps || vt.min_z > z_hi {
                                continue;
                            }
                            if let Some(t) = ray_tri_precomp(q, ray_dir, vt) {
                                if t > 0.0 {
                                    hits += 1;
                                }
                            }
                        }
                    } else {
                        for vt in &vol_tris {
                            if vt.max_x < q.x - eps || vt.max_y < q.y - eps || vt.min_y > y_hi || vt.max_z < q.z - eps || vt.min_z > z_hi {
                                continue;
                            }
                            if let Some(t) = ray_tri_precomp(q, ray_dir, vt) {
                                if t > 0.0 {
                                    hits += 1;
                                }
                            }
                        }
                    }
                    if hits % 2 == 1 {
                        p = q;
                        break;
                    }
                }
                let n = rand_unit(seed, i as u32, salt + 5);
                out.push(Source { pos: p, normal: n, tangent: n.any_orthonormal() });
            }
        }
    }
    out
}

/// Emission sources for particles `0..count` (object space).
pub fn sources(m: &Mesh, s: &ParticleSettings, seed: i32, count: usize, salt: u32) -> Vec<Source> {
    if m.positions.is_empty() || count == 0 {
        return Vec::new();
    }
    let indices: Vec<usize> = (0..count).collect();
    sources_for(m, s, seed, count, salt, &indices)
}

/// The emitter mesh (modifier stack above the particle system, or the
/// base mesh), object space.
pub fn emitter_mesh(scene: &Scene, obj: usize, slot: usize) -> Option<Mesh> {
    super::cloth::stack_input(scene, obj, slot)
}

#[inline]
fn birth_time(s: &ParticleSettings, i: usize, count: usize) -> f32 {
    let span = s.frame_end - s.frame_start;
    if count <= 1 || span <= 0.0 || !span.is_finite() {
        return if s.frame_start.is_finite() { s.frame_start } else { 1.0 };
    }
    s.frame_start + span * (i as f32 / count as f32)
}

/// Unborn particles with their birth and death times.
pub fn initial(scene: &Scene, obj: usize, slot: usize, sys: &ParticleSystem) -> ParticlesFrame {
    let s = &sys.settings;
    let n = s.count.max(0) as usize;
    let m = scene.world_matrix(obj);
    let origin = m.transform_point(Vec3::ZERO);
    let mut particles = Vec::with_capacity(n);
    let base_life = if s.lifetime.is_finite() { s.lifetime } else { 50.0 };
    let life_rnd = if s.lifetime_random.is_finite() { s.lifetime_random } else { 0.0 };
    let base_size = if s.particle_size.is_finite() { s.particle_size } else { 0.05 };
    let size_rnd = if s.size_random.is_finite() { s.size_random } else { 0.0 };
    for i in 0..n {
        let birth = birth_time(s, i, n);
        let life = base_life * (1.0 - life_rnd * rand(sys.seed, i as u32, 101));
        let size = base_size * (1.0 - size_rnd * rand(sys.seed, i as u32, 102));
        particles.push(Particle {
            pos: origin,
            vel: Vec3::ZERO,
            rot: Quat::IDENTITY,
            ang: Vec3::ZERO,
            size,
            birth,
            die: birth + life.max(1e-3),
            state: Alive::Unborn,
        });
    }
    let _ = slot;
    ParticlesFrame { particles, emitter: Some(m) }
}

#[inline]
fn fast_falloff_func(fac: f32, usemin: bool, mindist: f32, usemax: bool, maxdist: f32, power: f32) -> f32 {
    if usemax && fac > maxdist {
        return 0.0;
    }
    if usemin && fac < mindist {
        return 1.0;
    }
    if power == 0.0 {
        return 1.0;
    }
    let base = 1.0 + fac - if usemin { mindist } else { 0.0 };
    if power == 1.0 {
        1.0 / base
    } else if power == 2.0 {
        1.0 / (base * base)
    } else {
        base.powf(-power)
    }
}

/// Fast-path inline evaluator matching `Effector::force` without redundant `powf`
/// or `sqrt` when falloff power is 0/1/2.
#[inline]
fn eval_effector_force(e: &Effector, p: Vec3, vel: Vec3, time: f32) -> Vec3 {
    let s = &e.settings;
    let vec = match s.shape {
        FieldShape::Point => p - e.pos,
        FieldShape::Plane => e.nor * (p - e.pos).dot(e.nor),
    };
    let fac = e.nor.dot(vec);
    if (s.z_direction == ZDirection::Positive && fac < 0.0) || (s.z_direction == ZDirection::Negative && fac > 0.0) {
        return Vec3::ZERO;
    }
    let need_dist = matches!(s.kind, FieldType::Harmonic) || matches!(s.falloff_type, FalloffType::Sphere) && (s.falloff_power != 0.0 || s.use_max_distance || s.use_min_distance);
    let dist = if need_dist { vec.length() } else { 0.0 };
    let falloff = match s.falloff_type {
        FalloffType::Sphere => fast_falloff_func(dist, s.use_min_distance, s.distance_min, s.use_max_distance, s.distance_max, s.falloff_power),
        FalloffType::Tube => {
            let f = fast_falloff_func(fac.abs(), s.use_min_distance, s.distance_min, s.use_max_distance, s.distance_max, s.falloff_power);
            if f == 0.0 {
                0.0
            } else if s.radial_falloff == 0.0 && !s.use_radial_max && !s.use_radial_min {
                f
            } else {
                let full = p - e.pos;
                let r = (full - e.nor * full.dot(e.nor)).length();
                f * fast_falloff_func(r, s.use_radial_min, s.radial_min, s.use_radial_max, s.radial_max, s.radial_falloff)
            }
        }
        FalloffType::Cone => {
            let f = fast_falloff_func(fac.abs(), s.use_min_distance, s.distance_min, s.use_max_distance, s.distance_max, s.falloff_power);
            if f == 0.0 {
                0.0
            } else {
                let full = p - e.pos;
                let l = full.length();
                let c = if l > 0.0 { (e.nor.dot(full) / l).clamp(-1.0, 1.0) } else { 1.0 };
                f * fast_falloff_func(c.acos().to_degrees(), s.use_radial_min, s.radial_min, s.use_radial_max, s.radial_max, s.radial_falloff)
            }
        }
    };
    if falloff == 0.0 {
        return Vec3::ZERO;
    }
    let mut strength = s.strength;
    if s.noise > 0.0 {
        let n = super::field::noise3(p * 4.0 + Vec3::splat(time * 0.1 + s.seed as f32 * 17.0));
        strength *= 1.0 + s.noise * n.x;
    }
    let sf = strength * falloff;
    let unit = |v: Vec3| {
        let l2 = v.length_squared();
        if l2 > 0.0 { v / l2.sqrt() } else { Vec3::ZERO }
    };
    let mut f = match s.kind {
        FieldType::Force | FieldType::Charge => unit(vec) * sf,
        FieldType::Wind => e.nor * sf,
        FieldType::Vortex => {
            let full = p - e.pos;
            let tangent = unit(e.nor.cross(full));
            if s.inflow == 0.0 {
                tangent * sf
            } else {
                let radial = unit(full - e.nor * full.dot(e.nor));
                tangent * sf - radial * (s.inflow * strength.abs() * falloff)
            }
        }
        FieldType::Magnetic => {
            let t = e.nor.cross(unit(vec)) * sf;
            vel.cross(t)
        }
        FieldType::Harmonic => {
            let mut d = vec;
            if s.rest_length > 0.0 && dist > 0.0 {
                d = d - (vec / dist) * s.rest_length;
            }
            -d * sf - vel * s.harmonic_damping
        }
        FieldType::Turbulence => {
            let q = if s.use_global_coords { p } else { p - e.pos };
            let size = if s.size > 1e-6 { s.size } else { 1.0 };
            super::field::noise3(q / size + Vec3::splat(s.seed as f32 * 31.7)) * sf
        }
        FieldType::Drag => {
            let speed_sq = vel.length_squared();
            if speed_sq <= 0.0 {
                Vec3::ZERO
            } else {
                let speed = speed_sq.sqrt();
                let lin = s.linear_drag.min(2.0);
                let quad = s.quadratic_drag.min(2.0);
                -vel * (falloff * (lin + speed * quad))
            }
        }
    };
    if s.flow != 0.0 && matches!(s.kind, FieldType::Force | FieldType::Wind | FieldType::Vortex | FieldType::Turbulence) {
        f -= vel * (s.flow * falloff);
    }
    f
}

struct ActiveEffector<'a> {
    eff: &'a Effector,
    weight: f32,
}

struct Env<'a> {
    s: &'a ParticleSettings,
    active_eff: Vec<ActiveEffector<'a>>,
    const_force: Vec3,
    gravity: Vec3,
    seed: i32,
    drag_const: f32,
    brownian_scale: f32,
    damp_mul: f32,
    has_damping: bool,
}

impl<'a> Env<'a> {
    fn new(s: &'a ParticleSettings, eff: &'a Effectors, seed: i32) -> Env<'a> {
        let mut active_eff = Vec::new();
        let mut const_force = Vec3::ZERO;
        for e in &eff.list {
            let w = eff.weights.of(e.settings.kind);
            if w == 0.0 || !e.settings.apply_to_location {
                continue;
            }
            let es = &e.settings;
            // Fold spatially-uniform Wind effectors into a single per-frame constant force.
            if es.kind == FieldType::Wind
                && es.strength.is_finite()
                && es.z_direction == ZDirection::Both
                && es.falloff_power == 0.0
                && !es.use_max_distance
                && !es.use_min_distance
                && es.falloff_type == FalloffType::Sphere
                && es.noise == 0.0
                && es.flow == 0.0
            {
                const_force += e.nor * (es.strength * w);
            } else {
                active_eff.push(ActiveEffector { eff: e, weight: w });
            }
        }
        let drag_const = if s.drag_factor > 0.0 && s.drag_factor.is_finite() { s.drag_factor * std::f32::consts::PI } else { 0.0 };
        let brownian_scale = if s.brownian_factor > 0.0 && s.brownian_factor.is_finite() { s.brownian_factor * 50.0 } else { 0.0 };
        let has_damping = s.damping > 0.0 && s.damping.is_finite();
        let damp_mul = if has_damping { 1.0 - s.damping.min(1.0) } else { 1.0 };
        let gravity = if finite_vec3(eff.gravity) { eff.gravity } else { Vec3::ZERO };
        Env { s, active_eff, const_force, gravity, seed, drag_const, brownian_scale, damp_mul, has_damping }
    }

    #[inline]
    fn accel(&self, p_size_sq: f32, inv_mass: f32, x: Vec3, v: Vec3, t: f32, i: usize) -> Vec3 {
        let mut f = self.const_force;
        for ae in &self.active_eff {
            f += eval_effector_force(ae.eff, x, v, t) * ae.weight;
        }
        if self.drag_const > 0.0 {
            f -= v * (self.drag_const * p_size_sq * v.length());
        }
        let mut a = self.gravity + f * inv_mass;
        if self.brownian_scale > 0.0 {
            a += rand_unit(self.seed, i as u32, 3000 + (t * 97.0) as u32) * self.brownian_scale;
        }
        a
    }

    #[inline]
    fn integrate(&self, p: &mut Particle, p_size_sq: f32, inv_mass: f32, dt: f32, t: f32, i: usize, step_rot: Option<Quat>) {
        let (x, v) = (p.pos, p.vel);
        match self.s.integrator {
            Integrator::Euler | Integrator::Verlet => {
                let a = self.accel(p_size_sq, inv_mass, x, v, t, i);
                p.vel = v + a * dt;
                p.pos = x + p.vel * dt;
            }
            Integrator::Midpoint => {
                let a0 = self.accel(p_size_sq, inv_mass, x, v, t, i);
                let half_dt = dt * 0.5;
                let xm = x + v * half_dt;
                let vm = v + a0 * half_dt;
                let am = self.accel(p_size_sq, inv_mass, xm, vm, t, i);
                p.pos = x + vm * dt;
                p.vel = v + am * dt;
            }
            Integrator::Rk4 => {
                let half_dt = dt * 0.5;
                let k1v = self.accel(p_size_sq, inv_mass, x, v, t, i);
                let k1x = v;
                let k2v = self.accel(p_size_sq, inv_mass, x + k1x * half_dt, v + k1v * half_dt, t, i);
                let k2x = v + k1v * half_dt;
                let k3v = self.accel(p_size_sq, inv_mass, x + k2x * half_dt, v + k2v * half_dt, t, i);
                let k3x = v + k2v * half_dt;
                let k4v = self.accel(p_size_sq, inv_mass, x + k3x * dt, v + k3v * dt, t, i);
                let k4x = v + k3v * dt;
                let dt6 = dt / 6.0;
                p.pos = x + (k1x + k2x * 2.0 + k3x * 2.0 + k4x) * dt6;
                p.vel = v + (k1v + k2v * 2.0 + k3v * 2.0 + k4v) * dt6;
            }
        }
        if self.has_damping {
            p.vel *= self.damp_mul;
        }
        if let Some(dq) = step_rot {
            p.rot = (dq * p.rot).normalize();
        }
    }
}

/// The particle born from source `src` at its birth (emitter at `m`,
/// moving with `emitter_vel`).
fn birth(p: &mut Particle, sys: &ParticleSystem, i: usize, src: &Source, m: &Mat4, emitter_vel: Vec3) {
    let s = &sys.settings;
    let seed = sys.seed;
    let pos = m.transform_point(src.pos);
    let n = m.transform_vector(src.normal).normalize();
    let t0 = m.transform_vector(src.tangent).normalize();
    let tan = if s.tangent_phase == 0.0 {
        t0
    } else {
        Quat::from_axis_angle(n, s.tangent_phase * std::f32::consts::PI).rotate(t0)
    };
    let mut vel = n * s.normal_factor + tan * s.tangent_factor + emitter_vel * s.object_factor;
    vel += m.transform_vector(Vec3::from_array(s.object_align_factor));
    if s.factor_random > 0.0 {
        vel += rand_unit(seed, i as u32, 200) * (s.factor_random * rand(seed, i as u32, 203));
    }
    p.pos = pos;
    p.vel = vel;
    p.state = Alive::Alive;
    if s.use_rotations {
        let axis = match s.rotation_mode {
            RotationMode::None => Vec3::X,
            RotationMode::Normal | RotationMode::NormalTangent => n,
            RotationMode::Velocity => {
                if vel.length_squared() > 0.0 {
                    vel.normalize()
                } else {
                    n
                }
            }
            RotationMode::GlobalX => Vec3::X,
            RotationMode::GlobalY => Vec3::Y,
            RotationMode::GlobalZ => Vec3::Z,
        };
        let base = Quat::from_rotation_arc(Vec3::X, axis);
        let phase = Quat::from_axis_angle(axis, (s.phase_factor + s.phase_factor_random * (rand(seed, i as u32, 210) - 0.5)) * std::f32::consts::PI);
        let rnd = Quat::from_axis_angle(rand_unit(seed, i as u32, 211), s.rotation_factor_random * std::f32::consts::PI * rand(seed, i as u32, 214));
        p.rot = (rnd * phase * base).normalize();
        p.ang = match s.angular_velocity_mode {
            AngularVelocityMode::None => Vec3::ZERO,
            AngularVelocityMode::Velocity => {
                if vel.length_squared() > 0.0 {
                    vel.normalize() * s.angular_velocity_factor
                } else {
                    Vec3::ZERO
                }
            }
            AngularVelocityMode::Random => rand_unit(seed, i as u32, 220) * s.angular_velocity_factor,
            AngularVelocityMode::GlobalZ => Vec3::Z * s.angular_velocity_factor,
        };
    }
}

/// Advance an emitter one frame (`frame - 1` to `frame`).
pub fn step(scene: &Scene, obj: usize, slot: usize, sys: &ParticleSystem, prev: &ParticlesFrame, frame: i32) -> ParticlesFrame {
    let s = &sys.settings;
    let mut out = prev.clone();
    let n = s.count.max(0) as usize;
    if out.particles.len() != n {
        out = initial(scene, obj, slot, sys);
    }
    let m = scene.world_matrix(obj);
    if n == 0 {
        out.emitter = Some(m);
        return out;
    }
    let m0 = prev.emitter.unwrap_or(m);
    let fps = if scene.fps.is_finite() { scene.fps.max(1e-3) } else { 24.0 };
    let ts = if s.timestep.is_finite() { s.timestep.max(1e-5) } else { 1.0 / 25.0 };
    let dt_frame = ts * 25.0 / fps;
    let emitter_vel = (m.transform_point(Vec3::ZERO) - m0.transform_point(Vec3::ZERO)) / dt_frame.max(1e-6);
    let (f0, f1) = (frame as f32 - 1.0, frame as f32);

    // Collect only particles actually born on this frame.
    let mut newborn = Vec::new();
    for (i, p) in out.particles.iter().enumerate() {
        if p.state == Alive::Unborn && p.birth <= f1 {
            newborn.push(i);
        }
    }
    if !newborn.is_empty() {
        let mesh = emitter_mesh(scene, obj, slot).unwrap_or_default();
        let srcs = sources_for(&mesh, s, sys.seed, n, 0, &newborn);
        let stationary = m0 == m;
        let trs_pair = if stationary { None } else { Some((m0.to_trs(), m.to_trs())) };
        let fallback_src = Source { pos: Vec3::ZERO, normal: Vec3::Z, tangent: Vec3::X };
        for (idx_pos, &i) in newborn.iter().enumerate() {
            let src = srcs.get(idx_pos).copied().unwrap_or(fallback_src);
            let f = ((out.particles[i].birth - f0).clamp(0.0, 1.0)).max(0.0);
            let mb = match trs_pair {
                None => m,
                Some(((la, ra, sa), (lb, rb, sb))) => {
                    if f <= 0.0 {
                        m0
                    } else if f >= 1.0 {
                        m
                    } else {
                        Mat4::from_trs(la.lerp(lb, f), ra.slerp(rb, f), sa.lerp(sb, f))
                    }
                }
            };
            birth(&mut out.particles[i], sys, i, &src, &mb, emitter_vel);
        }
    }

    let physics = s.physics_type == ParticlePhysics::Newton;
    if !physics {
        // "None": particles stay where they were born, only expire at death time.
        for p in out.particles.iter_mut() {
            if p.state == Alive::Alive && p.die <= f1 {
                p.state = Alive::Dead;
            }
        }
        out.emitter = Some(m);
        return out;
    }

    let eff = Effectors::collect(scene, Some(obj), &s.effector_weights);
    let env = Env::new(s, &eff, sys.seed);
    let cols = colliders(scene, Some(obj), &s.collision_collection);
    let col_bounds: Vec<Aabb> = cols.iter().map(|c| c.mesh.bounds()).collect();
    let mut union_col = Aabb::EMPTY;
    for &b in &col_bounds {
        union_col = union_col.union(b);
    }
    let has_cols = !cols.is_empty();
    let sub = s.subframes.max(0) as usize + 1;
    let inv_sub = 1.0 / sub as f32;
    let use_size_mass = s.use_multiply_size_mass;
    let base_mass = if s.mass.is_finite() { s.mass } else { 1.0 };
    let use_size_deflect = s.use_size_deflect;
    let use_die_on_collision = s.use_die_on_collision;
    let f1_u32_x7 = (f1 as u32).wrapping_mul(7);
    let mut scratch = Vec::new();

    for (i, p) in out.particles.iter_mut().enumerate() {
        if p.state != Alive::Alive {
            continue;
        }
        if p.die <= f0 {
            p.state = Alive::Dead;
            continue;
        }
        if !finite_vec3(p.pos) || !finite_vec3(p.vel) {
            p.vel = Vec3::ZERO;
            if !finite_vec3(p.pos) {
                p.pos = Vec3::ZERO;
            }
        }
        let start = p.birth.max(f0);
        let end = p.die.min(f1);
        let span = (end - start).max(0.0);
        if span > 0.0 {
            let h = dt_frame * span * inv_sub;
            let p_size = if p.size.is_finite() { p.size } else { 0.05 };
            let p_size_sq = p_size * p_size;
            let mass = if use_size_mass { base_mass * p_size } else { base_mass }.max(1e-6);
            let inv_mass = 1.0 / mass;
            let pad = if use_size_deflect { p_size.max(0.0) } else { 0.0 };
            let seg_pad = pad + 1e-4;
            let pad_v = Vec3::splat(seg_pad);
            // Hoist constant per-subframe angular rotation quaternion out of subframe loop.
            let step_rot = if p.ang != Vec3::ZERO {
                let l_sq = p.ang.length_squared();
                if l_sq > 1e-24 && l_sq.is_finite() {
                    let l = l_sq.sqrt();
                    let inv_l = 1.0 / l;
                    let (sa, ca) = (l * h * 0.5).sin_cos();
                    Some(Quat { x: p.ang.x * inv_l * sa, y: p.ang.y * inv_l * sa, z: p.ang.z * inv_l * sa, w: ca })
                } else {
                    None
                }
            } else {
                None
            };

            for k in 0..sub {
                let before = p.pos;
                env.integrate(p, p_size_sq, inv_mass, h, start + span * k as f32 * inv_sub, i, step_rot);
                if has_cols && finite_vec3(p.pos) {
                    let seg_aabb = Aabb { min: before.min(p.pos) - pad_v, max: before.max(p.pos) + pad_v };
                    if overlap(&seg_aabb, &union_col) {
                        for (ci, c) in cols.iter().enumerate() {
                            if !overlap(&seg_aabb, &col_bounds[ci]) {
                                continue;
                            }
                            let Some(hit) = c.segment(before, p.pos, seg_pad, &mut scratch) else { continue };
                            let cs = &c.settings;
                            if cs.permeability > 0.0 && rand(sys.seed, i as u32, 400 + k as u32 + f1_u32_x7) < cs.permeability {
                                continue;
                            }
                            if cs.use_particle_kill || use_die_on_collision {
                                p.pos = hit.point;
                                p.state = Alive::Dead;
                                p.die = start + span * (k as f32 + hit.t) * inv_sub;
                                break;
                            }
                            let mut nrm = hit.normal;
                            if (before - hit.point).dot(nrm) < 0.0 {
                                nrm = -nrm;
                            }
                            let damp = (cs.damping_factor + cs.damping_random * (rand(sys.seed, i as u32, 500) - 0.5)).clamp(0.0, 1.0);
                            let fric = (cs.friction_factor + cs.friction_random * (rand(sys.seed, i as u32, 501) - 0.5)).clamp(0.0, 1.0);
                            let vn = nrm * p.vel.dot(nrm);
                            let vt = p.vel - vn;
                            p.vel = vt * (1.0 - fric) - vn * (1.0 - damp);
                            p.pos = hit.point + nrm * (pad + 1e-3);
                        }
                    }
                }
                if p.state == Alive::Dead {
                    break;
                }
            }
        }
        if p.die <= f1 {
            p.state = Alive::Dead;
        }
    }
    out.emitter = Some(m);
    out
}

/// The particle systems of object `obj`: (modifier slot, key, system).
pub fn systems(scene: &Scene, obj: usize) -> Vec<(usize, String, &ParticleSystem)> {
    let name = &scene.objects[obj].name;
    scene.objects[obj]
        .modifiers
        .iter()
        .enumerate()
        .filter_map(|(i, md)| match md {
            Modifier::Physics(PhysicsModifier::ParticleSystem(p)) => Some((i, key(name, i), &**p)),
            _ => None,
        })
        .collect()
}

/// A particle as drawn or rendered.
#[derive(Clone, Copy, Debug)]
pub struct Point {
    pub pos: Vec3,
    pub vel: Vec3,
    pub rot: Quat,
    pub size: f32,
    pub index: usize,
}

/// What a particle system shows at the scene's frame.
#[derive(Clone, Debug, Default)]
pub struct View {
    pub points: Vec<Point>,
    /// World-space strands (hair, with children).
    pub strands: Vec<Vec<Vec3>>,
}

/// Flat KD-tree for exact O(log P) 3-nearest-neighbor parent hair lookup.
struct HairKdTree {
    nodes: Vec<KdNode>,
}

#[derive(Clone, Copy)]
struct KdNode {
    pos: Vec3,
    parent: u32,
    axis: u8,
    left: u32,
    right: u32,
}

const KD_NONE: u32 = u32::MAX;

impl HairKdTree {
    fn build(parents: &[(Vec<Vec3>, Source)]) -> HairKdTree {
        let mut items: Vec<(Vec3, u32)> = parents.iter().enumerate().map(|(k, p)| (p.1.pos, k as u32)).collect();
        let mut nodes = Vec::with_capacity(items.len());
        Self::build_rec(&mut items, &mut nodes, 0);
        HairKdTree { nodes }
    }

    fn build_rec(items: &mut [(Vec3, u32)], nodes: &mut Vec<KdNode>, depth: usize) -> u32 {
        if items.is_empty() {
            return KD_NONE;
        }
        let axis = (depth % 3) as u8;
        let mid = items.len() / 2;
        items.select_nth_unstable_by(mid, |a, b| a.0[axis as usize].total_cmp(&b.0[axis as usize]).then_with(|| a.1.cmp(&b.1)));
        let (pos, parent) = items[mid];
        let me = nodes.len() as u32;
        nodes.push(KdNode { pos, parent, axis, left: KD_NONE, right: KD_NONE });
        let left = Self::build_rec(&mut items[..mid], nodes, depth + 1);
        let right = Self::build_rec(&mut items[mid + 1..], nodes, depth + 1);
        nodes[me as usize].left = left;
        nodes[me as usize].right = right;
        me
    }

    /// Find up to 3 nearest parents sorted by `(dist_sq, parent_idx)`.
    fn nearest3(&self, q: Vec3) -> ([(f32, usize); 3], usize) {
        let mut best = [(f32::INFINITY, usize::MAX); 3];
        let mut count = 0usize;
        if self.nodes.is_empty() {
            return (best, 0);
        }
        let mut stack = [(0u32, 0.0f32); 64];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let (ni, lb) = stack[sp];
            if count == 3 && lb > best[2].0 {
                continue;
            }
            let nd = self.nodes[ni as usize];
            let d2 = (nd.pos - q).length_squared();
            let pid = nd.parent as usize;
            insert_top3(&mut best, &mut count, d2, pid);
            let diff = q[nd.axis as usize] - nd.pos[nd.axis as usize];
            let (near, far) = if diff <= 0.0 { (nd.left, nd.right) } else { (nd.right, nd.left) };
            let far_lb = diff * diff;
            if far != KD_NONE && (count < 3 || far_lb <= best[2].0) && sp < stack.len() {
                stack[sp] = (far, far_lb);
                sp += 1;
            }
            if near != KD_NONE && sp < stack.len() {
                stack[sp] = (near, 0.0);
                sp += 1;
            }
        }
        (best, count)
    }
}

#[inline]
fn insert_top3(best: &mut [(f32, usize); 3], count: &mut usize, d2: f32, idx: usize) {
    if !d2.is_finite() {
        return;
    }
    let better = |a: (f32, usize), b: (f32, usize)| a.0 < b.0 || (a.0 == b.0 && a.1 < b.1);
    let cand = (d2, idx);
    if *count == 3 && !better(cand, best[2]) {
        return;
    }
    let mut pos = (*count).min(2);
    if *count < 3 {
        *count += 1;
    }
    best[pos] = cand;
    while pos > 0 && better(best[pos], best[pos - 1]) {
        best.swap(pos, pos - 1);
        pos -= 1;
    }
}

/// Hair strands in object space: parents, then children.
pub fn hair_strands(mesh: &Mesh, sys: &ParticleSystem, render: bool) -> Vec<Vec<Vec3>> {
    let s = &sys.settings;
    let n = s.count.max(0) as usize;
    let srcs = sources(mesh, s, sys.seed, n, 0);
    if srcs.is_empty() {
        return Vec::new();
    }
    let segs = s.hair_step.max(1) as usize;
    let inv_segs = 1.0 / segs as f32;
    let align = Vec3::from_array(s.object_align_factor);
    let mut parents = Vec::with_capacity(srcs.len());
    for (i, src) in srcs.iter().enumerate() {
        let mut dir = src.normal * s.normal_factor + src.tangent * s.tangent_factor + align;
        if s.factor_random > 0.0 {
            dir += rand_unit(sys.seed, i as u32, 200) * (s.factor_random * rand(sys.seed, i as u32, 203));
        }
        let dir = if dir.length_squared() > 1e-12 { dir.normalize() } else { src.normal };
        let step_v = dir * (s.hair_length * inv_segs);
        let mut pts = Vec::with_capacity(segs + 1);
        for k in 0..=segs {
            pts.push(src.pos + step_v * k as f32);
        }
        parents.push((pts, *src));
    }
    let per = if render { s.rendered_child_count } else { s.child_nbr }.max(0) as usize;
    let extra = match s.child_type {
        ChildType::None => 0,
        ChildType::Simple | ChildType::Interpolated => parents.len().saturating_mul(per),
    };
    let mut out: Vec<Vec<Vec3>> = Vec::with_capacity(parents.len().saturating_add(extra));
    for (pts, _) in &parents {
        out.push(pts.clone());
    }
    let child_len = s.child_length.clamp(0.0, 1.0);
    let inv_n_minus_1 = if segs > 0 { 1.0 / segs as f32 } else { 0.0 };
    let rough = s.roughness_1;
    let clump_factor = s.clump_factor;

    match s.child_type {
        ChildType::None => {}
        ChildType::Simple => {
            for (pi, (pts, src)) in parents.iter().enumerate() {
                let t1 = src.tangent;
                let t2 = src.normal.cross(t1);
                for c in 0..per {
                    let id = (pi * per + c) as u32;
                    let a = rand(sys.seed, id, 700) * std::f32::consts::TAU;
                    let r = s.child_radius * rand(sys.seed, id, 701).sqrt();
                    let (sa, ca) = a.sin_cos();
                    let off = (t1 * ca + t2 * sa) * r;
                    out.push(child_strand(pts, off, child_len, clump_factor, rough, inv_n_minus_1, sys.seed, id));
                }
            }
        }
        ChildType::Interpolated => {
            let total = n.saturating_mul(per);
            if total == 0 {
                return out;
            }
            let csrc = sources(mesh, s, sys.seed.wrapping_add(1), total, 50);
            let kdtree = if parents.len() > 24 { Some(HairKdTree::build(&parents)) } else { None };
            for (c, src) in csrc.iter().enumerate() {
                let (near, kcount) = match &kdtree {
                    Some(tree) => tree.nearest3(src.pos),
                    None => {
                        let mut best = [(f32::INFINITY, usize::MAX); 3];
                        let mut cnt = 0usize;
                        for (k, p) in parents.iter().enumerate() {
                            insert_top3(&mut best, &mut cnt, (p.1.pos - src.pos).length_squared(), k);
                        }
                        (best, cnt)
                    }
                };
                if kcount == 0 {
                    continue;
                }
                let mut inv_d = [0.0f32; 3];
                let mut wsum = 0.0f32;
                for m in 0..kcount {
                    let w = 1.0 / (near[m].0.sqrt() + 1e-4);
                    inv_d[m] = w;
                    wsum += w;
                }
                let inv_wsum = 1.0 / wsum;
                for m in 0..kcount {
                    inv_d[m] *= inv_wsum;
                }
                let id = c as u32 + 100_000;
                let noise_base = Vec3::splat(id as f32 * 0.37 + sys.seed as f32);
                let mut strand = Vec::with_capacity(segs + 1);
                for j in 0..=segs {
                    let mut delta = Vec3::ZERO;
                    for m in 0..kcount {
                        let pp = &parents[near[m].1].0;
                        delta += (pp[j] - pp[0]) * inv_d[m];
                    }
                    let mut q = src.pos + delta * child_len;
                    if rough > 0.0 {
                        let t = j as f32 * inv_n_minus_1;
                        q += super::field::noise3(q * 8.0 + noise_base) * (rough * 0.1 * t);
                    }
                    strand.push(q);
                }
                out.push(strand);
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn child_strand(parent: &[Vec3], off: Vec3, len: f32, clump_factor: f32, rough: f32, inv_n_minus_1: f32, seed: i32, id: u32) -> Vec<Vec3> {
    let n = parent.len();
    let mut out = Vec::with_capacity(n);
    let p0 = parent[0];
    let noise_base = if rough > 0.0 { Vec3::splat(id as f32 * 0.37 + seed as f32) } else { Vec3::ZERO };
    for (k, &p) in parent.iter().enumerate() {
        let t = if n > 1 { k as f32 * inv_n_minus_1 } else { 0.0 };
        let clump = if clump_factor >= 0.0 { 1.0 - clump_factor * t } else { 1.0 + clump_factor * (1.0 - t) };
        let mut q = p0 + (p - p0) * len + off * clump;
        if rough > 0.0 {
            q += super::field::noise3(q * 8.0 + noise_base) * (rough * 0.1 * t);
        }
        out.push(q);
    }
    out
}

/// The particles of system `slot` on `obj` at the scene's frame.
pub fn view(scene: &Scene, obj: usize, slot: usize, sys: &ParticleSystem, render: bool) -> View {
    let s = &sys.settings;
    let m = scene.world_matrix(obj);
    if s.kind == ParticleType::Hair {
        let Some(mesh) = emitter_mesh(scene, obj, slot) else { return View::default() };
        let strands = hair_strands(&mesh, sys, render).into_iter().map(|st| st.into_iter().map(|p| m.transform_point(p)).collect()).collect();
        return View { points: Vec::new(), strands };
    }
    let k = key(&scene.objects[obj].name, slot);
    let Some(f) = scene.physics.caches.frame_at(&k, scene.frame_current) else { return View::default() };
    let SimFrame::Particles(pf) = &*f else { return View::default() };
    let pct = if render { 100 } else { s.display_percentage.clamp(0, 100) } as usize;
    let origin = m.transform_point(Vec3::ZERO);
    let mut points = Vec::with_capacity(pf.particles.len());
    for (i, p) in pf.particles.iter().enumerate() {
        if pct < 100 && rand(sys.seed, i as u32, 900) * 100.0 >= pct as f32 {
            continue;
        }
        let show = match p.state {
            Alive::Alive => true,
            Alive::Unborn => s.show_unborn,
            Alive::Dead => s.use_dead,
        };
        if show {
            let pos = if p.state == Alive::Unborn { origin } else { p.pos };
            points.push(Point { pos, vel: p.vel, rot: p.rot, size: p.size, index: i });
        }
    }
    View { points, strands: Vec::new() }
}

/// An instance placed by a particle: (object index, world matrix).
pub fn instances(scene: &Scene, obj: usize, sys: &ParticleSystem, v: &View) -> Vec<(usize, Mat4)> {
    let s = &sys.settings;
    let pool: Vec<usize> = match s.render_type {
        RenderType::Object => scene.find_object(&s.instance_object).filter(|&i| i != obj).into_iter().collect(),
        RenderType::Collection => match scene.collections.iter().position(|c| c.name == s.instance_collection) {
            Some(ci) => (0..scene.objects.len()).filter(|&i| i != obj && scene.objects[i].collection == ci && matches!(scene.objects[i].data, ObjectData::Mesh(_))).collect(),
            None => Vec::new(),
        },
        _ => Vec::new(),
    };
    if pool.is_empty() {
        return Vec::new();
    }
    // Precompute TRS once per pool object instead of per particle.
    let pool_trs: Vec<(usize, Quat, Vec3)> = pool
        .iter()
        .map(|&o| {
            let (_, orot, oscale) = scene.world_matrix(o).to_trs();
            (o, orot, oscale)
        })
        .collect();
    let pool_len = pool_trs.len();
    let mut out = Vec::with_capacity(v.points.len());
    for p in &v.points {
        let pick = if s.use_collection_pick_random { (rand(sys.seed, p.index as u32, 950) * pool_len as f32) as usize % pool_len } else { p.index % pool_len };
        let (o, orot, oscale) = pool_trs[pick];
        let rot = if s.use_rotations { p.rot } else { Quat::IDENTITY };
        let rot = if s.use_rotation_instance { (rot * orot).normalize() } else { rot };
        let scale = if s.use_scale_instance { oscale * p.size } else { Vec3::splat(p.size) };
        let (xx, yy, zz) = (rot.x * rot.x, rot.y * rot.y, rot.z * rot.z);
        let (xy, xz, yz) = (rot.x * rot.y, rot.x * rot.z, rot.y * rot.z);
        let (wx, wy, wz) = (rot.w * rot.x, rot.w * rot.y, rot.w * rot.z);
        let m = Mat4 {
            cols: [
                [(1.0 - 2.0 * (yy + zz)) * scale.x, 2.0 * (xy + wz) * scale.x, 2.0 * (xz - wy) * scale.x, 0.0],
                [2.0 * (xy - wz) * scale.y, (1.0 - 2.0 * (xx + zz)) * scale.y, 2.0 * (yz + wx) * scale.y, 0.0],
                [2.0 * (xz + wy) * scale.z, 2.0 * (yz - wx) * scale.z, (1.0 - 2.0 * (xx + yy)) * scale.z, 0.0],
                [p.pos.x, p.pos.y, p.pos.z, 1.0],
            ],
        };
        out.push((o, m));
    }
    out
}

/// Hair as triangles: a three-sided tube along every strand, tapering from
/// Root to Tip radius times Radius Scale. Returns positions, smooth
/// normals and triangles.
pub fn hair_tubes(strands: &[Vec<Vec3>], s: &ParticleSettings) -> (Vec<Vec3>, Vec<Vec3>, Vec<[u32; 3]>) {
    const RING: [(f32, f32); 3] = [(1.0, 0.0), (-0.5, 0.866_025_4), (-0.5, -0.866_025_4)];
    let mut total_verts = 0usize;
    let mut total_tris = 0usize;
    for st in strands {
        if st.len() >= 2 {
            total_verts += st.len() * 3;
            total_tris += (st.len() - 1) * 6;
        }
    }
    let mut pos = Vec::with_capacity(total_verts);
    let mut nrm = Vec::with_capacity(total_verts);
    let mut tris = Vec::with_capacity(total_tris);
    for st in strands {
        if st.len() < 2 {
            continue;
        }
        let base = pos.len() as u32;
        let inv_last = 1.0 / (st.len() - 1) as f32;
        let mut prev_side = Vec3::ZERO;
        for (k, &p) in st.iter().enumerate() {
            let t = k as f32 * inv_last;
            let r = ((s.root_radius + (s.tip_radius - s.root_radius) * t).max(0.0) * s.radius_scale).max(1e-5);
            let dir = if k + 1 < st.len() { st[k + 1] - p } else { p - st[k - 1] };
            let dir = if dir.length_squared() > 0.0 { dir.normalize() } else { Vec3::Z };
            let mut side = if prev_side == Vec3::ZERO { dir.any_orthonormal() } else { (prev_side - dir * prev_side.dot(dir)).normalize() };
            if !side.x.is_finite() || side.length_squared() < 0.5 {
                side = dir.any_orthonormal();
            }
            prev_side = side;
            let up = dir.cross(side);
            for &(ca, sa) in &RING {
                let off = side * ca + up * sa;
                pos.push(p + off * r);
                nrm.push(off);
            }
        }
        for k in 0..st.len() as u32 - 1 {
            for j in 0..3u32 {
                let a = base + k * 3 + j;
                let b = base + k * 3 + (j + 1) % 3;
                let c = a + 3;
                let d = b + 3;
                tris.push([a, b, d]);
                tris.push([a, d, c]);
            }
        }
    }
    (pos, nrm, tris)
}
