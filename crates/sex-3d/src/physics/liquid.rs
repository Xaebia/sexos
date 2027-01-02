// SPDX-License-Identifier: GPL-3.0-only
//! Fluid (liquid): a FLIP/APIC liquid solver on the Domain's grid, in place
//! of Blender's Mantaflow liquid, plus the liquid surface mesh.
//!
//! The liquid is a set of particles (Blender's "Sampling" per cell and
//! axis, jittered by "Randomness") carrying velocity. Each substep:
//!
//! 1. Flow objects with Flow Type Liquid emit: Geometry fills its volume at
//!    the start frame, Inflow refills empty cells inside it every substep,
//!    Outflow deletes the particles inside it.
//! 2. Particle velocities are transferred to the staggered (MAC) grid with
//!    trilinear weights (APIC adds each particle's affine velocity).
//! 3. Gravity (the scene's, or the domain's when the scene has none, times
//!    Field Weights > Gravity) and force fields are added; Diffusion's
//!    viscosity (Base × 10^-Exponent, plus the High Viscosity Solver's
//!    Strength) is an implicit diffusion of the velocity.
//! 4. Pressure makes the velocity divergence-free: liquid cells are the
//!    unknowns, air cells have zero pressure (or the surface tension jump
//!    σκ, ghost-fluid style), Effector obstacles and closed Border
//!    Collisions sides are walls, open sides are air.
//! 5. Velocities go back to the particles: FLIP blends the grid's change
//!    into each particle's own velocity (FLIP Ratio; 0 is PIC), APIC takes
//!    the grid velocity and its gradient.
//! 6. Particles move through the grid velocity (RK2, sub-cycled to at most
//!    one cell per move) and are stopped by walls and obstacles; particles
//!    leaving through open sides are deleted.
//!
//! After each move a volume correction evens out the particles: cells
//! packed more densely than they were sampled push particles out, interior
//! cells thinned out pull them in (a Poisson solve on the density error
//! that moves positions only). The particle count stays constant in a
//! closed domain and the liquid keeps its volume: nothing is deleted for
//! crowding or reseeded for thinning (both would change the volume).
//!
//! The surface: each particle splats its volume onto a finer grid (Mesh >
//! Upres Factor), with a tent kernel as wide as Mesh > Particle Radius
//! particle spacings; the 0.5 iso-surface of that volume fraction is the
//! liquid's surface (for evenly spread particles it encloses exactly their
//! volume). Smoothing Positive / Negative relax the field before marching
//! cubes extracts a closed, outward-facing triangle mesh. "Preview" skips
//! the upres and the smoothing.
//!
//! Everything runs deterministically: parallel parts (transfers, particle
//! moves, linear solves, smoothing) compute each value independently or
//! sum in fixed blocks, so any thread count gives identical results.
//!
//! Not done: Mantaflow's narrow-band FLIP (the whole volume holds
//! particles; Narrow Band Width is kept), fractional obstacles, moving
//! obstacles pushing liquid (they only block it), secondary particles
//! (spray, foam, bubbles), guides, Flow Source Particle System, Sampling
//! Substeps, Particles Maximum / Minimum and Concavity (kept, not used).
use super::fluid::{rasterize, sample, world_trimesh, Grid};
use super::settings::{FlowBehavior, FlowSource, FlowType, FluidSettings, FluidType, MeshGenerator, SimulationMethod};
use super::PhysicsModifier;
use crate::math::Vec3;
use crate::mesh::{Face, Mesh};
use crate::modifiers::Modifier;
use crate::scene::{ObjectData, Scene};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

// ---------------------------------------------------------------------------
// Threads

static THREADS: AtomicUsize = AtomicUsize::new(0);

/// Worker threads for the liquid solver (0: one per core). The results
/// never depend on it.
pub fn set_threads(n: usize) {
    THREADS.store(n, Ordering::Relaxed);
}

pub fn threads() -> usize {
    match THREADS.load(Ordering::Relaxed) {
        0 => std::thread::available_parallelism().map_or(1, |n| n.get()).min(16),
        n => n,
    }
}

/// Below this many items a loop runs on the calling thread.
const PAR_MIN: usize = 8192;

/// Fixed block size for deterministic parallel reductions (independent of thread count).
const REDUCE_BLOCK: usize = 4096;

/// `f(i, &mut out[i])` for every item, split over the threads.
fn par_for<T: Send>(out: &mut [T], f: impl Fn(usize, &mut T) + Sync) {
    let t = threads();
    if t <= 1 || out.len() < PAR_MIN {
        for (i, x) in out.iter_mut().enumerate() {
            f(i, x);
        }
        return;
    }
    let chunk = out.len().div_ceil(t);
    let parts = std::sync::Mutex::new(out.chunks_mut(chunk).enumerate());
    crate::pool::run(t, &|| loop {
        let next = parts.lock().unwrap_or_else(|e| e.into_inner()).next();
        let Some((c, part)) = next else { break };
        let base = c * chunk;
        for (k, x) in part.iter_mut().enumerate() {
            f(base + k, x);
        }
    });
}

/// Parallel iteration over two equal-length slices.
fn par_for_pair<A: Send, B: Send>(a: &mut [A], b: &mut [B], f: impl Fn(usize, &mut A, &mut B) + Sync) {
    debug_assert_eq!(a.len(), b.len());
    let len = a.len();
    let t = threads();
    if t <= 1 || len < PAR_MIN {
        for (i, (xa, xb)) in a.iter_mut().zip(b.iter_mut()).enumerate() {
            f(i, xa, xb);
        }
        return;
    }
    let chunk = len.div_ceil(t);
    let parts = std::sync::Mutex::new(a.chunks_mut(chunk).zip(b.chunks_mut(chunk)).enumerate());
    crate::pool::run(t, &|| loop {
        let next = parts.lock().unwrap_or_else(|e| e.into_inner()).next();
        let Some((c, (pa, pb))) = next else { break };
        let base = c * chunk;
        for (k, (xa, xb)) in pa.iter_mut().zip(pb.iter_mut()).enumerate() {
            f(base + k, xa, xb);
        }
    });
}

/// Parallel iteration over three equal-length slices.
fn par_for_triple<A: Send, B: Send, C: Send>(a: &mut [A], b: &mut [B], c: &mut [C], f: impl Fn(usize, &mut A, &mut B, &mut C) + Sync) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), c.len());
    let len = a.len();
    let t = threads();
    if t <= 1 || len < PAR_MIN {
        for (i, ((xa, xb), xc)) in a.iter_mut().zip(b.iter_mut()).zip(c.iter_mut()).enumerate() {
            f(i, xa, xb, xc);
        }
        return;
    }
    let chunk = len.div_ceil(t);
    let parts = std::sync::Mutex::new(a.chunks_mut(chunk).zip(b.chunks_mut(chunk)).zip(c.chunks_mut(chunk)).enumerate());
    crate::pool::run(t, &|| loop {
        let next = parts.lock().unwrap_or_else(|e| e.into_inner()).next();
        let Some((ci, ((pa, pb), pc))) = next else { break };
        let base = ci * chunk;
        for (k, ((xa, xb), xc)) in pa.iter_mut().zip(pb.iter_mut()).zip(pc.iter_mut()).enumerate() {
            f(base + k, xa, xb, xc);
        }
    });
}

/// Parallel iteration over a 3D grid `(nx, ny, nz)` supplying `(idx, x, y, z, &mut slot)`
/// without integer divisions in the inner loop.
fn par_for_3d<T: Send>(out: &mut [T], n: [usize; 3], f: impl Fn(usize, usize, usize, usize, &mut T) + Sync) {
    let [nx, ny, nz] = n;
    let t = threads();
    if t <= 1 || out.len() < PAR_MIN {
        let mut idx = 0usize;
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    f(idx, x, y, z, &mut out[idx]);
                    idx += 1;
                }
            }
        }
        return;
    }
    let nxy = nx * ny;
    let chunk = out.len().div_ceil(t);
    let parts = std::sync::Mutex::new(out.chunks_mut(chunk).enumerate());
    crate::pool::run(t, &|| loop {
        let next = parts.lock().unwrap_or_else(|e| e.into_inner()).next();
        let Some((c, part)) = next else { break };
        let start = c * chunk;
        let mut z = start / nxy;
        let rem = start - z * nxy;
        let mut y = rem / nx;
        let mut x = rem - y * nx;
        for (k, slot) in part.iter_mut().enumerate() {
            f(start + k, x, y, z, slot);
            x += 1;
            if x == nx {
                x = 0;
                y += 1;
                if y == ny {
                    y = 0;
                    z += 1;
                }
            }
        }
    });
}

/// Parallel iteration over two 3D grids of shape `(nx, ny, nz)` supplying `(idx, x, y, z, &mut a, &mut b)`.
fn par_for_3d_pair<A: Send, B: Send>(a: &mut [A], b: &mut [B], n: [usize; 3], f: impl Fn(usize, usize, usize, usize, &mut A, &mut B) + Sync) {
    debug_assert_eq!(a.len(), b.len());
    let [nx, ny, nz] = n;
    let len = a.len();
    let t = threads();
    if t <= 1 || len < PAR_MIN {
        let mut idx = 0usize;
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    f(idx, x, y, z, &mut a[idx], &mut b[idx]);
                    idx += 1;
                }
            }
        }
        return;
    }
    let nxy = nx * ny;
    let chunk = len.div_ceil(t);
    let parts = std::sync::Mutex::new(a.chunks_mut(chunk).zip(b.chunks_mut(chunk)).enumerate());
    crate::pool::run(t, &|| loop {
        let next = parts.lock().unwrap_or_else(|e| e.into_inner()).next();
        let Some((c, (pa, pb))) = next else { break };
        let start = c * chunk;
        let mut z = start / nxy;
        let rem = start - z * nxy;
        let mut y = rem / nx;
        let mut x = rem - y * nx;
        for (k, (sa, sb)) in pa.iter_mut().zip(pb.iter_mut()).enumerate() {
            f(start + k, x, y, z, sa, sb);
            x += 1;
            if x == nx {
                x = 0;
                y += 1;
                if y == ny {
                    y = 0;
                    z += 1;
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Frames

/// The solver state the next frame continues from.
#[derive(Clone, Debug, Default)]
pub struct LiquidState {
    /// Particle positions in grid units (cells from the grid's minimum
    /// corner).
    pub pos: Vec<Vec3>,
    /// Particle velocities in m/s.
    pub vel: Vec<Vec3>,
    /// APIC: per particle, the gradient of each velocity component (m/s
    /// per cell).
    pub aff: Vec<[Vec3; 3]>,
    /// Substeps taken so far (seeds the emission jitter).
    pub substeps: u64,
}

/// A cached frame of a liquid domain.
#[derive(Clone, Debug)]
pub struct LiquidFrame {
    pub res: [usize; 3],
    pub min: Vec3,
    pub dx: f32,
    /// The liquid surface in world space (empty when Mesh is off).
    pub mesh: Arc<Mesh>,
    /// Particle positions in world space (Show FLIP Particles).
    pub particles: Option<Arc<Vec<Vec3>>>,
    pub count: usize,
    /// The particles' volume (count × the sampled volume per particle).
    pub particle_volume: f32,
    /// Only on the frame the solver continues from.
    pub state: Option<Box<LiquidState>>,
}

impl LiquidFrame {
    pub fn bytes(&self) -> usize {
        self.mesh.positions.len() * 12 + self.mesh.faces.len() * 48 + self.particles.as_ref().map_or(0, |p| p.len() * 12) + self.state.as_ref().map_or(0, |s| s.pos.len() * 24 + s.aff.len() * 36)
    }

    /// Volume enclosed by the surface mesh.
    pub fn volume(&self) -> f32 {
        mesh_volume(&self.mesh)
    }

    /// The frame for the cache: the full state dropped.
    pub fn display_copy(&self) -> LiquidFrame {
        LiquidFrame { state: None, ..self.clone() }
    }
}

/// Signed volume of a closed triangle mesh.
pub fn mesh_volume(m: &Mesh) -> f32 {
    let mut v = 0.0f64;
    for f in &m.faces {
        for k in 1..f.verts.len().saturating_sub(1) {
            let (a, b, c) = (m.positions[f.verts[0] as usize], m.positions[f.verts[k] as usize], m.positions[f.verts[k + 1] as usize]);
            v += a.dot(b.cross(c)) as f64;
        }
    }
    (v / 6.0) as f32
}

// ---------------------------------------------------------------------------
// Setup

/// The domain's grid: the bounds of its own mesh (before the Fluid
/// modifier replaces it with the liquid).
fn domain_grid(scene: &Scene, obj: usize, s: &FluidSettings) -> Option<Grid> {
    let ObjectData::Mesh(mi) = scene.objects.get(obj)?.data else { return None };
    let m = scene.meshes.get(mi)?;
    if m.positions.is_empty() {
        return None;
    }
    let wm = scene.world_matrix(obj);
    let (mut lo, mut hi) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
    for p in &m.positions {
        let w = wm.transform_point(*p);
        lo = lo.min(w);
        hi = hi.max(w);
    }
    let size = hi - lo;
    let longest = size.max_elem().max(1e-4);
    let dx = longest / s.resolution_max.clamp(4, 256) as f32;
    let n = [(size.x / dx).round().max(1.0) as usize, (size.y / dx).round().max(1.0) as usize, (size.z / dx).round().max(1.0) as usize];
    Some(Grid { n, min: lo, dx })
}

fn in_group(scene: &Scene, obj: usize, group: &str) -> bool {
    if group.is_empty() {
        return true;
    }
    let Some(c) = scene.collections.iter().position(|c| c.name == group) else { return true };
    // The object's collection or one of its parents.
    let mut cur = Some(scene.objects[obj].collection);
    let mut guard = 0;
    while let Some(ci) = cur {
        if ci == c {
            return true;
        }
        cur = scene.collections.get(ci).and_then(|x| x.parent);
        guard += 1;
        if guard > scene.collections.len() {
            break;
        }
    }
    false
}

fn band(g: &Grid, dist: f32, plane: bool) -> f32 {
    let b = dist * g.dx;
    if plane {
        b.max(g.dx * 0.5)
    } else {
        b.max(g.dx * 1e-3)
    }
}

/// Effector obstacles rasterised: true for blocked cells.
fn obstacles(scene: &Scene, obj: usize, s: &FluidSettings, g: &Grid) -> Vec<bool> {
    let mut solid = vec![false; g.cells()];
    for (i, o) in scene.objects.iter().enumerate() {
        if i == obj || !in_group(scene, i, &s.effector_group) {
            continue;
        }
        for m in &o.modifiers {
            let Modifier::Physics(PhysicsModifier::Fluid(f)) = m else { continue };
            if f.fluid_type != FluidType::Effector || !f.use_effector || f.effector_type != super::settings::EffectorType::Collision {
                continue;
            }
            let Some(tm) = world_trimesh(scene, i) else { continue };
            let mask = rasterize(g, &tm, band(g, f.effector_surface_distance, f.use_plane_init), 1.0, f.use_plane_init);
            for (sd, &mk) in solid.iter_mut().zip(&mask) {
                if mk > 0.0 {
                    *sd = true;
                }
            }
        }
    }
    solid
}

struct Flow {
    mask: Vec<bool>,
    behavior: FlowBehavior,
    vel: Vec3,
}

/// Liquid flows rasterised. Geometry flows only on the start frame.
fn flows(scene: &Scene, obj: usize, s: &FluidSettings, g: &Grid, first: bool) -> Vec<Flow> {
    let mut out = Vec::new();
    for (i, o) in scene.objects.iter().enumerate() {
        if i == obj || !in_group(scene, i, &s.fluid_group) {
            continue;
        }
        for m in &o.modifiers {
            let Modifier::Physics(PhysicsModifier::Fluid(f)) = m else { continue };
            if f.fluid_type != FluidType::Flow || f.flow_type != FlowType::Liquid || !f.use_flow || f.flow_source != FlowSource::Mesh {
                continue;
            }
            match f.flow_behavior {
                FlowBehavior::Geometry if !first => continue,
                FlowBehavior::Inflow | FlowBehavior::Outflow if !f.use_inflow => continue,
                _ => {}
            }
            let Some(tm) = world_trimesh(scene, i) else { continue };
            let mask = rasterize(g, &tm, band(g, f.surface_distance, f.use_plane_init), 1.0, f.use_plane_init).iter().map(|&x| x > 0.0).collect();
            let vel = if f.use_initial_velocity { Vec3::from_array(f.velocity_coord) } else { Vec3::ZERO };
            out.push(Flow { mask, behavior: f.flow_behavior, vel });
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Grid helpers

#[inline(always)]
fn comp(v: Vec3, a: usize) -> f32 {
    v[a]
}

#[inline(always)]
fn with(mut v: Vec3, a: usize, x: f32) -> Vec3 {
    match a {
        0 => v.x = x,
        1 => v.y = x,
        _ => v.z = x,
    }
    v
}

/// Size of the face grid of axis `a`.
#[inline(always)]
fn face_n(n: [usize; 3], a: usize) -> [usize; 3] {
    let mut f = n;
    f[a] += 1;
    f
}

#[inline(always)]
fn unravel(i: usize, n: [usize; 3]) -> [usize; 3] {
    [i % n[0], (i / n[0]) % n[1], i / (n[0] * n[1])]
}

/// Offset of the samples of face grid `a` (cell units).
#[inline(always)]
fn face_off(a: usize) -> Vec3 {
    match a {
        0 => Vec3::new(0.0, 0.5, 0.5),
        1 => Vec3::new(0.5, 0.0, 0.5),
        _ => Vec3::new(0.5, 0.5, 0.0),
    }
}

/// Velocity at grid position `q` from the three face grids.
#[inline(always)]
fn vel_at(u: &[Vec<f32>; 3], n: [usize; 3], q: Vec3) -> Vec3 {
    Vec3::new(
        sample(&u[0], [n[0] + 1, n[1], n[2]], q, Vec3::new(0.0, 0.5, 0.5)),
        sample(&u[1], [n[0], n[1] + 1, n[2]], q, Vec3::new(0.5, 0.0, 0.5)),
        sample(&u[2], [n[0], n[1], n[2] + 1], q, Vec3::new(0.5, 0.5, 0.0)),
    )
}

/// Cell of a grid position, clamped into the grid.
#[inline(always)]
fn cell_of(q: Vec3, n: [usize; 3]) -> [usize; 3] {
    [
        (q.x.floor().max(0.0) as usize).min(n[0] - 1),
        (q.y.floor().max(0.0) as usize).min(n[1] - 1),
        (q.z.floor().max(0.0) as usize).min(n[2] - 1),
    ]
}

#[inline(always)]
fn cell_idx(q: Vec3, n: [usize; 3], nxy: usize) -> usize {
    let x = (q.x.floor().max(0.0) as usize).min(n[0] - 1);
    let y = (q.y.floor().max(0.0) as usize).min(n[1] - 1);
    let z = (q.z.floor().max(0.0) as usize).min(n[2] - 1);
    x + y * n[0] + z * nxy
}

/// Particles sorted by cell (a stable counting sort) with bin-sorted copies
/// for sequential cache-friendly neighborhood scans, reusing allocations.
#[derive(Default)]
struct Bins {
    start: Vec<u32>,
    fill: Vec<u32>,
    cell: Vec<u32>,
    order: Vec<u32>,
    pos: Vec<Vec3>,
    vel: Vec<Vec3>,
    aff: Vec<[Vec3; 3]>,
}

impl Bins {
    fn rebuild(&mut self, pos: &[Vec3], vel: Option<&[Vec3]>, aff: Option<&[[Vec3; 3]]>, n: [usize; 3]) {
        let [nx, ny, nz] = n;
        let nxy = nx * ny;
        let cells = nxy * nz;
        self.start.resize(cells + 1, 0);
        self.start.fill(0);
        self.cell.resize(pos.len(), 0);
        for (slot, &q) in self.cell.iter_mut().zip(pos) {
            let c = cell_idx(q, n, nxy);
            *slot = c as u32;
            self.start[c + 1] += 1;
        }
        for c in 0..cells {
            self.start[c + 1] += self.start[c];
        }
        self.fill.clear();
        self.fill.extend_from_slice(&self.start);
        self.order.resize(pos.len(), 0);
        for (p, &c) in self.cell.iter().enumerate() {
            let cu = c as usize;
            let dst = self.fill[cu] as usize;
            self.order[dst] = p as u32;
            self.fill[cu] = (dst + 1) as u32;
        }
        self.pos.resize(pos.len(), Vec3::ZERO);
        for (dst, &p) in self.pos.iter_mut().zip(&self.order) {
            *dst = pos[p as usize];
        }
        if let Some(v) = vel {
            self.vel.resize(v.len(), Vec3::ZERO);
            for (dst, &p) in self.vel.iter_mut().zip(&self.order) {
                *dst = v[p as usize];
            }
        }
        if let Some(a) = aff {
            self.aff.resize(a.len(), [Vec3::ZERO; 3]);
            for (dst, &p) in self.aff.iter_mut().zip(&self.order) {
                *dst = a[p as usize];
            }
        }
    }

    #[inline(always)]
    fn count(&self, c: usize) -> usize {
        (self.start[c + 1] - self.start[c]) as usize
    }
}

#[inline(always)]
fn tent(d: f32) -> f32 {
    (1.0 - d.abs()).max(0.0)
}

/// Particle velocities to face grid `a`, writing directly into `u_out` and `valid_out`.
fn p2g_into(bins: &Bins, n: [usize; 3], a: usize, apic: bool, u_out: &mut [f32], valid_out: &mut [bool]) {
    let [nx, ny, nz] = n;
    let nxy = nx * ny;
    let fnn = face_n(n, a);
    let bstart = &bins.start;
    let bpos = &bins.pos;
    let bvel = &bins.vel;
    let baff = &bins.aff;
    par_for_3d_pair(u_out, valid_out, fnn, |_, cx, cy, cz, uo, vo| {
        let (fpx, fpy, fpz, x0, x1, y0, y1, z0, z1) = match a {
            0 => (
                cx as f32,
                cy as f32 + 0.5,
                cz as f32 + 0.5,
                cx.saturating_sub(1),
                cx.min(nx - 1),
                cy.saturating_sub(1),
                (cy + 1).min(ny - 1),
                cz.saturating_sub(1),
                (cz + 1).min(nz - 1),
            ),
            1 => (
                cx as f32 + 0.5,
                cy as f32,
                cz as f32 + 0.5,
                cx.saturating_sub(1),
                (cx + 1).min(nx - 1),
                cy.saturating_sub(1),
                cy.min(ny - 1),
                cz.saturating_sub(1),
                (cz + 1).min(nz - 1),
            ),
            _ => (
                cx as f32 + 0.5,
                cy as f32 + 0.5,
                cz as f32,
                cx.saturating_sub(1),
                (cx + 1).min(nx - 1),
                cy.saturating_sub(1),
                (cy + 1).min(ny - 1),
                cz.saturating_sub(1),
                cz.min(nz - 1),
            ),
        };
        let dx_span = (x1 - x0) + 1;
        let (mut acc, mut ws) = (0.0f32, 0.0f32);
        for z in z0..=z1 {
            let cz_off = z * nxy;
            for y in y0..=y1 {
                let c0 = x0 + y * nx + cz_off;
                let s = bstart[c0] as usize;
                let e = bstart[c0 + dx_span] as usize;
                if s == e {
                    continue;
                }
                if apic {
                    for p in s..e {
                        let q = bpos[p];
                        let dx = fpx - q.x;
                        let wx = 1.0 - dx.abs();
                        if wx <= 0.0 {
                            continue;
                        }
                        let dy = fpy - q.y;
                        let wy = 1.0 - dy.abs();
                        if wy <= 0.0 {
                            continue;
                        }
                        let dz = fpz - q.z;
                        let wz = 1.0 - dz.abs();
                        if wz <= 0.0 {
                            continue;
                        }
                        let w = wx * wy * wz;
                        let aff_a = baff[p][a];
                        let v = comp(bvel[p], a) + aff_a.x * dx + aff_a.y * dy + aff_a.z * dz;
                        acc += w * v;
                        ws += w;
                    }
                } else {
                    for p in s..e {
                        let q = bpos[p];
                        let dx = fpx - q.x;
                        let wx = 1.0 - dx.abs();
                        if wx <= 0.0 {
                            continue;
                        }
                        let dy = fpy - q.y;
                        let wy = 1.0 - dy.abs();
                        if wy <= 0.0 {
                            continue;
                        }
                        let dz = fpz - q.z;
                        let wz = 1.0 - dz.abs();
                        if wz <= 0.0 {
                            continue;
                        }
                        let w = wx * wy * wz;
                        acc += w * comp(bvel[p], a);
                        ws += w;
                    }
                }
            }
        }
        if ws > 0.0 {
            *uo = acc / ws;
            *vo = true;
        } else {
            *uo = 0.0;
            *vo = false;
        }
    });
}

/// Particle density at cell centres (1 = as densely as sampled).
/// Cells next to the domain's sides see less of the kernel (no particles
/// beyond): each axis's share of an evenly sampled cell's weight.
/// When `only_liquid` is `Some(cls)`, skips non-LIQUID cells directly.
fn density_into(bins: &Bins, n: [usize; 3], ppa: usize, only_liquid: Option<&[u8]>, out: &mut Vec<f32>) {
    let [nx, ny, nz] = n;
    let nxy = nx * ny;
    let cells = nxy * nz;
    let norm: [Vec<f32>; 3] = std::array::from_fn(|a| {
        (0..n[a])
            .map(|i| {
                let mut w = 0.0;
                for j in i.saturating_sub(1)..(i + 2).min(n[a]) {
                    for k in 0..ppa {
                        w += tent(j as f32 + (k as f32 + 0.5) / ppa as f32 - (i as f32 + 0.5));
                    }
                }
                w / ppa as f32
            })
            .collect()
    });
    let ppc_f = (ppa * ppa * ppa) as f32;
    let bstart = &bins.start;
    let bpos = &bins.pos;
    out.resize(cells, 0.0);
    par_for_3d(out, n, |idx, cx, cy, cz, o| {
        if let Some(cls) = only_liquid {
            if cls[idx] != LIQUID {
                *o = 0.0;
                return;
            }
        }
        let ppc = norm[0][cx] * norm[1][cy] * norm[2][cz] * ppc_f;
        let cpx = cx as f32 + 0.5;
        let cpy = cy as f32 + 0.5;
        let cpz = cz as f32 + 0.5;
        let x0 = cx.saturating_sub(1);
        let x1 = (cx + 1).min(nx - 1);
        let y0 = cy.saturating_sub(1);
        let y1 = (cy + 1).min(ny - 1);
        let z0 = cz.saturating_sub(1);
        let z1 = (cz + 1).min(nz - 1);
        let dx_span = (x1 - x0) + 1;
        let mut ws = 0.0f32;
        for z in z0..=z1 {
            let cz_off = z * nxy;
            for y in y0..=y1 {
                let c0 = x0 + y * nx + cz_off;
                let s = bstart[c0] as usize;
                let e = bstart[c0 + dx_span] as usize;
                if s == e {
                    continue;
                }
                for p in s..e {
                    let q = bpos[p];
                    let wx = 1.0 - (cpx - q.x).abs();
                    if wx <= 0.0 {
                        continue;
                    }
                    let wy = 1.0 - (cpy - q.y).abs();
                    if wy <= 0.0 {
                        continue;
                    }
                    let wz = 1.0 - (cpz - q.z).abs();
                    if wz <= 0.0 {
                        continue;
                    }
                    ws += wx * wy * wz;
                }
            }
        }
        *o = ws / ppc;
    });
}

/// Reusable scratch buffers for symmetric Cartesian-grid Jacobi-PCG solves:
/// `diag[i] * x[i] - coef * Σ_{nb in mask[i]} x[nb] = b[i]`.
/// Operates over compact active unknowns (`diag > 0`) with 6-bit neighbor masks
/// (1 B/cell) + direct grid strides and fixed-block reductions so results are
/// bit-for-bit independent of thread count while skipping empty air/solid cells.
#[derive(Default)]
struct PcgScratch {
    active: Vec<u32>,
    diag_c: Vec<f32>,
    inv_diag_c: Vec<f32>,
    mask_c: Vec<u8>,
    b_c: Vec<f32>,
    x_c: Vec<f32>,
    r_c: Vec<f32>,
    p_c: Vec<f32>,
    ap_c: Vec<f32>,
    p_grid: Vec<f32>,
    x: Vec<f32>,
    parts1: Vec<f64>,
    parts2: Vec<(f64, f64)>,
}

impl PcgScratch {
    fn reset(&mut self, grid_len: usize) {
        self.active.clear();
        self.diag_c.clear();
        self.inv_diag_c.clear();
        self.mask_c.clear();
        self.b_c.clear();
        if self.p_grid.len() < grid_len {
            self.p_grid.resize(grid_len, 0.0);
        }
        if self.x.len() < grid_len {
            self.x.resize(grid_len, 0.0);
        }
    }

    #[inline(always)]
    fn push(&mut self, idx: usize, d: f32, m: u8, rhs: f32) {
        if d > 0.0 {
            self.active.push(idx as u32);
            self.diag_c.push(d);
            self.inv_diag_c.push(1.0 / d);
            self.mask_c.push(m);
            self.b_c.push(rhs);
        } else {
            self.x[idx] = 0.0;
        }
    }

    /// Solve into `self.x` (populated for all active indices) with thread-count-independent determinism.
    fn solve_in_place(&mut self, n: [usize; 3], coef: f32, max_iter: usize, tol: f64) {
        let [nx, ny, _nz] = n;
        let nxy = nx * ny;
        let na = self.active.len();
        if na == 0 {
            return;
        }
        self.x_c.resize(na, 0.0);
        self.r_c.resize(na, 0.0);
        self.p_c.resize(na, 0.0);
        self.ap_c.resize(na, 0.0);

        let n_blocks = na.div_ceil(REDUCE_BLOCK);
        self.parts1.resize(n_blocks, 0.0);
        self.parts2.resize(n_blocks, (0.0, 0.0));

        let t = threads();
        let use_par = t > 1 && na >= PAR_MIN;

        let active = &self.active[..na];
        let diag = &self.diag_c[..na];
        let inv_diag = &self.inv_diag_c[..na];
        let mask = &self.mask_c[..na];
        let b = &self.b_c[..na];

        // Init: x_c = 0, r_c = b_c, p_c = inv_diag * r_c, compute (r0_sq, rz) in fixed blocks.
        {
            let x_c = &mut self.x_c[..na];
            let r_c = &mut self.r_c[..na];
            let p_c = &mut self.p_c[..na];
            let parts2 = &mut self.parts2[..n_blocks];
            let init_block = |bi: usize, xb: &mut [f32], rb: &mut [f32], pb: &mut [f32], out: &mut (f64, f64)| {
                let start = bi * REDUCE_BLOCK;
                let mut r0_blk = 0.0f64;
                let mut rz_blk = 0.0f64;
                for k in 0..xb.len() {
                    let i = start + k;
                    xb[k] = 0.0;
                    let ri = b[i];
                    rb[k] = ri;
                    let zi = ri * inv_diag[i];
                    pb[k] = zi;
                    let r64 = ri as f64;
                    r0_blk += r64 * r64;
                    rz_blk += r64 * zi as f64;
                }
                *out = (r0_blk, rz_blk);
            };
            if !use_par {
                for (bi, (((xb, rb), pb), out)) in x_c
                    .chunks_mut(REDUCE_BLOCK)
                    .zip(r_c.chunks_mut(REDUCE_BLOCK))
                    .zip(p_c.chunks_mut(REDUCE_BLOCK))
                    .zip(parts2.iter_mut())
                    .enumerate()
                {
                    init_block(bi, xb, rb, pb, out);
                }
            } else {
                let work = std::sync::Mutex::new(
                    x_c.chunks_mut(REDUCE_BLOCK)
                        .zip(r_c.chunks_mut(REDUCE_BLOCK))
                        .zip(p_c.chunks_mut(REDUCE_BLOCK))
                        .zip(parts2.iter_mut())
                        .enumerate(),
                );
                crate::pool::run(t, &|| loop {
                    let next = work.lock().unwrap_or_else(|e| e.into_inner()).next();
                    let Some((bi, (((xb, rb), pb), out))) = next else { break };
                    init_block(bi, xb, rb, pb, out);
                });
            }
        }

        let (mut r0_sq, mut rz) = (0.0f64, 0.0f64);
        for &(a, c) in &self.parts2[..n_blocks] {
            r0_sq += a;
            rz += c;
        }
        let r0 = r0_sq.sqrt();
        if r0 < 1e-12 {
            for &idx in active {
                self.x[idx as usize] = 0.0;
            }
            return;
        }
        let tol_r0 = tol * r0;

        // Scatter initial p_c into p_grid (inactive entries are never accessed by mask).
        for (&idx, &pv) in active.iter().zip(&self.p_c[..na]) {
            self.p_grid[idx as usize] = pv;
        }

        for _ in 0..max_iter {
            // Pass 1: SpMV ap_c = A * p_grid over active unknowns fused with fixed-block pap.
            {
                let p_grid = &self.p_grid;
                let p_c = &self.p_c[..na];
                let ap_c = &mut self.ap_c[..na];
                let parts1 = &mut self.parts1[..n_blocks];
                let spmv_block = |bi: usize, apb: &mut [f32], out: &mut f64| {
                    let start = bi * REDUCE_BLOCK;
                    let (mut p0, mut p1, mut p2, mut p3) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                    for (k, apo) in apb.iter_mut().enumerate() {
                        let c = start + k;
                        let i = active[c] as usize;
                        let m = mask[c];
                        let pc = p_c[c];
                        let s = if m == 0x3F {
                            diag[c] * pc - coef * (p_grid[i - 1] + p_grid[i + 1] + p_grid[i - nx] + p_grid[i + nx] + p_grid[i - nxy] + p_grid[i + nxy])
                        } else {
                            let mut nb_sum = 0.0f32;
                            if (m & 1) != 0 {
                                nb_sum += p_grid[i - 1];
                            }
                            if (m & 2) != 0 {
                                nb_sum += p_grid[i + 1];
                            }
                            if (m & 4) != 0 {
                                nb_sum += p_grid[i - nx];
                            }
                            if (m & 8) != 0 {
                                nb_sum += p_grid[i + nx];
                            }
                            if (m & 16) != 0 {
                                nb_sum += p_grid[i - nxy];
                            }
                            if (m & 32) != 0 {
                                nb_sum += p_grid[i + nxy];
                            }
                            diag[c] * pc - coef * nb_sum
                        };
                        *apo = s;
                        let prod = pc as f64 * s as f64;
                        match k & 3 {
                            0 => p0 += prod,
                            1 => p1 += prod,
                            2 => p2 += prod,
                            _ => p3 += prod,
                        }
                    }
                    *out = (p0 + p1) + (p2 + p3);
                };
                if !use_par {
                    for (bi, (apb, out)) in ap_c.chunks_mut(REDUCE_BLOCK).zip(parts1.iter_mut()).enumerate() {
                        spmv_block(bi, apb, out);
                    }
                } else {
                    let work = std::sync::Mutex::new(ap_c.chunks_mut(REDUCE_BLOCK).zip(parts1.iter_mut()).enumerate());
                    crate::pool::run(t, &|| loop {
                        let next = work.lock().unwrap_or_else(|e| e.into_inner()).next();
                        let Some((bi, (apb, out))) = next else { break };
                        spmv_block(bi, apb, out);
                    });
                }
            }

            let mut pap = 0.0f64;
            for &v in &self.parts1[..n_blocks] {
                pap += v;
            }
            if pap.abs() < 1e-30 {
                break;
            }
            let alpha = (rz / pap) as f32;

            // Pass 2: contiguous compact update x_c & r_c fused with fixed-block (rn2, rz2).
            {
                let p_c = &self.p_c[..na];
                let ap_c = &self.ap_c[..na];
                let x_c = &mut self.x_c[..na];
                let r_c = &mut self.r_c[..na];
                let parts2 = &mut self.parts2[..n_blocks];
                let upd_block = |bi: usize, xb: &mut [f32], rb: &mut [f32], out: &mut (f64, f64)| {
                    let start = bi * REDUCE_BLOCK;
                    let len_b = xb.len();
                    let pb = &p_c[start..start + len_b];
                    let apb = &ap_c[start..start + len_b];
                    let idb = &inv_diag[start..start + len_b];
                    let (mut rn0, mut rn1, mut rn2, mut rn3) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                    let (mut rz0, mut rz1, mut rz2, mut rz3) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                    let mut k = 0usize;
                    while k + 4 <= len_b {
                        xb[k] += alpha * pb[k];
                        xb[k + 1] += alpha * pb[k + 1];
                        xb[k + 2] += alpha * pb[k + 2];
                        xb[k + 3] += alpha * pb[k + 3];
                        let r0v = rb[k] - alpha * apb[k];
                        let r1v = rb[k + 1] - alpha * apb[k + 1];
                        let r2v = rb[k + 2] - alpha * apb[k + 2];
                        let r3v = rb[k + 3] - alpha * apb[k + 3];
                        rb[k] = r0v;
                        rb[k + 1] = r1v;
                        rb[k + 2] = r2v;
                        rb[k + 3] = r3v;
                        let d0 = r0v as f64;
                        let d1 = r1v as f64;
                        let d2 = r2v as f64;
                        let d3 = r3v as f64;
                        rn0 += d0 * d0;
                        rn1 += d1 * d1;
                        rn2 += d2 * d2;
                        rn3 += d3 * d3;
                        rz0 += d0 * (r0v * idb[k]) as f64;
                        rz1 += d1 * (r1v * idb[k + 1]) as f64;
                        rz2 += d2 * (r2v * idb[k + 2]) as f64;
                        rz3 += d3 * (r3v * idb[k + 3]) as f64;
                        k += 4;
                    }
                    while k < len_b {
                        xb[k] += alpha * pb[k];
                        let ri = rb[k] - alpha * apb[k];
                        rb[k] = ri;
                        let r64 = ri as f64;
                        rn0 += r64 * r64;
                        rz0 += r64 * (ri * idb[k]) as f64;
                        k += 1;
                    }
                    *out = ((rn0 + rn1) + (rn2 + rn3), (rz0 + rz1) + (rz2 + rz3));
                };
                if !use_par {
                    for (bi, ((xb, rb), out)) in x_c.chunks_mut(REDUCE_BLOCK).zip(r_c.chunks_mut(REDUCE_BLOCK)).zip(parts2.iter_mut()).enumerate() {
                        upd_block(bi, xb, rb, out);
                    }
                } else {
                    let work = std::sync::Mutex::new(x_c.chunks_mut(REDUCE_BLOCK).zip(r_c.chunks_mut(REDUCE_BLOCK)).zip(parts2.iter_mut()).enumerate());
                    crate::pool::run(t, &|| loop {
                        let next = work.lock().unwrap_or_else(|e| e.into_inner()).next();
                        let Some((bi, ((xb, rb), out))) = next else { break };
                        upd_block(bi, xb, rb, out);
                    });
                }
            }

            let (mut rn2, mut rz2) = (0.0f64, 0.0f64);
            for &(a, c) in &self.parts2[..n_blocks] {
                rn2 += a;
                rz2 += c;
            }
            if rn2.sqrt() < tol_r0 || rz.abs() < 1e-30 {
                break;
            }
            let beta = (rz2 / rz) as f32;
            rz = rz2;

            // Pass 3: update compact p_c and scatter into p_grid.
            let r_c = &self.r_c[..na];
            par_for(&mut self.p_c[..na], |c, pc| *pc = r_c[c] * inv_diag[c] + beta * *pc);
            for (&idx, &pv) in active.iter().zip(&self.p_c[..na]) {
                self.p_grid[idx as usize] = pv;
            }
        }

        // Scatter compact solution back to grid array `self.x`.
        for (&idx, &xv) in active.iter().zip(&self.x_c[..na]) {
            self.x[idx as usize] = xv;
        }
    }
}

/// Fill the faces that are not `valid` from valid neighbours, `layers`
/// times (each layer reads only the previous one), reusing scratch buffers.
fn extrapolate_with_scratch(u: &mut [f32], valid: &mut [bool], n: [usize; 3], layers: usize, pu: &mut Vec<f32>, pv: &mut Vec<bool>) {
    let [nx, ny, nz] = n;
    let nxy = nx * ny;
    for _ in 0..layers {
        pu.clear();
        pu.extend_from_slice(u);
        pv.clear();
        pv.extend_from_slice(valid);
        let pu_s: &[f32] = pu;
        let pv_s: &[bool] = pv;
        par_for_3d_pair(u, valid, n, |i, x, y, z, uo, vo| {
            if pv_s[i] {
                return;
            }
            let mut s = 0.0f32;
            let mut k = 0u32;
            if x > 0 && pv_s[i - 1] {
                s += pu_s[i - 1];
                k += 1;
            }
            if x + 1 < nx && pv_s[i + 1] {
                s += pu_s[i + 1];
                k += 1;
            }
            if y > 0 && pv_s[i - nx] {
                s += pu_s[i - nx];
                k += 1;
            }
            if y + 1 < ny && pv_s[i + nx] {
                s += pu_s[i + nx];
                k += 1;
            }
            if z > 0 && pv_s[i - nxy] {
                s += pu_s[i - nxy];
                k += 1;
            }
            if z + 1 < nz && pv_s[i + nxy] {
                s += pu_s[i + nxy];
                k += 1;
            }
            if k > 0 {
                *uo = s / k as f32;
                *vo = true;
            }
        });
    }
}

/// Deterministic hash to [0, 1).
fn rand01(a: u64, b: u64, c: u64) -> f32 {
    let mut h = a.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ b.wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ c.wrapping_mul(0x1656_67B1_9E37_79F9);
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^= h >> 33;
    h = h.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    h ^= h >> 33;
    (h >> 40) as f32 / (1u64 << 24) as f32
}

// ---------------------------------------------------------------------------
// The solver

#[derive(Default)]
struct WorkScratch {
    u: [Vec<f32>; 3],
    old: [Vec<f32>; 3],
    valid: [Vec<bool>; 3],
    disp: [Vec<f32>; 3],
    cls: Vec<u8>,
    rho: Vec<f32>,
    ghost: Vec<f32>,
    unknown: Vec<bool>,
    tmp_u: Vec<f32>,
    tmp_v: Vec<bool>,
    alive: Vec<bool>,
    filled: Vec<bool>,
}

struct Solver<'a> {
    s: &'a FluidSettings,
    n: [usize; 3],
    dx: f32,
    solid: Vec<bool>,
    closed: [bool; 6],
    st: LiquidState,
    /// Particles per cell per axis.
    ppa: usize,
    bins: Bins,
    pcg: PcgScratch,
    work: WorkScratch,
}

/// Cell classes for the solves.
const AIR: u8 = 0;
const LIQUID: u8 = 1;
const SOLID: u8 = 2;

impl Solver<'_> {
    #[inline(always)]
    fn cells(&self) -> usize {
        self.n[0] * self.n[1] * self.n[2]
    }

    #[inline(always)]
    fn ppc(&self) -> usize {
        self.ppa * self.ppa * self.ppa
    }

    #[inline(always)]
    fn apic(&self) -> bool {
        self.s.simulation_method == SimulationMethod::Apic
    }

    fn fill_classes(&mut self) {
        let cells = self.cells();
        self.work.cls.resize(cells, AIR);
        for c in 0..cells {
            self.work.cls[c] = if self.solid[c] {
                SOLID
            } else if self.bins.count(c) > 0 {
                LIQUID
            } else {
                AIR
            };
        }
    }

    /// Seed `count` particles in cell `c` (jittered sub-cell lattice).
    fn seed(&mut self, c: usize, vel: Vec3, salt: u64) {
        let cc = unravel(c, self.n);
        let k = self.ppa;
        let r = self.s.particle_randomness.max(0.0);
        for m in 0..self.ppc() {
            let sub = [m % k, (m / k) % k, m / (k * k)];
            let mut q = Vec3::ZERO;
            for a in 0..3 {
                let j = (rand01(c as u64, self.st.substeps ^ salt, (m * 3 + a) as u64) - 0.5) * r;
                let x = cc[a] as f32 + ((sub[a] as f32 + 0.5 + j) / k as f32).clamp(0.001, 0.999);
                q = with(q, a, x);
            }
            self.st.pos.push(q);
            self.st.vel.push(vel);
            if self.apic() {
                self.st.aff.push([Vec3::ZERO; 3]);
            }
        }
    }

    fn retain_slice(st: &mut LiquidState, keep: &[bool]) {
        let mut k = 0;
        let apic = !st.aff.is_empty();
        for i in 0..keep.len() {
            if keep[i] {
                st.pos[k] = st.pos[i];
                st.vel[k] = st.vel[i];
                if apic {
                    st.aff[k] = st.aff[i];
                }
                k += 1;
            }
        }
        st.pos.truncate(k);
        st.vel.truncate(k);
        if apic {
            st.aff.truncate(k);
        }
    }

    fn emit(&mut self, flows: &[Flow]) {
        if flows.is_empty() {
            return;
        }
        let n = self.n;
        let nxy = n[0] * n[1];
        // Outflow first.
        let outs: Vec<&Flow> = flows.iter().filter(|f| f.behavior == FlowBehavior::Outflow).collect();
        if !outs.is_empty() {
            self.work.alive.resize(self.st.pos.len(), true);
            let mut any_drop = false;
            for (dst, &q) in self.work.alive.iter_mut().zip(&self.st.pos) {
                let ci = cell_idx(q, n, nxy);
                let keep = !outs.iter().any(|f| f.mask[ci]);
                *dst = keep;
                if !keep {
                    any_drop = true;
                }
            }
            if any_drop {
                Self::retain_slice(&mut self.st, &self.work.alive);
            }
        }
        let max = if self.s.sys_particle_maximum > 0 { self.s.sys_particle_maximum as usize } else { usize::MAX };
        let cells = self.cells();
        self.work.filled.resize(cells, false);
        self.work.filled.fill(false);
        for &q in &self.st.pos {
            self.work.filled[cell_idx(q, n, nxy)] = true;
        }
        for (fi, f) in flows.iter().enumerate() {
            if f.behavior == FlowBehavior::Outflow {
                continue;
            }
            for c in 0..cells {
                if !f.mask[c] || self.solid[c] || self.work.filled[c] {
                    continue;
                }
                if self.st.pos.len() + self.ppc() > max {
                    return;
                }
                self.seed(c, f.vel, fi as u64 + 1);
                self.work.filled[c] = true;
            }
        }
    }

    /// One substep.
    fn substep(&mut self, dt: f32, flows: &[Flow], gravity: Vec3, fields: &super::field::Effectors, time: f32) {
        self.emit(flows);
        self.st.substeps += 1;
        if self.st.pos.is_empty() {
            return;
        }
        let n = self.n;
        let [nx, ny, nz] = n;
        let nxy = nx * ny;
        let apic = self.apic();
        if apic && self.st.aff.len() != self.st.pos.len() {
            self.st.aff = vec![[Vec3::ZERO; 3]; self.st.pos.len()];
        }
        self.bins.rebuild(&self.st.pos, Some(&self.st.vel), apic.then_some(&self.st.aff[..]), n);
        self.fill_classes();

        // Transfer to the grid.
        for a in 0..3 {
            let fnn = face_n(n, a);
            let nf = fnn[0] * fnn[1] * fnn[2];
            self.work.u[a].resize(nf, 0.0);
            self.work.valid[a].resize(nf, false);
            p2g_into(&self.bins, n, a, apic, &mut self.work.u[a], &mut self.work.valid[a]);
            extrapolate_with_scratch(&mut self.work.u[a], &mut self.work.valid[a], fnn, 2, &mut self.work.tmp_u, &mut self.work.tmp_v);
            self.work.old[a].clear();
            self.work.old[a].extend_from_slice(&self.work.u[a]);
        }

        // Forces.
        for a in 0..3 {
            let g = comp(gravity, a) * dt;
            if g != 0.0 {
                par_for(&mut self.work.u[a], |_, x| *x += g);
            }
        }
        if !fields.is_empty() {
            let nx1 = nx + 1;
            let u_plane = nx1 * ny;
            let v_plane = nx * (ny + 1);
            let half_dt = 0.5 * dt;
            let mut c = 0usize;
            for z in 0..nz {
                let u_z = z * u_plane;
                let v_z = z * v_plane;
                let w_z = z * nxy;
                for y in 0..ny {
                    let u_row = u_z + y * nx1;
                    let v_row = v_z + y * nx;
                    let w_row = w_z + y * nx;
                    for x in 0..nx {
                        if self.work.cls[c] == LIQUID {
                            let q = Vec3::new(x as f32 + 0.5, y as f32 + 0.5, z as f32 + 0.5);
                            let f = fields.force(q, vel_at(&self.work.u, n, q), time) * half_dt;
                            self.work.u[0][u_row + x] += f.x;
                            self.work.u[0][u_row + x + 1] += f.x;
                            self.work.u[1][v_row + x] += f.y;
                            self.work.u[1][v_row + x + nx] += f.y;
                            self.work.u[2][w_row + x] += f.z;
                            self.work.u[2][w_row + x + nxy] += f.z;
                        }
                        c += 1;
                    }
                }
            }
        }

        // Viscosity.
        let nu = self.s.kinematic_viscosity();
        if nu > 0.0 {
            let alpha = nu * dt / (self.dx * self.dx);
            for a in 0..3 {
                self.diffuse(a, alpha);
            }
        }

        // Pressure (reuses `self.bins` directly when surface_tension > 0).
        self.project(dt);

        // Extrapolate valid velocities into air faces.
        let closed = self.closed;
        for a in 0..3 {
            let fnn = face_n(n, a);
            let cls = &self.work.cls;
            let ok = &mut self.work.valid[a];
            let c_lo_wall = if closed[2 * a] { SOLID } else { AIR };
            let c_hi_wall = if closed[2 * a + 1] { SOLID } else { AIR };
            let mut fi = 0usize;
            for z in 0..fnn[2] {
                for y in 0..fnn[1] {
                    for x in 0..fnn[0] {
                        let (l, h) = match a {
                            0 => (
                                if x > 0 { cls[(x - 1) + y * nx + z * nxy] } else { c_lo_wall },
                                if x < nx { cls[x + y * nx + z * nxy] } else { c_hi_wall },
                            ),
                            1 => (
                                if y > 0 { cls[x + (y - 1) * nx + z * nxy] } else { c_lo_wall },
                                if y < ny { cls[x + y * nx + z * nxy] } else { c_hi_wall },
                            ),
                            _ => (
                                if z > 0 { cls[x + y * nx + (z - 1) * nxy] } else { c_lo_wall },
                                if z < nz { cls[x + y * nx + z * nxy] } else { c_hi_wall },
                            ),
                        };
                        ok[fi] = l == LIQUID || h == LIQUID || l == SOLID || h == SOLID;
                        fi += 1;
                    }
                }
            }
            extrapolate_with_scratch(&mut self.work.u[a], &mut self.work.valid[a], fnn, 4, &mut self.work.tmp_u, &mut self.work.tmp_v);
        }

        // Back to the particles.
        let ratio = self.s.flip_ratio.clamp(0.0, 1.0);
        let u = &self.work.u;
        let old = &self.work.old;
        let pos = &self.st.pos;
        if apic {
            par_for_pair(&mut self.st.vel, &mut self.st.aff, |p, vo, ao| {
                let (v, c) = apic_g2p(u, n, pos[p]);
                *vo = v;
                *ao = c;
            });
        } else {
            par_for(&mut self.st.vel, |p, v| {
                let q = pos[p];
                let new = vel_at(u, n, q);
                let dv = new - vel_at(old, n, q);
                *v = (*v + dv) * ratio + new * (1.0 - ratio);
            });
        }

        // Move.
        self.advect(dt);
        self.correct_volume();
        self.tidy();
    }

    /// Implicit viscosity on face grid `a`.
    fn diffuse(&mut self, a: usize, alpha: f32) {
        let [nx, ny, nz] = self.n;
        let nxy = nx * ny;
        let fnn = face_n(self.n, a);
        let [fnx, fny, fnz] = fnn;
        let fnxy = fnx * fny;
        let nf = fnxy * fnz;
        let closed = self.closed;
        let c_lo_wall = if closed[2 * a] { SOLID } else { AIR };
        let c_hi_wall = if closed[2 * a + 1] { SOLID } else { AIR };

        self.work.unknown.resize(nf, false);
        let mut any = false;
        let cls = &self.work.cls;
        let mut fi = 0usize;
        for z in 0..fnz {
            for y in 0..fny {
                for x in 0..fnx {
                    let (l, h) = match a {
                        0 => (
                            if x > 0 { cls[(x - 1) + y * nx + z * nxy] } else { c_lo_wall },
                            if x < nx { cls[x + y * nx + z * nxy] } else { c_hi_wall },
                        ),
                        1 => (
                            if y > 0 { cls[x + (y - 1) * nx + z * nxy] } else { c_lo_wall },
                            if y < ny { cls[x + y * nx + z * nxy] } else { c_hi_wall },
                        ),
                        _ => (
                            if z > 0 { cls[x + y * nx + (z - 1) * nxy] } else { c_lo_wall },
                            if z < nz { cls[x + y * nx + z * nxy] } else { c_hi_wall },
                        ),
                    };
                    let u_flag = (l == LIQUID || h == LIQUID) && l != SOLID && h != SOLID;
                    self.work.unknown[fi] = u_flag;
                    if u_flag {
                        any = true;
                    }
                    fi += 1;
                }
            }
        }
        if !any {
            return;
        }

        self.pcg.reset(nf);
        let u = &self.work.u[a];
        let unknown = &self.work.unknown;
        let mut f = 0usize;
        for z in 0..fnz {
            let z_lo = z > 0;
            let z_hi = z + 1 < fnz;
            for y in 0..fny {
                let y_lo = y > 0;
                let y_hi = y + 1 < fny;
                for x in 0..fnx {
                    if !unknown[f] {
                        f += 1;
                        continue;
                    }
                    let mut d = 1.0f32;
                    let mut rhs = u[f];
                    let mut m = 0u8;
                    if x > 0 {
                        d += alpha;
                        if unknown[f - 1] {
                            m |= 1;
                        } else {
                            rhs += alpha * u[f - 1];
                        }
                    }
                    if x + 1 < fnx {
                        d += alpha;
                        if unknown[f + 1] {
                            m |= 2;
                        } else {
                            rhs += alpha * u[f + 1];
                        }
                    }
                    if y_lo {
                        d += alpha;
                        if unknown[f - fnx] {
                            m |= 4;
                        } else {
                            rhs += alpha * u[f - fnx];
                        }
                    }
                    if y_hi {
                        d += alpha;
                        if unknown[f + fnx] {
                            m |= 8;
                        } else {
                            rhs += alpha * u[f + fnx];
                        }
                    }
                    if z_lo {
                        d += alpha;
                        if unknown[f - fnxy] {
                            m |= 16;
                        } else {
                            rhs += alpha * u[f - fnxy];
                        }
                    }
                    if z_hi {
                        d += alpha;
                        if unknown[f + fnxy] {
                            m |= 32;
                        } else {
                            rhs += alpha * u[f + fnxy];
                        }
                    }
                    self.pcg.push(f, d, m, rhs);
                    f += 1;
                }
            }
        }
        self.pcg.solve_in_place(fnn, alpha, 200, 1e-5);
        let u_mut = &mut self.work.u[a];
        let sol = &self.pcg.x;
        for &idx in &self.pcg.active {
            let fi = idx as usize;
            u_mut[fi] = sol[fi];
        }
    }

    /// Curvature (1/m) at cell centres from the particle density.
    fn curvature(n: [usize; 3], dx: f32, rho: &[f32]) -> Vec<f32> {
        let [nx, ny, nz] = n;
        let nxy = nx * ny;
        let cells = nxy * nz;
        let phi: Vec<f32> = rho.iter().map(|&r| 0.5 - r.clamp(0.0, 1.0)).collect();
        let mut normals = vec![Vec3::ZERO; cells];
        par_for_3d(&mut normals, n, |_, x, y, z, out| {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(nx - 1);
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(ny - 1);
            let zm = z.saturating_sub(1);
            let zp = (z + 1).min(nz - 1);
            let yz = y * nx + z * nxy;
            let g = Vec3::new(
                phi[xp + yz] - phi[xm + yz],
                phi[x + yp * nx + z * nxy] - phi[x + ym * nx + z * nxy],
                phi[x + y * nx + zp * nxy] - phi[x + y * nx + zm * nxy],
            );
            let l = g.length();
            *out = if l > 1e-6 { g / l } else { Vec3::ZERO };
        });
        let mut out = vec![0.0f32; cells];
        let inv_dx = 1.0 / dx;
        let inv_2dx = 0.5 * inv_dx;
        par_for_3d(&mut out, n, |_, x, y, z, o| {
            let yz = y * nx + z * nxy;
            let nx_p = if x + 1 < nx { normals[(x + 1) + yz].x } else { 0.0 };
            let nx_m = if x > 0 { normals[(x - 1) + yz].x } else { 0.0 };
            let ny_p = if y + 1 < ny { normals[x + (y + 1) * nx + z * nxy].y } else { 0.0 };
            let ny_m = if y > 0 { normals[x + (y - 1) * nx + z * nxy].y } else { 0.0 };
            let nz_p = if z + 1 < nz { normals[x + y * nx + (z + 1) * nxy].z } else { 0.0 };
            let nz_m = if z > 0 { normals[x + y * nx + (z - 1) * nxy].z } else { 0.0 };
            let k = (nx_p - nx_m + ny_p - ny_m + nz_p - nz_m) * inv_2dx;
            *o = k.clamp(-inv_dx, inv_dx);
        });
        out
    }

    /// Make `u` divergence-free in the liquid cells.
    fn project(&mut self, dt: f32) {
        let [nx, ny, nz] = self.n;
        let nxy = nx * ny;
        let cells = nxy * nz;
        let nx1 = nx + 1;
        let ny1 = ny + 1;
        let u_plane = nx1 * ny;
        let v_plane = nx * ny1;
        let closed = self.closed;
        let dx = self.dx;
        let inv_dx = 1.0 / dx;

        // Walls.
        {
            let cls = &self.work.cls;
            // u faces
            let u0 = &mut self.work.u[0];
            for z in 0..nz {
                let cz = z * nxy;
                let uz = z * u_plane;
                for y in 0..ny {
                    let crow = cz + y * nx;
                    let urow = uz + y * nx1;
                    if closed[0] || cls[crow] == SOLID {
                        u0[urow] = 0.0;
                    }
                    for x in 1..nx {
                        if cls[crow + x - 1] == SOLID || cls[crow + x] == SOLID {
                            u0[urow + x] = 0.0;
                        }
                    }
                    if closed[1] || cls[crow + nx - 1] == SOLID {
                        u0[urow + nx] = 0.0;
                    }
                }
            }
            // v faces
            let u1 = &mut self.work.u[1];
            for z in 0..nz {
                let cz = z * nxy;
                let vz = z * v_plane;
                for x in 0..nx {
                    if closed[2] || cls[cz + x] == SOLID {
                        u1[vz + x] = 0.0;
                    }
                }
                for y in 1..ny {
                    let cprev = cz + (y - 1) * nx;
                    let ccur = cprev + nx;
                    let vrow = vz + y * nx;
                    for x in 0..nx {
                        if cls[cprev + x] == SOLID || cls[ccur + x] == SOLID {
                            u1[vrow + x] = 0.0;
                        }
                    }
                }
                let clast = cz + (ny - 1) * nx;
                let vlast = vz + ny * nx;
                for x in 0..nx {
                    if closed[3] || cls[clast + x] == SOLID {
                        u1[vlast + x] = 0.0;
                    }
                }
            }
            // w faces
            let u2 = &mut self.work.u[2];
            for idx in 0..nxy {
                if closed[4] || cls[idx] == SOLID {
                    u2[idx] = 0.0;
                }
            }
            for z in 1..nz {
                let cprev = (z - 1) * nxy;
                let ccur = cprev + nxy;
                for idx in 0..nxy {
                    if cls[cprev + idx] == SOLID || cls[ccur + idx] == SOLID {
                        u2[ccur + idx] = 0.0;
                    }
                }
            }
            let clast_z = (nz - 1) * nxy;
            let wlast_z = nz * nxy;
            for idx in 0..nxy {
                if closed[5] || cls[clast_z + idx] == SOLID {
                    u2[wlast_z + idx] = 0.0;
                }
            }
        }

        // Surface tension: the pressure jump σκ in the air next to liquid.
        let has_ghost = self.s.surface_tension > 0.0;
        if has_ghost {
            // Reuse `self.bins` directly: particle positions have not changed since substep start.
            density_into(&self.bins, self.n, self.ppa, None, &mut self.work.rho);
            let kappa = Self::curvature(self.n, dx, &self.work.rho);
            self.work.ghost.resize(cells, 0.0);
            let cls = &self.work.cls;
            let st_coef = dt * self.s.surface_tension;
            let mut c = 0usize;
            for z in 0..nz {
                let z_lo = z > 0;
                let z_hi = z + 1 < nz;
                for y in 0..ny {
                    let y_lo = y > 0;
                    let y_hi = y + 1 < ny;
                    for x in 0..nx {
                        if cls[c] != AIR {
                            self.work.ghost[c] = 0.0;
                            c += 1;
                            continue;
                        }
                        let kc = kappa[c];
                        let mut s = 0.0f32;
                        let mut k = 0u32;
                        if x > 0 && cls[c - 1] == LIQUID {
                            s += 0.5 * (kc + kappa[c - 1]);
                            k += 1;
                        }
                        if x + 1 < nx && cls[c + 1] == LIQUID {
                            s += 0.5 * (kc + kappa[c + 1]);
                            k += 1;
                        }
                        if y_lo && cls[c - nx] == LIQUID {
                            s += 0.5 * (kc + kappa[c - nx]);
                            k += 1;
                        }
                        if y_hi && cls[c + nx] == LIQUID {
                            s += 0.5 * (kc + kappa[c + nx]);
                            k += 1;
                        }
                        if z_lo && cls[c - nxy] == LIQUID {
                            s += 0.5 * (kc + kappa[c - nxy]);
                            k += 1;
                        }
                        if z_hi && cls[c + nxy] == LIQUID {
                            s += 0.5 * (kc + kappa[c + nxy]);
                            k += 1;
                        }
                        self.work.ghost[c] = if k > 0 { st_coef * s / k as f32 } else { 0.0 };
                        c += 1;
                    }
                }
            }
        }

        // Build pressure matrix using compact active list + 6-bit mask and direct strides.
        self.pcg.reset(cells);
        {
            let cls = &self.work.cls;
            let ghost = &self.work.ghost;
            let u0 = &self.work.u[0];
            let u1 = &self.work.u[1];
            let u2 = &self.work.u[2];
            let mut c = 0usize;
            for z in 0..nz {
                let z_lo = z > 0;
                let z_hi = z + 1 < nz;
                let uz = z * u_plane;
                let vz = z * v_plane;
                let wz = z * nxy;
                for y in 0..ny {
                    let y_lo = y > 0;
                    let y_hi = y + 1 < ny;
                    let urow = uz + y * nx1;
                    let vrow = vz + y * nx;
                    let wrow = wz + y * nx;
                    for x in 0..nx {
                        if cls[c] != LIQUID {
                            c += 1;
                            continue;
                        }
                        let div = (u0[urow + x + 1] - u0[urow + x]) + (u1[vrow + x + nx] - u1[vrow + x]) + (u2[wrow + x + nxy] - u2[wrow + x]);
                        let mut rhs = -div * dx;
                        let mut d = 0.0f32;
                        let mut m = 0u8;

                        // -X
                        if x > 0 {
                            let nb = c - 1;
                            match cls[nb] {
                                LIQUID => {
                                    d += 1.0;
                                    m |= 1;
                                }
                                AIR => {
                                    d += 1.0;
                                    if has_ghost {
                                        rhs += ghost[nb];
                                    }
                                }
                                _ => {}
                            }
                        } else if !closed[0] {
                            d += 1.0;
                        }
                        // +X
                        if x + 1 < nx {
                            let nb = c + 1;
                            match cls[nb] {
                                LIQUID => {
                                    d += 1.0;
                                    m |= 2;
                                }
                                AIR => {
                                    d += 1.0;
                                    if has_ghost {
                                        rhs += ghost[nb];
                                    }
                                }
                                _ => {}
                            }
                        } else if !closed[1] {
                            d += 1.0;
                        }
                        // -Y
                        if y_lo {
                            let nb = c - nx;
                            match cls[nb] {
                                LIQUID => {
                                    d += 1.0;
                                    m |= 4;
                                }
                                AIR => {
                                    d += 1.0;
                                    if has_ghost {
                                        rhs += ghost[nb];
                                    }
                                }
                                _ => {}
                            }
                        } else if !closed[2] {
                            d += 1.0;
                        }
                        // +Y
                        if y_hi {
                            let nb = c + nx;
                            match cls[nb] {
                                LIQUID => {
                                    d += 1.0;
                                    m |= 8;
                                }
                                AIR => {
                                    d += 1.0;
                                    if has_ghost {
                                        rhs += ghost[nb];
                                    }
                                }
                                _ => {}
                            }
                        } else if !closed[3] {
                            d += 1.0;
                        }
                        // -Z
                        if z_lo {
                            let nb = c - nxy;
                            match cls[nb] {
                                LIQUID => {
                                    d += 1.0;
                                    m |= 16;
                                }
                                AIR => {
                                    d += 1.0;
                                    if has_ghost {
                                        rhs += ghost[nb];
                                    }
                                }
                                _ => {}
                            }
                        } else if !closed[4] {
                            d += 1.0;
                        }
                        // +Z
                        if z_hi {
                            let nb = c + nxy;
                            match cls[nb] {
                                LIQUID => {
                                    d += 1.0;
                                    m |= 32;
                                }
                                AIR => {
                                    d += 1.0;
                                    if has_ghost {
                                        rhs += ghost[nb];
                                    }
                                }
                                _ => {}
                            }
                        } else if !closed[5] {
                            d += 1.0;
                        }

                        self.pcg.push(c, d, m, rhs);
                        c += 1;
                    }
                }
            }
        }

        self.pcg.solve_in_place(self.n, 1.0, 600, 1e-5);

        // Apply pressure gradient to faces directly without unravel or snap allocations.
        let p_sol = &self.pcg.x;
        let cls = &self.work.cls;
        let ghost = &self.work.ghost;
        for a in 0..3 {
            let fnn = face_n(self.n, a);
            let c_lo_wall = if closed[2 * a] { SOLID } else { AIR };
            let c_hi_wall = if closed[2 * a + 1] { SOLID } else { AIR };
            par_for_3d(&mut self.work.u[a], fnn, |_, x, y, z, uf| {
                let (lo_idx, hi_idx) = match a {
                    0 => (if x > 0 { Some((x - 1) + y * nx + z * nxy) } else { None }, if x < nx { Some(x + y * nx + z * nxy) } else { None }),
                    1 => (if y > 0 { Some(x + (y - 1) * nx + z * nxy) } else { None }, if y < ny { Some(x + y * nx + z * nxy) } else { None }),
                    _ => (if z > 0 { Some(x + y * nx + (z - 1) * nxy) } else { None }, if z < nz { Some(x + y * nx + z * nxy) } else { None }),
                };
                let cl = lo_idx.map_or(c_lo_wall, |ci| cls[ci]);
                let ch = hi_idx.map_or(c_hi_wall, |ci| cls[ci]);
                if cl == SOLID || ch == SOLID {
                    *uf = 0.0;
                    return;
                }
                if cl != LIQUID && ch != LIQUID {
                    return;
                }
                let pl = match lo_idx {
                    Some(ci) => {
                        if cl == LIQUID {
                            p_sol[ci]
                        } else if has_ghost {
                            ghost[ci]
                        } else {
                            0.0
                        }
                    }
                    None => 0.0,
                };
                let ph = match hi_idx {
                    Some(ci) => {
                        if ch == LIQUID {
                            p_sol[ci]
                        } else if has_ghost {
                            ghost[ci]
                        } else {
                            0.0
                        }
                    }
                    None => 0.0,
                };
                *uf -= (ph - pl) * inv_dx;
            });
        }
    }

    /// Move the particles through `u` in-place.
    fn advect(&mut self, dt: f32) {
        let n = self.n;
        let inv_dx = 1.0 / self.dx;
        let dt_inv_dx = dt * inv_dx;
        let solid = &self.solid;
        let closed = self.closed;
        let u = &self.work.u;
        let np = self.st.pos.len();
        self.work.alive.resize(np, true);
        par_for_triple(&mut self.st.pos, &mut self.st.vel, &mut self.work.alive, |_, q, v, alive| {
            *alive = true;
            let v1 = vel_at(u, n, *q);
            let travel = (v1 * dt_inv_dx).abs().max_elem();
            let k = (travel.ceil() as usize).clamp(1, 16);
            let h_inv_dx = dt_inv_dx / k as f32;
            let half_h_inv_dx = 0.5 * h_inv_dx;
            for _ in 0..k {
                let a = vel_at(u, n, *q);
                let mid = *q + a * half_h_inv_dx;
                let b = vel_at(u, n, mid);
                let target = *q + b * h_inv_dx;
                match resolve(*q, target, n, solid, closed) {
                    Some((p, hit)) => {
                        *q = p;
                        if hit[0] {
                            v.x = 0.0;
                        }
                        if hit[1] {
                            v.y = 0.0;
                        }
                        if hit[2] {
                            v.z = 0.0;
                        }
                    }
                    None => {
                        *alive = false;
                        return;
                    }
                }
            }
        });
        if self.work.alive.iter().any(|&k| !k) {
            Self::retain_slice(&mut self.st, &self.work.alive);
        }
    }

    /// Particles inside obstacles.
    fn tidy(&mut self) {
        let n = self.n;
        let [nx, ny, nz] = n;
        let nxy = nx * ny;
        let np = self.st.pos.len();
        self.work.alive.resize(np, true);
        let mut any_drop = false;
        for p in 0..np {
            let cc = cell_of(self.st.pos[p], n);
            let c = cc[0] + cc[1] * nx + cc[2] * nxy;
            if !self.solid[c] {
                self.work.alive[p] = true;
                continue;
            }
            if self.s.delete_in_obstacle {
                self.work.alive[p] = false;
                any_drop = true;
                continue;
            }
            // Out to a free neighbour cell, else delete.
            let mut done = false;
            let cand: [(bool, usize, usize, f32); 6] = [
                (cc[0] > 0, c.wrapping_sub(1), 0, cc[0] as f32 - 0.05),
                (cc[0] + 1 < nx, c + 1, 0, cc[0] as f32 + 1.05),
                (cc[1] > 0, c.wrapping_sub(nx), 1, cc[1] as f32 - 0.05),
                (cc[1] + 1 < ny, c + nx, 1, cc[1] as f32 + 1.05),
                (cc[2] > 0, c.wrapping_sub(nxy), 2, cc[2] as f32 - 0.05),
                (cc[2] + 1 < nz, c + nxy, 2, cc[2] as f32 + 1.05),
            ];
            for (ok, nb, a, x) in cand {
                if ok && !self.solid[nb] {
                    self.st.pos[p] = with(self.st.pos[p], a, x);
                    self.st.vel[p] = with(self.st.vel[p], a, 0.0);
                    done = true;
                    break;
                }
            }
            self.work.alive[p] = done;
            if !done {
                any_drop = true;
            }
        }
        if any_drop {
            Self::retain_slice(&mut self.st, &self.work.alive);
        }
    }

    /// Even out the particle density (positions only): over-packed cells
    /// push particles out, thinned-out interior cells pull them in.
    fn correct_volume(&mut self) {
        if self.st.pos.is_empty() {
            return;
        }
        let n = self.n;
        let [nx, ny, nz] = n;
        let nxy = nx * ny;
        let cells = nxy * nz;
        // Positions moved in `advect`, so rebuild bins (positions only — no vel/aff copy needed).
        self.bins.rebuild(&self.st.pos, None, None, n);
        self.fill_classes();
        density_into(&self.bins, n, self.ppa, Some(&self.work.cls), &mut self.work.rho);

        self.pcg.reset(cells);
        let closed = self.closed;
        let mut any = false;
        {
            let cls = &self.work.cls;
            let rho = &self.work.rho;
            let mut c = 0usize;
            for z in 0..nz {
                let z_lo = z > 0;
                let z_hi = z + 1 < nz;
                for y in 0..ny {
                    let y_lo = y > 0;
                    let y_hi = y + 1 < ny;
                    for x in 0..nx {
                        if cls[c] != LIQUID {
                            c += 1;
                            continue;
                        }
                        let mut d = 0.0f32;
                        let mut m = 0u8;
                        let mut surface = false;
                        // -X
                        if x > 0 {
                            match cls[c - 1] {
                                LIQUID => {
                                    d += 1.0;
                                    m |= 1;
                                }
                                AIR => {
                                    d += 1.0;
                                    surface = true;
                                }
                                _ => {}
                            }
                        } else if !closed[0] {
                            d += 1.0;
                            surface = true;
                        }
                        // +X
                        if x + 1 < nx {
                            match cls[c + 1] {
                                LIQUID => {
                                    d += 1.0;
                                    m |= 2;
                                }
                                AIR => {
                                    d += 1.0;
                                    surface = true;
                                }
                                _ => {}
                            }
                        } else if !closed[1] {
                            d += 1.0;
                            surface = true;
                        }
                        // -Y
                        if y_lo {
                            match cls[c - nx] {
                                LIQUID => {
                                    d += 1.0;
                                    m |= 4;
                                }
                                AIR => {
                                    d += 1.0;
                                    surface = true;
                                }
                                _ => {}
                            }
                        } else if !closed[2] {
                            d += 1.0;
                            surface = true;
                        }
                        // +Y
                        if y_hi {
                            match cls[c + nx] {
                                LIQUID => {
                                    d += 1.0;
                                    m |= 8;
                                }
                                AIR => {
                                    d += 1.0;
                                    surface = true;
                                }
                                _ => {}
                            }
                        } else if !closed[3] {
                            d += 1.0;
                            surface = true;
                        }
                        // -Z
                        if z_lo {
                            match cls[c - nxy] {
                                LIQUID => {
                                    d += 1.0;
                                    m |= 16;
                                }
                                AIR => {
                                    d += 1.0;
                                    surface = true;
                                }
                                _ => {}
                            }
                        } else if !closed[4] {
                            d += 1.0;
                            surface = true;
                        }
                        // +Z
                        if z_hi {
                            match cls[c + nxy] {
                                LIQUID => {
                                    d += 1.0;
                                    m |= 32;
                                }
                                AIR => {
                                    d += 1.0;
                                    surface = true;
                                }
                                _ => {}
                            }
                        } else if !closed[5] {
                            d += 1.0;
                            surface = true;
                        }

                        let rc = rho[c];
                        let mut excess = (rc - 1.02).max(0.0);
                        // Interior cells thinned out pull particles back in.
                        if !surface && rc < 0.9 {
                            excess = rc - 0.98;
                        }
                        if excess != 0.0 {
                            any = true;
                        }
                        self.pcg.push(c, d, m, 0.5 * excess);
                        c += 1;
                    }
                }
            }
        }
        if !any {
            return;
        }
        self.pcg.solve_in_place(n, 1.0, 200, 1e-4);

        // Displacement on faces (cells), -grad phi.
        let phi = &self.pcg.x;
        for a in 0..3 {
            let fnn = face_n(n, a);
            let nf = fnn[0] * fnn[1] * fnn[2];
            self.work.disp[a].resize(nf, 0.0);
            self.work.valid[a].resize(nf, false);
            let cls = &self.work.cls;
            let v = &mut self.work.disp[a];
            let ok = &mut self.work.valid[a];
            let c_lo_wall = if closed[2 * a] { SOLID } else { AIR };
            let c_hi_wall = if closed[2 * a + 1] { SOLID } else { AIR };
            let mut fi = 0usize;
            for z in 0..fnn[2] {
                for y in 0..fnn[1] {
                    for x in 0..fnn[0] {
                        let (lo_idx, hi_idx) = match a {
                            0 => (if x > 0 { Some((x - 1) + y * nx + z * nxy) } else { None }, if x < nx { Some(x + y * nx + z * nxy) } else { None }),
                            1 => (if y > 0 { Some(x + (y - 1) * nx + z * nxy) } else { None }, if y < ny { Some(x + y * nx + z * nxy) } else { None }),
                            _ => (if z > 0 { Some(x + y * nx + (z - 1) * nxy) } else { None }, if z < nz { Some(x + y * nx + z * nxy) } else { None }),
                        };
                        let cl = lo_idx.map_or(c_lo_wall, |ci| cls[ci]);
                        let ch = hi_idx.map_or(c_hi_wall, |ci| cls[ci]);
                        if cl == SOLID || ch == SOLID {
                            v[fi] = 0.0;
                            ok[fi] = true;
                        } else if cl != LIQUID && ch != LIQUID {
                            v[fi] = 0.0;
                            ok[fi] = false;
                        } else {
                            let pl = lo_idx.map_or(0.0, |ci| if cl == LIQUID { phi[ci] } else { 0.0 });
                            let ph = hi_idx.map_or(0.0, |ci| if ch == LIQUID { phi[ci] } else { 0.0 });
                            v[fi] = -(ph - pl);
                            ok[fi] = true;
                        }
                        fi += 1;
                    }
                }
            }
            extrapolate_with_scratch(&mut self.work.disp[a], &mut self.work.valid[a], fnn, 1, &mut self.work.tmp_u, &mut self.work.tmp_v);
        }

        let solid = &self.solid;
        let disp = &self.work.disp;
        let np = self.st.pos.len();
        self.work.alive.resize(np, true);
        par_for_pair(&mut self.st.pos, &mut self.work.alive, |_, q, alive| {
            *alive = true;
            let mut s = vel_at(disp, n, *q);
            let l = s.length();
            if l > 0.5 {
                s = s * (0.5 / l);
            }
            match resolve(*q, *q + s, n, solid, closed) {
                Some((p, _)) => *q = p,
                None => *alive = false,
            }
        });
        if self.work.alive.iter().any(|&k| !k) {
            Self::retain_slice(&mut self.st, &self.work.alive);
        }
    }
}

/// APIC grid-to-particle: velocity and per-axis gradients (per cell),
/// using factorized 8-corner trilinear evaluation + analytical gradient.
#[inline(always)]
fn apic_g2p_axis(grid: &[f32], fnn: [usize; 3], q: Vec3, off: Vec3) -> (f32, Vec3) {
    let [nx, ny, nz] = fnn;
    let nxy = nx * ny;
    let px = q.x - off.x;
    let py = q.y - off.y;
    let pz = q.z - off.z;
    let bx = px.floor() as isize;
    let by = py.floor() as isize;
    let bz = pz.floor() as isize;
    let fx = px - bx as f32;
    let fy = py - by as f32;
    let fz = pz - bz as f32;
    let mx = nx as isize - 1;
    let my = ny as isize - 1;
    let mz = nz as isize - 1;
    let x0 = bx.clamp(0, mx) as usize;
    let x1 = (bx + 1).clamp(0, mx) as usize;
    let y0 = by.clamp(0, my) as usize * nx;
    let y1 = (by + 1).clamp(0, my) as usize * nx;
    let z0 = bz.clamp(0, mz) as usize * nxy;
    let z1 = (bz + 1).clamp(0, mz) as usize * nxy;

    let c000 = grid[x0 + y0 + z0];
    let c100 = grid[x1 + y0 + z0];
    let c010 = grid[x0 + y1 + z0];
    let c110 = grid[x1 + y1 + z0];
    let c001 = grid[x0 + y0 + z1];
    let c101 = grid[x1 + y0 + z1];
    let c011 = grid[x0 + y1 + z1];
    let c111 = grid[x1 + y1 + z1];

    let wx0 = 1.0 - fx;
    let wy0 = 1.0 - fy;
    let wz0 = 1.0 - fz;

    let c00 = c000 * wx0 + c100 * fx;
    let c10 = c010 * wx0 + c110 * fx;
    let c01 = c001 * wx0 + c101 * fx;
    let c11 = c011 * wx0 + c111 * fx;

    let c0 = c00 * wy0 + c10 * fy;
    let c1 = c01 * wy0 + c11 * fy;

    let val = c0 * wz0 + c1 * fz;
    let gx0 = (c100 - c000) * wy0 + (c110 - c010) * fy;
    let gx1 = (c101 - c001) * wy0 + (c111 - c011) * fy;
    let gx = gx0 * wz0 + gx1 * fz;
    let gy = (c10 - c00) * wz0 + (c11 - c01) * fz;
    let gz = c1 - c0;
    (val, Vec3::new(gx, gy, gz))
}

#[inline(always)]
fn apic_g2p(u: &[Vec<f32>; 3], n: [usize; 3], q: Vec3) -> (Vec3, [Vec3; 3]) {
    let (vx, cx) = apic_g2p_axis(&u[0], [n[0] + 1, n[1], n[2]], q, face_off(0));
    let (vy, cy) = apic_g2p_axis(&u[1], [n[0], n[1] + 1, n[2]], q, face_off(1));
    let (vz, cz) = apic_g2p_axis(&u[2], [n[0], n[1], n[2] + 1], q, face_off(2));
    (Vec3::new(vx, vy, vz), [cx, cy, cz])
}

/// Where a particle moving from `from` to `to` (grid units) ends up:
/// stopped by obstacles and closed sides (and which axes were stopped), or
/// `None` when it leaves through an open side.
#[inline(always)]
fn resolve(from: Vec3, to: Vec3, n: [usize; 3], solid: &[bool], closed: [bool; 6]) -> Option<(Vec3, [bool; 3])> {
    const EPS: f32 = 1e-3;
    let mut hit = [false; 3];
    let mut t = to;
    let [nx, ny, nz] = n;
    let nxy = nx * ny;
    if t.x < 0.0 {
        if !closed[0] {
            return None;
        }
        t.x = from.x.clamp(EPS, nx as f32 - EPS);
        hit[0] = true;
    } else if t.x >= nx as f32 {
        if !closed[1] {
            return None;
        }
        t.x = from.x.clamp(EPS, nx as f32 - EPS);
        hit[0] = true;
    }
    if t.y < 0.0 {
        if !closed[2] {
            return None;
        }
        t.y = from.y.clamp(EPS, ny as f32 - EPS);
        hit[1] = true;
    } else if t.y >= ny as f32 {
        if !closed[3] {
            return None;
        }
        t.y = from.y.clamp(EPS, ny as f32 - EPS);
        hit[1] = true;
    }
    if t.z < 0.0 {
        if !closed[4] {
            return None;
        }
        t.z = from.z.clamp(EPS, nz as f32 - EPS);
        hit[2] = true;
    } else if t.z >= nz as f32 {
        if !closed[5] {
            return None;
        }
        t.z = from.z.clamp(EPS, nz as f32 - EPS);
        hit[2] = true;
    }
    if !solid[cell_idx(t, n, nxy)] {
        return Some((t, hit));
    }
    // Slide: take each axis's move only when it stays free.
    let mut c = from;
    for a in 0..3 {
        let trial = with(c, a, comp(t, a));
        if !solid[cell_idx(trial, n, nxy)] {
            c = trial;
        } else {
            hit[a] = true;
        }
    }
    Some((c, hit))
}

// ---------------------------------------------------------------------------
// Stepping

fn gravity_of(scene: &Scene, s: &FluidSettings) -> Vec3 {
    let gs = &scene.physics.gravity;
    let g = if gs.use_gravity { Vec3::from_array(gs.gravity) } else { Vec3::from_array(s.gravity) };
    g * s.effector_weights.gravity
}

fn make_solver<'a>(scene: &Scene, obj: usize, s: &'a FluidSettings, g: &Grid, st: LiquidState) -> Solver<'a> {
    Solver {
        s,
        n: g.n,
        dx: g.dx,
        solid: obstacles(scene, obj, s, g),
        closed: s.closed_borders(),
        st,
        ppa: s.particle_number.clamp(1, 5) as usize,
        bins: Bins::default(),
        pcg: PcgScratch::default(),
        work: WorkScratch::default(),
    }
}

fn finish(s: &FluidSettings, g: &Grid, st: LiquidState) -> LiquidFrame {
    let ppa = s.particle_number.clamp(1, 5) as f32;
    let pv = (g.dx / ppa).powi(3);
    let mesh = if s.use_mesh { surface(&st.pos, g, s) } else { Mesh::new() };
    let particles = s.use_flip_particles.then(|| Arc::new(st.pos.iter().map(|&q| g.min + q * g.dx).collect::<Vec<_>>()));
    LiquidFrame { res: g.n, min: g.min, dx: g.dx, mesh: Arc::new(mesh), particles, count: st.pos.len(), particle_volume: st.pos.len() as f32 * pv, state: Some(Box::new(st)) }
}

/// The domain at the start frame: Geometry flows filled in, Inflows
/// seeded.
pub fn initial(scene: &Scene, obj: usize, s: &FluidSettings) -> Option<LiquidFrame> {
    let g = domain_grid(scene, obj, s)?;
    let mut solver = make_solver(scene, obj, s, &g, LiquidState::default());
    let fl = flows(scene, obj, s, &g, true);
    solver.emit(&fl);
    solver.tidy();
    Some(finish(s, &g, solver.st))
}

/// Advance a domain one frame.
pub fn step(scene: &Scene, obj: usize, s: &FluidSettings, prev: &LiquidFrame) -> Option<LiquidFrame> {
    let st = prev.state.as_ref()?.as_ref().clone();
    let g = Grid { n: prev.res, min: prev.min, dx: prev.dx };
    let mut solver = make_solver(scene, obj, s, &g, st);
    let fl = flows(scene, obj, s, &g, false);
    let gravity = gravity_of(scene, s);
    let fields = super::field::Effectors::collect(scene, Some(obj), &s.effector_weights);
    let dt_frame = s.time_scale / scene.fps.max(1e-3);
    let steps = if s.use_adaptive_timesteps {
        let vmax = solver.st.vel.iter().fold(0.0f32, |m, v| m.max(v.abs().max_elem())) + gravity.length() * dt_frame;
        let need = (vmax * dt_frame / (s.cfl_condition.max(0.1) * g.dx)).ceil() as i32;
        {
            // Minimum and Maximum are edited separately: order them first.
            let (lo, hi) = (s.timesteps_min.max(1), s.timesteps_max.max(1));
            need.clamp(lo.min(hi), lo.max(hi)) as usize
        }
    } else {
        s.timesteps_min.max(1) as usize
    };
    let dt = dt_frame / steps as f32;
    for _ in 0..steps {
        solver.substep(dt, &fl, gravity, &fields, scene.frame_current as f32);
    }
    Some(finish(s, &g, solver.st))
}

/// The surface mesh in the domain object's space, as the Fluid modifier
/// shows it at the scene's frame (`None`: show the domain's own mesh).
pub fn modifier_mesh(scene: &Scene, obj: usize, key: &str, s: &FluidSettings) -> Option<Mesh> {
    if !s.use_mesh || scene.frame_current < s.cache_frame_start {
        return None;
    }
    let f = scene.physics.caches.frame_at(key, scene.frame_current.min(s.cache_frame_end))?;
    let super::cache::SimFrame::Liquid(lf) = &*f else { return None };
    let mut m = (*lf.mesh).clone();
    m.transform(&scene.world_matrix(obj).inverse());
    Some(m)
}

// ---------------------------------------------------------------------------
// Surface

/// The liquid surface (world space) from particle positions in grid units.
pub(super) fn surface(pos: &[Vec3], g: &Grid, s: &FluidSettings) -> Mesh {
    if pos.is_empty() {
        return Mesh::new();
    }
    let preview = s.mesh_generator == MeshGenerator::Union;
    let ms = if preview { 1 } else { s.mesh_scale.clamp(1, 4) as usize };
    let ppa = s.particle_number.clamp(1, 5) as f32;
    // Nodes at (t - 1) / ms cells: one layer outside the grid each side.
    let nn = [g.n[0] * ms + 3, g.n[1] * ms + 3, g.n[2] * ms + 3];
    let [nnx, nny, nnz] = nn;
    let nnxy = nnx * nny;
    let spacing = ms as f32 / ppa; // particle spacing in nodes
    let rho = (s.mesh_particle_radius.max(0.5).round() * spacing * s.particle_radius.max(0.1)).clamp(1.0, 7.0);
    let inv_rho = 1.0 / rho;
    let vol = spacing * spacing * spacing;
    let mut f = vec![0.0f32; nnxy * nnz];
    let r = rho.ceil() as isize;
    let span = ((2 * r + 2) as usize).min(16);
    // Closed sides mirror the liquid, so it fills up to the wall.
    let closed = s.closed_borders();
    let hi_wall = [(g.n[0] * ms + 1) as f32, (g.n[1] * ms + 1) as f32, (g.n[2] * ms + 1) as f32];
    let ms_f = ms as f32;
    let mut copies = Vec::with_capacity(8);
    let mut wx = [0.0f32; 16];
    let mut wy = [0.0f32; 16];
    let mut wz = [0.0f32; 16];
    for &q in pos {
        copies.clear();
        copies.push(q * ms_f + Vec3::splat(1.0));
        for a in 0..3 {
            for c in 0..copies.len() {
                let p = copies[c];
                let x = comp(p, a);
                if closed[2 * a] && x - 1.0 < rho {
                    copies.push(with(p, a, 2.0 - x));
                } else if closed[2 * a + 1] && hi_wall[a] - x < rho {
                    copies.push(with(p, a, 2.0 * hi_wall[a] - x));
                }
            }
        }
        for &t in &copies {
            let bx = t.x.floor() as isize;
            let by = t.y.floor() as isize;
            let bz = t.z.floor() as isize;
            let ox = bx - r;
            let oy = by - r;
            let oz = bz - r;
            let kx0 = (-ox).max(0) as usize;
            let kx1 = (nnx as isize - ox).clamp(0, span as isize) as usize;
            let ky0 = (-oy).max(0) as usize;
            let ky1 = (nny as isize - oy).clamp(0, span as isize) as usize;
            let kz0 = (-oz).max(0) as usize;
            let kz1 = (nnz as isize - oz).clamp(0, span as isize) as usize;
            if kx0 >= kx1 || ky0 >= ky1 || kz0 >= kz1 {
                continue;
            }
            for k in kx0..kx1 {
                wx[k] = (1.0 - (t.x - (ox + k as isize) as f32).abs() * inv_rho).max(0.0) * inv_rho;
            }
            for k in ky0..ky1 {
                wy[k] = (1.0 - (t.y - (oy + k as isize) as f32).abs() * inv_rho).max(0.0) * inv_rho;
            }
            for k in kz0..kz1 {
                wz[k] = (1.0 - (t.z - (oz + k as isize) as f32).abs() * inv_rho).max(0.0) * inv_rho;
            }
            for kz in kz0..kz1 {
                let wzk = wz[kz];
                if wzk == 0.0 {
                    continue;
                }
                let z_off = (oz + kz as isize) as usize * nnxy;
                let wzk_vol = wzk * vol;
                for ky in ky0..ky1 {
                    let wyk = wy[ky];
                    if wyk == 0.0 {
                        continue;
                    }
                    let wyz = wyk * wzk_vol;
                    let row = z_off + (oy + ky as isize) as usize * nnx;
                    let x_start = (ox + kx0 as isize) as usize;
                    let x_len = kx1 - kx0;
                    let dst_row = &mut f[row + x_start..row + x_start + x_len];
                    let wx_slice = &wx[kx0..kx1];
                    for (dst, &wxk) in dst_row.iter_mut().zip(wx_slice) {
                        *dst += wxk * wyz;
                    }
                }
            }
        }
    }
    if !preview {
        let mut prev = Vec::new();
        smooth(&mut f, nn, s.mesh_smoothen_pos.max(0) as usize, true, &mut prev);
        smooth(&mut f, nn, s.mesh_smoothen_neg.max(0) as usize, false, &mut prev);
    }
    // The outermost layer is outside: the surface closes.
    f[0..nnxy].fill(0.0);
    f[(nnz - 1) * nnxy..nnz * nnxy].fill(0.0);
    for z in 1..nnz - 1 {
        let zb = z * nnxy;
        f[zb..zb + nnx].fill(0.0);
        let top = zb + (nny - 1) * nnx;
        f[top..top + nnx].fill(0.0);
        for y in 1..nny - 1 {
            let row = zb + y * nnx;
            f[row] = 0.0;
            f[row + nnx - 1] = 0.0;
        }
    }
    for v in &mut f {
        *v = 0.5 - *v;
    }
    let h = g.dx / ms as f32;
    let origin = g.min - Vec3::splat(h);
    let mut m = marching_cubes(&f, nn, origin, h);
    // The liquid ends at the domain's sides.
    let top = g.min + Vec3::new(g.n[0] as f32, g.n[1] as f32, g.n[2] as f32) * g.dx;
    for p in &mut m.positions {
        *p = p.max(g.min).min(top);
    }
    for face in &mut m.faces {
        face.smooth = true;
    }
    m
}

/// Relax the field towards its neighbours' mean, only upwards (`up`) or
/// only downwards.
fn smooth(f: &mut [f32], n: [usize; 3], iters: usize, up: bool, prev: &mut Vec<f32>) {
    if iters == 0 {
        return;
    }
    let [nx, ny, nz] = n;
    let nxy = nx * ny;
    for _ in 0..iters {
        prev.clear();
        prev.extend_from_slice(f);
        let p: &[f32] = prev;
        par_for_3d(f, n, |i, x, y, z, o| {
            let mut s = 0.0f32;
            let mut k = 0u32;
            if x > 0 {
                s += p[i - 1];
                k += 1;
            }
            if x + 1 < nx {
                s += p[i + 1];
                k += 1;
            }
            if y > 0 {
                s += p[i - nx];
                k += 1;
            }
            if y + 1 < ny {
                s += p[i + nx];
                k += 1;
            }
            if z > 0 {
                s += p[i - nxy];
                k += 1;
            }
            if z + 1 < nz {
                s += p[i + nxy];
                k += 1;
            }
            if k == 0 {
                return;
            }
            let avg = s / k as f32;
            let pi = p[i];
            let v = pi + 0.5 * (avg - pi);
            *o = if up { pi.max(v) } else { pi.min(v) };
        });
    }
}

// ---------------------------------------------------------------------------
// Marching cubes

/// Corner `c` of a cube: (x, y, z) bits.
#[inline(always)]
fn corner(c: usize) -> [usize; 3] {
    [c & 1, (c >> 1) & 1, (c >> 2) & 1]
}

/// The 12 cube edges as (axis, lower corner).
fn edges() -> [(usize, usize); 12] {
    let mut out = [(0, 0); 12];
    let mut k = 0;
    for a in 0..3 {
        for c in 0..8 {
            if (c >> a) & 1 == 0 {
                out[k] = (a, c);
                k += 1;
            }
        }
    }
    out
}

fn edge_id(a: usize, b: usize) -> usize {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    let axis = (lo ^ hi).trailing_zeros() as usize;
    edges().iter().position(|&e| e == (axis, lo)).unwrap()
}

/// Per case (bit c set: corner c inside), the surface loops as edge ids,
/// counter-clockwise seen from outside. Built by walking the cube's faces:
/// on each face the crossing points are joined around the inside corners
/// (both, on a face with two opposite inside corners), so neighbouring
/// cubes agree and the surface is closed.
fn table() -> &'static Vec<Vec<Vec<u8>>> {
    static T: OnceLock<Vec<Vec<Vec<u8>>>> = OnceLock::new();
    T.get_or_init(|| {
        let pos = |c: usize| {
            let k = corner(c);
            Vec3::new(k[0] as f32, k[1] as f32, k[2] as f32)
        };
        let mid = |e: usize| {
            let (a, c) = edges()[e];
            pos(c) + with(Vec3::ZERO, a, 0.5)
        };
        let mut faces = Vec::new();
        for a in 0..3 {
            let (b, c) = ((a + 1) % 3, (a + 2) % 3);
            for side in 0..2 {
                let mk = |pb: usize, pc: usize| (side << a) | (pb << b) | (pc << c);
                let cyc = [mk(0, 0), mk(1, 0), mk(1, 1), mk(0, 1)];
                let normal = with(Vec3::ZERO, a, if side == 0 { -1.0 } else { 1.0 });
                faces.push((cyc, normal));
            }
        }
        (0..256usize)
            .map(|case| {
                let inside = |c: usize| (case >> c) & 1 == 1;
                let mut segs: Vec<(usize, usize)> = Vec::new();
                for (cyc, nf) in &faces {
                    let crossings: Vec<usize> = (0..4).filter(|&k| inside(cyc[k]) != inside(cyc[(k + 1) % 4])).collect();
                    let orient = |p: usize, q: usize, inner: Vec3| -> (usize, usize) {
                        let (pp, qq) = (mid(p), mid(q));
                        if (qq - pp).cross(*nf).dot(inner - pp) > 0.0 {
                            (p, q)
                        } else {
                            (q, p)
                        }
                    };
                    match crossings.len() {
                        2 => {
                            let e1 = edge_id(cyc[crossings[0]], cyc[(crossings[0] + 1) % 4]);
                            let e2 = edge_id(cyc[crossings[1]], cyc[(crossings[1] + 1) % 4]);
                            let ins: Vec<Vec3> = cyc.iter().filter(|&&c| inside(c)).map(|&c| pos(c)).collect();
                            let inner = ins.iter().fold(Vec3::ZERO, |s, &p| s + p) / ins.len() as f32;
                            segs.push(orient(e1, e2, inner));
                        }
                        4 => {
                            for k in 0..4 {
                                if inside(cyc[k]) {
                                    let e1 = edge_id(cyc[(k + 3) % 4], cyc[k]);
                                    let e2 = edge_id(cyc[k], cyc[(k + 1) % 4]);
                                    segs.push(orient(e1, e2, pos(cyc[k])));
                                }
                            }
                        }
                        _ => {}
                    }
                }
                let mut loops = Vec::new();
                let mut used = vec![false; segs.len()];
                for s0 in 0..segs.len() {
                    if used[s0] {
                        continue;
                    }
                    used[s0] = true;
                    let mut lp = vec![segs[s0].0 as u8];
                    let mut cur = segs[s0].1;
                    while cur != segs[s0].0 {
                        lp.push(cur as u8);
                        let Some(nx) = (0..segs.len()).find(|&k| !used[k] && segs[k].0 == cur) else { break };
                        used[nx] = true;
                        cur = segs[nx].1;
                    }
                    loops.push(lp);
                }
                loops
            })
            .collect()
    })
}

/// Triangulate the surface `phi = 0` (inside negative) of a node grid of
/// size `n` with spacing `h` from `origin`; triangles face outwards.
pub(crate) fn marching_cubes(phi: &[f32], n: [usize; 3], origin: Vec3, h: f32) -> Mesh {
    if n.iter().any(|&x| x < 2) {
        return Mesh::new();
    }
    let tab = table();
    let ed = edges();
    let [nx, ny, nz] = n;
    let nxy = nx * ny;
    let nodes = nxy * nz;
    let mut vid: [Vec<u32>; 3] = [vec![u32::MAX; nodes], vec![u32::MAX; nodes], vec![u32::MAX; nodes]];
    let mut positions = Vec::new();
    let mut faces = Vec::new();
    let coff = [0, 1, nx, nx + 1, nxy, nxy + 1, nxy + nx, nxy + nx + 1];
    let mut ids = [0u32; 12];
    for z in 0..nz - 1 {
        let kz = z * nxy;
        for y in 0..ny - 1 {
            let row = kz + y * nx;
            for x in 0..nx - 1 {
                let b = row + x;
                let mut case = 0usize;
                if phi[b] < 0.0 {
                    case |= 1;
                }
                if phi[b + 1] < 0.0 {
                    case |= 2;
                }
                if phi[b + nx] < 0.0 {
                    case |= 4;
                }
                if phi[b + nx + 1] < 0.0 {
                    case |= 8;
                }
                if phi[b + nxy] < 0.0 {
                    case |= 16;
                }
                if phi[b + nxy + 1] < 0.0 {
                    case |= 32;
                }
                if phi[b + nxy + nx] < 0.0 {
                    case |= 64;
                }
                if phi[b + nxy + nx + 1] < 0.0 {
                    case |= 128;
                }
                if case == 0 || case == 255 {
                    continue;
                }
                for lp in &tab[case] {
                    let len = lp.len();
                    for (idx_i, &e) in lp.iter().enumerate() {
                        let (a, c) = ed[e as usize];
                        let n0 = b + coff[c];
                        if vid[a][n0] == u32::MAX {
                            let n1 = b + coff[c | (1 << a)];
                            let (p0, p1) = (phi[n0], phi[n1]);
                            let t = if (p0 - p1).abs() > 1e-12 { (p0 / (p0 - p1)).clamp(0.0, 1.0) } else { 0.5 };
                            let kc = corner(c);
                            let base = Vec3::new((x + kc[0]) as f32, (y + kc[1]) as f32, (z + kc[2]) as f32);
                            let p = origin + (base + with(Vec3::ZERO, a, t)) * h;
                            vid[a][n0] = positions.len() as u32;
                            positions.push(p);
                        }
                        ids[idx_i] = vid[a][n0];
                    }
                    for k in 1..len.saturating_sub(1) {
                        let t = [ids[0], ids[k], ids[k + 1]];
                        if t[0] != t[1] && t[1] != t[2] && t[0] != t[2] {
                            faces.push(Face::new(t.to_vec()));
                        }
                    }
                }
            }
        }
    }
    let mut m = Mesh::new();
    m.positions = positions;
    m.faces = faces;
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sphere_mesh_is_closed_and_outward() {
        let n = [24, 24, 24];
        let h = 0.1;
        let c = Vec3::splat(1.15);
        let r = 0.8;
        let phi: Vec<f32> = (0..n[0] * n[1] * n[2])
            .map(|i| {
                let k = unravel(i, n);
                (Vec3::new(k[0] as f32, k[1] as f32, k[2] as f32) * h - c).length() - r
            })
            .collect();
        let m = marching_cubes(&phi, n, Vec3::ZERO, h);
        let v = mesh_volume(&m);
        let exact = 4.0 / 3.0 * std::f32::consts::PI * r * r * r;
        assert!((v - exact).abs() / exact < 0.03, "volume {v} vs {exact}");
        // Every edge used twice, in opposite directions.
        let mut count = std::collections::HashMap::new();
        for f in &m.faces {
            for (a, b) in f.edges() {
                *count.entry((a, b)).or_insert(0) += 1;
            }
        }
        for (&(a, b), &k) in &count {
            assert_eq!(k, 1, "edge used twice in one direction");
            assert_eq!(count.get(&(b, a)), Some(&1), "open edge");
        }
    }

    #[test]
    fn every_case_closes() {
        for (case, loops) in table().iter().enumerate() {
            let crossings = edges().iter().filter(|&&(a, c)| ((case >> c) & 1) != ((case >> (c | (1 << a))) & 1)).count();
            let used: usize = loops.iter().map(|l| l.len()).sum();
            assert_eq!(used, crossings, "case {case}");
        }
    }
}
