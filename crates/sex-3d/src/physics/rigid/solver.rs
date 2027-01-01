// SPDX-License-Identifier: GPL-3.0-only
//! The rigid body solver: semi-implicit Euler with substeps, variance-axis
//! sort-and-sweep broadphase, sequential impulses (Catto) with warm starting
//! and precomputed inverse inertia / effective mass Jacobians, a friction
//! cone, restitution, Baumgarte or split-impulse position correction,
//! joints as constraint rows (locks, limits, springs, motors) with a
//! breaking threshold, and sleeping.
use super::collide::{collide_ref, Contact, Obb, PolyRef, Pose};
use super::shape::{Polytope, Shape};
use crate::math::{Aabb, Mat3, Quat, Vec3};
use crate::physics::settings::{ConstraintType, RigidBodyConstraint};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// A body taking part in one step.
#[derive(Clone, Debug)]
pub struct Body {
    pub name: String,
    pub shape: Arc<Shape>,
    pub inv_mass: f32,
    pub inv_inertia: Vec3,
    pub pose: Pose,
    pub vel: Vec3,
    pub ang: Vec3,
    /// Moved by the solver.
    pub dynamic: bool,
    /// Kinematic target pose for the end of the frame (animated or passive bodies).
    pub target: Option<(Vec3, Quat)>,
    pub friction: f32,
    pub restitution: f32,
    pub lin_damp: f32,
    pub ang_damp: f32,
    pub margin: f32,
    pub deactivation: Option<(f32, f32)>,
    pub sleeping: bool,
    pub sleep_time: f32,
    /// External force (field effectors), per step.
    pub force: Vec3,
}

#[inline]
fn finite_vec3(v: Vec3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

#[inline]
fn finite_quat(q: Quat) -> bool {
    q.x.is_finite() && q.y.is_finite() && q.z.is_finite() && q.w.is_finite()
}

/// Fast symmetric `M * diag(inv) * M^T` (27 multiplies instead of 81).
#[inline]
fn inv_inertia_world(m: Mat3, inv: Vec3) -> Mat3 {
    let ix = if inv.x.is_finite() && inv.x > 0.0 { inv.x } else { 0.0 };
    let iy = if inv.y.is_finite() && inv.y > 0.0 { inv.y } else { 0.0 };
    let iz = if inv.z.is_finite() && inv.z > 0.0 { inv.z } else { 0.0 };
    let c0 = m.cols[0];
    let c1 = m.cols[1];
    let c2 = m.cols[2];
    let s0 = c0 * ix;
    let s1 = c1 * iy;
    let s2 = c2 * iz;
    Mat3::from_cols(
        s0 * c0.x + s1 * c1.x + s2 * c2.x,
        s0 * c0.y + s1 * c1.y + s2 * c2.y,
        s0 * c0.z + s1 * c1.z + s2 * c2.z,
    )
}

impl Body {
    #[inline]
    fn awake_dynamic(&self) -> bool {
        self.dynamic && !self.sleeping
    }
}

/// A joint between two bodies (or a body and the world).
#[derive(Clone, Debug)]
pub struct Joint {
    pub name: String,
    pub a: Option<usize>,
    pub b: Option<usize>,
    pub settings: RigidBodyConstraint,
    /// Anchor and frame in each body's space (world space for no body).
    pub anchor_a: Vec3,
    pub anchor_b: Vec3,
    pub frame_a: Quat,
    pub frame_b: Quat,
    pub broken: bool,
    pub impulses: Vec<f32>,
}

/// Warm-starting impulses carried between steps.
#[derive(Clone, Debug, Default)]
pub struct WarmCache {
    /// Per body pair: (local point on A, normal impulse, tangent impulses).
    pub contacts: HashMap<(usize, usize), Vec<(Vec3, f32, [f32; 2])>>,
}

/// Cache-hot 64-byte solver body state (exact single cache line).
#[derive(Clone, Copy)]
struct SolverBody {
    vel: Vec3,
    ang: Vec3,
    inv_mass: f32,
    inv_inertia: Mat3,
}

#[derive(Clone, Copy)]
struct CRow {
    a: usize,
    b: usize,
    a_dyn: bool,
    b_dyn: bool,
    ra: Vec3,
    rb: Vec3,
    n: Vec3,
    t0: Vec3,
    t1: Vec3,
    ra_x_n: Vec3,
    rb_x_n: Vec3,
    ia_n: Vec3,
    ib_n: Vec3,
    ia_t0: Vec3,
    ib_t0: Vec3,
    ia_t1: Vec3,
    ib_t1: Vec3,
    mn: f32,
    mt0: f32,
    mt1: f32,
    target: f32,
    push: f32,
    mu: f32,
    jn: f32,
    jt0: f32,
    jt1: f32,
    jp: f32,
    local_a: Vec3,
}

#[derive(Clone, Copy)]
struct JRow {
    joint: usize,
    slot: usize,
    a: Option<usize>,
    b: Option<usize>,
    a_dyn: bool,
    b_dyn: bool,
    la: Vec3,
    aa: Vec3,
    lb: Vec3,
    ab: Vec3,
    iia_aa: Vec3,
    iib_ab: Vec3,
    m: f32,
    bias: f32,
    gamma: f32,
    lo: f32,
    hi: f32,
}

const FLAG_AWAKE_DYNAMIC: u32 = 1;

/// Packed 32-byte broadphase sweep entry for sequential cache traversal.
#[derive(Clone, Copy)]
struct SweepEntry {
    min_a: f32,
    max_a: f32,
    min_b: f32,
    max_b: f32,
    min_c: f32,
    max_c: f32,
    idx: u32,
    flags: u32,
}

/// Flat contiguous arena storing world-space polytopes ONLY for bodies
/// participating in at least one broadphase overlap pair.
struct PolyArena {
    v: Vec<Vec3>,
    n: Vec<Vec3>,
    d: Vec<f32>,
    spans: Vec<PolySpan>,
    body_to_span: Vec<u32>,
}

#[derive(Clone, Copy)]
struct PolySpan {
    v_start: u32,
    v_len: u32,
    f_start: u32,
    f_len: u32,
    c: Vec3,
    obb: Option<Obb>,
}

impl PolyArena {
    fn build(bodies: &[Body], pairs: &[(usize, usize)]) -> PolyArena {
        let n = bodies.len();
        let mut body_to_span = vec![u32::MAX; n];
        let mut total_v = 0usize;
        let mut total_f = 0usize;
        let mut count = 0usize;
        for &(a, b) in pairs {
            for idx in [a, b] {
                if body_to_span[idx] == u32::MAX {
                    if let Shape::Poly(p) = &*bodies[idx].shape {
                        body_to_span[idx] = count as u32;
                        count += 1;
                        total_v += p.verts.len();
                        total_f += p.faces.len();
                    }
                }
            }
        }
        let mut v = Vec::with_capacity(total_v);
        let mut nrm = Vec::with_capacity(total_f);
        let mut d = Vec::with_capacity(total_f);
        let mut spans = vec![PolySpan { v_start: 0, v_len: 0, f_start: 0, f_len: 0, c: Vec3::ZERO, obb: None }; count];
        for (idx, &slot) in body_to_span.iter().enumerate() {
            if slot == u32::MAX {
                continue;
            }
            let Shape::Poly(p) = &*bodies[idx].shape else { continue };
            let pose = &bodies[idx].pose;
            let v_start = v.len();
            for &pt in &p.verts {
                v.push(pose.point(pt));
            }
            let f_start = nrm.len();
            for f in &p.faces {
                let nn = pose.vector(f.normal);
                let dd = f.verts.first().map_or(0.0, |&vi| nn.dot(v[v_start + vi]));
                nrm.push(nn);
                d.push(dd);
            }
            let f_end = nrm.len();
            let obb = Obb::from_poly(p.verts.len(), &nrm[f_start..f_end], &d[f_start..f_end], p.edges.len(), false);
            spans[slot as usize] = PolySpan {
                v_start: v_start as u32,
                v_len: p.verts.len() as u32,
                f_start: f_start as u32,
                f_len: p.faces.len() as u32,
                c: pose.point(p.center),
                obb,
            };
        }
        PolyArena { v, n: nrm, d, spans, body_to_span }
    }

    #[inline]
    fn get<'a>(&'a self, body_idx: usize, shape: &'a Shape) -> Option<PolyRef<'a>> {
        let slot = self.body_to_span[body_idx];
        if slot == u32::MAX {
            return None;
        }
        let Shape::Poly(p) = shape else { return None };
        let sp = self.spans[slot as usize];
        let vs = sp.v_start as usize;
        let ve = vs + sp.v_len as usize;
        let fs = sp.f_start as usize;
        let fe = fs + sp.f_len as usize;
        Some(PolyRef {
            v: &self.v[vs..ve],
            n: &self.n[fs..fe],
            d: &self.d[fs..fe],
            faces: &p.faces,
            edges: &p.edges,
            c: sp.c,
            flat: false,
            obb: sp.obb,
        })
    }
}

pub struct World {
    pub bodies: Vec<Body>,
    pub joints: Vec<Joint>,
    pub gravity: Vec3,
    pub iterations: u32,
    pub split_impulse: bool,
    pub no_collide: HashSet<(usize, usize)>,
    pub warm: WarmCache,
}

const SLOP: f32 = 0.005;
const BAUMGARTE: f32 = 0.2;
const BOUNCE_THRESHOLD: f32 = 0.2;
const SLEEP_DELAY: f32 = 2.0;

#[inline]
fn tangents(n: Vec3) -> [Vec3; 2] {
    let t1 = n.any_orthonormal();
    [t1, n.cross(t1)]
}

#[inline]
fn quat_integrate(q: Quat, w: Vec3, dt: f32) -> Quat {
    let wq = Quat { x: w.x, y: w.y, z: w.z, w: 0.0 };
    let dq = wq * q;
    let out = Quat {
        x: q.x + 0.5 * dt * dq.x,
        y: q.y + 0.5 * dt * dq.y,
        z: q.z + 0.5 * dt * dq.z,
        w: q.w + 0.5 * dt * dq.w,
    }
    .normalize();
    if finite_quat(out) { out } else { Quat::IDENTITY }
}

/// Small rotation vector taking `a` to `b` (both unit quaternions).
#[inline]
fn rot_error(a: Quat, b: Quat) -> Vec3 {
    let mut q = b * a.conjugate();
    if q.w < 0.0 {
        q = Quat { x: -q.x, y: -q.y, z: -q.z, w: -q.w };
    }
    let v = Vec3::new(q.x, q.y, q.z);
    let s = v.length();
    if !s.is_finite() || !q.w.is_finite() {
        return Vec3::ZERO;
    }
    if s < 1e-9 {
        return v * 2.0;
    }
    v * (2.0 * s.atan2(q.w) / s)
}

/// Fast Arvo OBB -> AABB computation without transforming 8 corners.
#[inline]
fn body_aabb(b: &Body, dt: f32) -> Option<Aabb> {
    if !finite_vec3(b.pose.pos) {
        return None;
    }
    let (wc, we) = match &*b.shape {
        Shape::Sphere(r) => {
            if !r.is_finite() || *r < 0.0 {
                return None;
            }
            (b.pose.pos, Vec3::splat(*r))
        }
        Shape::Capsule(r, h) => {
            if !r.is_finite() || !h.is_finite() || *r < 0.0 {
                return None;
            }
            let e = b.pose.m.cols[2].abs() * h.max(0.0) + Vec3::splat(*r);
            (b.pose.pos, e)
        }
        Shape::Poly(p) => poly_aabb(p, &b.pose)?,
        Shape::Mesh(m) => {
            let lb = m.bounds();
            if lb.is_empty() {
                return None;
            }
            let c = lb.center();
            let e = lb.size() * 0.5;
            let wc = b.pose.point(c);
            let we = b.pose.m.cols[0].abs() * e.x + b.pose.m.cols[1].abs() * e.y + b.pose.m.cols[2].abs() * e.z;
            (wc, we)
        }
    };
    let margin = if b.margin.is_finite() { b.margin.max(0.0) } else { 0.0 };
    let vel = if finite_vec3(b.vel) { b.vel.abs() } else { Vec3::ZERO };
    let grow = Vec3::splat(margin + 0.02) + vel * dt;
    let out = Aabb { min: wc - we - grow, max: wc + we + grow };
    if finite_vec3(out.min) && finite_vec3(out.max) { Some(out) } else { None }
}

#[inline]
fn poly_aabb(p: &Polytope, pose: &Pose) -> Option<(Vec3, Vec3)> {
    let lb = p.bounds();
    if lb.is_empty() {
        return None;
    }
    let c = lb.center();
    let e = lb.size() * 0.5;
    let wc = pose.point(c);
    let we = pose.m.cols[0].abs() * e.x + pose.m.cols[1].abs() * e.y + pose.m.cols[2].abs() * e.z;
    Some((wc, we))
}

impl World {
    /// Variance-selected sort-and-sweep broadphase with packed 32-byte entries.
    fn pairs(&self, dt: f32) -> Vec<(usize, usize)> {
        let n = self.bodies.len();
        if n < 2 {
            return Vec::new();
        }
        let mut boxes = Vec::with_capacity(n);
        let mut sum = Vec3::ZERO;
        let mut sum_sq = Vec3::ZERO;
        for (i, b) in self.bodies.iter().enumerate() {
            if let Some(aabb) = body_aabb(b, dt) {
                let c = aabb.center();
                sum += c;
                sum_sq += c.mul_elem(c);
                let flags = if b.awake_dynamic() { FLAG_AWAKE_DYNAMIC } else { 0 };
                boxes.push((aabb, i as u32, flags));
            }
        }
        let valid = boxes.len();
        if valid < 2 {
            return Vec::new();
        }
        let inv_n = 1.0 / valid as f32;
        let mean = sum * inv_n;
        let var = sum_sq * inv_n - mean.mul_elem(mean);
        let (ax0, ax1, ax2) = if !finite_vec3(var) || (var.x >= var.y && var.x >= var.z) {
            (0usize, 1usize, 2usize)
        } else if var.y >= var.z {
            (1usize, 0usize, 2usize)
        } else {
            (2usize, 0usize, 1usize)
        };
        let mut entries: Vec<SweepEntry> = boxes
            .iter()
            .map(|&(aabb, idx, flags)| SweepEntry {
                min_a: aabb.min[ax0],
                max_a: aabb.max[ax0],
                min_b: aabb.min[ax1],
                max_b: aabb.max[ax1],
                min_c: aabb.min[ax2],
                max_c: aabb.max[ax2],
                idx,
                flags,
            })
            .collect();
        entries.sort_unstable_by(|a, b| a.min_a.total_cmp(&b.min_a));

        let mut out = Vec::new();
        let has_no_collide = !self.no_collide.is_empty();
        for k in 0..entries.len() {
            let ei = entries[k];
            let max_a = ei.max_a;
            let min_b = ei.min_b;
            let max_b = ei.max_b;
            let min_c = ei.min_c;
            let max_c = ei.max_c;
            let fi = ei.flags;
            let i = ei.idx as usize;
            for ej in &entries[k + 1..] {
                if ej.min_a > max_a {
                    break;
                }
                if ((fi | ej.flags) & FLAG_AWAKE_DYNAMIC) == 0 {
                    continue;
                }
                if ej.min_b > max_b || ej.max_b < min_b || ej.min_c > max_c || ej.max_c < min_c {
                    continue;
                }
                let j = ej.idx as usize;
                let (a, b) = if i < j { (i, j) } else { (j, i) };
                if has_no_collide && self.no_collide.contains(&(a, b)) {
                    continue;
                }
                out.push((a, b));
            }
        }
        out.sort_unstable();
        out
    }

    /// One substep of `dt` seconds; `alpha` is how far through the frame the
    /// substep ends (for kinematic targets).
    pub fn step(&mut self, dt: f32, alpha: f32, start: &[(Vec3, Quat)]) {
        if !dt.is_finite() || dt <= 0.0 || self.bodies.is_empty() {
            return;
        }
        let n = self.bodies.len();
        let inv_dt = 1.0 / dt;
        let gravity = if finite_vec3(self.gravity) { self.gravity } else { Vec3::ZERO };
        let alpha = if alpha.is_finite() { alpha } else { 1.0 };

        // Kinematic bodies move towards their targets; sanitize dynamic state.
        for (i, b) in self.bodies.iter_mut().enumerate() {
            if !finite_vec3(b.pose.pos) || !finite_quat(b.pose.rot) {
                let pos = if finite_vec3(b.pose.pos) { b.pose.pos } else { Vec3::ZERO };
                let rot = if finite_quat(b.pose.rot) { b.pose.rot.normalize() } else { Quat::IDENTITY };
                b.pose = Pose::new(pos, rot);
            }
            if !finite_vec3(b.vel) {
                b.vel = Vec3::ZERO;
            }
            if !finite_vec3(b.ang) {
                b.ang = Vec3::ZERO;
            }
            if b.dynamic {
                continue;
            }
            if let (Some((tp, tq)), Some(&(sp, sq))) = (b.target, start.get(i)) {
                if finite_vec3(tp) && finite_quat(tq) && finite_vec3(sp) && finite_quat(sq) {
                    let p = sp.lerp(tp, alpha);
                    let q = sq.slerp(tq, alpha).normalize();
                    b.vel = (p - b.pose.pos) * inv_dt;
                    b.ang = rot_error(b.pose.rot, q) * inv_dt;
                    b.pose = Pose::new(p, q);
                } else {
                    b.vel = Vec3::ZERO;
                    b.ang = Vec3::ZERO;
                }
            } else {
                b.vel = Vec3::ZERO;
                b.ang = Vec3::ZERO;
            }
        }

        // Forces & damping.
        for b in self.bodies.iter_mut() {
            if !b.awake_dynamic() {
                continue;
            }
            let im = if b.inv_mass.is_finite() && b.inv_mass > 0.0 { b.inv_mass } else { 0.0 };
            let force = if finite_vec3(b.force) { b.force } else { Vec3::ZERO };
            b.vel += (gravity + force * im) * dt;
            if b.lin_damp > 0.0 && b.lin_damp.is_finite() {
                b.vel *= (1.0 - b.lin_damp).clamp(0.0, 1.0).powf(dt);
            }
            if b.ang_damp > 0.0 && b.ang_damp.is_finite() {
                b.ang *= (1.0 - b.ang_damp).clamp(0.0, 1.0).powf(dt);
            }
        }

        // Precompute cache-hot solver body states (inverse inertia world computed ONCE).
        let mut s_bodies: Vec<SolverBody> = self
            .bodies
            .iter()
            .map(|b| {
                if b.awake_dynamic() {
                    let im = if b.inv_mass.is_finite() && b.inv_mass > 0.0 { b.inv_mass } else { 0.0 };
                    SolverBody { vel: b.vel, ang: b.ang, inv_mass: im, inv_inertia: inv_inertia_world(b.pose.m, b.inv_inertia) }
                } else {
                    SolverBody { vel: b.vel, ang: b.ang, inv_mass: 0.0, inv_inertia: Mat3::ZERO }
                }
            })
            .collect();

        // Broadphase & narrowphase contacts.
        let pairs = self.pairs(dt);
        let mut rows: Vec<CRow> = Vec::with_capacity(pairs.len() * 2);
        let mut pair_runs: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(pairs.len());
        if !pairs.is_empty() {
            let arena = PolyArena::build(&self.bodies, &pairs);
            let mut cs: Vec<Contact> = Vec::with_capacity(8);
            let mut tri_scratch: Vec<usize> = Vec::new();
            let has_warm = !self.warm.contacts.is_empty();
            let baumgarte_inv_dt = BAUMGARTE * inv_dt;

            for &(a, b) in &pairs {
                cs.clear();
                {
                    let (ba, bb) = (&self.bodies[a], &self.bodies[b]);
                    let margin = (if ba.margin.is_finite() { ba.margin } else { 0.0 }) + (if bb.margin.is_finite() { bb.margin } else { 0.0 }) + 0.01;
                    collide_ref(&ba.shape, &ba.pose, arena.get(a, &ba.shape), &bb.shape, &bb.pose, arena.get(b, &bb.shape), margin, &mut cs, &mut tri_scratch);
                }
                if cs.is_empty() {
                    continue;
                }
                // Wake sleepers touched by moving bodies.
                let speed = |x: &Body| x.vel.length() + x.ang.length();
                if self.bodies[a].sleeping && !self.bodies[b].sleeping && speed(&self.bodies[b]) > 0.05 {
                    let ba = &mut self.bodies[a];
                    ba.sleeping = false;
                    ba.sleep_time = 0.0;
                    if ba.dynamic {
                        let im = if ba.inv_mass.is_finite() && ba.inv_mass > 0.0 { ba.inv_mass } else { 0.0 };
                        s_bodies[a].inv_mass = im;
                        s_bodies[a].inv_inertia = inv_inertia_world(ba.pose.m, ba.inv_inertia);
                    }
                }
                if self.bodies[b].sleeping && !self.bodies[a].sleeping && speed(&self.bodies[a]) > 0.05 {
                    let bb = &mut self.bodies[b];
                    bb.sleeping = false;
                    bb.sleep_time = 0.0;
                    if bb.dynamic {
                        let im = if bb.inv_mass.is_finite() && bb.inv_mass > 0.0 { bb.inv_mass } else { 0.0 };
                        s_bodies[b].inv_mass = im;
                        s_bodies[b].inv_inertia = inv_inertia_world(bb.pose.m, bb.inv_inertia);
                    }
                }

                let (ba, bb) = (&self.bodies[a], &self.bodies[b]);
                let (sa, sb) = (s_bodies[a], s_bodies[b]);
                let old = if has_warm { self.warm.contacts.get(&(a, b)) } else { None };
                let mu = (ba.friction * bb.friction).max(0.0);
                let mu = if mu.is_finite() { mu } else { 0.0 };
                let e = (ba.restitution * bb.restitution).clamp(0.0, 1.0);
                let e = if e.is_finite() { e } else { 0.0 };
                let ima_imb = sa.inv_mass + sb.inv_mass;
                let row_start = rows.len();

                for c in &cs {
                    if !finite_vec3(c.p) || !finite_vec3(c.n) || !c.depth.is_finite() {
                        continue;
                    }
                    let ra = c.p - ba.pose.pos;
                    let rb = c.p - bb.pose.pos;
                    let [t0, t1] = tangents(c.n);

                    let ra_x_n = ra.cross(c.n);
                    let rb_x_n = rb.cross(c.n);
                    let ia_n = sa.inv_inertia.mul_vec(ra_x_n);
                    let ib_n = sb.inv_inertia.mul_vec(rb_x_n);
                    let kn = ima_imb + ra_x_n.dot(ia_n) + rb_x_n.dot(ib_n);

                    let ra_x_t0 = ra.cross(t0);
                    let rb_x_t0 = rb.cross(t0);
                    let ia_t0 = sa.inv_inertia.mul_vec(ra_x_t0);
                    let ib_t0 = sb.inv_inertia.mul_vec(rb_x_t0);
                    let kt0 = ima_imb + ra_x_t0.dot(ia_t0) + rb_x_t0.dot(ib_t0);

                    let ra_x_t1 = ra.cross(t1);
                    let rb_x_t1 = rb.cross(t1);
                    let ia_t1 = sa.inv_inertia.mul_vec(ra_x_t1);
                    let ib_t1 = sb.inv_inertia.mul_vec(rb_x_t1);
                    let kt1 = ima_imb + ra_x_t1.dot(ia_t1) + rb_x_t1.dot(ib_t1);

                    let vn = (sb.vel - sa.vel).dot(c.n) + sb.ang.dot(rb_x_n) - sa.ang.dot(ra_x_n);
                    let push = baumgarte_inv_dt * (c.depth - SLOP).max(0.0);
                    let bounce = if vn < -BOUNCE_THRESHOLD { -e * vn } else { 0.0 };
                    let target = if self.split_impulse { bounce } else { bounce.max(push) };
                    let local_a = ba.pose.inv_point(c.p);
                    let mut jn = 0.0;
                    let mut jt = [0.0; 2];
                    if let Some(old) = old {
                        let mut best_d2 = 0.05 * 0.05;
                        for o in old {
                            let d2 = (o.0 - local_a).length_squared();
                            if d2 < best_d2 {
                                best_d2 = d2;
                                jn = o.1;
                                jt = o.2;
                            }
                        }
                    }
                    rows.push(CRow {
                        a,
                        b,
                        a_dyn: ba.awake_dynamic(),
                        b_dyn: bb.awake_dynamic(),
                        ra,
                        rb,
                        n: c.n,
                        t0,
                        t1,
                        ra_x_n,
                        rb_x_n,
                        ia_n,
                        ib_n,
                        ia_t0,
                        ib_t0,
                        ia_t1,
                        ib_t1,
                        mn: if kn > 0.0 { 1.0 / kn } else { 0.0 },
                        mt0: if kt0 > 0.0 { 1.0 / kt0 } else { 0.0 },
                        mt1: if kt1 > 0.0 { 1.0 / kt1 } else { 0.0 },
                        target,
                        push,
                        mu,
                        jn: jn * 0.9,
                        jt0: jt[0] * 0.9,
                        jt1: jt[1] * 0.9,
                        jp: 0.0,
                        local_a,
                    });
                }
                if rows.len() > row_start {
                    pair_runs.push((a, b, row_start, rows.len()));
                }
            }
        }

        // Joint rows.
        let jrows = self.joint_rows(dt, &s_bodies);
        for j in self.joints.iter_mut() {
            if j.impulses.len() < 14 {
                j.impulses.resize(14, 0.0);
            }
        }

        // Warm start contacts.
        for r in &rows {
            let p = r.n * r.jn + r.t0 * r.jt0 + r.t1 * r.jt1;
            if r.a_dyn {
                let sb = &mut s_bodies[r.a];
                sb.vel -= p * sb.inv_mass;
                sb.ang -= r.ia_n * r.jn + r.ia_t0 * r.jt0 + r.ia_t1 * r.jt1;
            }
            if r.b_dyn {
                let sb = &mut s_bodies[r.b];
                sb.vel += p * sb.inv_mass;
                sb.ang += r.ib_n * r.jn + r.ib_t0 * r.jt0 + r.ib_t1 * r.jt1;
            }
        }
        // Warm start joints.
        for r in &jrows {
            let j = self.joints[r.joint].impulses.get(r.slot).copied().unwrap_or(0.0);
            if j != 0.0 {
                apply_jrow(&mut s_bodies, r, j);
            }
        }

        // Sequential impulse iterations (zero matrix multiplies in inner loop).
        let iters = self.iterations.max(1);
        for _ in 0..iters {
            for r in &jrows {
                let mut jv = 0.0;
                if let Some(a) = r.a {
                    let sb = &s_bodies[a];
                    jv += r.la.dot(sb.vel) + r.aa.dot(sb.ang);
                }
                if let Some(bi) = r.b {
                    let sb = &s_bodies[bi];
                    jv += r.lb.dot(sb.vel) + r.ab.dot(sb.ang);
                }
                let acc = self.joints[r.joint].impulses[r.slot];
                let mut l = -r.m * (jv + r.bias + r.gamma * acc);
                let new = (acc + l).clamp(r.lo, r.hi);
                l = new - acc;
                self.joints[r.joint].impulses[r.slot] = new;
                apply_jrow(&mut s_bodies, r, l);
            }
            for r in rows.iter_mut() {
                let ba = s_bodies[r.a];
                let bb = s_bodies[r.b];
                let mut va = ba.vel;
                let mut wa = ba.ang;
                let mut vb = bb.vel;
                let mut wb = bb.ang;
                let ima = ba.inv_mass;
                let imb = bb.inv_mass;

                // Friction (cone).
                let rel = vb + wb.cross(r.rb) - va - wa.cross(r.ra);
                let lim = r.mu * r.jn;
                let vt0 = rel.dot(r.t0);
                let vt1 = rel.dot(r.t1);
                let mut nt0 = r.jt0 - r.mt0 * vt0;
                let mut nt1 = r.jt1 - r.mt1 * vt1;
                let len_sq = nt0 * nt0 + nt1 * nt1;
                if len_sq > lim * lim && len_sq > 0.0 {
                    let s = lim / len_sq.sqrt();
                    nt0 *= s;
                    nt1 *= s;
                }
                let d0 = nt0 - r.jt0;
                let d1 = nt1 - r.jt1;
                r.jt0 = nt0;
                r.jt1 = nt1;
                let pt = r.t0 * d0 + r.t1 * d1;
                if r.a_dyn {
                    va -= pt * ima;
                    wa -= r.ia_t0 * d0 + r.ia_t1 * d1;
                }
                if r.b_dyn {
                    vb += pt * imb;
                    wb += r.ib_t0 * d0 + r.ib_t1 * d1;
                }

                // Normal.
                let vn = (vb - va).dot(r.n) + wb.dot(r.rb_x_n) - wa.dot(r.ra_x_n);
                let new_jn = (r.jn + r.mn * (r.target - vn)).max(0.0);
                let dl = new_jn - r.jn;
                r.jn = new_jn;
                if r.a_dyn {
                    va -= r.n * (ima * dl);
                    wa -= r.ia_n * dl;
                    s_bodies[r.a].vel = va;
                    s_bodies[r.a].ang = wa;
                }
                if r.b_dyn {
                    vb += r.n * (imb * dl);
                    wb += r.ib_n * dl;
                    s_bodies[r.b].vel = vb;
                    s_bodies[r.b].ang = wb;
                }
            }
        }

        // Joint breaking.
        if !jrows.is_empty() {
            let mut broke = vec![0.0f32; self.joints.len()];
            for r in &jrows {
                broke[r.joint] += self.joints[r.joint].impulses[r.slot].abs();
            }
            for (j, &imp) in self.joints.iter_mut().zip(&broke) {
                if j.settings.use_breaking && imp > j.settings.breaking_threshold {
                    j.broken = true;
                }
            }
        }

        // Split impulse: position correction with pseudo velocities (only allocate if needed).
        let mut pseudo: Vec<(Vec3, Vec3)> = Vec::new();
        if self.split_impulse && !rows.is_empty() {
            pseudo.resize(n, (Vec3::ZERO, Vec3::ZERO));
            for _ in 0..iters {
                for r in rows.iter_mut() {
                    let pa = pseudo[r.a];
                    let pb = pseudo[r.b];
                    let vn = (pb.0 - pa.0).dot(r.n) + pb.1.dot(r.rb_x_n) - pa.1.dot(r.ra_x_n);
                    let new = (r.jp + r.mn * (r.push - vn)).max(0.0);
                    let dl = new - r.jp;
                    r.jp = new;
                    if r.a_dyn {
                        let ima = s_bodies[r.a].inv_mass;
                        pseudo[r.a].0 -= r.n * (ima * dl);
                        pseudo[r.a].1 -= r.ia_n * dl;
                    }
                    if r.b_dyn {
                        let imb = s_bodies[r.b].inv_mass;
                        pseudo[r.b].0 += r.n * (imb * dl);
                        pseudo[r.b].1 += r.ib_n * dl;
                    }
                }
            }
        }

        // Write back solved velocities and integrate poses.
        let has_pseudo = !pseudo.is_empty();
        for (i, b) in self.bodies.iter_mut().enumerate() {
            if !b.awake_dynamic() {
                continue;
            }
            let sb = s_bodies[i];
            b.vel = if finite_vec3(sb.vel) { sb.vel } else { Vec3::ZERO };
            b.ang = if finite_vec3(sb.ang) { sb.ang } else { Vec3::ZERO };
            let (pv, pw) = if has_pseudo { pseudo[i] } else { (Vec3::ZERO, Vec3::ZERO) };
            let v = b.vel + if finite_vec3(pv) { pv } else { Vec3::ZERO };
            let w = b.ang + if finite_vec3(pw) { pw } else { Vec3::ZERO };
            b.pose = Pose::new(b.pose.pos + v * dt, quat_integrate(b.pose.rot, w, dt));
            // Sleeping.
            if let Some((lin, ang)) = b.deactivation {
                if lin > 0.0 && ang > 0.0 && b.vel.length_squared() < lin * lin && b.ang.length_squared() < ang * ang {
                    b.sleep_time += dt;
                    if b.sleep_time > SLEEP_DELAY {
                        b.sleeping = true;
                        b.vel = Vec3::ZERO;
                        b.ang = Vec3::ZERO;
                    }
                } else {
                    b.sleep_time = 0.0;
                }
            }
        }

        // Update warm cache in place, reusing existing HashMap & per-pair Vec allocations.
        if pair_runs.is_empty() {
            self.warm.contacts.clear();
        } else {
            self.warm.contacts.retain(|k, _| pair_runs.binary_search_by_key(k, |&(a, b, _, _)| (a, b)).is_ok());
            for (a, b, start_idx, end_idx) in pair_runs {
                let entry = self.warm.contacts.entry((a, b)).or_insert_with(|| Vec::with_capacity(end_idx - start_idx));
                entry.clear();
                for r in &rows[start_idx..end_idx] {
                    entry.push((r.local_a, r.jn, [r.jt0, r.jt1]));
                }
            }
        }
    }

    fn joint_pose(&self, i: Option<usize>, anchor: Vec3, frame: Quat) -> (Vec3, Quat, Vec3) {
        match i {
            Some(i) => {
                let b = &self.bodies[i];
                let p = b.pose.point(anchor);
                (p, (b.pose.rot * frame).normalize(), p - b.pose.pos)
            }
            None => (anchor, frame, Vec3::ZERO),
        }
    }

    fn joint_rows(&mut self, dt: f32, s_bodies: &[SolverBody]) -> Vec<JRow> {
        if self.joints.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(self.joints.len() * 6);
        let mut active_masks = vec![0u16; self.joints.len()];
        let baumgarte_inv_dt = BAUMGARTE / dt;

        let nb = self.bodies.len();
        for ji in 0..self.joints.len() {
            let j = &self.joints[ji];
            if j.broken || !j.settings.enabled || j.a.is_some_and(|i| i >= nb) || j.b.is_some_and(|i| i >= nb) {
                continue;
            }
            let woke = |w: &World, i: Option<usize>| i.is_some_and(|i| w.bodies[i].awake_dynamic());
            if !woke(self, j.a) && !woke(self, j.b) {
                continue;
            }
            let (pa, qa, ra) = self.joint_pose(j.a, j.anchor_a, j.frame_a);
            let (pb, qb, rb) = self.joint_pose(j.b, j.anchor_b, j.frame_b);
            let axes = [qa.rotate(Vec3::X), qa.rotate(Vec3::Y), qa.rotate(Vec3::Z)];
            let s = &j.settings;
            let ang_err = rot_error(qa, qb);
            let qrel = (qa.conjugate() * qb).normalize();
            let twist = |k: usize| {
                let c = [qrel.x, qrel.y, qrel.z][k];
                let mut a = 2.0 * c.atan2(qrel.w);
                if a > std::f32::consts::PI {
                    a -= std::f32::consts::TAU;
                } else if a < -std::f32::consts::PI {
                    a += std::f32::consts::TAU;
                }
                a
            };
            // (axis index 0..6, mode) where mode: 0 lock, 1 limit, 2 free.
            let kinds: [u8; 6] = match s.kind {
                ConstraintType::Fixed => [0; 6],
                ConstraintType::Point => [0, 0, 0, 2, 2, 2],
                ConstraintType::Hinge => [0, 0, 0, 0, 0, if s.axes[5].use_limit { 1 } else { 2 }],
                ConstraintType::Slider => [if s.axes[0].use_limit { 1 } else { 2 }, 0, 0, 0, 0, 0],
                ConstraintType::Piston => [if s.axes[0].use_limit { 1 } else { 2 }, 0, 0, if s.axes[3].use_limit { 1 } else { 2 }, 0, 0],
                ConstraintType::Generic | ConstraintType::GenericSpring => {
                    let mut k = [2u8; 6];
                    for (i, a) in s.axes.iter().enumerate() {
                        if a.use_limit {
                            k[i] = if (a.upper - a.lower).abs() < 1e-6 { 0 } else { 1 };
                        }
                    }
                    k
                }
                ConstraintType::Motor => [2; 6],
            };
            let a_dyn = woke(self, j.a);
            let b_dyn = woke(self, j.b);
            let (ima, iia) = j.a.map_or((0.0, Mat3::ZERO), |i| (s_bodies[i].inv_mass, s_bodies[i].inv_inertia));
            let (imb, iib) = j.b.map_or((0.0, Mat3::ZERO), |i| (s_bodies[i].inv_mass, s_bodies[i].inv_inertia));
            let mut push = |slot: usize, la: Vec3, aa: Vec3, lb: Vec3, ab: Vec3, c: f32, lo: f32, hi: f32, soft: Option<(f32, f32)>, vel_bias: Option<f32>| {
                let iia_aa = iia.mul_vec(aa);
                let iib_ab = iib.mul_vec(ab);
                let k = la.dot(la) * ima + aa.dot(iia_aa) + lb.dot(lb) * imb + ab.dot(iib_ab);
                if k <= 0.0 || !k.is_finite() {
                    return;
                }
                let (bias, gamma) = match (soft, vel_bias) {
                    (_, Some(v)) => (v, 0.0),
                    (Some((ks, cs)), None) => {
                        let den = cs + dt * ks;
                        if den <= 0.0 {
                            (0.0, 0.0)
                        } else {
                            let g = 1.0 / (dt * den);
                            (dt * ks * g * c, g)
                        }
                    }
                    (None, None) => (baumgarte_inv_dt * c, 0.0),
                };
                active_masks[ji] |= 1u16 << slot;
                out.push(JRow { joint: ji, slot, a: j.a, b: j.b, a_dyn, b_dyn, la, aa, lb, ab, iia_aa, iib_ab, m: 1.0 / (k + gamma), bias, gamma, lo, hi });
            };
            let d = pb - pa;
            for k in 0..3 {
                let ax = axes[k];
                let c = ax.dot(d);
                let (la, aa, lb, ab) = (-ax, -ra.cross(ax), ax, rb.cross(ax));
                let sl = 2 * k;
                match kinds[k] {
                    0 => push(sl, la, aa, lb, ab, c, f32::NEG_INFINITY, f32::INFINITY, None, None),
                    1 => {
                        let lim = s.axes[k];
                        if c < lim.lower {
                            push(sl, la, aa, lb, ab, c - lim.lower, 0.0, f32::INFINITY, None, None);
                        } else if c > lim.upper {
                            push(sl, la, aa, lb, ab, c - lim.upper, f32::NEG_INFINITY, 0.0, None, None);
                        }
                    }
                    _ => {}
                }
                let sp = s.axes[k];
                if s.kind == ConstraintType::GenericSpring && sp.use_spring {
                    push(sl + 1, la, aa, lb, ab, c, f32::NEG_INFINITY, f32::INFINITY, Some((sp.stiffness, sp.damping)), None);
                }
            }
            for k in 0..3 {
                let ax = axes[k];
                let i = 3 + k;
                let c = match kinds[i] {
                    1 => twist(k),
                    _ => ax.dot(ang_err),
                };
                let sl = 2 * i;
                match kinds[i] {
                    0 => push(sl, Vec3::ZERO, -ax, Vec3::ZERO, ax, c, f32::NEG_INFINITY, f32::INFINITY, None, None),
                    1 => {
                        let lim = s.axes[i];
                        if c < lim.lower {
                            push(sl, Vec3::ZERO, -ax, Vec3::ZERO, ax, c - lim.lower, 0.0, f32::INFINITY, None, None);
                        } else if c > lim.upper {
                            push(sl, Vec3::ZERO, -ax, Vec3::ZERO, ax, c - lim.upper, f32::NEG_INFINITY, 0.0, None, None);
                        }
                    }
                    _ => {}
                }
                let sp = s.axes[i];
                if s.kind == ConstraintType::GenericSpring && sp.use_spring {
                    push(sl + 1, Vec3::ZERO, -ax, Vec3::ZERO, ax, twist(k), f32::NEG_INFINITY, f32::INFINITY, Some((sp.stiffness, sp.damping)), None);
                }
            }
            if s.kind == ConstraintType::Motor {
                let ax = axes[0];
                if s.use_motor_lin {
                    let m = s.motor_lin_max_impulse;
                    push(12, -ax, -ra.cross(ax), ax, rb.cross(ax), 0.0, -m, m, None, Some(-s.motor_lin_target_velocity));
                }
                if s.use_motor_ang {
                    let m = s.motor_ang_max_impulse;
                    push(13, Vec3::ZERO, -ax, Vec3::ZERO, ax, 0.0, -m, m, None, Some(-s.motor_ang_target_velocity));
                }
            }
        }
        // Rows that are not active this step forget their impulse (O(1) bitmask).
        for (ji, j) in self.joints.iter_mut().enumerate() {
            let mask = active_masks[ji];
            for (s, imp) in j.impulses.iter_mut().enumerate() {
                if s >= 16 || (mask & (1u16 << s)) == 0 {
                    *imp = 0.0;
                }
            }
        }
        out
    }
}

#[inline]
fn apply_jrow(s_bodies: &mut [SolverBody], r: &JRow, l: f32) {
    if r.a_dyn {
        if let Some(a) = r.a {
            let sb = &mut s_bodies[a];
            sb.vel += r.la * (sb.inv_mass * l);
            sb.ang += r.iia_aa * l;
        }
    }
    if r.b_dyn {
        if let Some(b) = r.b {
            let sb = &mut s_bodies[b];
            sb.vel += r.lb * (sb.inv_mass * l);
            sb.ang += r.iib_ab * l;
        }
    }
}
