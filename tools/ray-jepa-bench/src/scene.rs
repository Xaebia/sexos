// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Cornell-style multi-material scene with static flat BVH, moving rectangular area light,
//! orbiting camera, and frame-8 chromatic/intensity light pulse.

use crate::math::{Ray, Vec3};

pub const NUM_FRAMES: usize = 12;
pub const PULSE_FRAME: usize = 8;

#[derive(Clone, Copy, Debug)]
pub enum Material {
    Diffuse { albedo: Vec3, checker: bool },
    Metal { albedo: Vec3, roughness: f32 },
    Glass { tint: Vec3, ior: f32 },
}

#[derive(Clone, Copy, Debug)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            min: Vec3::splat(f32::INFINITY),
            max: Vec3::splat(f32::NEG_INFINITY),
        }
    }

    #[inline]
    pub fn expand_point(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    #[inline]
    pub fn union(self, rhs: Self) -> Self {
        Self {
            min: self.min.min(rhs.min),
            max: self.max.max(rhs.max),
        }
    }

    #[inline]
    pub fn centroid(self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    #[inline]
    pub fn longest_axis(self) -> usize {
        let e = self.max - self.min;
        if e.x >= e.y && e.x >= e.z {
            0
        } else if e.y >= e.z {
            1
        } else {
            2
        }
    }

    #[inline]
    pub fn hit(self, ray: &Ray, t_max: f32) -> bool {
        let tx1 = (self.min.x - ray.orig.x) * ray.inv_dir.x;
        let tx2 = (self.max.x - ray.orig.x) * ray.inv_dir.x;
        let mut tmin = tx1.min(tx2);
        let mut tmax = tx1.max(tx2);

        let ty1 = (self.min.y - ray.orig.y) * ray.inv_dir.y;
        let ty2 = (self.max.y - ray.orig.y) * ray.inv_dir.y;
        tmin = tmin.max(ty1.min(ty2));
        tmax = tmax.min(ty1.max(ty2));

        let tz1 = (self.min.z - ray.orig.z) * ray.inv_dir.z;
        let tz2 = (self.max.z - ray.orig.z) * ray.inv_dir.z;
        tmin = tmin.max(tz1.min(tz2));
        tmax = tmax.min(tz1.max(tz2));

        tmax >= tmin.max(0.0) && tmin < t_max
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Primitive {
    Triangle {
        v0: Vec3,
        e1: Vec3,
        e2: Vec3,
        normal: Vec3,
        mat: u16,
    },
    Sphere {
        center: Vec3,
        radius: f32,
        mat: u16,
    },
}

impl Primitive {
    pub fn triangle(a: Vec3, b: Vec3, c: Vec3, mat: u16) -> Self {
        let e1 = b - a;
        let e2 = c - a;
        let normal = e1.cross(e2).normalize();
        Self::Triangle {
            v0: a,
            e1,
            e2,
            normal,
            mat,
        }
    }

    pub fn bounds(&self) -> Aabb {
        let mut b = Aabb::empty();
        match *self {
            Primitive::Triangle { v0, e1, e2, .. } => {
                b.expand_point(v0);
                b.expand_point(v0 + e1);
                b.expand_point(v0 + e2);
                b.min = b.min - Vec3::splat(1e-4);
                b.max = b.max + Vec3::splat(1e-4);
            }
            Primitive::Sphere { center, radius, .. } => {
                let r = Vec3::splat(radius);
                b.min = center - r;
                b.max = center + r;
            }
        }
        b
    }

    #[inline]
    pub fn intersect(&self, ray: &Ray, t_min: f32, t_max: f32) -> Option<(f32, Vec3, bool, u16)> {
        match *self {
            Primitive::Triangle {
                v0,
                e1,
                e2,
                normal,
                mat,
            } => {
                let pvec = ray.dir.cross(e2);
                let det = e1.dot(pvec);
                if det.abs() < 1e-7 {
                    return None;
                }
                let inv_det = 1.0 / det;
                let tvec = ray.orig - v0;
                let u = tvec.dot(pvec) * inv_det;
                if !(0.0..=1.0).contains(&u) {
                    return None;
                }
                let qvec = tvec.cross(e1);
                let v = ray.dir.dot(qvec) * inv_det;
                if v < 0.0 || u + v > 1.0 {
                    return None;
                }
                let t = e2.dot(qvec) * inv_det;
                if t < t_min || t > t_max {
                    return None;
                }
                let front = ray.dir.dot(normal) < 0.0;
                let n = if front { normal } else { -normal };
                Some((t, n, front, mat))
            }
            Primitive::Sphere {
                center,
                radius,
                mat,
            } => {
                let oc = ray.orig - center;
                let b = oc.dot(ray.dir);
                let c = oc.len_sq() - radius * radius;
                let disc = b * b - c;
                if disc < 0.0 {
                    return None;
                }
                let sqrt_d = disc.sqrt();
                let mut t = -b - sqrt_d;
                if t < t_min || t > t_max {
                    t = -b + sqrt_d;
                    if t < t_min || t > t_max {
                        return None;
                    }
                }
                let p = ray.at(t);
                let outward = (p - center) / radius;
                let front = ray.dir.dot(outward) < 0.0;
                let n = if front { outward } else { -outward };
                Some((t, n, front, mat))
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct BvhNode {
    bounds: Aabb,
    /// If `count > 0`, leaf covering `primitives[first_or_left .. first_or_left + count]`.
    /// Otherwise interior node with children `first_or_left` and `right`.
    first_or_left: u32,
    right: u32,
    count: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct HitInfo {
    pub t: f32,
    pub pos: Vec3,
    pub normal: Vec3,
    pub front_face: bool,
    pub mat_id: u16,
    pub is_light: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct AreaLight {
    pub center: Vec3,
    pub half_u: Vec3,
    pub half_v: Vec3,
    pub normal: Vec3,
    pub area: f32,
    pub emission: Vec3,
}

impl AreaLight {
    pub fn new(center: Vec3, half_w: f32, half_d: f32, emission: Vec3) -> Self {
        Self {
            center,
            half_u: Vec3::new(half_w, 0.0, 0.0),
            half_v: Vec3::new(0.0, 0.0, half_d),
            normal: Vec3::new(0.0, -1.0, 0.0),
            area: (2.0 * half_w) * (2.0 * half_d),
            emission,
        }
    }

    #[inline]
    pub fn intersect(&self, ray: &Ray, t_min: f32, t_max: f32) -> Option<(f32, Vec3)> {
        let denom = ray.dir.dot(self.normal);
        if denom.abs() < 1e-6 {
            return None;
        }
        let t = (self.center - ray.orig).dot(self.normal) / denom;
        if t < t_min || t > t_max {
            return None;
        }
        let p = ray.at(t) - self.center;
        let hw = self.half_u.x;
        let hd = self.half_v.z;
        if p.x.abs() <= hw && p.z.abs() <= hd {
            // Double-sided thin panel only emits downward strongly, dark backside avoided.
            let n = if denom < 0.0 { self.normal } else { -self.normal };
            Some((t, n))
        } else {
            None
        }
    }

    #[inline]
    pub fn sample_point(&self, u1: f32, u2: f32) -> Vec3 {
        self.center + self.half_u * (2.0 * u1 - 1.0) + self.half_v * (2.0 * u2 - 1.0)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub pos: Vec3,
    pub forward: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub yaw: f32,
    pub tan_half_vfov: f32,
    pub aspect: f32,
}

impl Camera {
    pub fn look_at(pos: Vec3, target: Vec3, yaw: f32, vfov_deg: f32, aspect: f32) -> Self {
        let forward = (target - pos).normalize();
        let right = forward.cross(Vec3::new(0.0, 1.0, 0.0)).normalize();
        let up = right.cross(forward).normalize();
        let tan_half_vfov = (vfov_deg.to_radians() * 0.5).tan();
        Self {
            pos,
            forward,
            right,
            up,
            yaw,
            tan_half_vfov,
            aspect,
        }
    }

    #[inline]
    pub fn primary_ray(&self, ndc_x: f32, ndc_y: f32) -> Ray {
        let sx = (2.0 * ndc_x - 1.0) * self.aspect * self.tan_half_vfov;
        let sy = (1.0 - 2.0 * ndc_y) * self.tan_half_vfov;
        let dir = (self.forward + self.right * sx + self.up * sy).normalize();
        Ray::new(self.pos, dir)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FrameState {
    pub frame_idx: usize,
    pub camera: Camera,
    pub light: AreaLight,
    pub is_pulse: bool,
}

pub struct Scene {
    pub materials: Vec<Material>,
    primitives: Vec<Primitive>,
    nodes: Vec<BvhNode>,
}

fn push_quad(prims: &mut Vec<Primitive>, a: Vec3, b: Vec3, c: Vec3, d: Vec3, mat: u16) {
    prims.push(Primitive::triangle(a, b, c, mat));
    prims.push(Primitive::triangle(a, c, d, mat));
}

fn push_rotated_box(
    prims: &mut Vec<Primitive>,
    center_xz: (f32, f32),
    y_min: f32,
    size: Vec3,
    yaw: f32,
    mat: u16,
) {
    let hx = size.x * 0.5;
    let hz = size.z * 0.5;
    let (s, c) = yaw.sin_cos();
    let xf = |lx: f32, ly: f32, lz: f32| {
        Vec3::new(
            center_xz.0 + lx * c - lz * s,
            y_min + ly,
            center_xz.1 + lx * s + lz * c,
        )
    };
    let b0 = xf(-hx, 0.0, -hz);
    let b1 = xf(hx, 0.0, -hz);
    let b2 = xf(hx, 0.0, hz);
    let b3 = xf(-hx, 0.0, hz);
    let t0 = xf(-hx, size.y, -hz);
    let t1 = xf(hx, size.y, -hz);
    let t2 = xf(hx, size.y, hz);
    let t3 = xf(-hx, size.y, hz);

    // Outward-facing quads.
    push_quad(prims, t0, t3, t2, t1, mat); // top
    push_quad(prims, b0, b1, b2, b3, mat); // bottom
    push_quad(prims, b3, b2, t2, t3, mat); // front (+z)
    push_quad(prims, b1, b0, t0, t1, mat); // back (-z)
    push_quad(prims, b2, b1, t1, t2, mat); // right (+x)
    push_quad(prims, b0, b3, t3, t0, mat); // left (-x)
}

const BVH_STACK_CAP: usize = 64;

impl Scene {
    pub fn build_cornell() -> Self {
        let materials = vec![
            Material::Diffuse { albedo: Vec3::new(0.76, 0.13, 0.11), checker: false }, // 0: red left wall
            Material::Diffuse { albedo: Vec3::new(0.13, 0.68, 0.30), checker: false }, // 1: emerald right wall
            Material::Diffuse { albedo: Vec3::new(0.73, 0.72, 0.69), checker: false }, // 2: neutral back/ceiling
            Material::Diffuse { albedo: Vec3::new(0.50, 0.50, 0.50), checker: false }, // 3: front wall behind cam
            Material::Diffuse { albedo: Vec3::new(0.70, 0.68, 0.64), checker: true },  // 4: checker floor
            Material::Diffuse { albedo: Vec3::new(0.76, 0.74, 0.68), checker: false }, // 5: tall ivory box
            Material::Diffuse { albedo: Vec3::new(0.30, 0.44, 0.84), checker: false }, // 6: matte cobalt sphere
            Material::Metal { albedo: Vec3::new(0.95, 0.78, 0.44), roughness: 0.13 },  // 7: gold glossy metal
            Material::Glass { tint: Vec3::new(0.95, 0.99, 1.0), ior: 1.50 },           // 8: refractive glass
            Material::Diffuse { albedo: Vec3::new(0.72, 0.43, 0.31), checker: false }, // 9: terracotta low block
        ];

        let mut prims = Vec::with_capacity(64);
        let (x0, x1) = (-2.6, 2.6);
        let (y0, y1) = (0.0, 3.2);
        let (z0, z1) = (-3.2, 2.8);

        // Floor (y = 0, normal +y)
        push_quad(
            &mut prims,
            Vec3::new(x0, y0, z0),
            Vec3::new(x0, y0, z1),
            Vec3::new(x1, y0, z1),
            Vec3::new(x1, y0, z0),
            4,
        );
        // Ceiling (y = 3.2, normal -y)
        push_quad(
            &mut prims,
            Vec3::new(x0, y1, z1),
            Vec3::new(x0, y1, z0),
            Vec3::new(x1, y1, z0),
            Vec3::new(x1, y1, z1),
            2,
        );
        // Back wall (z = -3.2, normal +z)
        push_quad(
            &mut prims,
            Vec3::new(x0, y0, z0),
            Vec3::new(x1, y0, z0),
            Vec3::new(x1, y1, z0),
            Vec3::new(x0, y1, z0),
            2,
        );
        // Front wall behind camera (z = 2.8, normal -z)
        push_quad(
            &mut prims,
            Vec3::new(x1, y0, z1),
            Vec3::new(x0, y0, z1),
            Vec3::new(x0, y1, z1),
            Vec3::new(x1, y1, z1),
            3,
        );
        // Left wall red (x = -2.6, normal +x)
        push_quad(
            &mut prims,
            Vec3::new(x0, y0, z1),
            Vec3::new(x0, y0, z0),
            Vec3::new(x0, y1, z0),
            Vec3::new(x0, y1, z1),
            0,
        );
        // Right wall emerald (x = 2.6, normal -x)
        push_quad(
            &mut prims,
            Vec3::new(x1, y0, z0),
            Vec3::new(x1, y0, z1),
            Vec3::new(x1, y1, z1),
            Vec3::new(x1, y1, z0),
            1,
        );

        // Tall rotated matte ivory box (casts sweeping shadows + creates disocclusions).
        push_rotated_box(
            &mut prims,
            (-0.92, -1.62),
            0.0,
            Vec3::new(0.84, 1.68, 0.84),
            0.40,
            5,
        );
        // Low terracotta accent block on left-front.
        push_rotated_box(
            &mut prims,
            (-1.38, -0.45),
            0.0,
            Vec3::new(0.56, 0.44, 0.56),
            -0.32,
            9,
        );

        // Matte cobalt diffuse sphere sitting behind the tall box / glass sphere (disocclusion target).
        prims.push(Primitive::Sphere {
            center: Vec3::new(0.22, 0.34, -2.02),
            radius: 0.34,
            mat: 6,
        });
        // Glossy metallic gold sphere (high-variance GGX reflections).
        prims.push(Primitive::Sphere {
            center: Vec3::new(0.98, 0.54, -1.22),
            radius: 0.54,
            mat: 7,
        });
        // Refractive dielectric glass sphere (Fresnel highlights, internal bounce, fireflies).
        prims.push(Primitive::Sphere {
            center: Vec3::new(-0.08, 0.50, -0.58),
            radius: 0.50,
            mat: 8,
        });

        let mut nodes = Vec::with_capacity(prims.len() * 2);
        let len = prims.len();
        Self::build_bvh(&mut prims, &mut nodes, 0, len);
        Self {
            materials,
            primitives: prims,
            nodes,
        }
    }

    fn build_bvh(prims: &mut [Primitive], nodes: &mut Vec<BvhNode>, start: usize, end: usize) -> u32 {
        let mut bounds = Aabb::empty();
        let mut cbounds = Aabb::empty();
        for p in &prims[start..end] {
            let b = p.bounds();
            bounds = bounds.union(b);
            cbounds.expand_point(b.centroid());
        }
        let count = end - start;
        let idx = nodes.len() as u32;
        nodes.push(BvhNode {
            bounds,
            first_or_left: 0,
            right: 0,
            count: 0,
        });

        if count <= 2 {
            nodes[idx as usize].first_or_left = start as u32;
            nodes[idx as usize].count = count as u32;
            return idx;
        }

        let axis = cbounds.longest_axis();
        let mid_val = cbounds.centroid().component(axis);
        let mut mid = start;
        for i in start..end {
            if prims[i].bounds().centroid().component(axis) < mid_val {
                prims.swap(i, mid);
                mid += 1;
            }
        }
        if mid == start || mid == end {
            mid = start + count / 2;
        }
        let left = Self::build_bvh(prims, nodes, start, mid);
        let right = Self::build_bvh(prims, nodes, mid, end);
        nodes[idx as usize].first_or_left = left;
        nodes[idx as usize].right = right;
        nodes[idx as usize].count = 0;
        idx
    }

    pub fn frame_state(frame_idx: usize, width: usize, height: usize) -> FrameState {
        let t = frame_idx as f32 / (NUM_FRAMES.saturating_sub(1).max(1)) as f32;
        let aspect = width as f32 / height as f32;

        // Orbiting camera around the central spheres/box.
        let target = Vec3::new(0.0, 1.06, -1.25);
        let yaw = -0.24 + 0.48 * t;
        let dist = 3.78;
        let cam_pos = Vec3::new(
            target.x + dist * yaw.sin(),
            1.48 + 0.12 * (t * std::f32::consts::TAU).sin(),
            target.z + dist * yaw.cos(),
        );
        let camera = Camera::look_at(cam_pos, target, yaw, 47.0, aspect);

        // Moving bright rectangular area light sweeping left -> right near ceiling.
        let lx = -1.28 + 2.36 * t;
        let lz = -0.92 - 0.56 * (t * std::f32::consts::PI).sin();
        let ly = 2.66;

        // Sudden cyan-white intensity pulse at frame 8, decaying over frames 9..11.
        let (emission, is_pulse) = match frame_idx {
            PULSE_FRAME => (Vec3::new(0.42, 0.94, 1.38) * 28.0, true),
            9 => (Vec3::new(0.68, 0.92, 1.08) * 18.5, false),
            10 => (Vec3::new(0.90, 0.90, 0.82) * 15.2, false),
            11 => (Vec3::new(1.00, 0.88, 0.72) * 14.5, false),
            _ => (Vec3::new(1.00, 0.88, 0.70) * 14.5, false),
        };
        let light = AreaLight::new(Vec3::new(lx, ly, lz), 0.54, 0.42, emission);

        FrameState {
            frame_idx,
            camera,
            light,
            is_pulse,
        }
    }

    /// Iterative BVH intersection + dynamic moving area light intersection.
    pub fn intersect(&self, ray: &Ray, light: &AreaLight, t_min: f32, t_max: f32) -> Option<HitInfo> {
        let mut closest = t_max;
        let mut best: Option<(f32, Vec3, bool, u16)> = None;

        if !self.nodes.is_empty() {
            let mut stack = [0u32; BVH_STACK_CAP];
            let mut sp = 1usize;
            stack[0] = 0;
            while sp > 0 {
                sp -= 1;
                let node = self.nodes[stack[sp] as usize];
                if !node.bounds.hit(ray, closest) {
                    continue;
                }
                if node.count > 0 {
                    let start = node.first_or_left as usize;
                    let end = start + node.count as usize;
                    for p in &self.primitives[start..end] {
                        if let Some(h) = p.intersect(ray, t_min, closest) {
                            closest = h.0;
                            best = Some(h);
                        }
                    }
                } else {
                    let left = node.first_or_left;
                    let right = node.right;
                    assert!(
                        sp + 2 <= BVH_STACK_CAP,
                        "BVH traversal stack overflow (cap={BVH_STACK_CAP})"
                    );
                    stack[sp] = right;
                    stack[sp + 1] = left;
                    sp += 2;
                }
            }
        }

        if let Some((lt, ln)) = light.intersect(ray, t_min, closest) {
            return Some(HitInfo {
                t: lt,
                pos: ray.at(lt),
                normal: ln,
                front_face: ray.dir.dot(light.normal) < 0.0,
                mat_id: u16::MAX,
                is_light: true,
            });
        }

        best.map(|(t, normal, front_face, mat_id)| HitInfo {
            t,
            pos: ray.at(t),
            normal,
            front_face,
            mat_id,
            is_light: false,
        })
    }

    /// Brute-force intersection used by unit tests to verify BVH exact equivalence.
    pub fn intersect_bruteforce(
        &self,
        ray: &Ray,
        light: &AreaLight,
        t_min: f32,
        t_max: f32,
    ) -> Option<HitInfo> {
        let mut closest = t_max;
        let mut best: Option<(f32, Vec3, bool, u16)> = None;
        for p in &self.primitives {
            if let Some(h) = p.intersect(ray, t_min, closest) {
                closest = h.0;
                best = Some(h);
            }
        }
        if let Some((lt, ln)) = light.intersect(ray, t_min, closest) {
            return Some(HitInfo {
                t: lt,
                pos: ray.at(lt),
                normal: ln,
                front_face: ray.dir.dot(light.normal) < 0.0,
                mat_id: u16::MAX,
                is_light: true,
            });
        }
        best.map(|(t, normal, front_face, mat_id)| HitInfo {
            t,
            pos: ray.at(t),
            normal,
            front_face,
            mat_id,
            is_light: false,
        })
    }

    /// Shadow visibility test to target point `p_light` (returns `true` if unoccluded).
    #[inline]
    pub fn visible_to_light(&self, orig: Vec3, dir: Vec3, dist: f32) -> bool {
        let ray = Ray::new(orig, dir);
        let t_max = (dist - 1e-3).max(0.0);
        if self.nodes.is_empty() {
            return true;
        }
        let mut stack = [0u32; BVH_STACK_CAP];
        let mut sp = 1usize;
        stack[0] = 0;
        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp] as usize];
            if !node.bounds.hit(&ray, t_max) {
                continue;
            }
            if node.count > 0 {
                let start = node.first_or_left as usize;
                let end = start + node.count as usize;
                for p in &self.primitives[start..end] {
                    if p.intersect(&ray, 1e-4, t_max).is_some() {
                        return false;
                    }
                }
            } else {
                assert!(
                    sp + 2 <= BVH_STACK_CAP,
                    "BVH shadow traversal stack overflow (cap={BVH_STACK_CAP})"
                );
                stack[sp] = node.right;
                stack[sp + 1] = node.first_or_left;
                sp += 2;
            }
        }
        true
    }

    #[inline]
    pub fn eval_albedo(&self, mat_id: u16, pos: Vec3) -> Vec3 {
        match self.materials[mat_id as usize] {
            Material::Diffuse { albedo, checker } => {
                if checker {
                    let ix = (pos.x * 1.45).floor() as i32;
                    let iz = (pos.z * 1.45).floor() as i32;
                    if (ix + iz).rem_euclid(2) == 0 {
                        Vec3::new(0.73, 0.71, 0.67)
                    } else {
                        Vec3::new(0.54, 0.52, 0.48)
                    }
                } else {
                    albedo
                }
            }
            Material::Metal { albedo, .. } => albedo,
            Material::Glass { tint, .. } => tint,
        }
    }
}
