// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Ray queries, checked by the simulator test and by bobbinsuite on the RTX: every answer
//! is compared with a walk through everything in the scene, on the CPU, in 64 bits. Rays
//! so close to an edge that rounding decides are only counted, except on a closed
//! surface, which nothing may fall through.

use alloc::vec;
use alloc::vec::Vec;

use crate::device::{Bound, Device, Error, Queue};
use crate::draw::State;
use crate::rays::{flags, inverse, Bounds, Geometry, Instance, RayShape, Scene};
use crate::tune::time;
use sex_bobbin::samples;

const RAY_WORDS: usize = 12;
const HIT_WORDS: usize = 24;
/// A multiple of 64.
const RAYS: usize = 1536;
/// The last of them go down onto the edges and corners of the closed surface.
const EDGE_RAYS: usize = 256;
const GRID: usize = 8;

const OPAQUE: u32 = 1;
const NO_OPAQUE: u32 = 2;
const FIRST_HIT: u32 = 4;
const CULL_BACK: u32 = 16;
const CULL_FRONT: u32 = 32;
const CULL_OPAQUE: u32 = 64;
const CULL_NO_OPAQUE: u32 = 128;
const SKIP_TRIANGLES: u32 = 256;
const SKIP_BOXES: u32 = 512;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Wrong {
    /// Answers that differ from the CPU's.
    pub rays: usize,
    /// Rays that fell through the closed surface.
    pub leaks: usize,
    /// Rays that rounding decides (not an error).
    pub close: usize,
    /// The first wrong ray, and what was wrong about it.
    pub first: Option<(usize, &'static str)>,
}

struct Random(u32);

impl Random {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0 >> 8
    }
    /// From `a` to `b`.
    fn between(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.next() as f32 / 16_777_216.0
    }
    fn point(&mut self, size: f32) -> [f32; 3] {
        [0; 3].map(|_| self.between(-size, size))
    }
}

#[derive(Clone, Copy)]
struct Ray {
    origin: [f32; 3],
    tmin: f32,
    dir: [f32; 3],
    tmax: f32,
    flags: u32,
    mask: u32,
    odd: u32,
}

/// What the scene is made of, as the CPU walks it.
struct Model {
    soup: Vec<[f32; 3]>,
    ground: Vec<[f32; 3]>,
    ground_index: Vec<[u32; 3]>,
    boxes: Vec<Bounds>,
}

enum Which {
    Soup,
    Ground,
    Balls,
}

struct Placed {
    which: Which,
    transform: [[f32; 4]; 3],
    custom: u32,
    mask: u8,
    sbt: u32,
    flags: u8,
}

fn model() -> Model {
    let mut r = Random(7);
    let mut soup = Vec::new();
    for _ in 0..180 {
        let c = r.point(2.0);
        for _ in 0..3 {
            let d = r.point(0.7);
            soup.push([0, 1, 2].map(|k| c[k] + d[k]));
        }
    }
    let side = GRID + 1;
    let mut ground = Vec::new();
    for z in 0..side {
        for x in 0..side {
            ground.push([x as f32 - 4.0 + r.between(-0.3, 0.3), r.between(-0.4, 0.4), z as f32 - 4.0 + r.between(-0.3, 0.3)]);
        }
    }
    let mut ground_index = Vec::new();
    for z in 0..GRID {
        for x in 0..GRID {
            let a = (z * side + x) as u32;
            let (b, c, d) = (a + 1, a + side as u32, a + side as u32 + 1);
            ground_index.push([a, c, b]);
            ground_index.push([b, c, d]);
        }
    }
    let boxes = (0..5).map(|i| Bounds { min: [i as f32 * 2.0 - 0.5, -0.5, -0.5], max: [i as f32 * 2.0 + 0.5, 0.5, 0.5] }).collect();
    Model { soup, ground, ground_index, boxes }
}

/// The soup's first triangles are see-through ones (the second geometry the opaque rest).
const SEE_THROUGH: usize = 60;

fn placed() -> Vec<Placed> {
    let p = |which, transform, custom, mask, sbt, flags| Placed { which, transform, custom, mask, sbt, flags };
    vec![
        p(Which::Ground, [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, -4.0], [0.0, 0.0, 1.0, 0.0]], 100, 0x81, 0, 0),
        p(Which::Soup, [[1.0, 0.0, 0.0, -2.0], [0.0, 1.0, 0.0, 0.5], [0.0, 0.0, 1.0, 1.0]], 101, 1, 7, 0),
        // Turned and stretched.
        p(Which::Soup, [[0.6, 0.0, 0.8, 3.0], [0.0, 1.5, 0.0, 1.0], [-0.8, 0.0, 0.6, -2.0]], 0xff_ffff, 2, 0xab_cdef, flags::FLIP_FACES),
        // Mirrored.
        p(Which::Soup, [[-0.5, 0.0, 0.0, 0.0], [0.0, 0.3, -0.4, 3.0], [0.0, 0.4, 0.3, 0.0]], 5, 3, 1, flags::NO_FACE_CULL | flags::OPAQUE),
        p(Which::Balls, [[1.0, 0.0, 0.0, -4.0], [0.0, 1.0, 0.0, -1.5], [0.0, 0.0, 1.0, 3.0]], 6, 0xff, 2, 0),
        p(Which::Balls, [[0.0, 0.0, 0.8, -3.0], [0.8, 0.0, 0.0, -3.0], [0.0, 0.8, 0.0, -3.0]], 7, 4, 3, flags::OPAQUE),
        p(Which::Soup, [[1.0, 0.2, 0.0, 0.0], [0.0, 1.0, 0.3, -1.0], [0.1, 0.0, 1.0, 5.0]], 8, 8, 4, flags::NO_OPAQUE),
    ]
}

fn rays(m: &Model) -> Vec<Ray> {
    let mut r = Random(99);
    let kinds = [
        0,
        OPAQUE,
        NO_OPAQUE,
        FIRST_HIT,
        CULL_BACK,
        CULL_FRONT,
        CULL_OPAQUE,
        CULL_NO_OPAQUE,
        SKIP_TRIANGLES,
        SKIP_BOXES,
        OPAQUE | FIRST_HIT,
        CULL_OPAQUE,
        CULL_BACK | FIRST_HIT | NO_OPAQUE,
    ];
    let mut all: Vec<Ray> = (0..RAYS - EDGE_RAYS)
        .map(|i| {
            let (from, to) = (r.point(8.0), r.point(3.0));
            let mut dir = [0, 1, 2].map(|k| to[k] - from[k]);
            // Some along an axis or in a plane, where a direction has zeros.
            match i % 16 {
                3 => (dir[0], dir[1]) = (0.0, 0.0),
                7 => dir[2] = 0.0,
                11 => dir[1] = -0.0,
                _ => {}
            }
            let flags = kinds[i % kinds.len()];
            Ray {
                origin: from,
                tmin: if i % 5 == 0 { 0.6 } else { 0.0 },
                dir,
                tmax: if i % 7 == 0 { 0.9 } else { 100.0 },
                flags,
                mask: [0xff, 0xff, 1, 2, 4, 0x18, 0][i / 3 % 7],
                // With every candidate turned down, all of them must have come by.
                odd: if flags == CULL_OPAQUE { !0 } else { (i / 11 % 2) as u32 },
            }
        })
        .collect();
    for i in 0..EDGE_RAYS {
        // A corner or the middle of an edge, not on the rim.
        let t = m.ground_index[r.next() as usize % m.ground_index.len()];
        let (a, b) = (m.ground[t[i % 3] as usize], m.ground[t[(i + 1 + i / 3 % 2) % 3] as usize]);
        let at = if i % 4 == 0 { a } else { [0, 1, 2].map(|k| 0.5 * a[k] + 0.5 * b[k]) };
        let inside = |x: f32| x.clamp(-3.3, 3.3);
        let from = [r.between(-3.0, 3.0), 9.0, r.between(-3.0, 3.0)];
        let to = [inside(at[0]), at[1] - 4.0, inside(at[2])];
        all.push(Ray { origin: from, tmin: 0.0, dir: [0, 1, 2].map(|k| to[k] - from[k]), tmax: 100.0, flags: CULL_NO_OPAQUE | SKIP_BOXES, mask: 0x80, odd: 0 });
    }
    all
}

fn sqrt(x: f64) -> f64 {
    let mut y = f64::from_bits((x.to_bits() >> 1) + (1023 << 51));
    for _ in 0..5 {
        y = 0.5 * (y + x / y);
    }
    if x > 0.0 { y } else { 0.0 }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn wide(a: [f32; 3]) -> [f64; 3] {
    a.map(f64::from)
}
fn abs(x: f64) -> f64 {
    if x < 0.0 { -x } else { x }
}

#[derive(Clone, Copy, Debug)]
struct Hit {
    t: f64,
    kind: u32,
    instance: usize,
    geometry: u32,
    primitive: u32,
    uv: [f64; 2],
    front: bool,
}

/// All that a ray may meet between its ends: (the hits, whether they need the shader's
/// word, how many boxes it goes through that are opaque and that are not, whether
/// anything was too close to call).
struct Met {
    hits: Vec<(Hit, bool)>,
    boxes: u32,
    sum: u32,
    close: bool,
}

const NEAR: f64 = 2e-5;

fn meet(m: &Model, placed: &[Placed], r: &Ray) -> Met {
    let mut met = Met { hits: Vec::new(), boxes: 0, sum: 0, close: false };
    let (tmin, tmax) = (f64::from(r.tmin), f64::from(r.tmax));
    for (id, p) in placed.iter().enumerate() {
        if u32::from(p.mask) & r.mask == 0 {
            continue;
        }
        let back = inverse(&p.transform).unwrap_or_default().map(|r| r.map(f64::from));
        let turn = |v: [f64; 3], w: f64| back.map(|r| r[0] * v[0] + r[1] * v[1] + r[2] * v[2] + r[3] * w);
        let (o, d) = (turn(wide(r.origin), 1.0), turn(wide(r.dir), 0.0));
        let see_through = |opaque: bool| {
            let mut o = opaque;
            if p.flags & flags::NO_OPAQUE != 0 { o = false; }
            if p.flags & flags::OPAQUE != 0 { o = true; }
            if r.flags & NO_OPAQUE != 0 { o = false; }
            if r.flags & OPAQUE != 0 { o = true; }
            !o
        };
        let culled = |see: bool| r.flags & if see { CULL_NO_OPAQUE } else { CULL_OPAQUE } != 0;
        let mut triangle = |v: [[f32; 3]; 3], geometry: u32, primitive: u32, opaque: bool| {
            let see = see_through(opaque);
            if r.flags & SKIP_TRIANGLES != 0 || culled(see) {
                return;
            }
            let [a, b, c] = v.map(wide);
            let (e1, e2, s) = (sub(b, a), sub(c, a), sub(o, a));
            let h = cross(d, e2);
            let det = dot(e1, h);
            let q = cross(s, e1);
            let (u, v, t) = (dot(s, h) / det, dot(d, q) / det, dot(e2, q) / det);
            let edge = u.min(v).min(1.0 - u - v);
            // How far apart 32 bits and 64 may be, for a triangle seen at this angle.
            let steep = sqrt(dot(e1, e1) * dot(e2, e2) * dot(d, d)) / abs(det).max(1e-30);
            let slack = NEAR * steep.max(1.0) * (1.0 + sqrt(dot(s, s)));
            if edge < -slack || t < tmin - slack || t > tmax + slack || !(edge == edge) {
                return;
            }
            let front = (det > 0.0) != (p.flags & flags::FLIP_FACES != 0);
            if p.flags & flags::NO_FACE_CULL == 0 && r.flags & if front { CULL_FRONT } else { CULL_BACK } != 0 {
                return;
            }
            if edge < slack || t < tmin + slack || t > tmax - slack {
                met.close = true;
                return;
            }
            met.hits.push((Hit { t, kind: 1, instance: id, geometry, primitive, uv: [u, v], front }, see));
        };
        match p.which {
            Which::Ground => {
                for (i, t) in m.ground_index.iter().enumerate() {
                    triangle(t.map(|k| m.ground[k as usize]), 0, i as u32, true);
                }
            }
            Which::Soup => {
                for (i, t) in m.soup.chunks_exact(3).enumerate() {
                    let first = i < SEE_THROUGH;
                    triangle([t[0], t[1], t[2]], !first as u32, (if first { i } else { i - SEE_THROUGH }) as u32, !first);
                }
            }
            Which::Balls => {
                for (i, b) in m.boxes.iter().enumerate() {
                    let see = see_through(false);
                    if r.flags & SKIP_BOXES != 0 || culled(see) {
                        continue;
                    }
                    let (mut t0, mut t1, mut out) = (tmin, tmax, false);
                    for k in 0..3 {
                        let (lo, hi) = (f64::from(b.min[k]) - o[k], f64::from(b.max[k]) - o[k]);
                        if d[k] == 0.0 {
                            out |= lo > 0.0 || hi < 0.0;
                        } else {
                            t0 = t0.max((lo / d[k]).min(hi / d[k]));
                            t1 = t1.min((lo / d[k]).max(hi / d[k]));
                        }
                    }
                    if out {
                        continue;
                    }
                    met.close |= abs(t1 - t0) < NEAR * (1.0 + t0);
                    if t0 > t1 {
                        continue;
                    }
                    met.boxes += if see { 1 } else { 0x10001 };
                    met.sum = met.sum.wrapping_add((i as u32 + 1) * (id as u32 + 1));
                    let c = sub([i as f64 * 2.0, 0.0, 0.0], o);
                    let (a, bb, e) = (dot(d, d), dot(c, d), dot(c, c) - 0.25);
                    let disc = bb * bb - a * e;
                    met.close |= abs(disc) < 1e-4 * bb * bb;
                    if disc >= 0.0 {
                        let t = (bb - sqrt(disc)) / a;
                        met.close |= abs(t - tmin) < 1e-4 || abs(t - tmax) < 1e-4;
                        if t >= tmin && t <= tmax {
                            met.hits.push((Hit { t, kind: 2, instance: id, geometry: 0, primitive: i as u32, uv: [0.0; 2], front: false }, true));
                        }
                    }
                }
            }
        }
    }
    for (h, see) in &met.hits {
        if h.kind == 1 && *see {
            met.sum = met.sum.wrapping_add((h.primitive + 1) * (h.instance as u32 + 1));
        }
    }
    met
}

/// What is wrong about ray `r`'s answer `w`.
fn judge(placed: &[Placed], r: &Ray, met: &Met, w: &[u32]) -> Option<&'static str> {
    let f = |k: usize| f64::from(f32::from_bits(w[k]));
    let same = |k: usize, want: f64, size: f64| abs(f(k) - want) <= 2e-4 * size.max(1.0);
    if w[15] != r.tmin.to_bits() || w[19] != r.flags {
        return Some("ray");
    }
    if r.odd == !0 {
        let see = met.hits.iter().filter(|h| h.0.kind == 1 && h.1).count() as u32;
        if (w[10], w[11], w[23]) != (see, met.boxes, met.sum) {
            return Some("candidates");
        }
    }
    let taken = |h: &&(Hit, bool)| !h.1 || h.0.primitive & r.odd == r.odd;
    let best = met.hits.iter().filter(taken).map(|h| h.0).min_by(|a, b| a.t.total_cmp(&b.t));
    let Some(best) = best else {
        let nothing = w[0] == 0 && w[1] == r.tmax.to_bits() && w[2..6] == [!0; 4];
        return (!nothing).then_some("hit nothing");
    };
    // The hit it reports must be one of the real ones, and the nearest.
    let is = |h: &Hit| (h.kind, h.instance as u32, h.geometry, h.primitive) == (w[0], w[3], w[4], w[5]);
    let Some(h) = met.hits.iter().filter(taken).map(|h| h.0).find(is) else { return Some("which") };
    if !same(1, h.t, h.t) || r.flags & FIRST_HIT == 0 && h.t > best.t * (1.0 + 1e-4) + 1e-4 {
        return Some("t");
    }
    let p = &placed[h.instance];
    if (w[2], w[9]) != (p.custom, p.sbt) {
        return Some("instance");
    }
    if h.kind == 1 && !(abs(f(6) - h.uv[0]) < 2e-3 && abs(f(7) - h.uv[1]) < 2e-3 && w[8] == h.front as u32) {
        return Some("face");
    }
    let m = |rows: &[[f32; 4]; 3], v: [f64; 3], w: f64| rows.map(|r| f64::from(r[0]) * v[0] + f64::from(r[1]) * v[1] + f64::from(r[2]) * v[2] + f64::from(r[3]) * w);
    let back = inverse(&p.transform).unwrap_or_default();
    let (o, d) = (m(&back, wide(r.origin), 1.0), m(&back, wide(r.dir), 0.0));
    let at = m(&p.transform, [0, 1, 2].map(|k| o[k] + h.t * d[k]), 1.0);
    let again = m(&back, at, 1.0);
    let size = 20.0 * (1.0 + h.t);
    if (0..3).any(|k| !same(12 + k, o[k], size) || !same(16 + k, d[k], size) || !same(20 + k, at[k] + again[k], size)) {
        return Some("matrices");
    }
    None
}

fn how(on_cores: bool) -> sex_bobbin::Options {
    sex_bobbin::Options { ray_cores: on_cores, ..Default::default() }
}

/// `on_cores`: the ray tracing cores walk the scene, not the shader.
pub fn run<Q: Queue>(dev: &mut Device<Q>, on_cores: bool) -> Result<Wrong, Error> {
    let model = model();
    let placed = placed();
    let shape = |dev: &mut Device<Q>, g: &[Geometry]| dev.create_shape(g);
    let (first, rest) = model.soup.split_at(SEE_THROUGH * 3);
    let soup = shape(dev, &[Geometry::Triangles { vertices: first, indices: None, opaque: false }, Geometry::Triangles { vertices: rest, indices: None, opaque: true }])?;
    let ground = shape(dev, &[Geometry::Triangles { vertices: &model.ground, indices: Some(&model.ground_index), opaque: true }])?;
    let balls = shape(dev, &[Geometry::Boxes { boxes: &model.boxes, opaque: false }])?;
    let of = |w: &Which| -> &RayShape {
        match w {
            Which::Soup => &soup,
            Which::Ground => &ground,
            Which::Balls => &balls,
        }
    };
    let instances: Vec<Instance> = placed.iter().map(|p| Instance { shape: of(&p.which), transform: p.transform, custom: p.custom, mask: p.mask, sbt_offset: p.sbt, flags: p.flags }).collect();
    let scene: Scene = dev.create_scene(&instances)?;

    let rays = rays(&model);
    let words: Vec<u32> = rays
        .iter()
        .flat_map(|r| {
            let (o, d) = (r.origin.map(f32::to_bits), r.dir.map(f32::to_bits));
            [o[0], o[1], o[2], r.tmin.to_bits(), d[0], d[1], d[2], r.tmax.to_bits(), r.flags, r.mask, r.odd, 0]
        })
        .collect();
    let input = dev.create_buffer((RAYS * RAY_WORDS * 4) as u64)?;
    dev.write(&input, 0, &words)?;
    let output = dev.create_buffer((RAYS * HIT_WORDS * 4) as u64)?;
    let pipeline = dev.create_pipeline_with(&sex_bobbin::samples::ray_queries(), &how(on_cores))?;
    let mut c = dev.commands();
    c.dispatch_bound(dev, &pipeline, &[&[Bound::Buffer(&scene.buffer), Bound::Buffer(&input), Bound::Buffer(&output)]], &[], [RAYS as u32 / 64, 1, 1])?;
    dev.submit(c)?;
    let mut got = vec![0u32; RAYS * HIT_WORDS];
    dev.read(&output, 0, &mut got)?;
    for b in [input, output, scene.buffer, soup.buffer, ground.buffer, balls.buffer] {
        dev.destroy_buffer(b)?;
    }
    dev.destroy_pipeline(pipeline)?;

    let mut wrong = Wrong::default();
    for (i, (r, w)) in rays.iter().zip(got.chunks(HIT_WORDS)).enumerate() {
        if i >= RAYS - EDGE_RAYS {
            // Down onto the ground: at t = 1, or on a fold in front of it.
            if w[0] != 1 || !(f32::from_bits(w[1]) > 0.8 && f32::from_bits(w[1]) < 1.2) {
                wrong.leaks += 1;
                wrong.first.get_or_insert((i, "leak"));
            }
            continue;
        }
        let met = meet(&model, &placed, r);
        if met.close {
            wrong.close += 1;
        } else if let Some(why) = judge(&placed, r, &met, w) {
            wrong.rays += 1;
            wrong.first.get_or_insert((i, why));
        }
    }
    Ok(wrong)
}

/// A picture made only of rays, and how long the GPU took for it.
pub struct Picture {
    /// RGBA, 8 bits each, `size` rows of `size`. Alpha is 0 where the camera sees sky.
    pub pixels: Vec<u32>,
    pub triangles: usize,
}

/// Triangles along each edge of a ball's six faces.
const BALL: usize = 16;
/// Balls on each side of the field.
const FIELD: usize = 8;
/// Rays a lane in [`speed`].
pub const RAYS_EACH: u32 = 8;

/// Told how many nanoseconds each run took on the GPU; the work runs again while it says so.
pub type Again<'a> = &'a mut dyn FnMut(u64) -> bool;

/// A field of balls on a floor.
pub struct Field {
    /// Three corners a triangle.
    pub ball: Vec<[f32; 3]>,
    pub floor: [[f32; 3]; 4],
    pub floor_index: [[u32; 3]; 2],
    /// The floor, then the balls; an instance's custom number is its place here.
    pub placed: Vec<[[f32; 4]; 3]>,
}

pub fn field() -> Field {
    // A cube's faces blown up into a ball.
    let mut ball = Vec::new();
    for face in 0..6 {
        let corner = |u: usize, v: usize| {
            let (u, v) = (2.0 * u as f64 / BALL as f64 - 1.0, 2.0 * v as f64 / BALL as f64 - 1.0);
            let s = if face < 3 { 1.0 } else { -1.0 };
            let mut p = [0.0; 3];
            (p[face % 3], p[(face + 1) % 3], p[(face + 2) % 3]) = (s, u, v * s);
            let l = sqrt(dot(p, p));
            p.map(|x| (x / l) as f32)
        };
        for v in 0..BALL {
            for u in 0..BALL {
                let q = [corner(u, v), corner(u + 1, v), corner(u, v + 1), corner(u + 1, v + 1)];
                ball.extend([q[0], q[1], q[2], q[2], q[1], q[3]]);
            }
        }
    }
    let floor = [[-60.0, 0.0, -60.0], [60.0, 0.0, -60.0], [-60.0, 0.0, 60.0], [60.0, 0.0, 60.0]];
    let mut r = Random(3);
    let mut placed = vec![[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]];
    for z in 0..FIELD {
        for x in 0..FIELD {
            let s = r.between(0.35, 0.95);
            let (x, z) = (2.0 * x as f32 - 7.0 + r.between(-0.2, 0.2), 2.0 * z as f32 - 4.0 + r.between(-0.2, 0.2));
            placed.push([[s, 0.0, 0.0, x], [0.0, s, 0.0, s], [0.0, 0.0, s, z]]);
        }
    }
    Field { ball, floor, floor_index: [[0, 2, 1], [1, 2, 3]], placed }
}

fn build<Q: Queue>(dev: &mut Device<Q>, f: &Field) -> Result<(Scene, [RayShape; 2]), Error> {
    let ball = dev.create_shape(&[Geometry::Triangles { vertices: &f.ball, indices: None, opaque: true }])?;
    let floor = dev.create_shape(&[Geometry::Triangles { vertices: &f.floor, indices: Some(&f.floor_index), opaque: true }])?;
    let instance = |(i, at): (usize, &[[f32; 4]; 3])| Instance { custom: i as u32, ..Instance::new(if i == 0 { &floor } else { &ball }, *at) };
    let instances: Vec<Instance> = f.placed.iter().enumerate().map(instance).collect();
    let scene = dev.create_scene(&instances)?;
    Ok((scene, [ball, floor]))
}

/// How many of its `RAYS_EACH` rays hit something, for each of `size` x `size` lanes. For the
/// kinds see `ray_speed.comp`.
pub fn speed<Q: Queue>(dev: &mut Device<Q>, size: u32, kind: u32, on_cores: bool, again: Again) -> Result<Vec<u32>, Error> {
    let (scene, shapes) = build(dev, &field())?;
    let out = dev.create_local_buffer(u64::from(size * size) * 4)?;
    let clock = dev.create_buffer(32)?;
    let pipeline = dev.create_pipeline_with(&sex_bobbin::samples::ray_speed(), &how(on_cores))?;
    let set = [Bound::Buffer(&scene.buffer), Bound::Buffer(&out)];
    let groups = size.div_ceil(8);
    while again(time(dev, &mut |c, dev, p| c.dispatch_bound(dev, p, &[&set], &[kind, size, RAYS_EACH], [groups, groups, 1]), &pipeline, &clock)?) {}
    let mut hits = vec![0u32; (size * size) as usize];
    dev.read(&out, 0, &mut hits)?;
    for b in [out, clock, scene.buffer, shapes[0].buffer, shapes[1].buffer] {
        dev.destroy_buffer(b)?;
    }
    dev.destroy_pipeline(pipeline)?;
    Ok(hits)
}

/// What `ray_picture.comp` is told: the camera, the picture's size, sky rays a pixel.
pub fn camera(size: u32, sky: u32) -> [u32; 16] {
    let (w, s) = (size as f32, sky as f32);
    [0.0, 3.2, -9.5, 1.0, 1.0, 0.0, 0.0, w, 0.0, 0.94, 0.34, w, 0.0, -0.34, 0.94, s].map(f32::to_bits)
}

/// That field, with `sky` rays a pixel for the light of the sky.
pub fn picture<Q: Queue>(dev: &mut Device<Q>, size: u32, sky: u32, on_cores: bool, again: Again) -> Result<Picture, Error> {
    let (scene, [ball, floor]) = build(dev, &field())?;
    let out = dev.create_local_buffer(u64::from(size * size) * 4)?;
    let clock = dev.create_buffer(32)?;
    let pipeline = dev.create_pipeline_with(&sex_bobbin::samples::ray_picture(), &how(on_cores))?;
    let push = camera(size, sky);
    let set = [Bound::Buffer(&scene.buffer), Bound::Buffer(&out)];
    let groups = size.div_ceil(8);
    while again(time(dev, &mut |c, dev, p| c.dispatch_bound(dev, p, &[&set], &push, [groups, groups, 1]), &pipeline, &clock)?) {}
    let mut pixels = vec![0u32; (size * size) as usize];
    dev.read(&out, 0, &mut pixels)?;
    for b in [out, clock, scene.buffer, ball.buffer, floor.buffer] {
        dev.destroy_buffer(b)?;
    }
    dev.destroy_pipeline(pipeline)?;
    Ok(Picture { pixels, triangles: 2 + FIELD * FIELD * 12 * BALL * BALL })
}

/// Which shaders send the rays of [`drawn`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum By {
    /// Fragment shaders, on this many squares in a row.
    Pixels { across: u32 },
    /// Vertex shaders, a square a pixel.
    Vertices,
}

/// What [`picture`] shows, drawn.
pub fn drawn<Q: Queue>(dev: &mut Device<Q>, size: u32, sky: u32, by: By, on_cores: bool, again: Again) -> Result<Vec<u32>, Error> {
    let (scene, [ball, floor]) = build(dev, &field())?;
    let (vertex, fragment, across) = match by {
        By::Pixels { across } => (samples::ray_drawn_vert(), samples::ray_drawn_frag(), across),
        By::Vertices => (samples::ray_vertex_vert(), samples::ray_vertex_frag(), size),
    };
    let pipeline = dev.create_graphics_pipeline_with(&vertex, &fragment, State::default(), &how(on_cores))?;
    let mut push = [across; 17];
    push[..16].copy_from_slice(&camera(size, sky));
    let pixels = crate::place_check::drawn(dev, size, &pipeline, &[Bound::Buffer(&scene.buffer)], &push, 6 * across * across, again)?;
    dev.destroy_graphics_pipeline(pipeline)?;
    for b in [scene.buffer, ball.buffer, floor.buffer] {
        dev.destroy_buffer(b)?;
    }
    Ok(pixels)
}

/// How many pixels of two pictures differ by more than `far` in some channel.
pub fn unlike(a: &[u32], b: &[u32], far: u8) -> usize {
    let differ = |(a, b): (&u32, &u32)| a.to_le_bytes().iter().zip(b.to_le_bytes()).any(|(a, b)| a.abs_diff(b) > far);
    a.len().abs_diff(b.len()) + a.iter().zip(b).filter(|x| differ(*x)).count()
}
