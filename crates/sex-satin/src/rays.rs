// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! What rays are traced through: Vulkan's acceleration structures, built by the CPU.
//!
//! [`Device::create_shape`] makes a bottom level (triangles or boxes) and
//! [`Device::create_scene`] a top level of placed shapes; a shader's
//! `accelerationStructureEXT` binding takes [`Scene::buffer`]. Both are binary trees in
//! the layout that Bobbin's `shaders/lib/rays.comp` walks, split by the surface area
//! heuristic over 16 bins.

use alloc::vec;
use alloc::vec::Vec;

use crate::device::{Buffer, Device, Error, Queue};

const NODE_WORDS: usize = 16;
const ITEM_WORDS: usize = 12;
const INSTANCE_WORDS: usize = 32;
const LEAF: u32 = 1 << 31;
const NOTHING: u32 = u32::MAX;
const ITEM_OPAQUE: u32 = 1 << 31;
const ITEM_BOX: u32 = 1 << 30;
/// Levels the walk can remember.
const MAX_DEPTH: u32 = 32;
const BINS: usize = 16;
/// Items in a leaf: a leaf's reference has three bits for one less.
const MAX_LEAF: usize = 4;

/// Bits of [`Instance::flags`], as `VkGeometryInstanceFlagBitsKHR`.
pub mod flags {
    pub const NO_FACE_CULL: u8 = 1;
    pub const FLIP_FACES: u8 = 2;
    pub const OPAQUE: u8 = 4;
    pub const NO_OPAQUE: u8 = 8;
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Bounds {
    pub const EMPTY: Bounds = Bounds { min: [f32::INFINITY; 3], max: [f32::NEG_INFINITY; 3] };

    fn add(&mut self, p: [f32; 3]) {
        for k in 0..3 {
            self.min[k] = self.min[k].min(p[k]);
            self.max[k] = self.max[k].max(p[k]);
        }
    }
    fn join(&mut self, b: &Bounds) {
        self.add(b.min);
        self.add(b.max);
    }
    fn is_empty(&self) -> bool {
        self.min[0] > self.max[0]
    }
    /// Half the surface.
    fn area(&self) -> f32 {
        if self.is_empty() {
            return 0.0;
        }
        let d = [0, 1, 2].map(|k| self.max[k] - self.min[k]);
        d[0] * d[1] + d[1] * d[2] + d[2] * d[0]
    }
    fn middle(&self, k: usize) -> f32 {
        0.5 * self.min[k] + 0.5 * self.max[k]
    }
}

pub enum Geometry<'a> {
    /// `indices`: three corners a triangle; without, every three vertices are one.
    Triangles { vertices: &'a [[f32; 3]], indices: Option<&'a [[u32; 3]]>, opaque: bool },
    /// Boxes in which the shader decides what is hit.
    Boxes { boxes: &'a [Bounds], opaque: bool },
}

/// A bottom level structure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayShape {
    pub buffer: Buffer,
    pub bounds: Bounds,
}

/// A shape placed in a scene.
#[derive(Clone, Copy, Debug)]
pub struct Instance<'a> {
    pub shape: &'a RayShape,
    /// Object to world: three rows of four.
    pub transform: [[f32; 4]; 3],
    /// 24 bits.
    pub custom: u32,
    pub mask: u8,
    /// 24 bits.
    pub sbt_offset: u32,
    pub flags: u8,
}

impl<'a> Instance<'a> {
    pub fn new(shape: &'a RayShape, transform: [[f32; 4]; 3]) -> Instance<'a> {
        Instance { shape, transform, custom: 0, mask: 0xff, sbt_offset: 0, flags: 0 }
    }
}

/// A top level structure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scene {
    pub buffer: Buffer,
}

/// A tree over things with these bounds: its nodes, and the things in leaf order.
struct Tree {
    nodes: Vec<u32>,
    order: Vec<u32>,
}

/// How far down a tree of `n` things split in halves goes.
fn halvings(n: usize) -> u32 {
    usize::BITS - n.saturating_sub(1).leading_zeros()
}

fn tree(bounds: &[Bounds], max_leaf: usize) -> Tree {
    let mut order: Vec<u32> = (0..bounds.len() as u32).collect();
    let mut nodes = vec![0u32; NODE_WORDS];
    // (first, count, the node, its depth): what is still to be split in two.
    let mut todo = vec![(0usize, order.len(), 0usize, 1u32)];
    while let Some((first, n, node, depth)) = todo.pop() {
        let mid = if n <= 1 { n } else { split(bounds, &mut order[first..first + n], depth) };
        let mut boxes = [Bounds::EMPTY; 2];
        for (k, (at, n)) in [(first, mid), (first + mid, n - mid)].into_iter().enumerate() {
            for &i in &order[at..at + n] {
                boxes[k].join(&bounds[i as usize]);
            }
            let link = if n == 0 {
                NOTHING
            } else if n == 1 || n <= max_leaf && !worth_splitting(bounds, &order[at..at + n], &boxes[k]) {
                LEAF | (n as u32 - 1) << 28 | at as u32
            } else {
                let child = nodes.len() / NODE_WORDS;
                nodes.resize(nodes.len() + NODE_WORDS, 0);
                nodes[child * NODE_WORDS + 14] = node as u32;
                todo.push((at, n, child, depth + 1));
                child as u32
            };
            nodes[node * NODE_WORDS + 12 + k] = link;
        }
        let [a, b] = boxes;
        let w = [a.min[0], a.min[1], a.min[2], a.max[0], a.max[1], a.max[2], b.min[0], b.min[1], b.min[2], b.max[0], b.max[1], b.max[2]];
        for (k, w) in w.into_iter().enumerate() {
            nodes[node * NODE_WORDS + k] = w.to_bits();
        }
    }
    Tree { nodes, order }
}

/// Whether two boxes instead of one save more tests of items than the extra node costs.
fn worth_splitting(bounds: &[Bounds], items: &[u32], all: &Bounds) -> bool {
    best_split(bounds, items).is_some_and(|(cost, ..)| cost + all.area() < items.len() as f32 * all.area())
}

/// Reorders `items` into two groups, neither empty, and returns the first one's size.
fn split(bounds: &[Bounds], items: &mut [u32], depth: u32) -> usize {
    let n = items.len();
    // Deep already: halves from here on, which always fit.
    let deep = depth + halvings(n) >= MAX_DEPTH;
    if let (false, Some((_, axis, limit))) = (deep, best_split(bounds, items)) {
        let mut mid = 0;
        for i in 0..n {
            if bounds[items[i] as usize].middle(axis) < limit {
                items.swap(i, mid);
                mid += 1;
            }
        }
        if mid > 0 && mid < n {
            return mid;
        }
    }
    n / 2
}

/// The cheapest of the splits between bins: (cost, axis, where).
fn best_split(bounds: &[Bounds], items: &[u32]) -> Option<(f32, usize, f32)> {
    let mut middles = Bounds::EMPTY;
    for &i in items {
        let b = &bounds[i as usize];
        middles.add([0, 1, 2].map(|k| b.middle(k)));
    }
    let mut best: Option<(f32, usize, f32)> = None;
    for axis in 0..3 {
        let (low, wide) = (middles.min[axis], middles.max[axis] - middles.min[axis]);
        if !(wide > 0.0 && wide.is_finite()) {
            continue;
        }
        let limit = |k: usize| low + wide * k as f32 / BINS as f32;
        let mut bins = [(Bounds::EMPTY, 0u32); BINS];
        for &i in items {
            let b = &bounds[i as usize];
            let m = b.middle(axis);
            let mut k = (((m - low) / wide * BINS as f32) as usize).min(BINS - 1);
            // The same side of every limit as `split` will put it.
            while k > 0 && m < limit(k) {
                k -= 1;
            }
            while k + 1 < BINS && m >= limit(k + 1) {
                k += 1;
            }
            bins[k].0.join(b);
            bins[k].1 += 1;
        }
        let mut right = [(0.0f32, 0u32); BINS];
        let (mut b, mut n) = (Bounds::EMPTY, 0);
        for k in (1..BINS).rev() {
            if bins[k].1 > 0 {
                b.join(&bins[k].0);
            }
            n += bins[k].1;
            right[k] = (b.area() * n as f32, n);
        }
        let (mut b, mut n) = (Bounds::EMPTY, 0);
        for k in 1..BINS {
            if bins[k - 1].1 > 0 {
                b.join(&bins[k - 1].0);
            }
            n += bins[k - 1].1;
            let cost = b.area() * n as f32 + right[k].0;
            if n > 0 && right[k].1 > 0 && best.map_or(true, |x| cost < x.0) {
                best = Some((cost, axis, limit(k)));
            }
        }
    }
    best
}

/// The words of a tree: its nodes, then its items.
fn words(mut t: Tree, items: Vec<u32>) -> Vec<u32> {
    // Where the items start, in bytes, is in the root.
    t.nodes[15] = t.nodes.len() as u32 * 4;
    t.nodes.extend(items);
    t.nodes
}

/// A bottom level's words and bounds.
pub fn shape_words(geometries: &[Geometry]) -> Result<(Vec<u32>, Bounds), Error> {
    let (mut bounds, mut items): (Vec<Bounds>, Vec<[u32; ITEM_WORDS]>) = (Vec::new(), Vec::new());
    let mut item = |b: Bounds, p: [[f32; 3]; 3], primitive: usize, geometry: u32| {
        // Not a number anywhere: Vulkan calls it inactive.
        if p.iter().flatten().any(|x| x.is_nan()) {
            return;
        }
        let [a, b0, c] = p.map(|p| p.map(f32::to_bits));
        bounds.push(b);
        items.push([a[0], a[1], a[2], primitive as u32, b0[0], b0[1], b0[2], geometry, c[0], c[1], c[2], 0]);
    };
    for (g, geometry) in geometries.iter().enumerate() {
        let bits = |opaque: bool| g as u32 | if opaque { ITEM_OPAQUE } else { 0 };
        match *geometry {
            Geometry::Triangles { vertices, indices, opaque } => {
                let n = indices.map_or(vertices.len() / 3, <[_]>::len);
                for i in 0..n {
                    let at = indices.map_or([0, 1, 2].map(|k| 3 * i + k), |x| x[i].map(|v| v as usize));
                    let mut p = [[0.0; 3]; 3];
                    for (p, at) in p.iter_mut().zip(at) {
                        *p = *vertices.get(at).ok_or(Error::Bindings)?;
                    }
                    let mut b = Bounds::EMPTY;
                    p.iter().for_each(|&p| b.add(p));
                    item(b, p, i, bits(opaque));
                }
            }
            Geometry::Boxes { boxes, opaque } => {
                for (i, b) in boxes.iter().enumerate() {
                    item(*b, [b.min, b.max, [0.0; 3]], i, bits(opaque) | ITEM_BOX);
                }
            }
        }
    }
    if items.len() >= 1 << 28 || geometries.len() >= 1 << 24 {
        return Err(Error::TooLong);
    }
    let mut all = Bounds::EMPTY;
    bounds.iter().for_each(|b| all.join(b));
    let t = tree(&bounds, MAX_LEAF);
    let items = t.order.iter().flat_map(|&i| items[i as usize]).collect();
    Ok((words(t, items), all))
}

/// The inverse of a transform, or `None` if it flattens space.
pub fn inverse(m: &[[f32; 4]; 3]) -> Option<[[f32; 4]; 3]> {
    let m = m.map(|r| r.map(f64::from));
    let minor = |r: usize, c: usize| {
        let (r0, r1, c0, c1) = ((r + 1) % 3, (r + 2) % 3, (c + 1) % 3, (c + 2) % 3);
        m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0]
    };
    let det = m[0][0] * minor(0, 0) + m[0][1] * minor(0, 1) + m[0][2] * minor(0, 2);
    if det == 0.0 || !det.is_finite() {
        return None;
    }
    let mut out = [[0f32; 4]; 3];
    for r in 0..3 {
        let row = [0, 1, 2].map(|c| minor(c, r) / det);
        for c in 0..3 {
            out[r][c] = row[c] as f32;
        }
        out[r][3] = -(row[0] * m[0][3] + row[1] * m[1][3] + row[2] * m[2][3]) as f32;
    }
    Some(out)
}

/// A top level's words.
pub fn scene_words(instances: &[Instance]) -> Vec<u32> {
    let (mut bounds, mut items): (Vec<Bounds>, Vec<[u32; INSTANCE_WORDS]>) = (Vec::new(), Vec::new());
    for (id, i) in instances.iter().enumerate() {
        let b = i.shape.bounds;
        // Empty or flattened: nothing to hit.
        let (false, Some(back)) = (b.is_empty(), inverse(&i.transform)) else { continue };
        let mut world = Bounds::EMPTY;
        for corner in 0..8 {
            let p = [0, 1, 2].map(|k| if corner >> k & 1 == 0 { b.min[k] } else { b.max[k] });
            for r in 0..3 {
                let t = &i.transform[r];
                let x = t[0] * p[0] + t[1] * p[1] + t[2] * p[2] + t[3];
                let abs = |x: f32| if x < 0.0 { -x } else { x };
                // The rounding here, and that of the ray on its way into the shape.
                let slack = (abs(t[0] * p[0]) + abs(t[1] * p[1]) + abs(t[2] * p[2]) + abs(t[3])) * 1e-6;
                world.min[r] = world.min[r].min(x - slack);
                world.max[r] = world.max[r].max(x + slack);
            }
        }
        let mut w = [0u32; INSTANCE_WORDS];
        for (k, x) in back.iter().chain(&i.transform).flatten().enumerate() {
            w[k] = x.to_bits();
        }
        (w[24], w[25]) = (i.shape.buffer.va as u32, (i.shape.buffer.va >> 32) as u32);
        w[26] = i.custom & 0xff_ffff | (i.mask as u32) << 24;
        w[27] = i.sbt_offset & 0xff_ffff | (i.flags as u32) << 24;
        w[28] = id as u32;
        bounds.push(world);
        items.push(w);
    }
    let t = tree(&bounds, 1);
    let items = t.order.iter().flat_map(|&i| items[i as usize]).collect();
    words(t, items)
}

impl<Q: Queue> Device<Q> {
    /// `vkCmdBuildAccelerationStructuresKHR`, bottom level.
    pub fn create_shape(&mut self, geometries: &[Geometry]) -> Result<RayShape, Error> {
        let (words, bounds) = shape_words(geometries)?;
        Ok(RayShape { buffer: self.create_tree(&words)?, bounds })
    }

    /// The top level. The shapes must outlive it.
    pub fn create_scene(&mut self, instances: &[Instance]) -> Result<Scene, Error> {
        Ok(Scene { buffer: self.create_tree(&scene_words(instances))? })
    }

    fn create_tree(&mut self, words: &[u32]) -> Result<Buffer, Error> {
        let b = self.create_buffer(words.len() as u64 * 4)?;
        self.write(&b, 0, words)?;
        Ok(b)
    }
}
