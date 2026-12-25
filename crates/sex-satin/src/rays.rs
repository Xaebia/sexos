// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! What rays are traced through: Vulkan's acceleration structures, built by the CPU.
//!
//! [`Device::create_shape`] makes a bottom level (triangles or boxes) and
//! [`Device::create_scene`] a top level of placed shapes; a shader's
//! `accelerationStructureEXT` binding takes [`Scene::buffer`]. Both are binary trees in
//! the layout that Bobbin's `shaders/lib/rays.comp` walks, split by the surface area
//! heuristic over 16 bins.
//!
//! The same buffer then holds the tree again as the GPU's ray tracing cores read it
//! ([`Cores`]), made from the first by joining nodes.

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
    /// Where in the buffer the ray tracing cores start.
    cores: u32,
    /// Only opaque triangles: the cores need no shader to decide.
    plain: bool,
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

/// The words of a tree: its nodes, its items, and the nodes and leaves of the ray tracing
/// cores, whose first word this returns too.
fn words(mut t: Tree, items: Vec<u32>, bounds: &[Bounds], leaves: Leaves, plain: bool) -> (Vec<u32>, usize) {
    let cores = Cores::join(&t, bounds, &leaves);
    // Where the items start, in bytes, is in the root.
    let items_at = t.nodes.len();
    t.nodes[15] = items_at as u32 * 4;
    let mut w = t.nodes;
    w.extend(items);
    w.resize(w.len().next_multiple_of(CORE_NODE_WORDS), 0);
    let at = w.len();
    w[14] = at as u32 * 4 | !plain as u32;
    w.extend(cores);
    (w, at)
}

/// What a tree's leaves are to the ray tracing cores.
enum Leaves<'a> {
    /// Corners of the triangles, in leaf order.
    Triangles(&'a [[[f32; 3]; 3]]),
    Boxes,
    /// Instances' words, in leaf order, but for their numbers.
    Instances(&'a [[u32; 16]]),
}

const CORE_NODE_WORDS: usize = 32;
/// Children of a node.
const CORE_WIDTH: usize = 12;

/// The tree as NVIDIA's ray tracing cores read it. Worked out on an RTX 3070 (x17 v621 to
/// v627) from the node layout Mesa published for Blackwell (MR 43624, MIT).
///
/// A node is 128 bytes: a kind (byte 0) and three exponents, where its boxes count from
/// (three floats), where its leaves start (8 bytes, the node's place among its siblings
/// in the highest four bits), where its parent and its first child are (in nodes, from
/// this one), and 12 children of 8 bytes: least and greatest x, y, z, a byte of ones, and
/// what it is. A box goes from `start + lo * step` to `start + (hi + 1) * step`, with
/// `step = 2^(exponent - 135)`. Children that are nodes, and those that are leaves, come one
/// after the other in the order of the node's list.
struct Cores;

/// Something a joined node may have as a child.
#[derive(Clone, Copy)]
enum Child {
    Node(usize),
    /// First and count in leaf order.
    Items(usize, usize),
}

impl Cores {
    fn join(t: &Tree, bounds: &[Bounds], leaves: &Leaves) -> Vec<u32> {
        let node = |n: usize, k: usize| -> Option<(Child, Bounds)> {
            let w = &t.nodes[n * NODE_WORDS..][..NODE_WORDS];
            let f = |i: usize| f32::from_bits(w[k * 6 + i]);
            let b = Bounds { min: [f(0), f(1), f(2)], max: [f(3), f(4), f(5)] };
            let c = match w[12 + k] {
                NOTHING => return None,
                l if l & LEAF != 0 => Child::Items(l as usize & 0xfff_ffff, (l as usize >> 28 & 7) + 1),
                l => Child::Node(l as usize),
            };
            Some((c, b))
        };
        let open = |c: Child| -> Vec<(Child, Bounds)> {
            match c {
                Child::Node(n) => [0, 1].into_iter().filter_map(|k| node(n, k)).collect(),
                Child::Items(at, n) => (at..at + n).map(|i| (Child::Items(i, 1), bounds[t.order[i] as usize])).collect(),
            }
        };
        // Joined nodes so far, each with its parent, its place there and its children; and
        // the leaves' order.
        let mut nodes = vec![(0usize, 15u32, vec![(Child::Node(0), Bounds::EMPTY)])];
        let mut first_leaf = Vec::new();
        let mut order: Vec<u32> = Vec::new();
        let mut first_child = Vec::new();
        let mut n = 0;
        while n < nodes.len() {
            let mut list = core::mem::take(&mut nodes[n].2);
            // The biggest child that can be opened is replaced with its own.
            loop {
                let inner = list.iter().enumerate().filter(|(_, c)| {
                    let more = match c.0 {
                        Child::Node(_) => 2,
                        Child::Items(_, n) => n,
                    };
                    more > 1 && list.len() - 1 + more <= CORE_WIDTH
                });
                let area = |b: &Bounds| if b.is_empty() { f32::INFINITY } else { b.area() };
                let Some(k) = inner.max_by(|a, b| area(&a.1 .1).total_cmp(&area(&b.1 .1))).map(|x| x.0) else { break };
                let c = list.swap_remove(k);
                list.extend(open(c.0));
            }
            first_leaf.push(order.len());
            first_child.push(nodes.len());
            for (k, (c, _)) in list.iter().enumerate() {
                match *c {
                    Child::Items(i, 1) => order.push(i as u32),
                    c => nodes.push((n, k as u32, open(c))),
                }
            }
            nodes[n].2 = list;
            n += 1;
        }

        let mut w = vec![0u32; nodes.len() * CORE_NODE_WORDS];
        let leaves_at = w.len();
        let (kind, leaf, leaf_words) = match leaves {
            Leaves::Triangles(_) => (0x60, 0x01, 32),
            Leaves::Boxes => (0x00, 0x41, 2),
            Leaves::Instances(_) => (0xa0, 0x41, 16),
        };
        for (n, (parent, place, list)) in nodes.iter().enumerate() {
            let at = n * CORE_NODE_WORDS;
            let mut all = Bounds::EMPTY;
            list.iter().for_each(|c| all.join(&c.1));
            let axes = [0, 1, 2].map(|k| Axis::over(all.min[k], all.max[k]));
            w[at] = kind | axes[0].exponent << 8 | axes[1].exponent << 16 | axes[2].exponent << 24;
            for k in 0..3 {
                w[at + 1 + k] = axes[k].start.to_bits();
            }
            // From this node, in bytes.
            w[at + 4] = ((leaves_at + first_leaf[n] * leaf_words - at) * 4) as u32;
            w[at + 5] = place << 28;
            w[at + 6] = (*parent as u32).wrapping_sub(n as u32);
            w[at + 7] = (first_child[n].min(nodes.len() - 1).max(n + 1) - n) as u32;
            for (k, (c, b)) in list.iter().enumerate() {
                let q = [0, 1, 2].map(|k| axes[k].steps(b.min[k], b.max[k]));
                let is = if matches!(c, Child::Items(_, 1)) { leaf } else { 0 };
                w[at + 8 + 2 * k] = q[0].0 | q[0].1 << 8 | q[1].0 << 16 | q[1].1 << 24;
                w[at + 9 + 2 * k] = q[2].0 | q[2].1 << 8 | 0xff << 16 | is << 24;
            }
        }
        for &i in &order {
            match leaves {
                Leaves::Triangles(p) => {
                    // Three whole corners, and how wide the fields of a packed one are: 32.
                    let mut block = [0u32; 32];
                    for (k, x) in p[i as usize].iter().flatten().enumerate() {
                        block[k] = x.to_bits();
                    }
                    block[30] = 1 << 31 | i;
                    block[31] = 0x2000_7fff;
                    w.extend(block);
                }
                Leaves::Boxes => w.extend([i, 0]),
                Leaves::Instances(words) => {
                    let mut l = words[i as usize];
                    l[1] = i + 1;
                    w.extend(l);
                }
            }
        }
        w
    }

    /// A list of boxes is named by its address, not from its node: `w` starts at `va`.
    fn place_boxes(w: &mut [u32], va: u64) {
        let nodes = w.iter().skip(4).step_by(CORE_NODE_WORDS);
        // The first list follows the last node.
        let count = nodes.clone().next().map_or(0, |&o| o as usize / 4 / CORE_NODE_WORDS);
        for n in 0..count {
            let at = n * CORE_NODE_WORDS;
            let list = va + (at * 4) as u64 + u64::from(w[at + 4]);
            w[at + 4] = (list >> 3) as u32;
            w[at + 5] = w[at + 5] & 0xf000_0000 | (list >> 35) as u32 & 0x1_ffff;
        }
    }
}

/// How a node counts along one axis.
struct Axis {
    start: f32,
    exponent: u32,
}

impl Axis {
    fn step(exponent: u32) -> f64 {
        f64::from_bits(u64::from(1023 + exponent - 135) << 52)
    }
    fn over(min: f32, max: f32) -> Axis {
        // Room for a step's rounding at both ends of what floats can say.
        let limit = |x: f32| x.clamp(-1e37, 1e37);
        let (start, end) = if min <= max { (limit(min), limit(max)) } else { (0.0, 0.0) };
        let wide = f64::from(end) - f64::from(start);
        let exponent = (1..255).find(|&e| Axis::step(e) * 255.0 >= wide).unwrap_or(255);
        Axis { start, exponent }
    }
    fn steps(&self, min: f32, max: f32) -> (u32, u32) {
        let step = Axis::step(self.exponent);
        let at = |x: f32| (f64::from(x) - f64::from(self.start)) / step;
        // Rounded outward; the greatest names the step that it is in.
        let lo = at(min) as u32;
        let (hi, whole) = (at(max), at(max) as u32);
        let hi = if f64::from(whole) < hi { whole } else { whole.saturating_sub(1) };
        (lo.min(255), hi.max(lo).min(255))
    }
}

struct ShapeWords {
    words: Vec<u32>,
    /// The first word for the ray tracing cores.
    cores: usize,
    bounds: Bounds,
    boxes: bool,
    plain: bool,
}

/// A bottom level's words and bounds.
fn shape_words(geometries: &[Geometry]) -> Result<ShapeWords, Error> {
    let boxes = geometries.iter().any(|g| matches!(g, Geometry::Boxes { .. }));
    if boxes && geometries.iter().any(|g| matches!(g, Geometry::Triangles { .. })) {
        // Nor does Vulkan have both in one.
        return Err(Error::Bindings);
    }
    let plain = geometries.iter().all(|g| matches!(g, Geometry::Triangles { opaque: true, .. }));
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
    let corner = |w: &[u32]| [0, 1, 2].map(|k| f32::from_bits(w[k]));
    let corners: Vec<[[f32; 3]; 3]> = t.order.iter().map(|&i| items[i as usize]).map(|w| [corner(&w), corner(&w[4..]), corner(&w[8..])]).collect();
    let items = t.order.iter().flat_map(|&i| items[i as usize]).collect();
    let leaves = if boxes { Leaves::Boxes } else { Leaves::Triangles(&corners) };
    let (words, cores) = words(t, items, &bounds, leaves, plain);
    Ok(ShapeWords { words, cores, bounds: all, boxes, plain })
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
fn scene_words(instances: &[Instance]) -> Vec<u32> {
    let (mut bounds, mut items): (Vec<Bounds>, Vec<[u32; INSTANCE_WORDS]>) = (Vec::new(), Vec::new());
    let mut leaves: Vec<[u32; 16]> = Vec::new();
    // Nothing that the cores leave to the shader.
    let mut plain = true;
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
        plain &= i.shape.plain && i.mask == 0xff && i.flags & !flags::NO_FACE_CULL == 0;
        let root = i.shape.buffer.va + u64::from(i.shape.cores);
        let mut leaf = [0u32; 16];
        (leaf[2], leaf[3]) = (root as u32, (root >> 32) as u32 | 0x0400_0000);
        // With 0x10 as well the cores skip no faces here, whatever the ray says.
        leaf[3] |= u32::from(i.flags & flags::NO_FACE_CULL != 0) << 28;
        leaf[4..].copy_from_slice(&w[..12]);
        leaves.push(leaf);
        bounds.push(world);
        items.push(w);
    }
    let t = tree(&bounds, 1);
    let leaves: Vec<[u32; 16]> = t.order.iter().map(|&i| leaves[i as usize]).collect();
    let items = t.order.iter().flat_map(|&i| items[i as usize]).collect();
    words(t, items, &bounds, Leaves::Instances(&leaves), plain).0
}

impl<Q: Queue> Device<Q> {
    /// `vkCmdBuildAccelerationStructuresKHR`, bottom level.
    pub fn create_shape(&mut self, geometries: &[Geometry]) -> Result<RayShape, Error> {
        let mut s = shape_words(geometries)?;
        let buffer = self.create_local_buffer(s.words.len() as u64 * 4)?;
        let cores = s.cores as u32 * 4;
        if s.boxes {
            Cores::place_boxes(&mut s.words[s.cores..], buffer.va + u64::from(cores));
        }
        self.write(&buffer, 0, &s.words)?;
        Ok(RayShape { buffer, bounds: s.bounds, cores, plain: s.plain })
    }

    /// The top level. The shapes must outlive it.
    pub fn create_scene(&mut self, instances: &[Instance]) -> Result<Scene, Error> {
        let words = scene_words(instances);
        let buffer = self.create_local_buffer(words.len() as u64 * 4)?;
        self.write(&buffer, 0, &words)?;
        Ok(Scene { buffer })
    }
}
