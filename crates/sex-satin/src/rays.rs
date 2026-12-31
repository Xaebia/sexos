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

    #[inline(always)]
    fn is_empty(&self) -> bool {
        self.min[0] > self.max[0]
    }
}

/// 16-byte-aligned 4-lane AABB so every `join`/`add` auto-vectorizes cleanly to two
/// 128-bit SIMD `min`/`max` instructions with lane 3 always finite (`0.0`).
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Aabb4 {
    min: [f32; 4],
    max: [f32; 4],
}

impl Aabb4 {
    const EMPTY: Aabb4 = Aabb4 { min: [f32::INFINITY; 4], max: [f32::NEG_INFINITY; 4] };

    #[inline(always)]
    fn new(min: [f32; 3], max: [f32; 3]) -> Self {
        Self {
            min: [min[0], min[1], min[2], 0.0],
            max: [max[0], max[1], max[2], 0.0],
        }
    }

    #[inline(always)]
    fn to_bounds(&self) -> Bounds {
        Bounds {
            min: [self.min[0], self.min[1], self.min[2]],
            max: [self.max[0], self.max[1], self.max[2]],
        }
    }

    #[inline(always)]
    fn add_point(&mut self, p: [f32; 4]) {
        for k in 0..4 {
            self.min[k] = self.min[k].min(p[k]);
            self.max[k] = self.max[k].max(p[k]);
        }
    }

    #[inline(always)]
    fn join(&mut self, b: &Aabb4) {
        for k in 0..4 {
            self.min[k] = self.min[k].min(b.min[k]);
            self.max[k] = self.max[k].max(b.max[k]);
        }
    }

    #[inline(always)]
    fn is_empty(&self) -> bool {
        self.min[0] > self.max[0]
    }

    /// Branchless half surface area (returns `0.0` for empty/degenerate boxes).
    #[inline(always)]
    fn area(&self) -> f32 {
        let d0 = (self.max[0] - self.min[0]).max(0.0);
        let d1 = (self.max[1] - self.min[1]).max(0.0);
        let d2 = (self.max[2] - self.min[2]).max(0.0);
        d0 * d1 + d1 * d2 + d2 * d0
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

/// Contiguous 48-byte 16-byte-aligned per-primitive record kept in leaf order so
/// SAH binning, Hoare partitioning, and RT-core packing stream linearly without
/// indirect `bounds[order[i]]` cache misses or subnormal FP lanes.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct PrimInfo {
    bounds: Aabb4,
    centroid: [f32; 3],
    index: u32,
}

impl PrimInfo {
    #[inline(always)]
    fn new(min: [f32; 3], max: [f32; 3], index: u32) -> Self {
        let centroid = [
            0.5 * min[0] + 0.5 * max[0],
            0.5 * min[1] + 0.5 * max[1],
            0.5 * min[2] + 0.5 * max[2],
        ];
        Self { bounds: Aabb4::new(min, max), centroid, index }
    }

    #[inline(always)]
    fn centroid4(&self) -> [f32; 4] {
        [self.centroid[0], self.centroid[1], self.centroid[2], 0.0]
    }
}

/// A tree over things with these bounds: its nodes, and the things in leaf order.
struct Tree {
    nodes: Vec<u32>,
    prims: Vec<PrimInfo>,
}

/// How far down a tree of `n` things split in halves goes.
#[inline(always)]
fn halvings(n: usize) -> u32 {
    usize::BITS - n.saturating_sub(1).leading_zeros()
}

#[inline(always)]
fn bin_index(m: f32, low: f32, scale: f32, max_bin: u32) -> usize {
    (((m - low) * scale) as u32).min(max_bin) as usize
}

#[derive(Clone, Copy)]
enum SplitPlan {
    Bin { axis: usize, low: f32, scale: f32, max_bin: u32, bin: usize },
    /// Exact centroid-sorted partition for `n <= 4`: bit `i` set => `slice[i]` goes left.
    ExactMask { mask: u8 },
}

#[inline(always)]
fn write_node_boxes(nodes: &mut [u32], node: usize, a: &Aabb4, b: &Aabb4) {
    let base = node * NODE_WORDS;
    let dst = &mut nodes[base..base + 12];
    dst[0] = a.min[0].to_bits();
    dst[1] = a.min[1].to_bits();
    dst[2] = a.min[2].to_bits();
    dst[3] = a.max[0].to_bits();
    dst[4] = a.max[1].to_bits();
    dst[5] = a.max[2].to_bits();
    dst[6] = b.min[0].to_bits();
    dst[7] = b.min[1].to_bits();
    dst[8] = b.min[2].to_bits();
    dst[9] = b.max[0].to_bits();
    dst[10] = b.max[1].to_bits();
    dst[11] = b.max[2].to_bits();
}

#[derive(Clone, Copy)]
struct BuildTask {
    first: usize,
    count: usize,
    parent: u32,
    /// `0` or `1` for child of `parent`; `2` for root node 0 (already allocated).
    side: u8,
    depth: u32,
    bounds: Aabb4,
    cbounds: Aabb4,
}

impl Tree {
    fn build(
        mut prims: Vec<PrimInfo>,
        root_bounds: Aabb4,
        root_cbounds: Aabb4,
        max_leaf: usize,
        out_capacity: usize,
    ) -> Tree {
        let total = prims.len();
        let min_nodes_words = if max_leaf == 1 {
            total.saturating_sub(1).max(1)
        } else {
            (total * 3 / 4).max(1)
        } * NODE_WORDS;
        let mut nodes = Vec::with_capacity(out_capacity.max(min_nodes_words));
        nodes.extend_from_slice(&[0u32; NODE_WORDS]);

        if total == 0 {
            write_node_boxes(&mut nodes, 0, &Aabb4::EMPTY, &Aabb4::EMPTY);
            nodes[12] = NOTHING;
            nodes[13] = NOTHING;
            return Tree { nodes, prims };
        }
        if total == 1 {
            write_node_boxes(&mut nodes, 0, &prims[0].bounds, &Aabb4::EMPTY);
            nodes[12] = LEAF;
            nodes[13] = NOTHING;
            return Tree { nodes, prims };
        }

        // Larger child is pushed first so DFS stack depth never exceeds ceil(log2(N)) <= 28.
        let mut stack = [BuildTask {
            first: 0,
            count: 0,
            parent: 0,
            side: 0,
            depth: 0,
            bounds: Aabb4::EMPTY,
            cbounds: Aabb4::EMPTY,
        }; 64];
        let mut sp = 1usize;
        stack[0] = BuildTask {
            first: 0,
            count: total,
            parent: 0,
            side: 2,
            depth: 1,
            bounds: root_bounds,
            cbounds: root_cbounds,
        };

        while sp > 0 {
            sp -= 1;
            let task = stack[sp];
            let first = task.first;
            let n = task.count;
            let deep = task.depth + halvings(n) >= MAX_DEPTH;
            let slice = &mut prims[first..first + n];

            let plan = if task.side != 2 && n <= max_leaf {
                let best = best_split(slice, &task.cbounds);
                let all_area = task.bounds.area();
                let worth = best.is_some_and(|(cost, _)| cost + all_area < (n as f32) * all_area);
                if !worth {
                    nodes[task.parent as usize * NODE_WORDS + 12 + task.side as usize] =
                        LEAF | ((n as u32 - 1) << 28) | first as u32;
                    continue;
                }
                if deep { None } else { best.map(|(_, p)| p) }
            } else if deep {
                None
            } else {
                best_split(slice, &task.cbounds).map(|(_, p)| p)
            };

            let node = if task.side == 2 {
                0usize
            } else {
                let child = nodes.len() / NODE_WORDS;
                nodes.extend_from_slice(&[0u32; NODE_WORDS]);
                nodes[child * NODE_WORDS + 14] = task.parent;
                nodes[task.parent as usize * NODE_WORDS + 12 + task.side as usize] = child as u32;
                child
            };

            let (mid, lb, lcb, rb, rcb) = partition_and_bound(slice, plan);
            write_node_boxes(&mut nodes, node, &lb, &rb);

            let left_n = mid;
            let right_n = n - mid;
            let child_depth = task.depth + 1;

            let left_is_node = if left_n == 0 {
                nodes[node * NODE_WORDS + 12] = NOTHING;
                false
            } else if left_n == 1 {
                nodes[node * NODE_WORDS + 12] = LEAF | first as u32;
                false
            } else {
                true
            };

            let right_is_node = if right_n == 0 {
                nodes[node * NODE_WORDS + 13] = NOTHING;
                false
            } else if right_n == 1 {
                nodes[node * NODE_WORDS + 13] = LEAF | (first + mid) as u32;
                false
            } else {
                true
            };

            let left_task = BuildTask {
                first,
                count: left_n,
                parent: node as u32,
                side: 0,
                depth: child_depth,
                bounds: lb,
                cbounds: lcb,
            };
            let right_task = BuildTask {
                first: first + mid,
                count: right_n,
                parent: node as u32,
                side: 1,
                depth: child_depth,
                bounds: rb,
                cbounds: rcb,
            };
            match (left_is_node, right_is_node) {
                (true, true) => {
                    if left_n >= right_n {
                        stack[sp] = left_task;
                        stack[sp + 1] = right_task;
                    } else {
                        stack[sp] = right_task;
                        stack[sp + 1] = left_task;
                    }
                    sp += 2;
                }
                (true, false) => {
                    stack[sp] = left_task;
                    sp += 1;
                }
                (false, true) => {
                    stack[sp] = right_task;
                    sp += 1;
                }
                (false, false) => {}
            }
        }

        Tree { nodes, prims }
    }
}

/// Partitions `slice` in-place according to `plan` (or `n / 2` fallback) while
/// accumulating both children's exact AABBs and centroid AABBs in the same pass.
#[inline]
fn partition_and_bound(slice: &mut [PrimInfo], plan: Option<SplitPlan>) -> (usize, Aabb4, Aabb4, Aabb4, Aabb4) {
    let n = slice.len();
    let mut lb = Aabb4::EMPTY;
    let mut lcb = Aabb4::EMPTY;
    let mut rb = Aabb4::EMPTY;
    let mut rcb = Aabb4::EMPTY;

    match plan {
        Some(SplitPlan::Bin { axis, low, scale, max_bin, bin }) => {
            let mut i = 0usize;
            let mut j = n;
            while i < j {
                let p = slice[i];
                let c = p.centroid4();
                if bin_index(c[axis], low, scale, max_bin) < bin {
                    lb.join(&p.bounds);
                    lcb.add_point(c);
                    i += 1;
                } else {
                    loop {
                        j -= 1;
                        if j == i {
                            rb.join(&p.bounds);
                            rcb.add_point(c);
                            break;
                        }
                        let q = slice[j];
                        let cq = q.centroid4();
                        if bin_index(cq[axis], low, scale, max_bin) < bin {
                            slice[i] = q;
                            slice[j] = p;
                            lb.join(&q.bounds);
                            lcb.add_point(cq);
                            rb.join(&p.bounds);
                            rcb.add_point(c);
                            i += 1;
                            break;
                        } else {
                            rb.join(&q.bounds);
                            rcb.add_point(cq);
                        }
                    }
                }
            }
            if i > 0 && i < n {
                return (i, lb, lcb, rb, rcb);
            }
            lb = Aabb4::EMPTY;
            lcb = Aabb4::EMPTY;
            rb = Aabb4::EMPTY;
            rcb = Aabb4::EMPTY;
        }
        Some(SplitPlan::ExactMask { mask }) => {
            if n == 2 {
                if (mask & 1) == 0 {
                    slice.swap(0, 1);
                }
                let pl = slice[0];
                let cl = pl.centroid4();
                lb = pl.bounds;
                lcb = Aabb4 { min: cl, max: cl };
                let pr = slice[1];
                let cr = pr.centroid4();
                rb = pr.bounds;
                rcb = Aabb4 { min: cr, max: cr };
                return (1, lb, lcb, rb, rcb);
            }
            let mut tmp = [slice[0]; 4];
            tmp[..n].copy_from_slice(slice);
            let mut li = 0usize;
            let mut ri = n;
            for k in 0..n {
                let p = tmp[k];
                let c = p.centroid4();
                if (mask >> k) & 1 != 0 {
                    slice[li] = p;
                    lb.join(&p.bounds);
                    lcb.add_point(c);
                    li += 1;
                } else {
                    ri -= 1;
                    slice[ri] = p;
                    rb.join(&p.bounds);
                    rcb.add_point(c);
                }
            }
            if li > 0 && li < n {
                return (li, lb, lcb, rb, rcb);
            }
            lb = Aabb4::EMPTY;
            lcb = Aabb4::EMPTY;
            rb = Aabb4::EMPTY;
            rcb = Aabb4::EMPTY;
        }
        None => {}
    }

    let mid = n / 2;
    for p in &slice[..mid] {
        lb.join(&p.bounds);
        lcb.add_point(p.centroid4());
    }
    for p in &slice[mid..] {
        rb.join(&p.bounds);
        rcb.add_point(p.centroid4());
    }
    (mid, lb, lcb, rb, rcb)
}

/// Exact register-sorted SAH for `n <= 4`, avoiding bin-array initialization and
/// eliminating binning quantization loss near the leaves.
#[inline]
fn best_split_small(slice: &[PrimInfo], cbounds: &Aabb4) -> Option<(f32, SplitPlan)> {
    let n = slice.len();
    if n == 2 {
        let splittable = (0..3).any(|a| {
            let w = cbounds.max[a] - cbounds.min[a];
            w > 0.0 && w.is_finite()
        });
        if !splittable {
            return None;
        }
        let cost = slice[0].bounds.area() + slice[1].bounds.area();
        return Some((cost, SplitPlan::ExactMask { mask: 0b01 }));
    }

    let mut best: Option<(f32, u8)> = None;
    if n == 3 {
        for axis in 0..3 {
            let w = cbounds.max[axis] - cbounds.min[axis];
            if !(w > 0.0 && w.is_finite()) {
                continue;
            }
            let mut idx = [0usize, 1, 2];
            let mut c = [slice[0].centroid[axis], slice[1].centroid[axis], slice[2].centroid[axis]];
            if c[0] > c[1] { c.swap(0, 1); idx.swap(0, 1); }
            if c[1] > c[2] { c.swap(1, 2); idx.swap(1, 2); }
            if c[0] > c[1] { c.swap(0, 1); idx.swap(0, 1); }

            let b0 = slice[idx[0]].bounds;
            let b1 = slice[idx[1]].bounds;
            let b2 = slice[idx[2]].bounds;
            if c[0] < c[1] {
                let mut rb = b1;
                rb.join(&b2);
                let cost = b0.area() + rb.area() * 2.0;
                if best.map_or(true, |x| cost < x.0) {
                    best = Some((cost, 1u8 << idx[0]));
                }
            }
            if c[1] < c[2] {
                let mut lb = b0;
                lb.join(&b1);
                let cost = lb.area() * 2.0 + b2.area();
                if best.map_or(true, |x| cost < x.0) {
                    best = Some((cost, (1u8 << idx[0]) | (1u8 << idx[1])));
                }
            }
        }
    } else {
        for axis in 0..3 {
            let w = cbounds.max[axis] - cbounds.min[axis];
            if !(w > 0.0 && w.is_finite()) {
                continue;
            }
            let mut idx = [0usize, 1, 2, 3];
            let mut c = [
                slice[0].centroid[axis],
                slice[1].centroid[axis],
                slice[2].centroid[axis],
                slice[3].centroid[axis],
            ];
            if c[0] > c[1] { c.swap(0, 1); idx.swap(0, 1); }
            if c[2] > c[3] { c.swap(2, 3); idx.swap(2, 3); }
            if c[0] > c[2] { c.swap(0, 2); idx.swap(0, 2); }
            if c[1] > c[3] { c.swap(1, 3); idx.swap(1, 3); }
            if c[1] > c[2] { c.swap(1, 2); idx.swap(1, 2); }

            let b0 = slice[idx[0]].bounds;
            let b1 = slice[idx[1]].bounds;
            let b2 = slice[idx[2]].bounds;
            let b3 = slice[idx[3]].bounds;
            let mut r2 = b2;
            r2.join(&b3);
            let mut r1 = b1;
            r1.join(&r2);

            if c[0] < c[1] {
                let cost = b0.area() + r1.area() * 3.0;
                if best.map_or(true, |x| cost < x.0) {
                    best = Some((cost, 1u8 << idx[0]));
                }
            }
            let mut l2 = b0;
            l2.join(&b1);
            if c[1] < c[2] {
                let cost = l2.area() * 2.0 + r2.area() * 2.0;
                if best.map_or(true, |x| cost < x.0) {
                    best = Some((cost, (1u8 << idx[0]) | (1u8 << idx[1])));
                }
            }
            if c[2] < c[3] {
                let mut l3 = l2;
                l3.join(&b2);
                let cost = l3.area() * 3.0 + b3.area();
                if best.map_or(true, |x| cost < x.0) {
                    best = Some((cost, (1u8 << idx[0]) | (1u8 << idx[1]) | (1u8 << idx[2])));
                }
            }
        }
    }
    best.map(|(cost, mask)| (cost, SplitPlan::ExactMask { mask }))
}

/// Single-pass 3-axis binned SAH sweep with `B` bins (`4` for `5..=8`, `8` for `9..=24`,
/// `16` for `n > 24`), keeping stack initialization proportional to subtree size.
#[inline]
fn best_split_binned<const B: usize>(slice: &[PrimInfo], cbounds: &Aabb4) -> Option<(f32, SplitPlan)> {
    let mut low = [0.0f32; 4];
    let mut scale = [0.0f32; 4];
    let mut valid = [false; 3];
    for axis in 0..3 {
        let lo = cbounds.min[axis];
        let wide = cbounds.max[axis] - lo;
        if wide > 0.0 && wide.is_finite() {
            let sc = B as f32 / wide;
            if sc.is_finite() && sc > 0.0 {
                low[axis] = lo;
                scale[axis] = sc;
                valid[axis] = true;
            }
        }
    }
    if !(valid[0] || valid[1] || valid[2]) {
        return None;
    }

    let max_bin = (B - 1) as u32;
    let mut bin_b = [[Aabb4::EMPTY; B]; 3];
    let mut bin_n = [[0u32; B]; 3];
    if valid[0] && valid[1] && valid[2] {
        for p in slice {
            let c = p.centroid4();
            let mut ks = [0u32; 4];
            for a in 0..4 {
                ks[a] = (((c[a] - low[a]) * scale[a]) as u32).min(max_bin);
            }
            let k0 = ks[0] as usize;
            let k1 = ks[1] as usize;
            let k2 = ks[2] as usize;
            bin_b[0][k0].join(&p.bounds);
            bin_n[0][k0] += 1;
            bin_b[1][k1].join(&p.bounds);
            bin_n[1][k1] += 1;
            bin_b[2][k2].join(&p.bounds);
            bin_n[2][k2] += 1;
        }
    } else {
        for axis in 0..3 {
            if !valid[axis] {
                continue;
            }
            let (lo, sc) = (low[axis], scale[axis]);
            let bb = &mut bin_b[axis];
            let bn = &mut bin_n[axis];
            for p in slice {
                let k = bin_index(p.centroid[axis], lo, sc, max_bin);
                bb[k].join(&p.bounds);
                bn[k] += 1;
            }
        }
    }

    let mut best: Option<(f32, SplitPlan)> = None;
    for axis in 0..3 {
        if !valid[axis] {
            continue;
        }
        let bb = &bin_b[axis];
        let bn = &bin_n[axis];
        let mut right_cost = [0.0f32; B];
        let mut right_count = [0u32; B];
        let (mut rb, mut rn) = (Aabb4::EMPTY, 0u32);
        for k in (1..B).rev() {
            let cnt = bn[k];
            if cnt > 0 {
                rb.join(&bb[k]);
                rn += cnt;
                right_cost[k] = rb.area() * rn as f32;
            } else if k + 1 < B {
                right_cost[k] = right_cost[k + 1];
            }
            right_count[k] = rn;
        }
        let (mut lb, mut ln) = (Aabb4::EMPTY, 0u32);
        for k in 1..B {
            let cnt = bn[k - 1];
            if cnt == 0 {
                continue;
            }
            lb.join(&bb[k - 1]);
            ln += cnt;
            let rcnt = right_count[k];
            if rcnt > 0 {
                let cost = lb.area() * ln as f32 + right_cost[k];
                if best.as_ref().map_or(true, |b| cost < b.0) {
                    best = Some((
                        cost,
                        SplitPlan::Bin { axis, low: low[axis], scale: scale[axis], max_bin, bin: k },
                    ));
                }
            }
        }
    }
    best
}

/// The cheapest split across all three axes.
#[inline]
fn best_split(slice: &[PrimInfo], cbounds: &Aabb4) -> Option<(f32, SplitPlan)> {
    match slice.len() {
        0..=4 => best_split_small(slice, cbounds),
        5..=8 => best_split_binned::<4>(slice, cbounds),
        9..=24 => best_split_binned::<8>(slice, cbounds),
        _ => best_split_binned::<BINS>(slice, cbounds),
    }
}

/// What a tree's leaves are to the ray tracing cores.
enum Leaves<'a> {
    /// Triangles read directly from the leaf-ordered items already written into `out[bin_node_words..]`.
    Triangles,
    Boxes,
    /// Instances' RT-core leaf words (indexed by original instance id), missing only `l[1]`.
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
    Node(u32),
    /// First and count in leaf order.
    Items(u32, u8),
}

#[derive(Clone, Copy)]
struct Slot {
    child: Child,
    bounds: Aabb4,
    area: f32,
    more: u8,
}

#[derive(Clone, Copy)]
struct QueueItem {
    parent: u32,
    place: u8,
    child: Child,
}

#[inline(always)]
fn slot_area(b: &Aabb4) -> f32 {
    if b.is_empty() { f32::INFINITY } else { b.area() }
}

#[inline(always)]
fn open_into(bin_nodes: &[u32], prims: &[PrimInfo], c: Child, list: &mut [Slot; CORE_WIDTH], len: &mut usize) {
    match c {
        Child::Node(n) => {
            let w = &bin_nodes[n as usize * NODE_WORDS..][..NODE_WORDS];
            for k in 0..2 {
                let link = w[12 + k];
                if link == NOTHING {
                    continue;
                }
                let (child, more) = if link & LEAF != 0 {
                    let cnt = ((link >> 28) & 7) as u8 + 1;
                    (Child::Items(link & 0x0fff_ffff, cnt), cnt)
                } else {
                    (Child::Node(link), 2u8)
                };
                let base = k * 6;
                let b = Aabb4::new(
                    [f32::from_bits(w[base]), f32::from_bits(w[base + 1]), f32::from_bits(w[base + 2])],
                    [f32::from_bits(w[base + 3]), f32::from_bits(w[base + 4]), f32::from_bits(w[base + 5])],
                );
                let area = if more > 1 { slot_area(&b) } else { 0.0 };
                list[*len] = Slot { child, bounds: b, area, more };
                *len += 1;
            }
        }
        Child::Items(at, count) => {
            let start = at as usize;
            let end = start + count as usize;
            for i in start..end {
                let b = prims[i].bounds;
                list[*len] = Slot { child: Child::Items(i as u32, 1), bounds: b, area: 0.0, more: 1 };
                *len += 1;
            }
        }
    }
}

impl Cores {
    /// Emits the 12-wide 128-byte RTX 3070 RT-core tree and its leaves directly into `out`,
    /// reading the binary BVH from `out[..bin_node_words]`. Zero per-node heap allocations.
    fn join_into(out: &mut Vec<u32>, bin_node_words: usize, prims: &[PrimInfo], leaves: &Leaves) {
        let cores_start = out.len();
        let n_prims = prims.len();
        let (kind, leaf_tag, leaf_words) = match leaves {
            Leaves::Triangles => (0x60u32, 0x01u32, 32usize),
            Leaves::Boxes => (0x00u32, 0x41u32, 2usize),
            Leaves::Instances(_) => (0xa0u32, 0x41u32, 16usize),
        };

        let mut queue = Vec::with_capacity((n_prims / 3).max(16));
        queue.push(QueueItem { parent: 0, place: 15, child: Child::Node(0) });
        let mut order: Vec<u32> = Vec::with_capacity(n_prims);

        let empty_slot = Slot { child: Child::Node(0), bounds: Aabb4::EMPTY, area: 0.0, more: 0 };
        let mut list = [empty_slot; CORE_WIDTH];

        let mut n = 0usize;
        while n < queue.len() {
            let item = queue[n];
            let mut len = 0usize;
            {
                let bin_nodes = &out[..bin_node_words];
                open_into(bin_nodes, prims, item.child, &mut list, &mut len);
                // The biggest child that can be opened is replaced with its own.
                while len < CORE_WIDTH {
                    let room = CORE_WIDTH + 1 - len;
                    let mut best_k = CORE_WIDTH;
                    let mut best_area = f32::NEG_INFINITY;
                    for k in 0..len {
                        let m = list[k].more as usize;
                        if m > 1 && m <= room {
                            let a = list[k].area;
                            if best_k == CORE_WIDTH || a >= best_area {
                                best_k = k;
                                best_area = a;
                            }
                        }
                    }
                    if best_k == CORE_WIDTH {
                        break;
                    }
                    let c = list[best_k].child;
                    len -= 1;
                    list[best_k] = list[len];
                    open_into(bin_nodes, prims, c, &mut list, &mut len);
                }
            }

            let first_leaf_n = order.len() as u32;
            let first_child_n = queue.len() as u32;

            let mut all = Aabb4::EMPTY;
            for k in 0..len {
                let slot = list[k];
                all.join(&slot.bounds);
                if slot.more == 1 {
                    if let Child::Items(i, _) = slot.child {
                        order.push(i);
                    }
                } else {
                    queue.push(QueueItem { parent: n as u32, place: k as u8, child: slot.child });
                }
            }

            let ax0 = Axis::over(all.min[0], all.max[0]);
            let ax1 = Axis::over(all.min[1], all.max[1]);
            let ax2 = Axis::over(all.min[2], all.max[2]);

            let mut node_w = [0u32; CORE_NODE_WORDS];
            node_w[0] = kind | (ax0.exponent << 8) | (ax1.exponent << 16) | (ax2.exponent << 24);
            node_w[1] = ax0.start.to_bits();
            node_w[2] = ax1.start.to_bits();
            node_w[3] = ax2.start.to_bits();
            node_w[4] = first_leaf_n;
            node_w[5] = u32::from(item.place) << 28;
            node_w[6] = item.parent.wrapping_sub(n as u32);
            node_w[7] = first_child_n;

            for k in 0..len {
                let b = &list[k].bounds;
                let (q0l, q0h) = ax0.steps(b.min[0], b.max[0]);
                let (q1l, q1h) = ax1.steps(b.min[1], b.max[1]);
                let (q2l, q2h) = ax2.steps(b.min[2], b.max[2]);
                let is = if list[k].more == 1 { leaf_tag } else { 0 };
                node_w[8 + 2 * k] = q0l | (q0h << 8) | (q1l << 16) | (q1h << 24);
                node_w[9 + 2 * k] = q2l | (q2h << 8) | (0xff << 16) | (is << 24);
            }
            out.extend_from_slice(&node_w);
            n += 1;
        }

        let num_nodes = queue.len();
        let leaves_rel_words = num_nodes * CORE_NODE_WORDS;
        for i in 0..num_nodes {
            let at = cores_start + i * CORE_NODE_WORDS;
            let first_leaf_n = out[at + 4] as usize;
            let first_child_n = out[at + 7] as usize;
            let node_rel_words = i * CORE_NODE_WORDS;
            // From this node, in bytes.
            out[at + 4] = ((leaves_rel_words + first_leaf_n * leaf_words - node_rel_words) * 4) as u32;
            out[at + 7] = (first_child_n.min(num_nodes - 1).max(i + 1) - i) as u32;
        }

        let leaves_start = out.len();
        match leaves {
            Leaves::Triangles => {
                // Stream directly from leaf-ordered items already in `out[bin_node_words..]`
                // for sequential L1/L2 locality and zero indirect `prims[i].index` lookups.
                out.resize(leaves_start + order.len() * 32, 0);
                let (head, tail) = out.split_at_mut(leaves_start);
                let items_buf = &head[bin_node_words..];
                for (dst, &i) in tail.chunks_exact_mut(32).zip(&order) {
                    let src = &items_buf[i as usize * ITEM_WORDS..][..ITEM_WORDS];
                    dst[0] = src[0];
                    dst[1] = src[1];
                    dst[2] = src[2];
                    dst[3] = src[4];
                    dst[4] = src[5];
                    dst[5] = src[6];
                    dst[6] = src[8];
                    dst[7] = src[9];
                    dst[8] = src[10];
                    dst[30] = (1 << 31) | i;
                    dst[31] = 0x2000_7fff;
                }
            }
            Leaves::Boxes => {
                out.reserve(order.len() * 2);
                for &i in &order {
                    out.extend_from_slice(&[i, 0]);
                }
            }
            Leaves::Instances(raw_leaves) => {
                out.reserve(order.len() * 16);
                for &i in &order {
                    let orig = prims[i as usize].index as usize;
                    let mut l = raw_leaves[orig];
                    l[1] = i + 1;
                    out.extend_from_slice(&l);
                }
            }
        }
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
    start_f64: f64,
    inv_step: f64,
    exponent: u32,
}

impl Axis {
    #[inline(always)]
    fn step(exponent: u32) -> f64 {
        f64::from_bits(u64::from(1023 + exponent - 135) << 52)
    }
    #[inline(always)]
    fn inv_step(exponent: u32) -> f64 {
        f64::from_bits(u64::from(1023 + 135 - exponent) << 52)
    }
    #[inline(always)]
    fn over(min: f32, max: f32) -> Axis {
        // Room for a step's rounding at both ends of what floats can say.
        let limit = |x: f32| x.clamp(-1e37, 1e37);
        let (start, end) = if min <= max { (limit(min), limit(max)) } else { (0.0, 0.0) };
        let start_f64 = f64::from(start);
        let wide = f64::from(end) - start_f64;
        let exponent = if wide <= 0.0 {
            1
        } else {
            let q = wide * (1.0 / 255.0);
            let p = ((q.to_bits() >> 52) & 0x7ff) as i32 - 1023;
            let mut e = (p + 135).clamp(1, 255) as u32;
            while e > 1 && Axis::step(e - 1) * 255.0 >= wide {
                e -= 1;
            }
            while e < 255 && Axis::step(e) * 255.0 < wide {
                e += 1;
            }
            e
        };
        Axis { start, start_f64, inv_step: Axis::inv_step(exponent), exponent }
    }
    #[inline(always)]
    fn steps(&self, min: f32, max: f32) -> (u32, u32) {
        // Dividing by exact power-of-two `step = 2^(e - 135)` is bit-identical to
        // multiplying by exact power-of-two `inv_step = 2^(135 - e)`.
        let lo = ((f64::from(min) - self.start_f64) * self.inv_step) as u32;
        let hi_f = (f64::from(max) - self.start_f64) * self.inv_step;
        let whole = hi_f as u32;
        let hi = whole.saturating_sub(u32::from(f64::from(whole) >= hi_f));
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

#[inline(always)]
fn any_nan_3(p: [f32; 3]) -> bool {
    p[0].is_nan() | p[1].is_nan() | p[2].is_nan()
}

/// A bottom level's words and bounds.
fn shape_words(geometries: &[Geometry]) -> Result<ShapeWords, Error> {
    let boxes = geometries.iter().any(|g| matches!(g, Geometry::Boxes { .. }));
    if boxes && geometries.iter().any(|g| matches!(g, Geometry::Triangles { .. })) {
        // Nor does Vulkan have both in one.
        return Err(Error::Bindings);
    }
    let plain = geometries.iter().all(|g| matches!(g, Geometry::Triangles { opaque: true, .. }));

    let total_est: usize = geometries
        .iter()
        .map(|g| match *g {
            Geometry::Triangles { vertices, indices, .. } => indices.map_or(vertices.len() / 3, <[_]>::len),
            Geometry::Boxes { boxes, .. } => boxes.len(),
        })
        .sum();
    let mut prims: Vec<PrimInfo> = Vec::with_capacity(total_est);
    let mut raw_items: Vec<[u32; ITEM_WORDS]> = Vec::with_capacity(total_est);
    let mut all = Aabb4::EMPTY;
    let mut root_cbounds = Aabb4::EMPTY;

    for (g, geometry) in geometries.iter().enumerate() {
        let bits = |opaque: bool| g as u32 | if opaque { ITEM_OPAQUE } else { 0 };
        match *geometry {
            Geometry::Triangles { vertices, indices, opaque } => {
                let geom_bits = bits(opaque);
                if let Some(indices) = indices {
                    for (i, &idx) in indices.iter().enumerate() {
                        let p0 = *vertices.get(idx[0] as usize).ok_or(Error::Bindings)?;
                        let p1 = *vertices.get(idx[1] as usize).ok_or(Error::Bindings)?;
                        let p2 = *vertices.get(idx[2] as usize).ok_or(Error::Bindings)?;
                        if any_nan_3(p0) | any_nan_3(p1) | any_nan_3(p2) {
                            continue;
                        }
                        let min = [
                            p0[0].min(p1[0]).min(p2[0]),
                            p0[1].min(p1[1]).min(p2[1]),
                            p0[2].min(p1[2]).min(p2[2]),
                        ];
                        let max = [
                            p0[0].max(p1[0]).max(p2[0]),
                            p0[1].max(p1[1]).max(p2[1]),
                            p0[2].max(p1[2]).max(p2[2]),
                        ];
                        let info = PrimInfo::new(min, max, raw_items.len() as u32);
                        all.join(&info.bounds);
                        root_cbounds.add_point(info.centroid4());
                        prims.push(info);
                        raw_items.push([
                            p0[0].to_bits(), p0[1].to_bits(), p0[2].to_bits(), i as u32,
                            p1[0].to_bits(), p1[1].to_bits(), p1[2].to_bits(), geom_bits,
                            p2[0].to_bits(), p2[1].to_bits(), p2[2].to_bits(), 0,
                        ]);
                    }
                } else {
                    for (i, tri) in vertices.chunks_exact(3).enumerate() {
                        let (p0, p1, p2) = (tri[0], tri[1], tri[2]);
                        if any_nan_3(p0) | any_nan_3(p1) | any_nan_3(p2) {
                            continue;
                        }
                        let min = [
                            p0[0].min(p1[0]).min(p2[0]),
                            p0[1].min(p1[1]).min(p2[1]),
                            p0[2].min(p1[2]).min(p2[2]),
                        ];
                        let max = [
                            p0[0].max(p1[0]).max(p2[0]),
                            p0[1].max(p1[1]).max(p2[1]),
                            p0[2].max(p1[2]).max(p2[2]),
                        ];
                        let info = PrimInfo::new(min, max, raw_items.len() as u32);
                        all.join(&info.bounds);
                        root_cbounds.add_point(info.centroid4());
                        prims.push(info);
                        raw_items.push([
                            p0[0].to_bits(), p0[1].to_bits(), p0[2].to_bits(), i as u32,
                            p1[0].to_bits(), p1[1].to_bits(), p1[2].to_bits(), geom_bits,
                            p2[0].to_bits(), p2[1].to_bits(), p2[2].to_bits(), 0,
                        ]);
                    }
                }
            }
            Geometry::Boxes { boxes, opaque } => {
                let geom_bits = bits(opaque) | ITEM_BOX;
                for (i, &b) in boxes.iter().enumerate() {
                    if any_nan_3(b.min) | any_nan_3(b.max) {
                        continue;
                    }
                    let info = PrimInfo::new(b.min, b.max, raw_items.len() as u32);
                    all.join(&info.bounds);
                    root_cbounds.add_point(info.centroid4());
                    prims.push(info);
                    raw_items.push([
                        b.min[0].to_bits(), b.min[1].to_bits(), b.min[2].to_bits(), i as u32,
                        b.max[0].to_bits(), b.max[1].to_bits(), b.max[2].to_bits(), geom_bits,
                        0, 0, 0, 0,
                    ]);
                }
            }
        }
    }
    if raw_items.len() >= 1 << 28 || geometries.len() >= 1 << 24 {
        return Err(Error::TooLong);
    }

    let n_prims = prims.len();
    let leaf_words = if boxes { 2 } else { 32 };
    let est_total = (n_prims * 3 / 4).max(1) * NODE_WORDS
        + n_prims * ITEM_WORDS
        + CORE_NODE_WORDS
        + (n_prims / 3 + 16).max(1) * CORE_NODE_WORDS
        + n_prims * leaf_words;

    let t = Tree::build(prims, all, root_cbounds, MAX_LEAF, est_total);
    let bin_node_words = t.nodes.len();
    let items_words = n_prims * ITEM_WORDS;
    let cores_at = (bin_node_words + items_words).next_multiple_of(CORE_NODE_WORDS);

    let mut out = t.nodes;
    // Where the items start, in bytes, is in the root.
    out[15] = bin_node_words as u32 * 4;
    for p in &t.prims {
        out.extend_from_slice(&raw_items[p.index as usize]);
    }
    out.resize(cores_at, 0);
    out[14] = cores_at as u32 * 4 | !plain as u32;

    let leaves = if boxes { Leaves::Boxes } else { Leaves::Triangles };
    Cores::join_into(&mut out, bin_node_words, &t.prims, &leaves);
    Ok(ShapeWords { words: out, cores: cores_at, bounds: all.to_bounds(), boxes, plain })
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

#[inline(always)]
fn f32_abs(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7fff_ffff)
}

/// A top level's words.
fn scene_words(instances: &[Instance]) -> Vec<u32> {
    let cap = instances.len();
    let mut prims: Vec<PrimInfo> = Vec::with_capacity(cap);
    let mut raw_items: Vec<[u32; INSTANCE_WORDS]> = Vec::with_capacity(cap);
    let mut raw_leaves: Vec<[u32; 16]> = Vec::with_capacity(cap);
    let mut all = Aabb4::EMPTY;
    let mut root_cbounds = Aabb4::EMPTY;
    // Nothing that the cores leave to the shader.
    let mut plain = true;
    for (id, i) in instances.iter().enumerate() {
        let b = i.shape.bounds;
        // Empty or flattened: nothing to hit.
        let (false, Some(back)) = (b.is_empty(), inverse(&i.transform)) else { continue };
        let mut wmin = [0.0f32; 3];
        let mut wmax = [0.0f32; 3];
        for r in 0..3 {
            let t = &i.transform[r];
            let a0 = t[0] * b.min[0];
            let b0 = t[0] * b.max[0];
            let a1 = t[1] * b.min[1];
            let b1 = t[1] * b.max[1];
            let a2 = t[2] * b.min[2];
            let b2 = t[2] * b.max[2];
            let lo = a0.min(b0) + a1.min(b1) + a2.min(b2) + t[3];
            let hi = a0.max(b0) + a1.max(b1) + a2.max(b2) + t[3];
            // The rounding here, and that of the ray on its way into the shape.
            let slack = (f32_abs(a0).max(f32_abs(b0))
                + f32_abs(a1).max(f32_abs(b1))
                + f32_abs(a2).max(f32_abs(b2))
                + f32_abs(t[3]))
                * 1e-6;
            wmin[r] = lo - slack;
            wmax[r] = hi + slack;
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
        let info = PrimInfo::new(wmin, wmax, raw_items.len() as u32);
        all.join(&info.bounds);
        root_cbounds.add_point(info.centroid4());
        prims.push(info);
        raw_leaves.push(leaf);
        raw_items.push(w);
    }

    let n_prims = prims.len();
    let est_total = n_prims.saturating_sub(1).max(1) * NODE_WORDS
        + n_prims * INSTANCE_WORDS
        + CORE_NODE_WORDS
        + (n_prims / 5 + 16).max(1) * CORE_NODE_WORDS
        + n_prims * 16;

    let t = Tree::build(prims, all, root_cbounds, 1, est_total);
    let bin_node_words = t.nodes.len();
    let items_words = n_prims * INSTANCE_WORDS;
    let cores_at = (bin_node_words + items_words).next_multiple_of(CORE_NODE_WORDS);

    let mut out = t.nodes;
    out[15] = bin_node_words as u32 * 4;
    for p in &t.prims {
        out.extend_from_slice(&raw_items[p.index as usize]);
    }
    out.resize(cores_at, 0);
    out[14] = cores_at as u32 * 4 | !plain as u32;

    Cores::join_into(&mut out, bin_node_words, &t.prims, &Leaves::Instances(&raw_leaves));
    out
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
