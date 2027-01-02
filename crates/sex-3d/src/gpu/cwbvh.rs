// SPDX-License-Identifier: GPL-3.0-only
//! Compressed 8-Wide BVH (`CWBVH` / BVH8), hardware RT-core ray-query shader
//! emission, and O(1) paged copy-on-write persistent sculpt mesh (`CowMesh`).
//!
//! References:
//! - Ylitie, Karras, Laine (2017), *"Efficient Incoherent Ray Traversal on GPUs
//!   Through Compressed Wide BVHs"* (80-byte quantized 8-wide BVH layout).

use crate::gpu::pack::{GpuBvhNode, GpuTri};
use crate::math::{Aabb, Vec3};
use crate::mesh::{Face, Mesh};
use std::sync::Arc;

// ============================================================================
// 1. Compressed 8-Wide BVH (Ylitie et al. 2017 — exact 80-byte node layout)
// ============================================================================

/// 80-byte compressed 8-wide BVH node (Ylitie et al. 2017).
///
/// Each child slot `s in 0..8` stores an 8-bit quantized AABB relative to the
/// parent origin `p` and per-axis power-of-2 scale `step[a] = 2^(e[a] - 127)`:
///
/// - `lo[a] = p[a] + qlo[a][s] as f32 * step[a]`
/// - `hi[a] = p[a] + qhi[a][s] as f32 * step[a]`
///
/// Child slot metadata in `meta[s]`:
/// - Empty slot: `0x00`
/// - Inner child (`(imask >> s) & 1 != 0`): `0x20 | inner_offset`, indexing
///   `nodes[child_base_idx + (meta[s] & 0x1F)]`
/// - Leaf child (`(imask >> s) & 1 == 0 && meta[s] != 0`):
///   `(tri_count << 5) | tri_offset`, indexing
///   `tris[tri_base_idx + tri_offset .. tri_base_idx + tri_offset + tri_count]`
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "gpu-wgpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct CwbvhNode {
    /// Parent AABB minimum corner (quantization origin).
    pub p: [f32; 3],
    /// Biased IEEE-754 power-of-2 exponents per axis (`step = 2^(e - 127)`).
    pub e: [u8; 3],
    /// Bitmask of inner (non-leaf) children (`bit s == 1` => inner node).
    pub imask: u8,
    /// Base index into `Cwbvh::nodes` for inner children of this node.
    pub child_base_idx: u32,
    /// Base index into `Cwbvh::tris` for leaf triangles of this node.
    pub tri_base_idx: u32,
    /// Per-slot metadata: empty=`0x00`, inner=`0x20 | slot_offset`,
    /// leaf=`(tri_count << 5) | tri_offset`.
    pub meta: [u8; 8],
    /// Quantized lower X bounds for slots 0..8.
    pub qlo_x: [u8; 8],
    /// Quantized lower Y bounds for slots 0..8.
    pub qlo_y: [u8; 8],
    /// Quantized lower Z bounds for slots 0..8.
    pub qlo_z: [u8; 8],
    /// Quantized upper X bounds for slots 0..8.
    pub qhi_x: [u8; 8],
    /// Quantized upper Y bounds for slots 0..8.
    pub qhi_y: [u8; 8],
    /// Quantized upper Z bounds for slots 0..8.
    pub qhi_z: [u8; 8],
}

const _: () = assert!(std::mem::size_of::<CwbvhNode>() == 80);

/// Build statistics comparing the compressed 8-wide BVH against the binary SAH BVH.
#[derive(Clone, Copy, Debug, Default)]
pub struct CwbvhBuildStats {
    pub tri_count: usize,
    pub bvh2_node_count: usize,
    pub cwbvh_node_count: usize,
    pub bvh2_bytes: usize,
    pub cwbvh_bytes: usize,
    /// `bvh2_bytes / cwbvh_bytes` (> 1.0 means CWBVH8 uses less memory than BVH2).
    pub compression_ratio_vs_bvh2: f32,
    pub avg_children_per_node: f32,
    pub max_depth: usize,
}

/// Compressed 8-wide BVH acceleration structure ready for CPU or GPU traversal.
#[derive(Clone, Debug, Default)]
pub struct Cwbvh {
    pub nodes: Vec<CwbvhNode>,
    pub tris: Vec<GpuTri>,
    /// Maps each index in `self.tris` back to the original input triangle index.
    pub orig_tri_indices: Vec<u32>,
    pub bounds: Aabb,
}

/// Maximum triangles per leaf slot (8 slots * 3 tris = 24 <= 31 fits in 5-bit `tri_offset`).
const MAX_LEAF_TRIS: usize = 3;
const SAH_BINS: usize = 8;
/// Conservative upper-bound multiplier (PBRT `1 + 2*gamma(3)`) preventing ULP
/// false misses on coplanar/flat quantized AABBs and FMA slab rounding.
const ROBUST_TFAR_SCALE: f32 = 1.0 + 8.0 * f32::EPSILON;

/// Compact 32-byte binary BVH node.
/// Internal nodes have `count == 0` and children at `(first, first + 1)`.
/// Leaf nodes have `count > 0` and primitives at `prims[first..first + count]`.
#[derive(Clone, Copy, Debug)]
struct Bvh2Node {
    bounds: Aabb,
    first: u32,
    count: u32,
}

impl Bvh2Node {
    const EMPTY: Self = Self { bounds: Aabb::EMPTY, first: 0, count: 0 };
    #[inline(always)]
    fn is_inner(self) -> bool {
        self.count == 0
    }
}

/// Contiguous primitive record swapped in-place during BVH2 construction
/// (eliminates index-array gather indirection).
#[derive(Clone, Copy)]
struct PrimInfo {
    bounds: Aabb,
    /// `bounds.min + bounds.max` (2x centroid — avoids per-primitive `* 0.5`).
    centroid2: Vec3,
    orig_idx: u32,
}

#[inline(always)]
fn half_area(b: Aabb) -> f32 {
    let d = b.max - b.min;
    d.x * d.y + d.y * d.z + d.z * d.x
}

#[inline(always)]
fn tri_aabb(t: &GpuTri) -> Aabb {
    let v0 = Vec3::from_array(t.v0);
    let v1 = v0 + Vec3::from_array(t.e1);
    let v2 = v0 + Vec3::from_array(t.e2);
    Aabb { min: v0.min(v1).min(v2), max: v0.max(v1).max(v2) }
}

#[inline(always)]
fn exp_to_step(e: u8) -> f32 {
    // Note: when `e == 0`, `(0u32 << 23)` is exact `+0.0_f32` with zero branch.
    f32::from_bits((e as u32) << 23)
}

/// Exact power-of-2 reciprocal `1.0 / exp_to_step(e)` via IEEE-754 exponent negation.
#[inline(always)]
fn exp_to_inv_step(e: u8) -> f32 {
    if e == 0 {
        0.0
    } else if e <= 253 {
        f32::from_bits(((254 - e) as u32) << 23)
    } else {
        1.0 / exp_to_step(e)
    }
}

/// Choose the smallest IEEE-754 biased exponent `e` such that BOTH
/// `255.0 * step >= p_max - p_min` and `p_min + 255.0 * step >= p_max`.
#[inline]
fn compute_quant_exp(p_min: f32, p_max: f32) -> u8 {
    let extent = p_max - p_min;
    if extent <= 0.0 || !extent.is_finite() {
        return 0;
    }
    let scale = extent * (1.0 / 255.0);
    let mut e = if scale <= f32::MIN_POSITIVE {
        1u8
    } else {
        let bits = scale.to_bits();
        let exp = ((bits >> 23) & 0xFF) as u8;
        let mantissa = bits & 0x7F_FFFF;
        if mantissa == 0 {
            exp.clamp(1, 254)
        } else {
            exp.saturating_add(1).min(254)
        }
    };
    // Guard against FP rounding for both dequantized `(p + 255*step)` and FMA `(255*step >= extent)`.
    while e < 254 {
        let span = 255.0 * exp_to_step(e);
        if span >= extent && p_min + span >= p_max {
            break;
        }
        e += 1;
    }
    e
}

/// Conservatively quantize `[lo, hi]` onto `p + q * step`:
/// guarantees BOTH exact-offset (`qlo * step <= lo - p`, `qhi * step >= hi - p`)
/// and dequantized (`p + qlo * step <= lo`, `p + qhi * step >= hi`) enclosure.
#[inline(always)]
fn quantize_bounds_axis(p: f32, step: f32, inv_step: f32, lo: f32, hi: f32) -> (u8, u8) {
    if step == 0.0 {
        return (0, 0);
    }
    let dlo = lo - p;
    let dhi = hi - p;
    let mut qlo = (dlo * inv_step).floor().clamp(0.0, 255.0) as u8;
    let mut qhi = (dhi * inv_step).ceil().clamp(0.0, 255.0) as u8;
    while qlo > 0 && ((qlo as f32) * step > dlo || p + (qlo as f32) * step > lo) {
        qlo -= 1;
    }
    while qhi < 255 && ((qhi as f32) * step < dhi || p + (qhi as f32) * step < hi) {
        qhi += 1;
    }
    (qlo, qhi)
}

#[inline]
fn compute_range_bounds(prims: &[PrimInfo]) -> (Aabb, Aabb) {
    let mut b = Aabb::EMPTY;
    let mut cb = Aabb::EMPTY;
    for p in prims {
        b = b.union(p.bounds);
        cb.grow(p.centroid2);
    }
    (b, cb)
}

#[derive(Clone, Copy)]
struct SahBin {
    bounds: Aabb,
    count: u32,
}

impl SahBin {
    const EMPTY: Self = Self { bounds: Aabb::EMPTY, count: 0 };
}

fn build_bvh2_node(
    prims: &mut [PrimInfo],
    start: usize,
    end: usize,
    bounds: Aabb,
    centroid_bounds: Aabb,
    node_idx: usize,
    nodes: &mut Vec<Bvh2Node>,
) {
    let count = end - start;
    if count <= MAX_LEAF_TRIS {
        nodes[node_idx] = Bvh2Node { bounds, first: start as u32, count: count as u32 };
        return;
    }

    let cb_size = centroid_bounds.size();

    // Fast path for tiny internal nodes (4..=6 tris): CWBVH8 collapses these into
    // a single 8-wide node anyway, so splitting the longest centroid axis at its
    // midpoint avoids 24-bin SAH setup while preserving CWBVH8 quality.
    let (best_axis, split_pos, has_split) = if count <= 6 {
        let axis = if cb_size.x >= cb_size.y && cb_size.x >= cb_size.z {
            0
        } else if cb_size.y >= cb_size.z {
            1
        } else {
            2
        };
        if cb_size[axis] > 1e-12 {
            let pos = 0.5 * (centroid_bounds.min[axis] + centroid_bounds.max[axis]);
            (axis, pos, true)
        } else {
            (0, 0.0, false)
        }
    } else {
        // Single-pass 3-axis binned SAH across contiguous `prims[start..end]`.
        let scale_x = if cb_size.x > 1e-12 { SAH_BINS as f32 / cb_size.x } else { 0.0 };
        let scale_y = if cb_size.y > 1e-12 { SAH_BINS as f32 / cb_size.y } else { 0.0 };
        let scale_z = if cb_size.z > 1e-12 { SAH_BINS as f32 / cb_size.z } else { 0.0 };

        if scale_x == 0.0 && scale_y == 0.0 && scale_z == 0.0 {
            (0, 0.0, false)
        } else {
            let min_cx = centroid_bounds.min.x;
            let min_cy = centroid_bounds.min.y;
            let min_cz = centroid_bounds.min.z;

            let mut bins = [[SahBin::EMPTY; SAH_BINS]; 3];

            for p in &prims[start..end] {
                let bx = (((p.centroid2.x - min_cx) * scale_x) as usize).min(SAH_BINS - 1);
                let bin_x = &mut bins[0][bx];
                bin_x.count += 1;
                bin_x.bounds = bin_x.bounds.union(p.bounds);

                let by = (((p.centroid2.y - min_cy) * scale_y) as usize).min(SAH_BINS - 1);
                let bin_y = &mut bins[1][by];
                bin_y.count += 1;
                bin_y.bounds = bin_y.bounds.union(p.bounds);

                let bz = (((p.centroid2.z - min_cz) * scale_z) as usize).min(SAH_BINS - 1);
                let bin_z = &mut bins[2][bz];
                bin_z.count += 1;
                bin_z.bounds = bin_z.bounds.union(p.bounds);
            }

            let mut best_cost = f32::INFINITY;
            let mut b_axis = 0usize;
            let mut b_bin = 0usize;
            let scales = [scale_x, scale_y, scale_z];

            for axis in 0..3 {
                if scales[axis] == 0.0 {
                    continue;
                }
                let ax_bins = &bins[axis];
                let mut left_area = [0.0f32; SAH_BINS - 1];
                let mut left_count = [0u32; SAH_BINS - 1];
                let mut acc_b = Aabb::EMPTY;
                let mut acc_c = 0u32;
                for i in 0..(SAH_BINS - 1) {
                    let bin = ax_bins[i];
                    if bin.count > 0 {
                        acc_b = acc_b.union(bin.bounds);
                        acc_c += bin.count;
                    }
                    left_area[i] = if acc_c > 0 { half_area(acc_b) } else { 0.0 };
                    left_count[i] = acc_c;
                }

                let mut right_b = Aabb::EMPTY;
                let mut right_c = 0u32;
                for i in (1..SAH_BINS).rev() {
                    let bin = ax_bins[i];
                    if bin.count > 0 {
                        right_b = right_b.union(bin.bounds);
                        right_c += bin.count;
                    }
                    let l_c = left_count[i - 1];
                    if l_c > 0 && right_c > 0 {
                        let cost =
                            left_area[i - 1] * (l_c as f32) + half_area(right_b) * (right_c as f32);
                        if cost < best_cost {
                            best_cost = cost;
                            b_axis = axis;
                            b_bin = i;
                        }
                    }
                }
            }

            if best_cost.is_finite() {
                let pos = centroid_bounds.min[b_axis]
                    + (b_bin as f32) * (cb_size[b_axis] * (1.0 / SAH_BINS as f32));
                (b_axis, pos, true)
            } else {
                (0, 0.0, false)
            }
        }
    };

    // Two-sided Hoare partition in-place (50% fewer swaps than one-sided partition)
    // while simultaneously accumulating exact child bounds & centroid bounds.
    let (mid, left_bounds, left_cbounds, right_bounds, right_cbounds) = if has_split {
        let mut lb = Aabb::EMPTY;
        let mut lcb = Aabb::EMPTY;
        let mut rb = Aabb::EMPTY;
        let mut rcb = Aabb::EMPTY;
        let mut i = start;
        let mut j = end;
        loop {
            while i < j && prims[i].centroid2[best_axis] < split_pos {
                let p = prims[i];
                lb = lb.union(p.bounds);
                lcb.grow(p.centroid2);
                i += 1;
            }
            while i < j && prims[j - 1].centroid2[best_axis] >= split_pos {
                j -= 1;
                let q = prims[j];
                rb = rb.union(q.bounds);
                rcb.grow(q.centroid2);
            }
            if i >= j {
                break;
            }
            j -= 1;
            prims.swap(i, j);
            let p = prims[i];
            lb = lb.union(p.bounds);
            lcb.grow(p.centroid2);
            i += 1;
            let q = prims[j];
            rb = rb.union(q.bounds);
            rcb.grow(q.centroid2);
        }
        if i == start || i == end {
            let m = start + count / 2;
            let (lb2, lcb2) = compute_range_bounds(&prims[start..m]);
            let (rb2, rcb2) = compute_range_bounds(&prims[m..end]);
            (m, lb2, lcb2, rb2, rcb2)
        } else {
            (i, lb, lcb, rb, rcb)
        }
    } else {
        let m = start + count / 2;
        let (lb2, lcb2) = compute_range_bounds(&prims[start..m]);
        let (rb2, rcb2) = compute_range_bounds(&prims[m..end]);
        (m, lb2, lcb2, rb2, rcb2)
    };

    // Allocate left & right children contiguously at (left_idx, left_idx + 1).
    let left_idx = nodes.len();
    nodes.push(Bvh2Node::EMPTY);
    nodes.push(Bvh2Node::EMPTY);
    nodes[node_idx] = Bvh2Node { bounds, first: left_idx as u32, count: 0 };

    build_bvh2_node(prims, start, mid, left_bounds, left_cbounds, left_idx, nodes);
    build_bvh2_node(prims, mid, end, right_bounds, right_cbounds, left_idx + 1, nodes);
}

/// Octant alignment score for placing a child centered at `delta = child_c2 - parent_c2`
/// into spatial octant slot `s in 0..8` (Ylitie et al. 2017, Section 3.3).
#[inline(always)]
fn octant_score(delta: Vec3, s: usize) -> f32 {
    let sx = if (s & 1) != 0 { delta.x } else { -delta.x };
    let sy = if (s & 2) != 0 { delta.y } else { -delta.y };
    let sz = if (s & 4) != 0 { delta.z } else { -delta.z };
    sx + sy + sz
}

/// Assign `count <= 8` BVH2 children to spatial octant slots `0..8` so Ylitie
/// XOR-octant traversal visits children front-to-back without runtime sorting.
#[inline]
fn assign_octant_slots(
    raw_slots: &[u32; 8],
    count: usize,
    bvh2: &[Bvh2Node],
    parent_bounds: Aabb,
) -> [u32; 8] {
    let mut ordered = [u32::MAX; 8];
    let mut deltas = [Vec3::ZERO; 8];
    let parent_c2 = parent_bounds.min + parent_bounds.max;
    let mut used_mask: u8 = 0;

    // 1. Greedy placement into preferred octant (or highest-scoring free octant on collision).
    for i in 0..count {
        let bvh2_idx = raw_slots[i];
        let cb = bvh2[bvh2_idx as usize].bounds;
        let d = (cb.min + cb.max) - parent_c2;
        let pref = ((d.x >= 0.0) as usize)
            | (((d.y >= 0.0) as usize) << 1)
            | (((d.z >= 0.0) as usize) << 2);

        let slot = if (used_mask & (1u8 << pref)) == 0 {
            pref
        } else {
            let mut free = !used_mask;
            let mut best_s = free.trailing_zeros() as usize;
            let mut best_sc = f32::NEG_INFINITY;
            while free != 0 {
                let s = free.trailing_zeros() as usize;
                free &= free - 1;
                let sc = octant_score(d, s);
                if sc > best_sc {
                    best_sc = sc;
                    best_s = s;
                }
            }
            best_s
        };
        ordered[slot] = bvh2_idx;
        deltas[slot] = d;
        used_mask |= 1u8 << slot;
    }

    // 2. Single 2-opt pairwise swap pass to resolve greedy collisions cleanly.
    if count >= 2 {
        for s1 in 0..7 {
            if ordered[s1] == u32::MAX {
                continue;
            }
            for s2 in (s1 + 1)..8 {
                if ordered[s2] == u32::MAX {
                    continue;
                }
                let cur = octant_score(deltas[s1], s1) + octant_score(deltas[s2], s2);
                let swp = octant_score(deltas[s1], s2) + octant_score(deltas[s2], s1);
                if swp > cur {
                    ordered.swap(s1, s2);
                    deltas.swap(s1, s2);
                }
            }
        }
    }

    ordered
}

/// Permute an 8-bit slot mask so bit `k = s ^ oct` represents slot `s`
/// (`k = 0` nearest octant, `k = 7` farthest octant) in 3 branchless butterfly ops.
#[inline(always)]
fn permute_octant_mask(mut mask: u8, oct: usize) -> u8 {
    if (oct & 1) != 0 {
        mask = ((mask & 0x55) << 1) | ((mask & 0xAA) >> 1);
    }
    if (oct & 2) != 0 {
        mask = ((mask & 0x33) << 2) | ((mask & 0xCC) >> 2);
    }
    if (oct & 4) != 0 {
        mask = mask.rotate_left(4);
    }
    mask
}

/// Pack 8 boolean bytes (`0` or `1`) into an 8-bit bitmask via SWAR multiply-shift
/// with zero loop-carried scalar dependencies (lets LLVM NEON-vectorize 8-lane tests).
#[inline(always)]
fn pack_hit_bytes(hit: [u8; 8]) -> u8 {
    (u64::from_le_bytes(hit).wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8
}

/// Branchless SWAR non-zero byte mask for `node.meta: [u8; 8]`.
#[inline(always)]
fn occupied_mask(meta: [u8; 8]) -> u8 {
    let m = u64::from_le_bytes(meta);
    let nz_hi = ((m & 0x7F7F_7F7F_7F7F_7F7F).wrapping_add(0x7F7F_7F7F_7F7F_7F7F) | m)
        & 0x8080_8080_8080_8080;
    ((nz_hi >> 7).wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8
}

#[inline(always)]
fn vec3_is_finite(v: Vec3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

/// Exact fallback slab test for a single axis when `dir` is near-zero or FMA
/// scaled coordinates would risk overflow. Branchless for `dir == 0.0` so
/// axis-aligned orthographic rays stay fully auto-vectorized.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn slab_axis_exact(
    qlo: &[u8; 8],
    qhi: &[u8; 8],
    p: f32,
    step: f32,
    origin: f32,
    dir: f32,
    inv_d: f32,
    zero_d: bool,
    dir_neg: bool,
    t_near: &mut [f32; 8],
    t_far: &mut [f32; 8],
    valid: &mut [u8; 8],
) {
    let max_bound = p.abs().max((255.0_f32 * step).abs());
    let max_diff = max_bound + origin.abs();
    if !zero_d && max_bound < 1e34 && max_diff < 1e34 && (max_diff * inv_d.abs()) < 1e34 {
        let (qn, qf) = if dir_neg { (qhi, qlo) } else { (qlo, qhi) };
        for s in 0..8 {
            let t0 = ((qn[s] as f32).mul_add(step, p) - origin) * inv_d;
            let t1 = ((qf[s] as f32).mul_add(step, p) - origin) * inv_d;
            t_near[s] = t_near[s].max(t0);
            t_far[s] = t_far[s].min(t1);
        }
    } else if dir == 0.0 {
        if max_bound < 1e34 {
            for s in 0..8 {
                let lo = (qlo[s] as f32).mul_add(step, p);
                let hi = (qhi[s] as f32).mul_add(step, p);
                valid[s] &= ((origin >= lo) & (origin <= hi)) as u8;
            }
        } else {
            let p64 = p as f64;
            let s64 = step as f64;
            let o64 = origin as f64;
            for s in 0..8 {
                let lo = p64 + (qlo[s] as f64) * s64;
                let hi = p64 + (qhi[s] as f64) * s64;
                valid[s] &= ((o64 >= lo) & (o64 <= hi)) as u8;
            }
        }
    } else {
        // Tiny non-zero direction or extreme coordinate range: evaluate in f64 without overflow.
        let p64 = p as f64;
        let s64 = step as f64;
        let o64 = origin as f64;
        let inv64 = 1.0 / (dir as f64);
        let (qn, qf) = if dir < 0.0 { (qhi, qlo) } else { (qlo, qhi) };
        for s in 0..8 {
            let t0 = (((p64 + (qn[s] as f64) * s64) - o64) * inv64) as f32;
            let t1 = (((p64 + (qf[s] as f64) * s64) - o64) * inv64) as f32;
            t_near[s] = t_near[s].max(t0);
            t_far[s] = t_far[s].min(t1);
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn intersect_node_exact(
    node: &CwbvhNode,
    sx: f32,
    sy: f32,
    sz: f32,
    origin: Vec3,
    dir: Vec3,
    inv_x: f32,
    inv_y: f32,
    inv_z: f32,
    zero_x: bool,
    zero_y: bool,
    zero_z: bool,
    dir_neg_x: bool,
    dir_neg_y: bool,
    dir_neg_z: bool,
    best_t: f32,
    t_near: &mut [f32; 8],
) -> u8 {
    *t_near = [0.0f32; 8];
    let mut t_far = [f32::INFINITY; 8];
    let mut valid = [1u8; 8];
    slab_axis_exact(
        &node.qlo_x,
        &node.qhi_x,
        node.p[0],
        sx,
        origin.x,
        dir.x,
        inv_x,
        zero_x,
        dir_neg_x,
        t_near,
        &mut t_far,
        &mut valid,
    );
    slab_axis_exact(
        &node.qlo_y,
        &node.qhi_y,
        node.p[1],
        sy,
        origin.y,
        dir.y,
        inv_y,
        zero_y,
        dir_neg_y,
        t_near,
        &mut t_far,
        &mut valid,
    );
    slab_axis_exact(
        &node.qlo_z,
        &node.qhi_z,
        node.p[2],
        sz,
        origin.z,
        dir.z,
        inv_z,
        zero_z,
        dir_neg_z,
        t_near,
        &mut t_far,
        &mut valid,
    );
    let best_t_lim = best_t * ROBUST_TFAR_SCALE;
    let mut hit = [0u8; 8];
    for s in 0..8 {
        hit[s] = valid[s]
            & (((t_near[s] <= t_far[s] * ROBUST_TFAR_SCALE) & (t_near[s] <= best_t_lim)) as u8);
    }
    pack_hit_bytes(hit) & occupied_mask(node.meta)
}

/// Pure 8-lane branchless FMA quantized child AABB slab test for the fast path.
///
/// Dequantizes each bound (`fma(q, step, p)`) *before* subtracting `origin` so
/// Sterbenz's Lemma avoids catastrophic cancellation when a ray starts near a
/// child located far from its parent quantization origin `p`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn intersect_node_fma(
    node: &CwbvhNode,
    origin: Vec3,
    inv_x: f32,
    inv_y: f32,
    inv_z: f32,
    dir_neg_x: bool,
    dir_neg_y: bool,
    dir_neg_z: bool,
    best_t: f32,
    t_near: &mut [f32; 8],
) -> u8 {
    let sx = exp_to_step(node.e[0]);
    let sy = exp_to_step(node.e[1]);
    let sz = exp_to_step(node.e[2]);
    let px = node.p[0];
    let py = node.p[1];
    let pz = node.p[2];
    let ox = origin.x;
    let oy = origin.y;
    let oz = origin.z;

    let (qnx, qfx) =
        if dir_neg_x { (&node.qhi_x, &node.qlo_x) } else { (&node.qlo_x, &node.qhi_x) };
    let (qny, qfy) =
        if dir_neg_y { (&node.qhi_y, &node.qlo_y) } else { (&node.qlo_y, &node.qhi_y) };
    let (qnz, qfz) =
        if dir_neg_z { (&node.qhi_z, &node.qlo_z) } else { (&node.qlo_z, &node.qhi_z) };

    let best_t_lim = best_t * ROBUST_TFAR_SCALE;
    let mut hit = [0u8; 8];
    for s in 0..8 {
        let tx0 = ((qnx[s] as f32).mul_add(sx, px) - ox) * inv_x;
        let tx1 = ((qfx[s] as f32).mul_add(sx, px) - ox) * inv_x;
        let ty0 = ((qny[s] as f32).mul_add(sy, py) - oy) * inv_y;
        let ty1 = ((qfy[s] as f32).mul_add(sy, py) - oy) * inv_y;
        let tz0 = ((qnz[s] as f32).mul_add(sz, pz) - oz) * inv_z;
        let tz1 = ((qfz[s] as f32).mul_add(sz, pz) - oz) * inv_z;
        let tn = tx0.max(ty0).max(tz0).max(0.0);
        let tf = tx1.min(ty1).min(tz1);
        t_near[s] = tn;
        hit[s] = ((tn <= tf * ROBUST_TFAR_SCALE) & (tn <= best_t_lim)) as u8;
    }
    pack_hit_bytes(hit) & occupied_mask(node.meta)
}

const TRAVERSAL_STACK_CAP: usize = 32;

#[inline(always)]
fn push_trav_stack(
    stack: &mut [(u32, f32); TRAVERSAL_STACK_CAP],
    sp: &mut usize,
    spill: &mut Vec<(u32, f32)>,
    idx: u32,
    t_near: f32,
) {
    if *sp < TRAVERSAL_STACK_CAP {
        stack[*sp] = (idx, t_near);
        *sp += 1;
    } else {
        spill.push((idx, t_near));
    }
}

#[inline(always)]
fn pop_trav_stack(
    stack: &[(u32, f32); TRAVERSAL_STACK_CAP],
    sp: &mut usize,
    spill: &mut Vec<(u32, f32)>,
) -> Option<(u32, f32)> {
    if *sp == TRAVERSAL_STACK_CAP && !spill.is_empty() {
        return spill.pop();
    }
    if *sp > 0 {
        *sp -= 1;
        Some(stack[*sp])
    } else {
        None
    }
}

#[inline(always)]
fn push_occ_stack(
    stack: &mut [u32; TRAVERSAL_STACK_CAP],
    sp: &mut usize,
    spill: &mut Vec<u32>,
    idx: u32,
) {
    if *sp < TRAVERSAL_STACK_CAP {
        stack[*sp] = idx;
        *sp += 1;
    } else {
        spill.push(idx);
    }
}

#[inline(always)]
fn pop_occ_stack(
    stack: &[u32; TRAVERSAL_STACK_CAP],
    sp: &mut usize,
    spill: &mut Vec<u32>,
) -> Option<u32> {
    if *sp == TRAVERSAL_STACK_CAP && !spill.is_empty() {
        return spill.pop();
    }
    if *sp > 0 {
        *sp -= 1;
        Some(stack[*sp])
    } else {
        None
    }
}

impl Cwbvh {
    /// Build a compressed 8-wide BVH from GPU triangles via single-pass binned SAH
    /// binary construction followed by greedy highest-SAH 8-way tree collapse,
    /// Ylitie octant child-slot assignment, and conservative 8-bit AABB quantization.
    pub fn build(tris: Vec<GpuTri>) -> (Cwbvh, CwbvhBuildStats) {
        let tri_count = tris.len();
        if tri_count == 0 {
            return (Cwbvh::default(), CwbvhBuildStats::default());
        }

        let mut prims = Vec::with_capacity(tri_count);
        let mut root_bounds = Aabb::EMPTY;
        let mut root_cbounds = Aabb::EMPTY;
        for (i, t) in tris.iter().enumerate() {
            let bounds = tri_aabb(t);
            let centroid2 = bounds.min + bounds.max;
            root_bounds = root_bounds.union(bounds);
            root_cbounds.grow(centroid2);
            prims.push(PrimInfo { bounds, centroid2, orig_idx: i as u32 });
        }

        let mut bvh2_nodes = Vec::with_capacity((tri_count * 2).max(1));
        bvh2_nodes.push(Bvh2Node::EMPTY);
        build_bvh2_node(&mut prims, 0, tri_count, root_bounds, root_cbounds, 0, &mut bvh2_nodes);

        let mut cwbvh_nodes = Vec::with_capacity((bvh2_nodes.len() / 5).max(1));
        let mut packed_tris = Vec::with_capacity(tri_count);
        let mut orig_tri_indices = Vec::with_capacity(tri_count);

        // Allocate root node at index 0.
        cwbvh_nodes.push(CwbvhNode::default());

        let mut total_children = 0usize;
        let mut max_depth = 0usize;

        // Iterative DFS collapse stack: `(bvh2_idx, dst_cwbvh_idx, depth)`.
        let mut work_stack: Vec<(u32, usize, usize)> = Vec::with_capacity(64);
        work_stack.push((0, 0, 1));

        while let Some((bvh2_idx, dst_idx, depth)) = work_stack.pop() {
            if depth > max_depth {
                max_depth = depth;
            }
            let parent = bvh2_nodes[bvh2_idx as usize];
            let parent_bounds = parent.bounds;

            // Gather up to 8 children on the stack (zero heap allocation!) by
            // greedily expanding the internal child with the largest half surface area.
            let mut raw_slots = [0u32; 8];
            let mut slot_areas = [0.0f32; 8];
            let mut slot_inner = [false; 8];
            let mut slot_count: usize;

            if parent.is_inner() {
                let l = parent.first;
                let r = l + 1;
                let ln = bvh2_nodes[l as usize];
                let rn = bvh2_nodes[r as usize];
                raw_slots[0] = l;
                slot_inner[0] = ln.is_inner();
                slot_areas[0] = if slot_inner[0] { half_area(ln.bounds) } else { -1.0 };
                raw_slots[1] = r;
                slot_inner[1] = rn.is_inner();
                slot_areas[1] = if slot_inner[1] { half_area(rn.bounds) } else { -1.0 };
                slot_count = 2;
            } else {
                // Single-leaf root (<= 3 triangles in the entire scene).
                raw_slots[0] = bvh2_idx;
                slot_inner[0] = false;
                slot_areas[0] = -1.0;
                slot_count = 1;
            }

            while slot_count < 8 {
                let mut best_pos = usize::MAX;
                let mut best_area = -1.0f32;
                for pos in 0..slot_count {
                    if slot_inner[pos] && slot_areas[pos] > best_area {
                        best_area = slot_areas[pos];
                        best_pos = pos;
                    }
                }
                if best_pos == usize::MAX {
                    break;
                }
                let expand_node = bvh2_nodes[raw_slots[best_pos] as usize];
                let l = expand_node.first;
                let r = l + 1;
                let ln = bvh2_nodes[l as usize];
                let rn = bvh2_nodes[r as usize];

                raw_slots[best_pos] = l;
                slot_inner[best_pos] = ln.is_inner();
                slot_areas[best_pos] = if slot_inner[best_pos] { half_area(ln.bounds) } else { -1.0 };

                raw_slots[slot_count] = r;
                slot_inner[slot_count] = rn.is_inner();
                slot_areas[slot_count] = if slot_inner[slot_count] { half_area(rn.bounds) } else { -1.0 };
                slot_count += 1;
            }

            total_children += slot_count;

            // Assign children to spatial octants 0..8 (Ylitie et al. 2017, Sec. 3.3).
            let ordered_slots = assign_octant_slots(&raw_slots, slot_count, &bvh2_nodes, parent_bounds);

            // Compute parent quantization grid & exact power-of-2 reciprocal steps once.
            let p = parent_bounds.min.to_array();
            let e = [
                compute_quant_exp(parent_bounds.min.x, parent_bounds.max.x),
                compute_quant_exp(parent_bounds.min.y, parent_bounds.max.y),
                compute_quant_exp(parent_bounds.min.z, parent_bounds.max.z),
            ];
            let step = [exp_to_step(e[0]), exp_to_step(e[1]), exp_to_step(e[2])];
            let inv_step = [exp_to_inv_step(e[0]), exp_to_inv_step(e[1]), exp_to_inv_step(e[2])];

            let mut inner_count = 0usize;
            for &c in &ordered_slots {
                if c != u32::MAX && bvh2_nodes[c as usize].is_inner() {
                    inner_count += 1;
                }
            }
            let child_base_idx = cwbvh_nodes.len() as u32;
            cwbvh_nodes.resize(cwbvh_nodes.len() + inner_count, CwbvhNode::default());

            let tri_base_idx = packed_tris.len() as u32;

            let mut node = CwbvhNode {
                p,
                e,
                imask: 0,
                child_base_idx,
                tri_base_idx,
                meta: [0; 8],
                qlo_x: [0; 8],
                qlo_y: [0; 8],
                qlo_z: [0; 8],
                qhi_x: [0; 8],
                qhi_y: [0; 8],
                qhi_z: [0; 8],
            };

            let mut inner_tasks = [(0u32, 0usize); 8];
            let mut inner_cursor = 0usize;

            for s in 0..8 {
                let child_bvh2 = ordered_slots[s];
                if child_bvh2 == u32::MAX {
                    continue;
                }
                let child = bvh2_nodes[child_bvh2 as usize];
                let cb = child.bounds;
                let (qx0, qx1) = quantize_bounds_axis(p[0], step[0], inv_step[0], cb.min.x, cb.max.x);
                let (qy0, qy1) = quantize_bounds_axis(p[1], step[1], inv_step[1], cb.min.y, cb.max.y);
                let (qz0, qz1) = quantize_bounds_axis(p[2], step[2], inv_step[2], cb.min.z, cb.max.z);
                node.qlo_x[s] = qx0;
                node.qlo_y[s] = qy0;
                node.qlo_z[s] = qz0;
                node.qhi_x[s] = qx1;
                node.qhi_y[s] = qy1;
                node.qhi_z[s] = qz1;

                if child.is_inner() {
                    node.imask |= 1u8 << s;
                    node.meta[s] = 0x20 | (inner_cursor as u8);
                    inner_tasks[inner_cursor] = (child_bvh2, child_base_idx as usize + inner_cursor);
                    inner_cursor += 1;
                } else {
                    let tri_offset = (packed_tris.len() as u32 - tri_base_idx) as u8;
                    let first = child.first as usize;
                    let count = child.count as usize;
                    debug_assert!(count >= 1 && count <= MAX_LEAF_TRIS);
                    debug_assert!(tri_offset <= 31);
                    for pinfo in &prims[first..first + count] {
                        let orig = pinfo.orig_idx;
                        packed_tris.push(tris[orig as usize]);
                        orig_tri_indices.push(orig);
                    }
                    node.meta[s] = ((count as u8) << 5) | (tri_offset & 0x1F);
                }
            }

            cwbvh_nodes[dst_idx] = node;

            // Push in reverse so child 0..inner_cursor are collapsed in depth-first pre-order
            // (preserving cache-friendly subtree locality).
            for &(child_bvh2, child_dst) in inner_tasks[..inner_cursor].iter().rev() {
                work_stack.push((child_bvh2, child_dst, depth + 1));
            }
        }

        let bvh2_node_count = bvh2_nodes.len();
        let cwbvh_node_count = cwbvh_nodes.len();
        let bvh2_bytes = bvh2_node_count * std::mem::size_of::<GpuBvhNode>();
        let cwbvh_bytes = cwbvh_node_count * std::mem::size_of::<CwbvhNode>();
        let compression_ratio_vs_bvh2 =
            if cwbvh_bytes > 0 { bvh2_bytes as f32 / cwbvh_bytes as f32 } else { 1.0 };
        let avg_children_per_node =
            if cwbvh_node_count > 0 { total_children as f32 / cwbvh_node_count as f32 } else { 0.0 };

        let stats = CwbvhBuildStats {
            tri_count,
            bvh2_node_count,
            cwbvh_node_count,
            bvh2_bytes,
            cwbvh_bytes,
            compression_ratio_vs_bvh2,
            avg_children_per_node,
            max_depth,
        };

        (Cwbvh { nodes: cwbvh_nodes, tris: packed_tris, orig_tri_indices, bounds: root_bounds }, stats)
    }

    /// Intersect a ray against the compressed 8-wide BVH using Ylitie et al. (HPG 2017)
    /// octant-ordered bitmask 8-wide FMA traversal and deferred-division Möller-Trumbore.
    ///
    /// Returns `Some((t, tri_idx, u, v))` where `tri_idx` is the index into
    /// `self.tris` (and `self.orig_tri_indices[tri_idx]` is the original input index).
    pub fn intersect(&self, origin: Vec3, dir: Vec3, tmax: f32) -> Option<(f32, u32, f32, f32)> {
        if self.nodes.is_empty()
            || !vec3_is_finite(origin)
            || !vec3_is_finite(dir)
            || !(tmax > 1e-6)
            || (dir.x == 0.0 && dir.y == 0.0 && dir.z == 0.0)
        {
            return None;
        }
        let dir_neg_x = dir.x < 0.0;
        let dir_neg_y = dir.y < 0.0;
        let dir_neg_z = dir.z < 0.0;
        let zero_x = dir.x.abs() < 1e-12;
        let zero_y = dir.y.abs() < 1e-12;
        let zero_z = dir.z.abs() < 1e-12;
        let any_zero = zero_x | zero_y | zero_z;
        let inv_x = if zero_x { 0.0 } else { 1.0 / dir.x };
        let inv_y = if zero_y { 0.0 } else { 1.0 / dir.y };
        let inv_z = if zero_z { 0.0 } else { 1.0 / dir.z };

        // Hoist FMA finite-range safety check ONCE per ray against scene bounds so the
        // hot per-node loop needs zero per-node finiteness/zero-dir branches.
        let bounds_finite = vec3_is_finite(self.bounds.min) && vec3_is_finite(self.bounds.max);
        let max_abs_b = self.bounds.min.abs().max(self.bounds.max.abs());
        let max_coord = (self.bounds.min - origin).abs().max((self.bounds.max - origin).abs());
        let max_ext = self.bounds.size().abs();
        let safe_fma = !any_zero
            && bounds_finite
            && max_abs_b.max_elem() < 1e33
            && max_ext.max_elem() < 1e33
            && (max_coord.x * inv_x.abs()).max(max_ext.x * inv_x.abs()) < 1e32
            && (max_coord.y * inv_y.abs()).max(max_ext.y * inv_y.abs()) < 1e32
            && (max_coord.z * inv_z.abs()).max(max_ext.z * inv_z.abs()) < 1e32;

        if safe_fma {
            self.intersect_inner::<true>(
                origin, dir, tmax, inv_x, inv_y, inv_z, false, false, false, dir_neg_x, dir_neg_y,
                dir_neg_z,
            )
        } else {
            self.intersect_inner::<false>(
                origin, dir, tmax, inv_x, inv_y, inv_z, zero_x, zero_y, zero_z, dir_neg_x,
                dir_neg_y, dir_neg_z,
            )
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn intersect_inner<const FAST_FMA: bool>(
        &self,
        origin: Vec3,
        dir: Vec3,
        tmax: f32,
        inv_x: f32,
        inv_y: f32,
        inv_z: f32,
        zero_x: bool,
        zero_y: bool,
        zero_z: bool,
        dir_neg_x: bool,
        dir_neg_y: bool,
        dir_neg_z: bool,
    ) -> Option<(f32, u32, f32, f32)> {
        let oct = (dir_neg_x as usize) | ((dir_neg_y as usize) << 1) | ((dir_neg_z as usize) << 2);
        let mut best_t = tmax;
        let mut best_hit: Option<(f32, u32, f32, f32)> = None;

        let mut stack = [(0u32, 0.0f32); TRAVERSAL_STACK_CAP];
        let mut sp = 0usize;
        let mut spill: Vec<(u32, f32)> = Vec::new();
        let mut node_idx = 0u32;

        loop {
            let node = &self.nodes[node_idx as usize];
            let mut t_near = [0.0f32; 8];
            let raw_hitmask = if FAST_FMA {
                intersect_node_fma(
                    node, origin, inv_x, inv_y, inv_z, dir_neg_x, dir_neg_y, dir_neg_z, best_t,
                    &mut t_near,
                )
            } else {
                intersect_node_exact(
                    node,
                    exp_to_step(node.e[0]),
                    exp_to_step(node.e[1]),
                    exp_to_step(node.e[2]),
                    origin,
                    dir,
                    inv_x,
                    inv_y,
                    inv_z,
                    zero_x,
                    zero_y,
                    zero_z,
                    dir_neg_x,
                    dir_neg_y,
                    dir_neg_z,
                    best_t,
                    &mut t_near,
                )
            };

            if raw_hitmask != 0 {
                // 1. Test leaf children first in near-to-far octant order to tighten `best_t`.
                let mut leaf_ord = permute_octant_mask(raw_hitmask & !node.imask, oct);
                while leaf_ord != 0 {
                    let k = leaf_ord.trailing_zeros() as usize;
                    leaf_ord &= leaf_ord - 1;
                    let s = k ^ oct;
                    if t_near[s] > best_t * ROBUST_TFAR_SCALE {
                        continue;
                    }
                    let m = node.meta[s];
                    let tri_count = (m >> 5) as usize;
                    let start = node.tri_base_idx as usize + (m & 0x1F) as usize;
                    for ti in start..(start + tri_count) {
                        if let Some((t, u, v)) =
                            intersect_tri_mt(origin, dir, &self.tris[ti], best_t)
                        {
                            best_t = t;
                            best_hit = Some((t, ti as u32, u, v));
                        }
                    }
                }

                // 2. Descend into inner children in octant order with exact-nearest tail descent.
                let inner_ord = permute_octant_mask(raw_hitmask & node.imask, oct);
                if inner_ord != 0 {
                    let best_t_lim = best_t * ROBUST_TFAR_SCALE;
                    let k0 = inner_ord.trailing_zeros() as usize;
                    let rem = inner_ord & (inner_ord - 1);
                    if rem == 0 {
                        let s0 = k0 ^ oct;
                        if t_near[s0] <= best_t_lim {
                            node_idx = node.child_base_idx + (node.meta[s0] & 0x1F) as u32;
                            continue;
                        }
                    } else if rem & (rem - 1) == 0 {
                        let s0 = k0 ^ oct;
                        let s1 = (rem.trailing_zeros() as usize) ^ oct;
                        let t0 = t_near[s0];
                        let t1 = t_near[s1];
                        let (near_s, near_t, far_s, far_t) =
                            if t0 <= t1 { (s0, t0, s1, t1) } else { (s1, t1, s0, t0) };
                        if far_t <= best_t_lim {
                            let far_idx = node.child_base_idx + (node.meta[far_s] & 0x1F) as u32;
                            push_trav_stack(&mut stack, &mut sp, &mut spill, far_idx, far_t);
                        }
                        if near_t <= best_t_lim {
                            node_idx = node.child_base_idx + (node.meta[near_s] & 0x1F) as u32;
                            continue;
                        }
                    } else {
                        // 3..8 inner hits: pick exact closest `t_near` to tail-descend immediately,
                        // and push the remaining hits in Ylitie far-to-near octant order (zero sort!).
                        let mut best_k = k0;
                        let mut best_tn = t_near[k0 ^ oct];
                        let mut scan = rem;
                        while scan != 0 {
                            let k = scan.trailing_zeros() as usize;
                            scan &= scan - 1;
                            let tn = t_near[k ^ oct];
                            if tn < best_tn {
                                best_tn = tn;
                                best_k = k;
                            }
                        }
                        let mut push_mask = inner_ord & !(1u8 << best_k);
                        while push_mask != 0 {
                            let k = (7 - push_mask.leading_zeros()) as usize;
                            push_mask &= !(1u8 << k);
                            let s = k ^ oct;
                            let ts = t_near[s];
                            if ts <= best_t_lim {
                                let cidx = node.child_base_idx + (node.meta[s] & 0x1F) as u32;
                                push_trav_stack(&mut stack, &mut sp, &mut spill, cidx, ts);
                            }
                        }
                        if best_tn <= best_t_lim {
                            let bs = best_k ^ oct;
                            node_idx = node.child_base_idx + (node.meta[bs] & 0x1F) as u32;
                            continue;
                        }
                    }
                }
            }

            // Pop next unculled inner node from stack.
            let best_t_lim = best_t * ROBUST_TFAR_SCALE;
            loop {
                if let Some((idx, tn)) = pop_trav_stack(&stack, &mut sp, &mut spill) {
                    if tn <= best_t_lim {
                        node_idx = idx;
                        break;
                    }
                } else {
                    return best_hit;
                }
            }
        }
    }

    /// Fast any-hit shadow / occlusion query against the compressed 8-wide BVH.
    ///
    /// Returns `true` immediately on the first triangle intersection with `1e-6 < t < tmax`,
    /// using division-free Möller-Trumbore tests and octant-ordered bitmask traversal.
    pub fn occluded(&self, origin: Vec3, dir: Vec3, tmax: f32) -> bool {
        if self.nodes.is_empty()
            || !vec3_is_finite(origin)
            || !vec3_is_finite(dir)
            || !(tmax > 1e-6)
            || (dir.x == 0.0 && dir.y == 0.0 && dir.z == 0.0)
        {
            return false;
        }
        let dir_neg_x = dir.x < 0.0;
        let dir_neg_y = dir.y < 0.0;
        let dir_neg_z = dir.z < 0.0;
        let zero_x = dir.x.abs() < 1e-12;
        let zero_y = dir.y.abs() < 1e-12;
        let zero_z = dir.z.abs() < 1e-12;
        let any_zero = zero_x | zero_y | zero_z;
        let inv_x = if zero_x { 0.0 } else { 1.0 / dir.x };
        let inv_y = if zero_y { 0.0 } else { 1.0 / dir.y };
        let inv_z = if zero_z { 0.0 } else { 1.0 / dir.z };

        let bounds_finite = vec3_is_finite(self.bounds.min) && vec3_is_finite(self.bounds.max);
        let max_abs_b = self.bounds.min.abs().max(self.bounds.max.abs());
        let max_coord = (self.bounds.min - origin).abs().max((self.bounds.max - origin).abs());
        let max_ext = self.bounds.size().abs();
        let safe_fma = !any_zero
            && bounds_finite
            && max_abs_b.max_elem() < 1e33
            && max_ext.max_elem() < 1e33
            && (max_coord.x * inv_x.abs()).max(max_ext.x * inv_x.abs()) < 1e32
            && (max_coord.y * inv_y.abs()).max(max_ext.y * inv_y.abs()) < 1e32
            && (max_coord.z * inv_z.abs()).max(max_ext.z * inv_z.abs()) < 1e32;

        if safe_fma {
            self.occluded_inner::<true>(
                origin, dir, tmax, inv_x, inv_y, inv_z, false, false, false, dir_neg_x, dir_neg_y,
                dir_neg_z,
            )
        } else {
            self.occluded_inner::<false>(
                origin, dir, tmax, inv_x, inv_y, inv_z, zero_x, zero_y, zero_z, dir_neg_x,
                dir_neg_y, dir_neg_z,
            )
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn occluded_inner<const FAST_FMA: bool>(
        &self,
        origin: Vec3,
        dir: Vec3,
        tmax: f32,
        inv_x: f32,
        inv_y: f32,
        inv_z: f32,
        zero_x: bool,
        zero_y: bool,
        zero_z: bool,
        dir_neg_x: bool,
        dir_neg_y: bool,
        dir_neg_z: bool,
    ) -> bool {
        let oct = (dir_neg_x as usize) | ((dir_neg_y as usize) << 1) | ((dir_neg_z as usize) << 2);
        let mut stack = [0u32; TRAVERSAL_STACK_CAP];
        let mut sp = 0usize;
        let mut spill: Vec<u32> = Vec::new();
        let mut node_idx = 0u32;

        loop {
            let node = &self.nodes[node_idx as usize];
            let mut t_near = [0.0f32; 8];
            let raw_hitmask = if FAST_FMA {
                intersect_node_fma(
                    node, origin, inv_x, inv_y, inv_z, dir_neg_x, dir_neg_y, dir_neg_z, tmax,
                    &mut t_near,
                )
            } else {
                intersect_node_exact(
                    node,
                    exp_to_step(node.e[0]),
                    exp_to_step(node.e[1]),
                    exp_to_step(node.e[2]),
                    origin,
                    dir,
                    inv_x,
                    inv_y,
                    inv_z,
                    zero_x,
                    zero_y,
                    zero_z,
                    dir_neg_x,
                    dir_neg_y,
                    dir_neg_z,
                    tmax,
                    &mut t_near,
                )
            };

            if raw_hitmask != 0 {
                // Leaf hits first — immediate early exit on any hit.
                let mut leaf_mask = raw_hitmask & !node.imask;
                while leaf_mask != 0 {
                    let s = leaf_mask.trailing_zeros() as usize;
                    leaf_mask &= leaf_mask - 1;
                    let m = node.meta[s];
                    let tri_count = (m >> 5) as usize;
                    let start = node.tri_base_idx as usize + (m & 0x1F) as usize;
                    for ti in start..(start + tri_count) {
                        if intersect_tri_any(origin, dir, &self.tris[ti], tmax) {
                            return true;
                        }
                    }
                }

                // Inner hits in octant order with tail-call descent.
                let inner_ord = permute_octant_mask(raw_hitmask & node.imask, oct);
                if inner_ord != 0 {
                    let k0 = inner_ord.trailing_zeros() as usize;
                    let mut push_mask = inner_ord & (inner_ord - 1);
                    while push_mask != 0 {
                        let k = (7 - push_mask.leading_zeros()) as usize;
                        push_mask &= !(1u8 << k);
                        let s = k ^ oct;
                        let cidx = node.child_base_idx + (node.meta[s] & 0x1F) as u32;
                        push_occ_stack(&mut stack, &mut sp, &mut spill, cidx);
                    }
                    let s0 = k0 ^ oct;
                    node_idx = node.child_base_idx + (node.meta[s0] & 0x1F) as u32;
                    continue;
                }
            }

            if let Some(idx) = pop_occ_stack(&stack, &mut sp, &mut spill) {
                node_idx = idx;
            } else {
                return false;
            }
        }
    }
}

/// Branchless-sign, division-free Möller-Trumbore any-hit test for shadow / occlusion rays.
#[inline(always)]
fn intersect_tri_any(origin: Vec3, dir: Vec3, tri: &GpuTri, tmax: f32) -> bool {
    let v0 = Vec3::from_array(tri.v0);
    let e1 = Vec3::from_array(tri.e1);
    let e2 = Vec3::from_array(tri.e2);
    let pvec = dir.cross(e2);
    let det = e1.dot(pvec);
    let abs_det = det.abs();
    if !(abs_det >= 1e-10) {
        return false;
    }
    let sign = 1.0_f32.copysign(det);
    let tvec = origin - v0;
    let u = tvec.dot(pvec) * sign;
    if !(u >= 0.0 && u <= abs_det) {
        return false;
    }
    let qvec = tvec.cross(e1);
    let v = dir.dot(qvec) * sign;
    if !(v >= 0.0 && u + v <= abs_det) {
        return false;
    }
    let t = e2.dot(qvec) * sign;
    t > 1e-6 * abs_det && t < tmax * abs_det
}

/// Möller-Trumbore ray-triangle intersection matching `GpuTri` (`v0`, `e1`, `e2`).
/// Uses branchless sign handling and deferred division so missed triangles never execute `fdiv`.
/// Returns `Some((t, u, v))` if `1e-6 < t < tmax`.
#[inline(always)]
pub fn intersect_tri_mt(origin: Vec3, dir: Vec3, tri: &GpuTri, tmax: f32) -> Option<(f32, f32, f32)> {
    let v0 = Vec3::from_array(tri.v0);
    let e1 = Vec3::from_array(tri.e1);
    let e2 = Vec3::from_array(tri.e2);
    let pvec = dir.cross(e2);
    let det = e1.dot(pvec);
    let abs_det = det.abs();
    if !(abs_det >= 1e-10) {
        return None;
    }
    let sign = 1.0_f32.copysign(det);
    let tvec = origin - v0;
    let u = tvec.dot(pvec) * sign;
    if !(u >= 0.0 && u <= abs_det) {
        return None;
    }
    let qvec = tvec.cross(e1);
    let v = dir.dot(qvec) * sign;
    if !(v >= 0.0 && u + v <= abs_det) {
        return None;
    }
    let t = e2.dot(qvec) * sign;
    if t > 1e-6 * abs_det && t < tmax * abs_det {
        let inv_det = 1.0 / abs_det;
        Some((t * inv_det, u * inv_det, v * inv_det))
    } else {
        None
    }
}

// ============================================================================
// 2. Hardware RT Core Ray-Query Abstraction
// ============================================================================

/// Target ray-tracing backend for inline ray queries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RtCoreTarget {
    /// Apple Silicon / Metal 3 hardware ray-tracing (`metal::raytracing::intersection_query`).
    Metal3RayQuery,
    /// Vulkan `VK_KHR_ray_query` inline ray queries (`rayQueryEXT`).
    VulkanKhrRayQuery,
    /// SexOS native Ampere RT-core / TTU ray-query kernel over 80-byte CWBVH8 root table.
    SexOsAmpereRtCore,
    /// Portable WGSL compute-shader traversal of 80-byte `CwbvhNode`s.
    SoftwareCwbvh,
}

/// Hardware ray-tracing capabilities advertised for a given [`RtCoreTarget`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RtCoreCapabilities {
    pub target: RtCoreTarget,
    pub hardware_bvh_traversal: bool,
    pub inline_ray_query: bool,
    pub max_ray_recursion_depth: u32,
    pub supports_cwbvh8_fallback: bool,
    pub bvh_node_bytes: usize,
}

impl RtCoreCapabilities {
    pub const fn for_target(target: RtCoreTarget) -> Self {
        match target {
            RtCoreTarget::Metal3RayQuery => Self {
                target,
                hardware_bvh_traversal: true,
                inline_ray_query: true,
                max_ray_recursion_depth: 16,
                supports_cwbvh8_fallback: true,
                bvh_node_bytes: std::mem::size_of::<CwbvhNode>(),
            },
            RtCoreTarget::VulkanKhrRayQuery => Self {
                target,
                hardware_bvh_traversal: true,
                inline_ray_query: true,
                max_ray_recursion_depth: 31,
                supports_cwbvh8_fallback: true,
                bvh_node_bytes: std::mem::size_of::<CwbvhNode>(),
            },
            RtCoreTarget::SexOsAmpereRtCore => Self {
                target,
                hardware_bvh_traversal: true,
                inline_ray_query: true,
                max_ray_recursion_depth: 31,
                supports_cwbvh8_fallback: true,
                bvh_node_bytes: std::mem::size_of::<CwbvhNode>(),
            },
            RtCoreTarget::SoftwareCwbvh => Self {
                target,
                hardware_bvh_traversal: false,
                inline_ray_query: true,
                max_ray_recursion_depth: 64,
                supports_cwbvh8_fallback: true,
                bvh_node_bytes: std::mem::size_of::<CwbvhNode>(),
            },
        }
    }
}

/// Emit a target-native inline ray-query shader kernel snippet.
pub fn emit_rt_query_shader(target: RtCoreTarget) -> &'static str {
    match target {
        RtCoreTarget::Metal3RayQuery => METAL3_RAY_QUERY_MSL,
        RtCoreTarget::VulkanKhrRayQuery => VULKAN_KHR_RAY_QUERY_GLSL,
        RtCoreTarget::SexOsAmpereRtCore => SEXOS_AMPERE_RT_CORE_WGSL,
        RtCoreTarget::SoftwareCwbvh => SOFTWARE_CWBVH8_WGSL,
    }
}

const METAL3_RAY_QUERY_MSL: &str = r#"#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

struct RayHit {
    float t;
    uint prim_id;
    float2 bary;
};

inline bool trace_closest_metal3(
    instance_acceleration_structure tlas,
    float3 origin,
    float3 dir,
    float tmax,
    thread RayHit& hit
) {
    ray r(origin, dir, 1e-6f, tmax);
    intersection_params params;
    params.assume_geometry_type(geometry_type::triangle);
    params.force_opacity(forced_opacity::opaque);
    intersection_query<triangle_data, instancing> q;
    q.reset(r, tlas, params);
    q.next();
    if (q.get_committed_intersection_type() == intersection_type::triangle) {
        hit.t = q.get_committed_distance();
        hit.prim_id = q.get_committed_primitive_id();
        hit.bary = q.get_committed_triangle_barycentric_coord();
        return true;
    }
    return false;
}
"#;

const VULKAN_KHR_RAY_QUERY_GLSL: &str = r#"#version 460
#extension GL_EXT_ray_query : require

layout(set = 0, binding = 0) uniform accelerationStructureEXT u_tlas;

struct RayHit {
    float t;
    uint prim_id;
    vec2 bary;
};

bool trace_closest_vk_ray_query(vec3 origin, vec3 dir, float tmax, out RayHit hit) {
    rayQueryEXT rq;
    rayQueryInitializeEXT(
        rq,
        u_tlas,
        gl_RayFlagsOpaqueEXT,
        0xFFu,
        origin,
        1e-6,
        dir,
        tmax
    );
    while (rayQueryProceedEXT(rq)) {
        if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
            rayQueryConfirmIntersectionEXT(rq);
        }
    }
    if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionTriangleEXT) {
        hit.t = rayQueryGetIntersectionTEXT(rq, true);
        hit.prim_id = uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, true));
        hit.bary = rayQueryGetIntersectionBarycentricsEXT(rq, true);
        return true;
    }
    return false;
}
"#;

const SEXOS_AMPERE_RT_CORE_WGSL: &str = r#"// SexOS Ampere RT-Core / TTU 80-byte CWBVH8 inline ray-query binding.
struct CwbvhNode {
    px: f32, py: f32, pz: f32,
    e_imask: u32,
    child_base_idx: u32,
    tri_base_idx: u32,
    meta0: u32, meta1: u32,
    qlo_x0: u32, qlo_x1: u32,
    qlo_y0: u32, qlo_y1: u32,
    qlo_z0: u32, qlo_z1: u32,
    qhi_x0: u32, qhi_x1: u32,
    qhi_y0: u32, qhi_y1: u32,
    qhi_z0: u32, qhi_z1: u32,
};

struct RtHit {
    t: f32,
    tri_idx: u32,
    u: f32,
    v: f32,
};

@group(0) @binding(0) var<storage, read> cwbvh_nodes: array<CwbvhNode>;

fn ampere_ttu_unpack_step(e_imask: u32, axis: u32) -> f32 {
    let e = (e_imask >> (axis * 8u)) & 0xFFu;
    return select(bitcast<f32>(e << 23u), 0.0, e == 0u);
}
"#;

const SOFTWARE_CWBVH8_WGSL: &str = r#"// Portable WGSL 80-byte CWBVH8 traversal kernel (Ylitie et al. 2017).
struct CwbvhNode {
    px: f32, py: f32, pz: f32,
    e_imask: u32,
    child_base_idx: u32,
    tri_base_idx: u32,
    meta0: u32, meta1: u32,
    qlo_x0: u32, qlo_x1: u32,
    qlo_y0: u32, qlo_y1: u32,
    qlo_z0: u32, qlo_z1: u32,
    qhi_x0: u32, qhi_x1: u32,
    qhi_y0: u32, qhi_y1: u32,
    qhi_z0: u32, qhi_z1: u32,
};

struct GpuTri {
    v0: vec3<f32>, mat_id: u32,
    e1: vec3<f32>, _pad0: u32,
    e2: vec3<f32>, _pad1: u32,
    n0: vec3<f32>, _pad2: u32,
    n1: vec3<f32>, _pad3: u32,
    n2: vec3<f32>, _pad4: u32,
};

@group(0) @binding(0) var<storage, read> cwbvh_nodes: array<CwbvhNode>;
@group(0) @binding(1) var<storage, read> cwbvh_tris: array<GpuTri>;

fn cwbvh_byte(w0: u32, w1: u32, slot: u32) -> u32 {
    let word = select(w0, w1, slot >= 4u);
    return (word >> ((slot & 3u) * 8u)) & 0xFFu;
}

fn cwbvh_step(e_imask: u32, axis: u32) -> f32 {
    let e = (e_imask >> (axis * 8u)) & 0xFFu;
    return select(bitcast<f32>(e << 23u), 0.0, e == 0u);
}

fn cwbvh_intersect(origin: vec3<f32>, dir: vec3<f32>, tmax: f32) -> vec4<f32> {
    let inv_dir = vec3<f32>(
        select(1e30, 1.0 / dir.x, abs(dir.x) > 1e-30),
        select(1e30, 1.0 / dir.y, abs(dir.y) > 1e-30),
        select(1e30, 1.0 / dir.z, abs(dir.z) > 1e-30)
    );
    var best_t = tmax;
    var best_tri = 0xFFFFFFFFu;
    var best_u = 0.0;
    var best_v = 0.0;

    var stack: array<u32, 64>;
    var sp: u32 = 1u;
    stack[0] = 0u;

    while (sp > 0u) {
        sp -= 1u;
        let node = cwbvh_nodes[stack[sp]];
        let p = vec3<f32>(node.px, node.py, node.pz);
        let step = vec3<f32>(
            cwbvh_step(node.e_imask, 0u),
            cwbvh_step(node.e_imask, 1u),
            cwbvh_step(node.e_imask, 2u)
        );
        let imask = (node.e_imask >> 24u) & 0xFFu;

        for (var s: u32 = 0u; s < 8u; s += 1u) {
            let m = cwbvh_byte(node.meta0, node.meta1, s);
            if (m == 0u) { continue; }
            let lo = p + vec3<f32>(
                f32(cwbvh_byte(node.qlo_x0, node.qlo_x1, s)),
                f32(cwbvh_byte(node.qlo_y0, node.qlo_y1, s)),
                f32(cwbvh_byte(node.qlo_z0, node.qlo_z1, s))
            ) * step;
            let hi = p + vec3<f32>(
                f32(cwbvh_byte(node.qhi_x0, node.qhi_x1, s)),
                f32(cwbvh_byte(node.qhi_y0, node.qhi_y1, s)),
                f32(cwbvh_byte(node.qhi_z0, node.qhi_z1, s))
            ) * step;
            let t0 = (lo - origin) * inv_dir;
            let t1 = (hi - origin) * inv_dir;
            let tmin = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), max(min(t0.z, t1.z), 0.0));
            let tfar = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), min(max(t0.z, t1.z), best_t));
            if (tmin <= tfar) {
                if ((imask & (1u << s)) == 0u) {
                    let count = m >> 5u;
                    let start = node.tri_base_idx + (m & 0x1Fu);
                    for (var ti: u32 = start; ti < start + count; ti += 1u) {
                        let tri = cwbvh_tris[ti];
                        let pvec = cross(dir, tri.e2);
                        let det = dot(tri.e1, pvec);
                        if (abs(det) < 1e-10) { continue; }
                        let inv_det = 1.0 / det;
                        let tvec = origin - tri.v0;
                        let u = dot(tvec, pvec) * inv_det;
                        if (u < 0.0 || u > 1.0) { continue; }
                        let qvec = cross(tvec, tri.e1);
                        let v = dot(dir, qvec) * inv_det;
                        if (v < 0.0 || u + v > 1.0) { continue; }
                        let t = dot(tri.e2, qvec) * inv_det;
                        if (t > 1e-6 && t < best_t) {
                            best_t = t;
                            best_tri = ti;
                            best_u = u;
                            best_v = v;
                        }
                    }
                } else if (sp < 64u) {
                    stack[sp] = node.child_base_idx + (m & 0x1Fu);
                    sp += 1u;
                }
            }
        }
    }
    return vec4<f32>(best_t, bitcast<f32>(best_tri), best_u, best_v);
}
"#;

// ============================================================================
// 3. O(1) Paged Copy-on-Write Persistent Sculpt Mesh (`CowMesh`)
// ============================================================================

/// Fixed number of vertices per copy-on-write page (256 * 12 bytes = 3 KB).
pub const PAGE_VERTS: usize = 256;

const _: () = assert!(std::mem::size_of::<[Vec3; PAGE_VERTS]>() == 3072);

/// Byte/vertex range for a single modified page to upload incrementally to VRAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirtyPageRange {
    pub page_index: usize,
    pub vertex_offset: usize,
    pub vertex_count: usize,
    pub byte_offset: usize,
    pub byte_len: usize,
}

#[inline(always)]
fn page_aabb(verts: &[Vec3]) -> Aabb {
    let mut b = Aabb::EMPTY;
    for &v in verts {
        b.grow(v);
    }
    b
}

#[inline(always)]
fn aabb_intersects_sphere(b: Aabb, center: Vec3, r2: f32) -> bool {
    let dx = (b.min.x - center.x).max(0.0).max(center.x - b.max.x);
    let dy = (b.min.y - center.y).max(0.0).max(center.y - b.max.y);
    let dz = (b.min.z - center.z).max(0.0).max(center.z - b.max.z);
    dx * dx + dy * dy + dz * dz < r2
}

/// Paged copy-on-write persistent sculpt mesh.
///
/// Vertex positions and normals live in fixed-size `PAGE_VERTS` (`3 KB`)
/// `Arc<[Vec3; PAGE_VERTS]>` pages, accompanied by compact per-page AABBs for
/// O(1) spatial brush culling. Sculpt strokes only clone and mutate the pages
/// whose vertices fall inside the brush sphere (`Arc::make_mut`), leaving all
/// untouched pages pointer-shared across undo snapshots.
#[derive(Clone, Debug)]
pub struct CowMesh {
    positions: Vec<Arc<[Vec3; PAGE_VERTS]>>,
    normals: Vec<Arc<[Vec3; PAGE_VERTS]>>,
    page_bounds: Vec<Aabb>,
    vertex_count: usize,
    faces: Arc<Vec<Face>>,
    dirty_bitmap: Vec<u64>,
}

impl CowMesh {
    /// Construct a paged `CowMesh` from a standard [`Mesh`].
    pub fn from_mesh(mesh: &Mesh) -> Self {
        let vertex_count = mesh.positions.len();
        let mesh_normals = mesh.vertex_normals();
        let page_count = vertex_count.div_ceil(PAGE_VERTS);
        let full_pages = vertex_count / PAGE_VERTS;
        let tail_count = vertex_count % PAGE_VERTS;

        let mut positions = Vec::with_capacity(page_count);
        let mut normals = Vec::with_capacity(page_count);
        let mut page_bounds = Vec::with_capacity(page_count);

        for p in 0..full_pages {
            let start = p * PAGE_VERTS;
            let src_p = &mesh.positions[start..start + PAGE_VERTS];
            let src_n = &mesh_normals[start..start + PAGE_VERTS];
            let mut pos_arr = [Vec3::ZERO; PAGE_VERTS];
            let mut nrm_arr = [Vec3::ZERO; PAGE_VERTS];
            pos_arr.copy_from_slice(src_p);
            nrm_arr.copy_from_slice(src_n);
            page_bounds.push(page_aabb(&pos_arr));
            positions.push(Arc::new(pos_arr));
            normals.push(Arc::new(nrm_arr));
        }

        if tail_count > 0 {
            let start = full_pages * PAGE_VERTS;
            let mut pos_arr = [Vec3::ZERO; PAGE_VERTS];
            let mut nrm_arr = [Vec3::ZERO; PAGE_VERTS];
            pos_arr[..tail_count].copy_from_slice(&mesh.positions[start..vertex_count]);
            nrm_arr[..tail_count].copy_from_slice(&mesh_normals[start..vertex_count]);
            page_bounds.push(page_aabb(&pos_arr[..tail_count]));
            positions.push(Arc::new(pos_arr));
            normals.push(Arc::new(nrm_arr));
        }

        let bitmap_words = page_count.div_ceil(64);
        Self {
            positions,
            normals,
            page_bounds,
            vertex_count,
            faces: Arc::new(mesh.faces.clone()),
            dirty_bitmap: vec![0u64; bitmap_words],
        }
    }

    /// Materialize a flat [`Mesh`] from the current copy-on-write pages.
    pub fn to_mesh(&self) -> Mesh {
        let mut out_pos = Vec::with_capacity(self.vertex_count);
        let full_pages = self.vertex_count / PAGE_VERTS;
        let tail_count = self.vertex_count % PAGE_VERTS;
        for page in &self.positions[..full_pages] {
            out_pos.extend_from_slice(&page[..]);
        }
        if tail_count > 0 {
            out_pos.extend_from_slice(&self.positions[full_pages][..tail_count]);
        }
        Mesh { positions: out_pos, faces: (*self.faces).clone(), ..Default::default() }
    }

    #[inline]
    pub fn vertex_count(&self) -> usize {
        self.vertex_count
    }

    #[inline]
    pub fn page_count(&self) -> usize {
        self.positions.len()
    }

    #[inline]
    pub fn position(&self, idx: usize) -> Vec3 {
        self.positions[idx / PAGE_VERTS][idx % PAGE_VERTS]
    }

    #[inline]
    pub fn normal(&self, idx: usize) -> Vec3 {
        self.normals[idx / PAGE_VERTS][idx % PAGE_VERTS]
    }

    #[inline]
    pub fn position_pages(&self) -> &[Arc<[Vec3; PAGE_VERTS]>] {
        &self.positions
    }

    #[inline]
    pub fn normal_pages(&self) -> &[Arc<[Vec3; PAGE_VERTS]>] {
        &self.normals
    }

    #[inline]
    fn mark_page_dirty(&mut self, page_index: usize) {
        let word = page_index >> 6;
        let bit = page_index & 63;
        if word < self.dirty_bitmap.len() {
            self.dirty_bitmap[word] |= 1u64 << bit;
        }
    }

    /// Apply a smooth-falloff spherical sculpt brush.
    ///
    /// Rejects non-overlapping pages in O(1) via per-page AABBs; only pages
    /// containing at least one vertex inside `radius` are copied via
    /// `Arc::make_mut` and marked dirty for incremental GPU upload.
    /// Returns the number of modified vertices.
    pub fn apply_sculpt_brush(&mut self, center: Vec3, radius: f32, delta: Vec3) -> usize {
        if radius <= 0.0 || self.vertex_count == 0 {
            return 0;
        }
        let r2 = radius * radius;
        let inv_r = 1.0 / radius;
        let nrm_step = delta.normalize() * 0.25;
        let mut modified = 0usize;
        let page_count = self.positions.len();

        for p in 0..page_count {
            // O(1) spatial page-AABB rejection avoids touching cold 3 KB vertex pages!
            if !aabb_intersects_sphere(self.page_bounds[p], center, r2) {
                continue;
            }

            let start = p * PAGE_VERTS;
            let count = (self.vertex_count - start).min(PAGE_VERTS);

            // Read-only pre-check finds the first touched vertex so we never
            // trigger CoW on untouched pages and skip already-checked prefix verts.
            let Some(first_hit) = self.positions[p][..count]
                .iter()
                .position(|&v| (v - center).length_squared() < r2)
            else {
                continue;
            };

            let pos_page = Arc::make_mut(&mut self.positions[p]);
            let nrm_page = Arc::make_mut(&mut self.normals[p]);
            for (pos, nrm) in
                pos_page[first_hit..count].iter_mut().zip(&mut nrm_page[first_hit..count])
            {
                let d2 = (*pos - center).length_squared();
                if d2 < r2 {
                    let t = 1.0 - d2.sqrt() * inv_r;
                    let w = t * t * (3.0 - 2.0 * t);
                    *pos += delta * w;
                    let updated_n = *nrm + nrm_step * w;
                    let nlen2 = updated_n.length_squared();
                    if nlen2 > 1e-12 {
                        *nrm = updated_n * (1.0 / nlen2.sqrt());
                    }
                    modified += 1;
                }
            }
            // Keep per-page AABB exact even when vertices move inward.
            self.page_bounds[p] = page_aabb(&pos_page[..count]);
            self.mark_page_dirty(p);
        }

        modified
    }

    /// Drain and return all dirty page ranges modified since the last call.
    pub fn take_dirty_pages(&mut self) -> Vec<DirtyPageRange> {
        let dirty_count: usize = self.dirty_bitmap.iter().map(|w| w.count_ones() as usize).sum();
        if dirty_count == 0 {
            return Vec::new();
        }
        let mut ranges = Vec::with_capacity(dirty_count);
        let stride = std::mem::size_of::<Vec3>();
        let page_count = self.positions.len();
        for (word_idx, word) in self.dirty_bitmap.iter_mut().enumerate() {
            let mut bits = *word;
            *word = 0;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                let page_index = (word_idx << 6) + tz;
                if page_index < page_count {
                    let vertex_offset = page_index * PAGE_VERTS;
                    let vertex_count = (self.vertex_count - vertex_offset).min(PAGE_VERTS);
                    ranges.push(DirtyPageRange {
                        page_index,
                        vertex_offset,
                        vertex_count,
                        byte_offset: vertex_offset * stride,
                        byte_len: vertex_count * stride,
                    });
                }
                bits &= bits - 1;
            }
        }
        ranges
    }
}

#[derive(Clone, Debug)]
struct CowMeshSnapshot {
    positions: Vec<Arc<[Vec3; PAGE_VERTS]>>,
    normals: Vec<Arc<[Vec3; PAGE_VERTS]>>,
    page_bounds: Vec<Aabb>,
    vertex_count: usize,
}

/// O(1) persistent undo/redo stack for [`CowMesh`].
///
/// Snapshots clone only the compact `Vec<Arc<[Vec3; PAGE_VERTS]>>` page tables;
/// untouched pages remain pointer-shared across all history entries.
#[derive(Clone, Debug, Default)]
pub struct CowMeshUndoStack {
    snapshots: Vec<CowMeshSnapshot>,
    cursor: usize,
}

impl CowMeshUndoStack {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.snapshots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.snapshots.is_empty()
    }

    /// Record an O(1) page-table snapshot of `mesh` (discards any redo branch).
    pub fn snapshot(&mut self, mesh: &CowMesh) {
        if !self.snapshots.is_empty() && self.cursor + 1 < self.snapshots.len() {
            self.snapshots.truncate(self.cursor + 1);
        }
        self.snapshots.push(CowMeshSnapshot {
            positions: mesh.positions.clone(),
            normals: mesh.normals.clone(),
            page_bounds: mesh.page_bounds.clone(),
            vertex_count: mesh.vertex_count,
        });
        self.cursor = self.snapshots.len() - 1;
    }

    /// Restore the previous snapshot into `mesh`, marking only changed pages dirty.
    pub fn undo(&mut self, mesh: &mut CowMesh) -> bool {
        if self.snapshots.is_empty() || self.cursor == 0 {
            return false;
        }
        self.cursor -= 1;
        self.apply_cursor(mesh);
        true
    }

    /// Re-apply the next snapshot into `mesh`, marking only changed pages dirty.
    pub fn redo(&mut self, mesh: &mut CowMesh) -> bool {
        if self.snapshots.is_empty() || self.cursor + 1 >= self.snapshots.len() {
            return false;
        }
        self.cursor += 1;
        self.apply_cursor(mesh);
        true
    }

    fn apply_cursor(&self, mesh: &mut CowMesh) {
        let snap = &self.snapshots[self.cursor];
        let page_count = snap.positions.len();
        let needed_words = page_count.div_ceil(64);
        if mesh.dirty_bitmap.len() < needed_words {
            mesh.dirty_bitmap.resize(needed_words, 0);
        }
        let shared_len = mesh.positions.len().min(page_count);
        for p in 0..shared_len {
            if !Arc::ptr_eq(&mesh.positions[p], &snap.positions[p])
                || !Arc::ptr_eq(&mesh.normals[p], &snap.normals[p])
            {
                mesh.mark_page_dirty(p);
            }
        }
        for p in shared_len..page_count {
            mesh.mark_page_dirty(p);
        }
        mesh.positions.clone_from(&snap.positions);
        mesh.normals.clone_from(&snap.normals);
        mesh.page_bounds.clone_from(&snap.page_bounds);
        mesh.vertex_count = snap.vertex_count;
    }

    /// Fraction of page slots across successive snapshots that remain
    /// pointer-shared (`Arc::ptr_eq`). Returns `1.0` when fewer than 2 snapshots exist.
    pub fn shared_page_ratio(&self) -> f32 {
        if self.snapshots.len() < 2 {
            return 1.0;
        }
        let mut shared = 0usize;
        let mut total = 0usize;
        for pair in self.snapshots.windows(2) {
            let (prev, curr) = (&pair[0], &pair[1]);
            let count = prev.positions.len().min(curr.positions.len());
            for i in 0..count {
                total += 2;
                if Arc::ptr_eq(&prev.positions[i], &curr.positions[i]) {
                    shared += 1;
                }
                if Arc::ptr_eq(&prev.normals[i], &curr.normals[i]) {
                    shared += 1;
                }
            }
        }
        if total == 0 { 1.0 } else { shared as f32 / total as f32 }
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives;

    fn mesh_to_gpu_tris(mesh: &Mesh, offset: Vec3) -> Vec<GpuTri> {
        let normals = mesh.vertex_normals();
        let mut out = Vec::new();
        for tri in mesh.triangulate() {
            let [ia, ib, ic] = tri.verts.map(|i| i as usize);
            let v0 = mesh.positions[ia] + offset;
            let v1 = mesh.positions[ib] + offset;
            let v2 = mesh.positions[ic] + offset;
            out.push(GpuTri {
                v0: v0.to_array(),
                mat_id: 0,
                e1: (v1 - v0).to_array(),
                _pad0: 0,
                e2: (v2 - v0).to_array(),
                _pad1: 0,
                n0: normals[ia].to_array(),
                _pad2: 0,
                n1: normals[ib].to_array(),
                _pad3: 0,
                n2: normals[ic].to_array(),
                _pad4: 0,
            });
        }
        out
    }

    /// Deterministic SplitMix64 PRNG for reproducible ray-tracing tests.
    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn next_f32(&mut self) -> f32 {
            ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
        }
        fn range(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * self.next_f32()
        }
    }

    #[test]
    fn cwbvh_node_is_exact_80_bytes() {
        assert_eq!(std::mem::size_of::<CwbvhNode>(), 80);
        assert_eq!(std::mem::align_of::<CwbvhNode>(), 4);
    }

    #[test]
    fn cwbvh_matches_bruteforce_on_600_random_rays() {
        // Combine a subdivided icosphere + torus + cube into one multi-object scene.
        let mut tris = Vec::new();
        tris.extend(mesh_to_gpu_tris(&primitives::ico_sphere(3, 1.0), Vec3::new(-2.2, 0.0, 0.0)));
        tris.extend(mesh_to_gpu_tris(&primitives::torus(24, 12, 1.0, 0.35), Vec3::new(1.8, 0.4, 0.2)));
        tris.extend(mesh_to_gpu_tris(&primitives::cube(1.4), Vec3::new(0.0, -2.0, -0.5)));

        let (cwbvh, stats) = Cwbvh::build(tris);

        // Verify CWBVH8 achieves meaningful compression over binary BVH2.
        assert!(stats.cwbvh_node_count < stats.bvh2_node_count);
        assert!(stats.cwbvh_bytes < stats.bvh2_bytes);
        assert!(stats.compression_ratio_vs_bvh2 > 1.5, "ratio was {}", stats.compression_ratio_vs_bvh2);
        assert!(stats.avg_children_per_node > 3.0);

        let mut rng = Rng(0xC0DE_5EED_2026_1209);
        let mut hit_count = 0usize;

        for _ in 0..600 {
            let origin = Vec3::new(rng.range(-5.0, 5.0), rng.range(-5.0, 5.0), rng.range(-5.0, 5.0));
            let target = Vec3::new(rng.range(-3.0, 3.0), rng.range(-2.5, 2.0), rng.range(-1.5, 1.5));
            let dir = (target - origin).normalize();
            let tmax = 50.0;

            let cwbvh_hit = cwbvh.intersect(origin, dir, tmax);

            // Brute-force reference over the exact packed triangles.
            let mut bf_t = tmax;
            let mut bf_hit: Option<(f32, u32, f32, f32)> = None;
            for (i, tri) in cwbvh.tris.iter().enumerate() {
                if let Some((t, u, v)) = intersect_tri_mt(origin, dir, tri, bf_t) {
                    bf_t = t;
                    bf_hit = Some((t, i as u32, u, v));
                }
            }

            match (cwbvh_hit, bf_hit) {
                (Some((ct, ci, cu, cv)), Some((bt, bi, bu, bv))) => {
                    hit_count += 1;
                    assert!((ct - bt).abs() < 1e-4, "t mismatch: cwbvh={ct} bf={bt}");
                    if ci == bi {
                        assert!((cu - bu).abs() < 1e-4 && (cv - bv).abs() < 1e-4);
                    }
                }
                (None, None) => {}
                (c, b) => panic!("hit/miss disagreement: cwbvh={c:?} vs bruteforce={b:?}"),
            }
        }

        assert!(hit_count > 100, "expected >100 hits across 600 rays, got {hit_count}");
    }

    #[test]
    fn rt_core_targets_and_shaders_are_valid() {
        for target in [
            RtCoreTarget::Metal3RayQuery,
            RtCoreTarget::VulkanKhrRayQuery,
            RtCoreTarget::SexOsAmpereRtCore,
            RtCoreTarget::SoftwareCwbvh,
        ] {
            let caps = RtCoreCapabilities::for_target(target);
            assert_eq!(caps.bvh_node_bytes, 80);
            assert!(caps.inline_ray_query);
            let src = emit_rt_query_shader(target);
            assert!(!src.is_empty());
            match target {
                RtCoreTarget::Metal3RayQuery => assert!(src.contains("intersection_query")),
                RtCoreTarget::VulkanKhrRayQuery => assert!(src.contains("GL_EXT_ray_query")),
                RtCoreTarget::SexOsAmpereRtCore => assert!(src.contains("CwbvhNode")),
                RtCoreTarget::SoftwareCwbvh => assert!(src.contains("cwbvh_intersect")),
            }
        }
    }

    #[test]
    fn cow_mesh_sculpt_shares_pages_and_undo_redo_is_bit_identical() {
        // High-res grid: 100x100 = 10,201 vertices (~40 pages of 256 verts).
        let base_mesh = primitives::grid(100, 100, 10.0);
        let mut cow = CowMesh::from_mesh(&base_mesh);
        assert_eq!(cow.vertex_count(), base_mesh.positions.len());
        assert!(cow.page_count() >= 40);
        assert!(cow.take_dirty_pages().is_empty());

        let mut undo = CowMeshUndoStack::new();
        undo.snapshot(&cow);

        // Stroke 1: small localized brush near (-4.5, -4.5, 0.0).
        let touched_1 = cow.apply_sculpt_brush(Vec3::new(-4.5, -4.5, 0.0), 0.25, Vec3::new(0.0, 0.0, 0.5));
        assert!(touched_1 > 0);
        let dirty_1 = cow.take_dirty_pages();
        assert!(!dirty_1.is_empty());
        assert!(dirty_1.len() <= 3, "expected localized dirty pages, got {}", dirty_1.len());
        for d in &dirty_1 {
            assert_eq!(d.byte_offset, d.vertex_offset * std::mem::size_of::<Vec3>());
            assert_eq!(d.byte_len, d.vertex_count * std::mem::size_of::<Vec3>());
        }
        undo.snapshot(&cow);
        let after_stroke_1 = cow.to_mesh();

        // Stroke 2: localized brush near (4.5, 4.5, 0.0).
        let touched_2 = cow.apply_sculpt_brush(Vec3::new(4.5, 4.5, 0.0), 0.25, Vec3::new(0.0, 0.0, -0.4));
        assert!(touched_2 > 0);
        let dirty_2 = cow.take_dirty_pages();
        assert!(!dirty_2.is_empty());
        assert!(dirty_2.len() <= 3);
        undo.snapshot(&cow);
        let after_stroke_2 = cow.to_mesh();

        // Over 90% of pages must remain pointer-shared across strokes!
        let ratio = undo.shared_page_ratio();
        assert!(ratio > 0.90, "expected >90% shared pages, got {:.2}%", ratio * 100.0);

        // Undo back to stroke 1, then to base mesh — bit-identical!
        assert!(undo.undo(&mut cow));
        assert_eq!(cow.to_mesh().positions, after_stroke_1.positions);
        assert!(!cow.take_dirty_pages().is_empty());

        assert!(undo.undo(&mut cow));
        assert_eq!(cow.to_mesh().positions, base_mesh.positions);
        assert!(!undo.undo(&mut cow));

        // Redo forward to stroke 1 and stroke 2 — bit-identical!
        assert!(undo.redo(&mut cow));
        assert_eq!(cow.to_mesh().positions, after_stroke_1.positions);
        assert!(undo.redo(&mut cow));
        assert_eq!(cow.to_mesh().positions, after_stroke_2.positions);
        assert!(!undo.redo(&mut cow));
    }
}
