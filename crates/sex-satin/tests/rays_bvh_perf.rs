// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Bit-level NVIDIA RTX 3070 RT-core BVH structural validation, edge-case coverage,
//! and matched-load `--release` build benchmarks for `sex-satin::rays`.

use std::hint::black_box;
use std::time::Instant;

use sex_satin::device::{Device, Queue};
use sex_satin::push::ComputeSetup;
use sex_satin::rays::{flags, Bounds, Geometry, Instance, RayShape};

const BASE_VA: u64 = 0x1_0000_0000;
const NODE_WORDS: usize = 16;
const CORE_NODE_WORDS: usize = 32;
const ITEM_WORDS: usize = 12;
const INSTANCE_WORDS: usize = 32;
const LEAF: u32 = 1 << 31;
const NOTHING: u32 = u32::MAX;

struct MemQueue {
    base: u64,
    mem: Vec<u32>,
}

impl MemQueue {
    fn new(bytes: usize) -> Self {
        Self { base: BASE_VA, mem: vec![0u32; bytes / 4] }
    }

    fn slice(&self, va: u64, words: usize) -> &[u32] {
        let off = ((va - self.base) / 4) as usize;
        &self.mem[off..off + words]
    }
}

impl Queue for MemQueue {
    fn write(&mut self, va: u64, words: &[u32]) {
        let off = ((va - self.base) / 4) as usize;
        self.mem[off..off + words.len()].copy_from_slice(words);
    }

    fn read(&mut self, va: u64, out: &mut [u32]) {
        let off = ((va - self.base) / 4) as usize;
        out.copy_from_slice(&self.mem[off..off + out.len()]);
    }

    fn execute(&mut self, _va: u64, _words: u32) -> Result<(), &'static str> {
        Ok(())
    }
}

fn make_device(bytes: usize) -> Device<MemQueue> {
    let setup = ComputeSetup {
        local_memory: BASE_VA + bytes as u64,
        local_memory_bytes: 1 << 20,
        local_per_tpc: 0,
        max_sm_count: 40,
    };
    Device::new(MemQueue::new(bytes), BASE_VA, bytes as u64, setup).unwrap()
}

struct Rng(u64);

impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }

    fn f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0);
        lo + (hi - lo) * u
    }
}

fn tri_bounds(v: [[f32; 3]; 3]) -> Bounds {
    let mut b = Bounds::EMPTY;
    for p in v {
        for k in 0..3 {
            b.min[k] = b.min[k].min(p[k]);
            b.max[k] = b.max[k].max(p[k]);
        }
    }
    b
}

fn half_area(b: &Bounds) -> f64 {
    if b.min[0] > b.max[0] {
        return 0.0;
    }
    let dx = (b.max[0] as f64 - b.min[0] as f64).max(0.0);
    let dy = (b.max[1] as f64 - b.min[1] as f64).max(0.0);
    let dz = (b.max[2] as f64 - b.min[2] as f64).max(0.0);
    dx * dy + dy * dz + dz * dx
}

fn union_bounds(a: &Bounds, b: &Bounds) -> Bounds {
    Bounds {
        min: [a.min[0].min(b.min[0]), a.min[1].min(b.min[1]), a.min[2].min(b.min[2])],
        max: [a.max[0].max(b.max[0]), a.max[1].max(b.max[1]), a.max[2].max(b.max[2])],
    }
}

fn contains_bounds(outer: &Bounds, inner: &Bounds) -> bool {
    if inner.min[0] > inner.max[0] {
        return true;
    }
    (0..3).all(|k| outer.min[k] <= inner.min[k] && outer.max[k] >= inner.max[k])
}

#[derive(Clone, Copy, Debug)]
enum ExpectedKind {
    Triangles,
    Boxes,
    Instances,
}

#[derive(Clone, Copy, Debug)]
struct BvhMetrics {
    binary_nodes: usize,
    binary_max_depth: u32,
    binary_sah: f64,
    core_nodes: usize,
    core_max_depth: u32,
    core_sah: f64,
}

/// Validates EVERY structural and bit-level invariant of both the binary BVH
/// (read by `rays.comp`) and the NVIDIA RTX 3070 128-byte 12-wide RT-core tree
/// (read by hardware TTU and `tests/cores/mod.rs`).
fn validate_bvh_buffer(
    buf_va: u64,
    words: &[u32],
    expected_prim_bounds: &[Bounds],
    kind: ExpectedKind,
    max_leaf: usize,
    expected_plain: Option<bool>,
) -> BvhMetrics {
    let n_prims = expected_prim_bounds.len();
    assert!(words.len() >= NODE_WORDS, "buffer too small for root node");

    let items_at = (words[15] / 4) as usize;
    assert_eq!(words[15] % 4, 0);
    assert!(items_at >= NODE_WORDS && items_at <= words.len());
    assert_eq!(items_at % NODE_WORDS, 0);
    let binary_nodes = items_at / NODE_WORDS;

    let cores_at = ((words[14] & !127) / 4) as usize;
    assert_eq!((words[14] & !127) % 128, 0, "cores root must be 128-byte aligned");
    assert!(cores_at >= items_at && cores_at < words.len());
    if let Some(plain) = expected_plain {
        assert_eq!((words[14] & 1) == 0, plain, "plain flag mismatch");
    }

    let item_stride = match kind {
        ExpectedKind::Triangles | ExpectedKind::Boxes => ITEM_WORDS,
        ExpectedKind::Instances => INSTANCE_WORDS,
    };
    let items_end = items_at + n_prims * item_stride;
    assert!(items_end <= cores_at, "items overlap cores");

    // Extract primitive bounds in buffer leaf order from the stored items so we
    // can check exact containment against leaf indices.
    let mut leaf_order_bounds: Vec<Bounds> = Vec::with_capacity(n_prims);
    let mut seen_orig = vec![false; n_prims];
    for leaf_idx in 0..n_prims {
        let it = &words[items_at + leaf_idx * item_stride..][..item_stride];
        match kind {
            ExpectedKind::Triangles => {
                let p = [
                    [f32::from_bits(it[0]), f32::from_bits(it[1]), f32::from_bits(it[2])],
                    [f32::from_bits(it[4]), f32::from_bits(it[5]), f32::from_bits(it[6])],
                    [f32::from_bits(it[8]), f32::from_bits(it[9]), f32::from_bits(it[10])],
                ];
                leaf_order_bounds.push(tri_bounds(p));
            }
            ExpectedKind::Boxes => {
                let b = Bounds {
                    min: [f32::from_bits(it[0]), f32::from_bits(it[1]), f32::from_bits(it[2])],
                    max: [f32::from_bits(it[4]), f32::from_bits(it[5]), f32::from_bits(it[6])],
                };
                leaf_order_bounds.push(b);
            }
            ExpectedKind::Instances => {
                let orig_id = it[28] as usize;
                assert!(orig_id < n_prims, "instance id out of bounds");
                assert!(!seen_orig[orig_id], "duplicate instance id {orig_id}");
                seen_orig[orig_id] = true;
                leaf_order_bounds.push(expected_prim_bounds[orig_id]);
            }
        }
    }

    let mut root_bounds = Bounds::EMPTY;
    for b in &leaf_order_bounds {
        root_bounds = union_bounds(&root_bounds, b);
    }
    let root_area = half_area(&root_bounds).max(1e-30);

    // 1. Validate binary BVH
    let mut bin_visited_nodes = vec![false; binary_nodes];
    let mut bin_seen_leaves = vec![false; n_prims];
    let mut bin_max_depth = 0u32;
    let mut bin_sah = 0.0f64;

    fn walk_bin(
        words: &[u32],
        node: usize,
        parent: Option<usize>,
        depth: u32,
        leaf_order_bounds: &[Bounds],
        max_leaf: usize,
        root_area: f64,
        visited: &mut [bool],
        seen_leaves: &mut [bool],
        max_depth: &mut u32,
        sah: &mut f64,
    ) -> Bounds {
        assert!(depth <= 32, "binary BVH depth {depth} exceeds MAX_DEPTH=32");
        assert!(node < visited.len(), "binary node {node} out of range");
        assert!(!visited[node], "cycle in binary BVH at node {node}");
        visited[node] = true;
        *max_depth = (*max_depth).max(depth);

        let w = &words[node * NODE_WORDS..][..NODE_WORDS];
        if let Some(p) = parent {
            assert_eq!(w[14] as usize, p, "binary node {node} parent mismatch");
        }
        let mut combined = Bounds::EMPTY;
        for k in 0..2 {
            let f = |i: usize| f32::from_bits(w[k * 6 + i]);
            let stored_box = Bounds { min: [f(0), f(1), f(2)], max: [f(3), f(4), f(5)] };
            let link = w[12 + k];
            if link == NOTHING {
                assert!(stored_box.min[0] > stored_box.max[0], "NOTHING slot should have EMPTY bounds");
                continue;
            }
            if link & LEAF != 0 {
                let first = (link & 0x0fff_ffff) as usize;
                let count = ((link >> 28) & 7) as usize + 1;
                assert!(count >= 1 && count <= max_leaf, "leaf count {count} > max_leaf {max_leaf}");
                assert!(first + count <= leaf_order_bounds.len());
                let mut exact = Bounds::EMPTY;
                for i in first..first + count {
                    assert!(!seen_leaves[i], "binary BVH duplicate leaf item {i}");
                    seen_leaves[i] = true;
                    exact = union_bounds(&exact, &leaf_order_bounds[i]);
                }
                assert!(
                    contains_bounds(&stored_box, &exact),
                    "binary node {node} child {k} leaf box does not contain primitives: stored={stored_box:?} exact={exact:?}"
                );
                *sah += (half_area(&stored_box) / root_area) * (count as f64);
                combined = union_bounds(&combined, &stored_box);
            } else {
                let child = link as usize;
                let sub = walk_bin(
                    words,
                    child,
                    Some(node),
                    depth + 1,
                    leaf_order_bounds,
                    max_leaf,
                    root_area,
                    visited,
                    seen_leaves,
                    max_depth,
                    sah,
                );
                assert!(
                    contains_bounds(&stored_box, &sub),
                    "binary node {node} child {k} box does not contain subtree: stored={stored_box:?} sub={sub:?}"
                );
                *sah += half_area(&stored_box) / root_area;
                combined = union_bounds(&combined, &stored_box);
            }
        }
        combined
    }

    let bin_all = walk_bin(
        words,
        0,
        None,
        1,
        &leaf_order_bounds,
        max_leaf,
        root_area,
        &mut bin_visited_nodes,
        &mut bin_seen_leaves,
        &mut bin_max_depth,
        &mut bin_sah,
    );
    assert!(bin_visited_nodes.iter().all(|&v| v), "unreachable binary BVH nodes exist");
    assert!(bin_seen_leaves.iter().all(|&v| v), "missing primitives in binary BVH");
    assert!(contains_bounds(&bin_all, &root_bounds));

    // 2. Validate NVIDIA RTX 3070 12-wide 128-byte RT-core tree
    let core_words = &words[cores_at..];
    let core_va = buf_va + (cores_at as u64) * 4;
    let (expected_kind_byte, expected_leaf_tag, leaf_words) = match kind {
        ExpectedKind::Triangles => (0x60u32, 0x01u32, 32usize),
        ExpectedKind::Boxes => (0x00u32, 0x41u32, 2usize),
        ExpectedKind::Instances => (0xa0u32, 0x41u32, 16usize),
    };

    // Determine core node count from root's leaf offset / VA
    let core_node_count = match kind {
        ExpectedKind::Boxes => {
            let list_va = ((u64::from(core_words[5] & 0x1_ffff) << 32) | u64::from(core_words[4])) << 3;
            assert!(list_va >= core_va, "boxes absolute list VA before cores root");
            let off_bytes = (list_va - core_va) as usize;
            assert_eq!(off_bytes % 128, 0);
            off_bytes / 128
        }
        ExpectedKind::Triangles | ExpectedKind::Instances => {
            let rel_bytes = core_words[4] as usize;
            assert_eq!(rel_bytes % 128, 0);
            rel_bytes / 128
        }
    };
    assert!(core_node_count >= 1);
    assert_eq!(
        core_words.len(),
        core_node_count * CORE_NODE_WORDS + n_prims * leaf_words,
        "core section word length mismatch"
    );

    let mut core_visited = vec![false; core_node_count];
    let mut core_seen_leaves = vec![false; n_prims];
    let mut core_max_depth = 0u32;
    let mut core_sah = 0.0f64;

    #[allow(clippy::too_many_arguments)]
    fn walk_core(
        all_words: &[u32],
        items_at: usize,
        item_stride: usize,
        core_words: &[u32],
        core_va: u64,
        node: usize,
        parent: Option<(usize, usize)>,
        depth: u32,
        kind: ExpectedKind,
        expected_kind_byte: u32,
        expected_leaf_tag: u32,
        leaf_order_bounds: &[Bounds],
        root_area: f64,
        visited: &mut [bool],
        seen_leaves: &mut [bool],
        max_depth: &mut u32,
        sah: &mut f64,
    ) -> Bounds {
        assert!(depth < 40, "RT-core depth {depth} >= 40 hardware stack limit");
        assert!(node < visited.len(), "RT-core node {node} out of bounds");
        assert!(!visited[node], "cycle in RT-core tree at node {node}");
        visited[node] = true;
        *max_depth = (*max_depth).max(depth);

        let at = node * CORE_NODE_WORDS;
        let w = &core_words[at..at + CORE_NODE_WORDS];
        assert_eq!(w[0] & 0xff, expected_kind_byte, "RT-core kind byte mismatch");
        assert_ne!(w[7], 0, "RT-core w[7] == 0 triggers 0xe0000034 hardware fault");

        let place = (w[5] >> 28) as usize;
        if let Some((p_node, p_slot)) = parent {
            assert_eq!(place, p_slot, "RT-core child {node} sibling slot mismatch");
            let back = (node as i64) + i64::from(w[6] as i32);
            assert_eq!(back, p_node as i64, "RT-core child {node} parent offset mismatch");
        } else {
            assert_eq!(place, 15, "RT-core root sibling slot must be 15");
            assert_eq!(w[6], 0, "RT-core root parent offset must be 0");
        }

        let mut steps = [0.0f64; 3];
        let mut starts = [0.0f64; 3];
        for k in 0..3 {
            let exp = (w[0] >> (8 + 8 * k)) & 0xff;
            assert!((1..=255).contains(&exp), "invalid RT-core exponent {exp}");
            steps[k] = 2f64.powi(exp as i32 - 135);
            let s = f32::from_bits(w[1 + k]);
            assert!(s.is_finite(), "non-finite RT-core origin");
            starts[k] = f64::from(s);
        }

        let node_va = core_va + (at as u64) * 4;
        let rel_signed = (((u64::from(w[5]) << 32 | u64::from(w[4])) << 15) as i64) >> 15;
        let rel_leaf_base_va = node_va.wrapping_add_signed(rel_signed);
        let abs_box_base_va = ((u64::from(w[5] & 0x1_ffff) << 32) | u64::from(w[4])) << 3;

        let mut child_idx = node + (w[7] as usize);
        let mut leaf_slot = 0usize;
        let mut subtree_bounds = Bounds::EMPTY;

        for slot in 0..12 {
            let c0 = w[8 + 2 * slot];
            let c1 = w[9 + 2 * slot];
            if c0 == 0 && c1 == 0 {
                continue;
            }
            assert_eq!((c1 >> 16) & 0xff, 0xff, "RT-core child slot byte 6 must be 0xff");
            let tag = c1 >> 24;
            let q = [
                c0 & 0xff,
                (c0 >> 8) & 0xff,
                (c0 >> 16) & 0xff,
                c0 >> 24,
                c1 & 0xff,
                (c1 >> 8) & 0xff,
            ];
            let mut qbox_min = [0.0f64; 3];
            let mut qbox_max = [0.0f64; 3];
            for k in 0..3 {
                let lo = q[2 * k];
                let hi = q[2 * k + 1];
                assert!(lo <= hi && hi <= 255, "quantized lo > hi: {lo}..{hi}");
                qbox_min[k] = starts[k] + f64::from(lo) * steps[k];
                qbox_max[k] = starts[k] + f64::from(hi + 1) * steps[k];
            }
            let q_area = {
                let dx = (qbox_max[0] - qbox_min[0]).max(0.0);
                let dy = (qbox_max[1] - qbox_min[1]).max(0.0);
                let dz = (qbox_max[2] - qbox_min[2]).max(0.0);
                dx * dy + dy * dz + dz * dx
            };

            let check_q_contains = |b: &Bounds, label: &str| {
                if b.min[0] > b.max[0] {
                    return;
                }
                for k in 0..3 {
                    let bmin = f64::from(b.min[k].clamp(-1e37, 1e37));
                    let bmax = f64::from(b.max[k].clamp(-1e37, 1e37));
                    // 1 ULP tolerance for f64 arithmetic around step boundaries
                    let tol = steps[k] * 1e-12;
                    assert!(
                        qbox_min[k] <= bmin + tol && qbox_max[k] >= bmax - tol,
                        "{label} axis {k}: quantized [{}, {}] does not contain [{bmin}, {bmax}] (step={})",
                        qbox_min[k],
                        qbox_max[k],
                        steps[k]
                    );
                }
            };

            if tag == 0 {
                let sub = walk_core(
                    all_words,
                    items_at,
                    item_stride,
                    core_words,
                    core_va,
                    child_idx,
                    Some((node, slot)),
                    depth + 1,
                    kind,
                    expected_kind_byte,
                    expected_leaf_tag,
                    leaf_order_bounds,
                    root_area,
                    visited,
                    seen_leaves,
                    max_depth,
                    sah,
                );
                check_q_contains(&sub, "RT-core internal child");
                *sah += q_area / root_area;
                subtree_bounds = union_bounds(&subtree_bounds, &sub);
                child_idx += 1;
            } else {
                assert_eq!(tag, expected_leaf_tag, "RT-core leaf tag mismatch");
                let item_idx = match kind {
                    ExpectedKind::Triangles => {
                        let leaf_va = rel_leaf_base_va + (leaf_slot as u64) * 128;
                        let leaf_w_off = ((leaf_va - core_va) / 4) as usize;
                        let lw = &core_words[leaf_w_off..leaf_w_off + 32];
                        assert_eq!(lw[31], 0x2000_7fff, "triangle leaf trailer mismatch");
                        assert_eq!(&lw[9..30], &[0u32; 21][..], "triangle leaf padding non-zero");
                        assert_ne!(lw[30] & (1 << 31), 0, "triangle leaf bit 31 not set");
                        let idx = (lw[30] & 0x7fff_ffff) as usize;
                        // Verify exact vertex bit equality against buffer item
                        let it = &all_words[items_at + idx * item_stride..][..item_stride];
                        assert_eq!(&lw[0..3], &it[0..3], "tri v0 mismatch");
                        assert_eq!(&lw[3..6], &it[4..7], "tri v1 mismatch");
                        assert_eq!(&lw[6..9], &it[8..11], "tri v2 mismatch");
                        idx
                    }
                    ExpectedKind::Boxes => {
                        let leaf_va = abs_box_base_va + (leaf_slot as u64) * 8;
                        let leaf_w_off = ((leaf_va - core_va) / 4) as usize;
                        let lw = &core_words[leaf_w_off..leaf_w_off + 2];
                        assert_eq!(lw[1], 0, "box leaf word 1 must be 0");
                        lw[0] as usize
                    }
                    ExpectedKind::Instances => {
                        let leaf_va = rel_leaf_base_va + (leaf_slot as u64) * 64;
                        let leaf_w_off = ((leaf_va - core_va) / 4) as usize;
                        let lw = &core_words[leaf_w_off..leaf_w_off + 16];
                        assert_eq!((lw[3] >> 24) & !0x10, 0x04, "instance shape tag mismatch");
                        let idx = lw[1].checked_sub(1).expect("instance leaf[1] must be idx+1") as usize;
                        let it = &all_words[items_at + idx * item_stride..][..item_stride];
                        assert_eq!(&lw[4..16], &it[0..12], "instance inverse matrix mismatch");
                        idx
                    }
                };
                assert!(item_idx < seen_leaves.len(), "RT-core leaf item_idx out of bounds");
                assert!(!seen_leaves[item_idx], "RT-core duplicate leaf item {item_idx}");
                seen_leaves[item_idx] = true;
                let pb = &leaf_order_bounds[item_idx];
                check_q_contains(pb, "RT-core leaf");
                *sah += q_area / root_area;
                subtree_bounds = union_bounds(&subtree_bounds, pb);
                leaf_slot += 1;
            }
        }
        subtree_bounds
    }

    let _core_all = walk_core(
        words,
        items_at,
        item_stride,
        core_words,
        core_va,
        0,
        None,
        0,
        kind,
        expected_kind_byte,
        expected_leaf_tag,
        &leaf_order_bounds,
        root_area,
        &mut core_visited,
        &mut core_seen_leaves,
        &mut core_max_depth,
        &mut core_sah,
    );
    assert!(core_visited.iter().all(|&v| v), "unreachable RT-core nodes exist");
    assert!(core_seen_leaves.iter().all(|&v| v), "missing primitives in RT-core tree");

    BvhMetrics {
        binary_nodes,
        binary_max_depth: bin_max_depth,
        binary_sah: bin_sah,
        core_nodes: core_node_count,
        core_max_depth,
        core_sah,
    }
}

/// Generates a realistic non-trivial triangle mesh (displaced grid + clustered shells).
fn make_mesh_triangles(n_tris: usize, seed: u64) -> Vec<[f32; 3]> {
    let mut rng = Rng(seed);
    let mut verts = Vec::with_capacity(n_tris * 3);
    let grid_tris = n_tris / 2;
    let side = ((grid_tris / 2) as f64).sqrt().ceil() as usize;
    let mut count = 0usize;
    'outer: for z in 0..side {
        for x in 0..side {
            let p = |ix: usize, iz: usize| -> [f32; 3] {
                let fx = ix as f32 * 0.25;
                let fz = iz as f32 * 0.25;
                let fy = (fx * 0.7).sin() * (fz * 0.5).cos() * 1.5;
                [fx, fy, fz]
            };
            let p00 = p(x, z);
            let p10 = p(x + 1, z);
            let p01 = p(x, z + 1);
            let p11 = p(x + 1, z + 1);
            if count < grid_tris {
                verts.extend_from_slice(&[p00, p10, p01]);
                count += 1;
            }
            if count < grid_tris {
                verts.extend_from_slice(&[p10, p11, p01]);
                count += 1;
            }
            if count >= grid_tris {
                break 'outer;
            }
        }
    }
    // Remaining triangles: clustered spatial shells across a 3D scene volume
    let clusters = 64usize;
    let centers: Vec<[f32; 3]> = (0..clusters)
        .map(|_| [rng.f32(-20.0, 20.0), rng.f32(-5.0, 15.0), rng.f32(-20.0, 20.0)])
        .collect();
    while count < n_tris {
        let c = centers[count % clusters];
        let base = [
            c[0] + rng.f32(-1.5, 1.5),
            c[1] + rng.f32(-1.5, 1.5),
            c[2] + rng.f32(-1.5, 1.5),
        ];
        let e1 = [rng.f32(-0.25, 0.25), rng.f32(-0.25, 0.25), rng.f32(-0.25, 0.25)];
        let e2 = [rng.f32(-0.25, 0.25), rng.f32(-0.25, 0.25), rng.f32(-0.25, 0.25)];
        verts.push(base);
        verts.push([base[0] + e1[0], base[1] + e1[1], base[2] + e1[2]]);
        verts.push([base[0] + e2[0], base[1] + e2[1], base[2] + e2[2]]);
        count += 1;
    }
    verts
}

#[test]
fn edge_cases_and_rt_core_bit_validity() {
    let mut dev = make_device(64 << 20);

    // 1. Empty triangles, empty boxes, empty TLAS
    {
        let empty_tris = dev
            .create_shape(&[Geometry::Triangles { vertices: &[], indices: None, opaque: true }])
            .unwrap();
        let w = dev.queue.slice(empty_tris.buffer.va, (empty_tris.buffer.bytes / 4) as usize).to_vec();
        validate_bvh_buffer(empty_tris.buffer.va, &w, &[], ExpectedKind::Triangles, 4, Some(true));
        dev.destroy_buffer(empty_tris.buffer).unwrap();

        let empty_boxes = dev.create_shape(&[Geometry::Boxes { boxes: &[], opaque: false }]).unwrap();
        let w = dev.queue.slice(empty_boxes.buffer.va, (empty_boxes.buffer.bytes / 4) as usize).to_vec();
        validate_bvh_buffer(empty_boxes.buffer.va, &w, &[], ExpectedKind::Boxes, 4, Some(false));
        dev.destroy_buffer(empty_boxes.buffer).unwrap();

        let empty_scene = dev.create_scene(&[]).unwrap();
        let w = dev.queue.slice(empty_scene.buffer.va, (empty_scene.buffer.bytes / 4) as usize).to_vec();
        validate_bvh_buffer(empty_scene.buffer.va, &w, &[], ExpectedKind::Instances, 1, Some(true));
        dev.destroy_buffer(empty_scene.buffer).unwrap();
    }

    // 2. Triangle counts across leaf, adaptive-bin, and node-width boundaries
    for n in [1usize, 2, 3, 4, 5, 8, 9, 11, 12, 13, 14, 15, 24, 25, 48, 257] {
        let verts = make_mesh_triangles(n, 0x1234 + n as u64);
        let bounds: Vec<Bounds> = verts.chunks_exact(3).map(|c| tri_bounds([c[0], c[1], c[2]])).collect();
        let shape = dev
            .create_shape(&[Geometry::Triangles { vertices: &verts, indices: None, opaque: true }])
            .unwrap();
        let w = dev.queue.slice(shape.buffer.va, (shape.buffer.bytes / 4) as usize).to_vec();
        validate_bvh_buffer(shape.buffer.va, &w, &bounds, ExpectedKind::Triangles, 4, Some(true));
        dev.destroy_buffer(shape.buffer).unwrap();
    }

    // 3. Multi-geometry indexed + non-opaque triangles + NaN inactive triangles
    {
        let verts = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [f32::NAN, 0.0, 0.0],
        ];
        let indices = [[0, 1, 2], [1, 3, 2], [0, 4, 2]];
        let shape = dev
            .create_shape(&[
                Geometry::Triangles { vertices: &verts, indices: Some(&indices), opaque: false },
                Geometry::Triangles { vertices: &verts[..3], indices: None, opaque: true },
            ])
            .unwrap();
        let expected_bounds = vec![
            tri_bounds([verts[0], verts[1], verts[2]]),
            tri_bounds([verts[1], verts[3], verts[2]]),
            tri_bounds([verts[0], verts[1], verts[2]]),
        ];
        let w = dev.queue.slice(shape.buffer.va, (shape.buffer.bytes / 4) as usize).to_vec();
        validate_bvh_buffer(shape.buffer.va, &w, &expected_bounds, ExpectedKind::Triangles, 4, Some(false));
        dev.destroy_buffer(shape.buffer).unwrap();
    }

    // 4. Boxes BLAS across 1, 12, 13, 64 boxes (verifies place_boxes 64-bit VA encoding)
    for n in [1usize, 12, 13, 64] {
        let boxes: Vec<Bounds> = (0..n)
            .map(|i| {
                let x = (i % 8) as f32 * 2.0;
                let y = (i / 8) as f32 * 2.0;
                Bounds { min: [x, y, -1.0], max: [x + 1.0, y + 1.0, 1.0] }
            })
            .collect();
        let shape = dev.create_shape(&[Geometry::Boxes { boxes: &boxes, opaque: false }]).unwrap();
        let w = dev.queue.slice(shape.buffer.va, (shape.buffer.bytes / 4) as usize).to_vec();
        validate_bvh_buffer(shape.buffer.va, &w, &boxes, ExpectedKind::Boxes, 4, Some(false));
        dev.destroy_buffer(shape.buffer).unwrap();
    }

    // 5. Degenerate, collinear, identical-centroid (2000 identical triangles -> stresses MAX_DEPTH=32!)
    {
        let mut verts = Vec::with_capacity(2000 * 3);
        for i in 0..2000 {
            if i % 3 == 0 {
                // Collapsed to a single point
                verts.extend_from_slice(&[[1.0, 2.0, 3.0]; 3]);
            } else if i % 3 == 1 {
                // Collinear along X
                verts.extend_from_slice(&[[0.0, 2.0, 3.0], [1.0, 2.0, 3.0], [2.0, 2.0, 3.0]]);
            } else {
                // Identical centroid with varied extent
                let s = 0.01 * ((i % 10) as f32 + 1.0);
                verts.extend_from_slice(&[
                    [1.0 - s, 2.0, 3.0],
                    [1.0 + s, 2.0 + s, 3.0],
                    [1.0, 2.0 - s, 3.0],
                ]);
            }
        }
        let bounds: Vec<Bounds> = verts.chunks_exact(3).map(|c| tri_bounds([c[0], c[1], c[2]])).collect();
        let shape = dev
            .create_shape(&[Geometry::Triangles { vertices: &verts, indices: None, opaque: true }])
            .unwrap();
        let w = dev.queue.slice(shape.buffer.va, (shape.buffer.bytes / 4) as usize).to_vec();
        let m = validate_bvh_buffer(shape.buffer.va, &w, &bounds, ExpectedKind::Triangles, 4, Some(true));
        assert!(m.binary_max_depth <= 32, "depth exceeded 32: {}", m.binary_max_depth);
        dev.destroy_buffer(shape.buffer).unwrap();
    }

    // 6. Large coordinates (1e30, 1e36), tiny coordinates (1e-20), and subnormal centroid spans (1e-40)
    {
        let verts = vec![
            [-1e36, -1e36, -1e36],
            [-1e36 + 1e30, -1e36, -1e36],
            [-1e36, -1e36 + 1e30, -1e36],
            [1e36, 1e36, 1e36],
            [1e36 - 1e30, 1e36, 1e36],
            [1e36, 1e36 - 1e30, 1e36],
            [0.0, 0.0, 0.0],
            [1e-20, 0.0, 0.0],
            [0.0, 1e-20, 0.0],
            [1e-20, 1e-20, 1e-20],
            [2e-20, 1e-20, 1e-20],
            [1e-20, 2e-20, 1e-20],
        ];
        let bounds: Vec<Bounds> = verts.chunks_exact(3).map(|c| tri_bounds([c[0], c[1], c[2]])).collect();
        let shape = dev
            .create_shape(&[Geometry::Triangles { vertices: &verts, indices: None, opaque: true }])
            .unwrap();
        let w = dev.queue.slice(shape.buffer.va, (shape.buffer.bytes / 4) as usize).to_vec();
        validate_bvh_buffer(shape.buffer.va, &w, &bounds, ExpectedKind::Triangles, 4, Some(true));
        dev.destroy_buffer(shape.buffer).unwrap();

        // Subnormal centroid span (< 1e-38) across 12 triangles -> exercises `scale.is_finite()` guard
        let mut sub_verts = Vec::with_capacity(12 * 3);
        for i in 0..12 {
            let eps = (i as f32) * 1e-41;
            sub_verts.extend_from_slice(&[[eps, 0.0, 0.0], [eps, 1e-41, 0.0], [eps, 0.0, 1e-41]]);
        }
        let sub_bounds: Vec<Bounds> = sub_verts.chunks_exact(3).map(|c| tri_bounds([c[0], c[1], c[2]])).collect();
        let sub_shape = dev
            .create_shape(&[Geometry::Triangles { vertices: &sub_verts, indices: None, opaque: true }])
            .unwrap();
        let w = dev.queue.slice(sub_shape.buffer.va, (sub_shape.buffer.bytes / 4) as usize).to_vec();
        validate_bvh_buffer(sub_shape.buffer.va, &w, &sub_bounds, ExpectedKind::Triangles, 4, Some(true));
        dev.destroy_buffer(sub_shape.buffer).unwrap();
    }

    // 7. TLAS edge cases: 1, 12, 13, 100 instances + flattened singular instance + empty shape skipped
    {
        let unit_verts = make_mesh_triangles(16, 42);
        let unit_shape: RayShape = dev
            .create_shape(&[Geometry::Triangles { vertices: &unit_verts, indices: None, opaque: true }])
            .unwrap();
        let empty_shape: RayShape = dev
            .create_shape(&[Geometry::Triangles { vertices: &[], indices: None, opaque: true }])
            .unwrap();

        let mut instances = Vec::new();
        let mut expected_bounds = Vec::new();
        let mut rng = Rng(9001);
        for i in 0..100 {
            let tx = rng.f32(-50.0, 50.0);
            let ty = rng.f32(-10.0, 10.0);
            let tz = rng.f32(-50.0, 50.0);
            let s = if i % 7 == 0 { -0.5 } else { rng.f32(0.25, 2.0) };
            let transform = [[s, 0.0, 0.0, tx], [0.0, s.abs(), 0.0, ty], [0.0, 0.0, s, tz]];
            let mut inst = Instance::new(&unit_shape, transform);
            inst.custom = i as u32;
            inst.flags = if i % 5 == 0 { flags::NO_FACE_CULL } else { 0 };
            instances.push(inst);

            let mut wb = Bounds::EMPTY;
            for corner in 0..8 {
                let p = [0, 1, 2].map(|k| if (corner >> k) & 1 == 0 { unit_shape.bounds.min[k] } else { unit_shape.bounds.max[k] });
                let q = [
                    transform[0][0] * p[0] + transform[0][3],
                    transform[1][1] * p[1] + transform[1][3],
                    transform[2][2] * p[2] + transform[2][3],
                ];
                for k in 0..3 {
                    wb.min[k] = wb.min[k].min(q[k]);
                    wb.max[k] = wb.max[k].max(q[k]);
                }
            }
            expected_bounds.push(wb);
        }
        // Append singular (zero-det) and empty-shape instances — both must be skipped cleanly
        let mut extra = instances.clone();
        extra.push(Instance::new(&unit_shape, [[0.0; 4]; 3]));
        extra.push(Instance::new(&empty_shape, [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]));

        let scene = dev.create_scene(&extra).unwrap();
        let w = dev.queue.slice(scene.buffer.va, (scene.buffer.bytes / 4) as usize).to_vec();
        validate_bvh_buffer(scene.buffer.va, &w, &expected_bounds, ExpectedKind::Instances, 1, Some(true));
        dev.destroy_buffer(scene.buffer).unwrap();
        dev.destroy_buffer(unit_shape.buffer).unwrap();
        dev.destroy_buffer(empty_shape.buffer).unwrap();
    }
}

fn summarize_ns(mut samples_ns: Vec<u128>) -> (f64, f64, f64) {
    samples_ns.sort_unstable();
    let min = samples_ns[0] as f64 / 1e6;
    let p50 = samples_ns[samples_ns.len() / 2] as f64 / 1e6;
    let p99 = samples_ns[(samples_ns.len() * 99) / 100] as f64 / 1e6;
    (min, p50, p99)
}

#[test]
fn bench_bvh_and_rt_core_pack() {
    let mut dev = make_device(128 << 20);

    // 1. 10,000 triangles BLAS
    {
        let verts = make_mesh_triangles(10_000, 0x10_000);
        let bounds: Vec<Bounds> = verts.chunks_exact(3).map(|c| tri_bounds([c[0], c[1], c[2]])).collect();
        let geom = [Geometry::Triangles { vertices: &verts, indices: None, opaque: true }];

        // Warmup + full bit-level validation
        let shape = dev.create_shape(&geom).unwrap();
        let w = dev.queue.slice(shape.buffer.va, (shape.buffer.bytes / 4) as usize).to_vec();
        let metrics = validate_bvh_buffer(shape.buffer.va, &w, &bounds, ExpectedKind::Triangles, 4, Some(true));
        dev.destroy_buffer(shape.buffer).unwrap();

        let iters = if cfg!(debug_assertions) { 3 } else { 25 };
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            let s = dev.create_shape(black_box(&geom)).unwrap();
            let dt = t0.elapsed().as_nanos();
            black_box(s.bounds);
            dev.destroy_buffer(s.buffer).unwrap();
            samples.push(dt);
        }
        let (min, p50, p99) = summarize_ns(samples);
        println!(
            "BENCH blas_10k: min={min:.3}ms p50={p50:.3}ms p99={p99:.3}ms ({:.2} Mtris/s @ p50) | bin_nodes={} bin_depth={} bin_sah={:.3} | core_nodes={} core_depth={} core_sah={:.3}",
            0.01 / (p50 / 1000.0),
            metrics.binary_nodes,
            metrics.binary_max_depth,
            metrics.binary_sah,
            metrics.core_nodes,
            metrics.core_max_depth,
            metrics.core_sah
        );
    }

    // 2. 50,000 triangles BLAS
    {
        let verts = make_mesh_triangles(50_000, 0x50_000);
        let bounds: Vec<Bounds> = verts.chunks_exact(3).map(|c| tri_bounds([c[0], c[1], c[2]])).collect();
        let geom = [Geometry::Triangles { vertices: &verts, indices: None, opaque: true }];

        let shape = dev.create_shape(&geom).unwrap();
        let w = dev.queue.slice(shape.buffer.va, (shape.buffer.bytes / 4) as usize).to_vec();
        let metrics = validate_bvh_buffer(shape.buffer.va, &w, &bounds, ExpectedKind::Triangles, 4, Some(true));
        dev.destroy_buffer(shape.buffer).unwrap();

        let iters = if cfg!(debug_assertions) { 2 } else { 15 };
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            let s = dev.create_shape(black_box(&geom)).unwrap();
            let dt = t0.elapsed().as_nanos();
            black_box(s.bounds);
            dev.destroy_buffer(s.buffer).unwrap();
            samples.push(dt);
        }
        let (min, p50, p99) = summarize_ns(samples);
        println!(
            "BENCH blas_50k: min={min:.3}ms p50={p50:.3}ms p99={p99:.3}ms ({:.2} Mtris/s @ p50) | bin_nodes={} bin_depth={} bin_sah={:.3} | core_nodes={} core_depth={} core_sah={:.3}",
            0.05 / (p50 / 1000.0),
            metrics.binary_nodes,
            metrics.binary_max_depth,
            metrics.binary_sah,
            metrics.core_nodes,
            metrics.core_max_depth,
            metrics.core_sah
        );
    }

    // 3. 1,000 instances TLAS
    {
        let unit_verts = make_mesh_triangles(32, 0x777);
        let unit_shape = dev
            .create_shape(&[Geometry::Triangles { vertices: &unit_verts, indices: None, opaque: true }])
            .unwrap();
        let mut rng = Rng(0x1000_71a5);
        let mut instances = Vec::with_capacity(1000);
        let mut expected_bounds = Vec::with_capacity(1000);
        for i in 0..1000 {
            let tx = rng.f32(-100.0, 100.0);
            let ty = rng.f32(-20.0, 20.0);
            let tz = rng.f32(-100.0, 100.0);
            let sx = rng.f32(0.3, 2.5);
            let sy = rng.f32(0.3, 2.5);
            let sz = rng.f32(0.3, 2.5);
            let transform = [[sx, 0.0, 0.0, tx], [0.0, sy, 0.0, ty], [0.0, 0.0, sz, tz]];
            let mut inst = Instance::new(&unit_shape, transform);
            inst.custom = i as u32;
            instances.push(inst);

            let mut wb = Bounds::EMPTY;
            for corner in 0..8 {
                let p = [0, 1, 2].map(|k| if (corner >> k) & 1 == 0 { unit_shape.bounds.min[k] } else { unit_shape.bounds.max[k] });
                let q = [
                    transform[0][0] * p[0] + transform[0][3],
                    transform[1][1] * p[1] + transform[1][3],
                    transform[2][2] * p[2] + transform[2][3],
                ];
                for k in 0..3 {
                    wb.min[k] = wb.min[k].min(q[k]);
                    wb.max[k] = wb.max[k].max(q[k]);
                }
            }
            expected_bounds.push(wb);
        }

        let scene = dev.create_scene(&instances).unwrap();
        let w = dev.queue.slice(scene.buffer.va, (scene.buffer.bytes / 4) as usize).to_vec();
        let metrics = validate_bvh_buffer(scene.buffer.va, &w, &expected_bounds, ExpectedKind::Instances, 1, Some(true));
        dev.destroy_buffer(scene.buffer).unwrap();

        let iters = if cfg!(debug_assertions) { 5 } else { 50 };
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            let s = dev.create_scene(black_box(&instances)).unwrap();
            let dt = t0.elapsed().as_nanos();
            black_box(s.buffer);
            dev.destroy_buffer(s.buffer).unwrap();
            samples.push(dt);
        }
        let (min, p50, p99) = summarize_ns(samples);
        println!(
            "BENCH tlas_1k:  min={min:.3}ms p50={p50:.3}ms p99={p99:.3}ms ({:.2} Minst/s @ p50) | bin_nodes={} bin_depth={} bin_sah={:.3} | core_nodes={} core_depth={} core_sah={:.3}",
            0.001 / (p50 / 1000.0),
            metrics.binary_nodes,
            metrics.binary_max_depth,
            metrics.binary_sah,
            metrics.core_nodes,
            metrics.core_max_depth,
            metrics.core_sah
        );
        dev.destroy_buffer(unit_shape.buffer).unwrap();
    }
}
