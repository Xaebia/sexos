// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Parity, edge-case, stress, and debug-mode benchmark tests for the RDNA 3.5
//! flat CSR + `BinaryHeap` + bitset linear-scan register allocator.

use sex_bobbin::rdna35::{allocate_with_reserved, linear_scan};
use sex_bobbin::spirv::Error;
use std::hint::black_box;
use std::time::Instant;

/// Exact original reference implementation (per-PC `Vec`s + full `owner` sweep)
/// used as the ground-truth oracle for bit-identical register assignment parity
/// and BEFORE -> AFTER debug-mode timing.
fn linear_scan_ref(
    ranges: &[Option<(usize, usize)>],
    widths: &[u8],
    slots: usize,
    len: usize,
    reserved: Option<(usize, usize, usize)>,
    oom_msg: &'static str,
) -> Result<(Vec<u8>, u32), Error> {
    let mut starts: Vec<Vec<usize>> = vec![Vec::new(); len + 1];
    for (v, r) in ranges.iter().enumerate() {
        if let Some((a, _)) = r {
            starts[*a].push(v);
        }
    }
    let mut phys = vec![0u8; ranges.len()];
    let mut owner: Vec<Option<usize>> = vec![None; slots];
    let mut high = if let Some((reg, _, end)) = reserved {
        if end > 0 {
            owner[reg] = Some(usize::MAX);
            reg + 1
        } else {
            0
        }
    } else {
        0
    };
    for (i, st) in starts.iter().enumerate() {
        if let Some((reg, _, end)) = reserved {
            if i >= end && owner[reg] == Some(usize::MAX) {
                owner[reg] = None;
            }
        }
        for o in owner.iter_mut() {
            if let Some(v) = *o {
                if v != usize::MAX && ranges[v].map_or(true, |r| r.1 <= i && r.0 != i) {
                    *o = None;
                }
            }
        }
        for &v in st {
            let w = widths[v] as usize;
            let align = if w >= 2 { w.min(4) } else { 1 };
            let mut r = 0;
            let mut found = None;
            while r + w <= slots {
                if (r..r + w).all(|x| owner[x].is_none()) {
                    found = Some(r);
                    break;
                }
                r += align;
            }
            let r = found.ok_or(Error::Shape(oom_msg))?;
            for x in r..r + w {
                owner[x] = Some(v);
            }
            phys[v] = r as u8;
            high = high.max(r + w);
        }
    }
    Ok((phys, high as u32))
}

struct XorShift64(u64);

impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn range(&mut self, upper: usize) -> usize {
        if upper == 0 {
            0
        } else {
            (self.next() as usize) % upper
        }
    }
}

fn assert_parity(
    label: &str,
    ranges: &[Option<(usize, usize)>],
    widths: &[u8],
    slots: usize,
    len: usize,
    reserved: Option<(usize, usize, usize)>,
) {
    let want_ls = linear_scan_ref(ranges, widths, slots, len, None, "out of registers");
    let got_ls = linear_scan(ranges, widths, slots, len);
    assert_eq!(got_ls, want_ls, "{label}: linear_scan mismatch");

    let want_res = linear_scan_ref(ranges, widths, slots, len, reserved, "out of VGPRs");
    let got_res = allocate_with_reserved(ranges, widths, slots, len, reserved);
    assert_eq!(got_res, want_res, "{label}: allocate_with_reserved mismatch");
}

#[test]
fn edge_cases_empty_zero_vregs_tied_expirations_and_oom() {
    // len == 0, 0 vregs
    assert_parity("empty_0_0", &[], &[], 255, 0, None);
    assert_parity("empty_0_0_res", &[], &[], 255, 0, Some((0, 0, 1)));
    assert_parity("empty_0_0_res0", &[], &[], 255, 0, Some((0, 0, 0)));
    assert_parity("empty_0_slots", &[], &[], 0, 0, None);

    // Non-zero len, all None intervals
    assert_parity("all_none", &[None, None, None, None], &[1, 2, 3, 4], 16, 64, None);
    assert_parity("all_none_res", &[None, None], &[1, 4], 16, 64, Some((0, 0, 5)));

    // Single-instruction (a == b) intervals: must NOT free before other regs starting at a
    let same_pc = [Some((5, 5)), Some((5, 5)), Some((5, 5)), Some((6, 6))];
    let w_same = [1, 1, 1, 1];
    assert_parity("single_pc_tied", &same_pc, &w_same, 3, 10, None);

    // Tied expiration PCs across mixed widths (1, 2, 3, 4)
    let tied = [
        Some((0, 10)),
        Some((0, 10)),
        Some((0, 10)),
        Some((0, 10)),
        Some((10, 20)),
        Some((10, 20)),
        Some((10, 20)),
        Some((10, 20)),
    ];
    let w_tied = [1, 2, 3, 4, 4, 3, 2, 1];
    assert_parity("tied_mixed_widths", &tied, &w_tied, 16, 25, Some((0, 0, 10)));

    // Zero-width intervals interleaved with real ones
    let zero_w = [Some((0, 5)), Some((0, 5)), Some((0, 5))];
    assert_parity("zero_width", &zero_w, &[0, 1, 0], 1, 8, None);
    assert_parity("zero_width_zero_slots", &[Some((0, 0))], &[0], 0, 1, None);

    // Register pressure exhaustion (exact OOM error strings preserved)
    let full = [Some((0, 10)), Some((0, 10)), Some((0, 10)), Some((0, 10))];
    assert_eq!(linear_scan(&full, &[1, 1, 1, 1], 3, 12), Err(Error::Shape("out of registers")));
    assert_eq!(
        allocate_with_reserved(&full, &[1, 1, 1, 1], 3, 12, None),
        Err(Error::Shape("out of VGPRs"))
    );
    assert_eq!(
        allocate_with_reserved(&[Some((0, 4)), Some((0, 4))], &[1, 1], 2, 8, Some((0, 0, 2))),
        Err(Error::Shape("out of VGPRs"))
    );

    // Reserved reg freed at exact PC `end`
    let after_res = [Some((0, 5)), Some((3, 6)), Some((4, 8))];
    assert_parity("reserved_exact_release", &after_res, &[1, 1, 1], 4, 10, Some((0, 0, 4)));

    // Interval width 3 crossing 64-bit word boundary (63..66 / 60..63 / 66..69)
    let mut cross_ranges = Vec::new();
    let mut cross_widths = Vec::new();
    for _ in 0..63 {
        cross_ranges.push(Some((0, 20)));
        cross_widths.push(1u8);
    }
    cross_ranges.push(Some((0, 20)));
    cross_widths.push(3u8); // must align to 63 (not 64) or 66 depending on original
    cross_ranges.push(Some((1, 10)));
    cross_widths.push(3u8);
    cross_ranges.push(Some((2, 15)));
    cross_widths.push(4u8);
    cross_ranges.push(Some((3, 12)));
    cross_widths.push(2u8);
    assert_parity("word_boundary_w3_w4_w2", &cross_ranges, &cross_widths, 128, 32, None);

    // Width 5 (>4, aligned to 4) crossing 64-bit boundary
    let mut w5_ranges = Vec::new();
    let mut w5_widths = Vec::new();
    for _ in 0..61 {
        w5_ranges.push(Some((0, 30)));
        w5_widths.push(1u8);
    }
    w5_ranges.push(Some((0, 30)));
    w5_widths.push(5u8);
    w5_ranges.push(Some((1, 20)));
    w5_widths.push(5u8);
    assert_parity("word_boundary_w5", &w5_ranges, &w5_widths, 255, 32, None);

    // Inverted range edge case (b < a) defensive parity
    assert_parity("inverted_range", &[Some((5, 2)), Some((5, 5)), Some((6, 7))], &[1, 1, 1], 4, 10, None);
}

#[test]
fn parity_across_small_large_nested_loop_and_spilling_shapes() {
    let mut rng = XorShift64(0xDEAD_BEEF_CAFE_BABEu64);

    // Random parity sweep across len = 64..=4096 and mixed slot counts / widths / reservations.
    for &(len, nvregs, slots, max_span, res_end) in &[
        (64, 96, 32, 18, 0),
        (128, 220, 64, 24, 5),
        (256, 400, 104, 40, 8),
        (512, 800, 128, 60, 12),
        (1024, 1400, 255, 90, 16),
        (2048, 2400, 255, 110, 20),
        (4096, 3600, 255, 120, 24),
    ] {
        let mut ranges = Vec::with_capacity(nvregs);
        let mut widths = Vec::with_capacity(nvregs);
        for _ in 0..nvregs {
            if rng.range(16) == 0 {
                ranges.push(None);
                widths.push(1);
                continue;
            }
            let a = rng.range(len);
            let span = rng.range(max_span);
            let b = (a + span).min(len);
            let w = match rng.range(10) {
                0..=5 => 1,
                6..=7 => 2,
                8 => 4,
                _ => 3,
            };
            ranges.push(Some((a, b)));
            widths.push(w);
        }
        let reserved = (res_end > 0).then_some((0, 0, res_end));
        assert_parity(
            &format!("rand_len{len}_v{nvregs}_s{slots}"),
            &ranges,
            &widths,
            slots,
            len,
            reserved,
        );
    }

    // Nested-loop live-range shape: outer loop pins long-lived accumulators while inner
    // iterations churn short temporaries across 4096 instructions.
    let len = 4096usize;
    let mut ranges = Vec::new();
    let mut widths = Vec::new();
    // 24 outer-loop-carried accumulators (w = 1, 2, 4)
    for k in 0..24 {
        ranges.push(Some((16 + k, len - 16)));
        widths.push([1u8, 2, 4][k % 3]);
    }
    // 8 middle-loop blocks with live-across-block state
    for m in 0..8 {
        let start = 64 + m * 480;
        let end = start + 440;
        for _ in 0..8 {
            ranges.push(Some((start, end)));
            widths.push(1);
        }
        // Short inner temps
        let mut pc = start + 4;
        while pc + 6 < end {
            let live = 1 + rng.range(5);
            ranges.push(Some((pc, pc + live)));
            widths.push(if rng.range(8) == 0 { 2 } else { 1 });
            pc += 2;
        }
    }
    assert_parity("nested_loops_4096", &ranges, &widths, 255, len, Some((0, 0, 12)));

    // High-pressure exhaustion/spilling case
    let mut spill_ranges = Vec::new();
    let mut spill_widths = Vec::new();
    for i in 0..260 {
        spill_ranges.push(Some((i % 8, 200)));
        spill_widths.push(1u8);
    }
    assert_parity("pressure_exhaust_260_in_255", &spill_ranges, &spill_widths, 255, 256, Some((0, 0, 8)));

    // Heap-backed FreeSet (>256 slots) edge case (slots == 300)
    // Verify directly with width 1..=4 (keeping reg index < 256 so u8 cast isn't tested for truncation).
    let mut heap_ranges = Vec::new();
    let mut heap_widths = Vec::new();
    for i in 0..240 {
        heap_ranges.push(Some((i * 2, i * 2 + 120)));
        heap_widths.push([1u8, 2, 3, 4][i % 4]);
    }
    assert_parity("heap_freeset_300_slots", &heap_ranges, &heap_widths, 300, 640, Some((0, 0, 10)));
}

#[test]
fn debug_bench_4096_insts_256_active_regs() {
    let len = 4096usize;
    let slots = 255usize;
    let mut ranges = Vec::with_capacity(4096);
    let mut widths = Vec::with_capacity(4096);

    // Keep ~250..254 active regs continuously (with v0 reserved during prologue) and
    // rotate one retiring/spawning interval every instruction across all 4096 PCs.
    let active_target = 254usize;
    for r in 0..active_target {
        ranges.push(Some((1, 2 + r)));
        widths.push(1u8);
    }
    let mut pc = 2usize;
    while pc < len {
        let end = (pc + active_target).min(len);
        ranges.push(Some((pc, end)));
        widths.push(1u8);
        pc += 1;
    }

    // Also verify exact bit-identical register assignment BEFORE benchmarking.
    let want = linear_scan_ref(&ranges, &widths, slots, len, Some((0, 0, 1)), "out of VGPRs").unwrap();
    let got = allocate_with_reserved(&ranges, &widths, slots, len, Some((0, 0, 1))).unwrap();
    assert_eq!(got, want, "benchmark workload parity mismatch");

    let iters = 10u32;

    let t_before = Instant::now();
    for _ in 0..iters {
        let res = linear_scan_ref(
            black_box(&ranges),
            black_box(&widths),
            black_box(slots),
            black_box(len),
            black_box(Some((0, 0, 1))),
            "out of VGPRs",
        )
        .unwrap();
        black_box(res);
    }
    let before_us = t_before.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let t_after = Instant::now();
    for _ in 0..iters {
        let res = allocate_with_reserved(
            black_box(&ranges),
            black_box(&widths),
            black_box(slots),
            black_box(len),
            black_box(Some((0, 0, 1))),
        )
        .unwrap();
        black_box(res);
    }
    let after_us = t_after.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let speedup = before_us / after_us;
    eprintln!(
        "MV15-RDNA35 debug bench (4096 insts, 254 active + 1 reserved = 255 VGPRs, {} vregs): \
         BEFORE={before_us:.1} us, AFTER={after_us:.1} us, SPEEDUP={speedup:.2}x",
        ranges.len()
    );
    assert!(
        after_us < before_us,
        "expected speedup in debug mode: before={before_us:.1}us after={after_us:.1}us"
    );
}

#[test]
fn real_gfx1151_kernels_remain_deterministic_and_valid() {
    let cases: &[(&str, &[u8])] = &[
        ("dequant_q4k", include_bytes!("../../sex-satin/tests/zebra/dequant_q4k.spv")),
        ("rope", include_bytes!("../../sex-satin/tests/zebra/rope.spv")),
        ("rms_norm", include_bytes!("../../sex-satin/tests/zebra/rms_norm.spv")),
        ("softmax", include_bytes!("../../sex-satin/tests/zebra/softmax.spv")),
        ("matvec_q4k", include_bytes!("../../sex-satin/tests/zebra/matvec_q4k.spv")),
        ("pred_copy_in_loop", include_bytes!("../../sex-satin/tests/regress/pred_copy_in_loop.spv")),
        ("unroll_fold_fuse", include_bytes!("../../sex-satin/tests/regress/unroll_fold_fuse.spv")),
    ];
    for (name, raw) in cases {
        let spv = sex_bobbin::spirv::words_from_bytes(raw).unwrap();
        let a = sex_bobbin::compile_gfx1151(&spv).unwrap();
        let b = sex_bobbin::compile_gfx1151(&spv).unwrap();
        assert_eq!(a.bytes, b.bytes, "{name}: non-deterministic output bytes");
        assert_eq!(a.vgprs, b.vgprs, "{name}: non-deterministic vgprs");
        assert_eq!(a.sgprs, b.sgprs, "{name}: non-deterministic sgprs");
    }
}
