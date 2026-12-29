// SPDX-License-Identifier: GPL-3.0-only
//! Parity tests and BEFORE -> AFTER release benchmark for `sex_disk::crc32::crc32c_raw`.

use core::hint::black_box;
use sex_disk::crc32::{crc32c, crc32c_raw};
use std::time::Instant;

/// Original 256-entry byte-by-byte Castagnoli table (before this change).
const fn oracle_crc32c_table() -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                (c >> 1) ^ 0x82F6_3B78
            } else {
                c >> 1
            };
            k += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
}

static ORACLE_TABLE: [u32; 256] = oracle_crc32c_table();

#[inline(never)]
fn oracle_crc32c_raw(mut crc: u32, data: &[u8]) -> u32 {
    for &b in data {
        crc = ORACLE_TABLE[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc
}

fn fill_pattern(buf: &mut [u8], mut state: u64) {
    for b in buf {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        *b = (state >> 24) as u8;
    }
}

fn active_backend() -> &'static str {
    if cfg!(all(target_arch = "x86_64", target_feature = "sse4.2")) {
        "x86_64-sse4.2"
    } else if cfg!(all(target_arch = "aarch64", target_feature = "crc")) {
        "aarch64-crc"
    } else {
        "slice-by-8"
    }
}

const SEEDS: &[u32] = &[0x0000_0000, 0xFFFF_FFFF, 0xFFFF_FFFE, 0x1234_5678, 0xDEAD_BEEF, 0xA5A5_5A5A];

#[test]
fn standard_and_boundary_vectors() {
    assert_eq!(crc32c(b""), 0x0000_0000);
    assert_eq!(crc32c(b"123456789"), 0xE306_9283);
    assert_eq!(!crc32c_raw(!0u32, b"123456789"), 0xE306_9283);

    for &seed in SEEDS {
        assert_eq!(crc32c_raw(seed, b""), seed);
        for b in 0u8..=255 {
            assert_eq!(crc32c_raw(seed, &[b]), oracle_crc32c_raw(seed, &[b]));
        }
    }

    let zeros = [0u8; 72];
    let ones = [0xFFu8; 72];
    for len in 0..=72 {
        for &seed in SEEDS {
            assert_eq!(crc32c_raw(seed, &zeros[..len]), oracle_crc32c_raw(seed, &zeros[..len]));
            assert_eq!(crc32c_raw(seed, &ones[..len]), oracle_crc32c_raw(seed, &ones[..len]));
        }
    }
}

#[test]
fn lengths_0_to_64_and_unaligned_offsets() {
    let mut buf = vec![0u8; 8192];
    fill_pattern(&mut buf, 0x5EED_CAFE_BABE_1234);

    for &seed in SEEDS {
        for len in 0..=64 {
            for off in 0..=16 {
                let slice = &buf[off..off + len];
                assert_eq!(
                    crc32c_raw(seed, slice),
                    oracle_crc32c_raw(seed, slice),
                    "mismatch seed={seed:#x} len={len} off={off}"
                );
            }
        }
        for &len in &[65usize, 71, 72, 73, 123, 255, 256, 257, 511, 512, 513, 1024, 4096] {
            for off in 0..=16 {
                let slice = &buf[off..off + len];
                assert_eq!(
                    crc32c_raw(seed, slice),
                    oracle_crc32c_raw(seed, slice),
                    "mismatch seed={seed:#x} len={len} off={off}"
                );
            }
        }
    }
}

#[test]
fn incremental_chunking_and_large_buffers() {
    let mut buf = vec![0u8; 256 * 1024 + 32];
    fill_pattern(&mut buf, 0xC0FF_EE00_F00D_D00D);

    for &seed in &[0u32, !0u32, !1u32, 0x7654_3210] {
        for &off in &[0usize, 1, 3, 5, 7, 11] {
            let full = &buf[off..off + 65536];
            let oracle = oracle_crc32c_raw(seed, full);
            assert_eq!(crc32c_raw(seed, full), oracle);

            for &step in &[1usize, 2, 3, 4, 5, 7, 8, 9, 13, 16, 31, 64, 127, 512, 4096] {
                let mut c = seed;
                for chunk in full.chunks(step) {
                    c = crc32c_raw(c, chunk);
                }
                assert_eq!(c, oracle, "chunk mismatch seed={seed:#x} off={off} step={step}");
            }

            // Irregular alternating chunk schedule hitting all tail branches.
            let schedule = [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 63, 64, 65, 513];
            let mut pos = 0;
            let mut i = 0;
            let mut c = seed;
            while pos < full.len() {
                let take = schedule[i % schedule.len()].min(full.len() - pos);
                c = crc32c_raw(c, &full[pos..pos + take]);
                pos += take;
                i += 1;
            }
            assert_eq!(c, oracle, "irregular schedule mismatch seed={seed:#x} off={off}");
        }

        for &len in &[64 * 1024usize, 64 * 1024 + 7, 128 * 1024 + 13, 256 * 1024] {
            for &off in &[0usize, 1, 3, 7] {
                let s = &buf[off..off + len];
                assert_eq!(crc32c_raw(seed, s), oracle_crc32c_raw(seed, s));
            }
        }
    }
}

struct Stats {
    min_ns: f64,
    p50_ns: f64,
    p99_ns: f64,
    gib_per_s: f64,
}

fn measure<F: FnMut() -> u32>(bytes_per_iter: usize, iters: usize, samples: usize, mut f: F) -> (Stats, u32) {
    for _ in 0..3 {
        let mut acc = 0u32;
        for _ in 0..iters.max(1) {
            acc ^= black_box(f());
        }
        black_box(acc);
    }

    let mut timings = Vec::with_capacity(samples);
    let mut last = 0u32;
    for _ in 0..samples {
        let t0 = Instant::now();
        let mut acc = 0u32;
        for _ in 0..iters {
            acc ^= black_box(f());
        }
        let dt = t0.elapsed().as_nanos() as f64 / iters as f64;
        last = black_box(acc);
        timings.push(dt);
    }
    timings.sort_by(|a, b| a.total_cmp(b));
    let min_ns = timings[0];
    let p50_ns = timings[timings.len() / 2];
    let p99_idx = ((timings.len() - 1) * 99) / 100;
    let p99_ns = timings[p99_idx];
    let gib_per_s = (bytes_per_iter as f64 / (1024.0 * 1024.0 * 1024.0)) / (p50_ns * 1e-9);
    (
        Stats {
            min_ns,
            p50_ns,
            p99_ns,
            gib_per_s,
        },
        last,
    )
}

#[test]
fn bench_crc32c_before_after() {
    let mut buf = vec![0u8; 1024 * 1024 + 16];
    fill_pattern(&mut buf, 0x0123_4567_89AB_CDEF);

    let (scale, samples): (usize, usize) = if cfg!(debug_assertions) {
        (1, 3)
    } else {
        (16, 25)
    };

    let cases: &[(&str, usize, usize, usize, usize)] = &[
        ("len=64B_aligned", 0, 64, 0, 2000 * scale),
        ("len=4KiB_off=3", 3, 4096, 0, 64 * scale),
        ("len=64KiB_aligned", 0, 64 * 1024, 0, 8 * scale),
        ("len=64KiB_chunk512", 0, 64 * 1024, 512, 8 * scale),
        ("len=256KiB_off=5", 5, 256 * 1024, 0, 2 * scale),
        ("len=1MiB_aligned", 0, 1024 * 1024, 0, scale),
    ];

    println!("crc32c_raw backend: {}", active_backend());
    println!(
        "{:<22} {:>10} {:>10} {:>10} {:>9} | {:>10} {:>10} {:>10} {:>9} | {:>7}",
        "case",
        "bef_min_ns",
        "bef_p50_ns",
        "bef_p99_ns",
        "bef_GiB/s",
        "aft_min_ns",
        "aft_p50_ns",
        "aft_p99_ns",
        "aft_GiB/s",
        "speedup"
    );

    for &(name, off, len, chunk, iters) in cases {
        let data = &buf[off..off + len];
        let seed = !0u32;

        let (before, bef_acc) = if chunk == 0 {
            measure(len, iters, samples, || oracle_crc32c_raw(black_box(seed), black_box(data)))
        } else {
            measure(len, iters, samples, || {
                let mut c = black_box(seed);
                for ch in black_box(data).chunks(chunk) {
                    c = oracle_crc32c_raw(c, ch);
                }
                c
            })
        };

        let (after, aft_acc) = if chunk == 0 {
            measure(len, iters, samples, || crc32c_raw(black_box(seed), black_box(data)))
        } else {
            measure(len, iters, samples, || {
                let mut c = black_box(seed);
                for ch in black_box(data).chunks(chunk) {
                    c = crc32c_raw(c, ch);
                }
                c
            })
        };

        assert_eq!(bef_acc, aft_acc, "parity failure in bench case {name}");
        let speedup = before.p50_ns / after.p50_ns;
        println!(
            "{:<22} {:>10.1} {:>10.1} {:>10.1} {:>9.3} | {:>10.1} {:>10.1} {:>10.1} {:>9.3} | {:>6.2}x",
            name,
            before.min_ns,
            before.p50_ns,
            before.p99_ns,
            before.gib_per_s,
            after.min_ns,
            after.p50_ns,
            after.p99_ns,
            after.gib_per_s,
            speedup
        );
    }
}
