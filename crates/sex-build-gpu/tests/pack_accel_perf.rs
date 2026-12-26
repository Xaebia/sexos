// SPDX-License-Identifier: GPL-3.0-only
//! Bit-exact parity tests, adversarial edge-case hardening checks, and `--release`
//! micro-benchmarks for `sex_build_gpu::pack_accel`.
//!
//! Run parity & edge-case tests:
//!   cargo test -p sex-build-gpu --release --test pack_accel_perf
//!
//! Run `--release` benchmarks:
//!   cargo test -p sex-build-gpu --release --test pack_accel_perf -- --ignored --nocapture

use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use sex_build_gpu::merkle_hash::sha256;
use sex_build_gpu::pack_accel::{
    apply_delta_cpu, compress_archive_cpu, compute_delta_cpu, crc32_ieee, decompress_archive_cpu,
    lz4_compress_block, lz4_decompress_block, BlockCodec, BlockFrameDesc, DeltaOp, PackError,
    PackedArchive, DELTA_MAGIC, PACK_BLOCK_SIZE, PACK_MAGIC,
};

// ---------------------------------------------------------------------------
// Reference implementations (original bit-by-bit CRC32 + original delta)
// ---------------------------------------------------------------------------

fn ref_crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

const REF_ROLLING_WINDOW: usize = 32;

fn ref_adler32_window(slice: &[u8]) -> u32 {
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for &byte in slice {
        a = (a + byte as u32) % 65_521;
        b = (b + a) % 65_521;
    }
    (b << 16) | a
}

fn ref_compute_delta_cpu(old: &[u8], new: &[u8]) -> sex_build_gpu::pack_accel::PatchworkDelta {
    let mut index: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    if old.len() >= REF_ROLLING_WINDOW {
        let mut pos = 0usize;
        while pos + REF_ROLLING_WINDOW <= old.len() {
            let h = ref_adler32_window(&old[pos..pos + REF_ROLLING_WINDOW]);
            let bucket = index.entry(h).or_default();
            if bucket.len() < 8 {
                bucket.push(pos);
            }
            pos += REF_ROLLING_WINDOW;
        }
    }

    let mut ops: Vec<DeltaOp> = Vec::new();
    let mut pending_insert: Vec<u8> = Vec::new();

    for block in new.chunks(PACK_BLOCK_SIZE) {
        let mut i = 0usize;
        while i < block.len() {
            let mut best_match: Option<(usize, usize)> = None;
            if i + REF_ROLLING_WINDOW <= block.len() {
                let h = ref_adler32_window(&block[i..i + REF_ROLLING_WINDOW]);
                if let Some(candidates) = index.get(&h) {
                    for &old_pos in candidates {
                        if old[old_pos..old_pos + REF_ROLLING_WINDOW]
                            == block[i..i + REF_ROLLING_WINDOW]
                        {
                            let mut ml = REF_ROLLING_WINDOW;
                            while i + ml < block.len()
                                && old_pos + ml < old.len()
                                && old[old_pos + ml] == block[i + ml]
                            {
                                ml += 1;
                            }
                            if best_match.map_or(true, |(_, best_len)| ml > best_len) {
                                best_match = Some((old_pos, ml));
                            }
                        }
                    }
                }
            }

            if let Some((old_pos, ml)) = best_match {
                if !pending_insert.is_empty() {
                    ops.push(DeltaOp::Insert {
                        data: core::mem::take(&mut pending_insert),
                    });
                }
                if let Some(DeltaOp::Copy { old_offset, len }) = ops.last_mut() {
                    if (*old_offset as usize) + (*len as usize) == old_pos {
                        *len += ml as u32;
                    } else {
                        ops.push(DeltaOp::Copy {
                            old_offset: old_pos as u32,
                            len: ml as u32,
                        });
                    }
                } else {
                    ops.push(DeltaOp::Copy {
                        old_offset: old_pos as u32,
                        len: ml as u32,
                    });
                }
                i += ml;
            } else {
                pending_insert.push(block[i]);
                i += 1;
            }
        }
    }

    if !pending_insert.is_empty() {
        ops.push(DeltaOp::Insert {
            data: pending_insert,
        });
    }

    sex_build_gpu::pack_accel::PatchworkDelta {
        magic: DELTA_MAGIC,
        old_len: old.len() as u64,
        new_len: new.len() as u64,
        old_sha256: sha256(old),
        new_sha256: sha256(new),
        new_crc32: ref_crc32_ieee(new),
        ops,
    }
}

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn fill(&mut self, len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        while out.len() + 8 <= len {
            out.extend_from_slice(&self.next_u64().to_le_bytes());
        }
        let rem = len - out.len();
        if rem > 0 {
            out.extend_from_slice(&self.next_u64().to_le_bytes()[..rem]);
        }
        out
    }
}

// ---------------------------------------------------------------------------
// 1. CRC32 Bit-Exact Parity Tests
// ---------------------------------------------------------------------------

#[test]
fn crc32_ieee_bit_exact_parity_across_lengths_and_alignments() {
    assert_eq!(crc32_ieee(b""), 0x0000_0000);
    assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);

    let mut rng = XorShift64(0xDEAD_BEEF_CAFE_BABE);
    let buf = rng.fill(512);

    // Exhaustive lengths 0..=260 across all byte alignments 0..16 (exercises head/body/tail).
    for align in 0..16 {
        for len in 0..=260 {
            let slice = &buf[align..align + len];
            assert_eq!(
                crc32_ieee(slice),
                ref_crc32_ieee(slice),
                "crc32 mismatch at align={align}, len={len}"
            );
        }
    }

    // Odd multi-KiB / MiB lengths.
    for &len in &[4095, 4096, 4097, 65_535, 65_536, 65_537, 1_048_589] {
        let data = rng.fill(len);
        assert_eq!(crc32_ieee(&data), ref_crc32_ieee(&data), "len={len}");
    }
}

// ---------------------------------------------------------------------------
// 2. Delta Matching Bit-Exact Parity Tests
// ---------------------------------------------------------------------------

#[test]
fn compute_delta_cpu_bit_exact_parity_with_reference() {
    let mut rng = XorShift64(0x1234_5678_9ABC_DEF0);

    // Tiny and boundary lengths (< 32, == 32, > 32).
    for &old_len in &[0usize, 1, 15, 31, 32, 33, 63, 64, 65, 256] {
        let old = rng.fill(old_len);
        for &new_len in &[0usize, 1, 17, 31, 32, 33, 64, 97, 256] {
            let mut new = rng.fill(new_len);
            if old_len >= 32 && new_len >= 40 {
                // Inject an aligned copy from old into an unaligned position in new.
                new[5..37].copy_from_slice(&old[0..32]);
            }
            let got = compute_delta_cpu(&old, &new);
            let exp = ref_compute_delta_cpu(&old, &new);
            assert_eq!(
                got, exp,
                "parity mismatch old_len={old_len}, new_len={new_len}"
            );
            assert_eq!(apply_delta_cpu(&old, &got).unwrap(), new);
        }
    }

    // Multi-block shifted + patched + repeated-bucket (>8 hits) + match-jump resets.
    let mut old = rng.fill(PACK_BLOCK_SIZE * 3 + 777);
    // Repeat a 32-byte signature 12 times at 32-byte boundaries to stress the 8-candidate cap.
    let sig = *b"SEXOS_REPEATED_32_BYTE_WINDOW_01";
    for k in 0..12 {
        let off = 1024 + k * 64;
        old[off..off + 32].copy_from_slice(&sig);
    }

    let mut new = Vec::with_capacity(old.len() + 4096);
    // Unaligned header insertion at front.
    new.extend_from_slice(&[0x5A; 19]);
    new.extend_from_slice(&old[..PACK_BLOCK_SIZE - 100]);
    // Unmatched patch straddling first 64 KiB boundary.
    new.extend_from_slice(&rng.fill(2500));
    // Copy slice starting mid-old (including 32-byte aligned offset 65536).
    new.extend_from_slice(&old[PACK_BLOCK_SIZE..PACK_BLOCK_SIZE * 2]);
    // Single byte flipped inside repeated signature, followed by valid match.
    new.extend_from_slice(&sig);
    let mut bad_sig = sig;
    bad_sig[31] ^= 0x01;
    new.extend_from_slice(&bad_sig);
    new.extend_from_slice(&old[PACK_BLOCK_SIZE * 2..]);
    new.extend_from_slice(&[0xEE; 17]);

    let got = compute_delta_cpu(&old, &new);
    let exp = ref_compute_delta_cpu(&old, &new);
    assert_eq!(got, exp, "multi-block shifted/patched parity mismatch");
    assert_eq!(apply_delta_cpu(&old, &got).unwrap(), new);
}

// ---------------------------------------------------------------------------
// 3. Adversarial Edge-Case & Bounds Hardening Tests
// ---------------------------------------------------------------------------

#[test]
fn pack_accel_handles_empty_tiny_and_corrupt_inputs_without_panics() {
    // Empty archive round-trip.
    let empty_arch = compress_archive_cpu(&[]);
    assert!(empty_arch.blocks.is_empty());
    let wire = empty_arch.to_bytes();
    let parsed = PackedArchive::from_bytes(&wire).unwrap();
    assert_eq!(decompress_archive_cpu(&parsed).unwrap(), b"");

    // Truncated archive headers (0..60 bytes).
    for len in 0..60 {
        assert!(PackedArchive::from_bytes(&wire[..len]).is_err());
    }

    // Corrupt block_count = u32::MAX (must not overflow or OOM).
    let mut huge_cnt = wire.clone();
    huge_cnt[20..24].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(
        PackedArchive::from_bytes(&huge_cnt),
        Err(PackError::TruncatedPayload)
    );

    // Corrupt total_uncompressed_len = u64::MAX (must not OOM panic).
    let corrupt_arch = PackedArchive {
        block_size: PACK_BLOCK_SIZE as u32,
        total_uncompressed_len: u64::MAX,
        blocks: vec![BlockFrameDesc {
            compressed_offset: 0,
            compressed_len: 4,
            uncompressed_len: 4,
            crc32: crc32_ieee(b"abcd"),
            codec: BlockCodec::Raw,
        }],
        data: b"abcd".to_vec(),
        payload_crc32: 0,
        payload_sha256: [0u8; 32],
    };
    assert!(matches!(
        decompress_archive_cpu(&corrupt_arch),
        Err(PackError::DecompressedLengthMismatch { .. })
    ));

    // Corrupt block offset/len wrapping near u32::MAX.
    let wrap_arch = PackedArchive {
        block_size: PACK_BLOCK_SIZE as u32,
        total_uncompressed_len: 4,
        blocks: vec![BlockFrameDesc {
            compressed_offset: u32::MAX - 2,
            compressed_len: 10,
            uncompressed_len: 4,
            crc32: 0,
            codec: BlockCodec::Raw,
        }],
        data: b"abcd".to_vec(),
        payload_crc32: 0,
        payload_sha256: [0u8; 32],
    };
    assert_eq!(
        decompress_archive_cpu(&wrap_arch),
        Err(PackError::TruncatedPayload)
    );

    // LZ4 corrupt streams: huge expected_len, truncated varint, zero offset, bounds overflow.
    assert!(matches!(
        lz4_decompress_block(b"\x10a", usize::MAX),
        Err(PackError::DecompressedLengthMismatch { .. })
    ));
    assert_eq!(
        lz4_decompress_block(&[0xF0, 0xFF], 1000),
        Err(PackError::CorruptLz4Stream)
    );
    assert_eq!(
        lz4_decompress_block(&[0x1F, b'a', 0x01, 0x00, 0xFF], 1000),
        Err(PackError::CorruptLz4Stream)
    );
    assert_eq!(
        lz4_decompress_block(&[0x10, b'a', 0x00, 0x00], 10),
        Err(PackError::CorruptLz4Stream)
    );
    assert_eq!(
        lz4_decompress_block(&[0x10, b'a', 0x05, 0x00], 10),
        Err(PackError::CorruptLz4Stream)
    );
    // Tiny LZ4 roundtrip 0..=32.
    for len in 0..=32 {
        let src: Vec<u8> = (0..len).map(|i| (i as u8).wrapping_mul(17)).collect();
        let comp = lz4_compress_block(&src);
        assert_eq!(lz4_decompress_block(&comp, src.len()).unwrap(), src);
    }

    // Corrupt PatchworkDelta new_len = u64::MAX must not OOM panic.
    let mut bad_delta = compute_delta_cpu(b"abc", b"abc");
    bad_delta.new_len = u64::MAX;
    assert_eq!(
        apply_delta_cpu(b"abc", &bad_delta),
        Err(PackError::DeltaTargetHashMismatch)
    );

    // Corrupt Copy with u32::MAX offset + len.
    let mut oob_delta = compute_delta_cpu(b"abcdef", b"abcdef");
    oob_delta.ops = vec![DeltaOp::Copy {
        old_offset: u32::MAX,
        len: 16,
    }];
    assert!(matches!(
        apply_delta_cpu(b"abcdef", &oob_delta),
        Err(PackError::DeltaCopyOutOfBounds { .. })
    ));

    // Corrupt magic.
    let mut bad_magic = compute_delta_cpu(b"abc", b"abc");
    bad_magic.magic = *b"BADMAGIC";
    assert_eq!(
        apply_delta_cpu(b"abc", &bad_magic),
        Err(PackError::BadMagic)
    );
    let _ = PACK_MAGIC;
}

// ---------------------------------------------------------------------------
// 4. `--release` Micro-Benchmarks (`-- --ignored --nocapture`)
// ---------------------------------------------------------------------------

fn median(samples: &mut [f64]) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    let mid = samples.len() / 2;
    if samples.len() % 2 == 1 {
        samples[mid]
    } else {
        0.5 * (samples[mid - 1] + samples[mid])
    }
}

fn bench_ns(warmup: usize, trials: usize, iters: usize, mut f: impl FnMut()) -> f64 {
    for _ in 0..warmup {
        f();
    }
    let mut samples = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        for _ in 0..iters {
            f();
        }
        samples.push(t0.elapsed().as_nanos() as f64 / iters as f64);
    }
    median(&mut samples)
}

fn make_realistic_delta_inputs(
    old_size: usize,
    patch_count: usize,
    patch_len: usize,
    shift_bytes: usize,
) -> (Vec<u8>, Vec<u8>) {
    let mut rng = XorShift64(0xCAFE_BABE_1337_BEEF);
    let old = rng.fill(old_size);
    let mut new = Vec::with_capacity(old_size + shift_bytes + 4096);
    new.extend_from_slice(&rng.fill(shift_bytes));
    new.extend_from_slice(&old);

    let stride = (old_size / patch_count.max(1)).max(patch_len + 1);
    for p in 0..patch_count {
        let start = shift_bytes + p * stride + 64;
        if start + patch_len <= new.len() {
            let patch = rng.fill(patch_len);
            new[start..start + patch_len].copy_from_slice(&patch);
        }
    }
    new.extend_from_slice(&rng.fill(4096));
    (old, new)
}

#[test]
#[ignore]
fn bench_pack_accel_release() {
    let mut rng = XorShift64(0x0123_4567_89AB_CDEF);

    // CRC32 benchmarks: 64 KiB, 1 MiB, 4 MiB
    for &(label, size, warmup, trials, iters) in &[
        ("crc32_ieee 64KiB", 64 * 1024usize, 3usize, 7usize, 8usize),
        ("crc32_ieee 1MiB", 1024 * 1024usize, 2usize, 5usize, 2usize),
        (
            "crc32_ieee 4MiB",
            4 * 1024 * 1024usize,
            1usize,
            5usize,
            1usize,
        ),
    ] {
        let buf = rng.fill(size);
        let ns = bench_ns(warmup, trials, iters, || {
            black_box(crc32_ieee(black_box(&buf)));
        });
        let mib_s = (size as f64 / (1024.0 * 1024.0)) / (ns / 1e9);
        println!("{label:<32} : {ns:>12.1} ns  ({mib_s:>8.2} MiB/s)");
    }

    // Delta benchmark 1: 4 MiB shifted + 64 x 4 KiB patches (~256 KiB changed)
    let (old4, new4) = make_realistic_delta_inputs(4 * 1024 * 1024, 64, 4096, 23);
    let delta4 = compute_delta_cpu(&old4, &new4);
    let ns4_sha = bench_ns(1, 5, 1, || {
        black_box(sha256(black_box(&old4)));
        black_box(sha256(black_box(&new4)));
    });
    let ns4 = bench_ns(1, 5, 1, || {
        black_box(compute_delta_cpu(black_box(&old4), black_box(&new4)));
    });
    let mib_s4 = (new4.len() as f64 / (1024.0 * 1024.0)) / (ns4 / 1e9);
    println!(
        "{:<32} : {:>12.1} ns  ({:>8.2} MiB/s)  [copied={} ins={} sha256_floor={:.1} ns]",
        "compute_delta_cpu 4MiB+256KiB",
        ns4,
        mib_s4,
        delta4.copied_bytes(),
        delta4.inserted_bytes(),
        ns4_sha
    );

    // Delta benchmark 2: 2 MiB heavy patch (64 x 16 KiB patches = 1 MiB unmatched + 1 MiB shifted copy)
    let (old2, new2) = make_realistic_delta_inputs(2 * 1024 * 1024, 64, 16 * 1024, 17);
    let delta2 = compute_delta_cpu(&old2, &new2);
    let ns2_sha = bench_ns(1, 5, 1, || {
        black_box(sha256(black_box(&old2)));
        black_box(sha256(black_box(&new2)));
    });
    let ns2 = bench_ns(1, 5, 1, || {
        black_box(compute_delta_cpu(black_box(&old2), black_box(&new2)));
    });
    let mib_s2 = (new2.len() as f64 / (1024.0 * 1024.0)) / (ns2 / 1e9);
    println!(
        "{:<32} : {:>12.1} ns  ({:>8.2} MiB/s)  [copied={} ins={} sha256_floor={:.1} ns]",
        "compute_delta_cpu 2MiB_heavy1MiB",
        ns2,
        mib_s2,
        delta2.copied_bytes(),
        delta2.inserted_bytes(),
        ns2_sha
    );
}
