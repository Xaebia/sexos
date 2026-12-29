// SPDX-License-Identifier: GPL-3.0-only
#![allow(unexpected_cfgs)]

use aes::cipher::{BlockDecrypt, BlockEncrypt, KeyInit};
use aes::{Aes256, Block};
use core::hint::black_box;
use sex_crypt::{Xts, KEY};
use sha2::{Digest, Sha256};
use std::time::{Duration, Instant};

/// Exact copy of the original scalar byte-by-byte IEEE 1619 XTS-AES-256 algorithm
/// used as an oracle for differential bit-exactness verification.
struct ScalarXts {
    data: Aes256,
    tweak: Aes256,
}

impl ScalarXts {
    fn new(key: &[u8; KEY]) -> Self {
        Self {
            data: Aes256::new_from_slice(&key[..32]).unwrap(),
            tweak: Aes256::new_from_slice(&key[32..]).unwrap(),
        }
    }

    fn first_tweak(&self, unit: u64) -> [u8; 16] {
        let mut t = [0u8; 16];
        t[..8].copy_from_slice(&unit.to_le_bytes());
        let mut b = Block::from(t);
        self.tweak.encrypt_block(&mut b);
        b.into()
    }

    fn run(&self, unit: u64, data: &mut [u8], enc: bool) {
        assert!(data.len() % 16 == 0 && !data.is_empty());
        let mut t = self.first_tweak(unit);
        for chunk in data.chunks_exact_mut(16) {
            for (c, k) in chunk.iter_mut().zip(&t) {
                *c ^= k;
            }
            let mut b = Block::clone_from_slice(chunk);
            if enc {
                self.data.encrypt_block(&mut b);
            } else {
                self.data.decrypt_block(&mut b);
            }
            for ((c, x), k) in chunk.iter_mut().zip(b.iter()).zip(&t) {
                *c = x ^ k;
            }
            let carry = t[15] >> 7;
            for i in (1..16).rev() {
                t[i] = (t[i] << 1) | (t[i - 1] >> 7);
            }
            t[0] = (t[0] << 1) ^ (carry * 0x87);
        }
    }
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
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
    fn fill(&mut self, buf: &mut [u8]) {
        for chunk in buf.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            let n = chunk.len();
            chunk.copy_from_slice(&v[..n]);
        }
    }
}

fn percentile_sorted(sorted: &[Duration], num: usize, den: usize) -> Duration {
    let idx = ((sorted.len() - 1) * num) / den;
    sorted[idx]
}

fn mib_per_sec(bytes: usize, dur: Duration) -> f64 {
    let secs = dur.as_secs_f64();
    if secs <= 0.0 {
        return f64::INFINITY;
    }
    (bytes as f64 / (1024.0 * 1024.0)) / secs
}

const EXPECTED_4096B_FNV: u64 = 0xb5ea1a85388d78c8;
const EXPECTED_4096B_SHA: &str = "e946074875a4cafcd476470ca0457efde07bd4ce0fc909360c5a54e9f573d810";
const EXPECTED_512B_FNV: u64 = 0x722cda5de3f8f2a7;
const EXPECTED_512B_SHA: &str = "07ede2bfd6496418f7ca5738db92e1317393d9b22fa09cba74069e6b0b7f7e55";

fn bench_unit_size(
    label: &str,
    unit_bytes: usize,
    batches: usize,
    units_per_batch: usize,
    warmup_units: usize,
    expected_digest: Option<(u64, &str)>,
) {
    let key: [u8; KEY] = core::array::from_fn(|i| (i as u8).wrapping_mul(37).wrapping_add(11));
    let xts = Xts::new(&key);
    let initial: Vec<u8> = (0..unit_bytes)
        .map(|i| ((i.wrapping_mul(131).wrapping_add(17)) & 0xff) as u8)
        .collect();

    // Untimed warmup
    let mut warm = initial.clone();
    for u in 0..warmup_units as u64 {
        xts.encrypt(black_box(u), black_box(&mut warm));
    }
    for u in (0..warmup_units as u64).rev() {
        xts.decrypt(black_box(u), black_box(&mut warm));
    }
    assert_eq!(warm, initial, "{label}: warmup round-trip mismatch");

    let total_units = batches * units_per_batch;
    let batch_bytes = unit_bytes * units_per_batch;
    let total_bytes = unit_bytes * total_units;

    let mut buf = initial.clone();
    let mut enc_samples = Vec::with_capacity(batches);
    let mut enc_total = Duration::ZERO;
    for b in 0..batches {
        let base = (b * units_per_batch) as u64;
        let t0 = Instant::now();
        for i in 0..units_per_batch as u64 {
            xts.encrypt(black_box(base + i), black_box(&mut buf));
        }
        let dt = t0.elapsed();
        enc_total += dt;
        enc_samples.push(dt);
    }

    let ct_fnv = fnv1a64(&buf);
    let ct_sha = sha256_hex(&buf);
    if let Some((want_fnv, want_sha)) = expected_digest {
        assert_eq!(ct_fnv, want_fnv, "{label}: FNV-1a ciphertext digest mismatch vs BEFORE baseline");
        assert_eq!(ct_sha, want_sha, "{label}: SHA-256 ciphertext digest mismatch vs BEFORE baseline");
    }

    let mut dec_samples = Vec::with_capacity(batches);
    let mut dec_total = Duration::ZERO;
    for b in (0..batches).rev() {
        let base = (b * units_per_batch) as u64;
        let t0 = Instant::now();
        for i in (0..units_per_batch as u64).rev() {
            xts.decrypt(black_box(base + i), black_box(&mut buf));
        }
        let dt = t0.elapsed();
        dec_total += dt;
        dec_samples.push(dt);
    }

    assert_eq!(buf, initial, "{label}: full decrypt round-trip mismatch");

    enc_samples.sort_unstable();
    dec_samples.sort_unstable();

    let enc_min = enc_samples[0];
    let enc_p50 = percentile_sorted(&enc_samples, 50, 100);
    let enc_p99 = percentile_sorted(&enc_samples, 99, 100);

    let dec_min = dec_samples[0];
    let dec_p50 = percentile_sorted(&dec_samples, 50, 100);
    let dec_p99 = percentile_sorted(&dec_samples, 99, 100);

    let mode = if cfg!(aes_force_soft) {
        "aes_force_soft"
    } else if cfg!(aes_armv8) {
        "host-armv8"
    } else {
        "host-default"
    };

    println!(
        "[{mode}] {label} ({total_units} x {unit_bytes} B = {:.1} MiB):",
        total_bytes as f64 / (1024.0 * 1024.0)
    );
    println!(
        "  ENC: total={:.2} MiB/s ({:.2} ms) | batch min={:.2} MiB/s ({:.1} ns/u) p50={:.2} MiB/s ({:.1} ns/u) p99={:.2} MiB/s ({:.1} ns/u)",
        mib_per_sec(total_bytes, enc_total),
        enc_total.as_secs_f64() * 1e3,
        mib_per_sec(batch_bytes, enc_min),
        enc_min.as_secs_f64() * 1e9 / units_per_batch as f64,
        mib_per_sec(batch_bytes, enc_p50),
        enc_p50.as_secs_f64() * 1e9 / units_per_batch as f64,
        mib_per_sec(batch_bytes, enc_p99),
        enc_p99.as_secs_f64() * 1e9 / units_per_batch as f64,
    );
    println!(
        "  DEC: total={:.2} MiB/s ({:.2} ms) | batch min={:.2} MiB/s ({:.1} ns/u) p50={:.2} MiB/s ({:.1} ns/u) p99={:.2} MiB/s ({:.1} ns/u)",
        mib_per_sec(total_bytes, dec_total),
        dec_total.as_secs_f64() * 1e3,
        mib_per_sec(batch_bytes, dec_min),
        dec_min.as_secs_f64() * 1e9 / units_per_batch as f64,
        mib_per_sec(batch_bytes, dec_p50),
        dec_p50.as_secs_f64() * 1e9 / units_per_batch as f64,
        mib_per_sec(batch_bytes, dec_p99),
        dec_p99.as_secs_f64() * 1e9 / units_per_batch as f64,
    );
    println!("  DIGEST: fnv1a64=0x{ct_fnv:016x} sha256={ct_sha}");
}

#[test]
fn xts_perf_bench() {
    if cfg!(debug_assertions) {
        // Keep debug `cargo test` fast while still exercising the full harness.
        bench_unit_size("4096B-smoke", 4096, 2, 4, 2, None);
        bench_unit_size("512B-smoke", 512, 2, 4, 2, None);
    } else {
        // Full 10,000 x 4,096 B (40 MiB) + 10,000 x 512 B (5 MiB) release falsification bench.
        bench_unit_size(
            "4096B",
            4096,
            25,
            400,
            400,
            Some((EXPECTED_4096B_FNV, EXPECTED_4096B_SHA)),
        );
        bench_unit_size(
            "512B",
            512,
            25,
            400,
            400,
            Some((EXPECTED_512B_FNV, EXPECTED_512B_SHA)),
        );
    }
}

#[test]
#[should_panic]
fn xts_rejects_empty_encrypt() {
    let key = [0x42u8; KEY];
    let mut empty = [];
    Xts::new(&key).encrypt(0, &mut empty);
}

#[test]
#[should_panic]
fn xts_rejects_empty_decrypt() {
    let key = [0x42u8; KEY];
    let mut empty = [];
    Xts::new(&key).decrypt(0, &mut empty);
}

#[test]
#[should_panic]
fn xts_rejects_unaligned_length() {
    let key = [0x42u8; KEY];
    let mut bad = [0u8; 17];
    Xts::new(&key).encrypt(0, &mut bad);
}

#[test]
fn xts_differential_against_scalar_reference() {
    let mut rng = XorShift64(0x9e37_79b9_7f4a_7c15);

    // All valid multi-lengths covering 1..16 blocks + 512 B + 4096 B.
    let lengths = [
        16usize, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 512, 4096,
    ];
    let special_units = [0u64, 1, 2, 7, 255, 0x1_2345_6789, u64::MAX - 1, u64::MAX];

    for round in 0..4 {
        let mut key = [0u8; KEY];
        rng.fill(&mut key);
        let fast = Xts::new(&key);
        let oracle = ScalarXts::new(&key);

        for &len in &lengths {
            let unit = if round < 2 {
                special_units[(len / 16 + round) % special_units.len()]
            } else {
                rng.next_u64()
            };

            let mut plain = vec![0u8; len];
            rng.fill(&mut plain);

            let mut got_ct = plain.clone();
            let mut want_ct = plain.clone();
            fast.encrypt(unit, &mut got_ct);
            oracle.run(unit, &mut want_ct, true);
            assert_eq!(got_ct, want_ct, "encrypt mismatch: round={round} len={len} unit={unit:#x}");

            let mut got_pt = got_ct.clone();
            let mut want_pt = want_ct.clone();
            fast.decrypt(unit, &mut got_pt);
            oracle.run(unit, &mut want_pt, false);
            assert_eq!(got_pt, want_pt, "decrypt mismatch: round={round} len={len} unit={unit:#x}");
            assert_eq!(got_pt, plain, "roundtrip mismatch: round={round} len={len} unit={unit:#x}");
        }
    }
}

#[test]
fn xts_tweak_carry_coverage() {
    // Exercise 512 distinct units across 256-byte buffers so bit-127 carry,
    // bit-63 carry, both carries, and neither carry are thoroughly covered across
    // all 8 lane positions of an 8-block batch.
    let key: [u8; KEY] = core::array::from_fn(|i| (i as u8) ^ 0xa5);
    let fast = Xts::new(&key);
    let oracle = ScalarXts::new(&key);
    let mut rng = XorShift64(0xdead_beef_cafe_babe);

    let mut saw_hi_carry = false;
    let mut saw_mid_carry = false;
    let mut saw_both_carry = false;

    for unit in 0..512u64 {
        let t = oracle.first_tweak(unit);
        let hi = (t[15] & 0x80) != 0;
        let mid = (t[7] & 0x80) != 0;
        saw_hi_carry |= hi && !mid;
        saw_mid_carry |= !hi && mid;
        saw_both_carry |= hi && mid;

        let mut buf_fast = [0u8; 256];
        rng.fill(&mut buf_fast);
        let mut buf_ref = buf_fast;

        fast.encrypt(unit, &mut buf_fast);
        oracle.run(unit, &mut buf_ref, true);
        assert_eq!(buf_fast, buf_ref, "carry coverage enc unit={unit}");

        fast.decrypt(unit, &mut buf_fast);
        oracle.run(unit, &mut buf_ref, false);
        assert_eq!(buf_fast, buf_ref, "carry coverage dec unit={unit}");
    }

    assert!(saw_hi_carry && saw_mid_carry && saw_both_carry);
}
