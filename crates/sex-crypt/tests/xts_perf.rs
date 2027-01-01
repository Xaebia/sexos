// SPDX-License-Identifier: GPL-3.0-only
#![allow(unexpected_cfgs)]

use aes::cipher::{BlockDecrypt, BlockEncrypt, KeyInit};
use aes::{Aes256, Block};
use core::hint::black_box;
use sex_crypt::{Xts, KEY};
use sha2::{Digest, Sha256};
use std::time::{Duration, Instant};

/// Exact copy of the original scalar byte-by-byte IEEE 1619 XTS-AES-256 algorithm
/// used as an oracle for differential bit-exactness verification and baseline speedup comparisons.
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

fn hex_decode(s: &str) -> Vec<u8> {
    assert_eq!(s.len() % 2, 0);
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

fn hex_encode(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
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
    let scalar = ScalarXts::new(&key);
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

    // Scalar 1-block reference timing (subset scaled to keep runtime crisp)
    let scalar_units = (total_units / 10).max(16);
    let scalar_bytes = unit_bytes * scalar_units;
    let mut sbuf = initial.clone();
    let t0 = Instant::now();
    for u in 0..scalar_units as u64 {
        scalar.run(black_box(u), black_box(&mut sbuf), true);
    }
    let scalar_enc_dt = t0.elapsed();
    let t0 = Instant::now();
    for u in (0..scalar_units as u64).rev() {
        scalar.run(black_box(u), black_box(&mut sbuf), false);
    }
    let scalar_dec_dt = t0.elapsed();
    assert_eq!(sbuf, initial, "{label}: scalar round-trip mismatch");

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

    // Multi-unit batched (8 consecutive sectors per tweak batch)
    let multi_count = 8usize;
    let multi_iters = (total_units / multi_count).max(2);
    let multi_total_bytes = unit_bytes * multi_count * multi_iters;
    let mut mbuf = vec![0u8; unit_bytes * multi_count];
    for chunk in mbuf.chunks_exact_mut(unit_bytes) {
        chunk.copy_from_slice(&initial);
    }
    let m_orig = mbuf.clone();
    let t0 = Instant::now();
    for iter in 0..multi_iters {
        xts.encrypt_units(
            black_box((iter * multi_count) as u64),
            unit_bytes,
            black_box(&mut mbuf),
        );
    }
    let multi_enc_dt = t0.elapsed();
    let t0 = Instant::now();
    for iter in (0..multi_iters).rev() {
        xts.decrypt_units(
            black_box((iter * multi_count) as u64),
            unit_bytes,
            black_box(&mut mbuf),
        );
    }
    let multi_dec_dt = t0.elapsed();
    assert_eq!(mbuf, m_orig, "{label}: multi-unit round-trip mismatch");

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

    let scalar_enc_mibs = mib_per_sec(scalar_bytes, scalar_enc_dt);
    let scalar_dec_mibs = mib_per_sec(scalar_bytes, scalar_dec_dt);
    let fast_enc_mibs = mib_per_sec(total_bytes, enc_total);
    let fast_dec_mibs = mib_per_sec(total_bytes, dec_total);
    let multi_enc_mibs = mib_per_sec(multi_total_bytes, multi_enc_dt);
    let multi_dec_mibs = mib_per_sec(multi_total_bytes, multi_dec_dt);

    println!(
        "[{mode}] {label} ({total_units} x {unit_bytes} B = {:.1} MiB):",
        total_bytes as f64 / (1024.0 * 1024.0)
    );
    println!(
        "  SCALAR-1BLK: enc={scalar_enc_mibs:.2} MiB/s | dec={scalar_dec_mibs:.2} MiB/s"
    );
    println!(
        "  ENC: total={fast_enc_mibs:.2} MiB/s ({:.2}x vs scalar, {:.2} ms) | batch min={:.2} MiB/s ({:.1} ns/u) p50={:.2} MiB/s ({:.1} ns/u) p99={:.2} MiB/s ({:.1} ns/u)",
        fast_enc_mibs / scalar_enc_mibs,
        enc_total.as_secs_f64() * 1e3,
        mib_per_sec(batch_bytes, enc_min),
        enc_min.as_secs_f64() * 1e9 / units_per_batch as f64,
        mib_per_sec(batch_bytes, enc_p50),
        enc_p50.as_secs_f64() * 1e9 / units_per_batch as f64,
        mib_per_sec(batch_bytes, enc_p99),
        enc_p99.as_secs_f64() * 1e9 / units_per_batch as f64,
    );
    println!(
        "  DEC: total={fast_dec_mibs:.2} MiB/s ({:.2}x vs scalar, {:.2} ms) | batch min={:.2} MiB/s ({:.1} ns/u) p50={:.2} MiB/s ({:.1} ns/u) p99={:.2} MiB/s ({:.1} ns/u)",
        fast_dec_mibs / scalar_dec_mibs,
        dec_total.as_secs_f64() * 1e3,
        mib_per_sec(batch_bytes, dec_min),
        dec_min.as_secs_f64() * 1e9 / units_per_batch as f64,
        mib_per_sec(batch_bytes, dec_p50),
        dec_p50.as_secs_f64() * 1e9 / units_per_batch as f64,
        mib_per_sec(batch_bytes, dec_p99),
        dec_p99.as_secs_f64() * 1e9 / units_per_batch as f64,
    );
    println!(
        "  UNITS-8x: enc={multi_enc_mibs:.2} MiB/s ({:.2}x vs scalar) | dec={multi_dec_mibs:.2} MiB/s ({:.2}x vs scalar)",
        multi_enc_mibs / scalar_enc_mibs,
        multi_dec_mibs / scalar_dec_mibs,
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
#[should_panic]
fn xts_cts_rejects_short_encrypt() {
    let key = [0x42u8; KEY];
    let mut short = [0u8; 15];
    Xts::new(&key).encrypt_cts(0, &mut short);
}

#[test]
#[should_panic]
fn xts_cts_rejects_short_decrypt() {
    let key = [0x42u8; KEY];
    let mut short = [0u8; 15];
    Xts::new(&key).decrypt_cts(0, &mut short);
}

#[test]
fn ieee_p1619_and_cts_vectors() {
    // IEEE P1619-2007 AES-256-XTS Test Vector 10 (unit = 0xff, 32 B) & unit = 0.
    let key10_vec = hex_decode(
        "2718281828459045235360287471352662497757247093699959574966967627\
         3141592653589793238462643383279502884197169399375105820974944592",
    );
    let key10: [u8; KEY] = key10_vec.try_into().unwrap();
    let xts10 = Xts::new(&key10);

    let pt10: Vec<u8> = (0u8..32).collect();
    let mut buf = pt10.clone();
    xts10.encrypt(0, &mut buf);
    assert_eq!(
        hex_encode(&buf),
        "3a060a8cad115a6f44572e3759e43c8fcad8bfcb233ff6ad71b7c1e7ca651508"
    );
    xts10.decrypt(0, &mut buf);
    assert_eq!(buf, pt10);

    xts10.encrypt(0xff, &mut buf);
    assert_eq!(
        hex_encode(&buf),
        "1c3b3a102f770386e4836c99e370cf9bea00803f5e482357a4ae12d414a3e63b"
    );
    xts10.decrypt(0xff, &mut buf);
    assert_eq!(buf, pt10);

    // IEEE P1619-2007 AES-256-XTS 512B vector (unit = 0x9a78563412).
    let pt15: Vec<u8> = (0..512).map(|i| (i & 0xff) as u8).collect();
    let mut buf15 = pt15.clone();
    xts10.encrypt(0x9a_7856_3412, &mut buf15);
    assert_eq!(
        sha256_hex(&buf15),
        "325b4e57890aaae6f8a2acb8bf4b5a0a942c0cae06b2e33c20c01e660b3d5443"
    );
    assert_eq!(
        hex_encode(&buf15[..32]),
        "3162b656583330233f51774fb65ffa76fe1aaf9259d8c1f770f545a018e28574"
    );
    assert_eq!(
        hex_encode(&buf15[480..]),
        "ea45659fd1b9f1f5a96f63cfcb975b5596af65065eed9a4aebd55140233e46f1"
    );
    xts10.decrypt(0x9a_7856_3412, &mut buf15);
    assert_eq!(buf15, pt15);

    // OpenSSL-verified IEEE 1619 CTS vectors (17 B, 25 B, 31 B, 33 B, 63 B) + u64::MAX wrap.
    let key_cts: [u8; KEY] = core::array::from_fn(|i| ((i * 19 + 3) & 0xff) as u8);
    let xts_cts = Xts::new(&key_cts);
    let cts_cases: &[(usize, &str)] = &[
        (17, "2d5db77e0f2f57cbb86ed160bd026d9a4d"),
        (25, "88af729768fd87b542a220078f591f934da5f1473cdaf25061"),
        (31, "a425847b22fb557198394a2408a3038a4da5f1473cdaf25061f80707b3913b"),
        (33, "4da5f1473cdaf25061f80707b3913b2c11e8bad12e89ef0824950d04063014ba6c"),
        (
            63,
            "4da5f1473cdaf25061f80707b3913b2c6cbb33378922f9f912e728b96c7ae5e9b\
             8e9bd464941be8882bf3c948c4a76e12577f9c94ae1f360254e44c475d4b3",
        ),
    ];
    for &(len, want_hex) in cts_cases {
        let pt: Vec<u8> = (0..len).map(|i| ((i * 11 + 5) & 0xff) as u8).collect();
        let mut ct = pt.clone();
        xts_cts.encrypt_cts(0x1234_5678_9abc_def0, &mut ct);
        assert_eq!(hex_encode(&ct), want_hex, "CTS encrypt mismatch len={len}");
        xts_cts.decrypt_cts(0x1234_5678_9abc_def0, &mut ct);
        assert_eq!(ct, pt, "CTS decrypt mismatch len={len}");
    }

    // u64::MAX unit index vector.
    let pt_max: Vec<u8> = (0..64).map(|i| ((i * 7 + 1) & 0xff) as u8).collect();
    let mut ct_max = pt_max.clone();
    xts_cts.encrypt(u64::MAX, &mut ct_max);
    assert_eq!(
        hex_encode(&ct_max),
        "1acde3dac9dd09433037cf7596097e324c07951079abb144200081c2fc466d41\
         2d19ca1dc4317e63cf5eeb1c27702db595f6d1c9a16d33c96188bcef487d1ad6"
    );
    xts_cts.decrypt(u64::MAX, &mut ct_max);
    assert_eq!(ct_max, pt_max);
}

#[test]
fn xts_cts_all_lengths_and_tamper_detection() {
    let mut rng = XorShift64(0x1337_cafe_d00d_beef);
    let mut key = [0u8; KEY];
    rng.fill(&mut key);
    let xts = Xts::new(&key);

    for len in 16..=271 {
        let mut plain = vec![0u8; len];
        rng.fill(&mut plain);
        let unit = rng.next_u64();

        let mut ct = plain.clone();
        xts.encrypt_cts(unit, &mut ct);
        assert_ne!(ct, plain, "CTS must transform len={len}");

        // Aligned lengths match encrypt() identically.
        if len % 16 == 0 {
            let mut ct_aligned = plain.clone();
            xts.encrypt(unit, &mut ct_aligned);
            assert_eq!(ct, ct_aligned, "CTS aligned parity len={len}");
        }

        // Flipping any ciphertext byte changes decrypted output (tamper diffusion).
        let mut tampered = ct.clone();
        tampered[len - 1] ^= 0x01;
        xts.decrypt_cts(unit, &mut tampered);
        assert_ne!(tampered, plain, "CTS tamper last byte undetected len={len}");

        // Wrong unit number fails to recover plaintext.
        let mut wrong_unit = ct.clone();
        xts.decrypt_cts(unit.wrapping_add(1), &mut wrong_unit);
        assert_ne!(wrong_unit, plain, "CTS wrong unit matched len={len}");

        // Correct decrypt recovers exact plaintext.
        xts.decrypt_cts(unit, &mut ct);
        assert_eq!(ct, plain, "CTS roundtrip mismatch len={len}");
    }
}

#[test]
fn xts_units_batch_parity_and_sector_wrap() {
    let mut rng = XorShift64(0xabcd_ef01_2345_6789);
    let mut key = [0u8; KEY];
    rng.fill(&mut key);
    let fast = Xts::new(&key);
    let oracle = ScalarXts::new(&key);

    for &unit_len in &[16usize, 64, 512, 4096] {
        for &count in &[0usize, 1, 2, 3, 4, 5, 7, 8, 9, 13, 16, 19] {
            // Exercise sector index wrap across u64::MAX -> 0 -> 1 ...
            let start_unit = u64::MAX.wrapping_sub(3);
            let mut plain = vec![0u8; unit_len * count];
            rng.fill(&mut plain);

            let mut got = plain.clone();
            let mut want = plain.clone();
            fast.encrypt_units(start_unit, unit_len, &mut got);
            for (i, chunk) in want.chunks_exact_mut(unit_len).enumerate() {
                oracle.run(start_unit.wrapping_add(i as u64), chunk, true);
            }
            assert_eq!(got, want, "units encrypt mismatch unit_len={unit_len} count={count}");

            fast.decrypt_units(start_unit, unit_len, &mut got);
            assert_eq!(got, plain, "units decrypt roundtrip mismatch unit_len={unit_len} count={count}");
        }
    }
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

#[cfg(feature = "hybrid")]
mod hybrid_perf_parity {
    use core::hint::black_box;
    use ed25519_dalek::{
        Signature as EdSig, Signer as _, SigningKey as EdSk, Verifier as _, VerifyingKey as EdVk,
    };
    use ml_dsa::{
        EncodedSignature as MlDsaEncodedSig, EncodedVerifyingKey as MlDsaEncodedVk,
        ExpandedSigningKey as MlDsaExpandedSk, MlDsa87, Signature as MlDsaSig,
        VerifyingKey as MlDsaVk,
    };
    use ml_kem::{
        Ciphertext as MlKemCt, Decapsulate as _, DecapsulationKey as MlKemDk,
        EncapsulationKey as MlKemEk, KeyExport as _, MlKem1024,
    };
    use sex_crypt::hybrid::{
        hkdf_sha384, sha384, HybridKemCiphertext, HybridKemPublic, HybridKemSecret,
        HybridSignKey, HybridSignature, HybridVerifyKey, SuiteId, ED25519_PK_LEN,
        ED25519_SIG_LEN, X25519_PK_LEN,
    };
    use sha2::{Digest as _, Sha384};
    use std::time::Instant;
    use x25519_dalek::{PublicKey as X25519Pk, StaticSecret as X25519Sk};

    fn uncached_hybrid_sign(ed_seed: &[u8; 32], mldsa_seed: &[u8; 32], domain: &[u8], msg: &[u8]) -> Vec<u8> {
        let mut ctx = Vec::with_capacity(22 + domain.len());
        ctx.extend_from_slice(b"sexos.hybrid.sig.v1:");
        ctx.extend_from_slice(&SuiteId::HybridSigEd25519MlDsa87.to_be_bytes());
        ctx.extend_from_slice(domain);

        let mut h = Sha384::new();
        h.update((ctx.len() as u16).to_be_bytes());
        h.update(&ctx);
        h.update(sha384(msg));
        let ed_transcript: [u8; 48] = h.finalize().into();

        let ed_sk = EdSk::from_bytes(ed_seed);
        let ed_sig = ed_sk.sign(&ed_transcript).to_bytes();
        let mldsa_sk = MlDsaExpandedSk::<MlDsa87>::from_seed(&(*mldsa_seed).into());
        let mldsa_sig = mldsa_sk.sign_deterministic(msg, &ctx).unwrap().encode();
        let mut out = Vec::with_capacity(ED25519_SIG_LEN + mldsa_sig.len());
        out.extend_from_slice(&ed_sig);
        out.extend_from_slice(mldsa_sig.as_slice());
        out
    }

    fn uncached_hybrid_verify(vk_bytes: &[u8], domain: &[u8], msg: &[u8], sig_bytes: &[u8]) -> bool {
        let mut ctx = Vec::with_capacity(22 + domain.len());
        ctx.extend_from_slice(b"sexos.hybrid.sig.v1:");
        ctx.extend_from_slice(&SuiteId::HybridSigEd25519MlDsa87.to_be_bytes());
        ctx.extend_from_slice(domain);

        let mut h = Sha384::new();
        h.update((ctx.len() as u16).to_be_bytes());
        h.update(&ctx);
        h.update(sha384(msg));
        let ed_transcript: [u8; 48] = h.finalize().into();

        let ed_vk = EdVk::from_bytes(vk_bytes[..ED25519_PK_LEN].try_into().unwrap()).unwrap();
        let ed_sig = EdSig::from_bytes(sig_bytes[..ED25519_SIG_LEN].try_into().unwrap());
        if ed_vk.verify(&ed_transcript, &ed_sig).is_err() {
            return false;
        }
        let mldsa_vk_arr = MlDsaEncodedVk::<MlDsa87>::try_from(&vk_bytes[ED25519_PK_LEN..]).unwrap();
        let mldsa_vk = MlDsaVk::<MlDsa87>::decode(&mldsa_vk_arr);
        let mldsa_sig_arr = MlDsaEncodedSig::<MlDsa87>::try_from(&sig_bytes[ED25519_SIG_LEN..]).unwrap();
        let mldsa_sig = MlDsaSig::<MlDsa87>::decode(&mldsa_sig_arr).unwrap();
        mldsa_vk.verify_with_context(msg, &ctx, &mldsa_sig)
    }

    fn uncached_kem_encapsulate(pk_bytes: &[u8], domain: &[u8], ephem_seed: [u8; 32], coin: [u8; 32]) -> (Vec<u8>, [u8; 32]) {
        let x_pk: [u8; 32] = pk_bytes[..X25519_PK_LEN].try_into().unwrap();
        let ephem_sk = X25519Sk::from(ephem_seed);
        let ephem_pk = X25519Pk::from(&ephem_sk).to_bytes();
        let x_ss = ephem_sk.diffie_hellman(&X25519Pk::from(x_pk));
        let ml_arr = ml_kem::array::Array::try_from(&pk_bytes[X25519_PK_LEN..]).unwrap();
        let ml_ek = MlKemEk::<MlKem1024>::new(&ml_arr).unwrap();
        let (ml_ct, ml_ss) = ml_ek.encapsulate_deterministic(&coin.into());

        let mut ikm = [0u8; 64];
        ikm[..32].copy_from_slice(x_ss.as_bytes());
        ikm[32..].copy_from_slice(ml_ss.as_slice());
        let mut salt_hash = Sha384::new();
        salt_hash.update(b"sexos.hybrid.kem.v1:");
        salt_hash.update(SuiteId::HybridKemX25519MlKem1024.to_be_bytes());
        salt_hash.update((domain.len() as u32).to_be_bytes());
        salt_hash.update(domain);
        salt_hash.update(x_pk);
        salt_hash.update(ephem_pk);
        salt_hash.update(sha384(&pk_bytes[X25519_PK_LEN..]));
        salt_hash.update(sha384(ml_ct.as_slice()));
        let salt: [u8; 48] = salt_hash.finalize().into();
        let mut ss = [0u8; 32];
        hkdf_sha384(&salt, &ikm, b"sexos.hybrid.kem.v1.shared_secret", &mut ss).unwrap();

        let mut ct = Vec::with_capacity(X25519_PK_LEN + ml_ct.len());
        ct.extend_from_slice(&ephem_pk);
        ct.extend_from_slice(ml_ct.as_slice());
        (ct, ss)
    }

    fn uncached_kem_decapsulate(x_seed: [u8; 32], ml_seed: [u8; 64], domain: &[u8], ct_bytes: &[u8]) -> [u8; 32] {
        let x_sk = X25519Sk::from(x_seed);
        let x_pk = X25519Pk::from(&x_sk).to_bytes();
        let ephem_pk: [u8; 32] = ct_bytes[..X25519_PK_LEN].try_into().unwrap();
        let x_ss = x_sk.diffie_hellman(&X25519Pk::from(ephem_pk));
        let ml_dk = MlKemDk::<MlKem1024>::from_seed(ml_seed.into());
        let ml_ek_bytes = ml_dk.encapsulation_key().to_bytes();
        let ml_ct = MlKemCt::<MlKem1024>::try_from(&ct_bytes[X25519_PK_LEN..]).unwrap();
        let ml_ss = ml_dk.decapsulate(&ml_ct);

        let mut ikm = [0u8; 64];
        ikm[..32].copy_from_slice(x_ss.as_bytes());
        ikm[32..].copy_from_slice(ml_ss.as_slice());
        let mut salt_hash = Sha384::new();
        salt_hash.update(b"sexos.hybrid.kem.v1:");
        salt_hash.update(SuiteId::HybridKemX25519MlKem1024.to_be_bytes());
        salt_hash.update((domain.len() as u32).to_be_bytes());
        salt_hash.update(domain);
        salt_hash.update(x_pk);
        salt_hash.update(ephem_pk);
        salt_hash.update(sha384(ml_ek_bytes.as_slice()));
        salt_hash.update(sha384(&ct_bytes[X25519_PK_LEN..]));
        let salt: [u8; 48] = salt_hash.finalize().into();
        let mut ss = [0u8; 32];
        hkdf_sha384(&salt, &ikm, b"sexos.hybrid.kem.v1.shared_secret", &mut ss).unwrap();
        ss
    }

    #[test]
    fn hybrid_cached_matches_uncached_bit_exact() {
        let ed_seed = [0x17u8; 32];
        let mldsa_seed = [0x29u8; 32];
        let domain = b"x9.cap.token.v2";
        let msg = b"cap://sexfiles/home/work?ops=rwcd&exp=1893456000";

        let sk = HybridSignKey::from_seeds(ed_seed, mldsa_seed);
        let vk = sk.verifying_key();
        let vk_bytes = vk.to_bytes();
        let sig = sk.sign(domain, msg).unwrap();
        let sig_bytes = sig.to_bytes();
        let ref_sig = uncached_hybrid_sign(&ed_seed, &mldsa_seed, domain, msg);
        assert_eq!(sig_bytes, ref_sig, "HybridSignKey::sign bit-exact parity mismatch");
        assert!(uncached_hybrid_verify(&vk_bytes, domain, msg, &sig_bytes));

        let vk_rt = HybridVerifyKey::from_bytes(&vk_bytes).unwrap();
        let sig_rt = HybridSignature::from_bytes(&sig_bytes).unwrap();
        vk_rt.verify(domain, msg, &sig_rt).unwrap();

        // KEM bit-exact parity
        let x_seed = [0x3du8; 32];
        let ml_seed = [0x4bu8; 64];
        let ephem_seed = [0x51u8; 32];
        let coin = [0x63u8; 32];
        let kem_sk = HybridKemSecret::from_seeds(x_seed, ml_seed);
        let kem_pk = kem_sk.public_key();
        let pk_bytes = kem_pk.to_bytes();
        let kem_pk_rt = HybridKemPublic::from_bytes(&pk_bytes).unwrap();
        assert_eq!(kem_pk, kem_pk_rt);

        let (ct, ss_enc) = kem_pk_rt.encapsulate(b"x9.session", ephem_seed, coin).unwrap();
        let ct_bytes = ct.to_bytes();
        let (ref_ct, ref_ss_enc) = uncached_kem_encapsulate(&pk_bytes, b"x9.session", ephem_seed, coin);
        assert_eq!(ct_bytes, ref_ct, "HybridKemPublic::encapsulate ct mismatch");
        assert_eq!(ss_enc.as_bytes(), &ref_ss_enc, "HybridKemPublic::encapsulate ss mismatch");

        let ct_rt = HybridKemCiphertext::from_bytes(&ct_bytes).unwrap();
        let ss_dec = kem_sk.decapsulate(b"x9.session", &ct_rt).unwrap();
        let ref_ss_dec = uncached_kem_decapsulate(x_seed, ml_seed, b"x9.session", &ct_bytes);
        assert_eq!(ss_dec.as_bytes(), &ref_ss_dec, "HybridKemSecret::decapsulate ss mismatch");
        assert_eq!(ss_enc, ss_dec);
    }

    #[test]
    fn hybrid_perf_bench() {
        let iters = if cfg!(debug_assertions) { 2usize } else { 40usize };
        let ed_seed = [0x11u8; 32];
        let mldsa_seed = [0x22u8; 32];
        let domain = b"x9.cap.token.v2";
        let msg = b"cap://sexfiles/home/work?ops=rwcd&exp=1893456000";

        let sk = HybridSignKey::from_seeds(ed_seed, mldsa_seed);
        let vk = sk.verifying_key();
        let vk_bytes = vk.to_bytes();
        let sig = sk.sign(domain, msg).unwrap();
        let sig_bytes = sig.to_bytes();

        // Warmup
        let _ = black_box(sk.sign(domain, msg).unwrap());
        vk.verify(domain, msg, &sig).unwrap();

        let t0 = Instant::now();
        for _ in 0..iters {
            black_box(uncached_hybrid_sign(&ed_seed, &mldsa_seed, domain, msg));
        }
        let sign_before = t0.elapsed();

        let t0 = Instant::now();
        for _ in 0..iters {
            black_box(sk.sign(black_box(domain), black_box(msg)).unwrap());
        }
        let sign_after = t0.elapsed();

        let t0 = Instant::now();
        for _ in 0..iters {
            assert!(black_box(uncached_hybrid_verify(&vk_bytes, domain, msg, &sig_bytes)));
        }
        let verify_before = t0.elapsed();

        let t0 = Instant::now();
        for _ in 0..iters {
            vk.verify(black_box(domain), black_box(msg), black_box(&sig)).unwrap();
        }
        let verify_after = t0.elapsed();

        // KEM bench
        let x_seed = [0x33u8; 32];
        let ml_seed = [0x44u8; 64];
        let ephem_seed = [0x55u8; 32];
        let coin = [0x66u8; 32];
        let kem_sk = HybridKemSecret::from_seeds(x_seed, ml_seed);
        let kem_pk = kem_sk.public_key();
        let pk_bytes = kem_pk.to_bytes();
        let (ct, _) = kem_pk.encapsulate(b"x9.session", ephem_seed, coin).unwrap();
        let ct_bytes = ct.to_bytes();

        let kem_iters = if cfg!(debug_assertions) { 2usize } else { 100usize };
        let t0 = Instant::now();
        for _ in 0..kem_iters {
            black_box(uncached_kem_encapsulate(&pk_bytes, b"x9.session", ephem_seed, coin));
        }
        let encap_before = t0.elapsed();

        let t0 = Instant::now();
        for _ in 0..kem_iters {
            black_box(kem_pk.encapsulate(black_box(b"x9.session"), black_box(ephem_seed), black_box(coin)).unwrap());
        }
        let encap_after = t0.elapsed();

        let t0 = Instant::now();
        for _ in 0..kem_iters {
            black_box(uncached_kem_decapsulate(x_seed, ml_seed, b"x9.session", &ct_bytes));
        }
        let decap_before = t0.elapsed();

        let t0 = Instant::now();
        for _ in 0..kem_iters {
            black_box(kem_sk.decapsulate(black_box(b"x9.session"), black_box(&ct)).unwrap());
        }
        let decap_after = t0.elapsed();

        let us = |d: std::time::Duration, n: usize| d.as_secs_f64() * 1e6 / n as f64;
        println!(
            "[hybrid] Ed25519+ML-DSA-87 sign ({iters}x): before={:.1} us/op -> after={:.1} us/op ({:.2}x)",
            us(sign_before, iters),
            us(sign_after, iters),
            sign_before.as_secs_f64() / sign_after.as_secs_f64()
        );
        println!(
            "[hybrid] Ed25519+ML-DSA-87 verify ({iters}x): before={:.1} us/op -> after={:.1} us/op ({:.2}x)",
            us(verify_before, iters),
            us(verify_after, iters),
            verify_before.as_secs_f64() / verify_after.as_secs_f64()
        );
        println!(
            "[hybrid] X25519+ML-KEM-1024 encap ({kem_iters}x): before={:.1} us/op -> after={:.1} us/op ({:.2}x)",
            us(encap_before, kem_iters),
            us(encap_after, kem_iters),
            encap_before.as_secs_f64() / encap_after.as_secs_f64()
        );
        println!(
            "[hybrid] X25519+ML-KEM-1024 decap ({kem_iters}x): before={:.1} us/op -> after={:.1} us/op ({:.2}x)",
            us(decap_before, kem_iters),
            us(decap_after, kem_iters),
            decap_before.as_secs_f64() / decap_after.as_secs_f64()
        );
    }
}
