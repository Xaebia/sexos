// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Security invariants (fail-before/pass-after) and `--release` micro-benchmarks for
//! `cbor`, `qr`, and `noise` in `leeloo-wink`.

use core::hint::black_box;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use leeloo_wink::cbor::Value;
use leeloo_wink::hybrid::{QrOffer, Request};
use leeloo_wink::noise::Crypter;
use leeloo_wink::qr::{self, Ecc, QrCode, Segment};
use leeloo_wink::Error;

struct CountingAlloc;

static CUR_ALLOC: AtomicUsize = AtomicUsize::new(0);
static PEAK_ALLOC: AtomicUsize = AtomicUsize::new(0);
static TOTAL_ALLOC: AtomicUsize = AtomicUsize::new(0);
static TRACK_LO: AtomicUsize = AtomicUsize::new(0);
static TRACK_HI: AtomicUsize = AtomicUsize::new(0);
static ALLOC_LOCK: Mutex<()> = Mutex::new(());

#[global_allocator]
static ALLOCATOR: CountingAlloc = CountingAlloc;

#[inline(always)]
fn on_tracked_thread() -> bool {
    let hi = TRACK_HI.load(Ordering::Relaxed);
    if hi == 0 {
        return false;
    }
    let marker = 0u8;
    let sp = (&marker as *const u8) as usize;
    let lo = TRACK_LO.load(Ordering::Relaxed);
    sp >= lo && sp <= hi
}

#[inline(always)]
fn record_alloc(sz: usize) {
    TOTAL_ALLOC.fetch_add(sz, Ordering::Relaxed);
    let cur = CUR_ALLOC.fetch_add(sz, Ordering::Relaxed) + sz;
    let mut peak = PEAK_ALLOC.load(Ordering::Relaxed);
    while cur > peak {
        match PEAK_ALLOC.compare_exchange_weak(peak, cur, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(x) => peak = x,
        }
    }
}

#[inline(always)]
fn record_dealloc(sz: usize) {
    let _ = CUR_ALLOC.try_update(Ordering::Relaxed, Ordering::Relaxed, |cur| Some(cur.saturating_sub(sz)));
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = System.alloc(layout);
        if !p.is_null() && on_tracked_thread() {
            record_alloc(layout.size());
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if on_tracked_thread() {
            record_dealloc(layout.size());
        }
        System.dealloc(ptr, layout);
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = System.realloc(ptr, layout, new_size);
        if !p.is_null() && on_tracked_thread() {
            let old = layout.size();
            if new_size > old {
                TOTAL_ALLOC.fetch_add(new_size, Ordering::Relaxed);
                let diff = new_size - old;
                let cur = CUR_ALLOC.fetch_add(diff, Ordering::Relaxed) + diff;
                let mut peak = PEAK_ALLOC.load(Ordering::Relaxed);
                while cur > peak {
                    match PEAK_ALLOC.compare_exchange_weak(peak, cur, Ordering::Relaxed, Ordering::Relaxed) {
                        Ok(_) => break,
                        Err(x) => peak = x,
                    }
                }
            } else {
                record_dealloc(old - new_size);
            }
        }
        p
    }
}

#[inline(never)]
fn measure_alloc<F: FnOnce() -> R, R>(f: F) -> (R, usize, usize) {
    let _guard = ALLOC_LOCK.lock().unwrap();
    let anchor = 0u8;
    let hi = (&anchor as *const u8) as usize;
    let lo = hi.saturating_sub(64 * 1024);
    CUR_ALLOC.store(0, Ordering::SeqCst);
    PEAK_ALLOC.store(0, Ordering::SeqCst);
    TOTAL_ALLOC.store(0, Ordering::SeqCst);
    TRACK_LO.store(lo, Ordering::SeqCst);
    TRACK_HI.store(hi, Ordering::SeqCst);
    let r = f();
    TRACK_HI.store(0, Ordering::SeqCst);
    TRACK_LO.store(0, Ordering::SeqCst);
    (r, PEAK_ALLOC.load(Ordering::SeqCst), TOTAL_ALLOC.load(Ordering::SeqCst))
}

#[test]
fn cbor_rejects_oom_prealloc_bombs_with_bounded_memory() {
    // 1a. Map claiming n = 1_048_571 in a 1 MiB buffer: 2*n > remaining -> 0 B allocated.
    let mut bomb_map_over = vec![0u8; 1_048_576];
    bomb_map_over[0] = 0xba;
    bomb_map_over[1..5].copy_from_slice(&(1_048_571u32).to_be_bytes());
    let t0 = Instant::now();
    let (res, peak, total) = measure_alloc(|| black_box(Value::decode(black_box(&bomb_map_over))));
    let dt = t0.elapsed();
    assert_eq!(res, Err(Error::Malformed));
    assert_eq!(peak, 0, "expected 0 B alloc when 2*n > remaining, got {peak} B");
    assert_eq!(total, 0);
    if !cfg!(debug_assertions) {
        assert!(dt.as_micros() < 1000, "too slow: {dt:?}");
    }

    // 1b. Map claiming n = 524_285 (2*n <= remaining) with early duplicate / invalid body:
    // before: 32 MiB pre-alloc; after: 4 KiB capped initial vec (64 * 64 B).
    let mut bomb_map_half = vec![0u8; 1_048_576];
    bomb_map_half[0] = 0xba;
    bomb_map_half[1..5].copy_from_slice(&(524_285u32).to_be_bytes());
    let t0 = Instant::now();
    let (res2, peak2, total2) = measure_alloc(|| black_box(Value::decode(black_box(&bomb_map_half))));
    let dt2 = t0.elapsed();
    assert_eq!(res2, Err(Error::Malformed));
    assert!(peak2 <= 8 * 1024, "expected <= 8 KiB alloc, got {peak2} B");
    assert!(total2 <= 8 * 1024);
    if !cfg!(debug_assertions) {
        assert!(dt2.as_micros() < 1000, "too slow: {dt2:?}");
    }

    // 1c. Array claiming n = 1_048_571 in 1 MiB with invalid first element (0xff):
    // before: 32 MiB pre-alloc; after: 2 KiB capped initial vec (64 * 32 B).
    let mut bomb_arr = vec![0u8; 1_048_576];
    bomb_arr[0] = 0x9a;
    bomb_arr[1..5].copy_from_slice(&(1_048_571u32).to_be_bytes());
    bomb_arr[5] = 0xff;
    let (res3, peak3, _) = measure_alloc(|| black_box(Value::decode(black_box(&bomb_arr))));
    assert_eq!(res3, Err(Error::Malformed));
    assert!(peak3 <= 4 * 1024, "expected <= 4 KiB alloc, got {peak3} B");

    // 1d. Map claiming u64::MAX entries -> rejected before allocation.
    let mut bomb_u64 = vec![0xbb, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00];
    let (res4, peak4, _) = measure_alloc(|| black_box(Value::decode(black_box(&bomb_u64))));
    assert_eq!(res4, Err(Error::Malformed));
    assert_eq!(peak4, 0);
    bomb_u64[0] = 0x9b;
    let (res5, peak5, _) = measure_alloc(|| black_box(Value::decode(black_box(&bomb_u64))));
    assert_eq!(res5, Err(Error::Malformed));
    assert_eq!(peak5, 0);
}

#[test]
fn cbor_enforces_recursion_depth_cap_on_arrays_maps_and_tags() {
    // 16 levels of nesting (depth 0..=15 containers containing depth-16 scalar 0x00) -> Ok.
    let mut ok_arr = vec![0x81; 16];
    ok_arr.push(0x00);
    assert!(Value::decode(&ok_arr).is_ok());

    // 17 levels of arrays -> Err(Malformed).
    let mut bad_arr = vec![0x81; 17];
    bad_arr.push(0x00);
    assert_eq!(Value::decode(&bad_arr), Err(Error::Malformed));

    // 17 levels of maps (value nesting): [0xa1, 0x00] repeated 17 times + 0x00 -> Err.
    let mut ok_map = Vec::new();
    for _ in 0..16 {
        ok_map.extend_from_slice(&[0xa1, 0x00]);
    }
    ok_map.push(0x00);
    assert!(Value::decode(&ok_map).is_ok());

    let mut bad_map = Vec::new();
    for _ in 0..17 {
        bad_map.extend_from_slice(&[0xa1, 0x00]);
    }
    bad_map.push(0x00);
    assert_eq!(Value::decode(&bad_map), Err(Error::Malformed));

    // 17 levels of maps (key nesting) -> Err.
    let mut bad_map_key = vec![0xa1; 17];
    bad_map_key.push(0x00);
    for _ in 0..17 {
        bad_map_key.push(0x00);
    }
    assert_eq!(Value::decode(&bad_map_key), Err(Error::Malformed));

    // 17 levels of tags (major 6) -> Err.
    let mut ok_tag = vec![0xc0; 16];
    ok_tag.push(0x00);
    assert_eq!(Value::decode(&ok_tag), Ok(Value::Uint(0)));
    let mut bad_tag = vec![0xc0; 17];
    bad_tag.push(0x00);
    assert_eq!(Value::decode(&bad_tag), Err(Error::Malformed));
}

#[test]
fn cbor_preserves_exact_duplicate_key_semantics_across_linear_and_hashed_sizes() {
    // Distinct types that look similar must be accepted even across >16 entries.
    let mut distinct: Vec<(Value, Value)> = (0..32u64).map(|i| (Value::Uint(i), Value::Uint(i))).collect();
    distinct.push((Value::Neg(0), Value::Uint(100))); // -1 != 0
    distinct.push((Value::Text("1".into()), Value::Uint(101)));
    distinct.push((Value::Bytes(b"1".to_vec()), Value::Uint(102)));
    distinct.push((Value::Bool(true), Value::Uint(103)));
    distinct.push((Value::Bool(false), Value::Uint(104)));
    distinct.push((Value::Null, Value::Uint(105)));
    distinct.push((Value::Array(vec![Value::Uint(1), Value::Uint(2)]), Value::Uint(106)));
    distinct.push((Value::Map(vec![(Value::Uint(1), Value::Uint(2))]), Value::Uint(107)));
    let enc = Value::Map(distinct.clone()).encode();
    assert_eq!(Value::decode(&enc).unwrap(), Value::Map(distinct.clone()));

    // Duplicate at tail in hashed regime (N > 16): non-canonical 2-byte encoding of Uint(0) (`0x18 0x00`)
    let mut raw_dup_noncanon = Value::Map(distinct.clone()).encode();
    // Bump map count header from 40 (`0x98 0x28` -> `0xb8 0x28`) to 41 (`0xb8 0x29`).
    assert_eq!(raw_dup_noncanon[0], 0xb8);
    raw_dup_noncanon[1] += 1;
    raw_dup_noncanon.extend_from_slice(&[0x18, 0x00, 0x00]);
    assert_eq!(Value::decode(&raw_dup_noncanon), Err(Error::Malformed));

    // Tagged duplicate key `Tag(0, Uint(5))` (`0xc0 0x05`) matching earlier `Uint(5)`
    let mut raw_dup_tag = Value::Map(distinct.clone()).encode();
    raw_dup_tag[1] += 1;
    raw_dup_tag.extend_from_slice(&[0xc0, 0x05, 0x00]);
    assert_eq!(Value::decode(&raw_dup_tag), Err(Error::Malformed));

    // Duplicate nested Array key at tail
    let mut dup_arr = distinct.clone();
    dup_arr.push((Value::Array(vec![Value::Uint(1), Value::Uint(2)]), Value::Null));
    assert_eq!(Value::decode(&Value::Map(dup_arr).encode()), Err(Error::Malformed));

    // Duplicate nested Map key at tail
    let mut dup_map = distinct;
    dup_map.push((Value::Map(vec![(Value::Uint(1), Value::Uint(2))]), Value::Null));
    assert_eq!(Value::decode(&Value::Map(dup_map).encode()), Err(Error::Malformed));
}

#[test]
fn cbor_1mib_crafted_map_perf_and_alloc_budget() {
    // 1. Valid ~1 MiB map with 4,096 keys: < 2 MiB peak/total alloc, fast O(N) decode.
    let entries: Vec<(Value, Value)> = (0..4096u64)
        .map(|i| (Value::Uint(i), Value::Bytes(vec![(i & 0xff) as u8; 245])))
        .collect();
    let big_map = Value::Map(entries).encode();
    assert!(big_map.len() > 1_000_000);
    let (res, peak, total) = measure_alloc(|| black_box(Value::decode(black_box(&big_map))));
    assert!(res.is_ok());
    assert!(peak < 2 * 1024 * 1024, "peak alloc {peak} >= 2 MiB");
    assert!(total < 2 * 1024 * 1024, "total alloc {total} >= 2 MiB");
    let mut best_valid = core::time::Duration::MAX;
    for _ in 0..5 {
        let t0 = Instant::now();
        let r = black_box(Value::decode(black_box(&big_map))).unwrap();
        best_valid = best_valid.min(t0.elapsed());
        drop(r);
    }
    eprintln!("[AFTER CBOR valid 4096-key ~1MiB map] min={best_valid:?} peak={peak} B total={total} B");
    if !cfg!(debug_assertions) {
        assert!(best_valid.as_millis() < 5, "decode min took {best_valid:?}");
    }

    // 2. Crafted 1 MiB OOM-bomb map (n = 524_285 with invalid body): << 2 MiB alloc, << 1 ms.
    let mut crafted_bomb = vec![0u8; 1_048_576];
    crafted_bomb[0] = 0xba;
    crafted_bomb[1..5].copy_from_slice(&(524_285u32).to_be_bytes());
    let (res_b, peak_b, total_b) = measure_alloc(|| black_box(Value::decode(black_box(&crafted_bomb))));
    assert_eq!(res_b, Err(Error::Malformed));
    assert!(peak_b < 2 * 1024 * 1024, "peak alloc {peak_b} >= 2 MiB");
    let mut best_bomb = core::time::Duration::MAX;
    for _ in 0..20 {
        let t0 = Instant::now();
        let r = black_box(Value::decode(black_box(&crafted_bomb)));
        best_bomb = best_bomb.min(t0.elapsed());
        assert_eq!(r, Err(Error::Malformed));
    }
    eprintln!("[AFTER CBOR crafted 1MiB OOM-bomb map] min={best_bomb:?} peak={peak_b} B total={total_b} B");
    if !cfg!(debug_assertions) {
        assert!(best_bomb.as_micros() < 1000, "bomb took {best_bomb:?}");
    }

    // 3. Nested-key CPU DoS map (2,048 keys, depth-8 arrays): fast O(N) instead of O(N^2).
    let nested_entries: Vec<(Value, Value)> = (0..2048u64)
        .map(|i| {
            let mut k = Value::Uint(i);
            for _ in 0..8 {
                k = Value::Array(vec![Value::Uint(0), k]);
            }
            (k, Value::Null)
        })
        .collect();
    let nested_map = Value::Map(nested_entries).encode();
    let (res_n, peak_n, _) = measure_alloc(|| black_box(Value::decode(black_box(&nested_map))));
    assert!(res_n.is_ok());
    assert!(peak_n < 2 * 1024 * 1024);
    let mut best_nested = core::time::Duration::MAX;
    for _ in 0..5 {
        let t0 = Instant::now();
        let r = black_box(Value::decode(black_box(&nested_map))).unwrap();
        best_nested = best_nested.min(t0.elapsed());
        drop(r);
    }
    eprintln!("[AFTER CBOR nested 2048-key map] min={best_nested:?} peak={peak_n} B");
    if !cfg!(debug_assertions) {
        assert!(best_nested.as_millis() < 5, "nested map took {best_nested:?}");
    }
}

#[test]
fn qr_rs_parity_and_perf() {
    // Parity check: well-known FIDO QR and Version 1..40 encodings remain valid & deterministic.
    let offer = QrOffer::new(&[7; 32], [9; 16], 1_795_900_000, Request::GetAssertion).unwrap();
    let url = offer.url();
    let fido_qr = qr::fido_code(&url).unwrap();
    assert_eq!(fido_qr.ecc, Ecc::Quartile);
    assert!(fido_qr.version <= 10);

    // Verify finder pattern intact in top-left 7x7 of encoded QR.
    for i in 0..7 {
        assert!(fido_qr.get(i, 0) && fido_qr.get(0, i));
        assert!(fido_qr.get(i, 6) && fido_qr.get(6, i));
    }

    // Version 32-H (alphanumeric 1200 chars, 54 RS blocks) and Version 40-H (byte mode 1260 chars, 81 RS blocks)
    let payload_v32 = "A".repeat(1200);
    let q32 = QrCode::encode_text(&payload_v32, Ecc::High).unwrap();
    assert_eq!((q32.version, q32.size, q32.ecc), (32, 145, Ecc::High));
    let q32_seg = QrCode::encode_segments(&[Segment::alphanumeric(&payload_v32).unwrap()], Ecc::High).unwrap();
    assert_eq!(q32, q32_seg);

    let payload_v40 = "a".repeat(1260);
    let q40 = QrCode::encode_text(&payload_v40, Ecc::High).unwrap();
    assert_eq!((q40.version, q40.size, q40.ecc), (40, 177, Ecc::High));

    // Micro-benchmarks
    let t0 = Instant::now();
    for _ in 0..5 {
        let q = QrCode::encode_text(black_box(&payload_v32), Ecc::High).unwrap();
        black_box(q);
    }
    let dt_v32 = t0.elapsed() / 5;

    let t0 = Instant::now();
    for _ in 0..5 {
        let q = QrCode::encode_text(black_box(&payload_v40), Ecc::High).unwrap();
        black_box(q);
    }
    let dt_v40 = t0.elapsed() / 5;

    let t0 = Instant::now();
    for _ in 0..50 {
        let q = qr::fido_code(black_box(&url)).unwrap();
        black_box(q);
    }
    let dt_fido = t0.elapsed() / 50;
    eprintln!("[AFTER QR V32-H 1200B avg] time={dt_v32:?} | [AFTER QR V40-H 1260B avg] time={dt_v40:?} | [AFTER QR fido_code avg] time={dt_fido:?}");
    if !cfg!(debug_assertions) {
        assert!(dt_v32.as_millis() < 10, "V32-H QR took {dt_v32:?}");
        assert!(dt_v40.as_millis() < 15, "V40-H QR took {dt_v40:?}");
        assert!(dt_fido.as_micros() < 1000, "fido QR took {dt_fido:?}");
    }
}

#[test]
fn noise_crypter_roundtrip_tamper_and_perf() {
    let mut enc = Crypter::new([1u8; 32], [2u8; 32]);
    let mut dec = Crypter::new([2u8; 32], [1u8; 32]);

    // Check padding boundaries across block sizes.
    for len in [0usize, 1, 30, 31, 32, 33, 63, 64, 256, 1400] {
        let msg: Vec<u8> = (0..len).map(|i| (i * 29 + 3) as u8).collect();
        let ct = enc.encrypt(&msg).unwrap();
        assert_eq!(ct.len() % 32, 16);
        assert_eq!(dec.decrypt(&ct).unwrap(), msg);
        // Replay must fail (nonce moved forward).
        assert_eq!(dec.decrypt(&ct), Err(Error::Crypto));
    }

    // Tampered frame must fail and NOT advance read sequence counter.
    let good = enc.encrypt(b"after-tamper").unwrap();
    let mut bad = good.clone();
    bad[0] ^= 0x80;
    assert_eq!(dec.decrypt(&bad), Err(Error::Crypto));
    assert_eq!(dec.decrypt(&good).unwrap(), b"after-tamper");

    // Wrong key must fail.
    let mut wrong = Crypter::new([9u8; 32], [1u8; 32]);
    assert_eq!(wrong.decrypt(&good), Err(Error::Crypto));

    // Micro-bench: 5,000 frames of 256 B encrypt + decrypt.
    let msg = [0x42u8; 256];
    let t0 = Instant::now();
    for _ in 0..5000 {
        let ct = enc.encrypt(black_box(&msg)).unwrap();
        let pt = dec.decrypt(black_box(&ct)).unwrap();
        black_box(pt);
    }
    let dt_noise = t0.elapsed();
    eprintln!("[AFTER Noise Crypter 5000x 256B enc+dec] time={dt_noise:?}");
    if !cfg!(debug_assertions) {
        assert!(dt_noise.as_millis() < 60, "Noise Crypter 5000x took {dt_noise:?}");
    }
}
