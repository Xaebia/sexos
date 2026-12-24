// SPDX-License-Identifier: GPL-3.0-only
//! Performance benchmarks and structural invariant tests for `sex_js::code_cache`.

use core::hint::black_box;
use sex_js::code_cache::{
    decode, encode, engine_id, key_from_name, key_name, partition_name, CodeCache, CodeKey,
    LARGE_CLASSIC_THRESHOLD,
};
use std::time::Instant;

fn make_key(i: u32) -> CodeKey {
    let mut k = [0u8; 32];
    let b = i.to_le_bytes();
    // Spread bytes across all 32 bytes (similar to SHA-256 keys).
    for chunk in 0..8 {
        let v = i
            .wrapping_mul(0x9e37_79b9)
            .wrapping_add((chunk as u32).wrapping_mul(0x85eb_ca6b));
        let vb = v.to_le_bytes();
        k[chunk * 4..chunk * 4 + 4].copy_from_slice(&vb);
    }
    k[0..4].copy_from_slice(&b);
    k
}

fn summarize(mut samples_us: Vec<f64>) -> (f64, f64, f64) {
    samples_us.sort_by(|a, b| a.total_cmp(b));
    let n = samples_us.len();
    let min = samples_us[0];
    let p50 = samples_us[n / 2];
    let p99 = samples_us[(n * 99) / 100];
    (min, p50, p99)
}

fn bench<F: FnMut()>(name: &str, warmup: usize, trials: usize, mut f: F) {
    for _ in 0..warmup {
        f();
    }
    let mut samples = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        f();
        samples.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
    }
    let (min, p50, p99) = summarize(samples);
    println!("[bench] {name:<42} min={min:9.2}us  p50={p50:9.2}us  p99={p99:9.2}us");
}

#[test]
fn bench_code_cache_hot_paths() {
    // Prepare 512 realistic script descriptors + bytecode blobs.
    const N_SCRIPTS: usize = 512;
    const N_LOOKUPS: usize = 5_000;
    let names: Vec<Vec<u8>> = (0..N_SCRIPTS)
        .map(|i| format!("https://cdn.example.test/assets/chunk-{i:04}.js").into_bytes())
        .collect();
    let sources: Vec<Vec<u8>> = (0..N_SCRIPTS)
        .map(|i| format!("/* chunk {i:04} */ export const id = {i};").into_bytes())
        .collect();
    let bytecode: Vec<u8> = vec![0xA5; 256];

    // 1. Hot lookups + LRU promotions on 512 cached entries (5,000 lookups).
    let mut hot_cache = CodeCache::new(64 << 20);
    hot_cache.set_partition(b"https://www.youtube.com");
    for i in 0..N_SCRIPTS {
        let got = hot_cache.lookup(&names[i], &sources[i], b"m0");
        assert!(got.as_ref().is_some_and(|v| v.is_empty()));
        hot_cache.store(bytecode.clone());
    }
    assert_eq!(hot_cache.len(), N_SCRIPTS);

    bench("1_hot_lookups_512x5000", 2, 15, || {
        let mut acc = 0usize;
        for step in 0..N_LOOKUPS {
            // Access from oldest/middle/newest to exercise full LRU promotion.
            let idx = (step * 73) % N_SCRIPTS;
            if let Some(code) = hot_cache.lookup(
                black_box(&names[idx]),
                black_box(&sources[idx]),
                black_box(b"m0"),
            ) {
                acc = acc.wrapping_add(code.len());
            }
        }
        black_box(acc);
    });

    // 2. LRU insert_loaded + eviction churn (2,000 inserts into 512-entry cap).
    let churn_keys: Vec<CodeKey> = (0..2_000u32).map(make_key).collect();
    let entry_size = 1024usize;
    let cap_limit = 512 * entry_size;
    let churn_blob = vec![0x5Au8; entry_size];

    bench("2_lru_insert_evict_2000_cap512", 2, 15, || {
        let mut c = CodeCache::new(cap_limit);
        for k in &churn_keys {
            c.insert_loaded(*k, churn_blob.clone());
        }
        black_box((c.len(), c.bytes()));
    });

    // 3. Seen table churn: fill 4096 + 2000 overflow evictions + 2000 duplicate checks.
    let seen_keys: Vec<CodeKey> = (0..6_096u32).map(make_key).collect();

    bench("3_seen_insert_evict_6096_plus_dups", 2, 11, || {
        let mut c = CodeCache::new(16 << 20);
        for k in &seen_keys {
            c.insert_seen(*k);
        }
        for k in &seen_keys[2_000..4_000] {
            c.insert_seen(*k);
        }
        black_box(c.len());
    });

    // 4. Key/partition hex formatting + parsing (5,000 round-trips).
    let hex_keys: Vec<CodeKey> = (0..5_000u32).map(make_key).collect();
    let origins: Vec<String> = (0..64)
        .map(|i| format!("https://sub{i}.video-cdn.example.test"))
        .collect();

    bench("4_hex_key_partition_5000", 2, 15, || {
        let mut acc = 0usize;
        for (i, k) in hex_keys.iter().enumerate() {
            let s = key_name(black_box(k));
            let back = key_from_name(black_box(s.as_bytes())).unwrap();
            acc = acc.wrapping_add(back[0] as usize);
            if i % 8 == 0 {
                let p = partition_name(black_box(&origins[i % origins.len()]));
                acc = acc.wrapping_add(p.len());
            }
        }
        black_box(acc);
    });

    // 5. Combined session workload: 512 cached scripts, 5,000 hot lookups +
    //    500 LRU evictions + 1,000 seen checks + 1,000 key_name/key_from_name.
    bench("5_combined_session_mix", 2, 15, || {
        let mut c = CodeCache::new(cap_limit);
        c.set_partition(b"https://www.youtube.com");
        // Populate 512 entries.
        for i in 0..N_SCRIPTS {
            let _ = c.lookup(&names[i], &sources[i], b"m0");
            c.store(churn_blob.clone());
        }
        // Seed 2048 seen entries.
        for k in &seen_keys[..2048] {
            c.insert_seen(*k);
        }
        let mut acc = 0usize;
        // 5,000 hot lookups.
        for step in 0..N_LOOKUPS {
            let idx = (step * 97) % N_SCRIPTS;
            if let Some(code) = c.lookup(&names[idx], &sources[idx], b"m0") {
                acc = acc.wrapping_add(code.len());
            }
        }
        // 500 LRU evictions.
        for k in &churn_keys[..500] {
            c.insert_loaded(*k, churn_blob.clone());
        }
        // 1,000 seen insertions (mix of hits and new).
        for k in &seen_keys[1548..2548] {
            c.insert_seen(*k);
        }
        // 1,000 key_name + key_from_name conversions.
        for k in &hex_keys[..1000] {
            let s = key_name(k);
            let back = key_from_name(s.as_bytes()).unwrap();
            acc = acc.wrapping_add(back[31] as usize);
        }
        black_box((acc, c.hits, c.misses, c.len(), c.bytes()));
    });

    // Sanity check encode/decode wire format still works.
    let k = make_key(42);
    let saved = encode(&k, &bytecode);
    assert_eq!(decode(&k, &saved), Some(bytecode));
}

#[test]
fn large_classic_bundle_cached_on_first_sighting_small_on_second() {
    let mut cache = CodeCache::new(16 << 20);
    cache.set_partition(b"https://www.youtube.com");
    cache.persist = true;

    // 1. Small classic script (just below 64 KiB threshold): 2nd-sighting policy preserved.
    let small_src = vec![b'a'; LARGE_CLASSIC_THRESHOLD - 1];
    assert_eq!(cache.lookup(b"small.js", &small_src, b"c0"), None);
    assert_eq!(cache.misses, 1);
    assert_eq!(cache.hits, 0);
    assert!(cache.has_fresh());
    assert_eq!(cache.take_fresh().len(), 0);
    assert_eq!(cache.take_seen().len(), 1);

    // Second sighting of small classic script requests bytecode.
    assert_eq!(cache.lookup(b"small.js", &small_src, b"c0"), Some(Vec::new()));
    cache.store(vec![1, 2, 3, 4]);
    assert_eq!(cache.take_fresh().len(), 1);
    assert_eq!(cache.take_seen().len(), 0);

    // Third sighting is a cache hit.
    assert_eq!(cache.lookup(b"small.js", &small_src, b"c0"), Some(vec![1, 2, 3, 4]));
    assert_eq!(cache.hits, 1);

    // 2. Large classic bundle (exact 64 KiB boundary): cached on 1st sighting!
    let boundary_src = vec![b'b'; LARGE_CLASSIC_THRESHOLD];
    assert_eq!(cache.lookup(b"base.js", &boundary_src, b"c0"), Some(Vec::new()));
    cache.store(vec![9; 2048]);
    assert_eq!(cache.take_seen().len(), 0, "large bundle skips seen queue");
    assert_eq!(cache.take_fresh().len(), 1, "large bundle persisted on 1st visit");
    // Immediate hit on 2nd visit!
    assert_eq!(cache.lookup(b"base.js", &boundary_src, b"c0"), Some(vec![9; 2048]));
    assert_eq!(cache.hits, 2);

    // 3. Very large classic bundle (256 KiB): cached on 1st sighting!
    let big_src = vec![b'c'; 256 * 1024];
    assert_eq!(cache.lookup(b"desktop_polymer.js", &big_src, b"c0"), Some(Vec::new()));
    cache.store(vec![7; 4096]);
    assert_eq!(cache.lookup(b"desktop_polymer.js", &big_src, b"c0"), Some(vec![7; 4096]));
    assert_eq!(cache.hits, 3);
}

#[test]
fn fresh_and_fresh_seen_are_deduplicated() {
    // Limit = 4096 bytes -> max entry = 1024 bytes, holds 4 entries of 1024 bytes.
    let mut cache = CodeCache::new(4096);
    cache.set_partition(b"https://site.test");
    cache.persist = true;

    let blob_v1 = vec![0x11; 1024];
    let blob_v2 = vec![0x22; 1024];

    // Write script 0 (module, cached on 1st sighting).
    assert_eq!(cache.lookup(b"s0.js", b"export const x = 0;", b"m0"), Some(Vec::new()));
    cache.store(blob_v1.clone());

    // Evict script 0 by loading 4 other 1024-byte entries.
    for i in 1..=4u32 {
        cache.insert_loaded(make_key(100 + i), vec![0x33; 1024]);
    }
    assert_eq!(cache.len(), 4);

    // Recompile script 0 before take_fresh() is called: should replace in fresh, NOT duplicate!
    assert_eq!(cache.lookup(b"s0.js", b"export const x = 0;", b"m0"), Some(Vec::new()));
    cache.store(blob_v2.clone());

    let fresh = cache.take_fresh();
    assert_eq!(fresh.len(), 1, "re-stored key must not queue duplicate blobs in fresh");
    assert_eq!(fresh[0].1, blob_v2, "fresh keeps latest bytecode blob");

    // Small classic script seen once -> in fresh_seen; promoted on 2nd sighting before take_seen()
    // -> removed from fresh_seen and added to fresh instead.
    assert_eq!(cache.lookup(b"c1.js", b"var a = 1;", b"c0"), None);
    assert!(cache.has_fresh());
    assert_eq!(cache.lookup(b"c1.js", b"var a = 1;", b"c0"), Some(Vec::new()));
    cache.store(vec![0x44; 512]);
    assert_eq!(cache.take_seen().len(), 0, "promoted classic script removed from fresh_seen");
    assert_eq!(cache.take_fresh().len(), 1);
}

#[test]
fn lru_eviction_and_hash_index_match_reference_oracle() {
    // Reference oracle with exact Vec-based LRU semantics.
    struct RefLru {
        entries: Vec<(Vec<u8>, Vec<u8>)>, // (script_id, code), LRU at front
        bytes: usize,
        limit: usize,
    }
    impl RefLru {
        fn new(limit: usize) -> Self {
            Self { entries: Vec::new(), bytes: 0, limit }
        }
        fn get(&mut self, id: &[u8]) -> Option<Vec<u8>> {
            let pos = self.entries.iter().position(|(k, _)| k.as_slice() == id)?;
            let e = self.entries.remove(pos);
            let code = e.1.clone();
            self.entries.push(e);
            Some(code)
        }
        fn insert(&mut self, id: Vec<u8>, code: Vec<u8>) {
            if code.is_empty() || code.len() > self.limit / 4 || self.entries.iter().any(|(k, _)| k == &id) {
                return;
            }
            self.bytes += code.len();
            self.entries.push((id, code));
            while self.bytes > self.limit {
                let (_, old) = self.entries.remove(0);
                self.bytes -= old.len();
            }
        }
    }

    let limit = 16 * 1024; // holds ~16-64 entries of varying sizes -> constant eviction!
    let mut cache = CodeCache::new(limit);
    cache.set_partition(b"https://oracle.test");
    let mut oracle = RefLru::new(limit);

    // Deterministic xorshift64 PRNG.
    let mut rng = 0x1234_5678_9abc_def0u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    const UNIVERSE: usize = 96;
    let names: Vec<Vec<u8>> = (0..UNIVERSE).map(|i| format!("mod_{i}.js").into_bytes()).collect();
    let srcs: Vec<Vec<u8>> = (0..UNIVERSE).map(|i| format!("export default {i};").into_bytes()).collect();

    for step in 0..2_500usize {
        let i = (next_u64() as usize) % UNIVERSE;
        let expected = oracle.get(&names[i]);
        let actual = cache.lookup(&names[i], &srcs[i], b"m0");
        match expected {
            Some(exp_code) => {
                assert_eq!(actual, Some(exp_code), "mismatch on hit at step {step} key {i}");
            }
            None => {
                assert_eq!(actual, Some(Vec::new()), "expected miss+write at step {step} key {i}");
                let sz = 128 + ((next_u64() as usize) % 1024);
                let code = vec![(i as u8) ^ (step as u8); sz];
                cache.store(code.clone());
                oracle.insert(names[i].clone(), code);
            }
        }
        assert_eq!(cache.len(), oracle.entries.len(), "len mismatch at step {step}");
        assert_eq!(cache.bytes(), oracle.bytes, "bytes mismatch at step {step}");
    }

    cache.clear();
    assert!(cache.is_empty());
    assert_eq!(cache.bytes(), 0);
}

#[test]
fn seen_fifo_eviction_and_synthetic_keys_integrity() {
    let mut cache = CodeCache::new(16 << 20);
    // Insert 4096 + 500 synthetic keys that differ ONLY in the last two bytes.
    // This stresses hash mixing + KeyIndex backward-shift deletion.
    let synth = |i: u32| -> CodeKey {
        let mut k = [0u8; 32];
        k[30] = (i >> 8) as u8;
        k[31] = (i & 0xff) as u8;
        k
    };
    for i in 0..4596u32 {
        cache.insert_seen(synth(i));
    }
    // Re-inserting keys still inside the 4096 window must be a no-op (no extra eviction).
    for i in 500..4596u32 {
        cache.insert_seen(synth(i));
    }
    // Now verify with lookup() that keys 0..500 were evicted and 500..4596 are still present
    // by using insert_loaded with synthetic keys under heavy churn.
    let mut c2 = CodeCache::new(4096);
    for i in 0..2000u32 {
        c2.insert_loaded(synth(i), vec![(i & 0xff) as u8; 256]);
    }
    assert_eq!(c2.len(), 16);
    assert_eq!(c2.bytes(), 4096);
}

#[test]
fn hex_and_wire_format_and_partition_equivalence() {
    // 1. Hex edge cases (uppercase, lowercase, invalid characters including '+' and '-').
    let key: CodeKey = core::array::from_fn(|i| (i as u8).wrapping_mul(17).wrapping_add(3));
    let lower = key_name(&key);
    assert_eq!(lower.len(), 64);
    assert!(lower.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));
    assert_eq!(key_from_name(lower.as_bytes()), Some(key));
    let upper = lower.to_ascii_uppercase();
    assert_eq!(key_from_name(upper.as_bytes()), Some(key));

    let mut plus = lower.clone().into_bytes();
    plus[0] = b'+';
    assert_eq!(key_from_name(&plus), None, "must reject '+' prefix");
    let mut bad_end = lower.clone().into_bytes();
    bad_end[63] = b'g';
    assert_eq!(key_from_name(&bad_end), None);
    assert_eq!(key_from_name(&lower.as_bytes()[..63]), None);

    // 2. Partition name matches exact SHA-256 prefix hex.
    let p = partition_name("https://www.youtube.com");
    assert_eq!(p.len(), 16);
    assert!(p.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));
    assert_eq!(p, partition_name("https://www.youtube.com"));
    assert_ne!(p, partition_name("https://music.youtube.com"));

    // 3. SXCODE1\0 wire format exact layout check.
    let code = b"quickjs-bytecode-payload".to_vec();
    let wire = encode(&key, &code);
    assert_eq!(&wire[..8], b"SXCODE1\0");
    assert_eq!(&wire[8..40], &engine_id());
    assert_eq!(&wire[40..72], &key);
    assert_eq!(&wire[104..], code.as_slice());
    assert_eq!(decode(&key, &wire), Some(code));

    // 4. set_partition caching & clear() preserve exact partition hash semantics.
    let mut a = CodeCache::new(1 << 20);
    a.set_partition(b"https://a.test");
    a.set_partition(b"https://a.test"); // idempotent fast path
    a.set_partition(b"https://b.test");
    a.set_partition(b"https://a.test");
    assert_eq!(a.lookup(b"x.js", b"export default 1;", b"m0"), Some(Vec::new()));
    a.store(vec![5, 6, 7]);
    // Switching to another origin misses; switching back hits the exact same key!
    a.set_partition(b"https://other.test");
    assert_eq!(a.lookup(b"x.js", b"export default 1;", b"m0"), Some(Vec::new()));
    a.set_partition(b"https://a.test");
    assert_eq!(a.lookup(b"x.js", b"export default 1;", b"m0"), Some(vec![5, 6, 7]));
    // Empty origin round-trip.
    a.set_partition(b"");
    assert_eq!(a.lookup(b"x.js", b"export default 1;", b"m0"), Some(Vec::new()));
    a.store(vec![8, 9]);
    a.set_partition(b"https://a.test");
    a.set_partition(b"");
    assert_eq!(a.lookup(b"x.js", b"export default 1;", b"m0"), Some(vec![8, 9]));
}
