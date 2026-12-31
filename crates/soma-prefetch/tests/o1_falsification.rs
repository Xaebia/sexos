//! Falsification test suite for Bet O1: 4 KiB Zero-LLM Prefetch Oracle.
//!
//! Run with:
//! `cargo test --release --manifest-path crates/soma-prefetch/Cargo.toml -- --nocapture`

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::hint::black_box;
use std::time::Instant;

use soma_prefetch::synthetic::{
    boot_launch_trace, interleaved_multi_app_trace, parse_trace_text, uniform_random_trace,
};
use soma_prefetch::{
    replay_trace, Bucket, OracleError, OracleHeader, PrefetchOracle4K, XorShift64,
    MAX_MIN_CONF, NUM_BUCKETS, ORACLE_MAGIC, ORACLE_SIZE_BYTES, ORACLE_VERSION,
    SIM_DEMAND_FAULT_US, SIM_PREFETCH_HIT_US, SIM_PREFETCH_TTL_STEPS,
};

const EXPECTED_MAX_BACKOFF_LEVEL: u8 = 6;

#[test]
fn layout_is_exact_4096_bytes_and_roundtrips_deterministically() {
    assert_eq!(core::mem::size_of::<OracleHeader>(), 16);
    assert_eq!(core::mem::size_of::<Bucket>(), 16);
    assert_eq!(core::mem::size_of::<PrefetchOracle4K>(), 4096);
    assert_eq!(ORACLE_SIZE_BYTES, 4096);

    let mut oracle = PrefetchOracle4K::new();
    // Extent 0 and u32::MAX must both be valid extent IDs.
    oracle.observe(0, u32::MAX);
    oracle.observe(0, u32::MAX);
    oracle.observe(u32::MAX, 42);
    oracle.observe(u32::MAX, 42);

    assert_eq!(oracle.predict(0).as_slice(), &[u32::MAX]);
    assert_eq!(oracle.predict(u32::MAX).as_slice(), &[42]);

    let bytes = oracle.to_bytes();
    assert_eq!(bytes.len(), 4096);
    let restored = PrefetchOracle4K::from_bytes(&bytes).expect("valid SP4K image");
    assert_eq!(oracle, restored);
    assert_eq!(restored.to_bytes(), bytes);

    // Corrupted magic, version, and min_conf must be rejected cleanly.
    let mut bad_magic = bytes;
    bad_magic[0] = b'X';
    assert!(matches!(
        PrefetchOracle4K::from_bytes(&bad_magic),
        Err(OracleError::BadMagic(_))
    ));

    let mut bad_ver = bytes;
    bad_ver[4] = 99;
    assert_eq!(
        PrefetchOracle4K::from_bytes(&bad_ver),
        Err(OracleError::UnsupportedVersion(99))
    );

    let mut bad_conf = bytes;
    bad_conf[5] = 0;
    assert_eq!(
        PrefetchOracle4K::from_bytes(&bad_conf),
        Err(OracleError::InvalidMinConf(0))
    );
}

#[test]
fn hysteresis_evicts_stale_transitions_and_parses_hex_decimal_traces() {
    let mut oracle = PrefetchOracle4K::new();
    // Strongly learn 10 -> 20
    for _ in 0..4 {
        oracle.observe(10, 20);
    }
    assert_eq!(oracle.predict(10).as_slice(), &[20]);

    // Single stray transition must not instantly wipe out 10 -> 20.
    oracle.observe(10, 99);
    assert_eq!(oracle.predict(10).as_slice(), &[20]);

    // Sustained regime shift to 10 -> 77 must eventually take over slot 1.
    for _ in 0..10 {
        oracle.observe(10, 77);
    }
    assert_eq!(oracle.predict(10).as_slice(), &[77]);

    let parsed = parse_trace_text("# comment\n0\n0x10 # hex\n42\n0XFF\n").expect("valid trace");
    assert_eq!(parsed, vec![0, 16, 42, 255]);
    assert!(parse_trace_text("not_an_extent\n").is_err());
}

#[test]
fn corrupt_header_and_fuzz_4k_buffers_never_panic() {
    let mut base_oracle = PrefetchOracle4K::new();
    for step in 0..64u32 {
        base_oracle.observe(step, step.wrapping_add(1));
        base_oracle.observe(step, step.wrapping_add(1));
    }
    let valid_bytes = base_oracle.to_bytes();

    // Truncated and oversized slice boundaries (mirrors CLI/caller TryFrom gate).
    for bad_len in [0usize, 1, 15, 16, ORACLE_SIZE_BYTES - 1, ORACLE_SIZE_BYTES + 1, 8192] {
        let buf = vec![0u8; bad_len];
        assert!(
            <&[u8; ORACLE_SIZE_BYTES]>::try_from(buf.as_slice()).is_err(),
            "unexpectedly accepted slice len {bad_len}"
        );
    }

    // Explicit header corruption vectors.
    for i in 0..4 {
        let mut b = valid_bytes;
        b[i] ^= 0xFF;
        assert!(matches!(
            PrefetchOracle4K::from_bytes(&b),
            Err(OracleError::BadMagic(_))
        ));
    }
    for bad_ver in [0u8, 2, 255] {
        let mut b = valid_bytes;
        b[4] = bad_ver;
        assert_eq!(
            PrefetchOracle4K::from_bytes(&b),
            Err(OracleError::UnsupportedVersion(bad_ver))
        );
    }
    for bad_conf in [0u8, MAX_MIN_CONF + 1, 255] {
        let mut b = valid_bytes;
        b[5] = bad_conf;
        assert_eq!(
            PrefetchOracle4K::from_bytes(&b),
            Err(OracleError::InvalidMinConf(bad_conf))
        );
    }
    for bad_backoff in [EXPECTED_MAX_BACKOFF_LEVEL + 1, 255] {
        let mut b = valid_bytes;
        b[6] = bad_backoff;
        assert_eq!(
            PrefetchOracle4K::from_bytes(&b),
            Err(OracleError::CorruptHeader)
        );
    }
    for bad_probe in [2u8, 255] {
        let mut b = valid_bytes;
        b[7] = bad_probe;
        assert_eq!(
            PrefetchOracle4K::from_bytes(&b),
            Err(OracleError::CorruptHeader)
        );
    }
    for (used, total) in [(1u16, 0u16), (17, 16), (u16::MAX, u16::MAX - 1)] {
        let mut b = valid_bytes;
        b[8..10].copy_from_slice(&used.to_le_bytes());
        b[10..12].copy_from_slice(&total.to_le_bytes());
        assert_eq!(
            PrefetchOracle4K::from_bytes(&b),
            Err(OracleError::CorruptHeader)
        );
    }

    // Deterministic seeded fuzz: 2,000 mutated 4,096 B buffers.
    let mut rng = XorShift64::new(0x5034_4B46_555A_5A01);
    let mut ok_count = 0usize;
    let mut bad_magic_count = 0usize;
    let mut bad_ver_count = 0usize;
    let mut bad_conf_count = 0usize;
    let mut corrupt_hdr_count = 0usize;

    for case in 0..2000usize {
        let mut buf = match case % 4 {
            // Completely random 4 KiB noise (exercises BadMagic overwhelmingly).
            0 => {
                let mut tmp = [0u8; ORACLE_SIZE_BYTES];
                for chunk in tmp.chunks_exact_mut(8) {
                    chunk.copy_from_slice(&rng.next_u64().to_le_bytes());
                }
                tmp
            }
            // Valid header + random mutations across header & buckets.
            1 => {
                let mut tmp = valid_bytes;
                let mutations = 1 + (rng.next_range(12) as usize);
                for _ in 0..mutations {
                    let idx = rng.next_range(ORACLE_SIZE_BYTES as u32) as usize;
                    tmp[idx] = rng.next_u64() as u8;
                }
                tmp
            }
            // Valid magic+version, randomized throttle header fields (hits every Err variant).
            2 => {
                let mut tmp = valid_bytes;
                tmp[0..4].copy_from_slice(&ORACLE_MAGIC);
                tmp[4] = match rng.next_range(4) {
                    0 => rng.next_u64() as u8,
                    _ => ORACLE_VERSION,
                };
                tmp[5] = rng.next_range(64) as u8;
                tmp[6] = rng.next_range(12) as u8;
                tmp[7] = rng.next_range(4) as u8;
                let u = rng.next_u64() as u16;
                let t = rng.next_u64() as u16;
                tmp[8..10].copy_from_slice(&u.to_le_bytes());
                tmp[10..12].copy_from_slice(&t.to_le_bytes());
                tmp[12..14].copy_from_slice(&(rng.next_u64() as u16).to_le_bytes());
                tmp[14..16].copy_from_slice(&(rng.next_u64() as u16).to_le_bytes());
                tmp
            }
            // Valid header, wildly corrupted buckets (stresses post-decode operations).
            _ => {
                let mut tmp = valid_bytes;
                for chunk in tmp[16..].chunks_exact_mut(8) {
                    chunk.copy_from_slice(&rng.next_u64().to_le_bytes());
                }
                tmp
            }
        };

        // Ensure first 16 bytes stay valid when testing case 3 (bucket chaos).
        if case % 4 == 3 {
            buf[0..16].copy_from_slice(&valid_bytes[0..16]);
        }

        match PrefetchOracle4K::from_bytes(&buf) {
            Ok(decoded) => {
                ok_count += 1;
                assert_eq!(decoded.to_bytes(), buf, "round-trip mismatch at case {case}");
                assert!((1..=MAX_MIN_CONF).contains(&decoded.header.min_conf));
                assert!(decoded.header.backoff_level <= EXPECTED_MAX_BACKOFF_LEVEL);
                assert!(decoded.header.active_probe <= 1);
                assert!(decoded.header.rolling_used <= decoded.header.rolling_total);

                // Exercise every hot operation on decoded buffer to prove zero panics.
                let stats = decoded.stats();
                assert!(stats.occupied_buckets as usize <= NUM_BUCKETS);
                let mut probe_oracle = decoded;
                let k = rng.next_u64() as u32;
                let p = probe_oracle.predict(k);
                assert!(p.count <= 2);
                probe_oracle.observe(k, rng.next_u64() as u32);
                probe_oracle.record_outcome(
                    rng.next_range(8) as u8,
                    rng.next_range(8) as u8,
                );
                assert!(probe_oracle.header.rolling_used <= probe_oracle.header.rolling_total);
                assert!((1..=MAX_MIN_CONF).contains(&probe_oracle.header.min_conf));
                assert!(probe_oracle.header.backoff_level <= EXPECTED_MAX_BACKOFF_LEVEL);
                assert!(probe_oracle.header.active_probe <= 1);
            }
            Err(OracleError::BadMagic(_)) => bad_magic_count += 1,
            Err(OracleError::UnsupportedVersion(_)) => bad_ver_count += 1,
            Err(OracleError::InvalidMinConf(_)) => bad_conf_count += 1,
            Err(OracleError::CorruptHeader) => corrupt_hdr_count += 1,
        }
    }

    assert!(ok_count > 0 && bad_magic_count > 0 && bad_ver_count > 0);
    assert!(bad_conf_count > 0 && corrupt_hdr_count > 0);
    println!(
        "[O1 fuzz] 2000 mutated 4K buffers: ok={ok_count} bad_magic={bad_magic_count} bad_ver={bad_ver_count} bad_conf={bad_conf_count} corrupt_hdr={corrupt_hdr_count}"
    );
}

#[test]
fn u32_max_extent_and_ttl_expiry_edge_cases() {
    let mut oracle = PrefetchOracle4K::new();
    // Train a transition into u32::MAX, then delay consumption beyond TTL steps.
    for _ in 0..4 {
        oracle.observe(u32::MAX - 1, u32::MAX);
    }
    assert_eq!(oracle.predict(u32::MAX - 1).as_slice(), &[u32::MAX]);

    // Insert u32::MAX as a prefetched target, then perform TTL+1 unrelated reads.
    let mut trace = Vec::with_capacity((SIM_PREFETCH_TTL_STEPS as usize) + 3);
    trace.push(u32::MAX - 1);
    for step in 0..=(SIM_PREFETCH_TTL_STEPS as u32) {
        trace.push(1000 + step);
    }
    trace.push(u32::MAX);

    let m = replay_trace(&mut oracle, &trace, false);
    assert_eq!(m.prefetch_issued, 1);
    assert_eq!(m.prefetch_used, 0, "stale u32::MAX prefetch must expire after TTL");
    assert_eq!(m.prefetch_wasted, 1);

    // Same setup but consume exactly at the TTL boundary (still valid hit).
    let mut fresh = PrefetchOracle4K::new();
    for _ in 0..4 {
        fresh.observe(u32::MAX - 1, u32::MAX);
    }
    let mut hit_trace = Vec::with_capacity((SIM_PREFETCH_TTL_STEPS as usize) + 2);
    hit_trace.push(u32::MAX - 1);
    for step in 1..(SIM_PREFETCH_TTL_STEPS as u32) {
        hit_trace.push(2000 + step);
    }
    hit_trace.push(u32::MAX);

    let m_hit = replay_trace(&mut fresh, &hit_trace, false);
    assert_eq!(m_hit.prefetch_issued, 1);
    assert_eq!(m_hit.prefetch_used, 1, "u32::MAX prefetch within TTL must hit");
    assert_eq!(m_hit.prefetch_wasted, 0);
}

#[test]
fn o1_falsification_suite_latency_and_three_regimes() {
    // 1. Predict latency benchmark (warmup + black_box + batched timing for min/p50/p95/p99).
    let mut latency_oracle = PrefetchOracle4K::new();
    let train = boot_launch_trace(4);
    let _ = replay_trace(&mut latency_oracle, &train, true);

    // Warmup
    let mut sink = 0u64;
    for i in 0..10_000u32 {
        let p = latency_oracle.predict(black_box((i % 128) + 1));
        sink = sink.wrapping_add(p.count as u64);
    }
    black_box(sink);

    // Measure 256 samples of 2,048 lookups each to stay well above timer quantization
    // while sampling real scheduling variance honestly.
    const SAMPLES: usize = 256;
    const ITERS_PER_SAMPLE: usize = 2048;
    let mut ns_per_lookup = Vec::with_capacity(SAMPLES);
    for s in 0..SAMPLES {
        let t0 = Instant::now();
        let mut acc = 0u64;
        for i in 0..ITERS_PER_SAMPLE {
            let key = (((s * 31 + i) % 128) + 1) as u32;
            let p = latency_oracle.predict(black_box(key));
            acc = acc.wrapping_add(p.extents[0] as u64 + p.count as u64);
        }
        black_box(acc);
        let dt = t0.elapsed().as_nanos() as f64;
        ns_per_lookup.push(dt / (ITERS_PER_SAMPLE as f64));
    }
    ns_per_lookup.sort_by(|a, b| a.total_cmp(b));
    let predict_min_ns = ns_per_lookup[0];
    let predict_p50_ns = ns_per_lookup[SAMPLES / 2];
    let predict_p95_ns = ns_per_lookup[(SAMPLES * 95) / 100];
    let predict_p99_ns = ns_per_lookup[(SAMPLES * 99) / 100];

    // Also measure observe() latency (informational, same batch structure).
    let mut obs_oracle = latency_oracle;
    for i in 0..4_096u32 {
        let prev = (i % 128) + 1;
        obs_oracle.observe(black_box(prev), black_box((prev % 128) + 1));
    }
    let mut obs_ns = Vec::with_capacity(SAMPLES);
    for s in 0..SAMPLES {
        let t0 = Instant::now();
        for i in 0..ITERS_PER_SAMPLE {
            let prev = (((s * 31 + i) % 128) + 1) as u32;
            obs_oracle.observe(black_box(prev), black_box((prev % 128) + 1));
        }
        let dt = t0.elapsed().as_nanos() as f64;
        obs_ns.push(dt / (ITERS_PER_SAMPLE as f64));
    }
    black_box(obs_oracle.stats());
    obs_ns.sort_by(|a, b| a.total_cmp(b));
    let observe_min_ns = obs_ns[0];
    let observe_p50_ns = obs_ns[SAMPLES / 2];
    let observe_p95_ns = obs_ns[(SAMPLES * 95) / 100];
    let observe_p99_ns = obs_ns[(SAMPLES * 99) / 100];

    // 2. Regime 1: Repeatable boot / app-launch trace.
    let mut o1 = PrefetchOracle4K::new();
    let _ = replay_trace(&mut o1, &boot_launch_trace(3), true);
    let r1 = replay_trace(&mut o1, &boot_launch_trace(5), true);

    // 3. Regime 2: Interleaved multi-app launch trace.
    let mut o2 = PrefetchOracle4K::new();
    let _ = replay_trace(&mut o2, &interleaved_multi_app_trace(3), true);
    let r2 = replay_trace(&mut o2, &interleaved_multi_app_trace(5), true);

    // 4. Regime 3: Uniform-random negative control (domain=64 induces spurious repeats).
    let mut o3 = PrefetchOracle4K::new();
    let r3 = replay_trace(&mut o3, &uniform_random_trace(8192, 64), true);

    let p50_limit = if cfg!(debug_assertions) {
        200.0
    } else {
        50.0
    };
    let p95_limit = if cfg!(debug_assertions) {
        500.0
    } else {
        200.0
    };
    println!(
        "[O1 falsification] host_trace_replay_only=true oracle_bytes={} buckets={}",
        ORACLE_SIZE_BYTES, NUM_BUCKETS
    );
    println!(
        "  predict latency: min={:.2} ns  p50={:.2} ns  p95={:.2} ns  p99={:.2} ns  (gate: p50 < {:.2} ns && p95 < {:.2} ns)",
        predict_min_ns, predict_p50_ns, predict_p95_ns, predict_p99_ns, p50_limit, p95_limit
    );
    println!(
        "  observe latency: min={:.2} ns  p50={:.2} ns  p95={:.2} ns  p99={:.2} ns  (info)",
        observe_min_ns, observe_p50_ns, observe_p95_ns, observe_p99_ns
    );
    println!(
        "  regime1 boot_launch:       reads={} issued={} used={} wasted={} hit={:.1}% waste={:.1}% speedup={:.2}x",
        r1.demand_reads, r1.prefetch_issued, r1.prefetch_used, r1.prefetch_wasted, r1.hit_pct(), r1.waste_pct(), r1.speedup()
    );
    println!(
        "  regime2 interleaved_apps:  reads={} issued={} used={} wasted={} hit={:.1}% waste={:.1}% speedup={:.2}x",
        r2.demand_reads, r2.prefetch_issued, r2.prefetch_used, r2.prefetch_wasted, r2.hit_pct(), r2.waste_pct(), r2.speedup()
    );
    println!(
        "  regime3 uniform_random:    reads={} issued={} used={} wasted={} hit={:.1}% waste={:.1}% speedup={:.2}x backed_off_steps={} final_min_conf={} final_backoff_lvl={}",
        r3.demand_reads, r3.prefetch_issued, r3.prefetch_used, r3.prefetch_wasted, r3.hit_pct(), r3.waste_pct(), r3.speedup(), r3.backed_off_steps, r3.final_min_conf, r3.final_backoff_level
    );

    // Optional JSON output strictly gated on SOMA_BENCH_OUT env var.
    if let Ok(out_path) = env::var("SOMA_BENCH_OUT") {
        let json = format!(
            "{{\n  \"bet\": \"O1\",\n  \"host_trace_replay_only\": true,\n  \"oracle_bytes\": {ORACLE_SIZE_BYTES},\n  \"sim_demand_fault_us\": {SIM_DEMAND_FAULT_US},\n  \"sim_prefetch_hit_us\": {SIM_PREFETCH_HIT_US},\n  \"predict_min_ns\": {predict_min_ns:.2},\n  \"predict_p50_ns\": {predict_p50_ns:.2},\n  \"predict_p95_ns\": {predict_p95_ns:.2},\n  \"predict_p99_ns\": {predict_p99_ns:.2},\n  \"regimes\": {{\n    \"boot_launch\": {{\"reads\": {}, \"issued\": {}, \"used\": {}, \"wasted\": {}, \"hit_pct\": {:.2}, \"waste_pct\": {:.2}, \"speedup\": {:.3}}},\n    \"interleaved_multi_app\": {{\"reads\": {}, \"issued\": {}, \"used\": {}, \"wasted\": {}, \"hit_pct\": {:.2}, \"waste_pct\": {:.2}, \"speedup\": {:.3}}},\n    \"uniform_random_control\": {{\"reads\": {}, \"issued\": {}, \"used\": {}, \"wasted\": {}, \"hit_pct\": {:.2}, \"waste_pct\": {:.2}, \"speedup\": {:.3}, \"backed_off_steps\": {}, \"final_min_conf\": {}, \"final_backoff_level\": {}}}\n  }}\n}}\n",
            r1.demand_reads, r1.prefetch_issued, r1.prefetch_used, r1.prefetch_wasted, r1.hit_pct(), r1.waste_pct(), r1.speedup(),
            r2.demand_reads, r2.prefetch_issued, r2.prefetch_used, r2.prefetch_wasted, r2.hit_pct(), r2.waste_pct(), r2.speedup(),
            r3.demand_reads, r3.prefetch_issued, r3.prefetch_used, r3.prefetch_wasted, r3.hit_pct(), r3.waste_pct(), r3.speedup(), r3.backed_off_steps, r3.final_min_conf, r3.final_backoff_level,
        );
        fs::write(&out_path, json).expect("write SOMA_BENCH_OUT json");
    }

    // Falsification gates:
    // Tight median gate catches real regressions while p95 filters single OS reschedule outliers.
    assert!(
        predict_p50_ns < p50_limit && predict_p95_ns < p95_limit,
        "predict latency exceeded gate (p50<{p50_limit:.2}ns, p95<{p95_limit:.2}ns): min={predict_min_ns:.2}ns p50={predict_p50_ns:.2}ns p95={predict_p95_ns:.2}ns p99={predict_p99_ns:.2}ns"
    );
    assert!(
        r1.speedup() >= 1.25,
        "boot_launch speedup {:.2}x < 1.25x gate",
        r1.speedup()
    );
    assert!(
        r1.waste_pct() <= 10.0,
        "boot_launch waste {:.1}% > 10% gate",
        r1.waste_pct()
    );
    assert!(
        r2.speedup() >= 1.25,
        "interleaved_multi_app speedup {:.2}x < 1.25x gate",
        r2.speedup()
    );
    assert!(
        r2.waste_pct() <= 10.0,
        "interleaved_multi_app waste {:.1}% > 10% gate",
        r2.waste_pct()
    );
    // Negative control: adaptive waste throttle MUST back off and keep speculative I/O bounded.
    assert!(
        r3.backed_off_steps > 0,
        "uniform random control never triggered adaptive backoff!"
    );
    let random_issued_per_read = (r3.prefetch_issued as f64) / (r3.demand_reads as f64);
    assert!(
        random_issued_per_read <= 0.15,
        "uniform random control thrashed: issued_per_read={random_issued_per_read:.3} > 0.15"
    );
}
