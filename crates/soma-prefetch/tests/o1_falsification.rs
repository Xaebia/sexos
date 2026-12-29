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
    replay_trace, Bucket, OracleError, OracleHeader, PrefetchOracle4K, NUM_BUCKETS,
    ORACLE_SIZE_BYTES, SIM_DEMAND_FAULT_US, SIM_PREFETCH_HIT_US,
};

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
fn o1_falsification_suite_latency_and_three_regimes() {
    // 1. Predict latency benchmark (warmup + black_box + batched timing for p50/p99).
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

    // Measure 200 samples of 256 lookups each to stay well above timer quantization.
    const SAMPLES: usize = 200;
    const ITERS_PER_SAMPLE: usize = 256;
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
    let predict_p50_ns = ns_per_lookup[SAMPLES / 2];
    let predict_p99_ns = ns_per_lookup[(SAMPLES * 99) / 100];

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

    println!(
        "[O1 falsification] host_trace_replay_only=true oracle_bytes={} buckets={}",
        ORACLE_SIZE_BYTES, NUM_BUCKETS
    );
    println!(
        "  predict latency: p50={:.2} ns  p99={:.2} ns  (gate: < 200.00 ns)",
        predict_p50_ns, predict_p99_ns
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
            "{{\n  \"bet\": \"O1\",\n  \"host_trace_replay_only\": true,\n  \"oracle_bytes\": {ORACLE_SIZE_BYTES},\n  \"sim_demand_fault_us\": {SIM_DEMAND_FAULT_US},\n  \"sim_prefetch_hit_us\": {SIM_PREFETCH_HIT_US},\n  \"predict_p50_ns\": {predict_p50_ns:.2},\n  \"predict_p99_ns\": {predict_p99_ns:.2},\n  \"regimes\": {{\n    \"boot_launch\": {{\"reads\": {}, \"issued\": {}, \"used\": {}, \"wasted\": {}, \"hit_pct\": {:.2}, \"waste_pct\": {:.2}, \"speedup\": {:.3}}},\n    \"interleaved_multi_app\": {{\"reads\": {}, \"issued\": {}, \"used\": {}, \"wasted\": {}, \"hit_pct\": {:.2}, \"waste_pct\": {:.2}, \"speedup\": {:.3}}},\n    \"uniform_random_control\": {{\"reads\": {}, \"issued\": {}, \"used\": {}, \"wasted\": {}, \"hit_pct\": {:.2}, \"waste_pct\": {:.2}, \"speedup\": {:.3}, \"backed_off_steps\": {}, \"final_min_conf\": {}, \"final_backoff_level\": {}}}\n  }}\n}}\n",
            r1.demand_reads, r1.prefetch_issued, r1.prefetch_used, r1.prefetch_wasted, r1.hit_pct(), r1.waste_pct(), r1.speedup(),
            r2.demand_reads, r2.prefetch_issued, r2.prefetch_used, r2.prefetch_wasted, r2.hit_pct(), r2.waste_pct(), r2.speedup(),
            r3.demand_reads, r3.prefetch_issued, r3.prefetch_used, r3.prefetch_wasted, r3.hit_pct(), r3.waste_pct(), r3.speedup(), r3.backed_off_steps, r3.final_min_conf, r3.final_backoff_level,
        );
        fs::write(&out_path, json).expect("write SOMA_BENCH_OUT json");
    }

    // Falsification gates:
    assert!(
        predict_p50_ns < 200.0 && predict_p99_ns < 200.0,
        "predict latency exceeded 200 ns target: p50={predict_p50_ns:.2}ns p99={predict_p99_ns:.2}ns"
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
