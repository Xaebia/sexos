// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Falsification, parity, RAM-ratio, XNOR recall/speed, LRU eviction, and
//! `--release` hit-vs-full-scan benchmarks for `soma_kernels::moba_m_cache`.

use std::hint::black_box;
use std::time::Instant;

use soma_kernels::moba_m_cache::{
    should_use_rolling, RollingFootprint, RollingMemorCache, XnorBlockRouter, DEFAULT_HOT_CHUNKS,
    DEFAULT_XNOR_ROUTER_SEED, MIN_RECOMMENDED_ROLLING_CTX, MOBA_CHUNK_TOKENS,
};
use soma_kernels::{KernelError, TurboKvMode};

const MIB_F64: f64 = (1024 * 1024) as f64;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_normal(&mut self) -> f32 {
        let u1 = ((self.next_u64() >> 40) as f32 + 1.0) / (((1u32 << 24) + 1) as f32);
        let u2 = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        let r = (-2.0 * u1.ln()).sqrt();
        r * (2.0 * core::f32::consts::PI * u2).cos()
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot(a, b) / (na * nb)
}

fn exact_top_k_cosine(centroids: &[Vec<f32>], q: &[f32], k: usize) -> Vec<usize> {
    let mut scored: Vec<(f32, usize)> = centroids
        .iter()
        .enumerate()
        .map(|(i, c)| (cosine(q, c), i))
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored.into_iter().take(k).map(|(_, i)| i).collect()
}

fn pct_stats_ns(samples: &mut [u64]) -> (u64, u64, u64) {
    samples.sort_unstable();
    let n = samples.len();
    let min = samples[0];
    let p50 = samples[n / 2];
    let p99 = samples[(n * 99) / 100];
    (min, p50, p99)
}

#[test]
fn gate2_constants_and_crossover_guard() {
    assert_eq!(MOBA_CHUNK_TOKENS, 64);
    assert_eq!(DEFAULT_HOT_CHUNKS, 4);
    assert_eq!(MIN_RECOMMENDED_ROLLING_CTX, 16_384);
    assert!(!should_use_rolling(4_096));
    assert!(!should_use_rolling(16_383));
    assert!(should_use_rolling(16_384));
    assert!(should_use_rolling(131_072));
}

#[test]
fn ram_ratio_proofs_match_blueprint_06b_and_32b() {
    let models = [
        (
            "Qwen3-0.6B",
            28usize,
            1_024usize,
            8usize,
            128usize,
            [
                (32_768usize, 25.875f64, 38.96f64, 138.51f64, 21.875f64, 25.875f64),
                (131_072, 79.875, 50.48, 179.48, 63.875, 79.875),
                (1_048_576, 583.875, 55.24, 196.43, 455.875, 583.875),
            ],
        ),
        (
            "32B-GQA8",
            64usize,
            5_120usize,
            8usize,
            128usize,
            [
                (32_768usize, 108.0f64, 21.33f64, 75.85f64, 88.0f64, 36.0f64),
                (131_072, 378.0, 24.38, 86.69, 298.0, 90.0),
                (1_048_576, 2_898.0, 25.44, 90.46, 2_258.0, 594.0),
            ],
        ),
    ];

    for (name, layers, d_model, n_kv_heads, head_dim, rows) in models {
        for (seq_len, want_tq3_mib, want_vs_tq3, want_vs_fp16, want_tq2_mib, want_latent_mib) in rows {
            let fp3 = RollingFootprint::compute(
                layers,
                d_model,
                n_kv_heads,
                head_dim,
                seq_len,
                DEFAULT_HOT_CHUNKS,
                TurboKvMode::Bits3Qjl1,
            )
            .unwrap();
            let fp2 = RollingFootprint::compute(
                layers,
                d_model,
                n_kv_heads,
                head_dim,
                seq_len,
                DEFAULT_HOT_CHUNKS,
                TurboKvMode::Bits2Qjl1,
            )
            .unwrap();

            let tq3_mib = fp3.total_bytes as f64 / MIB_F64;
            let tq2_mib = fp2.total_bytes as f64 / MIB_F64;
            let latent_mib = (fp3.memor_latent_kv_bytes + fp3.hot_cache_bytes) as f64 / MIB_F64;

            eprintln!(
                "[WB-M1 RAM] {name} ctx={seq_len}: M_t+hot={tq3_mib:.2} MiB (+xnor={:.2} MiB), vs TQ3={:.2}x, vs FP16={:.2}x, TQ2={tq2_mib:.2} MiB ({:.2}x), latent={latent_mib:.2} MiB",
                fp3.total_with_index_bytes as f64 / MIB_F64,
                fp3.ratio_vs_tq3,
                fp3.ratio_vs_fp16,
                fp2.ratio_vs_tq3
            );

            assert!((tq3_mib - want_tq3_mib).abs() < 1e-6, "{name} {seq_len}: got {tq3_mib}");
            assert!((tq2_mib - want_tq2_mib).abs() < 1e-6, "{name} {seq_len}: got {tq2_mib}");
            assert!((latent_mib - want_latent_mib).abs() < 1e-6, "{name} {seq_len}: got {latent_mib}");
            assert!((fp3.ratio_vs_tq3 - want_vs_tq3).abs() < 0.01, "{name} {seq_len}: got {}", fp3.ratio_vs_tq3);
            assert!((fp3.ratio_vs_fp16 - want_vs_fp16).abs() < 0.01, "{name} {seq_len}: got {}", fp3.ratio_vs_fp16);

            // Hard Gate bars: >= 20x vs TQ3 and >= 75x vs FP16 even including XNOR sketch index.
            let ratio_tq3_idx = fp3.per_layer_tq3_bytes as f64 / fp3.total_with_index_bytes as f64;
            let ratio_fp16_idx = fp3.per_layer_fp16_bytes as f64 / fp3.total_with_index_bytes as f64;
            assert!(ratio_tq3_idx >= 20.0, "{name} {seq_len}: {ratio_tq3_idx}x < 20x");
            assert!(ratio_fp16_idx >= 75.0, "{name} {seq_len}: {ratio_fp16_idx}x < 75x");
        }
    }

    // Invalid footprint params rejected cleanly.
    assert_eq!(
        RollingFootprint::compute(0, 1024, 8, 128, 32_768, 4, TurboKvMode::Bits3Qjl1),
        Err(KernelError::InvalidParameter)
    );
    assert_eq!(
        RollingFootprint::compute(28, 1000, 8, 128, 32_768, 4, TurboKvMode::Bits3Qjl1),
        Err(KernelError::UnalignedDimension)
    );
    assert_eq!(
        RollingFootprint::compute(28, 1024, 8, 96, 32_768, 4, TurboKvMode::Bits3Qjl1),
        Err(KernelError::UnalignedDimension)
    );
}

#[test]
fn xnor_router_recall_and_speed_2048_chunks_128k() {
    const DIM: usize = 128;
    const NUM_CHUNKS: usize = 2_048; // 128K tokens @ 64 tok/chunk
    const K: usize = 4;
    const QUERIES: usize = 64;

    let mut rng = Rng::new(0x1700_2048_beef_cafe);
    let mut router = XnorBlockRouter::new(DIM, DEFAULT_XNOR_ROUTER_SEED).unwrap();
    let mut centroids = Vec::with_capacity(NUM_CHUNKS);

    // 2,048 random chunks with a 15x outlier channel on dim 0 to verify R_1 rotation invariance.
    for _ in 0..NUM_CHUNKS {
        let mut c = vec![0.0f32; DIM];
        for v in &mut c {
            *v = rng.next_normal();
        }
        c[0] *= 15.0;
        router.push_centroid(&c).unwrap();
        centroids.push(c);
    }
    assert_eq!(router.num_chunks(), NUM_CHUNKS);
    assert_eq!(router.memory_bytes(), (NUM_CHUNKS * 16) as u64);

    // Recall@4 across 64 queries, each semantically aligned to 4 target chunks (SNR ~ 0.85 cos).
    let mut total_hits = 0usize;
    let mut total_possible = 0usize;
    let mut query_vecs = Vec::with_capacity(QUERIES);
    for q_idx in 0..QUERIES {
        let base_targets = [
            (q_idx * 29 + 3) % NUM_CHUNKS,
            (q_idx * 29 + 511) % NUM_CHUNKS,
            (q_idx * 29 + 1023) % NUM_CHUNKS,
            (q_idx * 29 + 1535) % NUM_CHUNKS,
        ];
        let anchor = base_targets[0];
        let mut q_clean = vec![0.0f32; DIM];
        for d in 0..DIM {
            q_clean[d] = 0.88 * centroids[anchor][d] + 0.35 * rng.next_normal();
        }
        // Inject 3 nearby chunks so 4 distinct chunks share high cosine with `q_clean`.
        for (j, &t) in base_targets.iter().enumerate() {
            if j > 0 {
                // Inject a fresh nearby chunk so 4 distinct chunks share high cosine with q_clean.
                let idx_target = t;
                let mut near = centroids[anchor].clone();
                for v in &mut near {
                    *v = 0.84 * *v + 0.42 * rng.next_normal();
                }
                centroids[idx_target] = near;
            }
        }
        query_vecs.push((q_clean, base_targets));
    }

    // Rebuild router over the finalized 2,048 centroids (still with 15x outlier channel on dim 0).
    let mut router = XnorBlockRouter::new(DIM, DEFAULT_XNOR_ROUTER_SEED).unwrap();
    for c in &centroids {
        router.push_centroid(c).unwrap();
    }

    for (q, _) in &query_vecs {
        let oracle = exact_top_k_cosine(&centroids, q, K);
        let got = router.top_k(q, K).unwrap();
        assert_eq!(got.len(), K);
        for id in &got {
            if oracle.contains(id) {
                total_hits += 1;
            }
        }
        total_possible += K;
    }
    let recall = total_hits as f64 / total_possible as f64;

    // Timing: top-4 over 2,048 chunks (128K tokens), zero-alloc top_k_into.
    let mut out = [0usize; K];
    // Warm up.
    for _ in 0..64 {
        let _ = router.top_k_into(black_box(&query_vecs[0].0), black_box(&mut out)).unwrap();
    }
    const ITERS: usize = 512;
    let mut samples_ns = Vec::with_capacity(ITERS);
    for i in 0..ITERS {
        let q = &query_vecs[i % QUERIES].0;
        let t0 = Instant::now();
        let written = router.top_k_into(black_box(q), black_box(&mut out)).unwrap();
        let dt = t0.elapsed().as_nanos() as u64;
        black_box((written, out));
        samples_ns.push(dt);
    }
    let (min_ns, p50_ns, p99_ns) = pct_stats_ns(&mut samples_ns);
    let p50_us = p50_ns as f64 / 1_000.0;
    eprintln!(
        "[LK-M17 XNOR 128K] chunks={NUM_CHUNKS} recall@4={:.2}% min={:.2}us p50={:.2}us p99={:.2}us index={}B",
        recall * 100.0,
        min_ns as f64 / 1_000.0,
        p50_us,
        p99_ns as f64 / 1_000.0,
        router.memory_bytes()
    );

    assert!(recall >= 0.90, "recall@4={:.2}% < 90%", recall * 100.0);
    #[cfg(not(debug_assertions))]
    assert!(p50_us < 15.0, "XNOR router p50={p50_us:.2}us >= 15us");
    #[cfg(debug_assertions)]
    eprintln!(
        "[LK-M17 XNOR 128K] debug build: skipping p50 < 15us latency gate (measured {p50_us:.2}us); run --release to enforce"
    );
}

#[test]
fn xnor_router_all_dims_ties_and_error_guards() {
    for dim in [32usize, 64, 128, 256] {
        let mut r = XnorBlockRouter::new(dim, 0x1234).unwrap();
        let a = vec![1.0f32; dim];
        let b = vec![-1.0f32; dim];
        let c = (0..dim).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect::<Vec<_>>();
        assert_eq!(r.push_centroid(&a).unwrap(), 0);
        assert_eq!(r.push_centroid(&b).unwrap(), 1);
        assert_eq!(r.push_centroid(&c).unwrap(), 2);

        let top = r.top_k(&a, 2).unwrap();
        assert_eq!(top[0], 0);
        // Exact tie handling: pushing a duplicate of `a` at index 3 keeps index 0 first.
        assert_eq!(r.push_centroid(&a).unwrap(), 3);
        let top_tie = r.top_k(&a, 2).unwrap();
        assert_eq!(top_tie, vec![0, 3]);

        // k > 16 general path works cleanly.
        let top_20 = r.top_k(&a, 20).unwrap();
        assert_eq!(top_20.len(), 4);
        assert_eq!(top_20[0], 0);
        assert_eq!(top_20[1], 3);

        // Non-finite, dim mismatch, k == 0 rejected cleanly.
        let mut bad = a.clone();
        bad[0] = f32::NAN;
        assert_eq!(r.push_centroid(&bad), Err(KernelError::InvalidParameter));
        assert_eq!(r.top_k(&bad, 1), Err(KernelError::InvalidParameter));
        bad[0] = f32::INFINITY;
        assert_eq!(r.push_centroid(&bad), Err(KernelError::InvalidParameter));
        assert_eq!(r.top_k(&a, 0), Err(KernelError::InvalidParameter));
        assert_eq!(r.top_k(&vec![1.0f32; dim - 1], 1), Err(KernelError::DimensionMismatch));
        assert_eq!(r.num_chunks(), 4);
    }

    assert_eq!(XnorBlockRouter::new(96, 0), Err(KernelError::UnalignedDimension));
    let empty = XnorBlockRouter::new(128, 0).unwrap();
    assert_eq!(empty.top_k(&[0.0f32; 128], 4).unwrap(), Vec::<usize>::new());
    let mut out = [0usize; 0];
    assert_eq!(empty.top_k_into(&[0.0f32; 128], &mut out), Err(KernelError::InvalidParameter));
}

#[test]
fn rolling_cache_hit_miss_lru_eviction_roundtrip_and_nan_guards() {
    const LAYERS: usize = 2;
    const D_MODEL: usize = 256;
    const N_KV_HEADS: usize = 2;
    const HEAD_DIM: usize = 128;
    const HOT_CHUNKS: usize = 4;

    let mut rng = Rng::new(0x0abc_def0_1122_3344);
    let mut cache = RollingMemorCache::new(
        LAYERS,
        D_MODEL,
        N_KV_HEADS,
        HEAD_DIM,
        HOT_CHUNKS,
        TurboKvMode::Bits3Qjl1,
        0x4242,
    )
    .unwrap();

    let mut raw_chunks = Vec::new();
    for cid in 0..6usize {
        let mut mt = vec![0.0f32; MOBA_CHUNK_TOKENS * D_MODEL];
        for v in &mut mt {
            *v = rng.next_normal();
        }
        let centroid = vec![(cid + 1) as f32 * 0.25; HEAD_DIM];
        assert_eq!(cache.append_chunk(&mt, &centroid).unwrap(), cid);
        raw_chunks.push(mt);
    }
    assert_eq!(cache.num_chunks(), 6);
    assert_eq!(cache.total_tokens(), 6 * MOBA_CHUNK_TOKENS);

    // Non-finite append rejected atomically (no partial chunk or router entry).
    let mut bad_mt = raw_chunks[0].clone();
    bad_mt[13] = f32::NAN;
    assert_eq!(
        cache.append_chunk(&bad_mt, &[1.0f32; HEAD_DIM]),
        Err(KernelError::InvalidParameter)
    );
    let mut bad_c = [1.0f32; HEAD_DIM];
    bad_c[5] = f32::NEG_INFINITY;
    assert_eq!(
        cache.append_chunk(&raw_chunks[0], &bad_c),
        Err(KernelError::InvalidParameter)
    );
    assert_eq!(cache.num_chunks(), 6);
    assert_eq!(cache.total_tokens(), 6 * MOBA_CHUNK_TOKENS);

    // Simple deterministic linear projector: copies M_t slice into each layer/head (K, V).
    let project = |mt: &[f32], kv: &mut [f32]| -> Result<(), KernelError> {
        let chunk_len = mt.len() / D_MODEL;
        for l in 0..LAYERS {
            let l_bias = (l + 1) as f32 * 0.1;
            for t in 0..chunk_len {
                for is_v in 0..2 {
                    for h in 0..N_KV_HEADS {
                        let dst_off = (((l * chunk_len + t) * 2 + is_v) * N_KV_HEADS + h) * HEAD_DIM;
                        let src_off = t * D_MODEL + h * HEAD_DIM;
                        for d in 0..HEAD_DIM {
                            kv[dst_off + d] = mt[src_off + d] * (if is_v == 0 { 1.0 } else { -0.5 }) + l_bias;
                        }
                    }
                }
            }
        }
        Ok(())
    };

    // Fill 4 hot slots (0, 1, 2, 3) -> 4 misses.
    for cid in 0..4usize {
        let out = cache.fetch_or_project_chunk(cid, project).unwrap();
        assert!(!out.hit);
        assert_eq!(out.chunk_len, MOBA_CHUNK_TOKENS);
    }
    assert_eq!(cache.hits(), 0);
    assert_eq!(cache.misses(), 4);
    assert_eq!(cache.evictions(), 0);

    // Check memory_bytes matches exact RollingFootprint::total_with_index_bytes when hot cache full.
    let fp = cache.footprint().unwrap();
    assert_eq!(cache.memory_bytes(), fp.total_with_index_bytes);

    // Touch chunk 0 (hit) so chunk 1 becomes LRU!
    let mut recon = vec![0.0f32; HEAD_DIM];
    {
        let out = cache.fetch_or_project_chunk(0, project).unwrap();
        assert!(out.hit);
        out.dequantize_vec(1, 7, false, 1, &mut recon).unwrap();
    }
    // Verify round-trip cosine fidelity vs raw original token (> 0.96 for double TQ3).
    let raw_off = 7 * D_MODEL + HEAD_DIM;
    let orig_plus_bias: Vec<f32> = raw_chunks[0][raw_off..raw_off + HEAD_DIM]
        .iter()
        .map(|&v| v + 0.2)
        .collect();
    let cos = cosine(&orig_plus_bias, &recon);
    assert!(cos > 0.95, "TQ3 round-trip cosine={cos}");

    // Fetching chunk 4 must evict LRU chunk 1 (NOT chunk 0!).
    let out4 = cache.fetch_or_project_chunk(4, project).unwrap();
    assert!(!out4.hit);
    assert_eq!(cache.evictions(), 1);
    assert!(cache.is_chunk_hot(0));
    assert!(!cache.is_chunk_hot(1));
    assert!(cache.is_chunk_hot(2));
    assert!(cache.is_chunk_hot(3));
    assert!(cache.is_chunk_hot(4));

    // A failing / NaN-producing projector must NOT evict any existing hot chunk or alter stats.
    let (h_before, m_before, e_before) = (cache.hits(), cache.misses(), cache.evictions());
    assert_eq!(
        cache
            .fetch_or_project_chunk(5, |_mt, kv| {
                kv[0] = f32::NAN;
                Ok(())
            })
            .err(),
        Some(KernelError::InvalidParameter)
    );
    assert_eq!((cache.hits(), cache.misses(), cache.evictions()), (h_before, m_before, e_before));
    assert!(cache.is_chunk_hot(0) && cache.is_chunk_hot(2) && cache.is_chunk_hot(3) && cache.is_chunk_hot(4));
    assert!(!cache.is_chunk_hot(5));

    // Exact hit rate: 1 hit / (1 hit + 5 misses).
    assert!((cache.hit_rate() - (1.0 / 6.0)).abs() < 1e-12);
    assert_eq!(cache.fetch_or_project_chunk(99, project).err(), Some(KernelError::InvalidParameter));
}

#[cfg(not(debug_assertions))]
#[test]
fn release_bench_32k_and_128k_hit_path_vs_full_tq3_scan() {
    use soma_kernels::TurboKvCodec;
    const N_KV_HEADS: usize = 8;
    const HEAD_DIM: usize = 128;
    const HOT_TOKENS: usize = DEFAULT_HOT_CHUNKS * MOBA_CHUNK_TOKENS; // 256
    const FULL_32K: usize = 32_768;
    const FULL_128K: usize = 131_072;

    let codec = TurboKvCodec::new(HEAD_DIM, TurboKvMode::Bits3Qjl1, 0x504d_4f42).unwrap();
    let vbytes = codec.compressed_bytes(); // 72 B
    let mut rng = Rng::new(0x3200_1280_feed_beef);

    // Populate a contiguous 128K * 8 KV-head TQ3 key cache (`32K` is the first quarter).
    let vec_count_128k = FULL_128K * N_KV_HEADS;
    let mut keys_tq3 = vec![0u8; vec_count_128k * vbytes];
    let mut tmp = [0.0f32; HEAD_DIM];
    for chunk in keys_tq3.chunks_exact_mut(vbytes) {
        for v in &mut tmp {
            *v = rng.next_normal();
        }
        codec.compress(&tmp, chunk).unwrap();
    }

    let mut q = [0.0f32; HEAD_DIM];
    for v in &mut q {
        *v = rng.next_normal();
    }
    let pq = codec.prepare_query(&q).unwrap();

    let scan_slice = |bytes: &[u8]| -> f32 {
        let mut acc = 0.0f32;
        for k in bytes.chunks_exact(vbytes) {
            acc += codec.dot_prepared(&pq, k).unwrap();
        }
        acc
    };

    let hot_bytes = &keys_tq3[..HOT_TOKENS * N_KV_HEADS * vbytes];
    let full_32k_bytes = &keys_tq3[..FULL_32K * N_KV_HEADS * vbytes];
    let full_128k_bytes = &keys_tq3[..];

    // Warm up.
    black_box(scan_slice(hot_bytes));
    black_box(scan_slice(full_32k_bytes));

    const RUNS: usize = 9;
    let mut hot_ns = Vec::with_capacity(RUNS);
    let mut f32k_ns = Vec::with_capacity(RUNS);
    let mut f128k_ns = Vec::with_capacity(RUNS);

    for _ in 0..RUNS {
        let t0 = Instant::now();
        let s = scan_slice(black_box(hot_bytes));
        hot_ns.push(t0.elapsed().as_nanos() as u64);
        black_box(s);
    }
    for _ in 0..RUNS {
        let t0 = Instant::now();
        let s = scan_slice(black_box(full_32k_bytes));
        f32k_ns.push(t0.elapsed().as_nanos() as u64);
        black_box(s);
    }
    for _ in 0..RUNS {
        let t0 = Instant::now();
        let s = scan_slice(black_box(full_128k_bytes));
        f128k_ns.push(t0.elapsed().as_nanos() as u64);
        black_box(s);
    }

    let (h_min, h_p50, h_p99) = pct_stats_ns(&mut hot_ns);
    let (k32_min, k32_p50, k32_p99) = pct_stats_ns(&mut f32k_ns);
    let (k128_min, k128_p50, k128_p99) = pct_stats_ns(&mut f128k_ns);

    let speed_32k = k32_p50 as f64 / h_p50 as f64;
    let speed_128k = k128_p50 as f64 / h_p50 as f64;

    eprintln!(
        "[WB-M1 BENCH host_prototype_only] hot(256t×8h)={:.1}/{:.1}/{:.1}us | full32K={:.2}/{:.2}/{:.2}ms ({:.1}x) | full128K={:.2}/{:.2}/{:.2}ms ({:.1}x)",
        h_min as f64 / 1e3, h_p50 as f64 / 1e3, h_p99 as f64 / 1e3,
        k32_min as f64 / 1e6, k32_p50 as f64 / 1e6, k32_p99 as f64 / 1e6, speed_32k,
        k128_min as f64 / 1e6, k128_p50 as f64 / 1e6, k128_p99 as f64 / 1e6, speed_128k,
    );

    assert!(speed_32k >= 20.0, "expected large 32K hit speedup, got {speed_32k:.1}x");
    assert!(speed_128k >= 80.0, "expected large 128K hit speedup, got {speed_128k:.1}x");
}
