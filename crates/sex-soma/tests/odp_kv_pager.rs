// SPDX-License-Identifier: Apache-2.0
//! Comprehensive unit tests and `--release` pipeline-overlap + IOPS-coalescing micro-benchmark
//! for `sex_soma::odp_kv_pager`.

use std::hint::black_box;
use std::time::Instant;

use sex_soma::{
    plan_integrated_odp_pass, ChunkAlignment, EvictionPolicy, KvTier, LayerKvRequest,
    LayerWorkload, OdpPipelinePlanner, PagerError, PinPairSlot, PrecisionMode, PrefixHash,
    SparseKvPageTable, ATTENTION_SCORE_ONE_Q16, DEFAULT_MAX_COALESCE_BYTES, NVME_CHUNK_4KIB,
    NVME_CHUNK_64KIB,
};

fn build_prefix_chain(layer_id: u16, chunk_tokens: &[&[u32]]) -> Vec<PrefixHash> {
    let mut out = Vec::with_capacity(chunk_tokens.len());
    let mut parent = PrefixHash::ROOT;
    for (seq, toks) in chunk_tokens.iter().enumerate() {
        let h = PrefixHash::chain(parent, layer_id, seq as u32, toks);
        out.push(h);
        parent = h;
    }
    out
}

#[test]
fn prefix_cache_hits_misses_and_zero_copy_reuse_across_agentic_turns() {
    let mut pager = SparseKvPageTable::new(
        ChunkAlignment::Block64KiB,
        64,
        DEFAULT_MAX_COALESCE_BYTES,
        EvictionPolicy::BALANCED_SPARSE,
    )
    .expect("valid pager config");

    // Turn 1: 16 chunks of system + tool-use prompt on layer 0.
    let turn1_tokens: Vec<[u32; 4]> = (0..16u32)
        .map(|i| [i * 4, i * 4 + 1, i * 4 + 2, i * 4 + 3])
        .collect();
    let turn1_slices: Vec<&[u32]> = turn1_tokens.iter().map(|t| t.as_slice()).collect();
    let turn1_chain = build_prefix_chain(0, &turn1_slices);

    for (seq, &h) in turn1_chain.iter().enumerate() {
        let entry = pager
            .insert_hot(h, 0, seq as u32, ATTENTION_SCORE_ONE_Q16, seq == 0, None)
            .expect("insert turn 1 chunk");
        assert_eq!(entry.tier, KvTier::VramHot);
        assert_eq!(entry.nvme_addr.byte_len, NVME_CHUNK_64KIB);
        assert_eq!(entry.nvme_addr.lba_offset_bytes, (seq as u64) * (NVME_CHUNK_64KIB as u64));
    }

    // Turn 2: shares first 12 chunks, diverges on chunks 12..16.
    let mut turn2_tokens = turn1_tokens.clone();
    for i in 12..16 {
        turn2_tokens[i] = [9000 + i as u32, 9100 + i as u32, 9200 + i as u32, 9300 + i as u32];
    }
    let turn2_slices: Vec<&[u32]> = turn2_tokens.iter().map(|t| t.as_slice()).collect();
    let turn2_chain = build_prefix_chain(0, &turn2_slices);

    assert_eq!(&turn1_chain[..12], &turn2_chain[..12]);
    assert_ne!(turn1_chain[12], turn2_chain[12]);

    // Layer isolation: identical tokens on layer 1 must not collide with layer 0.
    let layer1_chain = build_prefix_chain(1, &turn1_slices);
    assert_ne!(turn1_chain[0], layer1_chain[0]);

    let lookup = pager.lookup_prefix_chain(&turn2_chain);
    assert_eq!(lookup.matched_prefix_chunks, 12);
    assert_eq!(lookup.vram_hits.len(), 12);
    assert!(lookup.nvme_hits.is_empty());
    assert_eq!(lookup.misses.len(), 4);
    assert_eq!(lookup.nvme_fetch_plan.coalesced_iops, 0);
    assert_eq!(lookup.nvme_fetch_plan.total_bytes, 0);

    for &h in &turn2_chain[..12] {
        assert_eq!(pager.get(&h).expect("hit entry").hit_count, 1);
    }
}

#[test]
fn sparse_eviction_under_vram_pressure_importance_and_lru() {
    // 1. Pure LRU eviction
    let mut lru_pager = SparseKvPageTable::new(
        ChunkAlignment::Page4KiB,
        3,
        DEFAULT_MAX_COALESCE_BYTES,
        EvictionPolicy::PURE_LRU,
    )
    .expect("valid lru pager");

    let c0 = PrefixHash::chain(PrefixHash::ROOT, 0, 0, &[1]);
    let c1 = PrefixHash::chain(c0, 0, 1, &[2]);
    let c2 = PrefixHash::chain(c1, 0, 2, &[3]);
    let c3 = PrefixHash::chain(c2, 0, 3, &[4]);

    lru_pager.insert_hot(c0, 0, 0, 100, false, None).unwrap();
    lru_pager.insert_hot(c1, 0, 1, 900, false, None).unwrap();
    lru_pager.insert_hot(c2, 0, 2, 500, false, None).unwrap();

    // Touch c0 so c1 becomes least-recently-used despite having the highest attention score.
    let _ = lru_pager.lookup_prefix_chain(&[c0]);
    lru_pager.insert_hot(c3, 0, 3, 200, false, None).unwrap();

    assert_eq!(lru_pager.get(&c1).unwrap().tier, KvTier::NvmeCold);
    assert_eq!(lru_pager.get(&c1).unwrap().vram_slot, None);
    assert_eq!(lru_pager.get(&c0).unwrap().tier, KvTier::VramHot);
    assert_eq!(lru_pager.get(&c2).unwrap().tier, KvTier::VramHot);
    assert_eq!(lru_pager.get(&c3).unwrap().tier, KvTier::VramHot);

    // 2. Pure attention-importance eviction with pinned attention sink
    let mut imp_pager = SparseKvPageTable::new(
        ChunkAlignment::Page4KiB,
        3,
        DEFAULT_MAX_COALESCE_BYTES,
        EvictionPolicy::PURE_IMPORTANCE,
    )
    .expect("valid importance pager");

    // c0 has lowest score (10) but is pinned (attention sink).
    imp_pager.insert_hot(c0, 0, 0, 10, true, None).unwrap();
    // c1 is high-importance heavy-hitter.
    imp_pager.insert_hot(c1, 0, 1, 90_000, false, None).unwrap();
    // c2 is low-importance unpinned -> must be evicted first.
    imp_pager.insert_hot(c2, 0, 2, 500, false, None).unwrap();

    imp_pager.insert_hot(c3, 0, 3, 40_000, false, None).unwrap();

    assert_eq!(imp_pager.get(&c0).unwrap().tier, KvTier::VramHot);
    assert_eq!(imp_pager.get(&c1).unwrap().tier, KvTier::VramHot);
    assert_eq!(imp_pager.get(&c2).unwrap().tier, KvTier::NvmeCold);
    assert_eq!(imp_pager.get(&c3).unwrap().tier, KvTier::VramHot);

    // Evict down to target 1 (only pinned c0 remains in VRAM).
    let evicted = imp_pager.evict_to_target(1).unwrap();
    assert_eq!(evicted, vec![c3, c1]);
    assert_eq!(imp_pager.vram_resident_count(), 1);
    assert_eq!(imp_pager.nvme_cold_count(), 3);

    // Promote c1 back from NVMeCold to VramHot.
    let slot = imp_pager.promote_to_vram(c1).unwrap();
    assert_eq!(imp_pager.get(&c1).unwrap().tier, KvTier::VramHot);
    assert_eq!(imp_pager.get(&c1).unwrap().vram_slot, Some(slot));
    assert_eq!(imp_pager.stats().promotions, 1);
}

#[test]
fn contiguous_nvme_chunk_coalescing_and_max_burst_cap() {
    // 4 KiB chunks, max burst capped at 16 KiB (4 chunks per burst).
    let mut pager = SparseKvPageTable::new(
        ChunkAlignment::Page4KiB,
        0,
        16 * 1024,
        EvictionPolicy::PURE_LRU,
    )
    .expect("valid pager");

    let chunk_bytes = NVME_CHUNK_4KIB as u64;
    let mut hashes = Vec::new();
    // Run A: 6 contiguous chunks at LBA indices 0..6 -> splits into 4 + 2 bursts due to 16 KiB cap.
    for i in 0..6u64 {
        let h = PrefixHash::chain(PrefixHash::ROOT, 0, i as u32, &[i as u32]);
        pager
            .insert_cold(h, 0, i as u32, 1000, Some(i * chunk_bytes))
            .unwrap();
        hashes.push(h);
    }
    // Gap at LBA index 6..10.
    // Run B: 3 contiguous chunks at LBA indices 10..13 -> merges into 1 burst of 12 KiB.
    for i in 10..13u64 {
        let h = PrefixHash::chain(PrefixHash::ROOT, 0, i as u32, &[i as u32]);
        pager
            .insert_cold(h, 0, i as u32, 1000, Some(i * chunk_bytes))
            .unwrap();
        hashes.push(h);
    }

    // Query out-of-order with duplicates and an unknown hash.
    let mut query = hashes.clone();
    query.reverse();
    query.push(hashes[0]);
    query.push(PrefixHash::from_bytes([0xFF; 32]));

    let report = pager.coalesce_nvme_reads(&query);
    assert_eq!(report.raw_chunk_reads, 9);
    assert_eq!(report.coalesced_iops, 3);
    assert_eq!(report.iops_saved, 6);
    assert_eq!(report.total_bytes, 9 * chunk_bytes);
    assert_eq!(report.iops_reduction_bps, 6666); // 6/9 = 66.66%

    assert_eq!(report.bursts[0].start_lba_bytes, 0);
    assert_eq!(report.bursts[0].chunk_count, 4);
    assert_eq!(report.bursts[0].total_bytes, 16 * 1024);

    assert_eq!(report.bursts[1].start_lba_bytes, 4 * chunk_bytes);
    assert_eq!(report.bursts[1].chunk_count, 2);
    assert_eq!(report.bursts[1].total_bytes, 8 * 1024);

    assert_eq!(report.bursts[2].start_lba_bytes, 10 * chunk_bytes);
    assert_eq!(report.bursts[2].chunk_count, 3);
    assert_eq!(report.bursts[2].total_bytes, 12 * 1024);
}

#[test]
fn odp_double_buffered_zero_stall_when_compute_ge_dma() {
    let layers: Vec<LayerWorkload> = (0..32u16)
        .map(|l| LayerWorkload::new(l, PrecisionMode::PREFILL_FP16, 8 * 1024 * 1024, 1200, 900))
        .collect();

    let plan = OdpPipelinePlanner::plan(&layers);
    assert_eq!(plan.steps.len(), 32);
    assert!(plan.is_zero_steady_state_stall());
    assert_eq!(plan.steady_state_stall_us, 0);
    assert_eq!(plan.cold_start_dma_us, 900);
    assert_eq!(plan.pipelined_total_us, 900 + 32 * 1200);
    assert_eq!(plan.serialized_total_us, 32 * (1200 + 900));
    assert_eq!(plan.total_overlapped_dma_us, 31 * 900);
    assert_eq!(plan.prefill_layers, 32);
    assert_eq!(plan.decode_layers, 0);
    assert!(plan.speedup_bps > 17_000); // > 1.70x speedup

    for (i, step) in plan.steps.iter().enumerate() {
        let expected_slot = if i % 2 == 0 {
            PinPairSlot::BufA
        } else {
            PinPairSlot::BufB
        };
        assert_eq!(step.compute_slot, expected_slot);
        assert_eq!(step.dma_stall_us, 0);
        if i + 1 < 32 {
            assert_eq!(step.prefetch_layer_id, Some((i + 1) as u16));
            assert_eq!(step.prefetch_slot, Some(expected_slot.toggle()));
            assert_eq!(step.overlapped_next_dma_us, 900);
        } else {
            assert_eq!(step.prefetch_layer_id, None);
            assert_eq!(step.prefetch_slot, None);
            assert_eq!(step.overlapped_next_dma_us, 0);
        }
    }
}

#[test]
fn odp_double_buffered_exact_stall_when_dma_gt_compute() {
    let layers: Vec<LayerWorkload> = (0..16u16)
        .map(|l| LayerWorkload::new(l, PrecisionMode::DECODE_INT4, 7 * 1024 * 1024, 600, 1000))
        .collect();

    let plan = OdpPipelinePlanner::plan(&layers);
    assert_eq!(plan.steps.len(), 16);
    assert!(!plan.is_zero_steady_state_stall());
    assert_eq!(plan.cold_start_dma_us, 1000);
    assert_eq!(plan.steady_state_stall_us, 15 * 400);
    assert_eq!(plan.pipelined_total_us, 1000 + 16 * 600 + 15 * 400);
    assert_eq!(plan.serialized_total_us, 16 * (600 + 1000));
    assert_eq!(plan.total_overlapped_dma_us, 15 * 600);
    assert_eq!(plan.prefill_layers, 0);
    assert_eq!(plan.decode_layers, 16);

    assert_eq!(plan.steps[0].dma_stall_us, 0);
    for step in &plan.steps[1..] {
        assert_eq!(step.dma_stall_us, 400);
    }
}

#[test]
fn disaggregated_precision_modes_and_heterogeneous_layers() {
    assert_eq!(PrecisionMode::PREFILL_FP16.weight_bytes_for_params(1_000), 2_000);
    assert_eq!(PrecisionMode::PREFILL_FP8.weight_bytes_for_params(1_000), 1_000);
    assert_eq!(PrecisionMode::DECODE_INT4.weight_bytes_for_params(1_000), 500);
    assert_eq!(PrecisionMode::DECODE_INT2.weight_bytes_for_params(1_001), 251);
    assert_eq!(PrecisionMode::PREFILL_FP16.weight_bytes_for_params(u64::MAX), u64::MAX);

    let layers = [
        LayerWorkload::from_nvme_bandwidth(0, PrecisionMode::PREFILL_FP8, 7_000_000, 1200, 7_000),
        LayerWorkload::from_nvme_bandwidth(1, PrecisionMode::DECODE_INT4, 3_500_000, 400, 7_000),
        LayerWorkload::from_nvme_bandwidth(2, PrecisionMode::PREFILL_FP16, 14_000_000, 1500, 7_000),
    ];
    let plan = OdpPipelinePlanner::plan(&layers);
    assert_eq!(plan.prefill_layers, 2);
    assert_eq!(plan.decode_layers, 1);
    // Layer 0: dma [0, 1000], compute [1000, 2200] (slot A)
    // Layer 1: dma [1000, 1500], compute [2200, 2600] (slot B), stall 0
    // Layer 2: dma waits for slot A free at 2200 -> dma [2200, 4200], compute [4200, 5700], stall 4200 - 2600 = 1600
    assert_eq!(plan.steps[0].dma_stall_us, 0);
    assert_eq!(plan.steps[1].dma_stall_us, 0);
    assert_eq!(plan.steps[2].dma_start_us, 2200);
    assert_eq!(plan.steps[2].dma_end_us, 4200);
    assert_eq!(plan.steps[2].dma_stall_us, 1600);
    assert_eq!(plan.steady_state_stall_us, 1600);
    assert_eq!(plan.pipelined_total_us, 5700);
}

#[test]
fn edge_cases_zero_capacity_zero_chunks_unaligned_and_overflow() {
    // Invalid alignments
    assert_eq!(
        SparseKvPageTable::new(ChunkAlignment::Custom(0), 4, 4096, EvictionPolicy::PURE_LRU)
            .unwrap_err(),
        PagerError::InvalidChunkSize(0)
    );
    assert_eq!(
        SparseKvPageTable::new(ChunkAlignment::Custom(2048), 4, 4096, EvictionPolicy::PURE_LRU)
            .unwrap_err(),
        PagerError::InvalidChunkSize(2048)
    );
    assert_eq!(
        SparseKvPageTable::new(ChunkAlignment::Custom(6000), 4, 8192, EvictionPolicy::PURE_LRU)
            .unwrap_err(),
        PagerError::InvalidChunkSize(6000)
    );

    // Invalid max_coalesce_bytes < chunk_bytes
    assert_eq!(
        SparseKvPageTable::new(ChunkAlignment::Block64KiB, 4, 4096, EvictionPolicy::PURE_LRU)
            .unwrap_err(),
        PagerError::InvalidMaxCoalesceBytes {
            max_coalesce_bytes: 4096,
            chunk_bytes: NVME_CHUNK_64KIB
        }
    );

    // Zero VRAM capacity
    let mut zero_vram = SparseKvPageTable::new(
        ChunkAlignment::Page4KiB,
        0,
        DEFAULT_MAX_COALESCE_BYTES,
        EvictionPolicy::BALANCED_SPARSE,
    )
    .unwrap();
    let h0 = PrefixHash::chain(PrefixHash::ROOT, 0, 0, &[42]);
    assert_eq!(
        zero_vram.insert_hot(h0, 0, 0, 100, false, None).unwrap_err(),
        PagerError::ZeroVramCapacity
    );
    assert_eq!(zero_vram.evict_one().unwrap(), None);
    let cold = zero_vram.insert_auto(h0, 0, 0, 100, false, None).unwrap();
    assert_eq!(cold.tier, KvTier::NvmeCold);
    assert_eq!(
        zero_vram.promote_to_vram(h0).unwrap_err(),
        PagerError::ZeroVramCapacity
    );

    // Unaligned explicit offset
    let h1 = PrefixHash::chain(h0, 0, 1, &[43]);
    assert_eq!(
        zero_vram
            .insert_cold(h1, 0, 1, 100, Some(123))
            .unwrap_err(),
        PagerError::UnalignedNvmeOffset {
            offset: 123,
            chunk_bytes: NVME_CHUNK_4KIB
        }
    );

    // All-pinned VRAM full
    let mut pinned_pager = SparseKvPageTable::new(
        ChunkAlignment::Page4KiB,
        1,
        DEFAULT_MAX_COALESCE_BYTES,
        EvictionPolicy::PURE_LRU,
    )
    .unwrap();
    pinned_pager.insert_hot(h0, 0, 0, 100, true, None).unwrap();
    assert_eq!(
        pinned_pager.evict_one().unwrap_err(),
        PagerError::VramFullAllPinned
    );
    assert_eq!(
        pinned_pager.insert_hot(h1, 0, 1, 100, false, None).unwrap_err(),
        PagerError::VramFullAllPinned
    );
    // insert_auto gracefully spills to NvmeCold instead of panicking
    let spilled = pinned_pager.insert_auto(h1, 0, 1, 100, false, None).unwrap();
    assert_eq!(spilled.tier, KvTier::NvmeCold);

    // Empty inputs & overflow protection
    let empty_lookup = zero_vram.lookup_prefix_chain(&[]);
    assert_eq!(empty_lookup.matched_prefix_chunks, 0);
    assert_eq!(zero_vram.coalesce_nvme_reads(&[]).coalesced_iops, 0);
    assert_eq!(OdpPipelinePlanner::plan(&[]).steps.len(), 0);
    assert_eq!(plan_integrated_odp_pass(&mut zero_vram, &[], 7_000).pipeline.steps.len(), 0);

    let zero_bw = LayerWorkload::from_nvme_bandwidth(0, PrecisionMode::PREFILL_FP16, 4096, 100, 0);
    assert_eq!(zero_bw.dma_us, u64::MAX);
    let zero_bytes = LayerWorkload::from_nvme_bandwidth(0, PrecisionMode::PREFILL_FP16, 0, 100, 0);
    assert_eq!(zero_bytes.dma_us, 0);

    let max_layers = [
        LayerWorkload::new(0, PrecisionMode::PREFILL_FP16, u64::MAX, u64::MAX, u64::MAX),
        LayerWorkload::new(1, PrecisionMode::DECODE_INT4, u64::MAX, u64::MAX, u64::MAX),
    ];
    let max_plan = OdpPipelinePlanner::plan(&max_layers);
    assert_eq!(max_plan.steps.len(), 2);
    assert_eq!(max_plan.pipelined_total_us, u64::MAX);

    // Explicit LBA near u64::MAX followed by auto-alloc must return Overflow, never panic
    let max_aligned = (u64::MAX / NVME_CHUNK_4KIB as u64) * (NVME_CHUNK_4KIB as u64);
    let h_near_max = PrefixHash::chain(PrefixHash::ROOT, 9, 0, &[999]);
    zero_vram
        .insert_cold(h_near_max, 9, 0, 10, Some(max_aligned))
        .unwrap();
    let h_overflow = PrefixHash::chain(h_near_max, 9, 1, &[1000]);
    assert_eq!(
        zero_vram.insert_cold(h_overflow, 9, 1, 10, None).unwrap_err(),
        PagerError::Overflow("nvme lba_offset_bytes")
    );
}

#[test]
fn bench_32_layer_8k_agentic_prefill_odp_and_coalescing() {
    // 32-layer 8K-context agentic prefill simulation:
    // - 8192 tokens = 128 chunks/layer (64 tokens/chunk, 64 KiB aligned NVMe KV blocks).
    // - Total KV cache across 32 layers = 4096 chunks = 256 MiB.
    // - VRAM budget holds 512 hot chunks (32 MiB: 16 hot chunks/layer for attention sinks & recent window);
    //   remaining 112 chunks/layer reside contiguously in NVMe cold storage.
    // - Agentic Turn 2 reuses 96/128 prefix chunks (75% prefix hit rate) and appends 32 new chunks.
    const LAYERS: usize = 32;
    const CHUNKS_PER_LAYER: usize = 128;
    const SHARED_PREFIX_CHUNKS: usize = 96;
    const VRAM_BUDGET_CHUNKS: usize = 512;
    const NVME_MB_PER_S: u64 = 7_000; // PCIe Gen4 NVMe (7 GB/s)
    const LAYER_WEIGHT_BYTES: u64 = 4 * 1024 * 1024; // 4 MiB FP8/INT4 streamed slice per layer
    const LAYER_COMPUTE_US: u64 = 1_800; // RTX 8K prefill compute per layer

    let mut pager = SparseKvPageTable::new(
        ChunkAlignment::Block64KiB,
        VRAM_BUDGET_CHUNKS,
        DEFAULT_MAX_COALESCE_BYTES, // 2 MiB coalesced NVMe burst cap (32 x 64 KiB chunks/burst)
        EvictionPolicy::BALANCED_SPARSE,
    )
    .expect("valid bench pager");

    // Precompute Turn 1 (cached) and Turn 2 (75% shared prefix + 25% new) chains per layer.
    let mut turn2_chains: Vec<Vec<PrefixHash>> = Vec::with_capacity(LAYERS);

    for layer in 0..LAYERS {
        let mut parent = PrefixHash::ROOT;
        let mut t2_chain = Vec::with_capacity(CHUNKS_PER_LAYER);

        for seq in 0..CHUNKS_PER_LAYER {
            let tok_base = (seq as u32) * 64;
            let tokens = [tok_base, tok_base + 1, tok_base + 2, tok_base + 3];
            let h = PrefixHash::chain(parent, layer as u16, seq as u32, &tokens);

            // Pin attention sink (chunk 0) and give higher score to early/recent chunks.
            let pinned = seq == 0;
            let score = if seq < 4 || seq >= CHUNKS_PER_LAYER - 12 {
                ATTENTION_SCORE_ONE_Q16 * 8
            } else {
                ATTENTION_SCORE_ONE_Q16
            };

            // Keep 16 hot chunks per layer in VRAM, spill middle 112 contiguous chunks to NVMeCold.
            if seq < 4 || seq >= CHUNKS_PER_LAYER - 12 {
                pager
                    .insert_hot(h, layer as u16, seq as u32, score, pinned, None)
                    .unwrap();
            } else {
                pager
                    .insert_cold(h, layer as u16, seq as u32, score, None)
                    .unwrap();
            }

            if seq < SHARED_PREFIX_CHUNKS {
                t2_chain.push(h);
                parent = h;
            } else {
                let new_tokens = [100_000 + tok_base, 100_001 + tok_base];
                let h_new = PrefixHash::chain(parent, layer as u16, seq as u32, &new_tokens);
                t2_chain.push(h_new);
                parent = h_new;
            }
        }
        turn2_chains.push(t2_chain);
    }

    let requests: Vec<LayerKvRequest<'_>> = (0..LAYERS)
        .map(|l| LayerKvRequest {
            layer_id: l as u16,
            precision: PrecisionMode::PREFILL_FP8,
            weight_dma_bytes: LAYER_WEIGHT_BYTES,
            compute_us: LAYER_COMPUTE_US,
            kv_prefix_hashes: &turn2_chains[l],
        })
        .collect();

    const ITERS: usize = 200;
    let mut latencies_us = Vec::with_capacity(ITERS);
    let mut last_plan = None;

    for _ in 0..ITERS {
        let t0 = Instant::now();
        let plan = plan_integrated_odp_pass(
            black_box(&mut pager),
            black_box(&requests),
            black_box(NVME_MB_PER_S),
        );
        let elapsed_us = t0.elapsed().as_nanos() as u64;
        latencies_us.push(elapsed_us);
        last_plan = Some(black_box(plan));
    }

    latencies_us.sort_unstable();
    let min_ns = latencies_us[0];
    let p50_ns = latencies_us[ITERS / 2];
    let p99_ns = latencies_us[(ITERS * 99) / 100];

    let plan = last_plan.expect("at least one iteration");
    assert_eq!(plan.pipeline.steps.len(), LAYERS);
    assert_eq!(plan.total_vram_prefix_hits, LAYERS * 4); // 4 hot sink chunks/layer hit in VRAM
    assert_eq!(plan.total_nvme_prefix_hits, LAYERS * 92); // 92 cold chunks/layer hit on NVMe
    assert_eq!(plan.total_prefix_misses, LAYERS * 32); // 32 new turn-2 chunks/layer
    assert!(plan.pipeline.is_zero_steady_state_stall());
    assert!(plan.iops_reduction_bps >= 9_500); // >95% IOPS reduction (92 -> 3 bursts/layer)
    assert!(plan.pipeline.speedup_bps >= 17_000); // >1.70x TTFT speedup via ODP double-buffering

    let speedup_x = plan.pipeline.speedup_bps as f64 / 10_000.0;
    let iops_red_pct = plan.iops_reduction_bps as f64 / 100.0;
    println!(
        "[ODP_KV_PAGER_BENCH] 32L-8K prefill (iters={ITERS}): \
         plan_latency_us(min={:.1}, p50={:.1}, p99={:.1}) | \
         TTFT serialized={}us vs ODP={}us ({:.2}x speedup, steady_stall={}us) | \
         NVMe IOPS raw={} -> coalesced={} ({:.2}% reduction, kv_dma={} MiB)",
        min_ns as f64 / 1000.0,
        p50_ns as f64 / 1000.0,
        p99_ns as f64 / 1000.0,
        plan.pipeline.serialized_total_us,
        plan.pipeline.pipelined_total_us,
        speedup_x,
        plan.pipeline.steady_state_stall_us,
        plan.total_raw_nvme_chunks,
        plan.total_coalesced_nvme_iops,
        iops_red_pct,
        plan.total_nvme_kv_bytes / (1024 * 1024),
    );
}
