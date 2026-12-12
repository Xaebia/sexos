// SPDX-License-Identifier: GPL-3.0-only
//! Integration & stress tests for `sexc-pool`:
//! - Real 2 MiB huge-page arena geometry & O(1) reset across 100 compile cycles
//! - 64-crate incremental rebuild with warm `SharedMetaSlab` dedup accounting
//! - Deterministic replay equivalence across independent pool runs
//! - Denim cold-object page-aligned range verification

use sexc_pool::{
    ArenaConfig, ColdObjectTag, CompileJob, CompilerPool, CrateId, CratePipelineSpec,
    HugePageArena, JobKind, PoolConfig, PoolMetrics, SharedMetaSlab, SlabKind, DEFAULT_ALIGN,
    HUGE_PAGE_SIZE, PAGE_SIZE,
};

#[test]
fn real_2mib_huge_page_arena_100_reset_cycles() {
    let cfg = ArenaConfig {
        logical_page_size: HUGE_PAGE_SIZE,
        backing_chunk_size: HUGE_PAGE_SIZE,
        max_chunks: 4,
        base_vaddr: 0x0000_2000_0000_0000,
        pku_key: 7,
    };
    let mut arena = HugePageArena::new(cfg).expect("2 MiB arena");

    for cycle in 0..100u32 {
        // Allocate AST + MIR + `.rcgu.o` across 2 huge pages (total > 2 MiB).
        let ast = arena.alloc_raw(1_500_000, DEFAULT_ALIGN).unwrap();
        assert_eq!(ast.chunk_index, 0);
        assert_eq!(ast.vaddr % (HUGE_PAGE_SIZE as u64), 0);

        let rcgu = arena.alloc_zeroed(900_000, PAGE_SIZE).unwrap();
        assert_eq!(rcgu.chunk_index, 1);
        assert_eq!(rcgu.vaddr, cfg.base_vaddr + HUGE_PAGE_SIZE as u64);
        assert!(arena.slice(&rcgu).unwrap().iter().all(|&b| b == 0));

        let hint = arena.mark_cold_completed(rcgu, cycle, 0, ColdObjectTag::RcguObject);
        let (p_start, p_len) = hint.page_aligned_range();
        assert_eq!(p_start % (PAGE_SIZE as u64), 0);
        assert_eq!(p_len % PAGE_SIZE, 0);
        assert!(p_len >= 900_000);

        arena.reset();
    }

    let st = arena.stats();
    assert_eq!(st.reset_count, 100);
    assert_eq!(st.alloc_count, 200);
    assert_eq!(st.total_chunks_allocated, 2); // Warm 2 x 2 MiB chunks reused 100 times
    assert_eq!(st.logical_huge_pages_mapped, 2);
    assert_eq!(st.committed_backing_bytes, 2 * HUGE_PAGE_SIZE);
    assert_eq!(st.live_bytes, 0);
    assert_eq!(st.cold_ranges_hinted, 100);
    assert_eq!(st.cold_bytes_hinted, 100 * 900_000);

    // Under memory pressure, shrink excess warm chunks down to 1.
    arena.shrink_to_chunks(1);
    assert_eq!(arena.stats().total_chunks_allocated, 1);
}

fn run_64_crate_dag(worker_count: usize) -> (PoolMetrics, usize, u64) {
    let cfg = PoolConfig {
        total_cores: (worker_count as u16) + 2,
        reserved_io_ui_cores: 2,
        worker_count,
        arena_template: ArenaConfig::for_host_tests(64 * 1024, 16, 1),
        slab_base_vaddr: 0x0000_4000_0000_0000,
        compiler_image_vaddr: 0x0000_1000_0000_0000,
    };
    let mut pool = CompilerPool::new(cfg).unwrap();

    // 64 crates in 8 layers of 8 crates each.
    let mut codegen_ids = Vec::with_capacity(64);
    for layer in 0..8u32 {
        for col in 0..8u32 {
            let cid = CrateId(layer * 8 + col + 1);
            let mut upstream = Vec::new();
            if layer > 0 {
                let prev = (layer - 1) * 8 + 1;
                upstream.push(CrateId(prev + col));
                upstream.push(CrateId(prev + ((col + 1) % 8)));
                upstream.push(CrateId(prev + ((col + 3) % 8)));
                upstream.push(CrateId(prev + ((col + 5) % 8)));
            }
            let (_emit, cg) = pool
                .submit_crate_pipeline(CratePipelineSpec {
                    crate_id: cid,
                    crate_name: format!("crate_{layer}_{col}"),
                    upstream_crates: upstream,
                    codegen_kind: if (layer + col) % 3 == 0 {
                        JobKind::CodegenLlvm
                    } else {
                        JobKind::CodegenCranelift
                    },
                    arena_bytes: 40 * 1024,
                    meta_bytes: 24 * 1024,
                    object_bytes: 48 * 1024,
                    emit_meta_work_ns: 500_000 + (col as u64) * 30_000,
                    codegen_work_ns: 2_000_000 + (col as u64) * 80_000,
                })
                .unwrap();
            codegen_ids.push(cg);
        }
    }

    let link_id = pool.alloc_job_id();
    pool.submit_job(CompileJob {
        id: link_id,
        crate_id: CrateId(100),
        crate_name: String::from("final_link"),
        kind: JobKind::WildLink,
        deps: codegen_ids,
        dep_meta_crates: Vec::new(),
        estimated_arena_bytes: 64 * 1024,
        output_meta_bytes: 0,
        output_object_bytes: 0,
        estimated_work_ns: 900_000,
    })
    .unwrap();

    let metrics = pool.run_simulation().unwrap();
    let slab_entries = pool.meta_slab().stats().total_entries;
    let slab_acquisitions = pool.meta_slab().stats().total_acquisitions;
    (metrics, slab_entries, slab_acquisitions)
}

#[test]
fn deterministic_64_crate_replay_is_bit_identical() {
    let (m1, entries1, acq1) = run_64_crate_dag(8);
    let (m2, entries2, acq2) = run_64_crate_dag(8);

    assert_eq!(m1, m2);
    assert_eq!(entries1, 64);
    assert_eq!(entries1, entries2);
    assert_eq!(acq1, acq2);

    // 64 EmitMeta + 64 Codegen + 1 WildLink = 129 jobs
    assert_eq!(m1.jobs_completed, 129);
    assert_eq!(m1.execve_avoided, 129);
    assert_eq!(m1.arena_resets, 129);
    // 56 crates in layers 1..8 * 4 upstream deps * 2 stages * 24 KiB = 11,010,048 bytes (~10.5 MiB)
    assert_eq!(m1.bytes_saved_zero_copy, 56 * 4 * 2 * 24 * 1024);
    assert_eq!(m1.cold_rcgu_bytes_hinted, 64 * 48 * 1024);
    assert!(m1.pipelined_wakeups > 0);
    assert!(m1.dispatch_overhead_p50_ns < 500);
    assert!(m1.dispatch_overhead_p99_ns < 500);
}

#[test]
fn shared_meta_slab_incremental_rebuild_deduplicates_unchanged_rmeta() {
    let mut slab = SharedMetaSlab::new(0x0000_4000_0000_0000);
    let mut digests = Vec::new();

    // Cold build: publish 64 distinct 16 KiB `.rmeta` blobs.
    for i in 0..64u32 {
        let mut payload = vec![(i & 0xFF) as u8; 16 * 1024];
        payload[0..4].copy_from_slice(&i.to_le_bytes());
        let lease = slab.publish(SlabKind::CrateRmeta, &payload, None);
        digests.push(lease.digest);
        slab.release(&lease);
    }
    assert_eq!(slab.stats().total_entries, 64);
    assert_eq!(slab.stats().unique_payload_bytes, 64 * 16 * 1024);
    assert_eq!(slab.stats().dedup_hits, 0);

    // Incremental rebuild: re-publish all 64 unchanged blobs -> 100% dedup, 0 extra slab bytes!
    for i in 0..64u32 {
        let mut payload = vec![(i & 0xFF) as u8; 16 * 1024];
        payload[0..4].copy_from_slice(&i.to_le_bytes());
        let lease = slab.publish(SlabKind::CrateRmeta, &payload, None);
        assert_eq!(lease.digest, digests[i as usize]);
        slab.release(&lease);
    }

    let st = slab.stats();
    assert_eq!(st.total_entries, 64);
    assert_eq!(st.unique_payload_bytes, 64 * 16 * 1024);
    assert_eq!(st.dedup_hits, 64);
    assert_eq!(st.dedup_bytes_saved, 64 * 16 * 1024);
    assert_eq!(st.bytes_saved_zero_copy, 64 * 16 * 1024);
    assert_eq!(st.active_leases, 0);
}
