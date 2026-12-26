// SPDX-License-Identifier: GPL-3.0-only
//! Host unit tests for `servers/sexfiles/src/page_cache.rs` and IPC v2 endpoint
//! request/reply dispatch (`crates/sex-pdx/src/endpoint.rs` + `servers/sexfiles/src/ipc_v2.rs`).

extern crate alloc;

#[path = "../servers/sexfiles/src/elastic_cache.rs"]
mod elastic_cache;
#[path = "../servers/sexfiles/src/page_cache.rs"]
mod page_cache;
#[path = "../servers/sexfiles/src/program_cache.rs"]
mod program_cache;

// Minimal host-compatible view of the pure IPC v2 encoding/decoding & dispatch logic.
// (Avoids x86_64 `asm!("syscall")` on non-x86_64 hosts while testing the exact
// production wire format and dispatch logic.)
#[allow(dead_code)]
mod ipc_v2_wire {
    include!(env!("SEXFILES_IPC_V2_HOST_SRC"));
}

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{RwLock, RwLockReadGuard};

struct OomTestAllocator;

static FAIL_LARGE_ALLOC: AtomicBool = AtomicBool::new(false);
static OOM_TEST_LOCK: RwLock<()> = RwLock::new(());

#[global_allocator]
static GLOBAL_ALLOC: OomTestAllocator = OomTestAllocator;

unsafe impl GlobalAlloc for OomTestAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() >= 4096 && FAIL_LARGE_ALLOC.load(Ordering::Acquire) {
            return core::ptr::null_mut();
        }
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout);
    }
}

fn alloc_read_guard() -> RwLockReadGuard<'static, ()> {
    OOM_TEST_LOCK.read().unwrap_or_else(|e| e.into_inner())
}

use page_cache::{
    budget_for_heap, read_cached_run, HeapBudget, PageCache, ReadAheadTracker, BLOCK_SIZE,
    DEFAULT_CAPACITY, FIXED_HEAP_BYTES, GROWN_HEAP_BASE_CAPACITY, GROWN_HEAP_HIGH_CAPACITY,
    GROWN_HEAP_MID_CAPACITY, INITIAL_AHEAD_WINDOW, MAX_AHEAD_WINDOW, MAX_STREAMS,
    TIGHT_HEAP_MAX_BLOCKS, TIGHT_HEAP_MIN_FREE,
};

fn pattern_block(block: u64, gen: u8) -> [u8; BLOCK_SIZE] {
    let mut buf = [0u8; BLOCK_SIZE];
    for (i, b) in buf.iter_mut().enumerate() {
        *b = ((block as usize).wrapping_mul(31).wrapping_add(i).wrapping_add(gen as usize)) as u8;
    }
    buf
}

#[test]
fn page_cache_hit_miss_and_fallback() {
    let _g = alloc_read_guard();
    let mut cache = PageCache::new_with_fallback(DEFAULT_CAPACITY);
    assert_eq!(cache.capacity(), DEFAULT_CAPACITY);
    assert!(cache.is_empty());

    let mut out = [0u8; BLOCK_SIZE];
    assert_eq!(cache.get(42, &mut out), None);
    assert_eq!(cache.stats().misses, 1);
    assert_eq!(cache.stats().hits, 0);

    let b42 = pattern_block(42, 1);
    cache.insert(42, &b42, false);
    assert_eq!(cache.len(), 1);
    assert!(cache.contains(42));

    assert_eq!(cache.get(42, &mut out), Some(false));
    assert_eq!(out, b42);
    let st = cache.stats();
    assert_eq!(st.hits, 1);
    assert_eq!(st.misses, 1);
    assert_eq!(st.readahead_hits, 0);
    assert_eq!(st.evictions, 0);

    // Prefetched block reports was_prefetched=true once, then false on subsequent hits.
    let b43 = pattern_block(43, 2);
    cache.insert(43, &b43, true);
    assert_eq!(cache.get(43, &mut out), Some(true));
    assert_eq!(out, b43);
    assert_eq!(cache.get(43, &mut out), Some(false));
    assert_eq!(cache.stats().readahead_hits, 1);
    assert_eq!(cache.stats().hits, 3);

    // Zero-capacity cache degrades gracefully to pass-through.
    let mut empty = PageCache::empty();
    assert_eq!(empty.capacity(), 0);
    empty.insert(1, &b42, false);
    assert_eq!(empty.len(), 0);
    assert_eq!(empty.get(1, &mut out), None);
}

#[test]
fn page_cache_clock_eviction_and_hash_integrity() {
    let _g = alloc_read_guard();
    let mut cache = PageCache::try_new(4).expect("4-block cache");
    let mut out = [0u8; BLOCK_SIZE];

    // Insert 2 hot demand pages (referenced=true) and 2 prefetched pages (referenced=false).
    cache.insert(10, &pattern_block(10, 0), false);
    cache.insert(11, &pattern_block(11, 0), true);
    cache.insert(12, &pattern_block(12, 0), false);
    cache.insert(13, &pattern_block(13, 0), true);
    assert_eq!(cache.len(), 4);

    // Next insertion should evict prefetched block 11 (referenced=false) before hot block 10.
    cache.insert(14, &pattern_block(14, 0), false);
    assert!(cache.contains(10), "hot demand block 10 should survive first eviction");
    assert!(!cache.contains(11), "unconsumed prefetched block 11 should be evicted first");
    assert_eq!(cache.stats().evictions, 1);

    // Stress backward-shift deletion across hundreds of evictions.
    for blk in 0..500u64 {
        cache.insert(blk, &pattern_block(blk, 7), false);
        assert!(cache.len() <= 4);
    }
    assert_eq!(cache.len(), 4);
    // The last 4 inserted blocks must all be intact and readable.
    for blk in 496..500u64 {
        assert_eq!(cache.get(blk, &mut out), Some(false));
        assert_eq!(out, pattern_block(blk, 7));
    }
}

#[test]
fn page_cache_write_through_invalidation_and_remount_clear() {
    let _g = alloc_read_guard();
    let mut cache = PageCache::try_new(16).expect("16-block cache");
    let mut out = [0u8; BLOCK_SIZE];

    for blk in 0..8u64 {
        cache.insert(blk, &pattern_block(blk, 1), false);
    }

    // Write-through updates blocks 2..4 coherently.
    let mut write_buf = vec![0u8; 2 * BLOCK_SIZE];
    write_buf[..BLOCK_SIZE].copy_from_slice(&pattern_block(2, 9));
    write_buf[BLOCK_SIZE..].copy_from_slice(&pattern_block(3, 9));
    cache.write_through(2, &write_buf);

    assert_eq!(cache.get(2, &mut out), Some(false));
    assert_eq!(out, pattern_block(2, 9));
    assert_eq!(cache.get(3, &mut out), Some(false));
    assert_eq!(out, pattern_block(3, 9));
    assert_eq!(cache.stats().writes_updated, 2);

    // Surgical invalidation of range [3, 6).
    cache.invalidate_range(3, 3);
    assert!(cache.contains(2));
    assert!(!cache.contains(3));
    assert!(!cache.contains(4));
    assert!(!cache.contains(5));
    assert!(cache.contains(6));
    assert_eq!(cache.stats().invalidations, 3);

    // Large-range invalidation (>= capacity) uses full-table scan path.
    cache.invalidate_range(0, 64);
    assert!(cache.is_empty());

    // Remount clear drops everything cleanly.
    cache.insert(99, &pattern_block(99, 3), false);
    assert_eq!(cache.len(), 1);
    cache.clear();
    assert!(cache.is_empty());
    assert_eq!(cache.get(99, &mut out), None);
}

#[test]
fn read_cached_run_fetches_only_contiguous_missing_ranges() {
    let _g = alloc_read_guard();
    let mut cache = PageCache::try_new(32).expect("32-block cache");
    let mut tracker = ReadAheadTracker::new();
    let mut staging = vec![0u8; 16 * BLOCK_SIZE];

    // Pre-cache blocks 0 and 4.
    cache.insert(0, &pattern_block(0, 5), false);
    cache.insert(4, &pattern_block(4, 5), false);

    let mut calls: Vec<(u64, usize)> = Vec::new();
    let mut out = vec![0u8; 5 * BLOCK_SIZE];
    let outcome = read_cached_run(
        &mut cache,
        &mut tracker,
        1000,
        0,
        &mut out,
        &mut staging,
        false,
        0,
        |first, count, buf| {
            calls.push((first, count));
            for i in 0..count {
                buf[i * BLOCK_SIZE..(i + 1) * BLOCK_SIZE]
                    .copy_from_slice(&pattern_block(first + i as u64, 5));
            }
            Ok(())
        },
    )
    .expect("read_cached_run");

    // Only one contiguous missing run [1..4) should be requested from the device.
    assert_eq!(calls, vec![(1, 3)]);
    assert_eq!(outcome.device_calls, 1);
    assert_eq!(outcome.demand_device_bytes, 3 * BLOCK_SIZE);
    assert_eq!(outcome.cache_hit_bytes, 2 * BLOCK_SIZE);
    for blk in 0..5u64 {
        assert_eq!(
            &out[blk as usize * BLOCK_SIZE..(blk as usize + 1) * BLOCK_SIZE],
            &pattern_block(blk, 5)[..]
        );
    }

    // Re-reading the same range hits 100% in cache with 0 device calls.
    calls.clear();
    let outcome2 = read_cached_run(
        &mut cache,
        &mut tracker,
        1000,
        0,
        &mut out,
        &mut staging,
        false,
        0,
        |first, count, _| {
            calls.push((first, count));
            Ok(())
        },
    )
    .expect("second read");
    assert!(calls.is_empty());
    assert_eq!(outcome2.device_calls, 0);
    assert_eq!(outcome2.cache_hit_bytes, 5 * BLOCK_SIZE);
}

#[test]
fn multistream_interleaved_sequential_readahead_survives_and_adapts() {
    let _g = alloc_read_guard();
    let mut cache = PageCache::try_new(256).expect("256-block cache");
    let mut tracker = ReadAheadTracker::new();
    // 64-block staging buffer (256 KiB).
    let mut staging = vec![0u8; 64 * BLOCK_SIZE];

    let mut device_reads: Vec<(u64, usize)> = Vec::new();
    let mut out = vec![0u8; 2 * BLOCK_SIZE];

    let mut do_read = |cache: &mut PageCache,
                       tracker: &mut ReadAheadTracker,
                       first: u64,
                       out: &mut [u8]| {
        read_cached_run(
            cache,
            tracker,
            10_000,
            first,
            out,
            &mut staging,
            true,
            0,
            |blk, n, buf| {
                device_reads.push((blk, n));
                for k in 0..n {
                    buf[k * BLOCK_SIZE..(k + 1) * BLOCK_SIZE]
                        .copy_from_slice(&pattern_block(blk + k as u64, 3));
                }
                Ok(())
            },
        )
        .expect("read ok")
    };

    // Interleave Stream A (LBA 100..) and Stream B (LBA 500..), 2 blocks per step.
    let mut a_ra_hits = 0usize;
    let mut b_ra_hits = 0usize;
    for step in 0..32u64 {
        let a_blk = 100 + step * 2;
        let oa = do_read(&mut cache, &mut tracker, a_blk, &mut out);
        assert_eq!(&out[..BLOCK_SIZE], &pattern_block(a_blk, 3)[..]);
        assert_eq!(&out[BLOCK_SIZE..], &pattern_block(a_blk + 1, 3)[..]);
        a_ra_hits += oa.readahead_hit_bytes / BLOCK_SIZE;

        let b_blk = 500 + step * 2;
        let ob = do_read(&mut cache, &mut tracker, b_blk, &mut out);
        assert_eq!(&out[..BLOCK_SIZE], &pattern_block(b_blk, 3)[..]);
        assert_eq!(&out[BLOCK_SIZE..], &pattern_block(b_blk + 1, 3)[..]);
        b_ra_hits += ob.readahead_hit_bytes / BLOCK_SIZE;
    }

    // Both streams must achieve substantial read-ahead hits (proving Stream B
    // did NOT wipe Stream A's buffered read-ahead!).
    assert!(
        a_ra_hits >= 40,
        "Stream A should get strong read-ahead hits despite Stream B interleaving (got {})",
        a_ra_hits
    );
    assert!(
        b_ra_hits >= 40,
        "Stream B should get strong read-ahead hits despite Stream A interleaving (got {})",
        b_ra_hits
    );

    // 64 blocks per stream = 128 blocks total, served in far fewer than 64 device calls!
    assert!(
        device_reads.len() <= 16,
        "adaptive batched read-ahead should coalesce 64 requests into <=16 device calls (got {})",
        device_reads.len()
    );

    // Verify adaptive window growth went 4 -> 8 -> 16 -> 32 (as far as 64 blocks per
    // stream lets it get) for both streams.
    let max_fetch = device_reads.iter().map(|(_, n)| *n).max().unwrap_or(0);
    let cap = (INITIAL_AHEAD_WINDOW * 8).min(MAX_AHEAD_WINDOW);
    assert!(
        max_fetch >= 2 + cap,
        "expected window to grow to {} (max fetch was {})",
        cap,
        max_fetch
    );
}

#[test]
fn tracker_supports_eight_concurrent_streams_and_window_progression() {
    let mut tracker = ReadAheadTracker::new();

    // Establish 8 independent streams at disjoint LBAs.
    for s in 0..MAX_STREAMS as u64 {
        let base = 1000 * (s + 1);
        assert_eq!(tracker.observe_miss(base, 1, 0, 64), 0);
    }
    assert_eq!(tracker.active_streams(), MAX_STREAMS);

    // Verify the doubling 4 -> 8 -> 16 -> ... up to MAX_AHEAD_WINDOW (or the 64 blocks
    // each call allows) for every one of the 8 streams concurrently.
    let cap = MAX_AHEAD_WINDOW.min(64);
    let expected_windows: Vec<usize> = (0..8).map(|k| (INITIAL_AHEAD_WINDOW << k).min(cap)).collect();
    assert_eq!(*expected_windows.last().unwrap(), cap);
    for (step, &want) in expected_windows.iter().enumerate() {
        for s in 0..MAX_STREAMS as u64 {
            let blk = 1000 * (s + 1) + 1 + step as u64;
            let got = tracker.observe_miss(blk, 1, 0, 64);
            assert_eq!(got, want, "stream {} step {} window mismatch", s, step);
        }
    }

    // 9th stream evicts the LRU slot without exceeding MAX_STREAMS.
    assert_eq!(tracker.observe_miss(99_000, 1, 0, 64), 0);
    assert_eq!(tracker.active_streams(), MAX_STREAMS);
}

#[test]
fn read_cached_run_clamps_readahead_at_disk_end() {
    let _g = alloc_read_guard();
    let mut cache = PageCache::try_new(64).expect("cache");
    let mut tracker = ReadAheadTracker::new();
    let mut staging = vec![0u8; 32 * BLOCK_SIZE];
    let mut out = vec![0u8; BLOCK_SIZE];
    let disk_blocks = 20u64;

    let mut max_end = 0u64;
    for blk in 15..20u64 {
        read_cached_run(
            &mut cache,
            &mut tracker,
            disk_blocks,
            blk,
            &mut out,
            &mut staging,
            true,
            16,
            |first, n, buf| {
                let end = first + n as u64;
                assert!(end <= disk_blocks, "read past end of disk: {} > {}", end, disk_blocks);
                max_end = max_end.max(end);
                for k in 0..n {
                    buf[k * BLOCK_SIZE..(k + 1) * BLOCK_SIZE]
                        .copy_from_slice(&pattern_block(first + k as u64, 1));
                }
                Ok(())
            },
        )
        .expect("clamped read");
    }
    assert_eq!(max_end, disk_blocks);
}

#[test]
fn ipc_v2_endpoint_request_reply_dispatch() {
    use ipc_v2_wire::{
        decode_badge, dispatch_message, encode_badge, EndpointRequest, MessageInfo, Received,
        E_BADMSG,
    };

    // Badge round-trip.
    let badge = encode_badge(11, 42);
    assert_eq!(decode_badge(badge), (11, 42));

    // Valid request dispatch (e.g. fs::OP with 3 payload registers).
    let fs_op_label: u32 = 0x5E01;
    let info = MessageInfo::new(fs_op_label, 3, 0).expect("valid info").raw();
    let got = Received {
        badge,
        words: [info, 0x111, 0x222, 0x333],
    };

    let mut seen: Option<EndpointRequest> = None;
    let res = dispatch_message(&got, |req| {
        seen = Some(req);
        Some(req.arg0 ^ req.arg1 ^ req.arg2 ^ (req.caller_pd as u64))
    });

    let req = seen.expect("handler called");
    assert_eq!(req.caller_pd, 11);
    assert_eq!(req.caller_task, 42);
    assert_eq!(req.label, fs_op_label);
    assert_eq!((req.arg0, req.arg1, req.arg2), (0x111, 0x222, 0x333));
    assert!(res.should_reply);
    assert_eq!(res.label, fs_op_label);
    let expected_word = 0x111 ^ 0x222 ^ 0x333 ^ 11;
    assert_eq!(res.reply_word, expected_word);
    assert_eq!(res.reply_words[1], expected_word);
    let reply_info = MessageInfo::from_raw(res.reply_words[0]).expect("valid reply info");
    assert_eq!(reply_info.label(), fs_op_label);
    assert_eq!(reply_info.registers(), 1);

    // One-way send (handler returns None) -> should_reply = false.
    let oneway = dispatch_message(&got, |_| None);
    assert!(!oneway.should_reply);

    // Malformed MessageInfo (reserved bit set) -> E_BADMSG reply, handler not invoked.
    let bad = Received {
        badge,
        words: [1u64 << 20, 0, 0, 0],
    };
    let mut called = false;
    let bad_res = dispatch_message(&bad, |_| {
        called = true;
        Some(0)
    });
    assert!(!called);
    assert!(bad_res.should_reply);
    assert_eq!(bad_res.reply_word, E_BADMSG);
    assert_eq!(bad_res.reply_words[1], E_BADMSG);
}

#[test]
fn lazy_zero_byte_startup_and_static_footprint() {
    // Boot-time static slot `Option<PageCache>` must stay tiny (no large static arrays).
    assert!(
        core::mem::size_of::<Option<PageCache>>() <= 256,
        "Option<PageCache> static footprint too large: {} bytes",
        core::mem::size_of::<Option<PageCache>>()
    );
    assert!(
        core::mem::size_of::<ReadAheadTracker>() <= 512,
        "ReadAheadTracker static footprint too large: {} bytes",
        core::mem::size_of::<ReadAheadTracker>()
    );

    // Empty / uninitialized cache owns 0 heap bytes and acts as a clean pass-through.
    let mut cache = PageCache::empty();
    assert_eq!(cache.capacity(), 0);
    assert_eq!(cache.heap_bytes(), 0);

    let mut tracker = ReadAheadTracker::new();
    let mut staging = vec![0u8; 8 * BLOCK_SIZE];
    let mut out = vec![0u8; 2 * BLOCK_SIZE];
    let mut calls = Vec::new();
    let outcome = read_cached_run(
        &mut cache,
        &mut tracker,
        100,
        10,
        &mut out,
        &mut staging,
        true,
        4,
        |first, n, buf| {
            calls.push((first, n));
            for k in 0..n {
                buf[k * BLOCK_SIZE..(k + 1) * BLOCK_SIZE]
                    .copy_from_slice(&pattern_block(first + k as u64, 2));
            }
            Ok(())
        },
    )
    .expect("pass-through read ok");

    // Zero-capacity cache must not issue speculative read-ahead and must keep 0 heap bytes.
    assert_eq!(calls, vec![(10, 2)]);
    assert_eq!(outcome.device_calls, 1);
    assert_eq!(outcome.demand_device_bytes, 2 * BLOCK_SIZE);
    assert_eq!(cache.heap_bytes(), 0);
}

#[test]
fn tight_heap_and_grown_arena_budget_capping() {
    let _g = alloc_read_guard();
    // 1. Any memory pressure -> 0 blocks, 0 heap bytes.
    let under_pressure = HeapBudget {
        heap_total_bytes: 32 * 1024 * 1024,
        heap_free_bytes: 16 * 1024 * 1024,
        arena_grown: true,
        pressure: 1,
    };
    assert_eq!(budget_for_heap(under_pressure), 0);
    let c_press = PageCache::new_for_budget(under_pressure);
    assert_eq!(c_press.capacity(), 0);
    assert_eq!(c_press.heap_bytes(), 0);

    // 2. Ungrown 128 KiB fixed heap with < 64 KiB free -> 0 blocks (never starve Files).
    let fixed_low_free = HeapBudget {
        heap_total_bytes: FIXED_HEAP_BYTES,
        heap_free_bytes: TIGHT_HEAP_MIN_FREE - 4096,
        arena_grown: false,
        pressure: 0,
    };
    assert_eq!(budget_for_heap(fixed_low_free), 0);
    let c_low = PageCache::new_for_budget(fixed_low_free);
    assert_eq!(c_low.capacity(), 0);
    assert_eq!(c_low.heap_bytes(), 0);

    // 3. Ungrown 128 KiB fixed heap with ample free space -> strictly capped at <= 16 KiB (4 blocks).
    let fixed_ok_free = HeapBudget {
        heap_total_bytes: FIXED_HEAP_BYTES,
        heap_free_bytes: 96 * 1024,
        arena_grown: false,
        pressure: 0,
    };
    assert_eq!(budget_for_heap(fixed_ok_free), TIGHT_HEAP_MAX_BLOCKS);
    let c_tight = PageCache::new_for_budget(fixed_ok_free);
    assert_eq!(c_tight.capacity(), TIGHT_HEAP_MAX_BLOCKS);
    assert!(
        c_tight.heap_bytes() <= 20 * 1024,
        "tight-heap cache must stay tiny (got {} bytes)",
        c_tight.heap_bytes()
    );

    // 4. Grown service arena (< 16 MiB, e.g. QEMU after place()) -> 64 blocks (256 KiB > 128 KiB,
    //    so data allocates from the grown arena rather than eating the 128 KiB fixed heap).
    let grown_small = HeapBudget {
        heap_total_bytes: 5 * 1024 * 1024,
        heap_free_bytes: 256 * 1024,
        arena_grown: true,
        pressure: 0,
    };
    assert_eq!(budget_for_heap(grown_small), GROWN_HEAP_BASE_CAPACITY);
    let c_base = PageCache::new_for_budget(grown_small);
    assert_eq!(c_base.capacity(), GROWN_HEAP_BASE_CAPACITY);
    assert!(c_base.capacity() * BLOCK_SIZE > FIXED_HEAP_BYTES);

    // 5. Larger grown arenas scale cleanly up to 256 and 512 blocks.
    let grown_mid = HeapBudget {
        heap_total_bytes: 16 * 1024 * 1024,
        heap_free_bytes: 2 * 1024 * 1024,
        arena_grown: true,
        pressure: 0,
    };
    assert_eq!(budget_for_heap(grown_mid), GROWN_HEAP_MID_CAPACITY);

    let grown_high = HeapBudget {
        heap_total_bytes: 64 * 1024 * 1024,
        heap_free_bytes: 8 * 1024 * 1024,
        arena_grown: true,
        pressure: 0,
    };
    assert_eq!(budget_for_heap(grown_high), GROWN_HEAP_HIGH_CAPACITY);
}

#[test]
fn elastic_page_cache_ceiling_qemu_x17_pressure_and_overflow() {
    use elastic_cache::{
        page_cache_ceiling, page_cache_ceiling_with_self, GIB, KIB, MIB,
        PAGE_CACHE_LARGE_MAX_BLOCKS, PAGE_CACHE_PRESSURE_FLOOR_BLOCKS,
    };

    assert_eq!(KIB, 1024);

    // QEMU VMs (< 3 GiB, including 2 GiB VMs reporting ~1.8 GiB) stay in QEMU tier:
    // 4 MiB baseline (1,024 blocks) or 8 MiB (2,048 blocks) when free >= 256 MiB.
    assert_eq!(page_cache_ceiling(512 * MIB, 400 * MIB, 0), 2048);
    assert_eq!(page_cache_ceiling(512 * MIB, 128 * MIB, 0), 1024);
    assert_eq!(page_cache_ceiling(2 * GIB, 1800 * MIB, 0), 2048);
    assert_eq!(page_cache_ceiling(3 * GIB - 1, 1800 * MIB, 0), 2048);

    // Desktop/server hosts (>= 3 GiB, e.g. 32 GiB x17): honest non-trapping cap 64 MiB (16,384 blocks)
    // on non-decommitting BoundedAllocator (until Seam 8 Slice 2 unlocks 2 GiB via service_memory::hole).
    assert_eq!(
        page_cache_ceiling(32 * GIB, 24 * GIB, 0),
        PAGE_CACHE_LARGE_MAX_BLOCKS
    );
    assert_eq!(page_cache_ceiling(4 * GIB, 256 * MIB, 0), 8192);
    assert_eq!(page_cache_ceiling(4 * GIB, 192 * MIB, 0), 4096);

    // Self-accounting prevents self-eviction when free RAM drops by self_cache_bytes.
    assert_eq!(
        page_cache_ceiling_with_self(4 * GIB, 192 * MIB, 64 * MIB, 0),
        8192
    );

    // Monotonic pressure policy:
    // - pressure == 1 (LOW): min(1,024 blocks, normal_ceiling) (never raises!)
    // - pressure >= 2 (CRITICAL): 0 blocks (evict all clean blocks)
    for &(total, free) in &[
        (0, 0),
        (8 * MIB, 4 * MIB),
        (512 * MIB, 128 * MIB),
        (512 * MIB, 400 * MIB),
        (2 * GIB, 1800 * MIB),
        (4 * GIB, 256 * MIB),
        (32 * GIB, 24 * GIB),
        (u64::MAX, u64::MAX),
    ] {
        let c0 = page_cache_ceiling(total, free, 0);
        let c1 = page_cache_ceiling(total, free, 1);
        let c2 = page_cache_ceiling(total, free, 2);
        let c255 = page_cache_ceiling(total, free, 255);
        assert!(c1 <= c0, "pressure=1 ({c1}) raised above pressure=0 ({c0}) for {total}/{free}");
        assert!(c2 <= c1, "pressure=2 ({c2}) raised above pressure=1 ({c1}) for {total}/{free}");
        assert_eq!(c2, 0);
        assert_eq!(c255, 0);
    }
    assert_eq!(
        page_cache_ceiling(32 * GIB, 24 * GIB, 1),
        PAGE_CACHE_PRESSURE_FLOOR_BLOCKS
    );
    // Tiny RAM where normal < 1,024 stays <= normal under pressure=1.
    assert_eq!(page_cache_ceiling(8 * MIB, 4 * MIB, 0), 256);
    assert_eq!(page_cache_ceiling(8 * MIB, 4 * MIB, 1), 256);

    // Overflow & boundary edge cases: u64::MAX, total < free, zero RAM.
    assert_eq!(page_cache_ceiling(0, 0, 0), 0);
    assert_eq!(page_cache_ceiling(0, 1024 * MIB, 1), 0);
    assert_eq!(page_cache_ceiling(32 * GIB, 0, 0), 0);
    assert_eq!(page_cache_ceiling(512 * MIB, u64::MAX, 0), 2048);
    assert_eq!(
        page_cache_ceiling(u64::MAX, u64::MAX, 0),
        PAGE_CACHE_LARGE_MAX_BLOCKS
    );
    assert_eq!(page_cache_ceiling(u64::MAX, u64::MAX, 255), 0);
}

#[test]
fn elastic_program_cache_ceiling_qemu_x17_pressure_and_overflow() {
    use elastic_cache::{program_cache_ceiling, shared_cache_ceilings, GIB, MIB};

    // QEMU VMs (< 3 GiB): (8, 16 MiB) when free < 192 MiB, (8, 32 MiB) when >= 192 MiB (fits assuit).
    assert_eq!(
        program_cache_ceiling(512 * MIB, 384 * MIB, 0),
        (8, 32 * MIB as usize)
    );
    assert_eq!(
        program_cache_ceiling(512 * MIB, 128 * MIB, 0),
        (8, 16 * MIB as usize)
    );
    assert_eq!(
        program_cache_ceiling(2 * GIB, 1800 * MIB, 0),
        (8, 32 * MIB as usize)
    );

    // 32 GiB x17 (>= 3 GiB): (64, min(free / 16, 128 MiB)).
    assert_eq!(
        program_cache_ceiling(32 * GIB, 24 * GIB, 0),
        (64, 128 * MIB as usize)
    );
    assert_eq!(
        program_cache_ceiling(4 * GIB, 1024 * MIB, 0),
        (64, 64 * MIB as usize)
    );

    // Monotonic pressure policy: pressure=1 clamps to <= (8, 16 MiB); pressure>=2 clamps to (0, 0).
    assert_eq!(
        program_cache_ceiling(32 * GIB, 24 * GIB, 1),
        (8, 16 * MIB as usize)
    );
    assert_eq!(program_cache_ceiling(32 * GIB, 24 * GIB, 2), (0, 0));
    assert_eq!(program_cache_ceiling(512 * MIB, 256 * MIB, 255), (0, 0));

    // Shared budget keeps PageCache + ProgramCache <= reclaimable_free / 4.
    let (pb, (ps, pbytes)) = shared_cache_ceilings(512 * MIB, 160 * MIB, 0, 0, 0);
    assert!((pb * 4096) + pbytes <= (160 * MIB as usize) / 4);
    assert!(ps <= 8);

    // Overflow & boundary edge cases.
    assert_eq!(program_cache_ceiling(0, 0, 0), (0, 0));
    assert_eq!(program_cache_ceiling(32 * GIB, 0, 0), (0, 0));
    assert_eq!(
        program_cache_ceiling(512 * MIB, u64::MAX, 0),
        (8, 32 * MIB as usize)
    );
    assert_eq!(
        program_cache_ceiling(u64::MAX, u64::MAX, 0),
        (64, 128 * MIB as usize)
    );
    assert_eq!(program_cache_ceiling(u64::MAX, u64::MAX, 255), (0, 0));
}

fn synthetic_elf(tag: u8, len: usize) -> Vec<u8> {
    let mut v = vec![0u8; len];
    if len >= 4 {
        v[..4].copy_from_slice(&[0x7f, b'E', b'L', b'F']);
    }
    if len > 8 {
        v[4] = tag;
        v[len - 1] = tag ^ 0x5A;
    }
    v
}

#[test]
fn program_cache_fits_assuit_26mib_and_shrinks_under_pressure() {
    let _g = alloc_read_guard();
    use elastic_cache::{program_cache_ceiling, GIB, MIB};
    use program_cache::{
        budget_for_heap, ProgramCache, FIXED_HEAP_BYTES, GROWN_HEAP_BASE_BYTES,
        GROWN_HEAP_HIGH_BYTES, GROWN_HEAP_MID_BYTES, GROWN_HEAP_MIN_FREE, MAX_SLOTS,
    };

    // Exercise host budget_for_heap & accessors cleanly (zero dead_code warnings).
    assert_eq!(budget_for_heap(FIXED_HEAP_BYTES, 64 * 1024, false, 0), 0);
    assert_eq!(budget_for_heap(8 * 1024 * 1024, GROWN_HEAP_MIN_FREE - 1, true, 0), 0);
    assert_eq!(budget_for_heap(8 * 1024 * 1024, 6 * 1024 * 1024, true, 0), GROWN_HEAP_BASE_BYTES);
    assert_eq!(budget_for_heap(16 * 1024 * 1024, 10 * 1024 * 1024, true, 0), GROWN_HEAP_MID_BYTES);
    assert_eq!(budget_for_heap(64 * 1024 * 1024, 40 * 1024 * 1024, true, 0), GROWN_HEAP_HIGH_BYTES);
    assert_eq!(MAX_SLOTS, 8);

    // 1. Mid/tiny QEMU VM (512 MiB): ceiling is (8, 32 MiB) -> 26 MiB assuit fits!
    let (q_slots, q_bytes) = program_cache_ceiling(512 * MIB, 384 * MIB, 0);
    assert_eq!((q_slots, q_bytes), (8, 32 * MIB as usize));
    let mut q_cache = ProgramCache::new_elastic(q_slots, q_bytes);
    assert_eq!(q_cache.max_slots(), 8);
    assert_eq!(q_cache.max_bytes(), 32 * MIB as usize);
    let assuit = synthetic_elf(0xAA, 26 * MIB as usize);
    assert!(q_cache.put_path(b"/bin/assuit", &assuit));
    let mut readback = vec![0u8; 26 * MIB as usize];
    assert_eq!(
        q_cache.get_path(b"/bin/assuit", &mut readback),
        Some(Ok(assuit.len()))
    );
    assert_eq!(readback, assuit);

    // 2. 32 GiB x17: (64 slots, 128 MiB) -> assuit + kaleidoscope + pdf + rustc + 20 tools fit!
    let (x_slots, x_bytes) = program_cache_ceiling(32 * GIB, 24 * GIB, 0);
    assert_eq!((x_slots, x_bytes), (64, 128 * MIB as usize));
    let mut x_cache = ProgramCache::new_elastic(x_slots, x_bytes);

    let kaleidoscope = synthetic_elf(0x12, 12 * MIB as usize);
    let pdf = synthetic_elf(0x34, 8 * MIB as usize);
    let rustc = synthetic_elf(0x56, 16 * MIB as usize);
    assert!(x_cache.put_path(b"/bin/assuit", &assuit));
    assert!(x_cache.put_path(b"/bin/kaleidoscope", &kaleidoscope));
    assert!(x_cache.put_path(b"/bin/pdf", &pdf));
    assert!(x_cache.put_path(b"/bin/rustc", &rustc));
    for i in 0..20usize {
        let name = format!("/bin/tool{i}");
        let tool = synthetic_elf(i as u8, 256 * 1024);
        assert!(x_cache.put_path(name.as_bytes(), &tool));
    }

    // Exercise store put/get + path invalidation + zero-shrink on lookup.
    let store_id = [0x7064_66u64, 0];
    assert!(x_cache.put_store(store_id, 0x1234, &pdf));
    assert_eq!(
        x_cache.get_store(store_id, pdf.len() as u32, 0x1234, &mut readback),
        Some(Ok(pdf.len()))
    );
    assert_eq!(x_cache.invalidate_path(b"/bin/tool19"), 1);

    // Lookup under pressure=0 must never trigger self-shrink even if free RAM fluctuates slightly.
    assert_eq!(x_cache.get_path(b"/bin/assuit", &mut readback), Some(Ok(assuit.len())));
    assert_eq!(x_cache.elastic_stats().shrinks, 0);

    // 3. LOW pressure (1) -> shrinks to (8, 16 MiB); CRITICAL (2) -> shrinks to (0, 0).
    x_cache.apply_ram_snapshot(32 * GIB, 512 * MIB, 1);
    let st_low = x_cache.stats();
    let el_low = x_cache.elastic_stats();
    assert!(st_low.entries <= 8);
    assert!(st_low.used_bytes <= 16 * MIB as usize);
    assert_eq!(el_low.current_slots_ceiling, 8);
    assert_eq!(el_low.current_ceiling, 16 * MIB as usize);
    assert_eq!(el_low.shrinks, 1);
    assert_eq!(el_low.last_pressure, 1);

    x_cache.apply_ram_snapshot(32 * GIB, 128 * MIB, 2);
    assert_eq!(x_cache.stats().entries, 0);
    assert_eq!(x_cache.stats().used_bytes, 0);
    assert_eq!(x_cache.elastic_stats().shrinks, 2);

    // Ensure ProgramCache::new + clear work cleanly as well.
    let mut legacy = ProgramCache::new(1024 * 1024);
    assert!(legacy.put_path(b"/bin/tiny", &pdf[..4096]));
    legacy.clear();
    assert_eq!(legacy.stats().entries, 0);
}

#[test]
fn elastic_page_cache_grows_on_demand_and_shrinks_safely_keeping_dirty_blocks() {
    let _g = alloc_read_guard();
    use elastic_cache::{page_cache_ceiling, RamSnapshot, GIB, MIB};

    let ceiling = page_cache_ceiling(32 * GIB, 24 * GIB, 0);
    assert_eq!(ceiling, 16_384);

    let mut cache = PageCache::new_elastic(ceiling);
    // Initial footprint stays at 4 MiB (1,024 blocks) until workload demands more.
    assert_eq!(cache.capacity(), 1024);
    assert_eq!(cache.elastic_stats().current_ceiling, 16_384);

    // Insert 4,500 blocks (including dirty blocks at both low and high LBAs).
    // Demand growth expands 1024 -> 2048 -> 4096 -> 8192 with 0 evictions.
    for blk in 0..4500u64 {
        let data = pattern_block(blk, 4);
        if blk % 500 == 0 {
            assert!(cache.insert_dirty(blk, &data));
        } else {
            cache.insert(blk, &data, false);
        }
    }
    assert_eq!(cache.capacity(), 8192);
    assert_eq!(cache.len(), 4500);
    assert_eq!(cache.dirty_count(), 9);
    assert_eq!(cache.stats().evictions, 0);
    assert_eq!(cache.elastic_stats().grows, 3);
    let bytes_before_shrink = cache.heap_bytes();

    // Hysteresis prevents thrash when pressure == 0 and capacity <= new_ceiling + 25%.
    cache.apply_ram_snapshot(RamSnapshot {
        total_ram_bytes: 4 * GIB,
        free_ram_bytes: 512 * MIB,
        pressure: 0,
    });
    assert_eq!(cache.elastic_stats().shrinks, 0);

    // Pressure=1 clamps ceiling to 1,024 blocks (4 MiB) and reclaims heap cleanly without shrink_to_fit().
    cache.apply_ram_snapshot(RamSnapshot {
        total_ram_bytes: 32 * GIB,
        free_ram_bytes: 128 * MIB,
        pressure: 1,
    });
    assert_eq!(cache.capacity(), 1024);
    assert_eq!(cache.len(), 1024);
    assert!(cache.heap_bytes() < bytes_before_shrink / 4);
    assert_eq!(cache.elastic_stats().shrinks, 1);
    assert_eq!(cache.elastic_stats().last_pressure, 1);

    // Every dirty block must survive shrink byte-for-byte intact!
    let mut out = [0u8; BLOCK_SIZE];
    for idx in 0..9u64 {
        let blk = idx * 500;
        assert_eq!(cache.get(blk, &mut out), Some(false));
        assert_eq!(out, pattern_block(blk, 4), "dirty block {} lost on shrink", blk);
    }

    // Critical pressure=2 (target=0) still retains all 9 dirty blocks while evicting all clean blocks!
    cache.apply_ram_snapshot(RamSnapshot {
        total_ram_bytes: 32 * GIB,
        free_ram_bytes: 32 * MIB,
        pressure: 2,
    });
    assert_eq!(cache.dirty_count(), 9);
    assert_eq!(cache.len(), 9);
    assert_eq!(cache.capacity(), 9);

    // Extreme case: 20 dirty blocks + 44 clean blocks, shrink target = 8 blocks.
    // Must evict all 44 clean blocks, retain all 20 dirty blocks, and return false on insert_dirty when full of dirty!
    let mut dirty_cache = PageCache::try_new(64).expect("64-block cache");
    for blk in 0..64u64 {
        let data = pattern_block(blk, 9);
        if blk >= 44 {
            assert!(dirty_cache.insert_dirty(blk, &data));
        } else {
            dirty_cache.insert(blk, &data, false);
        }
    }
    assert_eq!(dirty_cache.dirty_count(), 20);
    let evicted = dirty_cache.shrink_to(8);
    assert_eq!(evicted, 44);
    assert_eq!(dirty_cache.dirty_count(), 20);
    assert_eq!(dirty_cache.len(), 20);
    assert_eq!(dirty_cache.capacity(), 20);
    assert_eq!(dirty_cache.elastic_stats().dirty_retained_on_shrink, 20);
    // When full of dirty blocks, insert_dirty returns false cleanly instead of dropping data!
    assert!(!dirty_cache.insert_dirty(9999, &pattern_block(9999, 1)));
    assert_eq!(dirty_cache.dirty_count(), 20);
    for blk in 44..64u64 {
        assert_eq!(dirty_cache.get(blk, &mut out), Some(false));
        assert_eq!(out, pattern_block(blk, 9));
    }
    // Marking a block clean allows future eviction.
    assert!(dirty_cache.mark_clean(44));
    assert_eq!(dirty_cache.dirty_count(), 19);
    assert!(dirty_cache.insert_dirty(9999, &pattern_block(9999, 1)));
}

#[test]
fn real_global_alloc_oom_never_aborts_and_avoids_retry_storm() {
    use elastic_cache::{RamSnapshot, GIB, MIB};
    use program_cache::ProgramCache;

    struct OomGuard<'a>(#[allow(dead_code)] std::sync::RwLockWriteGuard<'a, ()>);
    impl Drop for OomGuard<'_> {
        fn drop(&mut self) {
            FAIL_LARGE_ALLOC.store(false, Ordering::Release);
        }
    }
    let _guard = OomGuard(OOM_TEST_LOCK.write().unwrap_or_else(|e| e.into_inner()));

    let mut page_cache = PageCache::new_elastic(16_384);
    for blk in 0..1024u64 {
        page_cache.insert(blk, &pattern_block(blk, 5), false);
    }
    let mut prog_cache = ProgramCache::new_elastic(64, 128 * MIB as usize);
    let hot_img = synthetic_elf(0x77, 8192);
    let large_new = synthetic_elf(0x88, 16 * 1024);
    let mut out = [0u8; 8192];
    assert!(prog_cache.put_path(b"/bin/hot", &hot_img));

    // Force EVERY >= 4096-byte GlobalAlloc request to return null_mut()!
    FAIL_LARGE_ALLOC.store(true, Ordering::Release);

    // 1. PageCache elastic grow hits real GlobalAlloc OOM -> degrades without abort and sets oom_capped.
    page_cache.insert(1024, &pattern_block(1024, 5), false);
    assert_eq!(page_cache.capacity(), 1024);
    assert_eq!(page_cache.elastic_stats().oom_fallbacks, 1);

    // Subsequent inserts and apply_ceiling(same_ceiling) must NOT cause an OOM retry storm!
    for blk in 1025..1060u64 {
        page_cache.insert(blk, &pattern_block(blk, 5), false);
    }
    page_cache.apply_ceiling(16_384);
    page_cache.insert(1061, &pattern_block(1061, 5), false);
    assert_eq!(page_cache.elastic_stats().oom_fallbacks, 1);

    // 2. PageCache::shrink_to MUST succeed even when GlobalAlloc refuses all >= 4096-byte allocations!
    let evicted = page_cache.shrink_to(16);
    assert_eq!(page_cache.capacity(), 16);
    assert_eq!(page_cache.len(), 16);
    assert!(evicted >= 1000);
    assert_eq!(page_cache.elastic_stats().shrinks, 1);

    // 3. ProgramCache::put_path under real OOM returns false, records fallback, preserves /bin/hot!
    assert!(!prog_cache.put_path(b"/bin/new", &large_new));
    assert!(prog_cache.elastic_stats().oom_fallbacks >= 1);

    assert_eq!(prog_cache.get_path(b"/bin/hot", &mut out), Some(Ok(hot_img.len())));
    assert_eq!(&out[..], &hot_img[..]);

    // 4. Higher ceiling clears oom_capped once RAM recovers.
    FAIL_LARGE_ALLOC.store(false, Ordering::Release);
    page_cache.apply_ram_snapshot(RamSnapshot {
        total_ram_bytes: 32 * GIB,
        free_ram_bytes: 24 * GIB,
        pressure: 0,
    });
    assert!(page_cache.elastic_stats().current_ceiling >= 16);
}

#[test]
fn seqlock_peek_hit_miss_odd_gen_torn_read_and_bounds() {
    use page_cache::PeekResult;
    let mut cache = PageCache::try_new(8).expect("8-block cache");
    let blk7 = pattern_block(7, 3);
    cache.insert(7, &blk7, false);

    // 1. Out-of-bounds / zero-len slices rejected with PeekResult::Invalid.
    let mut empty_slice = [0u8; 0];
    assert_eq!(cache.peek_seqlock(7, 0, &mut empty_slice), PeekResult::Invalid);
    let mut small = [0u8; 64];
    assert_eq!(cache.peek_seqlock(7, BLOCK_SIZE - 32, &mut small), PeekResult::Invalid);
    assert_eq!(cache.peek_seqlock(7, BLOCK_SIZE + 8, &mut small), PeekResult::Invalid);

    // 2. Clean seqlock hit at unaligned offset & length.
    let mut unaligned = [0u8; 37];
    assert_eq!(cache.peek_seqlock(7, 13, &mut unaligned), PeekResult::Hit);
    assert_eq!(&unaligned[..], &blk7[13..50]);

    // 3. Cache miss returns PeekResult::Miss.
    assert_eq!(cache.peek_seqlock(999, 0, &mut small), PeekResult::Miss);

    // 4. Concurrent writer odd generation -> immediate Miss (never spins).
    let saved_gen = cache.seqlock_generation();
    assert_eq!(saved_gen & 1, 0);
    cache.set_seqlock_for_test(saved_gen | 1);
    let mut out = [0xAAu8; 64];
    assert_eq!(cache.peek_seqlock(7, 0, &mut out), PeekResult::Miss);
    cache.set_seqlock_for_test(saved_gen);
    assert_eq!(cache.peek_seqlock(7, 0, &mut out), PeekResult::Hit);
    assert_eq!(&out[..], &blk7[..64]);

    // 5. Mid-copy torn-read injection (gen1 != gen2) -> Miss AND zeroes out!
    out.fill(0x55);
    let res = cache.peek_seqlock_observed(7, 0, &mut out, || {
        cache.set_seqlock_for_test(saved_gen + 2);
    });
    assert_eq!(res, PeekResult::Miss);
    assert!(out.iter().all(|&b| b == 0), "torn read must zero caller buffer");

    // 6. Invalidation removes block from seqlock peek.
    assert!(cache.invalidate_block(7));
    assert_eq!(cache.peek_seqlock(7, 0, &mut out), PeekResult::Miss);
}

#[test]
fn published_page_cache_never_reallocates_backing_buffers_across_grow_or_shrink() {
    let cache = PageCache::try_new(16).expect("16-block cache");
    for blk in 0..12u64 {
        let data = pattern_block(blk, 11);
        if blk < 2 {
            assert!(cache.insert_dirty(blk, &data));
        } else {
            cache.insert(blk, &data, false);
        }
    }
    cache.mark_published();
    let ptrs_before = cache.backing_ptrs();

    // grow_capacity must refuse to reallocate once published.
    assert!(!cache.grow_capacity(64));
    assert_eq!(cache.capacity(), 16);
    assert_eq!(cache.backing_ptrs(), ptrs_before);

    // shrink_to evicts clean entries under seqlock without freeing/reallocating Vec buffers.
    let evicted = cache.shrink_to(4);
    assert_eq!(evicted, 8);
    assert_eq!(cache.capacity(), 16);
    assert_eq!(cache.len(), 4);
    assert_eq!(cache.dirty_count(), 2);
    assert_eq!(cache.backing_ptrs(), ptrs_before);

    // Seqlock peek still sees retained dirty blocks with zero UAF.
    let mut out = [0u8; 64];
    assert_eq!(
        cache.peek_seqlock(0, 0, &mut out),
        page_cache::PeekResult::Hit
    );
    assert_eq!(&out[..], &pattern_block(0, 11)[..64]);
}

