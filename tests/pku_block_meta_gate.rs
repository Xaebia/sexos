// SPDX-License-Identifier: GPL-3.0-only
//! Standalone host unit tests for SexOS's first production `SYS_GATE` (syscall 111)
//! Ring-3 call gate route: `servers/sexfiles` -> `apps/sexdrive` (`SLOT_BLOCK`,
//! `EXPORT_BLOCK_META = 2`) for lock-free `BLOCK_CAPACITY` and `BLOCK_LAYOUT`.
//!
//! Runs with zero Cargo overhead:
//!   rustc --edition=2021 --test -D warnings tests/pku_block_meta_gate.rs -o /tmp/pku_block_meta_gate && /tmp/pku_block_meta_gate

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

#[path = "../apps/sexdrive/src/gate_meta.rs"]
mod callee;

#[path = "../servers/sexfiles/src/gate_meta.rs"]
mod caller;

/// Serializes tests that share `callee`'s process-wide atomic snapshot cells.
static CALLEE_LOCK: Mutex<()> = Mutex::new(());

/// Counting allocator used to prove zero heap allocations during gate calls.
struct CountingAlloc;

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        System.alloc_zeroed(layout)
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        System.realloc(ptr, layout, new_size)
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

extern "C" fn stub_denied(_a: u64, _b: u64, _c: u64, _d: u64) -> u64 {
    caller::GATE_DENIED
}

extern "C" fn stub_peer_died(_a: u64, _b: u64, _c: u64, _d: u64) -> u64 {
    caller::GATE_PEER_DIED
}

extern "C" fn stub_in_gate(_a: u64, _b: u64, _c: u64, _d: u64) -> u64 {
    caller::GATE_IN_GATE
}

extern "C" fn stub_unavailable(_a: u64, _b: u64, _c: u64, _d: u64) -> u64 {
    caller::GATE_UNAVAILABLE
}

#[test]
fn protocol_constants_match_across_callee_caller_and_sex_pdx() {
    assert_eq!(callee::EXPORT_BLOCK_META, caller::EXPORT_BLOCK_META);
    assert_eq!(callee::EXPORT_BLOCK_META, 2);
    assert_eq!(callee::QUERY_CAPACITY, caller::QUERY_CAPACITY);
    assert_eq!(callee::QUERY_CAPACITY, 4);
    assert_eq!(callee::QUERY_LAYOUT, caller::QUERY_LAYOUT);
    assert_eq!(callee::QUERY_LAYOUT, 7);
    assert_eq!(callee::GATE_UNAVAILABLE, caller::GATE_UNAVAILABLE);
    assert_eq!(callee::GATE_IN_GATE, caller::GATE_IN_GATE);
    assert_eq!(callee::GATE_PEER_DIED, caller::GATE_PEER_DIED);
    assert_eq!(callee::GATE_DENIED, caller::GATE_DENIED);

    // Cross-check against the canonical sex-pdx ABI definitions without touching ABI files.
    let gate_rs = include_str!("../crates/sex-pdx/src/gate.rs");
    assert!(gate_rs.contains("pub const UNAVAILABLE: u64 = 0xFFFF_FFFF_FFFF_FFE0;"));
    assert!(gate_rs.contains("pub const IN_GATE: u64 = 0xFFFF_FFFF_FFFF_FFE1;"));
    assert!(gate_rs.contains("pub const PEER_DIED: u64 = 0xFFFF_FFFF_FFFF_FFE2;"));
    assert!(gate_rs.contains("pub const DENIED: u64 = u64::MAX;"));
    assert!(gate_rs.contains("pub const EXPORT_PING: u64 = 1;"));

    let pdx_lib = include_str!("../crates/sex-pdx/src/lib.rs");
    assert!(pdx_lib.contains("pub const BLOCK_CAPACITY: u64 = 4;"));
    assert!(pdx_lib.contains("pub const BLOCK_LAYOUT: u64 = 7;"));
    assert!(pdx_lib.contains("pub const BLOCK_ERR_NO_DEVICE: u64 = 4;"));
}

#[test]
fn layout_pack_unpack_and_powerdown_round_trip() {
    let sector_samples: [u64; 6] = [
        0,
        1,
        2048,
        2_097_152,           // 1 GiB
        2_147_483_648,       // 1 TiB
        (1u64 << 56) - 1,    // max 56-bit sector count representable in layout word
    ];
    for kind in 0u8..=4u8 {
        for sectors in sector_samples {
            let word = callee::pack_layout(kind, sectors);
            let (got_kind, got_sectors) = callee::unpack_layout(word);
            assert_eq!(got_kind, kind);
            assert_eq!(got_sectors, sectors);
            // Low byte is always 0..=4, so a layout word can never collide with a gate sentinel.
            assert!(!callee::is_gate_sentinel(word));
            assert!(!caller::is_gate_sentinel(word));
            assert_eq!(callee::effective_layout_reply(word, false), word);
            assert_eq!(callee::effective_layout_reply(word, true), callee::ERR_NO_DEVICE);
        }
    }
}

#[test]
fn pre_publish_falls_back_cleanly_then_serves_live_mutations_without_rebind() {
    let _g = CALLEE_LOCK.lock().unwrap();
    callee::reset_for_test();

    let client = caller::GateClient::new();
    let bind_calls = AtomicUsize::new(0);
    let bind = || -> Result<caller::GateStub, u64> {
        bind_calls.fetch_add(1, Ordering::Relaxed);
        Ok(callee::block_meta_entry)
    };

    // Before SexDrive finishes probing (READY == 0), callee returns GATE_UNAVAILABLE:
    // caller keeps the stub bound and transparently falls back to IPC.
    assert_eq!(client.try_query_with(caller::QUERY_CAPACITY, bind), None);
    assert_eq!(client.try_query_with(caller::QUERY_LAYOUT, bind), None);
    assert_eq!(
        bind_calls.load(Ordering::Relaxed),
        1,
        "stub stays bound across READY==0 fallbacks"
    );
    assert!(client.state_raw() >= 2);
    assert_eq!(client.hits(), 0);
    assert_eq!(client.fallbacks(), 2);

    // Storage probe finishes: GPT store partition (1 GiB usable on 2 GiB physical disk).
    let store_layout = callee::pack_layout(2, 4_194_304);
    callee::publish(2_097_152, store_layout, false);
    assert_eq!(
        client.try_query_with(caller::QUERY_CAPACITY, bind),
        Some(2_097_152)
    );
    assert_eq!(
        client.try_query_with(caller::QUERY_LAYOUT, bind),
        Some(store_layout)
    );
    assert_eq!(
        bind_calls.load(Ordering::Relaxed),
        1,
        "no extra bind syscall once cached"
    );
    assert_eq!(client.hits(), 2);

    // Installer BLOCK_RAW_WRITE transitions LENS -> Locked (kind = 4).
    let locked_layout = callee::pack_layout(4, 4_194_304);
    callee::publish(4_194_304, locked_layout, false);
    assert_eq!(
        client.try_query_with(caller::QUERY_CAPACITY, bind),
        Some(4_194_304)
    );
    assert_eq!(
        client.try_query_with(caller::QUERY_LAYOUT, bind),
        Some(locked_layout)
    );

    // BLOCK_SHUTDOWN sets powered_down=true: BLOCK_LAYOUT returns ERR_NO_DEVICE while
    // BLOCK_CAPACITY continues returning device_sectors(), matching service_next_request.
    callee::publish(4_194_304, locked_layout, true);
    assert_eq!(
        client.try_query_with(caller::QUERY_CAPACITY, bind),
        Some(4_194_304)
    );
    assert_eq!(
        client.try_query_with(caller::QUERY_LAYOUT, bind),
        Some(callee::ERR_NO_DEVICE)
    );
    assert_eq!(bind_calls.load(Ordering::Relaxed), 1);
    assert_eq!(client.hits(), 6);
}

#[test]
fn all_four_gate_sentinels_reject_and_fall_back_cleanly() {
    let _g = CALLEE_LOCK.lock().unwrap();
    callee::reset_for_test();
    callee::publish(8192, callee::pack_layout(1, 8192), false);

    // 1. DENIED (destroyed gate / service restart): falls back and clears cache to STUB_UNBOUND
    // so the subsequent call rebinds the restarted service's fresh gate.
    {
        let client = caller::GateClient::new();
        let mut binds = 0usize;
        let first = client.try_query_with(caller::QUERY_CAPACITY, || {
            binds += 1;
            Ok(stub_denied)
        });
        assert_eq!(first, None);
        assert_eq!(client.state_raw(), caller::STUB_UNBOUND);
        assert_eq!(binds, 1);

        let second = client.try_query_with(caller::QUERY_CAPACITY, || {
            binds += 1;
            Ok(callee::block_meta_entry)
        });
        assert_eq!(second, Some(8192));
        assert_eq!(binds, 2);
        assert!(client.state_raw() >= 2);
    }

    // 2. PEER_DIED (callee faulted mid-call): falls back and clears cache to STUB_UNBOUND.
    {
        let client = caller::GateClient::new();
        let res = client.try_query_with(caller::QUERY_LAYOUT, || Ok(stub_peer_died));
        assert_eq!(res, None);
        assert_eq!(client.state_raw(), caller::STUB_UNBOUND);
        assert_eq!(client.fallbacks(), 1);
    }

    // 3. IN_GATE (refused syscall / nested gate): falls back without discarding bound stub.
    {
        let client = caller::GateClient::new();
        let res = client.try_query_with(caller::QUERY_CAPACITY, || Ok(stub_in_gate));
        assert_eq!(res, None);
        assert!(client.state_raw() >= 2);
        assert_eq!(client.fallbacks(), 1);
    }

    // 4. UNAVAILABLE returned by callee: falls back without discarding bound stub.
    {
        let client = caller::GateClient::new();
        let res = client.try_query_with(caller::QUERY_LAYOUT, || Ok(stub_unavailable));
        assert_eq!(res, None);
        assert!(client.state_raw() >= 2);
        assert_eq!(client.fallbacks(), 1);
    }

    // 5. Callee-side sentinel boundary check: values >= 0xFFFF_FFFF_FFFF_FFE0 force fallback,
    // while 0xFFFF_FFFF_FFFF_FFDF is still a valid non-sentinel u64 payload.
    callee::publish(callee::GATE_UNAVAILABLE, callee::pack_layout(1, 8192), false);
    assert_eq!(
        callee::block_meta_entry(callee::QUERY_CAPACITY, 0, 0, 0),
        callee::GATE_UNAVAILABLE
    );
    callee::publish(callee::GATE_UNAVAILABLE - 1, callee::pack_layout(1, 8192), false);
    assert_eq!(
        callee::block_meta_entry(callee::QUERY_CAPACITY, 0, 0, 0),
        callee::GATE_UNAVAILABLE - 1
    );
}

#[test]
fn bind_error_caching_distinguishes_permanent_vs_transient_errors() {
    let _g = CALLEE_LOCK.lock().unwrap();
    callee::reset_for_test();
    callee::publish(16_384, callee::pack_layout(1, 16_384), false);

    // Permanent UNAVAILABLE (no PKU / no RDPID): latches STUB_UNAVAILABLE (1) on first miss.
    let no_pku = caller::GateClient::new();
    let mut bind_attempts = 0usize;
    for _ in 0..8 {
        assert_eq!(
            no_pku.try_query_with(caller::QUERY_CAPACITY, || {
                bind_attempts += 1;
                Err(caller::GATE_UNAVAILABLE)
            }),
            None
        );
    }
    assert_eq!(no_pku.state_raw(), caller::STUB_UNAVAILABLE);
    assert_eq!(bind_attempts, 1, "must not repeat SYS_GATE syscall once UNAVAILABLE latched");
    assert_eq!(no_pku.fallbacks(), 8);

    // Transient E_CLOSED (SexDrive not yet exported at early boot): stays STUB_UNBOUND (0)
    // and succeeds once SexDrive finishes export.
    let booting = caller::GateClient::new();
    let mut transient_binds = 0usize;
    assert_eq!(
        booting.try_query_with(caller::QUERY_LAYOUT, || {
            transient_binds += 1;
            Err(caller::E_CLOSED)
        }),
        None
    );
    assert_eq!(booting.state_raw(), caller::STUB_UNBOUND);
    assert_eq!(
        booting.try_query_with(caller::QUERY_LAYOUT, || {
            transient_binds += 1;
            Ok(callee::block_meta_entry)
        }),
        Some(callee::pack_layout(1, 16_384))
    );
    assert_eq!(transient_binds, 2);
}

#[test]
fn rejects_unsupported_opcodes_and_nonzero_extra_args() {
    let _g = CALLEE_LOCK.lock().unwrap();
    callee::reset_for_test();
    callee::publish(4096, callee::pack_layout(2, 4096), false);

    // Callee rejects non-zero b/c/d and non-metadata opcodes.
    assert_eq!(callee::block_meta_entry(callee::QUERY_CAPACITY, 1, 0, 0), callee::GATE_UNAVAILABLE);
    assert_eq!(callee::block_meta_entry(callee::QUERY_CAPACITY, 0, 2, 0), callee::GATE_UNAVAILABLE);
    assert_eq!(callee::block_meta_entry(callee::QUERY_CAPACITY, 0, 0, 3), callee::GATE_UNAVAILABLE);
    assert_eq!(callee::block_meta_entry(1, 0, 0, 0), callee::GATE_UNAVAILABLE); // BLOCK_READ
    assert_eq!(callee::block_meta_entry(2, 0, 0, 0), callee::GATE_UNAVAILABLE); // BLOCK_WRITE
    assert_eq!(callee::block_meta_entry(3, 0, 0, 0), callee::GATE_UNAVAILABLE); // BLOCK_SYNC
    assert_eq!(callee::block_meta_entry(0xFF, 0, 0, 0), callee::GATE_UNAVAILABLE);

    // Caller ignores non-metadata opcodes without even touching bind().
    let client = caller::GateClient::new();
    let mut bind_called = false;
    for op in [0u64, 1, 2, 3, 5, 6, 8, 9, 11, 16, 0xFF] {
        assert_eq!(
            client.try_query_with(op, || {
                bind_called = true;
                Ok(callee::block_meta_entry)
            }),
            None
        );
    }
    assert!(!bind_called);
    assert_eq!(client.state_raw(), caller::STUB_UNBOUND);
}

#[test]
fn zero_alloc_and_lock_free_concurrent_gate_execution() {
    let _g = CALLEE_LOCK.lock().unwrap();
    callee::reset_for_test();
    let layout_a = callee::pack_layout(2, 10_000);
    let layout_b = callee::pack_layout(4, 10_000);
    callee::publish(5_000, layout_a, false);

    let client = caller::GateClient::new();
    // Prime bind once before asserting zero allocations on hot path.
    assert_eq!(
        client.try_query_with(caller::QUERY_CAPACITY, || Ok(callee::block_meta_entry)),
        Some(5_000)
    );

    // Measure zero allocations across 1,000 hot-path queries.
    let allocs_before = ALLOC_COUNT.load(Ordering::SeqCst);
    for i in 0..1000u64 {
        let op = if i & 1 == 0 {
            caller::QUERY_CAPACITY
        } else {
            caller::QUERY_LAYOUT
        };
        let got = client.try_query_with(op, || unreachable!("stub already bound"));
        let expected = if i & 1 == 0 { 5_000 } else { layout_a };
        assert_eq!(got, Some(expected));
    }
    let allocs_after = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        allocs_after, allocs_before,
        "SYS_GATE hot path must perform ZERO heap allocations"
    );

    // Multi-threaded lock-free stress: 1 writer alternating valid states, 4 concurrent readers.
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut threads = Vec::new();
    for _ in 0..4 {
        let stop_r = std::sync::Arc::clone(&stop);
        threads.push(std::thread::spawn(move || {
            while !stop_r.load(Ordering::Relaxed) {
                let cap = callee::block_meta_entry(callee::QUERY_CAPACITY, 0, 0, 0);
                assert!(cap == 5_000 || cap == 10_000, "unexpected cap={cap:#x}");
                let lay = callee::block_meta_entry(callee::QUERY_LAYOUT, 0, 0, 0);
                assert!(
                    lay == layout_a || lay == layout_b || lay == callee::ERR_NO_DEVICE,
                    "unexpected lay={lay:#x}"
                );
            }
        }));
    }
    for i in 0..20_000u32 {
        match i % 3 {
            0 => callee::publish(5_000, layout_a, false),
            1 => callee::publish(10_000, layout_b, false),
            _ => callee::publish(10_000, layout_b, true),
        }
    }
    stop.store(true, Ordering::Release);
    for t in threads {
        t.join().unwrap();
    }
}

#[test]
fn gate_callee_source_contains_no_syscalls_locks_allocs_or_panics() {
    let src = include_str!("../apps/sexdrive/src/gate_meta.rs");
    let start = src
        .find("pub extern \"C\" fn block_meta_entry(")
        .expect("block_meta_entry missing");
    let rest = &src[start..];
    let body_end = rest.find("\n}").expect("block_meta_entry closing brace missing") + 2;
    let body = &rest[..body_end];

    for forbidden in [
        "syscall",
        "asm!",
        "pdx_",
        "serial_",
        "Mutex",
        "RwLock",
        "spin",
        "alloc",
        "Vec",
        "Box",
        "panic!",
        "unwrap(",
        "expect(",
        "read_volatile",
        "write_volatile",
    ] {
        assert!(
            !body.contains(forbidden),
            "forbidden token `{forbidden}` inside SYS_GATE callee block_meta_entry"
        );
    }

    // Verify real production wiring in both SexDrive and SexFiles.
    let sexdrive_main = include_str!("../apps/sexdrive/src/main.rs");
    assert!(sexdrive_main.contains("mod gate_meta;"));
    assert!(sexdrive_main.contains("gate_meta::export();"));
    assert!(sexdrive_main.contains("publish_block_meta();"));

    let diskfs = include_str!("../servers/sexfiles/src/backends/diskfs.rs");
    assert!(diskfs.contains("crate::gate_meta::try_query(opcode)"));
}
