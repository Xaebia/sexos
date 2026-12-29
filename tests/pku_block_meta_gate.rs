// SPDX-License-Identifier: GPL-3.0-only
//! Standalone host unit tests for SexOS's first production `SYS_GATE` (syscall 111)
//! Ring-3 call gate route: `servers/sexfiles` -> `apps/sexdrive` (`SLOT_BLOCK`,
//! `EXPORT_BLOCK_META = 2`) for lock-free `BLOCK_CAPACITY` and `BLOCK_LAYOUT`,
//! plus kernel `gate::revoke_pd` Dekker-revocation invariants.
//!
//! Runs with zero Cargo overhead:
//!   rustc --edition=2021 --test -D warnings tests/pku_block_meta_gate.rs -o /tmp/pku_block_meta_gate && /tmp/pku_block_meta_gate

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

#[path = "../apps/sexdrive/src/gate_meta.rs"]
mod callee;

#[path = "../servers/sexfiles/src/gate_meta.rs"]
mod caller;

/// Serializes all tests in this binary so `CountingAlloc` and `callee`'s static
/// snapshot cells cannot race or flake under parallel `rustc --test` execution.
static TEST_LOCK: Mutex<()> = Mutex::new(());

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
    let _g = TEST_LOCK.lock().unwrap();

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
    assert_eq!(caller::E_FULL, 0xFFFF_FFFF_FFFF_FFF2);
    assert_eq!(caller::E_CLOSED, 0xFFFF_FFFF_FFFF_FFF3);

    // Cross-check against canonical sex-pdx ABI definitions without touching ABI files.
    let gate_rs = include_str!("../crates/sex-pdx/src/gate.rs");
    assert!(gate_rs.contains("pub const UNAVAILABLE: u64 = 0xFFFF_FFFF_FFFF_FFE0;"));
    assert!(gate_rs.contains("pub const IN_GATE: u64 = 0xFFFF_FFFF_FFFF_FFE1;"));
    assert!(gate_rs.contains("pub const PEER_DIED: u64 = 0xFFFF_FFFF_FFFF_FFE2;"));
    assert!(gate_rs.contains("pub const DENIED: u64 = u64::MAX;"));
    assert!(gate_rs.contains("pub const EXPORT_PING: u64 = 1;"));

    let endpoint_rs = include_str!("../crates/sex-pdx/src/endpoint.rs");
    assert!(endpoint_rs.contains("pub const E_RIGHTS: u64 = 0xFFFF_FFFF_FFFF_FFF1;"));
    assert!(endpoint_rs.contains("pub const E_FULL: u64 = 0xFFFF_FFFF_FFFF_FFF2;"));
    assert!(endpoint_rs.contains("pub const E_CLOSED: u64 = 0xFFFF_FFFF_FFFF_FFF3;"));

    let pdx_lib = include_str!("../crates/sex-pdx/src/lib.rs");
    assert!(pdx_lib.contains("pub const BLOCK_CAPACITY: u64 = 4;"));
    assert!(pdx_lib.contains("pub const BLOCK_LAYOUT: u64 = 7;"));
    assert!(pdx_lib.contains("pub const BLOCK_ERR_NO_DEVICE: u64 = 4;"));
}

#[test]
fn layout_pack_unpack_and_powerdown_round_trip() {
    let _g = TEST_LOCK.lock().unwrap();

    let sector_samples: [u64; 6] = [
        0,
        1,
        2048,
        2_097_152,        // 1 GiB
        2_147_483_648,    // 1 TiB
        (1u64 << 56) - 1, // max 56-bit sector count representable in layout word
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
            assert_eq!(
                callee::effective_layout_reply(word, true),
                callee::ERR_NO_DEVICE
            );
        }
    }
}

#[test]
fn pre_publish_falls_back_cleanly_then_serves_live_mutations_without_rebind() {
    let _g = TEST_LOCK.lock().unwrap();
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
    let _g = TEST_LOCK.lock().unwrap();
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
    callee::publish(
        callee::GATE_UNAVAILABLE - 1,
        callee::pack_layout(1, 8192),
        false,
    );
    assert_eq!(
        callee::block_meta_entry(callee::QUERY_CAPACITY, 0, 0, 0),
        callee::GATE_UNAVAILABLE - 1
    );
}

#[test]
fn bind_error_caching_distinguishes_permanent_vs_transient_errors() {
    let _g = TEST_LOCK.lock().unwrap();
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
    assert_eq!(
        bind_attempts, 1,
        "must not repeat SYS_GATE syscall once UNAVAILABLE latched"
    );
    assert_eq!(no_pku.fallbacks(), 8);

    // Permanent E_RIGHTS (0xFFFF_FFFF_FFFF_FFF1): latches STUB_UNAVAILABLE (1).
    let no_rights = caller::GateClient::new();
    let mut rights_attempts = 0usize;
    for _ in 0..4 {
        assert_eq!(
            no_rights.try_query_with(caller::QUERY_CAPACITY, || {
                rights_attempts += 1;
                Err(0xFFFF_FFFF_FFFF_FFF1)
            }),
            None
        );
    }
    assert_eq!(no_rights.state_raw(), caller::STUB_UNAVAILABLE);
    assert_eq!(rights_attempts, 1);

    // Transient E_CLOSED (SexDrive not yet exported at early boot): stays STUB_UNBOUND (0)
    // and succeeds once SexDrive finishes export.
    let booting = caller::GateClient::new();
    let mut closed_binds = 0usize;
    assert_eq!(
        booting.try_query_with(caller::QUERY_LAYOUT, || {
            closed_binds += 1;
            Err(caller::E_CLOSED)
        }),
        None
    );
    assert_eq!(booting.state_raw(), caller::STUB_UNBOUND);
    assert_eq!(
        booting.try_query_with(caller::QUERY_LAYOUT, || {
            closed_binds += 1;
            Ok(callee::block_meta_entry)
        }),
        Some(callee::pack_layout(1, 16_384))
    );
    assert_eq!(closed_binds, 2);

    // Transient E_FULL: stays STUB_UNBOUND and retries cleanly.
    let full = caller::GateClient::new();
    let mut full_binds = 0usize;
    assert_eq!(
        full.try_query_with(caller::QUERY_CAPACITY, || {
            full_binds += 1;
            Err(caller::E_FULL)
        }),
        None
    );
    assert_eq!(full.state_raw(), caller::STUB_UNBOUND);
    assert_eq!(
        full.try_query_with(caller::QUERY_CAPACITY, || {
            full_binds += 1;
            Ok(callee::block_meta_entry)
        }),
        Some(16_384)
    );
    assert_eq!(full_binds, 2);

    // Transient GATE_IN_GATE on bind: stays STUB_UNBOUND and retries cleanly.
    let nested = caller::GateClient::new();
    let mut nested_binds = 0usize;
    assert_eq!(
        nested.try_query_with(caller::QUERY_CAPACITY, || {
            nested_binds += 1;
            Err(caller::GATE_IN_GATE)
        }),
        None
    );
    assert_eq!(nested.state_raw(), caller::STUB_UNBOUND);
    assert_eq!(
        nested.try_query_with(caller::QUERY_CAPACITY, || {
            nested_binds += 1;
            Ok(callee::block_meta_entry)
        }),
        Some(16_384)
    );
    assert_eq!(nested_binds, 2);
}

#[test]
fn cas_bind_and_unbind_never_clobber_freshly_bound_stub() {
    let _g = TEST_LOCK.lock().unwrap();
    callee::reset_for_test();
    callee::publish(32_768, callee::pack_layout(2, 32_768), false);

    // Deterministic re-entrant CAS unbind proof:
    // 1. Bind `stub_rebind_during_deny` into CAS_RACE_CLIENT.
    // 2. Inside `stub_rebind_during_deny`, a nested call hits `stub_denied`, unbinds the
    //    old slot, and a third call binds `callee::block_meta_entry`.
    // 3. Outer `stub_rebind_during_deny` then returns `GATE_DENIED`; its CAS unbind must
    //    NOT overwrite the freshly bound `callee::block_meta_entry`!
    static REBIND_CLIENT: caller::GateClient = caller::GateClient::new();
    static REBIND_STEP: AtomicUsize = AtomicUsize::new(0);

    extern "C" fn stub_rebind_during_deny(op: u64, _b: u64, _c: u64, _d: u64) -> u64 {
        if REBIND_STEP.swap(1, Ordering::AcqRel) == 0 {
            // Trigger an inner DENIED on the SAME stub so REBIND_CLIENT CAS-unbinds it.
            let inner_denied =
                REBIND_CLIENT.try_query_with(op, || unreachable!("stub already bound"));
            assert_eq!(inner_denied, None);
            assert_eq!(REBIND_CLIENT.state_raw(), caller::STUB_UNBOUND);
            // Now rebind the fresh live stub before outer returns GATE_DENIED.
            let inner_ok = REBIND_CLIENT.try_query_with(op, || Ok(callee::block_meta_entry));
            assert_eq!(inner_ok, Some(32_768));
            assert_eq!(
                REBIND_CLIENT.state_raw(),
                callee::block_meta_entry as caller::GateStub as usize
            );
        }
        caller::GATE_DENIED
    }

    let outer = REBIND_CLIENT.try_query_with(caller::QUERY_CAPACITY, || Ok(stub_rebind_during_deny));
    assert_eq!(outer, None);
    // Outer CAS-unbind saw `callee::block_meta_entry`, NOT `stub_rebind_during_deny`, so
    // the freshly bound stub stayed intact!
    assert_eq!(
        REBIND_CLIENT.state_raw(),
        callee::block_meta_entry as caller::GateStub as usize,
        "stale DENIED CAS-unbind must not clobber a freshly bound stub"
    );
    assert_eq!(
        REBIND_CLIENT.try_query_with(caller::QUERY_CAPACITY, || unreachable!("must stay bound")),
        Some(32_768)
    );

    // Concurrent multi-thread bind race: 4 threads bind simultaneously; all succeed and
    // leave the client pinned to `callee::block_meta_entry`.
    let shared = Arc::new(caller::GateClient::new());
    let mut threads = Vec::new();
    for _ in 0..4 {
        let c = Arc::clone(&shared);
        threads.push(std::thread::spawn(move || {
            for _ in 0..250 {
                assert_eq!(
                    c.try_query_with(caller::QUERY_CAPACITY, || Ok(callee::block_meta_entry)),
                    Some(32_768)
                );
            }
        }));
    }
    for t in threads {
        t.join().unwrap();
    }
    assert_eq!(shared.state_raw(), callee::block_meta_entry as caller::GateStub as usize);
    assert_eq!(shared.hits(), 1000);
}

#[test]
fn rejects_unsupported_opcodes_and_nonzero_extra_args() {
    let _g = TEST_LOCK.lock().unwrap();
    callee::reset_for_test();
    callee::publish(4096, callee::pack_layout(2, 4096), false);

    // Callee rejects non-zero b/c/d and non-metadata opcodes.
    assert_eq!(
        callee::block_meta_entry(callee::QUERY_CAPACITY, 1, 0, 0),
        callee::GATE_UNAVAILABLE
    );
    assert_eq!(
        callee::block_meta_entry(callee::QUERY_CAPACITY, 0, 2, 0),
        callee::GATE_UNAVAILABLE
    );
    assert_eq!(
        callee::block_meta_entry(callee::QUERY_CAPACITY, 0, 0, 3),
        callee::GATE_UNAVAILABLE
    );
    assert_eq!(callee::block_meta_entry(1, 0, 0, 0), callee::GATE_UNAVAILABLE); // BLOCK_READ
    assert_eq!(callee::block_meta_entry(2, 0, 0, 0), callee::GATE_UNAVAILABLE); // BLOCK_WRITE
    assert_eq!(callee::block_meta_entry(3, 0, 0, 0), callee::GATE_UNAVAILABLE); // BLOCK_SYNC
    assert_eq!(
        callee::block_meta_entry(0xFF, 0, 0, 0),
        callee::GATE_UNAVAILABLE
    );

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
    let _g = TEST_LOCK.lock().unwrap();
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

    // Measure zero allocations across 1,000 hot-path queries (isolated under TEST_LOCK).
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
    let stop = Arc::new(AtomicBool::new(false));
    let mut threads = Vec::new();
    for _ in 0..4 {
        let stop_r = Arc::clone(&stop);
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
fn kernel_revoke_pd_dekker_model_and_restart_lifecycle() {
    let _g = TEST_LOCK.lock().unwrap();

    // Direct model of `kernel/src/gate.rs` 3-state matrix byte + lock-free mirror +
    // immutable dead-stub slot reuse + Dekker `bind` / `revoke_pd`.
    const MATRIX_UNSET: u8 = 0;
    const MATRIX_ACTIVE: u8 = 1;
    const MATRIX_REVOKED: u8 = 2;
    const SLOTS: usize = 4;

    #[derive(Clone, Copy)]
    struct BoundSlot {
        object: u32,
        generation: u32,
        caller: u32,
        callee: u32,
        entry: u64,
    }

    struct KernelGateModel {
        on: AtomicBool,
        stub_count: AtomicUsize,
        stub_callee: [AtomicU32; SLOTS],
        matrix: [AtomicU8; SLOTS + 1],
        live_gen: [AtomicU32; 8],
        stubs: Mutex<Vec<BoundSlot>>,
        stub_builds: AtomicUsize,
        active_writes: AtomicUsize,
    }

    impl KernelGateModel {
        fn new() -> Self {
            Self {
                on: AtomicBool::new(false),
                stub_count: AtomicUsize::new(0),
                stub_callee: [const { AtomicU32::new(0) }; SLOTS],
                matrix: [const { AtomicU8::new(MATRIX_UNSET) }; SLOTS + 1],
                live_gen: [const { AtomicU32::new(1) }; 8],
                stubs: Mutex::new(Vec::new()),
                stub_builds: AtomicUsize::new(0),
                active_writes: AtomicUsize::new(0),
            }
        }

        fn live(&self, object: u32, generation: u32) -> bool {
            self.live_gen[object as usize].load(Ordering::Acquire) == generation
        }

        fn activate_matrix(&self, id: usize) -> Result<u8, u8> {
            let res = self.matrix[id].compare_exchange(
                MATRIX_UNSET,
                MATRIX_ACTIVE,
                Ordering::SeqCst,
                Ordering::SeqCst,
            );
            if res.is_ok() {
                self.active_writes.fetch_add(1, Ordering::Relaxed);
            }
            res
        }

        fn bind_slot(
            &self,
            caller_pd: u32,
            callee_pd: u32,
            generation: u32,
            entry: u64,
            before_activate: impl FnOnce(usize),
        ) -> Result<usize, u64> {
            let mut stubs = self.stubs.lock().unwrap();
            let exact = stubs.iter().position(|b| {
                b.object == callee_pd && b.generation == generation && b.caller == caller_pd
            });
            let reuse = exact.is_none().then(|| {
                stubs.iter().position(|b| {
                    !self.live(b.object, b.generation)
                        && b.caller == caller_pd
                        && b.callee == callee_pd
                        && b.entry == entry
                })
            }).flatten();
            if exact.is_none() && reuse.is_none() && stubs.len() >= SLOTS {
                return Err(caller::E_FULL);
            }
            let (id, reused) = match (exact, reuse) {
                (Some(i), _) => (i + 1, false),
                (None, Some(i)) => {
                    if !self.live(callee_pd, generation) {
                        return Err(caller::E_CLOSED);
                    }
                    let id = i + 1;
                    stubs[i] = BoundSlot {
                        object: callee_pd,
                        generation,
                        caller: caller_pd,
                        callee: callee_pd,
                        entry,
                    };
                    self.stub_callee[i].store(callee_pd, Ordering::Release);
                    (id, true)
                }
                (None, None) => {
                    let id = stubs.len() + 1;
                    self.stub_builds.fetch_add(1, Ordering::Relaxed);
                    stubs.push(BoundSlot {
                        object: callee_pd,
                        generation,
                        caller: caller_pd,
                        callee: callee_pd,
                        entry,
                    });
                    self.stub_callee[id - 1].store(callee_pd, Ordering::Release);
                    self.stub_count.store(stubs.len(), Ordering::Release);
                    (id, false)
                }
            };
            self.on.store(true, Ordering::Release);
            if reused {
                self.matrix[id].store(MATRIX_UNSET, Ordering::SeqCst);
            }
            before_activate(id);
            std::sync::atomic::fence(Ordering::SeqCst);
            if !self.live(callee_pd, generation) {
                self.matrix[id].store(MATRIX_REVOKED, Ordering::SeqCst);
                return Err(caller::E_CLOSED);
            }
            if self.activate_matrix(id) == Err(MATRIX_REVOKED) {
                return Err(caller::E_CLOSED);
            }
            std::sync::atomic::fence(Ordering::SeqCst);
            if !self.live(callee_pd, generation) {
                self.matrix[id].store(MATRIX_REVOKED, Ordering::SeqCst);
                return Err(caller::E_CLOSED);
            }
            Ok(id)
        }

        fn bind_stub(&self, caller_pd: u32, callee_pd: u32, generation: u32, entry: u64) -> Result<usize, u64> {
            self.bind_slot(caller_pd, callee_pd, generation, entry, |_| {})
        }

        fn end_incarnation_and_revoke(&self, pd: u32) {
            self.live_gen[pd as usize].fetch_add(1, Ordering::AcqRel);
            std::sync::atomic::fence(Ordering::SeqCst);
            if !self.on.load(Ordering::Acquire) {
                return;
            }
            let n = self.stub_count.load(Ordering::Acquire).min(SLOTS);
            for i in 0..n {
                if self.stub_callee[i].load(Ordering::Acquire) == pd {
                    self.matrix[i + 1].store(MATRIX_REVOKED, Ordering::SeqCst);
                }
            }
        }
    }

    // 1. GaveUp / restart isolation: revoking PD 2 (sexdrive) marks PD 2's stubs MATRIX_REVOKED (2)
    // without touching PD 5 (sexdisplay), and a restarted incarnation (gen 2) reuses slot 1 in place.
    let m = KernelGateModel::new();
    let s_drive_v1 = m.bind_stub(1, 2, 1, 0x4000_1000).unwrap();
    let s_disp = m.bind_stub(1, 5, 1, 0x4000_2000).unwrap();
    assert_eq!(s_drive_v1, 1);
    assert_eq!(s_disp, 2);
    assert_eq!(m.matrix[s_drive_v1].load(Ordering::SeqCst), MATRIX_ACTIVE);
    assert_eq!(m.matrix[s_disp].load(Ordering::SeqCst), MATRIX_ACTIVE);
    assert_eq!(m.stub_builds.load(Ordering::Relaxed), 2);

    // Hot re-bind of an already-active live slot keeps MATRIX_ACTIVE without rewriting 0 or 1.
    let writes_before = m.active_writes.load(Ordering::Relaxed);
    assert_eq!(m.bind_stub(1, 2, 1, 0x4000_1000).unwrap(), s_drive_v1);
    assert_eq!(m.active_writes.load(Ordering::Relaxed), writes_before);

    m.end_incarnation_and_revoke(2);
    assert_eq!(
        m.matrix[s_drive_v1].load(Ordering::SeqCst),
        MATRIX_REVOKED,
        "PD 2 stub must be MATRIX_REVOKED immediately on teardown/GaveUp"
    );
    assert_eq!(
        m.matrix[s_drive_v1].load(Ordering::SeqCst) & 1,
        0,
        "Ring-3 stub bit-0 check must deny MATRIX_REVOKED"
    );
    assert_eq!(
        m.matrix[s_disp].load(Ordering::SeqCst),
        MATRIX_ACTIVE,
        "unrelated PD 5 stub must remain active"
    );
    // Exact re-bind of a live-looking slot already marked MATRIX_REVOKED fails closed with zero flash.
    let m_rev = KernelGateModel::new();
    assert_eq!(m_rev.bind_stub(1, 2, 1, 0x4000_1000).unwrap(), 1);
    m_rev.matrix[1].store(MATRIX_REVOKED, Ordering::SeqCst);
    let rev_writes = m_rev.active_writes.load(Ordering::Relaxed);
    assert_eq!(m_rev.bind_stub(1, 2, 1, 0x4000_1000), Err(caller::E_CLOSED));
    assert_eq!(m_rev.matrix[1].load(Ordering::SeqCst), MATRIX_REVOKED);
    assert_eq!(m_rev.active_writes.load(Ordering::Relaxed), rev_writes);

    // Fresh bind racing revoke_pd between STUB_CALLEE publish and CAS(0 -> 1): zero transient `1`.
    let m_fresh = KernelGateModel::new();
    let res = m_fresh.bind_slot(1, 2, 1, 0x4000_1000, |_| {
        m_fresh.end_incarnation_and_revoke(2);
    });
    assert_eq!(res, Err(caller::E_CLOSED));
    assert_eq!(m_fresh.matrix[1].load(Ordering::SeqCst), MATRIX_REVOKED);
    assert_eq!(m_fresh.active_writes.load(Ordering::Relaxed), 0);

    // Stale generation 1 bind is rejected without flashing `1`.
    assert_eq!(m.bind_stub(1, 2, 1, 0x4000_1000), Err(caller::E_CLOSED));
    assert_eq!(m.matrix[s_drive_v1].load(Ordering::SeqCst), MATRIX_REVOKED);
    assert_eq!(m.stub_builds.load(Ordering::Relaxed), 2);

    // Restarted PD 2 (generation 2) with identical entry reuses slot 1 without rebuilding stub code.
    let s_drive_v2 = m.bind_stub(1, 2, 2, 0x4000_1000).unwrap();
    assert_eq!(s_drive_v2, s_drive_v1);
    assert_eq!(m.matrix[s_drive_v2].load(Ordering::SeqCst), MATRIX_ACTIVE);
    assert_eq!(m.stub_builds.load(Ordering::Relaxed), 2);

    // Dead-slot reuse racing teardown right after `set_matrix(0)` catches `!live` before CAS(0 -> 1).
    m.end_incarnation_and_revoke(2);
    let reuse_writes = m.active_writes.load(Ordering::Relaxed);
    let res = m.bind_slot(1, 2, 3, 0x4000_1000, |_| {
        m.end_incarnation_and_revoke(2);
    });
    assert_eq!(res, Err(caller::E_CLOSED));
    assert_eq!(m.matrix[s_drive_v1].load(Ordering::SeqCst), MATRIX_REVOKED);
    assert_eq!(m.active_writes.load(Ordering::Relaxed), reuse_writes);

    // Different entry MUST allocate a fresh stub slot (stub machine code bakes ENTRY rel32).
    let s_drive_other = m.bind_stub(1, 2, 4, 0x4000_3000).unwrap();
    assert_eq!(s_drive_other, 3);
    assert_eq!(m.stub_builds.load(Ordering::Relaxed), 3);

    // 2. 2,000 service restarts reuse a single stub slot without hitting SLOTS (MAX_STUBS) E_FULL.
    let m_restart = KernelGateModel::new();
    let first = m_restart.bind_stub(1, 2, 1, 0x4000_1000).unwrap();
    assert_eq!(first, 1);
    for generation in 2..=2_001u32 {
        m_restart.end_incarnation_and_revoke(2);
        assert_eq!(m_restart.matrix[first].load(Ordering::SeqCst), MATRIX_REVOKED);
        let reused = m_restart
            .bind_stub(1, 2, generation, 0x4000_1000)
            .expect("dead-slot reuse must prevent E_FULL across 2,000 restarts");
        assert_eq!(reused, first);
        assert_eq!(m_restart.matrix[reused].load(Ordering::SeqCst), MATRIX_ACTIVE);
    }
    assert_eq!(m_restart.stubs.lock().unwrap().len(), 1);
    assert_eq!(m_restart.stub_builds.load(Ordering::Relaxed), 1);

    // 3. Concurrent Dekker race stress (2,000 rounds): fresh bind + dead-slot reuse vs revoke_pd.
    // After every round finishes, a dead incarnation's matrix entry MUST be MATRIX_REVOKED (2).
    for round in 0..2_000u32 {
        let model = Arc::new(KernelGateModel::new());
        let generation = if round & 1 == 0 {
            1
        } else {
            // Prime and kill gen 1 so odd rounds stress dead-slot reuse under concurrent revoke_pd.
            assert_eq!(model.bind_stub(1, 2, 1, 0x4000_1000).unwrap(), 1);
            model.end_incarnation_and_revoke(2);
            2
        };
        let m_bind = Arc::clone(&model);
        let m_revoke = Arc::clone(&model);
        let t_bind = std::thread::spawn(move || m_bind.bind_stub(1, 2, generation, 0x4000_1000));
        let t_revoke = std::thread::spawn(move || {
            if round & 2 == 0 {
                std::thread::yield_now();
            }
            m_revoke.end_incarnation_and_revoke(2);
        });
        let _ = t_bind.join().unwrap();
        t_revoke.join().unwrap();
        assert_eq!(
            model.matrix[1].load(Ordering::SeqCst),
            MATRIX_REVOKED,
            "Dekker race leaked live stub for dead incarnation on round {round}"
        );
    }
}

#[test]
fn gate_callee_and_kernel_revocation_source_invariants() {
    let _g = TEST_LOCK.lock().unwrap();

    // 1. Callee purity audit (no syscalls, locks, allocs, panics, or MMIO).
    let src = include_str!("../apps/sexdrive/src/gate_meta.rs");
    let start = src
        .find("pub extern \"C\" fn block_meta_entry(")
        .expect("block_meta_entry missing");
    let rest = &src[start..];
    let body_end = rest
        .find("\n}")
        .expect("block_meta_entry closing brace missing")
        + 2;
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

    // 2. Production wiring in SexDrive and SexFiles.
    let sexdrive_main = include_str!("../apps/sexdrive/src/main.rs");
    assert!(sexdrive_main.contains("mod gate_meta;"));
    assert!(sexdrive_main.contains("gate_meta::export();"));
    assert!(sexdrive_main.contains("publish_block_meta();"));

    let diskfs = include_str!("../servers/sexfiles/src/backends/diskfs.rs");
    assert!(diskfs.contains("crate::gate_meta::try_query(opcode)"));

    // 3. Kernel lock-free timer-IRQ-safe `revoke_pd` + 3-state CAS + dead-slot reuse audit.
    let kernel_gate = include_str!("../kernel/src/gate.rs");
    assert!(kernel_gate.contains("const MATRIX_UNSET: u8 = 0;"));
    assert!(kernel_gate.contains("const MATRIX_ACTIVE: u8 = 1;"));
    assert!(kernel_gate.contains("const MATRIX_REVOKED: u8 = 2;"));
    assert!(kernel_gate.contains("AtomicU8::from_ptr"));
    assert!(kernel_gate.contains(
        "compare_exchange(MATRIX_UNSET, MATRIX_ACTIVE, Ordering::SeqCst, Ordering::SeqCst)"
    ));
    assert!(kernel_gate.contains("set_matrix(matrix, i as u32 + 1, MATRIX_REVOKED)"));
    assert!(kernel_gate.contains(
        "!live(b.object, b.generation) && b.caller == caller.id && b.callee == callee.id && b.entry == entry"
    ));
    assert!(!kernel_gate.contains("write_volatile(0)"));
    assert!(!kernel_gate.contains("write_volatile(1)"));
    assert!(kernel_gate.contains("MATRIX_FRAME.store(st.matrix, Ordering::Release)"));
    assert!(kernel_gate.contains("STUB_CALLEE[id as usize - 1].store(callee.id, Ordering::Release)"));
    assert!(kernel_gate.contains("STUB_COUNT.store(st.stubs.len(), Ordering::Release)"));
    assert!(kernel_gate.contains("if !live(cap.object, cap.generation)"));

    let rev_start = kernel_gate
        .find("pub fn revoke_pd(")
        .expect("kernel gate::revoke_pd missing");
    let rev_rest = &kernel_gate[rev_start..];
    let rev_end = rev_rest.find("\n}").expect("revoke_pd closing brace missing") + 2;
    let rev_body = &rev_rest[..rev_end];
    assert!(rev_body.contains("fence(Ordering::SeqCst)"));
    assert!(
        !rev_body.contains("STATE"),
        "revoke_pd runs from timer IRQ and MUST NEVER lock STATE"
    );

    let ipc_syscall = include_str!("../kernel/src/ipc_v2/syscall.rs");
    let end_inc = ipc_syscall
        .find("OBJECTS.end_incarnation(pd);")
        .expect("end_incarnation missing");
    let rev_call = ipc_syscall
        .find("crate::gate::revoke_pd(pd);")
        .expect("revoke_pd call missing from teardown_pd");
    assert!(
        rev_call > end_inc && rev_call - end_inc < 80,
        "revoke_pd(pd) must immediately follow OBJECTS.end_incarnation(pd)"
    );
}
