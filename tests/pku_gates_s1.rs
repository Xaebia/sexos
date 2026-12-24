// SPDX-License-Identifier: GPL-3.0-only
//! Host Unit, Contention & Fault Tests for Kintsugi Sprint 1 — Seam 1:
//! Zero-Trap PKU Gates (`sexdisplay::EXPORT_DISPLAY_TEXT` + `sexfiles::EXPORT_FILES_PEEK`).

extern crate alloc;
extern crate self as sex_pdx;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;

#[path = "../crates/sex-pdx/src/app_catalog.rs"]
pub mod app_catalog;
#[path = "../crates/sex-pdx/src/text_encoding.rs"]
pub mod text_encoding;
#[path = "../crates/sex-pdx/src/text_batch.rs"]
pub mod text_batch;
#[path = "../servers/sexfiles/src/elastic_cache.rs"]
pub mod elastic_cache;

pub mod spindle_history {
    use core::sync::atomic::{AtomicBool, Ordering};
    pub static LIVE: AtomicBool = AtomicBool::new(true);
    pub fn live(_: u32) -> bool {
        LIVE.load(Ordering::Acquire)
    }
}

pub mod fs_service {
    use core::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};
    pub static MOCK_REGION_PTR: AtomicPtr<u8> = AtomicPtr::new(core::ptr::null_mut());
    pub static MOCK_REGION_LEN: AtomicUsize = AtomicUsize::new(0);
    pub fn peek_region_raw(index: usize) -> Option<(*mut u8, usize)> {
        if index != 0 {
            return None;
        }
        let ptr = MOCK_REGION_PTR.load(Ordering::Acquire);
        let len = MOCK_REGION_LEN.load(Ordering::Acquire);
        if ptr.is_null() || len == 0 {
            None
        } else {
            Some((ptr, len))
        }
    }
    pub mod ahead {
        use core::sync::atomic::{AtomicPtr, Ordering};
        pub static MOCK_CACHE: AtomicPtr<crate::page_cache::PageCache> =
            AtomicPtr::new(core::ptr::null_mut());
        pub fn peek_cache_ref() -> Option<&'static crate::page_cache::PageCache> {
            let p = MOCK_CACHE.load(Ordering::Acquire);
            if p.is_null() {
                None
            } else {
                Some(unsafe { &*p })
            }
        }
    }
}

pub mod endpoint {
    pub const E_RIGHTS: u64 = 0xFFFF_FFFF_FFFF_FFF1;
    pub const E_CLOSED: u64 = 0xFFFF_FFFF_FFFF_FFF3;
}

pub mod fs {
    pub const PATH_BYTES: usize = 1024;
    pub const REGION_BYTES: usize = 256 * 1024;
    pub const TETHER_HOST: &[u8] = b"/system/tether.host";
}

#[path = "../crates/sex-pdx/src/gate.rs"]
pub mod gate;

#[path = "../servers/sexdisplay/src/text_transaction.rs"]
mod text_transaction;
#[path = "../servers/sexdisplay/src/text_gate.rs"]
mod text_gate;
#[path = "../servers/silk-shell/src/linen_text_delivery.rs"]
mod linen_text_delivery;

#[path = "../servers/sexfiles/src/page_cache.rs"]
mod page_cache;
#[path = "../servers/sexfiles/src/gate_peek.rs"]
mod gate_peek;

use gate::{
    is_fatal, is_ok, needs_wake, GateCache, DENIED, E_BUSY, E_INVALID, E_MISS, OK, OK_WAKE,
    PEER_DIED, UNAVAILABLE,
};
use gate_peek::{is_public_peek_path, peek_in_region, PeekIndex, PEEK_MAX_BYTES};
use page_cache::{PageCache, PeekResult, BLOCK_SIZE};
use text_batch::{GatePacket, Request, CAPACITY, GATE_CHUNK_MAX, SEQ27_MASK};
use text_gate::{TextGateRing, CMD_RING_SLOTS, UTF8_RING_BYTES};

fn pattern_block(seed: u64) -> [u8; BLOCK_SIZE] {
    let mut b = [0u8; BLOCK_SIZE];
    for (i, v) in b.iter_mut().enumerate() {
        *v = ((seed as usize).wrapping_mul(37).wrapping_add(i)) as u8;
    }
    b
}

#[test]
fn gate_cache_transparent_unavailable_cooldown_and_peer_died_rebind() {
    // 1. UNAVAILABLE permanently caches None (never invokes binder again).
    let cache = GateCache::new(5, gate::EXPORT_DISPLAY_TEXT);
    let binds = AtomicUsize::new(0);
    for _ in 0..10 {
        let got = cache.get_or_bind_with(|_, _| {
            binds.fetch_add(1, Ordering::Relaxed);
            Err(UNAVAILABLE)
        });
        assert!(got.is_none());
        assert!(cache.is_unavailable());
    }
    assert_eq!(binds.load(Ordering::Relaxed), 1);

    // 2. E_CLOSED applies cooldown then retries; PEER_DIED invalidates bound stub.
    extern "C" fn ok_stub(a: u64, _: u64, _: u64, _: u64) -> u64 {
        if a == 0xDEAD { PEER_DIED } else { OK }
    }
    extern "C" fn denied_stub(_: u64, _: u64, _: u64, _: u64) -> u64 {
        DENIED
    }
    let cache2 = GateCache::new(5, gate::EXPORT_DISPLAY_TEXT);
    let binds2 = AtomicUsize::new(0);
    assert!(cache2
        .get_or_bind_with(|_, _| {
            binds2.fetch_add(1, Ordering::Relaxed);
            Err(endpoint::E_CLOSED)
        })
        .is_none());
    // Cooldown suppresses repeated bind syscalls for 16 calls.
    for _ in 0..16 {
        assert!(cache2
            .get_or_bind_with(|_, _| {
                binds2.fetch_add(1, Ordering::Relaxed);
                Ok(ok_stub)
            })
            .is_none());
    }
    assert_eq!(binds2.load(Ordering::Relaxed), 1);
    // After cooldown expires, bind succeeds and caches ok_stub.
    assert_eq!(cache2.call_with(|_, _| Ok(ok_stub), 1, 0, 0, 0), Some(OK));
    assert!(cache2.is_bound());
    assert!(is_ok(OK) && is_ok(OK_WAKE) && needs_wake(OK_WAKE) && !needs_wake(OK));
    // PEER_DIED invalidates cached stub.
    assert_eq!(cache2.call_with(|_, _| Ok(ok_stub), 0xDEAD, 0, 0, 0), Some(PEER_DIED));
    assert!(!cache2.is_bound());
    assert!(is_fatal(PEER_DIED) && is_fatal(DENIED));

    // DENIED also invalidates cached stub.
    let cache3 = GateCache::new(1, gate::EXPORT_FILES_PEEK);
    assert_eq!(cache3.call_with(|_, _| Ok(denied_stub), 0, 0, 0, 0), Some(DENIED));
    assert!(!cache3.is_bound());
}

#[test]
fn display_text_ring_wraparound_wake_edge_bounds_and_contention_e_busy() {
    let ring = TextGateRing::new();
    assert!(ring.is_empty());

    // 1. Invalid packet / length / offset bounds -> E_INVALID without enqueuing.
    assert_eq!(ring.push_raw(0, 0, 0, 0), E_INVALID);
    // sid = 0 invalid
    assert_eq!(
        ring.push_raw(1 | (0 << 8) | (1 << 32), 10, 0, 0),
        E_INVALID
    );
    // len > CAPACITY invalid
    assert_eq!(
        ring.push_raw(1 | (200 << 8) | (1 << 32), (CAPACITY + 1) as u64, 0, 0),
        E_INVALID
    );
    // unaligned offset (offset % 8 != 0) invalid for Data24
    let bad_data_a0 = 2 | (0 << 3) | (200 << 8) | (3 << 24) | (1 << 37);
    assert_eq!(ring.push_raw(bad_data_a0, 0, 0, 0), E_INVALID);
    assert!(ring.is_empty());

    // 2. Contention try-lock returns E_BUSY immediately (never spins!).
    ring.set_busy_for_test(true);
    let (a0, a1, a2, a3) = GatePacket::Begin {
        sid: 200,
        sequence: 1,
        len: 10,
        color: 0x00FF_FFFF,
    }
    .encode();
    assert_eq!(ring.push_raw(a0, a1, a2, a3), E_BUSY);
    ring.set_busy_for_test(false);
    assert!(ring.is_empty());

    // 3. Empty -> non-empty transition returns OK_WAKE ONCE per burst; subsequent pushes return OK.
    assert_eq!(ring.push_raw(a0, a1, a2, a3), OK_WAKE);
    let mut b24 = [b'A'; GATE_CHUNK_MAX];
    b24[9] = b'Z';
    let (d0, d1, d2, d3) = GatePacket::Data24 {
        sid: 200,
        seq_low27: 1,
        offset: 0,
        count: 10,
        bytes: b24,
    }
    .encode();
    assert_eq!(ring.push_raw(d0, d1, d2, d3), OK);
    let (c0, c1, c2, c3) = GatePacket::Commit {
        sid: 200,
        sequence: 1,
        hash: text_batch::hash(&b24[..10]),
    }
    .encode();
    assert_eq!(ring.push_raw(c0, c1, c2, c3), OK);
    assert_eq!(ring.stats.snapshot().wakes, 1);

    // Drain into Stage and verify empty again -> next burst returns OK_WAKE again!
    let mut utf8 = [0u8; GATE_CHUNK_MAX];
    let mut stage = text_transaction::Stage::EMPTY;
    let mut committed = None;
    while let Some(cmd) = ring.pop(&mut utf8) {
        match cmd.kind {
            text_gate::CMD_BEGIN => {
                let _ = stage.receive(
                    3,
                    3,
                    cmd.sid as u64,
                    Request::Begin {
                        sequence: cmd.seq,
                        len: cmd.len as usize,
                        color: cmd.extra as u32,
                    },
                );
            }
            text_gate::CMD_DATA24 => {
                let (_, _, seq, _, _, _, _) = stage.diagnostic();
                for pos in (0..cmd.len as usize).step_by(8) {
                    let c = (cmd.len as usize - pos).min(8);
                    let mut bytes = [0u8; 8];
                    bytes[..c].copy_from_slice(&utf8[pos..pos + c]);
                    let _ = stage.receive(
                        3,
                        3,
                        cmd.sid as u64,
                        Request::Chunk {
                            sequence: seq,
                            offset: cmd.aux as usize + pos,
                            count: c,
                            bytes,
                        },
                    );
                }
            }
            text_gate::CMD_COMMIT => {
                if let Some((n, _, bytes)) = stage.receive(
                    3,
                    3,
                    cmd.sid as u64,
                    Request::Commit {
                        sequence: cmd.seq,
                        hash: cmd.extra,
                    },
                ) {
                    committed = Some(bytes[..n].to_vec());
                }
            }
            _ => unreachable!(),
        }
    }
    assert_eq!(committed.as_deref(), Some(&b24[..10]));
    assert!(ring.is_empty());

    // 4. Wraparound across multiple CMD_RING_SLOTS and UTF8_RING_BYTES (16 KiB) capacities.
    for round in 0..4u32 {
        let seq = round + 2;
        let payload: Vec<u8> = (0..4096)
            .map(|i| b'a' + ((i + round as usize) % 26) as u8)
            .collect();
        let (ba0, ba1, ba2, ba3) = GatePacket::Begin {
            sid: 200,
            sequence: seq,
            len: payload.len(),
            color: 0x00EE_EEFF,
        }
        .encode();
        assert_eq!(ring.push_raw(ba0, ba1, ba2, ba3), OK_WAKE);
        for off in (0..payload.len()).step_by(GATE_CHUNK_MAX) {
            let chunk = (payload.len() - off).min(GATE_CHUNK_MAX);
            let mut buf = [0u8; GATE_CHUNK_MAX];
            buf[..chunk].copy_from_slice(&payload[off..off + chunk]);
            let (pa0, pa1, pa2, pa3) = GatePacket::Data24 {
                sid: 200,
                seq_low27: seq & SEQ27_MASK,
                offset: off,
                count: chunk,
                bytes: buf,
            }
            .encode();
            assert_eq!(ring.push_raw(pa0, pa1, pa2, pa3), OK);
        }
        let (ca0, ca1, ca2, ca3) = GatePacket::Commit {
            sid: 200,
            sequence: seq,
            hash: text_batch::hash(&payload),
        }
        .encode();
        assert_eq!(ring.push_raw(ca0, ca1, ca2, ca3), OK);

        // Drain and verify full UTF-8 payload across wraparound.
        stage.reset();
        let mut got = None;
        while let Some(cmd) = ring.pop(&mut utf8) {
            match cmd.kind {
                text_gate::CMD_BEGIN => {
                    let _ = stage.receive(
                        3,
                        3,
                        200,
                        Request::Begin {
                            sequence: cmd.seq,
                            len: cmd.len as usize,
                            color: cmd.extra as u32,
                        },
                    );
                }
                text_gate::CMD_DATA24 => {
                    let (_, _, seq_now, _, _, _, _) = stage.diagnostic();
                    for pos in (0..cmd.len as usize).step_by(8) {
                        let c = (cmd.len as usize - pos).min(8);
                        let mut bytes = [0u8; 8];
                        bytes[..c].copy_from_slice(&utf8[pos..pos + c]);
                        let _ = stage.receive(
                            3,
                            3,
                            200,
                            Request::Chunk {
                                sequence: seq_now,
                                offset: cmd.aux as usize + pos,
                                count: c,
                                bytes,
                            },
                        );
                    }
                }
                text_gate::CMD_COMMIT => {
                    if let Some((n, _, bytes)) = stage.receive(
                        3,
                        3,
                        200,
                        Request::Commit {
                            sequence: cmd.seq,
                            hash: cmd.extra,
                        },
                    ) {
                        got = Some(bytes[..n].to_vec());
                    }
                }
                _ => unreachable!(),
            }
        }
        assert_eq!(got.as_deref(), Some(payload.as_slice()));
    }

    // 5. Full ring returns E_BUSY (both cmd-slot full and byte-ring full).
    let (fa0, fa1, fa2, fa3) = GatePacket::LegacyClear { sid: 200 }.encode();
    assert_eq!(ring.push_raw(fa0, fa1, fa2, fa3), OK_WAKE);
    for _ in 1..CMD_RING_SLOTS {
        assert_eq!(ring.push_raw(fa0, fa1, fa2, fa3), OK);
    }
    assert_eq!(ring.push_raw(fa0, fa1, fa2, fa3), E_BUSY);
    while ring.pop(&mut utf8).is_some() {}

    // Fill 16 KiB UTF-8 byte ring and verify E_BUSY when byte budget runs out.
    let full_chunk = [b'X'; GATE_CHUNK_MAX];
    let (da0, da1, da2, da3) = GatePacket::LegacyDraw24 {
        sid: 200,
        offset: 0,
        count: GATE_CHUNK_MAX,
        color: 0xFFFFFF,
        bytes: full_chunk,
    }
    .encode();
    let max_byte_pushes = UTF8_RING_BYTES / GATE_CHUNK_MAX; // 682, > CMD_RING_SLOTS (512)
    assert_eq!(ring.push_raw(da0, da1, da2, da3), OK_WAKE);
    for _ in 1..CMD_RING_SLOTS.min(max_byte_pushes) {
        assert_eq!(ring.push_raw(da0, da1, da2, da3), OK);
    }
    assert_eq!(ring.push_raw(da0, da1, da2, da3), E_BUSY);
}

#[test]
fn outbox_partial_gate_e_busy_fallback_recovers_cleanly_via_ipc() {
    use linen_text_delivery::{Admission, GateTransport, Metadata, Outbox, Receipt};
    use std::cell::RefCell;

    thread_local! {
        static CALLS: RefCell<(usize, usize)> = RefCell::new((0, 0));
    }
    // Fail on the 3rd gate call (mid-batch E_BUSY after Begin + Data24!).
    fn push_fail_mid(_a0: u64, _a1: u64, _a2: u64, _a3: u64) -> Option<u64> {
        CALLS.with(|c| {
            let mut s = c.borrow_mut();
            s.0 += 1;
            if s.0 == 3 {
                Some(E_BUSY)
            } else if s.0 == 1 {
                Some(OK_WAKE)
            } else {
                Some(OK)
            }
        })
    }
    fn wake() {
        CALLS.with(|c| c.borrow_mut().1 += 1);
    }

    CALLS.with(|c| *c.borrow_mut() = (0, 0));
    let mut o = Outbox::atomic(200);
    o.attach_gate(GateTransport {
        push: push_fail_mid,
        wake,
    });
    let payload = b"0123456789abcdef0123456789abcdef0123456789abcdef"; // 48 bytes -> Begin + 2x Data24 + Commit
    let meta = Metadata {
        count: 1,
        first: 0,
        rows: 1,
        selected: 42,
    };
    assert!(o.queue(payload, 0xABCDEF, meta));

    let mut stage = text_transaction::Stage::EMPTY;
    // Simulate partial gate messages that landed before the 3rd call returned E_BUSY.
    let _ = stage.receive(
        3,
        3,
        200,
        Request::Begin {
            sequence: 1,
            len: payload.len(),
            color: 0xFFAB_CDEF,
        },
    );

    // Outbox falls back cleanly to 8-byte IPC with an incremented sequence (seq=2),
    // cleanly superseding the partial seq=1 gate transaction in Stage!
    let mut saw_seq2 = false;
    for _ in 0..16 {
        o.poll(4, |op| {
            let req = Request::decode(op.opcode, op.packed, op.control).unwrap();
            if let Request::Begin { sequence, .. } = req {
                assert_eq!(sequence, 2, "mid-batch fallback must advance sequence");
                saw_seq2 = true;
            }
            let _ = stage.receive(3, 3, op.surface, req);
            Admission::Accepted
        });
    }
    assert!(saw_seq2);
    assert!(stage.needs_publication());
    assert!(stage.release_after_publication());
    let mut receipt: Option<Receipt> = None;
    stage.poll_reply(|_, v| {
        receipt = o.receive(1, v);
        0
    });
    assert_eq!(
        receipt,
        Some(Receipt {
            metadata: meta,
            bytes: payload.len(),
        })
    );
    assert_eq!(o.gate_stats().fallbacks, 1);
}

#[test]
fn files_peek_security_custody_bounds_and_seqlock_fault_cases() {
    let index = PeekIndex::new();
    let cache = PageCache::try_new(8).expect("cache");
    let block_data = pattern_block(500);
    cache.insert(500, &block_data, false);

    // 1. Public allowlist strictly fails closed on private/restricted/traversal paths.
    assert!(is_public_peek_path(b"/system/tether.host"));
    assert!(is_public_peek_path(b"/system/fonts/mono.ttf"));
    assert!(is_public_peek_path(b"/bin/spindle"));
    for forbidden in [
        &b"/home/secret.txt"[..],
        b"/data/loom/private.db",
        b"/recordings/cap.raw",
        b"/media/usb/key.pem",
        b"/system/app-permissions.cfg",
        b"/system/passwords.bin",
        b"/system/tether.host/../passwords.bin",
        b"/system/.versions/tether.host",
        b"@/system/tether.host",
        b"relative/path",
        b"/bin/",
        b"/system/fonts/",
        b"/bin/foo\0bar",
    ] {
        assert!(
            !is_public_peek_path(forbidden),
            "must fail closed for {:?}",
            String::from_utf8_lossy(forbidden)
        );
    }

    // Recording a non-public path is silently ignored (fail closed).
    index.record(b"/home/secret.txt", 0, 500, 1024);
    assert_eq!(index.lookup_seqlock(b"/home/secret.txt", 0), None);

    // Record verified public path.
    index.record(b"/system/tether.host", 0, 500, 128);

    let mut region = vec![0u8; fs::PATH_BYTES + PEEK_MAX_BYTES];
    let path = b"/system/tether.host";
    region[..path.len()].copy_from_slice(path);

    // 2. Out-of-bounds / invalid arguments -> E_INVALID.
    assert_eq!(
        peek_in_region(&index, &cache, &mut region, 0, 0, 32, 0, true),
        E_INVALID
    );
    assert_eq!(
        peek_in_region(&index, &cache, &mut region, path.len(), 0, 0, 0, true),
        E_INVALID
    );
    assert_eq!(
        peek_in_region(
            &index,
            &cache,
            &mut region,
            path.len(),
            0,
            PEEK_MAX_BYTES + 1,
            0,
            true
        ),
        E_INVALID
    );
    assert_eq!(
        peek_in_region(&index, &cache, &mut region, path.len(), 0, 32, 1, true),
        E_INVALID
    );
    assert_eq!(
        peek_in_region(
            &index,
            &cache,
            &mut region[..fs::PATH_BYTES + 16],
            path.len(),
            0,
            32,
            0,
            true
        ),
        E_INVALID
    );

    // 3. Unauthorized / unprivileged caller -> E_MISS (never reads bytes!).
    region[fs::PATH_BYTES..fs::PATH_BYTES + 32].fill(0xAA);
    assert_eq!(
        peek_in_region(&index, &cache, &mut region, path.len(), 0, 32, 0, false),
        E_MISS
    );
    assert!(region[fs::PATH_BYTES..fs::PATH_BYTES + 32]
        .iter()
        .all(|&b| b == 0xAA));

    // 4. Non-public path in caller region -> E_MISS.
    let priv_path = b"/system/app-permissions.cfg";
    region[..priv_path.len()].copy_from_slice(priv_path);
    assert_eq!(
        peek_in_region(&index, &cache, &mut region, priv_path.len(), 0, 32, 0, true),
        E_MISS
    );

    // 5. Verified public cache hit -> OK + exact bytes copied into caller region!
    region[..path.len()].copy_from_slice(path);
    assert_eq!(
        peek_in_region(&index, &cache, &mut region, path.len(), 16, 48, 0, true),
        OK
    );
    assert_eq!(
        &region[fs::PATH_BYTES..fs::PATH_BYTES + 48],
        &block_data[16..64]
    );

    // 6. Past EOF -> E_MISS (normal IPC returns short read/EOF).
    assert_eq!(
        peek_in_region(&index, &cache, &mut region, path.len(), 100, 48, 0, true),
        E_MISS
    );

    // 7. Concurrent writer odd generation in PeekIndex or PageCache -> E_MISS!
    let idx_gen = index.seqlock_generation();
    index.set_seqlock_for_test(idx_gen | 1);
    assert_eq!(
        peek_in_region(&index, &cache, &mut region, path.len(), 0, 32, 0, true),
        E_MISS
    );
    index.set_seqlock_for_test(idx_gen);

    let cache_gen = cache.seqlock_generation();
    cache.set_seqlock_for_test(cache_gen | 1);
    assert_eq!(
        peek_in_region(&index, &cache, &mut region, path.len(), 0, 32, 0, true),
        E_MISS
    );
    cache.set_seqlock_for_test(cache_gen);

    // 8. Mid-copy torn-read injection in PeekIndex and PageCache -> E_MISS + zeroed out!
    let torn_lookup = index.lookup_seqlock_observed(path, 0, || {
        index.set_seqlock_for_test(idx_gen + 2);
    });
    assert_eq!(torn_lookup, None);

    let mut out = [0xFFu8; 64];
    let torn_cache = cache.peek_seqlock_observed(500, 0, &mut out, || {
        cache.set_seqlock_for_test(cache_gen + 2);
    });
    assert_eq!(torn_cache, PeekResult::Miss);
    assert!(out.iter().all(|&b| b == 0));

    // 9. Invalidation removes entry coherently -> E_MISS.
    index.invalidate_path(path);
    assert_eq!(
        peek_in_region(&index, &cache, &mut region, path.len(), 0, 32, 0, true),
        E_MISS
    );
}

#[test]
fn concurrent_seqlock_peek_never_observes_torn_block() {
    let index = Arc::new(PeekIndex::new());
    let done = Arc::new(AtomicBool::new(false));
    let reader_hits = Arc::new(AtomicUsize::new(0));
    let cache = PageCache::try_new(16).expect("cache");
    let b1 = pattern_block(100);
    cache.insert(100, &b1, false);
    index.record(b"/system/tether.host", 0, 100, 4096);

    let idx_r = Arc::clone(&index);
    let done_r = Arc::clone(&done);
    let hits_r = Arc::clone(&reader_hits);
    let reader = thread::spawn(move || {
        let mut misses = 0usize;
        while !done_r.load(Ordering::Relaxed) {
            match idx_r.lookup_seqlock(b"/system/tether.host", 0) {
                Some((blk, sz)) => {
                    assert!(
                        (blk == 100 && sz == 4096) || (blk == 200 && sz == 2048),
                        "observed torn pair blk={blk} sz={sz}"
                    );
                    hits_r.fetch_add(1, Ordering::Relaxed);
                }
                None => misses += 1,
            }
        }
        misses
    });

    for round in 0..2000u64 {
        if round % 2 == 0 {
            index.record(b"/system/tether.host", 0, 200, 2048);
        } else {
            index.record(b"/system/tether.host", 0, 100, 4096);
        }
    }
    while reader_hits.load(Ordering::Relaxed) == 0 {
        thread::yield_now();
    }
    done.store(true, Ordering::Release);
    let _misses = reader.join().unwrap();
    assert!(reader_hits.load(Ordering::Relaxed) > 0);
}

#[test]
fn concurrent_text_gate_ring_contention_returns_e_busy_without_spinning_and_preserves_utf8() {
    let ring = Arc::new(TextGateRing::new());
    let stop = Arc::new(AtomicBool::new(false));

    let r1 = Arc::clone(&ring);
    let s1 = Arc::clone(&stop);
    let producer1 = thread::spawn(move || {
        let mut ok_count = 0usize;
        let mut busy_count = 0usize;
        for iter in 0..10_000u32 {
            let (a0, a1, a2, a3) = GatePacket::Begin {
                sid: 200,
                sequence: iter + 1,
                len: 12,
                color: 0x00FF_FFFF,
            }
            .encode();
            let st = r1.push_raw(a0, a1, a2, a3);
            assert!(st == OK || st == OK_WAKE || st == E_BUSY);
            if is_ok(st) {
                ok_count += 1;
            } else {
                busy_count += 1;
                thread::yield_now();
            }
            if ok_count >= 16 && busy_count > 0 {
                break;
            }
        }
        s1.store(true, Ordering::Release);
        ok_count
    });

    let r2 = Arc::clone(&ring);
    let s2 = Arc::clone(&stop);
    let producer2 = thread::spawn(move || {
        let mut calls = 0usize;
        while !s2.load(Ordering::Acquire) {
            let (a0, a1, a2, a3) = GatePacket::LegacyClear { sid: 200 }.encode();
            let st = r2.push_raw(a0, a1, a2, a3);
            assert!(st == OK || st == OK_WAKE || st == E_BUSY);
            calls += 1;
            thread::yield_now();
        }
        calls
    });

    let mut drained = 0usize;
    let mut utf8 = [0u8; GATE_CHUNK_MAX];
    while !stop.load(Ordering::Acquire) || !ring.is_empty() {
        while let Some(cmd) = ring.pop(&mut utf8) {
            assert_eq!(cmd.sid, 200);
            drained += 1;
        }
        thread::yield_now();
    }
    let ok1 = producer1.join().unwrap();
    let _ = producer2.join().unwrap();
    assert!(ok1 > 0);
    assert!(drained >= ok1);

    // Regression tests for entry_for_spindle::<IDX> and AtomicU64 liveness mask (no syscalls!).
    gate_peek::set_spindle_live_mask(0);
    gate_peek::invalidate_all();
    assert_eq!(gate_peek::entry_for_spindle::<0>(1u64 << 40, 0, 16, 0), E_INVALID);
    assert_eq!(gate_peek::entry_for_spindle::<0>(10, 0, 16, 99), E_INVALID);
    // Default SPINDLE_LIVE_MASK = 0 -> fail closed even if valid args.
    assert_eq!(gate_peek::entry_for_spindle::<0>(10, 0, 16, 0), E_MISS);
    assert_eq!(gate_peek::entry_for_spindle::<1>(10, 0, 16, 0), E_MISS);
    // Grant live bit ONLY to idx 0 -> idx 0 hits warm cache, idx 1 stays denied.
    let cache = Box::leak(Box::new(PageCache::try_new(8).expect("cache")));
    let blk = pattern_block(777);
    cache.insert(777, &blk, false);
    gate_peek::record(b"/system/tether.host", 0, 777, 1024);
    let mut region = vec![0u8; fs::REGION_BYTES];
    let p = b"/system/tether.host";
    region[..p.len()].copy_from_slice(p);
    fs_service::MOCK_REGION_PTR.store(region.as_mut_ptr(), Ordering::Release);
    fs_service::MOCK_REGION_LEN.store(region.len(), Ordering::Release);
    fs_service::ahead::MOCK_CACHE.store(cache as *mut PageCache, Ordering::Release);
    gate_peek::set_spindle_live(0, true);
    assert_eq!(gate_peek::entry_for_spindle::<1>(p.len() as u64, 0, 32, 0), E_MISS);
    assert_eq!(gate_peek::entry_for_spindle::<0>(p.len() as u64, 16, 32, 0), OK);
    assert_eq!(&region[fs::PATH_BYTES..fs::PATH_BYTES + 32], &blk[16..48]);
    // Rollback/global invalidation clears PEEK_INDEX -> E_MISS.
    gate_peek::invalidate_all();
    assert_eq!(gate_peek::entry_for_spindle::<0>(p.len() as u64, 16, 32, 0), E_MISS);
    gate_peek::set_spindle_live_mask(0);
    fs_service::MOCK_REGION_PTR.store(core::ptr::null_mut(), Ordering::Release);
    fs_service::ahead::MOCK_CACHE.store(core::ptr::null_mut(), Ordering::Release);
}

#[test]
fn gate_cache_granted_slot_binds_via_op_bind_and_clears_on_invalidate() {
    extern "C" fn stub(a: u64, _: u64, _: u64, _: u64) -> u64 {
        if a == 99 { PEER_DIED } else { OK }
    }
    let cache = GateCache::new_granted();
    assert_eq!(cache.granted_slot(), 0);
    assert_eq!(cache.call_granted(1, 0, 0, 0), None);
    cache.set_granted_slot(7);
    assert_eq!(cache.granted_slot(), 7);
    let binds = AtomicUsize::new(0);
    let res = cache.call_with(|_, _| {
        binds.fetch_add(1, Ordering::Relaxed);
        Ok(stub)
    }, 1, 0, 0, 0);
    assert_eq!(res, Some(OK));
    assert!(cache.is_bound());
    assert_eq!(binds.load(Ordering::Relaxed), 1);
    // PEER_DIED clears both bound fn_ptr AND granted_slot so caller re-requests fresh grant.
    assert_eq!(cache.call_with(|_, _| Ok(stub), 99, 0, 0, 0), Some(PEER_DIED));
    assert!(!cache.is_bound());
    assert_eq!(cache.granted_slot(), 0);
}

#[test]
fn dekker_lost_wake_ordering_and_legacy_clear_fifo() {
    // 1. Consumer sets consumer_sleeping=true BEFORE push -> push MUST return OK_WAKE even if ring already had items.
    let ring = TextGateRing::new();
    let (ca, cb, cc, cd) = GatePacket::LegacyClear { sid: 200 }.encode();
    let (da, db, dc, dd) = GatePacket::LegacyDraw24 {
        sid: 200,
        offset: 0,
        count: 5,
        color: 0x00FF_FFFF,
        bytes: {
            let mut b = [0u8; GATE_CHUNK_MAX];
            b[..5].copy_from_slice(b"HELLO");
            b
        },
    }
    .encode();
    assert_eq!(ring.push_raw(ca, cb, cc, cd), OK_WAKE);
    ring.set_sleeping_for_test(true);
    assert_eq!(ring.push_raw(da, db, dc, dd), OK_WAKE);
    assert!(ring.begin_sleep_check(), "must detect queued work and abort sleep");

    // 2. Pop strictly in FIFO order: LegacyClear before LegacyDraw24.
    let mut utf8 = [0u8; GATE_CHUNK_MAX];
    let first = ring.pop(&mut utf8).expect("LegacyClear");
    assert_eq!(first.kind, text_gate::CMD_LEGACY_CLEAR);
    assert_eq!(first.sid, 200);
    let second = ring.pop(&mut utf8).expect("LegacyDraw24");
    assert_eq!(second.kind, text_gate::CMD_LEGACY_DRAW24);
    assert_eq!(second.len, 5);
    assert_eq!(&utf8[..5], b"HELLO");
    assert!(!ring.begin_sleep_check(), "empty ring permits sleep");
    ring.end_sleep();

    // 3. Multi-threaded Dekker handshake: producer + consumer with wake event, zero lost wakes.
    use std::sync::{Condvar, Mutex};
    let pair = Arc::new((Mutex::new(false), Condvar::new()));
    let ring2 = Arc::new(TextGateRing::new());
    let total = 2000usize;

    let p_ring = Arc::clone(&ring2);
    let p_pair = Arc::clone(&pair);
    let producer = thread::spawn(move || {
        for i in 0..total {
            loop {
                let (a0, a1, a2, a3) = GatePacket::LegacyClear { sid: ((i % 200) + 1) as u16 }.encode();
                let st = p_ring.push_raw(a0, a1, a2, a3);
                if is_ok(st) {
                    if needs_wake(st) {
                        let (lock, cvar) = &*p_pair;
                        let mut woken = lock.lock().unwrap();
                        *woken = true;
                        cvar.notify_one();
                    }
                    break;
                }
                thread::yield_now();
            }
        }
    });

    let mut consumed = 0usize;
    let mut buf = [0u8; GATE_CHUNK_MAX];
    while consumed < total {
        while ring2.pop(&mut buf).is_some() {
            consumed += 1;
        }
        if consumed >= total {
            break;
        }
        if ring2.begin_sleep_check() {
            continue;
        }
        let (lock, cvar) = &*pair;
        let mut woken = lock.lock().unwrap();
        while !*woken && ring2.is_empty() {
            let (g, _) = cvar.wait_timeout(woken, std::time::Duration::from_millis(50)).unwrap();
            woken = g;
        }
        *woken = false;
        ring2.end_sleep();
    }
    producer.join().unwrap();
    assert_eq!(consumed, total);
}

#[test]
fn outbox_reply_retry_timeout_switches_via_ipc_true() {
    use linen_text_delivery::{Admission, GateTransport, Metadata, Outbox, Poll};
    use std::cell::Cell;

    thread_local! {
        static GATE_CALLS: Cell<usize> = Cell::new(0);
    }
    fn gate_ok(_: u64, _: u64, _: u64, _: u64) -> Option<u64> {
        GATE_CALLS.with(|c| c.set(c.get() + 1));
        Some(OK_WAKE)
    }
    fn wake_noop() {}

    GATE_CALLS.with(|c| c.set(0));
    let mut outbox = Outbox::atomic(200);
    outbox.attach_gate(GateTransport {
        push: gate_ok,
        wake: wake_noop,
    });
    assert!(outbox.queue(
        b"hello dekker",
        0x00FF_FFFF,
        Metadata {
            count: 1,
            first: 0,
            rows: 1,
            selected: 0,
        }
    ));

    // Initial poll uses gate and waits for Commit reply (`b.awaiting = true`).
    assert!(matches!(outbox.poll(4, |_| Admission::Accepted), Poll::Pending));
    let initial_gate_calls = GATE_CALLS.with(|c| c.get());
    assert!(initial_gate_calls > 0);

    // Exhaust REPLY_RETRY polls without a reply from Display -> must set `via_ipc = true`
    // and resend via IPC rather than looping back into `try_gate_batch`.
    let mut ipc_ops = 0usize;
    for _ in 0..4100 {
        let _ = outbox.poll(4, |_| {
            ipc_ops += 1;
            Admission::Accepted
        });
        if ipc_ops > 0 {
            break;
        }
    }
    assert!(ipc_ops > 0, "REPLY_RETRY timeout must resend via IPC");
    assert_eq!(
        GATE_CALLS.with(|c| c.get()),
        initial_gate_calls,
        "after REPLY_RETRY timeout via_ipc=true must bypass gate"
    );
}
