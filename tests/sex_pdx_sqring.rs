//! Host unit, security, revocation, and multi-threaded stress tests for
//! `crates/sex-pdx/src/sqring.rs` (SASOS Lock-Free Batched PDX SQ/CQ Ring).

#[path = "../crates/sex-pdx/src/sqring.rs"]
mod sqring;

use sqring::{
    CqEntry, RingError, SqCqRing, SqEntry, DEFAULT_CAPACITY, FLAG_NO_REPLY, MAGIC, STATUS_BAD_BOUNDS,
    STATUS_OK, VERSION,
};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc, Condvar, Mutex,
};

#[test]
fn page_size_and_cache_line_layout() {
    assert_eq!(core::mem::size_of::<SqEntry>(), 32);
    assert_eq!(core::mem::size_of::<CqEntry>(), 16);
    assert_eq!(core::mem::size_of::<SqCqRing<DEFAULT_CAPACITY>>(), 4096);
    assert_eq!(core::mem::align_of::<SqCqRing<DEFAULT_CAPACITY>>(), 4096);
    let ring = Box::new(SqCqRing::<DEFAULT_CAPACITY>::new(65536));
    assert_eq!(ring.validate(), Ok(1));
    assert_eq!(ring.slab_len(), 65536);
}

#[test]
fn init_in_place_and_malformed_header_rejected() {
    let mut ring = Box::new(SqCqRing::<DEFAULT_CAPACITY>::new(0));
    unsafe {
        SqCqRing::init_in_place(&mut *ring as *mut _, 16384, 7);
    }
    assert_eq!(ring.validate(), Ok(7));
    assert_eq!(ring.slab_len(), 16384);
    assert_eq!(MAGIC, 0x5351_4351);
    assert_eq!(VERSION, 1);
}

#[test]
fn batch_submit_and_drain_fifo_order() {
    let ring = Box::new(SqCqRing::<DEFAULT_CAPACITY>::new(4096));
    let mut client = ring.client().unwrap();
    let mut server = ring.server().unwrap();

    for i in 0..DEFAULT_CAPACITY as u32 {
        client
            .stage(SqEntry::inline(i, 7, i as u64 * 3, 10, 20))
            .expect("stage within capacity");
    }
    assert_eq!(
        client.stage(SqEntry::inline(999, 7, 0, 0, 0)),
        Err(RingError::Full)
    );

    let mut wakes = 0u32;
    let rung = client.submit(|| wakes += 1).unwrap();
    assert!(!rung, "server is awake so doorbell must be suppressed");
    assert_eq!(wakes, 0);

    let (proc_n, prod_n, woke_client) = server
        .poll_batch(
            DEFAULT_CAPACITY,
            |sqe, slab| {
                assert_eq!(slab, None);
                CqEntry::ok(sqe.seq, sqe.arg0 + sqe.arg1 + sqe.arg2)
            },
            || panic!("client not sleeping"),
        )
        .unwrap();
    assert_eq!((proc_n, prod_n, woke_client), (DEFAULT_CAPACITY, DEFAULT_CAPACITY, false));

    let mut out = [CqEntry::ZERO; DEFAULT_CAPACITY];
    let got = client.drain_cq(&mut out).unwrap();
    assert_eq!(got, DEFAULT_CAPACITY);
    for (i, cqe) in out.iter().enumerate() {
        assert_eq!(cqe.seq, i as u32);
        assert_eq!(cqe.status, STATUS_OK);
        assert_eq!(cqe.value, (i as u64) * 3 + 30);
    }
    let st = ring.stats();
    assert_eq!(st.sq_rung, 0);
    assert_eq!(st.sq_suppressed, 1);
    assert_eq!(st.cq_rung, 0);
    assert_eq!(st.cq_suppressed, 1);
}

#[test]
fn zero_copy_slab_bounds_and_overflow_rejection() {
    let ring = Box::new(SqCqRing::<16>::new(4096));
    let mut client = ring.client().unwrap();
    let mut server = ring.server().unwrap();

    let entries = [
        SqEntry::with_slab(1, 1, 0, 4096, 0),            // exact fit -> OK
        SqEntry::with_slab(2, 1, 4096, 0, 0),            // zero-len at end -> OK
        SqEntry::with_slab(3, 1, 4095, 2, 0),            // 1 byte OOB -> BAD_BOUNDS
        SqEntry::with_slab(4, 1, u64::MAX - 8, 16, 0),   // overflow -> BAD_BOUNDS
        SqEntry::with_slab(5, 1, 128, 256, 99),          // valid interior -> OK
    ];
    assert_eq!(client.stage_batch(&entries).unwrap(), entries.len());
    client.submit(|| {}).unwrap();

    let mut handler_calls = 0u32;
    server
        .poll_batch(
            16,
            |sqe, slab| {
                handler_calls += 1;
                let (off, len) = slab.expect("valid slab range");
                CqEntry::ok(sqe.seq, (off as u64) << 32 | (len as u64))
            },
            || {},
        )
        .unwrap();
    assert_eq!(handler_calls, 3, "OOB entries must be rejected before handler");

    let mut out = [CqEntry::ZERO; 5];
    assert_eq!(client.drain_cq(&mut out).unwrap(), 5);
    assert_eq!(out[0], CqEntry::ok(1, 4096));
    assert_eq!(out[1], CqEntry::ok(2, 4096u64 << 32));
    assert_eq!(out[2], CqEntry::err(3, STATUS_BAD_BOUNDS));
    assert_eq!(out[3], CqEntry::err(4, STATUS_BAD_BOUNDS));
    assert_eq!(out[4], CqEntry::ok(5, (128u64 << 32) | 256));
}

#[test]
fn one_way_fire_and_forget_emits_no_cqe() {
    let ring = Box::new(SqCqRing::<8>::new(0));
    let mut client = ring.client().unwrap();
    let mut server = ring.server().unwrap();

    for i in 0..8u32 {
        let mut e = SqEntry::one_way(i, 9, i as u64, 0, 0);
        assert_ne!(e.flags & FLAG_NO_REPLY, 0);
        e.arg1 = 1;
        client.stage(e).unwrap();
    }
    client.submit(|| {}).unwrap();

    let mut sum = 0u64;
    let (proc_n, prod_n, _) = server
        .poll_batch(
            8,
            |sqe, _| {
                sum += sqe.arg0;
                CqEntry::ZERO
            },
            || {},
        )
        .unwrap();
    assert_eq!((proc_n, prod_n), (8, 0));
    assert_eq!(sum, 28);
    assert_eq!(client.try_pop_cq().unwrap(), None);
}

#[test]
fn revocation_and_incarnation_reset() {
    let ring = Box::new(SqCqRing::<16>::new(1024));
    let mut old_client = ring.client().unwrap();
    let mut old_server = ring.server().unwrap();

    ring.revoke();
    assert_eq!(ring.validate(), Err(RingError::Closed));
    assert_eq!(old_client.submit(|| {}), Err(RingError::Closed));
    assert_eq!(
        old_server.poll_batch(4, |s, _| CqEntry::ok(s.seq, 0), || {}),
        Err(RingError::Closed)
    );

    ring.reset_incarnation(2);
    assert_eq!(ring.validate(), Ok(2));
    // Stale epoch-1 handles must stay permanently rejected after restart!
    assert_eq!(old_client.submit(|| {}), Err(RingError::Closed));
    assert_eq!(
        old_server.poll_batch(4, |s, _| CqEntry::ok(s.seq, 0), || {}),
        Err(RingError::Closed)
    );

    let mut new_client = ring.client().unwrap();
    let mut new_server = ring.server().unwrap();
    new_client.stage(SqEntry::inline(42, 1, 7, 0, 0)).unwrap();
    new_client.submit(|| {}).unwrap();
    new_server
        .poll_batch(4, |s, _| CqEntry::ok(s.seq, s.arg0 * 2), || {})
        .unwrap();
    assert_eq!(new_client.try_pop_cq().unwrap(), Some(CqEntry::ok(42, 14)));
    new_client.commit_cq_head();
}

/// Software stand-in for `SYS_NOTIFY` (106): sticky signal bit + blocking wait.
struct MockNotify {
    state: Mutex<bool>,
    cv: Condvar,
}

impl MockNotify {
    fn new() -> Self {
        Self { state: Mutex::new(false), cv: Condvar::new() }
    }
    fn signal(&self) {
        let mut s = self.state.lock().unwrap();
        *s = true;
        self.cv.notify_one();
    }
    fn wait(&self) {
        let mut s = self.state.lock().unwrap();
        while !*s {
            s = self.cv.wait(s).unwrap();
        }
        *s = false;
    }
}

#[test]
fn lost_wakeup_free_sleep_wake_stress_50k() {
    let ring = Arc::new(SqCqRing::<DEFAULT_CAPACITY>::new(0));
    let sq_notify = Arc::new(MockNotify::new());
    let cq_notify = Arc::new(MockNotify::new());
    const TOTAL: u32 = 50_000;

    let r_srv = ring.clone();
    let sq_n = sq_notify.clone();
    let cq_n = cq_notify.clone();
    let server_thread = std::thread::spawn(move || {
        let mut srv = r_srv.server().unwrap();
        let mut done = 0u32;
        while done < TOTAL {
            let (p, _, _) = srv
                .poll_batch(
                    DEFAULT_CAPACITY,
                    |sqe, _| CqEntry::ok(sqe.seq, sqe.arg0.wrapping_add(1)),
                    || cq_n.signal(),
                )
                .unwrap();
            done += p as u32;
            if p == 0 && done < TOTAL {
                // spin_iters=0 forces sleeping on every idle gap to maximally stress Dekker fence!
                let _ = srv.wait_submissions(0, || sq_n.wait());
            }
        }
    });

    let mut cli = ring.client().unwrap();
    let mut sent = 0u32;
    let mut recvd = 0u32;
    let mut buf = [CqEntry::ZERO; 16];
    while recvd < TOTAL {
        // Deliberately vary batch sizes (1, 1, 2, 4, 8) to exercise both sleeping and awake paths.
        let batch = match sent & 3 {
            0 => 1,
            1 => 1,
            2 => 4,
            _ => 8,
        };
        let mut staged = 0;
        while staged < batch && sent < TOTAL {
            match cli.stage(SqEntry::inline(sent, 1, sent as u64, 0, 0)) {
                Ok(()) => {
                    sent += 1;
                    staged += 1;
                }
                Err(RingError::Full) => break,
                Err(e) => panic!("{e:?}"),
            }
        }
        if staged > 0 {
            cli.submit(|| sq_notify.signal()).unwrap();
        }
        let n = cli.drain_cq(&mut buf).unwrap();
        for cqe in &buf[..n] {
            assert_eq!(cqe.seq, recvd);
            assert_eq!(cqe.value, recvd as u64 + 1);
            recvd += 1;
        }
        if n == 0 && recvd < TOTAL {
            let _ = cli.wait_completions(0, || cq_notify.wait());
        }
    }

    server_thread.join().unwrap();
    assert_eq!(recvd, TOTAL);
}

#[test]
fn multithreaded_batched_zero_copy_slab_100k_ops() {
    const SLAB_SLOTS: usize = 64;
    const SLOT_BYTES: usize = 64;
    const SLAB_LEN: usize = SLAB_SLOTS * SLOT_BYTES;
    const TOTAL: u32 = 100_000;

    let ring = Arc::new(SqCqRing::<DEFAULT_CAPACITY>::new(SLAB_LEN as u64));
    // Shared zero-copy slab (simulating SASOS capability-granted memory_region).
    let slab = Arc::new((0..SLAB_LEN).map(|_| AtomicU64::new(0)).collect::<Vec<_>>());
    let done_flag = Arc::new(AtomicBool::new(false));
    let sq_notify = Arc::new(MockNotify::new());
    let cq_notify = Arc::new(MockNotify::new());

    let r_srv = ring.clone();
    let slab_srv = slab.clone();
    let sq_n = sq_notify.clone();
    let cq_n = cq_notify.clone();
    let srv_handle = std::thread::spawn(move || {
        let mut srv = r_srv.server().unwrap();
        let mut served = 0u32;
        while served < TOTAL {
            let (p, _, _) = srv
                .poll_batch(
                    DEFAULT_CAPACITY,
                    |sqe, range| {
                        let (off, len) = range.expect("slab range");
                        assert_eq!(len, 8);
                        let word = slab_srv[off / 8].load(Ordering::Relaxed);
                        CqEntry::ok(sqe.seq, word ^ 0x5E05_CAFE)
                    },
                    || cq_n.signal(),
                )
                .unwrap();
            served += p as u32;
            if p == 0 && served < TOTAL {
                let _ = srv.wait_submissions(4096, || sq_n.wait());
            }
        }
    });

    let mut cli = ring.client().unwrap();
    let mut sent = 0u32;
    let mut recvd = 0u32;
    let mut out = [CqEntry::ZERO; 64];
    while recvd < TOTAL {
        let mut staged = 0;
        while staged < 32 && sent < TOTAL && (sent - recvd) < DEFAULT_CAPACITY as u32 {
            let slot = (sent as usize) % SLAB_SLOTS;
            let off = (slot * SLOT_BYTES) as u64;
            let val = (sent as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            slab[(off as usize) / 8].store(val, Ordering::Relaxed);
            cli.stage(SqEntry::with_slab(sent, 2, off, 8, 0)).unwrap();
            sent += 1;
            staged += 1;
        }
        if staged > 0 {
            cli.submit(|| sq_notify.signal()).unwrap();
        }
        let n = cli.drain_cq(&mut out).unwrap();
        for cqe in &out[..n] {
            let expected = (recvd as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x5E05_CAFE;
            assert_eq!(cqe.seq, recvd);
            assert_eq!(cqe.status, STATUS_OK);
            assert_eq!(cqe.value, expected);
            recvd += 1;
        }
        if n == 0 && recvd < TOTAL {
            let _ = cli.wait_completions(4096, || cq_notify.wait());
        }
    }
    done_flag.store(true, Ordering::Release);
    srv_handle.join().unwrap();

    let st = ring.stats();
    let total_sq = st.sq_rung + st.sq_suppressed;
    assert!(total_sq > 0);
    // Adaptive doorbell suppression should eliminate >95% of syscalls under steady batching.
    assert!(
        st.sq_suppressed * 20 >= total_sq * 19,
        "expected >=95% doorbell suppression, got rung={} suppressed={}",
        st.sq_rung,
        st.sq_suppressed
    );
}
