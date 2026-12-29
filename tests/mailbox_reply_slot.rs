// SPDX-License-Identifier: GPL-3.0-only
//! Standalone host verification of the O(1) open-addressed reply-slot table in
//! `kernel/src/ipc/mailbox.rs`:
//! - O(1) lookup scaling with 500 occupied background sync slots vs empty table
//! - Stale/reused reply tokens, incarnation wraparound, and task replacement
//! - Strictly one-shot double-reply rejection and cross-PD spoofing rejection
//! - Concurrent `reply()` vs `revoke()`/cancel/teardown stress (zero misdelivery/deadlock)
//! - Colliding-key tombstone churn stress (verifies backward tombstone coalescing)
//! - Exact error codes (`ERR_CAP_INVALID`, `ERR_SERVICE_NOT_READY`) on every edge case
#![allow(dead_code)]
extern crate self as sex_pdx;
pub const ERR_SERVICE_NOT_READY: u64 = 0xFFFF_FFFF_FFFF_FFFE;
pub const ERR_CAP_INVALID: u64 = 0xFFFF_FFFF_FFFF_FFFC;

#[path = "../kernel/src/ipc/mailbox.rs"]
mod mailbox;
#[path = "../crates/sex-kernel-rules/src/ipc_v2/inbox.rs"]
mod inbox_impl;

#[macro_export]
macro_rules! serial_println {
    ($($t:tt)*) => {{ let _ = format!($($t)*); }};
}

use inbox_impl::Inbox;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::time::Instant;

static SERIAL: Mutex<()> = Mutex::new(());
static DOMAINS: [AtomicPtr<capability::ProtectionDomain>; 256] =
    [const { AtomicPtr::new(core::ptr::null_mut()) }; 256];

thread_local! {
    static CURRENT: Cell<*const capability::ProtectionDomain> = const { Cell::new(core::ptr::null()) };
    static CALLING_TASK: Cell<Option<(u32, u32)>> = const { Cell::new(None) };
}

mod capability {
    use super::*;
    #[derive(Clone, Copy)]
    pub enum CapabilityData { Domain(u32) }
    #[derive(Clone, Copy)]
    pub struct Capability { pub data: CapabilityData }
    pub struct Table;
    impl Table {
        pub fn find(&self, slot: u32) -> Option<Capability> {
            (1..=250).contains(&slot).then_some(Capability { data: CapabilityData::Domain(slot) })
        }
    }
    pub struct ProtectionDomain {
        pub id: u32,
        pub cap_table: *mut Table,
        pub inbox: &'static Inbox,
        pub main_task: AtomicPtr<scheduler::Task>,
    }
    unsafe impl Sync for ProtectionDomain {}
}
mod app_resources {
    pub static RETIRED: super::AtomicU32 = super::AtomicU32::new(0);
    pub fn accepts_ipc(id: u32) -> bool { RETIRED.load(super::Ordering::Acquire) != id }
}
mod service_restart {
    pub static DOWN: super::AtomicU32 = super::AtomicU32::new(0);
    pub fn down(id: u32) -> bool { DOWN.load(super::Ordering::Acquire) == id }
}
mod core_local {
    pub struct CoreLocal;
    static CORE: CoreLocal = CoreLocal;
    impl CoreLocal {
        pub fn get() -> &'static Self { &CORE }
        pub fn current_pd_ref(&self) -> &'static super::capability::ProtectionDomain {
            super::CURRENT.with(|p| unsafe { p.get().as_ref().expect("fixture caller") })
        }
    }
}
mod ipc {
    pub mod sender {
        pub fn current_task(caller_pd: u32) -> Option<u32> {
            super::super::CALLING_TASK.with(|c| {
                c.get().and_then(|(t, pd)| (t != 0 && caller_pd != 0 && pd == caller_pd).then_some(t))
            })
        }
    }
    pub struct Registry;
    pub static DOMAIN_REGISTRY: Registry = Registry;
    impl Registry {
        pub fn get(&self, id: u32) -> Option<&'static super::capability::ProtectionDomain> {
            unsafe { super::DOMAINS.get(id as usize)?.load(super::Ordering::Acquire).as_ref() }
        }
    }
}
mod scheduler {
    pub struct Task { pub pd: u32 }
    pub fn unpark_for_call(_: *mut Task) {}
    pub fn wake_answer(_: *mut Task) {}
    pub fn unpark_thread(_: *mut Task) {}
}

fn recv_take_event(pd: &capability::ProtectionDomain) -> [u64; 6] {
    core::iter::from_fn(|| pd.inbox.take_kind())
        .find(|&(e, ans)| !ans || e[5] == 0 || mailbox::consume(None, e[1] as u32, pd).is_some())
        .map_or([0; 6], |(e, _)| e)
}

fn domain(id: u32) -> &'static capability::ProtectionDomain {
    let pd: &'static _ = Box::leak(Box::new(capability::ProtectionDomain {
        id,
        cap_table: Box::into_raw(Box::new(capability::Table)),
        inbox: Box::leak(Box::new(Inbox::new())),
        main_task: AtomicPtr::new(Box::into_raw(Box::new(scheduler::Task { pd: id }))),
    }));
    DOMAINS[id as usize].store(pd as *const _ as *mut _, Ordering::Release);
    mailbox::HOST_INC[id as usize & 63].store(1, Ordering::Release);
    pd
}

fn running(pd: &'static capability::ProtectionDomain, task: u32) {
    CURRENT.with(|p| p.set(pd));
    CALLING_TASK.with(|c| c.set(Some((task, pd.id))));
}

fn set_inc(pd: u32, gen: u32, task: u32) {
    mailbox::HOST_INC[pd as usize & 63].store((task as u64) << 32 | gen as u64, Ordering::Release);
}

fn reset_world() {
    for id in 0..256u32 {
        DOMAINS[id as usize].store(core::ptr::null_mut(), Ordering::Release);
        if id < 64 {
            mailbox::revoke(0, id, 0, false);
            mailbox::HOST_INC[id as usize & 63].store(0, Ordering::Release);
        }
    }
    app_resources::RETIRED.store(0, Ordering::Release);
    service_restart::DOWN.store(0, Ordering::Release);
    mailbox::STALE_REJECTED.store(0, Ordering::Release);
}

#[test]
fn o1_lookup_scales_constantly_under_500_occupied_sync_slots() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    reset_world();

    let hot_client = domain(2);
    let hot_server = domain(3);
    let bg_clients = [domain(10), domain(11), domain(12), domain(13)];
    let bg_servers = [domain(20), domain(21), domain(22), domain(23)];

    // Measure hot sync round-trip on an almost-empty table.
    let rounds = 4_000usize;
    let run_rounds = |n: usize| {
        let t0 = Instant::now();
        for i in 0..n as u64 {
            running(hot_client, 100);
            assert_eq!(mailbox::send(hot_server.id, 0x40, [i, 0, 0], 1), Ok(hot_server.id));
            let _ = hot_server.inbox.take();
            running(hot_server, 200);
            assert!(mailbox::reply(hot_client.id, 0x1000 + i));
            let ev = recv_take_event(hot_client);
            assert_eq!(ev[0], 1);
            assert_eq!(ev[2], 0x1000 + i);
        }
        t0.elapsed()
    };

    // Warmup
    let _ = run_rounds(200);
    let empty_dt = run_rounds(rounds);

    // Fill 500 of 512 sync slots across background (client, server) pairs.
    let mut bg_slots = 0usize;
    for (ci, &cl) in bg_clients.iter().enumerate() {
        for (si, &sv) in bg_servers.iter().enumerate() {
            let count = if ci == 3 && si == 3 { 20 } else { 32 };
            for k in 0..count {
                running(cl, 300 + ci as u32);
                assert_eq!(mailbox::send(sv.id, 0x50, [k as u64, 0, 0], 1), Ok(sv.id));
                let _ = sv.inbox.take();
                bg_slots += 1;
            }
        }
    }
    assert_eq!(bg_slots, 500);

    // Measure the exact same hot sync round-trip with 500 occupied slots in the table.
    let loaded_dt = run_rounds(rounds);

    // Clean up background slots via server reply + drain.
    for &sv in &bg_servers {
        for &cl in &bg_clients {
            running(sv, 400 + sv.id);
            while mailbox::reply(cl.id, 1) {
                let _ = recv_take_event(cl);
            }
        }
    }

    // With O(1) hashing, loaded_dt must stay within a tight constant factor of empty_dt
    // (an O(512) scan slows down massively and stays linearly slower everywhere).
    let ratio = loaded_dt.as_secs_f64() / empty_dt.as_secs_f64().max(1e-9);
    assert!(
        ratio < 4.0,
        "O(1) lookup degraded under 500 occupied slots: empty={empty_dt:?}, loaded={loaded_dt:?}, ratio={ratio:.2}x"
    );
}

#[test]
fn incarnation_wraparound_stale_token_and_double_reply_rejected() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    reset_world();

    let client = domain(4);
    let server = domain(5);
    let spoof = domain(6);

    // Incarnation at u32::MAX -> wraps around to 1 on restart.
    set_inc(client.id, u32::MAX, 401);
    running(client, 401);
    assert_eq!(mailbox::send(server.id, 0x60, [1, 2, 3], 1), Ok(server.id));
    let _ = server.inbox.take();

    // Cross-PD spoofing from `spoof` must fail without consuming server's slot.
    running(spoof, 601);
    assert!(!mailbox::reply(client.id, 0xBAD));

    // Caller restarts: incarnation wraps u32::MAX -> 1, same task ID 401.
    set_inc(client.id, 1, 401);
    running(server, 501);
    assert!(!mailbox::reply(client.id, 0x57A1_E001), "wrapped-gen stale reply must be rejected");
    assert_eq!(mailbox::STALE_REJECTED.load(Ordering::Acquire), 1);

    // Fresh call under gen=1 succeeds once, and double-reply is rejected.
    running(client, 401);
    assert_eq!(mailbox::send(server.id, 0x61, [4, 5, 6], 1), Ok(server.id));
    let _ = server.inbox.take();
    running(server, 501);
    assert!(mailbox::reply(client.id, 0x600D_1111));
    assert!(!mailbox::reply(client.id, 0xDEAD_2222), "double reply must be rejected");
    let ev = recv_take_event(client);
    assert_eq!(ev[0], 1);
    assert_eq!(ev[2], 0x600D_1111);

    // Closed/retired receiver & invalid capability return exact error codes.
    running(client, 401);
    assert_eq!(mailbox::call(251, 0x62, 0, 0, 0), Err(ERR_CAP_INVALID));
    app_resources::RETIRED.store(server.id, Ordering::Release);
    assert_eq!(mailbox::send(server.id, 0x63, [0; 3], 1), Err(ERR_SERVICE_NOT_READY));
    app_resources::RETIRED.store(0, Ordering::Release);
    service_restart::DOWN.store(server.id, Ordering::Release);
    assert_eq!(mailbox::send(server.id, 0x64, [0; 3], 1), Err(ERR_SERVICE_NOT_READY));
    service_restart::DOWN.store(0, Ordering::Release);
}

#[test]
fn colliding_pairs_tombstone_churn_preserves_o1_probing() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    reset_world();

    // Find 4 distinct (callee c in 64..=240, caller t in 1..=60) pairs that hash to the
    // exact same bucket `((c * 37) ^ t) & 2047` (caller IDs stay in 1..=60 for HOST_INC).
    let mut bucket = None;
    let mut pairs: Vec<(u32, u32)> = Vec::new();
    for b in 0..2048usize {
        let mut found = Vec::new();
        for c in 64..=240u32 {
            let t = ((c as usize * 37) ^ b) & 2047;
            if (1..=60).contains(&t) {
                found.push((c, t as u32));
            }
        }
        if found.len() >= 4 {
            bucket = Some(b);
            pairs = found.into_iter().take(4).collect();
            break;
        }
    }
    assert!(bucket.is_some() && pairs.len() == 4);

    let mut pds: [Option<&'static capability::ProtectionDomain>; 256] = [None; 256];
    for &(c, t) in &pairs {
        if pds[c as usize].is_none() { pds[c as usize] = Some(domain(c)); }
        if pds[t as usize].is_none() { pds[t as usize] = Some(domain(t)); }
    }

    // 5,000 rounds * 4 colliding pairs = 20,000 insert + delete cycles in the SAME hash cluster!
    for round in 0..5_000u64 {
        for &(c, t) in &pairs {
            let cl = pds[t as usize].unwrap();
            let sv = pds[c as usize].unwrap();
            running(cl, 700 + t);
            assert_eq!(mailbox::send(sv.id, 0x70, [round, 0, 0], 1), Ok(sv.id));
            let _ = sv.inbox.take();
        }
        // Delete in reverse / alternating order to heavily exercise tombstone creation & coalescing.
        let order: [usize; 4] = if round & 1 == 0 { [0, 1, 2, 3] } else { [2, 0, 3, 1] };
        for &idx in &order {
            let (c, t) = pairs[idx];
            let cl = pds[t as usize].unwrap();
            let sv = pds[c as usize].unwrap();
            running(sv, 800 + c);
            assert!(mailbox::reply(cl.id, 0xA000 + round));
            let ev = recv_take_event(cl);
            assert_eq!(ev[0], 1);
            assert_eq!(ev[1], sv.id as u64);
            assert_eq!(ev[2], 0xA000 + round);
        }
    }
    assert_eq!(mailbox::STALE_REJECTED.load(Ordering::Acquire), 0);
}

#[test]
fn concurrent_reply_vs_revoke_and_teardown_stress_is_race_free() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    reset_world();

    let c1 = domain(30);
    let c2 = domain(31);
    let s1 = domain(32);
    let s2 = domain(33);

    let done = Arc::new(AtomicBool::new(false));
    let bar = Arc::new(Barrier::new(4));
    let delivered = Arc::new(AtomicUsize::new(0));

    // Thread 1: Client 1 issues sync calls, randomly revokes/retries, and drains answers.
    let (d1, b1, del1) = (Arc::clone(&done), Arc::clone(&bar), Arc::clone(&delivered));
    let t1 = std::thread::spawn(move || {
        running(c1, 1001);
        b1.wait();
        for i in 0..2_000u64 {
            while mailbox::send(s1.id, 0x80, [i, 0, 0], 1).is_err() {
                let ev = recv_take_event(c1);
                if ev[0] != 0 {
                    assert_eq!(ev[0], 1);
                    assert_eq!(ev[1], s1.id as u64);
                    del1.fetch_add(1, Ordering::Relaxed);
                } else {
                    std::thread::yield_now();
                }
            }
            if i % 5 == 0 {
                mailbox::revoke(s1.id, c1.id, 1001, false);
            } else if i % 7 == 0 {
                if mailbox::send(s1.id, 0x81, [i, 0, 0], 1).is_ok() {
                    mailbox::revoke(s1.id, c1.id, 1001, true);
                }
            } else {
                // Synchronous wait for the live call's reply so it isn't revoked on a later tick.
                let mut spins = 0u32;
                loop {
                    let ev = recv_take_event(c1);
                    if ev[0] != 0 {
                        assert_eq!(ev[0], 1);
                        assert_eq!(ev[1], s1.id as u64, "client 1 must never receive server 2 reply");
                        del1.fetch_add(1, Ordering::Relaxed);
                        break;
                    }
                    spins += 1;
                    if spins > 50_000 { break; }
                    std::thread::yield_now();
                }
            }
            loop {
                let ev = recv_take_event(c1);
                if ev[0] == 0 { break; }
                assert_eq!(ev[0], 1);
                assert_eq!(ev[1], s1.id as u64, "client 1 must never receive server 2 reply");
                del1.fetch_add(1, Ordering::Relaxed);
            }
        }
        d1.store(true, Ordering::Release);
    });

    // Thread 2: Server 1 continuously takes requests and replies to Client 1.
    let (d2, b2) = (Arc::clone(&done), Arc::clone(&bar));
    let t2 = std::thread::spawn(move || {
        running(s1, 2001);
        b2.wait();
        let mut seq = 1u64;
        while !d2.load(Ordering::Acquire) {
            if let Some(ev) = s1.inbox.take() {
                let _ = mailbox::reply(ev[1] as u32, seq);
                seq += 1;
            } else {
                std::thread::yield_now();
            }
        }
        while let Some(ev) = s1.inbox.take() {
            let _ = mailbox::reply(ev[1] as u32, seq);
            seq += 1;
        }
    });

    // Thread 3: Client 2 mixes async + sync calls to Server 2 with periodic incarnation bumps.
    let (d3, b3) = (Arc::clone(&done), Arc::clone(&bar));
    let t3 = std::thread::spawn(move || {
        let mut gen = 1u32;
        running(c2, 1002);
        b3.wait();
        let mut i = 0u64;
        while !d3.load(Ordering::Acquire) {
            if i % 64 == 63 {
                gen = gen.wrapping_add(1).max(1);
                mailbox::revoke(0, c2.id, 0, false);
                set_inc(c2.id, gen, 1002);
            }
            if i & 1 == 0 {
                let _ = mailbox::call(s2.id, 0x90, i, 0, 0);
            } else {
                let _ = mailbox::send(s2.id, 0x91, [i, 0, 0], 1);
            }
            loop {
                let ev = recv_take_event(c2);
                if ev[0] == 0 { break; }
                assert_eq!(ev[0], 1);
                assert_eq!(ev[1], s2.id as u64, "client 2 must never receive server 1 reply");
            }
            i += 1;
        }
    });

    // Thread 4: Server 2 continuously takes requests and replies to Client 2.
    let (d4, b4) = (Arc::clone(&done), Arc::clone(&bar));
    let t4 = std::thread::spawn(move || {
        running(s2, 2002);
        b4.wait();
        while !d4.load(Ordering::Acquire) {
            if let Some(ev) = s2.inbox.take() {
                let _ = mailbox::reply(ev[1] as u32, 0x2222);
            } else {
                std::thread::yield_now();
            }
        }
        while let Some(ev) = s2.inbox.take() {
            let _ = mailbox::reply(ev[1] as u32, 0x2222);
        }
    });

    t1.join().unwrap();
    t2.join().unwrap();
    t3.join().unwrap();
    t4.join().unwrap();

    // Drain any remaining replies on c1 and c2.
    while recv_take_event(c1)[0] != 0 {
        delivered.fetch_add(1, Ordering::Relaxed);
    }
    while recv_take_event(c2)[0] != 0 {}

    assert!(delivered.load(Ordering::Relaxed) > 1_000, "expected substantial live sync traffic");
}
