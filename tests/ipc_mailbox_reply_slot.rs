// SPDX-License-Identifier: GPL-3.0-only
//! Host verification of the MW8-F one-shot incarnation-bound `ReplySlot` guard
//! inside production `kernel/src/ipc/mailbox.rs` over production `ipc_v2::inbox`.
//!
//! Proves:
//!  1. Normal sync (`send(..., 1)`) and legacy async (`call`) round-trips succeed with 0 stale rejections.
//!  2. Stale-reply repro 1a: Call 1 times out/cancels -> late Reply 1 rejected -> Call 2 + Reply 2 succeed.
//!  3. Stale-reply repro 1b: Call 1 times out/cancels -> Call 2 starts BEFORE late Reply 1 ->
//!     late Reply 1 rejected (never delivered to Call 2!) -> Reply 2 succeeds.
//!  4. Stale-reply repro 1c: Reply 1 already queued before cancel/sync-retry -> dropped on receive path.
//!  5. Stale-reply repro 2: Caller restarts in same `caller_pd` (bumped gen or new task) ->
//!     pre-restart late Reply rejected (sync & async); post-clear Call 4 succeeds.
//!  6. Duplicate reply rejected (strictly one-shot).
//!  7. Cross-callee spoof & untagged `Inbox.owed` bypass rejected (zero untagged fallback).
//!  8. Bounded `REPLY_SLOTS` saturation fails closed (`ERR_SERVICE_NOT_READY`, 0 queued/owed on target).
//!  9. [P0-1] 1,024+ consecutive fire-and-forget `call()`s never brick IPC or exhaust `SLOTS[512]`.
//! 10. [P0-3] Fire-and-forget `call()`s before `call_recv` never murder the sync reply.
//! 11. [P0-3] Concurrent 2-thread / main+worker `call_recv` from same `caller_pd` to same server: neither revoked.
//! 12. [P0-2] Concurrent SMP `reply()` vs `take_event()` interleaving: zero valid-reply drops.
//! 13. [P0-4] Dead-caller unanswered `Pend` slots reclaimed even when servers have NOT restarted.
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

use inbox_impl::{Inbox, MESSAGES};
use std::cell::Cell;
use std::sync::atomic::{AtomicPtr, AtomicU32, Ordering};
use std::sync::Mutex;

static SERIAL: Mutex<()> = Mutex::new(());
static DOMAINS: [AtomicPtr<capability::ProtectionDomain>; 64] =
    [const { AtomicPtr::new(core::ptr::null_mut()) }; 64];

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
            (1..=60).contains(&slot).then_some(Capability { data: CapabilityData::Domain(slot) })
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

/// Mirrors `kernel/src/ipc/recv.rs::take_event` receive-side reply filtering.
fn recv_take_event(pd: &capability::ProtectionDomain) -> [u64; 6] {
    core::iter::from_fn(|| pd.inbox.take_kind())
        .find(|&(e, ans)| !ans || e[5] == 0 || mailbox::consume(None, e[1] as u32, pd).is_some())
        .map_or([0; 6], |(e, _)| e)
}

/// Mirrors `kernel/src/ipc/recv.rs::call_recv` sync call path (`sync = 1` main, `sync = 9` worker).
fn sync_call(cap_id: u32, op: u64, a0: u64, a1: u64, a2: u64) -> Result<u32, u64> {
    mailbox::send(cap_id, op, [a0, a1, a2], 1)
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

fn setup() -> [&'static capability::ProtectionDomain; 4] {
    for id in 0..64u32 {
        DOMAINS[id as usize].store(core::ptr::null_mut(), Ordering::Release);
        mailbox::revoke(0, id, 0, false);
        mailbox::HOST_INC[id as usize & 63].store(0, Ordering::Release);
    }
    app_resources::RETIRED.store(0, Ordering::Release);
    service_restart::DOWN.store(0, Ordering::Release);
    let ds = [domain(10), domain(15), domain(16), domain(17)];
    // Drain any leftover Que slots from previous tests (Pend slots are purged automatically on `!owes`).
    for &c in &[15u32, 16, 17] {
        for _ in 0..4 {
            let _ = mailbox::consume(None, c, ds[0]);
        }
    }
    mailbox::STALE_REJECTED.store(0, Ordering::Release);
    ds
}

#[test]
fn normal_sync_call_reply_roundtrip_succeeds() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let [client, server, _, _] = setup();
    set_inc(client.id, 1, 301);

    // Sync call_recv path.
    running(client, 301);
    assert_eq!(sync_call(server.id, 0x42, 11, 22, 33), Ok(server.id));
    assert_eq!(server.inbox.take(), Some([0x42, 10, 11, 22, 33, 301]));
    running(server, 701);
    assert!(mailbox::reply(client.id, 0xCAFE_BABE));
    assert_eq!(recv_take_event(client), [1, 15, 0xCAFE_BABE, 0, 0, 701]);

    // Legacy split async call + reply path.
    running(client, 301);
    assert_eq!(mailbox::call(server.id, 0x43, 1, 2, 3), Ok(server.id));
    assert_eq!(server.inbox.take(), Some([0x43, 10, 1, 2, 3, 301]));
    running(server, 701);
    assert!(mailbox::reply(client.id, 0xBEEF_0001));
    assert_eq!(recv_take_event(client), [1, 15, 0xBEEF_0001, 0, 0, 701]);
    assert_eq!(mailbox::STALE_REJECTED.load(Ordering::Acquire), 0);
}

#[test]
fn stale_reply_repro_1a_timeout_then_late_reply_then_call_2() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let [client, server, _, _] = setup();
    set_inc(client.id, 1, 301);

    // Call 1 starts and times out / cancels before server replies.
    running(client, 301);
    assert_eq!(sync_call(server.id, 0x101, 1, 0, 0), Ok(server.id));
    assert_eq!(server.inbox.take().unwrap()[0], 0x101);
    mailbox::revoke(server.id, client.id, 301, false);

    // Late Reply 1 is REJECTED (never enters client FIFO).
    running(server, 701);
    assert!(!mailbox::reply(client.id, 0xDEAD_0001));
    assert_eq!(mailbox::STALE_REJECTED.load(Ordering::Acquire), 1);
    assert_eq!(client.inbox.waiting(), 0);

    // Call 2 starts and its genuine Reply 2 succeeds.
    running(client, 301);
    assert_eq!(sync_call(server.id, 0x102, 2, 0, 0), Ok(server.id));
    assert_eq!(server.inbox.take().unwrap()[0], 0x102);

    running(server, 701);
    assert!(mailbox::reply(client.id, 0x600D_0002));
    assert_eq!(recv_take_event(client), [1, 15, 0x600D_0002, 0, 0, 701]);
    assert_eq!(mailbox::STALE_REJECTED.load(Ordering::Acquire), 1);
}

#[test]
fn stale_reply_repro_1b_call_2_starts_before_late_reply_1_arrives() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let [client, server, _, _] = setup();
    set_inc(client.id, 1, 301);

    // Call 1 sent; client gives up and issues Call 2 via sync `call_recv` (which revokes prior slots).
    running(client, 301);
    assert_eq!(sync_call(server.id, 0x201, 1, 0, 0), Ok(server.id));
    assert_eq!(server.inbox.take().unwrap()[0], 0x201);

    // Call 2 issued -> `recv::call_recv` calls `revoke(partner, pd.id, task, true)` keeping only Call 2.
    assert_eq!(sync_call(server.id, 0x202, 2, 0, 0), Ok(server.id));
    mailbox::revoke(server.id, client.id, 301, true);

    // Server finishes Call 1 first and sends late Reply 1 -> MUST BE REJECTED!
    running(server, 701);
    assert!(!mailbox::reply(client.id, 0xBAD_1111));
    assert_eq!(mailbox::STALE_REJECTED.load(Ordering::Acquire), 1);
    assert_eq!(client.inbox.waiting(), 0);

    // Server now dequeues Call 2 and sends Reply 2 -> MUST SUCCEED and deliver 0x2222!
    assert_eq!(server.inbox.take().unwrap()[0], 0x202);
    assert!(mailbox::reply(client.id, 0x600D_2222));
    assert_eq!(recv_take_event(client), [1, 15, 0x600D_2222, 0, 0, 701]);
    assert_eq!(mailbox::STALE_REJECTED.load(Ordering::Acquire), 1);
}

#[test]
fn stale_reply_repro_1c_pre_revocation_queued_reply_dropped_on_receive() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let [client, server, _, _] = setup();
    set_inc(client.id, 1, 301);

    // Call 1 answered into client FIFO BEFORE client revokes/retries with Call 2.
    running(client, 301);
    assert_eq!(sync_call(server.id, 0x301, 0, 0, 0), Ok(server.id));
    running(server, 701);
    assert!(mailbox::reply(client.id, 0x57A1_E001));
    assert_eq!(client.inbox.waiting(), 1);

    // Client retries via Call 2 + `revoke(..., true)` -> marks queued Reply 1 as stale.
    running(client, 301);
    assert_eq!(sync_call(server.id, 0x302, 0, 0, 0), Ok(server.id));
    mailbox::revoke(server.id, client.id, 301, true);

    running(server, 701);
    assert!(mailbox::reply(client.id, 0x600D_0002));

    // Receive path drops stale Reply 1 and returns ONLY Reply 2.
    assert_eq!(recv_take_event(client), [1, 15, 0x600D_0002, 0, 0, 701]);
    assert_eq!(mailbox::STALE_REJECTED.load(Ordering::Acquire), 1);
    assert_eq!(recv_take_event(client), [0; 6]);
}

#[test]
fn stale_reply_repro_2_caller_restart_new_gen_and_new_task_rejected() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let [client, server, _, _] = setup();
    set_inc(client.id, 1, 301);

    // Part A: Service restart (same caller_pd, same task 301, bumped generation 1 -> 2).
    running(client, 301);
    assert_eq!(sync_call(server.id, 0x401, 0, 0, 0), Ok(server.id));
    set_inc(client.id, 2, 301);

    running(server, 701);
    assert!(!mailbox::reply(client.id, 0xBAD_6E41));
    assert_eq!(client.inbox.waiting(), 0);
    assert_eq!(mailbox::STALE_REJECTED.load(Ordering::Acquire), 1);

    // Part B: Program record reuse (same caller_pd, same gen 2, new task 302), also on async `call`.
    running(client, 301);
    assert_eq!(mailbox::call(server.id, 0x402, 0, 0, 0), Ok(server.id));
    set_inc(client.id, 2, 302);

    running(server, 701);
    assert!(!mailbox::reply(client.id, 0xBAD_7A5C));
    assert_eq!(client.inbox.waiting(), 0);
    assert_eq!(mailbox::STALE_REJECTED.load(Ordering::Acquire), 2);

    // Part C: Pre-restart sync reply queued before crash, followed by `inbox.clear()` and restart.
    running(client, 302);
    assert_eq!(sync_call(server.id, 0x403, 0, 0, 0), Ok(server.id));
    running(server, 701);
    assert!(mailbox::reply(client.id, 0x57A1_E003));
    client.inbox.clear();
    set_inc(client.id, 3, 303);

    // New incarnation makes Call 4 and receives Reply 4 cleanly (dead Que slot purged).
    running(client, 303);
    assert_eq!(sync_call(server.id, 0x404, 0, 0, 0), Ok(server.id));
    running(server, 701);
    assert!(mailbox::reply(client.id, 0x600D_0004));
    assert_eq!(recv_take_event(client), [1, 15, 0x600D_0004, 0, 0, 701]);
}

#[test]
fn duplicate_reply_is_rejected_strictly_one_shot() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let [client, server, _, _] = setup();
    set_inc(client.id, 1, 301);

    running(client, 301);
    assert_eq!(sync_call(server.id, 0x501, 0, 0, 0), Ok(server.id));
    running(server, 701);
    assert!(mailbox::reply(client.id, 0x1111));
    assert!(!mailbox::reply(client.id, 0x2222), "second reply must fail");
    assert_eq!(recv_take_event(client), [1, 15, 0x1111, 0, 0, 701]);
    assert_eq!(recv_take_event(client), [0; 6]);
}

#[test]
fn cross_callee_spoof_and_untagged_owed_bypass_are_rejected() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let [client, server_a, server_b, _] = setup();
    set_inc(client.id, 1, 301);

    running(client, 301);
    assert_eq!(sync_call(server_a.id, 0x601, 0, 0, 0), Ok(server_a.id));

    // Wrong callee (server_b) cannot reply to server_a's pending call.
    running(server_b, 702);
    assert!(!mailbox::reply(client.id, 0x5900_F001));
    assert_eq!(client.inbox.waiting(), 0);

    // Even if server_b has an untagged `Inbox.owed` entry (bypassing `mailbox::send`),
    // `reply()` MUST reject it with zero silent fallback to untagged FIFO.
    assert!(server_b.inbox.post([0x602, client.id as u64, 0, 0, 0, 301], client.id, || true));
    assert!(!mailbox::reply(client.id, 0x5900_F002));
    assert_eq!(mailbox::STALE_REJECTED.load(Ordering::Acquire), 1);
    assert_eq!(client.inbox.waiting(), 0);

    // Genuine server_a still answers cleanly.
    running(server_a, 701);
    assert!(mailbox::reply(client.id, 0x600D_A001));
    assert_eq!(recv_take_event(client), [1, 15, 0x600D_A001, 0, 0, 701]);
}

#[test]
fn full_reply_slot_table_fails_closed_without_untagged_fallback() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let [client, server_a, server_b, server_c] = setup();
    set_inc(client.id, 1, 301);

    // Saturate all 512 sync slots with live unanswered calls (256 to server_a + 256 to server_b).
    assert_eq!(mailbox::REPLY_SLOTS, MESSAGES * 2);
    running(client, 301);
    for i in 0..MESSAGES as u64 {
        assert_eq!(sync_call(server_a.id, 0x700 + i, 0, 0, 0), Ok(server_a.id));
        assert_eq!(sync_call(server_b.id, 0x800 + i, 0, 0, 0), Ok(server_b.id));
    }

    // 513th sync call to empty server_c MUST fail closed (no silent untagged fallback!).
    assert_eq!(sync_call(server_c.id, 0x999, 0, 0, 0), Err(ERR_SERVICE_NOT_READY));
    assert_eq!(server_c.inbox.waiting(), 0);
    assert!(!server_c.inbox.owes(client.id));

    // Once server_a restarts (`inbox.clear()`), orphaned slots reclaim cleanly.
    server_a.inbox.clear();
    assert_eq!(sync_call(server_c.id, 0x99A, 0, 0, 0), Ok(server_c.id));
    running(server_c, 703);
    assert!(mailbox::reply(client.id, 0x600D_C001));
    assert_eq!(recv_take_event(client), [1, 17, 0x600D_C001, 0, 0, 703]);
}

#[test]
fn thousand_fire_and_forget_calls_never_brick_ipc() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let [client, server, server_b, _] = setup();
    set_inc(client.id, 1, 301);

    // 1,024 consecutive fire-and-forget `mailbox::call`s with ZERO replies (e.g. OP_FAULT_NOTICE /
    // settings / keychain / sound). Must NEVER exhaust `SLOTS[512]` or brick IPC!
    running(client, 301);
    for i in 0..1024u64 {
        assert_eq!(mailbox::call(server.id, 0xF000 + i, i, 0, 0), Ok(server.id));
        assert_eq!(server.inbox.take().unwrap()[0], 0xF000 + i);
    }

    // Both sync `call_recv` and normal `call` -> `reply` still succeed cleanly.
    assert_eq!(sync_call(server_b.id, 0x5101, 1, 2, 3), Ok(server_b.id));
    assert_eq!(server_b.inbox.take().unwrap()[0], 0x5101);
    running(server_b, 702);
    assert!(mailbox::reply(client.id, 0x600D_F001));
    assert_eq!(recv_take_event(client), [1, 16, 0x600D_F001, 0, 0, 702]);

    running(client, 301);
    assert_eq!(mailbox::call(server_b.id, 0x5102, 4, 5, 6), Ok(server_b.id));
    assert_eq!(server_b.inbox.take().unwrap()[0], 0x5102);
    running(server_b, 702);
    assert!(mailbox::reply(client.id, 0x600D_F002));
    assert_eq!(recv_take_event(client), [1, 16, 0x600D_F002, 0, 0, 702]);
    assert_eq!(mailbox::STALE_REJECTED.load(Ordering::Acquire), 0);
}

#[test]
fn fire_and_forget_calls_before_call_recv_do_not_murder_reply() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let [client, server, _, _] = setup();
    set_inc(client.id, 1, 301);

    // Send 8 fire-and-forget calls to `server` (never replied to).
    running(client, 301);
    for i in 0..8u64 {
        assert_eq!(mailbox::call(server.id, 0xA00 + i, 0, 0, 0), Ok(server.id));
        assert_eq!(server.inbox.take().unwrap()[0], 0xA00 + i);
    }

    // Now issue a sync `call_recv` to the SAME `server` (calls `revoke(..., true)`).
    assert_eq!(sync_call(server.id, 0xA99, 7, 8, 9), Ok(server.id));
    mailbox::revoke(server.id, client.id, 301, true);
    assert_eq!(server.inbox.take().unwrap()[0], 0xA99);

    // Genuine sync reply MUST NOT be murdered by the prior unanswered fire-and-forget calls!
    running(server, 701);
    assert!(mailbox::reply(client.id, 0x600D_A999));
    assert_eq!(recv_take_event(client), [1, 15, 0x600D_A999, 0, 0, 701]);
    assert_eq!(mailbox::STALE_REJECTED.load(Ordering::Acquire), 0);
}

#[test]
fn concurrent_two_thread_call_recv_same_pd_neither_revoked() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let [client, server, _, _] = setup();
    // task=0 in HOST_INC allows multiple live tasks in the same PD (gen=1).
    set_inc(client.id, 1, 0);

    // Part A: Two distinct threads (task 301 and task 302) in the SAME `caller_pd` concurrently
    // issue `call_recv` to the SAME `server`. Neither's `revoke(..., own_tid, true)` touches the other!
    running(client, 301);
    assert_eq!(sync_call(server.id, 0xB01, 1, 0, 0), Ok(server.id));
    mailbox::revoke(server.id, client.id, 301, true);

    running(client, 302);
    assert_eq!(sync_call(server.id, 0xB02, 2, 0, 0), Ok(server.id));
    mailbox::revoke(server.id, client.id, 302, true);

    running(server, 701);
    assert!(mailbox::reply(client.id, 0x600D_B001));
    assert!(mailbox::reply(client.id, 0x600D_B002));
    assert_eq!(recv_take_event(client), [1, 15, 0x600D_B001, 0, 0, 701]);
    assert_eq!(recv_take_event(client), [1, 15, 0x600D_B002, 0, 0, 701]);

    // Part B: `sex-app` worker thread (`sync = 9`, sharing main task ID 301) + `main_task`
    // (`sync = 1`, task ID 301) concurrently call `call_recv` to `server`; main's `revoke` MUST NOT
    // revoke the worker's in-flight slot!
    running(client, 301);
    assert_eq!(mailbox::send(server.id, 0xB03, [3, 0, 0], 9), Ok(server.id));
    assert_eq!(sync_call(server.id, 0xB04, 4, 0, 0), Ok(server.id));
    mailbox::revoke(server.id, client.id, 301, true);

    running(server, 701);
    assert!(mailbox::reply(client.id, 0x600D_B003));
    assert!(mailbox::reply(client.id, 0x600D_B004));
    assert_eq!(recv_take_event(client), [1, 15, 0x600D_B003, 0, 0, 701]);
    assert_eq!(recv_take_event(client), [1, 15, 0x600D_B004, 0, 0, 701]);
    assert_eq!(mailbox::STALE_REJECTED.load(Ordering::Acquire), 0);
}

#[test]
fn concurrent_reply_and_take_event_interleaving_zero_drops() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let [client, server, _, _] = setup();
    set_inc(client.id, 1, 301);

    const N: u64 = 256;
    let srv = std::thread::spawn(move || {
        running(server, 701);
        for expected in 1..=N {
            let msg = loop {
                if let Some(m) = server.inbox.take() { break m; }
                std::hint::spin_loop();
            };
            assert_eq!(msg[0], 0xC000 + expected);
            while !mailbox::reply(client.id, 0xD000 + expected) {
                std::hint::spin_loop();
            }
        }
    });

    running(client, 301);
    let mut got = 0u64;
    for seq in 1..=N {
        assert_eq!(sync_call(server.id, 0xC000 + seq, seq, 0, 0), Ok(server.id));
        // Poll immediately on client thread while server thread races `reply()` vs `take_event()`.
        loop {
            let ev = recv_take_event(client);
            if ev[0] == 1 {
                got += 1;
                assert_eq!(ev, [1, 15, 0xD000 + got, 0, 0, 701]);
                break;
            }
            std::hint::spin_loop();
        }
    }
    srv.join().unwrap();
    assert_eq!(got, N);
    assert_eq!(mailbox::STALE_REJECTED.load(Ordering::Acquire), 0);
}

#[test]
fn dead_caller_pending_slot_reclaimed_without_server_restart() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let [client_dead, server_a, server_b, server_c] = setup();
    let client_live = domain(11);
    set_inc(client_dead.id, 1, 301);
    set_inc(client_live.id, 1, 401);

    // Fill all 512 sync slots from `client_dead` to `server_a` and `server_b`.
    running(client_dead, 301);
    for i in 0..MESSAGES as u64 {
        assert_eq!(sync_call(server_a.id, 0xE00 + i, 0, 0, 0), Ok(server_a.id));
        assert_eq!(sync_call(server_b.id, 0xF00 + i, 0, 0, 0), Ok(server_b.id));
    }

    // `client_dead` exits/restarts (gen 1 -> 2, task 302) while NEITHER server restarted!
    set_inc(client_dead.id, 2, 302);
    assert!(server_a.inbox.owes(client_dead.id), "server_a did NOT restart");
    assert!(server_b.inbox.owes(client_dead.id), "server_b did NOT restart");

    // Live caller MUST reclaim a dead-caller `Pend` slot without waiting for server restart.
    running(client_live, 401);
    assert_eq!(sync_call(server_c.id, 0xE99, 1, 2, 3), Ok(server_c.id));
    running(server_c, 703);
    assert!(mailbox::reply(client_live.id, 0x600D_E999));
    assert_eq!(recv_take_event(client_live), [1, 17, 0x600D_E999, 0, 0, 703]);
    assert_eq!(mailbox::STALE_REJECTED.load(Ordering::Acquire), 0);
}

#[test]
fn server_restart_purges_pre_restart_revoked_slots_for_retry() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let [client, server, _, _] = setup();
    set_inc(client.id, 1, 301);

    // Client sends Call 1, then server crashes & restarts (`inbox.clear()` -> `!owes(client)`).
    running(client, 301);
    assert_eq!(sync_call(server.id, 0xF101, 1, 0, 0), Ok(server.id));
    server.inbox.clear();

    // Client retries Call 2 via `call_recv` (`send` + `revoke(..., true)`):
    // `alloc` must purge the pre-restart `Pend` slot while `!owes` so Reply 2 is NOT rejected!
    assert_eq!(sync_call(server.id, 0xF102, 2, 0, 0), Ok(server.id));
    mailbox::revoke(server.id, client.id, 301, true);
    assert_eq!(server.inbox.take().unwrap()[0], 0xF102);

    running(server, 701);
    assert!(mailbox::reply(client.id, 0x600D_F102));
    assert_eq!(recv_take_event(client), [1, 15, 0x600D_F102, 0, 0, 701]);
    assert_eq!(mailbox::STALE_REJECTED.load(Ordering::Acquire), 0);
}

#[test]
fn restarted_client_with_queued_request_still_receives_new_reply() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let [client, server, _, _] = setup();
    set_inc(client.id, 1, 301);

    // Gen 1 receives a sync reply into FIFO, then crashes & clears inbox (leaving dead gen-1 Que slot).
    running(client, 301);
    assert_eq!(sync_call(server.id, 0x1101, 0, 0, 0), Ok(server.id));
    running(server, 701);
    assert!(mailbox::reply(client.id, 0x57A1_E101));
    client.inbox.clear();

    // Client restarts as gen 2 (task 302) and receives an unrelated kernel notify/request BEFORE replying
    // (`waiting() == 1`, `queued() == 1`, `answers() == 0`!).
    set_inc(client.id, 2, 302);
    assert!(mailbox::notify(client, 0x77, [1, 2, 3]));
    assert_eq!(client.inbox.waiting(), 1);
    assert_eq!(client.inbox.answers(), 0);

    // Gen 2 issues `call_recv`; server replies -> dead gen-1 Que slot MUST be purged via `answers() == 0`
    // so gen-2's genuine Reply 2 is delivered cleanly!
    running(client, 302);
    assert_eq!(sync_call(server.id, 0x1102, 0, 0, 0), Ok(server.id));
    running(server, 701);
    assert!(mailbox::reply(client.id, 0x600D_1102));
    assert_eq!(recv_take_event(client), [1, 15, 0x600D_1102, 0, 0, 701]);
    assert_eq!(recv_take_event(client), [0x77, 0, 1, 2, 3, 0]);
    assert_eq!(mailbox::STALE_REJECTED.load(Ordering::Acquire), 0);
}

#[test]
fn full_client_reply_ring_sync_rollback_keeps_owed_and_retries_cleanly() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let [client, server_a, server_b, _] = setup();
    set_inc(client.id, 1, 301);

    // Fill all 16 reply slots of `client.inbox` via `server_a`.
    for i in 0..16u64 {
        running(client, 301);
        assert_eq!(sync_call(server_a.id, 0x2000 + i, 0, 0, 0), Ok(server_a.id));
        running(server_a, 701);
        assert!(mailbox::reply(client.id, 0xA000 + i));
    }

    // Now `client` makes a sync call to `server_b`; `server_b`'s reply hits full reply ring -> returns false,
    // atomically refunds `owed` BEFORE returning slot to `Pend`, so `owes(client)` stays true!
    running(client, 301);
    assert_eq!(sync_call(server_b.id, 0x20FF, 0, 0, 0), Ok(server_b.id));
    running(server_b, 702);
    assert!(!mailbox::reply(client.id, 0x600D_B001));
    assert!(server_b.inbox.owes(client.id), "refund must keep owed true before Pend rollback");

    // A second call to `server_b` must NOT wipe the rolled-back slot (`owes` is true!).
    running(client, 301);
    assert_eq!(sync_call(server_b.id, 0x2100, 0, 0, 0), Ok(server_b.id));

    // Drain 2 replies from `client.inbox`, then `server_b` retries both replies -> BOTH succeed!
    assert_eq!(recv_take_event(client)[2], 0xA000);
    assert_eq!(recv_take_event(client)[2], 0xA001);
    running(server_b, 702);
    assert!(mailbox::reply(client.id, 0x600D_B001));
    assert!(mailbox::reply(client.id, 0x600D_B002));
    for _ in 2..16 {
        let _ = recv_take_event(client);
    }
    assert_eq!(recv_take_event(client), [1, 16, 0x600D_B001, 0, 0, 702]);
    assert_eq!(recv_take_event(client), [1, 16, 0x600D_B002, 0, 0, 702]);
    assert_eq!(mailbox::STALE_REJECTED.load(Ordering::Acquire), 0);
}

#[test]
fn callee_bound_async_tag_rejects_cross_server_untagged_bypass() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let [client, server_a, server_b, _] = setup();
    set_inc(client.id, 1, 301);

    // Client sends one-way `mailbox::call` to `server_a` (e.g. SLOT_BELL).
    running(client, 301);
    assert_eq!(mailbox::call(server_a.id, 0x3001, 0, 0, 0), Ok(server_a.id));

    // Unrelated `server_b` (e.g. SLOT_FILES) injects untagged `owed` bypassing `mailbox::call` ->
    // MUST STILL BE REJECTED because async records are strictly callee-bound!
    running(server_b, 702);
    assert!(server_b.inbox.post([0x3002, client.id as u64, 0, 0, 0, 301], client.id, || true));
    assert!(!mailbox::reply(client.id, 0x5900_F00B));
    assert_eq!(mailbox::STALE_REJECTED.load(Ordering::Acquire), 1);
    assert_eq!(client.inbox.waiting(), 0);

    // Genuine `server_a` still answers its async call cleanly.
    running(server_a, 701);
    assert!(mailbox::reply(client.id, 0x600D_A001));
    assert_eq!(recv_take_event(client), [1, 15, 0x600D_A001, 0, 0, 701]);
}

#[test]
fn mixed_live_async_and_revoked_sync_never_inverts_or_steals() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let [client, server, _, _] = setup();
    set_inc(client.id, 1, 301);

    // Part A: Live async `call` FIRST, then sync `call_recv` that gets REVOKED.
    // Server answers FIFO: Reply 1 (valid async) MUST be accepted; Reply 2 (stale sync) MUST be rejected!
    running(client, 301);
    assert_eq!(mailbox::call(server.id, 0x4001, 0, 0, 0), Ok(server.id));
    assert_eq!(sync_call(server.id, 0x4002, 0, 0, 0), Ok(server.id));
    mailbox::revoke(server.id, client.id, 301, false);

    running(server, 701);
    assert_eq!(server.inbox.take().unwrap()[0], 0x4001);
    assert!(mailbox::reply(client.id, 0x600D_4001), "valid async reply must not be eaten by revoked sync slot");
    assert_eq!(server.inbox.take().unwrap()[0], 0x4002);
    assert!(!mailbox::reply(client.id, 0xBAD_4002), "stale revoked sync reply must be rejected");
    assert_eq!(recv_take_event(client), [1, 15, 0x600D_4001, 0, 0, 701]);
    assert_eq!(recv_take_event(client), [0; 6]);
    assert_eq!(mailbox::STALE_REJECTED.load(Ordering::Acquire), 1);

    // Part B: Revoked sync `call_recv` FIRST, then live async `call` SECOND.
    // Server answers FIFO: Reply 1 (stale sync) MUST be rejected; Reply 2 (valid async) MUST be accepted!
    running(client, 301);
    assert_eq!(sync_call(server.id, 0x4003, 0, 0, 0), Ok(server.id));
    mailbox::revoke(server.id, client.id, 301, false);
    assert_eq!(mailbox::call(server.id, 0x4004, 0, 0, 0), Ok(server.id));

    running(server, 701);
    assert_eq!(server.inbox.take().unwrap()[0], 0x4003);
    assert!(!mailbox::reply(client.id, 0xBAD_4003), "older revoked sync reply must be rejected first");
    assert_eq!(server.inbox.take().unwrap()[0], 0x4004);
    assert!(mailbox::reply(client.id, 0x600D_4004), "newer valid async reply must succeed");
    assert_eq!(recv_take_event(client), [1, 15, 0x600D_4004, 0, 0, 701]);
    assert_eq!(mailbox::STALE_REJECTED.load(Ordering::Acquire), 2);

    // Part C: Concurrent async `call` + sync `call_recv` + server `reply()` (zero Arm-steal / fast-server race).
    mailbox::STALE_REJECTED.store(0, Ordering::Release);
    set_inc(client.id, 1, 0);
    const N: u64 = 128;
    let t_async = std::thread::spawn(move || {
        running(client, 301);
        for i in 0..N {
            while mailbox::call(server.id, 0x5000 + i, 0, 0, 0).is_err() { std::hint::spin_loop(); }
        }
    });
    let t_sync = std::thread::spawn(move || {
        running(client, 302);
        for i in 0..N {
            while sync_call(server.id, 0x6000 + i, 0, 0, 0).is_err() { std::hint::spin_loop(); }
        }
    });
    let t_srv = std::thread::spawn(move || {
        running(server, 701);
        for _ in 0..(2 * N) {
            let msg = loop { if let Some(m) = server.inbox.take() { break m; } std::hint::spin_loop(); };
            while !mailbox::reply(client.id, msg[0]) { std::hint::spin_loop(); }
        }
    });
    let mut got = 0u64;
    while got < 2 * N {
        if recv_take_event(client)[0] == 1 { got += 1; } else { std::hint::spin_loop(); }
    }
    t_async.join().unwrap();
    t_sync.join().unwrap();
    t_srv.join().unwrap();
    assert_eq!(got, 2 * N);
    assert_eq!(mailbox::STALE_REJECTED.load(Ordering::Acquire), 0);
}

#[test]
fn colliding_async_pairs_linear_probe_both_reply_and_take_event() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let [client10, server15, _, _] = setup();
    let server14 = domain(14);
    let client39 = domain(39);
    let server2 = domain(2);
    let client36 = domain(36);
    let server3 = domain(3);
    let client1 = domain(1);

    // Confirm both pairs collide on the primary hash bucket.
    assert_eq!((15u32 * 37 ^ 10) % 1024, (14u32 * 37 ^ 39) % 1024);
    assert_eq!((2u32 * 37 ^ 36) % 1024, (3u32 * 37 ^ 1) % 1024);

    for &(pd, tid) in &[(10, 301), (39, 302), (36, 303), (1, 304)] {
        set_inc(pd, 1, tid);
    }

    // Pair 1: (15, 10) and (14, 39) both live concurrently on colliding bucket 545.
    running(client10, 301);
    assert_eq!(mailbox::call(server15.id, 0x7101, 0, 0, 0), Ok(server15.id));
    running(client39, 302);
    assert_eq!(mailbox::call(server14.id, 0x7102, 0, 0, 0), Ok(server14.id));

    // Reply-after-collision: BOTH servers reply cleanly (neither evicted!).
    running(server15, 715);
    assert!(mailbox::reply(client10.id, 0x600D_1510));
    running(server14, 714);
    assert!(mailbox::reply(client39.id, 0x600D_1439));

    // Take_event-after-collision: BOTH clients receive their replies cleanly!
    assert_eq!(recv_take_event(client10), [1, 15, 0x600D_1510, 0, 0, 715]);
    assert_eq!(recv_take_event(client39), [1, 14, 0x600D_1439, 0, 0, 714]);

    // Interleaved collision: server15 replies (queued in client10.inbox, cnt==0, answers==1),
    // then client39 issues another colliding call BEFORE client10 calls take_event -> MUST NOT evict!
    running(client10, 301);
    assert_eq!(mailbox::call(server15.id, 0x7103, 0, 0, 0), Ok(server15.id));
    running(server15, 715);
    assert!(mailbox::reply(client10.id, 0x600D_1511));
    running(client39, 302);
    assert_eq!(mailbox::call(server14.id, 0x7104, 0, 0, 0), Ok(server14.id));
    assert_eq!(recv_take_event(client10), [1, 15, 0x600D_1511, 0, 0, 715]);
    running(server14, 714);
    assert!(mailbox::reply(client39.id, 0x600D_1440));
    assert_eq!(recv_take_event(client39), [1, 14, 0x600D_1440, 0, 0, 714]);

    // Pair 2: (2, 36) and (3, 1) colliding on bucket 110; revoking (2, 36) clears bucket 110,
    // and (3, 1) at bucket 111 STILL resolves cleanly on both reply() and take_event()!
    running(client36, 303);
    assert_eq!(mailbox::call(server2.id, 0x7201, 0, 0, 0), Ok(server2.id));
    running(client1, 304);
    assert_eq!(mailbox::call(server3.id, 0x7202, 0, 0, 0), Ok(server3.id));
    running(server2, 702);
    assert!(mailbox::reply(client36.id, 0x600D_0236));
    assert_eq!(recv_take_event(client36), [1, 2, 0x600D_0236, 0, 0, 702]);
    mailbox::revoke(server2.id, client36.id, 0, false);

    running(server3, 703);
    assert!(mailbox::reply(client1.id, 0x600D_0301));
    assert_eq!(recv_take_event(client1), [1, 3, 0x600D_0301, 0, 0, 703]);
    assert_eq!(mailbox::STALE_REJECTED.load(Ordering::Acquire), 0);
}

#[test]
fn request_with_opcode_1_is_never_filtered_as_reply() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let [_, _, _, _] = setup();
    let sexdrive = domain(2);
    let sexfiles = domain(11);
    set_inc(sexdrive.id, 1, 2);
    set_inc(sexfiles.id, 1, 11);

    // sexfiles sends BLOCK_READ (opcode == 1, which numerically equals reply kind 1)
    // to sexdrive via call_recv (sync=9 worker/trampoline). sexdrive has NO ReplySlot
    // for sexfiles, yet take_event MUST deliver the request from the messages ring.
    running(sexfiles, 11);
    assert_eq!(mailbox::send(sexdrive.id, 1, [0x8000, 512, 0x11], 9), Ok(sexdrive.id));
    assert_eq!(recv_take_event(sexdrive), [1, 11, 0x8000, 512, 0x11, 11]);
    assert_eq!(mailbox::STALE_REJECTED.load(Ordering::Acquire), 0);

    // An unsolicited/spoofed reply in sexdrive's replies ring (ans == true) with e[0] == 1
    // and e[5] != 0 MUST still be rejected and counted as STALE_REJECTED.
    assert!(sexdrive.inbox.answer([1, 11, 0xBAD, 0, 0, 11]));
    assert_eq!(recv_take_event(sexdrive), [0; 6]);
    assert_eq!(mailbox::STALE_REJECTED.load(Ordering::Acquire), 1);

    // sexdrive can still reply cleanly to sexfiles's BLOCK_READ.
    running(sexdrive, 2);
    assert!(mailbox::reply(sexfiles.id, 0));
    assert_eq!(recv_take_event(sexfiles), [1, 2, 0, 0, 0, 2]);
}
