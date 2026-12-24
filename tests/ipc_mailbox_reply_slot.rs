// SPDX-License-Identifier: GPL-3.0-only
//! Host verification of the MW8-F one-shot incarnation-bound `ReplySlot` guard
//! inside production `kernel/src/ipc/mailbox.rs` over production `ipc_v2::inbox`.
//!
//! Proves:
//! 1. Normal sync call -> reply -> receive round-trip succeeds with 0 stale rejections.
//! 2. Stale-reply repro 1a: Call 1 times out/cancels -> late Reply 1 rejected -> Call 2 + Reply 2 succeed.
//! 3. Stale-reply repro 1b: Call 1 times out/cancels -> Call 2 starts BEFORE late Reply 1 ->
//!    late Reply 1 rejected (never delivered to Call 2!) -> Reply 2 succeeds.
//! 4. Stale-reply repro 1c: Reply 1 already queued before cancel/sync-retry -> dropped on receive path!
//! 5. Stale-reply repro 2a/2b: Caller restarts in same `caller_pd` with bumped generation or new task ->
//!    pre-restart late Reply (and pre-restart queued reply) rejected; post-clear Call 2 succeeds.
//! 6. Duplicate reply rejected (strictly one-shot).
//! 7. Cross-callee spoof rejected (including untagged `Inbox.owed` bypass attempt -> zero fallback).
//! 8. Bounded `REPLY_SLOTS` saturation fails closed (`ERR_SERVICE_NOT_READY`, 0 queued/owed on target).
//! 9. Server restart (`inbox.clear()`) cleanly reclaims orphaned fire-and-forget slots.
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
static DOMAINS: [AtomicPtr<capability::ProtectionDomain>; 32] =
    [const { AtomicPtr::new(core::ptr::null_mut()) }; 32];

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
            (1..=29).contains(&slot).then_some(Capability { data: CapabilityData::Domain(slot) })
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
    core::iter::from_fn(|| pd.inbox.take())
        .find(|e| e[0] != 1 || e[5] == 0 || mailbox::consume(e[1] as u32, pd, 6).is_some())
        .unwrap_or([0; 6])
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
    for slot in &DOMAINS {
        slot.store(core::ptr::null_mut(), Ordering::Release);
    }
    app_resources::RETIRED.store(0, Ordering::Release);
    service_restart::DOWN.store(0, Ordering::Release);
    mailbox::STALE_REJECTED.store(0, Ordering::Release);
    [domain(10), domain(15), domain(16), domain(17)]
}

#[test]
fn normal_sync_call_reply_roundtrip_succeeds() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let [client, server, _, _] = setup();
    set_inc(client.id, 1, 301);

    running(client, 301);
    assert_eq!(mailbox::call(server.id, 0x42, 11, 22, 33), Ok(server.id));
    assert_eq!(server.inbox.take(), Some([0x42, 10, 11, 22, 33, 301]));

    running(server, 701);
    assert!(mailbox::reply(client.id, 0xCAFE_BABE));
    assert_eq!(recv_take_event(client), [1, 15, 0xCAFE_BABE, 0, 0, 701]);
    assert_eq!(mailbox::STALE_REJECTED.load(Ordering::Acquire), 0);
}

#[test]
fn stale_reply_repro_1a_timeout_then_late_reply_then_call_2() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let [client, server, _, _] = setup();
    set_inc(client.id, 1, 301);

    // Call 1 starts and times out / cancels before server replies.
    running(client, 301);
    assert_eq!(mailbox::call(server.id, 0x101, 1, 0, 0), Ok(server.id));
    assert_eq!(server.inbox.take().unwrap()[0], 0x101);
    mailbox::revoke(server.id, client.id, false);

    // Late Reply 1 is REJECTED (never enters client FIFO).
    running(server, 701);
    assert!(!mailbox::reply(client.id, 0xDEAD_0001));
    assert_eq!(mailbox::STALE_REJECTED.load(Ordering::Acquire), 1);
    assert_eq!(client.inbox.waiting(), 0);

    // Call 2 starts and its genuine Reply 2 succeeds.
    running(client, 301);
    assert_eq!(mailbox::call(server.id, 0x102, 2, 0, 0), Ok(server.id));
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
    assert_eq!(mailbox::call(server.id, 0x201, 1, 0, 0), Ok(server.id));
    assert_eq!(server.inbox.take().unwrap()[0], 0x201);

    // Call 2 issued -> `recv::call_recv` calls `revoke(partner, pd.id, true)` keeping only Call 2.
    assert_eq!(mailbox::call(server.id, 0x202, 2, 0, 0), Ok(server.id));
    mailbox::revoke(server.id, client.id, true);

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
    assert_eq!(mailbox::call(server.id, 0x301, 0, 0, 0), Ok(server.id));
    running(server, 701);
    assert!(mailbox::reply(client.id, 0x57A1_E001));
    assert_eq!(client.inbox.waiting(), 1);

    // Client retries via Call 2 + `revoke(..., true)` -> marks queued Reply 1 as stale.
    running(client, 301);
    assert_eq!(mailbox::call(server.id, 0x302, 0, 0, 0), Ok(server.id));
    mailbox::revoke(server.id, client.id, true);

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
    assert_eq!(mailbox::call(server.id, 0x401, 0, 0, 0), Ok(server.id));
    set_inc(client.id, 2, 301);

    running(server, 701);
    assert!(!mailbox::reply(client.id, 0xBAD_6E41));
    assert_eq!(client.inbox.waiting(), 0);
    assert_eq!(mailbox::STALE_REJECTED.load(Ordering::Acquire), 1);

    // Part B: Program record reuse (same caller_pd, same gen 2, new task 302).
    running(client, 301);
    assert_eq!(mailbox::call(server.id, 0x402, 0, 0, 0), Ok(server.id));
    set_inc(client.id, 2, 302);

    running(server, 701);
    assert!(!mailbox::reply(client.id, 0xBAD_7A5C));
    assert_eq!(client.inbox.waiting(), 0);
    assert_eq!(mailbox::STALE_REJECTED.load(Ordering::Acquire), 2);

    // Part C: Pre-restart reply queued before crash, followed by `inbox.clear()` and restart.
    running(client, 302);
    assert_eq!(mailbox::call(server.id, 0x403, 0, 0, 0), Ok(server.id));
    running(server, 701);
    assert!(mailbox::reply(client.id, 0x57A1_E003));
    // Crash + clear + new incarnation (gen 3, task 303).
    client.inbox.clear();
    set_inc(client.id, 3, 303);

    // New incarnation makes Call 4 and receives Reply 4 cleanly (dead Delivered slot purged).
    running(client, 303);
    assert_eq!(mailbox::call(server.id, 0x404, 0, 0, 0), Ok(server.id));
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
    assert_eq!(mailbox::call(server.id, 0x501, 0, 0, 0), Ok(server.id));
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
    assert_eq!(mailbox::call(server_a.id, 0x601, 0, 0, 0), Ok(server_a.id));

    // Wrong callee (server_b) cannot reply to server_a's pending call.
    running(server_b, 702);
    assert!(!mailbox::reply(client.id, 0x5900_F001));
    assert_eq!(client.inbox.waiting(), 0);

    // Even if server_b has an untagged `Inbox.owed` entry (bypassing `mailbox::call`),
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

    // Saturate all 512 slots with live unanswered calls (256 to server_a + 256 to server_b).
    assert_eq!(mailbox::REPLY_SLOTS, MESSAGES * 2);
    running(client, 301);
    for i in 0..MESSAGES as u64 {
        assert_eq!(mailbox::call(server_a.id, 0x700 + i, 0, 0, 0), Ok(server_a.id));
        assert_eq!(mailbox::call(server_b.id, 0x800 + i, 0, 0, 0), Ok(server_b.id));
    }

    // 513th call to completely empty server_c MUST fail closed (no silent untagged fallback!).
    assert_eq!(mailbox::call(server_c.id, 0x999, 0, 0, 0), Err(ERR_SERVICE_NOT_READY));
    assert_eq!(server_c.inbox.waiting(), 0);
    assert!(!server_c.inbox.owes(client.id));

    // Once server_a restarts (`inbox.clear()`), orphaned fire-and-forget slots reclaim cleanly.
    server_a.inbox.clear();
    assert_eq!(mailbox::call(server_c.id, 0x99A, 0, 0, 0), Ok(server_c.id));
    running(server_c, 703);
    assert!(mailbox::reply(client.id, 0x600D_C001));
    assert_eq!(recv_take_event(client), [1, 17, 0x600D_C001, 0, 0, 703]);
}
