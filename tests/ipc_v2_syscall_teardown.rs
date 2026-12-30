// SPDX-License-Identifier: GPL-3.0-only
//! Host tests compiling the real `kernel/src/ipc_v2/syscall.rs` against the real
//! `endpoint.rs`, `notification.rs`, `reply.rs`, `capability_table.rs`, and
//! `sex_pdx::endpoint`, with transparent per-slot op counters on `Endpoint` and
//! `Notification` to prove:
//!  1. `TaskIpc` stays zero-growth (`size_of::<TaskIpc>() == 104`).
//!  2. `teardown_task` on an unblocked task performs 0 endpoint ops and 0 notification ops.
//!  3. `teardown_task` on a parked receiver, queued sender, or notification waiter
//!     touches ONLY its exact tracked slot (1 targeted op, 0 on the other 255 slots).
//!  4. `teardown_pd` skips all unallocated pool slots (0 ops on empty slots), unifies
//!     close semantics with `OP_DESTROY` (`free`), clears released tasks' wait tags,
//!     and calls `OBJECTS.end_incarnation(pd)` immediately before `gate::revoke_pd(pd)`.
//!  5. Spurious wake (`E_AGAIN`) preserves the wait tag across retry/teardown/slot-switch
//!     and prevents double-parking or clobbering an incoming reply cap; `deliver()` clears
//!     the tag on real completion and preserves it on spurious wake.
//!  6. Multi-threaded Dekker stress: racing `OP_RECV` / `OP_SEND` / `OP_NOTIFY_WAIT`
//!     against `teardown_task` leaves zero leaked waiters or queued senders.
#![allow(dead_code)]

extern crate alloc;
extern crate self as sex_pdx;

use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
use std::sync::{Arc, Barrier, Mutex};

pub const ERR_CAP_INVALID: u64 = 0xFFFF_FFFF_FFFF_FFE0;

#[path = "../crates/sex-pdx/src/endpoint.rs"]
pub mod endpoint;

pub mod capability {
    use crate::capability_table::ObjectCap;

    #[derive(Debug, Clone, Copy)]
    pub enum CapabilityData {
        Domain(u32),
        Endpoint(ObjectCap),
        Notification(ObjectCap),
        Reply(ObjectCap),
    }

    impl CapabilityData {
        pub const REPLY_TAG: u8 = 4;
        pub fn object_tag(&self) -> Option<(u8, ObjectCap)> {
            match *self {
                Self::Endpoint(c) => Some((2, c)),
                Self::Notification(c) => Some((3, c)),
                Self::Reply(c) => Some((Self::REPLY_TAG, c)),
                Self::Domain(_) => None,
            }
        }
        pub fn from_object_tag(tag: u8, cap: ObjectCap) -> Option<Self> {
            match tag {
                2 => Some(Self::Endpoint(cap)),
                3 => Some(Self::Notification(cap)),
                4 => Some(Self::Reply(cap)),
                _ => None,
            }
        }
    }

    #[derive(Debug, Clone, Copy)]
    pub struct Capability {
        pub id: u32,
        pub data: CapabilityData,
    }

    pub struct ProtectionDomain {
        pub id: u32,
        pub cap_table: *mut crate::capability_table::CapabilityTable,
        pub main_task: core::sync::atomic::AtomicPtr<crate::scheduler::Task>,
    }
}

#[path = "../kernel/src/capability_table.rs"]
pub mod capability_table;

pub mod interrupts {
    #[derive(Default, Debug, Clone, Copy)]
    pub struct SyscallRegs {
        pub rax: u64,
        pub rdi: u64,
        pub rsi: u64,
        pub rdx: u64,
        pub r10: u64,
        pub r8: u64,
    }
}

pub mod ipc {
    use crate::capability::ProtectionDomain;
    use std::sync::atomic::{AtomicPtr, Ordering};

    pub struct DomainRegistry {
        slots: [AtomicPtr<ProtectionDomain>; 64],
    }

    impl DomainRegistry {
        pub const fn new() -> Self {
            Self { slots: [const { AtomicPtr::new(core::ptr::null_mut()) }; 64] }
        }
        pub fn register(&self, pd: u32, dom: *mut ProtectionDomain) {
            self.slots[pd as usize].store(dom, Ordering::Release);
        }
        pub fn clear(&self, pd: u32) {
            self.slots[pd as usize].store(core::ptr::null_mut(), Ordering::Release);
        }
        pub fn get(&self, pd: u32) -> Option<&'static ProtectionDomain> {
            let p = self.slots.get(pd as usize)?.load(Ordering::Acquire);
            if p.is_null() { None } else { Some(unsafe { &*p }) }
        }
    }

    pub static DOMAIN_REGISTRY: DomainRegistry = DomainRegistry::new();
}

pub mod gate {
    use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
    pub static REVOKED_COUNT: AtomicUsize = AtomicUsize::new(0);
    pub static LAST_REVOKED_PD: AtomicU32 = AtomicU32::new(0);
    pub static LAST_INCARNATION_AT_REVOKE: AtomicU32 = AtomicU32::new(0);

    pub fn revoke_pd(pd: u32) {
        LAST_INCARNATION_AT_REVOKE.store(crate::capability_table::OBJECTS.incarnation(pd), Ordering::Release);
        LAST_REVOKED_PD.store(pd, Ordering::Release);
        REVOKED_COUNT.fetch_add(1, Ordering::AcqRel);
    }
}

pub mod core_local {
    use crate::capability::ProtectionDomain;
    use std::cell::Cell;

    thread_local! {
        static TL_CORE_ID: Cell<u32> = const { Cell::new(0) };
        static TL_PD: Cell<*const ProtectionDomain> = const { Cell::new(core::ptr::null()) };
    }

    pub struct CoreLocal {
        pub core_id: u32,
        pd: *const ProtectionDomain,
    }

    impl CoreLocal {
        pub fn set(core_id: u32, pd: *const ProtectionDomain) {
            TL_CORE_ID.with(|c| c.set(core_id));
            TL_PD.with(|p| p.set(pd));
        }
        pub fn get() -> Self {
            Self {
                core_id: TL_CORE_ID.with(Cell::get),
                pd: TL_PD.with(Cell::get),
            }
        }
        pub fn current_pd_ref(&self) -> &'static ProtectionDomain {
            unsafe { &*self.pd }
        }
    }
}

pub mod scheduler {
    use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};

    pub static HANDOFFS: AtomicU64 = AtomicU64::new(0);
    pub static UNPARKS: AtomicUsize = AtomicUsize::new(0);
    pub static CALL_UNPARKS: AtomicUsize = AtomicUsize::new(0);

    pub mod pair {
        use std::sync::atomic::{AtomicUsize, Ordering};
        pub static ANSWERS: AtomicUsize = AtomicUsize::new(0);
        pub fn note_answer(_task: *mut super::Task) {
            ANSWERS.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[derive(Default)]
    pub struct TaskContext {
        pub pd_id: u64,
        pub kstack_top: u64,
    }

    pub struct Task {
        pub context: TaskContext,
        pub ipc_v2: crate::ipc_v2::syscall::TaskIpc,
    }

    impl Task {
        pub fn new(pd_id: u32, frame: &mut [u64; 16]) -> Self {
            Self {
                context: TaskContext {
                    pd_id: pd_id as u64,
                    kstack_top: frame.as_mut_ptr() as u64,
                },
                ipc_v2: crate::ipc_v2::syscall::TaskIpc::new(),
            }
        }
    }

    pub struct CoreScheduler {
        pub current_task: AtomicPtr<Task>,
        pub handoff: AtomicBool,
    }

    impl CoreScheduler {
        pub const fn new() -> Self {
            Self {
                current_task: AtomicPtr::new(core::ptr::null_mut()),
                handoff: AtomicBool::new(false),
            }
        }
        pub fn arm_handoff(&self, on: bool) {
            self.handoff.store(on, Ordering::Relaxed);
        }
    }

    pub static SCHEDULERS: [CoreScheduler; 4] = [const { CoreScheduler::new() }; 4];

    pub fn unpark_for_call(_task: *mut Task) {
        CALL_UNPARKS.fetch_add(1, Ordering::Relaxed);
    }

    pub fn unpark_thread(task: *mut Task) {
        UNPARKS.fetch_add(1, Ordering::Relaxed);
        crate::hooks::fire_on_unpark(task);
    }

    pub static SIMULATE_SLEEP: AtomicBool = AtomicBool::new(false);
    pub struct Yielded;

    pub unsafe fn park_current_unless(_regs: *const crate::interrupts::SyscallRegs, ready: impl Fn() -> bool) {
        crate::hooks::fire_on_park();
        if !ready() && SIMULATE_SLEEP.load(Ordering::Acquire) {
            std::panic::resume_unwind(Box::new(Yielded));
        }
    }
}

/// Optional deterministic interleaving hooks invoked at exact concurrency seams
/// inside the instrumented `Endpoint`/`Notification` wrappers.
mod hooks {
    use std::cell::RefCell;

    type Hook = Box<dyn FnOnce()>;

    thread_local! {
        static AFTER_EP_SEND: RefCell<Option<Hook>> = RefCell::new(None);
        static BEFORE_EP_CANCEL_RECV: RefCell<Option<Hook>> = RefCell::new(None);
        static BEFORE_EP_CANCEL_SEND: RefCell<Option<Hook>> = RefCell::new(None);
        static BEFORE_NOTIF_WAIT: RefCell<Option<Hook>> = RefCell::new(None);
        static AFTER_NOTIF_WAIT: RefCell<Option<Hook>> = RefCell::new(None);
        static AFTER_NOTIF_POLL: RefCell<Option<Hook>> = RefCell::new(None);
        static AFTER_NOTIF_CANCEL_WAIT: RefCell<Option<Hook>> = RefCell::new(None);
        static ON_PARK: RefCell<Option<Hook>> = RefCell::new(None);
        static ON_UNPARK: RefCell<Option<Box<dyn FnOnce(*mut crate::scheduler::Task)>>> = RefCell::new(None);
    }

    pub fn set_after_notif_wait(f: impl FnOnce() + 'static) {
        AFTER_NOTIF_WAIT.with(|h| *h.borrow_mut() = Some(Box::new(f)));
    }
    pub fn fire_after_notif_wait() {
        if let Some(f) = AFTER_NOTIF_WAIT.with(|h| h.borrow_mut().take()) { f(); }
    }
    pub fn set_after_notif_poll(f: impl FnOnce() + 'static) {
        AFTER_NOTIF_POLL.with(|h| *h.borrow_mut() = Some(Box::new(f)));
    }
    pub fn fire_after_notif_poll() {
        if let Some(f) = AFTER_NOTIF_POLL.with(|h| h.borrow_mut().take()) { f(); }
    }
    pub fn set_after_notif_cancel_wait(f: impl FnOnce() + 'static) {
        AFTER_NOTIF_CANCEL_WAIT.with(|h| *h.borrow_mut() = Some(Box::new(f)));
    }
    pub fn fire_after_notif_cancel_wait() {
        if let Some(f) = AFTER_NOTIF_CANCEL_WAIT.with(|h| h.borrow_mut().take()) { f(); }
    }
    pub fn set_on_park(f: impl FnOnce() + 'static) {
        ON_PARK.with(|h| *h.borrow_mut() = Some(Box::new(f)));
    }
    pub fn fire_on_park() {
        if let Some(f) = ON_PARK.with(|h| h.borrow_mut().take()) { f(); }
    }

    pub fn set_on_unpark(f: impl FnOnce(*mut crate::scheduler::Task) + 'static) {
        ON_UNPARK.with(|h| *h.borrow_mut() = Some(Box::new(f)));
    }
    pub fn fire_on_unpark(t: *mut crate::scheduler::Task) {
        if let Some(f) = ON_UNPARK.with(|h| h.borrow_mut().take()) { f(t); }
    }

    pub fn set_after_ep_send(f: impl FnOnce() + 'static) {
        AFTER_EP_SEND.with(|h| *h.borrow_mut() = Some(Box::new(f)));
    }
    pub fn fire_after_ep_send() {
        if let Some(f) = AFTER_EP_SEND.with(|h| h.borrow_mut().take()) { f(); }
    }
    pub fn set_before_ep_cancel_recv(f: impl FnOnce() + 'static) {
        BEFORE_EP_CANCEL_RECV.with(|h| *h.borrow_mut() = Some(Box::new(f)));
    }
    pub fn fire_before_ep_cancel_recv() {
        if let Some(f) = BEFORE_EP_CANCEL_RECV.with(|h| h.borrow_mut().take()) { f(); }
    }
    pub fn set_before_ep_cancel_send(f: impl FnOnce() + 'static) {
        BEFORE_EP_CANCEL_SEND.with(|h| *h.borrow_mut() = Some(Box::new(f)));
    }
    pub fn fire_before_ep_cancel_send() {
        if let Some(f) = BEFORE_EP_CANCEL_SEND.with(|h| h.borrow_mut().take()) { f(); }
    }
    pub fn set_before_notif_wait(f: impl FnOnce() + 'static) {
        BEFORE_NOTIF_WAIT.with(|h| *h.borrow_mut() = Some(Box::new(f)));
    }
    pub fn fire_before_notif_wait() {
        if let Some(f) = BEFORE_NOTIF_WAIT.with(|h| h.borrow_mut().take()) { f(); }
    }
}

/// Transparently instrumented wrappers around the real `Endpoint` and `Notification`
/// state machines so every syscall test runs the exact production logic while asserting
/// exact lock/CAS counts per pool entry.
#[path = "../crates/sex-kernel-rules/src/ipc_v2"]
mod raw_ipc_v2 {
    pub type TaskId = u64;
    pub mod endpoint;
    pub mod notification;
    pub mod reply;
}

mod counters {
    use std::sync::atomic::{AtomicUsize, Ordering};
    pub static EP_SEND: AtomicUsize = AtomicUsize::new(0);
    pub static EP_RECV: AtomicUsize = AtomicUsize::new(0);
    pub static EP_CANCEL_RECV: AtomicUsize = AtomicUsize::new(0);
    pub static EP_CANCEL_SEND: AtomicUsize = AtomicUsize::new(0);
    pub static EP_CANCEL_SEND_IF: AtomicUsize = AtomicUsize::new(0);
    pub static EP_DETACH_TASK: AtomicUsize = AtomicUsize::new(0);
    pub static EP_CLOSE: AtomicUsize = AtomicUsize::new(0);
    pub static EP_WAITER: AtomicUsize = AtomicUsize::new(0);
    pub static NOTIF_SIGNAL: AtomicUsize = AtomicUsize::new(0);
    pub static NOTIF_WAIT: AtomicUsize = AtomicUsize::new(0);
    pub static NOTIF_CANCEL_WAIT: AtomicUsize = AtomicUsize::new(0);
    pub static NOTIF_WAITER: AtomicUsize = AtomicUsize::new(0);
    pub static NOTIF_POLL: AtomicUsize = AtomicUsize::new(0);

    pub fn reset() {
        for c in [
            &EP_SEND, &EP_RECV, &EP_CANCEL_RECV, &EP_CANCEL_SEND, &EP_CANCEL_SEND_IF,
            &EP_DETACH_TASK, &EP_CLOSE, &EP_WAITER, &NOTIF_SIGNAL, &NOTIF_WAIT,
            &NOTIF_CANCEL_WAIT, &NOTIF_WAITER, &NOTIF_POLL,
        ] {
            c.store(0, Ordering::SeqCst);
        }
    }

    pub fn ep_teardown_ops() -> usize {
        EP_CANCEL_RECV.load(Ordering::SeqCst)
            + EP_CANCEL_SEND.load(Ordering::SeqCst)
            + EP_CANCEL_SEND_IF.load(Ordering::SeqCst)
            + EP_DETACH_TASK.load(Ordering::SeqCst)
            + EP_CLOSE.load(Ordering::SeqCst)
            + EP_WAITER.load(Ordering::SeqCst)
    }

    pub fn notif_teardown_ops() -> usize {
        NOTIF_CANCEL_WAIT.load(Ordering::SeqCst)
            + NOTIF_WAITER.load(Ordering::SeqCst)
            + NOTIF_POLL.load(Ordering::SeqCst)
    }
}

#[path = "../kernel/src/ipc_v2"]
mod ipc_v2 {
    pub use crate::raw_ipc_v2::{reply, TaskId};

    pub mod endpoint {
        pub use crate::raw_ipc_v2::endpoint::{CallKind, RecvOutcome, Released, SendOutcome, Sender};
        use crate::counters;
        use std::sync::atomic::Ordering;

        pub struct Endpoint(crate::raw_ipc_v2::endpoint::Endpoint);
        impl Endpoint {
            pub const fn new() -> Self { Self(crate::raw_ipc_v2::endpoint::Endpoint::new()) }
            pub fn send(&self, s: Sender) -> SendOutcome {
                counters::EP_SEND.fetch_add(1, Ordering::Relaxed);
                let out = self.0.send(s);
                crate::hooks::fire_after_ep_send();
                out
            }
            pub fn recv(&self, r: super::TaskId) -> RecvOutcome {
                counters::EP_RECV.fetch_add(1, Ordering::Relaxed);
                self.0.recv(r)
            }
            pub fn cancel_recv(&self, r: super::TaskId) -> bool {
                crate::hooks::fire_before_ep_cancel_recv();
                counters::EP_CANCEL_RECV.fetch_add(1, Ordering::Relaxed);
                self.0.cancel_recv(r)
            }
            pub fn cancel_send(&self, t: super::TaskId) -> Option<Sender> {
                crate::hooks::fire_before_ep_cancel_send();
                counters::EP_CANCEL_SEND.fetch_add(1, Ordering::Relaxed);
                self.0.cancel_send(t)
            }
            pub fn cancel_send_if(&self, pred: impl FnMut(&Sender) -> bool) -> usize {
                counters::EP_CANCEL_SEND_IF.fetch_add(1, Ordering::Relaxed);
                self.0.cancel_send_if(pred)
            }
            pub fn detach_task(&self, t: super::TaskId) -> (bool, Option<Sender>) {
                counters::EP_DETACH_TASK.fetch_add(1, Ordering::Relaxed);
                self.0.detach_task(t)
            }
            pub fn waiter(&self) -> Option<super::TaskId> {
                counters::EP_WAITER.fetch_add(1, Ordering::Relaxed);
                self.0.waiter()
            }
            pub fn queued(&self) -> usize { self.0.queued() }
            pub fn close(&self, release: impl FnMut(Released)) -> usize {
                counters::EP_CLOSE.fetch_add(1, Ordering::Relaxed);
                self.0.close(release)
            }
            pub fn reopen(&self) -> bool { self.0.reopen() }
        }
    }

    pub mod notification {
        pub use crate::raw_ipc_v2::notification::{SignalOutcome, WaitOutcome};
        use crate::counters;
        use std::sync::atomic::Ordering;

        pub struct Notification(crate::raw_ipc_v2::notification::Notification);
        impl Notification {
            pub const fn new() -> Self { Self(crate::raw_ipc_v2::notification::Notification::new()) }
            pub fn signal(&self, bits: u64) -> SignalOutcome {
                counters::NOTIF_SIGNAL.fetch_add(1, Ordering::Relaxed);
                self.0.signal(bits)
            }
            pub fn wait(&self, t: super::TaskId) -> WaitOutcome {
                crate::hooks::fire_before_notif_wait();
                counters::NOTIF_WAIT.fetch_add(1, Ordering::Relaxed);
                let out = self.0.wait(t);
                crate::hooks::fire_after_notif_wait();
                out
            }
            pub fn poll(&self) -> u64 {
                counters::NOTIF_POLL.fetch_add(1, Ordering::Relaxed);
                let bits = self.0.poll();
                crate::hooks::fire_after_notif_poll();
                bits
            }
            pub fn cancel_wait(&self, t: super::TaskId) -> bool {
                counters::NOTIF_CANCEL_WAIT.fetch_add(1, Ordering::Relaxed);
                let ok = self.0.cancel_wait(t);
                if ok { crate::hooks::fire_after_notif_cancel_wait(); }
                ok
            }
            pub fn waiter(&self) -> Option<super::TaskId> {
                counters::NOTIF_WAITER.fetch_add(1, Ordering::Relaxed);
                self.0.waiter()
            }
        }
    }

    pub mod syscall;
}

use capability::{CapabilityData, ProtectionDomain};
use capability_table::{rights, CapabilityTable, OBJECTS};
use core_local::CoreLocal;
use endpoint::*;
use interrupts::SyscallRegs;
use ipc::DOMAIN_REGISTRY;
use ipc_v2::syscall::{
    deliver, endpoint_syscall, notify_syscall, release_dead, signal_bound, signal_target,
    teardown_pd, teardown_task, TaskIpc,
};
use scheduler::{Task, SCHEDULERS};

static TEST_LOCK: Mutex<()> = Mutex::new(());

struct TestPd {
    dom: Box<ProtectionDomain>,
    task: Box<Task>,
    _frame: Box<[u64; 16]>,
}

impl TestPd {
    fn new(id: u32) -> Self {
        let mut frame = Box::new([0u64; 16]);
        let table = CapabilityTable::new_boxed();
        let task = Box::new(Task::new(id, &mut frame));
        let dom = Box::new(ProtectionDomain {
            id,
            cap_table: table,
            main_task: AtomicPtr::new(core::ptr::null_mut()),
        });
        let mut s = Self { dom, task, _frame: frame };
        let tp = s.task_ptr();
        s.dom.main_task.store(tp, Ordering::Release);
        DOMAIN_REGISTRY.register(id, &mut *s.dom as *mut ProtectionDomain);
        s
    }

    fn task_ptr(&mut self) -> *mut Task { &mut *self.task as *mut Task }
    fn dom_ptr(&self) -> *const ProtectionDomain { &*self.dom as *const ProtectionDomain }

    fn activate(&mut self, core_id: u32) {
        CoreLocal::set(core_id, self.dom_ptr());
        SCHEDULERS[core_id as usize].current_task.store(self.task_ptr(), Ordering::Release);
    }

    fn insert_domain_cap(&self, target_pd: u32) -> u32 {
        unsafe { (*self.dom.cap_table).insert(CapabilityData::Domain(target_pd)) }
    }
}

impl Drop for TestPd {
    fn drop(&mut self) {
        let id = self.dom.id;
        teardown_pd(id, E_CLOSED);
        DOMAIN_REGISTRY.clear(id);
    }
}

fn call_ep(op: u64, slot: u32, rsi: u64, rdx: u64, r10: u64, r8: u64) -> (u64, SyscallRegs) {
    let mut regs = SyscallRegs {
        rax: 0,
        rdi: op | ((slot as u64) << 8),
        rsi,
        rdx,
        r10,
        r8,
    };
    let st = unsafe { endpoint_syscall(&mut regs) };
    (st, regs)
}

fn call_notify(op: u64, slot: u32, rsi: u64, rdx: u64, r10: u64) -> (u64, SyscallRegs) {
    let mut regs = SyscallRegs {
        rax: 0,
        rdi: op | ((slot as u64) << 8),
        rsi,
        rdx,
        r10,
        r8: 0,
    };
    let st = unsafe { notify_syscall(&mut regs) };
    (st, regs)
}

fn msg_info(label: u32) -> u64 {
    MessageInfo::new(label, 2, 0).unwrap().raw()
}

#[test]
fn task_ipc_size_unchanged_and_null_teardown_is_zero_cost() {
    let _g = TEST_LOCK.lock().unwrap();
    // `blocked_on: AtomicU16` sits inside the 6-byte padding between `parked` and `outbox`.
    assert_eq!(core::mem::size_of::<TaskIpc>(), 104);

    counters::reset();
    assert_eq!(teardown_task(core::ptr::null_mut(), E_CLOSED), 0);
    assert_eq!(counters::ep_teardown_ops(), 0);
    assert_eq!(counters::notif_teardown_ops(), 0);
}

#[test]
fn unblocked_task_teardown_performs_zero_lock_and_cas_ops() {
    let _g = TEST_LOCK.lock().unwrap();
    let mut srv = TestPd::new(10);
    srv.activate(0);
    let (st, r) = call_ep(OP_CREATE, 0, 0, 0, 0, 0);
    assert_eq!(st, 0);
    let ep_slot = r.rsi as u32;

    counters::reset();
    assert_eq!(teardown_task(srv.task_ptr(), E_CLOSED), 0);
    assert_eq!(counters::ep_teardown_ops(), 0, "unblocked task must touch 0 endpoints");
    assert_eq!(counters::notif_teardown_ops(), 0, "unblocked task must touch 0 notifications");

    assert_eq!(call_ep(OP_DESTROY, ep_slot, 0, 0, 0, 0).0, 0);
}

#[test]
fn blocked_receiver_sender_and_notification_teardown_are_strictly_o1() {
    let _g = TEST_LOCK.lock().unwrap();
    let mut srv = TestPd::new(11);
    let mut cli = TestPd::new(12);

    // Server creates endpoint & notification and grants CALL/READ to client.
    let cli_dom_cap = srv.insert_domain_cap(12);
    srv.activate(0);
    let (st, r) = call_ep(OP_CREATE, 0, 0, 0, 0, 0);
    assert_eq!(st, 0);
    let srv_ep = r.rsi as u32;
    let (st, r) = call_ep(OP_GRANT, srv_ep, cli_dom_cap as u64, rights::CALL as u64, 0xBEEF, 0);
    assert_eq!(st, 0);
    let cli_ep = r.rsi as u32;

    let (st, r) = call_notify(OP_CREATE, 0, 0, 0, 0);
    assert_eq!(st, 0);
    let srv_n = r.rsi as u32;

    // 1. Server parks in OP_RECV -> returns E_AGAIN (spurious wake in host shim) while still parked.
    let (st, _) = call_ep(OP_RECV, srv_ep, 0, 0, 0, 0);
    assert_eq!(st, E_AGAIN);

    counters::reset();
    assert_eq!(teardown_task(srv.task_ptr(), E_RESTARTED), 0);
    assert_eq!(counters::EP_CANCEL_RECV.load(Ordering::SeqCst), 1, "exactly 1 lockless cancel_recv");
    assert_eq!(counters::EP_CANCEL_SEND.load(Ordering::SeqCst), 0, "0 spinlock cancel_send");
    assert_eq!(counters::EP_DETACH_TASK.load(Ordering::SeqCst), 0);
    assert_eq!(counters::notif_teardown_ops(), 0);

    // 2. Client queues in OP_CALL (server not parked) -> teardown detaches exact sender slot.
    cli.activate(0);
    let (st, _) = call_ep(OP_CALL, cli_ep, msg_info(1), 0x11, 0x22, 0);
    assert_eq!(st, E_AGAIN);

    counters::reset();
    assert_eq!(teardown_task(cli.task_ptr(), E_CLOSED), 0);
    assert_eq!(counters::EP_CANCEL_SEND.load(Ordering::SeqCst), 1, "exactly 1 targeted cancel_send");
    assert_eq!(counters::EP_CANCEL_RECV.load(Ordering::SeqCst), 0);
    assert_eq!(counters::notif_teardown_ops(), 0);

    // Verify endpoint queue is now completely empty: server OP_RECV parks instead of getting stale msg.
    srv.activate(0);
    assert_eq!(call_ep(OP_RECV, srv_ep, 0, 0, 0, 0).0, E_AGAIN);
    assert_eq!(teardown_task(srv.task_ptr(), E_CLOSED), 0);

    // 3. Server parks on notification -> teardown touches ONLY 1 lockless cancel_wait.
    let (st, _) = call_notify(OP_NOTIFY_WAIT, srv_n, 0, 0, 0);
    assert_eq!(st, E_AGAIN);

    counters::reset();
    assert_eq!(teardown_task(srv.task_ptr(), E_RESTARTED), 0);
    assert_eq!(counters::NOTIF_CANCEL_WAIT.load(Ordering::SeqCst), 1, "exactly 1 lockless cancel_wait");
    assert_eq!(counters::ep_teardown_ops(), 0);

    // Subsequent teardown on now-unblocked task does 0 ops.
    counters::reset();
    assert_eq!(teardown_task(srv.task_ptr(), E_RESTARTED), 0);
    assert_eq!(counters::ep_teardown_ops(), 0);
    assert_eq!(counters::notif_teardown_ops(), 0);

    assert_eq!(call_ep(OP_DESTROY, srv_ep, 0, 0, 0, 0).0, 0);
    assert_eq!(call_notify(OP_DESTROY, srv_n, 0, 0, 0).0, 0);
}

#[test]
fn teardown_pd_skips_empty_slots_wakes_foreign_clients_and_revokes_gate() {
    let _g = TEST_LOCK.lock().unwrap();
    let mut srv = TestPd::new(13);
    let mut cli1 = TestPd::new(14);
    let mut cli2 = TestPd::new(15);

    let d14 = srv.insert_domain_cap(14);
    let d15 = srv.insert_domain_cap(15);
    srv.activate(0);
    let srv_ep = call_ep(OP_CREATE, 0, 0, 0, 0, 0).1.rsi as u32;
    let srv_n = call_notify(OP_CREATE, 0, 0, 0, 0).1.rsi as u32;
    let cli1_ep = call_ep(OP_GRANT, srv_ep, d14 as u64, rights::CALL as u64, 1, 0).1.rsi as u32;
    let cli2_n = call_notify(OP_GRANT, srv_n, d15 as u64, rights::READ as u64, 0).1.rsi as u32;

    // Foreign endpoint owned by cli1; srv has no wait on it, only 1 extra allocated slot total.
    cli1.activate(0);
    let foreign_ep = call_ep(OP_CREATE, 0, 0, 0, 0, 0).1.rsi as u32;
    // cli1 queues a call on srv's endpoint.
    assert_eq!(call_ep(OP_CALL, cli1_ep, msg_info(9), 7, 8, 0).0, E_AGAIN);
    // cli2 waits on srv's notification.
    cli2.activate(0);
    assert_eq!(call_notify(OP_NOTIFY_WAIT, cli2_n, 0, 0, 0).0, E_AGAIN);

    let inc_before = OBJECTS.incarnation(13);
    let rev_before = gate::REVOKED_COUNT.load(Ordering::SeqCst);
    counters::reset();

    let woken = teardown_pd(13, E_RESTARTED);
    assert_eq!(woken, 2, "must wake foreign endpoint caller + foreign notification waiter");

    // Empty slots (126 endpoints, 127 notifications) must NOT be touched at all!
    assert_eq!(counters::EP_CLOSE.load(Ordering::SeqCst), 1, "only srv's 1 owned endpoint closed");
    assert_eq!(counters::EP_CANCEL_SEND_IF.load(Ordering::SeqCst), 1, "only cli1's 1 live foreign endpoint scanned, NOT 126 empty slots");
    assert_eq!(counters::EP_WAITER.load(Ordering::SeqCst), 1, "only 1 live foreign endpoint checked");
    assert_eq!(counters::NOTIF_WAITER.load(Ordering::SeqCst), 1, "only srv's 1 allocated notification touched");

    // Gate revocation happened strictly AFTER OBJECTS.end_incarnation(13).
    assert_eq!(gate::REVOKED_COUNT.load(Ordering::SeqCst), rev_before + 1);
    assert_eq!(gate::LAST_REVOKED_PD.load(Ordering::SeqCst), 13);
    assert_eq!(gate::LAST_INCARNATION_AT_REVOKE.load(Ordering::SeqCst), inc_before + 1);

    // Released clients receive E_RESTARTED and have their wait tags cleared (0 teardown ops).
    cli1.activate(0);
    assert_eq!(call_ep(OP_WAIT, 0, 0, 0, 0, 0).0, E_RESTARTED);
    counters::reset();
    assert_eq!(teardown_task(cli1.task_ptr(), E_CLOSED), 0);
    assert_eq!(counters::ep_teardown_ops(), 0);

    cli2.activate(0);
    assert_eq!(call_ep(OP_WAIT, 0, 0, 0, 0, 0).0, E_RESTARTED);
    counters::reset();
    assert_eq!(teardown_task(cli2.task_ptr(), E_CLOSED), 0);
    assert_eq!(counters::notif_teardown_ops(), 0);

    cli1.activate(0);
    assert_eq!(call_ep(OP_DESTROY, foreign_ep, 0, 0, 0, 0).0, 0);
}

#[test]
fn spurious_wake_resume_hostile_switch_and_deliver_tag_lifecycle() {
    let _g = TEST_LOCK.lock().unwrap();
    let mut srv = TestPd::new(16);
    let mut cli = TestPd::new(17);

    let d17 = srv.insert_domain_cap(17);
    srv.activate(0);
    let ep1 = call_ep(OP_CREATE, 0, 0, 0, 0, 0).1.rsi as u32;
    let ep2 = call_ep(OP_CREATE, 0, 0, 0, 0, 0).1.rsi as u32;
    let cli_ep1 = call_ep(OP_GRANT, ep1, d17 as u64, rights::CALL as u64, 0xCAFE, 0).1.rsi as u32;

    // 1. Server parks on ep1, gets spurious E_AGAIN; caller sends -> rendezvous completes server.
    assert_eq!(call_ep(OP_RECV, ep1, 0, 0, 0, 0).0, E_AGAIN);
    cli.activate(0);
    assert_eq!(call_ep(OP_CALL, cli_ep1, msg_info(42), 111, 222, 0).0, E_AGAIN);

    // Server retries OP_RECV(ep1): must receive caller's message WITHOUT re-parking on ep1!
    srv.activate(0);
    let (st, r) = call_ep(OP_RECV, ep1, 0, 0, 0, 0);
    assert_eq!(st, 0);
    assert_eq!(r.rdi, 0xCAFE);
    assert_eq!(r.rdx, 111);
    assert_eq!(r.r10, 222);

    // Reply completes caller; neither server nor client holds a stale wait tag.
    assert_eq!(call_ep(OP_REPLY, 0, msg_info(43), 333, 444, 0).0, 0);
    cli.activate(0);
    let (st, r) = call_ep(OP_WAIT, 0, 0, 0, 0, 0);
    assert_eq!(st, 0);
    assert_eq!(r.rdx, 333);

    // 2. Hostile slot switch after spurious E_AGAIN: server parks on ep1, ignores E_AGAIN,
    //    and immediately calls OP_RECV(ep2). ep1 must be detached (no leaked waiter / E_BUSY).
    srv.activate(0);
    assert_eq!(call_ep(OP_RECV, ep1, 0, 0, 0, 0).0, E_AGAIN);
    assert_eq!(call_ep(OP_RECV, ep2, 0, 0, 0, 0).0, E_AGAIN);
    // Another task (cli) can now recv on ep1? Grant RECEIVE to prove ep1 is not E_BUSY.
    let cli_ep1_rx = call_ep(OP_GRANT, ep1, d17 as u64, rights::RECEIVE as u64, 0, 0).1.rsi as u32;
    cli.activate(0);
    assert_eq!(call_ep(OP_RECV, cli_ep1_rx, 0, 0, 0, 0).0, E_AGAIN, "ep1 must not be E_BUSY after srv switched to ep2");
    assert_eq!(teardown_task(cli.task_ptr(), E_CLOSED), 0);
    assert_eq!(teardown_task(srv.task_ptr(), E_CLOSED), 0);

    // 3. `deliver()` after real sleep: clears blocked_on on real completion, preserves on spurious wake.
    srv.activate(0);
    assert_eq!(call_ep(OP_RECV, ep1, 0, 0, 0, 0).0, E_AGAIN);
    // Simulate real sleep + spurious wake inside deliver(): parked=true, ready=false -> tag preserved.
    let srv_ptr = srv.task_ptr();
    let frame_ptr = unsafe { (*srv_ptr).context.kstack_top as *mut u64 };
    unsafe { *frame_ptr = E_AGAIN; }
    // Park via normal flow: set up a real completion while parked.
    cli.activate(0);
    assert_eq!(call_ep(OP_SEND, cli_ep1, msg_info(7), 99, 0, 0).0, 0);
    // Manually test deliver on a parked task: wait() already ran without blocking because shim returns,
    // so verify `OP_WAIT` consumes ready and clears blocked_on.
    srv.activate(0);
    let (st, r) = call_ep(OP_WAIT, 0, 0, 0, 0, 0);
    assert_eq!(st, 0);
    assert_eq!(r.rdx, 99);
    counters::reset();
    assert_eq!(teardown_task(srv_ptr, E_CLOSED), 0);
    assert_eq!(counters::ep_teardown_ops(), 0, "OP_WAIT must clear blocked_on");

    // Directly verify real sleep -> deliver() path via simulated yield_and_switch unwind.
    // Case A: spurious wake inside deliver() (ready == false) MUST preserve blocked_on.
    scheduler::SIMULATE_SLEEP.store(true, Ordering::Release);
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = call_ep(OP_RECV, ep1, 0, 0, 0, 0);
    }));
    scheduler::SIMULATE_SLEEP.store(false, Ordering::Release);
    assert!(unsafe { (*srv_ptr).ipc_v2.waiting() }, "task must be parked");
    unsafe { *frame_ptr = E_AGAIN; }
    unsafe { deliver(srv_ptr); }
    assert_eq!(unsafe { *frame_ptr }, E_AGAIN, "spurious deliver leaves E_AGAIN");
    // Still parked on ep1: teardown_task must execute 1 targeted cancel_recv.
    counters::reset();
    assert_eq!(teardown_task(srv_ptr, E_CLOSED), 0);
    assert_eq!(counters::EP_CANCEL_RECV.load(Ordering::SeqCst), 1, "spurious deliver must preserve blocked_on");
    assert_eq!(counters::EP_CANCEL_SEND.load(Ordering::SeqCst), 0);

    // Case B: real completion inside deliver() (ready == true) MUST write frame AND clear blocked_on.
    scheduler::SIMULATE_SLEEP.store(true, Ordering::Release);
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = call_ep(OP_RECV, ep1, 0, 0, 0, 0);
    }));
    scheduler::SIMULATE_SLEEP.store(false, Ordering::Release);
    cli.activate(0);
    assert_eq!(call_ep(OP_SEND, cli_ep1, msg_info(88), 777, 888, 0).0, 0);
    srv.activate(0);
    unsafe { deliver(srv_ptr); }
    assert_eq!(unsafe { *frame_ptr }, 0);
    assert_eq!(unsafe { *frame_ptr.add(6) }, 0xCAFE);
    assert_eq!(unsafe { *frame_ptr.add(3) }, 777);
    assert_eq!(unsafe { *frame_ptr.add(9) }, 888);
    counters::reset();
    assert_eq!(teardown_task(srv_ptr, E_CLOSED), 0);
    assert_eq!(counters::ep_teardown_ops(), 0, "real deliver must clear blocked_on");

    assert_eq!(call_ep(OP_DESTROY, ep1, 0, 0, 0, 0).0, 0);
    assert_eq!(call_ep(OP_DESTROY, ep2, 0, 0, 0, 0).0, 0);
}

#[test]
fn non_blocking_outcomes_clear_wait_tag_and_teardown_pd_cleans_foreign_workers() {
    let _g = TEST_LOCK.lock().unwrap();
    let mut owner = TestPd::new(22);
    let mut peer = TestPd::new(23);
    let d23 = owner.insert_domain_cap(23);

    owner.activate(0);
    let ep = call_ep(OP_CREATE, 0, 0, 0, 0, 0).1.rsi as u32;
    let n = call_notify(OP_CREATE, 0, 0, 0, 0).1.rsi as u32;
    let peer_ep = call_ep(OP_GRANT, ep, d23 as u64, (rights::CALL | rights::RECEIVE) as u64, 0, 0).1.rsi as u32;
    let peer_n = call_notify(OP_GRANT, n, d23 as u64, (rights::READ | rights::WRITE) as u64, 0).1.rsi as u32;

    // 1a. E_BUSY on endpoint recv clears peer's blocked_on.
    assert_eq!(call_ep(OP_RECV, ep, 0, 0, 0, 0).0, E_AGAIN);
    peer.activate(0);
    assert_eq!(call_ep(OP_RECV, peer_ep, 0, 0, 0, 0).0, E_BUSY);
    counters::reset();
    assert_eq!(teardown_task(peer.task_ptr(), E_CLOSED), 0);
    assert_eq!(counters::ep_teardown_ops(), 0);

    // 1b. E_BUSY on notification wait clears peer's blocked_on (switching owner to `n` detaches `ep`).
    owner.activate(0);
    assert_eq!(call_notify(OP_NOTIFY_WAIT, n, 0, 0, 0).0, E_AGAIN);
    peer.activate(0);
    assert_eq!(call_notify(OP_NOTIFY_WAIT, peer_n, 0, 0, 0).0, E_BUSY);
    counters::reset();
    assert_eq!(teardown_task(peer.task_ptr(), E_CLOSED), 0);
    assert_eq!(counters::notif_teardown_ops(), 0);

    // 2. Notification Ready path clears blocked_on; signal wakes parked waiter cleanly.
    assert_eq!(call_notify(OP_SIGNAL, peer_n, 0x55, 0, 0).0, 0);
    owner.activate(0);
    assert_eq!(call_ep(OP_WAIT, 0, 0, 0, 0, 0).0, 0);
    counters::reset();
    assert_eq!(teardown_task(owner.task_ptr(), E_CLOSED), 0);
    assert_eq!(counters::ep_teardown_ops(), 0);
    assert_eq!(counters::notif_teardown_ops(), 0);

    peer.activate(0);
    assert_eq!(call_notify(OP_SIGNAL, peer_n, 0xAA, 0, 0).0, 0);
    let (st, r) = call_notify(OP_NOTIFY_WAIT, peer_n, 0, 0, 0);
    assert_eq!(st, 0);
    assert_eq!(r.rsi, 0xAA);
    counters::reset();
    assert_eq!(teardown_task(peer.task_ptr(), E_CLOSED), 0);
    assert_eq!(counters::notif_teardown_ops(), 0);

    // 3. Non-main worker tasks belonging to PD 23 blocked on owner's foreign ep & notification
    //    must be detached AND have their blocked_on cleared by `teardown_pd(23)`.
    let mut w1_frame = Box::new([0u64; 16]);
    let mut w1 = Box::new(Task::new(23, &mut w1_frame));
    let mut w2_frame = Box::new([0u64; 16]);
    let mut w2 = Box::new(Task::new(23, &mut w2_frame));
    let w1_ptr = &mut *w1 as *mut Task;
    let w2_ptr = &mut *w2 as *mut Task;

    CoreLocal::set(0, peer.dom_ptr());
    SCHEDULERS[0].current_task.store(w1_ptr, Ordering::Release);
    assert_eq!(call_ep(OP_CALL, peer_ep, msg_info(1), 1, 2, 0).0, E_AGAIN);
    SCHEDULERS[0].current_task.store(w2_ptr, Ordering::Release);
    assert_eq!(call_notify(OP_NOTIFY_WAIT, peer_n, 0, 0, 0).0, E_AGAIN);

    assert_eq!(teardown_pd(0, E_CLOSED), 0);
    let _ = teardown_pd(23, E_RESTARTED);

    // Both foreign workers were detached AND had their wait tags cleared (0 teardown ops!).
    counters::reset();
    assert_eq!(teardown_task(w1_ptr, E_CLOSED), 0);
    assert_eq!(teardown_task(w2_ptr, E_CLOSED), 0);
    assert_eq!(counters::ep_teardown_ops(), 0, "teardown_pd must clear worker ep wait tag");
    assert_eq!(counters::notif_teardown_ops(), 0, "teardown_pd must clear worker notif wait tag");

    // Verify owner's ep queue & notification are completely clean.
    owner.activate(0);
    assert_eq!(call_ep(OP_RECV, ep, 0, 0, 0, 0).0, E_AGAIN);
    assert_eq!(call_notify(OP_NOTIFY_WAIT, n, 0, 0, 0).0, E_AGAIN);
    assert_eq!(teardown_task(owner.task_ptr(), E_CLOSED), 0);
    assert_eq!(call_ep(OP_DESTROY, ep, 0, 0, 0, 0).0, 0);
    assert_eq!(call_notify(OP_DESTROY, n, 0, 0, 0).0, 0);
}

#[test]
fn send_full_release_dead_and_signal_bound_work_cleanly() {
    let _g = TEST_LOCK.lock().unwrap();
    let mut srv = TestPd::new(24);
    let cli = TestPd::new(25);
    let d25 = srv.insert_domain_cap(25);

    srv.activate(0);
    let ep = call_ep(OP_CREATE, 0, 0, 0, 0, 0).1.rsi as u32;
    let n = call_notify(OP_CREATE, 0, 0, 0, 0).1.rsi as u32;
    let cli_ep = call_ep(OP_GRANT, ep, d25 as u64, rights::CALL as u64, 1, 0).1.rsi as u32;

    // 1. Signal bound wakes a notification waiter and rejects stale generation / OOB entry.
    let (n_entry, n_obj, n_gen) = signal_target(n).unwrap();
    assert_eq!(call_notify(OP_NOTIFY_WAIT, n, 0, 0, 0).0, E_AGAIN);
    assert!(signal_bound(n_entry, n_obj, n_gen, 0x10));
    let (st, r) = call_ep(OP_WAIT, 0, 0, 0, 0, 0);
    assert_eq!(st, 0);
    assert_eq!(r.rsi, 0x10);
    assert!(!signal_bound(999, n_obj, n_gen, 1), "OOB entry must return false");

    // 2. Fill all 16 queue slots with 16 distinct worker tasks; 17th gets E_FULL with cleared tag.
    let mut frames: Vec<Box<[u64; 16]>> = (0..17).map(|_| Box::new([0u64; 16])).collect();
    let mut workers: Vec<Box<Task>> = frames.iter_mut().map(|f| Box::new(Task::new(25, f))).collect();
    CoreLocal::set(0, cli.dom_ptr());
    for w in &mut workers[..16] {
        SCHEDULERS[0].current_task.store(&mut **w as *mut Task, Ordering::Release);
        assert_eq!(call_ep(OP_SEND, cli_ep, msg_info(1), 0, 0, 0).0, E_AGAIN);
    }
    let w17 = &mut *workers[16] as *mut Task;
    SCHEDULERS[0].current_task.store(w17, Ordering::Release);
    assert_eq!(call_ep(OP_SEND, cli_ep, msg_info(1), 0, 0, 0).0, E_FULL);
    counters::reset();
    assert_eq!(teardown_task(w17, E_CLOSED), 0);
    assert_eq!(counters::ep_teardown_ops(), 0, "E_FULL must clear blocked_on");

    // 3. `release_dead()` closes orphaned objects (after OBJECTS.end_incarnation without teardown_pd),
    //    wakes all 16 queued callers with E_CLOSED, and clears their wait tags.
    OBJECTS.end_incarnation(24);
    assert!(!signal_bound(n_entry, n_obj, n_gen, 1), "dead notification must reject signal_bound");
    release_dead();
    counters::reset();
    for w in &mut workers[..16] {
        let wp = &mut **w as *mut Task;
        SCHEDULERS[0].current_task.store(wp, Ordering::Release);
        assert_eq!(call_ep(OP_WAIT, 0, 0, 0, 0, 0).0, E_CLOSED);
        assert_eq!(teardown_task(wp, E_CLOSED), 0);
    }
    assert_eq!(counters::ep_teardown_ops(), 0, "release_dead must clear all released tags");
}

#[test]
fn p0_1_close_entry_complete_before_clear_tag_prevents_stale_ready_on_next_endpoint() {
    let _g = TEST_LOCK.lock().unwrap();
    let mut srv1 = TestPd::new(26);
    let mut srv2 = TestPd::new(27);
    let mut cli = TestPd::new(28);
    let d28_a = srv1.insert_domain_cap(28);
    let d28_b = srv2.insert_domain_cap(28);

    srv1.activate(0);
    let ep1 = call_ep(OP_CREATE, 0, 0, 0, 0, 0).1.rsi as u32;
    let cli_ep1 = call_ep(OP_GRANT, ep1, d28_a as u64, rights::CALL as u64, 1, 0).1.rsi as u32;
    let cli_ep1_rx = call_ep(OP_GRANT, ep1, d28_a as u64, rights::RECEIVE as u64, 0, 0).1.rsi as u32;

    srv2.activate(0);
    let ep2 = call_ep(OP_CREATE, 0, 0, 0, 0, 0).1.rsi as u32;
    let cli_ep2 = call_ep(OP_GRANT, ep2, d28_b as u64, rights::CALL as u64, 2, 0).1.rsi as u32;

    // Interleaving A: `close_entry(ep1)` runs AFTER `ENDPOINTS[ep1].send()` queues `cli`
    // and BEFORE `park_or_abort` checks `blocked_on`. Because `complete()` runs BEFORE
    // `clear_tag()`, `park_or_abort` MUST synchronously drain `E_RESTARTED` (never E_AGAIN
    // with a lingering stale `ready = true`).
    cli.activate(0);
    hooks::set_after_ep_send(move || {
        assert_eq!(teardown_pd(26, E_RESTARTED), 1);
    });
    assert_eq!(call_ep(OP_CALL, cli_ep1, msg_info(1), 10, 20, 0).0, E_RESTARTED);

    // Now `cli` immediately calls healthy `ep2`: must queue cleanly (E_AGAIN, NOT stale
    // ready) and leave zero dangling sender after teardown!
    assert_eq!(call_ep(OP_CALL, cli_ep2, msg_info(2), 30, 40, 0).0, E_AGAIN);
    counters::reset();
    assert_eq!(teardown_task(cli.task_ptr(), E_CLOSED), 0);
    assert_eq!(counters::EP_CANCEL_SEND.load(Ordering::SeqCst), 1, "cli must be cleanly tracked on ep2");
    srv2.activate(0);
    assert_eq!(call_ep(OP_RECV, ep2, 0, 0, 0, 0).0, E_AGAIN, "ep2 queue must have zero dangling sender");
    assert_eq!(teardown_task(srv2.task_ptr(), E_CLOSED), 0);

    // Interleaving B: `cli` parks on a fresh ep1b -> spurious E_AGAIN -> srv1b closes ep1b
    // while `cli` is in Ring 3 -> `cli` retries OP_RECV(ep1b) which sees E_CLOSED ->
    // `begin_wait` MUST drain the pending `E_RESTARTED` from `ready` so the next `OP_CALL(ep2)`
    // sees `ready == false` and never leaves a dangling sender in `ep2`.
    let mut srv1b = TestPd::new(29);
    let d28_c = srv1b.insert_domain_cap(28);
    srv1b.activate(0);
    let ep1b = call_ep(OP_CREATE, 0, 0, 0, 0, 0).1.rsi as u32;
    let cli_ep1b_rx = call_ep(OP_GRANT, ep1b, d28_c as u64, rights::RECEIVE as u64, 0, 0).1.rsi as u32;

    cli.activate(0);
    assert_eq!(call_ep(OP_RECV, cli_ep1b_rx, 0, 0, 0, 0).0, E_AGAIN);
    assert_eq!(teardown_pd(29, E_RESTARTED), 1);
    // Retrying closed ep1b drains `ready` and returns the exact `E_RESTARTED` status.
    assert_eq!(call_ep(OP_RECV, cli_ep1b_rx, 0, 0, 0, 0).0, E_RESTARTED);
    // Subsequent OP_CALL on healthy ep2 queues cleanly and detaches cleanly (no stale ready).
    assert_eq!(call_ep(OP_CALL, cli_ep2, msg_info(3), 50, 60, 0).0, E_AGAIN);
    counters::reset();
    assert_eq!(teardown_task(cli.task_ptr(), E_CLOSED), 0);
    assert_eq!(counters::EP_CANCEL_SEND.load(Ordering::SeqCst), 1);
    srv2.activate(0);
    assert_eq!(call_ep(OP_RECV, ep2, 0, 0, 0, 0).0, E_AGAIN, "ep2 must have zero dangling sender");
    assert_eq!(teardown_task(srv2.task_ptr(), E_CLOSED), 0);

    // Interleaving C: Prove deterministically that `complete()` runs STRICTLY BEFORE
    // `clear_tag()` inside `close_entry()`'s shared `wake` closure. Using a notification
    // (whose `cancel_wait` is lock-free, so probing inside `unpark_thread` never re-enters
    // an endpoint spinlock): at the instant `complete()` invokes `unpark_thread`,
    // `blocked_on` MUST still hold the notification wait tag (`NOTIF_CANCEL_WAIT == 1`).
    // Moving `clear_tag` before `complete` would drop this count to 0 and fail immediately.
    let mut srv1c = TestPd::new(35);
    let d28_d = srv1c.insert_domain_cap(28);
    srv1c.activate(0);
    let n1c = call_notify(OP_CREATE, 0, 0, 0, 0).1.rsi as u32;
    let cli_n1c = call_notify(OP_GRANT, n1c, d28_d as u64, rights::READ as u64, 0).1.rsi as u32;
    cli.activate(0);
    assert_eq!(call_notify(OP_NOTIFY_WAIT, cli_n1c, 0, 0, 0).0, E_AGAIN);
    let probe_cancel_waits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let probe_clone = probe_cancel_waits.clone();
    hooks::set_on_unpark(move |task| {
        counters::reset();
        let _ = teardown_task(task, E_CLOSED);
        probe_clone.store(counters::NOTIF_CANCEL_WAIT.load(Ordering::SeqCst), Ordering::SeqCst);
    });
    assert_eq!(teardown_pd(35, E_RESTARTED), 1);
    assert_eq!(
        probe_cancel_waits.load(Ordering::SeqCst),
        1,
        "complete() must run strictly BEFORE clear_tag() in close_entry()"
    );

    // Unused ep1_rx capability on dead ep1 cleanly returns E_CLOSED with ready == false.
    cli.activate(0);
    assert_eq!(call_ep(OP_RECV, cli_ep1_rx, 0, 0, 0, 0).0, E_CLOSED);

    srv2.activate(0);
    assert_eq!(call_ep(OP_DESTROY, ep2, 0, 0, 0, 0).0, 0);
}

#[test]
fn p0_2_arm_wait_aborts_on_peer_claim_and_send_guards_stale_ready() {
    let _g = TEST_LOCK.lock().unwrap();
    let mut srv = TestPd::new(30);
    let mut cli = TestPd::new(31);
    let mut peer = TestPd::new(32);
    let d31 = srv.insert_domain_cap(31);
    let d32 = srv.insert_domain_cap(32);

    srv.activate(0);
    let ep1 = call_ep(OP_CREATE, 0, 0, 0, 0, 0).1.rsi as u32;
    let ep2 = call_ep(OP_CREATE, 0, 0, 0, 0, 0).1.rsi as u32;
    let n2 = call_notify(OP_CREATE, 0, 0, 0, 0).1.rsi as u32;
    let cli_ep1_call = call_ep(OP_GRANT, ep1, d31 as u64, rights::CALL as u64, 0xABCD, 0).1.rsi as u32;
    let cli_ep2_rx = call_ep(OP_GRANT, ep2, d31 as u64, rights::RECEIVE as u64, 0, 0).1.rsi as u32;
    let cli_n2_rd = call_notify(OP_GRANT, n2, d31 as u64, rights::READ as u64, 0).1.rsi as u32;
    let peer_ep2_rx = call_ep(OP_GRANT, ep2, d32 as u64, rights::RECEIVE as u64, 0, 0).1.rsi as u32;
    let srv_ep2_call = call_ep(OP_DERIVE, ep2, 0, rights::CALL as u64, 0x77, 0).1.rsi as u32;

    let cli_task = cli.task_ptr() as usize;
    let cli_dom = cli.dom_ptr() as usize;
    let srv_task = srv.task_ptr() as usize;
    let srv_dom = srv.dom_ptr() as usize;

    // Case 2A: `srv` parks in OP_RECV(ep1) -> E_AGAIN -> `srv` switches to OP_RECV(ep2).
    // Right before `arm_wait` calls `cancel_recv` on ep1, `cli` claims `srv` via OP_CALL(ep1)!
    // `arm_wait` MUST detect `detach_tag == false`, MUST NOT enqueue `srv` on ep2,
    // MUST preserve `cli`'s ReplyCap (not send E_GONE), and MUST drain `cli`'s message.
    assert_eq!(call_ep(OP_RECV, ep1, 0, 0, 0, 0).0, E_AGAIN);
    counters::reset();
    hooks::set_before_ep_cancel_recv(move || {
        CoreLocal::set(1, cli_dom as *const ProtectionDomain);
        SCHEDULERS[1].current_task.store(cli_task as *mut Task, Ordering::Release);
        assert_eq!(call_ep(OP_CALL, cli_ep1_call, msg_info(99), 123, 456, 0).0, E_AGAIN);
        CoreLocal::set(0, srv_dom as *const ProtectionDomain);
        SCHEDULERS[0].current_task.store(srv_task as *mut Task, Ordering::Release);
    });
    let (st, r) = call_ep(OP_RECV, ep2, 0, 0, 0, 0);
    assert_eq!(st, 0, "must drain cli's rendezvous message instead of enqueueing on ep2");
    assert_eq!(r.rdi, 0xABCD);
    assert_eq!(r.rdx, 123);
    assert_eq!(r.r10, 456);
    assert_eq!(counters::EP_RECV.load(Ordering::SeqCst), 0, "MUST NOT touch ep2.recv when old claim failed");
    // Prove ep2 has zero dangling waiter (peer can recv on ep2 without E_BUSY).
    peer.activate(0);
    assert_eq!(call_ep(OP_RECV, peer_ep2_rx, 0, 0, 0, 0).0, E_AGAIN);
    assert_eq!(teardown_task(peer.task_ptr(), E_CLOSED), 0);
    // Prove cli's ReplyCap survived intact: srv replies and cli gets the reply (not E_GONE!).
    srv.activate(0);
    assert_eq!(call_ep(OP_REPLY, 0, msg_info(100), 789, 0, 0).0, 0);
    cli.activate(0);
    let (st, r) = call_ep(OP_WAIT, 0, 0, 0, 0, 0);
    assert_eq!(st, 0);
    assert_eq!(r.rdx, 789);

    // Case 2B: `srv` parks in OP_RECV(ep1) -> E_AGAIN -> `srv` calls OP_CALL(ep2).
    // Right before `arm_wait` calls `cancel_recv` on ep1, `cli` claims `srv` via OP_CALL(ep1)!
    // `send(ep2)` MUST abort with E_BUSY, MUST NOT enqueue `srv` on ep2, and MUST keep
    // `cli`'s message + ReplyCap intact for OP_WAIT + OP_REPLY.
    srv.activate(0);
    assert_eq!(call_ep(OP_RECV, ep1, 0, 0, 0, 0).0, E_AGAIN);
    counters::reset();
    hooks::set_before_ep_cancel_recv(move || {
        CoreLocal::set(1, cli_dom as *const ProtectionDomain);
        SCHEDULERS[1].current_task.store(cli_task as *mut Task, Ordering::Release);
        assert_eq!(call_ep(OP_CALL, cli_ep1_call, msg_info(7), 11, 22, 0).0, E_AGAIN);
        CoreLocal::set(0, srv_dom as *const ProtectionDomain);
        SCHEDULERS[0].current_task.store(srv_task as *mut Task, Ordering::Release);
    });
    assert_eq!(call_ep(OP_CALL, srv_ep2_call, msg_info(8), 33, 44, 0).0, E_BUSY);
    assert_eq!(counters::EP_SEND.load(Ordering::SeqCst), 1, "only cli's ep1 send ran, NOT srv's ep2 send");
    // Prove ep2 queue is completely empty (cli_ep2_rx parks without seeing a dangling sender).
    cli.activate(0);
    // First drain srv's pending ep1 message & reply so cli isn't blocked on ep1.
    srv.activate(0);
    let (st, r) = call_ep(OP_WAIT, 0, 0, 0, 0, 0);
    assert_eq!(st, 0);
    assert_eq!(r.rdx, 11);
    assert_eq!(call_ep(OP_REPLY, 0, msg_info(9), 55, 0, 0).0, 0);
    cli.activate(0);
    assert_eq!(call_ep(OP_WAIT, 0, 0, 0, 0, 0).0, 0);
    assert_eq!(call_ep(OP_RECV, cli_ep2_rx, 0, 0, 0, 0).0, E_AGAIN, "ep2 queue must be empty");
    assert_eq!(teardown_task(cli.task_ptr(), E_CLOSED), 0);

    // Case 2C: Pre-existing `ready == true` guard in `send()` rejects with E_BUSY and never enqueues.
    srv.activate(0);
    assert_eq!(call_ep(OP_RECV, ep1, 0, 0, 0, 0).0, E_AGAIN);
    cli.activate(0);
    assert_eq!(call_ep(OP_SEND, cli_ep1_call, msg_info(5), 77, 88, 0).0, 0);
    srv.activate(0);
    counters::reset();
    assert_eq!(call_ep(OP_SEND, srv_ep2_call, msg_info(6), 99, 0, 0).0, E_BUSY);
    assert_eq!(counters::EP_SEND.load(Ordering::SeqCst), 0, "send() with ready==true must not touch ep2");
    assert_eq!(call_ep(OP_WAIT, 0, 0, 0, 0, 0).1.rdx, 77);

    // Case 2D: `cli` queues in OP_SEND(ep1) -> E_AGAIN -> `cli` switches to OP_NOTIFY_WAIT(n2).
    // Right before `arm_wait` calls `cancel_send(cli)` on ep1, `srv` dequeues `cli` via OP_RECV(ep1)!
    // `notify_wait(n2)` MUST NOT park `cli` on n2.
    cli.activate(0);
    assert_eq!(call_ep(OP_SEND, cli_ep1_call, msg_info(12), 1, 2, 0).0, E_AGAIN);
    counters::reset();
    hooks::set_before_ep_cancel_send(move || {
        CoreLocal::set(1, srv_dom as *const ProtectionDomain);
        SCHEDULERS[1].current_task.store(srv_task as *mut Task, Ordering::Release);
        assert_eq!(call_ep(OP_RECV, ep1, 0, 0, 0, 0).0, 0);
        CoreLocal::set(0, cli_dom as *const ProtectionDomain);
        SCHEDULERS[0].current_task.store(cli_task as *mut Task, Ordering::Release);
    });
    assert_eq!(call_notify(OP_NOTIFY_WAIT, cli_n2_rd, 0, 0, 0).0, 0);
    assert_eq!(counters::NOTIF_WAIT.load(Ordering::SeqCst), 0, "MUST NOT touch n2.wait when old send was dequeued");
    // Prove n2 has zero dangling waiter (srv can wait on n2 without E_BUSY).
    srv.activate(0);
    assert_eq!(call_notify(OP_NOTIFY_WAIT, n2, 0, 0, 0).0, E_AGAIN);
    assert_eq!(teardown_task(srv.task_ptr(), E_CLOSED), 0);

    assert_eq!(call_ep(OP_DESTROY, ep1, 0, 0, 0, 0).0, 0);
    assert_eq!(call_ep(OP_DESTROY, ep2, 0, 0, 0, 0).0, 0);
    assert_eq!(call_notify(OP_DESTROY, n2, 0, 0, 0).0, 0);
}

#[test]
fn p2_notification_close_racing_notify_wait_leaves_zero_leaked_waiter() {
    let _g = TEST_LOCK.lock().unwrap();
    let mut srv = TestPd::new(33);
    let mut cli = TestPd::new(34);
    let d34 = srv.insert_domain_cap(34);

    srv.activate(0);
    let n1 = call_notify(OP_CREATE, 0, 0, 0, 0).1.rsi as u32;
    let cli_n1 = call_notify(OP_GRANT, n1, d34 as u64, rights::READ as u64, 0).1.rsi as u32;

    let srv_task = srv.task_ptr() as usize;
    let srv_dom = srv.dom_ptr() as usize;
    let cli_task = cli.task_ptr() as usize;
    let cli_dom = cli.dom_ptr() as usize;

    // Interleaving: `cli` enters `notify_wait(n1)`, passes `object()` & `arm_wait()`,
    // then right BEFORE `NOTIFICATIONS[entry].wait(cli)`, `srv` destroys `n1` (`close_entry`
    // sees `waiter() == None` and releases `POOL_OBJECT`). `NOTIFICATIONS[entry].wait(cli)`
    // still returns `Parked` (Notification has no CLOSED state), and `park_or_abort` MUST
    // catch `!OBJECTS.live(&cap)`, self-cancel `cli`, clear `blocked_on`, and return E_CLOSED.
    cli.activate(0);
    hooks::set_before_notif_wait(move || {
        CoreLocal::set(1, srv_dom as *const ProtectionDomain);
        SCHEDULERS[1].current_task.store(srv_task as *mut Task, Ordering::Release);
        assert_eq!(call_notify(OP_DESTROY, n1, 0, 0, 0).0, 0);
        CoreLocal::set(0, cli_dom as *const ProtectionDomain);
        SCHEDULERS[0].current_task.store(cli_task as *mut Task, Ordering::Release);
    });
    assert_eq!(call_notify(OP_NOTIFY_WAIT, cli_n1, 0, 0, 0).0, E_CLOSED);

    // `cli` must have cleared its wait tag (0 teardown ops).
    counters::reset();
    assert_eq!(teardown_task(cli.task_ptr(), E_CLOSED), 0);
    assert_eq!(counters::notif_teardown_ops(), 0);

    // Reusing the exact same notification pool slot must NOT hit E_BUSY!
    srv.activate(0);
    let n_reused = call_notify(OP_CREATE, 0, 0, 0, 0).1.rsi as u32;
    assert_eq!(call_notify(OP_NOTIFY_WAIT, n_reused, 0, 0, 0).0, E_AGAIN, "reused notification slot must have zero leaked waiter");
    assert_eq!(teardown_task(srv.task_ptr(), E_CLOSED), 0);
    assert_eq!(call_notify(OP_DESTROY, n_reused, 0, 0, 0).0, 0);
}

#[test]
fn r3_p0_1_repeated_switch_after_call_dequeue_never_leaks_waiter_or_sender() {
    let _g = TEST_LOCK.lock().unwrap();
    let mut srv = TestPd::new(36);
    let mut cli = TestPd::new(37);
    let mut peer = TestPd::new(38);
    let d37 = srv.insert_domain_cap(37);
    let d38 = srv.insert_domain_cap(38);

    srv.activate(0);
    let ep1 = call_ep(OP_CREATE, 0, 0, 0, 0, 0).1.rsi as u32;
    let ep2 = call_ep(OP_CREATE, 0, 0, 0, 0, 0).1.rsi as u32;
    let n2 = call_notify(OP_CREATE, 0, 0, 0, 0).1.rsi as u32;
    let cli_ep1 = call_ep(OP_GRANT, ep1, d37 as u64, rights::CALL as u64, 0x101, 0).1.rsi as u32;
    let cli_ep2 = call_ep(OP_GRANT, ep2, d37 as u64, (rights::CALL | rights::RECEIVE) as u64, 0x202, 0).1.rsi as u32;
    let cli_n2 = call_notify(OP_GRANT, n2, d37 as u64, rights::READ as u64, 0).1.rsi as u32;
    let peer_ep2_rx = call_ep(OP_GRANT, ep2, d38 as u64, rights::RECEIVE as u64, 0, 0).1.rsi as u32;
    let peer_n2 = call_notify(OP_GRANT, n2, d38 as u64, rights::READ as u64, 0).1.rsi as u32;

    // 1. `cli` queues OP_CALL(ep1) -> E_AGAIN (`blocked_on = ep1_send`, `ready = false`).
    cli.activate(0);
    assert_eq!(call_ep(OP_CALL, cli_ep1, msg_info(1), 0x1111, 0x2222, 0).0, E_AGAIN);

    // 2. `srv` dequeues `cli` via OP_RECV(ep1), installing ReplyCap(cli) WITHOUT replying yet.
    srv.activate(0);
    let (st, r) = call_ep(OP_RECV, ep1, 0, 0, 0, 0);
    assert_eq!(st, 0);
    assert_eq!(r.rdx, 0x1111);

    // 3. `cli` repeatedly calls OP_NOTIFY_WAIT(n2), OP_RECV(ep2), and OP_CALL(ep2) TWICE each
    //    while `srv` still holds ReplyCap(cli) (`ready == false`). `arm_wait` MUST keep
    //    `blocked_on == ep1_send` intact on every failed detach so the 2nd call NEVER enqueues!
    cli.activate(0);
    counters::reset();
    for _ in 0..2 {
        assert_eq!(call_notify(OP_NOTIFY_WAIT, cli_n2, 0, 0, 0).0, E_AGAIN);
        assert_eq!(call_ep(OP_RECV, cli_ep2, 0, 0, 0, 0).0, E_AGAIN);
        assert_eq!(call_ep(OP_CALL, cli_ep2, msg_info(2), 0x3333, 0x4444, 0).0, E_BUSY);
    }
    assert_eq!(counters::NOTIF_WAIT.load(Ordering::SeqCst), 0, "must never enqueue cli on n2");
    assert_eq!(counters::EP_RECV.load(Ordering::SeqCst), 0, "must never enqueue cli as receiver on ep2");
    assert_eq!(counters::EP_SEND.load(Ordering::SeqCst), 0, "must never enqueue cli as sender on ep2");

    // 4. `srv` replies; `cli` drains the reply via OP_WAIT (`blocked_on` becomes 0).
    srv.activate(0);
    assert_eq!(call_ep(OP_REPLY, 0, msg_info(3), 0xDEAD, 0xBEEF, 0).0, 0);
    cli.activate(0);
    let (st, r) = call_ep(OP_WAIT, 0, 0, 0, 0, 0);
    assert_eq!(st, 0);
    assert_eq!(r.rdx, 0xDEAD);
    assert_eq!(r.r10, 0xBEEF);

    // 5. Verify ZERO leaked waiter or queued sender on n2 and ep2, and 0 ops on teardown_task(cli).
    counters::reset();
    assert_eq!(teardown_task(cli.task_ptr(), E_CLOSED), 0);
    assert_eq!(counters::ep_teardown_ops(), 0);
    assert_eq!(counters::notif_teardown_ops(), 0);

    peer.activate(0);
    assert_eq!(call_notify(OP_NOTIFY_WAIT, peer_n2, 0, 0, 0).0, E_AGAIN, "n2 must have zero leaked waiter");
    assert_eq!(teardown_task(peer.task_ptr(), E_CLOSED), 0);
    assert_eq!(call_ep(OP_RECV, peer_ep2_rx, 0, 0, 0, 0).0, E_AGAIN, "ep2 must have zero leaked waiter/sender");
    assert_eq!(teardown_task(peer.task_ptr(), E_CLOSED), 0);

    srv.activate(0);
    assert_eq!(call_ep(OP_DESTROY, ep1, 0, 0, 0, 0).0, 0);
    assert_eq!(call_ep(OP_DESTROY, ep2, 0, 0, 0, 0).0, 0);
    assert_eq!(call_notify(OP_DESTROY, n2, 0, 0, 0).0, 0);
}

#[test]
fn r3_p0_2_notif_close_paused_between_cancel_and_complete_waits_for_completion() {
    let _g = TEST_LOCK.lock().unwrap();
    let mut srv = TestPd::new(39);
    let mut cli = TestPd::new(40);
    let d40 = srv.insert_domain_cap(40);

    srv.activate(0);
    let n1 = call_notify(OP_CREATE, 0, 0, 0, 0).1.rsi as u32;
    let cli_n1 = call_notify(OP_GRANT, n1, d40 as u64, rights::READ as u64, 0).1.rsi as u32;

    let srv_task = srv.task_ptr() as usize;
    let srv_dom = srv.dom_ptr() as usize;

    // Deterministic 2-thread rendezvous:
    // 1. Thread A (`cli`) parks in `NOTIFICATIONS[n1].wait(cli)` (`Parked`).
    // 2. `AFTER_NOTIF_WAIT` spawns Thread B (`srv`) to run `OP_DESTROY(n1)` (`close_entry`).
    // 3. Thread B destroys `n1` (`!OBJECTS.live`), wins `n.cancel_wait(cli)`, and PAUSES
    //    inside `AFTER_NOTIF_CANCEL_WAIT` right BEFORE `complete(cli, [E_CLOSED, ...])`,
    //    releasing Thread A into `park_or_abort()`.
    // 4. Thread A enters `park_or_abort()`: `blocked_on == tag`, `dead == true`,
    //    `detach_tag(cli, tag)` returns `false` (Thread B already claimed `cli`).
    //    Thread A MUST NOT clear `blocked_on` or return early — it MUST enter `wait()`
    //    (`ON_PARK` fires!), where we release Thread B to finish `complete(cli, [E_CLOSED])`
    //    and join Thread B so `wait()` immediately drains `E_CLOSED`!
    let paused_before_complete = Arc::new(Barrier::new(2));
    let resume_complete = Arc::new(Barrier::new(2));
    let entered_wait = Arc::new(AtomicBool::new(false));
    let handle_slot: Arc<Mutex<Option<std::thread::JoinHandle<()>>>> = Arc::new(Mutex::new(None));

    let pbc = paused_before_complete.clone();
    let rc_for_b = resume_complete.clone();
    let h_for_a = handle_slot.clone();
    hooks::set_after_notif_wait(move || {
        let jh = std::thread::spawn(move || {
            CoreLocal::set(1, srv_dom as *const ProtectionDomain);
            SCHEDULERS[1].current_task.store(srv_task as *mut Task, Ordering::Release);
            hooks::set_after_notif_cancel_wait(move || {
                pbc.wait();      // signal Thread A: cancel_wait done, paused before complete()
                rc_for_b.wait(); // wait until Thread A proves it entered wait()
            });
            assert_eq!(call_notify(OP_DESTROY, n1, 0, 0, 0).0, 0);
        });
        *h_for_a.lock().unwrap() = Some(jh);
        paused_before_complete.wait();
    });

    let ew = entered_wait.clone();
    let rc_for_park = resume_complete.clone();
    let h_for_park = handle_slot.clone();
    hooks::set_on_park(move || {
        ew.store(true, Ordering::SeqCst);
        rc_for_park.wait();
        if let Some(jh) = h_for_park.lock().unwrap().take() {
            jh.join().unwrap();
        }
    });

    cli.activate(0);
    let st = call_notify(OP_NOTIFY_WAIT, cli_n1, 0, 0, 0).0;
    // Safety net: if the bug had returned early without calling wait(), unblock Thread B
    // before asserting so the test fails cleanly instead of hanging.
    if !entered_wait.load(Ordering::SeqCst) {
        resume_complete.wait();
        if let Some(jh) = handle_slot.lock().unwrap().take() {
            jh.join().unwrap();
        }
    }
    assert!(
        entered_wait.load(Ordering::SeqCst),
        "park_or_abort must fall through to wait() when close_entry already claimed cli"
    );
    assert_eq!(st, E_CLOSED, "wait() must drain close_entry's E_CLOSED completion");

    counters::reset();
    assert_eq!(teardown_task(cli.task_ptr(), E_CLOSED), 0);
    assert_eq!(counters::notif_teardown_ops(), 0);
}

#[test]
fn r3_p0_3_send_ep2_racing_ep1_dequeue_preserves_ep1_outbox() {
    let _g = TEST_LOCK.lock().unwrap();
    let mut srv = TestPd::new(41);
    let mut cli = TestPd::new(42);
    let d42 = srv.insert_domain_cap(42);

    srv.activate(0);
    let ep1 = call_ep(OP_CREATE, 0, 0, 0, 0, 0).1.rsi as u32;
    let ep2 = call_ep(OP_CREATE, 0, 0, 0, 0, 0).1.rsi as u32;
    let cli_ep1 = call_ep(OP_GRANT, ep1, d42 as u64, rights::CALL as u64, 0xA1, 0).1.rsi as u32;
    let cli_ep2 = call_ep(OP_GRANT, ep2, d42 as u64, rights::CALL as u64, 0xB2, 0).1.rsi as u32;

    let srv_task = srv.task_ptr() as usize;
    let srv_dom = srv.dom_ptr() as usize;
    let cli_task = cli.task_ptr() as usize;
    let cli_dom = cli.dom_ptr() as usize;

    // 1. `cli` queues message A on ep1 (`outbox = [info(11), 0xAAAA_1111, 0xAAAA_2222, 0]`).
    cli.activate(0);
    assert_eq!(call_ep(OP_CALL, cli_ep1, msg_info(11), 0xAAAA_1111, 0xAAAA_2222, 0).0, E_AGAIN);

    // 2. `cli` calls OP_CALL(ep2, B); right before `arm_wait` tries `cancel_send(cli)` on ep1,
    //    `srv` dequeues `cli` from ep1 and reads `cli.outbox`! Because `send()` checks `arm_wait`
    //    STRICTLY BEFORE storing `state.outbox`, `srv` MUST see message A (never B), and
    //    `OP_CALL(ep2, B)` MUST return E_BUSY without touching ep2.
    let got_a = Arc::new(Mutex::new((0u64, 0u64, 0u64)));
    let got_a_c = got_a.clone();
    counters::reset();
    hooks::set_before_ep_cancel_send(move || {
        CoreLocal::set(1, srv_dom as *const ProtectionDomain);
        SCHEDULERS[1].current_task.store(srv_task as *mut Task, Ordering::Release);
        let (st, r) = call_ep(OP_RECV, ep1, 0, 0, 0, 0);
        assert_eq!(st, 0);
        *got_a_c.lock().unwrap() = (r.rsi, r.rdx, r.r10);
        CoreLocal::set(0, cli_dom as *const ProtectionDomain);
        SCHEDULERS[0].current_task.store(cli_task as *mut Task, Ordering::Release);
    });
    assert_eq!(call_ep(OP_CALL, cli_ep2, msg_info(22), 0xBBBB_3333, 0xBBBB_4444, 0).0, E_BUSY);
    assert_eq!(counters::EP_SEND.load(Ordering::SeqCst), 0, "failed arm_wait must not touch ep2");
    let (info, w1, w2) = *got_a.lock().unwrap();
    assert_eq!(info, msg_info(11), "srv must read ep1's original info, never ep2's B");
    assert_eq!(w1, 0xAAAA_1111, "srv must read ep1's original payload w1, never B");
    assert_eq!(w2, 0xAAAA_2222, "srv must read ep1's original payload w2, never B");

    // Clean up held reply and endpoints.
    srv.activate(0);
    assert_eq!(call_ep(OP_REPLY, 0, msg_info(12), 1, 2, 0).0, 0);
    cli.activate(0);
    assert_eq!(call_ep(OP_WAIT, 0, 0, 0, 0, 0).0, 0);
    srv.activate(0);
    assert_eq!(call_ep(OP_DESTROY, ep1, 0, 0, 0, 0).0, 0);
    assert_eq!(call_ep(OP_DESTROY, ep2, 0, 0, 0, 0).0, 0);
}

#[test]
fn r4_p0_1_rendezvous_call_sets_reply_wait_and_blocks_switch_until_reply() {
    let _g = TEST_LOCK.lock().unwrap();
    let mut srv = TestPd::new(43);
    let mut cli = TestPd::new(44);
    let mut peer = TestPd::new(45);
    let d44 = srv.insert_domain_cap(44);
    let d45 = srv.insert_domain_cap(45);

    srv.activate(0);
    let ep1 = call_ep(OP_CREATE, 0, 0, 0, 0, 0).1.rsi as u32;
    let ep2 = call_ep(OP_CREATE, 0, 0, 0, 0, 0).1.rsi as u32;
    let n2 = call_notify(OP_CREATE, 0, 0, 0, 0).1.rsi as u32;
    let cli_ep1 = call_ep(OP_GRANT, ep1, d44 as u64, rights::CALL as u64, 0x41, 0).1.rsi as u32;
    let cli_ep2 = call_ep(OP_GRANT, ep2, d44 as u64, (rights::CALL | rights::RECEIVE) as u64, 0x42, 0).1.rsi as u32;
    let cli_n2 = call_notify(OP_GRANT, n2, d44 as u64, rights::READ as u64, 0).1.rsi as u32;
    let peer_ep2_rx = call_ep(OP_GRANT, ep2, d45 as u64, rights::RECEIVE as u64, 0, 0).1.rsi as u32;
    let peer_n2 = call_notify(OP_GRANT, n2, d45 as u64, rights::READ as u64, 0).1.rsi as u32;

    // 1. `srv` parks on ep1 so `cli`'s OP_CALL hits `SendOutcome::Rendezvous` (NOT Queued).
    assert_eq!(call_ep(OP_RECV, ep1, 0, 0, 0, 0).0, E_AGAIN);
    cli.activate(0);
    assert_eq!(call_ep(OP_CALL, cli_ep1, msg_info(1), 0x1234, 0x5678, 0).0, E_AGAIN);
    srv.activate(0);
    let (st, r) = call_ep(OP_WAIT, 0, 0, 0, 0, 0);
    assert_eq!(st, 0);
    assert_eq!(r.rdx, 0x1234);
    assert_eq!(r.r10, 0x5678);

    // 2. While `srv` holds ReplyCap(cli) from Rendezvous, `cli` has `blocked_on == REPLY_WAIT`.
    //    Attempting OP_NOTIFY_WAIT(n2), OP_RECV(ep2), OP_CALL(ep2), OP_SEND(ep2), or OP_CALL(ep1)
    //    MUST be rejected without enqueueing AND with ZERO endpoint/notification lock ops!
    cli.activate(0);
    counters::reset();
    for _ in 0..2 {
        assert_eq!(call_notify(OP_NOTIFY_WAIT, cli_n2, 0, 0, 0).0, E_AGAIN);
        assert_eq!(call_ep(OP_RECV, cli_ep2, 0, 0, 0, 0).0, E_AGAIN);
        assert_eq!(call_ep(OP_CALL, cli_ep2, msg_info(2), 1, 2, 0).0, E_BUSY);
        assert_eq!(call_ep(OP_SEND, cli_ep2, msg_info(3), 3, 4, 0).0, E_BUSY);
        assert_eq!(call_ep(OP_CALL, cli_ep1, msg_info(4), 5, 6, 0).0, E_BUSY);
    }
    assert_eq!(counters::NOTIF_WAIT.load(Ordering::SeqCst), 0, "must never enqueue on n2 while ReplyCap live");
    assert_eq!(counters::EP_RECV.load(Ordering::SeqCst), 0, "must never enqueue recv on ep2 while ReplyCap live");
    assert_eq!(counters::EP_SEND.load(Ordering::SeqCst), 0, "must never enqueue send on ep1/ep2 while ReplyCap live");
    assert_eq!(counters::ep_teardown_ops(), 0, "REPLY_WAIT rejection must take 0 endpoint locks");
    assert_eq!(counters::notif_teardown_ops(), 0, "REPLY_WAIT rejection must take 0 notification ops");

    // 3. `srv` replies; `cli`'s OP_WAIT drains the reply and clears REPLY_WAIT with 0 lock ops.
    srv.activate(0);
    assert_eq!(call_ep(OP_REPLY, 0, msg_info(5), 0xCAFE, 0xBABE, 0).0, 0);
    cli.activate(0);
    counters::reset();
    let (st, r) = call_ep(OP_WAIT, 0, 0, 0, 0, 0);
    assert_eq!(st, 0);
    assert_eq!(r.rdx, 0xCAFE);
    assert_eq!(r.r10, 0xBABE);
    assert_eq!(counters::ep_teardown_ops(), 0, "take_result on REPLY_WAIT must take 0 endpoint locks");
    assert_eq!(counters::notif_teardown_ops(), 0, "take_result on REPLY_WAIT must take 0 notification ops");

    // 4. Verify 0 leaked waiters/senders on n2 & ep2, and 0 ops on teardown_task(cli).
    counters::reset();
    assert_eq!(teardown_task(cli.task_ptr(), E_CLOSED), 0);
    assert_eq!(counters::ep_teardown_ops(), 0);
    assert_eq!(counters::notif_teardown_ops(), 0);
    peer.activate(0);
    assert_eq!(call_notify(OP_NOTIFY_WAIT, peer_n2, 0, 0, 0).0, E_AGAIN, "n2 must have zero leaked waiter");
    assert_eq!(teardown_task(peer.task_ptr(), E_CLOSED), 0);
    assert_eq!(call_ep(OP_RECV, peer_ep2_rx, 0, 0, 0, 0).0, E_AGAIN, "ep2 must have zero leaked waiter/sender");
    assert_eq!(teardown_task(peer.task_ptr(), E_CLOSED), 0);

    // 5. Verify teardown_task(cli) while blocked in REPLY_WAIT pays 0 endpoint/notification ops.
    srv.activate(0);
    assert_eq!(call_ep(OP_RECV, ep1, 0, 0, 0, 0).0, E_AGAIN);
    cli.activate(0);
    assert_eq!(call_ep(OP_CALL, cli_ep1, msg_info(6), 9, 8, 0).0, E_AGAIN);
    counters::reset();
    assert_eq!(teardown_task(cli.task_ptr(), E_CLOSED), 0);
    assert_eq!(counters::ep_teardown_ops(), 0, "teardown_task in REPLY_WAIT must take 0 endpoint locks");
    assert_eq!(counters::notif_teardown_ops(), 0);

    srv.activate(0);
    assert_eq!(call_ep(OP_WAIT, 0, 0, 0, 0, 0).0, 0);
    assert_eq!(call_ep(OP_DESTROY, ep1, 0, 0, 0, 0).0, 0);
    assert_eq!(call_ep(OP_DESTROY, ep2, 0, 0, 0, 0).0, 0);
    assert_eq!(call_notify(OP_DESTROY, n2, 0, 0, 0).0, 0);
}

#[test]
fn r4_p0_2_delayed_complete_detaches_new_wait_on_notify_and_endpoint_before_clearing_tag() {
    let _g = TEST_LOCK.lock().unwrap();
    let mut srv = TestPd::new(46);
    let mut cli = TestPd::new(47);
    let mut peer = TestPd::new(48);
    let d47 = srv.insert_domain_cap(47);
    let d48 = srv.insert_domain_cap(48);

    srv.activate(0);
    let n1 = call_notify(OP_CREATE, 0, 0, 0, 0).1.rsi as u32;
    let n2 = call_notify(OP_CREATE, 0, 0, 0, 0).1.rsi as u32;
    let ep2 = call_ep(OP_CREATE, 0, 0, 0, 0, 0).1.rsi as u32;
    let cli_n1 = call_notify(OP_GRANT, n1, d47 as u64, rights::READ as u64, 0).1.rsi as u32;
    let cli_n2 = call_notify(OP_GRANT, n2, d47 as u64, rights::READ as u64, 0).1.rsi as u32;
    let cli_ep2 = call_ep(OP_GRANT, ep2, d47 as u64, (rights::CALL | rights::RECEIVE) as u64, 0x55, 0).1.rsi as u32;
    let peer_n2 = call_notify(OP_GRANT, n2, d48 as u64, rights::READ as u64, 0).1.rsi as u32;
    let peer_ep2_rx = call_ep(OP_GRANT, ep2, d48 as u64, rights::RECEIVE as u64, 0, 0).1.rsi as u32;

    let srv_task = srv.task_ptr() as usize;
    let srv_dom = srv.dom_ptr() as usize;

    // Helper: parks `cli` on `n1`, spawns Thread B to run `OP_SIGNAL(n1, bits)` and pause
    // in `AFTER_NOTIF_POLL` right BEFORE `complete(cli, ...)`, puts `cli` into the exact
    // post-`Ready(late)` state (`blocked_on == 0, ready == false, n1.waiter == None`),
    // runs `park_new_wait()` so `cli` is live in `n2.waiter`/`ep2.waiter`/`ep2.queue`,
    // releases Thread B so delayed `complete(cli)` fires, then drains via `OP_WAIT` (or `deliver`)
    // and proves `take_result` detached `cli` from the new queue before clearing `blocked_on`!
    let mut run_signal_race = |bits: u64, park_new_wait: &dyn Fn(), use_deliver: bool| {
        cli.activate(0);
        assert_eq!(call_notify(OP_NOTIFY_WAIT, cli_n1, 0, 0, 0).0, E_AGAIN);

        let paused = Arc::new(Barrier::new(2));
        let resume = Arc::new(Barrier::new(2));
        let p_b = paused.clone();
        let r_b = resume.clone();
        let jh = std::thread::spawn(move || {
            CoreLocal::set(1, srv_dom as *const ProtectionDomain);
            SCHEDULERS[1].current_task.store(srv_task as *mut Task, Ordering::Release);
            hooks::set_after_notif_poll(move || {
                p_b.wait(); // n1.signal() + n1.poll() done; paused strictly before complete(cli)
                r_b.wait(); // resume delayed complete(cli) after cli parks on new target
            });
            assert_eq!(call_notify(OP_SIGNAL, n1, bits, 0, 0).0, 0);
        });
        paused.wait();

        // Exact post-Ready(late) state: n1.waiter is already None, cli.blocked_on becomes 0.
        assert_eq!(teardown_task(cli.task_ptr(), E_CLOSED), 0);

        // `cli` now parks on the new queue (`n2.waiter`, `ep2.waiter`, or `ep2.queue`).
        cli.activate(0);
        park_new_wait();

        // Release delayed `signal_entry(n1)` -> fires `complete(cli)` setting `cli.ready = true`.
        resume.wait();
        jh.join().unwrap();

        // Drain via `deliver()` or `OP_WAIT` -> `take_result(cli)` MUST detach the new queue!
        cli.activate(0);
        if use_deliver {
            unsafe { deliver(cli.task_ptr()); }
        } else {
            let (st, r) = call_ep(OP_WAIT, 0, 0, 0, 0, 0);
            assert_eq!(st, 0);
            assert_eq!(r.rsi, bits);
        }

        // `teardown_task(cli)` must now see `blocked_on == 0` (0 teardown ops).
        counters::reset();
        assert_eq!(teardown_task(cli.task_ptr(), E_CLOSED), 0);
        assert_eq!(counters::ep_teardown_ops(), 0);
        assert_eq!(counters::notif_teardown_ops(), 0);
    };

    // Subcase A: delayed signal_entry(n1) fires while `cli` is parked on `n2.waiter` (OP_WAIT).
    run_signal_race(0x11, &|| {
        assert_eq!(call_notify(OP_NOTIFY_WAIT, cli_n2, 0, 0, 0).0, E_AGAIN);
    }, false);
    peer.activate(0);
    assert_eq!(call_notify(OP_NOTIFY_WAIT, peer_n2, 0, 0, 0).0, E_AGAIN, "n2.waiter must have zero leaked TaskId");
    assert_eq!(teardown_task(peer.task_ptr(), E_CLOSED), 0);

    // Subcase B: delayed signal_entry(n1) fires while `cli` is parked on `ep2.waiter` (OP_WAIT).
    run_signal_race(0x22, &|| {
        assert_eq!(call_ep(OP_RECV, cli_ep2, 0, 0, 0, 0).0, E_AGAIN);
    }, false);
    peer.activate(0);
    assert_eq!(call_ep(OP_RECV, peer_ep2_rx, 0, 0, 0, 0).0, E_AGAIN, "ep2.waiter must have zero leaked TaskId");
    assert_eq!(teardown_task(peer.task_ptr(), E_CLOSED), 0);

    // Subcase C: delayed signal_entry(n1) fires while `cli` is queued on `ep2.queue` (OP_WAIT).
    run_signal_race(0x33, &|| {
        assert_eq!(call_ep(OP_CALL, cli_ep2, msg_info(1), 7, 8, 0).0, E_AGAIN);
    }, false);
    srv.activate(0);
    assert_eq!(call_ep(OP_RECV, ep2, 0, 0, 0, 0).0, E_AGAIN, "ep2.queue must have zero leaked TaskId");
    assert_eq!(teardown_task(srv.task_ptr(), E_CLOSED), 0);

    // Subcase D: delayed signal_entry(n1) fires while `cli` is asleep in `n2.waiter` (`deliver()`).
    run_signal_race(0x44, &|| {
        scheduler::SIMULATE_SLEEP.store(true, Ordering::Release);
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = call_notify(OP_NOTIFY_WAIT, cli_n2, 0, 0, 0);
        }));
        scheduler::SIMULATE_SLEEP.store(false, Ordering::Release);
    }, true);
    peer.activate(0);
    assert_eq!(call_notify(OP_NOTIFY_WAIT, peer_n2, 0, 0, 0).0, E_AGAIN, "deliver() must detach n2.waiter");
    assert_eq!(teardown_task(peer.task_ptr(), E_CLOSED), 0);

    // Subcase E: delayed `close_entry(n1b)` paused between `n1b.cancel_wait` and `complete(cli)`
    // while `cli` moves to `n2.waiter`: `clear_tag(cli, n1b_tag)` must preserve `n2_tag` and
    // `take_result(cli)` must detach `cli` from `n2.waiter` before clearing `n2_tag`!
    srv.activate(0);
    let n1b = call_notify(OP_CREATE, 0, 0, 0, 0).1.rsi as u32;
    let cli_n1b = call_notify(OP_GRANT, n1b, d47 as u64, rights::READ as u64, 0).1.rsi as u32;
    cli.activate(0);
    assert_eq!(call_notify(OP_NOTIFY_WAIT, cli_n1b, 0, 0, 0).0, E_AGAIN);

    let paused = Arc::new(Barrier::new(2));
    let resume = Arc::new(Barrier::new(2));
    let p_b = paused.clone();
    let r_b = resume.clone();
    let jh = std::thread::spawn(move || {
        CoreLocal::set(1, srv_dom as *const ProtectionDomain);
        SCHEDULERS[1].current_task.store(srv_task as *mut Task, Ordering::Release);
        hooks::set_after_notif_cancel_wait(move || {
            p_b.wait(); // close_entry canceled cli on n1b; paused strictly before complete(cli)
            r_b.wait(); // resume delayed complete(cli) + clear_tag(cli, n1b_tag)
        });
        assert_eq!(call_notify(OP_DESTROY, n1b, 0, 0, 0).0, 0);
    });
    paused.wait();
    assert_eq!(teardown_task(cli.task_ptr(), E_CLOSED), 0);
    cli.activate(0);
    assert_eq!(call_notify(OP_NOTIFY_WAIT, cli_n2, 0, 0, 0).0, E_AGAIN);
    resume.wait();
    jh.join().unwrap();

    cli.activate(0);
    assert_eq!(call_ep(OP_WAIT, 0, 0, 0, 0, 0).0, E_CLOSED);
    counters::reset();
    assert_eq!(teardown_task(cli.task_ptr(), E_CLOSED), 0);
    assert_eq!(counters::notif_teardown_ops(), 0);
    peer.activate(0);
    assert_eq!(call_notify(OP_NOTIFY_WAIT, peer_n2, 0, 0, 0).0, E_AGAIN, "close_entry race must leave zero leaked n2.waiter");
    assert_eq!(teardown_task(peer.task_ptr(), E_CLOSED), 0);

    srv.activate(0);
    assert_eq!(call_notify(OP_DESTROY, n1, 0, 0, 0).0, 0);
    assert_eq!(call_notify(OP_DESTROY, n2, 0, 0, 0).0, 0);
    assert_eq!(call_ep(OP_DESTROY, ep2, 0, 0, 0, 0).0, 0);
}

#[test]
fn concurrent_enqueue_vs_teardown_task_never_leaks_waiter_or_sender() {
    let _g = TEST_LOCK.lock().unwrap();
    let mut srv = TestPd::new(18);
    let mut cli = TestPd::new(19);
    let d19 = srv.insert_domain_cap(19);

    srv.activate(0);
    let srv_ep = call_ep(OP_CREATE, 0, 0, 0, 0, 0).1.rsi as u32;
    let srv_n = call_notify(OP_CREATE, 0, 0, 0, 0).1.rsi as u32;
    let cli_ep = call_ep(OP_GRANT, srv_ep, d19 as u64, rights::CALL as u64, 1, 0).1.rsi as u32;
    let cli_ep_rx = call_ep(OP_GRANT, srv_ep, d19 as u64, rights::RECEIVE as u64, 0, 0).1.rsi as u32;
    let cli_n = call_notify(OP_GRANT, srv_n, d19 as u64, rights::READ as u64, 0).1.rsi as u32;

    let srv_task_addr = srv.task_ptr() as usize;
    let srv_dom_addr = srv.dom_ptr() as usize;
    let cli_task_addr = cli.task_ptr() as usize;
    let cli_dom_addr = cli.dom_ptr() as usize;

    // 1. Race OP_RECV on core 0 against teardown_task on core 1 (Dekker protocol).
    const ROUNDS: usize = 4_000;
    let barrier = Arc::new(Barrier::new(2));
    let done = Arc::new(AtomicBool::new(false));
    let b2 = barrier.clone();
    let d2 = done.clone();
    let killer = std::thread::spawn(move || {
        CoreLocal::set(1, srv_dom_addr as *const ProtectionDomain);
        b2.wait();
        while !d2.load(Ordering::Relaxed) {
            teardown_task(srv_task_addr as *mut Task, E_RESTARTED);
            std::thread::yield_now();
        }
    });
    CoreLocal::set(0, srv_dom_addr as *const ProtectionDomain);
    SCHEDULERS[0].current_task.store(srv_task_addr as *mut Task, Ordering::Release);
    barrier.wait();
    for _ in 0..ROUNDS {
        let _ = call_ep(OP_RECV, srv_ep, 0, 0, 0, 0);
    }
    done.store(true, Ordering::Release);
    killer.join().unwrap();
    // Final teardown must leave ZERO waiter on srv_ep (verify cli can recv without E_BUSY).
    teardown_task(srv_task_addr as *mut Task, E_RESTARTED);
    cli.activate(0);
    assert_eq!(call_ep(OP_RECV, cli_ep_rx, 0, 0, 0, 0).0, E_AGAIN, "leaked receiver waiter after race");
    teardown_task(cli_task_addr as *mut Task, E_CLOSED);

    // 2. Race OP_SEND (queued) on core 0 against teardown_task on core 1.
    let barrier = Arc::new(Barrier::new(2));
    let done = Arc::new(AtomicBool::new(false));
    let b2 = barrier.clone();
    let d2 = done.clone();
    let killer = std::thread::spawn(move || {
        CoreLocal::set(1, cli_dom_addr as *const ProtectionDomain);
        b2.wait();
        while !d2.load(Ordering::Relaxed) {
            teardown_task(cli_task_addr as *mut Task, E_CLOSED);
            std::thread::yield_now();
        }
    });
    CoreLocal::set(0, cli_dom_addr as *const ProtectionDomain);
    SCHEDULERS[0].current_task.store(cli_task_addr as *mut Task, Ordering::Release);
    barrier.wait();
    for _ in 0..ROUNDS {
        let _ = call_ep(OP_SEND, cli_ep, msg_info(1), 5, 6, 0);
    }
    done.store(true, Ordering::Release);
    killer.join().unwrap();
    teardown_task(cli_task_addr as *mut Task, E_CLOSED);
    // Final queue must be completely empty: srv OP_RECV parks (E_AGAIN), never sees stale sender.
    srv.activate(0);
    assert_eq!(call_ep(OP_RECV, srv_ep, 0, 0, 0, 0).0, E_AGAIN, "leaked queued sender after race");
    teardown_task(srv_task_addr as *mut Task, E_CLOSED);

    // 3. Race OP_NOTIFY_WAIT on core 0 against teardown_task on core 1.
    let barrier = Arc::new(Barrier::new(2));
    let done = Arc::new(AtomicBool::new(false));
    let b2 = barrier.clone();
    let d2 = done.clone();
    let killer = std::thread::spawn(move || {
        CoreLocal::set(1, srv_dom_addr as *const ProtectionDomain);
        b2.wait();
        while !d2.load(Ordering::Relaxed) {
            teardown_task(srv_task_addr as *mut Task, E_RESTARTED);
            std::thread::yield_now();
        }
    });
    CoreLocal::set(0, srv_dom_addr as *const ProtectionDomain);
    SCHEDULERS[0].current_task.store(srv_task_addr as *mut Task, Ordering::Release);
    barrier.wait();
    for _ in 0..ROUNDS {
        let _ = call_notify(OP_NOTIFY_WAIT, srv_n, 0, 0, 0);
    }
    done.store(true, Ordering::Release);
    killer.join().unwrap();
    teardown_task(srv_task_addr as *mut Task, E_RESTARTED);
    // Notification must have zero leaked waiter (cli can wait without E_BUSY).
    cli.activate(0);
    assert_eq!(call_notify(OP_NOTIFY_WAIT, cli_n, 0, 0, 0).0, E_AGAIN, "leaked notification waiter after race");
    teardown_task(cli_task_addr as *mut Task, E_CLOSED);

    srv.activate(0);
    assert_eq!(call_ep(OP_DESTROY, srv_ep, 0, 0, 0, 0).0, 0);
    assert_eq!(call_notify(OP_DESTROY, srv_n, 0, 0, 0).0, 0);
}

#[test]
fn free_and_teardown_pd_share_identical_close_semantics_and_reply_wakeup() {
    let _g = TEST_LOCK.lock().unwrap();
    let mut srv = TestPd::new(20);
    let mut cli = TestPd::new(21);
    let d21 = srv.insert_domain_cap(21);

    srv.activate(0);
    let srv_ep = call_ep(OP_CREATE, 0, 0, 0, 0, 0).1.rsi as u32;
    let cli_ep = call_ep(OP_GRANT, srv_ep, d21 as u64, rights::CALL as u64, 0x55, 0).1.rsi as u32;

    // Rendezvous call leaves cli waiting on srv's ReplyCap (not on endpoint queue).
    assert_eq!(call_ep(OP_RECV, srv_ep, 0, 0, 0, 0).0, E_AGAIN);
    cli.activate(0);
    assert_eq!(call_ep(OP_CALL, cli_ep, msg_info(3), 1, 2, 0).0, E_AGAIN);
    srv.activate(0);
    assert_eq!(call_ep(OP_WAIT, 0, 0, 0, 0, 0).0, 0);

    // Server dies holding ReplyCap -> teardown_task wakes cli with E_RESTARTED using 0 ep/notif ops!
    counters::reset();
    assert_eq!(teardown_task(srv.task_ptr(), E_RESTARTED), 1);
    assert_eq!(counters::ep_teardown_ops(), 0);
    assert_eq!(counters::notif_teardown_ops(), 0);
    cli.activate(0);
    assert_eq!(call_ep(OP_WAIT, 0, 0, 0, 0, 0).0, E_RESTARTED);

    // Now queue cli on srv_ep and destroy via OP_DESTROY (`close_entry` with None / E_CLOSED).
    assert_eq!(call_ep(OP_CALL, cli_ep, msg_info(4), 9, 8, 0).0, E_AGAIN);
    srv.activate(0);
    assert_eq!(call_ep(OP_DESTROY, srv_ep, 0, 0, 0, 0).0, 0);
    cli.activate(0);
    assert_eq!(call_ep(OP_WAIT, 0, 0, 0, 0, 0).0, E_CLOSED);
    // Destroy cleared cli's wait tag too:
    counters::reset();
    assert_eq!(teardown_task(cli.task_ptr(), E_CLOSED), 0);
    assert_eq!(counters::ep_teardown_ops(), 0);
}
