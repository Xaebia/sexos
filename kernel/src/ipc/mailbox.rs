// SPDX-License-Identifier: GPL-3.0-only
//! Calls, answers and kernel events over each domain's inbox (`ipc_v2::inbox`),
//! guarded by a bounded one-shot incarnation-bound reply slot table.
#[cfg(target_os = "none")]
use crate::capability_table::OBJECTS;
use crate::capability::{CapabilityData, ProtectionDomain};
use crate::{app_resources, core_local::CoreLocal, ipc::DOMAIN_REGISTRY, scheduler};
use crate::{serial_println, service_restart::down};
use core::sync::atomic::AtomicU64;
use core::sync::atomic::Ordering::{Acquire as A, Relaxed as R, Release as S};

pub const REPLY_SLOTS: usize = 512;
// Slot: [callee<<32|caller, task<<32|gen, seq<<4|flags] (0=empty; &6: 2=Pend 4=Fly 6=Que; &1=Rev).
static mut SLOTS: [[u64; 3]; REPLY_SLOTS] = [[0; 3]; REPLY_SLOTS];
static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3]; // 0=seq, 1=denied, 2=lock
pub static STALE_REJECTED: AtomicU64 = AtomicU64::new(0);
#[cfg(not(target_os = "none"))]
pub static HOST_INC: [AtomicU64; 64] = [const { AtomicU64::new(1) }; 64];

fn with_slots<T>(f: impl FnOnce(&mut [[u64; 3]; REPLY_SLOTS]) -> T) -> T {
    while COUNTS[2].swap(1, A) != 0 { core::hint::spin_loop(); }
    let r = f(unsafe { &mut *core::ptr::addr_of_mut!(SLOTS) });
    COUNTS[2].store(0, S);
    r
}
#[cfg(target_os = "none")]
fn live(pd: &ProtectionDomain, id: u64) -> bool {
    let t = (id >> 32) as u32;
    let p = [pd.main_task.load(A), pd.trampoline_task.load(A)];
    let g = OBJECTS.incarnation(pd.id).max(1) == id as u32;
    g && p.iter().any(|&q| !q.is_null() && unsafe { (*q).id == t && !(*q).state.snapshot().exited })
}
#[cfg(not(target_os = "none"))]
fn live(pd: &ProtectionDomain, id: u64) -> bool {
    let w = HOST_INC[pd.id as usize & 63].load(A);
    w as u32 == id as u32 && (w >> 32 == 0 || w >> 32 == id >> 32)
}

/// A call through the Domain capability in the caller's slot `cap_id`.
pub fn call(cap_id: u32, opcode: u64, arg0: u64, arg1: u64, arg2: u64) -> Result<u32, u64> {
    let caller = CoreLocal::get().current_pd_ref();
    let Some(CapabilityData::Domain(id)) = (unsafe { (*caller.cap_table).find(cap_id) }).map(|c| c.data)
        else { return Err(sex_pdx::ERR_CAP_INVALID) };
    let a = app_resources::accepts_ipc(id);
    a.then_some(0).ok_or(sex_pdx::ERR_SERVICE_NOT_READY)?;
    let callee = DOMAIN_REGISTRY.get(id).ok_or(sex_pdx::ERR_CAP_INVALID)?;
    let task = crate::ipc::sender::current_task(caller.id).ok_or(sex_pdx::ERR_CAP_INVALID)?;
    #[cfg(target_os = "none")] let gen = OBJECTS.incarnation(caller.id).max(1) as u64;
    #[cfg(not(target_os = "none"))] let gen = HOST_INC[caller.id as usize & 63].load(A) as u32 as u64;
    let pair = (id as u64) << 32 | caller.id as u64;
    let (cid, clr) = ((task as u64) << 32 | gen, !callee.inbox.owes(caller.id));
    let seq = with_slots(|s| {
        s.iter_mut().for_each(|x| x[2] *= !(clr && x[0] == pair && x[2] & 6 == 2) as u64);
        let p = s.iter().position(|x| x[2] == 0);
        let i = p.or_else(|| s.iter().position(orphan))?;
        let w = ((COUNTS[0].fetch_add(1, R) + 1) << 4) | 2;
        s[i] = [pair, cid, w];
        Some(w)
    }).ok_or(sex_pdx::ERR_SERVICE_NOT_READY)?;
    let event = [opcode, caller.id as u64, arg0, arg1, arg2, task as u64];
    if !callee.inbox.post(event, caller.id, || !down(id)) {
        with_slots(|s| s.iter_mut().for_each(|x| x[2] *= (x[2] != seq) as u64));
        return Err(sex_pdx::ERR_SERVICE_NOT_READY);
    }
    scheduler::unpark_for_call(callee.main_task.load(A));
    Ok(id)
}

/// Answers one live, unrevoked call the current domain took from `target`, once.
pub fn reply(target: u32, value: u64) -> bool {
    let me = CoreLocal::get().current_pd_ref();
    let a = app_resources::accepts_ipc(target);
    let pd = a.then(|| DOMAIN_REGISTRY.get(target)).flatten();
    let Some((pd, task)) = pd.zip(crate::ipc::sender::current_task(me.id)) else { return false };
    if !me.inbox.settle(target) {
        let m = me.id;
        if COUNTS[1].fetch_add(1, R) < 16 { serial_println!("[pdx.reply.denied] sender={m} target={target} reason=no_obligation"); }
        return false;
    }
    let Some(slot) = consume(me.id, pd, 2) else { me.inbox.sent(target); return false; };
    let ok = pd.inbox.answer([1, me.id as u64, value, 0, 0, task as u64]);
    with_slots(|s| s[slot][2] = (s[slot][2] - 2) + 4 * ok as u64);
    if !ok { me.inbox.refund(target); return false; }
    me.inbox.sent(target);
    let m = pd.main_task.load(A);
    (!m.is_null()).then(|| scheduler::wake_answer(m));
    true
}

/// The kernel's own event for `pd` (sender domain 0, owed no answer), and a wake.
pub fn notify(pd: &ProtectionDomain, kind: u64, a: [u64; 3]) -> bool {
    let s = pd.inbox.post([kind, 0, a[0], a[1], a[2], 0], 0, || true);
    s.then(|| scheduler::unpark_thread(pd.main_task.load(A)));
    s
}

pub fn revoke(c: u32, t: u32, keep: bool) {
    let m = |x: &[u64; 3]| x[2] != 0 && x[0] as u32 == t && (c == 0 || (x[0] >> 32) as u32 == c);
    with_slots(|s| {
        let k = [u64::MAX, s.iter().fold(0, |a, x| a.max(m(x) as u64 * x[2]))][keep as usize];
        s.iter_mut().for_each(|e| e[2] |= (m(e) && e[2] < k) as u64);
    });
}

pub fn consume(callee: u32, pd: &ProtectionDomain, ph: u64) -> Option<usize> {
    let pair = (callee as u64) << 32 | pd.id as u64;
    let dq = ph == 2 && pd.inbox.waiting() == pd.inbox.queued();
    with_slots(|s| {
        let (mut b, mut bw) = (usize::MAX, u64::MAX);
        for (i, x) in s.iter_mut().enumerate() {
            x[2] *= !(dq && x[0] as u32 == pd.id && x[2] & 6 == 6 && !live(pd, x[1])) as u64;
            (b, bw) = [(b, bw), (i, x[2])][(x[0] == pair && x[2] & 6 == ph && x[2] < bw) as usize];
        }
        let ok = b != usize::MAX && bw & 1 == 0 && live(pd, s[b][1]);
        s.get_mut(b).map(|x| x[2] = ((ok && ph == 2) as u64) * (bw + 2));
        STALE_REJECTED.fetch_add(!ok as u64, R);
        ok.then_some(b)
    })
}

fn orphan(x: &[u64; 3]) -> bool {
    let (p, g) = (x[2] & 6, |id| DOMAIN_REGISTRY.get(id));
    (p == 2 && g((x[0] >> 32) as u32).is_none_or(|d| !d.inbox.owes(x[0] as u32)))
        || (p == 6 && g(x[0] as u32).is_none_or(|d| d.inbox.waiting() <= d.inbox.queued()))
}
