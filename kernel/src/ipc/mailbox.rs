// SPDX-License-Identifier: GPL-3.0-only
//! Calls, answers and kernel events over each domain's inbox (`ipc_v2::inbox`),
//! guarded by bounded one-shot incarnation-bound reply slots (`call_recv`) and
//! linear-probed callee-bound async caller records (`call`, never exhausting `SLOTS`).
use crate::capability::{CapabilityData, ProtectionDomain};
use crate::{app_resources, ipc::DOMAIN_REGISTRY, scheduler, service_restart::down};
use core::sync::atomic::AtomicU64;
use core::sync::atomic::Ordering::{Acquire as A, Relaxed as R, Release as S};

pub const REPLY_SLOTS: usize = 512;
// [0..512] Sync: [callee<<32|caller, task<<32|gen, seq<<4|flags] (&6: 2=Pend 6=Que; &8=Wk; &1=Rev).
// [512..1536] Async: [callee<<32|caller, task<<32|gen, seq<<16|cnt]; [1536] zero sentinel.
static mut ST: [[u64; 3]; 1537] = [[0; 3]; 1537];
static CNT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3]; // 0=seq, 1=denied, 2=lock
pub static STALE_REJECTED: AtomicU64 = AtomicU64::new(0);
#[cfg(not(target_os = "none"))]
pub static HOST_INC: [AtomicU64; 64] = [const { AtomicU64::new(1) }; 64];

fn lock<T>(f: impl FnOnce(&mut [[u64; 3]; 1537]) -> T) -> T {
    while CNT[2].swap(1, A) != 0 {
        #[cfg(target_os = "none")] crate::smp::tlb::service();
        core::hint::spin_loop();
    }
    let r = f(unsafe { &mut *core::ptr::addr_of_mut!(ST) });
    CNT[2].store(0, S);
    r
}
fn afind(s: &[[u64; 3]; 1537], k: u64, alloc: bool) -> Option<usize> {
    let at = |d| 512 + (((k >> 32) as u32 * 37 ^ k as u32) as usize + d) % 1024;
    let f = |n, g: &dyn Fn(&[u64; 3]) -> bool| (0..n).map(at).find(|&i| g(&s[i]));
    f(1024, &|x| x[0] == k).or_else(|| f(1024 * alloc as usize, &|x| orphan(x, true)))
}
#[cfg(target_os = "none")]
fn live(pd: &ProtectionDomain, id: u64) -> bool {
    let t = (id >> 32) as u32;
    let a = [pd.main_task.load(A), pd.trampoline_task.load(A)];
    let ok = a.map(|q| !q.is_null() && unsafe { (*q).id == t && !(*q).state.snapshot().exited });
    crate::capability_table::OBJECTS.incarnation(pd.id).max(1) == id as u32 && (ok[0] || ok[1])
}
#[cfg(not(target_os = "none"))]
fn live(pd: &ProtectionDomain, id: u64) -> bool {
    let w = HOST_INC[pd.id as usize & 63].load(A);
    w as u32 == id as u32 && (w >> 32 == 0 || w >> 32 == id >> 32)
}

/// Legacy / fire-and-forget call through Domain capability `cap_id` (never bricks SLOTS).
pub fn call(cap_id: u32, opcode: u64, arg0: u64, arg1: u64, arg2: u64) -> Result<u32, u64> {
    send(cap_id, opcode, [arg0, arg1, arg2], 0)
}
pub(crate) fn send(cap_id: u32, opcode: u64, a: [u64; 3], sync: u8) -> Result<u32, u64> {
    let caller = crate::core_local::CoreLocal::get().current_pd_ref();
    let nr = sex_pdx::ERR_SERVICE_NOT_READY;
    let Some(CapabilityData::Domain(id)) = (unsafe { (*caller.cap_table).find(cap_id) }).map(|c| c.data)
        else { return Err(sex_pdx::ERR_CAP_INVALID) };
    app_resources::accepts_ipc(id).then_some(0).ok_or(nr)?;
    let callee = DOMAIN_REGISTRY.get(id).ok_or(sex_pdx::ERR_CAP_INVALID)?;
    let task = crate::ipc::sender::current_task(caller.id).ok_or(sex_pdx::ERR_CAP_INVALID)?;
    #[cfg(target_os = "none")] let gen = crate::capability_table::OBJECTS.incarnation(caller.id);
    #[cfg(not(target_os = "none"))] let gen = HOST_INC[caller.id as usize & 63].load(A) as u32;
    let p = (id as u64) << 32 | caller.id as u64;
    let cid = (task as u64) << 32 | gen.max(1) as u64;
    let [arg0, arg1, arg2] = a;
    let event = [opcode, caller.id as u64, arg0, arg1, arg2, task as u64];
    let ok = lock(|s| {
        let (clr, ai) = (!callee.inbox.owes(caller.id), afind(s, p, sync == 0));
        ai.map(|j| s[j][2] *= !(clr && s[j][0] == p) as u64);
        let z = |x: &mut [u64; 3]| x[2] *= !(x[0] == p && x[2] & 6 == 2) as u64;
        clr.then(|| s[..512].iter_mut().for_each(z));
        let slot = || s[..512].iter().position(|x| orphan(x, false));
        let i = (if sync == 0 { ai } else { slot() }).ok_or(nr)?;
        let ok = callee.inbox.post(event, caller.id, || !down(id));
        let (ae, q) = (s[i][2], CNT[0].fetch_add(1, R).wrapping_add(1));
        let n = (s[i][0] == p) as u64 * (ae as u16 as u64);
        let aw = ([q, ae >> 16][(n != 0) as usize] << 16) | n.min(0xFFFE) + 1;
        let w = [aw, (q << 4) | 2 | (sync & 8) as u64][(sync != 0) as usize];
        ok.then(|| s[i] = [p, cid, w]);
        Ok::<_, u64>(ok)
    })?;
    ok.then(|| scheduler::unpark_for_call(callee.main_task.load(A)));
    ok.then_some(id).ok_or(nr)
}

/// Answers one live, unrevoked call the current domain took from `target`, once.
pub fn reply(target: u32, value: u64) -> bool {
    let me = crate::core_local::CoreLocal::get().current_pd_ref();
    let pd = app_resources::accepts_ipc(target).then(|| DOMAIN_REGISTRY.get(target));
    let r = pd.flatten().zip(crate::ipc::sender::current_task(me.id));
    let Some(((d, task), (i, q))) = r.and_then(|x| Some((x, consume(Some(me), 0, x.0)?))) else {
        return false;
    };
    let ok = d.inbox.answer([1, me.id as u64, value, 0, 0, task as u64]);
    (!ok && i < 512).then(|| lock(|s| s[i][2] &= !((s[i][2] >> 4 == q) as u64 * 4)));
    (!ok && i > 511).then(|| lock(|s| s[i][2] += (s[i][0] == q && s[i][2] as u16 != !0) as u64));
    if !ok { me.inbox.refund(target); return false; }
    me.inbox.sent(target);
    let m = d.main_task.load(A);
    (!m.is_null()).then(|| scheduler::wake_answer(m));
    true
}

/// The kernel's own event for `pd` (sender domain 0, owed no answer), and a wake.
pub fn notify(pd: &ProtectionDomain, kind: u64, a: [u64; 3]) -> bool {
    let s = pd.inbox.post([kind, 0, a[0], a[1], a[2], 0], 0, || true);
    s.then(|| scheduler::unpark_thread(pd.main_task.load(A)));
    s
}

pub fn revoke(c: u32, t: u32, tid: u32, keep: bool) {
    let p = |x: &[u64; 3]| x[2] != 0 && x[0] as u32 == t && (c == 0 || (x[0] >> 32) as u32 == c);
    let m = |x: &[u64; 3]| p(x) && (tid == 0 || ((x[1] >> 32) as u32 == tid && x[2] & 8 == 0));
    lock(|s| {
        let (a, b) = s[..1536].split_at_mut(512);
        let k = [u64::MAX, a.iter().fold(0, |v, x| v.max(m(x) as u64 * x[2]))][keep as usize];
        a.iter_mut().for_each(|e| e[2] |= (m(e) && e[2] < k) as u64);
        (!keep && tid == 0).then(|| b.iter_mut().for_each(|e| e[0] *= !p(e) as u64));
    });
}

pub fn consume(m: Option<&ProtectionDomain>, c: u32, p: &ProtectionDomain) -> Option<(usize, u64)> {
    let (c, t, ph) = (m.map_or(c, |x| x.id), p.id, [6, 2][m.is_some() as usize]);
    let k = (c as u64) << 32 | t as u64;
    let z = ph < 3 && p.inbox.answers() == 0;
    let r = lock(|s| {
        m.map_or(true, |x| x.inbox.settle(t)).then_some(())?;
        let (mut b, mut bw, ai) = (1536, u64::MAX, afind(s, k, false).unwrap_or(1536));
        for (i, x) in s[..512].iter_mut().enumerate() {
            x[2] *= !(z && x[0] as u32 == t && x[2] & 6 == 6 && !live(p, x[1])) as u64;
            (b, bw) = [(b, bw), (i, x[2])][(x[0] == k && x[2] & 6 == ph && x[2] < bw) as usize];
        }
        let ov = b >= 512 || (bw & 1 != 0 && s[ai][2] >> 16 < bw >> 4);
        let use_a = ai < 1536 && [b > 511, s[ai][2] as u16 != 0 && ov][(ph == 2) as usize];
        let id = [s[b][1], s[ai][1]][use_a as usize];
        let ok = id != 0 && (use_a || bw & 1 == 0) && live(p, id);
        (use_a && ph == 2).then(|| s[ai][2] -= 1);
        (!use_a && b < 512).then(|| s[b][2] = ((ok && ph == 2) as u64) * ((bw & !6) | 6));
        STALE_REJECTED.fetch_add(!ok as u64, R);
        Some(ok.then_some(([b, ai][use_a as usize], [bw >> 4, k][use_a as usize])))
    });
    if r.is_none() && CNT[1].fetch_add(1, R) < 16 {
        crate::serial_println!("[pdx.reply.denied] sender={c} target={t} reason=no_obligation");
    }
    (r == Some(None)).then(|| m.map(|x| x.inbox.sent(t)));
    r.flatten()
}

fn orphan(x: &[u64; 3], a: bool) -> bool {
    let (c, t, r) = ((x[0] >> 32) as u32, x[0] as u32, &DOMAIN_REGISTRY);
    let no = || r.get(c).is_none_or(|d| !d.inbox.owes(t));
    let ok = |d: &_| live(d, x[1]) && (!a || d.inbox.answers() != 0 || (x[2] as u16 != 0 && !no()));
    x[2 * !a as usize] == 0 || !r.get(t).is_some_and(ok) || (!a && x[2] & 6 == 2 && no())
}
