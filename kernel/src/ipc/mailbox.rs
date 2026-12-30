// SPDX-License-Identifier: GPL-3.0-only
//! Calls, answers and kernel events over each domain's inbox (`ipc_v2::inbox`),
//! guarded by one O(1) open-addressed table (Knuth backward-shift deletion, zero
//! tombstones) of incarnation-bound sync reply slots (`<=512`) and async records (`<=1024`).
use crate::{app_resources, capability::*, ipc::DOMAIN_REGISTRY, scheduler, service_restart::down};
use core::sync::atomic::{AtomicU64, Ordering::*};

pub const REPLY_SLOTS: usize = 512;
// [0..2048] table, [2048] zero sentinel, [2049]=[sync_count, async_count, seq].
// x[0]: 0=empty >0=key; x[2] bit 63: 0=sync (<=512), 1=async (<=1024) => >=512 empty always.
static mut ST: [[u64; 3]; 2050] = [[0; 3]; 2050];
static CNT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2]; // 0=denied, 1=lock
pub static STALE_REJECTED: AtomicU64 = AtomicU64::new(0);
#[cfg(not(target_os = "none"))]
pub static HOST_INC: [AtomicU64; 64] = [const { AtomicU64::new(1) }; 64];

fn lk<V>(f: impl FnOnce(&mut [[u64; 3]]) -> V) -> V {
    while CNT[1].swap(1, Acquire) != 0 {
        #[cfg(target_os = "none")] crate::smp::tlb::service();
        core::hint::spin_loop();
    }
    let s = unsafe { &mut *core::ptr::addr_of_mut!(ST) };
    (f(s), CNT[1].store(0, Release)).0
}
fn g(s: &mut [[u64; 3]], k: u64, mut f: impl FnMut(&mut [[u64; 3]], usize, [u64; 3]) -> bool) {
    let (mut d, mut n, a) = (((k >> 32) * 37 ^ k) as usize & 2047, 2048, k >> 32 > 0);
    let mut p = |s: &mut [[u64; 3]], j| f(s, j, s[j]) && s[j][0] > 0 && (z(s, j), true).1;
    (0..).any(|_| !p(s, d & 2047) && (d += 1, n -= 1, n < 1 || a && s[d - 1 & 2047][0] < 1).2);
}
fn z(s: &mut [[u64; 3]], mut i: usize) {
    let mut j = (s[2049][(s[i][2] >> 63) as usize] -= 1, s[i] = [0; 3], i).2;
    while (j = j + 1 & 2047, s[j][0] > 0).1 {
        let r = ((s[j][0] >> 32) * 37 ^ s[j][0]) as usize;
        ((j.wrapping_sub(r) & 2047) >= (j.wrapping_sub(i) & 2047)).then(|| (s.swap(i, j), i = j));
    }
}
#[cfg(target_os = "none")]
fn live(pd: &ProtectionDomain, id: u64) -> bool {
    let t = (id >> 32) as u32;
    let a = [pd.main_task.load(Acquire), pd.trampoline_task.load(Acquire)];
    let ok = a.map(|q| !q.is_null() && unsafe { (*q).id == t && !(*q).state.snapshot().exited });
    crate::capability_table::OBJECTS.incarnation(pd.id).max(1) == id as u32 && (ok[0] || ok[1])
}
#[cfg(not(target_os = "none"))]
fn live(pd: &ProtectionDomain, id: u64) -> bool {
    let w = HOST_INC[pd.id as usize & 63].load(Acquire);
    w as u32 == id as u32 && (w >> 32 == 0 || w >> 32 == id >> 32)
}

/// Legacy / fire-and-forget call through Domain capability `cap_id` (never bricks SLOTS).
pub fn call(cap_id: u32, opcode: u64, arg0: u64, arg1: u64, arg2: u64) -> Result<u32, u64> {
    send(cap_id, opcode, [arg0, arg1, arg2], 0)
}
pub(crate) fn send(c: u32, opcode: u64, [arg0, arg1, arg2]: [u64; 3], sy: u8) -> Result<u32, u64> {
    let caller = crate::core_local::CoreLocal::get().current_pd_ref();
    let Some(CapabilityData::Domain(id)) = (unsafe { (*caller.cap_table).find(c) }).map(|x| x.data)
        else { return Err(sex_pdx::ERR_CAP_INVALID) };
    [Err(sex_pdx::ERR_SERVICE_NOT_READY), Ok(0)][app_resources::accepts_ipc(id) as usize]?;
    let callee = DOMAIN_REGISTRY.get(id).ok_or(sex_pdx::ERR_CAP_INVALID)?;
    let task = crate::ipc::sender::current_task(caller.id).ok_or(sex_pdx::ERR_CAP_INVALID)?;
    #[cfg(target_os = "none")] let v = 1u32.max(crate::capability_table::OBJECTS.incarnation(caller.id));
    #[cfg(not(target_os = "none"))] let v = 1u32.max(HOST_INC[caller.id as usize & 63].load(Acquire) as u32);
    let event = [opcode, caller.id as u64, arg0, arg1, arg2, task as u64];
    let (p, n) = ((id as u64) << 32 | event[1], event[5] << 32 | v as u64);
    lk(|s| {
        let (k, u, mut ai, mut b) = (!callee.inbox.owes(caller.id), (sy < 1) as usize, 2048, 2048);
        (s[2049][u] >= 512 << u).then(|| g(s, 0, |_, _, x| orp(x, u as u64)));
        g(s, p, |s, j, x| {
            (x[0] == p && x[2] >> 63 > 0).then(|| (ai = j, k.then(|| s[j][2] = 1 << 63)));
            (b > 2047 && s[j][0] < 1).then(|| b = j);
            k && x[0] == p && x[2] & (1 << 63 | 6) == 2
        });
        let i = [ai, b][(sy > 0 || ai > 2047) as usize];
        let o = s[i][0] > 0 || s[2049][u] < 512 << u;
        (o && callee.inbox.post(event, caller.id, || !down(id))).then_some(())?;
        let q = (s[2049][2] = s[2049][2].wrapping_add(1), s[2049][2]).1;
        let e = (s[2049][u] += (s[i][0] < 1) as u64, s[i][2]).1;
        let aw = [1 << 63 | q << 16 | 1, e + (!e as u16 > 0) as u64][(e as u16 > 0) as usize];
        Some(s[i] = [p, n, [aw, q << 4 | 2 | (sy & 8) as u64][1 - u]])
    }).ok_or(sex_pdx::ERR_SERVICE_NOT_READY)?;
    Ok(id).inspect(|_| scheduler::unpark_for_call(callee.main_task.load(Acquire)))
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
    let k = (me.id as u64) << 32 | target as u64;
    let a = |x: [u64; 3]| x[2] + (x[0] == k && x[2] >> 63 > 0 && !x[2] as u16 > 0) as u64;
    let b = |x: [u64; 3]| [x[2] & !((x[0] == k && x[2] >> 4 == q) as u64 * 4), a(x)][i];
    (!ok).then(|| lk(|s| g(s, k, |s, j, x| (s[j][2] = b(x), false).1)));
    if !ok { me.inbox.refund(target); return false; }
    me.inbox.sent(target);
    let m = d.main_task.load(Acquire);
    ((!m.is_null()).then(|| scheduler::wake_answer(m)), true).1
}

/// The kernel's own event for `pd` (sender domain 0, owed no answer), and a wake.
pub fn notify(pd: &ProtectionDomain, kind: u64, a: [u64; 3]) -> bool {
    let s = pd.inbox.post([kind, 0, a[0], a[1], a[2], 0], 0, || true);
    s && (scheduler::unpark_thread(pd.main_task.load(Acquire)), true).1
}

pub fn revoke(c: u32, t: u32, d: u32, q: bool) {
    let p = |x: [u64; 3]| x[0] > 0 && x[0] as u32 == t && (c == 0 || (x[0] >> 32) as u32 == c);
    let m = |x, h| (p(x) && x[2] < h && (d < 1 || x[1] >> 32 == d as u64 && x[2] & 8 < 1)) as u64;
    let u = |x| !q && d < 1 && p(x) && x[2] >> 63 > 0;
    let (k, mut h) = ((c as u64) << 32 | t as u64, [1 << 63, 0][q as usize]);
    lk(|s| {
        q.then(|| g(s, k, |_, _, x| (h = h.max(m(x, 1 << 63) * x[2])) != ()));
        g(s, k, |s, i, x| (s[i][2] |= m(x, h), u(x)).1);
    });
}

pub fn consume(m: Option<&ProtectionDomain>, c: u32, p: &ProtectionDomain) -> Option<(usize, u64)> {
    let (c, t, y) = (m.map_or(c, |x| x.id), p.id, m.is_some());
    let r = lk(|s| {
        m.map_or(true, |x| x.inbox.settle(t)).then_some(())?;
        let (k, mut ai, mut q) = ((c as u64) << 32 | t as u64, 2048, (u64::MAX, 2048));
        g(s, k, |_, j, x| {
            (x[0] == k && x[2] >> 63 > 0).then(|| ai = j);
            (x[0] == k && x[2] & (1 << 63 | 6) == 6 - y as u64 * 4).then(|| q = q.min((x[2], j)));
            y && x[0] == k && x[2] & (1 << 63 | 6) == 6 && p.inbox.answers() < 1 && !live(p, x[1])
        });
        let ov = q.1 > 2047 || q.0 & 1 != 0 && (s[ai][2] << 1) >> 17 < q.0 >> 4;
        let a = ai < 2048 && [q.1 > 2047, s[ai][2] as u16 != 0 && ov][y as usize];
        let i = [q.1, ai][a as usize];
        let ok = s[i][1] != 0 && (a || q.0 & 1 == 0) && live(p, s[i][1]);
        s[i][2] = (s[i][2] - (a && y) as u64) | ((!a && ok && y) as u64 * 4);
        (i < 2048 && (!a && !(ok && y) || a && !y && orp(s[i], 1))).then(|| z(s, i));
        (!ok && STALE_REJECTED.fetch_add(1, Relaxed) < !0).then(|| m.map(|x| x.inbox.sent(t)));
        Some(ok.then_some((a as usize, [q.0 >> 4, k][a as usize])))
    });
    if r.is_none() && CNT[0].fetch_add(1, Relaxed) < 16 {
        crate::serial_println!("[pdx.reply.denied] sender={c} target={t} reason=no_obligation");
    }
    r.flatten()
}

fn orp(x: [u64; 3], a: u64) -> bool {
    let (c, t, r) = ((x[0] >> 32) as u32, x[0] as u32, &DOMAIN_REGISTRY);
    let no = || r.get(c).is_none_or(|d| !d.inbox.owes(t));
    let ok = |d: &_| live(d, x[1]) && (a < 1 || d.inbox.answers() > 0 || !no());
    x[0] > 0 && x[2] >> 63 == a && (!r.get(t).is_some_and(ok) || a < 1 && x[2] & 6 == 2 && no())
}
