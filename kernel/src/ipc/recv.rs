// SPDX-License-Identifier: GPL-3.0-only
//! Stage 6b: a call or reply that waits hands its caller the first event of its own
//! inbox in registers (syscalls 102 and 103); stale/revoked queued replies are dropped.
use super::{mailbox as mb, DOMAIN_REGISTRY as REG};
use core::sync::atomic::Ordering::{Acquire as A, Relaxed as R};

pub fn take_event(pd: &crate::capability::ProtectionDomain) -> [u64; 6] {
    let ok = |e: &[u64; 6]| e[0] != 1 || e[5] == 0 || mb::consume(None, e[1] as u32, pd).is_some();
    let e = Option::unwrap_or(core::iter::from_fn(|| pd.inbox.take()).find(ok), [0; 6]);
    crate::service_restart::inbox(pd.id, e[0] != 0);
    e
}

pub unsafe fn deliver(task: *mut crate::scheduler::Task) {
    crate::ipc_v2::syscall::deliver(task);
    if (*task).deliver.swap(false, R) {
        let [t, p, x, y, z, s] = take_event(&*(*task).context.pd_ptr);
        let v = [0, t, p << 32 | s as u32 as u64, x, y, z];
        let f = (*task).context.kstack_top as *mut u64;
        (0..6).for_each(|i| *f.add([0, 6, 5, 3, 9, 7][i]) = v[i]);
    }
}

unsafe fn run_recv(regs: &mut crate::interrupts::SyscallRegs, rep: bool) -> u64 {
    let (core, mut park) = (crate::core_local::CoreLocal::get(), true);
    let sched = &crate::scheduler::SCHEDULERS[core.core_id as usize];
    let (pd, task) = (core.current_pd_ref(), sched.current_task.load(A));
    let main = !task.is_null() && task == pd.main_task.load(A);
    let (a, b, w) = (regs.rdi as u32, regs.rsi, 1 | (!main as u8) * 8);
    sched.arm_handoff(true);
    let r = rep.then(|| super::reply(a, b).then_some(a).ok_or(1));
    let r = r.unwrap_or_else(|| mb::send(a, b, [regs.rdx, regs.r10, regs.r8], w));
    sched.arm_handoff(false);
    let Ok(p) = r else { regs.rdi = 0; return r.unwrap_err(); };
    if main {
        (!rep).then(|| mb::revoke(p, pd.id, (*task).id, true));
        rep.then(|| crate::service_restart::inbox(pd.id, false));
        regs.rax = 0;
        let t = REG.get(p).and_then(|d| d.main_task.load(A).as_ref());
        let h = t.map_or(core.core_id, |t| t.home.load(R));
        let away = [crate::smp::home_core(p as u64), h][(h < u32::MAX) as usize] != core.core_id;
        let until = (away as u64) * (core::arch::x86_64::_rdtsc() + 40_000);
        while park && core::arch::x86_64::_rdtsc() < until {
            let q = (*task).state.snapshot().pending;
            park = !(q || pd.inbox.waiting() != 0);
            let _ = (!park && q).then(|| (*task).state.park(core.core_id));
            park.then(crate::smp::tlb::service);
            core::hint::spin_loop();
        }
        park.then(|| (*task).deliver.store(true, R));
        park.then(|| crate::scheduler::wait_for_message(regs as *const _));
        park.then(|| (*task).deliver.store(false, R));
    }
    let [t, p, x, y, z, s] = take_event(pd);
    (regs.rdi, regs.rsi, regs.rdx, regs.r10, regs.r8) = (t, p << 32 | s as u32 as u64, x, y, z);
    0
}
pub unsafe fn call_recv(regs: &mut crate::interrupts::SyscallRegs) -> u64 { run_recv(regs, false) }
pub unsafe fn reply_recv(regs: &mut crate::interrupts::SyscallRegs) -> u64 { run_recv(regs, true) }
