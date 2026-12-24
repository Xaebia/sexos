// SPDX-License-Identifier: GPL-3.0-only
//! Stage 6b: a call or reply that waits hands its caller the first event of its own
//! inbox in registers (syscalls 102 and 103); stale/revoked queued replies are dropped.
use super::DOMAIN_REGISTRY as REG;
use crate::scheduler::{self, Task, SCHEDULERS};
use crate::{capability::ProtectionDomain, core_local::CoreLocal, interrupts::SyscallRegs};
use core::sync::atomic::Ordering::{Acquire as A, Relaxed as R};

pub fn take_event(pd: &ProtectionDomain) -> [u64; 6] {
    let e = core::iter::from_fn(|| pd.inbox.take())
        .find(|e| e[0] != 1 || e[5] == 0 || super::mailbox::consume(e[1] as u32, pd, 6).is_some())
        .unwrap_or([0; 6]);
    crate::service_restart::inbox(pd.id, e[0] != 0);
    e
}

pub unsafe fn deliver(task: *mut Task) {
    crate::ipc_v2::syscall::deliver(task);
    if (*task).deliver.swap(false, R) {
        let e = take_event(&*(*task).context.pd_ptr);
        let (f, o) = ((*task).context.kstack_top as *mut u64, [0, 6, 5, 3, 9, 7]);
        let v = [0, e[0], e[1] << 32 | (e[5] & 0xFFFF_FFFF), e[2], e[3], e[4]];
        (0..6).for_each(|i| *f.add(o[i]) = v[i]);
    }
}

unsafe fn run_recv(regs: &mut SyscallRegs, rep: bool) -> u64 {
    let core = CoreLocal::get();
    let sched = &SCHEDULERS[core.core_id as usize];
    let (a, b, c, d, e) = (regs.rdi as u32, regs.rsi, regs.rdx, regs.r10, regs.r8);
    sched.arm_handoff(true);
    let r = match rep {
        true => super::reply(a, b).then_some(a).ok_or(1),
        false => super::call(a, b, c, d, e),
    };
    sched.arm_handoff(false);
    let Ok(p) = r else { regs.rdi = 0; return r.unwrap_err(); };
    let (pd, task) = (core.current_pd_ref(), sched.current_task.load(A));
    (!rep).then(|| super::mailbox::revoke(p, pd.id, true));
    if !task.is_null() && task == pd.main_task.load(A) {
        rep.then(|| crate::service_restart::inbox(pd.id, false));
        regs.rax = 0;
        let t = REG.get(p).and_then(|d| d.main_task.load(A).as_ref());
        let h = t.map_or(core.core_id, |t| t.home.load(R));
        let home = [crate::smp::home_core(p as u64), h][(h < u32::MAX) as usize];
        let (rd, mut park) = (core::arch::x86_64::_rdtsc, true);
        let until = ((home != core.core_id) as u64) * (rd() + 40_000);
        while park && rd() < until {
            let q = (*task).state.snapshot().pending;
            park = !(q || pd.inbox.waiting() != 0);
            let _ = (!park && q).then(|| (*task).state.park(core.core_id));
            park.then(crate::smp::tlb::service);
            core::hint::spin_loop();
        }
        if park {
            (*task).deliver.store(true, R);
            scheduler::wait_for_message(regs as *const _);
            (*task).deliver.store(false, R);
        }
    }
    let e = take_event(pd);
    let from = e[1] << 32 | (e[5] & 0xFFFF_FFFF);
    (regs.rdi, regs.rsi, regs.rdx, regs.r10, regs.r8) = (e[0], from, e[2], e[3], e[4]);
    0
}
pub unsafe fn call_recv(regs: &mut SyscallRegs) -> u64 { run_recv(regs, false) }
pub unsafe fn reply_recv(regs: &mut SyscallRegs) -> u64 { run_recv(regs, true) }
