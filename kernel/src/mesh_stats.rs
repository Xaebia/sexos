// SPDX-License-Identifier: GPL-3.0-only
//! SYS_STATS operations for Mesh and idle telemetry, answered before cpu_account (which keeps the rest):
//! each core's idle time and what it runs (read through `cpu_account::core_view`), program memory,
//! total idle entries (`OP_IDLE_WAKEUPS`; counter sum and `_rdtsc()` are read back-to-back without a
//! global lock, so delta telemetry may see minor cross-core skew), and who holds what as numbers (a domain's PKU
//! key, how many capabilities it holds, which domains it holds a domain capability to).
//! Never the capabilities themselves. IPC v2 endpoints name objects, not domains, so
//! they are counted but not linked. `None` for every other operation.
use sex_pdx::mesh_stats as wire;

pub fn syscall(regs: &mut crate::interrupts::SyscallRegs) -> Option<u64> {
    let (op, arg, arg2) = (regs.rdi, regs.rsi, regs.rdx);
    let (mut rsi, mut rdx, mut r10) = (0, 0, 0);
    let status = match op {
        wire::OP_CORE => {
            let t = unsafe { core::arch::x86_64::_rdtsc() };
            if let Some((idle, pd)) = crate::cpu_account::core_view(arg as usize, t) {
                (rsi, rdx, r10) = (idle, pd as u64, t);
                wire::OK
            } else { wire::INVALID }
        }
        wire::OP_MEMORY => {
            (rsi, rdx, r10) = (crate::program_frames::lent(), crate::program_frames::peak(), crate::program_frames::base());
            wire::OK
        }
        wire::OP_IDLE_WAKEUPS => {
            let (u, n) = crate::hal::acpi::idle_usage();
            rsi = u.iter().take(n.saturating_add(1)).fold(0u64, |a, &c| a.saturating_add(c));
            rdx = unsafe { core::arch::x86_64::_rdtsc() };
            wire::OK
        }
        wire::OP_ORGAN | wire::OP_LINK => {
            if let Some(pd) = crate::ipc::DOMAIN_REGISTRY.get(arg as u32).filter(|_| arg != 0 && arg < crate::ipc::MAX_DOMAINS as u64) {
                let held = (1..=1024).filter_map(|id| unsafe { &*pd.cap_table }.find(id));
                if op == wire::OP_ORGAN { (rsi, rdx) = (pd.pku_key as u64, held.count() as u64); wire::OK }
                else if let Some(d) = held.filter_map(|c| match c.data { crate::capability::CapabilityData::Domain(d) => Some(d as u64), _ => None }).filter(|&d| d > arg2).min() {
                    rsi = d; wire::OK
                } else { wire::NONE }
            } else { wire::INVALID }
        }
        _ => return None,
    };
    (regs.rsi, regs.rdx, regs.r10, regs.r8) = (rsi, rdx, r10, 0);
    Some(status)
}
