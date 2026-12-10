# Kernel rules crate: fifteen pure state machines leave the kernel tree

Kernel half-size plan, one more step. Fifteen files that hold only rules (no
hardware access, no kernel state, no allocator) moved from `kernel/src` to the new
crate `crates/sex-kernel-rules` (`no_std`, no dependencies). The kernel links the
crate and re-exports each module under its old name, so no call site changed and
the machine code is the same. Host tests now build the rules as an ordinary crate.

- Moved: `task_ownership`, `self_wait`, `scheduler_queue`, `scheduler_deadline`,
  `fault_transaction`, `ipc_ring`, `ipc_v2::{endpoint, inbox, notification, reply}`,
  `paging_state`, `views_rules`, `va_allocator`, `boot_frame_reservations`,
  `console_font`.
- Kernel code: 31,137 to 28,687 formatted lines; budget 28,735
  (`spec/kernel_budget/2026-12-06-kernel-rules-crate.toml`).
- This is a move inside kernel mode, not a move to a service: the code still runs
  in the kernel. What it buys is a kernel tree that holds only mechanism wired to
  hardware, and rules that are tested on the host without the kernel build.
- `scripts/check_self_wait.py` scans `kernel` and `crates/sex-kernel-rules`
  together for deadline references (`KERNEL_TREES`), so the closure is as strict
  as before.
- No behaviour change, no ABI change, no new log lines.
