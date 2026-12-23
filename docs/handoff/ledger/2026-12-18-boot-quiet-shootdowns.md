# Boot: no shootdown interrupts while the other cores wait (megawave 6, lane P18)

Measured on the x17 (image v514, NVIDIA entry, `/mnt/project-files/x17-logs/v514/`):
kernel entry to first task 1,174 ms, first desktop frame at 1,297 ms.
`[boot.kernel.cost]` named only 79 ms of the 1,141 ms window (spawn 20, zero 40,
PCI walk 19) and counted `shootdowns=6872`. Each shootdown interrupts 15 halted cores
and waits for all of them.

While `BOOT_PHASE` is below `SchedulerRunning` every other core sits in the wait loop of
`smp::limine_ap_entry` and has run no task, so it holds no translation that BOOT
changes. `smp::tlb::request` now only invalidates locally in that phase. When a core
leaves the wait it calls `tlb::forget_all()` (CR4.PGE off and on), which drops every
translation it holds, global ones included, before it runs anything.

- Kernel: +12 lines (`spec/kernel_budget/2026-12-18-boot-quiet-shootdowns.toml`).
- No ABI change. After hand-over shootdowns work as before (`scripts/smp_gate.py`
  still needs at least one for a retired program).
- Expected on the x17: `shootdowns` near 0 in `[boot.kernel.cost]` and the window down by
  most of a second. Not booted on the x17 yet.

## 2026-12-19: x17 result and more named parts
x17 v518 (normal entry): `shootdowns=0`, kernel boot window 965 ms (v514: 1,141 ms with
6,872 shootdowns). Only 105 ms of the window is named (spawn, zero, pci_walk), so the
`[boot.kernel.cost]` line gains five parts: `log` (every logged line: formatting, log
ring, screen; lies inside the others) and four consecutive stretches of `init`
(`services`, `memory`, `grants`, `iommu`) through `boot_cost::lap`. Measurement only.

## 2026-12-19: where the kernel's boot second goes, and the first cut
x17 v532 (normal entry) with the split cost line: window 1,254 ms, of which
`records` 858 ms (program_records::init, 4,096 records), `devices` 208 ms, `grants` 97 ms,
`services` 48 ms, `log` 42 ms, `iommu` 30 ms, `memory` 10 ms, `capture` 3 ms.
Each record's task took one page-aligned 20 KiB heap allocation for its kernel stack;
the heap is a first-fit free list. `scheduler::guarded_kernel_stack` now carves stacks
(guard page and all, as before) from 2 MiB blocks. Stacks were never freed, so nothing
else changes. Unproven until the next x17 boot shows `records_cycles`; if it stays high
the cause is elsewhere in that loop (the per-record table reservation is next).
The cost line prints four parts a line (`[boot.kernel.cost]`, `[boot.kernel.cost.more]`)
because the boot log keeps 256 bytes a line.

## 2026-12-19: second cut (x17 v536 result)
v536 with the stacks carved: kernel boot window 618 ms (v532: 1,254 ms), `records` 264 ms
(was 858 ms), `devices` 206 ms, `grants` 76 ms. The same fault remained for each task's
register area (a 64-byte-aligned heap allocation), so `scheduler::carve` now serves both
from the 2 MiB blocks and a task holds its area as `&'static mut`. Tasks were never freed.
