# Lazy program memory: reserve, first touch, decommit (2026-12-19)

Asked by the shared C/C++ toolchain lane (libc malloc, thread stacks, WebKit/JSC heaps):
address space a program can reserve without paying for frames, and a way to hand frames
back.

## ABI (named change, same syscall number)
`SYS_PROGRAM_MEMORY` 81 keeps GROW (top byte of rdi = 0) and gains two calls, both for
program rows only and self-only (`sex_pdx::program_memory`):
- RESERVE: rdi = `1 << 56 | pages`. Answers rsi = lowest reserved address. Address space
  only, taken downward from under the stack's guard page, so every call's range ends
  where the one before began. FULL when it would meet the heap.
- DECOMMIT: rdi = `2 << 56`, rsi = address, rdx = pages. Frees the frames of touched
  pages in the range (must lie inside the reservation). The range stays reserved and
  reads as zero when touched again. Untouched pages cost nothing.
Wrappers: `program_memory::reserve(pages)`, `program_memory::decommit(va, pages)`.

## Kernel
- First touch is the stack's path (`app_resources::stack_fault`), now asked for the main
  task and workers alike; the frame is recorded in the run's touched-page list, so run
  end, forced end and rebirth return it as they return stack pages.
- DECOMMIT clears every leaf, does one shootdown, then returns the frames
  (`sex_program_rules::lazy::decommit` holds the order).
- Rules: `crates/sex-program-rules/src/lazy.rs`, host test `tests/program_lazy_rules.rs`
  (run by `scripts/program_pool_host_gate.sh`).
- kernel/src +42 lines, budget file `spec/kernel_budget/2026-12-19-lazy-program-memory.toml`.

## Not in this slice
Per-range protection (guard pages after commit, read-only) and any change to W^X, which
stays on the program_code path.

## Proof owed
x17 run: a program reserves 1 GiB, touches and decommits pages from the main task and a
worker, free frames return to the starting count, and the run ends clean (acked=31).

## x17 proof (2026-12-19, image v524, normal entry)
`[heaptest.lazy] task=63 free_start=7771105 free_touched=7770015 free_after=7771055`, then
`[heaptest.ok]`: touching took 1,090 pages, decommit returned all but 50 (page tables stay).
No crash entries that start.
