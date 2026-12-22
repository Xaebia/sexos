# First-touch anonymous mmap in sex-libc

- What: anonymous `mmap` now takes address space from the kernel's RESERVE call (PR 1598,
  `sex_pdx::program_memory::{reserve, decommit}`) instead of `alloc_zeroed`, so a
  program can reserve gigabytes and pay only for pages it touches.
- Why: `run jsc` took every free page of the machine 1 MiB at a time and aborted:
  JavaScriptCore's allocators reserve large regions up front.
- How: `crates/sex-libc/src/vmspace.rs` keeps the reserved space (grows down in 64 MiB
  chunks, joined) and a free list. `munmap` of any page-aligned part and
  `madvise(DONTNEED/FREE)` call DECOMMIT; `MAP_FIXED` works inside the space; hints are
  honoured when free. Older kernels: fallback to the heap.
- Not done: `mprotect` (PROT_NONE guards) needs a kernel slice 2; file mappings unchanged.
- Proof: host tests `cargo test -p sex-libc vmspace`; cxxhello check "first-touch mmap"
  (1 GiB mapping, gate count 48 in scripts/program_std_gate.py).
- Also: `sys_abort` prints `[std.abort] callers=` (code addresses found on the stack, as
  file addresses for `llvm-addr2line -fCe PROGRAM`); a refused heap allocation prints
  `[std.alloc.refused] bytes= heap_pages=`; a full reservation prints `[libc.mmap.full]`.
  A first `run jsc` ended in a bare `[std.abort]`: C++ without exceptions turns a null
  `operator new` into a silent abort.
- posix_memalign/aligned_alloc/memalign take any power-of-two alignment. Above 4 KiB the
  block carries no header (exact layout from the heap, side table by address), so JSC's
  16 KiB MarkedBlocks cost 16 KiB, not 32. Refusals print `[libc.alloc.refused]`.
