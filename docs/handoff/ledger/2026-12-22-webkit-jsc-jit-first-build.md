# JavaScriptCore on SexOS: the interpreter runs, first JIT build

Lane P6 (megawave 6, issue 1557). Branch `claude/project-thread-78amkp`, PR 1585.

## Proven (2026-12-19)
`jsc` (WebKit `webkitglib/2.54`, interpreter) runs on SexOS under QEMU: `run jsc -e 6`
exits 0 and `run jsc -e print(6*7)` prints `[std.out] 42` (CI job 155657903111, commit
6a1b0b33). It needed first-touch program memory (kernel RESERVE/DECOMMIT, PR 1598, and
sex-libc's anonymous `mmap` over it), `posix_memalign` for 16 KiB blocks, random numbers
from `getentropy`, and `abort()` that names its callers.

## Added now (not yet proven)
A second build with the baseline and DFG JIT (`JSC_JIT=1`, workflow engine `jit`):

- JIT memory is one 64 MiB heap block, because SEAL only accepts heap pages.
- WebKit's `ENABLE_MPROTECT_RX_TO_RWX` mode brackets every write into JIT memory; on
  SexOS the bracket calls `SYS_PROGRAM_CODE` (OPEN before, SEAL after) instead of
  `mprotect`, so a page is never writable and executable at once.
- One thread compiles (`useConcurrentJIT` off): an open page is not executable, so a
  compiler thread must not open a page the JavaScript thread runs in.
- The gate's `--jit` step runs a function 200,000 times and wants a seal line and the
  right sum.

## Known gaps
- SEAL refuses bytes that spell WRPKRU/XRSTOR; today that stops jsc with a message.
  The assembler must re-encode such constants.
- The kernel prints a serial line per SEAL/OPEN call, which will dominate JIT time.
- A second JavaScript thread needs thread suspension without signals.
- No x17 run yet (needs an image with PR 1598).
