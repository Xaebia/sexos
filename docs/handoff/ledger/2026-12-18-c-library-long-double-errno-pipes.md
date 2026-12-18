# C library: long double maths, errno per thread, pipes, eventfd, strptime

2026-12-18, self-build lane (owner of `crates/sex-libc`). Ported from Gemini's draft
PR 1546 (branch `gemini/webkit-kaleidoscope`), reviewed and reduced to what is sound.

What a C or C++ program gets now:

- `long double` maths (`sinl`, `powl`, `ldexpl`, `lrintl`, `__fpclassifyl`,
  `__signbitl`, 48 entry points). Our C headers make `long double` the 80-bit x87
  type: an argument is 16 bytes on the stack and a result comes back in `%st(0)`. The
  library took and returned them as `double` in `%xmm0`, so every such call read
  garbage (the gap named in 2026-12-05-shared-c-cxx-sysroot.md). Each entry point is
  now a few assembly lines that load the argument from the stack, call the `double`
  function and return its answer in `%st(0)`. Precision is that of `double`.
- `errno` per thread: thread-local storage on the std target, a field of the thread's
  record on the no-std program target.
- `pipe`, `pipe2` (`O_NONBLOCK`, `O_CLOEXEC`), `eventfd`, `eventfd_read`,
  `eventfd_write`, `clock_nanosleep`, `canonicalize_file_name`, `strptime`;
  `nanosleep` refuses a bad time.

Changed against the draft:

- The assembly names the functions it calls directly (`call pow`), no `sym`
  operands: the compiler on SexOS (Cranelift) has none.
- `pipe2(O_NONBLOCK)` would have given waiting pipes: `sex-std`'s pipe ends had no
  such mode and `fcntl(F_SETFL)` ignored pipes. `crates/sex-std/src/sys.rs`: a pipe
  end has the mode now (read with nothing waiting, or write with no room, is
  `EAGAIN`), and `fcntl` gets and sets it.
- `strptime` `%s` reads at most 18 digits (19 could overflow).
- The main task's stack bounds are exact, not read off the stack pointer at some later
  moment: a std program's `_start` is two assembly lines now that hand the starting
  stack pointer to the Rust start (`crates/sex-std/src/sys.rs`). The top is that
  pointer up to the next 4 KiB, the size is the program manager's rule
  (PT_GNU_STACK size, 1 MiB when 0, at most 256 MiB; the kernel thread confirmed
  both). New `sys_sexos_main_stack`; `pthread_getattr_np` answers for the main task
  with it, and `sexos_jsc_stack_bounds` (for JavaScriptCore) answers for any thread.
  On the no-std program target the main task's stack stays unknown (ENOSYS).
- Left out: `ipc.rs` (a test-only model of pipes, not what SexOS runs).

Also: the table of C functions `dlopen` hands to shared objects (`posix.rs`) is an
assembly table of addresses now, as `sex-std`'s is. Its `extern` declarations gave
`malloc` and 23 others a second signature, which Cranelift refuses whenever both
land in one unit of code (it did once the crate grew).

Checked on a build machine: `cargo test -p sex-libc` 47 pass with and without
`SEX_LIBC_PLAIN_VA=1`; chello (std target) and threads (no-std program target) build
with LLVM and with Cranelift; the `long double` entry points disassemble the same
from both, and both start at the new `_start`. Not yet run on SexOS (every std program's start changed, so the image boot gate is the first proof): nothing in the image calls the new functions; the
sysroot's C smoke program is the place for a first caller.
