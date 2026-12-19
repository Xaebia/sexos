# The C library builds with the compiler on SexOS

2026-12-18, self-build lane (no C library thread is active; the coordinator handed it over).

`crates/sex-libc` stopped 17 of the image's 121 Rust build stages from building with
the only backend the compiler on SexOS has (Cranelift), for two reasons.

1. Seven `asm!` `sym` operands (setjmp.rs, wide.rs, locale.rs). The functions they
   named are exported under their C names where that assembly is built, so the
   assembly now names them directly (`jmp setjmp`, `call strtod`).

2. Variable arguments. Cranelift can neither define a C-variadic function nor read a
   `va_list` (`va_arg`), so the whole `printf` family and `open`, `openat`, `fcntl`,
   `ioctl`, `syscall`, `err`/`warn`, `sem_open`, `sscanf` (21 definitions) were out.
   New `src/va.rs`:
   - `variadic!` wraps each definition. Built by LLVM (the image build) it writes
     the function out exactly as before.
   - Under `--cfg sex_plain_va` it makes the entry point in assembly (register save
     area and `va_list` as the System V x86-64 convention lays them out, then a call
     of the body with a pointer to the list) and `VaList` becomes that pointer with a
     hand-written `next_arg` for integers, pointers and `double`.
   - New `build.rs` sets `sex_plain_va` when the compiler's own host is a SexOS
     target, or when `SEX_LIBC_PLAIN_VA=1` (for tests on a build machine).

Checked:

- Image build unchanged: chello (std target) is byte-identical before and after;
  threads (no-std program target) has byte-identical machine code (only the hash in
  Rust symbol names moves, because the crate gained a build script).
- `cargo test -p sex-libc` on Linux: 45 pass, and 45 pass again with
  `SEX_LIBC_PLAIN_VA=1`, where the assembly entries and the hand reader are the code
  under test (new tests pass 8 integers and 10 doubles, so both the register save
  area and the stack are read).
- With the Cranelift backend and `SEX_LIBC_PLAIN_VA=1`, 115 of the 121 stages build
  and link (99 before). Left: git, pdf, gestalt (four C names at link), sexgate and
  assuit (need the sysroot's C compiler on the build machine), moan (prebuilt FFmpeg).

Not done: `long double` arguments (unsupported in both builds, as before).
