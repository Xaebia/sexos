# The runtime answers malloc, free and nearbyint for programs with no C library

2026-12-18, self-build lane (megawave 6, P8).

Four std programs (git, pdf, spreadeagle, gestalt) did not link when built with the
compiler SexOS has. Packages they use keep code nothing calls: zlib-rs a C-allocator
path (`malloc`, `free`), pxfm a path through `nearbyint`/`nearbyintf`. The image
build's compiler (LLVM) drops that code; Cranelift keeps it, and the linker wants the
names.

New `scripts/selfbuild/sexrt-answers/` (two small crates) and a second archive in the
staged sysroot, `libsexrt_answers.a`, offered after `libsexrt.a` on every program's
link line (`post-link-objects` of the target description, `stage_program_tree.py`).
It has one member per group of names, so the linker takes a member only while its
names are unanswered: a program with `sex-libc` gets neither.

- `malloc`/`free`: real, over the program's Rust allocator, 16-byte aligned, with
  the block's size kept in front of it.
- `nearbyint`/`nearbyintf`: round to nearest, ties to even (the only rounding
  direction SexOS programs run in), by adding and taking away 2^52 (2^23).

Nothing changes for the image build (LLVM never asks for the archive).

Checked: both crates' host tests (rounding compared with the machine's own over
11,000 values); the stage script builds the archive and refuses one that defines
anything but the four names; rehearsal with `sexbuild stages --sysroot`: the four
stages build, git takes the alloc member, stdhello takes none, chello (which has
`sex-libc`) links with no duplicate. 120 of 124 Rust stages now build with the
compiler SexOS has. Left: kernel, Files, assuit, moan.
