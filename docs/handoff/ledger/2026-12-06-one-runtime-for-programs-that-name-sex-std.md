# One runtime for programs that name sex-std, built on SexOS

Date: 2026-12-06. Lane L04 (self-build path B).

## What changed

- The staged sysroot's runtime is now `libsexrt.a` (one member: crates/sex-std and all
  it reaches, as one relocatable object) named in the native target description's
  `post-link-objects`, not `sexrt.o` in `pre-link-objects`.
- `scripts/selfbuild/selfstd`: a second program built on SexOS by the gate. It names
  sex-std by path, as 32 of this tree's programs do.
- `stage_program_tree.py` stages crates/sex-std and the path crates it reaches again;
  `cargo_program_gate.py` builds and runs both programs.

## Why

An object in `pre-link-objects` is always linked. A program that names sex-std compiled
its own copy as well, so it would hold two runtimes (two entries, two sets of `sys_*`,
two of every static). An archive at the end of the linker's line is only taken when
something is still undefined: a build script or a ported program (no sex-std) takes the
whole member; a program that compiled sex-std has `_start` and `sys_*` already and
takes nothing.

Tried first and dropped: sex-std as a library in the sysroot with a small stand-in
crate re-exporting it. It links, but rustc then wants the procedural macros the runtime
was built with (const_fn, rustversion) by their exact hash, and those were built on
Linux for Linux.

## Known edge

A program that names a crate inside the runtime (say sex-pdx) but not sex-std gets its
own copy of that crate plus the runtime's. No program in the tree does that today.

## Proof

Linux rehearsal with the host wild: both programs link, each with one `_start` and one
`sys_write`. QEMU: the "std program built on SexOS" step of job native-rustc builds
selfhello with the archive runtime.

## Found in QEMU, 2026-12-11: no assembler on SexOS

The first merge-queue run built the whole workspace and the native compiler panicked
at `rustc_codegen_cranelift/src/global_asm.rs:213`. Cranelift does not assemble: for
`asm!` and `global_asm!` it starts itself again with the LLVM backend
(`std::env::current_exe()`, which SexOS std does not have, and an LLVM backend this
compiler does not carry). sex-pdx and the x86_64 crate use inline assembly, so no
program that compiles sex-std can be built on SexOS until an assembler is wired in.
The gate therefore builds `-p selfhello` only; selfstd stays staged, and building it
is the proof of the next change (native clang as the assembler, from the LLVM
cross-build master already has).
