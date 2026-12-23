# What still stands between SexOS and building its own image (2026-12-18)

Self-build lane (path B). The compiler on SexOS is rustc with the Cranelift backend
only; cargo, the `wild` linker, `clang` (as assembler) and `sexbuild` run natively.
CI proves a staged workspace of 91 crates (sex-pdx, sex-app, sex-std and three
programs) built on SexOS. This list is what the rest of the tree needs.

How it was measured: the same backend on Linux
(`rustup component add rustc-codegen-cranelift-preview`, `RUSTFLAGS=-Zcodegen-backend=cranelift`)
against the kernel and nine services, with copies of the target files that Cranelift
accepts (see 1). Nothing here was run on SexOS yet unless it says so.

## Results

| Built with Cranelift on Linux | Result |
| --- | --- |
| `sex-kernel` | one fatal error (2), three intrinsics that would trap (3) |
| sexdisplay, silk-shell, sexnet, sexusb, sexgpu-nv, sexinput, sexbell, sexinit | build and link |
| sexfiles | one error (4), fixed in the same change as this list; then builds and links |
| `sex-libc` | cannot be built (4, 11) |

## Gaps

1. **Target files.** `x86_64-sex.json` and `x86_64-sex-app.json` name
   `llvm-target: x86_64-unknown-none` and no `cpu`. Cranelift stops with
   "binary format is unknown" and `BadName("generic")`. With
   `x86_64-unknown-none-elf` and `cpu: x86-64` it goes on. Fix in the stage script:
   the copies of the target files that go to SexOS carry those two fields, as the
   std target's copy already carries the native linker. No change for LLVM builds.
2. **Kernel: `extern "x86-interrupt"`.** 11 handlers in `kernel/src/interrupts.rs`
   and `kernel/src/device_irq.rs`. Cranelift: "call conv Interrupt(X86) is not yet
   implemented". Either the handlers become naked entry stubs that call
   `extern "C"` bodies (kernel lane), or the kernel waits for a native LLVM backend.
3. **Kernel: three intrinsics become traps.** `_rdrand64_step`
   (`kernel/src/hal/x86_64.rs:16`), `_mm_mfence`, `_mm_clflush`: Cranelift compiles
   them to a trap with only a warning. `_rdtsc` and `__cpuid` are fine. Fix: `asm!`
   for those three (8, 3 and 3 uses in the tree; `_mm_lfence` once).
4. **`sym` operands in `asm!`.** "asm! and global_asm! sym operands are not yet
   supported": `servers/sexfiles/src/home.rs:132` and `password_store.rs:67` (now
   changed to hand the function's address in a register), seven places in
   `crates/sex-libc` (`setjmp.rs`, `wide.rs`, `locale.rs`), and by reading
   `kernel/src/scheduler.rs`, `interrupts.rs` (not reached yet because of 2).
5. **No SSE in the kernel and the services.** Both are built for a target with SSE
   off (services keep no SSE state), and Cranelift does not know that rule. Measured
   on Files with its real flags: no SSE instruction in the Cranelift build's code
   (one `movhps` decoded from data), so integer code is safe; code that computes
   with floats would use SSE. The gate that builds a service on SexOS must scan for
   `%xmm` and fail on any. The kernel is unchecked until 2 is solved.
6. **`-Z build-std`.** The image build compiles `core` and `alloc` (kernel,
   services) and `std` (programs) from source with `-Z` flags. Native cargo is a
   stable-channel build and refuses `-Z`. Plan: the staged sysroot carries `core`
   and `alloc` built for the two bare targets, as it carries `std` today, and
   `sexbuild` leaves the flags out on SexOS.
7. **Sources offline.** `Cargo.lock` has 1,474 packages, 129 of them from git
   (storytold crafts, x9, Zebra). The stage script vendors crates.io packages for
   a small workspace; the whole tree needs all of them, the git sources, and files
   that crates include from outside their folder.
8. **C and C++ parts.** FFmpeg, Mesa, WebKit and the C library tests need native
   `clang` as a compiler plus `lld` and the C/C++ sysroot on SexOS. The tools exist
   (job `llvm-sexos`); nothing drives them natively yet.
9. **Not the release image.** Cranelift code is larger and slower than LLVM code
   (Files: 6.7 MB of code against 1.9 MB), so a natively built image will miss the size budgets (kernel code, editions) and
   is a development image until a native LLVM backend exists.
10. **Smaller things owed.** `std::env::current_exe` on SexOS; a jobserver across
    processes (cargo patch 0004 turns it off); Files should answer "busy, ask
    again" when its waiting queue is full instead of dropping.

11. **The C library cannot be built by this compiler.** `crates/sex-libc` defines
    variadic functions (`printf` and family): "Defining variadic functions is not
    yet supported by Cranelift". It stays a prebuilt part of the staged sysroot
    until a native LLVM backend exists.

## Sweep: every Rust stage of the image with this compiler's backend

Measured on Linux, 2026-12-18 12:00Z: each of the 121 `cargo_manifest` stages of
`sexos_build_spec.toml` built with its own target, flags and `-Z build-std`, plus
`-Zcodegen-backend=cranelift` (the only backend the compiler on SexOS has). Under
30 minutes on 4 cores for all of them.

| Result | Stages | Cause |
| --- | --- | --- |
| build and link | 99 | all 23 services, 49 of 60 no-std programs, 27 of 38 std programs |
| fail | 17 | `crates/sex-libc`: 7 `sym` operands (setjmp.rs 56-71, wide.rs 131/134, locale.rs 119) and about 25 variadic definitions (`printf` family, `open`, `fcntl`, `ioctl`, `syscall`, `err`/`warn`) |
| fail | 3 | link: git wants `malloc`/`free` (zlib_rs's C-allocator entry), pdf and gestalt want `nearbyint`/`nearbyintf` (pxfm). LLVM drops that unused code; Cranelift keeps it |
| fail | 2 | build scripts that need the C compiler of the SexOS sysroot, which this machine lacked (blake3 in sexgate, ring in assuit); not a compiler limit. Moan, one of the 17, also wants a prebuilt FFmpeg |

Update 13:00Z: the 17 are closed (ledger 2026-12-18-c-library-builds-with-the-compiler-on-sexos.md): with `sex_plain_va`, which the crate's build script sets on SexOS, 115 of 121 build and link.

So with gap 1 closed, 99 stages built on SexOS as they were. The 17 need one of: the
few dozen C entry points of sex-libc prebuilt in the staged sysroot (and left out of
the crate when it is built on SexOS), or variadic entry points written as assembly
that hand a `va_list` to the Rust bodies. That choice belongs to the C library lane.
The 3 link failures go away when the runtime in the sysroot answers those four names.
The kernel (`cargo_pkg`) is gap 2.

Packing: `cargo vendor` cannot pack the tree (one package name and version from two
git revisions); `scripts/selfbuild/vendor_tree.py` keeps each source in its own folder
(1,131 packages, 1.3 GB, of which 0.45 GB are Windows-only packages never compiled).

## Order proposed

1, 6 and 7 are this lane's and come first: with them the services and programs
build on SexOS. 3 and 4 are small source changes in other lanes. 2 and 5 decide
whether the kernel itself can be built before a native LLVM backend exists.

## Whole-tree stage (15:45Z)

`scripts/selfbuild/stage_whole_tree.py` packs the tree and all 1,131 outside packages
(1.6 GB in 5 tar files). Rehearsed on a build machine with
`sexbuild stages --sysroot` (the cargo line SexOS runs, no network, empty cargo
home, Cranelift, wild): 116 of 124 Rust stages build from the stage alone. Left:
kernel (interrupt handlers), Files (needs the scanned Moan plug-in first), git, pdf,
spreadeagle, gestalt (`malloc`/`free`/`nearbyint` from the runtime), assuit and moan
(C code). Ledger: 2026-12-18-whole-tree-stage.md.

Update 23:10Z: `libsexrt_answers.a` in the staged sysroot answers `malloc`, `free`,
`nearbyint` and `nearbyintf`; git, pdf, spreadeagle and gestalt build. 120 of 124.
Ledger: 2026-12-18-runtime-answers-malloc-nearbyint.md.

Update 23:25Z: `sexbuild stages` now puts each built program where the image keeps
it (`dest_artifact`), so Files finds the Moan plug-in it pins. 121 of 124. Left:
kernel (interrupt handlers), assuit and moan (C code).
