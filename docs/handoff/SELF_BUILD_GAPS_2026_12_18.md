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

## Order proposed

1, 6 and 7 are this lane's and come first: with them the services and programs
build on SexOS. 3 and 4 are small source changes in other lanes. 2 and 5 decide
whether the kernel itself can be built before a native LLVM backend exists.
