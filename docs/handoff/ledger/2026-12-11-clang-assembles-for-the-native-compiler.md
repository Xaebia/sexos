# The native compiler gets an assembler: clang

Date: 2026-12-11. Lane L04 (self-build path B).

## What changed

- `patches/rustc-sexos/0019-clang-assembles-for-cranelift-on-sexos.patch`: on SexOS
  the Cranelift backend writes the text of `asm!` and `global_asm!` to a file beside
  the object and runs `clang --target=x86_64-unknown-none-elf -c -x assembler`, found
  by name (`/bin/clang`).
- Job native-rustc cross-builds the native clang (`build_llvm_sexos.sh --tools clang`,
  about an hour, kept between runs by its inputs) before the compiler, and the gate
  fetches it into `/bin`.
- `cargo_program_gate.py` builds the whole staged workspace again and runs selfstd,
  the program that names sex-std.

## Why

Cranelift does not assemble. It starts the compiler again with the LLVM backend
(`std::env::current_exe()`, `-Zcodegen-backend=llvm`); the compiler on SexOS has
neither, so it panicked at `global_asm.rs:213` on the first crate with inline
assembly (merge-queue run 48765272968). sex-pdx and the x86_64 crate use it, so
without an assembler no program of this tree can be compiled on SexOS.

## Known limits

- A program that uses inline assembly needs clang (about 60 MB) on the machine.
- `std::env::current_exe` is still missing in SexOS std.
- The clang cache is keyed on the LLVM build's own inputs, not on sex-std or sex-libc:
  a change there reaches this job's clang only when those inputs change (the
  llvm-sexos job and the nightly run build it fresh).

## First QEMU run (fork run 48851395016, emulated, 4 cores)

The assembler works: the build compiled sex-pdx, sex-std and sex-app on SexOS, with
clang started for the assembly. It then ran out of its two hours before the last
crate, because that runner had no hardware virtualization. So:

- `scripts/selfbuild/selfasm`: a third staged program with no dependencies and its own
  `asm!` and `global_asm!`. It proves the assembler in seconds.
- The gate builds the whole workspace (and runs selfstd) only with hardware
  virtualization; emulated, it builds and runs selfhello and selfasm. The result's
  `whole_workspace` says which.

## Second QEMU run (fork run 48898580946, with KVM)

The whole workspace reached sex-std and stopped there: `attempt to declare
sys_sexos_dlopen with signature () ... already declared with signature (i64, ...)`.
sex-std's build script listed what the library exports to shared objects as
`extern "C" { #[link_name = "sys_..."] fn sN(); }`, a second declaration of functions
the same crate defines. LLVM accepts that; Cranelift does not. The table of addresses
is now assembly (`.quad name` per export in `.data.rel.ro`, read through
`__sex_std_host`), which names a symbol without a signature. Nothing changes for a
program: the same names resolve to the same functions.

## Third QEMU run (fork run 48918865948)

Emulated: green (selfhello and selfasm built on SexOS, both ran). With KVM the whole
workspace built and selfstd ran, then the second build printed "Finished" and cargo
never ended. cargo joins its token helper thread when a build ends; on Linux a signal
wakes that thread, and the jobserver crate's in-process client (what SexOS gets) has
no wake, as its own source says. When the thread waited for a token, the join waited
for ever. `patches/cargo-sexos/0005` leaves the thread to end with the program. The
gate's failure text now leaves out idle lines and names runs that never ended.

## Fourth and fifth QEMU runs (fork runs 48938776534, 48956423158)

Fourth, with KVM: in the first build one compiler started six assembler runs close
together and two of them never ended (no fault, no output); the step waited its whole
two hours. The same code had passed that point in the run before, so it is a race, and
its cause is not known. Fifth, emulated: green.

What changed for it:

- The gate stops a build when no tool starts, ends or writes for 15 minutes (an hour
  emulated), then reads from the stopped machine, 150 times, where each run that never
  ended is executing: file address, next instructions, return addresses on its stack,
  or "it waits in the kernel".
- The whole workspace is built only with `SEXOS_GATE_WHOLE=1` (and KVM) until that
  race is found. By default the gate builds and runs selfhello and selfasm, with or
  without KVM. Owed: find the race with the probe, then make the whole build the
  default again.

## Proof

QEMU: step "SexOS builds and runs a std program" of job native-rustc builds selfhello
and selfasm on SexOS (the compiler starts clang for selfasm's assembly) and runs both.
With `SEXOS_GATE_WHOLE=1` and KVM it compiles x86_64, sex-pdx and sex-std on SexOS and
runs selfstd too; that passed in the third run's KVM attempt up to the end of the
first build. Host: clang assembles text of the same shape with the same arguments.
