# The self-build gate starts six assembler runs at once

Date: 2026-12-17. Lane L04 (self-build path B). Follow-up to
`2026-12-11-clang-assembles-for-the-native-compiler.md`.

## What changed

- `scripts/selfbuild/selfasm` has six modules, each with its own routine in assembly
  and one inline instruction. The compiler makes a unit of code per module and
  assembles them side by side, so on SexOS it starts six clang runs close together in
  every run of `cargo_program_gate.py`. The program prints `parts=21` (1+2+...+6).
- Job `native-rustc` sets `SEXOS_GATE_WHOLE=1` where the runner has KVM with
  protection keys: the whole staged workspace is built on SexOS again there.

## Why

With KVM, two of six assembler runs one compiler started at once never ended (fork run
48938776534). The cause is not known. The gate's probe (stops a quiet build after 15
minutes and reads from the stopped machine where the runs are) needs the hang to
happen in front of it.

## Runs

- Fork run 50063153174, both attempts: emulated (the runner had no KVM), green, the six
  runs ended. So the hang has not been seen without KVM.

## Proof

Host: selfasm prints `selfasm: inline=42 global=7 parts=21 args=3`. QEMU: step "SexOS
builds and runs a std program" of job native-rustc builds and runs it on SexOS.

## What the first run with KVM showed (fork run 50122190495, copy 1 of 8)

Not the assembler. The whole workspace was nearly built (selfasm and its assembler runs
had ended) when the build went quiet: one compiler run, started long before and holding
about 190 MiB, never ended, and cargo waited for it. The probe looked at every core 150
times and never found either program on one: all their threads sleep in the kernel. In
the earlier run the two assembler runs that never ended were children of such a compiler
too. So the question is what a thread of a busy std program sleeps on and is never woken
from.

- `crates/sex-std` has a watcher (`sys::watch`), started only with `SEXOS_STD_WATCH=1`
  in the environment: when every thread of the program has slept for two minutes it
  writes one `[std.watch]` line per thread: what it waits for (lock word, join, sleep,
  child), the address, the value expected there and the value now.
- `sexbuild run` sets that variable for the tools it starts.
- The gate does not count those lines as progress and prints them with its evidence.

## Outcome (2026-12-18)

The cause was not the assembler: Files dropped the ninth request that arrived
during one drive wait. See `2026-12-18-files-kept-only-eight-waiting-requests.md`.
With the fix, a KVM runner built the whole staged workspace on SexOS (91 crates in
434.8 s, the fresh second build in 15.8 s) in fork run 50206425783. The twenty
test copies of the native job are gone again; the whole-workspace build stays on
for runners with KVM.
