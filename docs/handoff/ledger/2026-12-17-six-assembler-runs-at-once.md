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
