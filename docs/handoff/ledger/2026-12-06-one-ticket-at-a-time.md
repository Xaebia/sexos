# Two programs starting children at once: the first lost its ticket

Date: 2026-12-06. Lane L04 (self-build), found by `scripts/selfbuild/cargo_program_gate.py`.

## What happened

On 4 cores cargo starts two `rustc` at once. The second start was refused with
`[std.process.refused] ... why=No program by that name` and cargo reported
"could not execute process rustc: No such file or directory".

Files keeps ONE prepared ticket (`PREPARED` in `servers/sexfiles/src/fs_service.rs`).
A start is PREPARE (Files remembers path and arguments, answers a ticket), then Shell
reads that ticket. A second PREPARE before Shell's read replaced the first ticket, so
the first start found nothing. Any two starts close together could hit it: two threads
of one program, or two programs (cargo starting rustc while a rustc starts the linker).

## What changed

- Files (`prepare`): while a ticket waits, another program's PREPARE is answered
  `UNAVAILABLE` instead of replacing it. The wait ends when Shell reads the ticket, or
  after `TICKET_HOLD_MS` (10 s) if its preparer never started it. The preparer may
  replace its own ticket (it does when Shell was busy and it asks again). Spindle's
  PREPARE (no owner) is never refused.
- sex-std (`process::start`): one start at a time inside a program (`START` mutex,
  held from the PREPARE to Shell's answer), because two threads of one program are the
  same owner to Files. `UNAVAILABLE` from PREPARE (EAGAIN) is asked again for as long as
  a start waits for a free row (`ROOM_WAIT_MS`), not just 200 short rounds.

No wire format change. Starts were already one at a time in Shell; this makes the step
before it one at a time too, so parallel builds wait instead of failing.

## Proof

`cargo_program_gate.py` with `SEXOS_GATE_CORES=4` (CI job `native-rustc`).
