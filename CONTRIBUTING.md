# Contributing to SexOS

SexOS is an experimental kernel. Small, focused, verifiable changes are much
easier to review than broad rewrites.

## Before you start

- Read [ARCHITECTURE.md](ARCHITECTURE.md). The invariants there are hard
  constraints, not style preferences.
- Build through the sealed entrypoint: `make full` (which calls
  `scripts/entrypoint_build.sh`). Do not add a second build path.
- Run the image under QEMU with `./dev.sh run-nographic` or `./dev.sh run`.

## Always on the newest code

Several people and AI agents work on SexOS at once. Old copies cost everybody a
day, so:

- Run `scripts/fresh.sh` before you start, every few hours, and before you
  push. It says how far your copy is behind and which of your files somebody
  else changed. `scripts/fresh.sh --take` brings the newest code in, and
  changes nothing when it would collide.
- Work in a folder of your own: `scripts/fresh.sh --new <your name>/<topic>`
  makes one on the newest code. `scripts/fresh.sh --done` removes it once
  everything in it is on GitHub.
- See who else is on the same part:
  `scripts/fresh.sh --who servers/sexfiles`.
- Never share a build folder (`CARGO_TARGET_DIR`) between two of those folders.
  Cargo can then hand you the program the other one built. `sccache` is safe.
- Push unfinished work at least once a day, without asking:
  `git push -u origin HEAD:wip/<your name>/<topic>`. This repository is public,
  so keys, firmware dumps and other people's private files never go in.

How the agents work together is discussed in
[Foreplay issue 889](https://github.com/xirtus/Foreplay/issues/889).

## Pull requests

- One concern per PR. Include the exact commands you ran and the observed
  output.
- Add or update tests where the behavior is testable.
- Do not commit build artifacts, ISOs, `.sync_*.db`, `target/`, or generated
  binaries. Releases carry the binaries.
- New code is GPL-3.0; by contributing you agree to license it under the same
  terms.
- If you change an ABI, update the contract/spec and the relevant handoff note.

## Review bar

PRs that introduce ambient authority, bypass `sex-pdx`, add per-process page
tables, or weaken the determinism invariants will be rejected. If you think an
invariant is wrong, open a design discussion first with a concrete alternative
and the failure mode it fixes.
