# Files kept only eight waiting requests

2026-12-18, self-build lane (PR 1507).

## What went wrong

A build on SexOS with several compilers at once sometimes never ended on fast
(KVM) runners. The compiler's threads, and single-threaded `clang` runs, slept for
ever waiting for the answer to a file request.

Files is one task. While it waits for the drive on behalf of one program, requests
from other programs that arrive are set aside (`servers/sexfiles/src/defer_queue.rs`)
and taken up afterwards. The queue had 8 places for ordinary requests. A ninth
request during one drive wait was dropped with
`[sexfiles.defer.drop] type=0x54 caller=N reason=stash_full`, nobody answered it,
and its program waited for the answer with no time limit. Fork run 50196477144
(copy 1) shows the four drops and the same four programs stuck.

## What changed

- `REQUESTS` is 64: one place for each program that can run (33 program rows and
  the services), since a program has one ordinary request in flight at a time.
  Document windows, cancellations and exit notices keep their own places.
- `tests/sexfiles_deferred.rs` names the number once (`ORDINARY`).
- Evidence kept from the hunt: Files says `[files.spin]` when it has polled for
  half a minute while it owes a reply or a commit; the Files client keeps the
  request in flight (`sex_app::files::flight()`), which the std watcher prints as
  `[std.watch.files]`; the gate prints a section "what Files says of itself" and
  where the cores were.

## Still open

A dropped request is still silent for the program that sent it. If the queue can
ever fill again, Files should answer "busy, ask again" instead of dropping.
