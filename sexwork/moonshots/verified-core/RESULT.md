# Moonshot #12 — machine-checked kernel core: a stale capability can be revived by object reuse

**Status:** host model + concrete counterexample; no production/kernel code changed; no x17/Tether run.
Baseline `origin/master` = `73acfafcb6a5dd554e1c59cd64e7dfa9647b241b`.
Branch `moonshot/verified-core`; clean worktree `/Users/xmacbookm5/Projects/Sex/.worktrees/moon-verified-core`.

Artifacts:
[cap_lifecycle_model.py](cap_lifecycle_model.py) · [MODEL.md](MODEL.md) ·
[cap_lifecycle_output.txt](cap_lifecycle_output.txt) · [check.sh](check.sh) ·
[existing_tests_output.txt](existing_tests_output.txt) ·
new Loom witness [tests/model_loom_authority_lifecycle.rs](/Users/xmacbookm5/Projects/Sex/.worktrees/moon-verified-core/tests/model_loom_authority_lifecycle.rs) (registered in
`fuzz/models/Cargo.toml`).

## Verdict

`Generations::create` claims an object with a CAS on `object_owner`, then loads
`object_generation` in a **separate** atomic step
([capability_table.rs:118-127](/Users/xmacbookm5/Projects/Sex/.worktrees/moon-verified-core/kernel/src/capability_table.rs#L118-L127)):

```rust
if slot.compare_exchange(FREE, owner, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
    let generation = self.object_generation[object].load(Ordering::Acquire);
    return Some(ObjectCap { object: object as u32, generation, rights: rights::ALL, badge: 0 });
}
```

`end_incarnation(pd)` bumps the generation and frees every object owned by `pd`
([:175-182](/Users/xmacbookm5/Projects/Sex/.worktrees/moon-verified-core/kernel/src/capability_table.rs#L175-L182), `destroy` at
[:152-158](/Users/xmacbookm5/Projects/Sex/.worktrees/moon-verified-core/kernel/src/capability_table.rs#L152-L158)).  If that runs between the
creator's claim CAS and its generation load, the creator's late load returns the
**new** generation.  Another domain can then reuse the freed object at that same
generation, so the old creator's capability passes `OBJECTS.live`
([:136-141](/Users/xmacbookm5/Projects/Sex/.worktrees/moon-verified-core/kernel/src/capability_table.rs#L136-L141)):

* object is not FREE,
* `object_generation[object] == cap.generation`,
* so `live(cap)` is true even though the object now belongs to the other domain.

This is the stale-capability-after-regrant class: an all-rights root (and any copy
derived from it) is accepted for another domain's Endpoint/Notification object.
The model contains the full trace; it is **not** a hand-wavy TOCTOU — the two
atomic steps in the real Rust source are the whole window.

## Executable model and result

`cap_lifecycle_model.py` is a small-step, no-dependency Python state model of the
owner/generation words, with three threads: `create(pd1)`, `end_incarnation(pd1)`,
`create(pd2)`, one object.  Every atomic read / CAS / store is one step; all
interleavings are explored breadth-first, **no depth bound and no sampling**.
The checked property is:

```
SAFE:  for every capability returned by create(pd), in every reachable state:
         OBJECTS.live(cap)  ==>  object_owner[cap.object] == pd
```

`python3 cap_lifecycle_model.py` (also `bash check.sh`):

* **current code: violation found after 161 reachable states.**  The printed
  11-step trace is:

  ```
  1  A: reads owner[0] == FREE
  2  A: CAS owner[0] FREE -> 1 succeeds
  3  T: end_incarnation(1) bumps incarnation[1]
  4  T: scan reads owner[0] = 1
  5  T: owner read was pd 1 -> call destroy(0)
  6  T: destroy(0) bumps generation 1 -> 2
  7  A: loads object_generation[0] = 2
  8  A: create(1) RETURNS cap(object 0, generation 2)
  9  T: destroy(0) stores owner FREE
  10 C: reads owner[0] == FREE
  11 C: CAS owner[0] FREE -> 2 succeeds
     => cap(A) has generation 2 and owner is now pd 2: live(capA) == true
  ```

  (Step 6 is the bump inside destroy; the generation store is a read-modify-write
  loop in Rust and one atomic step in the model.  Step 7 is the separate load of
  source line 122.)
* **fixed shape: 152 reachable states, 0 violations.**  The fixed variant packs
  `(generation << 32) | owner` into one `AtomicU64` per object: `create` CASes
  `(g, FREE) -> (g, pd)` and returns `g` from that same word, and
  `end_incarnation` CASes `(g, pd) -> (next(g), FREE)`.  There is no second load to
  lose the race.  This is a model of a proposed fix, **not a production change**.

`MODEL.md` writes out the transition relation and the limits of the model.

## Why the kernel can hit this window

Static call-path support (not executed on x17):

* `service_restart::poll_one` sees the service main task exited and `Phase::Dead`,
  calls `program_workers::end(s.pd)` and then `teardown_pd(s.pd)`
  ([service_restart.rs:432-437](/Users/xmacbookm5/Projects/Sex/.worktrees/moon-verified-core/kernel/src/service_restart.rs#L432-L437)).
* `program_workers::end` only calls `state.exit()` on workers; its own comment says
  a running worker is "switched out at its next tick"
  ([program_workers.rs:148-159](/Users/xmacbookm5/Projects/Sex/.worktrees/moon-verified-core/kernel/src/program_workers.rs#L148-L159)).
  `teardown_pd` immediately calls `OBJECTS.end_incarnation(pd)`
  ([ipc_v2/syscall.rs:230](/Users/xmacbookm5/Projects/Sex/.worktrees/moon-verified-core/kernel/src/ipc_v2/syscall.rs#L230)).
* A service can have a worker task in the same PD: `SPAWN_ON` dispatches to
  `program_workers::spawn_service` ([syscalls/mod.rs:409](/Users/xmacbookm5/Projects/Sex/.worktrees/moon-verified-core/kernel/src/syscalls/mod.rs#L409)),
  which creates a `Task` with the same `pd`
  ([program_workers.rs:64](/Users/xmacbookm5/Projects/Sex/.worktrees/moon-verified-core/kernel/src/program_workers.rs#L64), `:115`).
  That worker can be on another core inside syscall 105 `OP_CREATE` ->
  `OBJECTS.create(pd)` ([ipc_v2/syscall.rs:238](/Users/xmacbookm5/Projects/Sex/.worktrees/moon-verified-core/kernel/src/ipc_v2/syscall.rs#L238))
  when the timer sees the dead main and runs teardown.  A third domain's worker can
  concurrently call `OP_CREATE` and claim the freed object.

**Falsifier:** prove that teardown can only run once every task that could call
`OP_CREATE` has left syscall/stop, or make the x17 probe below stay zero.  The code
above says `program_workers::end` does not wait for a running worker; this is strong
static evidence, but it has not been reproduced live (no x17 run in this moonshot).

## Existing tests: all green, none covers this interleaving

Ran on the clean worktree (summaries in `existing_tests_output.txt`):

| command | result | what it actually covers |
|---|---|---|
| `cargo test --manifest-path fuzz/models/Cargo.toml --test model_capability_table` | 3 passed | random **sequential** op sequences over create/derive/revoke/destroy/end_incarnation and a reference |
| `bash scripts/capability_v2_host_gate.sh` | 18 passed; 2 mutants caught | real table, sequential generations, torn-slot stress (readers vs install/revoke) and concurrent installs; **not** concurrent `Generations::create` vs destroy |
| `bash scripts/capability_revocation_host_gate.sh` | PASS; 1 mutant caught | slot `revoke_all` / terminal wiring, sequential |
| `RUSTFLAGS="--cfg loom" LOOM_MAX_PREEMPTIONS=3 cargo test --release --manifest-path fuzz/models/Cargo.toml --test model_loom_v2` | 9 passed | endpoint/notification + slot seqlock + racing installs + one racing-create/revoke test; **no call to `destroy` or `end_incarnation` anywhere in the file** (grep 0) |

`tests/capability_v2.rs` does include threaded stress (`concurrent_readers_never_see_a_torn_slot`,
`concurrent_installs_never_share_a_slot`) and the sequential
`destroyed_objects_are_reused_at_a_new_generation`; neither exercises create racing
the generation bump.  So the existing generation "reuse is safe" evidence is
sequential (`destroy(); create()` in one thread), which is exactly the assumption
this model breaks.

## Loom witness and a Loom limit

New test [tests/model_loom_authority_lifecycle.rs](/Users/xmacbookm5/Projects/Sex/.worktrees/moon-verified-core/tests/model_loom_authority_lifecycle.rs)
(registered as `model_loom_authority_lifecycle` in `fuzz/models/Cargo.toml`):

```
RUSTFLAGS="--cfg loom" cargo test --release --manifest-path fuzz/models/Cargo.toml \
    --test model_loom_authority_lifecycle
# test instrumented_claim_to_generation_window_revives_a_stale_root ... ok
```

It is an **instrumented copy** of the claim-then-load split with one explicit
`loom::thread::yield_now()` between the owner CAS and the generation load.  Loom
explores the interleaving, `late == other`, `live(late)` is true and the test records
that a stale root was revived.  This confirms the Python trace is a legal
interleaving of the Rust atomic steps.  It is not an assertion about unmodified
production code.

**Important measurement:** Loom 0.7.3 did **not** find this window on its own.  I
ran the same two-thread driver against the real `loom_authority::capability_table::Generations`
(creator `create(1)`, main polls `owner`, `destroy`, `create(2)`): Loom reported
`ok` with only 12 executions, all with `late.generation == 1`, `reused.generation ==
2`, `live == false`.  If I inserted one `crate::shim::spin_loop()` (a Loom yield)
between the owner CAS and the generation load in the scratch copy of the source,
Loom found `late.generation == 2, live == true` immediately.  Small toy probes show
the same gap: a direct CAS (or swap) after the owner poll is explored, while
preceding that RMW by a read of the generation word (or a load-then-store) is not.
I did not diagnose Loom; treat it as a tool/lowering limit: **a green Loom suite
is not proof here**, and the existing suite has no destroy/end_incarnation call at
all.  The Python enumeration has no partial-order reduction and does find the
trace.

## Scope: what is NOT modelled

* one object (object 0), two creating domains, one `end_incarnation(1)`/`destroy`,
  one reuse; no 4096-object/1024-incarnation limits and no object wrap;
* no `revoke(object)`, slot tables, rights/derive/badge checks, reply incarnations,
  endpoint/notification pools, `free`/`release_dead`, pool-entry reuse or syscall
  argument handling;
* no kernel scheduler, timer interrupt, teardown ordering, task exit or multi-core
  preemption mechanics — only the four atomic word operations are interleaved;
* sequential-consistency interleavings of atomic operations only.  Acquire/Release
  annotations are transcribed but not checked against a weak-memory model; compiler
  reordering and weak ARM64 behaviour are not modelled.  (The modelled window is
  plain atomic-operation interleaving; ordering annotations do not remove it.)
* no liveness/fairness/time; no generation-wrap (2^32) analysis;
* the fixed `AtomicU64` variant is an abstract proposal, not compiled or integrated;
* not modelled and not claimed safe: the separate TOCTOU between `object(slot)`'s
  live check and the later ENDPOINT operation/pool-entry use (another point worth
  probing), and anything in x17/Tether.

## Proposed fix (not applied here)

Replace the two `object_owner`/`object_generation` words with one `AtomicU64` per
object: `word = (generation << 32) | owner` (same 4096 × 8 bytes).  `create` does
one CAS `(g, FREE) -> (g, owner)` and returns the `g` from the same expected word;
`destroy` CASes `(g, owner) -> (next(g), FREE)`; `end_incarnation` re-reads the
word and only CASes when low half == pd; `live` reads the word once.  Keep
`spec_clamp` on the index.  This is what `steps_fixed` in the model checks (152
states, 0 violations).  Before adopting it, verify 64-bit atomics are lock-free on
both targets and that `revoke` (currently unused by the kernel, only by tests and
the doc comment) is moved to the same word CAS.

## First kernel integration probe (for the lead, x17 not run here)

Do this on a scratch branch, not a safety claim:

1. In a probe-only copy of `Generations::create`, load
   `g_before = object_generation[object].load(Acquire)` immediately **before** the
   owner CAS; after a successful CAS load `g_after` again.  If `g_before != g_after`
   increment an atomic counter and log `pd/object/g_before/g_after`.  This is a
   direct marker that a destroy bumped the generation inside the claim→load window
   (it is exactly the trace's step 6).  It changes no authority and can be gated
   behind a debug feature.
2. Drive a service that used `SPAWN_ON` to run a worker looping syscall 105
   `OP_CREATE` (optionally with `OP_DESTROY`), while its main task exits or is
   force-ended so `service_restart::poll_one` takes the `teardown_pd` branch.  A
   second domain also creating endpoints/notifications gives the reuse step.  Read
   the serial log for the marker.  If the service-worker path is unavailable,
   the fallback is a host stress harness over the real `Generations` with threads
   doing `create(1)` / `end_incarnation(1)` / `create(2)` and checking
   `owner == creator` on every returned cap; timing may make it weaker than the
   exhaustive model.
3. If the marker fires, implement the packed-word CAS above, re-run
   `python3 cap_lifecycle_model.py` (fixed variant 0 violations), the Loom witness,
   the capability gates above and the existing `cargo test` host gates; then repeat
   the x17 probe and confirm the marker stays zero.

**Bottom line:** the unsafe interleaving is real in the current `Generations`
state machine and is demonstrated by a bounded, exhaustive model with a concrete
trace; no live kernel reproduction or production fix was attempted in this branch.
