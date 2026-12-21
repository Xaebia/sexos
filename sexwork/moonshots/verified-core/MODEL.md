# Small-step model: `Generations::{create,destroy,end_incarnation,live}`

This is the formal core behind `cap_lifecycle_model.py`.  It is a hand transcription
of the generation/owner word operations in `kernel/src/capability_table.rs` (not
generated from Rust and not linked into the kernel).

## State

One object (`object 0`) of the 4096-object array.  `owner ∈ {FREE=0, pd1, pd2}`,
`gen ∈ u32` (generation 1..), `incarnation[1]` (bumped by teardown, not used by the
faulting path).  Three threads, each with a program counter and at most one local
word:

| thread | program | local |
|---|---|---|
| A | `create(pd1)` | generation snapshot `la`, returned-cap generation `ra` |
| T | `end_incarnation(pd1)` | observed owner `lt` |
| C | `create(pd2)` | generation snapshot `lc`, returned-cap generation `rc` |

Initial state: `owner=FREE, gen=1, pa=pc=pt=0, ra=rc=None`.

## Transitions (current source, buggy variant)

Each row is one indivisible model step; all interleavings of steps from all three
threads are explored.

```
create(pd) [A or C]
  pc 0: read owner[0].  if != FREE -> done (object 0 not chosen)
                       if == FREE -> pc 1
  pc 1: CAS(owner[0], FREE -> pd).  success -> pc 2; failure -> pc 0
  pc 2: load generation[0] into local snapshot -> pc 3     <-- separate atomic step
  pc 3: return ObjectCap{object:0, generation:snapshot, rights:ALL, badge:0} -> done

end_incarnation(1) [T]
  pt 0: bump incarnation[1] -> pt 1
  pt 1: read owner[0] -> local lt -> pt 2
  pt 2: if lt != 1 -> done
        else -> pt 3 (call destroy(0))
  pt 3: destroy's owner() re-check: if owner[0] == FREE -> done
        else bump generation[0] = next_generation(generation[0]) -> pt 4
  pt 4: owner[0] := FREE -> done
```

`next_generation(g) = if g == u32::MAX { 1 } else { g + 1 }` (skips zero).

`live(cap)` is evaluated on the state: `owner[0] != FREE && generation[0] == cap.generation`.

## Property

```
SAFE: for every capability returned by create(pd), at every reachable state:
        live(cap)  ==>  owner[cap.object] == pd
```

(Equivalent statement for the concrete counterexample: a capability can become live
again only for the domain that created it, never for the domain that later owns its
reused object.)

## Search and result (buggy variant)

Breadth-first search over states, **no depth bound, no random sampling**.  It stops at
the first violation: after examining **161 reachable states** it finds an 11-step
trace (see `cap_lifecycle_output.txt`):

1. A reads owner=FREE.
2. A CASes owner FREE→1.
3. T bumps incarnation[1]; reads owner=1; enters destroy.
4. T bumps generation 1→2 (owner is still 1).
5. A loads generation 2.
6. A returns capA = {object 0, generation 2, all rights}.  (At this point owner=1.)
7. T stores owner FREE.
8. C reads owner FREE; C CASes owner FREE→2.
9. **capA is live now: owner=2 and generation=2 == capA.generation**, but capA was
   returned by create(1).  A derived copy with the same `(object, generation)` is
   accepted the same way.

This is the missing atomicity: step 2 (claim) and step 5 (load generation) are
separate atomic steps.  `end_incarnation(1)` runs entirely inside that window.

## Fixed variant (proposed, NOT applied)

One `AtomicU64` per object packs `(generation << 32) | owner`.  Modelled transitions:

```
create(pd)
  pc 0: load word (g, owner); if owner != FREE -> done
  pc 1: CAS word (g, FREE) -> (g, pd)             # one atomic step; if it fails -> pc 0
  pc 2: return ObjectCap{object:0, generation:g}  # g is from the CAS's word
  (there is no separate generation load)
end_incarnation(1)
  pt 1: load word (g, owner)
  pt 2: if owner == 1: CAS (g, 1) -> (next(g), FREE)   # one atomic step; fail -> re-read
live(cap): load word; owner != FREE && high(word) == cap.generation
```

Exhaustive BFS over the same three-thread scenario: **152 reachable states, 0
violations**.  The state space is finite because each thread has a finite program
and the only growth is `gen` (one bump by T).  This is a proof about the model, not
about the unmodified kernel.

## What this model does NOT cover

* only object 0, only two creating domains, one `end_incarnation(1)`, one destroy;
* no `revoke(object)`, slot revoke, rights/derive/badge checks, reply incarnations,
  endpoint/notification pool entries, pool reuse, `free`/`release_dead`;
* no 4096-object / 1024-incarnation bounds, no generation-wrap (2^32) case;
* no kernel interleaving of scheduler, timer interrupts, `teardown_pd` ordering or
  task exit (the report notes a plausible kernel call path separately);
* memory model is sequential consistency over atomic atomic operations; the Rust
  acquire/release annotations are not checked with a weak-memory model and compiler
  reordering is not modelled;
* no liveness, no fairness, no time; no claim that the `create` result is the only
  thing a caller does with the capability;
* the fix variant is an abstract model only; no production code was changed and no
  x17/Tether run was made.
