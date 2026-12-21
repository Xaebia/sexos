#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Exhaustive small-step interleaving model of kernel/src/capability_table.rs::Generations.

This is NOT production code and does NOT import Rust. It is a hand transcription of
the unsafe interleaving-sensitive paths of Generations:

  * create(owner):  claim object_owner with a CAS, THEN load object_generation
  * end_incarnation(pd): bump incarnation, scan object_owner, call destroy
  * destroy(object):  re-check owner is not FREE, bump generation, store FREE
  * live(cap): owner != FREE && object_generation == cap.generation

Only the object-generation word path is modelled.  We use one object (object 0),
two creating protection domains (pd 1 and pd 2) and one end_incarnation(1).  Each
Rust atomic read/CAS/store is one model step; local (non-atomic) bookkeeping is
folded into the step that performed the read.  Every interleaving of the three
threads is enumerated -- there is no depth bound and no random sampling.

The checked property is:

    (SAFE) if a capability returned by create(pd) is live at some reachable state,
           the object it names is owned by pd.

For the real code (variant "buggy") the search finds the counterexample below.
For the fixed variant (object owner and generation packed into one atomic word,
with create and destroy as one CAS on that word, modelled as a single compare step)
the same search finds no violation.

Run: python3 cap_lifecycle_model.py
"""
from collections import deque
from dataclasses import dataclass, replace
from typing import Optional

FREE, PD1, PD2 = 0, 1, 2
U32_MAX = 0xFFFF_FFFF


def next_generation(g: int) -> int:
    """kernel/src/capability_table.rs:223 next_generation."""
    return 1 if g == U32_MAX else g + 1


@dataclass(frozen=True)
class State:
    owner: int
    gen: int
    inc: int          # incarnation[1]; only bumped by the teardown, never read by the bug
    # program counters: 0..3/4 for create (4 = done), 0..5 for teardown (5 = done)
    pa: int
    pc: int
    pt: int
    # locals
    la: Optional[int] = None   # creator 1 snapshot / CAS expected generation
    lc: Optional[int] = None   # creator 2 snapshot / CAS expected generation
    lt: Optional[int] = None   # teardown's observed owner
    gt: Optional[int] = None   # teardown's observed generation (fixed variant)
    # capability returned by each creator (None until create returns a cap)
    ra: Optional[int] = None
    rc: Optional[int] = None


INITIAL = State(owner=FREE, gen=1, inc=1, pa=0, pc=0, pt=0)


# --- buggy variant -----------------------------------------------------------------
# Steady-state atomic actions of create()/destroy()/end_incarnation() as compiled from
# the current Rust source.  A switch after the owner CAS and before the generation
# load is exactly the interleaving this model is looking for.

def with_pc(s: State, which: str, pc: int, **kw) -> State:
    """Replace only the named thread's program counter plus the given local fields."""
    if which == "A":
        return replace(s, pa=pc, **kw)
    if which == "C":
        return replace(s, pc=pc, **kw)
    return replace(s, pt=pc, **kw)


def steps_buggy(s: State, which: str):
    out = []
    if which in ("A", "C"):
        pd = PD1 if which == "A" else PD2
        pc = s.pa if which == "A" else s.pc
        snap = s.la if which == "A" else s.lc
        if pc == 0:
            # scan reads owner[0]; object 0 is the only object of this model
            if s.owner != FREE:
                out.append((with_pc(s, which, 4), f"{which}: reads owner[0] != FREE -> object 0 not claimed"))
            else:
                out.append((with_pc(s, which, 1), f"{which}: reads owner[0] == FREE"))
        elif pc == 1:
            # object_owner[0].compare_exchange(FREE, pd, AcqRel, Relaxed)
            if s.owner == FREE:
                out.append((with_pc(s, which, 2, owner=pd), f"{which}: CAS owner[0] FREE -> {pd} succeeds"))
            else:
                out.append((with_pc(s, which, 0), f"{which}: CAS owner[0] failed; retry scan"))
        elif pc == 2:
            # let generation = self.object_generation[object].load(Acquire)
            if which == "A":
                out.append((with_pc(s, which, 3, la=s.gen), f"A: loads object_generation[0] = {s.gen}"))
            else:
                out.append((with_pc(s, which, 3, lc=s.gen), f"C: loads object_generation[0] = {s.gen}"))
        elif pc == 3:
            if which == "A":
                out.append((with_pc(s, which, 4, ra=s.la), f"A: create(1) RETURNS cap(object 0, generation {s.la})"))
            else:
                out.append((with_pc(s, which, 4, rc=s.lc), f"C: create(2) RETURNS cap(object 0, generation {s.lc})"))
    elif which == "T":
        # end_incarnation(1): bump incarnation, loop reads owner[0], destroy(0)
        if s.pt == 0:
            out.append((with_pc(s, which, 1, inc=s.inc + 1), "T: end_incarnation(1) bumps incarnation[1]"))
        elif s.pt == 1:
            out.append((with_pc(s, which, 2, lt=s.owner), f"T: scan reads owner[0] = {s.owner}"))
        elif s.pt == 2:
            if s.lt == PD1:
                out.append((with_pc(s, which, 3), "T: owner read was pd 1 -> call destroy(0)"))
            else:
                out.append((with_pc(s, which, 5), "T: owner read was not pd 1 -> no destroy"))
        elif s.pt == 3:
            # destroy: if self.owner(0).is_none() return false; then bump generation
            if s.owner == FREE:
                out.append((with_pc(s, which, 5), "T: destroy(0) re-check sees FREE -> returns false"))
            else:
                out.append((with_pc(s, which, 4, gen=next_generation(s.gen)),
                            f"T: destroy(0) bumps generation {s.gen} -> {next_generation(s.gen)}"))
        elif s.pt == 4:
            out.append((with_pc(s, which, 5, owner=FREE), "T: destroy(0) stores owner FREE"))
    return out


# --- fixed variant -----------------------------------------------------------------
# Proposed shape: one AtomicU64 per object holds (generation << 32) | owner.  create
# CASes ((gen, FREE) -> (gen, pd)) on that word and returns the generation it read;
# end_incarnation loops reading the word and CASing ((gen, pd) -> (next(gen), FREE)).
# Every check and every change is atomic on the same word.

def steps_fixed(s: State, which: str):
    out = []
    if which in ("A", "C"):
        pd = PD1 if which == "A" else PD2
        pc = s.pa if which == "A" else s.pc
        snap = s.la if which == "A" else s.lc
        if pc == 0:
            if s.owner != FREE:
                out.append((with_pc(s, which, 3), f"{which}: reads (gen, owner) with owner != FREE -> object 0 not claimed"))
            elif which == "A":
                out.append((with_pc(s, which, 1, la=s.gen), f"A: reads word (gen {s.gen}, FREE)"))
            else:
                out.append((with_pc(s, which, 1, lc=s.gen), f"C: reads word (gen {s.gen}, FREE)"))
        elif pc == 1:
            # CAS((gen, FREE) -> (gen, pd)) -- generation and claim are one atomic step
            if s.owner == FREE and s.gen == snap:
                out.append((with_pc(s, which, 2, owner=pd),
                            f"{which}: CAS word (gen {snap}, FREE) -> (gen {snap}, owner {pd})"))
            else:
                out.append((with_pc(s, which, 0), f"{which}: word changed since read -> retry"))
        elif pc == 2:
            if which == "A":
                out.append((with_pc(s, which, 3, ra=s.la), f"A: create(1) RETURNS cap(object 0, generation {s.la})"))
            else:
                out.append((with_pc(s, which, 3, rc=s.lc), f"C: create(2) RETURNS cap(object 0, generation {s.lc})"))
    elif which == "T":
        if s.pt == 0:
            out.append((with_pc(s, which, 1, inc=s.inc + 1), "T: end_incarnation(1) bumps incarnation[1]"))
        elif s.pt == 1:
            out.append((with_pc(s, which, 2, lt=s.owner, gt=s.gen), f"T: reads word (gen {s.gen}, owner {s.owner})"))
        elif s.pt == 2:
            if s.lt == PD1:
                out.append((with_pc(s, which, 3), "T: owner read was pd 1 -> try destroy CAS"))
            else:
                out.append((with_pc(s, which, 4), "T: owner read was not pd 1 -> no destroy"))
        elif s.pt == 3:
            # CAS((gen, pd1) -> (next(gen), FREE))
            if s.owner == PD1 and s.gen == s.gt:
                out.append((with_pc(s, which, 4, gen=next_generation(s.gen), owner=FREE),
                            f"T: CAS word (gen {s.gt}, owner 1) -> (gen {next_generation(s.gt)}, FREE)"))
            else:
                out.append((with_pc(s, which, 1), "T: word changed since read -> re-read (fixed loop)"))
    return out


def violation(s: State):
    """SAFE: a capability returned by create(pd) can be live only while pd owns the object."""
    for pd, ret in ((PD1, s.ra), (PD2, s.rc)):
        if ret is not None and s.owner not in (FREE, pd) and s.gen == ret:
            return (f"create({pd}) returned cap(object 0, generation {ret}); the object is now "
                    f"owned by pd {s.owner} at the SAME generation -> OBJECTS.live(cap) == true")
    return None


def explore(steps, label):
    """Breadth-first exhaustive exploration of all step interleavings."""
    parent = {INITIAL: None}            # state -> (predecessor, human step label)
    q = deque([INITIAL])
    checked = 0
    while q:
        s = q.popleft()
        checked += 1
        bad = violation(s)
        if bad:
            return s, bad, parent, checked, False
        for which in ("A", "T", "C"):
            for ns, why in steps(s, which):
                if ns not in parent:
                    parent[ns] = (s, why)
                    q.append(ns)
    return None, None, parent, checked, True


def trace_to(parent, state):
    out = []
    while parent[state] is not None:
        prev, why = parent[state]
        out.append((why, state))
        state = prev
    out.reverse()
    return out


def fmt_state(s: State) -> str:
    return (f"owner[0]={'FREE' if s.owner == FREE else s.owner} gen[0]={s.gen} "
            f"ra={s.ra} rc={s.rc} pcs=({s.pa},{s.pt},{s.pc})")


def main() -> int:
    bad, why, parent, n, clean = explore(steps_buggy, "buggy")
    print("=" * 78)
    print("VARIANT 1  current kernel Generations: claim owner, THEN read generation")
    print("=" * 78)
    print(f"reachable states checked before counterexample: {n}")
    if bad is None:
        print("UNEXPECTED: no violation found")
        return 1
    print("COUNTEREXAMPLE:", why)
    print("trace:")
    for i, (why, st) in enumerate(trace_to(parent, bad), 1):
        print(f"  {i:2d}. {why}")
        print(f"      -> {fmt_state(st)}")
    print()
    print("This is one legal interleaving of the three threads.  A create()'s owner CAS")
    print("and its later generation load are distinct atomic steps; end_incarnation(1)")
    print("bumped and freed the object inside that window, and create(2) then reused the")
    print("object at the generation A had already loaded into its capability.")
    print()

    bad2, why2, parent2, n2, clean2 = explore(steps_fixed, "fixed")
    print("=" * 78)
    print("VARIANT 2  fixed: (generation, owner) in ONE atomic word; CAS each update")
    print("=" * 78)
    print(f"reachable states checked (exhaustive, no depth bound): {n2}")
    print(f"violations: {'0' if clean2 else 'FOUND: ' + str(why2)}")
    if bad2 is not None:
        return 1
    print("SAFE holds in every reachable state of this model.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
