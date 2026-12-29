# Bobbin: functions with branches, loops and barriers inside ifs

- Calls to functions with branches are inlined SPIR-V to SPIR-V before lowering
  (`inline.rs`), with fresh ids. A function whose only return is its last instruction
  continues in the caller. Any other becomes a region: a convergence barrier like a
  loop's, whose merge every return branches to.
- Lanes that return out of loops leave those loops' barriers with `BREAK`. The simulator
  now tracks barrier membership and refuses a BSYNC or BSSY that would wait for ever.
- A loop inside an `if`: the lanes not in the `if` jump over it, so it runs unpredicated.
  `barrier()` inside an `if` is a predicated BAR.SYNC, as ptxas emits (the condition must
  be the same for the whole workgroup, as GLSL asks).
- Register allocation, hoisting and copy propagation see writes that lanes jump over:
  a later read may want what an earlier trip of an outer loop left in the register. Two
  regression programs in the differential test miscompile without this.
- Any number of conditions in a shader (it was 252).
- The differential test now makes functions (early returns, called twice), loops inside
  ifs, `if`s two deep and returns anywhere: 8,000 seeds, each also squeezed into 16
  registers, none wrong.
- Texture check: linear filtering of 3D textures may be off by the hardware's 8-bit
  weights; the first wrong word of each part is printed.
