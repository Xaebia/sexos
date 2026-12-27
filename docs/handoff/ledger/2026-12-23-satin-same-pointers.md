# The same pointers on the CPU and the GPU: shader side (2026-12-23)

- `sex_satin::shared_check`: a tree of ordinary Rust references is built on the CPU and a
  shader walks it through those same references, then leaves its counts in the nodes.
- Bobbin: local variables can hold buffer addresses (pointers), not only 64-bit integers.
- bobbinsuite binds the end of its memory a second time at the address the program has it at.
  The GPU service refuses that today, so `case=satin_same_pointers` says `result=skip` until
  it takes a program's own pinned memory at its own address (after PR 1701).
- Passes in the simulator. Not run on the x17.
- x17 (v628 and v629, images with PR 1706): `satin_same_pointers` passes.
