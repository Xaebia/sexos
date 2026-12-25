# NVK frees its old scratch area only after the GPU left it

- **Seen:** `rays-house-breakdown3` on the x17 (v660) lost its RTX lane 2 of 2 times:
  exception 31, FAULT_PTE from a GPCCLIENT_T1 at an address unbound 4 ms before.
- **Read from the log:** the freed blocks grow 11.25 -> 22.5 -> 45 MiB, are allocated first
  and the older one is unbound at the next submit. That is NVK's area for shader scratch
  memory (`nvk_slm_area`), not a buffer of the program.
- **Cause:** when a shader needs more scratch, `nvk_queue_slm_state_update` drops the old
  area at the next submit, while frames submitted earlier may still use it. Our unbind takes
  effect at once.
- **Change:** the queue finishes its earlier work before it drops the old area. The area only
  grows, so this costs a few waits in a program's life.
- **x17, v660:** breakdown3 on Mesa 26 ran clean 2 of 2 with the change, but also 1 of 1
  without it, so that program does not prove the cause.
- **Proof still open:** `run nvk_sexos_scratch_check` grows the scratch area under running
  jobs on purpose. Expected: a build without the change faults or gives wrong numbers, one
  with it prints `result=pass`. On the host: `make -C ports/mesa check-scratch-host`.
