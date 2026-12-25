# NVK frees its old scratch area only after the GPU left it

- **Seen:** `rays-house-breakdown3` on the x17 (v660) lost its RTX lane 2 of 2 times:
  exception 31, FAULT_PTE from a GPCCLIENT_T1 at an address unbound 4 ms before.
- **Read from the log:** the freed blocks grow 11.25 -> 22.5 -> 45 MiB, are allocated first
  and the older one is unbound at the next submit. That is NVK's area for shader scratch
  memory (`nvk_slm_area`), not a buffer of the program.
- **Cause:** when a shader needs more scratch, `nvk_queue_slm_state_update` drops the old
  area at the next submit, while frames submitted earlier may still use it. Our unbind takes
  effect at once.
- **Change:** the queue keeps the old area on a list with the time point of the push that
  sets the new one (which first waits, on the GPU, for running shaders), and frees it at a
  later submit once that point has passed. The CPU never waits.
- **Proven cause (x17, v660):** `run nvk_sexos_scratch_check` grows the area under running jobs on
  purpose. Without a fix it faults in the first round (exception 31, unbound 26 ms before);
  with a first version that waited for the earlier jobs it passed 2 of 2, 42,975 numbers a
  round, but the growing submit took as long as the job before (136 to 294 ms). breakdown3 on
  Mesa 26 ran clean with and without it, so that program alone proves nothing.
- **Final version (x17, v660):** 2 of 2 `result=pass`, no wrong numbers, `earlier=busy/busy`
  on every growing job, submits of 0 to 6 ms, no old area unbound between the jobs of the
  round that the log still held. On the host: `make -C ports/mesa check-scratch-host`.
