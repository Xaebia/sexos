# RTX: a graphics pass can be stopped halfway

- Each program lane now lets the engine leave its channel between two triangles
  (GFXP) as well as between two compute thread groups (CTA). The service binds five
  buffers per lane with NV2080_CTRL_CMD_GR_CTXSW_PREEMPTION_BIND (0x20801211); their
  sizes come from GSP-RM's own context size table (ids 0x0b to 0x0f).
- Why: on x17 v631 and v632 a program with a bad semaphore address still froze
  Fernbank for good, while Doom went on. Only compute could be interrupted then.
  GUESS: GSP-RM's recovery meets one of Fernbank's long graphics passes and gives up
  on the engine. A run on the x17 decides.
- The buffers are in the lane's fixed page tables, privileged, so no shader reaches
  them and nothing has to be cleared when a lane changes programs.
- Cost: `hw phase=preempt_buffers` prints the bytes per lane; above 128 MiB, or when
  a size is missing or the bind is refused, the lane works as before.
- x17 check: `hw phase=preempt_mode` must say `graphics=gfxp ... result=Ok(())`; then
  Fernbank with `run gpufault` beside it must go on drawing after all three faults,
  and Doom must keep its frame rate.
