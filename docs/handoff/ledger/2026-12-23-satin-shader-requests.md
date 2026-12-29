# Shaders can ask their program for things (2026-12-23)

- `sex_satin::requests::Ring` and `crates/sex-bobbin/shaders/requests.glsl`: a shader puts a
  request (log a line, read a piece of a file, wake a thread) in a ring in memory that the
  CPU and the GPU share. The program serves it on its own thread with its own rights, and
  can do so while the dispatch still runs (`Device::submit_while`, `Queue::execute_while`).
- Nothing in the ring is trusted: each slot is copied once, a place taken and never filled
  is skipped once the dispatch is over, answers go only into buffers the program named, and
  a full ring drops requests and counts them instead of waiting.
- Bobbin: a memory barrier of CrossDevice scope is `MEMBAR.ALL.SYS` (ptxas `fence.acq_rel.sys`).
- `request_check` runs in the simulator and in bobbinsuite (`case=satin_requests`). There a
  shader also waits for its answer inside the same dispatch.
