# RTX: the GPU caches programs' CPU memory

- A program's CPU memory was mapped for the GPU as volatile, so every read went over
  PCIe again. It is now mapped so that the GPU's L2 cache may keep it.
- Around each batch: before its first commands L2_SYSMEM_INVALIDATE drops clean lines,
  so the GPU sees what the program wrote before handing the batch over; after its last,
  WFI and L2_FLUSH_DIRTY write back what the batch wrote before the fence is released.
- When a lane's channel is freed, NV_UFLUSH_L2_FLUSH_DIRTY (0x070010) writes back what a
  crashed batch left, before its pages can go to another program.
- Memory that the service lends (frame buffers, read-only shares) stays uncached.
- Why: the scene check draws 3,073 cubes from the same 36 corners in 5.6 ms on SexOS and
  in about 0.15 ms a frame under Linux with the same firmware and clock (x17, nouveau
  run of 12-23). On Linux those corners are in video memory.
- Measured on v632: with those corners in video memory the same frame takes the GPU
  131 us instead of 5,697 us, so reading them over PCIe is the whole gap.
- GUESS until the x17 run: that the L2 cache brings nearly the same, and that its
  operations cost less than they save for programs that send many small batches.
- x17 check: nvk_sexos_scene_check (fps, pixel_ok=1), empty frame (instances=0
  frame_us, 70 before), Doom's fps, Fernbank's frame time, bobbinsuite, Zebra's speed.
