# RTX: the GPU may cache CPU memory that a program asks it to

- Every read of a program's CPU memory went over PCIe again, because the GPU mapped it
  as volatile. A BIND may now carry `BIND_CACHED` (flags bit 8): the GPU's L2 cache may
  keep that memory. A context's status page says whether the service knows it
  (`STATUS_CACHED_BINDS`, bit 1 of `Status::reserved`).
- Once a program has bound memory that way, each batch begins with L2_SYSMEM_INVALIDATE
  (the GPU sees what the program wrote before handing the batch over) and ends with WFI and
  L2_FLUSH_DIRTY before the fence. Programs that never ask get the same words as before.
- After an unbind, at the end of a session and when a lane's channel is freed, the L2 cache
  writes back and forgets CPU memory, so its pages can go to another program.
- Mesa asks for it for memory the application allocated (`VkDeviceMemory`) and for nothing
  else: not command buffers, events or query results.
- Measured, x17 v634, with ALL CPU memory cached: the scene check went from 170 to about
  2,030 fps (GPU 5,697 to 141 us a frame), Doom and Fernbank unchanged. But Satin's compute
  programs lost their channel (exception 32, bobbinsuite 48 of 53) and Zebra with them.
- GUESS: the GPU fetches command lists ahead, before the invalidate in front of them runs,
  so a program that reuses its command memory was fed old words. Command memory is no
  longer cached, which also takes any other cause out of the programs that broke.
- Needs a Mesa that asks for it: programs built before keep the old speed and still run.
- A batch of more than 63 records reaches the service in parts. The invalidate was put in
  front of every part; it now goes in front of the batch only. Mesa 26 ends a piece inside a
  command and gives the command's data as the next piece (every indirect dispatch), so words
  in between break the command. x17 v642: Fernbank on Mesa 26 lost its channel in the first
  frames with "Class 0x100 Subchannel 0x0 Mismatch". GUESS until the x17 has run it again:
  this was the cause.
