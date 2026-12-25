# RTX: more memory for one program

- The new Fernbank (7.1 million triangles, 8.3 million more for the water's rays) could not
  start on x17 v644: `phase=bind ... Err("page_tables_full")`. Its GPU addresses were spread
  over 3.7 GiB, and a lane had 8 MiB for page tables, one 4 KiB table for each 2 MiB.
- A program lane now has 32 MiB of tables, enough for 16 GiB of addresses (`LANE_TABLE_CHUNKS`).
- A program may hold 1,024 pieces of memory, before 256. Mesa takes up to 16 MiB a piece, so
  256 of them ended at 4 GiB.
- The video memory that programs share is 6 GiB of the card's 8, before 4. If the card can't
  spare that, it is 4 GiB as before.
- A window's table is found by its index in the directory instead of a search through all
  tables, so binds stay as fast with more of them.
- x17 v647: the new Fernbank loads and draws (200 frames, no `page_tables_full`), six lanes
  open, bobbinsuite 55 of 55. The 6 GiB were refused there and it ran with 4 GiB, because
  `MAX_GR_CONTEXT_BYTES` was still 4 GiB; it is 6 GiB now, and
  x17 v648 opened with `phase=lane_vram_pool shared=1 mib=6144`.
- The service's `phase=time` line now ends with `gpu_ms`: how long in that window the GPU owed
  the program a batch. Fernbank waits as long as its whole GPU time although it asks for the
  frame before (x17 v647); this tells whether the GPU stands idle in between.

`phase=time` also says `unfetched_ms` (GPU work owed while ring entries were not even fetched)
and `longest_batch_ms`. After a fault that names an address, `phase=fault_at` says whether the
lane still has that address mapped and how long ago it was unmapped.
x17 v651: runs, no fault.

x17 v651 with Mesa 26 programs that use compression, which needs the large pages (scene check
2,479 fps with right pixels, ray queries and ray tracing pipelines wrong=0, bobbinsuite 56 of 56,
vkQuake, Doom 326 s at about 333 fps): no RTX fault.
