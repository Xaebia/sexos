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
- Not run on the x17 yet.
