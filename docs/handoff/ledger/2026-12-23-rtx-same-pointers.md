# RTX: a program's memory at the same address on the CPU and the GPU (2026-12-23)

`BIND` now also takes addresses in `[1 << 46, 1 << 47)`, where programs' own memory is. The
rule is strict: only the caller's own pinned memory, each page at exactly the address the
program sees it at. Video memory, another offset or a sparse range there is refused
(`phase=bind_refused ... why=not_its_address`). A pointer then means the same to the program
and to its GPU work, and data with pointers in it needs no translation.

- The page tables cover up to three 256 GiB blocks for this next to Mesa's replay range.
- When the program leaves, its directories are taken out and the table pages are reused, so
  any number of programs, each elsewhere, can follow one another in a lane.
- The wire does not change. Mesa and existing programs behave as before.

RM opens our address spaces with the full 49 bits (535.113.01 `gpu_vaspace.c`, limit 0). That
is read from the source; the first run on the x17 has to confirm it.

x17 v627: such a bind lost its context, because the queue's own range check knew only Mesa's
ranges. It now lets binds and unbinds there through to the rule above. Commands still cannot
lie there: a GPFIFO entry holds 40 address bits.
