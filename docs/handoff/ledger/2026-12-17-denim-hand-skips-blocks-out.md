# Denim's clock hand skips blocks that are all out (2026-12-17)

Nightly "Memory, lazy stacks and a heap twice the RAM" has failed its 12 GiB case on every
run since at least 2026-12-05 with `[shell.oom.end]`: heaptest fills ~31 GiB (Denim holds
~7.0 M pages in ~5.4 GB of slabs), then reads it back. Each read faults a page in (+4 KiB
resident). Pages already read should go out again after COLD=2 hand passes, but the hand
read every 64-page block of the 7.9 M-page heap with a SCAN call (262,144 pages a round at
LOW pressure), so one pass took ~30 rounds and a read-back page waited ~60 rounds (~250 k
faults) before it could leave. Free memory fell from 411 k to 82 k pages and the Shell
ended the program. `outs` sat still for ~25 rounds before the end.

Change (servers/denim, userspace, no kernel-mode or ABI change): before each SCAN the hand
skips blocks whose 64 pages Denim already holds (no accessed bits to read, they stay out
until they fault), at most 16 scans' worth per call. With ~88% of the heap out a pass now
takes a few rounds. With nothing out (every machine without memory pressure, x17 included)
the skip finds no block and behaviour is unchanged.
