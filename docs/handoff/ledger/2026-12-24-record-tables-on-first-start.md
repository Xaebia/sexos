# Record page tables on first start, from frames set aside at boot

Date: 2026-12-24

## What changed

- `program_records::init` no longer maps and flushes one page table per record at boot
  (4,096 on the x17). It makes only the tables above the leaves (one per 512 records) and
  sets one frame per record aside in one block.
- A record's leaf table is linked on its first start by `boot_memory::arena_leaf_from`,
  which takes the frame from that block (`table_take`). A table stays linked for good.
- `boot_memory::arena_leaf` is now `arena_leaf_from` with the machine's allocator as the
  frame source. `boot_memory::reserve_table` had no caller left and is gone.

## Why

The first form of this change (PR 1745) took the leaf from the machine's free frames on a
record's first start. The leak gate saw one free frame lost on each run of a program that
starts a record (`jot: frames=1030`, merge group run 51583189159): bounded at one frame
per record, but real growth after boot. Frames set aside at boot keep the boot saving
(no mapping, no flush per record) and make a first start cost no free frame. The record
pool itself is not used for tables, because `program_records_gate.py` checks that the
whole pool comes back when all records end.

## Checks

- `cargo test --offline --test model_program_records` in `fuzz/models`: the fixture runs
  the kernel's own `start_one` and `free_pages`; a new table takes exactly one frame from
  the block and none from the pool, and the source checks hold `start_one` and
  `arena_leaf_from` to the caller's frames.
- Not booted here. The leak gate and the records gate run in CI; the x17 boot is owed
  before merge (`[boot.kernel.cost.more] records_cycles`, `records` in Spindle).
