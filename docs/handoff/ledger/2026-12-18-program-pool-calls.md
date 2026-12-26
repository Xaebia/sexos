# Program row pool: the kernel serves OPEN, CLOSE and LIST (2026-12-18)

The Shell can now ask the kernel for a free program row instead of walking rows itself.

- The Shell holds a new capability kind, `ProgramPool`, at `program_pool::POOL_SLOT` (239),
  granted once at BOOT in `app_resources::init`. Only its holder may make the calls.
- `OPEN` (word 0) takes the lowest row that may be taken and marks it open; it answers the
  row and its target. The Shell loads the program through the row's activation slot as
  before. The mark clears when the run is committed (first run) or a new run begins.
  `RETRY` means a free row exists but its first run waits for the row before it; `BUSY`
  means every row is in use.
- `CLOSE` gives back an open row; a free row stays free. A live run answers `BUSY`, a run
  whose holders have not let go `RETRY`.
- `LIST` reads three rows per call from a cursor.
- A row's state is derived from the kernel's own program record under its lock (open mark,
  started, preparing, released, alive); there is no second state table to keep in step.
  The rules are `sex_program_rules::program_pool::{Facts, serve}`, host tested in
  `tests/program_pool_rules.rs` against the wire format; the unused row table from the
  first slice is removed. `tests/app_resources_runtime.rs` makes the calls on the real
  kernel code.
- ABI: `app_resources::status` passes the call's third word; operation words 16 to 18 on
  system call 63 are now served on the pool slot. No new call number.
- Size: kernel/src +49 lines (budget file `2026-12-18-program-pool-calls.toml`), including
  two folds of repeated code in `app_resources.rs` (`map_image`, `due`). The exit and
  rebirth notices behave as before.

The Shell (program pool slice 1) already calls `open()` and falls back to its own scan only when the kernel does not serve it, so every launch now goes through `OPEN`. BOOT rows are
still made in init.
