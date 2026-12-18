# Program row pool: services use the pool slot map (2026-12-18)

Service half of the first program pool slice, to be merged into the kernel half
(`2026-12-18-program-pool-interface.md`). Needs the kernel's BOOT grants at the new
slots before images boot; until then image gates are not expected to be green.

- Catalog: the 33 Program rows keep their records; their Shell slots are now the pool's
  (`264+4r`: lifecycle, close, activation, route). Browser, Quil and Spindle rows are
  unchanged.
- `sex_pdx::program_rows` (new): `holder_slot(holder, row)` gives each holder's lifecycle
  slot (pool slot for Program rows, the catalog slot otherwise), `pool_row`, and the
  per-holder slot lists `DISPLAY_SLOTS`, `BELL_SLOTS`, `PAGER_SLOTS`, `FILES_SLOTS`,
  `NET_SLOTS`. A const check keeps the catalog's Program rows equal to the pool rows.
  Uses `super::` paths so fixtures can nest it.
- Per-row grants follow `program_pool::slot`: Display pixel/text views
  (`pixel_region::display_slot`, `text_region::display_slot`), Bell rings
  (`sound_ring::bell_slot`), Files/Net provider views (`fs::provider_slot`,
  `web::provider_slot`, also used by `kernel/src/boot_memory.rs`).
- Display, Bell, Files, Net and the pager (sext) look up lifecycle slots through
  `holder_slot`; browser-only paths keep `row.lifecycle_slot`.
- Shell: `program_pool_open` asks the pool for a row (Full / Wait / Unserved; Unserved falls
  back to the catalog scan), gives the row back if `load_program` fails, and
  `program_pool_close_poll` closes opened rows once the run is reusable or exhausted.
- `nvidia_gpu::BELL_GPU_STATE_SLOT` 280 -> 899 (280 is inside Bell's pool band; unused).
- Checkers and fixtures updated for the new slots and modules (shell lifecycle capacity
  goldens, display bitmap binding inventory, storage/relay/document/recording fixtures).
