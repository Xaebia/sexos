# 2026-12-05: thirty-two program windows (stage 1 of removing the cap)

The program row cap goes from 16 usable rows (17 with the boot row) to 32 (33).
Hidden runs such as a self-build's `cargo -j` children and windowed programs share
them. This is the last raise the BOOT catalog allows: rows past this are made at
launch instead of at BOOT (plan "Programs without a fixed window count", stages 4-7,
with the kernel's program manager work).

- `app_catalog::INCARNATIONS` gains Program ordinals 17-32, spelled out like the
  earlier rows because several gates parse the catalog source: targets 64-79, surfaces 375-390, Shell slots 472-535 (lifecycle, close,
  activation, route). Catalog COUNT is 61 of the 64 the presentation, text-region
  and native-pixel masks allow; the incarnation-policy gate adds three synthetic
  rows on top, so 61 is the ceiling while those masks are one `u64`.
- `launch::MAX_RUNS` 16 -> 33, one per program row; Shell asserts the two agree.
  Shell `ATTACHED_RUNS` follows `MAX_RUNS` instead of a literal 16.
- Display `MAX_SURFACES` (48) and Shell `MAX_FRAMES` (40) stay: at 64 surfaces Display's
  per-row run table (`RowWinners`) passes its reviewed 8 KiB stack bound. So about 40
  windows show at once; the other rows serve hidden runs. Stage 2 resizes these tables.
- Kernel code is unchanged: program tenancy rows, views (now 31 of 64), pixel,
  text and sound regions all follow the catalog.
- Goldens updated: catalog rows 61, desktop surfaces 99, app surfaces 98,
  Files terminal lanes 61, Shell lifecycle capacity roster 61.
- Kernel `self_wait::BOOT_MAIN_CAPACITY` 64 -> 128: every BOOT main task (services
  plus all 61 catalog rows) is registered for timed waits at BOOT, and 64 slots
  panicked with `BOOT_SELF_WAIT_INVENTORY`. The timer visits at most 128 slots.
  Self-wait pin, host gate controls and log-checker bounds follow.
- Kernel `boot_memory::reserve_arena`: each arena (program rows and services) is
  also capped at half the shared address range divided by the program row count
  (about 66 GiB with 33 rows). At 4x RAM, a 32 GiB machine gave every arena 128 GiB
  and 33 rows ran the shared range out (`BOOT_ARENA_NO_VA`, ram-sizes gate at 32G).
  Smaller machines keep 4x RAM. +6 kernel lines.
<<<<<<< ours
=======

## Server edition budget

The Server edition measured 60.4 MiB against its 60 MiB budget on this PR (59.4 MiB on
master): the 16 extra catalog rows grow every service that links `sex_pdx::app_catalog`
(about 1.4 KiB each from the table alone, more in Shell, Display, Bell and Files). The
budget in `spec/editions.toml` goes to 61 MiB. The program pool slice (agreed with the
kernel thread) replaces the catalog's Program rows, which takes this back.

## "Every program window is in use" at boot

x17 v358: Spindle's session restore printed "Every program window is in use" during
boot although no program ran yet. Shell refused with NO_FREE_ROW whenever no row was
free *now*, including rows still starting, rows being cleaned and a pool still
recovering. `programs.rs::program_no_row` now answers NO_FREE_ROW only when every
program row runs a program (or is kept for a helper); otherwise IMAGE_BUSY ("Another
program is still preparing"). Spindle retries both. Every refusal also logs the row
states (`[shell.program.denied] reason=no_free_row rows=...`), which the gates match.
>>>>>>> theirs
