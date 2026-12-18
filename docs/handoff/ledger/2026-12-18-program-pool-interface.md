# Program row pool: the shared numbers and the kernel's row rules (2026-12-18)

First slice of the run-time program row pool (kernel half of "remove the open program
window limit"). No kernel code changes and nothing behaves differently yet.

- `sex_pdx::program_pool`: 33 rows (the catalog's Program rows, same domains), the slot
  map every holder uses (Shell `264+4r`, Display `264+3r`, Bell `264+2r`, pager `264+r`,
  Files and Net `400+2r`), the Shell's pool slot 239, provider region ids, and the call:
  `OPEN` 16, `CLOSE` 17, `LIST` 18 on the existing lifecycle query (system call 63) made
  on the pool slot. ABI: three new operation words on call 63; no new call number.
- `sex_program_rules::program_pool`: the row table the kernel will ask. `OPEN` makes an empty
  row (the Shell then loads the program with `load_program`, as for BOOT rows), is all or
  nothing and takes a row that already has a domain and view before a fresh one;
  `CLOSE` frees a row only after its run ended and every holder let go, and never
  destroys the domain or view; `LIST` walks rows three at a time.
- Tests: `cargo test -p sex-pdx --test program_pool`, `scripts/program_pool_host_gate.sh`
  (both in the host CI job).

Next: the kernel serves the three operations and BOOT rows go through `OPEN`; the Shell
and holder side is with the program window thread.

Kernel grants (same PR, after the service side moved to the pool map):
`app_resources::init` grants a program row's lifecycle capability at
`program_pool::slot(holder, Lifecycle, row)` in each holder and the pager; other rows keep
one number in every holder. Same grant data, only the slot differs. kernel/src +5 lines.
