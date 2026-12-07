# Spindle live `score frame` and `score ipc` telemetry (Wave C3)

- Added `score frame` to `apps/spindle/src/score_command.rs`, reading live `[display.frame.meter]` lines from the runtime log (`frames`, `hz`, `p50_ms`, `p95_ms`, `p99_ms`, `max_ms`, `slow`).
- Added `score ipc`, sampling real per-domain syscall totals via `sex_pdx::system_stats::next` + `system_stats::domain` over a 1-second window (`domains`, `syscalls_per_s`, `total_syscalls`).
- Wired both into `score all` for the x17 scoreboard (`tools/bench/x17`).
- Labeled `x17-train`: requires OTA thread x17 hardware proof before merge.
