# Kernel scheduler telemetry & classification cut (Wave A1)

- Extracted pure scheduler classification (`class_of`, `PRIORITY_HINT_DOMAIN`, `INTERACTIVE_DOMAINS`), wake-to-run latency histogram (`note_latency_cycles`, `latency_snapshot`), per-core switch trace ring (`record_switch`, `for_each_recent_switch`), active-domain windowing (`note_dispatch`), and self-wait sampling (`self_wait_sample`) verbatim with comments from `kernel/src/scheduler.rs` into `crates/sex-program-rules/src/scheduler_telemetry.rs`.
- Every moved function is directly called by `kernel/src/scheduler.rs` (zero adapter boilerplate, zero dead code).
- `python3 scripts/kernel_size.py`: `kernel/src` drops `31,153 -> 31,069` (`-84`, budget lowered by `-80` in `spec/kernel_budget/2026-12-07-scheduler-telemetry-cut.toml`); total `kernel-mode code` goes `38,252 -> 38,291` (`+39` lines total, acceptable for a move that gains host tests; `259` lines under the `38,550` ceiling).
- Note: `claude/kernel-size-ceiling` (#1200) predates `#1181` (`crates/sex-kernel-rules`), so this module currently lives in `crates/sex-program-rules/src/scheduler_telemetry.rs` to avoid an add/add conflict with `master`; once `#1200` merges to `master`, it moves to `crates/sex-kernel-rules/src/scheduler_telemetry.rs` next to `scheduler_queue` and `scheduler_deadline`.
- Added host tests in `crates/sex-program-rules/tests/scheduler_telemetry.rs`.
- Opened as a draft PR targeting `claude/kernel-size-ceiling` (`#1200`).
