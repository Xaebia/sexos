# Wave A3: Net-negative crash-log kernel cut (`kernel/src/crash_log.rs`)

- **Deduplicated FNV-1a:** Removed duplicate `fnv()` in `kernel/src/crash_log.rs` (and duplicate private `fnv()` in `crates/sex-pdx/src/crash_log.rs`), reusing `sex_pdx::crash_log::fnv64` directly.
- **Merged identical log-read syscalls:** Combined `OP_LOG_HEAD` and `OP_LOG_TAIL` in `kernel/src/crash_log.rs` into a single arm dispatching `console::log_head` vs `console::log_at`.
- **Budget impact (`python3 scripts/kernel_size.py`):**
  - `kernel/src`: `30,975 -> 30,955` (`-20` formatted lines; lowered `spec/kernel_budget/` by `-20` to `31,045`).
  - `kernel-mode code` total: `38,197 -> 38,177` (`-20` formatted lines; lowered `spec/privileged_budget/` by `-20` to `38,440`; `75` lines below `#1200`'s `38,252` baseline).
- Zero adapters, zero copied constants, zero new crates; comments preserved.
