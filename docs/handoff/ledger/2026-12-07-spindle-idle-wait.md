# Spindle: replace idle tether `sys_yield()` spin with bounded `sys_wait_self_ticks(10)`

- **Root cause (measured live on x17 v387 over 10 s idle):**
  - `pd=12` (`Spindle`) accounted for **4,872,520 syscalls/s** (**99.5%** of all 4,898,514 syscalls/s across 21 domains), leaving the 16-core x17 at `86.9%` idle (`86°C` package temp, spiking to `99-100°C`, with `idle=C1(1us,hlt)` due to `no_cst`).
  - Whenever `tether_command::TETHER.active()` or `hw_command::recording()` was true, Spindle's main loop in `apps/spindle/src/main.rs` tight-looped `pdx_try_listen_raw(0)` + `sys_yield()` even when no transfer, sweep, or foreground I/O was running.
- **Fix:**
  - Split the non-blocking wait condition into `fast_busy` (active transfers, sweeps, display/fs/fetch/update/wifi/desk I/O -> keeps `sys_yield()`) vs `periodic_poll` (idle `TETHER.active()` or `hw_command::recording()` -> sleeps with `sex_pdx::sys_wait_self_ticks(10)`, waking immediately on any incoming PDX message or keypress).
  - Pinned `apps/spindle/src/main.rs` via `scripts/self_wait_pin.py`.
- **Expected x17 impact:** drops Spindle from `~4.87M` syscalls/s to `~200` syscalls/s at idle (total system idle syscall rate from `~4.90M/s` to `< 30k/s`), lowering idle CPU package temperature and power draw.
