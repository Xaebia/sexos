# Spindle sleeps while only the tether works

x17 v465 measured about 5.07M system calls/s at idle, nearly all from Spindle
(pd12). Spindle's main loop did `pdx_try_listen_raw` + `sys_yield` in a loop
whenever `TETHER.active()`, which is any phase but Idle, including `tether listen`
waiting for the Mac (autorun on the x17). With nothing else to run, each yield
returns at once.

Change: `Tether::wake_in(now)` says how long until the tether's next step is due
(its `next_at`, a lost answer's resend after `LOST_MS`, the close give-up, or the
connect deadline; 0 during a sweep or hotswap). When the tether is the only busy
part, Spindle waits with `sys_wait_self_ticks` (at most 64 ticks), which a
network answer, a key or any other message ends early. Every other busy part keeps
the old yield path. Live tether polling (40 ms) and command latency are unchanged.

Proof: scripts/x17/checks/pr-spindle-idle.toml (`score syscalls` under 100k/s).
