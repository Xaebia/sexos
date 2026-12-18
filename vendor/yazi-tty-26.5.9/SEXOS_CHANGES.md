# yazi-tty 26.5.9 for SexOS

`src/handle.rs`: on std's Hermit target the handles are the console's fds 0 and 1
(Term or the program's window, never closed); reads, writes and the timed poll go through
sex-std's `sys_read`, `sys_write` and `sys_poll`. Changes are marked `SexOS`.
