# Crossdress L1 init drains its console before reboot (2026-12-13)

CI "Crossdress Linux in a Drag VM" failed in 2 of about 30 merge-group runs on 2026-12-12/13
(and twice on 2026-12-05): the guest printed `crossdress-linux: child process runs`, then
the kernel's `reboot: System halted`, but never the init's `userspace ok` line. Same Alpine
kernel (sha256 be523954...) as in passing runs.

Cause: a userspace `write` to /dev/console only queues bytes in the tty; Linux's 8250 driver
sends them on THR-empty interrupts that Drag injects. The init called `reboot()` right after,
and the halt can beat the queued line. printk output is synchronous, so the halt line always
arrives.

Change: `tools/crossdress-linux/init.c` calls `ioctl(1, TCSBRK, 1)` (tcdrain) after the last
line. Test-only guest program; no SexOS code, ABI or kernel change.
