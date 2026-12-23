# Crossdress: the performance counter ran ten times too slowly (2026-12-23)

Found with the long-wait log on the x17: DevilutionX asked for sleeps that grew by a
tenth of the way to 667 ms each frame (118, 173, 222 ... 655 ms) and got exactly what
it asked for. Its frame limiter measures time with QueryPerformanceCounter.

Cause: `NtQueryPerformanceCounter` answered in microseconds with a frequency of
1,000,000, but Wine's `RtlQueryPerformanceFrequency` never asks the system: it always
answers 10,000,000 (checked in the Wine 9.0 ntdll.dll we load). So every program in a
Wine-mode cell saw time pass ten times too slowly through this counter. That is also
why Woof (Doom) played in slow motion while drawing hundreds of frames a second.

- `crates/sex-crossdress/src/nt.rs`: the counter is in 100 ns units, frequency
  10,000,000. `Host::now_100ns` (default: the millisecond clock times 10,000).
- `apps/crossdress-vk`: `now_100ns` is the millisecond clock made finer with the
  program's own clock, kept within a few milliseconds of it.
- `apps/crossdress-vk`: the host's sleep takes the window's messages first. A message
  left in the inbox ended the kernel's wait at once, so the program span while every
  thread of the cell waited (millions of scheduler passes in 5 s on the x17).
