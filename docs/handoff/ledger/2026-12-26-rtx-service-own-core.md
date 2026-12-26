# The RTX's service leaves the desktop's core

`sexgpu-nv` (domain 53) was not in the kernel's list of services that run away from
core 0, so it shared that core with Display and Shell. Now it is in the list (`MOVED`,
`kernel/src/smp.rs`) and lands on logical core 10 on a machine with 16.

Why: on the x17 (v671) a Doom frame makes about four submits, and each takes about
0.4 ms in the game although the service spends 6 to 9 us on it. The RTX itself worked
only 14 to 20 % of the time. A call that arrives while Display draws has to wait for it:
both have the interactive class by then, and equals don't interrupt each other.

Measured on the x17 with two images that differ only in this line (v671 and v672): a
submit takes 0.02 to 0.03 ms, and Doom settles at 371 to 375 fps instead of 320. HDMI
was not tested there (no monitor was plugged in).

The service's interrupts follow by themselves: a vector is aimed at the core of the task
that unmasks it (`device_irq.rs`).
