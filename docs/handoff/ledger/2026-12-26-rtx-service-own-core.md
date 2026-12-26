# The RTX's service leaves the desktop's core

`sexgpu-nv` (domain 53) was not in the kernel's list of services that run away from
core 0, so it shared that core with Display and Shell. Now it is in the list (`MOVED`,
`kernel/src/smp.rs`) and lands on logical core 10 on a machine with 16.

Why: on the x17 (v671) a Doom frame makes about four submits, and each takes about
0.4 ms in the game although the service spends 6 to 9 us on it. The RTX itself worked
only 14 to 20 % of the time. A call that arrives while Display draws has to wait for it:
both have the interactive class by then, and equals don't interrupt each other.

That the waiting for Display is the cause of the 0.4 ms is read from the code, not
measured yet. The proof is Doom on two x17 images that differ only in this line, with
`crossdress-vk --gpu-time` and its `empty_call_kcycles`.

The service's interrupts follow by themselves: a vector is aimed at the core of the task
that unmasks it (`device_irq.rs`).
