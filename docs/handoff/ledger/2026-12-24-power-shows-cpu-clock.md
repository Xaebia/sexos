# `power` and `profile` show the CPU's real clock

- `power` says "this core runs at N MHz" and `profile` adds `core_mhz=N`, measured in about
  50 ms with a chain of multiplications that take three cycles each.
- Why: on the x17 (v644) Doom falls from 315 to 264 fps in one step while the CPU reads
  98 to 100 C, and nothing said how fast the CPU was running.
