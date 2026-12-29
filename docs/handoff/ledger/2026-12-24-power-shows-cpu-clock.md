# `power` and `profile` show the CPU's real clock

- `power` says "this core runs at N MHz" and `profile` adds `core_mhz=N`, measured in about
  50 ms with a chain of multiplications that take three cycles each.
- Why: on the x17 (v644) Doom falls from 315 to 264 fps in one step while the CPU reads
  95 to 100 C, and nothing said how fast the CPU was running.
- `power` also logs `[acpi.cpu.limits]` on Tiger Lake: heat and power limit bits of the core and
  the package, PL1 and PL2 in watts, and the package's energy counter (`energy / 2^energy_unit`
  joules; two calls give the watts). Registers: Intel SDM volume 4, the same as Linux's
  intel_rapl and therm_throt read on this CPU.
