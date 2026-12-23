# RTX: the program you are using gets the GPU first (2026-12-23)

Before: every program's GPU queue had the same rank, so a game shared the GPU evenly with
whatever ran behind it.

Now:
- The Shell tells the GPU service which program has the focus and can be seen
  (`nvidia_gpu::FRONT_OP`), when that changes. The kernel gives the Shell the route at boot,
  as it does for programs. Only the Shell is believed: a program cannot put itself in front.
- That program's channel gets NVIDIA's high interleave level
  (`NVA06F_CTRL_CMD_SET_INTERLEAVE_LEVEL`): the GPU's own scheduler puts one of its turns
  between those of the others. Other programs stay at medium, the level RM opens channels
  at. The service's own memory washer goes to low.
- A refusal is logged once and changes nothing else.

Kernel-mode code: 39,431 -> 39,435, under the ceiling.
x17: `scripts/x17/checks/pr-rtx-front-program.toml`, then the frame rates described there.
No speed measured yet.

Also: `phase=time` now says `kick_us`, the time the service spends on the submits of that
window. With `kicks` it gives the cost of one submit on the service's side, which decides
how much a direct submit from the program would save. Today every sealed batch is one call
that waits for its answer, because `Status.awake` is never set.

x17 v624: the kernel stopped at boot on the NVIDIA entry (BOOT_PROGRAM_GPU_COLLISION). The
Shell was given slot 265 for the GPU service, which in its own table is the first program
row's close route. It now has 899, and a host test compares it with all its other routes.
