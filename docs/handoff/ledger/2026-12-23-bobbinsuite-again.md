# 2026-12-23: bobbinsuite goes on after a fault

- On the x17 (v625) a refused triangle ended the GPU session, and the suite died before
  its last five cases. Now a fault costs only its own case: the suite closes the session,
  opens a new one, pins and binds the same two loans again and goes on.
- The heap also takes 12 MiB of the program's own window. The ray tracing picture (4 MiB
  of pixels) did not fit in the 2 MiB arena.
- Kernels may be 16 KiB (`lang_math` is 13.5 KiB; the old room was 12).
- Nothing outside `apps/bobbinsuite` changes.
- x17: not run yet.
