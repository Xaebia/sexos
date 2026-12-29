# 2026-12-23: bobbinsuite goes on after a fault

- On the x17 (v625) a refused triangle ended the GPU session, and the suite died before
  its last five cases. Now a fault costs only its own case: the suite closes the session,
  opens a new one, pins and binds the same two loans again and goes on.
- The heap also takes 12 MiB of the program's own window. The ray tracing picture (4 MiB
  of pixels) did not fit in the 2 MiB arena.
- Kernels may be 16 KiB (`lang_math` is 13.5 KiB; the old room was 12).
- Nothing outside `apps/bobbinsuite` changes.
- x17 (v627): works. After each fault the suite opened a new session and went on, to
  49 of 52. The kernel keeps 16 loan slots a program and the service did not give the
  ring and status pages back at that time, so a run got four sessions.
- The page kind now goes where the service reads it, in `OP_BIND`'s `flags`. It was in
  `w[4]`, which the service ignores, so every tiled image and color target so far was in
  pages of kind 0 (pitch) instead of 6 (generic). Sampling does not mind; drawing and
  image atomics may.
- BC colors: the check now allows what the RTX does. It blends block ends with short
  weights (measured: 80/256 for a third of green, 64ths for BC4 and BC5).
- Triangles: the x17 (v628) refused every one with "Shader Program Header 11 Error". Of 28
  small variants only the one whose fragment header names the position's w ran, and drew
  its 2,016 pixels. The header now always names it.
- Image atomics: "Illegal Instruction Encoding", even with every one switched off by
  its predicate. One had RZ as its data (add 0). Mesa's NAK never does that either; the
  data is now always in a real register, and the simulator refuses RZ there.
- x17 (v629): every small triangle and every image atomic runs, no faults. Three checks were
  still off. Colors across a triangle with different w: IPA gives them divided by w, and
  the shader has to multiply w back (Bobbin and the simulator now do). The image atomics
  check let min and max race on one texel. BC4 and BC5 blends may be 6.8 steps off (twice that when signed).
- x17 (v629, next build): 52 of 53. Triangles, image atomics, rays, shared pointers and shader
  requests pass. The last one is five signed BC5 values up to a hundredth of a step past the
  limit above, which had been rounded down; it is now what the measured weights give.
- x17 (v631): `complete passed=53/53 skipped=0`, 2.2 s.
- Rebuilt on master of 12-24 (PR 1601 split `submit` into `start` and `finish`; `submit_while` keeps its own path): simulator tests pass, x17 run of that build to follow.
