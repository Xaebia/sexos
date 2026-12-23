# Satin picks a shader's fastest build on the GPU itself (2026-12-23)

- `sex_satin::tune::tune` compiles a shader in many ways (Bobbin's new `Tuning`: hoisting
  over ifs, joining arms, keeping light values where they are used, the load latency the
  scheduler assumes, unrolling, and a tighter register count), runs each on the real data,
  times it with the GPU's own clock (`Commands::timestamp`), and keeps the fastest.
- A build is kept only if its output is bit for bit the first one's and it takes at most 98%
  of the time in a last head-to-head of 15 rounds. Otherwise Bobbin's own guess stays.
- `random_shaders_still_compute_it_under_any_tuning`: 2,500 of 2,500 random shaders compute
  the same under random tunings.
- Zebra tunes its matrix kernel on the loaded model's own weights in VRAM. It logs every
  try (`[zebra.gpu] tune`) and a whole token's pass before and after (`[zebra.gpu] tuned`).
- Bobbin's default output is unchanged. No speed gain is claimed until the x17 shows one.
