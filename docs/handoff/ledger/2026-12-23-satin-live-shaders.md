# Shaders that improve while a program runs (2026-12-23)

- `sex_satin::live::Live`: a compute or graphics pipeline that tries other builds of its
  shaders in some frames, times both with the GPU's clock, and swaps between frames when one
  takes at most 98% of the time. When nothing helps any more it stops measuring.
- Compiling can happen on any thread (`wants`, `Work::build`, `offer`), so no frame waits.
- `replace` puts edited shaders into a running program; ones that do not compile leave the
  old ones running. `how` and `from` carry the best build over to the next start.
- Passes in the simulator (every frame bit-exact across swaps). No gain measured on the x17.
