# Rays from any Bobbin shader, and room for big shaders (2026-12-23)

- `GL_EXT_ray_query` compiles: `sex-bobbin/src/rays.rs` puts the functions of
  `shaders/lib/rays.comp` in place of the `OpRayQuery*` instructions, in every shader stage.
  The walk keeps no stack (one bit per level says what is left to do), so a query lives in
  registers. Edges are watertight. Refused by name: arrays of queries, and reading a hit
  triangle's corners.
- `sex_satin::rays` builds the scenes on the CPU: `create_shape` (triangles, boxes) and
  `create_scene` (placed shapes with masks, flags and custom numbers).
- `rays_check`: 1,536 rays with every ray and instance flag against a walk through all of the
  scene in 64 bits; 256 of them aim at the edges and corners of a closed surface and none
  falls through. Then a picture made of rays, timed by the GPU.
- This walks the tree with ordinary instructions. The RTX's ray tracing cores are not used yet.
- Big shaders now fit. An `if` with long arms (`Tuning::long_if`, 64 SPIR-V instructions) is
  jumped over by the lanes not in it. Live ranges come from the paths a lane can take
  instead of from positions in the code. Conditions may use all seven predicates where no
  division needs three of them. The ray picture went from "out of registers" to 112 of 255.
- Fixed: compiling hung when a call to a function of one block came before a phi.
- Image atomics have a case of their own in bobbinsuite, the last one, because the x17
  still refuses that shader.
- x17 (v627 to v629): every checked ray is right; 1024 x 1024 in 3.8 ms, about 245 million sky
  rays a second.
