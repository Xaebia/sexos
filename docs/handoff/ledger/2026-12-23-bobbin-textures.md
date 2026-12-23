# Bobbin and Satin: 1D, 3D, cube, array and mipmapped textures

Follows 2026-12-23-bobbin-images-samplers-gaps.md, which had plain 2D images only.

- Bobbin: `sampler1D`, `2D`, `3D`, `Cube` and their arrays, and storage images of the same
  shapes: textureLod, textureLodOffset, textureGrad (1D, 2D and their arrays),
  texelFetch(Offset), textureGather(Offset), textureSize, textureQueryLevels, imageLoad,
  imageStore, imageSize. Encodings match ptxas 13.5 bit for bit. Also bool local
  variables, round() and roundEven().
- `ImageSlot::dim` says which shape the shader reads. A storage cube is a 2D array of
  faces, as the hardware has it.
- Satin: `tiled.rs` lays images out in NVIDIA's block-linear tiling and writes their
  texture headers (fields checked against clc797tex.h); `Device::create_texture`,
  `create_view` (levels and layers), `write_level`, `read_level`; samplers have a mip
  filter, level clamps and a third address mode. `dispatch_bound` refuses an image of
  another shape than the shader reads.
- Tiled images need pages of the generic kind (0x06). bobbinsuite and sex-satin-v3's
  system memory now bind with it; sexgpu-nv already passed the kind through.
- Simulator: the texture unit decodes the tiled layout from the header on its own, with
  mip filtering, cube faces, texel offsets and gradients. It does not filter across a
  cube's edges.
- Tests: `texture_shapes` (20 vectors a thread, all shapes and levels, exact) and
  `texture_store` (every shape, checked from the CPU too), in the simulator and as
  bobbinsuite's satin_textures.
- Not yet: gradients of 3D and cube images, bias and implicit derivatives, run-time
  offsets, multisampled images, image atomics, compressed (BC) formats.
