# Four samples a pixel (2026-12-23)

- `Pass::samples = Samples::Four` draws into targets twice as wide and high as the picture;
  the shader still runs once a pixel. `Commands::resolve` averages every four texels into
  one pixel with a linear sampler.
- The targets are ordinary textures: sample n is the texel n % 2 right and n / 2 down, as
  NVIDIA's 2x2 layout has it, at Vulkan's standard places. Shaders read single samples with
  `texelFetch`.
- `draw_check` compares every sample, its depth test included, and every resolved pixel
  (`samples=0 resolved=0` in bobbinsuite's `satin_triangles`).
- Not there: 2 and 8 samples, a shader run for each sample, alpha to coverage.
