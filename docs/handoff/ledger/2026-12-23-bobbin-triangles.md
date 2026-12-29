# Triangles through Bobbin and Satin (2026-12-23)

- Bobbin compiles vertex and fragment shaders (`compile_pair`): attributes, flat and smooth
  inputs, `gl_FragCoord`, `discard`, `gl_FragDepth`, implicit texture levels, bias,
  derivatives. The vertex shader leaves out what the fragment shader does not read.
  Also new: matrices, whole structs, vectors of conditions, most of GLSL's math.
- Satin draws (`sex_satin::render`, methods in `sex_satin::draw`): one color target in any
  drawable format (tiled or linear), 32-bit float depth, clears, culling, depth test,
  blending, viewport, scissor, instances, 32-bit indices, textures. Shaders read vertices
  from storage buffers. Method offsets, enum values and formats are checked against an
  excerpt of NVIDIA's clc797.h.
- The simulator has a rasterizer; `draw_check` compares every pixel of three pictures with
  Vulkan's rules. Same check in bobbinsuite (`case=satin_triangles`).
- Not yet: several color targets, multisampling, stencil, clip distances, 16-bit indices.
- Passes in the simulator. Not run on the x17.
