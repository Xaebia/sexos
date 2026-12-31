# Drawing shaders send their rays to the RTX's ray tracing cores

- `Device::create_graphics_pipeline` turns `GL_EXT_ray_query` into instructions for the ray
  tracing cores, as `create_pipeline` does for compute shaders. `create_graphics_pipeline_with`
  takes other options, such as the walk in software. Vertex and fragment shaders both work.
- Checks: the ray traced picture drawn by fragment shaders (squares of any size, so that lanes
  that only help their neighbors take part) and by vertex shaders, against the compute shader
  that sends the same rays (`rays_check::drawn`; simulator, bobbinsuite case `satin_drawn_rays`).
- `apps/bobbin-race` has it too: tests `drawn_2`, `drawn_2_sky8` and `drawn_32768`.
