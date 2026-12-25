# Bobbin's ray queries on the RTX's ray tracing cores (2026-12-25)

- `sex_bobbin::Options::ray_cores` turns `GL_EXT_ray_query` into instructions for the ray
  tracing cores (TTU) of an SM86 GPU instead of the walk in software. The same shaders and the
  same scenes work both ways; `Device::create_pipeline_with` takes the options. Off unless asked.
- `sex_satin::rays` writes a second tree for the cores into each shape and scene (`Cores`).
  Its layout was read out of trees that a driver built and is confirmed on an RTX 3070:
  nodes of 128 bytes with up to 12 children in 8-bit boxes, one triangle per 128-byte block,
  instances of 64 bytes. Bit 0x10 in an instance's top byte switches face culling off.
- Triangles of a plain scene (opaque, no masks) are settled by the cores alone, one session a
  ray. For everything else the cores hand over candidates and the shader decides.
- Between opening a session and its end the scheduler may not place a wait; `nvdisasm` refuses
  it. So answers never share registers with questions.
- A shape may no longer mix triangles and boxes.
- Fixed: the inliner could name the wrong block in a phi after a call had been put in.
- Checks: `cores_check` (scene by scene against the software walk), `rays_check` on the cores,
  and a model of the cores in the simulator.
- x17 (v644, three rounds by turns): every checked ray right, no faults. 1024 x 1024 picture
  3.94 ms in software, 2.06 ms on the cores; sky rays 241 and 303 million a second.
