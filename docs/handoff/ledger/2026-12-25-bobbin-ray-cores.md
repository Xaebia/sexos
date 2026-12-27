# Bobbin's ray queries on the RTX's ray tracing cores (2026-12-25)

- `sex_bobbin::Options::ray_cores` turns `GL_EXT_ray_query` into instructions for the ray
  tracing cores (TTU) of an SM86 GPU instead of the walk in software. The same shaders and the
  same scenes work both ways. Satin's compute pipelines use the cores
  (`Device::create_pipeline_with` takes other options); drawing shaders still walk in software.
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
- Scenes belong in the GPU's own memory. From main memory every line the caches lack comes over
  PCIe, and scattered rays then wait 60 times longer. `Device::add_local` gives a device VRAM;
  scenes go there by themselves, and `write` and `read` reach it through a copy on the GPU.
- x17 (v644), every checked ray right, no faults, 1024 x 1024, two rounds by turns:

  | | software, main memory | software, VRAM | cores, main memory | cores, VRAM |
  |---|---|---|---|---|
  | picture | 3.96 ms | 2.98 ms | 1.97 ms | 0.64 ms |
  | with 8 sky rays a pixel | 32.3 ms | 28.1 ms | 23.5 ms | 1.78 ms |
  | sky rays a second | 240 M | 270 M | 316 M | 5,970 M |
  | scattered rays, first hit | 56 M | 205 M | 78 M | 4,650 M |
  | scattered rays, nearest hit | 44 M | 163 M | 64 M | 3,740 M |

- Textures, linear images, drawing targets and shader code follow the scenes into VRAM; models
  go there with `create_local_buffer`. `write_level` and `read_level` move a whole level at
  once. `place_check` times both places (x17 v646, 55 of 55, three rounds by turns):

  | | main memory | VRAM |
  |---|---|---|
  | 16.8 M filtered samples at random places of a 1024 x 1024 texture | 304.5 ms | 0.67 ms |
  | 32,768 triangles with depth, 1024 x 1024 | 3.59 ms | 0.072 ms |

  Random places are the worst case for main memory; neighbouring ones hit the caches more.
- Zebra had all but its code in VRAM already. With the code there too: 31.4 instead of 30.9
  tokens a second (three runs each by turns), same text as far as the log shows it.
