# NVK: draw all instances with one command

- `vkCmdDraw*` looped over the instances in the GPU's macro processor, with one
  BEGIN/END pair each. On Turing and later the macro now sends
  SET_DRAW_CONTROL_A/B with INSTANCE_ITERATE_ENABLE and one
  DRAW_VERTEX_ARRAY_BEGIN_END or DRAW_INDEX_BUFFER_BEGIN_END. Upstream Mesa does
  the same today; our 25.0.3 did not. Indirect and multiview draws share the code.
- Transform feedback's DRAW_AUTO keeps the loop: upstream found that instance
  iteration does not work with it.
- Measured on the x17 (v632): it changes nothing for the scene check, 5,655 us of
  GPU time for 3,073 cubes against 5,638 us before. The loop was not what costs
  1.8 us per cube. Kept because it is what upstream does and sends less.
- The scene check prints `part instances= vertices= pixels= gpu_us= frame_us=`:
  0, 1, 768 and 3,073 cubes, then all cubes with their corners in video memory
  instead of the CPU's memory, and both again with every pixel but one cut off.
  That separates reading corners over PCIe, the cubes themselves and the pixels.
- Why: the scene check runs at 171 fps on SexOS and at 8,955 fps under Linux with
  NVIDIA's driver on the same x17.
