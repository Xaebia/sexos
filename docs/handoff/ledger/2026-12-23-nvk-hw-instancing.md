# NVK: draw all instances with one command

- `vkCmdDraw*` looped over the instances in the GPU's macro processor, with one
  BEGIN/END pair each. On Turing and later the macro now sends
  SET_DRAW_CONTROL_A/B with INSTANCE_ITERATE_ENABLE and one
  DRAW_VERTEX_ARRAY_BEGIN_END or DRAW_INDEX_BUFFER_BEGIN_END. Upstream Mesa does
  the same today; our 25.0.3 did not. Indirect and multiview draws share the code.
- Transform feedback's DRAW_AUTO keeps the loop: upstream found that instance
  iteration does not work with it.
- The scene check prints `part instances= gpu_us= frame_us=` for 0, 1, 768 and
  3,073 cubes, so the cost per instance shows.
- Why: the scene check (one draw of 3,073 cubes, 1080p) ran at 171 fps on SexOS
  (x17 v622) and at 8,955 fps under Linux with NVIDIA's driver on the same x17.
  That the loop causes the gap is a guess until the check has run on the x17.
