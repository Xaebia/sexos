## 2026-12-23 NVK ray tracing pipelines (VK_KHR_ray_tracing_pipeline), step R3

- NVK offers `VK_KHR_ray_tracing_pipeline` wherever it offers ray queries
  (`NVK_RT_PIPELINE=0` turns it off). Properties: handle size 32, handle
  alignment 32, base alignment 64, max recursion 31, hit attributes 32 bytes.
  Not yet: capture/replay, indirect trace rays, mixed with pipeline
  libraries' capture data.
- `src/nouveau/vulkan/nvk_rt_pipeline.c` comes from lavapipe's
  `lvp_ray_tracing_pipeline.c` (Mesa 25.0.3), renamed and changed for NAK,
  which has no function calls: every stage is cloned in at each call site,
  the clones are lowered level by level (each lowering exactly once per
  instruction), then returns lowered and everything inlined into one compute
  shader (8x4 groups). Raygen picks its group by handle, every traceRay
  runs the software traversal (R1) and calls intersection/any-hit/closest-hit/
  miss inline. Each stage's frame is pushed on the scratch stack before a
  nested call.
- Levels: 1 entry + 1 raygen + the app's recursion depth + 2 for callables,
  at most 10; calls deeper than that are dropped (undefined behaviour in
  Vulkan anyway). The shader grows with every level and hit group: the check
  pipeline (2 levels of recursion, 6 groups) is about 3,000 NAK instructions,
  151 registers, 0.9 s to compile. Big pipelines with deep recursion will
  need real calls or a scheduler later.
- `vkCmdTraceRaysKHR` uploads the trace command, puts its address in the
  compute root table (`cs.trace_rays_addr`) and dispatches the pipeline's
  compute shader. The ray tracing bind point shares the compute descriptor
  sets and push constants. Spec gap (review 12-23): Vulkan keeps them per
  bind point, so an app that binds RT sets, dispatches compute with other
  sets, then traces without rebinding traces with the compute sets. Engines
  that rebind before each trace (Neptune, Fernbank) are fine. Fix later: own
  `state.rt.descriptors`, swapped into cs around the dispatch like the shader.
- Group stack size query answers 4; `vkCmdSetRayTracingPipelineStackSizeKHR`
  does nothing (the stack is sized for the worst case at compile time).
- New check `nvk_sexos_rtpipe_check` (`ports/mesa/winsys/
  sexos_nvk_rtpipe_check.c`, shaders in `winsys/rtpipe/`): the ray-query
  scene plus two procedural spheres, every stage kind (raygen, 2 miss, closest
  hit with a shadow ray = recursion 2, any-hit that drops odd triangles,
  sphere intersection, callable). Pass 1 opaque 136 hits, pass 2 with the
  any-hit 70 hits, every ray compared with lavapipe's answers
  (`sexos_nvk_rtpipe_check_expect.h`, written by the program itself with
  `RTPIPE_WRITE_EXPECT`). Lines `[nvk.rtpipe]`; exit 0 pass, 10 no GPU,
  11 no ray tracing pipelines. `make -C ports/mesa check-rtpipe-host` passes
  on lavapipe. `RTPIPE_COMPILE_ONLY=1` with NVK on the nouveau noop
  drm-shim (GA104) makes both pipelines through NAK.
- Unproven until the x17 runs it: results on the RTX 3070.
