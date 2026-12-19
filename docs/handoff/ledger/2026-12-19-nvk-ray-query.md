## 2026-12-19 NVK ray queries (VK_KHR_acceleration_structure + VK_KHR_ray_query), step R1

- NVK (Mesa 25.0.3, `ports/mesa/patches/sexos-nvk-full.patch`) now offers
  `VK_KHR_acceleration_structure`, `VK_KHR_deferred_host_operations` and
  `VK_KHR_ray_query` on Turing and newer (the RTX 3070 is Ampere) when NAK
  compiles the shaders. Traversal runs in software on the shader cores (step
  R1); RT cores (step R2) come later and are checked against this one.
- Builds use Mesa's common acceleration-structure builder
  (`src/vulkan/runtime/vk_acceleration_structure.c`, LBVH/PLOC, radix sort).
  NVK adds its own binary BVH layout (`src/nouveau/vulkan/bvh/`: header,
  2-wide box nodes, triangle/AABB/instance leaves) with an encode and a
  copy/serialize shader, the ray-query NIR lowering (from lavapipe's
  `lvp_nir_lower_ray_queries.c` / `lvp_nir_ray_tracing.c`, renamed), 64-bit
  acceleration-structure descriptors, the four acceleration-structure
  property queries, and the device hooks the builder needs (fill/write by
  address, unaligned dispatch as full workgroups plus one partial
  workgroup, indirect dispatch by address).
- Partial workgroups: `cmd_dispatch_unaligned` runs the remainder as one
  group with a smaller CTA width than the shader was compiled for. Only the
  common builder's leaf, morton, lbvh_main and lbvh_generate_ir shaders take
  that path; none of them uses barrier() or shared memory. The radix sort
  and PLOC (both use shared memory and barriers) and NVK's encode/copy
  shaders use plain full-group dispatches with bounds checks.
- A null acceleration-structure descriptor stores address 0; the lowering
  marks such a query complete at initialize (incomplete = base != 0), so
  proceed returns false and nothing reads the header: the ray misses.
- TLAS "updates" are full rebuilds (the common runtime does that when a
  driver has no update shader); fine for the Rays House per-frame refit.
- Building NVK now needs `glslangValidator` (`glslang-tools` in
  `.github/workflows/mesa-nvk.yml`; local pilot builds too, `pilot.sh`
  checks for it).
- New check `nvk_sexos_rayquery_check` (`ports/mesa/winsys/
  sexos_nvk_rayquery_check.c`): the Rays House driver check scene (2 BLASes,
  3 instances, 192 rays), three passes (opaque build 136 hits, TLAS update
  152 hits, non-opaque geometry with candidate confirm). Lines
  `[nvk.rayquery]`, a one-triangle one-ray smoke pass first (tells a broken
  build from broken traversal), the first wrong rays printed, exit 0 pass, 10 no GPU, 11 no ray-query support.
  `make -C ports/mesa check-rayquery-host` runs it on lavapipe: all three
  passes right, max |dt| 4e-6.
- Guesses not yet proven on the RTX: NAK compiling the builder shaders
  (subgroup ops in the radix sort, partial-workgroup barriers) and the
  traversal loop (fp64 in the watertight triangle test, local arrays).
  The x17 run of the check proves or breaks them.
