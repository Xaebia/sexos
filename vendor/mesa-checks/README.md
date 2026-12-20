TEST ONLY (x17 test branches, never merge). Prebuilt by the Mesa NVK CI on xirtus/sexos-surculus:
- nvk_sexos_rayquery_check (FULL scope-GPU fix + leaf no-subgroup + no-bounds-atomic
  + no-vertex-load probe):
  fork Mesa NVK CI run 50572350771 (workflow_dispatch on
  claude/rtx-nvk-leaf-novertex-probe 22c1969de; NVK_RQ_CODE_PAD=1,
  NVK_RQ_RO_PAD=1, NVK_RQ_DATA_PAD=1;
  sha256 f9303cd5ddb45b376edb58dd8b87ece13b0ef8058094669cadcc4dc9254a55c1).
  leaf.comp: subgroup active count -> per-thread atomicAdd(...,1); six
  atomicMin/Max -> thread0 plain stores; build_triangle uses fixed vertices
  instead of load_indices/load_vertices. Rest original.
  Includes NAK global atomic scope System→GPU for global_atomic/global_atomic_swap.
  PR 1609 probes + PR 1610 copy-wait + --hand-bvh:
  adds --hand-bvh: CPU-written 1-triangle BLAS + 1-instance TLAS in nvk_bvh.h
  layout, then the existing smoke trace with no vkCmdBuildAccelerationStructuresKHR
  (submit step=hand_trace; expected t=3.6 inst=7 prim=0); default split-submit
  AS barrier, --barrier-only compute/shader-storage barrier, --empty-build (primitiveCount=0)
  and --wide-blas (64-triangle BLAS) BLAS-only shape probes; prints probe mode=.../result=...,
  scratch min_align/raw/aligned/pad and blas/tlas device addresses. Driver =
  PR 1610 / b11f75627 copy-wait + NAK GPU-scope fix + leaf no-subgroup probe.
- nvk_sexos_compute_check: generic compute sanity from fork Mesa NVK CI run 50538507039
  (same combined driver; sha256 e0a29307276b63f706a197d55a446f21ba09de27225b2563b4f0db14ff7d4caa);
  one 1x1 add-one compute dispatch so a failure here is a general compute problem, not ray
  query or the AS builder.
- nvk_sexos_scene_check: branch vendor/nvk-programs-49803e412 (commit f78a97e7),
  sources = PR 1600 head 360c457e6 + claude/rtx-ray-query 49803e412 (NVK ray queries, step R1).
- crossdress-vk: branch vendor/nvk-programs-546419932 (commit 5b2314b0), Mesa thread lane P12 step G3
  (surculus/claude/project-thread-dpzlwv 546419932: stage/call/heartbeat logging).
Static PIE, x86_64-sex-std, key_bytes.py clean. Staged as iso_root/programs/nvk_rayquery,
nvk_scene, crossdress-vk.
