TEST ONLY (x17 test branches, never merge). Prebuilt by the Mesa NVK CI on xirtus/sexos-surculus:
- nvk_sexos_rayquery_check (FULL scope-GPU fix + stage-stop probe):
  fork Mesa NVK CI run 50568902457 (workflow_dispatch on
  claude/rtx-nvk-stage-stop-probe 6851c4a21; NVK_RQ_CODE_PAD=1, NVK_RQ_RO_PAD=1,
  NVK_RQ_DATA_PAD=1; sha256 2c29751cebe3103944525b921bc066db16562a6c48ae1a9f6bce1c4180c2168b).
  Adds getenv("NVK_STOP_STAGE") early returns in common vk_acceleration_structure.c
  after build_leaves ("leaves"), morton_generate ("morton"), morton_sort ("sort")
  or LBVH/PLOC internal ("internal"); check flags --stop-leaves, --stop-morton,
  --stop-sort, --stop-internal set it. Normal no-flag path unchanged.
  Also includes NAK global atomic scope Strong(System)→Strong(GPU) for
  global_atomic and global_atomic_swap, encode ENABLED.
  adds --hand-bvh: CPU-written 1-triangle BLAS + 1-instance TLAS in nvk_bvh.h
  layout, then the existing smoke trace with no vkCmdBuildAccelerationStructuresKHR
  (submit step=hand_trace; expected t=3.6 inst=7 prim=0); default split-submit
  AS barrier, --barrier-only compute/shader-storage barrier, --empty-build (primitiveCount=0)
  and --wide-blas (64-triangle BLAS) BLAS-only shape probes; prints probe mode=.../result=...,
  scratch min_align/raw/aligned/pad and blas/tlas device addresses. Driver =
  PR 1610 / b11f75627 copy-wait + NAK GPU-scope fix + stage-stop probe.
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
