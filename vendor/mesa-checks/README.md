TEST ONLY (x17 test branches, never merge). Prebuilt by the Mesa NVK CI on xirtus/sexos-surculus:
- nvk_sexos_rayquery_check (DEBUG atomic-probe v2; no builder):
  fork Mesa NVK CI run 50557889233 (workflow_dispatch on
  claude/rtx-nvk-atomic-probe2 e8ce5f074, NVK_RQ_CODE_PAD=1,
  NVK_RQ_DATA_PAD=1; sha256 75778693779cb01a285ccb5de729dcb93bcb5ac75dc6d0d10e4679f95d5eb16d).
  `--atomic-probe` runs 13 tiny compute modes, each its own submit/fence:
  0 load/store control; 1-4 SSBO atomics with result used (plain+0, plain+28,
  builder scope/semantics+0, +28); 5-6 SSBO result ignored (RED path);
  7-10 push-constant uint64 buffer_reference BDA atomics with result used
  (same four); 11-12 BDA result ignored. Expected final word0=9 word7=4.
  Driver: encode NULL, normal dispatch; data.rel.ro pad defuses one
  key_bytes collision shifted into a RIP displacement by the atomic code.
  --hand-bvh still bypasses the builder and works. The full scene/default
  trace is NOT expected to work. Probes remain: --hand-bvh CPU-written BVH (submit
  step=hand_trace), default split-submit
  AS barrier, --barrier-only compute/shader-storage barrier, --empty-build (primitiveCount=0)
  and --wide-blas (64-triangle BLAS) BLAS-only shape probes; prints probe mode=.../result=...,
  scratch min_align/raw/aligned/pad and blas/tlas device addresses. Driver =
  PR 1610 / b11f75627 copy-wait + #1612 probes + skeleton/genir-noatomic debug.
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
