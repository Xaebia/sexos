TEST ONLY (x17 test branches, never merge). Prebuilt by the Mesa NVK CI on xirtus/sexos-surculus:
- nvk_sexos_rayquery_check (FULL scope-GPU fix + stage-stop hooks + no-vertex-load retest):
  fork Mesa NVK CI run 50583353999 (workflow_dispatch on
  claude/rtx-nvk-stop-novertex-probe b8a2583a; NVK_RQ_CODE_PAD=1, NVK_RQ_RO_PAD=1, NVK_RQ_DATA_PAD=1;
  sha256 3650264b466abad821c1b523bcb55bae672a99eb602f4d3fb6e62107555c0889).
  Includes stage-stop getenv hooks / --stop-leaves etc from run 50568902457.
  leaf.comp: leaf build_triangle uses fixed triangle vertices instead of load_indices/load_vertices; original subgroup ballot and bounds atomics remain.
  Also includes NAK global atomic scope System→GPU (global_atomic/global_atomic_swap),
  encode ENABLED, PR 1610 copy-wait, --hand-bvh, --empty-build, --wide-blas.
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
