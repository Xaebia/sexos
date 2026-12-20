TEST ONLY (x17 test branches, never merge). Prebuilt by the Mesa NVK CI on xirtus/sexos-surculus:
- nvk_sexos_rayquery_check (FULL scope-GPU fix + stage-stop hooks + histogram keyval-load-loop→constants probe):
  fork Mesa NVK CI run 50596607285 (workflow_dispatch on claude/rtx-nvk-histnokvload-probe 19d36eb7d; NVK_RQ_CODE_PAD=1,
  NVK_RQ_RO_PAD=1, NVK_RQ_DATA_PAD=1; sha256 7f0993e823f4dfe7cc669624932a32fc08452ff4db33f3e9ed1145ac0c7aff4a).
  Includes stage-stop/sortphase stops. histogram.comp keyval load loop kv[ii]=rs_kv_in.extent[ii*RS_WORKGROUP_SIZE] replaced by constant u32vec2(0xffffffff).
  NAK global atomic scope System→GPU, encode ENABLED, PR 1610 copy-wait,
  --hand-bvh, --empty-build, --wide-blas. Pilot success (histnokvload mirror race only).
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
