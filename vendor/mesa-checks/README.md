TEST ONLY (x17 test branches, never merge). Prebuilt by the Mesa NVK CI on xirtus/sexos-surculus:
- nvk_sexos_rayquery_check (FULL scope-GPU fix + stage-stop hooks + scratch sort alignment fix):
  fork Mesa NVK CI run 50599593220 (workflow_dispatch on
  claude/rtx-nvk-histalign-probe 56f4bd5c4; NVK_RQ_CODE_PAD=1, NVK_RQ_RO_PAD=1,
  NVK_RQ_DATA_PAD=1; sha256 7b4e6f3e88ac9f6b89d31e0d1e8b364618186712958cdb8d5b74ef20c619326b).
  Includes stage-stop/sortphase stops. get_scratch_layout now aligns sort_buffer_offset[0]
  to requirements.keyvals_alignment (256 vs old offset 76) and sort_internal_offset to
  requirements.internal_alignment. NAK global atomic scope System→GPU, encode ENABLED,
  PR 1610 copy-wait, --hand-bvh, --empty-build, --wide-blas.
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
