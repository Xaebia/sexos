TEST ONLY (x17 test branches, never merge). Prebuilt by the Mesa NVK CI on xirtus/sexos-surculus:
- nvk_sexos_rayquery_check (FULL scope-GPU fix + stage-stop hooks + histogram no-SMEM-atomic probe):
  fork Mesa NVK CI run 50593934997 (workflow_dispatch on
  claude/rtx-nvk-histnosmem-atomic-probe 6377509a0; NVK_RQ_CODE_PAD=1,
  NVK_RQ_RO_PAD=1, NVK_RQ_DATA_PAD=1;
  sha256 ec67904c75cb171dc6560d478e0aff425b32d6e9957c8c70596dc11d0584ffeb).
  Includes stage-stop and sortphase stops (--stop-sortfill/sorthist/sortprefix/sortscatter1).
  histogram.comp shared-memory atomicAdd(smem.histogram[digit],1) replaced by
  plain smem.histogram[digit] += 1 (racy counts). NAK global atomic scope System→GPU,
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
