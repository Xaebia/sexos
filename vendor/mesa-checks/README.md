TEST ONLY (x17 test branches, never merge). Prebuilt by the Mesa NVK CI on xirtus/sexos-surculus:
- nvk_sexos_rayquery_check (DEBUG genir-noatomic shader probe; skeleton base):
  fork Mesa NVK CI run 50552662448 (workflow_dispatch on
  claude/rtx-nvk-genir-noatomic-probe c3bec8f44, pad variant NVK_RQ_CODE_PAD=1;
  sha256 0b446a6a771e6a969e8965261ef9fc9080e36da4e5bbdbfc95ed17b5892249e1).
  Driver: encode NULL, normal dispatch. lbvh_generate_ir.comp has both
  atomicAdds replaced by plain loads (path_count reads 2 from lbvh_main;
  header ir_internal_node_count reads initial 0); everything else original.
  Use `--empty-build`; `--copy-probe` for vkCmdUpdateBuffer/vkCmdFillBuffer.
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
