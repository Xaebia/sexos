TEST ONLY (x17 test branches, never merge). Prebuilt by the Mesa NVK CI on xirtus/sexos-surculus:
- nvk_sexos_rayquery_check (DEBUG genir-stage1 shader probe; on skeleton base):
  fork Mesa NVK CI run 50550059256 (workflow_dispatch on
  claude/rtx-nvk-genir-stage1-probe 280b0c073, pad variant NVK_RQ_CODE_PAD=1;
  sha256 c2e933068b3f43635add5ea4f2c30a55cc7b8e739ae59fd22b8c4c5db573ce1d).
  Driver: encode NULL (no encode); normal dispatch. A debug hunk in
  lbvh_generate_ir.comp runs after the path_count atomic (count==2) and the
  header ir_internal_node_count atomic: one 4-byte store at args.bvh +
  current_offset then break; no struct load/write, children reads or parent
  loop. Use `--empty-build` for this stage probe;
  `--copy-probe` for vkCmdUpdateBuffer→verify then vkCmdFillBuffer→verify.
  --hand-bvh still bypasses the builder and works. The full scene/default
  trace is NOT expected to work. Probes remain: --hand-bvh CPU-written BVH (submit
  step=hand_trace), default split-submit
  AS barrier, --barrier-only compute/shader-storage barrier, --empty-build (primitiveCount=0)
  and --wide-blas (64-triangle BLAS) BLAS-only shape probes; prints probe mode=.../result=...,
  scratch min_align/raw/aligned/pad and blas/tlas device addresses. Driver =
  PR 1610 / b11f75627 copy-wait + #1612 probes + skeleton/genir-stage1 debug.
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
