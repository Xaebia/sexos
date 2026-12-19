TEST ONLY (x17 test branches, never merge). Prebuilt by the Mesa NVK CI on xirtus/sexos-surculus:
- nvk_sexos_rayquery_check (DEBUG skip-dispatch probe on the #1612 probes):
  fork Mesa NVK CI run 50544970285 (workflow_dispatch on
  claude/rtx-nvk-skip-dispatch-probe 74c593ecb, pad variant NVK_RQ_CODE_PAD=1;
  sha256 71e5bb0de7abea1977b5ecef8eb8541ecd66ebb7667e631027931b33617c13a1).
  Driver patch prefixes the encode callback's CmdDispatch call with `if (0)`:
  encode pipeline compile/bind, nvk_push_args and final output-header copy all
  still run; only the encode shader dispatch is skipped. Use --empty-build /
  --wide-blas only. Default trace is not expected to yield a correct BVH.
  Only probes available: default split-submit
  AS barrier, --barrier-only compute/shader-storage barrier, --empty-build (primitiveCount=0)
  and --wide-blas (64-triangle BLAS) BLAS-only shape probes; prints probe mode=.../result=...,
  scratch min_align/raw/aligned/pad and blas/tlas device addresses. Driver =
  PR 1610 / b11f75627 copy-wait + PR 1612 --hand-bvh + skip-dispatch debug.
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
