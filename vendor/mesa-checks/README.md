TEST ONLY (x17 test branches, never merge). Prebuilt by the Mesa NVK CI on xirtus/sexos-surculus:
- nvk_sexos_rayquery_check (PR 1609 probe): fork Mesa NVK CI run 50520667529
  (workflow_dispatch on claude/rtx-rayquery-barrier-probe 3256ae368, pad variant 16;
  sha256 7ad216bcb622c73491766108b5762d69c71943921fd3e0cecf284d15f60400e2); default split-submit
  AS barrier, --barrier-only compute/shader-storage barrier; prints probe mode=.../result=...
- nvk_sexos_scene_check: branch vendor/nvk-programs-49803e412 (commit f78a97e7),
  sources = PR 1600 head 360c457e6 + claude/rtx-ray-query 49803e412 (NVK ray queries, step R1).
- crossdress-vk: branch vendor/nvk-programs-546419932 (commit 5b2314b0), Mesa thread lane P12 step G3
  (surculus/claude/project-thread-dpzlwv 546419932: stage/call/heartbeat logging).
Static PIE, x86_64-sex-std, key_bytes.py clean. Staged as iso_root/programs/nvk_rayquery,
nvk_scene, crossdress-vk.
