# 2026-12-25 Rays House gates: static-sun tier check

`apps/rays-house-gates` now pins fp-engine at Foreplay PR 671 (merged as afc3f995; its rays_house code is identical to the x17-proven 7b1bfc2e) (baked sun in M2 ReSTIR DI;
casters missing from the bake shadow baked receivers) and runs `src/sun.rs` after the
moonshots. For each ray backend and for M1 and M2 it prints:

- `[rayshouse.sun] bake ... rel=` baked vs shadow rays on static receivers (pass < 0.06);
- `[rayshouse.sun] spawned ... box_effect= rel= vs_no_box=` a box added after the bake
  shadows the baked floor (pass: rel < 0.3 x box_effect and vs_no_box > 0.7 x box_effect).

Cloud lavapipe run (256x256): bake rel 0.0070 (M1) / 0.0084 (M2), spawned rel 0.0074 / 0.0088
against box_effect 0.0475, both backends; all gates PASS (35 s).

Binary for the x17: build with NVK_LIB_DIR = fork vendor/nvk-lib-888fd0992 or later
(`scripts/build_rays_house_gates.sh`).

## x17 RTX proof (v657, 2026-12-25 13:46Z)

`rays-house-gates-sun` (sha256 d9baf4dc..., nvk-lib-888fd0992): `[rayshouse.gate] PASS
total_ms=135350`, exit 0. Sun lines match lavapipe to four digits: bake rel 0.0070 (M1) /
0.0084 (M2), spawned rel 0.0074 / 0.0088 against box_effect 0.0475, both backends. Each
`render` call (~4.5 s) builds a fresh renderer and compiles its shaders, so its ms says nothing
about the sun ray cost. Other gates unchanged: 1080p p50/p95 8 ms. Log:
`/mnt/project-files/x17-logs/v657/rays-sun.txt`.
