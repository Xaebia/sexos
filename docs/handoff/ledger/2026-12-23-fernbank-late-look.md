# Fernbank: late look

- Each picture turns to the newest mouse sample as the last step of its GPU work (Foreplay `late_look`, PR 1702's page and driver copy). The HUD stays put.
- `apps/fernbank/src/late.rs`: attaches the engine's page to the driver, `[fpkit.late]` compares the sample a frame began with and the one the GPU took. `--late-test` swings the camera without a mouse; `--env FP_LATE_LOOK=0` turns it off.
- NVK archive: `vendor/nvk-lib-455565a09` (#1680, #1691, #1702).
- Known limits: ground uncovered beside the hero in a fast turn is filled from its neighbour; beyond a 5 % margin the picture edge is stretched for one frame.
- x17: scripts/x17/checks/pr-late-fernbank.toml. x17 v627, steady windows: steering in the shown
  picture 48.4 ms old (p95 53.6) with late look, 93 to 96 ms without, 43 to 45 ms a frame both ways.
  One earlier start lost the GPU while the engine loaded, before late look is on; two later starts were fine.
- Why it was a frame too old: Foreplay handed out the previous picture while the next one rendered
  (`pipelined_readback`). With late look on it now hands each picture out when it is done
  (Foreplay d605bff5; `--env FP_READBACK_SYNC=0` brings the queued frame back).
- x17 v631, `--late-test`: steering in the shown picture 1.7 ms old (p95 2.1), 47.6 without late look.
  47 ms a frame both ways with the swinging camera. With a still camera and the queued frame,
  35.5 ms a frame, the same as Fernbank without this change; still camera without the queued frame: not measured.
- Needs `sex_pdx::late_input` from master (#1702 landed 2026-12-24), so this branch builds once master is merged into it.
