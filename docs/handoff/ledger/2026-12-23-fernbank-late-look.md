# Fernbank: late look

- Each picture turns to the newest mouse sample as the last step of its GPU work (Foreplay `late_look`, PR 1702's page and driver copy). The HUD stays put.
- `apps/fernbank/src/late.rs`: attaches the engine's page to the driver, `[fpkit.late]` compares the sample a frame began with and the one the GPU took. `--late-test` swings the camera without a mouse; `--env FP_LATE_LOOK=0` turns it off.
- NVK archive: `vendor/nvk-lib-455565a09` (#1680, #1691, #1702).
- Known limits: ground uncovered beside the hero in a fast turn is filled from its neighbour; beyond a 5 % margin the picture edge is stretched for one frame.
- x17: scripts/x17/checks/pr-late-fernbank.toml. x17 v627, steady windows: steering in the shown
  picture 48.4 ms old (p95 53.6) with late look, 93 to 96 ms without, 43 to 45 ms a frame both ways.
  One earlier start lost the GPU while the engine loaded, before late look is on; two later starts were fine.
- Open: about 5 ms was expected, 48 is a whole frame more. The mouse read now waits for the finished picture
  (it had no ordering against the scene), and `[fpkit.late]` says where the age comes from: `feed_age_ms` (newest
  sample the CPU had), `early` (sample taken before we waited for the picture), `next_done` (the GPU was already
  through the next frame when we showed this one).
