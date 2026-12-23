# Fernbank: late look

- Each picture turns to the newest mouse sample as the last step of its GPU work (Foreplay `late_look`, PR 1702's page and driver copy). The HUD stays put.
- `apps/fernbank/src/late.rs`: attaches the engine's page to the driver, `[fpkit.late]` compares the sample a frame began with and the one the GPU took. `--late-test` swings the camera without a mouse; `--env FP_LATE_LOOK=0` turns it off.
- NVK archive: `vendor/nvk-lib-455565a09` (#1680, #1691, #1702).
- Known limits: ground uncovered beside the hero in a fast turn is filled from its neighbour; beyond a 5 % margin the picture edge is stretched for one frame.
- x17: scripts/x17/checks/pr-late-fernbank.toml. Not run yet.
