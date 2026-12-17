# Display refresh-aware scanout pacing (Wave C1)

- Upgraded `servers/sexdisplay/src/pacing.rs` (`Pacer` and `FrameMeter`) from hardcoded 60 Hz (`50/3` ms) to live panel refresh-rate pacing (`set_refresh_mhz`, supporting 30–360 Hz panels with matching slow-frame budget thresholds).
- Added `active_refresh_mhz()` to `servers/sexdisplay/src/intel.rs` and `servers/sexdisplay/src/amd.rs`, and wired `PACER` and `FRAME_METER` directly on Intel/AMD takeover in `servers/sexdisplay/src/main.rs` so the real present loop paces at the panel's native refresh rate and reports `hz=` in `[display.frame.meter]`.
- Labeled `x17-train`: requires OTA thread x17 hardware proof before merge.
