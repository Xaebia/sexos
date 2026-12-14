# Wire `AcpiPowerGovernor` live into `sexacpi` sensor and AWCC/ASUS fan loop (Wave C2)

- Wired the existing `servers/sexacpi/src/power_governor.rs` (`AcpiPowerGovernor`) directly into the live ACPI sensor loop in `servers/sexacpi/src/main.rs`.
- On every sensor tick, feeds real `hottest_decikelvin`, `battery_percent`, `on_ac`, `lid_open`, and `charging` readings into `governor.update(...)`.
- On critical thermal override (`>= 95°C`) or low-battery saver (`<= 15%` discharging) transitions, actively drives `awcc.set_kind(...)` / `asus.set_kind(...)` (`GMode` / `Quiet` / `Balanced` restore) and logs `[sexacpi.governor]` on state transitions.
- Labeled `x17-train`: requires OTA thread x17 hardware proof before merge.
