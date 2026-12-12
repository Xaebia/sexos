# sexbuild: splicy_studio, sof_firmware and font_pack stages

Date: 2026-12-12
File: tools/sexbuild/src/driver.rs

The nightly "Rust image builder parity and boot" job (run 48919316365, master
7833060e4) failed with `[FAIL] undeclared/unsupported action in spec: splicy_studio`.
sexos_build_spec.toml has three stages that only scripts/sexos_build_trace.sh knew:
splicy_studio, sof_firmware and font_pack (the job stopped at the first).

sexbuild now runs them the same way as the shell builder:
- splicy_studio: SEXOS_SPLICY_STUDIO prebuilt binary, else scripts/build_splicy_studio.sh
  with CARGO_TARGET_DIR (SEXOS_SPLICY_STUDIO_TARGET_DIR or target/splicy-studio) when the
  submodule is checked out; staged as iso_root/programs/splicy-studio or left out.
- sof_firmware: scripts/fetch_sof_firmware.sh (failure = empty pack, a note) then
  scripts/make_sof_firmware_pack.py.
- font_pack: `cargo run --release -p sex-font --example make_font_pack`.

Check for next time: every `action =` in the spec must have a match arm in driver.rs.
