# Programs hear when their window is hidden and shown (2026-12-06)

Asked for after a hidden Stream Tube kept the x17's network busy.

- crates/sex-pdx/src/app_visibility.rs: Shell -> program word on `OP_HID_EVENT` (0x202)
  class 9 (**ABI**: new class; 8 is kept for game controllers, `app_pad`): shown, or hidden with a reason (minimized, workspace,
  tab, covered by a focused full-screen window, locked). Sent only on a change; a new
  window starts shown.
- crates/sex-app: `Event::Hidden(Why)` and `Event::Shown` (**API**: new variants; the
  exhaustive matches in sex-sdl, sex-wasm, sex-egui and weft ignore them for now).
- servers/silk-shell/src/visibility_glue.rs: looks at every program window each 120 ms
  and tells the program when its answer changes. Serial
  `[shell.program.visibility] pd= task= shown= why= status=`.
- Use: pause network, playback and drawing on Hidden; resume on Shown. Stream Tube and
  Kaleidoscope's watch view are the first users (Stream Tube thread).
