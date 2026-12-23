# crossterm 0.29.0 for SexOS

Upstream crossterm 0.29.0 from crates.io, tests/examples removed, with a backend for std's
Hermit target (SexOS programs, `x86_64-sex-std.json`). Every change is marked `SexOS`.

- `#[cfg(unix)]` became `#[cfg(any(unix, target_os = "hermit"))]` where the Unix code is
  plain ANSI/VT (cursor, style, the byte parser, the event reader).
- `terminal/sys/hermit.rs` (as `terminal::sys::unix` on Hermit): raw mode through
  `sex_std::terminal::set_raw` (RAW | NO_ECHO | NO_SIGNALS), size from
  `sex_std::terminal::size`, no keyboard enhancement (answers false at once).
- `event/source/hermit.rs`: reads console fd 0 after sex-std's `sys_poll`, parses with the
  Unix VT parser, and turns a change of `sex_std::terminal::size_changes` into
  `Event::Resize` (looked at every 50 ms; SexOS has no SIGWINCH).
- `event/sys/unix/waker/hermit.rs`: the `event-stream` waker is an eventfd polled with fd 0.
- `tty.rs`: `IsTty` through sex-std's `sys_isatty`.
- `terminal/sys/file_descriptor.rs` and the keyboard-enhancement filters stay Unix-only.

Updating crossterm: redo the cfg replacement and keep the three hermit files.
