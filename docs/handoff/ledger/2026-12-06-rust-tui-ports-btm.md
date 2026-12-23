# 2026-12-06 Rust TUI ports: crossterm and sysinfo on SexOS, bottom (lane L20)

**What**: the two crates most Rust terminal programs stand on now have SexOS backends,
and bottom (`btm`) is the first program on them.

- `vendor/crossterm-0.29.0` (registered `[patch.crates-io]`): on std's Hermit target the
  Unix ANSI code is used as is; `terminal/sys/hermit.rs` does raw mode through
  `sex_std::terminal::set_raw` (Term mode 7) and the size through `terminal::size`;
  `event/source/hermit.rs` reads console fd 0 after `sys_poll` and parses with the Unix
  VT parser; a change of `terminal::size_changes()` (looked at every 50 ms, no SIGWINCH)
  becomes `Event::Resize`; `event-stream`'s waker is an eventfd polled with fd 0.
  `supports_keyboard_enhancement` answers false at once (Term has no kitty protocol).
- `vendor/sysinfo-0.39.6` (registered): `src/sexos` reads syscall 87 like the system
  monitor: CPUs per core from idle cycles, memory = program memory limit and pages lent,
  processes = program runs (domain, 16-byte name, pages, CPU % from cycles), Kill/Term =
  Shell's `end_program` (only the focused program may ask). No swap, load average,
  disks, networks, users or temperatures yet.
- `apps/btm` (bottom 0.15.0, vendor/bottom-0.15.0): Hermit uses the Windows collector
  over sysinfo (`collection/processes/sexos.rs`, no priorities or users), kill through
  `end_program`. No battery/GPU/ZFS features. Patchwork entry `btm.manifest`.
- `apps/eza`: palette pin 0.7.5 -> 0.7.6 (ratatui-core needs ^0.7.6; one lock holds one
  0.7.x; palette_derive was already 0.7.6).

**Proof**: `scripts/tui_ports_gate.py` (CI step after the git gate): graft btm from a
served catalog, `btm --version` in Term, `btm` full screen (Term mode 7, drawing holds CPU,
RAM, PID, CPU%), `q` quits with status 0 and Term returns to mode 0.

**Next**: delta, yazi and helix each compile C (libgit2, Lua through mlua, tree-sitter
grammars) through the cc crate, which has no x86_64-sex-std setup yet (lane L05's
sysroot). Term has builtins named `btop` and `yazi` that a real `/bin/yazi` would meet.

## 2026-12-23: first QEMU run of the TUI gate (queue runs 51217498527, 51217495105)

- `btm --version` printed `btm-app 0.15.0`: clap names the program after its Cargo
  package (`crate_name!()`), so apps/btm's package is now `bottom`, as upstream's.
- Term opens about 49x6 inside: bottom fits no memory row or table columns. The gate
  fills the screen (Meta+M) first and looks for words drawn whole on one row (CPU, PID,
  CPU%, Mem%); the serial record shortens long output lines.
- yazi asks the terminal what it is before answering `--version`, so its version shares
  a line with those escapes. Term runs carry no grants, so yazi is shown a file in its
  own folder (/data/yazi, its `/`), not /data/tui.
- Reproduced and passed locally on the 2026-12-21 daily ISO under TCG (btm and yazi
  built from this branch; yazi with layout seed 4, the default layout has an XRSTOR
  byte and the image build retries seeds).
