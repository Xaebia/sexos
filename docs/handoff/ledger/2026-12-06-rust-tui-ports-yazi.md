# 2026-12-06 yazi on SexOS (lane L20)

**What**: yazi 26.5.6 (terminal file manager, Lua 5.5 plugins) as `apps/yazi`, grafting from
Patchwork (`yazi.manifest`). In Term it runs as `^yazi`: plain `yazi` is Term's own built-in
file manager (`try_start_tui`), which `^` passes by.

Vendored and changed (each with SEXOS_CHANGES.md, registered `[patch.crates-io]`):
- `lua-src 550.0.0`: an `x86_64-sex-std` target builds Lua's plain ISO C configuration with
  the cc crate's `CC_x86_64_sex_std` (sdk/cc, lane L05); only Lua 5.5 sources kept.
- `typed-path 0.12.4`: Hermit paths are Unix paths; std conversions via `std::os::hermit`.
- `yazi-fm` (main: no jemalloc, links sex-libc for Lua, no signals, plain panic hook,
  a never-called `rust_eh_personality` for mlua's C-unwind calls under panic=abort),
  `yazi-shared`, `yazi-config`, `yazi-binding` (no per-child rlimit), `yazi-runner`,
  `yazi-plugin` (folder `vendor/yazi-plugin`: `plugin_preset!` reads `../yazi-plugin/preset`;
  uid/gid 1000, `$USER`, `$HOSTNAME`), `yazi-fs` (metadata without mode bits/owners/inodes,
  no symlinks, no trash), `yazi-tty` (fds 0/1 through sex-std), `yazi-widgets` (own
  clipboard + OSC 52), `yazi-scheduler` (openers run their words directly: no `sh`),
  `yazi-sftp`/`yazi-vfs` (no russh: its rc crypto pins clash with sex-ssh's ml-kem, so SFTP
  answers Unsupported), `symlink 0.1.0` (no symlinks; tracing-appender's latest-log link).
- `tokio 1.54.1`: tokio::process on Hermit (from the async Rust lane, commit ce2b18f9; the same
  files land with PR 1165).
- Lock: yazi-macro/codegen/ffi held at 26.5.6 (26.9.1 changed the preset paths).

**Proof**: `scripts/tui_ports_gate.py`: graft yazi, `^yazi --version`, `^yazi /data/tui`
full screen (Term mode 7) draws `hello-yazi.txt`, `q` exits 0 and Term returns to mode 0.

**Limits**: no image previews (no chafa/ueberzug), openers without shell syntax, no SFTP,
no trash, no symlinks; better-panic off on SexOS.
