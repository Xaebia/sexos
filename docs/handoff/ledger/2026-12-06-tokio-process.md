# tokio::process on SexOS (2026-12-06, lane L06, asked for by the Rust CLI ports thread for yazi)

- vendor/tokio-1.54.1: `tokio::process` now builds for std's Hermit target. New
  `src/process/hermit.rs` follows tokio's Windows design: child stdin/stdout/stderr are
  `io::blocking::Blocking` over std's child pipes (sex-std relay slots, which sys_poll
  cannot watch), and `wait()` is a blocking-pool task asking `try_wait` with a 1-16 ms
  backoff (SexOS has no SIGCHLD). spawn, output, wait, try_wait, kill, start_kill,
  kill_on_drop and piped stdio work; `TryInto<Stdio>` on a tokio child pipe answers
  Unsupported. Details and the update recipe: vendor/tokio-1.54.1/SEXOS_CHANGES.md.
- apps/stdnet-async: three new smoke checks (`process output`, `process pipes`,
  `process kill`) that start the program itself in a `child` mode; the program gate
  now needs 12/12.
- Cargo.lock: signal-hook-registry 1.4.9 appears (tokio's `process` feature names it;
  it is a `cfg(unix)` dependency and is not built for SexOS).
