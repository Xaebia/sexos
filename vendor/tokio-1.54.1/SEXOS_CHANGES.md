# tokio 1.54.1 for SexOS

Upstream: crates.io tokio 1.54.1 (MIT). Patched in Cargo.toml's `[patch.crates-io]`.

SexOS programs build for std's Hermit target (`x86_64-sex-std.json`, `os = "hermit"`).
mio already supports Hermit (its `poll(2)` selector and `eventfd` waker); tokio has
no Hermit cfgs, so its `net` module referred to `cfg(unix)` items that do not exist there.

Changes, all mechanical:
- Every `target_os = "wasi"` in `src/` reads `any(target_os = "wasi", target_os = "hermit")`:
  Hermit takes WASI p2's paths (std::os::fd traits, no Unix-only socket options).
- Except where WASI's rule is about threads, kept WASI-only: `src/runtime/io/driver.rs`
  (the I/O driver's mio waker; without it a worker parked in `poll` is never woken and
  the runtime stalls) and the task-dump thread in `src/runtime/handle.rs`.
- `tokio::process` on Hermit (2026-12-06, for yazi): `src/process/hermit.rs` (new), the
  `imp` module for Hermit in `src/process/mod.rs`, `cfg_process!` excludes only WASI again,
  and `cfg_io_blocking!` + `mod blocking` in `src/lib.rs` include `all(hermit, process)`.
  Like Windows: child pipes (sex-std relay slots, not pollable descriptors) are read and
  written on the blocking pool; exit is a blocking-pool task asking `try_wait` with a
  1-16 ms backoff (no SIGCHLD). Passing a tokio child pipe on to another child
  (`TryInto<Stdio>`) answers Unsupported.
- Cargo.toml: `libc` is a dependency for Hermit as for WASI; the `[[test]]`/`[[bench]]`
  targets and `tests/` were dropped (not built here), as was CHANGELOG.md.

To update: copy the new release, redo the sed (`s/target_os = "wasi"/any(target_os = "wasi", target_os = "hermit")/g`
over `src/`), undo it in the two thread-related files above and in `cfg_process!`, re-add the process/hermit.rs lines, and redo the libc target line, rebuild `apps/stdnet-async`.
