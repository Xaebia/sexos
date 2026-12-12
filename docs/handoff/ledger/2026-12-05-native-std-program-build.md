# SexOS builds and runs a std program with its own cargo, rustc and wild (path B, L04)

Date: 2026-12-05. Lane L04, after `2026-12-05-native-cargo.md`.

## What changed

- `tools/sexbuild`: two commands.
  - `sexbuild unpack ARCHIVE [DIR]` reads a tar file (ustar, GNU and pax long names;
    plain files and folders only, nothing may leave DIR). `src/tar.rs`, with unit tests.
  - `sexbuild run [NAME=VALUE]... PROGRAM [ARGS]` starts a program with
    `SEXOS_SHARE_FOLDER=1`, so the program and all it starts share sexbuild's folder.
    A SexOS program sees its own folder as `/`; with sexbuild as the parent, cargo,
    rustc, wild, build scripts and the built program all work in `/data/sexbuild`.
- `scripts/selfbuild/build_sexbuild.sh`: sexbuild as a SexOS program (1.6 MB static PIE).
- `scripts/selfbuild/stage_program_tree.py`: one tar file (146 MB) with
  - `sexos/`: a small workspace with `apps/selfhello`, the checkout's `Cargo.lock` cut
    down to this workspace, `vendor/` (`cargo vendor`), `.cargo/config.toml`;
  - `sysroot/`: std for the native target description, built from the pinned source
    with the usual overlay (`-Z build-std=std,panic_abort,proc_macro`);
  - `home/.cargo/config.toml`: the same sources by full path (cargo reads its config
    from the folder it runs in, which is `/` on SexOS).
- `scripts/selfbuild/cargo_program_gate.py`: QEMU gate. Unpack, `cargo build --offline
  --release`, run the program, build again (must be fresh), read the program back from
  the disk and check it is static and free of refused bytes.
- CI job `native-rustc`: builds native wild and sexbuild, packs the tree and runs the
  gate (KVM with 4 cores when the runner has it, else emulation). Pull requests reuse a
  compiler already built from the same inputs (`actions/cache`), so a change to a gate
  or to cargo no longer waits two hours for the compiler. Full runs always build it.

## The target description on SexOS

`sysroot/lib/rustlib/x86_64-sex-std/target.json` is `x86_64-sex-std.json` with three
changes: `"linker": "wild"`, `"dynamic-linking": true`, `"tls-model": "global-dynamic"`.
The last two are what a procedural macro needs. std in that sysroot is built for the
same description, so one std serves programs and macros.

Checked on Linux with the same tree, sysroot and the host builds of the same tools:

- the whole build passes offline (about 40 crates, 28 s);
- with wild as the linker the program has only `R_X86_64_RELATIVE` relocations (the
  thread-local accesses are relaxed), no interpreter, no needed library, no refused bytes;
- `const_fn` built as a proc macro for the SexOS target is a 190 KB shared object
  with no needed library; its undefined names are `sys_*` and `__tls_get_addr`, and its
  relocations are RELATIVE, GLOB_DAT and DTPMOD64, which is what `sex_std::dl` loads.

## Not proven until the gate runs in CI

Nothing here has run on SexOS yet. First runs of: native wild linking a real program
and a shared object; rustc loading a Rust-built proc macro (a shared object with its
own std); build scripts as child programs of cargo; a 146 MB fetch and unpack.

## Next

- sexbuild's own build command on SexOS (B4), then the same on the x17 from /bin.
- The whole tree: vendoring 1,240 packages and the git sources, then timing on the x17.

## 2026-12-06: what the first QEMU runs changed

- The compiler's version text had "(built from a source tarball)", so it refused the
  staged std (E0514). `patches/rustc-sexos/0018` drops the note; the version text now
  equals the pinned toolchain's.
- Two starts at once lost a ticket: `2026-12-06-one-ticket-at-a-time.md`.
- A build script is a plain std program that names no SexOS crate, so it had no entry
  and no `sys_*` calls ("That file is not a program SexOS can run"). The staged sysroot
  now carries `sexrt.o`: crates/sex-std and the 36 crates it reaches, built against the
  sysroot's own std and linked into one relocatable object (22 MB before the linker
  drops what a program does not use). The target description names it under
  `pre-link-objects` for executables only, so every program built on SexOS gets the
  runtime with no dependency line, and procedural macros do not get a second copy.
  `apps/selfhello` therefore no longer names sex-std; its graph is const_fn,
  rustversion, generic-array (typenum, version_check), memchr and miniz_oxide.
  Checked on Linux: with wild and that sysroot the program links to a 1.0 MB static PIE
  with `_start`, nothing undefined and no refused bytes.
- Open for the whole tree: programs that do name sex-std (every std app in this
  repository) would link the runtime twice on SexOS. One answer is a cfg the native
  sysroot sets that turns the sex-std crate into a facade over the runtime it supplies.
