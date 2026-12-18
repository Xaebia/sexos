# One service is built on SexOS

2026-12-18, self-build lane.

Until now the build on SexOS only made std programs. The system's own parts (servers,
drivers) are built for the bare target `x86_64-sex` with no std, and the image build
makes core and alloc for it with `-Z build-std`, which the stable-channel cargo on
SexOS does not have.

`scripts/selfbuild/stage_program_tree.py` now also stages:

- `sysroot/lib/rustlib/x86_64-sex`: core, alloc and compiler_builtins, built once on
  the build machine with the image build's flags, and the target description with
  three fields changed for the compiler on SexOS (object format in the target name,
  processor `x86-64`, linker `wild`);
- `servers/sexinput` and the crates it names, as a member of the staged workspace;
- `[target.x86_64-sex] rustflags` in the staged cargo settings: the service flags of
  the image build, and `-Zunstable-options`, without which the compiler does not take
  a target it finds by name in its sysroot.

`scripts/selfbuild/cargo_program_gate.py` builds sexinput on SexOS after the two
program builds, reads it back and refuses it unless it is a self-contained
position-independent program with no SSE instruction (servers keep no SSE state, and
Cranelift does not know that rule by itself).

Checked on Linux: the staged tree builds sexinput with the Cranelift backend against
the staged sysroot, linked by rust-lld and by wild; 0 SSE instructions. The run on
SexOS is the native-rustc job.

Known: core is 67 MB in each of the two sysroots (the stage is 251 MB, was 146 MB).
The repository's own cargo settings add `-C target-cpu=generic` for this target,
which Cranelift refuses; the staged settings do not carry it.

## Packing the whole tree's packages

`cargo vendor` cannot pack this tree: it puts every source into one folder and stops
at "found duplicate version of package `craft-cfb v0.1.0`" (craft-libs is named at 15
revisions). New `scripts/selfbuild/vendor_tree.py` gives crates.io one folder and each
git source its own, with one `[source]` replacement each. Checked on the whole
workspace: 1,002 crates.io packages and 129 git packages from 25 sources in 36 s,
1.3 GB (0.45 GB of it packages for Windows that are never compiled); with an empty
cargo home and `--offline` the tree resolves from those folders and two git packages
with their dependencies compile. Not yet used by the stage script.

## `sexbuild stages`

New command (tools/sexbuild/src/stages.rs): compiles every Rust stage of
`sexos_build_spec.toml`, one cargo run each, goes on after a failure and prints each
stage's time and a count. On a build machine it uses the image build's own cargo line
(`--backend cranelift` adds the backend the compiler on SexOS has, with target copies
it accepts); on SexOS it builds offline against the staged sysroot, by target name,
with no `-Z` cargo flag. The staged sysroot therefore also carries core and alloc for
`x86_64-sex-app` (the stage archive is 329 MB). Checked on Linux: unit tests for the
cargo lines, and four stages run with `--backend cranelift`.
