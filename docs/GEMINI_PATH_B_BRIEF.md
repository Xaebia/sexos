# Gemini: SexOS self-hosting, path B pieces B3 to B6 (2026-11-30)

Goal (Andreas): SexOS builds its own image with no Linux and no GitHub. Fan these four pieces out to separate agents; they do not
wait on each other. A Claude thread does B1 and B2 (std gaps and run-time code loading in
sex-std, sex-libc and Files), which B3 and B6 need only for their last step. Plan with all pieces:
docs/handoff/SELF_BUILD_PLAN_2026_11_30.md (branch claude/project-thread-sq0k4w until merged).

Rules: read docs/DESIGN_GUARDRAILS.md first. Do NOT edit kernel/src, servers/ or
servers/silk-shell. Branches gemini/*, at most 3 open PRs, one ledger file per PR in
docs/handoff/ledger/2026-12-DD-topic.md, auto-merge on, merge only on green. Long runs go to
GitHub CI. You build on an arm64 Mac, so push and let CI prove x86_64. Delete target/ and
worktrees on the Mac when done.

## B3. rustc as a SexOS program (the main piece, start first)

Build rustc with `x86_64-sex-std` as its HOST, at the tree's pinned nightly
(rust-toolchain.toml). The target file is x86_64-sex-std.json (os = "hermit" ABI: std calls
sys_* functions that crates/sex-std provides; the build's std is the toolchain's plus
SexOS's overlay, see scripts/sex_std_source.py and patches/rust-std/). How std programs are
built and run: apps/stdhello, scripts/program_std_gate.py, ledger
docs/handoff/ledger/2026-11-10-std-net-and-clock.md.

Steps, each a PR with its proof:
1. A script `scripts/selfbuild/build_rustc.sh` that checks out rust-lang/rust at the pinned
   commit into a work folder (not into the tree), applies `patches/rustc-sexos/*.patch`,
   and cross-builds a statically linked `rustc` (rustc_driver linked in, no dylibs) for
   x86_64-sex-std with ONLY the Cranelift backend (`codegen-backends = ["cranelift"]`,
   llvm disabled for the host build). Keep every change to rust as a small patch file.
2. `rustc --version` runs on SexOS under QEMU (new gate script modelled on
   program_std_gate.py). Expect to stub or patch: process spawning of the linker, memory
   maps (fall back to reading files), signal handlers, stack growth (stacker), jobserver,
   file locks. List every stub in docs/handoff/RUSTC_ON_SEXOS_STUBS.md so the Claude B1
   thread can make them real.
3. `rustc hello.rs --target x86_64-sex-app.json` (no_std program, prebuilt core/alloc
   sysroot shipped beside rustc) produces an ELF on SexOS that runs. Link with the Rust
   linker from B5 built as a library or program for SexOS; until B5 works, emit the object
   and link in-process with the simplest thing that works.
4. Proc macros: they need dlopen (Claude's B2). Until then, prove everything that has no
   proc macros; do not invent a second mechanism.
5. Then build the LLVM backend for release builds (B7), only after 1 to 3 are green.
There is a program size limit today (32 to 64 MiB, see scripts/install_program.py); say early if rustc exceeds it, the
loader limit can be raised by a Claude thread.

## B6. cargo as a SexOS program

cargo for x86_64-sex-std with no libgit2, libcurl, OpenSSL or libssh2 (features off or
patched out; registry access over the sparse HTTP protocol through std::net and the tree's
TLS crate comes last). First proof: `cargo build --offline` with a vendored source bundle
(scripts/selfbuild/bundle_source.py makes one) drives the rustc from B3 on SexOS. cargo
needs file times, rename and child processes with pipes: list what fails in the same stubs
document.

## B4. One build program: tools/sexbuild

Today the image build is scripts/entrypoint_build.sh -> scripts/sexos_pipeline.sh,
scripts/sexos_build_trace.sh (reads sexos_build_spec.toml stage by stage), plus Python
checks (check_architectural_truth.py, check_nonunix_target.py, check_tls_platform.py,
key_bytes.py, build_input_receipt.py, sex_std_source.py, firmware pack scripts), ripgrep,
sha256sum, strings, xorriso, mtools and the Limine installer.

Write `tools/sexbuild` (a Rust binary crate, std only, no C dependencies, no shelling out
except to cargo/rustc) that does the same build:
1. Stage 1: the driver. Parse sexos_build_spec.toml, run every stage in order with the same
   cargo commands, env and RUSTFLAGS, the same ABI and contract hash checks, the layout
   seed retry loop (key_bytes), copy steps and the final marker check. Python checks may
   still be called as subprocesses in stage 1.
2. Stage 2: image packing in Rust: the FAT image (replace mtools), the ISO with El Torito
   BIOS+UEFI boot records (replace xorriso), the Limine BIOS install step (port
   limine's `bios-install` logic; it is BSD-2 licensed, keep the notice).
3. Stage 3: port the Python checks used by the build into the same program, one by one.

Proof (add a CI job, scope full): build with scripts/entrypoint_build.sh and with sexbuild
from the same commit, then compare: every file under iso_root byte for byte, the FAT
image's file list and contents, and the ISO's file list and boot catalog. The boot gate
must pass on the sexbuild image. Do not remove the shell build until Claude and Andreas say so.

It must compile on Linux and macOS now. Keep OS-specific code behind one small module
(processes, file times), because the same program will be built for x86_64-sex-std later.

## B5. A pure-Rust linker for the image

Every link today uses rust-lld (C++). Try `wild` (github.com/davidlattimore/wild, pure
Rust, MIT/Apache) as the linker for: programs (x86_64-sex-app.json, `-pie`, static),
std programs (x86_64-sex-std.json), servers, and the kernel (needs kernel/linker.ld).
Do it in that order, one PR per group, switched by an env var (SEXOS_LINKER=wild) so the
default stays rust-lld until all gates pass with it. Proof: the CI boot, programs and
std gates green with SEXOS_LINKER=wild. Where wild lacks something (linker script
features, --shuffle-sections), write the gap in docs/handoff/WILD_LINKER_GAPS.md with a
minimal repro instead of working around it in the tree.

## Report

When each piece has a green PR, add a short note to docs/handoff/GEMINI_WEEK_2026_11_30_REPORT.md.
