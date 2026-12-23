# The whole tree, packed for a build on SexOS

2026-12-18, self-build lane.

New `scripts/selfbuild/stage_whole_tree.py`: every tracked file a build can read
(not docs/ except the one page a program compiles in, not CI or editor settings),
every outside package of Cargo.lock under `tree/packed/` (from `vendor_tree.py`), and
cargo settings that switch the network off and replace each outside source by its
folder. It writes tar files of a bounded size (5 files, 24 to 423 MB, 70,318 files,
14 s to pack) that `sexbuild unpack` each put under `/tree`. The compiler's libraries
stay in the small stage (`stage_program_tree.py`).

`sexbuild stages` gained `--sysroot DIR`: on a build machine it runs the cargo line
SexOS runs (`cargo build --offline --target <name>`, no `-Z` flag) against a staged
sysroot. With the staged tree as root, an empty cargo home and no network, that is a
rehearsal of the build on SexOS, before any boot.

Rehearsal here (4 cores, Cranelift backend, wild linker): 116 of 124 Rust stages
build from the stage alone, the first 114 in 1,010 s. The rehearsal found two holes
in the stage, both closed:

- a tracked link to a file (apps/web/src/games/three.cjs) is staged as the file's
  content, since the archive holds only files and folders;
- a git package that includes files by `include_str!(concat!("../../dir/", name))`
  from outside its own folder (soma-core's schemas) gets that folder from cargo's
  checkout (`vendor_tree.py`).

The 8 that do not build yet, and why:

- kernel: `extern "x86-interrupt"` handlers (agreed with the kernel thread: one
  shared assembly stub, its own PR).
- Files: its build script wants the scanned Moan plug-in, which a step of the image
  build that is not a cargo run makes first. `sexbuild stages` runs cargo steps only.
- git, pdf, spreadeagle, gestalt: `malloc`/`free` (zlib_rs) and `nearbyint(f)` (pxfm)
  in code LLVM drops as dead and Cranelift keeps; the runtime in the sysroot should
  answer those names.
- assuit (ring) and moan (FFmpeg): C code, which needs the C compiler and the C
  sysroot on SexOS.

Not yet done: the gate does not fetch these archives into SexOS and time
`sexbuild stages --root /tree` under KVM. That is the next step, and the number the
x17 `-j8` run will be compared with.

Later the same day: `sexbuild stages` copies each stage's program to the place the
image keeps it (`source_artifact` to `dest_artifact`, as the image build does), so a
later stage that reads the image's copy finds it. Files does: its build pins the Moan
plug-in by content. With that and the runtime answers
(2026-12-18-runtime-answers-malloc-nearbyint.md), 121 of 124 stages build.
