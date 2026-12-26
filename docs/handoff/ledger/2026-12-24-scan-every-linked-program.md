# The build scans every program a manifest links

Date: 2026-12-24

## What happened

The image job's byte scan refused `iso_root/programs/maze` in merge group runs
51612273617 and 51612283467: `WRPKRU at vaddr=0x15749d5`, context
`4c 8d 35 [0f 01 ef] fe`. That is `lea r14, [rip - 0x110fef1]`: the three bytes are
part of a displacement, made by chance by where the linker put things. The scan is
right to refuse it (a jump into the middle of the instruction would run WRPKRU, and
the kernel's loader applies the same rule), so the scan is unchanged.

## Cause

Both builders already link a program again in another section order when the scan
hits (`SEX_LAYOUT_SEED`), but they scanned only the stage's `source_artifact`. The
`build_web` stage links six programs from one manifest; only `web` was scanned.
Solitaire, Chess, Maze, Chess 3D and Pinball are staged by `copy_file` and were never
scanned at build time.

## Change

- A `cargo_manifest` stage may name `also_scan`, the other programs its manifest
  links (space-separated). `tools/sexbuild` (`scan_targets`) and
  `scripts/sexos_build_trace.sh` (`layout_clean`) scan all of them and link again
  until all are clean.
- `build_web` names its five other programs.
- Test `a_stage_scans_every_program_its_manifest_links` (tools/sexbuild) fails when a
  program copied from a build directory into the image is scanned by no stage.

## Checks

`cargo test --locked --manifest-path tools/sexbuild/Cargo.toml` (28 pass; the new
test fails without the `also_scan` line), `bash -n scripts/sexos_build_trace.sh`,
script tests (1,753 pass). The image build itself runs in CI.
