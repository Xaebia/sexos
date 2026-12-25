# Satin: the CPU writes root tables and QMDs (2026-12-24)

- `Commands::dispatch*` now writes each dispatch's root table and QMD into its slots from the CPU
  when it is recorded; the push buffer carries only the launch, as in NVK. A small dispatch is
  about 10 push words instead of about 250.
- Why: on the x17 (v640) 2 of 114 small copies in the batch after a drive load did nothing,
  without a fault, so two of Qwen3's norms stayed zero and `zebra run` gave wrong text. It was the
  same two copies in 4 of 4 runs with inline slots and none in 4 of 4 runs with slots written by
  the CPU, the only difference between the two builds.
- How the inline way loses them is not known: 6840 copies sent that way in a stress test, on fresh
  slots, were all done. So other users of `dispatch::record` may still meet it.
- `dispatch::record` still sends both inline, for `bobbinrun`, which tests that path.
