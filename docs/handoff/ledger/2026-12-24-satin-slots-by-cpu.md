# Satin: the CPU writes root tables and QMDs (2026-12-24)

- `Commands::dispatch*` now writes each dispatch's root table and QMD into its slots from the CPU
  when it is recorded; the push buffer carries only the launch, as in NVK. A small dispatch is
  about 10 push words instead of about 250.
- Why: on the x17 (v640) 2 of 114 small copies in one batch did nothing, without a fault, so two
  of Qwen3's norms stayed zero and `zebra run` gave wrong text. Both were the first dispatch whose
  slots lay in a 64 KiB stretch the inline copies had not touched yet. That the launch overtook the
  inline copy there is the likely cause, not a proven one.
- `dispatch::record` still sends both inline, for `bobbinrun`, which tests that path.
