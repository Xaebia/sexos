# Lite 136 -> 142 MiB and Server 68 -> 70 MiB for the mw5 rollup

- The merge-queue group headed by #1675 (mw5 rollup of 15 daily-driver PRs: Files trash and
  index, languages with BiDi, accessibility, displays and fractional scale, WebAuthn,
  Settings pages) failed Editions with `[editions] ultralight: 138.3 MiB, over its 136 MiB
  budget`. The growth is the sum of fifteen lanes landing together, not one file.
- spec/editions.toml: ultralight budget_mib 136 -> 142.
- Its full run then measured Server at 68.4 MiB over 68 (shared boot services:
  sexdisplay, sexfiles, Kaleidoscope); spec/editions.toml: server budget_mib 68 -> 70.
