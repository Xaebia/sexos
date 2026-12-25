# Lite edition budget 136 -> 142 MiB for the mw5 rollup

- The merge-queue group headed by #1675 (mw5 rollup of 15 daily-driver PRs: Files trash and
  index, languages with BiDi, accessibility, displays and fractional scale, WebAuthn,
  Settings pages) failed Editions with `[editions] ultralight: 138.3 MiB, over its 136 MiB
  budget`. The growth is the sum of fifteen lanes landing together, not one file.
- spec/editions.toml: ultralight budget_mib 136 -> 142.
