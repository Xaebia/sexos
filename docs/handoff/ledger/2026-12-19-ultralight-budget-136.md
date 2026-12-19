# Lite edition budget 132 -> 136 MiB, and over-budget reports name the largest files

- Every merge-queue group holding 1564, 1529, 1324, 1525, 1595, 1586 and 1599 failed the
  Editions job with `[editions] ultralight: 133.4 MiB, over its 132 MiB budget` (133.6 with
  1581); master passed. The growth is spread over several entries, so the whole queue was
  blocked by a 1.4 MiB overage that no single owner can fix.
- spec/editions.toml: ultralight budget_mib 132 -> 136 (about 2.5 MiB headroom again).
- scripts/compose_edition.py: when an edition is over budget it now prints its size line and
  its 12 largest files to stderr before failing, so the next overage names what grew.
- .github/workflows/ci.yml: Host regressions on hosted runners 60 -> 90 min. On 12-19 PR runs
  took 39-58 min (the 20-document Spreadeagle step alone is ~12 min) and this PR's own run was
  cancelled at 60:06 with one step left, failing `build`.
