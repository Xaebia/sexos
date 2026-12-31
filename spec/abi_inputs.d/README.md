# ABI input hash shards

Each `*.sha256` file pins exactly one ABI input listed in `ABI_INPUTS` inside
`scripts/entrypoint_build.sh` (and mirrored in `tools/sexbuild/src/driver.rs`).

## Naming & format

- Filename: `<path with "/" replaced by "__">.sha256`
  (for example `crates__sex-pdx__src__lib.rs.sha256`).
- Contents: exactly one standard `sha256sum` line:
  `<64 lowercase hex chars><two spaces><repo-relative path>\n`.

Splitting pins into one file per input eliminates merge-queue conflicts when
parallel branches change different ABI files (GitHub merge queues ignore
`.gitattributes` merge drivers).

## Updating & verifying

- Regenerate shards after a deliberate ABI change:
  `bash scripts/update_abi_hashes.sh`
  (recomputes every pin in `ABI_INPUTS` and prunes stale `*.sha256` shards).
- Loaders MUST glob only `*.sha256` so this README is never parsed as a pin.
