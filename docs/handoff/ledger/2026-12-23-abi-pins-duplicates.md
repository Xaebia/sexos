# ABI pin check ignores identical duplicate lines; pins sorted in the C locale

- On 2026-12-22/23 merge groups failed "Build and boot the image once" with `ABI inputs differ
  from spec/abi_inputs.sha256`, although every PR passed alone: the merged file held the same
  pin line twice (document.rs, clipboard_client.rs, ...). scripts/update_abi_hashes.sh sorted
  with the shell's locale, so a branch regenerated under another locale moved six unchanged
  lines; two such branches in one group merge into two copies of each.
- scripts/entrypoint_build.sh: the expected list drops identical duplicate lines before
  comparing (two different hashes for one file still fail). Both sides sort with LC_ALL=C.
- scripts/update_abi_hashes.sh: `LC_ALL=C sort -k2`, so every machine writes the same order.
- Checked: master's file still matches; the file plus a duplicated document.rs line compares
  equal to the file alone.
