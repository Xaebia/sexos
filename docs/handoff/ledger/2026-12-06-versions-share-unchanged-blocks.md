# Versions keep only the blocks a save changed

A save that keeps the version it replaces (`versions::save`, after
`Fs::rename_keeping`) now calls `Fs::share_unchanged(new, kept)`: the new file and
the kept version share every block that is byte for byte the same at the same
place, in the same commit. Editing one paragraph of a 10 MiB document keeps a
version that costs a few blocks instead of 10 MiB. Restores benefit the same way.

- sexfs format 2 only; format 1 disks (the x17 until both slots carry format 2)
  share nothing and behave exactly as before.
- Log: `[files.version.saved] kind= kept= shared=<blocks> path=`.
- The 10% history cap still counts each version at its full size, so it is
  conservative with shared blocks (frees early, never late).
- Test: `cargo test -p sex-pdx --test versions`
  (`a_kept_version_shares_the_blocks_the_save_left_alone`: 64-block file, one
  block changed, 63 shared, version costs under 16 blocks, old content intact).
