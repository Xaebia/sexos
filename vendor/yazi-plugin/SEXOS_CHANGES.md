# yazi-plugin-26.5.6 for SexOS

std's Hermit target (SexOS programs) is treated like Unix: `#[cfg(unix)]` sites gain
`target_os = "hermit"` and `std::os::unix` paths go through `sexos_os_unix`
(`std::os::hermit` on Hermit). Every change is marked `SexOS`; other edits are listed below.
- Kept as `vendor/yazi-plugin` (no version in the folder name): yazi's `plugin_preset!`
  reads `$CARGO_MANIFEST_DIR/../yazi-plugin/preset/*.lua` from its sibling crates, so the
  crates that use it (vendored next to it) find the Lua presets here.
- `src/utils/user.rs`: on Hermit uid/gid 1000, user name from $USER, no groups, host name from $HOSTNAME (no uzers).
