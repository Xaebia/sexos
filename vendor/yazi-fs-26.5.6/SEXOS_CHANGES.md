# yazi-fs-26.5.6 for SexOS

std's Hermit target (SexOS programs) is treated like Unix: `#[cfg(unix)]` sites gain
`target_os = "hermit"` and `std::os::unix` paths go through `sexos_os_unix`
(`std::os::hermit` on Hermit). Every change is marked `SexOS`; other edits are listed below.
- No trash bin on Hermit: `trash` is not a dependency there and moving to trash answers Unsupported (as on Android).
- Metadata on Hermit: type plus rw-r--r-- / rwxr-xr-x without write when read-only (no
  mode bits, owners or inodes); `identical` compares canonical paths; casefold returns the
  path as written; no symbolic links (Unsupported, capability off); mode attributes are
  not applied.
