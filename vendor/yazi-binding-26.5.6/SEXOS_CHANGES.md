# yazi-binding-26.5.6 for SexOS

std's Hermit target (SexOS programs) is treated like Unix: `#[cfg(unix)]` sites gain
`target_os = "hermit"` and `std::os::unix` paths go through `sexos_os_unix`
(`std::os::hermit` on Hermit). Every change is marked `SexOS`; other edits are listed below.
- `process/command.rs`: no per-child memory limit on Hermit (no setrlimit).
