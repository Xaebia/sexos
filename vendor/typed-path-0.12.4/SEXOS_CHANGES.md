# typed-path 0.12.4 for SexOS

Native paths on std's Hermit target (SexOS programs, yazi): Hermit is treated like Unix
(`#[cfg(unix)]` sites gain `target_os = "hermit"`, marked `SexOS`), and the std
conversions use `std::os::hermit` on Hermit (upstream named `std::os::unix`, which
Hermit's std does not have).
