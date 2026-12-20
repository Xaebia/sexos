#[cfg_attr(any(unix, target_os = "redox", target_os = "wasi"), path = "unix.rs")]
#[cfg_attr(windows, path = "windows.rs")]
// SexOS: std's Hermit target (no std::os::unix) gets plain std::fs versions.
#[cfg_attr(target_os = "hermit", path = "hermit.rs")]
#[cfg_attr(
    not(any(unix, target_os = "redox", target_os = "wasi", windows, target_os = "hermit")),
    path = "other.rs"
)]
mod platform;

pub use self::platform::*;
