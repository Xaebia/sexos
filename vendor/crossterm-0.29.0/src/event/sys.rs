#[cfg(all(any(unix, target_os = "hermit"), feature = "event-stream"))] // SexOS
pub(crate) use unix::waker::Waker;
#[cfg(all(windows, feature = "event-stream"))]
pub(crate) use windows::waker::Waker;

#[cfg(any(unix, target_os = "hermit"))] // SexOS
pub(crate) mod unix;
#[cfg(windows)]
pub(crate) mod windows;
