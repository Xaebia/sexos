#[cfg(feature = "event-stream")]
#[cfg_attr(target_os = "hermit", path = "unix/waker/hermit.rs")] // SexOS: an eventfd
pub(crate) mod waker;

#[cfg(feature = "events")]
pub(crate) mod parse;
