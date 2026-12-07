//! Daily-driver essentials for SexOS (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`,
//! pure integer arithmetic, zero external dependencies):
//!
//! - [`captive_portal`]: Captive-portal connectivity probe evaluation and strict
//!   login URL sanitization for sandboxed Kaleidoscope login tabs.
//! - [`nts_clock`]: Authenticated NTS-KE cookie pool and pure-integer NTPv4
//!   step/slew clock discipline with TLS validity floor protection.
//! - [`uvc_camera`]: Exclusive-ownership UVC webcam stream state machine with
//!   fail-closed hardware privacy-shutter and SilkBar LED indicator enforcement.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod captive_portal;
pub mod nts_clock;
pub mod uvc_camera;

pub use captive_portal::{
    sanitize_login_url, CaptivePortalDetector, PortalStats, PortalStatus, ProbeResponse,
    UrlSanitizeError, DEFAULT_PROBE_URL, MAX_LOGIN_URL_BYTES,
};
pub use nts_clock::{
    compute_adjustment, ClockAdjustment, DisciplineOutcome, NtsClockDiscipline, NtsCookie,
    NtsError, NtsPendingRequest, NtsSample, MAX_COOKIE_BYTES, MAX_NTS_COOKIES,
    MAX_PENDING_REQUESTS, MAX_SLEW_PPM, STEP_THRESHOLD_MS, TLS_VALIDITY_FLOOR_MS,
    TLS_VALIDITY_FLOOR_UNIX,
};
pub use uvc_camera::{
    UvcCameraShutterController, UvcError, UvcPixelFormat, UvcStreamConfig, UvcStreamState,
};
