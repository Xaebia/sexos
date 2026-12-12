// SPDX-License-Identifier: GPL-3.0-only
//! Full screen for the player. Shell full screen for apps (`sex_pdx::fullscreen`)
//! is not on master yet: until it is, full screen fills the app window, and this
//! module is the one place that changes when it arrives.
use core::sync::atomic::{AtomicBool, Ordering};
use sex_app::Window;

static FILLING: AtomicBool = AtomicBool::new(false);

/// Whether the player fills the window.
pub fn active(_window: &Window) -> bool {
    FILLING.load(Ordering::Relaxed)
}

/// Enter or leave full screen. True when the request took effect (or was sent).
pub fn request(_window: &Window, enabled: bool) -> bool {
    FILLING.store(enabled, Ordering::Relaxed);
    true
}
