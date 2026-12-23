//! SexOS: the terminal through sex-std (`sex_std::terminal`), on std's Hermit target.
//! Raw mode is the console relay's RAW | NO_ECHO | NO_SIGNALS (keys as typed, Ctrl+C a
//! byte); the size comes from the terminal that runs the program (Spindle or a window).

use crate::terminal::WindowSize;
use std::io;

pub(crate) fn is_raw_mode_enabled() -> bool {
    sex_std::terminal::mode() & sex_std::sex_pdx::console_relay::RAW != 0
}

pub(crate) fn window_size() -> io::Result<WindowSize> {
    let (columns, rows) = sex_std::terminal::size();
    // Cell pixels are not told to programs: 0 like a terminal that leaves them out.
    Ok(WindowSize { rows, columns, width: 0, height: 0 })
}

pub(crate) fn size() -> io::Result<(u16, u16)> {
    Ok(sex_std::terminal::size())
}

pub(crate) fn enable_raw_mode() -> io::Result<()> {
    if is_raw_mode_enabled() || sex_std::terminal::set_raw(true) {
        Ok(())
    } else {
        Err(io::Error::new(io::ErrorKind::Unsupported, "no terminal to put in raw mode"))
    }
}

pub(crate) fn disable_raw_mode() -> io::Result<()> {
    if !is_raw_mode_enabled() {
        return Ok(());
    }
    sex_std::terminal::set_raw(false);
    Ok(())
}

/// Spindle answers no keyboard enhancement query (no kitty protocol), so say no at once
/// instead of waiting two seconds for an answer.
#[cfg(feature = "events")]
pub fn supports_keyboard_enhancement() -> io::Result<bool> {
    Ok(false)
}

