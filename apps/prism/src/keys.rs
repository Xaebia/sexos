// SPDX-License-Identifier: GPL-3.0-only
//! SexOS key codes (PC scan code set 1, as Shell delivers them) as the web names them:
//! the Windows virtual key pages read as `keyCode`, and the DOM `code` and `key` strings.

/// (virtual key, DOM code, DOM key when the key types nothing; "" = use the typed text).
pub fn names(code: u8) -> (i32, &'static str, &'static str) {
    const LETTERS: &[(u8, u8, &str)] = &[
        (0x10, b'Q', "KeyQ"), (0x11, b'W', "KeyW"), (0x12, b'E', "KeyE"), (0x13, b'R', "KeyR"), (0x14, b'T', "KeyT"),
        (0x15, b'Y', "KeyY"), (0x16, b'U', "KeyU"), (0x17, b'I', "KeyI"), (0x18, b'O', "KeyO"), (0x19, b'P', "KeyP"),
        (0x1e, b'A', "KeyA"), (0x1f, b'S', "KeyS"), (0x20, b'D', "KeyD"), (0x21, b'F', "KeyF"), (0x22, b'G', "KeyG"),
        (0x23, b'H', "KeyH"), (0x24, b'J', "KeyJ"), (0x25, b'K', "KeyK"), (0x26, b'L', "KeyL"),
        (0x2c, b'Z', "KeyZ"), (0x2d, b'X', "KeyX"), (0x2e, b'C', "KeyC"), (0x2f, b'V', "KeyV"), (0x30, b'B', "KeyB"),
        (0x31, b'N', "KeyN"), (0x32, b'M', "KeyM"),
        (0x02, b'1', "Digit1"), (0x03, b'2', "Digit2"), (0x04, b'3', "Digit3"), (0x05, b'4', "Digit4"), (0x06, b'5', "Digit5"),
        (0x07, b'6', "Digit6"), (0x08, b'7', "Digit7"), (0x09, b'8', "Digit8"), (0x0a, b'9', "Digit9"), (0x0b, b'0', "Digit0"),
    ];
    if let Some(&(_, vk, name)) = LETTERS.iter().find(|l| l.0 == code) {
        return (vk as i32, name, "");
    }
    match code {
        0x01 => (0x1b, "Escape", "Escape"),
        0x0c => (0xbd, "Minus", ""),
        0x0d => (0xbb, "Equal", ""),
        0x0e => (0x08, "Backspace", "Backspace"),
        0x0f => (0x09, "Tab", "Tab"),
        0x1a => (0xdb, "BracketLeft", ""),
        0x1b => (0xdd, "BracketRight", ""),
        0x1c => (0x0d, "Enter", "Enter"),
        0x1d => (0x11, "ControlLeft", "Control"),
        0x27 => (0xba, "Semicolon", ""),
        0x28 => (0xde, "Quote", ""),
        0x29 => (0xc0, "Backquote", ""),
        0x2a => (0x10, "ShiftLeft", "Shift"),
        0x2b => (0xdc, "Backslash", ""),
        0x33 => (0xbc, "Comma", ""),
        0x34 => (0xbe, "Period", ""),
        0x35 => (0xbf, "Slash", ""),
        0x36 => (0x10, "ShiftRight", "Shift"),
        0x37 => (0x6a, "NumpadMultiply", ""),
        0x38 => (0x12, "AltLeft", "Alt"),
        0x39 => (0x20, "Space", ""),
        0x3a => (0x14, "CapsLock", "CapsLock"),
        0x3b..=0x44 => {
            const F: [(&str, i32); 10] = [("F1", 0x70), ("F2", 0x71), ("F3", 0x72), ("F4", 0x73), ("F5", 0x74), ("F6", 0x75), ("F7", 0x76), ("F8", 0x77), ("F9", 0x78), ("F10", 0x79)];
            let (name, vk) = F[(code - 0x3b) as usize];
            (vk, name, name)
        }
        0x57 => (0x7a, "F11", "F11"),
        0x58 => (0x7b, "F12", "F12"),
        0x47 => (0x24, "Home", "Home"),
        0x48 => (0x26, "ArrowUp", "ArrowUp"),
        0x49 => (0x21, "PageUp", "PageUp"),
        0x4b => (0x25, "ArrowLeft", "ArrowLeft"),
        0x4d => (0x27, "ArrowRight", "ArrowRight"),
        0x4f => (0x23, "End", "End"),
        0x50 => (0x28, "ArrowDown", "ArrowDown"),
        0x51 => (0x22, "PageDown", "PageDown"),
        0x52 => (0x2d, "Insert", "Insert"),
        0x53 => (0x2e, "Delete", "Delete"),
        0x4a => (0x6d, "NumpadSubtract", ""),
        0x4e => (0x6b, "NumpadAdd", ""),
        0x61 => (0x11, "ControlRight", "Control"),
        _ => (0, "Unidentified", "Unidentified"),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn letters_and_named_keys() {
        assert_eq!(super::names(0x1e), (65, "KeyA", ""));
        assert_eq!(super::names(0x1c), (13, "Enter", "Enter"));
        assert_eq!(super::names(0x4b), (0x25, "ArrowLeft", "ArrowLeft"));
        assert_eq!(super::names(0x44), (0x79, "F10", "F10"));
    }
}
