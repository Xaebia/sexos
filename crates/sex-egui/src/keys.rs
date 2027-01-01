// SPDX-License-Identifier: GPL-3.0-only
//! SexOS keys and pointer events as egui input events.
//!
//! Shell sends a key's PS/2 set 1 code (or Input's normalized code for the extended
//! keys), Shift, Ctrl, Alt, and Super as they were held, and what the person's keyboard
//! layout typed. It sends presses only (except modifiers tracked across press/release),
//! so each non-modifier press becomes a press and a release for egui.
use egui::{Event, Key, Modifiers, PointerButton, Pos2, Vec2};

pub const CODE_SUPER_LEFT: u8 = 0x5B;
pub const CODE_SUPER_RIGHT: u8 = 0x5C;

/// Pointer modifier bits matching `sex_pdx::app_pointer`.
pub const PTR_SHIFT: u8 = 1;
pub const PTR_CONTROL: u8 = 2;
pub const PTR_ALT: u8 = 4;

const KEY_LUT: [Option<Key>; 128] = {
    use Key::*;
    let mut lut: [Option<Key>; 128] = [None; 128];
    lut[0x01] = Some(Escape);
    lut[0x02] = Some(Num1);
    lut[0x03] = Some(Num2);
    lut[0x04] = Some(Num3);
    lut[0x05] = Some(Num4);
    lut[0x06] = Some(Num5);
    lut[0x07] = Some(Num6);
    lut[0x08] = Some(Num7);
    lut[0x09] = Some(Num8);
    lut[0x0A] = Some(Num9);
    lut[0x0B] = Some(Num0);
    lut[0x0C] = Some(Minus);
    lut[0x0D] = Some(Equals);
    lut[0x0E] = Some(Backspace);
    lut[0x0F] = Some(Tab);
    lut[0x10] = Some(Q);
    lut[0x11] = Some(W);
    lut[0x12] = Some(E);
    lut[0x13] = Some(R);
    lut[0x14] = Some(T);
    lut[0x15] = Some(Y);
    lut[0x16] = Some(U);
    lut[0x17] = Some(I);
    lut[0x18] = Some(O);
    lut[0x19] = Some(P);
    lut[0x1A] = Some(OpenBracket);
    lut[0x1B] = Some(CloseBracket);
    lut[0x1C] = Some(Enter);
    lut[0x1E] = Some(A);
    lut[0x1F] = Some(S);
    lut[0x20] = Some(D);
    lut[0x21] = Some(F);
    lut[0x22] = Some(G);
    lut[0x23] = Some(H);
    lut[0x24] = Some(J);
    lut[0x25] = Some(K);
    lut[0x26] = Some(L);
    lut[0x27] = Some(Semicolon);
    lut[0x28] = Some(Quote);
    lut[0x29] = Some(Backtick);
    lut[0x2B] = Some(Backslash);
    lut[0x2C] = Some(Z);
    lut[0x2D] = Some(X);
    lut[0x2E] = Some(C);
    lut[0x2F] = Some(V);
    lut[0x30] = Some(B);
    lut[0x31] = Some(N);
    lut[0x32] = Some(M);
    lut[0x33] = Some(Comma);
    lut[0x34] = Some(Period);
    lut[0x35] = Some(Slash);
    lut[0x39] = Some(Space);
    lut[0x3B] = Some(F1);
    lut[0x3C] = Some(F2);
    lut[0x3D] = Some(F3);
    lut[0x3E] = Some(F4);
    lut[0x3F] = Some(F5);
    lut[0x40] = Some(F6);
    lut[0x41] = Some(F7);
    lut[0x42] = Some(F8);
    lut[0x43] = Some(F9);
    lut[0x44] = Some(F10);
    lut[0x47] = Some(Home);
    lut[0x48] = Some(ArrowUp);
    lut[0x49] = Some(PageUp);
    lut[0x4B] = Some(ArrowLeft);
    lut[0x4D] = Some(ArrowRight);
    lut[0x4F] = Some(End);
    lut[0x50] = Some(ArrowDown);
    lut[0x51] = Some(PageDown);
    lut[0x52] = Some(Insert);
    lut[0x53] = Some(Delete);
    lut[0x57] = Some(F11);
    lut[0x58] = Some(F12);
    lut[0x66] = Some(Home);
    lut[0x67] = Some(ArrowUp);
    lut[0x68] = Some(PageUp);
    lut[0x69] = Some(ArrowLeft);
    lut[0x6A] = Some(ArrowRight);
    lut[0x6B] = Some(End);
    lut[0x6C] = Some(ArrowDown);
    lut[0x6D] = Some(PageDown);
    lut[0x6E] = Some(Insert);
    lut[0x6F] = Some(Delete);
    lut
};

/// The egui key for a SexOS key code, if egui names one.
#[inline]
pub fn key(code: u8) -> Option<Key> {
    KEY_LUT.get(code as usize).copied().flatten()
}

pub fn modifiers(shift: bool, control: bool) -> Modifiers {
    modifiers_with(shift, control, false, false)
}

/// Builds egui `Modifiers` accepting BOTH `Super` (Cmd) and `Ctrl` as `command`.
pub fn modifiers_with(shift: bool, control: bool, alt: bool, super_cmd: bool) -> Modifiers {
    Modifiers {
        alt,
        ctrl: control,
        shift,
        mac_cmd: super_cmd,
        command: control || super_cmd,
    }
}

/// Builds egui `Modifiers` from `app_pointer::Pointer.mods` (`SHIFT|CONTROL|ALT`) + held Super.
pub fn pointer_modifiers(mods_bits: u8, super_cmd: bool) -> Modifiers {
    modifiers_with(
        mods_bits & PTR_SHIFT != 0,
        mods_bits & PTR_CONTROL != 0,
        mods_bits & PTR_ALT != 0,
        super_cmd,
    )
}

/// Convenience wrapper matching the historical signature (`alt = false, super_cmd = false`).
pub fn key_events(code: u8, shift: bool, control: bool, typed: Option<char>, clipboard: &str, out: &mut Vec<Event>) {
    key_events_with(code, shift, control, false, false, typed, clipboard, out);
}

/// Converts a SexOS key press with full `Shift`, `Ctrl`, `Alt`, and `Super` modifiers into
/// egui events, emitting clipboard events for BOTH `Ctrl` and `Super`.
pub fn key_events_with(
    code: u8,
    shift: bool,
    control: bool,
    alt: bool,
    super_cmd: bool,
    typed: Option<char>,
    clipboard: &str,
    out: &mut Vec<Event>,
) {
    let m = modifiers_with(shift, control, alt, super_cmd);
    if out.last().map_or(true, |e| !matches!(e, Event::ModifiersChanged(x) if *x == m)) {
        out.push(Event::ModifiersChanged(m));
    }
    let k = key(code);
    if (control || super_cmd) && !alt {
        match k {
            Some(Key::C) => out.push(Event::Copy),
            Some(Key::X) => out.push(Event::Cut),
            Some(Key::V) => out.push(Event::Paste(clipboard.into())),
            _ => {}
        }
    }
    if let Some(k) = k {
        out.push(Event::Key { key: k, physical_key: Some(k), pressed: true, repeat: false, modifiers: m });
        out.push(Event::Key { key: k, physical_key: Some(k), pressed: false, repeat: false, modifiers: m });
    }
    if !control && !super_cmd && !alt {
        if let Some(c) = typed.filter(|c| !c.is_control()) {
            out.push(Event::Text(c.into()));
        }
    }
}

/// What a pointer event in the window's pixels is to egui, at `ppp` pixels per point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PointerKind { Move, Down(u8), Up(u8), Wheel(i8), Leave }

pub fn pointer_events(x: i16, y: i16, kind: PointerKind, ppp: f32, m: Modifiers, out: &mut Vec<Event>) {
    let inv_ppp = if ppp.is_finite() && ppp > 0.0 { 1.0 / ppp } else { 0.0 };
    let pos = Pos2::new(x as f32 * inv_ppp, y as f32 * inv_ppp);
    let button = |b: u8| match b {
        1 => PointerButton::Middle,
        2 => PointerButton::Secondary,
        _ => PointerButton::Primary,
    };
    match kind {
        PointerKind::Move => out.push(Event::PointerMoved(pos)),
        PointerKind::Down(b) => {
            out.push(Event::ModifiersChanged(m));
            out.push(Event::PointerMoved(pos));
            out.push(Event::PointerButton { pos, button: button(b), pressed: true, modifiers: m });
        }
        PointerKind::Up(b) => {
            out.push(Event::ModifiersChanged(m));
            out.push(Event::PointerButton { pos, button: button(b), pressed: false, modifiers: m });
        }
        PointerKind::Wheel(steps) => out.push(Event::MouseWheel {
            unit: egui::MouseWheelUnit::Line,
            delta: Vec2::new(0.0, steps as f32),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Unknown,
            modifiers: m,
        }),
        PointerKind::Leave => out.push(Event::PointerGone),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letters_digits_and_extended_keys_map() {
        assert_eq!(key(0x1E), Some(Key::A));
        assert_eq!(key(0x2C), Some(Key::Z));
        assert_eq!(key(0x0B), Some(Key::Num0));
        assert_eq!(key(0x4B), Some(Key::ArrowLeft));
        assert_eq!(key(0x69), Some(Key::ArrowLeft));
        assert_eq!(key(0x57), Some(Key::F11));
        assert_eq!(key(0x7E), None);
    }

    #[test]
    fn a_press_is_press_release_and_text() {
        let mut out = Vec::new();
        key_events(0x1E, true, false, Some('A'), "", &mut out);
        assert!(matches!(out[1], Event::Key { key: Key::A, pressed: true, .. }));
        assert!(matches!(out[2], Event::Key { key: Key::A, pressed: false, .. }));
        assert_eq!(out[3], Event::Text("A".into()));
    }

    #[test]
    fn ctrl_and_super_both_trigger_clipboard_and_suppress_text() {
        for (ctrl, sup) in [(true, false), (false, true)] {
            let mut out = Vec::new();
            key_events_with(0x2F, false, ctrl, false, sup, Some('v'), "hello", &mut out);
            assert!(out.contains(&Event::Paste("hello".into())));
            assert!(!out.iter().any(|e| matches!(e, Event::Text(_))));

            let mut out_c = Vec::new();
            key_events_with(0x2E, false, ctrl, false, sup, Some('c'), "", &mut out_c);
            assert!(out_c.contains(&Event::Copy));
        }
    }

    #[test]
    fn pointer_positions_are_points_and_carry_modifiers() {
        let mut out = Vec::new();
        let ctrl_mod = pointer_modifiers(PTR_CONTROL, false);
        pointer_events(200, 100, PointerKind::Down(0), 2.0, ctrl_mod, &mut out);
        assert_eq!(out[0], Event::ModifiersChanged(ctrl_mod));
        assert_eq!(out[1], Event::PointerMoved(Pos2::new(100.0, 50.0)));
        assert!(matches!(out[2], Event::PointerButton { button: PointerButton::Primary, pressed: true, modifiers, .. } if modifiers.ctrl));
    }
}
