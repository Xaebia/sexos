// SPDX-License-Identifier: GPL-3.0-only
//! Shared `sex-sdl` wire constants, PS/2 set-1 scancode translation (matching
//! `crates/sex-sdl/c/SDL_sexosvideo.c`), and SDL event adapter for `sex-fpkit`.

use crate::input::{KeyCode, MouseButtonId};
use crate::runtime::PlatformInputEvent;

/// Event kinds shared between `crates/sex-sdl/src/lib.rs`, `c/sexos_shim.h`, and `sex-fpkit`.
pub const SEX_SDL_NONE: i32 = 0;
pub const SEX_SDL_KEY: i32 = 1;
pub const SEX_SDL_POINTER: i32 = 2;
pub const SEX_SDL_CLOSE: i32 = 3;
pub const SEX_SDL_RESIZE: i32 = 4;
pub const SEX_SDL_KEY_UP: i32 = 5;
pub const SEX_SDL_FULLSCREEN: i32 = 6;

/// Pointer detail codes (`SexSdlEvent::pointer`).
pub const SEX_SDL_PTR_MOVE: i32 = 1;
pub const SEX_SDL_PTR_DOWN: i32 = 2;
pub const SEX_SDL_PTR_UP: i32 = 3;
pub const SEX_SDL_PTR_WHEEL: i32 = 4;
pub const SEX_SDL_PTR_LEAVE: i32 = 5;

/// Key modifier bitfield carried in `SexSdlEvent::detail` for `SEX_SDL_KEY` / `SEX_SDL_KEY_UP`.
pub const SEX_SDL_MOD_ALT: i32 = 1 << 0;
pub const SEX_SDL_MOD_KEYPAD: i32 = 1 << 1;

/// Raw event struct matching `struct sex_sdl_event` in `crates/sex-sdl/c/sexos_shim.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SdlRawEvent {
    pub kind: i32,
    pub code: i32,
    pub shift: i32,
    pub control: i32,
    pub text: i32,
    pub x: i32,
    pub y: i32,
    pub buttons: i32,
    pub pointer: i32,
    pub detail: i32,
}

/// 90-byte O(1) PS/2 set-1 scancode lookup table (`Option<KeyCode>` is 1 byte via niche).
const PS2_SCANCODE_LUT: [Option<KeyCode>; 0x59] = {
    let mut lut = [None; 0x59];
    lut[0x01] = Some(KeyCode::Escape);
    lut[0x02] = Some(KeyCode::Num1);
    lut[0x03] = Some(KeyCode::Num2);
    lut[0x04] = Some(KeyCode::Num3);
    lut[0x05] = Some(KeyCode::Num4);
    lut[0x06] = Some(KeyCode::Num5);
    lut[0x07] = Some(KeyCode::Num6);
    lut[0x08] = Some(KeyCode::Num7);
    lut[0x09] = Some(KeyCode::Num8);
    lut[0x0A] = Some(KeyCode::Num9);
    lut[0x0B] = Some(KeyCode::Num0);
    lut[0x0E] = Some(KeyCode::Backspace);
    lut[0x0F] = Some(KeyCode::Tab);
    lut[0x10] = Some(KeyCode::KeyQ);
    lut[0x11] = Some(KeyCode::KeyW);
    lut[0x12] = Some(KeyCode::KeyE);
    lut[0x13] = Some(KeyCode::KeyR);
    lut[0x14] = Some(KeyCode::KeyT);
    lut[0x15] = Some(KeyCode::KeyY);
    lut[0x16] = Some(KeyCode::KeyU);
    lut[0x17] = Some(KeyCode::KeyI);
    lut[0x18] = Some(KeyCode::KeyO);
    lut[0x19] = Some(KeyCode::KeyP);
    lut[0x1C] = Some(KeyCode::Enter);
    lut[0x1D] = Some(KeyCode::ControlLeft);
    lut[0x1E] = Some(KeyCode::KeyA);
    lut[0x1F] = Some(KeyCode::KeyS);
    lut[0x20] = Some(KeyCode::KeyD);
    lut[0x21] = Some(KeyCode::KeyF);
    lut[0x22] = Some(KeyCode::KeyG);
    lut[0x23] = Some(KeyCode::KeyH);
    lut[0x24] = Some(KeyCode::KeyJ);
    lut[0x25] = Some(KeyCode::KeyK);
    lut[0x26] = Some(KeyCode::KeyL);
    lut[0x2A] = Some(KeyCode::ShiftLeft);
    lut[0x2C] = Some(KeyCode::KeyZ);
    lut[0x2D] = Some(KeyCode::KeyX);
    lut[0x2E] = Some(KeyCode::KeyC);
    lut[0x2F] = Some(KeyCode::KeyV);
    lut[0x30] = Some(KeyCode::KeyB);
    lut[0x31] = Some(KeyCode::KeyN);
    lut[0x32] = Some(KeyCode::KeyM);
    lut[0x36] = Some(KeyCode::ShiftRight);
    lut[0x38] = Some(KeyCode::AltLeft);
    lut[0x39] = Some(KeyCode::Space);
    lut[0x48] = Some(KeyCode::ArrowUp);
    lut[0x4B] = Some(KeyCode::ArrowLeft);
    lut[0x4D] = Some(KeyCode::ArrowRight);
    lut[0x50] = Some(KeyCode::ArrowDown);
    lut[0x57] = Some(KeyCode::F11);
    lut[0x58] = Some(KeyCode::F12);
    lut
};

/// Maps SexOS Shell PS/2 set-1 scancodes (including grey movement keys from
/// `SDL_sexosvideo.c`) to [`KeyCode`] in O(1) via a 90-byte lookup table.
#[inline]
pub const fn ps2_scancode_to_keycode(code: i32) -> Option<KeyCode> {
    if code >= 0 && (code as usize) < PS2_SCANCODE_LUT.len() {
        PS2_SCANCODE_LUT[code as usize]
    } else {
        None
    }
}

/// Maps SexOS pointer button indices (`0` left, `1` middle, `2` right) to [`MouseButtonId`].
#[inline]
pub const fn sdl_mouse_button(detail: i32) -> MouseButtonId {
    match detail {
        1 => MouseButtonId::Middle,
        2 => MouseButtonId::Right,
        0 => MouseButtonId::Left,
        other => MouseButtonId::Other(if other < 0 {
            0
        } else if other > u16::MAX as i32 {
            u16::MAX
        } else {
            other as u16
        }),
    }
}

/// Decodes a [`SdlRawEvent`] into a [`PlatformInputEvent`] for [`crate::runtime::FpkitSession`].
#[inline]
pub fn decode_sdl_event(ev: &SdlRawEvent, last_pointer: &mut [f32; 2]) -> Option<PlatformInputEvent> {
    match ev.kind {
        SEX_SDL_KEY | SEX_SDL_KEY_UP => {
            let key = ps2_scancode_to_keycode(ev.code)?;
            Some(PlatformInputEvent::Key {
                key,
                pressed: ev.kind == SEX_SDL_KEY,
                ctrl: ev.control != 0,
                shift: ev.shift != 0,
                alt: (ev.detail & SEX_SDL_MOD_ALT) != 0,
            })
        }
        SEX_SDL_POINTER => match ev.pointer {
            SEX_SDL_PTR_MOVE => {
                let (x, y) = (ev.x as f32, ev.y as f32);
                let prev_x = if last_pointer[0].is_finite() { last_pointer[0] } else { x };
                let prev_y = if last_pointer[1].is_finite() { last_pointer[1] } else { y };
                let dx = x - prev_x;
                let dy = y - prev_y;
                *last_pointer = [x, y];
                Some(PlatformInputEvent::MouseMotion { x, y, dx, dy })
            }
            SEX_SDL_PTR_DOWN | SEX_SDL_PTR_UP => {
                *last_pointer = [ev.x as f32, ev.y as f32];
                Some(PlatformInputEvent::MouseButton {
                    button: sdl_mouse_button(ev.detail),
                    pressed: ev.pointer == SEX_SDL_PTR_DOWN,
                })
            }
            SEX_SDL_PTR_WHEEL => Some(PlatformInputEvent::MouseWheel {
                dy: ev.detail as f32,
            }),
            _ => None,
        },
        SEX_SDL_CLOSE => Some(PlatformInputEvent::Close),
        SEX_SDL_RESIZE => {
            if ev.x > 0 && ev.y > 0 {
                Some(PlatformInputEvent::Resize {
                    width: ev.x as u32,
                    height: ev.y as u32,
                })
            } else {
                None
            }
        }
        SEX_SDL_FULLSCREEN => Some(PlatformInputEvent::FullscreenChanged(ev.detail != 0)),
        _ => None,
    }
}
