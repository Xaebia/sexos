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

/// Maps SexOS Shell PS/2 set-1 scancodes (including grey movement keys from
/// `SDL_sexosvideo.c`) to [`KeyCode`].
pub const fn ps2_scancode_to_keycode(code: i32) -> Option<KeyCode> {
    Some(match code {
        0x01 => KeyCode::Escape,
        0x02 => KeyCode::Num1,
        0x03 => KeyCode::Num2,
        0x04 => KeyCode::Num3,
        0x05 => KeyCode::Num4,
        0x06 => KeyCode::Num5,
        0x07 => KeyCode::Num6,
        0x08 => KeyCode::Num7,
        0x09 => KeyCode::Num8,
        0x0A => KeyCode::Num9,
        0x0B => KeyCode::Num0,
        0x0E => KeyCode::Backspace,
        0x0F => KeyCode::Tab,
        0x10 => KeyCode::KeyQ,
        0x11 => KeyCode::KeyW,
        0x12 => KeyCode::KeyE,
        0x13 => KeyCode::KeyR,
        0x14 => KeyCode::KeyT,
        0x15 => KeyCode::KeyY,
        0x16 => KeyCode::KeyU,
        0x17 => KeyCode::KeyI,
        0x18 => KeyCode::KeyO,
        0x19 => KeyCode::KeyP,
        0x1C => KeyCode::Enter,
        0x1D => KeyCode::ControlLeft,
        0x1E => KeyCode::KeyA,
        0x1F => KeyCode::KeyS,
        0x20 => KeyCode::KeyD,
        0x21 => KeyCode::KeyF,
        0x22 => KeyCode::KeyG,
        0x23 => KeyCode::KeyH,
        0x24 => KeyCode::KeyJ,
        0x25 => KeyCode::KeyK,
        0x26 => KeyCode::KeyL,
        0x2A => KeyCode::ShiftLeft,
        0x2C => KeyCode::KeyZ,
        0x2D => KeyCode::KeyX,
        0x2E => KeyCode::KeyC,
        0x2F => KeyCode::KeyV,
        0x30 => KeyCode::KeyB,
        0x31 => KeyCode::KeyN,
        0x32 => KeyCode::KeyM,
        0x36 => KeyCode::ShiftRight,
        0x38 => KeyCode::AltLeft,
        0x39 => KeyCode::Space,
        0x48 => KeyCode::ArrowUp,
        0x4B => KeyCode::ArrowLeft,
        0x4D => KeyCode::ArrowRight,
        0x50 => KeyCode::ArrowDown,
        0x57 => KeyCode::F11,
        0x58 => KeyCode::F12,
        _ => return None,
    })
}

/// Maps SexOS pointer button indices (`0` left, `1` middle, `2` right) to [`MouseButtonId`].
pub const fn sdl_mouse_button(detail: i32) -> MouseButtonId {
    match detail {
        1 => MouseButtonId::Middle,
        2 => MouseButtonId::Right,
        0 => MouseButtonId::Left,
        other => MouseButtonId::Other(if other < 0 { 0 } else { other as u16 }),
    }
}

/// Decodes a [`SdlRawEvent`] into a [`PlatformInputEvent`] for [`crate::runtime::FpkitSession`].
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
                let dx = x - last_pointer[0];
                let dy = y - last_pointer[1];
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
