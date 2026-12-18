// SPDX-License-Identifier: GPL-3.0-only
//! USB & Bluetooth HIDAPI game controller decoder, SDL2 GameControllerDB mapping,
//! and hotplug device registry for `crates/sex-sdl`.
//!
//! Supports Sony DualSense (`054C:0CE6` / `054C:0DF2`), DualShock 4 (`054C:05C4` /
//! `054C:09CC`), Microsoft Xbox 360 & Xbox One / Series (`045E:*`), Nintendo Switch
//! Pro (`057E:2009`), and generic HID gamepads over both USB and Bluetooth, plus
//! standard SDL2 GameController mapping strings (`SDL_GameControllerAddMapping`).
use core::ffi::{c_char, CStr};
use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;

pub const BUS_USB: u16 = 0x03;
pub const BUS_BLUETOOTH: u16 = 0x05;

pub const MAX_CONTROLLERS: usize = 8;
pub const NUM_STANDARD_AXES: usize = 6;
pub const NUM_STANDARD_BUTTONS: usize = 21;

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControllerType {
    Unknown = 0,
    Xbox360 = 1,
    XboxOne = 2,
    Ps3 = 3,
    Ps4 = 4,
    SwitchPro = 5,
    Virtual = 6,
    Ps5 = 7,
}

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ControllerAxis {
    Invalid = -1,
    LeftX = 0,
    LeftY = 1,
    RightX = 2,
    RightY = 3,
    TriggerLeft = 4,
    TriggerRight = 5,
}

impl ControllerAxis {
    pub fn from_name(name: &str) -> Self {
        match name {
            "leftx" => Self::LeftX,
            "lefty" => Self::LeftY,
            "rightx" => Self::RightX,
            "righty" => Self::RightY,
            "lefttrigger" => Self::TriggerLeft,
            "righttrigger" => Self::TriggerRight,
            _ => Self::Invalid,
        }
    }

    pub fn as_str(self) -> Option<&'static str> {
        match self {
            Self::LeftX => Some("leftx"),
            Self::LeftY => Some("lefty"),
            Self::RightX => Some("rightx"),
            Self::RightY => Some("righty"),
            Self::TriggerLeft => Some("lefttrigger"),
            Self::TriggerRight => Some("righttrigger"),
            Self::Invalid => None,
        }
    }
}

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ControllerButton {
    Invalid = -1,
    A = 0,
    B = 1,
    X = 2,
    Y = 3,
    Back = 4,
    Guide = 5,
    Start = 6,
    LeftStick = 7,
    RightStick = 8,
    LeftShoulder = 9,
    RightShoulder = 10,
    DPadUp = 11,
    DPadDown = 12,
    DPadLeft = 13,
    DPadRight = 14,
    Misc1 = 15,
    Paddle1 = 16,
    Paddle2 = 17,
    Paddle3 = 18,
    Paddle4 = 19,
    Touchpad = 20,
}

impl ControllerButton {
    pub fn from_name(name: &str) -> Self {
        match name {
            "a" => Self::A,
            "b" => Self::B,
            "x" => Self::X,
            "y" => Self::Y,
            "back" => Self::Back,
            "guide" => Self::Guide,
            "start" => Self::Start,
            "leftstick" => Self::LeftStick,
            "rightstick" => Self::RightStick,
            "leftshoulder" => Self::LeftShoulder,
            "rightshoulder" => Self::RightShoulder,
            "dpup" => Self::DPadUp,
            "dpdown" => Self::DPadDown,
            "dpleft" => Self::DPadLeft,
            "dpright" => Self::DPadRight,
            "misc1" => Self::Misc1,
            "paddle1" => Self::Paddle1,
            "paddle2" => Self::Paddle2,
            "paddle3" => Self::Paddle3,
            "paddle4" => Self::Paddle4,
            "touchpad" => Self::Touchpad,
            _ => Self::Invalid,
        }
    }

    pub fn as_str(self) -> Option<&'static str> {
        match self {
            Self::A => Some("a"),
            Self::B => Some("b"),
            Self::X => Some("x"),
            Self::Y => Some("y"),
            Self::Back => Some("back"),
            Self::Guide => Some("guide"),
            Self::Start => Some("start"),
            Self::LeftStick => Some("leftstick"),
            Self::RightStick => Some("rightstick"),
            Self::LeftShoulder => Some("leftshoulder"),
            Self::RightShoulder => Some("rightshoulder"),
            Self::DPadUp => Some("dpup"),
            Self::DPadDown => Some("dpdown"),
            Self::DPadLeft => Some("dpleft"),
            Self::DPadRight => Some("dpright"),
            Self::Misc1 => Some("misc1"),
            Self::Paddle1 => Some("paddle1"),
            Self::Paddle2 => Some("paddle2"),
            Self::Paddle3 => Some("paddle3"),
            Self::Paddle4 => Some("paddle4"),
            Self::Touchpad => Some("touchpad"),
            Self::Invalid => None,
        }
    }
}

/// SDL2 `SDL_JoystickGUID` (16 bytes, little-endian USB/BT HIDAPI encoding).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ControllerGuid(pub [u8; 16]);

impl ControllerGuid {
    pub fn from_hid(bus: u16, vendor: u16, product: u16, version: u16) -> Self {
        let mut g = [0u8; 16];
        g[0..2].copy_from_slice(&bus.to_le_bytes());
        g[4..6].copy_from_slice(&vendor.to_le_bytes());
        g[8..10].copy_from_slice(&product.to_le_bytes());
        g[12..14].copy_from_slice(&version.to_le_bytes());
        // Mark as SDL HIDAPI driver signature.
        g[14] = b'h';
        g[15] = 0;
        Self(g)
    }

    pub fn to_hex(&self) -> String {
        let mut s = String::with_capacity(32);
        for b in self.0 {
            use core::fmt::Write;
            let _ = write!(s, "{b:02x}");
        }
        s
    }

    pub fn from_hex(hex: &str) -> Option<Self> {
        let hex = hex.trim();
        if hex.len() != 32 {
            return None;
        }
        let mut out = [0u8; 16];
        for i in 0..16 {
            out[i] = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok()?;
        }
        Some(Self(out))
    }

    pub fn bus(&self) -> u16 {
        u16::from_le_bytes([self.0[0], self.0[1]])
    }
    pub fn vendor(&self) -> u16 {
        u16::from_le_bytes([self.0[4], self.0[5]])
    }
    pub fn product(&self) -> u16 {
        u16::from_le_bytes([self.0[8], self.0[9]])
    }
    pub fn version(&self) -> u16 {
        u16::from_le_bytes([self.0[12], self.0[13]])
    }
}

pub fn identify_controller(vendor: u16, product: u16) -> (ControllerType, &'static str) {
    match (vendor, product) {
        (0x054C, 0x0CE6) => (ControllerType::Ps5, "DualSense Wireless Controller"),
        (0x054C, 0x0DF2) => (ControllerType::Ps5, "DualSense Edge Wireless Controller"),
        (0x054C, 0x05C4 | 0x09CC | 0x0BA0) => {
            (ControllerType::Ps4, "PS4 Wireless Controller")
        }
        (0x054C, 0x0268) => (ControllerType::Ps3, "PS3 Controller"),
        (0x045E, 0x028E | 0x028F | 0x0719) => (ControllerType::Xbox360, "Xbox 360 Controller"),
        (0x045E, 0x02D1 | 0x02DD | 0x02E0 | 0x02EA | 0x0B00 | 0x0B12 | 0x0B13) => {
            (ControllerType::XboxOne, "Xbox Wireless Controller")
        }
        (0x057E, 0x2009) => (ControllerType::SwitchPro, "Nintendo Switch Pro Controller"),
        _ => (ControllerType::Unknown, "HID Gamepad"),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindingSource {
    None,
    Button(u8),
    Axis(u8, bool), // (raw_axis_idx, inverted)
    Hat(u8, u8),    // (hat_idx, hat_mask)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ControllerMapping {
    pub guid: String,
    pub name: String,
    pub buttons: [BindingSource; NUM_STANDARD_BUTTONS],
    pub axes: [BindingSource; NUM_STANDARD_AXES],
}

impl ControllerMapping {
    pub fn identity(guid: &str, name: &str) -> Self {
        let mut buttons = [BindingSource::None; NUM_STANDARD_BUTTONS];
        for (i, slot) in buttons.iter_mut().enumerate() {
            *slot = BindingSource::Button(i as u8);
        }
        let mut axes = [BindingSource::None; NUM_STANDARD_AXES];
        for (i, slot) in axes.iter_mut().enumerate() {
            *slot = BindingSource::Axis(i as u8, false);
        }
        Self {
            guid: guid.to_string(),
            name: name.to_string(),
            buttons,
            axes,
        }
    }

    pub fn parse(mapping_str: &str) -> Option<Self> {
        let mut parts = mapping_str.split(',');
        let guid = parts.next()?.trim();
        let name = parts.next()?.trim();
        if guid.is_empty() || name.is_empty() {
            return None;
        }
        let mut buttons = [BindingSource::None; NUM_STANDARD_BUTTONS];
        let mut axes = [BindingSource::None; NUM_STANDARD_AXES];

        for item in parts {
            let item = item.trim();
            if item.is_empty() {
                continue;
            }
            let (lhs, rhs) = item.split_once(':')?;
            let lhs = lhs.trim();
            let rhs = rhs.trim();
            if lhs == "platform" {
                continue;
            }
            let src = parse_binding_source(rhs)?;
            let btn = ControllerButton::from_name(lhs);
            if btn != ControllerButton::Invalid {
                buttons[btn as usize] = src;
                continue;
            }
            let ax = ControllerAxis::from_name(lhs);
            if ax != ControllerAxis::Invalid {
                axes[ax as usize] = src;
            }
        }
        Some(Self {
            guid: guid.to_string(),
            name: name.to_string(),
            buttons,
            axes,
        })
    }

    pub fn to_mapping_string(&self) -> String {
        let mut parts = vec![self.guid.clone(), self.name.clone()];
        for (idx, src) in self.buttons.iter().enumerate() {
            let btn: ControllerButton = unsafe { core::mem::transmute(idx as i32) };
            if let Some(name) = btn.as_str() {
                if let Some(s) = format_binding_source(*src) {
                    parts.push(format!("{name}:{s}"));
                }
            }
        }
        for (idx, src) in self.axes.iter().enumerate() {
            let ax: ControllerAxis = unsafe { core::mem::transmute(idx as i32) };
            if let Some(name) = ax.as_str() {
                if let Some(s) = format_binding_source(*src) {
                    parts.push(format!("{name}:{s}"));
                }
            }
        }
        parts.push("platform:SexOS".to_string());
        parts.join(",")
    }
}

fn parse_binding_source(s: &str) -> Option<BindingSource> {
    let inv = s.ends_with('~');
    let core = s.trim_end_matches('~').trim_start_matches(['+', '-']);
    if let Some(rest) = core.strip_prefix('b') {
        Some(BindingSource::Button(rest.parse().ok()?))
    } else if let Some(rest) = core.strip_prefix('a') {
        Some(BindingSource::Axis(rest.parse().ok()?, inv))
    } else if let Some(rest) = core.strip_prefix('h') {
        let (h, m) = rest.split_once('.')?;
        Some(BindingSource::Hat(h.parse().ok()?, m.parse().ok()?))
    } else {
        None
    }
}

fn format_binding_source(src: BindingSource) -> Option<String> {
    match src {
        BindingSource::None => None,
        BindingSource::Button(b) => Some(format!("b{b}")),
        BindingSource::Axis(a, true) => Some(format!("a{a}~")),
        BindingSource::Axis(a, false) => Some(format!("a{a}")),
        BindingSource::Hat(h, m) => Some(format!("h{h}.{m}")),
    }
}

/// Normalized raw HID state decoded from any USB or Bluetooth controller report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodedGamepadState {
    pub axes: [i16; NUM_STANDARD_AXES],
    pub buttons: [u8; NUM_STANDARD_BUTTONS],
    pub hat: u8,
}

impl Default for DecodedGamepadState {
    fn default() -> Self {
        Self {
            axes: [0; NUM_STANDARD_AXES],
            buttons: [0; NUM_STANDARD_BUTTONS],
            hat: 0,
        }
    }
}

#[inline]
fn u8_to_i16_axis(v: u8) -> i16 {
    ((v as i32 - 128) * 257).clamp(i16::MIN as i32, i16::MAX as i32) as i16
}

#[inline]
fn u8_to_trigger(v: u8) -> i16 {
    ((v as i32 * 32767) / 255) as i16
}

#[inline]
fn hat_from_nibble(nibble: u8) -> (u8, [bool; 4]) {
    // HID hat 0..=7 clockwise from N, >=8 is centered.
    match nibble & 0x0F {
        0 => (0x01, [true, false, false, false]),  // N
        1 => (0x03, [true, false, false, true]),   // NE
        2 => (0x02, [false, false, false, true]),  // E
        3 => (0x06, [false, true, false, true]),   // SE
        4 => (0x04, [false, true, false, false]),  // S
        5 => (0x0C, [false, true, true, false]),   // SW
        6 => (0x08, [false, false, true, false]),  // W
        7 => (0x09, [true, false, true, false]),   // NW
        _ => (0x00, [false, false, false, false]), // Center
    }
}

fn decode_sony_common(
    sticks: [u8; 4],
    l2: u8,
    r2: u8,
    btn0: u8,
    btn1: u8,
    btn2: u8,
) -> DecodedGamepadState {
    let mut s = DecodedGamepadState::default();
    s.axes[ControllerAxis::LeftX as usize] = u8_to_i16_axis(sticks[0]);
    s.axes[ControllerAxis::LeftY as usize] = u8_to_i16_axis(sticks[1]);
    s.axes[ControllerAxis::RightX as usize] = u8_to_i16_axis(sticks[2]);
    s.axes[ControllerAxis::RightY as usize] = u8_to_i16_axis(sticks[3]);
    s.axes[ControllerAxis::TriggerLeft as usize] = u8_to_trigger(l2);
    s.axes[ControllerAxis::TriggerRight as usize] = u8_to_trigger(r2);

    let (hat, [up, down, left, right]) = hat_from_nibble(btn0 & 0x0F);
    s.hat = hat;
    s.buttons[ControllerButton::DPadUp as usize] = up as u8;
    s.buttons[ControllerButton::DPadDown as usize] = down as u8;
    s.buttons[ControllerButton::DPadLeft as usize] = left as u8;
    s.buttons[ControllerButton::DPadRight as usize] = right as u8;

    // Sony layout: bit4=Square(X), bit5=Cross(A), bit6=Circle(B), bit7=Triangle(Y)
    s.buttons[ControllerButton::X as usize] = ((btn0 & 0x10) != 0) as u8;
    s.buttons[ControllerButton::A as usize] = ((btn0 & 0x20) != 0) as u8;
    s.buttons[ControllerButton::B as usize] = ((btn0 & 0x40) != 0) as u8;
    s.buttons[ControllerButton::Y as usize] = ((btn0 & 0x80) != 0) as u8;

    s.buttons[ControllerButton::LeftShoulder as usize] = ((btn1 & 0x01) != 0) as u8;
    s.buttons[ControllerButton::RightShoulder as usize] = ((btn1 & 0x02) != 0) as u8;
    s.buttons[ControllerButton::Back as usize] = ((btn1 & 0x10) != 0) as u8;
    s.buttons[ControllerButton::Start as usize] = ((btn1 & 0x20) != 0) as u8;
    s.buttons[ControllerButton::LeftStick as usize] = ((btn1 & 0x40) != 0) as u8;
    s.buttons[ControllerButton::RightStick as usize] = ((btn1 & 0x80) != 0) as u8;

    s.buttons[ControllerButton::Guide as usize] = ((btn2 & 0x01) != 0) as u8;
    s.buttons[ControllerButton::Touchpad as usize] = ((btn2 & 0x02) != 0) as u8;
    s.buttons[ControllerButton::Misc1 as usize] = ((btn2 & 0x04) != 0) as u8;
    s
}

pub fn decode_hid_report(
    kind: ControllerType,
    bus: u16,
    report: &[u8],
) -> Option<DecodedGamepadState> {
    match kind {
        ControllerType::Ps5 => {
            if bus == BUS_BLUETOOTH && report.first() == Some(&0x31) && report.len() >= 12 {
                // BT report 0x31: payload starts at offset 2
                Some(decode_sony_common(
                    [report[2], report[3], report[4], report[5]],
                    report[6],
                    report[7],
                    report[9],
                    report[10],
                    report[11],
                ))
            } else if report.first() == Some(&0x01) && report.len() >= 11 {
                // USB report 0x01
                Some(decode_sony_common(
                    [report[1], report[2], report[3], report[4]],
                    report[5],
                    report[6],
                    report[8],
                    report[9],
                    report[10],
                ))
            } else {
                None
            }
        }
        ControllerType::Ps4 => {
            if bus == BUS_BLUETOOTH && report.first() == Some(&0x11) && report.len() >= 12 {
                Some(decode_sony_common(
                    [report[3], report[4], report[5], report[6]],
                    report[10],
                    report[11],
                    report[7],
                    report[8],
                    report[9],
                ))
            } else if report.first() == Some(&0x01) && report.len() >= 10 {
                Some(decode_sony_common(
                    [report[1], report[2], report[3], report[4]],
                    report[8],
                    report[9],
                    report[5],
                    report[6],
                    report[7],
                ))
            } else {
                None
            }
        }
        ControllerType::Xbox360 => {
            if report.len() < 14 || report[0] != 0x00 || report[1] != 0x14 {
                return None;
            }
            let mut s = DecodedGamepadState::default();
            let b0 = report[2];
            let b1 = report[3];
            let up = (b0 & 0x01) != 0;
            let down = (b0 & 0x02) != 0;
            let left = (b0 & 0x04) != 0;
            let right = (b0 & 0x08) != 0;
            s.hat = (up as u8) | ((right as u8) << 1) | ((down as u8) << 2) | ((left as u8) << 3);
            s.buttons[ControllerButton::DPadUp as usize] = up as u8;
            s.buttons[ControllerButton::DPadDown as usize] = down as u8;
            s.buttons[ControllerButton::DPadLeft as usize] = left as u8;
            s.buttons[ControllerButton::DPadRight as usize] = right as u8;
            s.buttons[ControllerButton::Start as usize] = ((b0 & 0x10) != 0) as u8;
            s.buttons[ControllerButton::Back as usize] = ((b0 & 0x20) != 0) as u8;
            s.buttons[ControllerButton::LeftStick as usize] = ((b0 & 0x40) != 0) as u8;
            s.buttons[ControllerButton::RightStick as usize] = ((b0 & 0x80) != 0) as u8;
            s.buttons[ControllerButton::LeftShoulder as usize] = ((b1 & 0x01) != 0) as u8;
            s.buttons[ControllerButton::RightShoulder as usize] = ((b1 & 0x02) != 0) as u8;
            s.buttons[ControllerButton::Guide as usize] = ((b1 & 0x04) != 0) as u8;
            s.buttons[ControllerButton::A as usize] = ((b1 & 0x10) != 0) as u8;
            s.buttons[ControllerButton::B as usize] = ((b1 & 0x20) != 0) as u8;
            s.buttons[ControllerButton::X as usize] = ((b1 & 0x40) != 0) as u8;
            s.buttons[ControllerButton::Y as usize] = ((b1 & 0x80) != 0) as u8;

            s.axes[ControllerAxis::TriggerLeft as usize] = u8_to_trigger(report[4]);
            s.axes[ControllerAxis::TriggerRight as usize] = u8_to_trigger(report[5]);
            s.axes[ControllerAxis::LeftX as usize] = i16::from_le_bytes([report[6], report[7]]);
            s.axes[ControllerAxis::LeftY as usize] =
                i16::from_le_bytes([report[8], report[9]]).saturating_neg();
            s.axes[ControllerAxis::RightX as usize] = i16::from_le_bytes([report[10], report[11]]);
            s.axes[ControllerAxis::RightY as usize] =
                i16::from_le_bytes([report[12], report[13]]).saturating_neg();
            Some(s)
        }
        ControllerType::XboxOne => {
            // GIP input report 0x20 (USB) or Bluetooth HID 0x01
            if report.first() == Some(&0x20) && report.len() >= 18 {
                let mut s = DecodedGamepadState::default();
                let b0 = report[4];
                let b1 = report[5];
                s.buttons[ControllerButton::Start as usize] = ((b0 & 0x04) != 0) as u8;
                s.buttons[ControllerButton::Back as usize] = ((b0 & 0x08) != 0) as u8;
                s.buttons[ControllerButton::A as usize] = ((b0 & 0x10) != 0) as u8;
                s.buttons[ControllerButton::B as usize] = ((b0 & 0x20) != 0) as u8;
                s.buttons[ControllerButton::X as usize] = ((b0 & 0x40) != 0) as u8;
                s.buttons[ControllerButton::Y as usize] = ((b0 & 0x80) != 0) as u8;
                let up = (b1 & 0x01) != 0;
                let down = (b1 & 0x02) != 0;
                let left = (b1 & 0x04) != 0;
                let right = (b1 & 0x08) != 0;
                s.hat =
                    (up as u8) | ((right as u8) << 1) | ((down as u8) << 2) | ((left as u8) << 3);
                s.buttons[ControllerButton::DPadUp as usize] = up as u8;
                s.buttons[ControllerButton::DPadDown as usize] = down as u8;
                s.buttons[ControllerButton::DPadLeft as usize] = left as u8;
                s.buttons[ControllerButton::DPadRight as usize] = right as u8;
                s.buttons[ControllerButton::LeftShoulder as usize] = ((b1 & 0x10) != 0) as u8;
                s.buttons[ControllerButton::RightShoulder as usize] = ((b1 & 0x20) != 0) as u8;
                s.buttons[ControllerButton::LeftStick as usize] = ((b1 & 0x40) != 0) as u8;
                s.buttons[ControllerButton::RightStick as usize] = ((b1 & 0x80) != 0) as u8;

                let lt = u16::from_le_bytes([report[6], report[7]]).min(1023);
                let rt = u16::from_le_bytes([report[8], report[9]]).min(1023);
                s.axes[ControllerAxis::TriggerLeft as usize] = ((lt as i32 * 32767) / 1023) as i16;
                s.axes[ControllerAxis::TriggerRight as usize] =
                    ((rt as i32 * 32767) / 1023) as i16;
                s.axes[ControllerAxis::LeftX as usize] =
                    i16::from_le_bytes([report[10], report[11]]);
                s.axes[ControllerAxis::LeftY as usize] =
                    i16::from_le_bytes([report[12], report[13]]).saturating_neg();
                s.axes[ControllerAxis::RightX as usize] =
                    i16::from_le_bytes([report[14], report[15]]);
                s.axes[ControllerAxis::RightY as usize] =
                    i16::from_le_bytes([report[16], report[17]]).saturating_neg();
                Some(s)
            } else if bus == BUS_BLUETOOTH && report.first() == Some(&0x01) && report.len() >= 16 {
                let mut s = DecodedGamepadState::default();
                let lx = u16::from_le_bytes([report[1], report[2]]) as i32 - 32768;
                let ly = u16::from_le_bytes([report[3], report[4]]) as i32 - 32768;
                let rx = u16::from_le_bytes([report[5], report[6]]) as i32 - 32768;
                let ry = u16::from_le_bytes([report[7], report[8]]) as i32 - 32768;
                let lt = u16::from_le_bytes([report[9], report[10]]).min(1023);
                let rt = u16::from_le_bytes([report[11], report[12]]).min(1023);
                s.axes[ControllerAxis::LeftX as usize] = lx.clamp(-32768, 32767) as i16;
                s.axes[ControllerAxis::LeftY as usize] = ly.clamp(-32768, 32767) as i16;
                s.axes[ControllerAxis::RightX as usize] = rx.clamp(-32768, 32767) as i16;
                s.axes[ControllerAxis::RightY as usize] = ry.clamp(-32768, 32767) as i16;
                s.axes[ControllerAxis::TriggerLeft as usize] = ((lt as i32 * 32767) / 1023) as i16;
                s.axes[ControllerAxis::TriggerRight as usize] =
                    ((rt as i32 * 32767) / 1023) as i16;
                let hat_raw = report[13];
                let (hat, [up, down, left, right]) = hat_from_nibble(hat_raw.saturating_sub(1));
                if hat_raw > 0 {
                    s.hat = hat;
                    s.buttons[ControllerButton::DPadUp as usize] = up as u8;
                    s.buttons[ControllerButton::DPadDown as usize] = down as u8;
                    s.buttons[ControllerButton::DPadLeft as usize] = left as u8;
                    s.buttons[ControllerButton::DPadRight as usize] = right as u8;
                }
                let b0 = report[14];
                let b1 = report[15];
                s.buttons[ControllerButton::A as usize] = ((b0 & 0x01) != 0) as u8;
                s.buttons[ControllerButton::B as usize] = ((b0 & 0x02) != 0) as u8;
                s.buttons[ControllerButton::X as usize] = ((b0 & 0x08) != 0) as u8;
                s.buttons[ControllerButton::Y as usize] = ((b0 & 0x10) != 0) as u8;
                s.buttons[ControllerButton::LeftShoulder as usize] = ((b0 & 0x40) != 0) as u8;
                s.buttons[ControllerButton::RightShoulder as usize] = ((b0 & 0x80) != 0) as u8;
                s.buttons[ControllerButton::Back as usize] = ((b1 & 0x04) != 0) as u8;
                s.buttons[ControllerButton::Start as usize] = ((b1 & 0x08) != 0) as u8;
                s.buttons[ControllerButton::Guide as usize] = ((b1 & 0x10) != 0) as u8;
                s.buttons[ControllerButton::LeftStick as usize] = ((b1 & 0x20) != 0) as u8;
                s.buttons[ControllerButton::RightStick as usize] = ((b1 & 0x40) != 0) as u8;
                Some(s)
            } else {
                None
            }
        }
        ControllerType::SwitchPro => {
            if report.first() == Some(&0x30) && report.len() >= 12 {
                let mut s = DecodedGamepadState::default();
                let b_right = report[3];
                let b_shared = report[4];
                let b_left = report[5];
                s.buttons[ControllerButton::Y as usize] = ((b_right & 0x01) != 0) as u8;
                s.buttons[ControllerButton::X as usize] = ((b_right & 0x02) != 0) as u8;
                s.buttons[ControllerButton::B as usize] = ((b_right & 0x04) != 0) as u8;
                s.buttons[ControllerButton::A as usize] = ((b_right & 0x08) != 0) as u8;
                s.buttons[ControllerButton::RightShoulder as usize] = ((b_right & 0x40) != 0) as u8;
                s.axes[ControllerAxis::TriggerRight as usize] =
                    if (b_right & 0x80) != 0 { 32767 } else { 0 };
                s.buttons[ControllerButton::Back as usize] = ((b_shared & 0x01) != 0) as u8;
                s.buttons[ControllerButton::Start as usize] = ((b_shared & 0x02) != 0) as u8;
                s.buttons[ControllerButton::RightStick as usize] = ((b_shared & 0x04) != 0) as u8;
                s.buttons[ControllerButton::LeftStick as usize] = ((b_shared & 0x08) != 0) as u8;
                s.buttons[ControllerButton::Guide as usize] = ((b_shared & 0x10) != 0) as u8;
                s.buttons[ControllerButton::Misc1 as usize] = ((b_shared & 0x20) != 0) as u8;
                s.buttons[ControllerButton::DPadDown as usize] = ((b_left & 0x01) != 0) as u8;
                s.buttons[ControllerButton::DPadUp as usize] = ((b_left & 0x02) != 0) as u8;
                s.buttons[ControllerButton::DPadRight as usize] = ((b_left & 0x04) != 0) as u8;
                s.buttons[ControllerButton::DPadLeft as usize] = ((b_left & 0x08) != 0) as u8;
                s.buttons[ControllerButton::LeftShoulder as usize] = ((b_left & 0x40) != 0) as u8;
                s.axes[ControllerAxis::TriggerLeft as usize] =
                    if (b_left & 0x80) != 0 { 32767 } else { 0 };
                s.hat = s.buttons[ControllerButton::DPadUp as usize]
                    | (s.buttons[ControllerButton::DPadRight as usize] << 1)
                    | (s.buttons[ControllerButton::DPadDown as usize] << 2)
                    | (s.buttons[ControllerButton::DPadLeft as usize] << 3);

                let decode_12 = |lo: u8, mid: u8, hi: u8| -> (i16, i16) {
                    let x = (lo as u16) | (((mid & 0x0F) as u16) << 8);
                    let y = ((mid >> 4) as u16) | ((hi as u16) << 4);
                    (
                        ((x as i32 - 2048) * 16).clamp(-32768, 32767) as i16,
                        (((2048 - y as i32) * 16).clamp(-32768, 32767)) as i16,
                    )
                };
                let (lx, ly) = decode_12(report[6], report[7], report[8]);
                let (rx, ry) = decode_12(report[9], report[10], report[11]);
                s.axes[ControllerAxis::LeftX as usize] = lx;
                s.axes[ControllerAxis::LeftY as usize] = ly;
                s.axes[ControllerAxis::RightX as usize] = rx;
                s.axes[ControllerAxis::RightY as usize] = ry;
                Some(s)
            } else {
                None
            }
        }
        _ => {
            // Generic 8-byte HID gamepad: [lx, ly, rx, ry, lt, rt, buttons_lo, hat_buttons_hi]
            if report.len() < 8 {
                return None;
            }
            let mut s = DecodedGamepadState::default();
            s.axes[ControllerAxis::LeftX as usize] = u8_to_i16_axis(report[0]);
            s.axes[ControllerAxis::LeftY as usize] = u8_to_i16_axis(report[1]);
            s.axes[ControllerAxis::RightX as usize] = u8_to_i16_axis(report[2]);
            s.axes[ControllerAxis::RightY as usize] = u8_to_i16_axis(report[3]);
            s.axes[ControllerAxis::TriggerLeft as usize] = u8_to_trigger(report[4]);
            s.axes[ControllerAxis::TriggerRight as usize] = u8_to_trigger(report[5]);
            for i in 0..8 {
                s.buttons[i] = ((report[6] >> i) & 1) as u8;
            }
            let (hat, [up, down, left, right]) = hat_from_nibble(report[7] & 0x0F);
            s.hat = hat;
            s.buttons[ControllerButton::DPadUp as usize] = up as u8;
            s.buttons[ControllerButton::DPadDown as usize] = down as u8;
            s.buttons[ControllerButton::DPadLeft as usize] = left as u8;
            s.buttons[ControllerButton::DPadRight as usize] = right as u8;
            Some(s)
        }
    }
}

/// Build a hardware HID output report for rumble + RGB LED color.
pub fn encode_output_report(
    kind: ControllerType,
    low_freq: u16,
    high_freq: u16,
    led: [u8; 3],
) -> Vec<u8> {
    let weak = (high_freq >> 8) as u8;
    let strong = (low_freq >> 8) as u8;
    match kind {
        ControllerType::Ps5 => {
            let mut buf = vec![0u8; 48];
            buf[0] = 0x02;
            buf[1] = 0x03; // rumble + trigger haptics bits
            buf[2] = 0x04; // LED color bit
            buf[3] = weak;
            buf[4] = strong;
            buf[45] = led[0];
            buf[46] = led[1];
            buf[47] = led[2];
            buf
        }
        ControllerType::Ps4 => {
            let mut buf = vec![0u8; 32];
            buf[0] = 0x05;
            buf[1] = 0x07;
            buf[4] = weak;
            buf[5] = strong;
            buf[6] = led[0];
            buf[7] = led[1];
            buf[8] = led[2];
            buf
        }
        ControllerType::XboxOne => {
            vec![0x09, 0x00, 0x00, 0x09, 0x00, 0x0F, 0x00, 0x00, strong, weak, 0xFF, 0x00, 0x00]
        }
        ControllerType::Xbox360 => vec![0x00, 0x08, 0x00, strong, weak, 0x00, 0x00, 0x00],
        _ => vec![0x00, strong, weak, led[0], led[1], led[2]],
    }
}

pub fn apply_mapping(raw: &DecodedGamepadState, map: &ControllerMapping) -> DecodedGamepadState {
    let mut out = DecodedGamepadState {
        hat: raw.hat,
        ..Default::default()
    };
    for (dst_idx, src) in map.buttons.iter().enumerate() {
        out.buttons[dst_idx] = match *src {
            BindingSource::None => 0,
            BindingSource::Button(b) => raw.buttons.get(b as usize).copied().unwrap_or(0),
            BindingSource::Axis(a, inv) => {
                let v = raw.axes.get(a as usize).copied().unwrap_or(0);
                let active = if inv { v < -16000 } else { v > 16000 };
                active as u8
            }
            BindingSource::Hat(_, mask) => ((raw.hat & mask) != 0) as u8,
        };
    }
    for (dst_idx, src) in map.axes.iter().enumerate() {
        out.axes[dst_idx] = match *src {
            BindingSource::None => 0,
            BindingSource::Axis(a, inv) => {
                let v = raw.axes.get(a as usize).copied().unwrap_or(0);
                if inv { v.saturating_neg() } else { v }
            }
            BindingSource::Button(b) => {
                if raw.buttons.get(b as usize).copied().unwrap_or(0) != 0 {
                    32767
                } else {
                    0
                }
            }
            BindingSource::Hat(_, mask) => {
                if (raw.hat & mask) != 0 {
                    32767
                } else {
                    0
                }
            }
        };
    }
    out
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SexSdlPadEvent {
    pub kind: i32,
    pub instance_id: i32,
    pub control: i32,
    pub value: i32,
}

pub const PAD_EVENT_ADDED: i32 = 1;
pub const PAD_EVENT_REMOVED: i32 = 2;
pub const PAD_EVENT_AXIS: i32 = 3;
pub const PAD_EVENT_BUTTON: i32 = 4;
pub const PAD_EVENT_HAT: i32 = 5;

#[derive(Clone, Debug)]
pub struct ControllerDevice {
    pub instance_id: i32,
    pub player_index: i32,
    pub bus: u16,
    pub vendor_id: u16,
    pub product_id: u16,
    pub version: u16,
    pub kind: ControllerType,
    pub guid: ControllerGuid,
    pub name: String,
    pub path: String,
    pub open_refs: u32,
    pub raw_state: DecodedGamepadState,
    pub mapped_state: DecodedGamepadState,
    pub rumble: (u16, u16),
    pub led: [u8; 3],
    pub last_output_report: Vec<u8>,
}

#[derive(Default)]
pub struct ControllerManager {
    next_instance_id: i32,
    devices: Vec<ControllerDevice>,
    mappings: HashMap<String, ControllerMapping>,
    events: VecDeque<SexSdlPadEvent>,
    hid_change_count: u32,
}

impl ControllerManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_mapping(&mut self, mapping_str: &str) -> i32 {
        let Some(m) = ControllerMapping::parse(mapping_str) else {
            return -1;
        };
        let existed = self.mappings.insert(m.guid.clone(), m).is_some();
        // Refresh mapped state on matching connected devices.
        for dev in &mut self.devices {
            let hex = dev.guid.to_hex();
            if let Some(map) = self.mappings.get(&hex) {
                dev.mapped_state = apply_mapping(&dev.raw_state, map);
            }
        }
        if existed { 0 } else { 1 }
    }

    pub fn num_mappings(&self) -> usize {
        self.mappings.len()
    }

    pub fn mapping_for_guid(&self, guid: &ControllerGuid) -> Option<String> {
        self.mappings
            .get(&guid.to_hex())
            .map(|m| m.to_mapping_string())
    }

    pub fn attach(
        &mut self,
        bus: u16,
        vendor_id: u16,
        product_id: u16,
        version: u16,
        custom_name: Option<&str>,
    ) -> i32 {
        let id = self.next_instance_id;
        self.next_instance_id += 1;
        let (kind, default_name) = identify_controller(vendor_id, product_id);
        let guid = ControllerGuid::from_hid(bus, vendor_id, product_id, version);
        let name = custom_name.unwrap_or(default_name).to_string();
        let hex = guid.to_hex();
        if !self.mappings.contains_key(&hex) {
            self.mappings
                .insert(hex.clone(), ControllerMapping::identity(&hex, &name));
        }
        let player_index = self.devices.len() as i32;
        let path = format!("sexos://hid/{bus:02x}/{vendor_id:04x}:{product_id:04x}/{id}");
        self.devices.push(ControllerDevice {
            instance_id: id,
            player_index,
            bus,
            vendor_id,
            product_id,
            version,
            kind,
            guid,
            name,
            path,
            open_refs: 0,
            raw_state: DecodedGamepadState::default(),
            mapped_state: DecodedGamepadState::default(),
            rumble: (0, 0),
            led: [0, 0, 255],
            last_output_report: Vec::new(),
        });
        self.hid_change_count += 1;
        self.events.push_back(SexSdlPadEvent {
            kind: PAD_EVENT_ADDED,
            instance_id: id,
            control: (self.devices.len() - 1) as i32,
            value: 0,
        });
        id
    }

    pub fn detach(&mut self, instance_id: i32) -> bool {
        let Some(pos) = self.devices.iter().position(|d| d.instance_id == instance_id) else {
            return false;
        };
        self.devices.remove(pos);
        self.hid_change_count += 1;
        self.events.push_back(SexSdlPadEvent {
            kind: PAD_EVENT_REMOVED,
            instance_id,
            control: 0,
            value: 0,
        });
        true
    }

    pub fn count(&self) -> usize {
        self.devices.len()
    }

    pub fn device_by_index(&self, idx: usize) -> Option<&ControllerDevice> {
        self.devices.get(idx)
    }

    pub fn device_by_id(&self, instance_id: i32) -> Option<&ControllerDevice> {
        self.devices.iter().find(|d| d.instance_id == instance_id)
    }

    pub fn device_by_id_mut(&mut self, instance_id: i32) -> Option<&mut ControllerDevice> {
        self.devices
            .iter_mut()
            .find(|d| d.instance_id == instance_id)
    }

    pub fn feed_hid_report(&mut self, instance_id: i32, report: &[u8]) -> bool {
        let Some(idx) = self.devices.iter().position(|d| d.instance_id == instance_id) else {
            return false;
        };
        let (kind, bus, hex) = {
            let d = &self.devices[idx];
            (d.kind, d.bus, d.guid.to_hex())
        };
        let Some(raw) = decode_hid_report(kind, bus, report) else {
            return false;
        };
        let map = self.mappings.get(&hex).cloned();
        let next_mapped = match map {
            Some(ref m) => apply_mapping(&raw, m),
            None => raw,
        };
        let prev = self.devices[idx].mapped_state;
        self.devices[idx].raw_state = raw;
        self.devices[idx].mapped_state = next_mapped;

        for a in 0..NUM_STANDARD_AXES {
            if next_mapped.axes[a] != prev.axes[a] {
                self.events.push_back(SexSdlPadEvent {
                    kind: PAD_EVENT_AXIS,
                    instance_id,
                    control: a as i32,
                    value: next_mapped.axes[a] as i32,
                });
            }
        }
        for b in 0..NUM_STANDARD_BUTTONS {
            if next_mapped.buttons[b] != prev.buttons[b] {
                self.events.push_back(SexSdlPadEvent {
                    kind: PAD_EVENT_BUTTON,
                    instance_id,
                    control: b as i32,
                    value: next_mapped.buttons[b] as i32,
                });
            }
        }
        if next_mapped.hat != prev.hat {
            self.events.push_back(SexSdlPadEvent {
                kind: PAD_EVENT_HAT,
                instance_id,
                control: 0,
                value: next_mapped.hat as i32,
            });
        }
        true
    }

    pub fn set_rumble(&mut self, instance_id: i32, low_freq: u16, high_freq: u16) -> bool {
        let Some(d) = self.device_by_id_mut(instance_id) else {
            return false;
        };
        d.rumble = (low_freq, high_freq);
        d.last_output_report = encode_output_report(d.kind, low_freq, high_freq, d.led);
        true
    }

    pub fn set_led(&mut self, instance_id: i32, r: u8, g: u8, b: u8) -> bool {
        let Some(d) = self.device_by_id_mut(instance_id) else {
            return false;
        };
        d.led = [r, g, b];
        d.last_output_report = encode_output_report(d.kind, d.rumble.0, d.rumble.1, d.led);
        true
    }

    pub fn pop_event(&mut self) -> Option<SexSdlPadEvent> {
        self.events.pop_front()
    }
}

static PAD_MGR: Mutex<Option<ControllerManager>> = Mutex::new(None);

fn with_mgr<R>(f: impl FnOnce(&mut ControllerManager) -> R) -> Option<R> {
    let mut guard = PAD_MGR.lock().ok()?;
    let mgr = guard.get_or_insert_with(ControllerManager::new);
    Some(f(mgr))
}

#[no_mangle]
pub extern "C" fn sex_sdl_pad_count() -> i32 {
    with_mgr(|m| m.count() as i32).unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn sex_sdl_pad_instance_id(index: i32) -> i32 {
    if index < 0 {
        return -1;
    }
    with_mgr(|m| {
        m.device_by_index(index as usize)
            .map_or(-1, |d| d.instance_id)
    })
    .unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn sex_sdl_pad_index_from_id(instance_id: i32) -> i32 {
    with_mgr(|m| {
        m.devices
            .iter()
            .position(|d| d.instance_id == instance_id)
            .map_or(-1, |i| i as i32)
    })
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn sex_sdl_pad_info(
    index: i32,
    vendor: *mut u16,
    product: *mut u16,
    version: *mut u16,
    kind: *mut i32,
    guid_out: *mut u8,
    name_out: *mut c_char,
    name_cap: usize,
) -> i32 {
    if index < 0 {
        return -1;
    }
    with_mgr(|m| {
        let Some(d) = m.device_by_index(index as usize) else {
            return -1;
        };
        if !vendor.is_null() {
            *vendor = d.vendor_id;
        }
        if !product.is_null() {
            *product = d.product_id;
        }
        if !version.is_null() {
            *version = d.version;
        }
        if !kind.is_null() {
            *kind = d.kind as i32;
        }
        if !guid_out.is_null() {
            core::ptr::copy_nonoverlapping(d.guid.0.as_ptr(), guid_out, 16);
        }
        if !name_out.is_null() && name_cap > 0 {
            let bytes = d.name.as_bytes();
            let n = bytes.len().min(name_cap - 1);
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), name_out.cast(), n);
            *name_out.add(n) = 0;
        }
        0
    })
    .unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn sex_sdl_pad_axis(instance_id: i32, axis: i32) -> i16 {
    if !(0..NUM_STANDARD_AXES as i32).contains(&axis) {
        return 0;
    }
    with_mgr(|m| {
        m.device_by_id(instance_id)
            .map_or(0, |d| d.mapped_state.axes[axis as usize])
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn sex_sdl_pad_button(instance_id: i32, button: i32) -> u8 {
    if !(0..NUM_STANDARD_BUTTONS as i32).contains(&button) {
        return 0;
    }
    with_mgr(|m| {
        m.device_by_id(instance_id)
            .map_or(0, |d| d.mapped_state.buttons[button as usize])
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn sex_sdl_pad_hat(instance_id: i32) -> u8 {
    with_mgr(|m| m.device_by_id(instance_id).map_or(0, |d| d.mapped_state.hat)).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn sex_sdl_pad_add_mapping(mapping: *const c_char) -> i32 {
    if mapping.is_null() {
        return -1;
    }
    let Ok(s) = CStr::from_ptr(mapping).to_str() else {
        return -1;
    };
    with_mgr(|m| m.add_mapping(s)).unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn sex_sdl_pad_num_mappings() -> i32 {
    with_mgr(|m| m.num_mappings() as i32).unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn sex_sdl_pad_rumble(instance_id: i32, low: u16, high: u16) -> i32 {
    if with_mgr(|m| m.set_rumble(instance_id, low, high)).unwrap_or(false) {
        0
    } else {
        -1
    }
}

#[no_mangle]
pub extern "C" fn sex_sdl_pad_set_led(instance_id: i32, r: u8, g: u8, b: u8) -> i32 {
    if with_mgr(|m| m.set_led(instance_id, r, g, b)).unwrap_or(false) {
        0
    } else {
        -1
    }
}

#[no_mangle]
pub unsafe extern "C" fn sex_sdl_pad_poll_event(out: *mut SexSdlPadEvent) -> i32 {
    if out.is_null() {
        return 0;
    }
    with_mgr(|m| match m.pop_event() {
        Some(ev) => {
            *out = ev;
            1
        }
        None => 0,
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn sex_sdl_pad_hid_changes() -> u32 {
    with_mgr(|m| m.hid_change_count).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dualsense_usb_and_bluetooth_hid_reports_decode_cleanly() {
        // DualSense USB report 0x01: centered sticks (0x80), L2=255, R2=128, Cross(A)+DpadUp+PS
        let mut usb = [0u8; 64];
        usb[0] = 0x01;
        usb[1] = 0x00; // LeftX = -32768 (full left)
        usb[2] = 0x80; // LeftY = 0
        usb[3] = 0xFF; // RightX = +32767
        usb[4] = 0x80;
        usb[5] = 0xFF; // L2 full
        usb[6] = 0x80; // R2 ~half
        usb[8] = 0x20 | 0x00; // Dpad N (0) + Cross (bit 5)
        usb[9] = 0x21; // L1 (bit 0) + Options/Start (bit 5)
        usb[10] = 0x01; // PS/Guide

        let d_usb = decode_hid_report(ControllerType::Ps5, BUS_USB, &usb).unwrap();
        assert_eq!(d_usb.axes[ControllerAxis::LeftX as usize], -32768);
        assert_eq!(d_usb.axes[ControllerAxis::LeftY as usize], 0);
        assert!(d_usb.axes[ControllerAxis::RightX as usize] > 32000);
        assert_eq!(d_usb.axes[ControllerAxis::TriggerLeft as usize], 32767);
        assert_eq!(d_usb.buttons[ControllerButton::A as usize], 1);
        assert_eq!(d_usb.buttons[ControllerButton::DPadUp as usize], 1);
        assert_eq!(d_usb.buttons[ControllerButton::LeftShoulder as usize], 1);
        assert_eq!(d_usb.buttons[ControllerButton::Start as usize], 1);
        assert_eq!(d_usb.buttons[ControllerButton::Guide as usize], 1);

        // DualSense Bluetooth report 0x31
        let mut bt = [0u8; 78];
        bt[0] = 0x31;
        bt[2] = 0x80;
        bt[3] = 0xFF; // LeftY = +32767
        bt[4] = 0x80;
        bt[5] = 0x80;
        bt[6] = 0x00;
        bt[7] = 0xFF; // R2 full
        bt[9] = 0x40 | 0x08; // Circle(B) + centered hat
        let d_bt = decode_hid_report(ControllerType::Ps5, BUS_BLUETOOTH, &bt).unwrap();
        assert_eq!(d_bt.buttons[ControllerButton::B as usize], 1);
        assert_eq!(d_bt.buttons[ControllerButton::DPadUp as usize], 0);
        assert_eq!(d_bt.axes[ControllerAxis::TriggerRight as usize], 32767);
    }

    #[test]
    fn xbox_360_and_xbox_one_gip_reports_decode_cleanly() {
        let mut x360 = [0u8; 20];
        x360[0] = 0x00;
        x360[1] = 0x14;
        x360[2] = 0x10; // Start
        x360[3] = 0x10; // A
        x360[4] = 255; // LT
        x360[6..8].copy_from_slice(&16000i16.to_le_bytes());
        let d360 = decode_hid_report(ControllerType::Xbox360, BUS_USB, &x360).unwrap();
        assert_eq!(d360.buttons[ControllerButton::Start as usize], 1);
        assert_eq!(d360.buttons[ControllerButton::A as usize], 1);
        assert_eq!(d360.axes[ControllerAxis::TriggerLeft as usize], 32767);
        assert_eq!(d360.axes[ControllerAxis::LeftX as usize], 16000);

        let mut xone = [0u8; 18];
        xone[0] = 0x20;
        xone[4] = 0x80; // Y
        xone[5] = 0x02; // Dpad down
        xone[8..10].copy_from_slice(&1023u16.to_le_bytes()); // RT max
        let dx1 = decode_hid_report(ControllerType::XboxOne, BUS_USB, &xone).unwrap();
        assert_eq!(dx1.buttons[ControllerButton::Y as usize], 1);
        assert_eq!(dx1.buttons[ControllerButton::DPadDown as usize], 1);
        assert_eq!(dx1.axes[ControllerAxis::TriggerRight as usize], 32767);
    }

    #[test]
    fn controller_manager_mapping_hotplug_events_and_rumble_led() {
        let mut mgr = ControllerManager::new();
        let id = mgr.attach(BUS_USB, 0x054C, 0x0CE6, 0x0100, None);
        assert_eq!(mgr.count(), 1);
        let guid = mgr.device_by_id(id).unwrap().guid;
        let hex = guid.to_hex();
        assert_eq!(ControllerGuid::from_hex(&hex), Some(guid));

        // First event is device added
        assert_eq!(
            mgr.pop_event(),
            Some(SexSdlPadEvent {
                kind: PAD_EVENT_ADDED,
                instance_id: id,
                control: 0,
                value: 0,
            })
        );

        // Add custom mapping swapping A and B
        let custom = format!(
            "{hex},Custom DualSense,a:b1,b:b0,leftx:a0,lefty:a1~,lefttrigger:a4,righttrigger:a5,platform:SexOS"
        );
        assert_eq!(mgr.add_mapping(&custom), 0);

        let mut usb = [0u8; 64];
        usb[0] = 0x01;
        usb[1] = 0x80;
        usb[2] = 0x00; // raw LeftY = -32768 -> inverted to +32767
        usb[3] = 0x80;
        usb[4] = 0x80;
        usb[8] = 0x20 | 0x08; // raw button A (0) pressed
        assert!(mgr.feed_hid_report(id, &usb));

        let dev = mgr.device_by_id(id).unwrap();
        // Swapped mapping: raw A (b0) -> SDL B (button 1)
        assert_eq!(dev.mapped_state.buttons[ControllerButton::B as usize], 1);
        assert_eq!(dev.mapped_state.buttons[ControllerButton::A as usize], 0);
        assert_eq!(dev.mapped_state.axes[ControllerAxis::LeftY as usize], 32767);

        // Rumble and LED output report
        assert!(mgr.set_rumble(id, 0x8000, 0x4000));
        assert!(mgr.set_led(id, 255, 64, 192));
        let out = &mgr.device_by_id(id).unwrap().last_output_report;
        assert_eq!(out[0], 0x02);
        assert_eq!((out[3], out[4]), (0x40, 0x80));
        assert_eq!((out[45], out[46], out[47]), (255, 64, 192));

        assert!(mgr.detach(id));
        assert_eq!(mgr.count(), 0);
    }
}
