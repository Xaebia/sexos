// SPDX-License-Identifier: GPL-3.0-only
//! Input calibration, `InputMap`/`InputServer`, controller bindings (`controls.cfg`),
//! rumble queue, late-latch `UsermodeHidRing`, and SDL gamepad packet codec.
//!
//! Mirrors:
//! * `crates/foreplay-platform/src/lib.rs` (`StickCalibration`, `KeyCode`, `InputState`, `Cursor*`)
//! * `crates/foreplay-platform/src/input_map.rs` (`GamepadButtonId`, `GamepadAxisId`, `InputMap`, `InputServer`)
//! * `crates/foreplay-platform/src/gamepad_gilrs.rs` (`RumbleEffect`)
//! * `crates/foreplay-platform/src/sexos_runtime.rs` (`HidSample`, `UsermodeHidRing`).

use alloc::collections::{BTreeMap, BTreeSet, VecDeque};
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::Write as _;

/// Pure `no_std` square root via Newton-Raphson (handles 0, negative, NaN, Inf safely).
#[inline]
pub fn sqrt_f32(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return 0.0;
    }
    let mut g = if x >= 1.0 { x * 0.5 } else { 1.0 };
    for _ in 0..8 {
        g = 0.5 * (g + x / g);
    }
    g
}

/// Pure `no_std` `sin(x)` using range reduction and a 7th-order Taylor polynomial.
#[inline]
pub fn sin_f32(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    const TAU: f32 = core::f32::consts::TAU;
    const PI: f32 = core::f32::consts::PI;
    let mut t = x - ((x / TAU) as i32 as f32) * TAU;
    if t > PI {
        t -= TAU;
    } else if t < -PI {
        t += TAU;
    }
    if t > core::f32::consts::FRAC_PI_2 {
        t = PI - t;
    } else if t < -core::f32::consts::FRAC_PI_2 {
        t = -PI - t;
    }
    let t2 = t * t;
    t * (1.0 + t2 * (-1.0 / 6.0 + t2 * (1.0 / 120.0 - t2 / 5040.0)))
}

/// Controller stick calibration (`skate2-rust-port` / Foreplay parity).
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct StickCalibration {
    pub multiplier: f32,
    pub deadzone: f32,
    pub anti_deadzone: f32,
}

impl Default for StickCalibration {
    fn default() -> Self {
        Self {
            multiplier: 1.0,
            deadzone: 0.12,
            anti_deadzone: 0.0,
        }
    }
}

impl StickCalibration {
    /// Apply radial deadzone, anti-deadzone jump, multiplier scaling, and unit-circle clamp.
    pub fn apply_radial(&self, raw_xy: [f32; 2]) -> [f32; 2] {
        let (x, y) = (raw_xy[0], raw_xy[1]);
        if !x.is_finite() || !y.is_finite() {
            return [0.0, 0.0];
        }
        let radius = sqrt_f32(x * x + y * y);
        if radius <= 1e-7 {
            return [0.0, 0.0];
        }
        let deadzone = self.deadzone.clamp(0.0, 0.9999);
        if radius <= deadzone {
            return [0.0, 0.0];
        }
        let normalized = ((radius - deadzone) / (1.0 - deadzone)).clamp(0.0, 1.0);
        let anti_deadzone = self.anti_deadzone.clamp(0.0, 0.9999);
        let remapped = anti_deadzone + (1.0 - anti_deadzone) * normalized;
        let scaled = (remapped * self.multiplier.max(0.0)).clamp(0.0, 1.0);
        let inv = 1.0 / radius;
        [x * inv * scaled, y * inv * scaled]
    }
}

/// Standard keyboard scancodes matching `foreplay_platform::KeyCode` plus `F11`/`F12`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum KeyCode {
    KeyA, KeyB, KeyC, KeyD, KeyE, KeyF, KeyG, KeyH, KeyI, KeyJ, KeyK, KeyL, KeyM,
    KeyN, KeyO, KeyP, KeyQ, KeyR, KeyS, KeyT, KeyU, KeyV, KeyW, KeyX, KeyY, KeyZ,
    Num0, Num1, Num2, Num3, Num4, Num5, Num6, Num7, Num8, Num9,
    Space, Enter, Escape, Tab, Backspace,
    ShiftLeft, ShiftRight, ControlLeft, ControlRight, AltLeft, AltRight,
    ArrowUp, ArrowDown, ArrowLeft, ArrowRight,
    F11, F12,
}

impl KeyCode {
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "KeyA" => Self::KeyA, "KeyB" => Self::KeyB, "KeyC" => Self::KeyC, "KeyD" => Self::KeyD,
            "KeyE" => Self::KeyE, "KeyF" => Self::KeyF, "KeyG" => Self::KeyG, "KeyH" => Self::KeyH,
            "KeyI" => Self::KeyI, "KeyJ" => Self::KeyJ, "KeyK" => Self::KeyK, "KeyL" => Self::KeyL,
            "KeyM" => Self::KeyM, "KeyN" => Self::KeyN, "KeyO" => Self::KeyO, "KeyP" => Self::KeyP,
            "KeyQ" => Self::KeyQ, "KeyR" => Self::KeyR, "KeyS" => Self::KeyS, "KeyT" => Self::KeyT,
            "KeyU" => Self::KeyU, "KeyV" => Self::KeyV, "KeyW" => Self::KeyW, "KeyX" => Self::KeyX,
            "KeyY" => Self::KeyY, "KeyZ" => Self::KeyZ,
            "Num0" => Self::Num0, "Num1" => Self::Num1, "Num2" => Self::Num2, "Num3" => Self::Num3,
            "Num4" => Self::Num4, "Num5" => Self::Num5, "Num6" => Self::Num6, "Num7" => Self::Num7,
            "Num8" => Self::Num8, "Num9" => Self::Num9,
            "Space" => Self::Space, "Enter" => Self::Enter, "Escape" => Self::Escape,
            "Tab" => Self::Tab, "Backspace" => Self::Backspace,
            "ShiftLeft" => Self::ShiftLeft, "ShiftRight" => Self::ShiftRight,
            "ControlLeft" => Self::ControlLeft, "ControlRight" => Self::ControlRight,
            "AltLeft" => Self::AltLeft, "AltRight" => Self::AltRight,
            "ArrowUp" => Self::ArrowUp, "ArrowDown" => Self::ArrowDown,
            "ArrowLeft" => Self::ArrowLeft, "ArrowRight" => Self::ArrowRight,
            "F11" => Self::F11, "F12" => Self::F12,
            _ => return None,
        })
    }

    pub const fn as_name(self) -> &'static str {
        match self {
            Self::KeyA => "KeyA", Self::KeyB => "KeyB", Self::KeyC => "KeyC", Self::KeyD => "KeyD",
            Self::KeyE => "KeyE", Self::KeyF => "KeyF", Self::KeyG => "KeyG", Self::KeyH => "KeyH",
            Self::KeyI => "KeyI", Self::KeyJ => "KeyJ", Self::KeyK => "KeyK", Self::KeyL => "KeyL",
            Self::KeyM => "KeyM", Self::KeyN => "KeyN", Self::KeyO => "KeyO", Self::KeyP => "KeyP",
            Self::KeyQ => "KeyQ", Self::KeyR => "KeyR", Self::KeyS => "KeyS", Self::KeyT => "KeyT",
            Self::KeyU => "KeyU", Self::KeyV => "KeyV", Self::KeyW => "KeyW", Self::KeyX => "KeyX",
            Self::KeyY => "KeyY", Self::KeyZ => "KeyZ",
            Self::Num0 => "Num0", Self::Num1 => "Num1", Self::Num2 => "Num2", Self::Num3 => "Num3",
            Self::Num4 => "Num4", Self::Num5 => "Num5", Self::Num6 => "Num6", Self::Num7 => "Num7",
            Self::Num8 => "Num8", Self::Num9 => "Num9",
            Self::Space => "Space", Self::Enter => "Enter", Self::Escape => "Escape",
            Self::Tab => "Tab", Self::Backspace => "Backspace",
            Self::ShiftLeft => "ShiftLeft", Self::ShiftRight => "ShiftRight",
            Self::ControlLeft => "ControlLeft", Self::ControlRight => "ControlRight",
            Self::AltLeft => "AltLeft", Self::AltRight => "AltRight",
            Self::ArrowUp => "ArrowUp", Self::ArrowDown => "ArrowDown",
            Self::ArrowLeft => "ArrowLeft", Self::ArrowRight => "ArrowRight",
            Self::F11 => "F11", Self::F12 => "F12",
        }
    }
}

/// Mouse button identifiers.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum MouseButtonId {
    Left,
    Right,
    Middle,
    Other(u16),
}

/// Standard gamepad physical button identifiers (mirrors `foreplay_platform::GamepadButtonId`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum GamepadButtonId {
    South,
    East,
    North,
    West,
    C,
    Z,
    LeftTrigger,
    LeftTrigger2,
    RightTrigger,
    RightTrigger2,
    Select,
    Start,
    Mode,
    LeftThumb,
    RightThumb,
    DPadUp,
    DPadDown,
    DPadLeft,
    DPadRight,
    Unknown(u32),
}

impl GamepadButtonId {
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "South" => Self::South, "East" => Self::East, "North" => Self::North, "West" => Self::West,
            "C" => Self::C, "Z" => Self::Z,
            "LeftTrigger" => Self::LeftTrigger, "LeftTrigger2" => Self::LeftTrigger2,
            "RightTrigger" => Self::RightTrigger, "RightTrigger2" => Self::RightTrigger2,
            "Select" => Self::Select, "Start" => Self::Start, "Mode" => Self::Mode,
            "LeftThumb" => Self::LeftThumb, "RightThumb" => Self::RightThumb,
            "DPadUp" => Self::DPadUp, "DPadDown" => Self::DPadDown,
            "DPadLeft" => Self::DPadLeft, "DPadRight" => Self::DPadRight,
            _ => return None,
        })
    }

    pub const fn as_name(self) -> &'static str {
        match self {
            Self::South => "South", Self::East => "East", Self::North => "North", Self::West => "West",
            Self::C => "C", Self::Z => "Z",
            Self::LeftTrigger => "LeftTrigger", Self::LeftTrigger2 => "LeftTrigger2",
            Self::RightTrigger => "RightTrigger", Self::RightTrigger2 => "RightTrigger2",
            Self::Select => "Select", Self::Start => "Start", Self::Mode => "Mode",
            Self::LeftThumb => "LeftThumb", Self::RightThumb => "RightThumb",
            Self::DPadUp => "DPadUp", Self::DPadDown => "DPadDown",
            Self::DPadLeft => "DPadLeft", Self::DPadRight => "DPadRight",
            Self::Unknown(_) => "Unknown",
        }
    }
}

/// Gamepad analog axis identifiers (mirrors `foreplay_platform::GamepadAxisId`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum GamepadAxisId {
    LeftStickX,
    LeftStickY,
    LeftZ,
    RightStickX,
    RightStickY,
    RightZ,
    DPadX,
    DPadY,
    Unknown(u32),
}

impl GamepadAxisId {
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "LeftStickX" => Self::LeftStickX, "LeftStickY" => Self::LeftStickY, "LeftZ" => Self::LeftZ,
            "RightStickX" => Self::RightStickX, "RightStickY" => Self::RightStickY, "RightZ" => Self::RightZ,
            "DPadX" => Self::DPadX, "DPadY" => Self::DPadY,
            _ => return None,
        })
    }

    pub const fn as_name(self) -> &'static str {
        match self {
            Self::LeftStickX => "LeftStickX", Self::LeftStickY => "LeftStickY", Self::LeftZ => "LeftZ",
            Self::RightStickX => "RightStickX", Self::RightStickY => "RightStickY", Self::RightZ => "RightZ",
            Self::DPadX => "DPadX", Self::DPadY => "DPadY",
            Self::Unknown(_) => "Unknown",
        }
    }
}

/// Trigger mapping physical input to an abstract action.
#[derive(Clone, PartialEq, Debug)]
pub enum InputTrigger {
    Key { key: KeyCode, ctrl: bool, shift: bool, alt: bool },
    MouseButton(MouseButtonId),
    GamepadButton { pad: Option<u32>, button: GamepadButtonId },
    GamepadAxis { pad: Option<u32>, axis: GamepadAxisId, direction: f32 },
}

impl InputTrigger {
    pub const fn key(key: KeyCode) -> Self {
        Self::Key { key, ctrl: false, shift: false, alt: false }
    }

    pub const fn key_alt(key: KeyCode) -> Self {
        Self::Key { key, ctrl: false, shift: false, alt: true }
    }

    pub const fn gamepad_button(pad: Option<u32>, button: GamepadButtonId) -> Self {
        Self::GamepadButton { pad, button }
    }

    pub const fn gamepad_axis(pad: Option<u32>, axis: GamepadAxisId, direction: f32) -> Self {
        Self::GamepadAxis { pad, axis, direction }
    }
}

/// Single action configuration in [`InputMap`].
#[derive(Clone, PartialEq, Debug)]
pub struct ActionConfig {
    pub deadzone: f32,
    pub triggers: Vec<InputTrigger>,
}

impl Default for ActionConfig {
    fn default() -> Self {
        Self { deadzone: 0.25, triggers: Vec::new() }
    }
}

/// Central registry mapping abstract actions to physical triggers (mirrors Godot 4 `InputMap`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct InputMap {
    actions: BTreeMap<String, ActionConfig>,
}

impl InputMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_action(&mut self, name: &str, deadzone: f32) {
        self.actions.entry(name.to_string()).or_insert_with(|| ActionConfig {
            deadzone: deadzone.clamp(0.0, 0.99),
            triggers: Vec::new(),
        });
    }

    pub fn bind(&mut self, name: &str, trigger: InputTrigger) {
        let entry = self.actions.entry(name.to_string()).or_default();
        if !entry.triggers.contains(&trigger) {
            entry.triggers.push(trigger);
        }
    }

    pub fn clear_action(&mut self, name: &str) {
        if let Some(entry) = self.actions.get_mut(name) {
            entry.triggers.clear();
        }
    }

    pub fn action(&self, name: &str) -> Option<&ActionConfig> {
        self.actions.get(name)
    }

    pub fn actions(&self) -> impl Iterator<Item = (&str, &ActionConfig)> {
        self.actions.iter().map(|(k, v)| (k.as_str(), v))
    }
}

/// Normalized input events processed by [`InputServer`].
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum InputEvent {
    Key { key: KeyCode, pressed: bool, ctrl: bool, shift: bool, alt: bool },
    MouseButton { button: MouseButtonId, pressed: bool },
    MouseMotion { x: f32, y: f32, dx: f32, dy: f32 },
    MouseWheel { dy: f32 },
    GamepadButton { pad: u32, button: GamepadButtonId, pressed: bool, strength: f32 },
    GamepadAxis { pad: u32, axis: GamepadAxisId, value: f32 },
}

/// Frame-stateful action input tracker mirroring `foreplay_platform::InputServer`.
#[derive(Clone, Debug)]
pub struct InputServer {
    pub map: InputMap,
    pub stick_calibration: StickCalibration,
    pressed_keys: BTreeSet<KeyCode>,
    ctrl_held: bool,
    shift_held: bool,
    alt_held: bool,
    pressed_mouse: BTreeSet<MouseButtonId>,
    pad_buttons: BTreeMap<(u32, GamepadButtonId), f32>,
    pad_axes: BTreeMap<(u32, GamepadAxisId), f32>,
    action_strengths: BTreeMap<String, f32>,
    prev_action_pressed: BTreeSet<String>,
    just_pressed_actions: BTreeSet<String>,
    just_released_actions: BTreeSet<String>,
    pub pointer_pos: [f32; 2],
    pub pointer_delta: [f32; 2],
    pub wheel_delta: f32,
}

impl InputServer {
    pub fn new(map: InputMap) -> Self {
        Self {
            map,
            stick_calibration: StickCalibration::default(),
            pressed_keys: BTreeSet::new(),
            ctrl_held: false,
            shift_held: false,
            alt_held: false,
            pressed_mouse: BTreeSet::new(),
            pad_buttons: BTreeMap::new(),
            pad_axes: BTreeMap::new(),
            action_strengths: BTreeMap::new(),
            prev_action_pressed: BTreeSet::new(),
            just_pressed_actions: BTreeSet::new(),
            just_released_actions: BTreeSet::new(),
            pointer_pos: [0.0, 0.0],
            pointer_delta: [0.0, 0.0],
            wheel_delta: 0.0,
        }
    }

    /// Begin a new frame, clearing single-frame transitions and motion accumulators.
    pub fn begin_frame(&mut self) {
        self.just_pressed_actions.clear();
        self.just_released_actions.clear();
        self.pointer_delta = [0.0, 0.0];
        self.wheel_delta = 0.0;
    }

    /// Feed a physical input event and recompute action transitions.
    pub fn feed_event(&mut self, event: InputEvent) {
        match event {
            InputEvent::Key { key, pressed, ctrl, shift, alt } => {
                self.ctrl_held = ctrl || matches!(key, KeyCode::ControlLeft | KeyCode::ControlRight) && pressed;
                self.shift_held = shift || matches!(key, KeyCode::ShiftLeft | KeyCode::ShiftRight) && pressed;
                self.alt_held = alt || matches!(key, KeyCode::AltLeft | KeyCode::AltRight) && pressed;
                if pressed {
                    self.pressed_keys.insert(key);
                } else {
                    self.pressed_keys.remove(&key);
                }
            }
            InputEvent::MouseButton { button, pressed } => {
                if pressed {
                    self.pressed_mouse.insert(button);
                } else {
                    self.pressed_mouse.remove(&button);
                }
            }
            InputEvent::MouseMotion { x, y, dx, dy } => {
                self.pointer_pos = [x, y];
                self.pointer_delta[0] += dx;
                self.pointer_delta[1] += dy;
            }
            InputEvent::MouseWheel { dy } => {
                self.wheel_delta += dy;
            }
            InputEvent::GamepadButton { pad, button, pressed, strength } => {
                let s = if pressed && strength.is_finite() { strength.clamp(0.0, 1.0) } else { 0.0 };
                if s > 0.0 {
                    self.pad_buttons.insert((pad, button), s);
                } else {
                    self.pad_buttons.remove(&(pad, button));
                }
            }
            InputEvent::GamepadAxis { pad, axis, value } => {
                let v = if value.is_finite() { value.clamp(-1.0, 1.0) } else { 0.0 };
                self.pad_axes.insert((pad, axis), v);
                // Keep paired stick axes radially calibrated so diagonal drift stays zero.
                if matches!(axis, GamepadAxisId::LeftStickX | GamepadAxisId::LeftStickY) {
                    let rx = self.pad_axes.get(&(pad, GamepadAxisId::LeftStickX)).copied().unwrap_or(0.0);
                    let ry = self.pad_axes.get(&(pad, GamepadAxisId::LeftStickY)).copied().unwrap_or(0.0);
                    let _ = self.stick_calibration.apply_radial([rx, ry]);
                }
            }
        }
        self.recompute_actions();
    }

    /// Read radially calibrated stick vector for `pad`.
    pub fn stick_vector(&self, pad: u32, x_axis: GamepadAxisId, y_axis: GamepadAxisId) -> [f32; 2] {
        let rx = self.pad_axes.get(&(pad, x_axis)).copied().unwrap_or(0.0);
        let ry = self.pad_axes.get(&(pad, y_axis)).copied().unwrap_or(0.0);
        self.stick_calibration.apply_radial([rx, ry])
    }

    fn recompute_actions(&mut self) {
        let mut next_pressed = BTreeSet::new();
        for (name, cfg) in &self.map.actions {
            let mut strength = 0.0f32;
            for trig in &cfg.triggers {
                let s = match *trig {
                    InputTrigger::Key { key, ctrl, shift, alt } => {
                        let mods_ok = (!ctrl || self.ctrl_held) && (!shift || self.shift_held) && (!alt || self.alt_held);
                        if mods_ok && self.pressed_keys.contains(&key) { 1.0 } else { 0.0 }
                    }
                    InputTrigger::MouseButton(btn) => {
                        if self.pressed_mouse.contains(&btn) { 1.0 } else { 0.0 }
                    }
                    InputTrigger::GamepadButton { pad, button } => match pad {
                        Some(id) => self.pad_buttons.get(&(id, button)).copied().unwrap_or(0.0),
                        None => self
                            .pad_buttons
                            .iter()
                            .filter(|((_, b), _)| *b == button)
                            .map(|(_, &v)| v)
                            .fold(0.0f32, f32::max),
                    },
                    InputTrigger::GamepadAxis { pad, axis, direction } => {
                        let eval = |p: u32, val: f32| {
                            let adj = match axis {
                                GamepadAxisId::LeftStickX => self.stick_vector(p, GamepadAxisId::LeftStickX, GamepadAxisId::LeftStickY)[0],
                                GamepadAxisId::LeftStickY => self.stick_vector(p, GamepadAxisId::LeftStickX, GamepadAxisId::LeftStickY)[1],
                                GamepadAxisId::RightStickX => self.stick_vector(p, GamepadAxisId::RightStickX, GamepadAxisId::RightStickY)[0],
                                GamepadAxisId::RightStickY => self.stick_vector(p, GamepadAxisId::RightStickX, GamepadAxisId::RightStickY)[1],
                                _ => val,
                            };
                            if direction >= 0.0 { adj.max(0.0) } else { (-adj).max(0.0) }
                        };
                        match pad {
                            Some(id) => eval(id, self.pad_axes.get(&(id, axis)).copied().unwrap_or(0.0)),
                            None => self
                                .pad_axes
                                .iter()
                                .filter(|((_, a), _)| *a == axis)
                                .map(|((p, _), &v)| eval(*p, v))
                                .fold(0.0f32, f32::max),
                        }
                    }
                };
                if s > strength {
                    strength = s;
                }
            }
            let pressed = strength > cfg.deadzone;
            self.action_strengths.insert(name.clone(), if pressed { strength } else { 0.0 });
            if pressed {
                next_pressed.insert(name.clone());
                if !self.prev_action_pressed.contains(name) {
                    self.just_pressed_actions.insert(name.clone());
                }
            } else if self.prev_action_pressed.contains(name) {
                self.just_released_actions.insert(name.clone());
            }
        }
        self.prev_action_pressed = next_pressed;
    }

    pub fn get_action_strength(&self, action: &str) -> f32 {
        self.action_strengths.get(action).copied().unwrap_or(0.0)
    }

    pub fn is_action_pressed(&self, action: &str) -> bool {
        self.prev_action_pressed.contains(action)
    }

    pub fn is_action_just_pressed(&self, action: &str) -> bool {
        self.just_pressed_actions.contains(action)
    }

    pub fn is_action_just_released(&self, action: &str) -> bool {
        self.just_released_actions.contains(action)
    }

    pub fn get_vector(&self, neg_x: &str, pos_x: &str, neg_y: &str, pos_y: &str) -> [f32; 2] {
        let x = self.get_action_strength(pos_x) - self.get_action_strength(neg_x);
        let y = self.get_action_strength(pos_y) - self.get_action_strength(neg_y);
        let len = sqrt_f32(x * x + y * y);
        if len > 1.0 {
            [x / len, y / len]
        } else {
            [x, y]
        }
    }
}

/// Dual-motor gamepad rumble request (mirrors `foreplay_platform::RumbleEffect`).
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct RumbleEffect {
    pub pad: u32,
    pub weak_magnitude: f32,
    pub strong_magnitude: f32,
    pub duration_ms: u32,
}

impl RumbleEffect {
    pub fn new(pad: u32, weak_magnitude: f32, strong_magnitude: f32, duration_ms: u32) -> Self {
        Self {
            pad,
            weak_magnitude: if weak_magnitude.is_finite() { weak_magnitude.clamp(0.0, 1.0) } else { 0.0 },
            strong_magnitude: if strong_magnitude.is_finite() { strong_magnitude.clamp(0.0, 1.0) } else { 0.0 },
            duration_ms,
        }
    }
}

/// Bounded FIFO rumble queue with overflow drop tracking.
#[derive(Clone, Debug)]
pub struct RumbleQueue {
    items: VecDeque<RumbleEffect>,
    max_len: usize,
    pub dropped: u64,
}

impl RumbleQueue {
    pub fn new(max_len: usize) -> Self {
        Self {
            items: VecDeque::new(),
            max_len: max_len.max(1),
            dropped: 0,
        }
    }

    pub fn push(&mut self, effect: RumbleEffect) {
        if self.items.len() >= self.max_len {
            let _ = self.items.pop_front();
            self.dropped = self.dropped.saturating_add(1);
        }
        self.items.push_back(effect);
    }

    pub fn pop(&mut self) -> Option<RumbleEffect> {
        self.items.pop_front()
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}

/// High-frequency HID input sample for late-latch camera injection (mirrors `sexos_runtime::HidSample`).
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct HidSample {
    pub seq: u64,
    pub timestamp_us: u64,
    pub mouse_dx: f32,
    pub mouse_dy: f32,
    pub buttons_mask: u32,
    pub move_axes: [f32; 2],
}

/// Pre-allocated power-of-two user-mode HID ring buffer (zero per-frame heap allocation).
#[derive(Clone, Debug)]
pub struct UsermodeHidRing {
    is_sexos: bool,
    ring: Vec<HidSample>,
    head: usize,
    tail: usize,
    mask: usize,
    samples_pushed: u64,
    samples_overwritten: u64,
    polls_executed: u64,
    poll_syscalls: u64,
}

impl UsermodeHidRing {
    pub fn new(is_sexos: bool, capacity: usize) -> Self {
        let cap = capacity.max(8).next_power_of_two();
        Self {
            is_sexos,
            ring: vec![HidSample::default(); cap],
            head: 0,
            tail: 0,
            mask: cap - 1,
            samples_pushed: 0,
            samples_overwritten: 0,
            polls_executed: 0,
            poll_syscalls: 0,
        }
    }

    pub fn capacity(&self) -> usize {
        self.ring.len()
    }

    pub fn pending(&self) -> usize {
        self.tail.wrapping_sub(self.head)
    }

    pub fn push_sample(&mut self, sample: HidSample) {
        if self.pending() >= self.ring.len() {
            self.head = self.head.wrapping_add(1);
            self.samples_overwritten = self.samples_overwritten.saturating_add(1);
        }
        let idx = self.tail & self.mask;
        self.ring[idx] = sample;
        self.tail = self.tail.wrapping_add(1);
        self.samples_pushed = self.samples_pushed.saturating_add(1);
    }

    pub fn poll_latest_zero_alloc(&mut self) -> Option<HidSample> {
        self.polls_executed = self.polls_executed.saturating_add(1);
        if !self.is_sexos {
            self.poll_syscalls = self.poll_syscalls.saturating_add(1);
        }
        if self.pending() == 0 {
            return None;
        }
        let latest = self.ring[self.tail.wrapping_sub(1) & self.mask];
        self.head = self.tail;
        Some(latest)
    }

    pub const fn samples_pushed(&self) -> u64 {
        self.samples_pushed
    }

    pub const fn samples_overwritten(&self) -> u64 {
        self.samples_overwritten
    }

    pub const fn polls_executed(&self) -> u64 {
        self.polls_executed
    }

    pub const fn poll_syscalls(&self) -> u64 {
        self.poll_syscalls
    }
}

/// Mouse cursor visibility and shape states matching Foreplay.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum CursorMode {
    #[default]
    Visible,
    Hidden,
    Captured,
    Confined,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum CursorShape {
    #[default]
    Arrow,
    IBeam,
    PointingHand,
    Crosshair,
    Wait,
}

#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct CursorState {
    pub mode: CursorMode,
    pub shape: CursorShape,
    pub position: [f32; 2],
}

/// Fixed-layout SDL gamepad report packet compatible with SexOS HID bridge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SdlGamepadPacket {
    pub pad_id: u8,
    pub buttons_mask: u32,
    pub left_x: i16,
    pub left_y: i16,
    pub right_x: i16,
    pub right_y: i16,
    pub left_trigger: u16,
    pub right_trigger: u16,
}

impl SdlGamepadPacket {
    pub const WIRE_BYTES: usize = 17;

    /// Canonical bit order matching standard Xbox/DualSense/SDL mapping.
    pub const BTN_SOUTH: u32 = 1 << 0;
    pub const BTN_EAST: u32 = 1 << 1;
    pub const BTN_WEST: u32 = 1 << 2;
    pub const BTN_NORTH: u32 = 1 << 3;
    pub const BTN_LT: u32 = 1 << 4;
    pub const BTN_RT: u32 = 1 << 5;
    pub const BTN_SELECT: u32 = 1 << 6;
    pub const BTN_START: u32 = 1 << 7;
    pub const BTN_MODE: u32 = 1 << 8;
    pub const BTN_LTHUMB: u32 = 1 << 9;
    pub const BTN_RTHUMB: u32 = 1 << 10;
    pub const BTN_DPAD_UP: u32 = 1 << 11;
    pub const BTN_DPAD_DOWN: u32 = 1 << 12;
    pub const BTN_DPAD_LEFT: u32 = 1 << 13;
    pub const BTN_DPAD_RIGHT: u32 = 1 << 14;

    pub fn encode(&self) -> [u8; Self::WIRE_BYTES] {
        let mut out = [0u8; Self::WIRE_BYTES];
        out[0] = self.pad_id;
        out[1..5].copy_from_slice(&self.buttons_mask.to_le_bytes());
        out[5..7].copy_from_slice(&self.left_x.to_le_bytes());
        out[7..9].copy_from_slice(&self.left_y.to_le_bytes());
        out[9..11].copy_from_slice(&self.right_x.to_le_bytes());
        out[11..13].copy_from_slice(&self.right_y.to_le_bytes());
        out[13..15].copy_from_slice(&self.left_trigger.to_le_bytes());
        out[15..17].copy_from_slice(&self.right_trigger.to_le_bytes());
        out
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < Self::WIRE_BYTES {
            return None;
        }
        let i16_at = |i: usize| i16::from_le_bytes([bytes[i], bytes[i + 1]]);
        let u16_at = |i: usize| u16::from_le_bytes([bytes[i], bytes[i + 1]]);
        Some(Self {
            pad_id: bytes[0],
            buttons_mask: u32::from_le_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]),
            left_x: i16_at(5),
            left_y: i16_at(7),
            right_x: i16_at(9),
            right_y: i16_at(11),
            left_trigger: u16_at(13),
            right_trigger: u16_at(15),
        })
    }

    /// Translate packet deltas into [`InputEvent`] values and feed into `server`.
    pub fn apply_to_server(&self, server: &mut InputServer, prev_mask: u32) {
        const TABLE: [(u32, GamepadButtonId); 15] = [
            (SdlGamepadPacket::BTN_SOUTH, GamepadButtonId::South),
            (SdlGamepadPacket::BTN_EAST, GamepadButtonId::East),
            (SdlGamepadPacket::BTN_WEST, GamepadButtonId::West),
            (SdlGamepadPacket::BTN_NORTH, GamepadButtonId::North),
            (SdlGamepadPacket::BTN_LT, GamepadButtonId::LeftTrigger),
            (SdlGamepadPacket::BTN_RT, GamepadButtonId::RightTrigger),
            (SdlGamepadPacket::BTN_SELECT, GamepadButtonId::Select),
            (SdlGamepadPacket::BTN_START, GamepadButtonId::Start),
            (SdlGamepadPacket::BTN_MODE, GamepadButtonId::Mode),
            (SdlGamepadPacket::BTN_LTHUMB, GamepadButtonId::LeftThumb),
            (SdlGamepadPacket::BTN_RTHUMB, GamepadButtonId::RightThumb),
            (SdlGamepadPacket::BTN_DPAD_UP, GamepadButtonId::DPadUp),
            (SdlGamepadPacket::BTN_DPAD_DOWN, GamepadButtonId::DPadDown),
            (SdlGamepadPacket::BTN_DPAD_LEFT, GamepadButtonId::DPadLeft),
            (SdlGamepadPacket::BTN_DPAD_RIGHT, GamepadButtonId::DPadRight),
        ];
        let pad = self.pad_id as u32;
        for (bit, button) in TABLE {
            let now = self.buttons_mask & bit != 0;
            let was = prev_mask & bit != 0;
            if now != was {
                server.feed_event(InputEvent::GamepadButton {
                    pad,
                    button,
                    pressed: now,
                    strength: if now { 1.0 } else { 0.0 },
                });
            }
        }
        let norm_i16 = |v: i16| (v as f32 / 32767.0).clamp(-1.0, 1.0);
        let norm_u16 = |v: u16| (v as f32 / 65535.0).clamp(0.0, 1.0);
        server.feed_event(InputEvent::GamepadAxis { pad, axis: GamepadAxisId::LeftStickX, value: norm_i16(self.left_x) });
        server.feed_event(InputEvent::GamepadAxis { pad, axis: GamepadAxisId::LeftStickY, value: norm_i16(self.left_y) });
        server.feed_event(InputEvent::GamepadAxis { pad, axis: GamepadAxisId::RightStickX, value: norm_i16(self.right_x) });
        server.feed_event(InputEvent::GamepadAxis { pad, axis: GamepadAxisId::RightStickY, value: norm_i16(self.right_y) });
        let lt = norm_u16(self.left_trigger);
        let rt = norm_u16(self.right_trigger);
        server.feed_event(InputEvent::GamepadAxis { pad, axis: GamepadAxisId::LeftZ, value: lt });
        server.feed_event(InputEvent::GamepadAxis { pad, axis: GamepadAxisId::RightZ, value: rt });
        server.feed_event(InputEvent::GamepadButton { pad, button: GamepadButtonId::LeftTrigger2, pressed: lt > 0.15, strength: lt });
        server.feed_event(InputEvent::GamepadButton { pad, button: GamepadButtonId::RightTrigger2, pressed: rt > 0.15, strength: rt });
    }
}

/// Persisted controller binding profile stored as `controls.cfg` inside a game's folder.
#[derive(Clone, Debug, PartialEq)]
pub struct ControllerBinding {
    pub profile: String,
    pub deadzone: f32,
    pub sensitivity: f32,
    pub invert_y: bool,
    pub bindings: BTreeMap<String, Vec<String>>,
}

impl Default for ControllerBinding {
    fn default() -> Self {
        Self::fernbank_default()
    }
}

impl ControllerBinding {
    /// Default Fernbank Island keyboard + gamepad profile.
    pub fn fernbank_default() -> Self {
        let mut b = BTreeMap::new();
        b.insert("move_left".into(), vec!["key:KeyA".into(), "key:ArrowLeft".into(), "axis:LeftStickX:-".into()]);
        b.insert("move_right".into(), vec!["key:KeyD".into(), "key:ArrowRight".into(), "axis:LeftStickX:+".into()]);
        b.insert("move_forward".into(), vec!["key:KeyW".into(), "key:ArrowUp".into(), "axis:LeftStickY:+".into()]);
        b.insert("move_back".into(), vec!["key:KeyS".into(), "key:ArrowDown".into(), "axis:LeftStickY:-".into()]);
        b.insert("look_left".into(), vec!["axis:RightStickX:-".into()]);
        b.insert("look_right".into(), vec!["axis:RightStickX:+".into()]);
        b.insert("look_up".into(), vec!["axis:RightStickY:+".into()]);
        b.insert("look_down".into(), vec!["axis:RightStickY:-".into()]);
        b.insert("jump".into(), vec!["key:Space".into(), "pad:South".into()]);
        b.insert("crouch".into(), vec!["key:ControlLeft".into(), "pad:East".into()]);
        b.insert("sprint".into(), vec!["key:ShiftLeft".into(), "pad:LeftThumb".into()]);
        b.insert("jetpack".into(), vec!["key:KeyJ".into(), "pad:North".into()]);
        b.insert("wingsuit".into(), vec!["key:KeyF".into(), "pad:RightTrigger2".into()]);
        b.insert("interact".into(), vec!["key:KeyE".into(), "pad:West".into()]);
        b.insert("pause".into(), vec!["key:Escape".into(), "pad:Start".into()]);
        b.insert("fullscreen".into(), vec!["key_alt:Enter".into(), "key:F11".into(), "pad:Select".into()]);
        b.insert("weather_cycle".into(), vec!["key:Num4".into()]);
        b.insert("arena_fps".into(), vec!["key:Num7".into()]);
        b.insert("skate_plaza".into(), vec!["key:Num0".into()]);
        Self {
            profile: "fernbank-default".into(),
            deadzone: 0.12,
            sensitivity: 1.0,
            invert_y: false,
            bindings: b,
        }
    }

    pub fn remap(&mut self, action: &str, trigger_spec: &str) -> Result<(), &'static str> {
        if action.is_empty() || !action.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
            return Err("invalid action name");
        }
        let _ = parse_trigger_spec(trigger_spec)?;
        self.bindings.insert(action.to_string(), vec![trigger_spec.to_string()]);
        Ok(())
    }

    pub fn to_config_text(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "# Foreplay SexOS controller binding");
        let _ = writeln!(s, "profile={}", self.profile);
        let _ = writeln!(s, "deadzone={:.3}", self.deadzone);
        let _ = writeln!(s, "sensitivity={:.3}", self.sensitivity);
        let _ = writeln!(s, "invert_y={}", self.invert_y as u8);
        for (action, list) in &self.bindings {
            let _ = writeln!(s, "bind.{action}={}", list.join(","));
        }
        s
    }

    pub fn parse_config_text(text: &str) -> Result<Self, &'static str> {
        let mut cfg = Self::fernbank_default();
        for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            let (k, v) = line.split_once('=').ok_or("controller config line missing '='")?;
            let (k, v) = (k.trim(), v.trim());
            match k {
                "profile" => {
                    if v.is_empty() || v.len() > 48 || !v.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_') {
                        return Err("invalid controller profile name");
                    }
                    cfg.profile = v.to_string();
                }
                "deadzone" => {
                    let d: f32 = v.parse().map_err(|_| "invalid deadzone")?;
                    if !d.is_finite() || !(0.0..=0.9).contains(&d) {
                        return Err("deadzone out of range");
                    }
                    cfg.deadzone = d;
                }
                "sensitivity" => {
                    let s: f32 = v.parse().map_err(|_| "invalid sensitivity")?;
                    if !s.is_finite() || !(0.1..=4.0).contains(&s) {
                        return Err("sensitivity out of range");
                    }
                    cfg.sensitivity = s;
                }
                "invert_y" => cfg.invert_y = v == "1" || v == "true",
                _ if k.starts_with("bind.") => {
                    let action = &k[5..];
                    if action.is_empty() || !action.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                        return Err("invalid bind action");
                    }
                    let mut list = Vec::new();
                    for spec in v.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                        let _ = parse_trigger_spec(spec)?;
                        list.push(spec.to_string());
                    }
                    cfg.bindings.insert(action.to_string(), list);
                }
                _ => {}
            }
        }
        Ok(cfg)
    }

    pub fn to_input_map(&self) -> InputMap {
        let mut map = InputMap::new();
        for (action, list) in &self.bindings {
            map.add_action(action, self.deadzone);
            for spec in list {
                if let Ok(trig) = parse_trigger_spec(spec) {
                    map.bind(action, trig);
                }
            }
        }
        map
    }

    pub fn to_calibration(&self) -> StickCalibration {
        StickCalibration {
            multiplier: self.sensitivity,
            deadzone: self.deadzone,
            anti_deadzone: 0.0,
        }
    }
}

fn parse_trigger_spec(spec: &str) -> Result<InputTrigger, &'static str> {
    if let Some(name) = spec.strip_prefix("key:") {
        let key = KeyCode::from_name(name).ok_or("unknown key name")?;
        return Ok(InputTrigger::key(key));
    }
    if let Some(name) = spec.strip_prefix("key_alt:") {
        let key = KeyCode::from_name(name).ok_or("unknown alt key name")?;
        return Ok(InputTrigger::key_alt(key));
    }
    if let Some(name) = spec.strip_prefix("pad:") {
        let btn = GamepadButtonId::from_name(name).ok_or("unknown gamepad button")?;
        return Ok(InputTrigger::gamepad_button(None, btn));
    }
    if let Some(rest) = spec.strip_prefix("axis:") {
        let (axis_name, sign) = rest.split_once(':').ok_or("axis binding missing sign")?;
        let axis = GamepadAxisId::from_name(axis_name).ok_or("unknown gamepad axis")?;
        let direction = match sign {
            "+" => 1.0,
            "-" => -1.0,
            _ => return Err("axis sign must be '+' or '-'"),
        };
        return Ok(InputTrigger::gamepad_axis(None, axis, direction));
    }
    Err("unknown trigger binding prefix")
}

/// Convenience helper returning the default Fernbank [`InputMap`].
pub fn fernbank_input_map() -> InputMap {
    ControllerBinding::fernbank_default().to_input_map()
}
