// SPDX-License-Identifier: GPL-3.0-only
//! `SexInput` Zero-Drop Live Hotswap State Capsule.
//!
//! Pure-Rust `#![no_std]` zero-heap (fixed-capacity arrays, no `alloc`),
//! `#![forbid(unsafe_code)]`, pure-integer Q16.16 fixed-point (`+soft-float`
//! safe), zero external dependencies.
//!
//! Preserves live keyboard, pointer, touchpad, keymap-layer, and gesture/chord
//! state across a live `sexinput` binary hotswap:
//! - Monotonic `generation: u64`.
//! - Active keyboard modifier bitmask (`modifiers: u8`) and bounded
//!   `pressed_scancodes` table (`MAX_PRESSED_SCANCODES = 16`) with explicit
//!   stuck-key prevention policy ([`StuckKeyPolicy::AutoReleaseOnHydrate`] or
//!   [`StuckKeyPolicy::PreserveHeldKeys`]).
//! - Active `keymap_layer_id` (`0..MAX_KEYMAP_LAYERS`).
//! - Key repeat timing (`repeat_delay_ms`, `repeat_rate_ms`).
//! - Pointer sensitivity and acceleration in Q16.16 fixed-point
//!   (`pointer_sensitivity_q16`, `pointer_accel_q16`).
//! - Touchpad preferences (`touchpad_natural_scroll`, `touchpad_tap_to_click`).
//! - Active multi-touch gesture and keyboard chord state ([`ActiveGestureState`]).
//! - Deterministic little-endian binary codec (`SXIN` v1) sealed with a
//!   trailing FIPS 180-4 SHA-256 integrity tag verified in constant time.
//!
//! Compiles both inside `servers/sexinput` (`#![no_std]`, no global allocator)
//! and standalone on the host via `rustc --edition=2021 --test -D warnings`.

#![forbid(unsafe_code)]

/// Four-byte wire magic identifying a `SexInput` hotswap capsule (`"SXIN"`).
pub const CAPSULE_MAGIC: [u8; 4] = *b"SXIN";

/// Wire format version for [`InputHotswapState`].
pub const CAPSULE_VERSION: u16 = 1;

/// Fixed header length: `magic(4) + version(2) + reserved(2) + payload_len(4)`.
pub const HEADER_LEN: usize = 12;

/// Trailing FIPS 180-4 SHA-256 integrity tag length in bytes.
pub const INTEGRITY_TAG_LEN: usize = 32;

/// Maximum simultaneously held physical scancodes tracked across hotswap
/// (matches `keymap_layers::MAX_HELD_KEYS`).
pub const MAX_PRESSED_SCANCODES: usize = 16;

/// Maximum keymap layers (matches `keymap_layers::MAX_LAYERS`).
pub const MAX_KEYMAP_LAYERS: u8 = 8;

/// Maximum touchpad fingers tracked in an active gesture.
pub const MAX_GESTURE_FINGERS: u8 = 5;

/// Fixed-point 1.0 in Q16.16 (`65_536`).
pub const Q16_ONE: i32 = 1 << 16;

/// Minimum pointer sensitivity in Q16.16 (`0.25x`).
pub const MIN_SENSITIVITY_Q16: i32 = Q16_ONE / 4;

/// Maximum pointer sensitivity in Q16.16 (`4.0x`).
pub const MAX_SENSITIVITY_Q16: i32 = Q16_ONE * 4;

/// Minimum pointer acceleration factor in Q16.16 (`0.0x`, flat/linear).
pub const MIN_ACCEL_Q16: i32 = 0;

/// Maximum pointer acceleration factor in Q16.16 (`4.0x`).
pub const MAX_ACCEL_Q16: i32 = Q16_ONE * 4;

/// Minimum key repeat initial delay in milliseconds.
pub const MIN_REPEAT_DELAY_MS: u16 = 100;

/// Maximum key repeat initial delay in milliseconds.
pub const MAX_REPEAT_DELAY_MS: u16 = 2000;

/// Minimum key repeat interval in milliseconds.
pub const MIN_REPEAT_RATE_MS: u16 = 10;

/// Maximum key repeat interval in milliseconds.
pub const MAX_REPEAT_RATE_MS: u16 = 500;

/// Standard keyboard modifier bitmask constants (USB HID boot-protocol layout).
pub mod modifiers {
    pub const LCTRL: u8 = 1 << 0;
    pub const LSHIFT: u8 = 1 << 1;
    pub const LALT: u8 = 1 << 2;
    pub const LGUI: u8 = 1 << 3;
    pub const RCTRL: u8 = 1 << 4;
    pub const RSHIFT: u8 = 1 << 5;
    pub const RALT: u8 = 1 << 6;
    pub const RGUI: u8 = 1 << 7;
}

/// Fixed payload prefix before variable `pressed_scancodes` bytes:
/// `generation(8) + modifiers(1) + stuck_key_policy(1) + keymap_layer_id(1) + repeat_delay_ms(2) + repeat_rate_ms(2) + pointer_sensitivity_q16(4) + pointer_accel_q16(4) + touchpad_flags(1) + gesture_kind(1) + finger_count(1) + accum_dx_q16(4) + accum_dy_q16(4) + active_chord_mask(4) + chord_layer_id(1) + pressed_count(1) = 40`.
const PAYLOAD_FIXED_LEN: usize = 40;

/// Maximum serialized capsule size in bytes for fixed stack buffers.
pub const MAX_ENCODED_LEN: usize =
    HEADER_LEN + PAYLOAD_FIXED_LEN + MAX_PRESSED_SCANCODES + INTEGRITY_TAG_LEN;

/// Errors returned during `sexinput` hotswap state validation, encoding, or decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputHotswapError {
    /// Destination buffer is too small to hold the encoded capsule.
    BufferTooSmall { needed: usize, available: usize },
    /// Capsule header magic did not match [`CAPSULE_MAGIC`].
    InvalidMagic,
    /// Capsule schema version is unsupported.
    UnsupportedVersion(u16),
    /// Reserved header bytes were non-zero or payload length mismatched frame size.
    InvalidHeader,
    /// Encoded buffer ended before all declared bytes were read.
    TruncatedPayload,
    /// Encoded buffer contained unexpected trailing bytes past the integrity tag.
    TrailingBytes,
    /// Trailing SHA-256 integrity tag failed constant-time verification.
    IntegrityMismatch,
    /// Unknown [`StuckKeyPolicy`] discriminant.
    InvalidStuckKeyPolicy(u8),
    /// Unknown [`GestureKind`] discriminant.
    InvalidGestureKind(u8),
    /// Invalid touchpad flag bits set outside `0x03`.
    InvalidTouchpadFlags(u8),
    /// `pressed_count` exceeded [`MAX_PRESSED_SCANCODES`].
    TooManyPressedKeys(usize),
    /// Scancode `0x00` is invalid as a pressed key.
    InvalidScancode(u8),
    /// Duplicate scancode present in `pressed_scancodes`.
    DuplicateScancode(u8),
    /// `keymap_layer_id` or `chord_layer_id` is `>= MAX_KEYMAP_LAYERS`.
    InvalidLayerId(u8),
    /// `repeat_delay_ms` is outside [`MIN_REPEAT_DELAY_MS`]..=[`MAX_REPEAT_DELAY_MS`].
    RepeatDelayOutOfRange(u16),
    /// `repeat_rate_ms` is outside [`MIN_REPEAT_RATE_MS`]..=[`MAX_REPEAT_RATE_MS`].
    RepeatRateOutOfRange(u16),
    /// `pointer_sensitivity_q16` is outside [`MIN_SENSITIVITY_Q16`]..=[`MAX_SENSITIVITY_Q16`].
    SensitivityOutOfRange(i32),
    /// `pointer_accel_q16` is outside [`MIN_ACCEL_Q16`]..=[`MAX_ACCEL_Q16`].
    AccelOutOfRange(i32),
    /// Gesture `finger_count` is inconsistent with `gesture.kind`.
    InvalidGestureFingers { kind: GestureKind, finger_count: u8 },
}

/// Policy governing how currently held keys are handled when hydrating after a hotswap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum StuckKeyPolicy {
    /// Synthesize key-up events for all previously pressed keys and clear modifiers
    /// on hydration so no key can remain stuck if a physical release was missed.
    AutoReleaseOnHydrate = 0,
    /// Preserve held scancodes and modifier state seamlessly across the swap boundary.
    PreserveHeldKeys = 1,
}

impl StuckKeyPolicy {
    fn from_u8(v: u8) -> Result<Self, InputHotswapError> {
        match v {
            0 => Ok(Self::AutoReleaseOnHydrate),
            1 => Ok(Self::PreserveHeldKeys),
            other => Err(InputHotswapError::InvalidStuckKeyPolicy(other)),
        }
    }
}

/// Active multi-touch touchpad gesture classification preserved across hotswap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum GestureKind {
    None = 0,
    TwoFingerScroll = 1,
    PinchZoom = 2,
    ThreeFingerSwipe = 3,
    FourFingerSwipe = 4,
    TapDrag = 5,
}

impl GestureKind {
    fn from_u8(v: u8) -> Result<Self, InputHotswapError> {
        match v {
            0 => Ok(Self::None),
            1 => Ok(Self::TwoFingerScroll),
            2 => Ok(Self::PinchZoom),
            3 => Ok(Self::ThreeFingerSwipe),
            4 => Ok(Self::FourFingerSwipe),
            5 => Ok(Self::TapDrag),
            other => Err(InputHotswapError::InvalidGestureKind(other)),
        }
    }
}

/// Preserved multi-touch gesture and keyboard chord state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActiveGestureState {
    /// Active touchpad gesture type.
    pub kind: GestureKind,
    /// Active finger contact count (`0` when `kind == GestureKind::None`, `1..=5` otherwise).
    pub finger_count: u8,
    /// Accumulated horizontal gesture displacement in Q16.16 fixed-point.
    pub accum_dx_q16: i32,
    /// Accumulated vertical gesture displacement in Q16.16 fixed-point.
    pub accum_dy_q16: i32,
    /// Active keyboard chord bitmask (e.g. steno/combo chord keys currently latched).
    pub active_chord_mask: u32,
    /// Keymap layer associated with the active chord (`0..MAX_KEYMAP_LAYERS`).
    pub chord_layer_id: u8,
}

impl ActiveGestureState {
    /// Idle gesture/chord state.
    pub const fn idle() -> Self {
        Self {
            kind: GestureKind::None,
            finger_count: 0,
            accum_dx_q16: 0,
            accum_dy_q16: 0,
            active_chord_mask: 0,
            chord_layer_id: 0,
        }
    }
}

/// Zero-heap fixed-capacity live hotswap state for `servers/sexinput`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InputHotswapState {
    /// Monotonic hotswap generation counter.
    pub generation: u64,
    /// Active keyboard modifier bitmask (see [`modifiers`]).
    pub modifiers: u8,
    /// Stuck-key handling policy applied on hydration.
    pub stuck_key_policy: StuckKeyPolicy,
    /// Active keymap layer index (`0..MAX_KEYMAP_LAYERS`).
    pub keymap_layer_id: u8,
    /// Key repeat initial delay in milliseconds (`100..=2000`).
    pub repeat_delay_ms: u16,
    /// Key repeat interval in milliseconds (`10..=500`).
    pub repeat_rate_ms: u16,
    /// Pointer sensitivity in Q16.16 fixed-point (`0.25x..=4.0x`).
    pub pointer_sensitivity_q16: i32,
    /// Pointer acceleration in Q16.16 fixed-point (`0.0x..=4.0x`).
    pub pointer_accel_q16: i32,
    /// Touchpad natural scrolling enabled.
    pub touchpad_natural_scroll: bool,
    /// Touchpad tap-to-click enabled.
    pub touchpad_tap_to_click: bool,
    /// Active multi-touch gesture and keyboard chord state.
    pub gesture_state: ActiveGestureState,
    /// Number of valid entries in `pressed_scancodes[..pressed_count]`.
    pressed_count: usize,
    /// Bounded array of currently pressed PS/2 Set-1 scancodes.
    pressed_scancodes: [u8; MAX_PRESSED_SCANCODES],
}

impl InputHotswapState {
    /// Creates a default, valid `InputHotswapState` at the given generation.
    pub const fn new(generation: u64) -> Self {
        Self {
            generation,
            modifiers: 0,
            stuck_key_policy: StuckKeyPolicy::AutoReleaseOnHydrate,
            keymap_layer_id: 0,
            repeat_delay_ms: 300,
            repeat_rate_ms: 33,
            pointer_sensitivity_q16: Q16_ONE,
            pointer_accel_q16: Q16_ONE,
            touchpad_natural_scroll: true,
            touchpad_tap_to_click: true,
            gesture_state: ActiveGestureState::idle(),
            pressed_count: 0,
            pressed_scancodes: [0u8; MAX_PRESSED_SCANCODES],
        }
    }

    /// Returns the slice of currently pressed scancodes.
    pub fn pressed_scancodes(&self) -> &[u8] {
        &self.pressed_scancodes[..self.pressed_count]
    }

    /// Records a pressed scancode after checking bounds, non-zero, and uniqueness.
    pub fn push_pressed_scancode(&mut self, scancode: u8) -> Result<(), InputHotswapError> {
        if scancode == 0 {
            return Err(InputHotswapError::InvalidScancode(scancode));
        }
        if self.pressed_count >= MAX_PRESSED_SCANCODES {
            return Err(InputHotswapError::TooManyPressedKeys(
                self.pressed_count + 1,
            ));
        }
        for &existing in self.pressed_scancodes() {
            if existing == scancode {
                return Err(InputHotswapError::DuplicateScancode(scancode));
            }
        }
        self.pressed_scancodes[self.pressed_count] = scancode;
        self.pressed_count += 1;
        Ok(())
    }

    /// Applies [`Self::stuck_key_policy`] during post-hotswap hydration.
    ///
    /// - Under [`StuckKeyPolicy::AutoReleaseOnHydrate`], copies all held scancodes
    ///   into `out_releases`, clears `pressed_scancodes` and `modifiers`, and
    ///   returns the number of synthetic key-up scancodes to emit.
    /// - Under [`StuckKeyPolicy::PreserveHeldKeys`], keeps all held scancodes and
    ///   modifiers intact and returns `0`.
    pub fn resolve_stuck_keys(
        &mut self,
        out_releases: &mut [u8; MAX_PRESSED_SCANCODES],
    ) -> usize {
        match self.stuck_key_policy {
            StuckKeyPolicy::AutoReleaseOnHydrate => {
                let count = self.pressed_count;
                let mut i = 0usize;
                while i < count {
                    out_releases[i] = self.pressed_scancodes[i];
                    self.pressed_scancodes[i] = 0;
                    i += 1;
                }
                self.pressed_count = 0;
                self.modifiers = 0;
                count
            }
            StuckKeyPolicy::PreserveHeldKeys => 0,
        }
    }

    /// Returns the exact encoded wire length in bytes for this state.
    pub const fn encoded_len(&self) -> usize {
        HEADER_LEN + PAYLOAD_FIXED_LEN + self.pressed_count + INTEGRITY_TAG_LEN
    }

    /// Validates all ranges, layer IDs, scancode uniqueness, and gesture invariants.
    pub fn validate(&self) -> Result<(), InputHotswapError> {
        if self.keymap_layer_id >= MAX_KEYMAP_LAYERS {
            return Err(InputHotswapError::InvalidLayerId(self.keymap_layer_id));
        }
        if self.gesture_state.chord_layer_id >= MAX_KEYMAP_LAYERS {
            return Err(InputHotswapError::InvalidLayerId(
                self.gesture_state.chord_layer_id,
            ));
        }
        if self.repeat_delay_ms < MIN_REPEAT_DELAY_MS
            || self.repeat_delay_ms > MAX_REPEAT_DELAY_MS
        {
            return Err(InputHotswapError::RepeatDelayOutOfRange(
                self.repeat_delay_ms,
            ));
        }
        if self.repeat_rate_ms < MIN_REPEAT_RATE_MS || self.repeat_rate_ms > MAX_REPEAT_RATE_MS {
            return Err(InputHotswapError::RepeatRateOutOfRange(self.repeat_rate_ms));
        }
        if self.pointer_sensitivity_q16 < MIN_SENSITIVITY_Q16
            || self.pointer_sensitivity_q16 > MAX_SENSITIVITY_Q16
        {
            return Err(InputHotswapError::SensitivityOutOfRange(
                self.pointer_sensitivity_q16,
            ));
        }
        if self.pointer_accel_q16 < MIN_ACCEL_Q16 || self.pointer_accel_q16 > MAX_ACCEL_Q16 {
            return Err(InputHotswapError::AccelOutOfRange(self.pointer_accel_q16));
        }

        match self.gesture_state.kind {
            GestureKind::None => {
                if self.gesture_state.finger_count != 0 {
                    return Err(InputHotswapError::InvalidGestureFingers {
                        kind: self.gesture_state.kind,
                        finger_count: self.gesture_state.finger_count,
                    });
                }
            }
            active_kind => {
                if self.gesture_state.finger_count == 0
                    || self.gesture_state.finger_count > MAX_GESTURE_FINGERS
                {
                    return Err(InputHotswapError::InvalidGestureFingers {
                        kind: active_kind,
                        finger_count: self.gesture_state.finger_count,
                    });
                }
            }
        }

        if self.pressed_count > MAX_PRESSED_SCANCODES {
            return Err(InputHotswapError::TooManyPressedKeys(self.pressed_count));
        }
        let keys = self.pressed_scancodes();
        for i in 0..keys.len() {
            if keys[i] == 0 {
                return Err(InputHotswapError::InvalidScancode(0));
            }
            for j in (i + 1)..keys.len() {
                if keys[j] == keys[i] {
                    return Err(InputHotswapError::DuplicateScancode(keys[i]));
                }
            }
        }
        Ok(())
    }

    /// Encodes the validated state into `out` in canonical little-endian binary
    /// format (`SXIN` v1) with a trailing 32-byte FIPS 180-4 SHA-256 seal.
    pub fn encode(&self, out: &mut [u8]) -> Result<usize, InputHotswapError> {
        self.validate()?;
        let total_len = self.encoded_len();
        if out.len() < total_len {
            return Err(InputHotswapError::BufferTooSmall {
                needed: total_len,
                available: out.len(),
            });
        }

        let payload_len = PAYLOAD_FIXED_LEN + self.pressed_count;
        let mut cursor = 0usize;

        write_bytes(out, &mut cursor, &CAPSULE_MAGIC);
        write_u16_le(out, &mut cursor, CAPSULE_VERSION);
        write_u16_le(out, &mut cursor, 0u16);
        write_u32_le(out, &mut cursor, payload_len as u32);

        write_u64_le(out, &mut cursor, self.generation);
        write_u8(out, &mut cursor, self.modifiers);
        write_u8(out, &mut cursor, self.stuck_key_policy as u8);
        write_u8(out, &mut cursor, self.keymap_layer_id);
        write_u16_le(out, &mut cursor, self.repeat_delay_ms);
        write_u16_le(out, &mut cursor, self.repeat_rate_ms);
        write_i32_le(out, &mut cursor, self.pointer_sensitivity_q16);
        write_i32_le(out, &mut cursor, self.pointer_accel_q16);

        let touchpad_flags = (u8::from(self.touchpad_natural_scroll))
            | (u8::from(self.touchpad_tap_to_click) << 1);
        write_u8(out, &mut cursor, touchpad_flags);

        write_u8(out, &mut cursor, self.gesture_state.kind as u8);
        write_u8(out, &mut cursor, self.gesture_state.finger_count);
        write_i32_le(out, &mut cursor, self.gesture_state.accum_dx_q16);
        write_i32_le(out, &mut cursor, self.gesture_state.accum_dy_q16);
        write_u32_le(out, &mut cursor, self.gesture_state.active_chord_mask);
        write_u8(out, &mut cursor, self.gesture_state.chord_layer_id);
        write_u8(out, &mut cursor, self.pressed_count as u8);

        for &sc in self.pressed_scancodes() {
            write_u8(out, &mut cursor, sc);
        }

        let digest = sha256(&out[..cursor]);
        write_bytes(out, &mut cursor, &digest);
        Ok(cursor)
    }

    /// Decodes and verifies a binary `SXIN` v1 capsule from `buf`.
    pub fn decode(buf: &[u8]) -> Result<Self, InputHotswapError> {
        let min_len = HEADER_LEN + PAYLOAD_FIXED_LEN + INTEGRITY_TAG_LEN;
        if buf.len() < HEADER_LEN {
            return Err(InputHotswapError::TruncatedPayload);
        }

        if buf[0..4] != CAPSULE_MAGIC {
            return Err(InputHotswapError::InvalidMagic);
        }
        let version = u16::from_le_bytes([buf[4], buf[5]]);
        if version != CAPSULE_VERSION {
            return Err(InputHotswapError::UnsupportedVersion(version));
        }
        let reserved = u16::from_le_bytes([buf[6], buf[7]]);
        if reserved != 0 {
            return Err(InputHotswapError::InvalidHeader);
        }
        let payload_len = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize;

        if buf.len() < min_len {
            return Err(InputHotswapError::TruncatedPayload);
        }

        let expected_total = HEADER_LEN
            .checked_add(payload_len)
            .and_then(|v| v.checked_add(INTEGRITY_TAG_LEN))
            .ok_or(InputHotswapError::InvalidHeader)?;

        if buf.len() < expected_total {
            return Err(InputHotswapError::TruncatedPayload);
        }
        if buf.len() > expected_total {
            return Err(InputHotswapError::TrailingBytes);
        }

        let body_end = HEADER_LEN + payload_len;
        let expected_tag = sha256(&buf[..body_end]);
        let provided_tag = &buf[body_end..expected_total];
        if !ct_eq_32(&expected_tag, provided_tag) {
            return Err(InputHotswapError::IntegrityMismatch);
        }

        let mut cursor = HEADER_LEN;
        let generation = read_u64_le(buf, &mut cursor, body_end)?;
        let modifiers = read_u8(buf, &mut cursor, body_end)?;
        let stuck_key_policy = StuckKeyPolicy::from_u8(read_u8(buf, &mut cursor, body_end)?)?;
        let keymap_layer_id = read_u8(buf, &mut cursor, body_end)?;
        let repeat_delay_ms = read_u16_le(buf, &mut cursor, body_end)?;
        let repeat_rate_ms = read_u16_le(buf, &mut cursor, body_end)?;
        let pointer_sensitivity_q16 = read_i32_le(buf, &mut cursor, body_end)?;
        let pointer_accel_q16 = read_i32_le(buf, &mut cursor, body_end)?;

        let touchpad_flags = read_u8(buf, &mut cursor, body_end)?;
        if (touchpad_flags & !0x03) != 0 {
            return Err(InputHotswapError::InvalidTouchpadFlags(touchpad_flags));
        }
        let touchpad_natural_scroll = (touchpad_flags & 0x01) != 0;
        let touchpad_tap_to_click = (touchpad_flags & 0x02) != 0;

        let gesture_kind = GestureKind::from_u8(read_u8(buf, &mut cursor, body_end)?)?;
        let finger_count = read_u8(buf, &mut cursor, body_end)?;
        let accum_dx_q16 = read_i32_le(buf, &mut cursor, body_end)?;
        let accum_dy_q16 = read_i32_le(buf, &mut cursor, body_end)?;
        let active_chord_mask = read_u32_le(buf, &mut cursor, body_end)?;
        let chord_layer_id = read_u8(buf, &mut cursor, body_end)?;
        let pressed_count = read_u8(buf, &mut cursor, body_end)? as usize;

        if pressed_count > MAX_PRESSED_SCANCODES {
            return Err(InputHotswapError::TooManyPressedKeys(pressed_count));
        }
        if payload_len != PAYLOAD_FIXED_LEN + pressed_count {
            return Err(InputHotswapError::InvalidHeader);
        }

        let mut state = Self {
            generation,
            modifiers,
            stuck_key_policy,
            keymap_layer_id,
            repeat_delay_ms,
            repeat_rate_ms,
            pointer_sensitivity_q16,
            pointer_accel_q16,
            touchpad_natural_scroll,
            touchpad_tap_to_click,
            gesture_state: ActiveGestureState {
                kind: gesture_kind,
                finger_count,
                accum_dx_q16,
                accum_dy_q16,
                active_chord_mask,
                chord_layer_id,
            },
            pressed_count: 0,
            pressed_scancodes: [0u8; MAX_PRESSED_SCANCODES],
        };

        for _ in 0..pressed_count {
            let sc = read_u8(buf, &mut cursor, body_end)?;
            state.push_pressed_scancode(sc)?;
        }

        state.validate()?;
        Ok(state)
    }
}

// ── Binary cursor helpers (pure integer, no_std, zero-heap) ──

#[inline]
fn write_u8(out: &mut [u8], cursor: &mut usize, val: u8) {
    out[*cursor] = val;
    *cursor += 1;
}

#[inline]
fn write_u16_le(out: &mut [u8], cursor: &mut usize, val: u16) {
    let bytes = val.to_le_bytes();
    out[*cursor..*cursor + 2].copy_from_slice(&bytes);
    *cursor += 2;
}

#[inline]
fn write_u32_le(out: &mut [u8], cursor: &mut usize, val: u32) {
    let bytes = val.to_le_bytes();
    out[*cursor..*cursor + 4].copy_from_slice(&bytes);
    *cursor += 4;
}

#[inline]
fn write_i32_le(out: &mut [u8], cursor: &mut usize, val: i32) {
    let bytes = val.to_le_bytes();
    out[*cursor..*cursor + 4].copy_from_slice(&bytes);
    *cursor += 4;
}

#[inline]
fn write_u64_le(out: &mut [u8], cursor: &mut usize, val: u64) {
    let bytes = val.to_le_bytes();
    out[*cursor..*cursor + 8].copy_from_slice(&bytes);
    *cursor += 8;
}

#[inline]
fn write_bytes(out: &mut [u8], cursor: &mut usize, src: &[u8]) {
    out[*cursor..*cursor + src.len()].copy_from_slice(src);
    *cursor += src.len();
}

#[inline]
fn read_u8(buf: &[u8], cursor: &mut usize, limit: usize) -> Result<u8, InputHotswapError> {
    if *cursor + 1 > limit {
        return Err(InputHotswapError::TruncatedPayload);
    }
    let val = buf[*cursor];
    *cursor += 1;
    Ok(val)
}

#[inline]
fn read_u16_le(buf: &[u8], cursor: &mut usize, limit: usize) -> Result<u16, InputHotswapError> {
    if *cursor + 2 > limit {
        return Err(InputHotswapError::TruncatedPayload);
    }
    let val = u16::from_le_bytes([buf[*cursor], buf[*cursor + 1]]);
    *cursor += 2;
    Ok(val)
}

#[inline]
fn read_u32_le(buf: &[u8], cursor: &mut usize, limit: usize) -> Result<u32, InputHotswapError> {
    if *cursor + 4 > limit {
        return Err(InputHotswapError::TruncatedPayload);
    }
    let val = u32::from_le_bytes([
        buf[*cursor],
        buf[*cursor + 1],
        buf[*cursor + 2],
        buf[*cursor + 3],
    ]);
    *cursor += 4;
    Ok(val)
}

#[inline]
fn read_i32_le(buf: &[u8], cursor: &mut usize, limit: usize) -> Result<i32, InputHotswapError> {
    if *cursor + 4 > limit {
        return Err(InputHotswapError::TruncatedPayload);
    }
    let val = i32::from_le_bytes([
        buf[*cursor],
        buf[*cursor + 1],
        buf[*cursor + 2],
        buf[*cursor + 3],
    ]);
    *cursor += 4;
    Ok(val)
}

#[inline]
fn read_u64_le(buf: &[u8], cursor: &mut usize, limit: usize) -> Result<u64, InputHotswapError> {
    if *cursor + 8 > limit {
        return Err(InputHotswapError::TruncatedPayload);
    }
    let val = u64::from_le_bytes([
        buf[*cursor],
        buf[*cursor + 1],
        buf[*cursor + 2],
        buf[*cursor + 3],
        buf[*cursor + 4],
        buf[*cursor + 5],
        buf[*cursor + 6],
        buf[*cursor + 7],
    ]);
    *cursor += 8;
    Ok(val)
}

#[inline]
fn ct_eq_32(a: &[u8; 32], b: &[u8]) -> bool {
    if b.len() != 32 {
        return false;
    }
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

// ── Pure-integer zero-heap FIPS 180-4 SHA-256 ──

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Computes the FIPS 180-4 SHA-256 digest of `data` using zero heap allocation.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];

    let mut offset = 0usize;
    while offset + 64 <= data.len() {
        let mut block = [0u8; 64];
        block.copy_from_slice(&data[offset..offset + 64]);
        sha256_compress(&mut h, &block);
        offset += 64;
    }

    let rem = data.len() - offset;
    let bit_len = (data.len() as u64) * 8;
    let mut final_block = [0u8; 64];
    final_block[..rem].copy_from_slice(&data[offset..]);
    final_block[rem] = 0x80;

    if rem >= 56 {
        sha256_compress(&mut h, &final_block);
        final_block = [0u8; 64];
    }
    final_block[56..64].copy_from_slice(&bit_len.to_be_bytes());
    sha256_compress(&mut h, &final_block);

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn sha256_compress(h: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for i in 0..16 {
        w[i] = u32::from_be_bytes([
            block[i * 4],
            block[i * 4 + 1],
            block[i * 4 + 2],
            block[i * 4 + 3],
        ]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = hh
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        hh = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    h[0] = h[0].wrapping_add(a);
    h[1] = h[1].wrapping_add(b);
    h[2] = h[2].wrapping_add(c);
    h[3] = h[3].wrapping_add(d);
    h[4] = h[4].wrapping_add(e);
    h[5] = h[5].wrapping_add(f);
    h[6] = h[6].wrapping_add(g);
    h[7] = h[7].wrapping_add(hh);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_encode_decode_preserves_full_input_state() {
        let mut state = InputHotswapState::new(14);
        state.modifiers = modifiers::LCTRL | modifiers::LSHIFT;
        state.stuck_key_policy = StuckKeyPolicy::PreserveHeldKeys;
        state.keymap_layer_id = 2;
        state.repeat_delay_ms = 250;
        state.repeat_rate_ms = 25;
        state.pointer_sensitivity_q16 = (Q16_ONE * 3) / 2; // 1.5x
        state.pointer_accel_q16 = (Q16_ONE * 5) / 4; // 1.25x
        state.touchpad_natural_scroll = false;
        state.touchpad_tap_to_click = true;
        state.gesture_state = ActiveGestureState {
            kind: GestureKind::ThreeFingerSwipe,
            finger_count: 3,
            accum_dx_q16: -42 * Q16_ONE,
            accum_dy_q16: 12 * Q16_ONE,
            active_chord_mask: 0x0003_0005,
            chord_layer_id: 1,
        };
        state.push_pressed_scancode(0x1D).unwrap(); // LCTRL
        state.push_pressed_scancode(0x2A).unwrap(); // LSHIFT
        state.push_pressed_scancode(0x1E).unwrap(); // A

        let mut buf = [0u8; MAX_ENCODED_LEN];
        let written = state.encode(&mut buf).unwrap();
        assert_eq!(written, state.encoded_len());
        assert_eq!(&buf[0..4], b"SXIN");

        let decoded = InputHotswapState::decode(&buf[..written]).unwrap();
        assert_eq!(decoded, state);
        assert_eq!(decoded.pressed_scancodes(), &[0x1D, 0x2A, 0x1E]);
    }

    #[test]
    fn stuck_key_auto_release_emits_all_held_scancodes_and_clears_modifiers() {
        let mut state = InputHotswapState::new(3);
        state.modifiers = modifiers::LALT | modifiers::LGUI;
        state.stuck_key_policy = StuckKeyPolicy::AutoReleaseOnHydrate;
        state.push_pressed_scancode(0x38).unwrap();
        state.push_pressed_scancode(0x5B).unwrap();
        state.push_pressed_scancode(0x0F).unwrap();

        let mut releases = [0u8; MAX_PRESSED_SCANCODES];
        let n = state.resolve_stuck_keys(&mut releases);
        assert_eq!(n, 3);
        assert_eq!(&releases[..n], &[0x38, 0x5B, 0x0F]);
        assert!(state.pressed_scancodes().is_empty());
        assert_eq!(state.modifiers, 0);
    }

    #[test]
    fn stuck_key_preserve_policy_retains_held_keys_and_modifiers() {
        let mut state = InputHotswapState::new(4);
        state.modifiers = modifiers::RSHIFT;
        state.stuck_key_policy = StuckKeyPolicy::PreserveHeldKeys;
        state.push_pressed_scancode(0x36).unwrap();
        state.push_pressed_scancode(0x20).unwrap();

        let mut releases = [0u8; MAX_PRESSED_SCANCODES];
        let n = state.resolve_stuck_keys(&mut releases);
        assert_eq!(n, 0);
        assert_eq!(state.pressed_scancodes(), &[0x36, 0x20]);
        assert_eq!(state.modifiers, modifiers::RSHIFT);
    }

    #[test]
    fn max_capacity_16_pressed_scancodes_and_overflow_rejection() {
        let mut state = InputHotswapState::new(8);
        for i in 1..=(MAX_PRESSED_SCANCODES as u8) {
            state.push_pressed_scancode(i).unwrap();
        }
        assert_eq!(
            state.push_pressed_scancode(0x30),
            Err(InputHotswapError::TooManyPressedKeys(17))
        );

        let mut buf = [0u8; MAX_ENCODED_LEN];
        let written = state.encode(&mut buf).unwrap();
        assert_eq!(written, MAX_ENCODED_LEN);
        let decoded = InputHotswapState::decode(&buf[..written]).unwrap();
        assert_eq!(decoded, state);
    }

    #[test]
    fn rejects_zero_and_duplicate_scancodes() {
        let mut state = InputHotswapState::new(1);
        assert_eq!(
            state.push_pressed_scancode(0),
            Err(InputHotswapError::InvalidScancode(0))
        );
        state.push_pressed_scancode(0x1E).unwrap();
        assert_eq!(
            state.push_pressed_scancode(0x1E),
            Err(InputHotswapError::DuplicateScancode(0x1E))
        );
    }

    #[test]
    fn validates_layers_repeat_timing_and_q16_pointer_bounds() {
        let mut s = InputHotswapState::new(2);
        s.keymap_layer_id = MAX_KEYMAP_LAYERS;
        assert_eq!(s.validate(), Err(InputHotswapError::InvalidLayerId(8)));

        let mut s = InputHotswapState::new(2);
        s.repeat_delay_ms = 50;
        assert_eq!(
            s.validate(),
            Err(InputHotswapError::RepeatDelayOutOfRange(50))
        );

        let mut s = InputHotswapState::new(2);
        s.repeat_rate_ms = 5;
        assert_eq!(s.validate(), Err(InputHotswapError::RepeatRateOutOfRange(5)));

        let mut s = InputHotswapState::new(2);
        s.pointer_sensitivity_q16 = MIN_SENSITIVITY_Q16 - 1;
        assert_eq!(
            s.validate(),
            Err(InputHotswapError::SensitivityOutOfRange(
                MIN_SENSITIVITY_Q16 - 1
            ))
        );

        let mut s = InputHotswapState::new(2);
        s.pointer_accel_q16 = MAX_ACCEL_Q16 + 1;
        assert_eq!(
            s.validate(),
            Err(InputHotswapError::AccelOutOfRange(MAX_ACCEL_Q16 + 1))
        );
    }

    #[test]
    fn validates_gesture_finger_count_invariants() {
        let mut s = InputHotswapState::new(5);
        s.gesture_state.kind = GestureKind::None;
        s.gesture_state.finger_count = 2;
        assert_eq!(
            s.validate(),
            Err(InputHotswapError::InvalidGestureFingers {
                kind: GestureKind::None,
                finger_count: 2
            })
        );

        let mut s = InputHotswapState::new(5);
        s.gesture_state.kind = GestureKind::PinchZoom;
        s.gesture_state.finger_count = 0;
        assert_eq!(
            s.validate(),
            Err(InputHotswapError::InvalidGestureFingers {
                kind: GestureKind::PinchZoom,
                finger_count: 0
            })
        );

        let mut s = InputHotswapState::new(5);
        s.gesture_state.kind = GestureKind::FourFingerSwipe;
        s.gesture_state.finger_count = 6;
        assert_eq!(
            s.validate(),
            Err(InputHotswapError::InvalidGestureFingers {
                kind: GestureKind::FourFingerSwipe,
                finger_count: 6
            })
        );
    }

    #[test]
    fn rejects_invalid_magic_version_buffer_size_truncation_and_trailing() {
        let state = InputHotswapState::new(9);
        let mut tiny = [0u8; 16];
        assert_eq!(
            state.encode(&mut tiny),
            Err(InputHotswapError::BufferTooSmall {
                needed: state.encoded_len(),
                available: 16
            })
        );

        let mut buf = [0u8; MAX_ENCODED_LEN];
        let written = state.encode(&mut buf).unwrap();

        let mut bad_magic = [0u8; MAX_ENCODED_LEN];
        bad_magic[..written].copy_from_slice(&buf[..written]);
        bad_magic[3] = b'X';
        assert_eq!(
            InputHotswapState::decode(&bad_magic[..written]),
            Err(InputHotswapError::InvalidMagic)
        );

        let mut bad_ver = [0u8; MAX_ENCODED_LEN];
        bad_ver[..written].copy_from_slice(&buf[..written]);
        bad_ver[4..6].copy_from_slice(&99u16.to_le_bytes());
        assert_eq!(
            InputHotswapState::decode(&bad_ver[..written]),
            Err(InputHotswapError::UnsupportedVersion(99))
        );

        assert_eq!(
            InputHotswapState::decode(&buf[..written - 1]),
            Err(InputHotswapError::TruncatedPayload)
        );

        let mut trailing = [0u8; MAX_ENCODED_LEN + 1];
        trailing[..written].copy_from_slice(&buf[..written]);
        trailing[written] = 0xAA;
        assert_eq!(
            InputHotswapState::decode(&trailing[..written + 1]),
            Err(InputHotswapError::TrailingBytes)
        );
    }

    #[test]
    fn detects_payload_tamper_via_sha256_seal() {
        let mut state = InputHotswapState::new(12);
        state.keymap_layer_id = 3;
        state.push_pressed_scancode(0x1C).unwrap();

        let mut buf = [0u8; MAX_ENCODED_LEN];
        let written = state.encode(&mut buf).unwrap();

        buf[HEADER_LEN + 10] ^= 0x80;
        assert_eq!(
            InputHotswapState::decode(&buf[..written]),
            Err(InputHotswapError::IntegrityMismatch)
        );
    }

    #[test]
    fn sha256_matches_empty_string_nist_vector() {
        let digest = sha256(b"");
        let expected: [u8; 32] = [
            0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14, 0x9a, 0xfb, 0xf4, 0xc8, 0x99, 0x6f,
            0xb9, 0x24, 0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c, 0xa4, 0x95, 0x99, 0x1b,
            0x78, 0x52, 0xb8, 0x55,
        ];
        assert_eq!(digest, expected);
    }
}
