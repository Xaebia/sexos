// SPDX-License-Identifier: GPL-3.0-only
//! AlienFX keyboard & chassis USB HID LED controller (`187c:0550` on Alienware x17 R1).
//!
//! Pure `#![no_std]` packet serializer and state tracker with strict bounds validation.
//! The x17 R1 exposes its Alienware ELC (Extended Lighting Controller) on USB HID
//! `0x187c:0550` (`descriptor_bytes=25`), driven via HID `SET_REPORT` control transfers
//! (`bmRequestType=0x21, bRequest=0x09`) using fixed 33-byte zero-padded packets.

/// Alienware USB Vendor ID (`0x187c`).
pub const VENDOR_ALIENWARE: u16 = 0x187c;
/// Alienware x17 R1 ELC (AlienFX) Product ID (`0x0550`).
pub const PRODUCT_X17_ELC: u16 = 0x0550;
/// Known Alienware Gen4/Gen5 ELC HID lighting controller product IDs.
pub const ELC_PRODUCTS: [u16; 3] = [0x0550, 0x0551, 0x0552];

/// Fixed HID report packet length (1-byte report ID `0x03` + 32-byte ELC frame).
pub const PACKET_LEN: usize = 33;
/// HID report ID used by AlienFX ELC commands.
pub const REPORT_ID: u8 = 0x03;
/// HID `SET_REPORT` Output report type (`0x02`).
pub const REPORT_TYPE_OUTPUT: u8 = 0x02;

/// Maximum addressable AlienFX zones on the x17 R1 chassis/keyboard (`0..=7`).
pub const MAX_ZONES: u8 = 8;
/// Convenience zone bitmask targeting all 8 zones.
pub const ZONE_ALL_MASK: u8 = 0xFF;
/// Maximum validated brightness percentage (`0..=100`).
pub const MAX_BRIGHTNESS: u8 = 100;
/// Minimum breathing cycle duration (ms) accepted by hardware.
pub const MIN_TEMPO_MS: u16 = 200;
/// Maximum breathing cycle duration (ms) accepted by hardware.
pub const MAX_TEMPO_MS: u16 = 10_000;

/// ELC command opcodes inside report byte 1.
pub const CMD_RESET: u8 = 0x20;
pub const CMD_SET_ZONE_EFFECT: u8 = 0x21;
pub const CMD_APPLY: u8 = 0x23;
pub const CMD_SET_DIM: u8 = 0x24;

/// Effect mode tags inside report byte 2 for [`CMD_SET_ZONE_EFFECT`].
pub const MODE_OFF: u8 = 0x00;
pub const MODE_STATIC: u8 = 0x01;
pub const MODE_BREATHING: u8 = 0x02;

/// Returns `true` when `(vendor, product)` matches a known AlienFX HID controller.
pub const fn is_alienfx(vendor: u16, product: u16) -> bool {
    if vendor != VENDOR_ALIENWARE {
        return false;
    }
    let mut i = 0;
    while i < ELC_PRODUCTS.len() {
        if ELC_PRODUCTS[i] == product {
            return true;
        }
        i += 1;
    }
    false
}

/// 24-bit RGB color for an AlienFX lighting zone.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rgb {
    pub r: u8,
    pub g: u8,
    pub b: u8,
}

impl Rgb {
    pub const fn new(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b }
    }
}

/// Supported per-zone lighting effects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effect {
    Off,
    Static { color: Rgb },
    Breathing { primary: Rgb, secondary: Rgb, tempo_ms: u16 },
}

impl Default for Effect {
    fn default() -> Self {
        Self::Off
    }
}

/// Validation and serialization errors for AlienFX packets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlienFxError {
    EmptyZoneMask,
    ZoneOutOfRange(u8),
    BrightnessOutOfRange(u8),
    TempoOutOfRange(u16),
    BufferTooSmall { need: usize, have: usize },
}

/// Validated 33-byte HID `SET_REPORT` packet ready for USB EP0 control transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HidPacket {
    pub report_id: u8,
    pub report_type: u8,
    pub bytes: [u8; PACKET_LEN],
}

impl HidPacket {
    /// USB `bmRequestType` for HID class interface-directed Host-to-Device control transfer.
    pub const fn bm_request_type(&self) -> u8 {
        0x21
    }

    /// USB `bRequest` for HID `SET_REPORT`.
    pub const fn b_request(&self) -> u8 {
        0x09
    }

    /// USB `wValue` encoding `(report_type << 8) | report_id`.
    pub const fn w_value(&self) -> u16 {
        ((self.report_type as u16) << 8) | (self.report_id as u16)
    }
}

pub const fn validate_zone_mask(mask: u8) -> Result<u8, AlienFxError> {
    if mask == 0 {
        Err(AlienFxError::EmptyZoneMask)
    } else {
        Ok(mask)
    }
}

pub const fn validate_zone_id(zone: u8) -> Result<u8, AlienFxError> {
    if zone >= MAX_ZONES {
        Err(AlienFxError::ZoneOutOfRange(zone))
    } else {
        Ok(zone)
    }
}

pub const fn validate_brightness(brightness: u8) -> Result<u8, AlienFxError> {
    if brightness > MAX_BRIGHTNESS {
        Err(AlienFxError::BrightnessOutOfRange(brightness))
    } else {
        Ok(brightness)
    }
}

pub const fn validate_effect(effect: Effect) -> Result<(), AlienFxError> {
    match effect {
        Effect::Off | Effect::Static { .. } => Ok(()),
        Effect::Breathing { tempo_ms, .. } => {
            if tempo_ms < MIN_TEMPO_MS || tempo_ms > MAX_TEMPO_MS {
                Err(AlienFxError::TempoOutOfRange(tempo_ms))
            } else {
                Ok(())
            }
        }
    }
}

fn prepare_out(out: &mut [u8]) -> Result<(), AlienFxError> {
    if out.len() < PACKET_LEN {
        return Err(AlienFxError::BufferTooSmall {
            need: PACKET_LEN,
            have: out.len(),
        });
    }
    out[..PACKET_LEN].fill(0);
    out[0] = REPORT_ID;
    Ok(())
}

/// Serializes an ELC controller reset command (`33` bytes) into `out`.
pub fn serialize_reset(out: &mut [u8]) -> Result<usize, AlienFxError> {
    prepare_out(out)?;
    out[1] = CMD_RESET;
    Ok(PACKET_LEN)
}

/// Serializes a brightness/dim packet for `zone_mask` (`brightness` in `0..=100`).
pub fn serialize_dim(zone_mask: u8, brightness: u8, out: &mut [u8]) -> Result<usize, AlienFxError> {
    let mask = validate_zone_mask(zone_mask)?;
    let level = validate_brightness(brightness)?;
    prepare_out(out)?;
    out[1] = CMD_SET_DIM;
    out[2] = mask;
    out[3] = level;
    Ok(PACKET_LEN)
}

/// Serializes a per-zone color/effect packet (`Off`, `Static`, or `Breathing`) into `out`.
pub fn serialize_zone_effect(zone: u8, effect: Effect, out: &mut [u8]) -> Result<usize, AlienFxError> {
    let zone = validate_zone_id(zone)?;
    validate_effect(effect)?;
    prepare_out(out)?;
    out[1] = CMD_SET_ZONE_EFFECT;
    out[3] = zone;
    match effect {
        Effect::Off => {
            out[2] = MODE_OFF;
        }
        Effect::Static { color } => {
            out[2] = MODE_STATIC;
            out[4] = color.r;
            out[5] = color.g;
            out[6] = color.b;
        }
        Effect::Breathing {
            primary,
            secondary,
            tempo_ms,
        } => {
            out[2] = MODE_BREATHING;
            out[4] = primary.r;
            out[5] = primary.g;
            out[6] = primary.b;
            out[7] = secondary.r;
            out[8] = secondary.g;
            out[9] = secondary.b;
            let t = tempo_ms.to_le_bytes();
            out[10] = t[0];
            out[11] = t[1];
        }
    }
    Ok(PACKET_LEN)
}

/// Serializes an apply/commit packet for `zone_mask`.
pub fn serialize_apply(zone_mask: u8, out: &mut [u8]) -> Result<usize, AlienFxError> {
    let mask = validate_zone_mask(zone_mask)?;
    prepare_out(out)?;
    out[1] = CMD_APPLY;
    out[2] = mask;
    Ok(PACKET_LEN)
}

fn packet_from<F>(fill: F) -> Result<HidPacket, AlienFxError>
where
    F: FnOnce(&mut [u8]) -> Result<usize, AlienFxError>,
{
    let mut bytes = [0u8; PACKET_LEN];
    let _ = fill(&mut bytes)?;
    Ok(HidPacket {
        report_id: REPORT_ID,
        report_type: REPORT_TYPE_OUTPUT,
        bytes,
    })
}

/// Stateful AlienFX controller bound to one USB slot and HID interface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AlienFxController {
    pub slot: u32,
    pub iface: u8,
    pub brightness: u8,
    pub sleeping: bool,
    pub active_mask: u8,
    pub zones: [Effect; MAX_ZONES as usize],
}

impl AlienFxController {
    pub const fn new(slot: u32, iface: u8) -> Self {
        Self {
            slot,
            iface,
            brightness: MAX_BRIGHTNESS,
            sleeping: false,
            active_mask: 0,
            zones: [Effect::Off; MAX_ZONES as usize],
        }
    }

    pub fn set_zone(&mut self, zone: u8, effect: Effect) -> Result<HidPacket, AlienFxError> {
        let pkt = packet_from(|buf| serialize_zone_effect(zone, effect, buf))?;
        self.zones[zone as usize] = effect;
        if matches!(effect, Effect::Off) {
            self.active_mask &= !(1u8 << zone);
        } else {
            self.active_mask |= 1u8 << zone;
        }
        Ok(pkt)
    }

    pub fn set_brightness(&mut self, zone_mask: u8, brightness: u8) -> Result<HidPacket, AlienFxError> {
        let pkt = packet_from(|buf| serialize_dim(zone_mask, brightness, buf))?;
        self.brightness = brightness;
        Ok(pkt)
    }

    pub fn apply(&self, zone_mask: u8) -> Result<HidPacket, AlienFxError> {
        packet_from(|buf| serialize_apply(zone_mask, buf))
    }

    pub fn reset(&mut self) -> Result<HidPacket, AlienFxError> {
        let pkt = packet_from(serialize_reset)?;
        self.zones = [Effect::Off; MAX_ZONES as usize];
        self.active_mask = 0;
        Ok(pkt)
    }

    /// Dims all zones to 0 on sleep without overwriting the user's configured `brightness`.
    pub fn sleep_dim(&mut self) -> Result<Option<HidPacket>, AlienFxError> {
        if self.sleeping {
            return Ok(None);
        }
        self.sleeping = true;
        let pkt = packet_from(|buf| serialize_dim(ZONE_ALL_MASK, 0, buf))?;
        Ok(Some(pkt))
    }

    /// Restores the configured `brightness` when waking from sleep.
    pub fn wake_restore(&mut self) -> Result<Option<HidPacket>, AlienFxError> {
        if !self.sleeping {
            return Ok(None);
        }
        self.sleeping = false;
        let level = self.brightness;
        let pkt = packet_from(|buf| serialize_dim(ZONE_ALL_MASK, level, buf))?;
        Ok(Some(pkt))
    }
}
