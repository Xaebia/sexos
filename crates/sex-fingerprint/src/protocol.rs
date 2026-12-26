// SPDX-License-Identifier: GPL-3.0-only
//! USB bulk/interrupt biometric protocol drivers for Goodix, Synaptics, and Elan sensors.
//!
//! Supported hardware USB IDs & studied Linux `libfprint` driver provenance:
//! - Goodix `0x27c6:0x538d, 0x533c, 0x530c, 0x532d, 0x5395, 0x5385, 0x55b4, 0x55a4, 0x5503, 0x5584`
//!   (studied Linux `libfprint` `drivers/goodixmoc/`: MOC 55xx/53xx & image framing)
//! - Synaptics Prometheus / Metallica `0x06cb:0x00bd, 0x00df, 0x009a, 0x00fc, 0x00f9`
//!   (studied Linux `libfprint` `drivers/synaptics/`: VCSFW/Prometheus Match-on-Chip)
//! - ELAN `0x04f3:0x0c4b, 0x0c58, 0x0c6e, 0x0c4c, 0x0c5e, 0x0c00`
//!   (studied Linux `libfprint` `drivers/elanmoc/` & `drivers/elan.c`: MOC & raw image)
//!
//! Policy: when `SensorModel::supports_moc` is true, SexOS prefers hardware
//! Match-on-Chip (`MatchMode::MatchOnChip`) over host-side template matching.

use alloc::vec::Vec;

/// Supported laptop fingerprint sensor vendor families.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SensorFamily {
    Goodix,
    Synaptics,
    Elan,
}

impl SensorFamily {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Goodix => "goodix",
            Self::Synaptics => "synaptics",
            Self::Elan => "elan",
        }
    }
}

/// Preferred biometric matching mode for an attached reader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatchMode {
    /// Hardware Match-on-Chip (templates sealed inside reader's secure element).
    MatchOnChip,
    /// Host-side minutiae template matching (`Leeloo` keychain-sealed storage only).
    HostTemplate,
}

/// Capabilities reported for an attached USB biometric sensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SensorCaps {
    pub supports_moc: bool,
    pub preferred_mode: MatchMode,
    pub max_moc_slots: u8,
}

/// Hardware identification and USB endpoint defaults for a known sensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SensorModel {
    pub vendor: u16,
    pub product: u16,
    pub family: SensorFamily,
    pub name: &'static str,
    pub width: u16,
    pub height: u16,
    pub bulk_out_ep: u8,
    pub bulk_in_ep: u8,
    pub intr_in_ep: Option<u8>,
    pub supports_moc: bool,
}

/// Identify a USB fingerprint reader by `(vendor, product)`.
pub fn identify(vendor: u16, product: u16) -> Option<SensorModel> {
    match (vendor, product) {
        // Goodix 53xx / 55xx series (Dell XPS, Lenovo ThinkPad, Framework, etc.)
        (0x27c6, 0x538d | 0x533c | 0x530c | 0x532d | 0x5395 | 0x5385) => Some(SensorModel {
            vendor,
            product,
            family: SensorFamily::Goodix,
            name: "Goodix Milan 53xx Fingerprint Sensor",
            width: 88,
            height: 108,
            bulk_out_ep: 0x01,
            bulk_in_ep: 0x82,
            intr_in_ep: None,
            supports_moc: false,
        }),
        (0x27c6, 0x55b4 | 0x55a4 | 0x5503 | 0x5584) => Some(SensorModel {
            vendor,
            product,
            family: SensorFamily::Goodix,
            name: "Goodix GX 55xx Fingerprint Sensor",
            width: 96,
            height: 96,
            bulk_out_ep: 0x01,
            bulk_in_ep: 0x82,
            intr_in_ep: None,
            supports_moc: true,
        }),
        (0x27c6, p) if (p & 0xFF00) == 0x5300 => Some(SensorModel {
            vendor,
            product,
            family: SensorFamily::Goodix,
            name: "Goodix 53xx Fingerprint Sensor",
            width: 88,
            height: 108,
            bulk_out_ep: 0x01,
            bulk_in_ep: 0x82,
            intr_in_ep: None,
            supports_moc: false,
        }),
        (0x27c6, p) if (p & 0xFF00) == 0x5500 => Some(SensorModel {
            vendor,
            product,
            family: SensorFamily::Goodix,
            name: "Goodix 55xx Fingerprint Sensor",
            width: 96,
            height: 96,
            bulk_out_ep: 0x01,
            bulk_in_ep: 0x82,
            intr_in_ep: None,
            supports_moc: true,
        }),
        // Synaptics Prometheus / MIS sensors (ThinkPad X1/T/P series, HP EliteBook)
        (0x06cb, 0x00bd) => Some(SensorModel {
            vendor,
            product,
            family: SensorFamily::Synaptics,
            name: "Synaptics Prometheus MIS Touch Fingerprint Reader",
            width: 80,
            height: 208,
            bulk_out_ep: 0x01,
            bulk_in_ep: 0x81,
            intr_in_ep: Some(0x83),
            supports_moc: true,
        }),
        (0x06cb, 0x00df | 0x009a | 0x00fc | 0x00f9) => Some(SensorModel {
            vendor,
            product,
            family: SensorFamily::Synaptics,
            name: "Synaptics Metallica/Prometheus Fingerprint Reader",
            width: 80,
            height: 160,
            bulk_out_ep: 0x01,
            bulk_in_ep: 0x81,
            intr_in_ep: Some(0x83),
            supports_moc: true,
        }),
        // Elan MOC sensors (ASUS, Acer, Lenovo, Dell) vs raw image 0x0c00
        (0x04f3, 0x0c4b | 0x0c58 | 0x0c6e | 0x0c4c | 0x0c5e) => Some(SensorModel {
            vendor,
            product,
            family: SensorFamily::Elan,
            name: "ELAN MOC USB Fingerprint Sensor",
            width: 96,
            height: 96,
            bulk_out_ep: 0x01,
            bulk_in_ep: 0x82,
            intr_in_ep: Some(0x83),
            supports_moc: true,
        }),
        (0x04f3, 0x0c00) => Some(SensorModel {
            vendor,
            product,
            family: SensorFamily::Elan,
            name: "ELAN USB Fingerprint Sensor",
            width: 96,
            height: 96,
            bulk_out_ep: 0x01,
            bulk_in_ep: 0x82,
            intr_in_ep: Some(0x83),
            supports_moc: false,
        }),
        _ => None,
    }
}

/// Errors produced by biometric sensor transport or protocol handling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FingerprintError {
    UnsupportedDevice,
    InvalidState,
    MalformedPacket,
    ChecksumMismatch,
    DeviceFault(u16),
    LowQualityImage,
    Timeout,
    NotEnrolled,
    EnrollmentIncomplete,
    EnrollmentConflict,
    InvalidDimensions,
}

/// Driver lifecycle state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DriverState {
    Uninitialized,
    Initializing { step: u8 },
    Ready,
    WaitingFinger,
    Capturing,
    Error(FingerprintError),
}

/// A USB transfer operation requested by the protocol state machine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UsbTransfer {
    BulkOut { ep: u8, data: Vec<u8> },
    BulkIn { ep: u8, max_len: usize },
    InterruptIn { ep: u8, max_len: usize },
}

/// Outcome of polling for finger presence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FingerEvent {
    Absent,
    Present,
    Retry,
}

/// Captured raw 8-bit grayscale sensor image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawImage {
    pub width: u16,
    pub height: u16,
    pub pixels: Vec<u8>,
}

/// Image quality metrics computed over a captured sensor frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageQuality {
    pub score: u8,
    pub coverage_pct: u8,
    pub contrast: u8,
}

impl RawImage {
    /// Validate dimensions and compute coverage/contrast quality score (`0..=100`).
    pub fn quality(&self) -> Result<ImageQuality, FingerprintError> {
        let total = (self.width as usize).checked_mul(self.height as usize).ok_or(FingerprintError::InvalidDimensions)?;
        if total == 0 || self.pixels.len() < total {
            return Err(FingerprintError::InvalidDimensions);
        }
        let slice = &self.pixels[..total];
        let (mut min_v, mut max_v) = (255u8, 0u8);
        let mut sum: u64 = 0;
        for &p in slice {
            min_v = min_v.min(p);
            max_v = max_v.max(p);
            sum += p as u64;
        }
        let mean = (sum / total as u64) as u8;
        let contrast = max_v.saturating_sub(min_v);
        let mut active = 0usize;
        let thresh = contrast / 5;
        for &p in slice {
            if p.abs_diff(mean) >= thresh.max(4) {
                active += 1;
            }
        }
        let coverage_pct = ((active * 100) / total).min(100) as u8;
        let contrast_score = ((contrast as u32 * 60) / 255).min(60);
        let cov_score = ((coverage_pct as u32 * 40) / 100).min(40);
        Ok(ImageQuality {
            score: (contrast_score + cov_score).min(100) as u8,
            coverage_pct,
            contrast,
        })
    }
}

/// Goodix USB protocol command frame (`[flags, cmd, len_lo, len_hi, payload..., xor_checksum]`).
pub fn encode_goodix_frame(cmd: u8, payload: &[u8]) -> Vec<u8> {
    let len = payload.len() as u16;
    let mut out = Vec::with_capacity(5 + payload.len());
    out.push(0xA0); // MCU packet flag
    out.push(cmd);
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(payload);
    let csum = out.iter().fold(0u8, |acc, &b| acc ^ b);
    out.push(csum);
    out
}

/// Decode and checksum-verify a Goodix USB packet, returning `(cmd, payload)`.
pub fn decode_goodix_frame(raw: &[u8]) -> Result<(u8, &[u8]), FingerprintError> {
    if raw.len() < 5 || raw[0] != 0xA0 {
        return Err(FingerprintError::MalformedPacket);
    }
    let len = u16::from_le_bytes([raw[2], raw[3]]) as usize;
    if raw.len() < 5 + len {
        return Err(FingerprintError::MalformedPacket);
    }
    let expected = raw[..4 + len].iter().fold(0u8, |acc, &b| acc ^ b);
    if raw[4 + len] != expected {
        return Err(FingerprintError::ChecksumMismatch);
    }
    Ok((raw[1], &raw[4..4 + len]))
}

/// Synaptics VCSFW / Prometheus command framing (`[cmd, seq, len_lo, len_hi, payload...]`).
pub fn encode_synaptics_cmd(cmd: u8, seq: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + payload.len());
    out.push(cmd);
    out.push(seq);
    out.extend_from_slice(&(payload.len() as u16).to_le_bytes());
    out.extend_from_slice(payload);
    out
}

/// Decode Synaptics response (`[status_lo, status_hi, payload...]`).
pub fn decode_synaptics_reply(raw: &[u8]) -> Result<(u16, &[u8]), FingerprintError> {
    if raw.len() < 2 {
        return Err(FingerprintError::MalformedPacket);
    }
    let status = u16::from_le_bytes([raw[0], raw[1]]);
    Ok((status, &raw[2..]))
}

/// Elan command framing (`[0x40, cmd, arg0, arg1]`).
pub fn encode_elan_cmd(cmd: u8, arg0: u8, arg1: u8) -> Vec<u8> {
    alloc::vec![0x40, cmd, arg0, arg1]
}

/// Stateful USB biometric driver for Goodix, Synaptics, and Elan fingerprint sensors.
pub struct FingerprintDriver {
    model: SensorModel,
    state: DriverState,
    seq: u8,
    fw_version: [u8; 16],
    fw_len: usize,
    image_buf: Vec<u8>,
}

impl FingerprintDriver {
    pub fn new(model: SensorModel) -> Self {
        Self {
            model,
            state: DriverState::Uninitialized,
            seq: 1,
            fw_version: [0; 16],
            fw_len: 0,
            image_buf: Vec::new(),
        }
    }

    pub fn model(&self) -> SensorModel {
        self.model
    }

    pub fn state(&self) -> DriverState {
        self.state
    }

    pub fn firmware_version(&self) -> &[u8] {
        &self.fw_version[..self.fw_len]
    }

    /// Capabilities for the bound sensor; prefers Match-on-Chip whenever supported.
    pub const fn caps(&self) -> SensorCaps {
        SensorCaps {
            supports_moc: self.model.supports_moc,
            preferred_mode: if self.model.supports_moc {
                MatchMode::MatchOnChip
            } else {
                MatchMode::HostTemplate
            },
            max_moc_slots: if self.model.supports_moc { 10 } else { 0 },
        }
    }

    pub const fn prefers_match_on_chip(&self) -> bool {
        self.model.supports_moc
    }

    /// Issue a hardware Match-on-Chip verify request when `supports_moc` is true.
    pub fn begin_moc_verify(&mut self) -> Result<Vec<UsbTransfer>, FingerprintError> {
        if !self.model.supports_moc {
            return Err(FingerprintError::UnsupportedDevice);
        }
        if !matches!(self.state, DriverState::Ready | DriverState::WaitingFinger) {
            return Err(FingerprintError::InvalidState);
        }
        let ep = self.model.bulk_out_ep;
        let cmd = match self.model.family {
            SensorFamily::Goodix => encode_goodix_frame(0xA4, &[0x01]),
            SensorFamily::Synaptics => encode_synaptics_cmd(0x45, self.next_seq(), &[0x00]),
            SensorFamily::Elan => encode_elan_cmd(0xFF, 0x03, 0x00),
        };
        Ok(alloc::vec![
            UsbTransfer::BulkOut { ep, data: cmd },
            UsbTransfer::BulkIn { ep: self.model.bulk_in_ep, max_len: 64 },
        ])
    }

    /// Issue a hardware Match-on-Chip enrollment commit for `finger_id` when `supports_moc` is true.
    pub fn begin_moc_enroll(&mut self, finger_id: u32) -> Result<Vec<UsbTransfer>, FingerprintError> {
        if !self.model.supports_moc {
            return Err(FingerprintError::UnsupportedDevice);
        }
        let slot = (finger_id.max(1) as u8).min(10);
        let ep = self.model.bulk_out_ep;
        let cmd = match self.model.family {
            SensorFamily::Goodix => encode_goodix_frame(0xA6, &[slot]),
            SensorFamily::Synaptics => encode_synaptics_cmd(0x46, self.next_seq(), &[slot]),
            SensorFamily::Elan => encode_elan_cmd(0xFF, 0x01, slot),
        };
        Ok(alloc::vec![
            UsbTransfer::BulkOut { ep, data: cmd },
            UsbTransfer::BulkIn { ep: self.model.bulk_in_ep, max_len: 64 },
        ])
    }

    /// Decode a Match-on-Chip verify response packet into `Some(matched_finger_id)` or `None`.
    pub fn on_moc_verify_reply(&self, raw: &[u8]) -> Result<Option<u32>, FingerprintError> {
        if !self.model.supports_moc {
            return Err(FingerprintError::UnsupportedDevice);
        }
        match self.model.family {
            SensorFamily::Goodix => {
                let (cmd, payload) = decode_goodix_frame(raw)?;
                if cmd == 0xA4 && payload.len() >= 2 && payload[0] == 0 {
                    Ok(Some((payload[1] as u32).max(1)))
                } else {
                    Ok(None)
                }
            }
            SensorFamily::Synaptics => {
                let (status, payload) = decode_synaptics_reply(raw)?;
                if status == 0 && !payload.is_empty() && payload[0] > 0 {
                    Ok(Some(payload[0] as u32))
                } else {
                    Ok(None)
                }
            }
            SensorFamily::Elan => {
                if raw.len() >= 2 && raw[0] == 0x40 && raw[1] > 0 && raw[1] < 0xF0 {
                    Ok(Some(raw[1] as u32))
                } else {
                    Ok(None)
                }
            }
        }
    }

    /// Begin or advance initialization, yielding the next USB transfer to issue.
    pub fn start_init(&mut self) -> UsbTransfer {
        self.state = DriverState::Initializing { step: 0 };
        self.next_init_transfer(0)
    }

    fn next_init_transfer(&mut self, step: u8) -> UsbTransfer {
        let ep = self.model.bulk_out_ep;
        match (self.model.family, step) {
            (SensorFamily::Goodix, 0) => UsbTransfer::BulkOut { ep, data: encode_goodix_frame(0xA8, &[]) }, // ReadFirmware
            (SensorFamily::Goodix, _) => UsbTransfer::BulkOut { ep, data: encode_goodix_frame(0xA0, &[0x01]) }, // SetPower On
            (SensorFamily::Synaptics, 0) => UsbTransfer::BulkOut { ep, data: encode_synaptics_cmd(0x01, self.next_seq(), &[]) }, // GetVersion
            (SensorFamily::Synaptics, _) => UsbTransfer::BulkOut { ep, data: encode_synaptics_cmd(0x05, self.next_seq(), &[0x01]) }, // Init
            (SensorFamily::Elan, 0) => UsbTransfer::BulkOut { ep, data: encode_elan_cmd(0x19, 0, 0) }, // GetFwVersion
            (SensorFamily::Elan, _) => UsbTransfer::BulkOut { ep, data: encode_elan_cmd(0x00, 0, 0) }, // GetSensorDim
        }
    }

    fn next_seq(&mut self) -> u8 {
        let s = self.seq;
        self.seq = self.seq.wrapping_add(1).max(1);
        s
    }

    /// Feed an initialization reply packet from bulk IN; returns `Ok(Some(next_transfer))`
    /// if another step is needed, or `Ok(None)` when the sensor is `Ready`.
    pub fn on_init_response(&mut self, raw: &[u8]) -> Result<Option<UsbTransfer>, FingerprintError> {
        let DriverState::Initializing { step } = self.state else {
            return Err(FingerprintError::InvalidState);
        };
        match self.model.family {
            SensorFamily::Goodix => {
                let (cmd, payload) = decode_goodix_frame(raw)?;
                if step == 0 && cmd == 0xA8 {
                    let take = payload.len().min(self.fw_version.len());
                    self.fw_version[..take].copy_from_slice(&payload[..take]);
                    self.fw_len = take;
                    self.state = DriverState::Initializing { step: 1 };
                    return Ok(Some(self.next_init_transfer(1)));
                }
            }
            SensorFamily::Synaptics => {
                let (status, payload) = decode_synaptics_reply(raw)?;
                if status != 0 {
                    let err = FingerprintError::DeviceFault(status);
                    self.state = DriverState::Error(err);
                    return Err(err);
                }
                if step == 0 {
                    let take = payload.len().min(self.fw_version.len());
                    self.fw_version[..take].copy_from_slice(&payload[..take]);
                    self.fw_len = take;
                    self.state = DriverState::Initializing { step: 1 };
                    return Ok(Some(self.next_init_transfer(1)));
                }
            }
            SensorFamily::Elan => {
                if raw.is_empty() {
                    return Err(FingerprintError::MalformedPacket);
                }
                if step == 0 {
                    let take = raw.len().min(self.fw_version.len());
                    self.fw_version[..take].copy_from_slice(&raw[..take]);
                    self.fw_len = take;
                    self.state = DriverState::Initializing { step: 1 };
                    return Ok(Some(self.next_init_transfer(1)));
                }
                if raw.len() >= 4 && raw[0] > 0 && raw[2] > 0 {
                    self.model.width = raw[0] as u16;
                    self.model.height = raw[2] as u16;
                }
            }
        }
        self.state = DriverState::Ready;
        Ok(None)
    }

    /// Issue a finger-present wait command and return the USB transfer(s) to queue.
    pub fn begin_wait_finger(&mut self) -> Result<Vec<UsbTransfer>, FingerprintError> {
        if !matches!(self.state, DriverState::Ready | DriverState::WaitingFinger) {
            return Err(FingerprintError::InvalidState);
        }
        self.state = DriverState::WaitingFinger;
        let mut xfers = Vec::new();
        let out_ep = self.model.bulk_out_ep;
        match self.model.family {
            SensorFamily::Goodix => {
                xfers.push(UsbTransfer::BulkOut { ep: out_ep, data: encode_goodix_frame(0x20, &[0x01]) });
                xfers.push(UsbTransfer::BulkIn { ep: self.model.bulk_in_ep, max_len: 64 });
            }
            SensorFamily::Synaptics => {
                xfers.push(UsbTransfer::BulkOut { ep: out_ep, data: encode_synaptics_cmd(0x40, self.next_seq(), &[]) });
                if let Some(intr) = self.model.intr_in_ep {
                    xfers.push(UsbTransfer::InterruptIn { ep: intr, max_len: 8 });
                } else {
                    xfers.push(UsbTransfer::BulkIn { ep: self.model.bulk_in_ep, max_len: 64 });
                }
            }
            SensorFamily::Elan => {
                xfers.push(UsbTransfer::BulkOut { ep: out_ep, data: encode_elan_cmd(0x3F, 0x01, 0x00) });
                if let Some(intr) = self.model.intr_in_ep {
                    xfers.push(UsbTransfer::InterruptIn { ep: intr, max_len: 8 });
                } else {
                    xfers.push(UsbTransfer::BulkIn { ep: self.model.bulk_in_ep, max_len: 64 });
                }
            }
        }
        Ok(xfers)
    }

    /// Interpret a finger-wait interrupt/bulk packet.
    pub fn on_finger_event(&mut self, raw: &[u8]) -> Result<FingerEvent, FingerprintError> {
        if self.state != DriverState::WaitingFinger {
            return Err(FingerprintError::InvalidState);
        }
        let ev = match self.model.family {
            SensorFamily::Goodix => {
                let (cmd, payload) = decode_goodix_frame(raw)?;
                if cmd != 0x20 || payload.is_empty() {
                    FingerEvent::Retry
                } else if payload[0] == 1 {
                    FingerEvent::Present
                } else {
                    FingerEvent::Absent
                }
            }
            SensorFamily::Synaptics => {
                if raw.is_empty() {
                    FingerEvent::Retry
                } else if raw[0] == 0x04 || (raw.len() >= 3 && raw[0] == 0 && raw[1] == 0 && raw[2] == 1) {
                    FingerEvent::Present
                } else {
                    FingerEvent::Absent
                }
            }
            SensorFamily::Elan => {
                if raw.is_empty() {
                    FingerEvent::Retry
                } else if raw[0] == 0x55 || raw[0] == 0x01 {
                    FingerEvent::Present
                } else {
                    FingerEvent::Absent
                }
            }
        };
        Ok(ev)
    }

    /// Start image capture after finger presence is detected.
    pub fn begin_capture(&mut self) -> Result<Vec<UsbTransfer>, FingerprintError> {
        if !matches!(self.state, DriverState::Ready | DriverState::WaitingFinger) {
            return Err(FingerprintError::InvalidState);
        }
        self.state = DriverState::Capturing;
        self.image_buf.clear();
        let expected = self.model.width as usize * self.model.height as usize;
        let out_ep = self.model.bulk_out_ep;
        let cmd = match self.model.family {
            SensorFamily::Goodix => encode_goodix_frame(0x24, &[]),
            SensorFamily::Synaptics => encode_synaptics_cmd(0x41, self.next_seq(), &[]),
            SensorFamily::Elan => encode_elan_cmd(0x09, self.model.width as u8, self.model.height as u8),
        };
        Ok(alloc::vec![
            UsbTransfer::BulkOut { ep: out_ep, data: cmd },
            UsbTransfer::BulkIn { ep: self.model.bulk_in_ep, max_len: expected + 64 },
        ])
    }

    /// Feed a bulk IN image packet; returns `Ok(Some(RawImage))` once the full sensor frame arrives.
    pub fn feed_image_chunk(&mut self, chunk: &[u8]) -> Result<Option<RawImage>, FingerprintError> {
        if self.state != DriverState::Capturing {
            return Err(FingerprintError::InvalidState);
        }
        let expected = self.model.width as usize * self.model.height as usize;
        let payload = if self.image_buf.is_empty() {
            match self.model.family {
                SensorFamily::Goodix if chunk.len() >= 5 && chunk[0] == 0xA0 => decode_goodix_frame(chunk)?.1,
                SensorFamily::Synaptics if chunk.len() >= 2 => {
                    let (st, rest) = decode_synaptics_reply(chunk)?;
                    if st != 0 {
                        let err = FingerprintError::DeviceFault(st);
                        self.state = DriverState::Error(err);
                        return Err(err);
                    }
                    rest
                }
                _ => chunk,
            }
        } else {
            chunk
        };

        let need = expected.saturating_sub(self.image_buf.len());
        let take = payload.len().min(need);
        self.image_buf.extend_from_slice(&payload[..take]);
        if self.image_buf.len() >= expected {
            self.state = DriverState::Ready;
            let pixels = core::mem::take(&mut self.image_buf);
            return Ok(Some(RawImage {
                width: self.model.width,
                height: self.model.height,
                pixels,
            }));
        }
        Ok(None)
    }

    /// Abort an in-progress capture or transient wait failure so the sensor can re-arm `WaitingFinger`.
    pub fn reset_to_ready(&mut self) {
        self.image_buf.clear();
        if !matches!(self.state, DriverState::Initializing { .. } | DriverState::Error(_)) {
            self.state = DriverState::Ready;
        }
    }
}
