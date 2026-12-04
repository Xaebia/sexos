// SPDX-License-Identifier: GPL-3.0-only
//! `SexUSB` Zero-Drop Live Hotswap State Capsule.
//!
//! Pure-Rust `#![no_std]` zero-heap (fixed-capacity arrays, no `alloc`),
//! `#![forbid(unsafe_code)]`, pure-integer (`+soft-float` safe), zero external
//! dependencies.
//!
//! Preserves live USB host state across a `sexusb` binary hotswap:
//! - Up to `MAX_USB_DEVICES = 32` connected [`UsbDeviceLease`] entries
//!   (`slot_id`, `bus`, `address`, `vid`, `pid`, `device_class`,
//!   `hid_report_len`, `fido2_channel_id`, `active_endpoints_mask`, `suspended`).
//! - Active xHCI command/event ring sequence numbers and cycle bits for up to
//!   `MAX_XHCI_CONTROLLERS = 4` controllers.
//! - Monotonic hotswap `generation: u64`.
//! - Deterministic little-endian binary codec (`SXUS` v1) sealed with a
//!   trailing FIPS 180-4 SHA-256 integrity tag verified in constant time.
//! - Active FIDO2 (`CTAPHID`) and HID session continuity verification across
//!   pre-swap and post-swap snapshots.
//!
//! Compiles both inside `servers/sexusb` (`#![no_std]`, no global allocator)
//! and standalone on the host via `rustc --edition=2021 --test -D warnings`.

#![forbid(unsafe_code)]

/// Four-byte wire magic identifying a `SexUSB` hotswap capsule (`"SXUS"`).
pub const CAPSULE_MAGIC: [u8; 4] = *b"SXUS";

/// Wire format version for [`UsbHotswapState`].
pub const CAPSULE_VERSION: u16 = 1;

/// Fixed header length: `magic(4) + version(2) + reserved(2) + payload_len(4)`.
pub const HEADER_LEN: usize = 12;

/// Trailing FIPS 180-4 SHA-256 integrity tag length in bytes.
pub const INTEGRITY_TAG_LEN: usize = 32;

/// Maximum connected USB devices preserved across a live hotswap.
pub const MAX_USB_DEVICES: usize = 32;

/// Maximum xHCI host controllers tracked across a live hotswap.
pub const MAX_XHCI_CONTROLLERS: usize = 4;

/// Maximum valid USB device address per USB 2.0/3.x specification (`1..=127`).
pub const MAX_USB_ADDRESS: u8 = 127;

/// Maximum supported HID report descriptor / report buffer length (4 KiB).
pub const MAX_HID_REPORT_LEN: u16 = 4096;

/// USB interface/device class code for Human Interface Devices (HID).
pub const USB_CLASS_HID: u8 = 0x03;

/// Broadcast CTAPHID channel identifier (`0xFFFF_FFFF`), invalid as a leased channel.
pub const FIDO2_BROADCAST_CID: u32 = 0xFFFF_FFFF;

/// Minimum HID report length required for FIDO2 CTAPHID (64-byte packets).
pub const FIDO2_MIN_HID_REPORT_LEN: u16 = 64;

/// Serialized size of one [`XhciRingSeq`] record:
/// `controller_id(1) + cmd_ring_seq(8) + event_ring_seq(8) + flags(1) = 18`.
const RING_RECORD_LEN: usize = 18;

/// Serialized size of one [`UsbDeviceLease`] record:
/// `slot_id(1) + bus(1) + address(1) + vid(2) + pid(2) + device_class(1) + hid_report_len(2) + fido2_channel_id(4) + active_endpoints_mask(4) + suspended(1) = 19`.
const DEVICE_RECORD_LEN: usize = 19;

/// Fixed payload prefix: `generation(8) + controller_count(1) + device_count(1) = 10`.
const PAYLOAD_PREFIX_LEN: usize = 10;

/// Maximum serialized capsule size in bytes for fixed stack buffers.
pub const MAX_ENCODED_LEN: usize = HEADER_LEN
    + PAYLOAD_PREFIX_LEN
    + (MAX_XHCI_CONTROLLERS * RING_RECORD_LEN)
    + (MAX_USB_DEVICES * DEVICE_RECORD_LEN)
    + INTEGRITY_TAG_LEN;

/// Errors returned during `sexusb` hotswap state validation, encoding, decoding,
/// or session continuity verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UsbHotswapError {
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
    /// Boolean flag byte was neither `0` nor `1`.
    InvalidBoolFlag,
    /// Controller count exceeded [`MAX_XHCI_CONTROLLERS`].
    TooManyControllers(usize),
    /// Device count exceeded [`MAX_USB_DEVICES`].
    TooManyDevices(usize),
    /// Controller ID is out of range (`>= MAX_XHCI_CONTROLLERS`).
    InvalidControllerId(u8),
    /// Duplicate xHCI controller ID present in state.
    DuplicateControllerId(u8),
    /// USB device `slot_id` was `0` (reserved/unassigned in xHCI).
    InvalidSlotId,
    /// USB device `bus` index was out of range (`>= MAX_XHCI_CONTROLLERS`).
    InvalidBus(u8),
    /// USB device `address` was `0` or exceeded [`MAX_USB_ADDRESS`].
    InvalidAddress(u8),
    /// Duplicate `(bus, slot_id)` pair present in device table.
    DuplicateSlot { bus: u8, slot_id: u8 },
    /// Duplicate `(bus, address)` pair present in device table.
    DuplicateAddress { bus: u8, address: u8 },
    /// `hid_report_len` exceeded [`MAX_HID_REPORT_LEN`].
    HidReportLenOutOfBounds(u16),
    /// `fido2_channel_id` was invalid (broadcast CID or attached to non-FIDO2 HID len).
    InvalidFido2Channel { slot_id: u8, channel_id: u32 },
    /// Duplicate non-zero `fido2_channel_id` across two devices.
    DuplicateFido2Channel(u32),
    /// Hotswap generation did not strictly advance (`after <= before`).
    NonMonotonicGeneration { before: u64, after: u64 },
    /// An xHCI ring sequence number regressed across hotswap.
    RingSequenceRegression { controller_id: u8 },
    /// An active FIDO2 channel was lost or mismatched across hotswap.
    Fido2SessionLost { slot_id: u8, channel_id: u32 },
    /// An active HID device lease was lost or mismatched across hotswap.
    HidSessionLost { slot_id: u8 },
}

/// Active xHCI command and event ring sequence state for one host controller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XhciRingSeq {
    /// Controller index (`0..MAX_XHCI_CONTROLLERS`).
    pub controller_id: u8,
    /// Monotonic command ring TRB sequence counter.
    pub cmd_ring_seq: u64,
    /// Monotonic event ring TRB sequence counter.
    pub event_ring_seq: u64,
    /// Current Producer Cycle State (PCS) bit for the command ring.
    pub cmd_cycle_bit: bool,
    /// Current Consumer Cycle State (CCS) bit for the event ring.
    pub event_cycle_bit: bool,
}

impl XhciRingSeq {
    /// Empty placeholder ring entry.
    pub const fn empty() -> Self {
        Self {
            controller_id: 0,
            cmd_ring_seq: 0,
            event_ring_seq: 0,
            cmd_cycle_bit: true,
            event_cycle_bit: true,
        }
    }
}

/// Preserved lease for one connected USB device across a live `sexusb` hotswap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UsbDeviceLease {
    /// xHCI Slot ID (`1..=255`).
    pub slot_id: u8,
    /// xHCI controller/bus index (`0..MAX_XHCI_CONTROLLERS`).
    pub bus: u8,
    /// USB device address (`1..=127`).
    pub address: u8,
    /// USB Vendor ID.
    pub vid: u16,
    /// USB Product ID.
    pub pid: u16,
    /// USB device/interface class code (e.g. `0x03` = HID).
    pub device_class: u8,
    /// Active HID report length in bytes (`0` for non-HID devices).
    pub hid_report_len: u16,
    /// Active FIDO2 CTAPHID channel ID (`0` if no active FIDO2 session).
    pub fido2_channel_id: u32,
    /// Bitmask of active xHCI endpoint DCIs.
    pub active_endpoints_mask: u32,
    /// Whether the device is currently in USB selective/bus suspend.
    pub suspended: bool,
}

impl UsbDeviceLease {
    /// Empty placeholder lease (invalid until populated).
    pub const fn empty() -> Self {
        Self {
            slot_id: 0,
            bus: 0,
            address: 0,
            vid: 0,
            pid: 0,
            device_class: 0,
            hid_report_len: 0,
            fido2_channel_id: 0,
            active_endpoints_mask: 0,
            suspended: false,
        }
    }

    /// Returns `true` if this lease carries an active FIDO2 CTAPHID session.
    pub const fn has_active_fido2_session(&self) -> bool {
        self.fido2_channel_id != 0
    }

    /// Returns `true` if this lease represents an active HID device.
    pub const fn is_active_hid(&self) -> bool {
        self.device_class == USB_CLASS_HID && self.hid_report_len > 0
    }
}

/// Summary returned by [`verify_session_continuity`] when pre/post-swap state
/// preserves all active HID and FIDO2 sessions without drop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionContinuityReport {
    pub preserved_devices: usize,
    pub preserved_hid_sessions: usize,
    pub preserved_fido2_sessions: usize,
    pub preserved_controllers: usize,
}

/// Zero-heap fixed-capacity live hotswap state for `servers/sexusb`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UsbHotswapState {
    /// Monotonic hotswap generation counter.
    pub generation: u64,
    /// Number of valid entries in `xhci_rings[..controller_count]`.
    controller_count: usize,
    /// Preserved xHCI ring sequence states.
    xhci_rings: [XhciRingSeq; MAX_XHCI_CONTROLLERS],
    /// Number of valid entries in `devices[..device_count]`.
    device_count: usize,
    /// Preserved connected USB device leases.
    devices: [UsbDeviceLease; MAX_USB_DEVICES],
}

impl UsbHotswapState {
    /// Creates an empty hotswap state at the given generation.
    pub const fn new(generation: u64) -> Self {
        Self {
            generation,
            controller_count: 0,
            xhci_rings: [XhciRingSeq::empty(); MAX_XHCI_CONTROLLERS],
            device_count: 0,
            devices: [UsbDeviceLease::empty(); MAX_USB_DEVICES],
        }
    }

    /// Returns the slice of preserved xHCI controller ring states.
    pub fn xhci_rings(&self) -> &[XhciRingSeq] {
        &self.xhci_rings[..self.controller_count]
    }

    /// Returns the slice of preserved USB device leases.
    pub fn devices(&self) -> &[UsbDeviceLease] {
        &self.devices[..self.device_count]
    }

    /// Adds an xHCI controller ring sequence entry after validating bounds and uniqueness.
    pub fn push_xhci_ring(&mut self, ring: XhciRingSeq) -> Result<(), UsbHotswapError> {
        if self.controller_count >= MAX_XHCI_CONTROLLERS {
            return Err(UsbHotswapError::TooManyControllers(self.controller_count + 1));
        }
        if (ring.controller_id as usize) >= MAX_XHCI_CONTROLLERS {
            return Err(UsbHotswapError::InvalidControllerId(ring.controller_id));
        }
        for existing in self.xhci_rings() {
            if existing.controller_id == ring.controller_id {
                return Err(UsbHotswapError::DuplicateControllerId(ring.controller_id));
            }
        }
        self.xhci_rings[self.controller_count] = ring;
        self.controller_count += 1;
        Ok(())
    }

    /// Adds a connected USB device lease after validating all invariants.
    pub fn push_device(&mut self, lease: UsbDeviceLease) -> Result<(), UsbHotswapError> {
        if self.device_count >= MAX_USB_DEVICES {
            return Err(UsbHotswapError::TooManyDevices(self.device_count + 1));
        }
        validate_device_lease(&lease)?;
        for existing in self.devices() {
            if existing.bus == lease.bus && existing.slot_id == lease.slot_id {
                return Err(UsbHotswapError::DuplicateSlot {
                    bus: lease.bus,
                    slot_id: lease.slot_id,
                });
            }
            if existing.bus == lease.bus && existing.address == lease.address {
                return Err(UsbHotswapError::DuplicateAddress {
                    bus: lease.bus,
                    address: lease.address,
                });
            }
            if lease.fido2_channel_id != 0
                && existing.fido2_channel_id == lease.fido2_channel_id
            {
                return Err(UsbHotswapError::DuplicateFido2Channel(
                    lease.fido2_channel_id,
                ));
            }
        }
        self.devices[self.device_count] = lease;
        self.device_count += 1;
        Ok(())
    }

    /// Returns the exact encoded wire length in bytes for this state.
    pub const fn encoded_len(&self) -> usize {
        HEADER_LEN
            + PAYLOAD_PREFIX_LEN
            + (self.controller_count * RING_RECORD_LEN)
            + (self.device_count * DEVICE_RECORD_LEN)
            + INTEGRITY_TAG_LEN
    }

    /// Validates all structural, bounds, uniqueness, and FIDO2/HID invariants.
    pub fn validate(&self) -> Result<(), UsbHotswapError> {
        if self.controller_count > MAX_XHCI_CONTROLLERS {
            return Err(UsbHotswapError::TooManyControllers(self.controller_count));
        }
        if self.device_count > MAX_USB_DEVICES {
            return Err(UsbHotswapError::TooManyDevices(self.device_count));
        }

        let rings = self.xhci_rings();
        for i in 0..rings.len() {
            let r = rings[i];
            if (r.controller_id as usize) >= MAX_XHCI_CONTROLLERS {
                return Err(UsbHotswapError::InvalidControllerId(r.controller_id));
            }
            for j in (i + 1)..rings.len() {
                if rings[j].controller_id == r.controller_id {
                    return Err(UsbHotswapError::DuplicateControllerId(r.controller_id));
                }
            }
        }

        let devs = self.devices();
        for i in 0..devs.len() {
            let d = devs[i];
            validate_device_lease(&d)?;
            for j in (i + 1)..devs.len() {
                let other = devs[j];
                if other.bus == d.bus && other.slot_id == d.slot_id {
                    return Err(UsbHotswapError::DuplicateSlot {
                        bus: d.bus,
                        slot_id: d.slot_id,
                    });
                }
                if other.bus == d.bus && other.address == d.address {
                    return Err(UsbHotswapError::DuplicateAddress {
                        bus: d.bus,
                        address: d.address,
                    });
                }
                if d.fido2_channel_id != 0 && other.fido2_channel_id == d.fido2_channel_id {
                    return Err(UsbHotswapError::DuplicateFido2Channel(d.fido2_channel_id));
                }
            }
        }
        Ok(())
    }

    /// Encodes the validated state into `out` in canonical little-endian binary
    /// format (`SXUS` v1) with a trailing 32-byte FIPS 180-4 SHA-256 tag.
    pub fn encode(&self, out: &mut [u8]) -> Result<usize, UsbHotswapError> {
        self.validate()?;
        let total_len = self.encoded_len();
        if out.len() < total_len {
            return Err(UsbHotswapError::BufferTooSmall {
                needed: total_len,
                available: out.len(),
            });
        }

        let payload_len = PAYLOAD_PREFIX_LEN
            + (self.controller_count * RING_RECORD_LEN)
            + (self.device_count * DEVICE_RECORD_LEN);

        let mut cursor = 0usize;
        write_bytes(out, &mut cursor, &CAPSULE_MAGIC);
        write_u16_le(out, &mut cursor, CAPSULE_VERSION);
        write_u16_le(out, &mut cursor, 0u16);
        write_u32_le(out, &mut cursor, payload_len as u32);

        write_u64_le(out, &mut cursor, self.generation);
        write_u8(out, &mut cursor, self.controller_count as u8);
        write_u8(out, &mut cursor, self.device_count as u8);

        for ring in self.xhci_rings() {
            write_u8(out, &mut cursor, ring.controller_id);
            write_u64_le(out, &mut cursor, ring.cmd_ring_seq);
            write_u64_le(out, &mut cursor, ring.event_ring_seq);
            let flags = (u8::from(ring.cmd_cycle_bit)) | (u8::from(ring.event_cycle_bit) << 1);
            write_u8(out, &mut cursor, flags);
        }

        for dev in self.devices() {
            write_u8(out, &mut cursor, dev.slot_id);
            write_u8(out, &mut cursor, dev.bus);
            write_u8(out, &mut cursor, dev.address);
            write_u16_le(out, &mut cursor, dev.vid);
            write_u16_le(out, &mut cursor, dev.pid);
            write_u8(out, &mut cursor, dev.device_class);
            write_u16_le(out, &mut cursor, dev.hid_report_len);
            write_u32_le(out, &mut cursor, dev.fido2_channel_id);
            write_u32_le(out, &mut cursor, dev.active_endpoints_mask);
            write_u8(out, &mut cursor, u8::from(dev.suspended));
        }

        let digest = sha256(&out[..cursor]);
        write_bytes(out, &mut cursor, &digest);
        Ok(cursor)
    }

    /// Decodes and verifies a binary `SXUS` v1 capsule from `buf`.
    pub fn decode(buf: &[u8]) -> Result<Self, UsbHotswapError> {
        let min_len = HEADER_LEN + PAYLOAD_PREFIX_LEN + INTEGRITY_TAG_LEN;
        if buf.len() < HEADER_LEN {
            return Err(UsbHotswapError::TruncatedPayload);
        }

        if buf[0..4] != CAPSULE_MAGIC {
            return Err(UsbHotswapError::InvalidMagic);
        }
        let version = u16::from_le_bytes([buf[4], buf[5]]);
        if version != CAPSULE_VERSION {
            return Err(UsbHotswapError::UnsupportedVersion(version));
        }
        let reserved = u16::from_le_bytes([buf[6], buf[7]]);
        if reserved != 0 {
            return Err(UsbHotswapError::InvalidHeader);
        }
        let payload_len = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize;

        if buf.len() < min_len {
            return Err(UsbHotswapError::TruncatedPayload);
        }

        let expected_total = HEADER_LEN
            .checked_add(payload_len)
            .and_then(|v| v.checked_add(INTEGRITY_TAG_LEN))
            .ok_or(UsbHotswapError::InvalidHeader)?;

        if buf.len() < expected_total {
            return Err(UsbHotswapError::TruncatedPayload);
        }
        if buf.len() > expected_total {
            return Err(UsbHotswapError::TrailingBytes);
        }

        let body_end = HEADER_LEN + payload_len;
        let expected_tag = sha256(&buf[..body_end]);
        let provided_tag = &buf[body_end..expected_total];
        if !ct_eq_32(&expected_tag, provided_tag) {
            return Err(UsbHotswapError::IntegrityMismatch);
        }

        let mut cursor = HEADER_LEN;
        let generation = read_u64_le(buf, &mut cursor, body_end)?;
        let controller_count = read_u8(buf, &mut cursor, body_end)? as usize;
        let device_count = read_u8(buf, &mut cursor, body_end)? as usize;

        if controller_count > MAX_XHCI_CONTROLLERS {
            return Err(UsbHotswapError::TooManyControllers(controller_count));
        }
        if device_count > MAX_USB_DEVICES {
            return Err(UsbHotswapError::TooManyDevices(device_count));
        }

        let expected_payload_len = PAYLOAD_PREFIX_LEN
            + (controller_count * RING_RECORD_LEN)
            + (device_count * DEVICE_RECORD_LEN);
        if payload_len != expected_payload_len {
            return Err(UsbHotswapError::InvalidHeader);
        }

        let mut state = Self::new(generation);

        for _ in 0..controller_count {
            let controller_id = read_u8(buf, &mut cursor, body_end)?;
            let cmd_ring_seq = read_u64_le(buf, &mut cursor, body_end)?;
            let event_ring_seq = read_u64_le(buf, &mut cursor, body_end)?;
            let flags = read_u8(buf, &mut cursor, body_end)?;
            if (flags & !0x03) != 0 {
                return Err(UsbHotswapError::InvalidBoolFlag);
            }
            state.push_xhci_ring(XhciRingSeq {
                controller_id,
                cmd_ring_seq,
                event_ring_seq,
                cmd_cycle_bit: (flags & 0x01) != 0,
                event_cycle_bit: (flags & 0x02) != 0,
            })?;
        }

        for _ in 0..device_count {
            let slot_id = read_u8(buf, &mut cursor, body_end)?;
            let bus = read_u8(buf, &mut cursor, body_end)?;
            let address = read_u8(buf, &mut cursor, body_end)?;
            let vid = read_u16_le(buf, &mut cursor, body_end)?;
            let pid = read_u16_le(buf, &mut cursor, body_end)?;
            let device_class = read_u8(buf, &mut cursor, body_end)?;
            let hid_report_len = read_u16_le(buf, &mut cursor, body_end)?;
            let fido2_channel_id = read_u32_le(buf, &mut cursor, body_end)?;
            let active_endpoints_mask = read_u32_le(buf, &mut cursor, body_end)?;
            let suspended_raw = read_u8(buf, &mut cursor, body_end)?;
            let suspended = match suspended_raw {
                0 => false,
                1 => true,
                _ => return Err(UsbHotswapError::InvalidBoolFlag),
            };
            state.push_device(UsbDeviceLease {
                slot_id,
                bus,
                address,
                vid,
                pid,
                device_class,
                hid_report_len,
                fido2_channel_id,
                active_endpoints_mask,
                suspended,
            })?;
        }

        state.validate()?;
        Ok(state)
    }
}

/// Verifies FIDO2 (`CTAPHID`), HID, and xHCI ring continuity across a live
/// `sexusb` hotswap boundary (`before` -> `after`).
pub fn verify_session_continuity(
    before: &UsbHotswapState,
    after: &UsbHotswapState,
) -> Result<SessionContinuityReport, UsbHotswapError> {
    before.validate()?;
    after.validate()?;

    if after.generation <= before.generation {
        return Err(UsbHotswapError::NonMonotonicGeneration {
            before: before.generation,
            after: after.generation,
        });
    }

    let mut preserved_controllers = 0usize;
    for prev_ring in before.xhci_rings() {
        let mut matched = false;
        for next_ring in after.xhci_rings() {
            if next_ring.controller_id == prev_ring.controller_id {
                if next_ring.cmd_ring_seq < prev_ring.cmd_ring_seq
                    || next_ring.event_ring_seq < prev_ring.event_ring_seq
                {
                    return Err(UsbHotswapError::RingSequenceRegression {
                        controller_id: prev_ring.controller_id,
                    });
                }
                matched = true;
                preserved_controllers += 1;
                break;
            }
        }
        if !matched {
            return Err(UsbHotswapError::RingSequenceRegression {
                controller_id: prev_ring.controller_id,
            });
        }
    }

    let mut preserved_devices = 0usize;
    let mut preserved_hid_sessions = 0usize;
    let mut preserved_fido2_sessions = 0usize;

    for prev in before.devices() {
        let mut found = None;
        for next in after.devices() {
            if next.bus == prev.bus && next.slot_id == prev.slot_id {
                found = Some(next);
                break;
            }
        }

        if prev.has_active_fido2_session() {
            match found {
                Some(next)
                    if next.vid == prev.vid
                        && next.pid == prev.pid
                        && next.address == prev.address
                        && next.fido2_channel_id == prev.fido2_channel_id
                        && next.hid_report_len >= FIDO2_MIN_HID_REPORT_LEN =>
                {
                    preserved_fido2_sessions += 1;
                }
                _ => {
                    return Err(UsbHotswapError::Fido2SessionLost {
                        slot_id: prev.slot_id,
                        channel_id: prev.fido2_channel_id,
                    });
                }
            }
        }

        if prev.is_active_hid() {
            match found {
                Some(next)
                    if next.vid == prev.vid
                        && next.pid == prev.pid
                        && next.device_class == USB_CLASS_HID
                        && next.hid_report_len == prev.hid_report_len =>
                {
                    preserved_hid_sessions += 1;
                }
                _ => {
                    return Err(UsbHotswapError::HidSessionLost {
                        slot_id: prev.slot_id,
                    });
                }
            }
        }

        if let Some(next) = found {
            if next.vid == prev.vid && next.pid == prev.pid && next.address == prev.address {
                preserved_devices += 1;
            }
        }
    }

    Ok(SessionContinuityReport {
        preserved_devices,
        preserved_hid_sessions,
        preserved_fido2_sessions,
        preserved_controllers,
    })
}

fn validate_device_lease(lease: &UsbDeviceLease) -> Result<(), UsbHotswapError> {
    if lease.slot_id == 0 {
        return Err(UsbHotswapError::InvalidSlotId);
    }
    if (lease.bus as usize) >= MAX_XHCI_CONTROLLERS {
        return Err(UsbHotswapError::InvalidBus(lease.bus));
    }
    if lease.address == 0 || lease.address > MAX_USB_ADDRESS {
        return Err(UsbHotswapError::InvalidAddress(lease.address));
    }
    if lease.hid_report_len > MAX_HID_REPORT_LEN {
        return Err(UsbHotswapError::HidReportLenOutOfBounds(
            lease.hid_report_len,
        ));
    }
    if lease.fido2_channel_id != 0 {
        if lease.fido2_channel_id == FIDO2_BROADCAST_CID
            || lease.device_class != USB_CLASS_HID
            || lease.hid_report_len < FIDO2_MIN_HID_REPORT_LEN
        {
            return Err(UsbHotswapError::InvalidFido2Channel {
                slot_id: lease.slot_id,
                channel_id: lease.fido2_channel_id,
            });
        }
    }
    Ok(())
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
fn read_u8(buf: &[u8], cursor: &mut usize, limit: usize) -> Result<u8, UsbHotswapError> {
    if *cursor + 1 > limit {
        return Err(UsbHotswapError::TruncatedPayload);
    }
    let val = buf[*cursor];
    *cursor += 1;
    Ok(val)
}

#[inline]
fn read_u16_le(buf: &[u8], cursor: &mut usize, limit: usize) -> Result<u16, UsbHotswapError> {
    if *cursor + 2 > limit {
        return Err(UsbHotswapError::TruncatedPayload);
    }
    let val = u16::from_le_bytes([buf[*cursor], buf[*cursor + 1]]);
    *cursor += 2;
    Ok(val)
}

#[inline]
fn read_u32_le(buf: &[u8], cursor: &mut usize, limit: usize) -> Result<u32, UsbHotswapError> {
    if *cursor + 4 > limit {
        return Err(UsbHotswapError::TruncatedPayload);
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
fn read_u64_le(buf: &[u8], cursor: &mut usize, limit: usize) -> Result<u64, UsbHotswapError> {
    if *cursor + 8 > limit {
        return Err(UsbHotswapError::TruncatedPayload);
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

    fn sample_keyboard_lease(slot_id: u8, address: u8) -> UsbDeviceLease {
        UsbDeviceLease {
            slot_id,
            bus: 0,
            address,
            vid: 0x05ac,
            pid: 0x024f,
            device_class: USB_CLASS_HID,
            hid_report_len: 8,
            fido2_channel_id: 0,
            active_endpoints_mask: 0x0000_000A,
            suspended: false,
        }
    }

    fn sample_fido2_lease(slot_id: u8, address: u8, channel_id: u32) -> UsbDeviceLease {
        UsbDeviceLease {
            slot_id,
            bus: 0,
            address,
            vid: 0x1050,
            pid: 0x0407,
            device_class: USB_CLASS_HID,
            hid_report_len: 64,
            fido2_channel_id: channel_id,
            active_endpoints_mask: 0x0000_000E,
            suspended: false,
        }
    }

    #[test]
    fn roundtrip_encode_decode_preserves_full_state() {
        let mut state = UsbHotswapState::new(7);
        state
            .push_xhci_ring(XhciRingSeq {
                controller_id: 0,
                cmd_ring_seq: 1024,
                event_ring_seq: 8192,
                cmd_cycle_bit: true,
                event_cycle_bit: false,
            })
            .unwrap();
        state
            .push_xhci_ring(XhciRingSeq {
                controller_id: 1,
                cmd_ring_seq: 42,
                event_ring_seq: 99,
                cmd_cycle_bit: false,
                event_cycle_bit: true,
            })
            .unwrap();
        state.push_device(sample_keyboard_lease(1, 2)).unwrap();
        state
            .push_device(sample_fido2_lease(2, 3, 0x1122_3344))
            .unwrap();
        state
            .push_device(UsbDeviceLease {
                slot_id: 3,
                bus: 1,
                address: 5,
                vid: 0x0781,
                pid: 0x5583,
                device_class: 0x08, // Mass Storage
                hid_report_len: 0,
                fido2_channel_id: 0,
                active_endpoints_mask: 0x0000_0032,
                suspended: true,
            })
            .unwrap();

        let mut buf = [0u8; MAX_ENCODED_LEN];
        let written = state.encode(&mut buf).unwrap();
        assert_eq!(written, state.encoded_len());
        assert_eq!(&buf[0..4], b"SXUS");

        let decoded = UsbHotswapState::decode(&buf[..written]).unwrap();
        assert_eq!(decoded, state);
        assert_eq!(decoded.devices().len(), 3);
        assert_eq!(decoded.xhci_rings().len(), 2);
    }

    #[test]
    fn max_capacity_32_devices_encodes_within_max_encoded_len() {
        let mut state = UsbHotswapState::new(99);
        for c in 0..MAX_XHCI_CONTROLLERS {
            state
                .push_xhci_ring(XhciRingSeq {
                    controller_id: c as u8,
                    cmd_ring_seq: (c as u64) * 100 + 1,
                    event_ring_seq: (c as u64) * 200 + 2,
                    cmd_cycle_bit: c % 2 == 0,
                    event_cycle_bit: c % 2 == 1,
                })
                .unwrap();
        }
        for i in 0..MAX_USB_DEVICES {
            let bus = (i / 8) as u8;
            let slot_id = ((i % 8) + 1) as u8;
            let address = ((i % 8) + 10) as u8;
            state
                .push_device(UsbDeviceLease {
                    slot_id,
                    bus,
                    address,
                    vid: 0x1200 + i as u16,
                    pid: 0x3400 + i as u16,
                    device_class: USB_CLASS_HID,
                    hid_report_len: 64,
                    fido2_channel_id: 0xA000_0001 + i as u32,
                    active_endpoints_mask: 0x0000_000E,
                    suspended: i % 3 == 0,
                })
                .unwrap();
        }
        // 33rd device must be rejected.
        let overflow = state.push_device(sample_keyboard_lease(9, 20));
        assert_eq!(overflow, Err(UsbHotswapError::TooManyDevices(33)));

        let mut buf = [0u8; MAX_ENCODED_LEN];
        let written = state.encode(&mut buf).unwrap();
        assert_eq!(written, MAX_ENCODED_LEN);

        let decoded = UsbHotswapState::decode(&buf[..written]).unwrap();
        assert_eq!(decoded, state);
    }

    #[test]
    fn rejects_buffer_too_small_on_encode() {
        let mut state = UsbHotswapState::new(1);
        state.push_device(sample_keyboard_lease(1, 2)).unwrap();
        let needed = state.encoded_len();
        let mut small = [0u8; 32];
        assert_eq!(
            state.encode(&mut small),
            Err(UsbHotswapError::BufferTooSmall {
                needed,
                available: 32
            })
        );
    }

    #[test]
    fn rejects_invalid_magic_and_version_and_truncation_and_trailing() {
        let mut state = UsbHotswapState::new(2);
        state.push_device(sample_keyboard_lease(1, 2)).unwrap();
        let mut buf = [0u8; MAX_ENCODED_LEN];
        let written = state.encode(&mut buf).unwrap();

        // Bad magic
        let mut bad_magic = [0u8; MAX_ENCODED_LEN];
        bad_magic[..written].copy_from_slice(&buf[..written]);
        bad_magic[0] = b'X';
        assert_eq!(
            UsbHotswapState::decode(&bad_magic[..written]),
            Err(UsbHotswapError::InvalidMagic)
        );

        // Bad version
        let mut bad_ver = [0u8; MAX_ENCODED_LEN];
        bad_ver[..written].copy_from_slice(&buf[..written]);
        bad_ver[4..6].copy_from_slice(&2u16.to_le_bytes());
        assert_eq!(
            UsbHotswapState::decode(&bad_ver[..written]),
            Err(UsbHotswapError::UnsupportedVersion(2))
        );

        // Truncated
        assert_eq!(
            UsbHotswapState::decode(&buf[..written - 1]),
            Err(UsbHotswapError::TruncatedPayload)
        );

        // Trailing byte
        let mut trailing = [0u8; MAX_ENCODED_LEN + 1];
        trailing[..written].copy_from_slice(&buf[..written]);
        trailing[written] = 0xFF;
        assert_eq!(
            UsbHotswapState::decode(&trailing[..written + 1]),
            Err(UsbHotswapError::TrailingBytes)
        );
    }

    #[test]
    fn detects_single_bit_tamper_via_sha256_integrity_tag() {
        let mut state = UsbHotswapState::new(5);
        state
            .push_device(sample_fido2_lease(1, 2, 0xCAFE_BABE))
            .unwrap();
        let mut buf = [0u8; MAX_ENCODED_LEN];
        let written = state.encode(&mut buf).unwrap();

        // Flip a bit inside payload
        buf[HEADER_LEN + 2] ^= 0x01;
        assert_eq!(
            UsbHotswapState::decode(&buf[..written]),
            Err(UsbHotswapError::IntegrityMismatch)
        );
    }

    #[test]
    fn rejects_duplicate_slot_address_and_fido2_channel() {
        let mut state = UsbHotswapState::new(3);
        state
            .push_device(sample_fido2_lease(1, 2, 0x0102_0304))
            .unwrap();

        // Duplicate (bus, slot_id)
        assert_eq!(
            state.push_device(sample_keyboard_lease(1, 3)),
            Err(UsbHotswapError::DuplicateSlot { bus: 0, slot_id: 1 })
        );

        // Duplicate (bus, address)
        assert_eq!(
            state.push_device(sample_keyboard_lease(2, 2)),
            Err(UsbHotswapError::DuplicateAddress { bus: 0, address: 2 })
        );

        // Duplicate FIDO2 channel ID
        assert_eq!(
            state.push_device(sample_fido2_lease(2, 3, 0x0102_0304)),
            Err(UsbHotswapError::DuplicateFido2Channel(0x0102_0304))
        );
    }

    #[test]
    fn rejects_invalid_slot_address_bus_and_fido2_channel_invariants() {
        let mut state = UsbHotswapState::new(4);

        let mut bad_slot = sample_keyboard_lease(0, 2);
        assert_eq!(state.push_device(bad_slot), Err(UsbHotswapError::InvalidSlotId));

        bad_slot.slot_id = 1;
        bad_slot.address = 128;
        assert_eq!(
            state.push_device(bad_slot),
            Err(UsbHotswapError::InvalidAddress(128))
        );

        bad_slot.address = 2;
        bad_slot.bus = MAX_XHCI_CONTROLLERS as u8;
        assert_eq!(
            state.push_device(bad_slot),
            Err(UsbHotswapError::InvalidBus(MAX_XHCI_CONTROLLERS as u8))
        );

        // Broadcast CID is forbidden as a leased active FIDO2 channel.
        let bad_cid = sample_fido2_lease(1, 2, FIDO2_BROADCAST_CID);
        assert_eq!(
            state.push_device(bad_cid),
            Err(UsbHotswapError::InvalidFido2Channel {
                slot_id: 1,
                channel_id: FIDO2_BROADCAST_CID
            })
        );

        // FIDO2 channel on HID report len < 64 is rejected.
        let mut short_fido = sample_fido2_lease(1, 2, 0x0000_0007);
        short_fido.hid_report_len = 32;
        assert_eq!(
            state.push_device(short_fido),
            Err(UsbHotswapError::InvalidFido2Channel {
                slot_id: 1,
                channel_id: 0x0000_0007
            })
        );
    }

    #[test]
    fn verifies_fido2_and_hid_session_continuity_across_hotswap() {
        let mut before = UsbHotswapState::new(10);
        before
            .push_xhci_ring(XhciRingSeq {
                controller_id: 0,
                cmd_ring_seq: 500,
                event_ring_seq: 1200,
                cmd_cycle_bit: true,
                event_cycle_bit: true,
            })
            .unwrap();
        before.push_device(sample_keyboard_lease(1, 2)).unwrap();
        before
            .push_device(sample_fido2_lease(2, 3, 0xDEAD_BEEF))
            .unwrap();

        let mut after = UsbHotswapState::new(11);
        after
            .push_xhci_ring(XhciRingSeq {
                controller_id: 0,
                cmd_ring_seq: 505,
                event_ring_seq: 1210,
                cmd_cycle_bit: true,
                event_cycle_bit: false,
            })
            .unwrap();
        after.push_device(sample_keyboard_lease(1, 2)).unwrap();
        after
            .push_device(sample_fido2_lease(2, 3, 0xDEAD_BEEF))
            .unwrap();

        let report = verify_session_continuity(&before, &after).unwrap();
        assert_eq!(
            report,
            SessionContinuityReport {
                preserved_devices: 2,
                preserved_hid_sessions: 2,
                preserved_fido2_sessions: 1,
                preserved_controllers: 1,
            }
        );
    }

    #[test]
    fn continuity_verification_fails_if_fido2_or_hid_session_dropped() {
        let mut before = UsbHotswapState::new(10);
        before
            .push_xhci_ring(XhciRingSeq {
                controller_id: 0,
                cmd_ring_seq: 500,
                event_ring_seq: 1200,
                cmd_cycle_bit: true,
                event_cycle_bit: true,
            })
            .unwrap();
        before
            .push_device(sample_fido2_lease(2, 3, 0xDEAD_BEEF))
            .unwrap();

        // FIDO2 channel changed across swap -> must fail!
        let mut after_bad_fido = UsbHotswapState::new(11);
        after_bad_fido
            .push_xhci_ring(XhciRingSeq {
                controller_id: 0,
                cmd_ring_seq: 501,
                event_ring_seq: 1201,
                cmd_cycle_bit: true,
                event_cycle_bit: true,
            })
            .unwrap();
        after_bad_fido
            .push_device(sample_fido2_lease(2, 3, 0x1111_2222))
            .unwrap();
        assert_eq!(
            verify_session_continuity(&before, &after_bad_fido),
            Err(UsbHotswapError::Fido2SessionLost {
                slot_id: 2,
                channel_id: 0xDEAD_BEEF
            })
        );

        // Ring sequence regression -> must fail!
        let mut after_regressed = UsbHotswapState::new(11);
        after_regressed
            .push_xhci_ring(XhciRingSeq {
                controller_id: 0,
                cmd_ring_seq: 499,
                event_ring_seq: 1200,
                cmd_cycle_bit: true,
                event_cycle_bit: true,
            })
            .unwrap();
        after_regressed
            .push_device(sample_fido2_lease(2, 3, 0xDEAD_BEEF))
            .unwrap();
        assert_eq!(
            verify_session_continuity(&before, &after_regressed),
            Err(UsbHotswapError::RingSequenceRegression { controller_id: 0 })
        );
    }

    #[test]
    fn sha256_matches_nist_fips_180_4_abc_vector() {
        let digest = sha256(b"abc");
        let expected: [u8; 32] = [
            0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
            0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
            0xf2, 0x00, 0x15, 0xad,
        ];
        assert_eq!(digest, expected);
    }
}
