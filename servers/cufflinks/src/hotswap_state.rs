// SPDX-License-Identifier: GPL-3.0-only
//! `Cufflinks` Bluetooth 5.3 LE Audio / Multipoint Zero-Drop Live Hotswap State Capsule.
//!
//! Pure-Rust, zero-heap `#![no_std]`-compatible, `#![forbid(unsafe_code)]`,
//! pure-integer (`+soft-float` safe), zero-dependency state preservation and
//! deterministic binary codec for live `cufflinks` `hotswap` upgrades.
//!
//! ## Safety & Integrity Guarantees
//! 1. **Active Audio Device Integrity**: `active_audio_device_idx` (when `Some`)
//!    must index an existing paired device (`idx < paired_device_count`) whose
//!    `connected` flag is `true`.
//! 2. **Unique Bluetooth Device Addresses**: Duplicate `bd_addr` entries across
//!    up to [`MAX_PAIRED_DEVICES`] (16) paired devices are strictly rejected.
//! 3. **Fail-Closed Discoverability**: `discoverable` fails closed (`false`)
//!    whenever `adapter_powered == false` — states claiming `discoverable == true`
//!    while powered off are rejected on `validate`/`encode`/`decode`, and
//!    [`CufflinksHotswapState::set_adapter_powered`] / [`CufflinksHotswapState::sanitize_fail_closed`]
//!    enforce `discoverable = false` automatically.
//! 4. **FIPS 180-4 SHA-256 Integrity Seal**: Every encoded capsule is framed
//!    with magic `b"SXBT"`, version `1`, reserved zero bytes, explicit payload
//!    length, and a trailing 32-byte SHA-256 digest verified in constant time
//!    before any fields are hydrated.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), allow(dead_code))]

/// Capsule magic bytes (`SXBT` = SexOS Bluetooth Hotswap Capsule).
pub const CAPSULE_MAGIC: [u8; 4] = *b"SXBT";
/// Binary capsule wire format version.
pub const CAPSULE_VERSION: u16 = 1;
/// Maximum number of preserved paired Bluetooth device leases.
pub const MAX_PAIRED_DEVICES: usize = 16;
/// Maximum valid battery percentage (`0..=100`).
pub const MAX_BATTERY_PCT: u8 = 100;
/// Fixed header length: `magic(4) + version(2) + reserved(2) + payload_len(4)`.
pub const HEADER_LEN: usize = 12;
/// Trailing FIPS 180-4 SHA-256 digest length in bytes.
pub const SHA256_LEN: usize = 32;
/// Fixed base payload length before paired device records:
/// `generation(8) + adapter_powered(1) + discoverable(1)
///  + active_audio_present(1) + active_audio_idx(1) + paired_device_count(1) = 13`.
pub const BASE_PAYLOAD_LEN: usize = 13;
/// Fixed encoded byte length of one [`BtDeviceLease`] record:
/// `bd_addr(6) + connected(1) + le_audio_cis_handle(2) + codec_id(1)
///  + battery_pct(1) + rssi_dbm(1) + multipoint_slot(1) = 13`.
pub const DEVICE_RECORD_LEN: usize = 13;
/// Maximum payload length in bytes (`13 + 16 * 13 = 221`).
pub const MAX_PAYLOAD_LEN: usize = BASE_PAYLOAD_LEN + MAX_PAIRED_DEVICES * DEVICE_RECORD_LEN;
/// Maximum total encoded capsule length in bytes (`12 + 221 + 32 = 265`).
pub const MAX_ENCODED_LEN: usize = HEADER_LEN + MAX_PAYLOAD_LEN + SHA256_LEN;

/// Errors returned during `cufflinks` hotswap state validation, encoding, or decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CufflinksHotswapError {
    /// Capsule header magic did not match [`CAPSULE_MAGIC`].
    InvalidMagic,
    /// Capsule wire format version is unsupported.
    UnsupportedVersion { found: u16, expected: u16 },
    /// Reserved header field was non-zero.
    NonZeroReservedHeader,
    /// Caller-supplied output buffer was too small for the encoded capsule.
    BufferTooSmall { required: usize, provided: usize },
    /// Serialized capsule ended before all declared bytes were present.
    TruncatedPayload,
    /// Serialized capsule contained unexpected trailing bytes past the digest.
    TrailingBytes { extra: usize },
    /// FIPS 180-4 SHA-256 integrity seal did not match.
    IntegrityCheckFailed,
    /// Encoded boolean byte was neither `0` nor `1`.
    InvalidBoolByte { raw: u8 },
    /// Encoded `Option<u8>` presence tag was neither `0` nor `1`.
    InvalidOptionTag { raw: u8 },
    /// Paired device count exceeded [`MAX_PAIRED_DEVICES`].
    TooManyPairedDevices { count: usize, max: usize },
    /// Duplicate `bd_addr` encountered among paired devices.
    DuplicateBdAddr { bd_addr: [u8; 6] },
    /// `active_audio_device_idx` was out of bounds of `0..paired_device_count`.
    ActiveAudioIndexOutOfBounds { idx: u8, count: u8 },
    /// `active_audio_device_idx` pointed to a paired device that is not connected.
    ActiveAudioDeviceDisconnected { idx: u8 },
    /// `discoverable` was `true` while `adapter_powered` was `false`.
    DiscoverableWhilePoweredOff,
    /// Device `battery_pct` exceeded [`MAX_BATTERY_PCT`] (`100`).
    BatteryPctOutOfRange { idx: u8, battery_pct: u8 },
}

/// Preserved Bluetooth 5.3 LE Audio / multipoint lease for a single paired device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BtDeviceLease {
    /// 48-bit Bluetooth Device Address (`BD_ADDR`).
    pub bd_addr: [u8; 6],
    /// Whether the ACL / LE link is currently connected.
    pub connected: bool,
    /// Active LE Audio Connected Isochronous Stream (CIS) handle (`0` if none).
    pub le_audio_cis_handle: u16,
    /// Negotiated audio codec identifier (e.g., LC3 / SBC / AAC).
    pub codec_id: u8,
    /// Last reported remote battery percentage (`0..=100`).
    pub battery_pct: u8,
    /// Last measured RSSI in dBm (signed).
    pub rssi_dbm: i8,
    /// Assigned multipoint slot index.
    pub multipoint_slot: u8,
}

impl BtDeviceLease {
    /// Canonical zeroed placeholder for unused array slots.
    pub const EMPTY: Self = Self {
        bd_addr: [0u8; 6],
        connected: false,
        le_audio_cis_handle: 0,
        codec_id: 0,
        battery_pct: 0,
        rssi_dbm: 0,
        multipoint_slot: 0,
    };
}

impl Default for BtDeviceLease {
    fn default() -> Self {
        Self::EMPTY
    }
}

/// Complete `Cufflinks` Bluetooth 5.3 LE Audio / multipoint zero-drop hotswap state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CufflinksHotswapState {
    /// Monotonic hotswap generation counter.
    pub generation: u64,
    /// Whether the local Bluetooth controller is powered on.
    pub adapter_powered: bool,
    /// Whether the adapter is discoverable (must be `false` when powered off).
    pub discoverable: bool,
    /// Bounded table of up to [`MAX_PAIRED_DEVICES`] (16) paired device leases.
    pub paired_devices: [BtDeviceLease; MAX_PAIRED_DEVICES],
    /// Number of valid entries in `paired_devices[..paired_device_count]`.
    pub paired_device_count: u8,
    /// Optional index into `paired_devices` of the active audio sink/source.
    pub active_audio_device_idx: Option<u8>,
}

impl CufflinksHotswapState {
    /// Creates an empty [`CufflinksHotswapState`] with `discoverable = false`.
    pub const fn new(generation: u64, adapter_powered: bool) -> Self {
        Self {
            generation,
            adapter_powered,
            discoverable: false,
            paired_devices: [BtDeviceLease::EMPTY; MAX_PAIRED_DEVICES],
            paired_device_count: 0,
            active_audio_device_idx: None,
        }
    }

    /// Fail-closed default state: adapter powered off, discoverable `false`,
    /// zero active audio routes.
    pub const fn fail_closed() -> Self {
        Self::new(0, false)
    }

    /// Returns a slice of the active paired device leases.
    #[inline]
    pub fn active_devices(&self) -> &[BtDeviceLease] {
        let count = (self.paired_device_count as usize).min(MAX_PAIRED_DEVICES);
        &self.paired_devices[..count]
    }

    /// Returns effective discoverability, failing closed to `false` whenever
    /// `adapter_powered == false`.
    #[inline]
    pub const fn effective_discoverable(&self) -> bool {
        self.adapter_powered && self.discoverable
    }

    /// Updates adapter power state, failing closed (`discoverable = false`)
    /// whenever the adapter is powered off.
    #[inline]
    pub fn set_adapter_powered(&mut self, powered: bool) {
        self.adapter_powered = powered;
        if !powered {
            self.discoverable = false;
        }
    }

    /// Forces `discoverable = false` if `adapter_powered == false`.
    #[inline]
    pub fn sanitize_fail_closed(&mut self) {
        if !self.adapter_powered {
            self.discoverable = false;
        }
    }

    /// Appends a paired device lease, rejecting overflow, out-of-range battery,
    /// and duplicate `bd_addr`. Returns the assigned device index.
    pub fn add_paired_device(&mut self, device: BtDeviceLease) -> Result<u8, CufflinksHotswapError> {
        let count = self.paired_device_count as usize;
        if count >= MAX_PAIRED_DEVICES {
            return Err(CufflinksHotswapError::TooManyPairedDevices {
                count: count + 1,
                max: MAX_PAIRED_DEVICES,
            });
        }
        if device.battery_pct > MAX_BATTERY_PCT {
            return Err(CufflinksHotswapError::BatteryPctOutOfRange {
                idx: count as u8,
                battery_pct: device.battery_pct,
            });
        }
        let mut i = 0;
        while i < count {
            if self.paired_devices[i].bd_addr == device.bd_addr {
                return Err(CufflinksHotswapError::DuplicateBdAddr {
                    bd_addr: device.bd_addr,
                });
            }
            i += 1;
        }
        self.paired_devices[count] = device;
        self.paired_device_count = (count + 1) as u8;
        Ok(count as u8)
    }

    /// Validates all safety invariants on this state snapshot.
    pub fn validate(&self) -> Result<(), CufflinksHotswapError> {
        let count = self.paired_device_count as usize;
        if count > MAX_PAIRED_DEVICES {
            return Err(CufflinksHotswapError::TooManyPairedDevices {
                count,
                max: MAX_PAIRED_DEVICES,
            });
        }
        // Fail-closed discoverability invariant.
        if !self.adapter_powered && self.discoverable {
            return Err(CufflinksHotswapError::DiscoverableWhilePoweredOff);
        }

        // Validate every paired device and enforce unique BD_ADDRs.
        let mut i = 0;
        while i < count {
            let dev = &self.paired_devices[i];
            if dev.battery_pct > MAX_BATTERY_PCT {
                return Err(CufflinksHotswapError::BatteryPctOutOfRange {
                    idx: i as u8,
                    battery_pct: dev.battery_pct,
                });
            }
            let mut j = 0;
            while j < i {
                if self.paired_devices[j].bd_addr == dev.bd_addr {
                    return Err(CufflinksHotswapError::DuplicateBdAddr {
                        bd_addr: dev.bd_addr,
                    });
                }
                j += 1;
            }
            i += 1;
        }

        // Active audio device must point to an existing, connected paired device.
        if let Some(idx) = self.active_audio_device_idx {
            if (idx as usize) >= count {
                return Err(CufflinksHotswapError::ActiveAudioIndexOutOfBounds {
                    idx,
                    count: self.paired_device_count,
                });
            }
            if !self.paired_devices[idx as usize].connected {
                return Err(CufflinksHotswapError::ActiveAudioDeviceDisconnected { idx });
            }
        }

        Ok(())
    }

    /// Exact serialized byte length for the current paired device count.
    #[inline]
    pub const fn encoded_len(&self) -> usize {
        let payload_len =
            BASE_PAYLOAD_LEN + (self.paired_device_count as usize) * DEVICE_RECORD_LEN;
        HEADER_LEN + payload_len + SHA256_LEN
    }

    /// Validates and encodes this state into `out` with magic `b"SXBT"`,
    /// version `1`, and a trailing FIPS 180-4 SHA-256 integrity seal.
    ///
    /// Returns the number of bytes written to `out`.
    pub fn encode(&self, out: &mut [u8]) -> Result<usize, CufflinksHotswapError> {
        self.validate()?;
        let count = self.paired_device_count as usize;
        let payload_len = BASE_PAYLOAD_LEN + count * DEVICE_RECORD_LEN;
        let total_len = HEADER_LEN + payload_len + SHA256_LEN;
        if out.len() < total_len {
            return Err(CufflinksHotswapError::BufferTooSmall {
                required: total_len,
                provided: out.len(),
            });
        }

        let mut pos = 0;
        // Header (12 bytes)
        write_slice(out, &mut pos, &CAPSULE_MAGIC);
        write_u16(out, &mut pos, CAPSULE_VERSION);
        write_u16(out, &mut pos, 0); // reserved
        write_u32(out, &mut pos, payload_len as u32);

        // Base payload (13 bytes)
        write_u64(out, &mut pos, self.generation);
        write_u8(out, &mut pos, u8::from(self.adapter_powered));
        write_u8(out, &mut pos, u8::from(self.discoverable));
        match self.active_audio_device_idx {
            Some(idx) => {
                write_u8(out, &mut pos, 1);
                write_u8(out, &mut pos, idx);
            }
            None => {
                write_u8(out, &mut pos, 0);
                write_u8(out, &mut pos, 0);
            }
        }
        write_u8(out, &mut pos, self.paired_device_count);

        // Paired device records (13 bytes each)
        let mut i = 0;
        while i < count {
            let d = &self.paired_devices[i];
            write_slice(out, &mut pos, &d.bd_addr);
            write_u8(out, &mut pos, u8::from(d.connected));
            write_u16(out, &mut pos, d.le_audio_cis_handle);
            write_u8(out, &mut pos, d.codec_id);
            write_u8(out, &mut pos, d.battery_pct);
            write_u8(out, &mut pos, d.rssi_dbm as u8);
            write_u8(out, &mut pos, d.multipoint_slot);
            i += 1;
        }

        // SHA-256 seal over header + payload
        let digest = sha256(&out[..pos]);
        write_slice(out, &mut pos, &digest);

        Ok(pos)
    }

    /// Verifies the header, exact length, SHA-256 integrity seal, and all
    /// Bluetooth safety invariants, returning the decoded [`CufflinksHotswapState`].
    pub fn decode(bytes: &[u8]) -> Result<Self, CufflinksHotswapError> {
        let min_len = HEADER_LEN + BASE_PAYLOAD_LEN + SHA256_LEN;
        if bytes.len() < min_len {
            return Err(CufflinksHotswapError::TruncatedPayload);
        }

        // 1. Header validation
        if bytes[0..4] != CAPSULE_MAGIC {
            return Err(CufflinksHotswapError::InvalidMagic);
        }
        let version = read_u16(bytes, 4);
        if version != CAPSULE_VERSION {
            return Err(CufflinksHotswapError::UnsupportedVersion {
                found: version,
                expected: CAPSULE_VERSION,
            });
        }
        let reserved = read_u16(bytes, 6);
        if reserved != 0 {
            return Err(CufflinksHotswapError::NonZeroReservedHeader);
        }
        let payload_len = read_u32(bytes, 8) as usize;
        if payload_len < BASE_PAYLOAD_LEN || payload_len > MAX_PAYLOAD_LEN {
            return Err(CufflinksHotswapError::TruncatedPayload);
        }

        let expected_total = HEADER_LEN + payload_len + SHA256_LEN;
        if bytes.len() < expected_total {
            return Err(CufflinksHotswapError::TruncatedPayload);
        }
        if bytes.len() > expected_total {
            return Err(CufflinksHotswapError::TrailingBytes {
                extra: bytes.len() - expected_total,
            });
        }

        // 2. Constant-time SHA-256 verification before trusting payload fields
        let signed_end = HEADER_LEN + payload_len;
        let expected_digest = sha256(&bytes[..signed_end]);
        let stored_digest = &bytes[signed_end..expected_total];
        if !ct_eq_32(&expected_digest, stored_digest) {
            return Err(CufflinksHotswapError::IntegrityCheckFailed);
        }

        // 3. Parse payload
        let mut pos = HEADER_LEN;
        let generation = take_u64(bytes, &mut pos);
        let adapter_powered = parse_bool(take_u8(bytes, &mut pos))?;
        let discoverable = parse_bool(take_u8(bytes, &mut pos))?;
        let active_tag = take_u8(bytes, &mut pos);
        let active_raw_idx = take_u8(bytes, &mut pos);
        let active_audio_device_idx = match active_tag {
            0 => {
                if active_raw_idx != 0 {
                    return Err(CufflinksHotswapError::InvalidOptionTag {
                        raw: active_raw_idx,
                    });
                }
                None
            }
            1 => Some(active_raw_idx),
            _ => return Err(CufflinksHotswapError::InvalidOptionTag { raw: active_tag }),
        };
        let paired_device_count = take_u8(bytes, &mut pos);

        let count = paired_device_count as usize;
        if count > MAX_PAIRED_DEVICES {
            return Err(CufflinksHotswapError::TooManyPairedDevices {
                count,
                max: MAX_PAIRED_DEVICES,
            });
        }
        let expected_payload_len = BASE_PAYLOAD_LEN + count * DEVICE_RECORD_LEN;
        if payload_len != expected_payload_len {
            if payload_len < expected_payload_len {
                return Err(CufflinksHotswapError::TruncatedPayload);
            }
            return Err(CufflinksHotswapError::TrailingBytes {
                extra: payload_len - expected_payload_len,
            });
        }

        let mut paired_devices = [BtDeviceLease::EMPTY; MAX_PAIRED_DEVICES];
        let mut i = 0;
        while i < count {
            let mut bd_addr = [0u8; 6];
            bd_addr.copy_from_slice(&bytes[pos..pos + 6]);
            pos += 6;
            let connected = parse_bool(take_u8(bytes, &mut pos))?;
            let le_audio_cis_handle = take_u16(bytes, &mut pos);
            let codec_id = take_u8(bytes, &mut pos);
            let battery_pct = take_u8(bytes, &mut pos);
            let rssi_dbm = take_u8(bytes, &mut pos) as i8;
            let multipoint_slot = take_u8(bytes, &mut pos);
            paired_devices[i] = BtDeviceLease {
                bd_addr,
                connected,
                le_audio_cis_handle,
                codec_id,
                battery_pct,
                rssi_dbm,
                multipoint_slot,
            };
            i += 1;
        }

        let state = Self {
            generation,
            adapter_powered,
            discoverable,
            paired_devices,
            paired_device_count,
            active_audio_device_idx,
        };

        // 4. Enforce all domain safety invariants
        state.validate()?;
        Ok(state)
    }

    /// Decodes a capsule or falls back to [`Self::fail_closed`] (`adapter_powered = false`,
    /// `discoverable = false`) if the capsule is corrupt or fails validation.
    pub fn decode_or_fail_closed(bytes: &[u8]) -> Self {
        match Self::decode(bytes) {
            Ok(state) => state,
            Err(_) => Self::fail_closed(),
        }
    }
}

// ── Binary Wire Helpers ──────────────────────────────────────────────────────

#[inline]
fn write_slice(out: &mut [u8], pos: &mut usize, src: &[u8]) {
    let end = *pos + src.len();
    out[*pos..end].copy_from_slice(src);
    *pos = end;
}

#[inline]
fn write_u8(out: &mut [u8], pos: &mut usize, v: u8) {
    out[*pos] = v;
    *pos += 1;
}

#[inline]
fn write_u16(out: &mut [u8], pos: &mut usize, v: u16) {
    write_slice(out, pos, &v.to_le_bytes());
}

#[inline]
fn write_u32(out: &mut [u8], pos: &mut usize, v: u32) {
    write_slice(out, pos, &v.to_le_bytes());
}

#[inline]
fn write_u64(out: &mut [u8], pos: &mut usize, v: u64) {
    write_slice(out, pos, &v.to_le_bytes());
}

#[inline]
fn read_u16(src: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([src[off], src[off + 1]])
}

#[inline]
fn read_u32(src: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]])
}

#[inline]
fn take_u8(src: &[u8], pos: &mut usize) -> u8 {
    let v = src[*pos];
    *pos += 1;
    v
}

#[inline]
fn take_u16(src: &[u8], pos: &mut usize) -> u16 {
    let v = u16::from_le_bytes([src[*pos], src[*pos + 1]]);
    *pos += 2;
    v
}

#[inline]
fn take_u64(src: &[u8], pos: &mut usize) -> u64 {
    let v = u64::from_le_bytes([
        src[*pos],
        src[*pos + 1],
        src[*pos + 2],
        src[*pos + 3],
        src[*pos + 4],
        src[*pos + 5],
        src[*pos + 6],
        src[*pos + 7],
    ]);
    *pos += 8;
    v
}

#[inline]
const fn parse_bool(raw: u8) -> Result<bool, CufflinksHotswapError> {
    match raw {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(CufflinksHotswapError::InvalidBoolByte { raw }),
    }
}

/// Constant-time 32-byte digest comparison.
#[inline]
fn ct_eq_32(a: &[u8; 32], b: &[u8]) -> bool {
    if b.len() != 32 {
        return false;
    }
    let mut diff: u8 = 0;
    let mut i = 0;
    while i < 32 {
        diff |= a[i] ^ b[i];
        i += 1;
    }
    diff == 0
}

// ── Built-in Zero-Dependency FIPS 180-4 SHA-256 ──────────────────────────────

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

const SHA256_IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

#[inline]
fn sha256_compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    let mut i = 0;
    while i < 16 {
        let j = i * 4;
        w[i] = u32::from_be_bytes([block[j], block[j + 1], block[j + 2], block[j + 3]]);
        i += 1;
    }
    while i < 64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
        i += 1;
    }

    let mut a = state[0];
    let mut b = state[1];
    let mut c = state[2];
    let mut d = state[3];
    let mut e = state[4];
    let mut f = state[5];
    let mut g = state[6];
    let mut h = state[7];

    let mut round = 0;
    while round < 64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[round])
            .wrapping_add(w[round]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
        round += 1;
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

/// Computes the FIPS 180-4 SHA-256 digest of `data` using zero heap memory.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut state = SHA256_IV;
    let mut offset = 0;
    let mut block = [0u8; 64];

    while offset + 64 <= data.len() {
        block.copy_from_slice(&data[offset..offset + 64]);
        sha256_compress(&mut state, &block);
        offset += 64;
    }

    let rem = data.len() - offset;
    block = [0u8; 64];
    block[..rem].copy_from_slice(&data[offset..]);
    block[rem] = 0x80;

    if rem >= 56 {
        sha256_compress(&mut state, &block);
        block = [0u8; 64];
    }

    let bit_len = (data.len() as u64).wrapping_mul(8);
    block[56..64].copy_from_slice(&bit_len.to_be_bytes());
    sha256_compress(&mut state, &block);

    let mut out = [0u8; 32];
    let mut i = 0;
    while i < 8 {
        let bytes = state[i].to_be_bytes();
        out[i * 4..i * 4 + 4].copy_from_slice(&bytes);
        i += 1;
    }
    out
}

// ── Unit Tests ───────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_state() -> CufflinksHotswapState {
        let mut s = CufflinksHotswapState::new(77, true);
        s.discoverable = true;
        let idx0 = s
            .add_paired_device(BtDeviceLease {
                bd_addr: [0x11, 0x22, 0x33, 0x44, 0x55, 0x66],
                connected: true,
                le_audio_cis_handle: 0x0102,
                codec_id: 0x06, // LC3
                battery_pct: 92,
                rssi_dbm: -48,
                multipoint_slot: 0,
            })
            .unwrap();
        s.add_paired_device(BtDeviceLease {
            bd_addr: [0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF],
            connected: false,
            le_audio_cis_handle: 0,
            codec_id: 0x00,
            battery_pct: 64,
            rssi_dbm: -75,
            multipoint_slot: 1,
        })
        .unwrap();
        s.active_audio_device_idx = Some(idx0);
        s
    }

    #[test]
    fn roundtrip_full_cufflinks_state_preserves_all_fields() {
        let state = sample_state();
        let mut buf = [0u8; MAX_ENCODED_LEN];
        let written = state.encode(&mut buf).expect("valid state must encode");
        assert_eq!(written, state.encoded_len());
        assert_eq!(&buf[0..4], b"SXBT");

        let decoded = CufflinksHotswapState::decode(&buf[..written]).expect("must decode");
        assert_eq!(decoded, state);
        assert_eq!(decoded.active_devices().len(), 2);
        assert_eq!(decoded.active_audio_device_idx, Some(0));
        assert_eq!(decoded.paired_devices[0].rssi_dbm, -48);
        assert_eq!(decoded.paired_devices[1].rssi_dbm, -75);
        assert!(decoded.effective_discoverable());
    }

    #[test]
    fn rejects_active_audio_device_pointing_to_disconnected_device() {
        let mut s = sample_state();
        // Device 1 is paired but disconnected.
        s.active_audio_device_idx = Some(1);
        let mut buf = [0u8; MAX_ENCODED_LEN];
        assert_eq!(
            s.encode(&mut buf),
            Err(CufflinksHotswapError::ActiveAudioDeviceDisconnected { idx: 1 })
        );
    }

    #[test]
    fn rejects_active_audio_device_index_out_of_bounds() {
        let mut s = sample_state();
        s.active_audio_device_idx = Some(2);
        assert_eq!(
            s.validate(),
            Err(CufflinksHotswapError::ActiveAudioIndexOutOfBounds { idx: 2, count: 2 })
        );
    }

    #[test]
    fn rejects_duplicate_bd_addr_and_device_table_overflow() {
        let mut s = CufflinksHotswapState::new(10, true);
        for i in 0..(MAX_PAIRED_DEVICES as u8) {
            s.add_paired_device(BtDeviceLease {
                bd_addr: [0xDE, 0xAD, 0xBE, 0xEF, 0x00, i],
                connected: false,
                le_audio_cis_handle: 0,
                codec_id: 6,
                battery_pct: 50,
                rssi_dbm: -60,
                multipoint_slot: i,
            })
            .expect("within 16-device bound");
        }
        assert_eq!(s.paired_device_count as usize, MAX_PAIRED_DEVICES);

        // 17th device must be rejected.
        assert_eq!(
            s.add_paired_device(BtDeviceLease {
                bd_addr: [0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x00],
                connected: false,
                le_audio_cis_handle: 0,
                codec_id: 6,
                battery_pct: 50,
                rssi_dbm: -60,
                multipoint_slot: 0,
            }),
            Err(CufflinksHotswapError::TooManyPairedDevices {
                count: 17,
                max: MAX_PAIRED_DEVICES,
            })
        );

        // Duplicate BD_ADDR must be rejected.
        let mut dup = CufflinksHotswapState::new(11, true);
        let addr = [0x01, 0x02, 0x03, 0x04, 0x05, 0x06];
        dup.add_paired_device(BtDeviceLease {
            bd_addr: addr,
            connected: true,
            le_audio_cis_handle: 0x0040,
            codec_id: 6,
            battery_pct: 80,
            rssi_dbm: -55,
            multipoint_slot: 0,
        })
        .unwrap();
        assert_eq!(
            dup.add_paired_device(BtDeviceLease {
                bd_addr: addr,
                connected: false,
                le_audio_cis_handle: 0,
                codec_id: 6,
                battery_pct: 80,
                rssi_dbm: -55,
                multipoint_slot: 1,
            }),
            Err(CufflinksHotswapError::DuplicateBdAddr { bd_addr: addr })
        );
    }

    #[test]
    fn discoverable_fails_closed_when_adapter_powered_off() {
        let mut s = CufflinksHotswapState::new(12, false);
        s.discoverable = true;
        assert!(!s.effective_discoverable());
        assert_eq!(
            s.validate(),
            Err(CufflinksHotswapError::DiscoverableWhilePoweredOff)
        );

        s.sanitize_fail_closed();
        assert!(!s.discoverable);
        assert_eq!(s.validate(), Ok(()));

        // Powering off via set_adapter_powered clears discoverable automatically.
        let mut s2 = CufflinksHotswapState::new(13, true);
        s2.discoverable = true;
        assert!(s2.effective_discoverable());
        s2.set_adapter_powered(false);
        assert!(!s2.adapter_powered);
        assert!(!s2.discoverable);
        assert_eq!(s2.validate(), Ok(()));
    }

    #[test]
    fn rejects_battery_pct_out_of_range() {
        let mut s = CufflinksHotswapState::new(14, true);
        assert_eq!(
            s.add_paired_device(BtDeviceLease {
                bd_addr: [0x10, 0x20, 0x30, 0x40, 0x50, 0x60],
                connected: true,
                le_audio_cis_handle: 1,
                codec_id: 6,
                battery_pct: 101,
                rssi_dbm: -50,
                multipoint_slot: 0,
            }),
            Err(CufflinksHotswapError::BatteryPctOutOfRange {
                idx: 0,
                battery_pct: 101,
            })
        );
    }

    #[test]
    fn rejects_tampered_payload_or_digest_via_sha256() {
        let state = sample_state();
        let mut buf = [0u8; MAX_ENCODED_LEN];
        let written = state.encode(&mut buf).unwrap();

        // Flip a bit in the payload.
        let mut tampered_payload = buf;
        tampered_payload[HEADER_LEN + 1] ^= 0x04;
        assert_eq!(
            CufflinksHotswapState::decode(&tampered_payload[..written]),
            Err(CufflinksHotswapError::IntegrityCheckFailed)
        );

        // Flip a bit in the trailing digest.
        let mut tampered_digest = buf;
        tampered_digest[written - 2] ^= 0x01;
        assert_eq!(
            CufflinksHotswapState::decode(&tampered_digest[..written]),
            Err(CufflinksHotswapError::IntegrityCheckFailed)
        );
    }

    #[test]
    fn rejects_bad_header_buffer_too_small_truncation_and_trailing_bytes() {
        let state = sample_state();
        let mut small = [0u8; 10];
        assert_eq!(
            state.encode(&mut small),
            Err(CufflinksHotswapError::BufferTooSmall {
                required: state.encoded_len(),
                provided: 10,
            })
        );

        let mut buf = [0u8; MAX_ENCODED_LEN + 4];
        let written = state.encode(&mut buf).unwrap();

        // Bad magic
        let mut bad_magic = buf;
        bad_magic[3] = b'X';
        assert_eq!(
            CufflinksHotswapState::decode(&bad_magic[..written]),
            Err(CufflinksHotswapError::InvalidMagic)
        );

        // Bad version
        let mut bad_ver = buf;
        bad_ver[4..6].copy_from_slice(&9u16.to_le_bytes());
        assert_eq!(
            CufflinksHotswapState::decode(&bad_ver[..written]),
            Err(CufflinksHotswapError::UnsupportedVersion {
                found: 9,
                expected: CAPSULE_VERSION,
            })
        );

        // Non-zero reserved
        let mut bad_res = buf;
        bad_res[6..8].copy_from_slice(&0x00FFu16.to_le_bytes());
        assert_eq!(
            CufflinksHotswapState::decode(&bad_res[..written]),
            Err(CufflinksHotswapError::NonZeroReservedHeader)
        );

        // Truncated
        assert_eq!(
            CufflinksHotswapState::decode(&buf[..written - 1]),
            Err(CufflinksHotswapError::TruncatedPayload)
        );

        // Trailing bytes
        assert_eq!(
            CufflinksHotswapState::decode(&buf[..written + 3]),
            Err(CufflinksHotswapError::TrailingBytes { extra: 3 })
        );
    }

    #[test]
    fn rejects_forged_capsule_with_valid_sha256_violating_invariants() {
        // Forged capsule: adapter_powered = false, discoverable = true, with valid SHA-256.
        let state = sample_state();
        let mut buf = [0u8; MAX_ENCODED_LEN];
        let written = state.encode(&mut buf).unwrap();

        // adapter_powered sits at HEADER_LEN + 8; discoverable is already 1 at HEADER_LEN + 9.
        buf[HEADER_LEN + 8] = 0;
        let signed_end = written - SHA256_LEN;
        let forged_digest = sha256(&buf[..signed_end]);
        buf[signed_end..written].copy_from_slice(&forged_digest);

        assert_eq!(
            CufflinksHotswapState::decode(&buf[..written]),
            Err(CufflinksHotswapError::DiscoverableWhilePoweredOff)
        );

        // Forged capsule: duplicate BD_ADDR with valid SHA-256.
        let mut buf2 = [0u8; MAX_ENCODED_LEN];
        let written2 = state.encode(&mut buf2).unwrap();
        let dev0_off = HEADER_LEN + BASE_PAYLOAD_LEN;
        let dev1_off = dev0_off + DEVICE_RECORD_LEN;
        let addr0 = [
            buf2[dev0_off],
            buf2[dev0_off + 1],
            buf2[dev0_off + 2],
            buf2[dev0_off + 3],
            buf2[dev0_off + 4],
            buf2[dev0_off + 5],
        ];
        buf2[dev1_off..dev1_off + 6].copy_from_slice(&addr0);
        let digest2 = sha256(&buf2[..written2 - SHA256_LEN]);
        buf2[written2 - SHA256_LEN..written2].copy_from_slice(&digest2);

        assert_eq!(
            CufflinksHotswapState::decode(&buf2[..written2]),
            Err(CufflinksHotswapError::DuplicateBdAddr { bd_addr: addr0 })
        );
    }

    #[test]
    fn decode_or_fail_closed_and_sha256_vectors() {
        let fallback = CufflinksHotswapState::decode_or_fail_closed(b"corrupt");
        assert!(!fallback.adapter_powered);
        assert!(!fallback.discoverable);
        assert_eq!(fallback.paired_device_count, 0);
        assert_eq!(fallback.active_audio_device_idx, None);

        // SHA-256("abc")
        assert_eq!(
            sha256(b"abc"),
            [
                0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d,
                0xae, 0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10,
                0xff, 0x61, 0xf2, 0x00, 0x15, 0xad,
            ]
        );
    }
}
