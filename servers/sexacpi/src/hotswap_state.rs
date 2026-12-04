// SPDX-License-Identifier: GPL-3.0-only
//! `SexACPI` Power, Thermal & Fan Daemon Zero-Drop Live Hotswap State Capsule.
//!
//! Pure-Rust, zero-heap `#![no_std]`-compatible, `#![forbid(unsafe_code)]`,
//! pure-integer (`+soft-float` safe), zero-dependency state preservation and
//! deterministic binary codec for live `sexacpi` `hotswap` upgrades.
//!
//! ## Safety & Integrity Guarantees
//! 1. **Thermal Trip-Point Ordering**: Every active thermal zone strictly
//!    enforces `trip_critical_mc > trip_passive_mc` (millidegrees Celsius) and
//!    unique `zone_id`s across up to [`MAX_THERMAL_ZONES`] (16) zones.
//! 2. **Fail-Safe Fan Floor**: `fan_pwm_permille` is bounded to `0..=1000` and
//!    must never drop to `0` when `temp_millicelsius >= trip_passive_mc`.
//! 3. **Bounded Battery & Power State**: `battery_soc_permille` is strictly
//!    validated in `0..=1000`, along with canonical `PowerProfile`, `ac_online`,
//!    `lid_closed`, and `inhibit_sleep_leases`.
//! 4. **FIPS 180-4 SHA-256 Integrity Seal**: Every encoded capsule is framed
//!    with magic `b"SXAC"`, version `1`, reserved zero bytes, explicit payload
//!    length, and a trailing 32-byte SHA-256 digest verified in constant time
//!    before any state is hydrated.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), allow(dead_code))]

/// Capsule magic bytes (`SXAC` = SexACPI Hotswap Capsule).
pub const CAPSULE_MAGIC: [u8; 4] = *b"SXAC";
/// Binary capsule wire format version.
pub const CAPSULE_VERSION: u16 = 1;
/// Maximum number of preserved ACPI thermal zones.
pub const MAX_THERMAL_ZONES: usize = 16;
/// Maximum permille value (`1000` = 100.0%).
pub const MAX_PERMILLE: u16 = 1_000;
/// Default minimum fail-safe fan PWM permille (25.0%) applied when enforcing
/// the fail-safe floor at or above `trip_passive_mc`.
pub const FAILSAFE_FAN_FLOOR_PERMILLE: u16 = 250;
/// Fixed header length: `magic(4) + version(2) + reserved(2) + payload_len(4)`.
pub const HEADER_LEN: usize = 12;
/// Trailing FIPS 180-4 SHA-256 digest length in bytes.
pub const SHA256_LEN: usize = 32;
/// Fixed base payload length before thermal zone records:
/// `generation(8) + power_profile(1) + battery_soc_permille(2) + ac_online(1)
///  + lid_closed(1) + inhibit_sleep_leases(4) + thermal_zone_count(1) = 18`.
pub const BASE_PAYLOAD_LEN: usize = 18;
/// Fixed encoded byte length of one [`ThermalZoneState`] record:
/// `zone_id(2) + temp_millicelsius(4) + trip_passive_mc(4)
///  + trip_critical_mc(4) + fan_pwm_permille(2) = 16`.
pub const THERMAL_ZONE_RECORD_LEN: usize = 16;
/// Maximum payload length in bytes (`18 + 16 * 16 = 274`).
pub const MAX_PAYLOAD_LEN: usize = BASE_PAYLOAD_LEN + MAX_THERMAL_ZONES * THERMAL_ZONE_RECORD_LEN;
/// Maximum total encoded capsule length in bytes (`12 + 274 + 32 = 318`).
pub const MAX_ENCODED_LEN: usize = HEADER_LEN + MAX_PAYLOAD_LEN + SHA256_LEN;

/// Errors returned during `sexacpi` hotswap state validation, encoding, or decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcpiHotswapError {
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
    /// Encoded `PowerProfile` discriminant was not recognized.
    InvalidPowerProfile { raw: u8 },
    /// Encoded boolean byte was neither `0` nor `1`.
    InvalidBoolByte { raw: u8 },
    /// Thermal zone count exceeded [`MAX_THERMAL_ZONES`].
    TooManyThermalZones { count: usize, max: usize },
    /// Duplicate `zone_id` encountered among active thermal zones.
    DuplicateZoneId { zone_id: u16 },
    /// Thermal zone violated `trip_critical_mc > trip_passive_mc`.
    InvalidTripPoints {
        zone_id: u16,
        trip_passive_mc: i32,
        trip_critical_mc: i32,
    },
    /// Thermal zone `fan_pwm_permille` exceeded [`MAX_PERMILLE`] (`1000`).
    FanPwmOutOfRange {
        zone_id: u16,
        fan_pwm_permille: u16,
    },
    /// Fail-safe fan floor violated: `fan_pwm_permille == 0` while
    /// `temp_millicelsius >= trip_passive_mc`.
    FailsafeFanFloorViolated {
        zone_id: u16,
        temp_millicelsius: i32,
        trip_passive_mc: i32,
    },
    /// Battery state-of-charge exceeded [`MAX_PERMILLE`] (`1000`).
    BatterySocOutOfRange { battery_soc_permille: u16 },
}

/// Active system power profile preserved across `sexacpi` live hotswap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PowerProfile {
    /// Maximum performance / turbo thermal envelope.
    Performance,
    /// Default balanced power and acoustic policy.
    Balanced,
    /// Aggressive power-saving / extended battery policy.
    PowerSaver,
}

impl PowerProfile {
    /// Canonical single-byte wire representation.
    #[inline]
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::Performance => 0,
            Self::Balanced => 1,
            Self::PowerSaver => 2,
        }
    }

    /// Parses a canonical wire byte into a [`PowerProfile`].
    #[inline]
    pub const fn from_u8(raw: u8) -> Result<Self, AcpiHotswapError> {
        match raw {
            0 => Ok(Self::Performance),
            1 => Ok(Self::Balanced),
            2 => Ok(Self::PowerSaver),
            _ => Err(AcpiHotswapError::InvalidPowerProfile { raw }),
        }
    }
}

/// Preserved state of a single ACPI thermal zone and its associated fan PWM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThermalZoneState {
    /// Unique ACPI thermal zone identifier.
    pub zone_id: u16,
    /// Last measured temperature in millidegrees Celsius (e.g., `65_000` = 65.0 C).
    pub temp_millicelsius: i32,
    /// Passive cooling trip point in millidegrees Celsius.
    pub trip_passive_mc: i32,
    /// Critical shutdown trip point in millidegrees Celsius (`> trip_passive_mc`).
    pub trip_critical_mc: i32,
    /// Active fan PWM duty cycle in permille (`0..=1000`).
    pub fan_pwm_permille: u16,
}

impl ThermalZoneState {
    /// Canonical zeroed placeholder for unused array slots.
    pub const EMPTY: Self = Self {
        zone_id: 0,
        temp_millicelsius: 0,
        trip_passive_mc: 0,
        trip_critical_mc: 0,
        fan_pwm_permille: 0,
    };

    /// Validates thermal trip ordering, PWM range, and fail-safe fan floor.
    pub const fn validate(&self) -> Result<(), AcpiHotswapError> {
        if self.trip_critical_mc <= self.trip_passive_mc {
            return Err(AcpiHotswapError::InvalidTripPoints {
                zone_id: self.zone_id,
                trip_passive_mc: self.trip_passive_mc,
                trip_critical_mc: self.trip_critical_mc,
            });
        }
        if self.fan_pwm_permille > MAX_PERMILLE {
            return Err(AcpiHotswapError::FanPwmOutOfRange {
                zone_id: self.zone_id,
                fan_pwm_permille: self.fan_pwm_permille,
            });
        }
        if self.temp_millicelsius >= self.trip_passive_mc && self.fan_pwm_permille == 0 {
            return Err(AcpiHotswapError::FailsafeFanFloorViolated {
                zone_id: self.zone_id,
                temp_millicelsius: self.temp_millicelsius,
                trip_passive_mc: self.trip_passive_mc,
            });
        }
        Ok(())
    }

    /// Clamps `fan_pwm_permille` to [`MAX_PERMILLE`] and enforces the fail-safe
    /// fan floor ([`FAILSAFE_FAN_FLOOR_PERMILLE`]) whenever
    /// `temp_millicelsius >= trip_passive_mc`.
    #[inline]
    pub fn enforce_failsafe_fan_floor(&mut self) {
        if self.fan_pwm_permille > MAX_PERMILLE {
            self.fan_pwm_permille = MAX_PERMILLE;
        }
        if self.temp_millicelsius >= self.trip_passive_mc
            && self.fan_pwm_permille < FAILSAFE_FAN_FLOOR_PERMILLE
        {
            self.fan_pwm_permille = FAILSAFE_FAN_FLOOR_PERMILLE;
        }
    }
}

impl Default for ThermalZoneState {
    fn default() -> Self {
        Self::EMPTY
    }
}

/// Complete `SexACPI` zero-drop live hotswap state snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AcpiHotswapState {
    /// Monotonic hotswap generation counter.
    pub generation: u64,
    /// Active system power profile.
    pub power_profile: PowerProfile,
    /// Bounded table of up to [`MAX_THERMAL_ZONES`] (16) thermal zones.
    pub thermal_zones: [ThermalZoneState; MAX_THERMAL_ZONES],
    /// Number of valid entries in `thermal_zones[..thermal_zone_count]`.
    pub thermal_zone_count: u8,
    /// Battery state of charge in permille (`0..=1000`).
    pub battery_soc_permille: u16,
    /// Whether external AC mains power is online.
    pub ac_online: bool,
    /// Whether the laptop lid switch is closed.
    pub lid_closed: bool,
    /// Active sleep-inhibit lease count held by callers.
    pub inhibit_sleep_leases: u32,
}

impl AcpiHotswapState {
    /// Creates an empty, valid [`AcpiHotswapState`] with zero thermal zones.
    pub const fn new(generation: u64, power_profile: PowerProfile) -> Self {
        Self {
            generation,
            power_profile,
            thermal_zones: [ThermalZoneState::EMPTY; MAX_THERMAL_ZONES],
            thermal_zone_count: 0,
            battery_soc_permille: MAX_PERMILLE,
            ac_online: true,
            lid_closed: false,
            inhibit_sleep_leases: 0,
        }
    }

    /// Returns a slice of the active thermal zones.
    #[inline]
    pub fn active_zones(&self) -> &[ThermalZoneState] {
        let count = (self.thermal_zone_count as usize).min(MAX_THERMAL_ZONES);
        &self.thermal_zones[..count]
    }

    /// Appends a validated thermal zone to the state table.
    pub fn add_thermal_zone(&mut self, zone: ThermalZoneState) -> Result<(), AcpiHotswapError> {
        let count = self.thermal_zone_count as usize;
        if count >= MAX_THERMAL_ZONES {
            return Err(AcpiHotswapError::TooManyThermalZones {
                count: count + 1,
                max: MAX_THERMAL_ZONES,
            });
        }
        zone.validate()?;
        let mut i = 0;
        while i < count {
            if self.thermal_zones[i].zone_id == zone.zone_id {
                return Err(AcpiHotswapError::DuplicateZoneId {
                    zone_id: zone.zone_id,
                });
            }
            i += 1;
        }
        self.thermal_zones[count] = zone;
        self.thermal_zone_count = (count + 1) as u8;
        Ok(())
    }

    /// Enforces the fail-safe fan floor across all active thermal zones.
    pub fn enforce_failsafe_fan_floors(&mut self) {
        let count = (self.thermal_zone_count as usize).min(MAX_THERMAL_ZONES);
        let mut i = 0;
        while i < count {
            self.thermal_zones[i].enforce_failsafe_fan_floor();
            i += 1;
        }
    }

    /// Validates all safety invariants on this state snapshot.
    pub fn validate(&self) -> Result<(), AcpiHotswapError> {
        let count = self.thermal_zone_count as usize;
        if count > MAX_THERMAL_ZONES {
            return Err(AcpiHotswapError::TooManyThermalZones {
                count,
                max: MAX_THERMAL_ZONES,
            });
        }
        if self.battery_soc_permille > MAX_PERMILLE {
            return Err(AcpiHotswapError::BatterySocOutOfRange {
                battery_soc_permille: self.battery_soc_permille,
            });
        }
        let mut i = 0;
        while i < count {
            self.thermal_zones[i].validate()?;
            let mut j = 0;
            while j < i {
                if self.thermal_zones[j].zone_id == self.thermal_zones[i].zone_id {
                    return Err(AcpiHotswapError::DuplicateZoneId {
                        zone_id: self.thermal_zones[i].zone_id,
                    });
                }
                j += 1;
            }
            i += 1;
        }
        Ok(())
    }

    /// Exact serialized byte length for the current active zone count.
    #[inline]
    pub const fn encoded_len(&self) -> usize {
        let payload_len =
            BASE_PAYLOAD_LEN + (self.thermal_zone_count as usize) * THERMAL_ZONE_RECORD_LEN;
        HEADER_LEN + payload_len + SHA256_LEN
    }

    /// Validates and encodes this state into `out` with magic `b"SXAC"`,
    /// version `1`, and a trailing FIPS 180-4 SHA-256 integrity seal.
    ///
    /// Returns the number of bytes written to `out`.
    pub fn encode(&self, out: &mut [u8]) -> Result<usize, AcpiHotswapError> {
        self.validate()?;
        let count = self.thermal_zone_count as usize;
        let payload_len = BASE_PAYLOAD_LEN + count * THERMAL_ZONE_RECORD_LEN;
        let total_len = HEADER_LEN + payload_len + SHA256_LEN;
        if out.len() < total_len {
            return Err(AcpiHotswapError::BufferTooSmall {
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

        // Base payload (18 bytes)
        write_u64(out, &mut pos, self.generation);
        write_u8(out, &mut pos, self.power_profile.to_u8());
        write_u16(out, &mut pos, self.battery_soc_permille);
        write_u8(out, &mut pos, u8::from(self.ac_online));
        write_u8(out, &mut pos, u8::from(self.lid_closed));
        write_u32(out, &mut pos, self.inhibit_sleep_leases);
        write_u8(out, &mut pos, self.thermal_zone_count);

        // Thermal zone records (16 bytes each)
        let mut i = 0;
        while i < count {
            let z = &self.thermal_zones[i];
            write_u16(out, &mut pos, z.zone_id);
            write_i32(out, &mut pos, z.temp_millicelsius);
            write_i32(out, &mut pos, z.trip_passive_mc);
            write_i32(out, &mut pos, z.trip_critical_mc);
            write_u16(out, &mut pos, z.fan_pwm_permille);
            i += 1;
        }

        // SHA-256 seal over header + payload
        let digest = sha256(&out[..pos]);
        write_slice(out, &mut pos, &digest);

        Ok(pos)
    }

    /// Verifies the header, exact length, SHA-256 integrity seal, and all
    /// thermal/power safety invariants, returning the decoded [`AcpiHotswapState`].
    pub fn decode(bytes: &[u8]) -> Result<Self, AcpiHotswapError> {
        let min_len = HEADER_LEN + BASE_PAYLOAD_LEN + SHA256_LEN;
        if bytes.len() < min_len {
            return Err(AcpiHotswapError::TruncatedPayload);
        }

        // 1. Header validation
        if bytes[0..4] != CAPSULE_MAGIC {
            return Err(AcpiHotswapError::InvalidMagic);
        }
        let version = read_u16(bytes, 4);
        if version != CAPSULE_VERSION {
            return Err(AcpiHotswapError::UnsupportedVersion {
                found: version,
                expected: CAPSULE_VERSION,
            });
        }
        let reserved = read_u16(bytes, 6);
        if reserved != 0 {
            return Err(AcpiHotswapError::NonZeroReservedHeader);
        }
        let payload_len = read_u32(bytes, 8) as usize;
        if payload_len < BASE_PAYLOAD_LEN || payload_len > MAX_PAYLOAD_LEN {
            return Err(AcpiHotswapError::TruncatedPayload);
        }

        let expected_total = HEADER_LEN + payload_len + SHA256_LEN;
        if bytes.len() < expected_total {
            return Err(AcpiHotswapError::TruncatedPayload);
        }
        if bytes.len() > expected_total {
            return Err(AcpiHotswapError::TrailingBytes {
                extra: bytes.len() - expected_total,
            });
        }

        // 2. Constant-time SHA-256 verification before trusting payload fields
        let signed_end = HEADER_LEN + payload_len;
        let expected_digest = sha256(&bytes[..signed_end]);
        let stored_digest = &bytes[signed_end..expected_total];
        if !ct_eq_32(&expected_digest, stored_digest) {
            return Err(AcpiHotswapError::IntegrityCheckFailed);
        }

        // 3. Parse payload
        let mut pos = HEADER_LEN;
        let generation = take_u64(bytes, &mut pos);
        let power_profile = PowerProfile::from_u8(take_u8(bytes, &mut pos))?;
        let battery_soc_permille = take_u16(bytes, &mut pos);
        let ac_online = parse_bool(take_u8(bytes, &mut pos))?;
        let lid_closed = parse_bool(take_u8(bytes, &mut pos))?;
        let inhibit_sleep_leases = take_u32(bytes, &mut pos);
        let thermal_zone_count = take_u8(bytes, &mut pos);

        let count = thermal_zone_count as usize;
        if count > MAX_THERMAL_ZONES {
            return Err(AcpiHotswapError::TooManyThermalZones {
                count,
                max: MAX_THERMAL_ZONES,
            });
        }
        let expected_payload_len = BASE_PAYLOAD_LEN + count * THERMAL_ZONE_RECORD_LEN;
        if payload_len != expected_payload_len {
            if payload_len < expected_payload_len {
                return Err(AcpiHotswapError::TruncatedPayload);
            }
            return Err(AcpiHotswapError::TrailingBytes {
                extra: payload_len - expected_payload_len,
            });
        }

        let mut thermal_zones = [ThermalZoneState::EMPTY; MAX_THERMAL_ZONES];
        let mut i = 0;
        while i < count {
            let zone_id = take_u16(bytes, &mut pos);
            let temp_millicelsius = take_i32(bytes, &mut pos);
            let trip_passive_mc = take_i32(bytes, &mut pos);
            let trip_critical_mc = take_i32(bytes, &mut pos);
            let fan_pwm_permille = take_u16(bytes, &mut pos);
            thermal_zones[i] = ThermalZoneState {
                zone_id,
                temp_millicelsius,
                trip_passive_mc,
                trip_critical_mc,
                fan_pwm_permille,
            };
            i += 1;
        }

        let state = Self {
            generation,
            power_profile,
            thermal_zones,
            thermal_zone_count,
            battery_soc_permille,
            ac_online,
            lid_closed,
            inhibit_sleep_leases,
        };

        // 4. Enforce all domain safety invariants
        state.validate()?;
        Ok(state)
    }

    /// Decodes a capsule or falls back to a safe default `Balanced` state if
    /// the capsule is corrupt or fails validation.
    pub fn decode_or_failsafe(bytes: &[u8]) -> Self {
        match Self::decode(bytes) {
            Ok(state) => state,
            Err(_) => Self::new(0, PowerProfile::Balanced),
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
fn write_i32(out: &mut [u8], pos: &mut usize, v: i32) {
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
fn take_u32(src: &[u8], pos: &mut usize) -> u32 {
    let v = u32::from_le_bytes([src[*pos], src[*pos + 1], src[*pos + 2], src[*pos + 3]]);
    *pos += 4;
    v
}

#[inline]
fn take_i32(src: &[u8], pos: &mut usize) -> i32 {
    let v = i32::from_le_bytes([src[*pos], src[*pos + 1], src[*pos + 2], src[*pos + 3]]);
    *pos += 4;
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
const fn parse_bool(raw: u8) -> Result<bool, AcpiHotswapError> {
    match raw {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(AcpiHotswapError::InvalidBoolByte { raw }),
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

    fn sample_state() -> AcpiHotswapState {
        let mut s = AcpiHotswapState::new(42, PowerProfile::Performance);
        s.battery_soc_permille = 835;
        s.ac_online = true;
        s.lid_closed = false;
        s.inhibit_sleep_leases = 3;
        s.add_thermal_zone(ThermalZoneState {
            zone_id: 1,
            temp_millicelsius: 78_500,
            trip_passive_mc: 75_000,
            trip_critical_mc: 105_000,
            fan_pwm_permille: 640,
        })
        .unwrap();
        s.add_thermal_zone(ThermalZoneState {
            zone_id: 2,
            temp_millicelsius: 41_200,
            trip_passive_mc: 65_000,
            trip_critical_mc: 95_000,
            fan_pwm_permille: 0, // below passive trip: silent fan allowed
        })
        .unwrap();
        s
    }

    #[test]
    fn roundtrip_full_acpi_state_preserves_all_fields() {
        let state = sample_state();
        let mut buf = [0u8; MAX_ENCODED_LEN];
        let written = state.encode(&mut buf).expect("valid state must encode");
        assert_eq!(written, state.encoded_len());
        assert_eq!(&buf[0..4], b"SXAC");

        let decoded = AcpiHotswapState::decode(&buf[..written]).expect("must decode cleanly");
        assert_eq!(decoded, state);
        assert_eq!(decoded.active_zones().len(), 2);
        assert_eq!(decoded.generation, 42);
        assert_eq!(decoded.power_profile, PowerProfile::Performance);
        assert_eq!(decoded.battery_soc_permille, 835);
        assert_eq!(decoded.inhibit_sleep_leases, 3);
    }

    #[test]
    fn rejects_trip_critical_not_greater_than_passive() {
        let mut s = AcpiHotswapState::new(1, PowerProfile::Balanced);
        let equal_trips = ThermalZoneState {
            zone_id: 7,
            temp_millicelsius: 50_000,
            trip_passive_mc: 85_000,
            trip_critical_mc: 85_000,
            fan_pwm_permille: 200,
        };
        assert_eq!(
            s.add_thermal_zone(equal_trips),
            Err(AcpiHotswapError::InvalidTripPoints {
                zone_id: 7,
                trip_passive_mc: 85_000,
                trip_critical_mc: 85_000,
            })
        );

        let inverted_trips = ThermalZoneState {
            zone_id: 8,
            temp_millicelsius: 50_000,
            trip_passive_mc: 90_000,
            trip_critical_mc: 80_000,
            fan_pwm_permille: 200,
        };
        assert_eq!(
            s.add_thermal_zone(inverted_trips),
            Err(AcpiHotswapError::InvalidTripPoints {
                zone_id: 8,
                trip_passive_mc: 90_000,
                trip_critical_mc: 80_000,
            })
        );
    }

    #[test]
    fn rejects_zero_fan_at_or_above_passive_trip() {
        let mut s = AcpiHotswapState::new(2, PowerProfile::Balanced);
        let at_trip = ThermalZoneState {
            zone_id: 3,
            temp_millicelsius: 75_000,
            trip_passive_mc: 75_000,
            trip_critical_mc: 100_000,
            fan_pwm_permille: 0,
        };
        assert_eq!(
            s.add_thermal_zone(at_trip),
            Err(AcpiHotswapError::FailsafeFanFloorViolated {
                zone_id: 3,
                temp_millicelsius: 75_000,
                trip_passive_mc: 75_000,
            })
        );

        let above_trip = ThermalZoneState {
            zone_id: 4,
            temp_millicelsius: 88_000,
            trip_passive_mc: 75_000,
            trip_critical_mc: 100_000,
            fan_pwm_permille: 0,
        };
        assert_eq!(
            s.add_thermal_zone(above_trip),
            Err(AcpiHotswapError::FailsafeFanFloorViolated {
                zone_id: 4,
                temp_millicelsius: 88_000,
                trip_passive_mc: 75_000,
            })
        );
    }

    #[test]
    fn enforces_failsafe_fan_floor_and_allows_zero_below_passive() {
        let mut s = AcpiHotswapState::new(3, PowerProfile::PowerSaver);
        s.thermal_zones[0] = ThermalZoneState {
            zone_id: 1,
            temp_millicelsius: 80_000,
            trip_passive_mc: 75_000,
            trip_critical_mc: 100_000,
            fan_pwm_permille: 0,
        };
        s.thermal_zones[1] = ThermalZoneState {
            zone_id: 2,
            temp_millicelsius: 40_000,
            trip_passive_mc: 75_000,
            trip_critical_mc: 100_000,
            fan_pwm_permille: 0,
        };
        s.thermal_zone_count = 2;

        // Before enforcement, validation fails on zone 1.
        assert!(matches!(
            s.validate(),
            Err(AcpiHotswapError::FailsafeFanFloorViolated { zone_id: 1, .. })
        ));

        s.enforce_failsafe_fan_floors();
        assert_eq!(s.thermal_zones[0].fan_pwm_permille, FAILSAFE_FAN_FLOOR_PERMILLE);
        assert_eq!(s.thermal_zones[1].fan_pwm_permille, 0);
        assert_eq!(s.validate(), Ok(()));
    }

    #[test]
    fn rejects_duplicate_zone_id_and_zone_table_overflow() {
        let mut s = AcpiHotswapState::new(4, PowerProfile::Balanced);
        for id in 0..(MAX_THERMAL_ZONES as u16) {
            s.add_thermal_zone(ThermalZoneState {
                zone_id: id,
                temp_millicelsius: 45_000,
                trip_passive_mc: 70_000,
                trip_critical_mc: 100_000,
                fan_pwm_permille: 300,
            })
            .expect("within 16-zone bound");
        }
        assert_eq!(s.thermal_zone_count as usize, MAX_THERMAL_ZONES);

        // 17th zone must be rejected.
        assert_eq!(
            s.add_thermal_zone(ThermalZoneState {
                zone_id: 99,
                temp_millicelsius: 45_000,
                trip_passive_mc: 70_000,
                trip_critical_mc: 100_000,
                fan_pwm_permille: 300,
            }),
            Err(AcpiHotswapError::TooManyThermalZones {
                count: 17,
                max: MAX_THERMAL_ZONES,
            })
        );

        // Duplicate zone ID must be rejected.
        let mut dup = AcpiHotswapState::new(5, PowerProfile::Balanced);
        let z = ThermalZoneState {
            zone_id: 10,
            temp_millicelsius: 45_000,
            trip_passive_mc: 70_000,
            trip_critical_mc: 100_000,
            fan_pwm_permille: 300,
        };
        dup.add_thermal_zone(z).unwrap();
        assert_eq!(
            dup.add_thermal_zone(z),
            Err(AcpiHotswapError::DuplicateZoneId { zone_id: 10 })
        );
    }

    #[test]
    fn rejects_out_of_range_battery_soc_and_fan_pwm() {
        let mut s = sample_state();
        s.battery_soc_permille = 1_001;
        let mut buf = [0u8; MAX_ENCODED_LEN];
        assert_eq!(
            s.encode(&mut buf),
            Err(AcpiHotswapError::BatterySocOutOfRange {
                battery_soc_permille: 1_001,
            })
        );

        let mut s2 = AcpiHotswapState::new(6, PowerProfile::Balanced);
        assert_eq!(
            s2.add_thermal_zone(ThermalZoneState {
                zone_id: 5,
                temp_millicelsius: 50_000,
                trip_passive_mc: 70_000,
                trip_critical_mc: 95_000,
                fan_pwm_permille: 1_001,
            }),
            Err(AcpiHotswapError::FanPwmOutOfRange {
                zone_id: 5,
                fan_pwm_permille: 1_001,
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
        tampered_payload[HEADER_LEN + 2] ^= 0x01;
        assert_eq!(
            AcpiHotswapState::decode(&tampered_payload[..written]),
            Err(AcpiHotswapError::IntegrityCheckFailed)
        );

        // Flip a bit in the trailing SHA-256 digest.
        let mut tampered_digest = buf;
        tampered_digest[written - 1] ^= 0x80;
        assert_eq!(
            AcpiHotswapState::decode(&tampered_digest[..written]),
            Err(AcpiHotswapError::IntegrityCheckFailed)
        );
    }

    #[test]
    fn rejects_bad_header_buffer_too_small_truncation_and_trailing_bytes() {
        let state = sample_state();
        let mut small = [0u8; 16];
        assert_eq!(
            state.encode(&mut small),
            Err(AcpiHotswapError::BufferTooSmall {
                required: state.encoded_len(),
                provided: 16,
            })
        );

        let mut buf = [0u8; MAX_ENCODED_LEN + 4];
        let written = state.encode(&mut buf).unwrap();

        // Bad magic
        let mut bad_magic = buf;
        bad_magic[0] = b'X';
        assert_eq!(
            AcpiHotswapState::decode(&bad_magic[..written]),
            Err(AcpiHotswapError::InvalidMagic)
        );

        // Bad version
        let mut bad_ver = buf;
        bad_ver[4..6].copy_from_slice(&2u16.to_le_bytes());
        assert_eq!(
            AcpiHotswapState::decode(&bad_ver[..written]),
            Err(AcpiHotswapError::UnsupportedVersion {
                found: 2,
                expected: CAPSULE_VERSION,
            })
        );

        // Non-zero reserved
        let mut bad_res = buf;
        bad_res[6..8].copy_from_slice(&1u16.to_le_bytes());
        assert_eq!(
            AcpiHotswapState::decode(&bad_res[..written]),
            Err(AcpiHotswapError::NonZeroReservedHeader)
        );

        // Truncated
        assert_eq!(
            AcpiHotswapState::decode(&buf[..written - 1]),
            Err(AcpiHotswapError::TruncatedPayload)
        );

        // Trailing bytes
        assert_eq!(
            AcpiHotswapState::decode(&buf[..written + 2]),
            Err(AcpiHotswapError::TrailingBytes { extra: 2 })
        );
    }

    #[test]
    fn rejects_forged_capsule_with_valid_sha256_violating_fan_floor() {
        // Construct a valid encoded buffer, then mutate zone 0's fan PWM to 0
        // (while temp 78_500 >= trip_passive 75_000) and recompute a valid SHA-256.
        let state = sample_state();
        let mut buf = [0u8; MAX_ENCODED_LEN];
        let written = state.encode(&mut buf).unwrap();

        // Zone 0 fan_pwm_permille sits at HEADER_LEN + BASE_PAYLOAD_LEN + 14..16.
        let fan_off = HEADER_LEN + BASE_PAYLOAD_LEN + 14;
        buf[fan_off..fan_off + 2].copy_from_slice(&0u16.to_le_bytes());
        let signed_end = written - SHA256_LEN;
        let forged_digest = sha256(&buf[..signed_end]);
        buf[signed_end..written].copy_from_slice(&forged_digest);

        assert_eq!(
            AcpiHotswapState::decode(&buf[..written]),
            Err(AcpiHotswapError::FailsafeFanFloorViolated {
                zone_id: 1,
                temp_millicelsius: 78_500,
                trip_passive_mc: 75_000,
            })
        );

        // decode_or_failsafe returns a safe balanced fallback on error.
        let fallback = AcpiHotswapState::decode_or_failsafe(&buf[..written]);
        assert_eq!(fallback.power_profile, PowerProfile::Balanced);
        assert_eq!(fallback.thermal_zone_count, 0);
    }

    #[test]
    fn sha256_matches_nist_fips_180_4_vectors() {
        // SHA-256("")
        let empty = sha256(b"");
        assert_eq!(
            empty,
            [
                0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14, 0x9a, 0xfb, 0xf4, 0xc8, 0x99,
                0x6f, 0xb9, 0x24, 0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c, 0xa4, 0x95,
                0x99, 0x1b, 0x78, 0x52, 0xb8, 0x55,
            ]
        );

        // SHA-256("abc")
        let abc = sha256(b"abc");
        assert_eq!(
            abc,
            [
                0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d,
                0xae, 0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10,
                0xff, 0x61, 0xf2, 0x00, 0x15, 0xad,
            ]
        );
    }
}
