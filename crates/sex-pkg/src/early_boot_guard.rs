// SPDX-License-Identifier: GPL-3.0-only
//! Zero-allocation, `#![no_std]` pre-`sexfiles` early-boot trial guard.
//!
//! # Motivation
//! `sexdrive` runs before `sexfiles` mounts `/store` and has **no heap** (its global
//! allocator returns null and its panic handler spins). In commit `e756e6384`, wiring an
//! allocating early-boot tick into `sexdrive` hung the driver on the x17 before any disk
//! could be served.
//!
//! This module provides a pure, stack-only state machine and 512-byte sector codec with
//! **zero heap allocations** (no `alloc` imports, no `Vec`, no `String`, no `Box`) so
//! `sexdrive` can safely enforce pre-`sexfiles` trial-boot timeouts, attempt counting,
//! automatic rollback to the stable slot, and monotonic anti-rollback epoch preservation.
//!
//! # Sector Wire Format (512 bytes, little-endian)
//! ```text
//! Offset  Size  Field
//! 0..8       8  magic                   ("SXEBG001")
//! 8..10      2  format_version          (1u16 LE)
//! 10         1  flags                   (bit 0: trial_active, bit 1: has_fallback)
//! 11         1  remaining_attempts      (u8)
//! 12         1  active_slot             (0 = A, 1 = B)
//! 13         1  stable_slot             (0 = A, 1 = B)
//! 14..16     2  reserved                (must be 0)
//! 16..24     8  anti_rollback_epoch     (u64 LE)
//! 24..32     8  candidate_epoch         (u64 LE)
//! 32..40     8  watchdog_deadline_ticks (u64 LE)
//! 40..48     8  watchdog_timeout_ticks  (u64 LE)
//! 48..56     8  boot_sequence           (u64 LE)
//! 56..508  452  reserved_padding        (zeroed, covered by CRC32)
//! 508..512   4  crc32                   (IEEE 802.3 CRC32 over bytes 0..508, u32 LE)
//! ```

#![forbid(unsafe_code)]

/// Disk sector size in bytes used for atomic single-sector persistence.
pub const SECTOR_SIZE: usize = 512;

/// 8-byte sector magic identifying a SexOS Early Boot Guard record.
pub const MAGIC: [u8; 8] = *b"SXEBG001";

/// Current binary sector format version.
pub const FORMAT_VERSION: u16 = 1;

/// Default number of pre-`sexfiles` early-boot attempts granted to a staged trial
/// (matches `crates/sex-disk/src/update.rs::DEFAULT_EARLY_ATTEMPTS`).
pub const DEFAULT_EARLY_ATTEMPTS: u8 = 2;

/// Default pre-`sexfiles` watchdog timeout in ticks (300 s at 1000 Hz, matching
/// kernel `TRIAL_WATCH` in `kernel/src/hal/acpi.rs`).
pub const DEFAULT_WATCHDOG_TIMEOUT_TICKS: u64 = 300_000;

/// Maximum recommended watchdog timeout in ticks (3600 s at 1000 Hz, matching
/// kernel `TRIAL_WATCH` cap).
pub const MAX_WATCHDOG_TIMEOUT_TICKS: u64 = 3_600_000;

const FLAG_TRIAL_ACTIVE: u8 = 1 << 0;
const FLAG_HAS_FALLBACK: u8 = 1 << 1;
const FLAG_KNOWN_MASK: u8 = FLAG_TRIAL_ACTIVE | FLAG_HAS_FALLBACK;

const CRC_OFFSET: usize = SECTOR_SIZE - 4;

/// IEEE 802.3 CRC32 slicing-by-4 lookup tables (polynomial `0xEDB8_8320`), generated at compile time.
const CRC32_SLICE4: [[u32; 256]; 4] = {
    let mut tables = [[0u32; 256]; 4];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut j = 0;
        while j < 8 {
            if c & 1 != 0 {
                c = 0xEDB8_8320 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            j += 1;
        }
        tables[0][i] = c;
        i += 1;
    }
    let mut t = 1usize;
    while t < 4 {
        let mut idx = 0usize;
        while idx < 256 {
            let prev = tables[t - 1][idx];
            tables[t][idx] = (prev >> 8) ^ tables[0][(prev & 0xFF) as usize];
            idx += 1;
        }
        t += 1;
    }
    tables
};

/// Computes the standard IEEE 802.3 CRC32 checksum with zero heap allocations.
#[inline]
pub const fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    let mut i = 0usize;
    while i + 4 <= data.len() {
        let word = u32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]);
        crc ^= word;
        crc = CRC32_SLICE4[3][(crc & 0xFF) as usize]
            ^ CRC32_SLICE4[2][((crc >> 8) & 0xFF) as usize]
            ^ CRC32_SLICE4[1][((crc >> 16) & 0xFF) as usize]
            ^ CRC32_SLICE4[0][((crc >> 24) & 0xFF) as usize];
        i += 4;
    }
    while i < data.len() {
        let idx = ((crc ^ (data[i] as u32)) & 0xFF) as usize;
        crc = CRC32_SLICE4[0][idx] ^ (crc >> 8);
        i += 1;
    }
    !crc
}

/// System A/B boot slot identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Slot {
    A = 0,
    B = 1,
}

impl Slot {
    /// Returns the opposite A/B slot.
    #[inline]
    pub const fn other(self) -> Self {
        match self {
            Slot::A => Slot::B,
            Slot::B => Slot::A,
        }
    }

    /// Decodes a slot byte from its wire representation.
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Slot::A),
            1 => Some(Slot::B),
            _ => None,
        }
    }
}

/// Errors returned when validating or staging a [`GuardState`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuardError {
    /// Staged candidate epoch is lower than the monotonic anti-rollback epoch.
    AntiRollbackViolation {
        current_epoch: u64,
        candidate_epoch: u64,
    },
    /// Candidate slot and stable fallback slot must be distinct.
    SameSlot,
    /// A staged trial must grant at least one early-boot attempt.
    ZeroAttempts,
}

/// Errors returned when parsing a 512-byte guard sector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SectorError {
    /// Input slice is shorter than [`SECTOR_SIZE`] (512 bytes).
    TooShort,
    /// Sector is completely zeroed (uninitialized / wiped media).
    BlankSector,
    /// Sector does not start with [`MAGIC`].
    BadMagic,
    /// Sector format version is not supported by this reader.
    UnsupportedVersion(u16),
    /// IEEE CRC32 integrity check failed (bitflip, torn write, or corruption).
    ChecksumMismatch { expected: u32, actual: u32 },
    /// Reserved flag or header bits are non-zero.
    ReservedBits,
    /// Encoded `active_slot` or `stable_slot` is not `0` (A) or `1` (B).
    InvalidSlot,
}

/// Outcome of loading a guard sector via [`load_or_fail_closed`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadDisposition {
    /// Sector parsed and passed CRC32 verification.
    Valid,
    /// Sector was blank or corrupt; guard failed closed to a safe non-trial state.
    FailClosed(SectorError),
}

/// Action returned by [`EarlyBootGuard::tick`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuardAction {
    /// Boot is healthy or still within its watchdog deadline; continue booting.
    Continue,
    /// Watchdog expired while attempts remained; persist updated state and reboot to retry.
    DecrementAndReboot,
    /// Trial attempts exhausted or anti-rollback violated; persist rolled-back state and
    /// reboot into `stable_slot`.
    RollbackToStable,
}

/// Persisted pre-`sexfiles` early-boot guard state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuardState {
    /// `true` while booting a staged trial update that has not yet been confirmed healthy.
    pub trial_active: bool,
    /// `true` when a distinct healthy fallback slot exists (`prev != 0`).
    /// Single-slot systems (`false`) never roll back into an unbootable state.
    pub has_fallback: bool,
    /// Remaining pre-`sexfiles` boot attempts before rolling back to `stable_slot`.
    pub remaining_attempts: u8,
    /// Slot currently being booted.
    pub active_slot: Slot,
    /// Last confirmed healthy slot to revert to on rollback.
    pub stable_slot: Slot,
    /// Monotonic anti-rollback security epoch of the last confirmed healthy system.
    pub anti_rollback_epoch: u64,
    /// Security epoch of the trial candidate (promoted into `anti_rollback_epoch` on healthy disarm).
    pub candidate_epoch: u64,
    /// Monotonic tick deadline at which a hung pre-`sexfiles` boot expires (`0` when unarmed).
    pub watchdog_deadline_ticks: u64,
    /// Configured watchdog window in ticks.
    pub watchdog_timeout_ticks: u64,
    /// Monotonic transition counter for diagnostics and forensics.
    pub boot_sequence: u64,
}

impl GuardState {
    /// Constructs a healthy, non-trial state on `slot` at `anti_rollback_epoch`.
    #[inline]
    pub const fn healthy(slot: Slot, anti_rollback_epoch: u64) -> Self {
        Self {
            trial_active: false,
            has_fallback: true,
            remaining_attempts: 0,
            active_slot: slot,
            stable_slot: slot,
            anti_rollback_epoch,
            candidate_epoch: anti_rollback_epoch,
            watchdog_deadline_ticks: 0,
            watchdog_timeout_ticks: 0,
            boot_sequence: 0,
        }
    }

    /// Constructs a validated staged trial state targeting `candidate_slot` with fallback
    /// `stable_slot`. Enforces monotonic anti-rollback (`candidate_epoch >= anti_rollback_epoch`).
    pub const fn staged_trial(
        stable_slot: Slot,
        candidate_slot: Slot,
        anti_rollback_epoch: u64,
        candidate_epoch: u64,
        attempts: u8,
    ) -> Result<Self, GuardError> {
        if candidate_epoch < anti_rollback_epoch {
            return Err(GuardError::AntiRollbackViolation {
                current_epoch: anti_rollback_epoch,
                candidate_epoch,
            });
        }
        if (stable_slot as u8) == (candidate_slot as u8) {
            return Err(GuardError::SameSlot);
        }
        if attempts == 0 {
            return Err(GuardError::ZeroAttempts);
        }
        Ok(Self {
            trial_active: true,
            has_fallback: true,
            remaining_attempts: attempts,
            active_slot: candidate_slot,
            stable_slot,
            anti_rollback_epoch,
            candidate_epoch,
            watchdog_deadline_ticks: 0,
            watchdog_timeout_ticks: DEFAULT_WATCHDOG_TIMEOUT_TICKS,
            boot_sequence: 0,
        })
    }

    /// Serializes this state into a caller-provided 512-byte stack buffer with CRC32.
    pub fn serialize_into(&self, out: &mut [u8; SECTOR_SIZE]) {
        serialize_sector(self, out);
    }

    /// Serializes this state into a new stack-allocated 512-byte sector array.
    pub fn to_sector(&self) -> [u8; SECTOR_SIZE] {
        let mut buf = [0u8; SECTOR_SIZE];
        serialize_sector(self, &mut buf);
        buf
    }
}

/// Zero-allocation pre-`sexfiles` early-boot watchdog and rollback state machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EarlyBootGuard {
    state: GuardState,
}

impl EarlyBootGuard {
    /// Wraps an existing [`GuardState`] without arming the watchdog.
    #[inline]
    pub const fn from_state(state: GuardState) -> Self {
        Self { state }
    }

    /// Returns the current [`GuardState`].
    #[inline]
    pub const fn state(&self) -> GuardState {
        self.state
    }

    /// Arms the pre-`sexfiles` watchdog for `state` at `now_ticks` with duration `timeout_ticks`.
    ///
    /// - On a healthy non-trial boot (`!state.trial_active`) or single-slot layout
    ///   (`!state.has_fallback`), the watchdog stays disarmed so a healthy boot is never bricked.
    /// - Uses saturating tick addition so `now_ticks + timeout_ticks` can never overflow.
    /// - If `candidate_epoch < anti_rollback_epoch` while `trial_active`, the deadline is set
    ///   to `now_ticks` so the next `tick` immediately rolls back without lowering the epoch.
    pub const fn arm(mut state: GuardState, now_ticks: u64, timeout_ticks: u64) -> Self {
        if !state.trial_active || !state.has_fallback {
            state.watchdog_deadline_ticks = 0;
            return Self { state };
        }
        state.watchdog_timeout_ticks = timeout_ticks;
        if state.candidate_epoch < state.anti_rollback_epoch {
            state.watchdog_deadline_ticks = now_ticks;
        } else {
            state.watchdog_deadline_ticks = now_ticks.saturating_add(timeout_ticks);
        }
        Self { state }
    }

    /// Advances the watchdog clock to `now_ticks` and returns the required [`GuardAction`].
    ///
    /// - Never intervenes on non-trial or single-slot boots (`GuardAction::Continue`).
    /// - Immediately rolls back if `candidate_epoch < anti_rollback_epoch`.
    /// - When `now_ticks >= watchdog_deadline_ticks`:
    ///   - If `remaining_attempts > 1`, decrements `remaining_attempts` and returns
    ///     [`GuardAction::DecrementAndReboot`].
    ///   - Otherwise (last attempt consumed or already 0), sets `remaining_attempts = 0`,
    ///     `trial_active = false`, restores `active_slot = stable_slot`, preserves
    ///     `anti_rollback_epoch`, and returns [`GuardAction::RollbackToStable`].
    pub fn tick(&mut self, now_ticks: u64) -> GuardAction {
        if !self.state.trial_active || !self.state.has_fallback {
            return GuardAction::Continue;
        }

        // Enforce anti-rollback even if a tampered/stale trial state was loaded.
        if self.state.candidate_epoch < self.state.anti_rollback_epoch {
            self.rollback_to_stable();
            return GuardAction::RollbackToStable;
        }

        if now_ticks < self.state.watchdog_deadline_ticks {
            return GuardAction::Continue;
        }

        if self.state.remaining_attempts > 1 {
            self.state.remaining_attempts = self.state.remaining_attempts.saturating_sub(1);
            self.state.watchdog_deadline_ticks = 0;
            self.state.boot_sequence = self.state.boot_sequence.saturating_add(1);
            GuardAction::DecrementAndReboot
        } else {
            self.rollback_to_stable();
            GuardAction::RollbackToStable
        }
    }

    /// Disarms the guard after `sexfiles` and desktop/Tether health checks pass.
    ///
    /// - If a trial was active, promotes `active_slot` to `stable_slot`, advances
    ///   `anti_rollback_epoch` monotonically to `max(anti_rollback_epoch, candidate_epoch)`,
    ///   clears `trial_active`, `remaining_attempts`, and `watchdog_deadline_ticks`.
    /// - If no trial was active, clears any stale deadline/attempts without mutating
    ///   `stable_slot` or `anti_rollback_epoch`.
    pub fn disarm_on_healthy_boot(&mut self) {
        if self.state.trial_active {
            let promoted_epoch = if self.state.candidate_epoch > self.state.anti_rollback_epoch {
                self.state.candidate_epoch
            } else {
                self.state.anti_rollback_epoch
            };
            self.state.anti_rollback_epoch = promoted_epoch;
            self.state.candidate_epoch = promoted_epoch;
            self.state.stable_slot = self.state.active_slot;
            self.state.trial_active = false;
            self.state.remaining_attempts = 0;
            self.state.watchdog_deadline_ticks = 0;
            self.state.boot_sequence = self.state.boot_sequence.saturating_add(1);
        } else {
            self.state.remaining_attempts = 0;
            self.state.watchdog_deadline_ticks = 0;
        }
    }

    /// Serializes the guard's current state into `out` with zero heap allocation.
    #[inline]
    pub fn serialize_into(&self, out: &mut [u8; SECTOR_SIZE]) {
        serialize_sector(&self.state, out);
    }

    fn rollback_to_stable(&mut self) {
        self.state.trial_active = false;
        self.state.remaining_attempts = 0;
        self.state.active_slot = self.state.stable_slot;
        self.state.candidate_epoch = self.state.anti_rollback_epoch;
        self.state.watchdog_deadline_ticks = 0;
        self.state.boot_sequence = self.state.boot_sequence.saturating_add(1);
    }
}

/// Serializes `state` into a 512-byte sector buffer with IEEE CRC32 protection.
pub fn serialize_sector(state: &GuardState, out: &mut [u8; SECTOR_SIZE]) {
    out.fill(0);
    out[0..8].copy_from_slice(&MAGIC);
    out[8..10].copy_from_slice(&FORMAT_VERSION.to_le_bytes());

    let mut flags = 0u8;
    if state.trial_active {
        flags |= FLAG_TRIAL_ACTIVE;
    }
    if state.has_fallback {
        flags |= FLAG_HAS_FALLBACK;
    }
    out[10] = flags;
    out[11] = state.remaining_attempts;
    out[12] = state.active_slot as u8;
    out[13] = state.stable_slot as u8;
    // out[14..16] reserved = 0
    out[16..24].copy_from_slice(&state.anti_rollback_epoch.to_le_bytes());
    out[24..32].copy_from_slice(&state.candidate_epoch.to_le_bytes());
    out[32..40].copy_from_slice(&state.watchdog_deadline_ticks.to_le_bytes());
    out[40..48].copy_from_slice(&state.watchdog_timeout_ticks.to_le_bytes());
    out[48..56].copy_from_slice(&state.boot_sequence.to_le_bytes());

    let crc = crc32_ieee(&out[..CRC_OFFSET]);
    out[CRC_OFFSET..SECTOR_SIZE].copy_from_slice(&crc.to_le_bytes());
}

/// Parses and CRC32-verifies a 512-byte guard sector with zero heap allocation.
pub fn parse_sector(sector: &[u8; SECTOR_SIZE]) -> Result<GuardState, SectorError> {
    if is_all_zero(sector) {
        return Err(SectorError::BlankSector);
    }
    if sector[0..8] != MAGIC {
        return Err(SectorError::BadMagic);
    }
    let version = u16::from_le_bytes([sector[8], sector[9]]);
    if version != FORMAT_VERSION {
        return Err(SectorError::UnsupportedVersion(version));
    }

    let expected_crc = u32::from_le_bytes([
        sector[CRC_OFFSET],
        sector[CRC_OFFSET + 1],
        sector[CRC_OFFSET + 2],
        sector[CRC_OFFSET + 3],
    ]);
    let actual_crc = crc32_ieee(&sector[..CRC_OFFSET]);
    if expected_crc != actual_crc {
        return Err(SectorError::ChecksumMismatch {
            expected: expected_crc,
            actual: actual_crc,
        });
    }

    let flags = sector[10];
    if flags & !FLAG_KNOWN_MASK != 0 {
        return Err(SectorError::ReservedBits);
    }
    if sector[14] != 0 || sector[15] != 0 {
        return Err(SectorError::ReservedBits);
    }

    let active_slot = Slot::from_u8(sector[12]).ok_or(SectorError::InvalidSlot)?;
    let stable_slot = Slot::from_u8(sector[13]).ok_or(SectorError::InvalidSlot)?;

    Ok(GuardState {
        trial_active: (flags & FLAG_TRIAL_ACTIVE) != 0,
        has_fallback: (flags & FLAG_HAS_FALLBACK) != 0,
        remaining_attempts: sector[11],
        active_slot,
        stable_slot,
        anti_rollback_epoch: read_u64_le(sector, 16),
        candidate_epoch: read_u64_le(sector, 24),
        watchdog_deadline_ticks: read_u64_le(sector, 32),
        watchdog_timeout_ticks: read_u64_le(sector, 40),
        boot_sequence: read_u64_le(sector, 48),
    })
}

/// Convenience wrapper for parsing a byte slice that must be at least [`SECTOR_SIZE`] bytes.
pub fn parse_sector_slice(bytes: &[u8]) -> Result<GuardState, SectorError> {
    let sector: &[u8; SECTOR_SIZE] = bytes
        .get(..SECTOR_SIZE)
        .and_then(|s| s.try_into().ok())
        .ok_or(SectorError::TooShort)?;
    parse_sector(sector)
}

/// Loads a guard sector fail-closed and arms the watchdog if a valid trial is active.
///
/// - If the sector is blank (all-zero) or corrupt, fails closed into a safe non-trial
///   [`GuardState::healthy`] on `booted_slot` at `known_epoch`, ensuring a healthy
///   non-trial boot is never bricked while preserving the anti-rollback floor.
/// - If the sector is valid, enforces `anti_rollback_epoch >= known_epoch` (never
///   allowing on-disk state to lower a known monotonic floor) and arms the guard at
///   `now_ticks` with `timeout_ticks`.
pub fn load_or_fail_closed(
    sector: &[u8; SECTOR_SIZE],
    booted_slot: Slot,
    known_epoch: u64,
    now_ticks: u64,
    timeout_ticks: u64,
) -> (EarlyBootGuard, LoadDisposition) {
    match parse_sector(sector) {
        Ok(mut state) => {
            if state.anti_rollback_epoch < known_epoch {
                state.anti_rollback_epoch = known_epoch;
            }
            (
                EarlyBootGuard::arm(state, now_ticks, timeout_ticks),
                LoadDisposition::Valid,
            )
        }
        Err(err) => (
            EarlyBootGuard::from_state(GuardState::healthy(booted_slot, known_epoch)),
            LoadDisposition::FailClosed(err),
        ),
    }
}

#[inline]
fn is_all_zero(buf: &[u8; SECTOR_SIZE]) -> bool {
    let mut i = 0;
    while i < SECTOR_SIZE {
        let word = u64::from_ne_bytes([
            buf[i],
            buf[i + 1],
            buf[i + 2],
            buf[i + 3],
            buf[i + 4],
            buf[i + 5],
            buf[i + 6],
            buf[i + 7],
        ]);
        if word != 0 {
            return false;
        }
        i += 8;
    }
    true
}

#[inline]
fn read_u64_le(buf: &[u8; SECTOR_SIZE], offset: usize) -> u64 {
    u64::from_le_bytes([
        buf[offset],
        buf[offset + 1],
        buf[offset + 2],
        buf[offset + 3],
        buf[offset + 4],
        buf[offset + 5],
        buf[offset + 6],
        buf[offset + 7],
    ])
}
