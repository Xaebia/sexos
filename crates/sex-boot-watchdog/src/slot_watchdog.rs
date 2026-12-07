// SPDX-License-Identifier: GPL-3.0-only
//! Persistent 512-byte sector-aligned A/B boot slot watchdog (`SXBW` v1).
//!
//! Zero-heap (`core`-only), integer-only, dual-copy power-loss-safe persistence with
//! both IEEE 802.3 CRC32 and FIPS 180-4 SHA-256 integrity seals.

use crate::integrity::{crc32, ct_eq_32, sha256, SHA256_DIGEST_LEN};

/// Fixed disk sector size for watchdog metadata (matches SexOS 512-byte sectors).
pub const SECTOR_SIZE: usize = 512;

/// 4-byte ASCII magic header for SexOS Boot Watchdog v1 metadata.
pub const WATCHDOG_MAGIC: [u8; 4] = *b"SXBW";

/// Wire format version.
pub const WATCHDOG_VERSION: u16 = 1;

/// Default number of trial boot attempts before automatic rollback to `last_good_slot`.
pub const DEFAULT_TRIAL_ATTEMPTS: u8 = 2;

/// Default desktop + tether heartbeat deadline in seconds.
pub const DEFAULT_HEARTBEAT_DEADLINE_SECS: u32 = 30;

mod offset {
    pub const MAGIC: usize = 0;
    pub const VERSION: usize = 4;
    pub const FLAGS: usize = 6;
    pub const SEQUENCE_NUM: usize = 8;
    pub const ACTIVE_SLOT: usize = 16;
    pub const LAST_GOOD_SLOT: usize = 17;
    pub const PENDING_TRIAL: usize = 18;
    pub const TRIAL_ATTEMPTS_LEFT: usize = 19;
    pub const HEARTBEAT_DEADLINE_SECS: usize = 20;
    pub const AUTO_ROLLBACKS: usize = 24;
    pub const LAST_COMMIT_UPTIME_SECS: usize = 32;
    pub const CRC32: usize = 476;
    pub const SHA256: usize = 480;
}

const _: () = {
    assert!(offset::CRC32 + 4 == offset::SHA256);
    assert!(offset::SHA256 + SHA256_DIGEST_LEN == SECTOR_SIZE);
};

/// A/B system boot slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum BootSlot {
    SlotA = 0,
    SlotB = 1,
}

impl BootSlot {
    /// Returns the opposite slot (`SlotA <-> SlotB`).
    pub const fn other(self) -> Self {
        match self {
            Self::SlotA => Self::SlotB,
            Self::SlotB => Self::SlotA,
        }
    }

    /// Human-readable slot label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SlotA => "SlotA",
            Self::SlotB => "SlotB",
        }
    }

    /// Encodes as a wire byte.
    pub const fn to_u8(self) -> u8 {
        self as u8
    }

    /// Decodes from a wire byte.
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::SlotA),
            1 => Some(Self::SlotB),
            _ => None,
        }
    }
}

/// Decision returned by [`BootSlotWatchdog::on_early_boot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BootDecision {
    /// Normal boot into the committed active slot (no OTA trial armed).
    NormalBoot { slot: BootSlot },
    /// Armed OTA trial boot; `attempts_remaining` is the post-decrement count.
    TrialBoot {
        slot: BootSlot,
        attempts_remaining: u8,
    },
    /// Trial attempts exhausted (boot-loop detected); automatically reverted to `last_good_slot`.
    RevertedToLastGood {
        failed_slot: BootSlot,
        restored_slot: BootSlot,
        auto_rollbacks: u32,
    },
}

/// Outcome returned by [`BootSlotWatchdog::commit_boot_ok`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommitOutcome {
    /// Trial succeeded: `slot` promoted to `last_good_slot` and rollback disarmed.
    PromotedTrial { slot: BootSlot },
    /// Already committed slot confirmed healthy (idempotent).
    AlreadyCommitted { slot: BootSlot },
}

/// Which physical copy was chosen during dual-sector recovery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecoverySource {
    /// Both sectors valid and identical.
    BothInSync,
    /// Both sectors valid; primary has a higher `sequence_num`.
    PrimaryNewer,
    /// Both sectors valid; secondary has a higher `sequence_num`.
    SecondaryNewer,
    /// Secondary was corrupt/torn; recovered from primary.
    PrimaryFallback,
    /// Primary was corrupt/torn; recovered from secondary.
    SecondaryFallback,
}

/// Which mirror sector was written by ping-pong persistence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SectorSlot {
    Primary,
    Secondary,
}

/// Errors returned by watchdog state transitions or sector decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WatchdogError {
    /// Sector magic bytes do not match `SXBW`.
    BadMagic,
    /// Unsupported wire format version.
    UnsupportedVersion(u16),
    /// CRC32 mismatch (bit rot or torn write).
    CrcMismatch,
    /// SHA-256 integrity seal mismatch (tampering or corruption).
    Sha256Mismatch,
    /// Invalid slot or boolean discriminant in decoded payload.
    InvalidFieldValue,
    /// `sequence_num` was zero (invalid uninitialized sector).
    ZeroSequence,
    /// Attempted to stage `last_good_slot` as an OTA trial target.
    SameAsLastGood,
    /// `commit_boot_ok` was called for a slot other than `active_slot`.
    SlotMismatch {
        expected: BootSlot,
        got: BootSlot,
    },
    /// Both primary and secondary metadata sectors failed validation.
    BothSectorsCorrupt,
    /// Both sectors had the same `sequence_num` but conflicting contents.
    SequenceConflict,
}

/// Zero-brick A/B OTA `boot_ok` watchdog state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BootSlotWatchdog {
    pub sequence_num: u64,
    pub active_slot: BootSlot,
    pub last_good_slot: BootSlot,
    pub pending_trial: bool,
    pub trial_attempts_left: u8,
    pub heartbeat_deadline_secs: u32,
    pub auto_rollbacks: u32,
    pub last_commit_uptime_secs: u64,
}

impl BootSlotWatchdog {
    /// Creates a fresh watchdog initialized on `initial_slot` with `sequence_num = 1`.
    pub const fn new(initial_slot: BootSlot) -> Self {
        Self {
            sequence_num: 1,
            active_slot: initial_slot,
            last_good_slot: initial_slot,
            pending_trial: false,
            trial_attempts_left: 0,
            heartbeat_deadline_secs: DEFAULT_HEARTBEAT_DEADLINE_SECS,
            auto_rollbacks: 0,
            last_commit_uptime_secs: 0,
        }
    }

    /// Configures a custom heartbeat deadline in seconds (zero is clamped to 1).
    pub const fn with_heartbeat_deadline(mut self, secs: u32) -> Self {
        self.heartbeat_deadline_secs = if secs == 0 { 1 } else { secs };
        self
    }

    /// Stages a newly written OTA image in `new_slot` for a guarded trial boot.
    ///
    /// Sets `pending_trial = true` and `trial_attempts_left = 2` while preserving
    /// `last_good_slot` so boot-loops always have a known-good fallback.
    pub fn stage_ota_slot(&mut self, new_slot: BootSlot) -> Result<(), WatchdogError> {
        if new_slot == self.last_good_slot {
            return Err(WatchdogError::SameAsLastGood);
        }
        self.active_slot = new_slot;
        self.pending_trial = true;
        self.trial_attempts_left = DEFAULT_TRIAL_ATTEMPTS;
        self.bump_sequence();
        Ok(())
    }

    /// Called by early boot before jumping into the selected slot's kernel/userspace.
    ///
    /// - If no trial is pending: boots `active_slot` normally.
    /// - If `pending_trial && trial_attempts_left > 0`: decrements `trial_attempts_left`
    ///   and boots `active_slot`.
    /// - If `pending_trial && trial_attempts_left == 0` (2 failed boots / boot-loop):
    ///   automatically reverts `active_slot = last_good_slot`, clears `pending_trial`,
    ///   increments `auto_rollbacks`, and returns [`BootDecision::RevertedToLastGood`].
    pub fn on_early_boot(&mut self) -> BootDecision {
        self.bump_sequence();
        if !self.pending_trial {
            return BootDecision::NormalBoot {
                slot: self.active_slot,
            };
        }

        if self.trial_attempts_left > 0 {
            self.trial_attempts_left -= 1;
            BootDecision::TrialBoot {
                slot: self.active_slot,
                attempts_remaining: self.trial_attempts_left,
            }
        } else {
            let failed_slot = self.active_slot;
            self.active_slot = self.last_good_slot;
            self.pending_trial = false;
            self.auto_rollbacks = self.auto_rollbacks.saturating_add(1);
            BootDecision::RevertedToLastGood {
                failed_slot,
                restored_slot: self.last_good_slot,
                auto_rollbacks: self.auto_rollbacks,
            }
        }
    }

    /// Called once desktop + tether heartbeat succeed on `slot`.
    ///
    /// Promotes `last_good_slot = slot`, clears `pending_trial`, and disarms rollback.
    pub fn commit_boot_ok(
        &mut self,
        slot: BootSlot,
        uptime_secs: u64,
    ) -> Result<CommitOutcome, WatchdogError> {
        if slot != self.active_slot {
            return Err(WatchdogError::SlotMismatch {
                expected: self.active_slot,
                got: slot,
            });
        }
        let was_trial = self.pending_trial;
        self.last_good_slot = slot;
        self.pending_trial = false;
        self.trial_attempts_left = 0;
        self.last_commit_uptime_secs = uptime_secs;
        self.bump_sequence();
        if was_trial {
            Ok(CommitOutcome::PromotedTrial { slot })
        } else {
            Ok(CommitOutcome::AlreadyCommitted { slot })
        }
    }

    /// Returns `true` if a trial boot is pending and the heartbeat deadline has expired.
    pub const fn is_heartbeat_overdue(&self, elapsed_secs: u32) -> bool {
        self.pending_trial && elapsed_secs >= self.heartbeat_deadline_secs
    }

    /// Encodes the watchdog state into a 512-byte `SXBW` v1 sector sealed with CRC32 + SHA-256.
    pub fn encode_sector(&self) -> [u8; SECTOR_SIZE] {
        let mut buf = [0u8; SECTOR_SIZE];
        buf[offset::MAGIC..offset::MAGIC + 4].copy_from_slice(&WATCHDOG_MAGIC);
        buf[offset::VERSION..offset::VERSION + 2].copy_from_slice(&WATCHDOG_VERSION.to_le_bytes());
        buf[offset::FLAGS..offset::FLAGS + 2].copy_from_slice(&0u16.to_le_bytes());
        buf[offset::SEQUENCE_NUM..offset::SEQUENCE_NUM + 8]
            .copy_from_slice(&self.sequence_num.to_le_bytes());
        buf[offset::ACTIVE_SLOT] = self.active_slot.to_u8();
        buf[offset::LAST_GOOD_SLOT] = self.last_good_slot.to_u8();
        buf[offset::PENDING_TRIAL] = if self.pending_trial { 1 } else { 0 };
        buf[offset::TRIAL_ATTEMPTS_LEFT] = self.trial_attempts_left;
        buf[offset::HEARTBEAT_DEADLINE_SECS..offset::HEARTBEAT_DEADLINE_SECS + 4]
            .copy_from_slice(&self.heartbeat_deadline_secs.to_le_bytes());
        buf[offset::AUTO_ROLLBACKS..offset::AUTO_ROLLBACKS + 4]
            .copy_from_slice(&self.auto_rollbacks.to_le_bytes());
        buf[offset::LAST_COMMIT_UPTIME_SECS..offset::LAST_COMMIT_UPTIME_SECS + 8]
            .copy_from_slice(&self.last_commit_uptime_secs.to_le_bytes());

        let checksum = crc32(&buf[..offset::CRC32]);
        buf[offset::CRC32..offset::CRC32 + 4].copy_from_slice(&checksum.to_le_bytes());

        let digest = sha256(&buf[..offset::SHA256]);
        buf[offset::SHA256..offset::SHA256 + SHA256_DIGEST_LEN].copy_from_slice(&digest);
        buf
    }

    /// Decodes and verifies a 512-byte `SXBW` v1 sector.
    pub fn decode_sector(sector: &[u8; SECTOR_SIZE]) -> Result<Self, WatchdogError> {
        if sector[offset::MAGIC..offset::MAGIC + 4] != WATCHDOG_MAGIC {
            return Err(WatchdogError::BadMagic);
        }
        let version = u16::from_le_bytes([sector[offset::VERSION], sector[offset::VERSION + 1]]);
        if version != WATCHDOG_VERSION {
            return Err(WatchdogError::UnsupportedVersion(version));
        }

        let stored_crc = u32::from_le_bytes([
            sector[offset::CRC32],
            sector[offset::CRC32 + 1],
            sector[offset::CRC32 + 2],
            sector[offset::CRC32 + 3],
        ]);
        let computed_crc = crc32(&sector[..offset::CRC32]);
        if stored_crc != computed_crc {
            return Err(WatchdogError::CrcMismatch);
        }

        let mut stored_digest = [0u8; SHA256_DIGEST_LEN];
        stored_digest.copy_from_slice(&sector[offset::SHA256..offset::SHA256 + SHA256_DIGEST_LEN]);
        let computed_digest = sha256(&sector[..offset::SHA256]);
        if !ct_eq_32(&stored_digest, &computed_digest) {
            return Err(WatchdogError::Sha256Mismatch);
        }

        let sequence_num = u64::from_le_bytes([
            sector[offset::SEQUENCE_NUM],
            sector[offset::SEQUENCE_NUM + 1],
            sector[offset::SEQUENCE_NUM + 2],
            sector[offset::SEQUENCE_NUM + 3],
            sector[offset::SEQUENCE_NUM + 4],
            sector[offset::SEQUENCE_NUM + 5],
            sector[offset::SEQUENCE_NUM + 6],
            sector[offset::SEQUENCE_NUM + 7],
        ]);
        if sequence_num == 0 {
            return Err(WatchdogError::ZeroSequence);
        }

        let active_slot =
            BootSlot::from_u8(sector[offset::ACTIVE_SLOT]).ok_or(WatchdogError::InvalidFieldValue)?;
        let last_good_slot = BootSlot::from_u8(sector[offset::LAST_GOOD_SLOT])
            .ok_or(WatchdogError::InvalidFieldValue)?;
        let pending_trial = match sector[offset::PENDING_TRIAL] {
            0 => false,
            1 => true,
            _ => return Err(WatchdogError::InvalidFieldValue),
        };
        let trial_attempts_left = sector[offset::TRIAL_ATTEMPTS_LEFT];
        let heartbeat_deadline_secs = u32::from_le_bytes([
            sector[offset::HEARTBEAT_DEADLINE_SECS],
            sector[offset::HEARTBEAT_DEADLINE_SECS + 1],
            sector[offset::HEARTBEAT_DEADLINE_SECS + 2],
            sector[offset::HEARTBEAT_DEADLINE_SECS + 3],
        ]);
        if heartbeat_deadline_secs == 0 {
            return Err(WatchdogError::InvalidFieldValue);
        }
        let auto_rollbacks = u32::from_le_bytes([
            sector[offset::AUTO_ROLLBACKS],
            sector[offset::AUTO_ROLLBACKS + 1],
            sector[offset::AUTO_ROLLBACKS + 2],
            sector[offset::AUTO_ROLLBACKS + 3],
        ]);
        let last_commit_uptime_secs = u64::from_le_bytes([
            sector[offset::LAST_COMMIT_UPTIME_SECS],
            sector[offset::LAST_COMMIT_UPTIME_SECS + 1],
            sector[offset::LAST_COMMIT_UPTIME_SECS + 2],
            sector[offset::LAST_COMMIT_UPTIME_SECS + 3],
            sector[offset::LAST_COMMIT_UPTIME_SECS + 4],
            sector[offset::LAST_COMMIT_UPTIME_SECS + 5],
            sector[offset::LAST_COMMIT_UPTIME_SECS + 6],
            sector[offset::LAST_COMMIT_UPTIME_SECS + 7],
        ]);

        Ok(Self {
            sequence_num,
            active_slot,
            last_good_slot,
            pending_trial,
            trial_attempts_left,
            heartbeat_deadline_secs,
            auto_rollbacks,
            last_commit_uptime_secs,
        })
    }

    /// Power-loss-safe ping-pong write into dual A/B metadata sectors.
    ///
    /// Always overwrites whichever sector is invalid or carries the older `sequence_num`,
    /// ensuring the latest previously committed valid copy survives a torn write.
    pub fn persist_ping_pong(
        &self,
        primary: &mut [u8; SECTOR_SIZE],
        secondary: &mut [u8; SECTOR_SIZE],
    ) -> SectorSlot {
        let target = match (Self::decode_sector(primary), Self::decode_sector(secondary)) {
            (Ok(a), Ok(b)) => {
                if a.sequence_num <= b.sequence_num {
                    SectorSlot::Primary
                } else {
                    SectorSlot::Secondary
                }
            }
            (Err(_), Ok(_)) => SectorSlot::Primary,
            (Ok(_), Err(_)) => SectorSlot::Secondary,
            (Err(_), Err(_)) => SectorSlot::Primary,
        };
        let encoded = self.encode_sector();
        match target {
            SectorSlot::Primary => *primary = encoded,
            SectorSlot::Secondary => *secondary = encoded,
        }
        target
    }

    /// Writes the current state to both primary and secondary mirror sectors.
    pub fn persist_both_mirrors(
        &self,
        primary: &mut [u8; SECTOR_SIZE],
        secondary: &mut [u8; SECTOR_SIZE],
    ) {
        let encoded = self.encode_sector();
        *primary = encoded;
        *secondary = encoded;
    }

    /// Recovers the highest-sequence valid watchdog state from dual A/B metadata sectors.
    pub fn recover_from_dual_sectors(
        primary: &[u8; SECTOR_SIZE],
        secondary: &[u8; SECTOR_SIZE],
    ) -> Result<(Self, RecoverySource), WatchdogError> {
        match (Self::decode_sector(primary), Self::decode_sector(secondary)) {
            (Ok(a), Ok(b)) => {
                if a.sequence_num > b.sequence_num {
                    Ok((a, RecoverySource::PrimaryNewer))
                } else if b.sequence_num > a.sequence_num {
                    Ok((b, RecoverySource::SecondaryNewer))
                } else if a == b {
                    Ok((a, RecoverySource::BothInSync))
                } else {
                    Err(WatchdogError::SequenceConflict)
                }
            }
            (Ok(a), Err(_)) => Ok((a, RecoverySource::PrimaryFallback)),
            (Err(_), Ok(b)) => Ok((b, RecoverySource::SecondaryFallback)),
            (Err(_), Err(_)) => Err(WatchdogError::BothSectorsCorrupt),
        }
    }

    fn bump_sequence(&mut self) {
        self.sequence_num = self.sequence_num.saturating_add(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrity::{crc32, sha256};

    #[test]
    fn integrity_primitives_match_standard_vectors() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        let empty_sha = sha256(b"");
        assert_eq!(
            empty_sha,
            [
                0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14, 0x9a, 0xfb, 0xf4, 0xc8, 0x99,
                0x6f, 0xb9, 0x24, 0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c, 0xa4, 0x95,
                0x99, 0x1b, 0x78, 0x52, 0xb8, 0x55,
            ]
        );
        let abc_sha = sha256(b"abc");
        assert_eq!(
            abc_sha,
            [
                0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d,
                0xae, 0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10,
                0xff, 0x61, 0xf2, 0x00, 0x15, 0xad,
            ]
        );
    }

    #[test]
    fn normal_ota_trial_to_boot_ok_commit() {
        let mut wd = BootSlotWatchdog::new(BootSlot::SlotA);
        assert_eq!(wd.active_slot, BootSlot::SlotA);
        assert_eq!(wd.last_good_slot, BootSlot::SlotA);
        assert!(!wd.pending_trial);
        assert_eq!(wd.heartbeat_deadline_secs, 30);

        wd.stage_ota_slot(BootSlot::SlotB).unwrap();
        assert_eq!(wd.active_slot, BootSlot::SlotB);
        assert_eq!(wd.last_good_slot, BootSlot::SlotA);
        assert!(wd.pending_trial);
        assert_eq!(wd.trial_attempts_left, 2);

        let dec = wd.on_early_boot();
        assert_eq!(
            dec,
            BootDecision::TrialBoot {
                slot: BootSlot::SlotB,
                attempts_remaining: 1,
            }
        );

        assert!(!wd.is_heartbeat_overdue(12));
        assert!(wd.is_heartbeat_overdue(30));

        let outcome = wd.commit_boot_ok(BootSlot::SlotB, 14).unwrap();
        assert_eq!(
            outcome,
            CommitOutcome::PromotedTrial {
                slot: BootSlot::SlotB
            }
        );
        assert_eq!(wd.last_good_slot, BootSlot::SlotB);
        assert_eq!(wd.active_slot, BootSlot::SlotB);
        assert!(!wd.pending_trial);
        assert_eq!(wd.trial_attempts_left, 0);
        assert_eq!(wd.last_commit_uptime_secs, 14);
        assert_eq!(wd.auto_rollbacks, 0);

        // Next boot is normal on SlotB.
        assert_eq!(
            wd.on_early_boot(),
            BootDecision::NormalBoot {
                slot: BootSlot::SlotB
            }
        );
    }

    #[test]
    fn two_boot_loop_automatically_reverts_to_last_good() {
        let mut wd = BootSlotWatchdog::new(BootSlot::SlotA);
        wd.stage_ota_slot(BootSlot::SlotB).unwrap();

        // Attempt 1 crashes before commit_boot_ok
        assert_eq!(
            wd.on_early_boot(),
            BootDecision::TrialBoot {
                slot: BootSlot::SlotB,
                attempts_remaining: 1,
            }
        );
        // Attempt 2 crashes before commit_boot_ok
        assert_eq!(
            wd.on_early_boot(),
            BootDecision::TrialBoot {
                slot: BootSlot::SlotB,
                attempts_remaining: 0,
            }
        );
        // Attempt 3: watchdog detects boot-loop and reverts to SlotA!
        assert_eq!(
            wd.on_early_boot(),
            BootDecision::RevertedToLastGood {
                failed_slot: BootSlot::SlotB,
                restored_slot: BootSlot::SlotA,
                auto_rollbacks: 1,
            }
        );
        assert_eq!(wd.active_slot, BootSlot::SlotA);
        assert_eq!(wd.last_good_slot, BootSlot::SlotA);
        assert!(!wd.pending_trial);
        assert_eq!(wd.auto_rollbacks, 1);

        // Subsequent boot runs SlotA normally.
        assert_eq!(
            wd.on_early_boot(),
            BootDecision::NormalBoot {
                slot: BootSlot::SlotA
            }
        );
    }

    #[test]
    fn second_attempt_succeeds_and_commits() {
        let mut wd = BootSlotWatchdog::new(BootSlot::SlotA);
        wd.stage_ota_slot(BootSlot::SlotB).unwrap();

        // Boot 1 fails.
        assert_eq!(
            wd.on_early_boot(),
            BootDecision::TrialBoot {
                slot: BootSlot::SlotB,
                attempts_remaining: 1,
            }
        );
        // Boot 2 succeeds before rollback.
        assert_eq!(
            wd.on_early_boot(),
            BootDecision::TrialBoot {
                slot: BootSlot::SlotB,
                attempts_remaining: 0,
            }
        );
        assert_eq!(
            wd.commit_boot_ok(BootSlot::SlotB, 22).unwrap(),
            CommitOutcome::PromotedTrial {
                slot: BootSlot::SlotB
            }
        );
        assert_eq!(wd.last_good_slot, BootSlot::SlotB);
        assert!(!wd.pending_trial);
        assert_eq!(wd.auto_rollbacks, 0);
    }

    #[test]
    fn stage_rejects_same_as_last_good_and_commit_rejects_wrong_slot() {
        let mut wd = BootSlotWatchdog::new(BootSlot::SlotA);
        assert_eq!(
            wd.stage_ota_slot(BootSlot::SlotA),
            Err(WatchdogError::SameAsLastGood)
        );
        assert_eq!(
            wd.commit_boot_ok(BootSlot::SlotB, 5),
            Err(WatchdogError::SlotMismatch {
                expected: BootSlot::SlotA,
                got: BootSlot::SlotB,
            })
        );
    }

    #[test]
    fn sector_round_trip_and_exact_512_byte_size() {
        let mut wd = BootSlotWatchdog::new(BootSlot::SlotB).with_heartbeat_deadline(45);
        wd.stage_ota_slot(BootSlot::SlotA).unwrap();
        let _ = wd.on_early_boot();

        let sector = wd.encode_sector();
        assert_eq!(sector.len(), SECTOR_SIZE);
        assert_eq!(&sector[0..4], b"SXBW");

        let decoded = BootSlotWatchdog::decode_sector(&sector).unwrap();
        assert_eq!(decoded, wd);
    }

    #[test]
    fn tamper_refusal_on_payload_crc_and_sha256() {
        let wd = BootSlotWatchdog::new(BootSlot::SlotA);
        let good = wd.encode_sector();

        // 1. Flip a payload bit -> CRC fails.
        let mut bad_payload = good;
        bad_payload[offset::ACTIVE_SLOT] ^= 1;
        assert_eq!(
            BootSlotWatchdog::decode_sector(&bad_payload),
            Err(WatchdogError::CrcMismatch)
        );

        // 2. Flip a payload bit AND recompute CRC32 without updating SHA-256 -> SHA-256 catches tamper!
        let mut forged_crc = good;
        forged_crc[offset::ACTIVE_SLOT] ^= 1;
        let new_crc = crc32(&forged_crc[..offset::CRC32]);
        forged_crc[offset::CRC32..offset::CRC32 + 4].copy_from_slice(&new_crc.to_le_bytes());
        assert_eq!(
            BootSlotWatchdog::decode_sector(&forged_crc),
            Err(WatchdogError::Sha256Mismatch)
        );

        // 3. Flip a SHA-256 digest byte -> SHA-256 mismatch.
        let mut bad_sha = good;
        bad_sha[offset::SHA256 + 10] ^= 0x80;
        assert_eq!(
            BootSlotWatchdog::decode_sector(&bad_sha),
            Err(WatchdogError::Sha256Mismatch)
        );

        // 4. Corrupt magic -> BadMagic.
        let mut bad_magic = good;
        bad_magic[0] = b'X';
        assert_eq!(
            BootSlotWatchdog::decode_sector(&bad_magic),
            Err(WatchdogError::BadMagic)
        );
    }

    #[test]
    fn dual_sector_ping_pong_and_power_loss_recovery() {
        let mut primary = [0u8; SECTOR_SIZE];
        let mut secondary = [0u8; SECTOR_SIZE];

        let mut wd = BootSlotWatchdog::new(BootSlot::SlotA);
        wd.persist_both_mirrors(&mut primary, &mut secondary);

        let (rec, src) = BootSlotWatchdog::recover_from_dual_sectors(&primary, &secondary).unwrap();
        assert_eq!(rec, wd);
        assert_eq!(src, RecoverySource::BothInSync);

        // Stage OTA -> ping-pong writes Primary (seq 2), leaving Secondary at seq 1.
        wd.stage_ota_slot(BootSlot::SlotB).unwrap();
        let written = wd.persist_ping_pong(&mut primary, &mut secondary);
        assert_eq!(written, SectorSlot::Primary);

        let (rec, src) = BootSlotWatchdog::recover_from_dual_sectors(&primary, &secondary).unwrap();
        assert_eq!(rec, wd);
        assert_eq!(src, RecoverySource::PrimaryNewer);

        // Simulate power loss mid-write to Secondary during early boot:
        // Secondary gets torn (half-written zeros), Primary still holds valid seq 2!
        let mut torn_secondary = secondary;
        torn_secondary[0..256].fill(0xFF);
        let (rec, src) =
            BootSlotWatchdog::recover_from_dual_sectors(&primary, &torn_secondary).unwrap();
        assert_eq!(rec.sequence_num, 2);
        assert_eq!(rec.active_slot, BootSlot::SlotB);
        assert_eq!(src, RecoverySource::PrimaryFallback);

        // Now early boot writes to Secondary (replacing torn copy) with seq 3.
        let _ = wd.on_early_boot();
        let written2 = wd.persist_ping_pong(&mut primary, &mut torn_secondary);
        assert_eq!(written2, SectorSlot::Secondary);

        let (rec, src) =
            BootSlotWatchdog::recover_from_dual_sectors(&primary, &torn_secondary).unwrap();
        assert_eq!(rec.sequence_num, 3);
        assert_eq!(src, RecoverySource::SecondaryNewer);

        // Corrupt Primary -> recovers Secondary (seq 3).
        let mut torn_primary = primary;
        torn_primary[100] ^= 0x55;
        let (rec, src) =
            BootSlotWatchdog::recover_from_dual_sectors(&torn_primary, &torn_secondary).unwrap();
        assert_eq!(rec.sequence_num, 3);
        assert_eq!(src, RecoverySource::SecondaryFallback);
    }

    #[test]
    fn dual_sector_both_corrupt_and_sequence_conflict_rejected() {
        let bad_a = [0u8; SECTOR_SIZE];
        let bad_b = [0xAAu8; SECTOR_SIZE];
        assert_eq!(
            BootSlotWatchdog::recover_from_dual_sectors(&bad_a, &bad_b),
            Err(WatchdogError::BothSectorsCorrupt)
        );

        // Two distinct states with identical sequence_num -> SequenceConflict.
        let wd_a = BootSlotWatchdog::new(BootSlot::SlotA);
        let wd_b = BootSlotWatchdog::new(BootSlot::SlotB);
        assert_eq!(wd_a.sequence_num, wd_b.sequence_num);
        assert_eq!(
            BootSlotWatchdog::recover_from_dual_sectors(&wd_a.encode_sector(), &wd_b.encode_sector()),
            Err(WatchdogError::SequenceConflict)
        );
    }

    #[test]
    fn idempotent_commit_on_already_good_slot() {
        let mut wd = BootSlotWatchdog::new(BootSlot::SlotA);
        let seq_before = wd.sequence_num;
        let outcome = wd.commit_boot_ok(BootSlot::SlotA, 120).unwrap();
        assert_eq!(
            outcome,
            CommitOutcome::AlreadyCommitted {
                slot: BootSlot::SlotA
            }
        );
        assert_eq!(wd.sequence_num, seq_before + 1);
        assert_eq!(wd.last_commit_uptime_secs, 120);
    }
}
