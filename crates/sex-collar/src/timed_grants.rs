// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Persistent Keyholder timed grants (`/system/collar/grants`) with expiry timestamps,
//! auto-revocation on expiry, and pure caller/grant validation shared by Collar and
//! Settings (`Tatami`).

use crate::{
    is_valid_target, DiaryRecord, Effect, ParseErrorKind, Right, Rule, RuleError,
};
use alloc::{
    format,
    string::{String, ToString},
    vec::Vec,
};

pub const TIMED_GRANTS_PATH: &str = "/system/collar/grants";
pub const TIMED_GRANTS_PATH_AT: &str = "@/system/collar/grants";
pub const DIARY_PATH_AT: &str = "@/system/collar/diary";
pub const TIMED_GRANTS_MAX_BYTES: usize = 4096;
pub const MAX_KEYHOLDER_GRANTS: usize = 32;
pub const MAX_KEYHOLDER_GRANT_TTL_SECS: u64 = 86_400; // 24 hours max per timed elevation

pub const OP_KEYHOLDER_GRANT: u64 = 0xCE;
pub const OP_KEYHOLDER_EXTEND: u64 = 0xCD;
pub const OP_KEYHOLDER_REVOKE: u64 = 0xC2;

pub fn pack_target_word(target: &str) -> u64 {
    let mut b = [0u8; 8];
    let n = target.len().min(8);
    b[..n].copy_from_slice(&target.as_bytes()[..n]);
    u64::from_le_bytes(b)
}

pub fn unpack_target_word<'a>(word: u64, buf: &'a mut [u8; 8]) -> &'a str {
    let bytes = word.to_le_bytes();
    let n = bytes.iter().position(|&c| c == 0).unwrap_or(8);
    buf[..n].copy_from_slice(&bytes[..n]);
    core::str::from_utf8(&buf[..n]).unwrap_or("")
}

pub const fn encode_pdx_ok(val: u64) -> u64 {
    val & !(1u64 << 63)
}

pub const fn encode_pdx_err(err: TimedGrantError) -> u64 {
    (1u64 << 63) | (err as u64)
}

pub const fn decode_pdx_ok(word: u64) -> Option<u64> {
    if (word >> 63) == 0 {
        Some(word)
    } else {
        None
    }
}

pub const fn collar_pdx_caller_allowed(caller_pd: u32, is_trusted_settings: bool) -> bool {
    caller_pd == 3 || (caller_pd != 0 && is_trusted_settings)
}

pub fn format_diary_line(rec: &DiaryRecord) -> String {
    format!(
        "at={} {} {} target={} until={} actor={}",
        rec.at,
        rec.effect.as_str(),
        rec.right.as_str(),
        rec.target,
        rec.expires_at,
        rec.actor
    )
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TimedGrantError {
    PermissionDenied,
    InvalidTarget,
    ZeroDuration,
    Expired,
    Revoked,
    NotFound,
    RuleDenied,
    Full,
}

/// Pure caller authorization check for Keyholder timed-grant mutations (Rule 3).
/// Requires both an authenticated Keyholder role and a trusted UI/system domain (`Tatami` or `Silk Shell`).
pub const fn authorize_keyholder_grant_op(
    caller_is_keyholder: bool,
    caller_is_trusted_ui: bool,
) -> Result<(), TimedGrantError> {
    if !caller_is_keyholder || !caller_is_trusted_ui {
        Err(TimedGrantError::PermissionDenied)
    } else {
        Ok(())
    }
}

/// Pure validation of a timed-grant request's target and bounded duration.
pub fn validate_grant_params(
    _right: Right,
    target: &str,
    duration_secs: u64,
    max_ttl: u64,
) -> Result<u64, TimedGrantError> {
    if !is_valid_target(target) {
        return Err(TimedGrantError::InvalidTarget);
    }
    if duration_secs == 0 || max_ttl == 0 {
        return Err(TimedGrantError::ZeroDuration);
    }
    Ok(duration_secs.min(max_ttl))
}

/// A Keyholder-approved timed elevation record persisted in `/system/collar/grants`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TimedGrant {
    pub id: u64,
    pub right: Right,
    pub target: String,
    pub granted_at: u64,
    pub expires_at: u64,
    pub revoked: bool,
    pub actor: String,
}

impl TimedGrant {
    pub fn remaining_secs(&self, now: u64) -> u64 {
        if self.revoked || now >= self.expires_at {
            0
        } else {
            self.expires_at - now
        }
    }

    pub fn is_active(&self, now: u64) -> bool {
        !self.revoked && now < self.expires_at
    }
}

/// Pure validation of an existing timed grant against expiry, revocation, and Collar deny rules.
pub fn validate_timed_grant(
    grant: &TimedGrant,
    rules: &[Rule],
    now: u64,
) -> Result<(), TimedGrantError> {
    if grant.revoked {
        return Err(TimedGrantError::Revoked);
    }
    if now >= grant.expires_at {
        return Err(TimedGrantError::Expired);
    }
    if !is_valid_target(&grant.target) {
        return Err(TimedGrantError::InvalidTarget);
    }
    let denied = rules.iter().any(|r| {
        r.effect == Effect::Deny
            && r.grant.right == grant.right
            && r.grant.target == grant.target
            && now < r.grant.expires_at
    });
    if denied {
        return Err(TimedGrantError::RuleDenied);
    }
    Ok(())
}

/// Bounded collection of Keyholder timed grants with auto-revocation on expiry.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TimedGrantStore {
    pub grants: Vec<TimedGrant>,
    next_id: u64,
}

impl TimedGrantStore {
    pub const fn new() -> Self {
        Self {
            grants: Vec::new(),
            next_id: 1,
        }
    }

    /// Parses `/system/collar/grants` atomically.
    /// Line format: `grant <id> <right> <target> <granted_at> <expires_at> <active|revoked> <actor>`
    pub fn parse(text: &str) -> Result<Self, RuleError> {
        let mut store = Self::new();
        let mut max_id = 0u64;
        for (idx, raw) in text.lines().enumerate() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let err = |kind| RuleError {
                line: idx + 1,
                kind,
            };
            let p: Vec<_> = line.split_ascii_whitespace().collect();
            if p.len() != 8 || p[0] != "grant" {
                return Err(err(ParseErrorKind::Syntax));
            }
            let id: u64 = p[1].parse().map_err(|_| err(ParseErrorKind::Run))?;
            if id == 0 {
                return Err(err(ParseErrorKind::Run));
            }
            let right: Right = p[2].parse().map_err(|_| err(ParseErrorKind::Right))?;
            let target = p[3];
            if !is_valid_target(target) {
                return Err(err(ParseErrorKind::Target));
            }
            let granted_at: u64 = p[4].parse().map_err(|_| err(ParseErrorKind::Expiry))?;
            let expires_at: u64 = p[5].parse().map_err(|_| err(ParseErrorKind::Expiry))?;
            let revoked = match p[6] {
                "active" => false,
                "revoked" => true,
                _ => return Err(err(ParseErrorKind::Syntax)),
            };
            let actor = p[7];
            if !is_valid_target(actor) {
                return Err(err(ParseErrorKind::Target));
            }
            max_id = max_id.max(id);
            if store.grants.len() < MAX_KEYHOLDER_GRANTS {
                store.grants.push(TimedGrant {
                    id,
                    right,
                    target: target.to_string(),
                    granted_at,
                    expires_at,
                    revoked,
                    actor: actor.to_string(),
                });
            }
        }
        store.next_id = max_id.saturating_add(1).max(1);
        Ok(store)
    }

    /// Serializes active and recently revoked timed grants for `/system/collar/grants`.
    pub fn encode(&self) -> String {
        let mut out = String::from("# Collar Keyholder timed grants\n");
        for g in &self.grants {
            let state = if g.revoked { "revoked" } else { "active" };
            out.push_str(&format!(
                "grant {} {} {} {} {} {} {}\n",
                g.id,
                g.right.as_str(),
                g.target,
                g.granted_at,
                g.expires_at,
                state,
                g.actor
            ));
        }
        out
    }

    /// Auto-revokes any grant whose `expires_at <= now` and emits `DiaryRecord` audit entries.
    pub fn sweep_expired(&mut self, now: u64) -> Vec<DiaryRecord> {
        let mut records = Vec::new();
        for g in &mut self.grants {
            if !g.revoked && now >= g.expires_at {
                g.revoked = true;
                records.push(DiaryRecord {
                    at: now,
                    effect: Effect::Deny,
                    right: g.right,
                    target: g.target.clone(),
                    run: g.id,
                    expires_at: g.expires_at,
                    actor: "collar:auto_expired".to_string(),
                });
            }
        }
        records
    }

    /// Issues a new Keyholder timed grant with expiry `now + bounded_ttl`.
    #[allow(clippy::too_many_arguments)]
    pub fn grant_elevation(
        &mut self,
        caller_is_keyholder: bool,
        caller_is_trusted_ui: bool,
        rules: &[Rule],
        right: Right,
        target: &str,
        duration_secs: u64,
        actor: &str,
        now: u64,
    ) -> Result<(TimedGrant, DiaryRecord), TimedGrantError> {
        authorize_keyholder_grant_op(caller_is_keyholder, caller_is_trusted_ui)?;
        let ttl = validate_grant_params(right, target, duration_secs, MAX_KEYHOLDER_GRANT_TTL_SECS)?;
        if !is_valid_target(actor) {
            return Err(TimedGrantError::InvalidTarget);
        }
        let _ = self.sweep_expired(now);
        // Prune stale revoked entries if at capacity before inserting.
        if self.grants.len() >= MAX_KEYHOLDER_GRANTS {
            self.grants.retain(|g| g.is_active(now));
        }
        if self.grants.len() >= MAX_KEYHOLDER_GRANTS {
            return Err(TimedGrantError::Full);
        }
        let expires_at = now.saturating_add(ttl);
        let candidate = TimedGrant {
            id: self.next_id,
            right,
            target: target.to_string(),
            granted_at: now,
            expires_at,
            revoked: false,
            actor: actor.to_string(),
        };
        validate_timed_grant(&candidate, rules, now)?;
        self.next_id = self.next_id.saturating_add(1).max(1);
        self.grants.push(candidate.clone());
        let diary = DiaryRecord {
            at: now,
            effect: Effect::Permit,
            right,
            target: target.to_string(),
            run: candidate.id,
            expires_at,
            actor: actor.to_string(),
        };
        Ok((candidate, diary))
    }

    /// Extends an active, unexpired timed grant by `extra_secs` (capped to `MAX_KEYHOLDER_GRANT_TTL_SECS`).
    pub fn extend_elevation(
        &mut self,
        caller_is_keyholder: bool,
        caller_is_trusted_ui: bool,
        rules: &[Rule],
        id: u64,
        extra_secs: u64,
        now: u64,
    ) -> Result<(TimedGrant, DiaryRecord), TimedGrantError> {
        authorize_keyholder_grant_op(caller_is_keyholder, caller_is_trusted_ui)?;
        if extra_secs == 0 {
            return Err(TimedGrantError::ZeroDuration);
        }
        let _ = self.sweep_expired(now);
        let g = self
            .grants
            .iter_mut()
            .find(|g| g.id == id)
            .ok_or(TimedGrantError::NotFound)?;
        validate_timed_grant(g, rules, now)?;
        let new_expiry = g
            .expires_at
            .saturating_add(extra_secs)
            .min(now.saturating_add(MAX_KEYHOLDER_GRANT_TTL_SECS));
        g.expires_at = new_expiry;
        let updated = g.clone();
        let diary = DiaryRecord {
            at: now,
            effect: Effect::Permit,
            right: updated.right,
            target: updated.target.clone(),
            run: updated.id,
            expires_at: updated.expires_at,
            actor: "tatami:extend".to_string(),
        };
        Ok((updated, diary))
    }

    /// Immediately revokes a timed grant by ID and records the revocation in Collar's diary.
    pub fn revoke_elevation(
        &mut self,
        caller_is_keyholder: bool,
        caller_is_trusted_ui: bool,
        id: u64,
        now: u64,
    ) -> Result<DiaryRecord, TimedGrantError> {
        authorize_keyholder_grant_op(caller_is_keyholder, caller_is_trusted_ui)?;
        let g = self
            .grants
            .iter_mut()
            .find(|g| g.id == id)
            .ok_or(TimedGrantError::NotFound)?;
        if g.revoked {
            return Err(TimedGrantError::Revoked);
        }
        g.revoked = true;
        Ok(DiaryRecord {
            at: now,
            effect: Effect::Deny,
            right: g.right,
            target: g.target.clone(),
            run: g.id,
            expires_at: now,
            actor: "tatami:revoke".to_string(),
        })
    }

    /// Evaluates whether `(right, target)` has an active, non-revoked, non-denied Keyholder timed grant.
    pub fn check(
        &mut self,
        rules: &[Rule],
        right: Right,
        target: &str,
        now: u64,
    ) -> (bool, Vec<DiaryRecord>) {
        let swept = self.sweep_expired(now);
        let ok = self
            .grants
            .iter()
            .any(|g| g.right == right && g.target == target && validate_timed_grant(g, rules, now).is_ok());
        (ok, swept)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse_rules;

    #[test]
    fn keyholder_timed_grant_expiry_extend_revoke_and_caller_checks() {
        // Pure caller check fails closed if not keyholder or not trusted UI.
        assert_eq!(
            authorize_keyholder_grant_op(false, true),
            Err(TimedGrantError::PermissionDenied)
        );
        assert_eq!(
            authorize_keyholder_grant_op(true, false),
            Err(TimedGrantError::PermissionDenied)
        );
        assert_eq!(authorize_keyholder_grant_op(true, true), Ok(()));

        let mut store = TimedGrantStore::new();
        let rules = Vec::new();
        let (g, d1) = store
            .grant_elevation(true, true, &rules, Right::Graft, "spindle", 900, "andreas", 1_000)
            .unwrap();
        assert_eq!(g.expires_at, 1_900);
        assert_eq!(g.remaining_secs(1_500), 400);
        assert_eq!(d1.effect, Effect::Permit);
        assert!(store.check(&rules, Right::Graft, "spindle", 1_500).0);

        // Extend before expiry adds duration cleanly.
        let (g2, _) = store
            .extend_elevation(true, true, &rules, g.id, 300, 1_500)
            .unwrap();
        assert_eq!(g2.expires_at, 2_200);

        // Serialization round-trip preserves active grants and expiry timestamps.
        let encoded = store.encode();
        let mut parsed = TimedGrantStore::parse(&encoded).unwrap();
        assert_eq!(parsed.grants.len(), 1);
        assert_eq!(parsed.grants[0].expires_at, 2_200);

        // Auto-revocation on expiry at t=2_200.
        let (allowed, swept) = parsed.check(&rules, Right::Graft, "spindle", 2_200);
        assert!(!allowed);
        assert_eq!(swept.len(), 1);
        assert_eq!(swept[0].actor, "collar:auto_expired");
        assert!(parsed.grants[0].revoked);

        // Extending an already-expired grant is refused.
        assert_eq!(
            parsed.extend_elevation(true, true, &rules, g.id, 600, 2_200),
            Err(TimedGrantError::Revoked)
        );

        // Manual revocation takes effect immediately.
        let (g3, _) = parsed
            .grant_elevation(true, true, &rules, Right::Update, "tether", 600, "andreas", 2_300)
            .unwrap();
        assert!(parsed.check(&rules, Right::Update, "tether", 2_400).0);
        let d_rev = parsed.revoke_elevation(true, true, g3.id, 2_450).unwrap();
        assert_eq!(d_rev.effect, Effect::Deny);

        // Pure PDX caller authorization & target/reply wire codecs (Rule 3).
        assert!(collar_pdx_caller_allowed(3, false));
        assert!(collar_pdx_caller_allowed(40, true));
        assert!(!collar_pdx_caller_allowed(0, true));
        assert!(!collar_pdx_caller_allowed(40, false));
        let w = pack_target_word("cabaret");
        let mut tbuf = [0u8; 8];
        assert_eq!(unpack_target_word(w, &mut tbuf), "cabaret");
        assert_eq!(decode_pdx_ok(encode_pdx_ok(1234)), Some(1234));
        assert_eq!(decode_pdx_ok(encode_pdx_err(TimedGrantError::PermissionDenied)), None);
        assert!(!parsed.check(&rules, Right::Update, "tether", 2_450).0);

        // Static deny rule overrides an active timed grant.
        let (g4, _) = parsed
            .grant_elevation(true, true, &rules, Right::Devices, "/dev/nvme0", 600, "andreas", 2_500)
            .unwrap();
        let deny_rules = parse_rules("deny devices target /dev/nvme0 run 1 until 9999\n").unwrap();
        assert!(!parsed.check(&deny_rules, Right::Devices, "/dev/nvme0", 2_550).0);
        assert_eq!(
            validate_timed_grant(&g4, &deny_rules, 2_550),
            Err(TimedGrantError::RuleDenied)
        );
    }
}
