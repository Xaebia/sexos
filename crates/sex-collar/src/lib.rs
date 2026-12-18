// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Data model for Collar authority. A service must still authenticate the caller,
//! approve grants, mint capabilities, and write the diary. This crate does none of those.
//!
//! `/system/collar/rules` uses one rule per line:
//! `permit graft target /apps/example run 42 until 1798761600`
//! or `deny graft target /apps/example run 42 until 1798761600`.
//! Empty lines and lines beginning with `#` are ignored. Fields are single ASCII
//! tokens; there are no wildcards or implicit defaults. Denial wins over permission.
#![no_std]
extern crate alloc;

pub mod broker;
pub mod timed_grants;
pub use broker::{
    AuditEntry, AuditKind, AuditLog, BrokerConfig, Lease, LeaseBroker, LeaseError, LeaseId,
    LeaseRequest, LeaseState, LeaseToken,
};
pub use timed_grants::{
    authorize_keyholder_grant_op, collar_pdx_caller_allowed, decode_pdx_ok, encode_pdx_err,
    encode_pdx_ok, format_diary_line, pack_target_word, unpack_target_word, validate_grant_params,
    validate_timed_grant, TimedGrant, TimedGrantError, TimedGrantStore, DIARY_PATH_AT,
    MAX_KEYHOLDER_GRANTS, MAX_KEYHOLDER_GRANT_TTL_SECS, OP_KEYHOLDER_EXTEND, OP_KEYHOLDER_GRANT,
    OP_KEYHOLDER_REVOKE, TIMED_GRANTS_MAX_BYTES, TIMED_GRANTS_PATH, TIMED_GRANTS_PATH_AT,
};

use alloc::{
    string::{String, ToString},
    vec::Vec,
};
use core::{fmt, str::FromStr};

pub const RULES_PATH: &str = "/system/collar/rules";
pub const DIARY_PATH: &str = "/system/collar/diary";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Right {
    Graft,
    Update,
    Power,
    Network,
    Disks,
    People,
    Devices,
    Clock,
    Tether,
    Diary,
}

impl Right {
    pub const ALL: [Self; 10] = [
        Self::Graft,
        Self::Update,
        Self::Power,
        Self::Network,
        Self::Disks,
        Self::People,
        Self::Devices,
        Self::Clock,
        Self::Tether,
        Self::Diary,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Graft => "graft",
            Self::Update => "update",
            Self::Power => "power",
            Self::Network => "network",
            Self::Disks => "disks",
            Self::People => "people",
            Self::Devices => "devices",
            Self::Clock => "clock",
            Self::Tether => "tether",
            Self::Diary => "diary",
        }
    }

    /// Stable non-zero wire code (1..=10) for PDX IPC messages.
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::Graft => 1,
            Self::Update => 2,
            Self::Power => 3,
            Self::Network => 4,
            Self::Disks => 5,
            Self::People => 6,
            Self::Devices => 7,
            Self::Clock => 8,
            Self::Tether => 9,
            Self::Diary => 10,
        }
    }

    pub const fn from_u8(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::Graft),
            2 => Some(Self::Update),
            3 => Some(Self::Power),
            4 => Some(Self::Network),
            5 => Some(Self::Disks),
            6 => Some(Self::People),
            7 => Some(Self::Devices),
            8 => Some(Self::Clock),
            9 => Some(Self::Tether),
            10 => Some(Self::Diary),
            _ => None,
        }
    }

    /// Human-readable label for Silk Shell's consent card, following SexOS terminology.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Graft => "graft or prune software",
            Self::Update => "hotswap or system update",
            Self::Power => "power or reboot the machine",
            Self::Network => "network access",
            Self::Disks => "disk and volume access",
            Self::People => "people and accounts",
            Self::Devices => "hardware device lease",
            Self::Clock => "system clock adjustment",
            Self::Tether => "tethered host link",
            Self::Diary => "read Collar diary",
        }
    }
}

impl FromStr for Right {
    type Err = ();
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(match s {
            "graft" => Self::Graft,
            "update" => Self::Update,
            "power" => Self::Power,
            "network" => Self::Network,
            "disks" => Self::Disks,
            "people" => Self::People,
            "devices" => Self::Devices,
            "clock" => Self::Clock,
            "tether" => Self::Tether,
            "diary" => Self::Diary,
            _ => return Err(()),
        })
    }
}

/// One right for one exact target and one run, valid only before `expires_at`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Grant {
    pub right: Right,
    pub target: String,
    pub run: u64,
    pub expires_at: u64,
}

impl Grant {
    pub fn matches(&self, right: Right, target: &str, run: u64, now: u64) -> bool {
        self.right == right && self.target == target && self.run == run && now < self.expires_at
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Effect {
    Permit,
    Deny,
}

impl Effect {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Permit => "permit",
            Self::Deny => "deny",
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Rule {
    pub effect: Effect,
    pub grant: Grant,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ParseErrorKind {
    Syntax,
    Right,
    Target,
    Run,
    Expiry,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RuleError {
    pub line: usize,
    pub kind: ParseErrorKind,
}

/// Returns true if `s` is a valid single-token Collar target (non-empty ASCII,
/// no control characters, no whitespace, and no `*` wildcard).
pub fn is_valid_target(s: &str) -> bool {
    !s.is_empty()
        && s.is_ascii()
        && !s
            .bytes()
            .any(|b| b.is_ascii_control() || b.is_ascii_whitespace() || b == b'*')
}

fn valid_token(s: &str) -> bool {
    is_valid_target(s)
}

/// Parse the whole file atomically. A malformed line rejects all rules.
pub fn parse_rules(input: &str) -> Result<Vec<Rule>, RuleError> {
    let mut rules = Vec::new();
    for (index, raw) in input.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let p: Vec<_> = line.split_ascii_whitespace().collect();
        let error = |kind| RuleError {
            line: index + 1,
            kind,
        };
        if p.len() != 8 || p[2] != "target" || p[4] != "run" || p[6] != "until" {
            return Err(error(ParseErrorKind::Syntax));
        }
        let effect = match p[0] {
            "permit" => Effect::Permit,
            "deny" => Effect::Deny,
            _ => return Err(error(ParseErrorKind::Syntax)),
        };
        let right = p[1].parse().map_err(|_| error(ParseErrorKind::Right))?;
        if !valid_token(p[3]) {
            return Err(error(ParseErrorKind::Target));
        }
        let run = p[5].parse().map_err(|_| error(ParseErrorKind::Run))?;
        if run == 0 {
            return Err(error(ParseErrorKind::Run));
        }
        let expires_at = p[7].parse().map_err(|_| error(ParseErrorKind::Expiry))?;
        if expires_at == 0 {
            return Err(error(ParseErrorKind::Expiry));
        }
        rules.push(Rule {
            effect,
            grant: Grant {
                right,
                target: p[3].to_string(),
                run,
                expires_at,
            },
        });
    }
    Ok(rules)
}

/// Denial wins regardless of file order; missing and expired rules do not permit.
pub fn permitted(rules: &[Rule], right: Right, target: &str, run: u64, now: u64) -> bool {
    let mut permitted = false;
    for rule in rules {
        if rule.grant.matches(right, target, run, now) {
            if rule.effect == Effect::Deny {
                return false;
            }
            permitted = true;
        }
    }
    permitted
}

/// A versioned, tab-separated diary record. Target and actor are UTF-8 encoded as
/// uppercase hex, so a newline or tab in either value cannot forge another record.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DiaryRecord {
    pub at: u64,
    pub effect: Effect,
    pub right: Right,
    pub target: String,
    pub run: u64,
    pub expires_at: u64,
    pub actor: String,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DiaryError {
    Syntax,
    Number,
    Right,
    Hex,
    Utf8,
}

impl DiaryRecord {
    /// `v1<TAB>at<TAB>effect<TAB>right<TAB>target_hex<TAB>run<TAB>expiry<TAB>actor_hex<LF>`
    pub fn encode(&self) -> String {
        let mut out = alloc::format!(
            "v1\t{}\t{}\t{}\t",
            self.at,
            self.effect.as_str(),
            self.right.as_str()
        );
        append_hex(&mut out, self.target.as_bytes());
        out.push_str(&alloc::format!("\t{}\t{}\t", self.run, self.expires_at));
        append_hex(&mut out, self.actor.as_bytes());
        out.push('\n');
        out
    }

    pub fn decode(line: &str) -> Result<Self, DiaryError> {
        let p: Vec<_> = line
            .strip_suffix('\n')
            .unwrap_or(line)
            .split('\t')
            .collect();
        if p.len() != 8 || p[0] != "v1" {
            return Err(DiaryError::Syntax);
        }
        let at = p[1].parse().map_err(|_| DiaryError::Number)?;
        let effect = match p[2] {
            "permit" => Effect::Permit,
            "deny" => Effect::Deny,
            _ => return Err(DiaryError::Syntax),
        };
        let right = p[3].parse().map_err(|_| DiaryError::Right)?;
        let target = decode_hex(p[4])?;
        let run = p[5].parse().map_err(|_| DiaryError::Number)?;
        let expires_at = p[6].parse().map_err(|_| DiaryError::Number)?;
        let actor = decode_hex(p[7])?;
        Ok(Self {
            at,
            effect,
            right,
            target,
            run,
            expires_at,
            actor,
        })
    }
}

fn append_hex(out: &mut String, bytes: &[u8]) {
    const DIGITS: &[u8; 16] = b"0123456789ABCDEF";
    for &b in bytes {
        out.push(DIGITS[(b >> 4) as usize] as char);
        out.push(DIGITS[(b & 15) as usize] as char);
    }
}

fn decode_hex(s: &str) -> Result<String, DiaryError> {
    if s.len() % 2 != 0 {
        return Err(DiaryError::Hex);
    }
    let mut bytes = Vec::with_capacity(s.len() / 2);
    for pair in s.as_bytes().chunks_exact(2) {
        let digit = |b: u8| {
            (b as char)
                .to_digit(16)
                .map(|v| v as u8)
                .ok_or(DiaryError::Hex)
        };
        bytes.push((digit(pair[0])? << 4) | digit(pair[1])?);
    }
    String::from_utf8(bytes).map_err(|_| DiaryError::Utf8)
}

impl fmt::Display for RuleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "rule line {}: {:?}", self.line, self.kind)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_one_run_and_expiry() {
        let rules =
            parse_rules("# keyholder approved\npermit power target machine run 42 until 100\n")
                .unwrap();
        assert!(permitted(&rules, Right::Power, "machine", 42, 99));
        assert!(!permitted(&rules, Right::Power, "machine", 43, 99));
        assert!(!permitted(&rules, Right::Power, "Machine", 42, 99));
        assert!(!permitted(&rules, Right::Power, "machine", 42, 100));
    }

    #[test]
    fn denial_overrides_regardless_of_order() {
        for input in [
            "permit disks target /disk/1 run 9 until 100\ndeny disks target /disk/1 run 9 until 100\n",
            "deny disks target /disk/1 run 9 until 100\npermit disks target /disk/1 run 9 until 100\n",
        ] {
            assert!(!permitted(&parse_rules(input).unwrap(), Right::Disks, "/disk/1", 9, 1));
        }
    }

    #[test]
    fn rejects_ambiguous_or_broad_rules() {
        for input in [
            "permit power target * run 2 until 3",
            "permit power target box run 0 until 3",
            "permit power target box run 2 until 0",
            "permit power target box run 2",
            "permit power target box run 2 until 3 extra",
            "permit unknown target box run 2 until 3",
            "permit power target café run 2 until 3",
        ] {
            assert!(parse_rules(input).is_err(), "{input}");
        }
    }

    #[test]
    fn diary_round_trip_and_line_safety() {
        let record = DiaryRecord {
            at: 9,
            effect: Effect::Permit,
            right: Right::Diary,
            target: "a\nb\tc".to_string(),
            run: 42,
            expires_at: 100,
            actor: "é".to_string(),
        };
        let encoded = record.encode();
        assert_eq!(encoded.lines().count(), 1);
        assert_eq!(DiaryRecord::decode(&encoded), Ok(record));
        assert_eq!(
            DiaryRecord::decode("v1\t9\tpermit\tdiary\tZZ\t42\t100\t41"),
            Err(DiaryError::Hex)
        );
    }

    #[test]
    fn right_wire_codes_and_target_validation() {
        for right in Right::ALL {
            let code = right.to_u8();
            assert_ne!(code, 0);
            assert_eq!(Right::from_u8(code), Some(right));
            assert_eq!(right.as_str().parse::<Right>(), Ok(right));
            assert!(!right.label().is_empty());
        }
        assert_eq!(Right::from_u8(0), None);
        assert_eq!(Right::from_u8(11), None);
        assert!(is_valid_target("/apps/patchwork"));
        assert!(!is_valid_target(""));
        assert!(!is_valid_target("*"));
        assert!(!is_valid_target("/apps/*"));
        assert!(!is_valid_target("has space"));
        assert!(!is_valid_target("has\nnewline"));
    }

    #[test]
    fn lease_issue_verify_and_monotonic_expiry() {
        let rules =
            parse_rules("permit network target /apps/browser run 7 until 500\n").unwrap();
        let mut broker = LeaseBroker::with_defaults();
        let lease = broker
            .issue(
                &rules,
                LeaseRequest {
                    right: Right::Network,
                    target: "/apps/browser".to_string(),
                    run: 7,
                    holder: "browser-main".to_string(),
                    ttl: 100,
                    parent: None,
                },
                100,
            )
            .unwrap();
        assert_eq!(lease.expires_at, 200);
        assert!(broker
            .verify(lease.token, Right::Network, "/apps/browser", 7, 150)
            .is_ok());
        // Clock regression is refused so expired leases cannot be resurrected.
        assert_eq!(
            broker.verify(lease.token, Right::Network, "/apps/browser", 7, 149),
            Err(LeaseError::ClockRegression {
                last_now: 150,
                provided: 149
            })
        );
        // Exact boundary `now == expires_at` is expired.
        assert_eq!(
            broker.verify(lease.token, Right::Network, "/apps/browser", 7, 200),
            Err(LeaseError::Expired)
        );
        // Going back to 199 after observing 200 is still rejected.
        assert_eq!(
            broker.verify(lease.token, Right::Network, "/apps/browser", 7, 199),
            Err(LeaseError::ClockRegression {
                last_now: 200,
                provided: 199
            })
        );
        assert_eq!(broker.purge_expired(200), Ok(1));
        assert_eq!(broker.active_count(200), 0);
    }

    #[test]
    fn lease_clamps_to_rule_expiry_and_denies_unpermitted() {
        let rules = parse_rules(
            "permit disks target /dev/nvme0 run 3 until 250\n\
             permit power target machine run 3 until 250\n\
             deny power target machine run 3 until 250\n",
        )
        .unwrap();
        let mut broker = LeaseBroker::with_defaults();

        // Requested TTL 1000 is clamped to rule expiry 250.
        let lease = broker
            .issue(
                &rules,
                LeaseRequest {
                    right: Right::Disks,
                    target: "/dev/nvme0".to_string(),
                    run: 3,
                    holder: "fs-daemon".to_string(),
                    ttl: 1000,
                    parent: None,
                },
                100,
            )
            .unwrap();
        assert_eq!(lease.expires_at, 250);

        // Deny rule blocks issuance even with matching permit rule.
        let denied = broker.issue(
            &rules,
            LeaseRequest {
                right: Right::Power,
                target: "machine".to_string(),
                run: 3,
                holder: "init".to_string(),
                ttl: 50,
                parent: None,
            },
            100,
        );
        assert_eq!(denied, Err(LeaseError::DeniedByPolicy));
    }

    #[test]
    fn revocation_cascades_transitively_across_delegation_tree() {
        let rules = parse_rules("permit devices target /dev/gpu0 run 11 until 1000\n").unwrap();
        let mut broker = LeaseBroker::with_defaults();

        let root = broker
            .issue(
                &rules,
                LeaseRequest {
                    right: Right::Devices,
                    target: "/dev/gpu0".to_string(),
                    run: 11,
                    holder: "compositor".to_string(),
                    ttl: 500,
                    parent: None,
                },
                100,
            )
            .unwrap();

        let child = broker
            .issue(
                &rules,
                LeaseRequest {
                    right: Right::Devices,
                    target: "/dev/gpu0".to_string(),
                    run: 11,
                    holder: "worker-a".to_string(),
                    ttl: 900, // clamped to parent's 600
                    parent: Some(root.id),
                },
                110,
            )
            .unwrap();
        assert_eq!(child.expires_at, root.expires_at);

        let grandchild = broker
            .issue(
                &rules,
                LeaseRequest {
                    right: Right::Devices,
                    target: "/dev/gpu0".to_string(),
                    run: 11,
                    holder: "shader-helper".to_string(),
                    ttl: 100,
                    parent: Some(child.id),
                },
                120,
            )
            .unwrap();

        // Attempting to escalate scope via parent delegation fails.
        let esc = broker.issue(
            &rules,
            LeaseRequest {
                right: Right::Devices,
                target: "/dev/gpu0".to_string(),
                run: 12,
                holder: "evil".to_string(),
                ttl: 50,
                parent: Some(root.id),
            },
            125,
        );
        assert_eq!(esc, Err(LeaseError::DeniedByPolicy));

        // Revoking root cascades immediately to child and grandchild.
        assert_eq!(broker.revoke(root.id, "keyholder", 130), Ok(3));
        assert_eq!(
            broker.verify(root.token, Right::Devices, "/dev/gpu0", 11, 131),
            Err(LeaseError::Revoked)
        );
        assert_eq!(
            broker.verify(child.token, Right::Devices, "/dev/gpu0", 11, 131),
            Err(LeaseError::Revoked)
        );
        assert_eq!(
            broker.verify(grandchild.token, Right::Devices, "/dev/gpu0", 11, 131),
            Err(LeaseError::Revoked)
        );
        // Delegating from a revoked parent is refused.
        let from_revoked = broker.issue(
            &rules,
            LeaseRequest {
                right: Right::Devices,
                target: "/dev/gpu0".to_string(),
                run: 11,
                holder: "late-child".to_string(),
                ttl: 50,
                parent: Some(root.id),
            },
            132,
        );
        assert_eq!(from_revoked, Err(LeaseError::Revoked));
    }

    #[test]
    fn forged_token_scope_mismatch_and_holder_revocation() {
        let rules = parse_rules(
            "permit graft target /apps/a run 5 until 500\n\
             permit graft target /apps/b run 5 until 500\n",
        )
        .unwrap();
        let mut broker = LeaseBroker::with_defaults();
        let l1 = broker
            .issue(
                &rules,
                LeaseRequest {
                    right: Right::Graft,
                    target: "/apps/a".to_string(),
                    run: 5,
                    holder: "installer".to_string(),
                    ttl: 200,
                    parent: None,
                },
                10,
            )
            .unwrap();
        let l2 = broker
            .issue(
                &rules,
                LeaseRequest {
                    right: Right::Graft,
                    target: "/apps/b".to_string(),
                    run: 5,
                    holder: "installer".to_string(),
                    ttl: 200,
                    parent: None,
                },
                10,
            )
            .unwrap();

        // Forged tag with valid LeaseId is rejected.
        let forged = LeaseToken {
            id: l1.token.id,
            tag: l1.token.tag ^ 1,
        };
        assert_eq!(
            broker.verify(forged, Right::Graft, "/apps/a", 5, 11),
            Err(LeaseError::InvalidToken)
        );

        // Valid token presented for a different target is rejected.
        assert_eq!(
            broker.verify(l1.token, Right::Graft, "/apps/b", 5, 12),
            Err(LeaseError::ScopeMismatch)
        );

        // Parent escalation across two permitted targets is rejected.
        let esc = broker.issue(
            &rules,
            LeaseRequest {
                right: Right::Graft,
                target: "/apps/b".to_string(),
                run: 5,
                holder: "sub".to_string(),
                ttl: 50,
                parent: Some(l1.id),
            },
            13,
        );
        assert_eq!(esc, Err(LeaseError::ParentEscalation));

        // Revoking holder revokes both leases immediately.
        assert_eq!(broker.revoke_holder("installer", "admin", 14), Ok(2));
        assert_eq!(
            broker.verify(l1.token, Right::Graft, "/apps/a", 5, 15),
            Err(LeaseError::Revoked)
        );
        assert_eq!(
            broker.verify(l2.token, Right::Graft, "/apps/b", 5, 15),
            Err(LeaseError::Revoked)
        );
    }

    #[test]
    fn bounded_audit_log_evicts_oldest_and_encodes_diary() {
        let rules = parse_rules("permit clock target system run 1 until 1000\n").unwrap();
        let mut broker = LeaseBroker::new(BrokerConfig {
            max_active_leases: 2,
            max_lease_ttl: 300,
            audit_capacity: 3,
            token_salt: 0x1234_5678,
        });

        let l1 = broker
            .issue(
                &rules,
                LeaseRequest {
                    right: Right::Clock,
                    target: "system".to_string(),
                    run: 1,
                    holder: "ntp-1".to_string(),
                    ttl: 100,
                    parent: None,
                },
                10,
            )
            .unwrap();
        let _l2 = broker
            .issue(
                &rules,
                LeaseRequest {
                    right: Right::Clock,
                    target: "system".to_string(),
                    run: 1,
                    holder: "ntp-2".to_string(),
                    ttl: 100,
                    parent: None,
                },
                11,
            )
            .unwrap();
        // Capacity limit blocks a third active lease.
        assert_eq!(
            broker.issue(
                &rules,
                LeaseRequest {
                    right: Right::Clock,
                    target: "system".to_string(),
                    run: 1,
                    holder: "ntp-3".to_string(),
                    ttl: 100,
                    parent: None,
                },
                12,
            ),
            Err(LeaseError::CapacityExceeded)
        );
        // Revoke l1 -> 4th audit event overflows capacity 3.
        assert_eq!(broker.revoke(l1.id, "keyholder", 13), Ok(1));

        let log = broker.audit_log();
        assert_eq!(log.len(), 3);
        assert_eq!(log.total_recorded(), 4);
        assert_eq!(log.dropped_count(), 1);

        // Surviving entries have monotonic sequence numbers 2, 3, 4 and convert cleanly to DiaryRecord.
        let seqs: Vec<u64> = log.iter().map(|e| e.seq).collect();
        assert_eq!(seqs, alloc::vec![2, 3, 4]);
        for entry in log.iter() {
            let rec = entry.to_diary_record().expect("diary record");
            assert_eq!(DiaryRecord::decode(&rec.encode()), Ok(rec));
        }
    }
}
