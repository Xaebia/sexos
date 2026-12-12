// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Stateful Collar capability lease broker:
//! - Scoped capability leases backed by parsed Collar rules with monotonic expiry.
//! - Immediate transitive revocation cascade across delegated child leases.
//! - Bounded ring-buffer audit log with drop accounting.

use alloc::{
    collections::VecDeque,
    string::{String, ToString},
    vec::Vec,
};

use crate::{is_valid_target, permitted, DiaryRecord, Effect, Right, Rule};

/// Non-zero monotonic identifier for a Collar capability lease.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct LeaseId(pub u64);

/// Opaque capability token binding a [`LeaseId`] to a broker-minted tag.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LeaseToken {
    pub id: LeaseId,
    pub tag: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LeaseState {
    Active,
    Revoked,
}

/// An issued capability lease for one exact `(right, target, run)` scope.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Lease {
    pub id: LeaseId,
    pub token: LeaseToken,
    pub parent: Option<LeaseId>,
    pub right: Right,
    pub target: String,
    pub run: u64,
    pub holder: String,
    pub issued_at: u64,
    pub expires_at: u64,
    pub state: LeaseState,
}

impl Lease {
    /// Returns true if the lease is active and has not expired at `now`.
    pub fn is_active(&self, now: u64) -> bool {
        self.state == LeaseState::Active && now < self.expires_at
    }
}

/// Request to mint a new capability lease (optionally delegated from `parent`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LeaseRequest {
    pub right: Right,
    pub target: String,
    pub run: u64,
    pub holder: String,
    pub ttl: u64,
    pub parent: Option<LeaseId>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LeaseError {
    DeniedByPolicy,
    InvalidTarget,
    InvalidHolder,
    InvalidRun,
    InvalidTtl,
    ClockRegression { last_now: u64, provided: u64 },
    UnknownToken,
    InvalidToken,
    Revoked,
    Expired,
    ScopeMismatch,
    InvalidParent,
    ParentEscalation,
    CapacityExceeded,
}

/// Security-relevant events recorded in the bounded [`AuditLog`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AuditKind {
    Issued {
        lease_id: LeaseId,
        parent: Option<LeaseId>,
        right: Right,
        target: String,
        run: u64,
        holder: String,
        expires_at: u64,
    },
    IssueDenied {
        right: Right,
        target: String,
        run: u64,
        holder: String,
        reason: LeaseError,
    },
    Verified {
        lease_id: LeaseId,
        right: Right,
        target: String,
        run: u64,
    },
    VerifyDenied {
        lease_id: LeaseId,
        right: Right,
        target: String,
        run: u64,
        reason: LeaseError,
    },
    Revoked {
        lease_id: LeaseId,
        cascaded_from: Option<LeaseId>,
        right: Right,
        target: String,
        run: u64,
        expires_at: u64,
        actor: String,
    },
    PurgedExpired {
        count: usize,
    },
}

/// One sequenced entry in the broker's bounded audit ring buffer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AuditEntry {
    pub seq: u64,
    pub at: u64,
    pub kind: AuditKind,
}

impl AuditEntry {
    /// Converts issuance, denial, and revocation events into a persistent [`DiaryRecord`].
    pub fn to_diary_record(&self) -> Option<DiaryRecord> {
        match &self.kind {
            AuditKind::Issued {
                right,
                target,
                run,
                holder,
                expires_at,
                ..
            } => Some(DiaryRecord {
                at: self.at,
                effect: Effect::Permit,
                right: *right,
                target: target.clone(),
                run: *run,
                expires_at: *expires_at,
                actor: holder.clone(),
            }),
            AuditKind::IssueDenied {
                right,
                target,
                run,
                holder,
                ..
            } => Some(DiaryRecord {
                at: self.at,
                effect: Effect::Deny,
                right: *right,
                target: target.clone(),
                run: *run,
                expires_at: self.at,
                actor: holder.clone(),
            }),
            AuditKind::Revoked {
                right,
                target,
                run,
                expires_at,
                actor,
                ..
            } => Some(DiaryRecord {
                at: self.at,
                effect: Effect::Deny,
                right: *right,
                target: target.clone(),
                run: *run,
                expires_at: *expires_at,
                actor: actor.clone(),
            }),
            AuditKind::Verified { .. }
            | AuditKind::VerifyDenied { .. }
            | AuditKind::PurgedExpired { .. } => None,
        }
    }
}

/// Fixed-capacity ring-buffer audit log that never grows unbounded.
#[derive(Clone, Debug)]
pub struct AuditLog {
    capacity: usize,
    entries: VecDeque<AuditEntry>,
    next_seq: u64,
    dropped: u64,
}

impl AuditLog {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: VecDeque::with_capacity(capacity),
            next_seq: 1,
            dropped: 0,
        }
    }

    pub fn push(&mut self, at: u64, kind: AuditKind) -> u64 {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        if self.capacity == 0 {
            self.dropped = self.dropped.saturating_add(1);
            return seq;
        }
        if self.entries.len() == self.capacity {
            self.entries.pop_front();
            self.dropped = self.dropped.saturating_add(1);
        }
        self.entries.push_back(AuditEntry { seq, at, kind });
        seq
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn total_recorded(&self) -> u64 {
        self.next_seq - 1
    }

    pub fn dropped_count(&self) -> u64 {
        self.dropped
    }

    pub fn iter(&self) -> alloc::collections::vec_deque::Iter<'_, AuditEntry> {
        self.entries.iter()
    }

    pub fn drain_all(&mut self) -> Vec<AuditEntry> {
        self.entries.drain(..).collect()
    }
}

/// Configuration limits for [`LeaseBroker`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BrokerConfig {
    pub max_active_leases: usize,
    pub max_lease_ttl: u64,
    pub audit_capacity: usize,
    pub token_salt: u64,
}

impl Default for BrokerConfig {
    fn default() -> Self {
        Self {
            max_active_leases: 1024,
            max_lease_ttl: 3600,
            audit_capacity: 256,
            token_salt: 0x9E37_79B9_7F4A_7C15,
        }
    }
}

/// Stateful Collar capability lease broker with monotonic clock enforcement,
/// transitive revocation cascade, and bounded audit logging.
pub struct LeaseBroker {
    config: BrokerConfig,
    next_id: u64,
    last_now: u64,
    leases: Vec<Lease>,
    audit: AuditLog,
}

impl LeaseBroker {
    pub fn new(config: BrokerConfig) -> Self {
        Self {
            config,
            next_id: 1,
            last_now: 0,
            leases: Vec::new(),
            audit: AuditLog::new(config.audit_capacity),
        }
    }

    pub fn with_defaults() -> Self {
        Self::new(BrokerConfig::default())
    }

    pub fn last_now(&self) -> u64 {
        self.last_now
    }

    pub fn audit_log(&self) -> &AuditLog {
        &self.audit
    }

    pub fn audit_log_mut(&mut self) -> &mut AuditLog {
        &mut self.audit
    }

    pub fn active_count(&self, now: u64) -> usize {
        self.leases.iter().filter(|l| l.is_active(now)).count()
    }

    pub fn get(&self, id: LeaseId) -> Option<&Lease> {
        self.leases.iter().find(|l| l.id == id)
    }

    fn advance_clock(&mut self, now: u64) -> Result<(), LeaseError> {
        if now < self.last_now {
            return Err(LeaseError::ClockRegression {
                last_now: self.last_now,
                provided: now,
            });
        }
        self.last_now = now;
        Ok(())
    }

    fn mint_tag(&self, id: LeaseId, right: Right, run: u64, expires_at: u64) -> u64 {
        let mut x = self.config.token_salt ^ id.0.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= (right.to_u8() as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        x = splitmix64(x ^ run);
        splitmix64(x ^ expires_at)
    }

    /// Issue a scoped capability lease authorized by `rules` at monotonic timestamp `now`.
    ///
    /// Lease expiry is clamped to `min(now + min(req.ttl, max_lease_ttl), matching_rule_expiry)`
    /// and, when `req.parent` is set, also clamped to the parent lease's expiry with no
    /// scope escalation permitted.
    pub fn issue(
        &mut self,
        rules: &[Rule],
        req: LeaseRequest,
        now: u64,
    ) -> Result<Lease, LeaseError> {
        self.advance_clock(now)?;

        let record_denial = |audit: &mut AuditLog, req: &LeaseRequest, reason: LeaseError| {
            audit.push(
                now,
                AuditKind::IssueDenied {
                    right: req.right,
                    target: req.target.clone(),
                    run: req.run,
                    holder: req.holder.clone(),
                    reason,
                },
            );
            reason
        };

        if !is_valid_target(&req.target) {
            return Err(record_denial(&mut self.audit, &req, LeaseError::InvalidTarget));
        }
        if !is_valid_target(&req.holder) {
            return Err(record_denial(&mut self.audit, &req, LeaseError::InvalidHolder));
        }
        if req.run == 0 {
            return Err(record_denial(&mut self.audit, &req, LeaseError::InvalidRun));
        }
        if req.ttl == 0 || self.config.max_lease_ttl == 0 {
            return Err(record_denial(&mut self.audit, &req, LeaseError::InvalidTtl));
        }

        if !permitted(rules, req.right, &req.target, req.run, now) {
            return Err(record_denial(
                &mut self.audit,
                &req,
                LeaseError::DeniedByPolicy,
            ));
        }

        let rule_max_expiry = rules
            .iter()
            .filter(|r| {
                r.effect == Effect::Permit
                    && r.grant.matches(req.right, &req.target, req.run, now)
            })
            .map(|r| r.grant.expires_at)
            .max()
            .unwrap_or(0);

        let clamped_ttl = req.ttl.min(self.config.max_lease_ttl);
        let mut effective_expiry = now.saturating_add(clamped_ttl).min(rule_max_expiry);

        if let Some(parent_id) = req.parent {
            let Some(parent) = self.leases.iter().find(|l| l.id == parent_id) else {
                return Err(record_denial(
                    &mut self.audit,
                    &req,
                    LeaseError::InvalidParent,
                ));
            };
            if parent.state == LeaseState::Revoked {
                return Err(record_denial(&mut self.audit, &req, LeaseError::Revoked));
            }
            if now >= parent.expires_at {
                return Err(record_denial(&mut self.audit, &req, LeaseError::Expired));
            }
            if parent.right != req.right || parent.target != req.target || parent.run != req.run {
                return Err(record_denial(
                    &mut self.audit,
                    &req,
                    LeaseError::ParentEscalation,
                ));
            }
            effective_expiry = effective_expiry.min(parent.expires_at);
        }

        if effective_expiry <= now {
            return Err(record_denial(&mut self.audit, &req, LeaseError::Expired));
        }

        if self.active_count(now) >= self.config.max_active_leases {
            return Err(record_denial(
                &mut self.audit,
                &req,
                LeaseError::CapacityExceeded,
            ));
        }

        let id = LeaseId(self.next_id);
        self.next_id = self.next_id.saturating_add(1);
        let token = LeaseToken {
            id,
            tag: self.mint_tag(id, req.right, req.run, effective_expiry),
        };
        let lease = Lease {
            id,
            token,
            parent: req.parent,
            right: req.right,
            target: req.target,
            run: req.run,
            holder: req.holder,
            issued_at: now,
            expires_at: effective_expiry,
            state: LeaseState::Active,
        };

        self.audit.push(
            now,
            AuditKind::Issued {
                lease_id: lease.id,
                parent: lease.parent,
                right: lease.right,
                target: lease.target.clone(),
                run: lease.run,
                holder: lease.holder.clone(),
                expires_at: lease.expires_at,
            },
        );
        self.leases.push(lease.clone());
        Ok(lease)
    }

    /// Verify a presented [`LeaseToken`] for an exact `(right, target, run)` at `now`.
    pub fn verify(
        &mut self,
        token: LeaseToken,
        right: Right,
        target: &str,
        run: u64,
        now: u64,
    ) -> Result<&Lease, LeaseError> {
        self.advance_clock(now)?;

        let idx = match self.leases.iter().position(|l| l.id == token.id) {
            Some(i) => i,
            None => {
                self.audit.push(
                    now,
                    AuditKind::VerifyDenied {
                        lease_id: token.id,
                        right,
                        target: target.to_string(),
                        run,
                        reason: LeaseError::UnknownToken,
                    },
                );
                return Err(LeaseError::UnknownToken);
            }
        };

        let err = {
            let lease = &self.leases[idx];
            if !ct_eq_u64(lease.token.tag, token.tag) {
                Some(LeaseError::InvalidToken)
            } else if lease.state == LeaseState::Revoked {
                Some(LeaseError::Revoked)
            } else if now >= lease.expires_at {
                Some(LeaseError::Expired)
            } else if lease.right != right || lease.target != target || lease.run != run {
                Some(LeaseError::ScopeMismatch)
            } else {
                None
            }
        };

        if let Some(reason) = err {
            self.audit.push(
                now,
                AuditKind::VerifyDenied {
                    lease_id: token.id,
                    right,
                    target: target.to_string(),
                    run,
                    reason,
                },
            );
            return Err(reason);
        }

        self.audit.push(
            now,
            AuditKind::Verified {
                lease_id: token.id,
                right,
                target: target.to_string(),
                run,
            },
        );
        Ok(&self.leases[idx])
    }

    /// Immediately revoke `lease_id` and transitively cascade revocation to all
    /// delegated child/descendant leases. Returns the number of newly revoked leases.
    pub fn revoke(&mut self, lease_id: LeaseId, actor: &str, now: u64) -> Result<usize, LeaseError> {
        self.advance_clock(now)?;
        if !self.leases.iter().any(|l| l.id == lease_id) {
            return Err(LeaseError::UnknownToken);
        }
        Ok(self.cascade_revoke_roots(&[lease_id], actor, now))
    }

    /// Immediately revoke all active leases matching `(right, target, run)` and their descendants.
    pub fn revoke_by_scope(
        &mut self,
        right: Right,
        target: &str,
        run: u64,
        actor: &str,
        now: u64,
    ) -> Result<usize, LeaseError> {
        self.advance_clock(now)?;
        let roots: Vec<LeaseId> = self
            .leases
            .iter()
            .filter(|l| {
                l.state == LeaseState::Active
                    && l.right == right
                    && l.target == target
                    && l.run == run
            })
            .map(|l| l.id)
            .collect();
        Ok(self.cascade_revoke_roots(&roots, actor, now))
    }

    /// Immediately revoke all active leases held by `holder` and their descendants.
    pub fn revoke_holder(
        &mut self,
        holder: &str,
        actor: &str,
        now: u64,
    ) -> Result<usize, LeaseError> {
        self.advance_clock(now)?;
        let roots: Vec<LeaseId> = self
            .leases
            .iter()
            .filter(|l| l.state == LeaseState::Active && l.holder == holder)
            .map(|l| l.id)
            .collect();
        Ok(self.cascade_revoke_roots(&roots, actor, now))
    }

    fn cascade_revoke_roots(&mut self, roots: &[LeaseId], actor: &str, now: u64) -> usize {
        let mut queue: VecDeque<(LeaseId, Option<LeaseId>)> = VecDeque::new();
        for &r in roots {
            queue.push_back((r, None));
        }

        let mut revoked_count = 0usize;
        while let Some((current_id, cascaded_from)) = queue.pop_front() {
            let mut newly_revoked = false;
            if let Some(lease) = self.leases.iter_mut().find(|l| l.id == current_id) {
                if lease.state == LeaseState::Active {
                    lease.state = LeaseState::Revoked;
                    newly_revoked = true;
                    revoked_count += 1;
                    self.audit.push(
                        now,
                        AuditKind::Revoked {
                            lease_id: lease.id,
                            cascaded_from,
                            right: lease.right,
                            target: lease.target.clone(),
                            run: lease.run,
                            expires_at: lease.expires_at,
                            actor: actor.to_string(),
                        },
                    );
                }
            }
            if newly_revoked {
                let root_cause = cascaded_from.unwrap_or(current_id);
                let children: Vec<LeaseId> = self
                    .leases
                    .iter()
                    .filter(|l| l.parent == Some(current_id) && l.state == LeaseState::Active)
                    .map(|l| l.id)
                    .collect();
                for child in children {
                    queue.push_back((child, Some(root_cause)));
                }
            }
        }
        revoked_count
    }

    /// Remove expired leases from broker memory. Active leases and unexpired
    /// revocation tombstones are retained.
    pub fn purge_expired(&mut self, now: u64) -> Result<usize, LeaseError> {
        self.advance_clock(now)?;
        let before = self.leases.len();
        self.leases.retain(|l| now < l.expires_at);
        let removed = before - self.leases.len();
        if removed > 0 {
            self.audit.push(now, AuditKind::PurgedExpired { count: removed });
        }
        Ok(removed)
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn ct_eq_u64(a: u64, b: u64) -> bool {
    let diff = a ^ b;
    core::hint::black_box(diff) == 0
}
