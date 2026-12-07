//! x86_64 16-key MPK/PKRU direct-switch IPC model.
//!
//! In SexOS's Single Address Space OS (SASOS) architecture, protection domains
//! share a single page-table hierarchy (`CR3`) and isolate memory via Intel/AMD
//! Memory Protection Keys (MPK). A synchronous direct IPC call switches domains
//! by writing only the 32-bit `PKRU` register (`WRPKRU`), incurring:
//! - `cr3_writes == 0`
//! - `tlb_flushes == 0`
//! - `runqueue_touches == 0`

/// Total hardware protection keys in x86_64 MPK (`0..=15`).
pub const MAX_PKU_KEYS: usize = 16;

/// Key `0` is permanently reserved for the kernel / shared read-only mappings.
/// No userspace protection domain may ever own or write to key `0`.
pub const KERNEL_SHARED_RO_KEY: u8 = 0;

/// PKRU Access Disable bit (bit `2*k`). When set, both reads and writes fault.
pub const PKRU_AD_BIT: u32 = 0b01;

/// PKRU Write Disable bit (bit `2*k + 1`). When set (and AD=0), writes fault.
pub const PKRU_WD_BIT: u32 = 0b10;

/// Per-key 2-bit PKRU value granting read + write (`AD=0, WD=0`).
pub const PKRU_READ_WRITE: u32 = 0b00;

/// Per-key 2-bit PKRU value granting read-only (`AD=0, WD=1`).
pub const PKRU_READ_ONLY: u32 = PKRU_WD_BIT;

/// Per-key 2-bit PKRU value denying all access (`AD=1, WD=1`).
pub const PKRU_NO_ACCESS: u32 = PKRU_AD_BIT | PKRU_WD_BIT;

/// Full 32-bit PKRU value with all 16 keys inaccessible.
pub const PKRU_ALL_DENIED: u32 = 0xFFFF_FFFF;

/// Maximum number of userspace protection domains (keys `1..=15`).
pub const MAX_DOMAINS: usize = MAX_PKU_KEYS - 1;

/// Maximum number of tracked direct-IPC capabilities.
pub const MAX_CAPS: usize = 64;

/// Maximum number of simultaneously in-flight one-shot reply tokens.
pub const MAX_PENDING_REPLIES: usize = 64;

/// Errors returned by PKU computation and direct-switch IPC operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirectIpcError {
    /// Key `0` is reserved for kernel/shared-RO and cannot be owned by a PD.
    ReservedKernelKey,
    /// PKU key index was outside `0..=15`.
    KeyOutOfRange,
    /// Protection domain table is full.
    DomainTableFull,
    /// A domain with the given ID is already registered.
    DuplicateDomainId,
    /// A different domain already owns this PKU key.
    DuplicatePkuKey,
    /// Referenced protection domain does not exist.
    UnknownDomain,
    /// Caller and callee cannot be the same protection domain.
    SelfCallNotAllowed,
    /// Capability table is full.
    CapTableFull,
    /// Capability does not exist in the capability table.
    UnknownCap,
    /// Capability has been revoked.
    CapRevoked,
    /// Capability fields or generation do not match the live domain state.
    CapGenerationMismatch,
    /// Pending reply-token table is full.
    ReplyTableFull,
    /// Reply token was already consumed (replay attempt).
    ReplyTokenReplayed,
    /// Reply token does not match any minted token or has tampered fields.
    ForgedReplyToken,
    /// Target caller domain restarted before the reply arrived.
    CallerGenerationStale,
}

/// Computes the 32-bit x86_64 `PKRU` value for a protection domain.
///
/// Guarantees:
/// - `owned_key` must be in `1..=15` (never key `0`, which is reserved for
///   kernel/shared-RO).
/// - ONLY `owned_key` receives `PKRU_READ_WRITE` (`0b00`).
/// - Every key `k != owned_key` whose bit is set in `shared_ro_mask` receives
///   `PKRU_READ_ONLY` (`0b10`: `AD=0, WD=1`).
/// - Every remaining key receives `PKRU_NO_ACCESS` (`0b11`: `AD=1, WD=1`).
/// - Key `0` is NEVER writable, even if bit `0` is set in `shared_ro_mask`.
pub const fn compute_domain_pkru(
    owned_key: u8,
    shared_ro_mask: u16,
) -> Result<u32, DirectIpcError> {
    if owned_key == KERNEL_SHARED_RO_KEY {
        return Err(DirectIpcError::ReservedKernelKey);
    }
    if (owned_key as usize) >= MAX_PKU_KEYS {
        return Err(DirectIpcError::KeyOutOfRange);
    }

    let mut pkru: u32 = PKRU_ALL_DENIED;
    let mut k: u8 = 0;
    while (k as usize) < MAX_PKU_KEYS {
        let shift = (k as u32) * 2;
        if k == owned_key {
            // Clear both AD and WD bits -> 0b00 (Read + Write).
            pkru &= !(0b11u32 << shift);
        } else if (shared_ro_mask & (1u16 << k)) != 0 {
            // Clear AD, keep WD set -> 0b10 (Read-Only).
            pkru = (pkru & !(0b11u32 << shift)) | (PKRU_READ_ONLY << shift);
        }
        k += 1;
    }

    Ok(pkru)
}

/// Returns `true` if `pkru` allows reading pages tagged with `key`.
pub const fn pkru_allows_read(pkru: u32, key: u8) -> bool {
    if (key as usize) >= MAX_PKU_KEYS {
        return false;
    }
    let bits = (pkru >> ((key as u32) * 2)) & 0b11;
    (bits & PKRU_AD_BIT) == 0
}

/// Returns `true` if `pkru` allows writing pages tagged with `key`.
pub const fn pkru_allows_write(pkru: u32, key: u8) -> bool {
    if (key as usize) >= MAX_PKU_KEYS {
        return false;
    }
    let bits = (pkru >> ((key as u32) * 2)) & 0b11;
    (bits & (PKRU_AD_BIT | PKRU_WD_BIT)) == 0
}

/// Capability authorizing `caller_pd` to direct-call `callee_pd`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirectCap {
    pub id: u32,
    pub caller_pd: u16,
    pub callee_pd: u16,
    pub generation: u32,
}

/// One-shot reply capability minted on `direct_call` and consumed on `direct_reply`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReplyToken {
    pub token_id: u64,
    pub caller_pd: u16,
    pub callee_pd: u16,
    pub caller_pkru: u32,
    pub caller_generation: u32,
    pub nonce: u64,
}

/// Result of a single zero-CR3 PKRU domain switch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwitchResult {
    pub target_pd: u16,
    pub target_pkru: u32,
    pub payload: [u64; 6],
    /// Always `0` for SASOS PKU direct switch.
    pub cr3_writes: u64,
    /// Always `0` for SASOS PKU direct switch.
    pub tlb_flushes: u64,
    /// Always `0` for SASOS PKU direct switch.
    pub runqueue_touches: u64,
}

/// Output of `PkuDirectSwitch::direct_call`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirectCallOutcome {
    pub reply_token: ReplyToken,
    pub switch: SwitchResult,
}

#[derive(Debug, Clone, Copy)]
struct DomainEntry {
    pd_id: u16,
    pku_key: u8,
    shared_ro_mask: u16,
    generation: u32,
    active: bool,
}

impl DomainEntry {
    const EMPTY: Self = Self {
        pd_id: 0,
        pku_key: 0,
        shared_ro_mask: 0,
        generation: 0,
        active: false,
    };
}

#[derive(Debug, Clone, Copy)]
struct CapEntry {
    cap: DirectCap,
    caller_gen: u32,
    callee_gen: u32,
    active: bool,
    revoked: bool,
}

impl CapEntry {
    const EMPTY: Self = Self {
        cap: DirectCap {
            id: 0,
            caller_pd: 0,
            callee_pd: 0,
            generation: 0,
        },
        caller_gen: 0,
        callee_gen: 0,
        active: false,
        revoked: false,
    };
}

#[derive(Debug, Clone, Copy)]
struct ReplySlot {
    token: ReplyToken,
    occupied: bool,
    consumed: bool,
}

impl ReplySlot {
    const EMPTY: Self = Self {
        token: ReplyToken {
            token_id: 0,
            caller_pd: 0,
            callee_pd: 0,
            caller_pkru: PKRU_ALL_DENIED,
            caller_generation: 0,
            nonce: 0,
        },
        occupied: false,
        consumed: false,
    };
}

/// Pure integer SplitMix64 mixer for deterministic non-forgeable reply nonces.
const fn mix_nonce(seed: u64) -> u64 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// SASOS PKU Direct-Switch IPC router.
///
/// Tracks protection domains, direct-call capabilities, and one-shot reply
/// tokens while guaranteeing zero `CR3` writes, zero TLB flushes, and zero
/// scheduler runqueue touches on every call and reply.
pub struct PkuDirectSwitch {
    domains: [DomainEntry; MAX_DOMAINS],
    domain_count: usize,
    caps: [CapEntry; MAX_CAPS],
    cap_count: usize,
    replies: [ReplySlot; MAX_PENDING_REPLIES],
    next_cap_id: u32,
    next_token_id: u64,
    nonce_secret: u64,
    total_direct_calls: u64,
    total_direct_replies: u64,
    total_cr3_writes: u64,
    total_tlb_flushes: u64,
    total_runqueue_touches: u64,
}

impl Default for PkuDirectSwitch {
    fn default() -> Self {
        Self::new()
    }
}

impl PkuDirectSwitch {
    /// Creates a new empty direct-switch router.
    pub const fn new() -> Self {
        Self {
            domains: [DomainEntry::EMPTY; MAX_DOMAINS],
            domain_count: 0,
            caps: [CapEntry::EMPTY; MAX_CAPS],
            cap_count: 0,
            replies: [ReplySlot::EMPTY; MAX_PENDING_REPLIES],
            next_cap_id: 1,
            next_token_id: 1,
            nonce_secret: 0x5E50_5F41_5354_504B,
            total_direct_calls: 0,
            total_direct_replies: 0,
            total_cr3_writes: 0,
            total_tlb_flushes: 0,
            total_runqueue_touches: 0,
        }
    }

    /// Registers a userspace protection domain with an exclusive PKU key (`1..=15`)
    /// and a read-only shared-key mask. Returns its validated `PKRU` value.
    pub fn register_domain(
        &mut self,
        pd_id: u16,
        pku_key: u8,
        shared_ro_mask: u16,
    ) -> Result<u32, DirectIpcError> {
        let pkru = compute_domain_pkru(pku_key, shared_ro_mask)?;

        let mut i = 0;
        while i < self.domain_count {
            let d = &self.domains[i];
            if d.active {
                if d.pd_id == pd_id {
                    return Err(DirectIpcError::DuplicateDomainId);
                }
                if d.pku_key == pku_key {
                    return Err(DirectIpcError::DuplicatePkuKey);
                }
            }
            i += 1;
        }

        if self.domain_count >= MAX_DOMAINS {
            return Err(DirectIpcError::DomainTableFull);
        }

        self.domains[self.domain_count] = DomainEntry {
            pd_id,
            pku_key,
            shared_ro_mask,
            generation: 1,
            active: true,
        };
        self.domain_count += 1;
        Ok(pkru)
    }

    /// Bumps a domain's generation counter (e.g. on crash/restart), invalidating
    /// all stale capabilities and in-flight reply tokens referencing it.
    pub fn restart_domain(&mut self, pd_id: u16) -> Result<u32, DirectIpcError> {
        let idx = self
            .find_domain_index(pd_id)
            .ok_or(DirectIpcError::UnknownDomain)?;
        self.domains[idx].generation = self.domains[idx].generation.wrapping_add(1);
        Ok(self.domains[idx].generation)
    }

    /// Mints a direct-call capability from `caller_pd` to `callee_pd`.
    pub fn mint_cap(&mut self, caller_pd: u16, callee_pd: u16) -> Result<DirectCap, DirectIpcError> {
        if caller_pd == callee_pd {
            return Err(DirectIpcError::SelfCallNotAllowed);
        }
        let caller_idx = self
            .find_domain_index(caller_pd)
            .ok_or(DirectIpcError::UnknownDomain)?;
        let callee_idx = self
            .find_domain_index(callee_pd)
            .ok_or(DirectIpcError::UnknownDomain)?;

        if self.cap_count >= MAX_CAPS {
            return Err(DirectIpcError::CapTableFull);
        }

        let caller_gen = self.domains[caller_idx].generation;
        let callee_gen = self.domains[callee_idx].generation;
        let cap_gen = caller_gen.wrapping_mul(31).wrapping_add(callee_gen);

        let cap = DirectCap {
            id: self.next_cap_id,
            caller_pd,
            callee_pd,
            generation: cap_gen,
        };
        self.next_cap_id = self.next_cap_id.wrapping_add(1);

        self.caps[self.cap_count] = CapEntry {
            cap,
            caller_gen,
            callee_gen,
            active: true,
            revoked: false,
        };
        self.cap_count += 1;
        Ok(cap)
    }

    /// Revokes a previously minted capability.
    pub fn revoke_cap(&mut self, cap_id: u32) -> Result<(), DirectIpcError> {
        let mut i = 0;
        while i < self.cap_count {
            if self.caps[i].active && self.caps[i].cap.id == cap_id {
                self.caps[i].revoked = true;
                return Ok(());
            }
            i += 1;
        }
        Err(DirectIpcError::UnknownCap)
    }

    /// Performs a synchronous zero-CR3 direct IPC call.
    ///
    /// Validates the capability and domain generations, computes the callee's
    /// target `PKRU`, transfers `[u64; 6]` register payload words, and mints a
    /// one-shot [`ReplyToken`].
    pub fn direct_call(
        &mut self,
        cap: DirectCap,
        payload: [u64; 6],
    ) -> Result<DirectCallOutcome, DirectIpcError> {
        let cap_idx = self.find_cap_index(cap.id).ok_or(DirectIpcError::UnknownCap)?;
        let entry = self.caps[cap_idx];
        if entry.revoked {
            return Err(DirectIpcError::CapRevoked);
        }
        if entry.cap != cap {
            return Err(DirectIpcError::CapGenerationMismatch);
        }

        let caller_idx = self
            .find_domain_index(cap.caller_pd)
            .ok_or(DirectIpcError::UnknownDomain)?;
        let callee_idx = self
            .find_domain_index(cap.callee_pd)
            .ok_or(DirectIpcError::UnknownDomain)?;

        let caller = self.domains[caller_idx];
        let callee = self.domains[callee_idx];
        if caller.generation != entry.caller_gen || callee.generation != entry.callee_gen {
            return Err(DirectIpcError::CapGenerationMismatch);
        }

        let caller_pkru = compute_domain_pkru(caller.pku_key, caller.shared_ro_mask)?;
        let callee_pkru = compute_domain_pkru(callee.pku_key, callee.shared_ro_mask)?;

        let slot_idx = self
            .find_free_reply_slot()
            .ok_or(DirectIpcError::ReplyTableFull)?;

        let token_id = self.next_token_id;
        self.next_token_id = self.next_token_id.wrapping_add(1);

        let seed = self
            .nonce_secret
            ^ token_id.wrapping_mul(0xD6E8_FEB8_6659_FD93)
            ^ ((caller.pd_id as u64) << 48)
            ^ ((callee.pd_id as u64) << 32)
            ^ (caller.generation as u64);
        let nonce = mix_nonce(seed);

        let reply_token = ReplyToken {
            token_id,
            caller_pd: caller.pd_id,
            callee_pd: callee.pd_id,
            caller_pkru,
            caller_generation: caller.generation,
            nonce,
        };

        self.replies[slot_idx] = ReplySlot {
            token: reply_token,
            occupied: true,
            consumed: false,
        };

        self.total_direct_calls += 1;

        Ok(DirectCallOutcome {
            reply_token,
            switch: SwitchResult {
                target_pd: callee.pd_id,
                target_pkru: callee_pkru,
                payload,
                cr3_writes: 0,
                tlb_flushes: 0,
                runqueue_touches: 0,
            },
        })
    }

    /// Completes a direct IPC call by consuming a one-shot [`ReplyToken`] and
    /// switching `PKRU` back to the caller's domain with zero `CR3`/TLB/runqueue cost.
    ///
    /// Refuses both replayed tokens and forged/tampered tokens.
    pub fn direct_reply(
        &mut self,
        token: ReplyToken,
        reply_payload: [u64; 6],
    ) -> Result<SwitchResult, DirectIpcError> {
        let mut found_idx: Option<usize> = None;
        let mut i = 0;
        while i < MAX_PENDING_REPLIES {
            if self.replies[i].occupied && self.replies[i].token.token_id == token.token_id {
                found_idx = Some(i);
                break;
            }
            i += 1;
        }

        let slot_idx = found_idx.ok_or(DirectIpcError::ForgedReplyToken)?;
        let slot = self.replies[slot_idx];

        if slot.consumed {
            return Err(DirectIpcError::ReplyTokenReplayed);
        }

        if slot.token != token {
            return Err(DirectIpcError::ForgedReplyToken);
        }

        let caller_idx = self
            .find_domain_index(token.caller_pd)
            .ok_or(DirectIpcError::UnknownDomain)?;
        let caller = self.domains[caller_idx];
        if caller.generation != token.caller_generation {
            return Err(DirectIpcError::CallerGenerationStale);
        }

        // Re-verify caller PKRU from authoritative domain state.
        let verified_caller_pkru = compute_domain_pkru(caller.pku_key, caller.shared_ro_mask)?;
        if verified_caller_pkru != token.caller_pkru {
            return Err(DirectIpcError::ForgedReplyToken);
        }

        // Consume one-shot token permanently so replay is impossible.
        self.replies[slot_idx].consumed = true;
        self.total_direct_replies += 1;

        Ok(SwitchResult {
            target_pd: caller.pd_id,
            target_pkru: verified_caller_pkru,
            payload: reply_payload,
            cr3_writes: 0,
            tlb_flushes: 0,
            runqueue_touches: 0,
        })
    }

    /// Total completed `direct_call` transitions.
    pub const fn total_direct_calls(&self) -> u64 {
        self.total_direct_calls
    }

    /// Total completed `direct_reply` transitions.
    pub const fn total_direct_replies(&self) -> u64 {
        self.total_direct_replies
    }

    /// Cumulative `CR3` register writes across all direct switches (always `0`).
    pub const fn total_cr3_writes(&self) -> u64 {
        self.total_cr3_writes
    }

    /// Cumulative TLB flushes across all direct switches (always `0`).
    pub const fn total_tlb_flushes(&self) -> u64 {
        self.total_tlb_flushes
    }

    /// Cumulative scheduler runqueue touches across all direct switches (always `0`).
    pub const fn total_runqueue_touches(&self) -> u64 {
        self.total_runqueue_touches
    }

    /// Count of currently unconsumed in-flight reply tokens.
    pub fn pending_replies(&self) -> usize {
        let mut count = 0;
        let mut i = 0;
        while i < MAX_PENDING_REPLIES {
            if self.replies[i].occupied && !self.replies[i].consumed {
                count += 1;
            }
            i += 1;
        }
        count
    }

    fn find_domain_index(&self, pd_id: u16) -> Option<usize> {
        let mut i = 0;
        while i < self.domain_count {
            if self.domains[i].active && self.domains[i].pd_id == pd_id {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    fn find_cap_index(&self, cap_id: u32) -> Option<usize> {
        let mut i = 0;
        while i < self.cap_count {
            if self.caps[i].active && self.caps[i].cap.id == cap_id {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    fn find_free_reply_slot(&self) -> Option<usize> {
        let mut i = 0;
        while i < MAX_PENDING_REPLIES {
            if !self.replies[i].occupied {
                return Some(i);
            }
            i += 1;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pkru_grants_write_only_to_owned_key_and_ro_to_shared_mask() {
        // Own key 3, allow shared-RO on key 0 (kernel RO) and key 5.
        let shared_mask = (1u16 << 0) | (1u16 << 5);
        let pkru = compute_domain_pkru(3, shared_mask).expect("valid key");

        for key in 0..16u8 {
            if key == 3 {
                assert!(pkru_allows_read(pkru, key));
                assert!(pkru_allows_write(pkru, key));
            } else if key == 0 || key == 5 {
                assert!(pkru_allows_read(pkru, key));
                assert!(!pkru_allows_write(pkru, key));
            } else {
                assert!(!pkru_allows_read(pkru, key));
                assert!(!pkru_allows_write(pkru, key));
            }
        }
    }

    #[test]
    fn pkru_refuses_kernel_key_zero_and_out_of_range_keys() {
        assert_eq!(
            compute_domain_pkru(0, 0xFFFF),
            Err(DirectIpcError::ReservedKernelKey)
        );
        assert_eq!(
            compute_domain_pkru(16, 0),
            Err(DirectIpcError::KeyOutOfRange)
        );
        assert_eq!(
            compute_domain_pkru(255, 0),
            Err(DirectIpcError::KeyOutOfRange)
        );
    }

    #[test]
    fn pkru_never_grants_write_to_key_zero_or_foreign_keys_even_with_all_ro_bits() {
        // Even if shared_ro_mask sets all 16 bits, ONLY owned key 7 is writable.
        let pkru = compute_domain_pkru(7, 0xFFFF).expect("valid key");
        assert!(!pkru_allows_write(pkru, KERNEL_SHARED_RO_KEY));
        assert!(pkru_allows_read(pkru, KERNEL_SHARED_RO_KEY));

        let mut writable_count = 0usize;
        for key in 0..16u8 {
            if pkru_allows_write(pkru, key) {
                writable_count += 1;
                assert_eq!(key, 7);
            }
        }
        assert_eq!(writable_count, 1);
    }

    #[test]
    fn duplicate_pku_key_across_domains_is_refused() {
        let mut router = PkuDirectSwitch::new();
        router.register_domain(10, 2, 1 << 0).unwrap();
        assert_eq!(
            router.register_domain(11, 2, 1 << 0),
            Err(DirectIpcError::DuplicatePkuKey)
        );
    }

    #[test]
    fn direct_call_and_reply_zero_cr3_zero_tlb_zero_runqueue() {
        let mut router = PkuDirectSwitch::new();
        let caller_pkru = router.register_domain(1, 2, 1 << 0).unwrap();
        let callee_pkru = router.register_domain(2, 4, (1 << 0) | (1 << 2)).unwrap();
        let cap = router.mint_cap(1, 2).unwrap();

        let req = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66];
        let outcome = router.direct_call(cap, req).unwrap();
        assert_eq!(outcome.switch.target_pd, 2);
        assert_eq!(outcome.switch.target_pkru, callee_pkru);
        assert_eq!(outcome.switch.payload, req);
        assert_eq!(outcome.switch.cr3_writes, 0);
        assert_eq!(outcome.switch.tlb_flushes, 0);
        assert_eq!(outcome.switch.runqueue_touches, 0);
        assert_eq!(router.pending_replies(), 1);

        let resp = [0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF];
        let reply = router.direct_reply(outcome.reply_token, resp).unwrap();
        assert_eq!(reply.target_pd, 1);
        assert_eq!(reply.target_pkru, caller_pkru);
        assert_eq!(reply.payload, resp);
        assert_eq!(reply.cr3_writes, 0);
        assert_eq!(reply.tlb_flushes, 0);
        assert_eq!(reply.runqueue_touches, 0);
        assert_eq!(router.pending_replies(), 0);
        assert_eq!(router.total_direct_calls(), 1);
        assert_eq!(router.total_direct_replies(), 1);
        assert_eq!(router.total_cr3_writes(), 0);
        assert_eq!(router.total_tlb_flushes(), 0);
        assert_eq!(router.total_runqueue_touches(), 0);
    }

    #[test]
    fn one_shot_reply_token_refuses_replay() {
        let mut router = PkuDirectSwitch::new();
        router.register_domain(1, 2, 1 << 0).unwrap();
        router.register_domain(2, 3, 1 << 0).unwrap();
        let cap = router.mint_cap(1, 2).unwrap();

        let outcome = router.direct_call(cap, [1, 2, 3, 4, 5, 6]).unwrap();
        let token = outcome.reply_token;

        // First reply succeeds.
        router.direct_reply(token, [0; 6]).unwrap();

        // Second reply with the exact same token must be refused as replay.
        assert_eq!(
            router.direct_reply(token, [0; 6]),
            Err(DirectIpcError::ReplyTokenReplayed)
        );
    }

    #[test]
    fn forged_reply_token_is_refused() {
        let mut router = PkuDirectSwitch::new();
        router.register_domain(1, 2, 1 << 0).unwrap();
        router.register_domain(2, 3, 1 << 0).unwrap();
        let cap = router.mint_cap(1, 2).unwrap();

        let outcome = router.direct_call(cap, [0; 6]).unwrap();
        let mut forged_nonce = outcome.reply_token;
        forged_nonce.nonce ^= 1;
        assert_eq!(
            router.direct_reply(forged_nonce, [0; 6]),
            Err(DirectIpcError::ForgedReplyToken)
        );

        let mut forged_pkru = outcome.reply_token;
        forged_pkru.caller_pkru = 0; // Attempt to grant RW to all keys!
        assert_eq!(
            router.direct_reply(forged_pkru, [0; 6]),
            Err(DirectIpcError::ForgedReplyToken)
        );

        let fabricated = ReplyToken {
            token_id: 9999,
            caller_pd: 1,
            callee_pd: 2,
            caller_pkru: outcome.reply_token.caller_pkru,
            caller_generation: 1,
            nonce: 0xDEAD_BEEF,
        };
        assert_eq!(
            router.direct_reply(fabricated, [0; 6]),
            Err(DirectIpcError::ForgedReplyToken)
        );
    }

    #[test]
    fn revoked_cap_and_restarted_domain_invalidate_calls_and_replies() {
        let mut router = PkuDirectSwitch::new();
        router.register_domain(1, 2, 1 << 0).unwrap();
        router.register_domain(2, 3, 1 << 0).unwrap();
        let cap1 = router.mint_cap(1, 2).unwrap();
        let cap2 = router.mint_cap(1, 2).unwrap();

        // Revoke cap1.
        router.revoke_cap(cap1.id).unwrap();
        assert_eq!(
            router.direct_call(cap1, [0; 6]),
            Err(DirectIpcError::CapRevoked)
        );

        // Start a call on cap2, then restart caller domain 1 before reply.
        let outcome = router.direct_call(cap2, [7; 6]).unwrap();
        router.restart_domain(1).unwrap();

        assert_eq!(
            router.direct_reply(outcome.reply_token, [0; 6]),
            Err(DirectIpcError::CallerGenerationStale)
        );
        assert_eq!(
            router.direct_call(cap2, [0; 6]),
            Err(DirectIpcError::CapGenerationMismatch)
        );
    }
}
