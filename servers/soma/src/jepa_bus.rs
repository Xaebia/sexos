// SPDX-License-Identifier: GPL-3.0-only
//! Native SexOS `JEPA-Bus` dispatcher, Hybrid-Loss blind-spot gate, and advisory publisher.
//!
//! Wires `crate::abi_layout` (exact `sex-soma-abi` mirror) (`TelepathyPacket`, `SurpriseEvent`, `AdvisoryPolicySlot`,
//! `CsrRegluGate`, `JepaDomain`, `VERIFY_*`, `AtomicPolicySlot`, `TelepathyRing`,
//! `SurpriseRing`) into `servers/soma` with zero duplicate crypto or wire structs,
//! zero heap allocations on the hot path, and `#![forbid(unsafe_code)]`.

use crate::abi_layout::{
    blake3_single_block, AdvisoryPolicySlot, AtomicPolicySlot, BurstClass, CsrRegluGate,
    DecodedTelepathy, DvfsPhase, GateFrame, JepaDomain, SurpriseEvent, SurpriseRing,
    TelepathyPacket, TelepathyRing, FAULT_ANCHOR, FAULT_CAPS, FAULT_SERVICE,
    VERIFY_AUDIO_ECHOGRAM, VERIFY_AUDIO_PHASE_PLV, VERIFY_COMPILER_OR_KANI, VERIFY_NONE,
    VERIFY_PKU_BOUNDS, VERIFY_SCHED_DEADLINE,
};

use crate::cluster::{AntiReplayWindow, REPLAY_WINDOW_BITS};
use crate::error::SomaDaemonError;
use crate::staging::{
    CompartmentSandbox, CAP_BASE_WEIGHTS_WRITE, CAP_IDENTITY_WRITE, CAP_NET,
    ISOLATED_STAGING_CAPS,
};
use crate::thermal::{AcpiPowerProfile, AcpiThermalTelemetry, NightlyThermalPolicy};

/// Maximum `domain_salt` length accepted by `crate::abi_layout::tag32_header12` (single BLAKE3 block).
pub const MAX_DOMAIN_SALT_LEN: usize = 52;

/// Number of [`JepaDomain`] variants (`0..=7`).
pub const DOMAIN_COUNT: usize = 8;

/// Default maximum forward epoch jump accepted relative to the active replay anchor
/// (either an explicit `expected_epoch` or the domain's highest accepted epoch).
pub const DEFAULT_MAX_EPOCH_JUMP: u64 = 1024;

/// Fixed domain-separation prefix for [`derive_domain_salt`].
/// `9 + 2 (domain u16 LE) + 1 (salt len u8) + MAX_DOMAIN_SALT_LEN (52) == 64` (single BLAKE3 block).
const DOMAIN_SALT_PREFIX: &[u8; 9] = b"SOMA-DOM\x01";

const ALL_DOMAINS: [JepaDomain; DOMAIN_COUNT] = [
    JepaDomain::Unknown,
    JepaDomain::OsKernel,
    JepaDomain::CodeAst,
    JepaDomain::AudioPms,
    JepaDomain::VoiceUrsula,
    JepaDomain::FaceGenny,
    JepaDomain::RayHouse,
    JepaDomain::ThermalDvfs,
];

/// Derive a 32-byte per-domain BLAKE3 salt from `master_salt` and `domain` with zero extra wire
/// bytes using [`crate::abi_layout::blake3_single_block`].
///
/// Cryptographically isolates domains (e.g. `VoiceUrsula (4)` vs `AudioPms (3)`) even for
/// unregistered services. Returns `None` if `master_salt` is empty or longer than
/// [`MAX_DOMAIN_SALT_LEN`].
pub fn derive_domain_salt(master_salt: &[u8], domain: JepaDomain) -> Option<[u8; 32]> {
    if master_salt.is_empty() || master_salt.len() > MAX_DOMAIN_SALT_LEN {
        return None;
    }
    let mut buf = [0u8; 64];
    let mut pos = 0;
    buf[pos..pos + DOMAIN_SALT_PREFIX.len()].copy_from_slice(DOMAIN_SALT_PREFIX);
    pos += DOMAIN_SALT_PREFIX.len();
    let dom_le = (domain as u16).to_le_bytes();
    buf[pos] = dom_le[0];
    buf[pos + 1] = dom_le[1];
    pos += 2;
    buf[pos] = master_salt.len() as u8;
    pos += 1;
    buf[pos..pos + master_salt.len()].copy_from_slice(master_salt);
    pos += master_salt.len();
    blake3_single_block(&buf[..pos])
}

/// Scale `surprise_q16 / energy_budget` into Q16.16 fixed-point using non-overflowing
/// `u64` math (`u32::MAX << 16` fits in 48 bits), saturating at `u32::MAX`.
/// Events with `energy_budget == 0` return `0` without dividing by zero.
#[inline]
const fn surprise_per_mj_q16(surprise_q16: u32, energy_budget: u32) -> u32 {
    if energy_budget == 0 {
        0
    } else {
        let scaled = ((surprise_q16 as u64) << 16) / (energy_budget as u64);
        if scaled > u32::MAX as u64 {
            u32::MAX
        } else {
            scaled as u32
        }
    }
}

/// Fail-closed default mandatory verifier flags per [`JepaDomain`].
///
/// # Trust Boundary
/// [`TelepathyPacket`]'s 4-byte BLAKE3-32 tag authenticates ONLY `telepathy[0..12]`
/// together with the per-domain derived salt; it does **not** cover outer [`SurpriseEvent`]
/// envelope fields (`epoch`, `tile_or_id`, `surprise_q16`, `energy_budget`, `confidence_q16`,
/// `verifier_flags`, `latent_hash`, `tail_reserved`). High-integrity domains therefore carry
/// non-zero mandatory verifier flags by default so zeroing `ev.verifier_flags` or
/// `ev.surprise_q16` cannot downgrade them to [`DispatchOutcome::FastCommit`].
#[inline]
pub const fn default_domain_mandatory_verifier(domain: JepaDomain) -> u16 {
    match domain {
        JepaDomain::OsKernel => VERIFY_PKU_BOUNDS | VERIFY_SCHED_DEADLINE,
        JepaDomain::CodeAst => VERIFY_COMPILER_OR_KANI,
        JepaDomain::AudioPms => VERIFY_AUDIO_ECHOGRAM,
        JepaDomain::VoiceUrsula => VERIFY_AUDIO_PHASE_PLV,
        JepaDomain::ThermalDvfs => VERIFY_SCHED_DEADLINE,
        JepaDomain::RayHouse | JepaDomain::FaceGenny | JepaDomain::Unknown => VERIFY_NONE,
    }
}

/// Forbidden staging capability mask derived from `crate::staging`
/// (`CAP_NET | CAP_IDENTITY_WRITE | CAP_BASE_WEIGHTS_WRITE`).
pub const STAGING_DENY_MASK: u8 =
    (CAP_NET | CAP_IDENTITY_WRITE | CAP_BASE_WEIGHTS_WRITE) as u8;

/// Strict fail-closed staging deny mask forbidding every bit outside
/// [`crate::staging::ISOLATED_STAGING_CAPS`].
pub const STRICT_ISOLATED_DENY_MASK: u8 = !(ISOLATED_STAGING_CAPS as u8);

/// Flag set in [`AdvisoryPolicySlot::flags`] when thermal safety forces throttling.
pub const ADVISORY_FLAG_THERMAL_THROTTLE: u32 = 1 << 0;

/// Mandatory verifier bits that always escalate at [`VerifierPriority::Critical`].
const CRITICAL_VERIFIER_BITS: u16 =
    VERIFY_COMPILER_OR_KANI | VERIFY_PKU_BOUNDS | VERIFY_SCHED_DEADLINE;

const _: () = assert!(ISOLATED_STAGING_CAPS <= u8::MAX as u32);
const _: () = assert!((STAGING_DENY_MASK & (ISOLATED_STAGING_CAPS as u8)) == 0);
const _: () = assert!((STRICT_ISOLATED_DENY_MASK & (ISOLATED_STAGING_CAPS as u8)) == 0);

/// Deterministic escalation priority emitted by [`DispatchOutcome::NeedsVerifier`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum VerifierPriority {
    Low = 0,
    Normal = 1,
    High = 2,
    Critical = 3,
}

/// Dispatch decision returned by [`JepaBusDispatcher::dispatch_event`] and
/// [`JepaBusDispatcher::dispatch_telepathy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DispatchOutcome {
    /// Authenticated, gate-accepted, zero mandatory verifier flags, and surprise within budget.
    FastCommit {
        domain: JepaDomain,
        route_port: u8,
        decoded: DecodedTelepathy,
        surprise_q16: u32,
        confidence_q16: u16,
    },
    /// Authenticated and gate-accepted, but MUST pass deterministic verification before commit.
    ///
    /// Enforces the Universal Hybrid-Loss Blind-Spot Law: no confidence or surprise value can
    /// bypass a non-zero verifier bitmask.
    NeedsVerifier {
        domain: JepaDomain,
        flags: u16,
        route_port: u8,
        priority: VerifierPriority,
        surprise_q16: u32,
        confidence_q16: u16,
    },
    /// Failed constant-time BLAKE3-32 authentication against the dispatcher's `domain_salt`.
    RejectedAuth { domain: JepaDomain },
    /// Failed [`CsrRegluGate`] ACL, service route, domain binding, anchor, or energy-budget check.
    RejectedGate { domain: JepaDomain, fault_bits: u8 },
}

/// Bounded, saturating per-domain dispatcher telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DomainStats {
    pub accepted: u64,
    pub rejected_auth: u64,
    pub rejected_gate: u64,
    pub fast_commits: u64,
    pub verifier_escalations: u64,
    pub max_surprise_q16: u32,
    /// Maximum Q16.16-scaled `((surprise_q16 << 16) / energy_budget)` watermark,
    /// saturated at `u32::MAX` (events with `energy_budget == 0` yield `0` without
    /// dividing by zero).
    pub max_surprise_per_mj_q16: u32,
}

/// Inputs for publishing a sealed [`AdvisoryPolicySlot`] into an [`AtomicPolicySlot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdvisoryHint {
    pub epoch: u64,
    pub core_hint: u16,
    pub max_staleness: u16,
    pub prefetch_lba: u64,
    pub prefetch_pages: u16,
    pub ray_spp_budget: u16,
    pub burst_class: BurstClass,
    pub confidence_q16: u16,
    pub flags: u32,
}

/// Zero-alloc `JEPA-Bus` dispatcher coupling BLAKE3-32 packet authentication,
/// [`CsrRegluGate`] capability routing, the Universal Hybrid-Loss Blind-Spot Law,
/// per-domain telemetry, and thermal-aware advisory publishing.
#[derive(Clone, Debug)]
pub struct JepaBusDispatcher {
    domain_salts: [[u8; 32]; DOMAIN_COUNT],
    deny_mask: u8,
    strict_deny_caps: bool,
    surprise_threshold_q16: u32,
    gate: CsrRegluGate,
    required_caps: [u8; 256],
    max_energy_budget: [u32; 256],
    service_domain: [u8; 256], // 0xFF = any valid domain, else JepaDomain discriminant
    domain_mandatory_verifier: [u16; DOMAIN_COUNT],
    replay_windows: [AntiReplayWindow; DOMAIN_COUNT],
    domain_max_epoch: [u64; DOMAIN_COUNT],
    expected_epoch: Option<u64>,
    max_epoch_jump: u64,
    stats: [DomainStats; DOMAIN_COUNT],
    max_epoch_seen: u64,
}

impl JepaBusDispatcher {
    /// Construct a closed-by-default dispatcher (all services disabled until registered).
    ///
    /// Rejects empty salts or salts longer than [`MAX_DOMAIN_SALT_LEN`] (52 bytes) so
    /// single-block BLAKE3-32 authentication never silently fails at dispatch time.
    /// Pre-derives per-domain 32-byte salts via [`derive_domain_salt`] so cross-domain
    /// packet replay fails authentication even on unregistered services.
    /// When `deny_mask != 0`, ambient denied bits present in `caller_caps` are rejected
    /// fail-closed (`strict_deny_caps = true`).
    pub fn new(
        domain_salt: &[u8],
        deny_mask: u8,
        surprise_threshold_q16: u32,
    ) -> Result<Self, SomaDaemonError> {
        let mut domain_salts = [[0u8; 32]; DOMAIN_COUNT];
        let mut i = 0;
        while i < DOMAIN_COUNT {
            let dom = ALL_DOMAINS[i];
            let Some(derived) = derive_domain_salt(domain_salt, dom) else {
                return Err(SomaDaemonError::CompartmentPolicyViolation(
                    alloc::format!(
                        "jepa-bus domain_salt length {} must be in 1..={MAX_DOMAIN_SALT_LEN}",
                        domain_salt.len()
                    ),
                ));
            };
            domain_salts[dom as usize] = derived;
            i += 1;
        }
        let mut domain_mandatory_verifier = [VERIFY_NONE; DOMAIN_COUNT];
        let mut d = 0;
        while d < DOMAIN_COUNT {
            let dom = ALL_DOMAINS[d];
            domain_mandatory_verifier[dom as usize] = default_domain_mandatory_verifier(dom);
            d += 1;
        }
        Ok(Self {
            domain_salts,
            deny_mask,
            strict_deny_caps: true,
            surprise_threshold_q16,
            gate: CsrRegluGate::new_closed(deny_mask),
            required_caps: [0u8; 256],
            max_energy_budget: [u32::MAX; 256],
            service_domain: [0xFFu8; 256],
            domain_mandatory_verifier,
            replay_windows: core::array::from_fn(|_| AntiReplayWindow::new()),
            domain_max_epoch: [0u64; DOMAIN_COUNT],
            expected_epoch: None,
            max_epoch_jump: DEFAULT_MAX_EPOCH_JUMP,
            stats: [DomainStats::default(); DOMAIN_COUNT],
            max_epoch_seen: 0,
        })
    }

    /// Construct a dispatcher locked to a verified isolated staging [`CompartmentSandbox`].
    ///
    /// Verifies `NO_NET`, `NO_IDENTITY_WRITE`, and `RO_BASE_WEIGHTS` invariants before
    /// computing `deny_mask` as the complement of the sandbox's permitted staging caps
    /// (always including [`STAGING_DENY_MASK`] and forbidding undefined high bits).
    pub fn new_isolated_staging(
        domain_salt: &[u8],
        surprise_threshold_q16: u32,
        sandbox: &CompartmentSandbox,
    ) -> Result<Self, SomaDaemonError> {
        sandbox.verify_invariants()?;
        let allowed = (sandbox.caps_mask & ISOLATED_STAGING_CAPS) as u8;
        let deny_mask = (!allowed) | STAGING_DENY_MASK;
        Self::new(domain_salt, deny_mask, surprise_threshold_q16)
    }

    /// Configure whether ambient bits intersecting `deny_mask` fail closed (`true`, default)
    /// or are silently masked down by [`CsrRegluGate::evaluate`] (`false`).
    #[inline]
    pub fn with_strict_deny_caps(mut self, strict: bool) -> Self {
        self.strict_deny_caps = strict;
        self
    }

    /// Configure an explicit expected epoch anchor and maximum forward epoch jump bound.
    ///
    /// Events strictly ahead of `expected_epoch.saturating_add(max_epoch_jump)` or older than
    /// `REPLAY_WINDOW_BITS` behind `expected_epoch` are rejected before updating replay state
    /// or `max_epoch_seen`.
    #[inline]
    pub fn with_epoch_window(mut self, expected_epoch: u64, max_epoch_jump: u64) -> Self {
        self.expected_epoch = Some(expected_epoch);
        self.max_epoch_jump = max_epoch_jump;
        self
    }

    /// Update the explicit expected epoch anchor without clearing per-domain replay bitmaps.
    #[inline]
    pub fn set_expected_epoch(&mut self, expected_epoch: u64) {
        self.expected_epoch = Some(expected_epoch);
    }

    /// Update the maximum forward epoch jump accepted relative to the active replay anchor.
    #[inline]
    pub fn set_max_epoch_jump(&mut self, max_epoch_jump: u64) {
        self.max_epoch_jump = max_epoch_jump;
    }

    /// Register or update a service route (`route_port == 0xFF` disables the service).
    #[inline]
    pub fn register_service(&mut self, service_id: u8, route_port: u8, required_caps: u8) {
        let idx = service_id as usize;
        self.gate.set_route(service_id, route_port);
        self.required_caps[idx] = required_caps;
        self.service_domain[idx] = 0xFF;
    }

    /// Register a service strictly pinned to one [`JepaDomain`].
    ///
    /// Prevents cross-domain routing (e.g., keeping `VoiceUrsula` strictly isolated from
    /// `AudioPms`). Mismatched domains trip `FAULT_ANCHOR` in [`CsrRegluGate`].
    #[inline]
    pub fn register_domain_service(
        &mut self,
        service_id: u8,
        domain: JepaDomain,
        route_port: u8,
        required_caps: u8,
    ) {
        let idx = service_id as usize;
        self.gate.set_route(service_id, route_port);
        self.required_caps[idx] = required_caps;
        self.service_domain[idx] = domain as u8;
    }

    /// Set the maximum allowed `energy_budget` for a service (`FAULT_PAYLOAD` if exceeded).
    #[inline]
    pub fn set_service_max_energy_budget(&mut self, service_id: u8, max_energy_budget: u32) {
        self.max_energy_budget[service_id as usize] = max_energy_budget;
    }

    /// Disable a previously registered service route.
    #[inline]
    pub fn disable_service(&mut self, service_id: u8) {
        self.gate.set_route(service_id, 0xFF);
    }

    /// Set mandatory blind-spot verifier flags OR'd onto every event targeting `domain`.
    #[inline]
    pub fn set_domain_mandatory_verifier(&mut self, domain: JepaDomain, flags: u16) {
        self.domain_mandatory_verifier[domain as usize] = flags;
    }

    /// Current hard-denied capability mask.
    #[inline]
    pub const fn deny_mask(&self) -> u8 {
        self.deny_mask
    }

    /// Current Q16.16 surprise escalation threshold.
    #[inline]
    pub const fn surprise_threshold_q16(&self) -> u32 {
        self.surprise_threshold_q16
    }

    /// Highest authenticated and gate-accepted epoch observed so far.
    #[inline]
    pub const fn max_epoch_seen(&self) -> u64 {
        self.max_epoch_seen
    }

    /// Bounded per-domain telemetry snapshot.
    #[inline]
    pub const fn domain_stats(&self, domain: JepaDomain) -> DomainStats {
        self.stats[domain as usize]
    }

    /// Aggregate telemetry across all [`DOMAIN_COUNT`] domains using saturating arithmetic.
    pub fn total_stats(&self) -> DomainStats {
        let mut out = DomainStats::default();
        let mut i = 0;
        while i < DOMAIN_COUNT {
            let s = self.stats[i];
            out.accepted = out.accepted.saturating_add(s.accepted);
            out.rejected_auth = out.rejected_auth.saturating_add(s.rejected_auth);
            out.rejected_gate = out.rejected_gate.saturating_add(s.rejected_gate);
            out.fast_commits = out.fast_commits.saturating_add(s.fast_commits);
            out.verifier_escalations = out
                .verifier_escalations
                .saturating_add(s.verifier_escalations);
            if s.max_surprise_q16 > out.max_surprise_q16 {
                out.max_surprise_q16 = s.max_surprise_q16;
            }
            if s.max_surprise_per_mj_q16 > out.max_surprise_per_mj_q16 {
                out.max_surprise_per_mj_q16 = s.max_surprise_per_mj_q16;
            }
            i += 1;
        }
        out
    }

    #[inline]
    fn salt_for(&self, domain: JepaDomain) -> &[u8; 32] {
        &self.domain_salts[domain as usize]
    }

    #[inline]
    fn classify_priority(&self, flags: u16, surprise_q16: u32, confidence_q16: u16) -> VerifierPriority {
        if (flags & CRITICAL_VERIFIER_BITS) != 0 {
            return VerifierPriority::Critical;
        }
        if surprise_q16 > self.surprise_threshold_q16
            && surprise_q16 >= self.surprise_threshold_q16.saturating_mul(2)
        {
            return VerifierPriority::Critical;
        }
        if flags != VERIFY_NONE {
            return VerifierPriority::High;
        }
        if confidence_q16 < u16::MAX / 2 {
            return VerifierPriority::High;
        }
        VerifierPriority::Normal
    }

    #[inline]
    fn route_authenticated(
        &mut self,
        domain: JepaDomain,
        decoded: DecodedTelepathy,
        epoch: u64,
        surprise_q16: u32,
        confidence_q16: u16,
        energy_budget: u32,
        verifier_flags: u16,
        hyp_anchor_mismatch: bool,
    ) -> DispatchOutcome {
        let domain_idx = domain as usize;
        let svc_idx = decoded.service_id as usize;
        let pinned_domain = self.service_domain[svc_idx];
        let domain_mismatch = pinned_domain != 0xFF && pinned_domain != (domain as u8);

        let verdict = self.gate.evaluate(&GateFrame {
            magic_ok: true,
            version_ok: true,
            service_id: decoded.service_id,
            caller_caps: decoded.caller_caps,
            required_caps: self.required_caps[svc_idx],
            payload_len: energy_budget,
            max_payload_len: self.max_energy_budget[svc_idx],
            anchor_mismatch: hyp_anchor_mismatch || domain_mismatch,
        });

        let ambient_denied = self.strict_deny_caps && (decoded.caller_caps & self.deny_mask) != 0;
        let fault_bits = if ambient_denied {
            verdict.fault_bits | FAULT_CAPS
        } else {
            verdict.fault_bits
        };

        if !verdict.accepted || ambient_denied {
            self.stats[domain_idx].rejected_gate =
                self.stats[domain_idx].rejected_gate.saturating_add(1);
            return DispatchOutcome::RejectedGate { domain, fault_bits };
        }

        // Enforce bounded monotonic epoch window + per-domain 64-bit sliding anti-replay
        // BEFORE mutating `max_epoch_seen` or telemetry so a tampered `u64::MAX` outer epoch
        // cannot poison the dispatcher and duplicate/stale epochs are rejected fail-closed.
        let anchor = self.expected_epoch.unwrap_or(self.domain_max_epoch[domain_idx]);
        let too_far_ahead = epoch > anchor.saturating_add(self.max_epoch_jump);
        let too_stale = match self.expected_epoch {
            Some(exp) => exp.saturating_sub(epoch) >= REPLAY_WINDOW_BITS,
            None => false,
        };
        if too_far_ahead || too_stale || self.replay_windows[domain_idx].accept(epoch).is_err() {
            self.stats[domain_idx].rejected_gate =
                self.stats[domain_idx].rejected_gate.saturating_add(1);
            return DispatchOutcome::RejectedGate {
                domain,
                fault_bits: FAULT_ANCHOR,
            };
        }

        // Only authenticated, gate-accepted, non-replayed, in-window events may advance
        // epoch and telemetry watermarks.
        if epoch > self.domain_max_epoch[domain_idx] {
            self.domain_max_epoch[domain_idx] = epoch;
        }
        if epoch > self.max_epoch_seen {
            self.max_epoch_seen = epoch;
        }
        let stats = &mut self.stats[domain_idx];
        stats.accepted = stats.accepted.saturating_add(1);
        if surprise_q16 > stats.max_surprise_q16 {
            stats.max_surprise_q16 = surprise_q16;
        }
        let per_mj = surprise_per_mj_q16(surprise_q16, energy_budget);
        if per_mj > stats.max_surprise_per_mj_q16 {
            stats.max_surprise_per_mj_q16 = per_mj;
        }

        // Universal Hybrid-Loss Blind-Spot Law:
        // mandatory verifier flags OR above-threshold surprise ALWAYS escalate to verification.
        let effective_flags = verifier_flags | self.domain_mandatory_verifier[domain_idx];
        let must_verify =
            effective_flags != VERIFY_NONE || surprise_q16 > self.surprise_threshold_q16;

        if must_verify {
            stats.verifier_escalations = stats.verifier_escalations.saturating_add(1);
            let priority = self.classify_priority(effective_flags, surprise_q16, confidence_q16);
            DispatchOutcome::NeedsVerifier {
                domain,
                flags: effective_flags,
                route_port: verdict.route_port,
                priority,
                surprise_q16,
                confidence_q16,
            }
        } else {
            stats.fast_commits = stats.fast_commits.saturating_add(1);
            DispatchOutcome::FastCommit {
                domain,
                route_port: verdict.route_port,
                decoded,
                surprise_q16,
                confidence_q16,
            }
        }
    }

    /// Authenticate, gate, and dispatch a 64-byte [`SurpriseEvent`].
    ///
    /// # Trust Boundary
    /// [`TelepathyPacket`]'s 4-byte BLAKE3-32 tag authenticates `telepathy[0..12] || domain_salt`
    /// only. It does **not** authenticate outer [`SurpriseEvent`] envelope fields (`epoch`,
    /// `tile_or_id`, `surprise_q16`, `energy_budget`, `confidence_q16`, `verifier_flags`,
    /// `latent_hash`, `tail_reserved`). Consequently:
    /// - `ev.hyp_fp16` is cross-checked against the authenticated `decoded.hyp_fp16`.
    /// - `ev.epoch` is bounded by `expected_epoch` / `max_epoch_jump` and checked against the
    ///   per-domain 64-bit [`AntiReplayWindow`].
    /// - `domain_mandatory_verifier` (fail-closed non-zero by default for `OsKernel`, `CodeAst`,
    ///   `AudioPms`, `VoiceUrsula`, and `ThermalDvfs`) is unconditionally OR'd onto `flags` so
    ///   tampering `ev.verifier_flags = 0` or `ev.surprise_q16 = 0` cannot downgrade those domains
    ///   to [`DispatchOutcome::FastCommit`].
    pub fn dispatch_event(&mut self, ev: &SurpriseEvent) -> DispatchOutcome {
        let Some(domain) = JepaDomain::from_u16(ev.domain) else {
            let s = &mut self.stats[JepaDomain::Unknown as usize];
            s.rejected_gate = s.rejected_gate.saturating_add(1);
            return DispatchOutcome::RejectedGate {
                domain: JepaDomain::Unknown,
                fault_bits: FAULT_SERVICE,
            };
        };

        let pkt = TelepathyPacket(ev.telepathy);
        let Some(decoded) = pkt.decode_verified(self.salt_for(domain)) else {
            let s = &mut self.stats[domain as usize];
            s.rejected_auth = s.rejected_auth.saturating_add(1);
            return DispatchOutcome::RejectedAuth { domain };
        };

        let hyp_anchor_mismatch = ev.hyp_fp16 != decoded.hyp_fp16;
        // Explicitly consult `ev.requires_verifier()` and unconditionally OR the domain's
        // mandatory verifier mask so zeroing `ev.verifier_flags` can never bypass verification.
        let flags = if ev.requires_verifier() {
            ev.verifier_flags
        } else {
            VERIFY_NONE
        } | self.domain_mandatory_verifier[domain as usize];

        self.route_authenticated(
            domain,
            decoded,
            ev.epoch,
            ev.surprise_q16,
            ev.confidence_q16,
            ev.energy_budget,
            flags,
            hyp_anchor_mismatch,
        )
    }

    /// Authenticate, gate, and dispatch a standalone 16-byte [`TelepathyPacket`].
    pub fn dispatch_telepathy(
        &mut self,
        pkt: TelepathyPacket,
        domain: JepaDomain,
        epoch: u64,
        surprise_q16: u32,
        confidence_q16: u16,
        energy_budget: u32,
        verifier_flags: u16,
    ) -> DispatchOutcome {
        let Some(decoded) = pkt.decode_verified(self.salt_for(domain)) else {
            let s = &mut self.stats[domain as usize];
            s.rejected_auth = s.rejected_auth.saturating_add(1);
            return DispatchOutcome::RejectedAuth { domain };
        };

        self.route_authenticated(
            domain,
            decoded,
            epoch,
            surprise_q16,
            confidence_q16,
            energy_budget,
            verifier_flags,
            false,
        )
    }

    /// Drain up to `max_items` events from a lock-free [`SurpriseRing`] with zero heap allocs.
    pub fn drain_surprise_ring<const N: usize, F>(
        &mut self,
        ring: &SurpriseRing<N>,
        max_items: usize,
        mut on_outcome: F,
    ) -> usize
    where
        F: FnMut(DispatchOutcome),
    {
        let mut count = 0usize;
        while count < max_items {
            let Some(ev) = ring.try_pop() else {
                break;
            };
            on_outcome(self.dispatch_event(&ev));
            count += 1;
        }
        count
    }

    /// Drain up to `max_items` packets from a lock-free [`TelepathyRing`] with zero heap allocs.
    ///
    /// Assigns sequential epochs starting at `epoch` (`epoch.saturating_add(index)`) so multi-packet
    /// drains advance monotonically through the per-domain anti-replay window.
    pub fn drain_telepathy_ring<const N: usize, F>(
        &mut self,
        ring: &TelepathyRing<N>,
        domain: JepaDomain,
        epoch: u64,
        required_verifier_flags: u16,
        max_items: usize,
        mut on_outcome: F,
    ) -> usize
    where
        F: FnMut(DispatchOutcome),
    {
        let mut count = 0usize;
        while count < max_items {
            let Some(pkt) = ring.try_pop() else {
                break;
            };
            let pkt_epoch = epoch.saturating_add(count as u64);
            on_outcome(self.dispatch_telepathy(
                pkt,
                domain,
                pkt_epoch,
                0,
                0,
                0,
                required_verifier_flags,
            ));
            count += 1;
        }
        count
    }

    /// Build, seal, and atomically publish a thermal-aware [`AdvisoryPolicySlot`] into `slot`.
    ///
    /// When `telemetry` reports sleep, critical thermal trip, temperature above
    /// `thermal_policy.thermal_ceiling_mc`, or insufficient thermal budget/headroom, forces
    /// `DvfsPhase::Idle`, clears `prefetch_pages` and `ray_spp_budget`, and sets
    /// [`ADVISORY_FLAG_THERMAL_THROTTLE`].
    pub fn publish_advisory(
        &self,
        slot: &AtomicPolicySlot,
        hint: AdvisoryHint,
        telemetry: &AcpiThermalTelemetry,
        thermal_policy: &NightlyThermalPolicy,
    ) -> AdvisoryPolicySlot {
        let thermal_throttled = thermal_throttle_active(telemetry, thermal_policy);
        let dvfs_phase = if thermal_throttled {
            DvfsPhase::Idle
        } else {
            dvfs_phase_from_thermal(telemetry, thermal_policy)
        };
        let (prefetch_pages, ray_spp_budget, flags) = if thermal_throttled {
            (0, 0, hint.flags | ADVISORY_FLAG_THERMAL_THROTTLE)
        } else {
            (hint.prefetch_pages, hint.ray_spp_budget, hint.flags)
        };

        let sealed = AdvisoryPolicySlot {
            epoch: hint.epoch,
            prefetch_lba: hint.prefetch_lba,
            core_hint: hint.core_hint,
            max_staleness: hint.max_staleness,
            prefetch_pages,
            ray_spp_budget,
            burst_class: hint.burst_class as u8,
            dvfs_phase: dvfs_phase as u8,
            confidence_q16: hint.confidence_q16,
            flags,
            checksum: 0,
            reserved: [0u8; 28],
        }
        .seal();

        slot.publish(&sealed);
        sealed
    }
}

#[inline]
fn thermal_throttle_active(
    telemetry: &AcpiThermalTelemetry,
    policy: &NightlyThermalPolicy,
) -> bool {
    let headroom_mw = telemetry
        .thermal_budget_mw
        .saturating_sub(telemetry.current_package_mw);
    telemetry.sleeping
        || telemetry.thermal_critical
        || telemetry.hottest_temp_mc > policy.thermal_ceiling_mc
        || telemetry.thermal_budget_mw < policy.min_thermal_budget_mw
        || headroom_mw < policy.min_headroom_mw
}

/// Map live `sexacpi` thermal/power/idle telemetry and [`NightlyThermalPolicy`] to a
/// [`DvfsPhase`] (`Idle` / `Decode` / `Prefill` / `Burst`) using overflow-safe integer math.
pub fn dvfs_phase_from_thermal(
    telemetry: &AcpiThermalTelemetry,
    policy: &NightlyThermalPolicy,
) -> DvfsPhase {
    if thermal_throttle_active(telemetry, policy) {
        return DvfsPhase::Idle;
    }

    let headroom_mw = telemetry
        .thermal_budget_mw
        .saturating_sub(telemetry.current_package_mw);

    if !telemetry.on_ac {
        let low_battery = matches!(telemetry.battery_percent, Some(pct) if pct <= 20);
        if telemetry.power_profile == AcpiPowerProfile::BatterySaver || low_battery {
            return DvfsPhase::Idle;
        }
        return if telemetry.user_active {
            DvfsPhase::Decode
        } else {
            DvfsPhase::Idle
        };
    }

    let margin_mc =
        (policy.thermal_ceiling_mc as i64).saturating_sub(telemetry.hottest_temp_mc as i64);

    if telemetry.user_active {
        if telemetry.power_profile == AcpiPowerProfile::Performance
            && margin_mc >= 10_000
            && headroom_mw >= policy.min_headroom_mw.saturating_mul(2)
        {
            DvfsPhase::Burst
        } else if telemetry.power_profile == AcpiPowerProfile::BatterySaver || margin_mc < 5_000 {
            DvfsPhase::Decode
        } else {
            DvfsPhase::Prefill
        }
    } else if telemetry.idle_ms >= policy.min_idle_ms
        && telemetry.power_profile != AcpiPowerProfile::BatterySaver
    {
        DvfsPhase::Decode
    } else {
        DvfsPhase::Idle
    }
}
