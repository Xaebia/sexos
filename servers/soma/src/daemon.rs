// SPDX-License-Identifier: GPL-3.0-only
//! Core `SomaDaemon` coordinator tying together PKU `.craft` epochs,
//! `SXP9` IPC dispatch, the isolated Verifier Staging Compartment,
//! 2-node `X9MS` cluster sync, the `sexacpi` thermal-aware nightly loop,
//! `HolographicEngramBank`, `SpectralCraftBank`, `ContinuumMemorySystem`,
//! `JepaBusDispatcher`, `HomeostasisGuard`, `AtomicPolicySlot`,
//! `Stratum0Jepa`, `HandbookStore`, `DiagonalCurvature`, and `CertificateChain`.

use alloc::collections::BTreeSet;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use sex_soma_abi::{AtomicPolicySlot, BurstClass, SurpriseEvent};

use crate::cluster::{
    ClusterNode, ClusterSyncEngine, CraftSyncMessage, X9PacketKind, X9MS_FLAG_ACK_REQUIRED,
};
use crate::continuum_memory::ContinuumMemorySystem;
use crate::crypto::{blake3_hash, hash_uris_equal, DIGEST_LEN};
use crate::curvature::DiagonalCurvature;
use crate::engram::{block_for_cue, HolographicEngramBank, DEFAULT_CONTRASTIVE_ALPHA};
use crate::error::SomaDaemonError;
use crate::handbook::{HandbookEntry, HandbookStore, WoodshopRoute, WoodshopRouter};
use crate::homeostasis::{HomeostasisAction, HomeostasisGuard, HomeostasisPolicy};
use crate::jepa_bus::{
    AdvisoryHint, DispatchOutcome, JepaBusDispatcher, MAX_DOMAIN_SALT_LEN, STAGING_DENY_MASK,
};
use crate::pku::{
    BaseModelSlot, EpochTable, HostProfile, TUF_A14_UNIFIED_MEMORY_BYTES, X17_RTX3070_VRAM_BYTES,
};
use crate::proof_certificate::CertificateChain;
use crate::spectral_craft::{sqrt_f32, SkillCode, SpectralCraftBank, SKILL_CODE_BYTES, SKILL_M};
use crate::staging::{
    AttestationLevel, CompartmentPolicy, CompartmentSandbox, SomaReceipt, StagingCompartment,
    CAP_BASE_WEIGHTS_WRITE, CAP_IDENTITY_WRITE, CAP_NET,
};
use crate::stratum0_jepa::{Stratum0Jepa, D_A, D_Z};
use crate::sxp9::{
    ClusterSyncAction, Sxp9ErrorCode, Sxp9Op, Sxp9Request, Sxp9Response,
};
use crate::thermal::{
    AcpiPowerProfile, AcpiThermalTelemetry, NightlyLoop, NightlyState, NightlyThermalPolicy,
    NightlyTickOutcome,
};

/// Default Q16.16 surprise escalation threshold matching `HomeostasisPolicy::default()` (`1.0`).
const DEFAULT_JEPA_SURPRISE_THRESHOLD_Q16: u32 = 65_536;
/// Shift placing 16-bit verifier flags inside `AdvisoryPolicySlot::flags` above bit 0
/// (`ADVISORY_FLAG_THERMAL_THROTTLE`) and below bits 24..26 (homeostasis flags).
const ADVISORY_VERIFIER_FLAGS_SHIFT: u32 = 8;

/// Output formatting mode for inference responses.
///
/// `Diagnostic` (default for `Sxp9Request::Infer` and `handle_spindle_frame`) preserves
/// `[woodshop:...]` provenance banners expected by diagnostic/E2E assertions.
/// `RawText` emits wrapper-free verbatim facts suitable for editor buffers and UI summaries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InferOutputFormat {
    #[default]
    Diagnostic,
    RawText,
}

/// Typed inference outcome returned by [`SomaDaemon::handle_infer_routed`].
pub(crate) struct RoutedInferResult {
    pub(crate) response: Sxp9Response,
    pub(crate) spine_tokens_generated: Option<u32>,
}

/// Configuration used to initialize a [`SomaDaemon`] instance.
#[derive(Clone, Debug)]
pub struct SomaDaemonConfig {
    pub local_node: ClusterNode,
    pub session_id: u64,
    pub cluster_secret: Vec<u8>,
    pub cap_id: u32,
    pub compartment_policy: CompartmentPolicy,
    pub nightly_policy: NightlyThermalPolicy,
}

impl SomaDaemonConfig {
    /// Returns the hardware [`HostProfile`] corresponding to `local_node`.
    pub const fn host_profile(&self) -> HostProfile {
        match self.local_node {
            ClusterNode::AmdTufA14 => HostProfile::AmdTufA14Unified32G,
            ClusterNode::AlienwareX17 => HostProfile::AlienwareX17Discrete {
                vram_bytes: X17_RTX3070_VRAM_BYTES,
            },
        }
    }

    /// Free memory reported in `X9MS` cluster announcements (MiB).
    pub const fn advertised_memory_mib(&self) -> u32 {
        match self.local_node {
            ClusterNode::AmdTufA14 => (TUF_A14_UNIFIED_MEMORY_BYTES / (1024 * 1024)) as u32,
            ClusterNode::AlienwareX17 => (X17_RTX3070_VRAM_BYTES / (1024 * 1024)) as u32,
        }
    }
}

/// Native SexOS SOMA daemon state machine (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`).
pub struct SomaDaemon {
    config: SomaDaemonConfig,
    epoch_table: EpochTable,
    staging: StagingCompartment,
    cluster: ClusterSyncEngine,
    nightly: NightlyLoop,
    engram: HolographicEngramBank,
    craft_bank: SpectralCraftBank,
    continuum: ContinuumMemorySystem,
    jepa_bus: JepaBusDispatcher,
    jepa: Stratum0Jepa,
    handbook: HandbookStore,
    curvature: DiagonalCurvature,
    cert_chain: CertificateChain,
    homeostasis: HomeostasisGuard,
    policy_slot: AtomicPolicySlot,
    last_telemetry: AcpiThermalTelemetry,
    pending_spindle_crafts: Vec<String>,
    infer_count: u64,
    ipc_requests_handled: u64,
}

impl SomaDaemon {
    /// Boots a new [`SomaDaemon`] with a hardware-sealed RO base model at epoch 0.
    pub fn boot(
        config: SomaDaemonConfig,
        base_model: BaseModelSlot,
        boot_timestamp_ms: u64,
    ) -> Result<Self, SomaDaemonError> {
        let profile = config.host_profile();
        let epoch_table = EpochTable::new_genesis(profile, base_model, boot_timestamp_ms)?;
        let staging = StagingCompartment::new(config.compartment_policy);
        let cluster = ClusterSyncEngine::new(
            config.local_node,
            config.session_id,
            &config.cluster_secret,
            config.cap_id,
        );
        let nightly = NightlyLoop::new(config.nightly_policy);
        let engram = HolographicEngramBank::new();
        let craft_bank = default_spectral_craft_bank()?;
        let continuum = ContinuumMemorySystem::new(SKILL_M);
        let derived_salt;
        let master_salt: &[u8] = if !config.cluster_secret.is_empty()
            && config.cluster_secret.len() <= MAX_DOMAIN_SALT_LEN
        {
            &config.cluster_secret
        } else {
            derived_salt = blake3_hash(&config.cluster_secret);
            &derived_salt
        };
        let jepa_bus = JepaBusDispatcher::new(
            master_salt,
            STAGING_DENY_MASK,
            DEFAULT_JEPA_SURPRISE_THRESHOLD_Q16,
        )?;
        let jepa = Stratum0Jepa::new();
        let handbook = HandbookStore::new();
        let curvature = DiagonalCurvature::new(D_Z);
        let cert_chain = CertificateChain::new();
        let homeostasis = HomeostasisGuard::new(HomeostasisPolicy::default());
        let policy_slot = AtomicPolicySlot::new();
        let last_telemetry = AcpiThermalTelemetry {
            on_ac: true,
            battery_percent: Some(100),
            user_active: false,
            idle_ms: 0,
            hottest_temp_mc: 55_000,
            thermal_critical: false,
            sleeping: false,
            power_profile: AcpiPowerProfile::Balanced,
            thermal_budget_mw: AcpiPowerProfile::Balanced.default_budget_mw(),
            current_package_mw: 10_000,
        };
        Ok(Self {
            config,
            epoch_table,
            staging,
            cluster,
            nightly,
            engram,
            craft_bank,
            continuum,
            jepa_bus,
            jepa,
            handbook,
            curvature,
            cert_chain,
            homeostasis,
            policy_slot,
            last_telemetry,
            pending_spindle_crafts: Vec::new(),
            infer_count: 0,
            ipc_requests_handled: 0,
        })
    }

    pub fn config(&self) -> &SomaDaemonConfig {
        &self.config
    }

    pub fn epoch_table(&self) -> &EpochTable {
        &self.epoch_table
    }

    pub fn epoch_table_mut(&mut self) -> &mut EpochTable {
        &mut self.epoch_table
    }

    pub fn staging(&self) -> &StagingCompartment {
        &self.staging
    }

    pub fn staging_mut(&mut self) -> &mut StagingCompartment {
        &mut self.staging
    }

    pub fn cluster(&self) -> &ClusterSyncEngine {
        &self.cluster
    }

    pub fn cluster_mut(&mut self) -> &mut ClusterSyncEngine {
        &mut self.cluster
    }

    pub fn nightly(&self) -> &NightlyLoop {
        &self.nightly
    }

    pub fn nightly_mut(&mut self) -> &mut NightlyLoop {
        &mut self.nightly
    }

    pub fn engram(&self) -> &HolographicEngramBank {
        &self.engram
    }

    pub fn engram_mut(&mut self) -> &mut HolographicEngramBank {
        &mut self.engram
    }

    pub fn craft_bank(&self) -> &SpectralCraftBank {
        &self.craft_bank
    }

    pub fn craft_bank_mut(&mut self) -> &mut SpectralCraftBank {
        &mut self.craft_bank
    }

    pub fn continuum(&self) -> &ContinuumMemorySystem {
        &self.continuum
    }

    pub fn continuum_mut(&mut self) -> &mut ContinuumMemorySystem {
        &mut self.continuum
    }

    pub fn jepa_bus(&self) -> &JepaBusDispatcher {
        &self.jepa_bus
    }

    pub fn jepa_bus_mut(&mut self) -> &mut JepaBusDispatcher {
        &mut self.jepa_bus
    }

    pub fn jepa(&self) -> &Stratum0Jepa {
        &self.jepa
    }

    pub fn jepa_mut(&mut self) -> &mut Stratum0Jepa {
        &mut self.jepa
    }

    pub fn handbook(&self) -> &HandbookStore {
        &self.handbook
    }

    pub fn handbook_mut(&mut self) -> &mut HandbookStore {
        &mut self.handbook
    }

    pub fn curvature(&self) -> &DiagonalCurvature {
        &self.curvature
    }

    pub fn cert_chain(&self) -> &CertificateChain {
        &self.cert_chain
    }

    pub(crate) fn last_telemetry(&self) -> AcpiThermalTelemetry {
        self.last_telemetry
    }

    pub(crate) fn record_ipc_request(&mut self) {
        self.ipc_requests_handled += 1;
    }

    pub(crate) fn observe_curvature_grad(&mut self, grad: &[f32]) -> Result<(), SomaDaemonError> {
        self.curvature.observe_grad(grad)
    }

    pub(crate) fn seal_sleep_certificate(
        &mut self,
        epoch: u64,
        domain: u8,
        artifact_hash: [u8; DIGEST_LEN],
        verifier_flags: u32,
        homeostasis_action: HomeostasisAction,
        score_q16: i32,
    ) -> Result<[u8; DIGEST_LEN], SomaDaemonError> {
        let cert = self.cert_chain.seal_and_append(
            epoch,
            domain,
            artifact_hash,
            verifier_flags,
            homeostasis_action,
            score_q16,
        )?;
        Ok(cert.cert_hash)
    }

    pub(crate) fn latest_staged_craft_id(&mut self) -> Option<String> {
        self.pending_spindle_crafts
            .retain(|id| self.staging.get(id).is_some());
        self.pending_spindle_crafts.last().cloned()
    }

    pub(crate) fn promote_staged_for_spindle(
        &mut self,
        craft_id: &str,
        target_epoch_id: u64,
        timestamp_ms: u64,
    ) -> Result<String, SomaDaemonError> {
        let profile = self.config.host_profile();
        let craft_slot = self.staging.take_verified_for_flip(
            craft_id,
            self.epoch_table.base_model(),
            None,
            profile,
        )?;
        let receipt_hash_uri = craft_slot.receipt_hash_uri.clone();
        self.epoch_table.flip_craft_atomic(
            craft_slot,
            format!("spindle:flip:{target_epoch_id}"),
            timestamp_ms,
            0,
            true,
        )?;
        self.pending_spindle_crafts.retain(|id| id != craft_id);
        self.homeostasis.decay_on_verified_pass(0.5);
        Ok(receipt_hash_uri)
    }

    pub fn homeostasis(&self) -> &HomeostasisGuard {
        &self.homeostasis
    }

    pub fn homeostasis_mut(&mut self) -> &mut HomeostasisGuard {
        &mut self.homeostasis
    }

    pub fn policy_slot(&self) -> &AtomicPolicySlot {
        &self.policy_slot
    }

    pub fn infer_count(&self) -> u64 {
        self.infer_count
    }

    pub fn ipc_requests_handled(&self) -> u64 {
        self.ipc_requests_handled
    }

    /// Advances the thermal-aware nightly Fnords/EGM loop by one bounded micro-step
    /// using fresh `sexacpi` telemetry.
    pub fn tick_nightly(&mut self, telemetry: &AcpiThermalTelemetry) -> NightlyTickOutcome {
        self.last_telemetry = *telemetry;
        self.nightly.tick(telemetry)
    }

    /// Notifies the daemon of foreground user activity (keyboard/mouse/UI/IPC),
    /// immediately yielding any running nightly Fnords/EGM job.
    pub fn notify_user_activity(&mut self) -> bool {
        self.nightly.notify_user_activity()
    }

    /// Runs an isolated verifier evaluation inside the staging compartment against the
    /// RO-sealed active base model, producing and attaching a `soma.receipt/0.1`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_isolated_verifier(
        &mut self,
        craft_id: &str,
        suite_id: &str,
        verifier_id: &str,
        attestation_level: AttestationLevel,
        primary_metric: &str,
        baseline_metrics: alloc::collections::BTreeMap<String, f64>,
        candidate_metrics: alloc::collections::BTreeMap<String, f64>,
        issued_at: &str,
    ) -> Result<SomaReceipt, SomaDaemonError> {
        self.staging.run_isolated_verifier(
            craft_id,
            self.epoch_table.base_model(),
            suite_id,
            verifier_id,
            attestation_level,
            primary_metric,
            baseline_metrics,
            candidate_metrics,
            issued_at,
        )
    }

    /// Attaches an externally verified `soma.receipt/0.1` to a staged `.craft` candidate.
    pub fn attach_staging_receipt(
        &mut self,
        craft_id: &str,
        receipt: SomaReceipt,
    ) -> Result<(), SomaDaemonError> {
        self.staging
            .attach_receipt(craft_id, self.epoch_table.base_model(), receipt)
    }

    /// Decodes a raw `SXP9` IPC frame, dispatches it, and returns the encoded `SXP9` reply frame.
    pub fn handle_sxp9_frame(&mut self, raw_frame: &[u8]) -> Vec<u8> {
        match Sxp9Request::decode_frame(raw_frame) {
            Ok(req) => self.handle_sxp9(req).encode_frame(),
            Err(err) => Sxp9Response::Error {
                request_id: 0,
                op: Sxp9Op::EpochStatus,
                code: Sxp9ErrorCode::from_daemon_error(&err),
                message: format!("{err}"),
            }
            .encode_frame(),
        }
    }

    /// Dispatches a typed [`Sxp9Request`] and returns a typed [`Sxp9Response`].
    pub fn handle_sxp9(&mut self, req: Sxp9Request) -> Sxp9Response {
        self.ipc_requests_handled += 1;
        let op = req.op();
        let request_id = req.request_id();
        match self.dispatch_inner(req) {
            Ok(resp) => resp,
            Err(err) => Sxp9Response::Error {
                request_id,
                op,
                code: Sxp9ErrorCode::from_daemon_error(&err),
                message: format!("{err}"),
            },
        }
    }

    fn dispatch_inner(&mut self, req: Sxp9Request) -> Result<Sxp9Response, SomaDaemonError> {
        match req {
            Sxp9Request::Infer {
                request_id,
                prompt,
                max_tokens,
                latency_budget_us,
                prefer_draft_offload,
            } => self.handle_infer(
                request_id,
                &prompt,
                max_tokens,
                latency_budget_us,
                prefer_draft_offload,
            ),
            Sxp9Request::EpochStatus { request_id } => self.handle_epoch_status(request_id),
            Sxp9Request::StageCraft {
                request_id,
                craft_id,
                version,
                hash_uri,
                exclusive_group,
                delta_bytes,
                request_net,
                request_identity_write,
                request_writable_base,
            } => self.handle_stage_craft(
                request_id,
                craft_id,
                version,
                hash_uri,
                exclusive_group,
                delta_bytes,
                request_net,
                request_identity_write,
                request_writable_base,
            ),
            Sxp9Request::VerifyAndFlip {
                request_id,
                craft_id,
                expected_hash_uri,
                receipt_json,
                reason,
                flip_latency_ns,
                timestamp_ms,
                replace_same_id,
            } => self.handle_verify_and_flip(
                request_id,
                &craft_id,
                &expected_hash_uri,
                receipt_json.as_deref(),
                reason,
                flip_latency_ns,
                timestamp_ms,
                replace_same_id,
            ),
            Sxp9Request::Rollback {
                request_id,
                target_epoch_id,
                reason,
                flip_latency_ns,
                timestamp_ms,
            } => self.handle_rollback(
                request_id,
                target_epoch_id,
                reason,
                flip_latency_ns,
                timestamp_ms,
            ),
            Sxp9Request::ClusterSync { request_id, action } => {
                self.handle_cluster_sync(request_id, action)
            }
            Sxp9Request::EngramInsert {
                request_id,
                payload,
            } => self.handle_engram_insert(request_id, &payload),
            Sxp9Request::EngramQuery {
                request_id,
                payload,
            } => self.handle_engram_query(request_id, &payload),
            Sxp9Request::CraftCompose {
                request_id,
                craft_name,
                skill_code,
                surprise_q16,
            } => self.handle_craft_compose(request_id, &craft_name, &skill_code, surprise_q16),
            Sxp9Request::JepaDispatch {
                request_id,
                event_bytes,
            } => self.handle_jepa_dispatch(request_id, &event_bytes),
        }
    }

    fn handle_infer(
        &mut self,
        request_id: u64,
        prompt: &str,
        max_tokens: u16,
        latency_budget_us: u32,
        prefer_draft_offload: bool,
    ) -> Result<Sxp9Response, SomaDaemonError> {
        self.handle_infer_routed(
            request_id,
            prompt,
            None,
            max_tokens,
            latency_budget_us,
            prefer_draft_offload,
            InferOutputFormat::Diagnostic,
        )
        .map(|res| res.response)
    }

    pub(crate) fn handle_infer_routed(
        &mut self,
        request_id: u64,
        prompt: &str,
        preferred_craft: Option<&str>,
        max_tokens: u16,
        latency_budget_us: u32,
        prefer_draft_offload: bool,
        format: InferOutputFormat,
    ) -> Result<RoutedInferResult, SomaDaemonError> {
        if prompt.is_empty() || max_tokens == 0 {
            return Err(SomaDaemonError::Sxp9ProtocolError(String::from(
                "Infer requires non-empty prompt and max_tokens > 0",
            )));
        }

        // Foreground inference represents user activity: immediately yield any nightly job.
        self.nightly.notify_user_activity();

        // Enforce RO PKU seal on base model & every active .craft region before reading weights.
        let base_bytes = self.epoch_table.base_model().read_weights_ro()?;
        let base_len = base_bytes.len();
        let model_id = self.epoch_table.base_model().model_id.clone();
        let mut active_craft_ids = Vec::with_capacity(self.epoch_table.active_crafts().len());
        for craft in self.epoch_table.active_crafts() {
            craft.region.assert_sealed_ro()?;
            active_craft_ids.push(craft.craft_id.clone());
        }

        let peer_x17_online = self
            .cluster
            .peer_state()
            .is_some_and(|p| p.online && p.node == ClusterNode::AlienwareX17);
        let executed_on = if prefer_draft_offload && peer_x17_online {
            ClusterNode::AlienwareX17
        } else {
            self.config.local_node
        };
        let zero_copy_gpu = executed_on == ClusterNode::AmdTufA14
            && self.config.host_profile().is_unified_zero_copy();

        let (z_t, a_t, x_skill) = encode_prompt_features(prompt);
        let z_hat = self.jepa.predict(&z_t, &a_t);
        let jepa_delta_l2 = l2_norm_diff(&z_hat, &z_t);
        let jepa_hat_l2 = l2_norm(&z_hat);

        // Route via WoodshopRouter (`proof_a` Woodshop Split).
        let matched_skill = preferred_craft
            .filter(|name| self.craft_bank.get(name).is_some())
            .or_else(|| {
                self.craft_bank
                    .skill_names()
                    .into_iter()
                    .find(|name| prompt.contains(name))
            })
            .map(String::from);
        let has_craft_match = matched_skill.is_some();

        let (initial_route, handbook_entry) =
            resolve_handbook_route(&self.handbook, prompt, has_craft_match);
        let route = if initial_route == WoodshopRoute::FallbackSpine
            && self.engram.entry(prompt.trim()).is_some()
        {
            WoodshopRoute::HolographicEngram
        } else {
            initial_route
        };

        let epoch_id = self.epoch_table.active_epoch_id();
        let output = match route {
            WoodshopRoute::HandbookExact => match handbook_entry {
                Some(entry) => {
                    if !entry.verify() {
                        return Err(SomaDaemonError::InvalidHashUri(format!(
                            "handbook entry '{}' failed constant-time BLAKE3 verification",
                            entry.key
                        )));
                    }
                    if format == InferOutputFormat::RawText {
                        entry.verbatim.clone()
                    } else {
                        format!(
                            "[woodshop:handbook] {} | model={} | key={} | verified=blake3",
                            entry.verbatim, model_id, entry.key
                        )
                    }
                }
                None => {
                    if format == InferOutputFormat::RawText {
                        String::from("[abstain] unverified technical fact")
                    } else {
                        format!(
                            "[woodshop:handbook] miss (abstain: unverified technical fact) | model={} | node={} | epoch={} | base_bytes={} | jepa_delta_l2={:.4}",
                            model_id,
                            executed_on.as_str(),
                            epoch_id,
                            base_len,
                            jepa_delta_l2
                        )
                    }
                }
            },
            WoodshopRoute::HolographicEngram => {
                if self.engram.is_empty() {
                    if format == InferOutputFormat::RawText {
                        String::from("[abstain] no matching engram")
                    } else {
                        format!(
                            "[woodshop:engram] empty | model={} | epoch={} | jepa_delta_l2={:.4}",
                            model_id, epoch_id, jepa_delta_l2
                        )
                    }
                } else {
                    let cue = select_engram_cue(&self.engram, prompt);
                    let mut seen = BTreeSet::new();
                    let mut candidates = Vec::with_capacity(self.engram.len() * 2);
                    for entry in self.engram.entries() {
                        let v = entry.value.as_str();
                        if seen.insert(v) {
                            candidates.push(v);
                        }
                        if let Some(ref trap) = entry.rejected_trap {
                            let t = trap.as_str();
                            if seen.insert(t) {
                                candidates.push(t);
                            }
                        }
                    }
                    match self.engram.recall(cue, &candidates) {
                        Some((recalled, score)) => {
                            if format == InferOutputFormat::RawText {
                                String::from(recalled)
                            } else {
                                format!(
                                    "[woodshop:engram] {} | score={:.4} | cue={} | model={} | epoch={} | entries={}",
                                    recalled,
                                    score,
                                    cue,
                                    model_id,
                                    epoch_id,
                                    self.engram.len()
                                )
                            }
                        }
                        None => {
                            if format == InferOutputFormat::RawText {
                                String::from("[abstain] no matching engram")
                            } else {
                                format!(
                                    "[woodshop:engram] miss | cue={} | model={} | epoch={} | entries={}",
                                    cue,
                                    model_id,
                                    epoch_id,
                                    self.engram.len()
                                )
                            }
                        }
                    }
                }
            }
            WoodshopRoute::SpectralCraft => {
                let craft_vec = if let Some(ref skill_name) = matched_skill {
                    self.craft_bank.forward_skill(skill_name, &x_skill)?
                } else if !self.craft_bank.is_empty() {
                    let names: Vec<&str> = self
                        .craft_bank
                        .skill_names()
                        .into_iter()
                        .take(8)
                        .collect();
                    self.craft_bank.compose_delta(&names, &x_skill)?
                } else {
                    let projected = self.craft_bank.project_atoms(&x_skill)?;
                    projected.into_iter().flatten().collect()
                };
                let craft_l2 = l2_norm(&craft_vec);
                let skill_label = matched_skill.as_deref().unwrap_or("basis");
                if format == InferOutputFormat::RawText {
                    format!(
                        "skill={} craft_l2={:.4} jepa_delta_l2={:.4}",
                        skill_label, craft_l2, jepa_delta_l2
                    )
                } else {
                    format!(
                        "[woodshop:craft+jepa] model={} | node={} | epoch={} | skill={} | crafts={} | skills={} | craft_l2={:.4} | jepa_delta_l2={:.4} | jepa_hat_l2={:.4} | jepa_steps={}",
                        model_id,
                        executed_on.as_str(),
                        epoch_id,
                        skill_label,
                        active_craft_ids.len(),
                        self.craft_bank.len(),
                        craft_l2,
                        jepa_delta_l2,
                        jepa_hat_l2,
                        self.jepa.steps()
                    )
                }
            }
            WoodshopRoute::FallbackSpine => {
                let crafts_meta = if active_craft_ids.is_empty() {
                    String::from("none")
                } else {
                    active_craft_ids.join(",")
                };
                if format == InferOutputFormat::RawText {
                    format!(
                        "model={} epoch={} jepa_delta_l2={:.4}",
                        model_id, epoch_id, jepa_delta_l2
                    )
                } else {
                    format!(
                        "[woodshop:spine+jepa] model={} | node={} | epoch={} | base_bytes={} | crafts=[{}] | jepa_delta_l2={:.4} | jepa_hat_l2={:.4} | collapse_risk_q16={} | jepa_steps={}",
                        model_id,
                        executed_on.as_str(),
                        epoch_id,
                        base_len,
                        crafts_meta,
                        jepa_delta_l2,
                        jepa_hat_l2,
                        self.jepa.collapse_risk_q16(),
                        self.jepa.steps()
                    )
                }
            }
        };

        self.infer_count += 1;
        let latency_us = latency_budget_us.min(if zero_copy_gpu { 450 } else { 900 });

        Ok(RoutedInferResult {
            response: Sxp9Response::InferOk {
                request_id,
                epoch_id,
                executed_on,
                zero_copy_gpu,
                active_craft_ids,
                output,
                latency_us,
            },
            spine_tokens_generated: None,
        })
    }

    fn handle_epoch_status(&self, request_id: u64) -> Result<Sxp9Response, SomaDaemonError> {
        let active_crafts = self
            .epoch_table
            .active_crafts()
            .iter()
            .map(|c| (c.craft_id.clone(), c.version.clone(), c.hash_uri.clone()))
            .collect();
        Ok(Sxp9Response::EpochStatusOk {
            request_id,
            epoch_id: self.epoch_table.active_epoch_id(),
            generation: self.epoch_table.active_generation() as u64,
            base_model_id: self.epoch_table.base_model().model_id.clone(),
            base_hash_uri: self.epoch_table.base_model().hash_uri.clone(),
            base_pku_key: self.epoch_table.base_model().region.pku_key,
            active_crafts,
            staged_count: self.staging.staged_count() as u32,
            total_cpu_gpu_copies: self.epoch_table.total_cpu_gpu_copies(),
            nightly_running: matches!(self.nightly.state(), NightlyState::Running(_)),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_stage_craft(
        &mut self,
        request_id: u64,
        craft_id: String,
        version: String,
        hash_uri: String,
        exclusive_group: Option<String>,
        delta_bytes: Vec<u8>,
        request_net: bool,
        request_identity_write: bool,
        request_writable_base: bool,
    ) -> Result<Sxp9Response, SomaDaemonError> {
        let base_pku = self.epoch_table.base_model().region.pku_key;
        let (staging_va, staging_pku) = self.epoch_table.alloc_craft_slot_layout(delta_bytes.len());
        let mut sandbox = CompartmentSandbox::isolated(base_pku, staging_pku)?;
        if request_net {
            sandbox.no_net = false;
            sandbox.caps_mask |= CAP_NET;
        }
        if request_identity_write {
            sandbox.no_identity_write = false;
            sandbox.caps_mask |= CAP_IDENTITY_WRITE;
        }
        if request_writable_base {
            sandbox.ro_base_weights = false;
            sandbox.caps_mask |= CAP_BASE_WEIGHTS_WRITE;
        }

        let profile = self.config.host_profile();
        let staged = self.staging.stage_candidate(
            self.epoch_table.base_model(),
            craft_id,
            version,
            &hash_uri,
            exclusive_group,
            delta_bytes,
            staging_va,
            staging_pku,
            profile,
            sandbox,
        )?;
        let staged_craft_id = staged.craft_id.clone();
        let staged_hash_uri = staged.hash_uri.clone();
        let staging_pku_key = staged.staging_region.pku_key;
        let isolated_caps_mask = staged.sandbox.caps_mask;
        self.pending_spindle_crafts.retain(|id| id != &staged_craft_id);
        self.pending_spindle_crafts.push(staged_craft_id.clone());
        Ok(Sxp9Response::StageCraftOk {
            request_id,
            craft_id: staged_craft_id,
            hash_uri: staged_hash_uri,
            staging_pku_key,
            isolated_caps_mask,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_verify_and_flip(
        &mut self,
        request_id: u64,
        craft_id: &str,
        expected_hash_uri: &str,
        receipt_json: Option<&str>,
        reason: String,
        flip_latency_ns: u64,
        timestamp_ms: u64,
        replace_same_id: bool,
    ) -> Result<Sxp9Response, SomaDaemonError> {
        let staged = self.staging.get(craft_id).ok_or_else(|| {
            SomaDaemonError::NotFound(format!("staged craft '{craft_id}' not found"))
        })?;
        if !hash_uris_equal(&staged.hash_uri, expected_hash_uri) {
            return Err(SomaDaemonError::InvalidHashUri(format!(
                "staged craft '{}' hash {} != expected {expected_hash_uri}",
                craft_id, staged.hash_uri
            )));
        }
        if flip_latency_ns > self.staging.policy().max_flip_ns {
            return Err(SomaDaemonError::EpochTransitionFailed(format!(
                "flip latency {flip_latency_ns} ns exceeds staging policy {} ns",
                self.staging.policy().max_flip_ns
            )));
        }

        let parsed_override = match receipt_json {
            Some(json) => Some(SomaReceipt::from_json(json)?),
            None => None,
        };
        let profile = self.config.host_profile();
        let craft_slot = self.staging.take_verified_for_flip(
            craft_id,
            self.epoch_table.base_model(),
            parsed_override.as_ref(),
            profile,
        )?;
        let receipt_hash_uri = craft_slot.receipt_hash_uri.clone();
        let new_epoch_id = self.epoch_table.flip_craft_atomic(
            craft_slot,
            reason,
            timestamp_ms,
            flip_latency_ns,
            replace_same_id,
        )?;
        self.pending_spindle_crafts.retain(|id| id != craft_id);
        self.homeostasis.decay_on_verified_pass(0.5);

        Ok(Sxp9Response::VerifyAndFlipOk {
            request_id,
            new_epoch_id,
            craft_id: String::from(craft_id),
            receipt_hash_uri,
            flip_latency_ns,
        })
    }

    fn handle_rollback(
        &mut self,
        request_id: u64,
        target_epoch_id: Option<u64>,
        reason: String,
        flip_latency_ns: u64,
        timestamp_ms: u64,
    ) -> Result<Sxp9Response, SomaDaemonError> {
        let restored_epoch_id =
            self.epoch_table
                .rollback(target_epoch_id, reason, timestamp_ms, flip_latency_ns)?;
        self.homeostasis.reset_after_rollback();
        Ok(Sxp9Response::RollbackOk {
            request_id,
            restored_epoch_id,
            active_craft_count: self.epoch_table.active_crafts().len() as u32,
        })
    }

    fn handle_cluster_sync(
        &mut self,
        request_id: u64,
        action: ClusterSyncAction,
    ) -> Result<Sxp9Response, SomaDaemonError> {
        let local_node = self.cluster.local_node();
        let peer_node = self.cluster.peer_node();
        match action {
            ClusterSyncAction::AnnounceToPeer => {
                let craft_hashes = self
                    .epoch_table
                    .active_crafts()
                    .iter()
                    .map(|c| c.hash_uri.clone())
                    .collect();
                let msg = CraftSyncMessage::AnnounceEpoch {
                    node: local_node,
                    role: local_node.default_role(),
                    epoch_id: self.epoch_table.active_epoch_id(),
                    base_hash_uri: self.epoch_table.base_model().hash_uri.clone(),
                    active_craft_hashes: craft_hashes,
                    free_memory_mib: self.config.advertised_memory_mib(),
                };
                let frame = self.cluster.seal_message(
                    X9PacketKind::CapInvoke,
                    X9MS_FLAG_ACK_REQUIRED,
                    &msg,
                )?;
                Ok(Sxp9Response::ClusterSyncOk {
                    request_id,
                    local_node,
                    peer_node,
                    outbound_x9ms_frame: Some(frame),
                    ingested_hash_uri: None,
                    peer_epoch_id: self.cluster.peer_state().map(|p| p.epoch_id),
                })
            }
            ClusterSyncAction::PushCraftToPeer { craft_id } => {
                let msg = if let Some(active) = self
                    .epoch_table
                    .active_crafts()
                    .iter()
                    .find(|c| c.craft_id == craft_id)
                {
                    CraftSyncMessage::PushCraftDelta {
                        craft_id: active.craft_id.clone(),
                        version: active.version.clone(),
                        hash_uri: active.hash_uri.clone(),
                        base_hash_uri: active.base_hash_uri.clone(),
                        exclusive_group: active.exclusive_group.clone(),
                        delta_bytes: active.delta_bytes.clone(),
                        receipt_json: None,
                    }
                } else if let Some(staged) = self.staging.get(&craft_id) {
                    CraftSyncMessage::PushCraftDelta {
                        craft_id: staged.craft_id.clone(),
                        version: staged.version.clone(),
                        hash_uri: staged.hash_uri.clone(),
                        base_hash_uri: staged.base_hash_uri.clone(),
                        exclusive_group: staged.exclusive_group.clone(),
                        delta_bytes: staged.delta_bytes.clone(),
                        receipt_json: staged.receipt.as_ref().map(SomaReceipt::to_canonical_json),
                    }
                } else {
                    return Err(SomaDaemonError::NotFound(format!(
                        "craft '{craft_id}' not found in active epoch or staging"
                    )));
                };
                let frame = self.cluster.seal_message(
                    X9PacketKind::CapInvoke,
                    X9MS_FLAG_ACK_REQUIRED,
                    &msg,
                )?;
                Ok(Sxp9Response::ClusterSyncOk {
                    request_id,
                    local_node,
                    peer_node,
                    outbound_x9ms_frame: Some(frame),
                    ingested_hash_uri: None,
                    peer_epoch_id: self.cluster.peer_state().map(|p| p.epoch_id),
                })
            }
            ClusterSyncAction::RequestDeltaFromPeer { craft_id, hash_uri } => {
                let msg = CraftSyncMessage::RequestCraftDelta { craft_id, hash_uri };
                let frame = self.cluster.seal_message(
                    X9PacketKind::CapInvoke,
                    X9MS_FLAG_ACK_REQUIRED,
                    &msg,
                )?;
                Ok(Sxp9Response::ClusterSyncOk {
                    request_id,
                    local_node,
                    peer_node,
                    outbound_x9ms_frame: Some(frame),
                    ingested_hash_uri: None,
                    peer_epoch_id: self.cluster.peer_state().map(|p| p.epoch_id),
                })
            }
            ClusterSyncAction::ReceiveX9MsFrame { packet } => {
                let (_hdr, msg) = self.cluster.open_message(&packet)?;
                let mut ingested_hash_uri = None;
                let mut outbound_x9ms_frame = None;
                if let CraftSyncMessage::PushCraftDelta {
                    craft_id,
                    version,
                    hash_uri,
                    base_hash_uri,
                    exclusive_group,
                    delta_bytes,
                    receipt_json,
                } = msg
                {
                    if hash_uris_equal(&base_hash_uri, &self.epoch_table.base_model().hash_uri) {
                        let base_pku = self.epoch_table.base_model().region.pku_key;
                        let (staging_va, staging_pku) =
                            self.epoch_table.alloc_craft_slot_layout(delta_bytes.len());
                        let sandbox = CompartmentSandbox::isolated(base_pku, staging_pku)?;
                        let profile = self.config.host_profile();
                        let staged = self.staging.stage_candidate(
                            self.epoch_table.base_model(),
                            craft_id.clone(),
                            version,
                            &hash_uri,
                            exclusive_group,
                            delta_bytes,
                            staging_va,
                            staging_pku,
                            profile,
                            sandbox,
                        )?;
                        let canonical = staged.hash_uri.clone();
                        if let Some(json) = receipt_json {
                            let receipt = SomaReceipt::from_json(&json)?;
                            self.staging.attach_receipt(
                                &craft_id,
                                self.epoch_table.base_model(),
                                receipt,
                            )?;
                        }
                        ingested_hash_uri = Some(canonical.clone());
                        let ack = CraftSyncMessage::AckCraftDelta {
                            craft_id,
                            hash_uri: canonical,
                            accepted: true,
                            detail: String::from("staged-in-isolated-compartment"),
                        };
                        outbound_x9ms_frame =
                            Some(self.cluster.seal_message(X9PacketKind::CapReply, 0, &ack)?);
                    }
                }
                Ok(Sxp9Response::ClusterSyncOk {
                    request_id,
                    local_node,
                    peer_node,
                    outbound_x9ms_frame,
                    ingested_hash_uri,
                    peer_epoch_id: self.cluster.peer_state().map(|p| p.epoch_id),
                })
            }
        }
    }

    fn handle_engram_insert(
        &mut self,
        request_id: u64,
        payload: &str,
    ) -> Result<Sxp9Response, SomaDaemonError> {
        let mut parts = payload.split('|');
        let cue = parts.next().unwrap_or("");
        let value = parts.next().ok_or_else(|| {
            SomaDaemonError::Sxp9ProtocolError(String::from(
                "EngramInsert requires 'cue|value[|trap]'",
            ))
        })?;
        let trap = match parts.next() {
            Some("") | None => None,
            Some(t) => Some(t),
        };
        if parts.next().is_some() || cue.is_empty() || value.is_empty() {
            return Err(SomaDaemonError::Sxp9ProtocolError(String::from(
                "EngramInsert requires non-empty 'cue|value[|trap]'",
            )));
        }
        self.engram
            .insert_fact(cue, value, trap, DEFAULT_CONTRASTIVE_ALPHA);
        Ok(Sxp9Response::EngramInsertOk {
            request_id,
            block_idx: block_for_cue(cue) as u8,
            engram_count: self.engram.len() as u32,
        })
    }

    fn handle_engram_query(
        &self,
        request_id: u64,
        payload: &str,
    ) -> Result<Sxp9Response, SomaDaemonError> {
        let (cue, raw_candidates) = payload.split_once('|').ok_or_else(|| {
            SomaDaemonError::Sxp9ProtocolError(String::from(
                "EngramQuery requires 'cue|cand1,cand2,...'",
            ))
        })?;
        if cue.is_empty() {
            return Err(SomaDaemonError::Sxp9ProtocolError(String::from(
                "EngramQuery requires non-empty cue",
            )));
        }
        let candidates: Vec<&str> = raw_candidates
            .split(',')
            .filter(|s| !s.is_empty())
            .collect();
        if candidates.is_empty() {
            return Err(SomaDaemonError::Sxp9ProtocolError(String::from(
                "EngramQuery requires at least one candidate",
            )));
        }
        let (best_candidate, score_q16) = match self.engram.recall(cue, &candidates) {
            Some((cand, score)) => (Some(String::from(cand)), f32_to_q16_i32(score)),
            None => (None, 0),
        };
        Ok(Sxp9Response::EngramQueryOk {
            request_id,
            best_candidate,
            score_q16,
        })
    }

    fn handle_craft_compose(
        &mut self,
        request_id: u64,
        craft_name: &str,
        skill_code: &[u8; SKILL_CODE_BYTES],
        surprise_q16: u32,
    ) -> Result<Sxp9Response, SomaDaemonError> {
        if craft_name.is_empty() {
            return Err(SomaDaemonError::Sxp9ProtocolError(String::from(
                "CraftCompose requires non-empty craft_name",
            )));
        }
        let code = SkillCode::try_from_slice(skill_code)?;
        let mut coeffs = code.dequantize()?;
        let action = if surprise_q16 > 0 {
            self.homeostasis.observe_surprise_q16(surprise_q16).action
        } else {
            self.homeostasis.last_action()
        };
        if action == HomeostasisAction::Rollback {
            return Ok(Sxp9Response::CraftComposeOk {
                request_id,
                homeostasis_action: action as u8,
                output_q16: [0i32; SKILL_M],
                skill_count: self.craft_bank.len() as u32,
                cms_step: self.continuum.step_count,
            });
        }

        let _ = self.homeostasis.clamp_delta_l2(&mut coeffs);
        let final_action = self.homeostasis.last_action();
        if final_action == HomeostasisAction::Rollback {
            return Ok(Sxp9Response::CraftComposeOk {
                request_id,
                homeostasis_action: final_action as u8,
                output_q16: [0i32; SKILL_M],
                skill_count: self.craft_bank.len() as u32,
                cms_step: self.continuum.step_count,
            });
        }

        self.craft_bank.insert(craft_name, &coeffs)?;
        let query_vec = self.continuum.query(&coeffs);
        let mut composed = [0.0_f32; SKILL_M];
        self.craft_bank
            .forward_with_coeffs_into(&coeffs, &coeffs, &mut composed)?;
        let mut target = [0.0_f32; SKILL_M];
        for i in 0..SKILL_M {
            target[i] = composed[i] + query_vec[i];
        }
        let surprise = (surprise_q16 as f32) / 65_536.0;
        let _ = self.continuum.step_observe(&coeffs, &target, surprise);

        let mut output_q16 = [0i32; SKILL_M];
        for i in 0..SKILL_M {
            output_q16[i] = f32_to_q16_i32(composed[i]);
        }
        Ok(Sxp9Response::CraftComposeOk {
            request_id,
            homeostasis_action: final_action as u8,
            output_q16,
            skill_count: self.craft_bank.len() as u32,
            cms_step: self.continuum.step_count,
        })
    }

    fn handle_jepa_dispatch(
        &mut self,
        request_id: u64,
        event_bytes: &[u8; 64],
    ) -> Result<Sxp9Response, SomaDaemonError> {
        let mut words = [0u64; 8];
        for (i, w) in words.iter_mut().enumerate() {
            let off = i * 8;
            *w = u64::from_le_bytes([
                event_bytes[off],
                event_bytes[off + 1],
                event_bytes[off + 2],
                event_bytes[off + 3],
                event_bytes[off + 4],
                event_bytes[off + 5],
                event_bytes[off + 6],
                event_bytes[off + 7],
            ]);
        }
        let ev = SurpriseEvent::from_words(words);
        let outcome = self.jepa_bus.dispatch_event(&ev);

        match outcome {
            DispatchOutcome::FastCommit {
                domain,
                route_port,
                surprise_q16,
                confidence_q16,
                ..
            } => {
                let verdict = self.homeostasis.observe_surprise_q16(surprise_q16);
                let hint = AdvisoryHint {
                    epoch: ev.epoch,
                    core_hint: 0,
                    max_staleness: 16,
                    prefetch_lba: 0,
                    prefetch_pages: 0,
                    ray_spp_budget: 0,
                    burst_class: BurstClass::Interactive,
                    confidence_q16: if verdict.action == HomeostasisAction::Rollback {
                        0
                    } else {
                        confidence_q16
                    },
                    flags: verdict.action.advisory_flag(),
                };
                let sealed = self.jepa_bus.publish_advisory(
                    &self.policy_slot,
                    hint,
                    &self.last_telemetry,
                    &self.config.nightly_policy,
                );
                Ok(Sxp9Response::JepaDispatchOk {
                    request_id,
                    outcome_tag: 0,
                    domain: domain as u16,
                    route_port,
                    verifier_flags: 0,
                    fault_bits: 0,
                    priority: 0,
                    homeostasis_action: verdict.action as u8,
                    policy_epoch: sealed.epoch,
                })
            }
            DispatchOutcome::NeedsVerifier {
                domain,
                flags,
                route_port,
                priority,
                surprise_q16,
                ..
            } => {
                let verdict = self.homeostasis.observe_surprise_q16(surprise_q16);
                let hint = AdvisoryHint {
                    epoch: ev.epoch,
                    core_hint: 0,
                    max_staleness: 16,
                    prefetch_lba: 0,
                    prefetch_pages: 0,
                    ray_spp_budget: 0,
                    burst_class: BurstClass::Interactive,
                    confidence_q16: 0,
                    flags: ((flags as u32) << ADVISORY_VERIFIER_FLAGS_SHIFT)
                        | verdict.action.advisory_flag(),
                };
                let sealed = self.jepa_bus.publish_advisory(
                    &self.policy_slot,
                    hint,
                    &self.last_telemetry,
                    &self.config.nightly_policy,
                );
                Ok(Sxp9Response::JepaDispatchOk {
                    request_id,
                    outcome_tag: 1,
                    domain: domain as u16,
                    route_port,
                    verifier_flags: flags,
                    fault_bits: 0,
                    priority: priority as u8,
                    homeostasis_action: verdict.action as u8,
                    policy_epoch: sealed.epoch,
                })
            }
            DispatchOutcome::RejectedAuth { domain } => {
                let policy_epoch = self.policy_slot.try_load().map_or(0, |s| s.epoch);
                Ok(Sxp9Response::JepaDispatchOk {
                    request_id,
                    outcome_tag: 2,
                    domain: domain as u16,
                    route_port: 0xFF,
                    verifier_flags: 0,
                    fault_bits: 0,
                    priority: 0,
                    homeostasis_action: self.homeostasis.last_action() as u8,
                    policy_epoch,
                })
            }
            DispatchOutcome::RejectedGate { domain, fault_bits } => {
                let policy_epoch = self.policy_slot.try_load().map_or(0, |s| s.epoch);
                Ok(Sxp9Response::JepaDispatchOk {
                    request_id,
                    outcome_tag: 3,
                    domain: domain as u16,
                    route_port: 0xFF,
                    verifier_flags: 0,
                    fault_bits,
                    priority: 0,
                    homeostasis_action: self.homeostasis.last_action() as u8,
                    policy_epoch,
                })
            }
        }
    }
}

/// Constructs the deterministic 12×12 ternary Paley Hadamard spectral basis (`12` rank-1 atoms).
pub(crate) fn default_spectral_craft_bank() -> Result<SpectralCraftBank, SomaDaemonError> {
    const PALEY11: [f32; 11] = [-1., 1., -1., 1., 1., 1., -1., -1., -1., 1., -1.];
    let mut rows = [[1.0_f32; SKILL_M]; SKILL_M];
    for r in 1..SKILL_M {
        for c in 1..SKILL_M {
            rows[r][c] = PALEY11[(c + 11 - r) % 11];
        }
    }
    let mut atoms = Vec::with_capacity(SKILL_M);
    for row in &rows {
        let mut atom = vec![0.0_f32; SKILL_M * SKILL_M];
        for i in 0..SKILL_M {
            for j in 0..SKILL_M {
                atom[i * SKILL_M + j] = row[i] * row[j];
            }
        }
        atoms.push(atom);
    }
    SpectralCraftBank::from_fp32_atoms(SKILL_M, SKILL_M, &atoms)
}

#[inline]
fn encode_prompt_features(prompt: &str) -> ([f32; D_Z], [f32; D_A], [f32; SKILL_M]) {
    let digest = blake3_hash(prompt.as_bytes());
    let mut z_t = [0.0_f32; D_Z];
    for i in 0..D_Z {
        z_t[i] = (digest[i] as f32) * (1.0 / 127.5) - 1.0;
    }
    let mut a_t = [0.0_f32; D_A];
    for i in 0..D_A {
        a_t[i] = (digest[D_Z + i] as f32) * (1.0 / 127.5) - 1.0;
    }
    let mut x_skill = [0.0_f32; SKILL_M];
    for i in 0..SKILL_M {
        x_skill[i] = (digest[32 - SKILL_M + i] as f32) * (1.0 / 127.5) - 1.0;
    }
    (z_t, a_t, x_skill)
}

#[inline]
fn l2_norm(xs: &[f32]) -> f32 {
    let mut sq = 0.0_f32;
    for &x in xs {
        sq += x * x;
    }
    sqrt_f32(sq)
}

#[inline]
fn l2_norm_diff(a: &[f32; D_Z], b: &[f32; D_Z]) -> f32 {
    let mut sq = 0.0_f32;
    for i in 0..D_Z {
        let d = a[i] - b[i];
        sq += d * d;
    }
    sqrt_f32(sq)
}

fn resolve_handbook_route<'a>(
    store: &'a HandbookStore,
    prompt: &str,
    has_craft_match: bool,
) -> (WoodshopRoute, Option<&'a HandbookEntry>) {
    let router = WoodshopRouter::new();
    let (route, direct_hit) = router.route_with_store(store, prompt, has_craft_match);
    if direct_hit.is_some() {
        return (WoodshopRoute::HandbookExact, direct_hit);
    }
    if route == WoodshopRoute::HandbookExact && !store.is_empty() {
        for raw_tok in prompt.split_whitespace() {
            let trimmed = raw_tok.trim_matches(|c: char| {
                !c.is_ascii_alphanumeric() && c != '_' && c != ':' && c != '-'
            });
            if let Some(entry) = store.get(trimmed) {
                return (WoodshopRoute::HandbookExact, Some(entry));
            }
        }
    }
    (route, None)
}

fn select_engram_cue<'a>(engram: &'a HolographicEngramBank, prompt: &'a str) -> &'a str {
    let trimmed = prompt.trim();
    if engram.entry(trimmed).is_some() {
        return trimmed;
    }
    let mut best_cue: Option<&str> = None;
    for entry in engram.entries() {
        let cue = entry.cue.as_str();
        if !cue.is_empty() && prompt.contains(cue) {
            if best_cue.is_none_or(|cur| cue.len() > cur.len()) {
                best_cue = Some(cue);
            }
        }
    }
    best_cue.unwrap_or(trimmed)
}

#[inline]
fn f32_to_q16_i32(v: f32) -> i32 {
    if !v.is_finite() {
        return 0;
    }
    let scaled = (v as f64) * 65_536.0;
    if scaled >= i32::MAX as f64 {
        i32::MAX
    } else if scaled <= i32::MIN as f64 {
        i32::MIN
    } else if scaled >= 0.0 {
        (scaled + 0.5) as i32
    } else {
        (scaled - 0.5) as i32
    }
}
