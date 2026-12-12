// SPDX-License-Identifier: GPL-3.0-only
//! Core `SomaDaemon` coordinator tying together PKU `.craft` epochs,
//! `SXP9` IPC dispatch, the isolated Verifier Staging Compartment,
//! 2-node `X9MS` cluster sync, and the `sexacpi` thermal-aware nightly loop.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::cluster::{
    ClusterNode, ClusterSyncEngine, CraftSyncMessage, X9PacketKind, X9MS_FLAG_ACK_REQUIRED,
};
use crate::crypto::hash_uris_equal;
use crate::error::SomaDaemonError;
use crate::pku::{
    BaseModelSlot, EpochTable, HostProfile, TUF_A14_UNIFIED_MEMORY_BYTES, X17_RTX3070_VRAM_BYTES,
};
use crate::staging::{
    AttestationLevel, CompartmentPolicy, CompartmentSandbox, SomaReceipt, StagingCompartment,
    CAP_BASE_WEIGHTS_WRITE, CAP_IDENTITY_WRITE, CAP_NET,
};
use crate::sxp9::{
    ClusterSyncAction, Sxp9ErrorCode, Sxp9Op, Sxp9Request, Sxp9Response,
};
use crate::thermal::{
    AcpiThermalTelemetry, NightlyLoop, NightlyState, NightlyThermalPolicy, NightlyTickOutcome,
};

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
        Ok(Self {
            config,
            epoch_table,
            staging,
            cluster,
            nightly,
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

    pub fn infer_count(&self) -> u64 {
        self.infer_count
    }

    pub fn ipc_requests_handled(&self) -> u64 {
        self.ipc_requests_handled
    }

    /// Advances the thermal-aware nightly Fnords/EGM loop by one bounded micro-step
    /// using fresh `sexacpi` telemetry.
    pub fn tick_nightly(&mut self, telemetry: &AcpiThermalTelemetry) -> NightlyTickOutcome {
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
        if prompt.is_empty() || max_tokens == 0 {
            return Err(SomaDaemonError::Sxp9ProtocolError(String::from(
                "Infer requires non-empty prompt and max_tokens > 0",
            )));
        }

        // Foreground inference represents user activity: immediately yield any nightly job.
        self.nightly.notify_user_activity();

        // Enforce RO PKU seal on base model & every active .craft region before reading weights.
        let base_bytes = self.epoch_table.base_model().read_weights_ro()?;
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

        self.infer_count += 1;
        let epoch_id = self.epoch_table.active_epoch_id();
        let latency_us = latency_budget_us.min(if zero_copy_gpu { 450 } else { 900 });
        let output = format!(
            "soma[node={},model={},epoch={},crafts={},base_bytes={},max_tok={}]: {}",
            executed_on.as_str(),
            self.epoch_table.base_model().model_id,
            epoch_id,
            active_craft_ids.len(),
            base_bytes.len(),
            max_tokens,
            prompt
        );

        Ok(Sxp9Response::InferOk {
            request_id,
            epoch_id,
            executed_on,
            zero_copy_gpu,
            active_craft_ids,
            output,
            latency_us,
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
        Ok(Sxp9Response::StageCraftOk {
            request_id,
            craft_id: staged.craft_id.clone(),
            hash_uri: staged.hash_uri.clone(),
            staging_pku_key: staged.staging_region.pku_key,
            isolated_caps_mask: staged.sandbox.caps_mask,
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
}
