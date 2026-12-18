//! Transparent `X9` LAN GPU/LLM/Build Compute Offload Scheduler (`sex-x9-offload`).
//!
//! Enables a thin SexOS client (e.g., an A14 or ultraportable laptop) to
//! transparently borrow an RTX 3070 x17 workstation or SexOS Server pod over
//! LAN `X9` for `zebra` 8B LLM inference, `polyamour` path tracing, `splicy`
//! video encoding, or `cargo` builds — using attenuated capability leases,
//! pure-integer cost routing (`+soft-float` safe), and zero-loss local
//! fallback on peer disconnect or lease expiry.
//!
//! Canonical SexOS lifecycle operations: `graft`, `prune`, `hotswap`, `Reboot`.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

pub mod rrns_offload;

/// Canonical SexOS lifecycle vocabulary enforced by this crate.
pub const CANONICAL_TERMINOLOGY: [&str; 4] = ["graft", "prune", "hotswap", "Reboot"];

/// Base capability right required to participate in `X9` compute offload.
pub const CAP_RIGHT_X9_OFFLOAD: u64 = 1 << 0;
/// Capability right required for GPU compute workloads.
pub const CAP_RIGHT_GPU_COMPUTE: u64 = 1 << 1;
/// Capability right required for `zebra` LLM inference offload.
pub const CAP_RIGHT_LLM_INFER: u64 = 1 << 2;
/// Capability right required for `polyamour` path tracing offload.
pub const CAP_RIGHT_PATH_TRACE: u64 = 1 << 3;
/// Capability right required for `splicy` video encode offload.
pub const CAP_RIGHT_VIDEO_ENCODE: u64 = 1 << 4;
/// Capability right required for `cargo` build offload.
pub const CAP_RIGHT_CARGO_BUILD: u64 = 1 << 5;
/// Union of all `X9` compute capability rights.
pub const CAP_RIGHT_ALL_COMPUTE: u64 = CAP_RIGHT_X9_OFFLOAD
    | CAP_RIGHT_GPU_COMPUTE
    | CAP_RIGHT_LLM_INFER
    | CAP_RIGHT_PATH_TRACE
    | CAP_RIGHT_VIDEO_ENCODE
    | CAP_RIGHT_CARGO_BUILD;

/// Integer scaling factor for compute cost calculations (microsecond-equivalent units).
const COST_SCALE: u64 = 1_000;
/// Penalty added to local execution when local free VRAM cannot fit the workload.
const LOCAL_VRAM_SPILL_PENALTY: u64 = 1_000_000_000;
/// Heavy penalty added to `on_battery` peers under `OffloadPolicy::PreferFastest`
/// so AC-powered peers and capable local hosts are always preferred.
const BATTERY_PEER_PENALTY: u64 = 500_000_000;
/// Multiplier applied to remote compute cost for `on_battery` peers under `PreferFastest`.
const BATTERY_COMPUTE_MULTIPLIER: u64 = 4;
/// Round-trip latency weight for remote X9 dispatch and result collection.
const RTT_COST_MULTIPLIER: u64 = 2;

/// Compute workload eligible for transparent `X9` LAN offload or local execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeWorkload {
    /// `zebra` LLM inference (e.g., 8B quantized model).
    ZebraLlmInference { vram_mb: u32, tokens: u32 },
    /// `polyamour` physically based path tracing.
    PolyamourPathTrace { vram_mb: u32, samples: u32 },
    /// `splicy` hardware/GPU video encoding.
    SplicyVideoEncode { width: u32, height: u32 },
    /// Distributed `cargo` crate compilation job.
    CargoBuildJob { crates_count: u32 },
}

impl ComputeWorkload {
    /// Minimum free VRAM (in MiB) required on the executing peer.
    pub const fn required_vram_mb(&self) -> u32 {
        match *self {
            Self::ZebraLlmInference { vram_mb, .. } => vram_mb,
            Self::PolyamourPathTrace { vram_mb, .. } => vram_mb,
            Self::SplicyVideoEncode { width, height } => {
                if width == 0 || height == 0 {
                    0
                } else {
                    let pixels = (width as u64).saturating_mul(height as u64);
                    // Pure-integer estimate: ~256 MiB per megapixel block (min 256 MiB).
                    let megapixels = pixels / 1_000_000;
                    let blocks = if megapixels == 0 { 1 } else { megapixels };
                    let est = blocks.saturating_mul(256);
                    if est > u32::MAX as u64 {
                        u32::MAX
                    } else {
                        est as u32
                    }
                }
            }
            Self::CargoBuildJob { .. } => 0,
        }
    }

    /// Minimal attenuated capability rights mask required to execute this workload.
    pub const fn required_cap_rights(&self) -> u64 {
        match *self {
            Self::ZebraLlmInference { .. } => {
                CAP_RIGHT_X9_OFFLOAD | CAP_RIGHT_GPU_COMPUTE | CAP_RIGHT_LLM_INFER
            }
            Self::PolyamourPathTrace { .. } => {
                CAP_RIGHT_X9_OFFLOAD | CAP_RIGHT_GPU_COMPUTE | CAP_RIGHT_PATH_TRACE
            }
            Self::SplicyVideoEncode { .. } => {
                CAP_RIGHT_X9_OFFLOAD | CAP_RIGHT_GPU_COMPUTE | CAP_RIGHT_VIDEO_ENCODE
            }
            Self::CargoBuildJob { .. } => CAP_RIGHT_X9_OFFLOAD | CAP_RIGHT_CARGO_BUILD,
        }
    }

    /// Returns `true` if this workload primarily scales with GPU score and VRAM.
    pub const fn is_gpu_bound(&self) -> bool {
        !matches!(*self, Self::CargoBuildJob { .. })
    }

    /// Deterministic pure-integer work estimate used by the cost router.
    pub const fn work_units(&self) -> u64 {
        let raw = match *self {
            Self::ZebraLlmInference { vram_mb, tokens } => {
                (vram_mb as u64)
                    .saturating_mul(2)
                    .saturating_add((tokens as u64).saturating_mul(4))
            }
            Self::PolyamourPathTrace { vram_mb, samples } => {
                (vram_mb as u64).saturating_add((samples as u64).saturating_mul(16))
            }
            Self::SplicyVideoEncode { width, height } => {
                (width as u64).saturating_mul(height as u64) / 1024
            }
            Self::CargoBuildJob { crates_count } => (crates_count as u64).saturating_mul(256),
        };
        if raw == 0 {
            1
        } else {
            raw
        }
    }
}

/// Telemetry and capability snapshot of a grafted `X9` LAN peer node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LanPeerNode {
    pub node_id: u64,
    pub rtt_us: u32,
    pub free_vram_mb: u32,
    pub gpu_score: u32,
    pub cpu_cores_free: u32,
    pub queue_depth: u32,
    pub authenticated: bool,
    pub on_battery: bool,
    pub cap_rights_mask: u64,
}

/// Local device compute profile used to compare `Local` vs `RemotePeer` costs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocalNodeProfile {
    pub free_vram_mb: u32,
    pub gpu_score: u32,
    pub cpu_cores_free: u32,
    pub queue_depth: u32,
    pub on_battery: bool,
}

impl LocalNodeProfile {
    /// Typical thin laptop / A14 client profile.
    pub const fn thin_client() -> Self {
        Self {
            free_vram_mb: 1024,
            gpu_score: 150,
            cpu_cores_free: 4,
            queue_depth: 0,
            on_battery: true,
        }
    }
}

impl Default for LocalNodeProfile {
    fn default() -> Self {
        Self::thin_client()
    }
}

/// Routing policy governing `X9` LAN compute offload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OffloadPolicy {
    /// Select lowest integer cost target; heavily penalizes `on_battery` peers.
    PreferFastest,
    /// Strictly refuse any peer running `on_battery` (never drains an unplugged laptop).
    PreferAcOnly,
    /// Airgap mode: never offload over LAN; always execute locally.
    LocalOnly,
}

/// Target chosen by the `X9OffloadScheduler` router.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionTarget {
    Local,
    RemotePeer(u64),
}

/// Reason a candidate LAN peer was refused for a specific workload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeerRefusalReason {
    PolicyLocalOnly,
    Unauthenticated,
    OnBattery,
    InsufficientVram,
    InsufficientRights,
    NoComputeCapacity,
}

/// Time-bounded attenuated job lease issued to a remote `X9` LAN peer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OffloadLease {
    pub job_id: u64,
    pub peer_id: u64,
    pub generation: u64,
    pub expires_us: u64,
}

/// Result of submitting a workload to [`X9OffloadScheduler::submit_job`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispatchOutcome {
    /// Job scheduled locally without issuing a remote lease.
    RunLocal { job_id: u64 },
    /// Job offloaded to a remote `X9` peer with an attenuated time-bounded lease.
    Offloaded {
        lease: OffloadLease,
        attenuated_rights: u64,
    },
}

/// Recovery action emitted when an offloaded lease is revoked or expires.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FallbackAction {
    /// Requeue the job locally so zero work is lost on peer disconnect or expiry.
    RequeueLocal(u64),
}

/// Cumulative pure-integer telemetry counters for [`X9OffloadScheduler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SchedulerStats {
    pub jobs_submitted: u64,
    pub jobs_local: u64,
    pub jobs_offloaded: u64,
    pub leases_completed: u64,
    pub leases_revoked: u64,
    pub leases_expired: u64,
    pub local_fallbacks: u64,
    pub peers_grafted: u64,
    pub peers_pruned: u64,
    pub policy_hotswaps: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ActiveLeaseRecord {
    lease: OffloadLease,
    reserved_vram_mb: u32,
    attenuated_rights: u64,
}

/// Transparent `X9` LAN GPU/LLM/build compute offload scheduler.
#[derive(Debug, Clone)]
pub struct X9OffloadScheduler {
    local: LocalNodeProfile,
    policy: OffloadPolicy,
    peers: BTreeMap<u64, LanPeerNode>,
    active_leases: BTreeMap<u64, ActiveLeaseRecord>,
    next_job_id: u64,
    generation: u64,
    stats: SchedulerStats,
}

impl X9OffloadScheduler {
    /// Construct a new scheduler with the given local node profile and offload policy.
    pub fn new(local: LocalNodeProfile, policy: OffloadPolicy) -> Self {
        Self {
            local,
            policy,
            peers: BTreeMap::new(),
            active_leases: BTreeMap::new(),
            next_job_id: 1,
            generation: 1,
            stats: SchedulerStats::default(),
        }
    }

    /// Return the current [`OffloadPolicy`].
    pub const fn policy(&self) -> OffloadPolicy {
        self.policy
    }

    /// Return the current [`LocalNodeProfile`].
    pub const fn local_profile(&self) -> LocalNodeProfile {
        self.local
    }

    /// Return cumulative scheduler statistics.
    pub const fn stats(&self) -> SchedulerStats {
        self.stats
    }

    /// Return the current monotonic scheduler generation.
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Number of currently grafted LAN peers.
    pub fn peer_count(&self) -> usize {
        self.peers.len()
    }

    /// Look up a grafted LAN peer by `node_id`.
    pub fn peer(&self, node_id: u64) -> Option<&LanPeerNode> {
        self.peers.get(&node_id)
    }

    /// Number of currently active remote offload leases.
    pub fn active_lease_count(&self) -> usize {
        self.active_leases.len()
    }

    /// Look up an active [`OffloadLease`] by `job_id`.
    pub fn active_lease(&self, job_id: u64) -> Option<OffloadLease> {
        self.active_leases.get(&job_id).map(|rec| rec.lease)
    }

    /// Look up the attenuated capability rights mask granted to an active lease.
    pub fn lease_attenuated_rights(&self, job_id: u64) -> Option<u64> {
        self.active_leases
            .get(&job_id)
            .map(|rec| rec.attenuated_rights)
    }

    /// Graft a LAN peer into the scheduler table (or hotswap its telemetry if already grafted).
    pub fn graft_peer(&mut self, peer: LanPeerNode) {
        let is_new = self.peers.insert(peer.node_id, peer).is_none();
        if is_new {
            self.stats.peers_grafted = self.stats.peers_grafted.saturating_add(1);
        }
    }

    /// Hotswap the active [`OffloadPolicy`] live without a `Reboot`.
    pub fn hotswap_policy(&mut self, policy: OffloadPolicy) {
        self.policy = policy;
        self.stats.policy_hotswaps = self.stats.policy_hotswaps.saturating_add(1);
    }

    /// Hotswap the local node profile live (e.g., AC plug/unplug transition) without a `Reboot`.
    pub fn hotswap_local_profile(&mut self, local: LocalNodeProfile) {
        self.local = local;
    }

    /// Prune a LAN peer from the scheduler table, revoking any active leases on it
    /// and returning [`FallbackAction::RequeueLocal`] for each affected job.
    pub fn prune_peer(&mut self, peer_id: u64) -> Vec<FallbackAction> {
        self.on_peer_disconnect(peer_id)
    }

    /// Evaluate a single peer for a workload, returning either its integer routing cost
    /// (lower is better) or the exact [`PeerRefusalReason`].
    pub fn evaluate_peer(
        &self,
        peer: &LanPeerNode,
        workload: ComputeWorkload,
    ) -> Result<u64, PeerRefusalReason> {
        if self.policy == OffloadPolicy::LocalOnly {
            return Err(PeerRefusalReason::PolicyLocalOnly);
        }
        if !peer.authenticated {
            return Err(PeerRefusalReason::Unauthenticated);
        }
        if peer.on_battery && self.policy == OffloadPolicy::PreferAcOnly {
            return Err(PeerRefusalReason::OnBattery);
        }

        let req_vram = workload.required_vram_mb();
        if peer.free_vram_mb < req_vram {
            return Err(PeerRefusalReason::InsufficientVram);
        }

        let req_rights = workload.required_cap_rights();
        if (peer.cap_rights_mask & req_rights) != req_rights {
            return Err(PeerRefusalReason::InsufficientRights);
        }

        let capacity = if workload.is_gpu_bound() {
            peer.gpu_score as u64
        } else {
            (peer.cpu_cores_free as u64).saturating_mul(100)
        };
        if capacity == 0 {
            return Err(PeerRefusalReason::NoComputeCapacity);
        }

        let work = workload.work_units();
        let queue_factor = (peer.queue_depth as u64).saturating_add(1);
        let mut compute_cost = work
            .saturating_mul(COST_SCALE)
            .saturating_mul(queue_factor)
            / capacity;

        let net_cost = (peer.rtt_us as u64).saturating_mul(RTT_COST_MULTIPLIER);

        if peer.on_battery {
            compute_cost = compute_cost
                .saturating_mul(BATTERY_COMPUTE_MULTIPLIER)
                .saturating_add(BATTERY_PEER_PENALTY);
        }

        Ok(compute_cost.saturating_add(net_cost))
    }

    /// Compute the pure-integer execution cost of running `workload` locally.
    pub fn evaluate_local(&self, workload: ComputeWorkload) -> u64 {
        let work = workload.work_units();
        let capacity = if workload.is_gpu_bound() {
            (self.local.gpu_score as u64).max(1)
        } else {
            (self.local.cpu_cores_free as u64)
                .saturating_mul(100)
                .max(1)
        };

        let queue_factor = (self.local.queue_depth as u64).saturating_add(1);
        let mut cost = work
            .saturating_mul(COST_SCALE)
            .saturating_mul(queue_factor)
            / capacity;

        if self.local.free_vram_mb < workload.required_vram_mb() {
            cost = cost.saturating_add(LOCAL_VRAM_SPILL_PENALTY);
        }

        if self.local.on_battery {
            // Slight bias toward AC offload when local is on battery, without ever
            // overriding the massive penalty on battery-powered remote peers.
            cost = cost.saturating_add(cost / 4);
        }

        cost
    }

    /// Pure-integer cost/score router selecting `ExecutionTarget::Local` or
    /// `ExecutionTarget::RemotePeer(node_id)`.
    pub fn route(&self, workload: ComputeWorkload) -> ExecutionTarget {
        if self.policy == OffloadPolicy::LocalOnly {
            return ExecutionTarget::Local;
        }

        let local_cost = self.evaluate_local(workload);
        let mut best: Option<(u64, u32, u32, u64)> = None; // (cost, rtt_us, free_vram_mb, node_id)

        for peer in self.peers.values() {
            let Ok(cost) = self.evaluate_peer(peer, workload) else {
                continue;
            };
            if cost >= local_cost {
                continue;
            }
            let better = match best {
                None => true,
                Some((best_cost, best_rtt, best_vram, best_id)) => {
                    cost < best_cost
                        || (cost == best_cost && peer.rtt_us < best_rtt)
                        || (cost == best_cost
                            && peer.rtt_us == best_rtt
                            && peer.free_vram_mb > best_vram)
                        || (cost == best_cost
                            && peer.rtt_us == best_rtt
                            && peer.free_vram_mb == best_vram
                            && peer.node_id < best_id)
                }
            };
            if better {
                best = Some((cost, peer.rtt_us, peer.free_vram_mb, peer.node_id));
            }
        }

        match best {
            Some((_, _, _, node_id)) => ExecutionTarget::RemotePeer(node_id),
            None => ExecutionTarget::Local,
        }
    }

    /// Route and submit a workload, issuing a time-bounded attenuated [`OffloadLease`]
    /// if a remote `X9` peer is selected, or scheduling locally otherwise.
    pub fn submit_job(
        &mut self,
        workload: ComputeWorkload,
        now_us: u64,
        ttl_us: u64,
    ) -> DispatchOutcome {
        let job_id = self.next_job_id;
        self.next_job_id = self.next_job_id.saturating_add(1);
        self.stats.jobs_submitted = self.stats.jobs_submitted.saturating_add(1);

        match self.route(workload) {
            ExecutionTarget::Local => {
                self.stats.jobs_local = self.stats.jobs_local.saturating_add(1);
                DispatchOutcome::RunLocal { job_id }
            }
            ExecutionTarget::RemotePeer(peer_id) => {
                let req_vram = workload.required_vram_mb();
                let req_rights = workload.required_cap_rights();
                let attenuated_rights = self
                    .peers
                    .get(&peer_id)
                    .map(|p| p.cap_rights_mask & req_rights)
                    .unwrap_or(0);

                if let Some(peer) = self.peers.get_mut(&peer_id) {
                    peer.free_vram_mb = peer.free_vram_mb.saturating_sub(req_vram);
                    peer.queue_depth = peer.queue_depth.saturating_add(1);
                }

                self.generation = self.generation.saturating_add(1);
                let lease = OffloadLease {
                    job_id,
                    peer_id,
                    generation: self.generation,
                    expires_us: now_us.saturating_add(ttl_us),
                };

                self.active_leases.insert(
                    job_id,
                    ActiveLeaseRecord {
                        lease,
                        reserved_vram_mb: req_vram,
                        attenuated_rights,
                    },
                );
                self.stats.jobs_offloaded = self.stats.jobs_offloaded.saturating_add(1);

                DispatchOutcome::Offloaded {
                    lease,
                    attenuated_rights,
                }
            }
        }
    }

    /// Renew an active lease if `job_id` and `generation` match, the lease has not
    /// expired, and the peer is still grafted and authenticated.
    pub fn renew_lease(
        &mut self,
        job_id: u64,
        generation: u64,
        now_us: u64,
        ttl_us: u64,
    ) -> Option<OffloadLease> {
        let rec = self.active_leases.get_mut(&job_id)?;
        if rec.lease.generation != generation || rec.lease.expires_us <= now_us {
            return None;
        }
        let peer_ok = self
            .peers
            .get(&rec.lease.peer_id)
            .map(|p| p.authenticated)
            .unwrap_or(false);
        if !peer_ok {
            return None;
        }
        rec.lease.expires_us = now_us.saturating_add(ttl_us);
        Some(rec.lease)
    }

    /// Mark an active lease as completed, releasing reserved peer VRAM and queue depth.
    /// Returns `false` if the lease was already revoked, expired, or has a mismatched generation.
    pub fn complete_lease(&mut self, job_id: u64, generation: u64) -> bool {
        let matches = self
            .active_leases
            .get(&job_id)
            .map(|rec| rec.lease.generation == generation)
            .unwrap_or(false);
        if !matches {
            return false;
        }
        if let Some(rec) = self.active_leases.remove(&job_id) {
            self.release_peer_reservation(rec.lease.peer_id, rec.reserved_vram_mb);
            self.stats.leases_completed = self.stats.leases_completed.saturating_add(1);
            true
        } else {
            false
        }
    }

    /// Handle an abrupt mid-job LAN disconnect for `peer_id`.
    ///
    /// Prunes the peer, advances the scheduler generation, revokes every active
    /// lease belonging to `peer_id`, and returns [`FallbackAction::RequeueLocal`]
    /// for each revoked job so zero jobs are lost.
    pub fn on_peer_disconnect(&mut self, peer_id: u64) -> Vec<FallbackAction> {
        if self.peers.remove(&peer_id).is_some() {
            self.stats.peers_pruned = self.stats.peers_pruned.saturating_add(1);
        }
        self.generation = self.generation.saturating_add(1);

        let revoked_ids: Vec<u64> = self
            .active_leases
            .iter()
            .filter_map(|(&job_id, rec)| {
                if rec.lease.peer_id == peer_id {
                    Some(job_id)
                } else {
                    None
                }
            })
            .collect();

        let mut actions = Vec::with_capacity(revoked_ids.len());
        for job_id in revoked_ids {
            if self.active_leases.remove(&job_id).is_some() {
                self.stats.leases_revoked = self.stats.leases_revoked.saturating_add(1);
                self.stats.local_fallbacks = self.stats.local_fallbacks.saturating_add(1);
                actions.push(FallbackAction::RequeueLocal(job_id));
            }
        }
        actions
    }

    /// Prune all active leases whose `expires_us <= now_us`, releasing peer
    /// capacity reservations and returning [`FallbackAction::RequeueLocal`]
    /// for every expired job.
    pub fn prune_expired_leases(&mut self, now_us: u64) -> Vec<FallbackAction> {
        let expired_ids: Vec<u64> = self
            .active_leases
            .iter()
            .filter_map(|(&job_id, rec)| {
                if rec.lease.expires_us <= now_us {
                    Some(job_id)
                } else {
                    None
                }
            })
            .collect();

        if !expired_ids.is_empty() {
            self.generation = self.generation.saturating_add(1);
        }

        let mut actions = Vec::with_capacity(expired_ids.len());
        for job_id in expired_ids {
            if let Some(rec) = self.active_leases.remove(&job_id) {
                self.release_peer_reservation(rec.lease.peer_id, rec.reserved_vram_mb);
                self.stats.leases_expired = self.stats.leases_expired.saturating_add(1);
                self.stats.local_fallbacks = self.stats.local_fallbacks.saturating_add(1);
                actions.push(FallbackAction::RequeueLocal(job_id));
            }
        }
        actions
    }

    /// Return a canonical SexOS lifecycle summary string for diagnostics.
    pub const fn lifecycle_banner() -> &'static str {
        "sex-x9-offload: graft peers, hotswap policies without Reboot, prune stale leases"
    }

    fn release_peer_reservation(&mut self, peer_id: u64, reserved_vram_mb: u32) {
        if let Some(peer) = self.peers.get_mut(&peer_id) {
            peer.free_vram_mb = peer.free_vram_mb.saturating_add(reserved_vram_mb);
            peer.queue_depth = peer.queue_depth.saturating_sub(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn rtx3070_x17(node_id: u64) -> LanPeerNode {
        LanPeerNode {
            node_id,
            rtt_us: 400,
            free_vram_mb: 8192,
            gpu_score: 8500,
            cpu_cores_free: 12,
            queue_depth: 0,
            authenticated: true,
            on_battery: false,
            cap_rights_mask: CAP_RIGHT_ALL_COMPUTE,
        }
    }

    fn server_build_pod(node_id: u64) -> LanPeerNode {
        LanPeerNode {
            node_id,
            rtt_us: 300,
            free_vram_mb: 0,
            gpu_score: 0,
            cpu_cores_free: 32,
            queue_depth: 0,
            authenticated: true,
            on_battery: false,
            cap_rights_mask: CAP_RIGHT_X9_OFFLOAD | CAP_RIGHT_CARGO_BUILD,
        }
    }

    #[test]
    fn rtx3070_lan_offload_for_zebra_8b_llm() {
        let mut sched =
            X9OffloadScheduler::new(LocalNodeProfile::thin_client(), OffloadPolicy::PreferFastest);
        sched.graft_peer(rtx3070_x17(3070));

        let workload = ComputeWorkload::ZebraLlmInference {
            vram_mb: 6144,
            tokens: 512,
        };
        assert_eq!(sched.route(workload), ExecutionTarget::RemotePeer(3070));

        let outcome = sched.submit_job(workload, 10_000, 30_000_000);
        match outcome {
            DispatchOutcome::Offloaded {
                lease,
                attenuated_rights,
            } => {
                assert_eq!(lease.job_id, 1);
                assert_eq!(lease.peer_id, 3070);
                assert_eq!(lease.expires_us, 30_010_000);
                // Strictly attenuated to LLM inference rights only (no cargo build / path trace).
                assert_eq!(
                    attenuated_rights,
                    CAP_RIGHT_X9_OFFLOAD | CAP_RIGHT_GPU_COMPUTE | CAP_RIGHT_LLM_INFER
                );
                assert_eq!(attenuated_rights & CAP_RIGHT_CARGO_BUILD, 0);
                assert_eq!(attenuated_rights & CAP_RIGHT_PATH_TRACE, 0);
                assert_eq!(sched.lease_attenuated_rights(1), Some(attenuated_rights));
            }
            DispatchOutcome::RunLocal { .. } => panic!("expected RTX 3070 LAN offload"),
        }

        // Peer VRAM reservation and queue depth updated.
        let peer = sched.peer(3070).unwrap();
        assert_eq!(peer.free_vram_mb, 8192 - 6144);
        assert_eq!(peer.queue_depth, 1);
    }

    #[test]
    fn polyamour_path_trace_offload_and_attenuation() {
        let mut sched =
            X9OffloadScheduler::new(LocalNodeProfile::thin_client(), OffloadPolicy::PreferFastest);
        sched.graft_peer(rtx3070_x17(42));

        let workload = ComputeWorkload::PolyamourPathTrace {
            vram_mb: 4096,
            samples: 256,
        };
        let outcome = sched.submit_job(workload, 1_000, 5_000_000);
        match outcome {
            DispatchOutcome::Offloaded {
                lease,
                attenuated_rights,
            } => {
                assert_eq!(lease.peer_id, 42);
                assert_eq!(
                    attenuated_rights,
                    CAP_RIGHT_X9_OFFLOAD | CAP_RIGHT_GPU_COMPUTE | CAP_RIGHT_PATH_TRACE
                );
                assert_eq!(attenuated_rights & CAP_RIGHT_LLM_INFER, 0);
            }
            DispatchOutcome::RunLocal { .. } => panic!("expected polyamour offload"),
        }
    }

    #[test]
    fn splicy_video_encode_offload_4k() {
        let mut sched =
            X9OffloadScheduler::new(LocalNodeProfile::thin_client(), OffloadPolicy::PreferFastest);
        sched.graft_peer(rtx3070_x17(77));

        let workload = ComputeWorkload::SplicyVideoEncode {
            width: 3840,
            height: 2160,
        };
        assert_eq!(workload.required_vram_mb(), 2048);
        assert_eq!(sched.route(workload), ExecutionTarget::RemotePeer(77));

        let outcome = sched.submit_job(workload, 500, 10_000_000);
        match outcome {
            DispatchOutcome::Offloaded {
                lease,
                attenuated_rights,
            } => {
                assert_eq!(lease.peer_id, 77);
                assert_eq!(
                    attenuated_rights,
                    CAP_RIGHT_X9_OFFLOAD | CAP_RIGHT_GPU_COMPUTE | CAP_RIGHT_VIDEO_ENCODE
                );
            }
            DispatchOutcome::RunLocal { .. } => panic!("expected splicy 4K offload"),
        }
    }

    #[test]
    fn cargo_build_job_offload_to_server_pod() {
        let mut sched =
            X9OffloadScheduler::new(LocalNodeProfile::thin_client(), OffloadPolicy::PreferFastest);
        sched.graft_peer(rtx3070_x17(3070));
        sched.graft_peer(server_build_pod(9000));

        let workload = ComputeWorkload::CargoBuildJob { crates_count: 64 };
        assert_eq!(workload.required_vram_mb(), 0);
        assert!(!workload.is_gpu_bound());
        // 32-core SexOS Server pod beats 12-core RTX 3070 workstation for cargo builds.
        assert_eq!(sched.route(workload), ExecutionTarget::RemotePeer(9000));
    }

    #[test]
    fn refuses_unauthenticated_peer() {
        let mut sched =
            X9OffloadScheduler::new(LocalNodeProfile::thin_client(), OffloadPolicy::PreferFastest);
        let mut rogue = rtx3070_x17(666);
        rogue.authenticated = false;
        sched.graft_peer(rogue);

        let workload = ComputeWorkload::ZebraLlmInference {
            vram_mb: 6144,
            tokens: 256,
        };
        assert_eq!(
            sched.evaluate_peer(&rogue, workload),
            Err(PeerRefusalReason::Unauthenticated)
        );
        assert_eq!(sched.route(workload), ExecutionTarget::Local);
    }

    #[test]
    fn refuses_insufficient_vram_peer() {
        let mut sched =
            X9OffloadScheduler::new(LocalNodeProfile::thin_client(), OffloadPolicy::PreferFastest);
        let mut small_gpu = rtx3070_x17(1050);
        small_gpu.free_vram_mb = 4096;
        sched.graft_peer(small_gpu);

        let workload = ComputeWorkload::ZebraLlmInference {
            vram_mb: 6144,
            tokens: 512,
        };
        assert_eq!(
            sched.evaluate_peer(&small_gpu, workload),
            Err(PeerRefusalReason::InsufficientVram)
        );
        assert_eq!(sched.route(workload), ExecutionTarget::Local);
    }

    #[test]
    fn refuses_missing_capability_rights() {
        let mut sched =
            X9OffloadScheduler::new(LocalNodeProfile::thin_client(), OffloadPolicy::PreferFastest);
        let mut build_only = rtx3070_x17(200);
        build_only.cap_rights_mask = CAP_RIGHT_X9_OFFLOAD | CAP_RIGHT_CARGO_BUILD;
        sched.graft_peer(build_only);

        let llm = ComputeWorkload::ZebraLlmInference {
            vram_mb: 6144,
            tokens: 256,
        };
        assert_eq!(
            sched.evaluate_peer(&build_only, llm),
            Err(PeerRefusalReason::InsufficientRights)
        );
        assert_eq!(sched.route(llm), ExecutionTarget::Local);

        // Same peer IS eligible for a cargo build job.
        let build = ComputeWorkload::CargoBuildJob { crates_count: 32 };
        assert_eq!(sched.route(build), ExecutionTarget::RemotePeer(200));
    }

    #[test]
    fn refuses_zero_compute_capacity_peer() {
        let sched =
            X9OffloadScheduler::new(LocalNodeProfile::thin_client(), OffloadPolicy::PreferFastest);
        let mut no_gpu = server_build_pod(500);
        no_gpu.cap_rights_mask = CAP_RIGHT_ALL_COMPUTE;
        no_gpu.free_vram_mb = 8192;
        no_gpu.gpu_score = 0;

        let llm = ComputeWorkload::ZebraLlmInference {
            vram_mb: 4096,
            tokens: 128,
        };
        assert_eq!(
            sched.evaluate_peer(&no_gpu, llm),
            Err(PeerRefusalReason::NoComputeCapacity)
        );

        let mut no_cpu = rtx3070_x17(501);
        no_cpu.cpu_cores_free = 0;
        let build = ComputeWorkload::CargoBuildJob { crates_count: 16 };
        assert_eq!(
            sched.evaluate_peer(&no_cpu, build),
            Err(PeerRefusalReason::NoComputeCapacity)
        );
    }

    #[test]
    fn battery_peer_avoided_under_prefer_ac_only() {
        let mut sched =
            X9OffloadScheduler::new(LocalNodeProfile::thin_client(), OffloadPolicy::PreferAcOnly);
        let mut laptop_peer = rtx3070_x17(888);
        laptop_peer.on_battery = true;
        sched.graft_peer(laptop_peer);

        let workload = ComputeWorkload::ZebraLlmInference {
            vram_mb: 6144,
            tokens: 512,
        };
        assert_eq!(
            sched.evaluate_peer(&laptop_peer, workload),
            Err(PeerRefusalReason::OnBattery)
        );
        // Never drains another unplugged laptop under PreferAcOnly.
        assert_eq!(sched.route(workload), ExecutionTarget::Local);
    }

    #[test]
    fn battery_peer_penalized_under_prefer_fastest() {
        let local = LocalNodeProfile {
            free_vram_mb: 4096,
            gpu_score: 500,
            cpu_cores_free: 8,
            queue_depth: 0,
            on_battery: false,
        };
        let mut sched = X9OffloadScheduler::new(local, OffloadPolicy::PreferFastest);

        let mut fast_battery_peer = rtx3070_x17(1);
        fast_battery_peer.gpu_score = 12_000;
        fast_battery_peer.on_battery = true;
        sched.graft_peer(fast_battery_peer);

        // Local fits VRAM -> battery peer is heavily penalized so local wins.
        let medium = ComputeWorkload::PolyamourPathTrace {
            vram_mb: 2048,
            samples: 128,
        };
        assert_eq!(sched.route(medium), ExecutionTarget::Local);

        // Adding a slower AC peer -> AC peer beats the faster battery peer.
        let mut modest_ac_peer = rtx3070_x17(2);
        modest_ac_peer.gpu_score = 4000;
        modest_ac_peer.on_battery = false;
        sched.graft_peer(modest_ac_peer);

        assert_eq!(sched.route(medium), ExecutionTarget::RemotePeer(2));
    }

    #[test]
    fn local_only_airgap_mode_never_offloads() {
        let mut sched =
            X9OffloadScheduler::new(LocalNodeProfile::thin_client(), OffloadPolicy::LocalOnly);
        let peer = rtx3070_x17(3070);
        sched.graft_peer(peer);

        let workload = ComputeWorkload::ZebraLlmInference {
            vram_mb: 6144,
            tokens: 1024,
        };
        assert_eq!(
            sched.evaluate_peer(&peer, workload),
            Err(PeerRefusalReason::PolicyLocalOnly)
        );
        assert_eq!(sched.route(workload), ExecutionTarget::Local);

        let outcome = sched.submit_job(workload, 0, 10_000_000);
        assert_eq!(outcome, DispatchOutcome::RunLocal { job_id: 1 });
        assert_eq!(sched.active_lease_count(), 0);
        assert_eq!(sched.stats().jobs_local, 1);
        assert_eq!(sched.stats().jobs_offloaded, 0);
    }

    #[test]
    fn tiny_workload_high_rtt_stays_local() {
        let local = LocalNodeProfile {
            free_vram_mb: 2048,
            gpu_score: 400,
            cpu_cores_free: 4,
            queue_depth: 0,
            on_battery: false,
        };
        let mut sched = X9OffloadScheduler::new(local, OffloadPolicy::PreferFastest);
        let mut distant = rtx3070_x17(3070);
        distant.rtt_us = 25_000; // 25 ms RTT
        sched.graft_peer(distant);

        let tiny = ComputeWorkload::ZebraLlmInference {
            vram_mb: 16,
            tokens: 1,
        };
        assert_eq!(sched.route(tiny), ExecutionTarget::Local);
    }

    #[test]
    fn mid_job_peer_disconnect_revokes_all_leases_and_requeues_local() {
        let mut sched =
            X9OffloadScheduler::new(LocalNodeProfile::thin_client(), OffloadPolicy::PreferFastest);
        sched.graft_peer(rtx3070_x17(3070));
        sched.graft_peer(server_build_pod(9000));

        // Submit 3 GPU jobs to RTX 3070 and 1 build job to Server pod.
        let j1 = sched.submit_job(
            ComputeWorkload::ZebraLlmInference {
                vram_mb: 2048,
                tokens: 256,
            },
            1_000,
            60_000_000,
        );
        let j2 = sched.submit_job(
            ComputeWorkload::PolyamourPathTrace {
                vram_mb: 2048,
                samples: 128,
            },
            2_000,
            60_000_000,
        );
        let j3 = sched.submit_job(
            ComputeWorkload::SplicyVideoEncode {
                width: 1920,
                height: 1080,
            },
            3_000,
            60_000_000,
        );
        let j4 = sched.submit_job(
            ComputeWorkload::CargoBuildJob { crates_count: 48 },
            4_000,
            60_000_000,
        );

        let lease1 = match j1 {
            DispatchOutcome::Offloaded { lease, .. } => lease,
            _ => panic!("expected offload for j1"),
        };
        assert!(matches!(j2, DispatchOutcome::Offloaded { .. }));
        assert!(matches!(j3, DispatchOutcome::Offloaded { .. }));
        assert!(matches!(
            j4,
            DispatchOutcome::Offloaded {
                lease: OffloadLease { peer_id: 9000, .. },
                ..
            }
        ));
        assert_eq!(sched.active_lease_count(), 4);

        // Simulate abrupt mid-job LAN disconnect of RTX 3070.
        let fallbacks = sched.on_peer_disconnect(3070);
        assert_eq!(
            fallbacks,
            vec![
                FallbackAction::RequeueLocal(1),
                FallbackAction::RequeueLocal(2),
                FallbackAction::RequeueLocal(3),
            ]
        );

        // Zero lost jobs; peer pruned; server pod lease untouched.
        assert!(sched.peer(3070).is_none());
        assert_eq!(sched.active_lease_count(), 1);
        assert!(sched.active_lease(4).is_some());
        assert_eq!(sched.stats().leases_revoked, 3);
        assert_eq!(sched.stats().local_fallbacks, 3);

        // Stale completion from disconnected peer must be rejected.
        assert!(!sched.complete_lease(lease1.job_id, lease1.generation));
    }

    #[test]
    fn expired_lease_cleanup_requeues_local_and_restores_capacity() {
        let mut sched =
            X9OffloadScheduler::new(LocalNodeProfile::thin_client(), OffloadPolicy::PreferFastest);
        sched.graft_peer(rtx3070_x17(3070));

        let _ = sched.submit_job(
            ComputeWorkload::ZebraLlmInference {
                vram_mb: 3072,
                tokens: 256,
            },
            1_000,
            5_000, // expires at 6_000
        );
        let _ = sched.submit_job(
            ComputeWorkload::ZebraLlmInference {
                vram_mb: 2048,
                tokens: 256,
            },
            1_000,
            20_000, // expires at 21_000
        );

        assert_eq!(sched.peer(3070).unwrap().free_vram_mb, 8192 - 3072 - 2048);
        assert_eq!(sched.peer(3070).unwrap().queue_depth, 2);

        // Advance time to 10_000: only job 1 has expired.
        let expired = sched.prune_expired_leases(10_000);
        assert_eq!(expired, vec![FallbackAction::RequeueLocal(1)]);
        assert_eq!(sched.active_lease_count(), 1);
        assert!(sched.active_lease(1).is_none());
        assert!(sched.active_lease(2).is_some());

        // Peer VRAM and queue depth restored for job 1.
        assert_eq!(sched.peer(3070).unwrap().free_vram_mb, 8192 - 2048);
        assert_eq!(sched.peer(3070).unwrap().queue_depth, 1);
        assert_eq!(sched.stats().leases_expired, 1);
        assert_eq!(sched.stats().local_fallbacks, 1);
    }

    #[test]
    fn lease_completion_and_renewal_generation_check() {
        let mut sched =
            X9OffloadScheduler::new(LocalNodeProfile::thin_client(), OffloadPolicy::PreferFastest);
        sched.graft_peer(rtx3070_x17(3070));

        let lease = match sched.submit_job(
            ComputeWorkload::ZebraLlmInference {
                vram_mb: 4096,
                tokens: 512,
            },
            1_000,
            5_000,
        ) {
            DispatchOutcome::Offloaded { lease, .. } => lease,
            _ => panic!("expected offload"),
        };

        // Wrong generation cannot renew.
        assert!(sched
            .renew_lease(lease.job_id, lease.generation + 99, 2_000, 10_000)
            .is_none());

        // Matching generation renews expiry.
        let renewed = sched
            .renew_lease(lease.job_id, lease.generation, 2_000, 10_000)
            .expect("renewal should succeed");
        assert_eq!(renewed.expires_us, 12_000);

        // Wrong generation cannot complete.
        assert!(!sched.complete_lease(lease.job_id, lease.generation + 1));

        // Matching generation completes and restores VRAM + queue depth.
        assert!(sched.complete_lease(lease.job_id, lease.generation));
        assert_eq!(sched.active_lease_count(), 0);
        assert_eq!(sched.peer(3070).unwrap().free_vram_mb, 8192);
        assert_eq!(sched.peer(3070).unwrap().queue_depth, 0);
        assert_eq!(sched.stats().leases_completed, 1);

        // Duplicate completion rejected.
        assert!(!sched.complete_lease(lease.job_id, lease.generation));
    }

    #[test]
    fn load_balancing_across_multiple_lan_pods_and_vram_accounting() {
        let mut sched =
            X9OffloadScheduler::new(LocalNodeProfile::thin_client(), OffloadPolicy::PreferFastest);
        sched.graft_peer(rtx3070_x17(10));
        sched.graft_peer(rtx3070_x17(20));

        let llm_8b = ComputeWorkload::ZebraLlmInference {
            vram_mb: 6144,
            tokens: 512,
        };

        // First job goes to node 10 (deterministic lower node_id tie-breaker).
        let o1 = sched.submit_job(llm_8b, 100, 10_000);
        assert!(matches!(
            o1,
            DispatchOutcome::Offloaded {
                lease: OffloadLease { peer_id: 10, .. },
                ..
            }
        ));

        // Node 10 now only has 2048 MiB free -> second 6144 MiB job routes to node 20.
        let o2 = sched.submit_job(llm_8b, 200, 10_000);
        assert!(matches!(
            o2,
            DispatchOutcome::Offloaded {
                lease: OffloadLease { peer_id: 20, .. },
                ..
            }
        ));

        // Both pods now have 2048 MiB free -> third 6144 MiB job falls back to Local.
        let o3 = sched.submit_job(llm_8b, 300, 10_000);
        assert_eq!(o3, DispatchOutcome::RunLocal { job_id: 3 });
    }

    #[test]
    fn hotswap_policy_and_peer_telemetry_live() {
        let mut sched =
            X9OffloadScheduler::new(LocalNodeProfile::thin_client(), OffloadPolicy::LocalOnly);
        let mut peer = rtx3070_x17(3070);
        sched.graft_peer(peer);

        let llm = ComputeWorkload::ZebraLlmInference {
            vram_mb: 6144,
            tokens: 512,
        };
        assert_eq!(sched.route(llm), ExecutionTarget::Local);

        // Live policy hotswap without Reboot.
        sched.hotswap_policy(OffloadPolicy::PreferAcOnly);
        assert_eq!(sched.policy(), OffloadPolicy::PreferAcOnly);
        assert_eq!(sched.stats().policy_hotswaps, 1);
        assert_eq!(sched.route(llm), ExecutionTarget::RemotePeer(3070));

        // Peer transitions to battery -> hotswap telemetry via graft_peer.
        peer.on_battery = true;
        sched.graft_peer(peer);
        assert_eq!(sched.peer_count(), 1);
        assert_eq!(sched.route(llm), ExecutionTarget::Local);

        // Prune peer cleanly.
        let actions = sched.prune_peer(3070);
        assert!(actions.is_empty());
        assert_eq!(sched.peer_count(), 0);
        assert_eq!(sched.stats().peers_pruned, 1);
    }

    #[test]
    fn canonical_terminology_audit() {
        assert_eq!(CANONICAL_TERMINOLOGY, ["graft", "prune", "hotswap", "Reboot"]);
        let banner = X9OffloadScheduler::lifecycle_banner();
        for term in CANONICAL_TERMINOLOGY {
            assert!(
                banner.contains(term),
                "lifecycle banner must include canonical SexOS term: {term}"
            );
        }
        // Verify local profile hotswap works without Reboot.
        let mut sched =
            X9OffloadScheduler::new(LocalNodeProfile::thin_client(), OffloadPolicy::PreferFastest);
        let docked = LocalNodeProfile {
            free_vram_mb: 16_384,
            gpu_score: 12_000,
            cpu_cores_free: 16,
            queue_depth: 0,
            on_battery: false,
        };
        sched.hotswap_local_profile(docked);
        assert_eq!(sched.local_profile(), docked);
    }
}
