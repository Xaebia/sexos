// SPDX-License-Identifier: GPL-3.0-only
#![no_main]

extern crate alloc;

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;
use libfuzzer_sys::fuzz_target;

// ---------------------------------------------------------------------------
// Wave 41 L10: SXSX v1 Binary Capsule, QuiesceGate & Multi-Server Coordinator
//   - crates/sex-hotswap/src/sxsx_capsule.rs
//   - crates/sex-hotswap/src/quiesce_coordinator.rs
// ---------------------------------------------------------------------------

#[allow(dead_code, unused_imports)]
#[path = "../../crates/sex-hotswap/src/sxsx_capsule.rs"]
mod sxsx_capsule;

#[allow(dead_code, unused_imports)]
#[path = "../../crates/sex-hotswap/src/quiesce_coordinator.rs"]
mod quiesce_coordinator;

use quiesce_coordinator::{
    CanaryHealthProbe, CanarySample, HotswapCoordinator, HotswapTransaction, ServerNode,
    ServerSwapTarget, SimulatedFault, SimulatedHotswapBackend, TransactionOutcome,
    DEFAULT_REQUIRED_INVARIANTS,
};
use sxsx_capsule::{
    decode_capsule, decode_capsule_unverified_caps, encode_capsule, hash_capability_set, sha256,
    CapsuleError, GateError, GatePhase, IpcIngressDecision, QuiesceGate, ServerGeneration,
    SwapTarget, SxsxCapsule, SHA256_DIGEST_LEN, SXSX_HEADER_LEN,
};

const MAX_INPUT_LEN: usize = 8192;

struct ByteCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> &'a [u8] {
        &self.data[self.pos..]
    }

    fn next_u8(&mut self) -> u8 {
        if self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            b
        } else {
            0
        }
    }

    fn next_bool(&mut self) -> bool {
        (self.next_u8() & 1) != 0
    }

    fn next_u16(&mut self) -> u16 {
        u16::from_le_bytes([self.next_u8(), self.next_u8()])
    }

    fn next_u32(&mut self) -> u32 {
        u32::from_le_bytes([
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
        ])
    }

    fn next_u64(&mut self) -> u64 {
        u64::from_le_bytes([
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
        ])
    }

    fn next_bytes(&mut self, max_len: usize) -> &'a [u8] {
        let avail = self.data.len().saturating_sub(self.pos);
        let len = (self.next_u8() as usize).min(max_len).min(avail);
        let slice = &self.data[self.pos..self.pos + len];
        self.pos += len;
        slice
    }
}

/// Apply fuzzed byte mutations to a wire buffer.
fn apply_mutations(buf: &mut [u8], mutations: &[u8]) {
    if buf.is_empty() {
        return;
    }
    for (i, &m) in mutations.iter().enumerate() {
        let idx = (usize::from(m) + i * 17) % buf.len();
        buf[idx] ^= m | 1;
    }
}

/// Mode 0: `SXSX` v1 binary capsule encode/decode, capability digest, tamper, & truncation fuzzing.
fn fuzz_sxsx_capsule_wire(c: &mut ByteCursor<'_>) {
    let raw = c.remaining();
    let _ = decode_capsule_unverified_caps(raw, u32::MAX);

    let cap_count = usize::from(c.next_u8() % 8) + 1;
    let mut caps = Vec::with_capacity(cap_count);
    for _ in 0..cap_count {
        caps.push(c.next_u64());
    }
    let cap_hash = hash_capability_set(&caps);

    // Order-independence and deduplication invariant for capability set hashing.
    let mut reversed_caps = caps.clone();
    reversed_caps.reverse();
    reversed_caps.push(caps[0]);
    assert_eq!(
        cap_hash,
        hash_capability_set(&reversed_caps),
        "hash_capability_set must be order- and duplicate-independent"
    );

    let service_id = c.next_u64();
    let pd_id = c.next_u32();
    let epoch = c.next_u64();
    let writer_ver = u32::from(c.next_u8() % 6) + 1;
    let min_reader_ver = u32::from(c.next_u8() % 6) + 1;
    let reader_ver = u32::from(c.next_u8() % 6) + 1;

    let mut capsule = SxsxCapsule::new(
        service_id,
        pd_id,
        epoch,
        writer_ver,
        min_reader_ver,
        cap_hash,
    );

    let section_count = usize::from(c.next_u8() % 8);
    for _ in 0..section_count {
        let tag = c.next_u16();
        let payload = c.next_bytes(64).to_vec();
        capsule
            .push_section(tag, payload)
            .expect("bounded TLV push must succeed");
    }

    let wire = encode_capsule(&capsule).expect("valid SXSX capsule must encode");
    assert_eq!(
        capsule.encoded_len(),
        Ok(wire.len()),
        "encoded_len must match serialized wire length"
    );

    // Schema compatibility & round-trip equality check.
    match decode_capsule(&wire, reader_ver, &cap_hash) {
        Ok(decoded) => {
            assert!(reader_ver >= min_reader_ver);
            assert_eq!(capsule, decoded);
            let reencoded = encode_capsule(&decoded).expect("re-encode must succeed");
            assert_eq!(wire, reencoded);
        }
        Err(CapsuleError::IncompatibleSchema {
            reader_ver: rv,
            min_required,
        }) => {
            assert!(rv < min_required);
            assert_eq!(rv, reader_ver);
            assert_eq!(min_required, min_reader_ver);
        }
        Err(other) => panic!("unexpected decode error on valid SXSX capsule: {other:?}"),
    }

    // Zero capability-inflation invariant: flipping any bit in expected capability hash MUST fail.
    let mut inflated_cap_hash = cap_hash;
    inflated_cap_hash[usize::from(c.next_u8()) % SHA256_DIGEST_LEN] ^= 0x01;
    if reader_ver >= min_reader_ver {
        assert!(
            matches!(
                decode_capsule(&wire, reader_ver, &inflated_cap_hash),
                Err(CapsuleError::CapabilityInflationMismatch { .. })
            ),
            "mismatched capability_mask_hash must be refused"
        );
    }

    // 1. Tamper without recomputing SHA-256 -> must fail integrity verification.
    let mutations = c.next_bytes(24);
    let mut tampered = wire.clone();
    apply_mutations(&mut tampered, mutations);
    if tampered != wire {
        assert!(
            decode_capsule_unverified_caps(&tampered, u32::MAX).is_err(),
            "tampered SXSX capsule without recomputed SHA-256 must fail"
        );
    }

    // 2. Mutate body AND recompute SHA-256 trailer to exercise deep header/TLV validation.
    if wire.len() > SXSX_HEADER_LEN + SHA256_DIGEST_LEN {
        let mut deep = wire.clone();
        let body_len = deep.len() - SHA256_DIGEST_LEN;
        apply_mutations(&mut deep[4..body_len], mutations);
        let new_digest = sha256(&deep[..body_len]);
        deep[body_len..].copy_from_slice(&new_digest);
        let _ = decode_capsule_unverified_caps(&deep, reader_ver);
    }

    // 3. Truncation & trailing-byte checks.
    let trunc = usize::from(c.next_u16()) % wire.len();
    assert!(
        decode_capsule_unverified_caps(&wire[..trunc], u32::MAX).is_err(),
        "truncated SXSX capsule must fail"
    );

    let mut extra = wire;
    extra.push(c.next_u8());
    assert!(
        decode_capsule_unverified_caps(&extra, u32::MAX).is_err(),
        "SXSX capsule with trailing byte must fail"
    );
}

/// Verifies strict FIFO sequence monotonicity of replayed held IPC calls.
fn assert_fifo_monotonic(calls: &[sxsx_capsule::HeldIpcCall]) {
    for pair in calls.windows(2) {
        assert!(
            pair[0].seq < pair[1].seq,
            "held IPC replay violated strict FIFO order: {} >= {}",
            pair[0].seq,
            pair[1].seq
        );
    }
}

/// Mode 1: `QuiesceGate` state-machine, held-IPC FIFO queue, & rollback fuzzing.
fn fuzz_quiesce_gate_fsm(c: &mut ByteCursor<'_>) {
    let cap_hash = hash_capability_set(&[0x1001, 0x2002, u64::from(c.next_u16())]);
    let initial = ServerGeneration {
        service_id: u64::from(c.next_u16()).max(1),
        pd_id: u32::from(c.next_u8()).max(1),
        generation_epoch: 1,
        schema_ver: 2,
        capability_mask_hash: cap_hash,
        elf_digest: sha256(&[c.next_u8(); 8]),
    };

    let max_drain_us = u64::from(c.next_u16() % 4_000) + 100;
    let max_held = usize::from(c.next_u8() % 16) + 2;
    let mut gate = QuiesceGate::new(initial, max_drain_us, max_held);

    let mut in_flight_ids: Vec<u64> = Vec::new();
    let mut next_call_id: u64 = 1;
    let mut now_us: u64 = 1_000;

    let steps = usize::from(c.next_u8() % 40) + 8;
    for _ in 0..steps {
        now_us = now_us.saturating_add(u64::from(c.next_u16() % 1_500) + 1);
        match c.next_u8() % 9 {
            0 => {
                // Incoming IPC call.
                let call_id = next_call_id;
                next_call_id = next_call_id.saturating_add(1);
                let payload = c.next_bytes(32).to_vec();
                let res = gate.on_ipc_call(
                    u32::from(c.next_u8()) + 1,
                    call_id,
                    u32::from(c.next_u8()),
                    payload,
                    now_us,
                );
                match res {
                    Ok(IpcIngressDecision::DispatchNow { .. }) => {
                        assert_eq!(gate.phase(), GatePhase::Running);
                        in_flight_ids.push(call_id);
                    }
                    Ok(IpcIngressDecision::Held { queue_depth, .. }) => {
                        assert_ne!(gate.phase(), GatePhase::Running);
                        assert!(queue_depth <= max_held);
                    }
                    Err(GateError::QueueOverflow { capacity }) => {
                        assert_eq!(capacity, max_held);
                        assert_eq!(gate.held_count(), max_held);
                    }
                    Err(_) => {}
                }
            }
            1 => {
                // Complete an in-flight IPC call.
                if !in_flight_ids.is_empty() {
                    let idx = usize::from(c.next_u8()) % in_flight_ids.len();
                    let cid = in_flight_ids.swap_remove(idx);
                    let prev_phase = gate.phase();
                    let res = gate.on_ipc_complete(cid, now_us);
                    assert!(res.is_ok());
                    if prev_phase == GatePhase::Draining && in_flight_ids.is_empty() {
                        assert_eq!(gate.phase(), GatePhase::Quiesced);
                    }
                } else {
                    let _ = gate.on_ipc_complete(c.next_u64(), now_us);
                }
            }
            2 => {
                // Begin quiesce.
                let res = gate.begin_quiesce(now_us);
                if let Ok(phase) = res {
                    if in_flight_ids.is_empty() {
                        assert_eq!(phase, GatePhase::Quiesced);
                    } else {
                        assert_eq!(phase, GatePhase::Draining);
                    }
                }
            }
            3 => {
                // Poll drain progress (may trigger DrainTimeout).
                let _ = gate.poll_drain(now_us);
            }
            4 => {
                // Abort drain & replay held calls in strict FIFO order.
                if let Ok(replayed) = gate.abort_drain_and_replay() {
                    assert_eq!(gate.phase(), GatePhase::Running);
                    assert_eq!(gate.held_count(), 0);
                    assert_fifo_monotonic(&replayed);
                }
            }
            5 => {
                // Attempt hydrate (valid, capability-inflated, or tampered).
                let active = gate.active_generation().clone();
                let mut cap = SxsxCapsule::new(
                    active.service_id,
                    active.pd_id,
                    active.generation_epoch,
                    active.schema_ver,
                    1,
                    active.capability_mask_hash,
                );
                let _ = cap.push_section(1, c.next_bytes(24).to_vec());
                let mut wire = encode_capsule(&cap).expect("valid gate capsule must encode");

                let mut target_cap_hash = active.capability_mask_hash;
                let variant = c.next_u8() % 4;
                if variant == 1 {
                    // Capability inflation attempt -> MUST be refused!
                    target_cap_hash[0] ^= 0x80;
                } else if variant == 2 && !wire.is_empty() {
                    // Tampered capsule bytes -> MUST fail!
                    let last = wire.len() - 1;
                    wire[last] ^= 0xFF;
                }

                let target = SwapTarget {
                    target_elf_digest: sha256(&[c.next_u8(); 16]),
                    target_schema_ver: active.schema_ver,
                    target_capability_mask_hash: target_cap_hash,
                };
                let prev_phase = gate.phase();
                let res = gate.begin_hydrate(wire, target);
                if prev_phase == GatePhase::Quiesced && variant == 1 {
                    assert_eq!(
                        res,
                        Err(GateError::CapabilityInflationRefused),
                        "QuiesceGate must refuse capability inflation"
                    );
                } else if prev_phase == GatePhase::Quiesced && variant == 2 {
                    assert!(res.is_err());
                } else if prev_phase == GatePhase::Quiesced && variant != 1 && variant != 2 {
                    assert!(res.is_ok());
                    assert_eq!(gate.phase(), GatePhase::Hydrating);
                }
            }
            6 => {
                // Commit swap (health_ok = true or false).
                let health_ok = c.next_bool();
                let prev_epoch = gate.active_generation().generation_epoch;
                let prev_phase = gate.phase();
                match gate.commit_swap_and_replay(health_ok) {
                    Ok(replayed) => {
                        assert_eq!(prev_phase, GatePhase::Hydrating);
                        assert!(health_ok);
                        assert_eq!(gate.phase(), GatePhase::Running);
                        assert_eq!(
                            gate.active_generation().generation_epoch,
                            prev_epoch.saturating_add(1)
                        );
                        assert_fifo_monotonic(&replayed);
                    }
                    Err(GateError::HealthCheckFailed { .. }) => {
                        assert_eq!(gate.phase(), GatePhase::RollingBack);
                    }
                    Err(_) => {}
                }
            }
            7 => {
                // Fail hydrate -> transitions Hydrating -> RollingBack.
                let _ = gate.fail_hydrate(u32::from(c.next_u16()));
            }
            _ => {
                // Complete rollback & replay held calls in strict FIFO order.
                if let Ok(rb) = gate.complete_rollback_and_replay() {
                    assert_eq!(gate.phase(), GatePhase::Running);
                    assert_eq!(gate.held_count(), 0);
                    assert_eq!(gate.active_generation(), &rb.restored_generation);
                    assert_fifo_monotonic(&rb.replayed_calls);
                }
            }
        }
    }
    let _ = gate.stats();
}

/// Mode 2: `HotswapCoordinator` arbitrary dependency DAGs, topological sort, & atomic rollback.
fn fuzz_coordinator_dag_and_tx(c: &mut ByteCursor<'_>) {
    // Part A: Arbitrary dependency graph (may include cycles, self-loops, unknown deps).
    let mut arb_coord = HotswapCoordinator::new();
    let names = [
        "collar",
        "sexdrive",
        "sexfiles",
        "sexnet",
        "sexbell",
        "sexdisplay",
        "silk-shell",
    ];
    let n = usize::from(c.next_u8() % 6) + 2;
    for i in 0..n {
        let dep_count = usize::from(c.next_u8() % 3);
        let mut deps = Vec::with_capacity(dep_count);
        for _ in 0..dep_count {
            let d = usize::from(c.next_u8() % (n as u8 + 1));
            if d < n {
                deps.push(String::from(names[d]));
            } else {
                deps.push(String::from("missing-dep"));
            }
        }
        let node = ServerNode::new(
            names[i],
            deps,
            1,
            [i as u8; 32],
            u32::from(c.next_u8() % 16),
            c.next_bytes(16).to_vec(),
        );
        let _ = arb_coord.register_server(node);
    }

    if let Ok(order) = arb_coord.topological_order() {
        assert_eq!(order.len(), arb_coord.server_count());
        let mut pos_map = BTreeMap::new();
        for (idx, id) in order.iter().enumerate() {
            pos_map.insert(id.as_str(), idx);
        }
        for id in &order {
            if let Some(node) = arb_coord.server(id) {
                let my_pos = pos_map[id.as_str()];
                for dep in &node.dependencies {
                    let dep_pos = pos_map[dep.as_str()];
                    assert!(
                        dep_pos < my_pos,
                        "dependency '{dep}' must precede '{id}' in topological order"
                    );
                }
            }
        }
    }

    // Part B: Guaranteed acyclic DAG (edges only from lower index -> higher index) + transaction & rollback.
    let mut dag_coord = HotswapCoordinator::new();
    let mut pre_state: BTreeMap<&str, (u64, [u8; 32], Vec<u8>)> = BTreeMap::new();
    for i in 0..n {
        let mut deps = Vec::new();
        for j in 0..i {
            if c.next_bool() {
                deps.push(String::from(names[j]));
            }
        }
        let digest = [0x10u8.wrapping_add(i as u8); 32];
        let payload = c.next_bytes(24).to_vec();
        let gen = u64::from(c.next_u8() % 4) + 1;
        let clients = u32::from(c.next_u8() % 32);
        pre_state.insert(names[i], (gen, digest, payload.clone()));
        dag_coord
            .register_server(ServerNode::new(names[i], deps, gen, digest, clients, payload))
            .expect("acyclic server registration must succeed");
    }

    let budget_us = u64::from(c.next_u16() % 5_000) + 100;
    let mut tx = HotswapTransaction::new(u64::from(c.next_u16()) + 1).with_quiesce_budget_us(budget_us);
    let mut backend = SimulatedHotswapBackend::new();

    for i in 0..n {
        if c.next_bool() || i == 0 {
            let (pre_gen, _, _) = &pre_state[names[i]];
            let probe = CanaryHealthProbe::new(
                u64::from(c.next_u16() % 3_000) + 100,
                true,
                DEFAULT_REQUIRED_INVARIANTS,
            );
            tx = tx.add_target(
                ServerSwapTarget::new(
                    names[i],
                    pre_gen + 1,
                    [0xA0u8.wrapping_add(i as u8); 32],
                )
                .with_canary_probe(probe),
            );
        }

        // Inject deterministic fault into some servers.
        match c.next_u8() % 8 {
            0 => backend.inject_fault(names[i], SimulatedFault::QuiesceLatencyUs(budget_us + 500)),
            1 => backend.inject_fault(names[i], SimulatedFault::CorruptExportedCapsule),
            2 => backend.inject_fault(names[i], SimulatedFault::BinarySwapFailure),
            3 => backend.inject_fault(names[i], SimulatedFault::HydrationFailure),
            4 => backend.inject_fault(
                names[i],
                SimulatedFault::CanarySampleOverride(CanarySample {
                    latency_us: 100,
                    observed_clients: 0,
                    passed_invariants_mask: 0,
                }),
            ),
            _ => {}
        }
    }

    if let Ok(outcome) = dag_coord.execute_transaction(&tx, &mut backend) {
        assert!(
            !outcome.reboot_required(),
            "zero-drop SXSX hotswap/rollback must NEVER require reboot"
        );
        match outcome {
            TransactionOutcome::Committed {
                execution_order,
                total_dropped_clients,
                ..
            } => {
                assert_eq!(total_dropped_clients, 0);
                for sid in &execution_order {
                    let node = dag_coord.server(sid).expect("committed server exists");
                    let (pre_gen, _, _) = pre_state[sid.as_str()];
                    assert_eq!(node.generation, pre_gen + 1);
                    assert!(!node.quiesced);
                }
            }
            TransactionOutcome::RolledBack {
                rollback_order,
                journal,
                ..
            } => {
                assert_eq!(rollback_order, journal.rollback_order());
                // Every server must be restored to its exact pre-transaction generation, digest, and payload!
                for (&sid, (pre_gen, pre_digest, pre_payload)) in &pre_state {
                    let node = dag_coord.server(sid).expect("server exists after rollback");
                    assert_eq!(node.generation, *pre_gen);
                    assert_eq!(node.binary_digest, *pre_digest);
                    assert_eq!(node.state_payload, *pre_payload);
                    assert!(!node.quiesced);
                }
            }
        }
    }
}

fuzz_target!(|data: &[u8]| {
    if data.is_empty() || data.len() > MAX_INPUT_LEN {
        return;
    }

    // Always feed raw input directly into the SXSX wire decoder.
    let _ = decode_capsule_unverified_caps(data, u32::MAX);
    let _ = decode_capsule(data, 1, &[0u8; SHA256_DIGEST_LEN]);

    let mode = data[0];
    let mut cursor = ByteCursor::new(&data[1..]);

    match mode % 4 {
        0 => fuzz_sxsx_capsule_wire(&mut cursor),
        1 => fuzz_quiesce_gate_fsm(&mut cursor),
        2 => fuzz_coordinator_dag_and_tx(&mut cursor),
        _ => {
            fuzz_sxsx_capsule_wire(&mut cursor);
            fuzz_quiesce_gate_fsm(&mut cursor);
            fuzz_coordinator_dag_and_tx(&mut cursor);
        }
    }
});
