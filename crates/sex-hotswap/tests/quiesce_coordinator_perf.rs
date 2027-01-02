// SPDX-License-Identifier: GPL-3.0-only
//! Correctness, parity, adversarial, and `--release` benchmark suite for
//! `sex_hotswap::quiesce_coordinator`.

extern crate alloc;

use alloc::string::ToString;
use alloc::vec;
use alloc::vec::Vec;
use core::hint::black_box;
use sex_hotswap::quiesce_coordinator::{
    CanaryHealthProbe, CanarySample, CoordinatorError, HotswapBackend, HotswapCoordinator,
    HotswapFailure, HotswapStepError, HotswapTransaction, HydrateResult, QuiesceResult,
    RollbackEntry, ServerNode, ServerSwapTarget, SimulatedFault, SimulatedHotswapBackend,
    SxsxCapsule, TransactionOutcome, DEFAULT_QUIESCE_BUDGET_US, DEFAULT_REQUIRED_INVARIANTS,
    INVARIANT_CAPS_VALID, INVARIANT_IPC_RESPONSIVE, MAX_SERVER_ID_BYTES, MAX_SERVERS,
    SXSX_MAGIC, SXSX_VERSION,
};
use sex_hotswap::sxsx_capsule::MAX_CAPSULE_BYTES;

fn digest(seed: u8) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = seed.wrapping_add(i as u8);
    }
    out
}

/// Reference implementation matching the original multi-hasher CRC-32 formula.
fn reference_checksum(
    magic: [u8; 4],
    version: u16,
    server_id: &str,
    generation: u64,
    binary_digest: &[u8; 32],
    active_clients: u32,
    payload: &[u8],
) -> u32 {
    fn step(crc: u32, bytes: &[u8]) -> u32 {
        let mut h = crc32fast::Hasher::new_with_initial(!crc);
        h.update(bytes);
        !h.finalize()
    }
    let mut crc = 0xFFFF_FFFFu32;
    crc = step(crc, &magic);
    crc = step(crc, &version.to_le_bytes());
    crc = step(crc, &(server_id.len() as u32).to_le_bytes());
    crc = step(crc, server_id.as_bytes());
    crc = step(crc, &generation.to_le_bytes());
    crc = step(crc, binary_digest);
    crc = step(crc, &active_clients.to_le_bytes());
    crc = step(crc, &(payload.len() as u32).to_le_bytes());
    crc = step(crc, payload);
    !crc
}

fn build_layered_dag(layers: usize, width: usize, dup_factor: usize, payload_len: usize) -> HotswapCoordinator {
    let mut coord = HotswapCoordinator::new();
    let payload = vec![0xA5u8; payload_len];
    // Register layers in reverse so topological sort always does real work.
    for layer in (0..layers).rev() {
        for col in (0..width).rev() {
            let id = alloc::format!("l{layer:02}-s{col:02}");
            let mut deps = Vec::new();
            if layer > 0 {
                let d1 = alloc::format!("l{:02}-s{:02}", layer - 1, col);
                let d2 = alloc::format!("l{:02}-s{:02}", layer - 1, (col + 1) % width);
                for _ in 0..dup_factor {
                    deps.push(d1.clone());
                    if width > 1 {
                        deps.push(d2.clone());
                    }
                }
            }
            let node = ServerNode::new(
                id,
                deps,
                1,
                digest((layer * 31 + col) as u8),
                ((layer + 1) * (col + 3)) as u32,
                payload.clone(),
            );
            coord.register_server(node).expect("register layered node");
        }
    }
    coord
}

#[test]
fn crc32_single_hasher_parity_with_chained_reference() {
    let max_id = "x".repeat(MAX_SERVER_ID_BYTES);
    let large_payload: Vec<u8> = (0..65_536u32).map(|i| (i.wrapping_mul(37) >> 3) as u8).collect();
    let cases: &[(&str, u64, u8, u32, &[u8])] = &[
        ("", 0, 0, 0, &[]),
        ("collar", 1, 0x10, 128, b"caps"),
        ("sexdrive", u64::MAX, 0xFF, u32::MAX, &[0u8; 1024]),
        (&max_id, 42, 0x5A, 7, &[1, 2, 3, 4, 5]),
        ("sexdisplay", 99, 0x3C, 256, &large_payload),
    ];
    for &(id, gen, seed, clients, payload) in cases {
        let dig = digest(seed);
        let got = SxsxCapsule::compute_checksum(SXSX_MAGIC, SXSX_VERSION, id, gen, &dig, clients, payload);
        let want = reference_checksum(SXSX_MAGIC, SXSX_VERSION, id, gen, &dig, clients, payload);
        assert_eq!(got, want, "CRC-32 mismatch for id len {}", id.len());
    }
}

#[test]
fn topological_order_lexicographical_tiebreak_dup_edges_and_cache_invalidation() {
    let mut coord = HotswapCoordinator::new();
    // Register with duplicate edges and initially missing dependency.
    coord
        .register_server(ServerNode::new(
            "srv-b",
            vec!["srv-a".to_string(), "srv-a".to_string()],
            1,
            digest(2),
            5,
            vec![],
        ))
        .expect("register srv-b");
    assert_eq!(
        coord.topological_order(),
        Err(CoordinatorError::UnknownDependency {
            server: "srv-b".to_string(),
            missing_dependency: "srv-a".to_string(),
        })
    );

    // Adding the missing dependency must resolve the earlier failure.
    coord
        .register_server(ServerNode::new("srv-a", vec![], 1, digest(1), 5, vec![]))
        .expect("register srv-a");
    coord
        .register_server(ServerNode::new(
            "srv-c",
            vec!["srv-a".to_string(), "srv-a".to_string()],
            1,
            digest(3),
            5,
            vec![],
        ))
        .expect("register srv-c");
    assert_eq!(
        coord.topological_order().expect("valid DAG"),
        vec!["srv-a", "srv-b", "srv-c"]
    );

    // Run a transaction to warm any internal topological cache.
    let mut backend = SimulatedHotswapBackend::new();
    let tx = HotswapTransaction::new(1)
        .add_target(ServerSwapTarget::new("srv-c", 2, digest(0x30)))
        .add_target(ServerSwapTarget::new("srv-a", 2, digest(0x10)));
    let out = coord.execute_transaction(&tx, &mut backend).expect("commit");
    assert!(out.is_committed());

    // Register a new root whose name sorts BEFORE "srv-a": cache must invalidate.
    coord
        .register_server(ServerNode::new("aa-root", vec![], 1, digest(9), 1, vec![]))
        .expect("register aa-root");
    assert_eq!(
        coord.topological_order().expect("invalidated DAG"),
        vec!["aa-root", "srv-a", "srv-b", "srv-c"]
    );

    // Registering a self-loop after a valid sort must fail cycle detection.
    coord
        .register_server(ServerNode::new(
            "zz-loop",
            vec!["zz-loop".to_string()],
            1,
            digest(10),
            0,
            vec![],
        ))
        .expect("register zz-loop");
    assert_eq!(
        coord.topological_order(),
        Err(CoordinatorError::DependencyCycle {
            involved_servers: vec!["zz-loop".to_string()],
        })
    );
}

#[test]
fn plan_transaction_error_precedence_and_bitset_boundaries() {
    let mut coord = HotswapCoordinator::new();
    for i in 0..MAX_SERVERS {
        coord
            .register_server(ServerNode::new(
                alloc::format!("s{i:04}"),
                vec![],
                if i == 100 { u64::MAX } else { 1 },
                digest(i as u8),
                1,
                vec![],
            ))
            .expect("register");
    }

    // Zero budget takes precedence over empty targets.
    assert_eq!(
        coord.plan_transaction_order(&HotswapTransaction::new(1).with_quiesce_budget_us(0)),
        Err(CoordinatorError::InvalidQuiesceBudget)
    );
    assert_eq!(
        coord.plan_transaction_order(&HotswapTransaction::new(2)),
        Err(CoordinatorError::EmptyTransaction)
    );

    // Test duplicate detection across u64 bitset word boundaries (0, 63, 64, 127, 4095).
    for slot in [0usize, 63, 64, 127, MAX_SERVERS - 1] {
        let name = alloc::format!("s{slot:04}");
        let tx = HotswapTransaction::new(10)
            .add_target(ServerSwapTarget::new(name.clone(), 2, digest(1)))
            .add_target(ServerSwapTarget::new(name.clone(), 3, digest(2)));
        assert_eq!(
            coord.plan_transaction_order(&tx),
            Err(CoordinatorError::DuplicateTransactionTarget(name))
        );
    }

    // u64::MAX cannot wrap or re-install u64::MAX.
    let wrap_tx = HotswapTransaction::new(11)
        .add_target(ServerSwapTarget::new("s0100", u64::MAX, digest(1)));
    assert_eq!(
        coord.plan_transaction_order(&wrap_tx),
        Err(CoordinatorError::NonMonotonicGeneration {
            server_id: "s0100".to_string(),
            current_generation: u64::MAX,
            target_generation: u64::MAX,
        })
    );

    // Warm cache via a real subset commit, then verify subset order.
    let mut backend = SimulatedHotswapBackend::new();
    let subset = HotswapTransaction::new(12)
        .add_target(ServerSwapTarget::new("s4095", 2, digest(9)))
        .add_target(ServerSwapTarget::new("s0064", 2, digest(8)))
        .add_target(ServerSwapTarget::new("s0000", 2, digest(7)))
        .add_target(ServerSwapTarget::new("s0063", 2, digest(6)));
    let out = coord.execute_transaction(&subset, &mut backend).expect("subset commit");
    match out {
        TransactionOutcome::Committed { execution_order, .. } => {
            assert_eq!(execution_order, vec!["s0000", "s0063", "s0064", "s4095"]);
        }
        other => panic!("expected Committed, got {other:?}"),
    }
    assert_eq!(coord.server("s0000").expect("s0000").generation, 2);
    assert_eq!(coord.server("s0001").expect("s0001").generation, 1);
    assert_eq!(coord.server("s4095").expect("s4095").generation, 2);
}

#[test]
fn execute_transaction_quiesce_overflow_saturates_and_hydrate_mismatch_rolls_back() {
    let mut coord = HotswapCoordinator::new();
    coord
        .register_server(ServerNode::new("a", vec![], 1, digest(1), 10, b"pa".to_vec()))
        .expect("a");
    coord
        .register_server(ServerNode::new(
            "b",
            vec!["a".to_string()],
            1,
            digest(2),
            20,
            b"pb".to_vec(),
        ))
        .expect("b");

    let mut backend = SimulatedHotswapBackend::new();
    backend.set_quiesce_us("a", u64::MAX - 2);
    backend.set_quiesce_us("b", u64::MAX - 1);
    let tx = HotswapTransaction::new(77)
        .with_quiesce_budget_us(u64::MAX)
        .add_target(ServerSwapTarget::new("a", 2, digest(11)))
        .add_target(ServerSwapTarget::new("b", 2, digest(12)));
    let out = coord.execute_transaction(&tx, &mut backend).expect("saturating commit");
    match out {
        TransactionOutcome::Committed {
            total_quiesce_us,
            max_server_quiesce_us,
            ..
        } => {
            assert_eq!(total_quiesce_us, u64::MAX);
            assert_eq!(max_server_quiesce_us, u64::MAX - 1);
        }
        other => panic!("expected Committed, got {other:?}"),
    }
    assert_eq!(coord.server("a").expect("a").state_payload, b"pa");
    assert_eq!(coord.server("b").expect("b").state_payload, b"pb");

    // Hydration restoring wrong client count (extra client) must abort and roll back cleanly.
    struct ExtraClientBackend(SimulatedHotswapBackend);
    impl HotswapBackend for ExtraClientBackend {
        fn quiesce(&mut self, s: &ServerNode) -> Result<QuiesceResult, HotswapStepError> {
            self.0.quiesce(s)
        }
        fn resume(&mut self, id: &str) -> Result<(), HotswapStepError> {
            self.0.resume(id)
        }
        fn export_capsule(&mut self, s: &ServerNode) -> Result<SxsxCapsule, HotswapStepError> {
            self.0.export_capsule(s)
        }
        fn swap_binary(&mut self, id: &str, g: u64, d: [u8; 32]) -> Result<(), HotswapStepError> {
            self.0.swap_binary(id, g, d)
        }
        fn hydrate(&mut self, id: &str, c: &SxsxCapsule, g: u64) -> Result<HydrateResult, HotswapStepError> {
            let mut res = self.0.hydrate(id, c, g)?;
            if id == "b" {
                res.restored_clients = res.restored_clients.saturating_add(3);
            }
            Ok(res)
        }
        fn run_canary_probe(&mut self, id: &str, exp: u32) -> Result<CanarySample, HotswapStepError> {
            self.0.run_canary_probe(id, exp)
        }
        fn rollback_server(&mut self, e: &RollbackEntry) -> Result<(), HotswapStepError> {
            self.0.rollback_server(e)
        }
    }

    let mut eb = ExtraClientBackend(SimulatedHotswapBackend::new());
    let tx2 = HotswapTransaction::new(78)
        .add_target(ServerSwapTarget::new("a", 3, digest(21)))
        .add_target(ServerSwapTarget::new("b", 3, digest(22)));
    let out2 = coord.execute_transaction(&tx2, &mut eb).expect("rollback on mismatch");
    match out2 {
        TransactionOutcome::RolledBack {
            failed_server,
            failure,
            rollback_order,
            total_dropped_clients,
            ..
        } => {
            assert_eq!(failed_server, "b");
            assert_eq!(failure, HotswapFailure::ClientsDropped { dropped_clients: 3 });
            assert_eq!(rollback_order, vec!["b", "a"]);
            assert_eq!(total_dropped_clients, 3);
        }
        other => panic!("expected RolledBack, got {other:?}"),
    }
    assert_eq!(coord.server("a").expect("a").generation, 2);
    assert_eq!(coord.server("b").expect("b").generation, 2);
    assert!(!coord.server("a").expect("a").quiesced);
    assert!(!coord.server("b").expect("b").quiesced);
}

#[test]
fn sxsx_capsule_adversarial_tamper_and_bounds() {
    let base = SxsxCapsule::new("collar", 7, digest(0x42), 16, b"state".to_vec());
    assert!(base.verify());

    let mut c = base.clone();
    c.magic = *b"XXXX";
    assert!(!c.verify());

    let mut c = base.clone();
    c.version = 2;
    assert!(!c.verify());

    let mut c = base.clone();
    c.server_id.push('!');
    assert!(!c.verify());

    let mut c = base.clone();
    c.generation += 1;
    assert!(!c.verify());

    let mut c = base.clone();
    c.binary_digest[0] ^= 1;
    assert!(!c.verify());

    let mut c = base.clone();
    c.active_clients += 1;
    assert!(!c.verify());

    let mut c = base.clone();
    c.payload[2] ^= 1;
    assert!(!c.verify());

    let mut c = base.clone();
    c.checksum ^= 1;
    assert!(!c.verify());

    let max_ok = SxsxCapsule::new("z".repeat(MAX_SERVER_ID_BYTES), 1, digest(1), 0, vec![]);
    assert!(max_ok.verify());

    let too_long_id = SxsxCapsule::new("z".repeat(MAX_SERVER_ID_BYTES + 1), 1, digest(1), 0, vec![]);
    assert!(!too_long_id.verify());

    let too_big_payload = SxsxCapsule::new("ok", 1, digest(1), 0, vec![0u8; MAX_CAPSULE_BYTES + 1]);
    assert!(!too_big_payload.verify());
}

#[test]
fn canary_failure_rollback_preserves_state_and_reports_exact_reason() {
    let mut coord = build_layered_dag(4, 2, 1, 128);
    let mut backend = SimulatedHotswapBackend::new();
    backend.inject_fault(
        "l02-s01",
        SimulatedFault::CanarySampleOverride(CanarySample {
            latency_us: 300,
            observed_clients: 1,
            passed_invariants_mask: INVARIANT_IPC_RESPONSIVE | INVARIANT_CAPS_VALID,
        }),
    );

    let probe = CanaryHealthProbe::new(DEFAULT_QUIESCE_BUDGET_US, false, DEFAULT_REQUIRED_INVARIANTS);
    let mut tx = HotswapTransaction::new(901);
    for l in 0..4 {
        for c in 0..2 {
            let id = alloc::format!("l{l:02}-s{c:02}");
            tx = tx.add_target(
                ServerSwapTarget::new(id, 2, digest((l * 10 + c) as u8)).with_canary_probe(probe),
            );
        }
    }

    let out = coord.execute_transaction(&tx, &mut backend).expect("rollback");
    match out {
        TransactionOutcome::RolledBack {
            failed_server,
            attempted_order,
            rollback_order,
            failure,
            ..
        } => {
            assert_eq!(failed_server, "l02-s01");
            assert_eq!(attempted_order.len(), 6);
            let mut expected_rb = attempted_order.clone();
            expected_rb.reverse();
            assert_eq!(rollback_order, expected_rb);
            match failure {
                HotswapFailure::CanaryProbeFailed(report) => {
                    assert_eq!(report.server_id, "l02-s01");
                    assert!(!report.passed);
                }
                other => panic!("expected CanaryProbeFailed, got {other:?}"),
            }
        }
        other => panic!("expected RolledBack, got {other:?}"),
    }
    for l in 0..4 {
        for c in 0..2 {
            let id = alloc::format!("l{l:02}-s{c:02}");
            let node = coord.server(&id).expect("node exists");
            assert_eq!(node.generation, 1);
            assert!(!node.quiesced);
            assert_eq!(node.state_payload.len(), 128);
        }
    }
}

#[test]
fn resume_failure_at_commit_keeps_payload_intact_on_rollback() {
    let mut coord = HotswapCoordinator::new();
    coord
        .register_server(ServerNode::new("collar", vec![], 1, digest(1), 10, b"orig-collar".to_vec()))
        .expect("collar");
    coord
        .register_server(ServerNode::new(
            "sexdrive",
            vec!["collar".to_string()],
            1,
            digest(2),
            20,
            b"orig-sexdrive".to_vec(),
        ))
        .expect("sexdrive");

    let mut backend = SimulatedHotswapBackend::new();
    backend.inject_fault("sexdrive", SimulatedFault::ResumeFailureOnce);
    let tx = HotswapTransaction::new(902)
        .add_target(ServerSwapTarget::new("collar", 2, digest(0xA1)))
        .add_target(ServerSwapTarget::new("sexdrive", 2, digest(0xA2)));

    let out = coord.execute_transaction(&tx, &mut backend).expect("rollback on commit resume fail");
    assert!(out.is_rolled_back());
    assert_eq!(coord.server("collar").expect("collar").generation, 1);
    assert_eq!(coord.server("collar").expect("collar").state_payload, b"orig-collar");
    assert!(!coord.server("collar").expect("collar").quiesced);
    assert_eq!(coord.server("sexdrive").expect("sexdrive").generation, 1);
    assert_eq!(coord.server("sexdrive").expect("sexdrive").state_payload, b"orig-sexdrive");
    assert!(!coord.server("sexdrive").expect("sexdrive").quiesced);
}

fn bench_stats(name: &str, warmup: usize, iters: usize, mut f: impl FnMut()) {
    use std::time::Instant;
    for _ in 0..warmup {
        f();
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        samples.push(t0.elapsed().as_nanos() as u64);
    }
    samples.sort_unstable();
    let min = samples[0] as f64 / 1000.0;
    let p50 = samples[iters / 2] as f64 / 1000.0;
    let p99 = samples[(iters * 99) / 100] as f64 / 1000.0;
    std::println!("BENCH {name:<44} min={min:>8.2}us  p50={p50:>8.2}us  p99={p99:>8.2}us");
}

#[test]
#[ignore]
fn bench_quiesce_coordinator_suite() {
    // 1. Cold topological sort on 500-node layered DAG.
    bench_stats("topological_order_500_cold", 2, 20, || {
        let coord = build_layered_dag(25, 20, 1, 0);
        let order = coord.topological_order().expect("topo");
        black_box(order.len());
    });

    // 2. Warm topological sort on 500-node layered DAG.
    let mut coord500 = build_layered_dag(25, 20, 1, 0);
    let mut sink_be = SimulatedHotswapBackend::new();
    let warm_tx = HotswapTransaction::new(1)
        .add_target(ServerSwapTarget::new("l00-s00", 2, digest(1)));
    let _ = coord500.execute_transaction(&warm_tx, &mut sink_be).expect("warm");
    bench_stats("topological_order_500_warm", 5, 100, || {
        let order = coord500.topological_order().expect("topo");
        black_box(order.len());
    });

    // 3. 200-node DAG with 10x duplicate dependency edges.
    let coord_dup = build_layered_dag(20, 10, 10, 0);
    bench_stats("topological_order_200_10x_dups", 2, 25, || {
        let order = coord_dup.topological_order().expect("topo dup");
        black_box(order.len());
    });

    // 4. Plan 4-server subset inside 500-node DAG.
    let subset_tx = HotswapTransaction::new(2)
        .add_target(ServerSwapTarget::new("l24-s19", 2, digest(4)))
        .add_target(ServerSwapTarget::new("l12-s10", 2, digest(3)))
        .add_target(ServerSwapTarget::new("l04-s05", 2, digest(2)))
        .add_target(ServerSwapTarget::new("l00-s01", 2, digest(1)));
    bench_stats("plan_transaction_4_of_500", 5, 100, || {
        let order = coord500.plan_transaction_order(&subset_tx).expect("plan");
        black_box(order.len());
    });

    // 5. Commit 16 servers with 64 KiB capsules each.
    let mut gen = 2u64;
    let mut coord16 = build_layered_dag(4, 4, 1, 65_536);
    bench_stats("execute_tx_16_servers_64kib_commit", 2, 20, || {
        let mut be = SimulatedHotswapBackend::new();
        let mut tx = HotswapTransaction::new(gen);
        for l in 0..4 {
            for c in 0..4 {
                let id = alloc::format!("l{l:02}-s{c:02}");
                tx = tx.add_target(ServerSwapTarget::new(id, gen, digest((gen as u8).wrapping_add(l as u8))));
            }
        }
        gen += 1;
        let out = coord16.execute_transaction(&tx, &mut be).expect("commit16");
        black_box(out.is_committed());
    });

    // 6. Rollback 15 of 16 servers with 64 KiB capsules.
    let coord16_rb = build_layered_dag(4, 4, 1, 65_536);
    bench_stats("execute_tx_16_servers_64kib_rollback", 2, 20, || {
        let mut coord = coord16_rb.clone();
        let mut be = SimulatedHotswapBackend::new();
        be.inject_fault(
            "l03-s02",
            SimulatedFault::CanarySampleOverride(CanarySample {
                latency_us: 100,
                observed_clients: 0,
                passed_invariants_mask: 0,
            }),
        );
        let mut tx = HotswapTransaction::new(999);
        for l in 0..4 {
            for c in 0..4 {
                let id = alloc::format!("l{l:02}-s{c:02}");
                tx = tx.add_target(ServerSwapTarget::new(id, 2, digest(c as u8)));
            }
        }
        let out = coord.execute_transaction(&tx, &mut be).expect("rollback16");
        black_box(out.is_rolled_back());
    });

    // 7. SxsxCapsule::new + verify (128 B payload).
    let p128 = vec![0x5Au8; 128];
    let dig = digest(0x33);
    bench_stats("sxsx_capsule_new_verify_128b", 20, 500, || {
        let cap = SxsxCapsule::new("sexdisplay", 12, dig, 64, p128.clone());
        black_box(cap.verify());
    });

    // 8. SxsxCapsule::new + verify (64 KiB payload).
    let p64k = vec![0x5Au8; 65_536];
    bench_stats("sxsx_capsule_new_verify_64kib", 10, 100, || {
        let cap = SxsxCapsule::new("sexdisplay", 12, dig, 64, p64k.clone());
        black_box(cap.verify());
    });
}
