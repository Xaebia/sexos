// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Integration tests for GPU-Driven Persistent Indirect Dispatch & Work-Graph
//! Ring (`GpuWorkGraph`) and LLM Autoregressive Token Decode Graph Builder
//! (`LlmDecodeGraphPlan`).

use std::collections::BTreeMap;

use sex_gpu_nv::msi_doorbell::{DirectDoorbellChannel, DoorbellCapability};
use sex_gpu_nv::userd_ring::DoorbellTransport;
use sex_gpu_nv::vram_alloc::{VramAllocator, RTX_3070_VRAM_BYTES};
use sex_gpu_nv::workgraph::{
    c56f_methods, ConditionalPredicate, DispatchIndirectArgs, GpuWorkGraph, LlmDecodeGraphPlan,
    LlmModelConfig, LlmOpKind, PredicateOp, WorkGraphError, WorkNodeSpec, AMPERE_COMPUTE_B,
    QMD_SLOT_ALIGN, SEXOS_DOORBELL_SUBMIT_NS, SEXOS_WORKGRAPH_CHAIN_NS, WORKGRAPH_MAGIC,
    WORK_NODE_ALIGN,
};

struct SimDoorbellTransport {
    gp_get: u32,
    gp_put: u32,
    doorbell_writes: u64,
    last_token: u32,
}

impl SimDoorbellTransport {
    fn new() -> Self {
        Self {
            gp_get: 0,
            gp_put: 0,
            doorbell_writes: 0,
            last_token: 0,
        }
    }
}

impl DoorbellTransport for SimDoorbellTransport {
    fn read_gp_get(&self) -> u32 {
        self.gp_get
    }

    fn write_gp_put(&mut self, put: u32) {
        self.gp_put = put;
    }

    fn ring_doorbell(&mut self, token: u32) {
        self.last_token = token;
        self.doorbell_writes += 1;
        // Hardware PBDMA consumes the single GPFIFO entry for the entire work-graph.
        self.gp_get = self.gp_put;
    }
}

fn rtx_3070_vram() -> VramAllocator {
    // 8 GiB RTX 3070 GDDR6 minus 16 MiB reserved low region.
    VramAllocator::new(0x0100_0000, RTX_3070_VRAM_BYTES - 0x0100_0000)
        .expect("valid 8 GiB GDDR6 heap")
}

/// Verifies 32-layer dense transformer (Llama-3 8B) work-graph construction in
/// GDDR6, 256-byte QMD/node alignment, single-doorbell zero-CPU submission,
/// exact latency savings vs Linux ioctl (25 µs) & WDDM (50 µs), and clean
/// `free_owner` teardown.
#[test]
fn llm_32_layer_dense_workgraph_in_gddr6_and_single_doorbell_submit() {
    let mut vram = rtx_3070_vram();
    let initial_free = vram.stats().free_bytes;
    let owner_pd = 42;

    let plan = LlmDecodeGraphPlan::build(&mut vram, owner_pd, LlmModelConfig::llama_8b_32l())
        .expect("build 32-layer LLM decode work-graph");

    assert_eq!(plan.layers().len(), 32);
    // 32 layers * 7 kernels/layer + FinalRMSNorm + LogitsGEMM = 226 kernels.
    assert_eq!(plan.graph().node_count(), 226);
    assert_eq!(plan.graph().header().magic, WORKGRAPH_MAGIC);
    assert_eq!(plan.graph().header().owner_pd, owner_pd);

    // Every WorkNode and QmdChainSlot VA in GDDR6 must be 256-byte aligned and
    // every QMD must have RELEASE0 self-chaining enabled.
    for id in 0..plan.graph().node_count() {
        let node_va = plan.graph().node_va(id).unwrap();
        let qmd_va = plan.graph().qmd_va(id).unwrap();
        let sem_va = plan.graph().sem_va(id).unwrap();
        assert_eq!(node_va % WORK_NODE_ALIGN, 0);
        assert_eq!(qmd_va % QMD_SLOT_ALIGN, 0);
        assert_eq!(sem_va % 64, 0);

        let slot = &plan.graph().qmd_slots()[id as usize];
        assert!(slot.release0_enabled());
        assert_eq!(slot.release0_address(), sem_va);
        assert_eq!(slot.release0_payload(), id + 1);
    }

    let compiled = plan.graph().compiled().expect("graph is compiled");
    assert_eq!(compiled.doorbell_writes, 1);
    assert_eq!(compiled.cpu_syscalls, 0);
    assert_eq!(compiled.send_pcas_count, 226);
    assert_eq!(compiled.semaphore_acquire_count, 225);
    assert_eq!(compiled.conditional_moe_count, 0);

    // Verify Ampere 0xC7C0 class bind, SEND_PCAS_A, and 0xC56F SEMAPHORE_ACQUIRE in pushbuf.
    assert!(compiled.pushbuf_words.contains(&AMPERE_COMPUTE_B));
    assert!(compiled
        .pushbuf_words
        .contains(&c56f_methods::EXECUTE_ACQUIRE_GEQ));
    assert!(compiled
        .pushbuf_words
        .contains(&c56f_methods::EXECUTE_RELEASE));
    assert!(compiled.pushbuf_words.contains(&c56f_methods::MEMBAR_SYS));

    // Verify exact CPU-overhead & latency savings vs Linux ioctl (25 µs) & WDDM (50 µs).
    let ov = plan.overhead();
    assert_eq!(ov.total_kernels, 226);
    assert_eq!(ov.sexos_doorbell_writes, 1);
    assert_eq!(ov.sexos_cpu_syscalls, 0);
    assert_eq!(
        ov.sexos_overhead_ns,
        SEXOS_DOORBELL_SUBMIT_NS + 225 * SEXOS_WORKGRAPH_CHAIN_NS
    );
    assert_eq!(ov.linux_ioctl_overhead_ns, 226 * 25_000);
    assert_eq!(ov.wddm_overhead_ns, 226 * 50_000);
    assert!(ov.speedup_vs_linux_x100 >= 240_00);
    assert!(ov.speedup_vs_wddm_x100 >= 480_00);

    // Submit the entire 32-layer decode step via 1 single zero-syscall USERD doorbell write.
    let cap = DoorbellCapability::new(owner_pd, 3, 0xDEAD_0003, 0x2000_0000, 0x2001_0000, 64);
    let mut channel = DirectDoorbellChannel::new(cap).unwrap();
    let mut transport = SimDoorbellTransport::new();
    let receipt = plan
        .graph()
        .submit_to_doorbell(&mut channel, &mut transport)
        .expect("single doorbell submit");
    assert_eq!(receipt.fence, 1);
    assert_eq!(transport.doorbell_writes, 1);
    assert_eq!(transport.last_token, 0xDEAD_0003);
    assert_eq!(channel.telemetry().doorbell_writes, 1);

    // Simulate zero-CPU GPU execution through all 226 kernels.
    let trace = plan
        .graph()
        .simulate_execution(&BTreeMap::new())
        .expect("simulate 32-layer execution");
    assert_eq!(trace.executed_nodes.len(), 226);
    assert!(trace.skipped_moe_nodes.is_empty());
    assert_eq!(trace.final_ring_tail, 226);
    assert_eq!(trace.final_completion_fence, 1);
    assert!(trace.msi_signaled);
    assert_eq!(trace.simulated_overhead_ns, ov.sexos_overhead_ns);

    // Verify clean `free_owner` teardown reclaims 100% of GDDR6 VRAM.
    let reclaimed = vram.free_owner(owner_pd);
    assert_eq!(reclaimed.owner_pd, owner_pd);
    assert_eq!(reclaimed.freed_blocks, 4);
    assert_eq!(reclaimed.freed_bytes, plan.graph().vram_backing().total_vram_bytes());
    assert_eq!(vram.stats().allocated_bytes, 0);
    assert_eq!(vram.stats().free_bytes, initial_free);
    assert_eq!(vram.free_extent_count(), 1);
}

/// Verifies 80-layer dense transformer (Llama-3 70B) work-graph construction in
/// GDDR6 with 562 self-chaining compute kernels in 1 single doorbell write.
#[test]
fn llm_80_layer_dense_workgraph_in_gddr6() {
    let mut vram = rtx_3070_vram();
    let owner_pd = 70;

    let plan = LlmDecodeGraphPlan::build(&mut vram, owner_pd, LlmModelConfig::llama_70b_80l())
        .expect("build 80-layer LLM decode work-graph");

    assert_eq!(plan.layers().len(), 80);
    // 80 layers * 7 kernels/layer + FinalRMSNorm + LogitsGEMM = 562 kernels.
    assert_eq!(plan.graph().node_count(), 562);

    let compiled = plan.graph().compiled().unwrap();
    assert_eq!(compiled.send_pcas_count, 562);
    assert_eq!(compiled.doorbell_writes, 1);
    assert_eq!(compiled.cpu_syscalls, 0);

    // Check first and last layer tags + output head.
    let first = &plan.graph().nodes()[plan.layers()[0].rms_norm_attn as usize];
    assert_eq!(first.layer_index, 0);
    assert_eq!(first.op_tag, LlmOpKind::RmsNormAttn as u32);

    let logits = &plan.graph().nodes()[plan.logits_gemm() as usize];
    assert_eq!(logits.layer_index, 80);
    assert_eq!(logits.op_tag, LlmOpKind::LogitsGemm as u32);

    // Overhead savings: 562 submits -> 14.05 ms (Linux) / 28.10 ms (WDDM) vs 57.1 µs (SexOS).
    let ov = plan.overhead();
    assert_eq!(ov.linux_ioctl_overhead_ns, 562 * 25_000);
    assert_eq!(ov.wddm_overhead_ns, 562 * 50_000);
    assert_eq!(ov.sexos_overhead_ns, 1_000 + 561 * 100);
    assert!(ov.saved_vs_linux_ns > 13_900_000);
    assert!(ov.saved_vs_wddm_ns > 28_000_000);
    assert!(ov.speedup_vs_linux_x100 >= 245_00);
    assert!(ov.speedup_vs_wddm_x100 >= 490_00);

    let trace = plan.graph().simulate_execution(&BTreeMap::new()).unwrap();
    assert_eq!(trace.executed_nodes.len(), 562);
    assert_eq!(trace.final_ring_tail, 562);

    let freed = plan.release_vram(&mut vram).expect("explicit release_vram");
    assert!(freed > 0);
    assert_eq!(vram.stats().allocated_bytes, 0);
    assert_eq!(vram.free_extent_count(), 1);
}

/// Verifies arbitrary DAG topological dependency ordering even when nodes are
/// inserted out of execution order (diamond + fan-out + fan-in + barrier).
#[test]
fn dag_dependency_ordering_out_of_order_insertion() {
    let mut vram = rtx_3070_vram();
    let mut wg = GpuWorkGraph::new_in_vram(&mut vram, 11, 16, 1024).unwrap();

    // Insert sink FIRST, then middle branches, then root LAST to prove Kahn's
    // topological sort orders strictly by DAG edges, not insertion index.
    let sink = wg
        .add_node(WorkNodeSpec::compute(
            0x1000_4000,
            DispatchIndirectArgs::new(8, 1, 1),
            [128, 1, 1],
        ))
        .unwrap();
    let branch_b = wg
        .add_node(WorkNodeSpec::compute(
            0x1000_3000,
            DispatchIndirectArgs::new(4, 2, 1),
            [128, 1, 1],
        ))
        .unwrap();
    let branch_a = wg
        .add_node(WorkNodeSpec::compute(
            0x1000_2000,
            DispatchIndirectArgs::new(4, 2, 1),
            [128, 1, 1],
        ))
        .unwrap();
    let mid_barrier = wg.add_node(WorkNodeSpec::barrier(0)).unwrap();
    let root = wg
        .add_node(WorkNodeSpec::compute(
            0x1000_1000,
            DispatchIndirectArgs::new(2, 1, 1),
            [256, 1, 1],
        ))
        .unwrap();

    // root -> branch_a, root -> branch_b, branch_a -> mid_barrier, branch_b -> mid_barrier, mid_barrier -> sink
    wg.add_edge(root, branch_a).unwrap();
    wg.add_edge(root, branch_b).unwrap();
    wg.add_edge(branch_a, mid_barrier).unwrap();
    wg.add_edge(branch_b, mid_barrier).unwrap();
    wg.add_edge(mid_barrier, sink).unwrap();

    // Duplicate edge must be rejected.
    assert_eq!(
        wg.add_edge(root, branch_a),
        Err(WorkGraphError::DuplicateEdge {
            from: root,
            to: branch_a
        })
    );

    let compiled = wg.compile().expect("valid DAG compiles");
    let order = &compiled.topo_order;
    assert_eq!(order.len(), 5);

    let pos = |id| order.iter().position(|&x| x == id).unwrap();
    assert_eq!(pos(root), 0);
    assert!(pos(root) < pos(branch_a));
    assert!(pos(root) < pos(branch_b));
    assert!(pos(branch_a) < pos(mid_barrier));
    assert!(pos(branch_b) < pos(mid_barrier));
    assert_eq!(pos(sink), 4);
    assert_eq!(compiled.send_pcas_count, 4); // Barrier does not emit SEND_PCAS_A
    assert_eq!(compiled.semaphore_acquire_count, 5);

    let trace = wg.simulate_execution(&BTreeMap::new()).unwrap();
    assert_eq!(trace.executed_nodes.len(), 4);
    assert_eq!(trace.executed_nodes[0], root);
    assert_eq!(trace.executed_nodes[3], sink);
    assert_eq!(trace.final_ring_tail, 5);

    let reclaimed = vram.free_owner(11);
    assert_eq!(reclaimed.freed_blocks, 4);
    assert_eq!(vram.stats().allocated_bytes, 0);
}

/// Verifies cycle detection on self-loops, 2-node cycles, and cycles attached
/// to an otherwise acyclic prefix.
#[test]
fn cycle_rejection_with_acyclic_prefix() {
    let mut vram = rtx_3070_vram();
    let mut wg = GpuWorkGraph::new_in_vram(&mut vram, 12, 8, 512).unwrap();

    let n0 = wg
        .add_node(WorkNodeSpec::compute(
            0x1000_0000,
            DispatchIndirectArgs::new(1, 1, 1),
            [64, 1, 1],
        ))
        .unwrap();
    let n1 = wg
        .add_node(WorkNodeSpec::compute(
            0x1000_1000,
            DispatchIndirectArgs::new(1, 1, 1),
            [64, 1, 1],
        ))
        .unwrap();
    let n2 = wg
        .add_node(WorkNodeSpec::compute(
            0x1000_2000,
            DispatchIndirectArgs::new(1, 1, 1),
            [64, 1, 1],
        ))
        .unwrap();

    // Acyclic prefix n0 -> n1, plus 2-node cycle n1 <-> n2.
    wg.add_edge(n0, n1).unwrap();
    wg.add_edge(n1, n2).unwrap();
    wg.add_edge(n2, n1).unwrap();

    assert_eq!(
        wg.compile(),
        Err(WorkGraphError::CycleDetected {
            unresolved_nodes: 2
        })
    );
    assert!(wg.compiled().is_none());
    assert_eq!(
        wg.simulate_execution(&BTreeMap::new()),
        Err(WorkGraphError::NotCompiled)
    );

    vram.free_owner(12);
    assert_eq!(vram.stats().allocated_bytes, 0);
}

/// Verifies conditional Mixture-of-Experts (Mixtral 8x7B, 32 layers, 8 experts,
/// top-2 active per layer) routing inside a single zero-CPU GDDR6 work-graph.
#[test]
fn conditional_moe_mixtral_32_layer_top2_routing() {
    let mut vram = rtx_3070_vram();
    let owner_pd = 87;
    let cfg = LlmModelConfig::mixtral_8x7b_32l();

    let plan = LlmDecodeGraphPlan::build(&mut vram, owner_pd, cfg)
        .expect("build 32-layer Mixtral 8x7B MoE work-graph");

    // Per layer: 6 dense + 1 router + 8 conditional experts + 1 combine = 16 nodes.
    // Total: 32 * 16 + 2 = 514 nodes.
    assert_eq!(plan.graph().node_count(), 514);
    let compiled = plan.graph().compiled().unwrap();
    assert_eq!(compiled.conditional_moe_count, 32 * 8);
    assert_eq!(compiled.doorbell_writes, 1);
    assert_eq!(compiled.cpu_syscalls, 0);

    // Populate simulated GDDR6 router bitmasks: select top-2 experts per layer.
    let mut router_predicates = BTreeMap::new();
    for layer in 0..32u32 {
        let mask_va = cfg.router_mask_va(layer).unwrap();
        let e0 = layer % 8;
        let e1 = (layer + 3) % 8;
        let bitmask = (1u32 << e0) | (1u32 << e1);
        router_predicates.insert(mask_va, bitmask);
    }

    let trace = plan
        .graph()
        .simulate_execution(&router_predicates)
        .expect("simulate conditional MoE execution");

    // 32 layers * (6 dense + 1 router + 2 active experts + 1 combine) + 2 final = 322 executed.
    // 32 layers * 6 inactive experts = 192 skipped.
    assert_eq!(trace.executed_nodes.len(), 32 * 10 + 2);
    assert_eq!(trace.skipped_moe_nodes.len(), 32 * 6);
    assert_eq!(
        trace.executed_nodes.len() + trace.skipped_moe_nodes.len(),
        514
    );
    assert_eq!(trace.final_ring_tail, 514);
    assert!(trace.msi_signaled);

    // Verify top-1 Equal predicate works too in a standalone conditional graph.
    let mut wg = GpuWorkGraph::new_in_vram(&mut vram, owner_pd, 4, 256).unwrap();
    let router_slot_va = 0x0000_0000_1300_0000u64;
    let e0 = wg
        .add_node(WorkNodeSpec::conditional_moe(
            0x1000_5000,
            DispatchIndirectArgs::new(4, 1, 1),
            [128, 1, 1],
            ConditionalPredicate::moe_expert_eq(router_slot_va, 0, 0),
        ))
        .unwrap();
    let e1 = wg
        .add_node(WorkNodeSpec::conditional_moe(
            0x1000_6000,
            DispatchIndirectArgs::new(4, 1, 1),
            [128, 1, 1],
            ConditionalPredicate::moe_expert_eq(router_slot_va, 0, 1),
        ))
        .unwrap();
    let compiled_eq = wg.compile().unwrap();
    assert!(compiled_eq
        .pushbuf_words
        .contains(&c56f_methods::EXECUTE_ACQUIRE_STRICT_EQ));

    let mut eq_preds = BTreeMap::new();
    eq_preds.insert(router_slot_va, 1); // Only expert 1 selected.
    let eq_trace = wg.simulate_execution(&eq_preds).unwrap();
    assert_eq!(eq_trace.executed_nodes, vec![e1]);
    assert_eq!(eq_trace.skipped_moe_nodes, vec![e0]);

    // Ensure PredicateOp::GreaterOrEqual also evaluates cleanly.
    let geq = ConditionalPredicate {
        predicate_va: router_slot_va,
        expected_value: 2,
        op: PredicateOp::GreaterOrEqual,
        expert_id: 2,
        layer_index: 0,
    };
    assert!(!geq.evaluate(1));
    assert!(geq.evaluate(2));
    assert!(geq.evaluate(5));

    // Free both work-graphs in one `free_owner(owner_pd)` sweep.
    let reclaimed = vram.free_owner(owner_pd);
    assert_eq!(reclaimed.freed_blocks, 8);
    assert_eq!(vram.stats().allocated_bytes, 0);
    assert_eq!(vram.free_extent_count(), 1);
}

/// Verifies multi-client `owner_pd` isolation during `free_owner` teardown and
/// leak-free VRAM rollback when `VramAllocator` is exhausted.
#[test]
fn multi_owner_free_owner_isolation_and_oom_rollback() {
    let mut vram = rtx_3070_vram();
    let initial_free = vram.stats().free_bytes;

    let plan_a = LlmDecodeGraphPlan::build(&mut vram, 100, LlmModelConfig::llama_8b_32l()).unwrap();
    let plan_b = LlmDecodeGraphPlan::build(&mut vram, 200, LlmModelConfig::llama_70b_80l()).unwrap();
    let bytes_a = plan_a.graph().vram_backing().total_vram_bytes();
    let bytes_b = plan_b.graph().vram_backing().total_vram_bytes();
    assert_eq!(vram.stats().allocated_bytes, bytes_a + bytes_b);

    // Reclaim PD 100 only; PD 200's GDDR6 allocations must remain untouched.
    let rec_a = vram.free_owner(100);
    assert_eq!(rec_a.freed_bytes, bytes_a);
    assert_eq!(vram.stats().allocated_bytes, bytes_b);

    // Reclaim PD 200; entire 8 GiB heap returns to 1 coalesced free extent.
    let rec_b = vram.free_owner(200);
    assert_eq!(rec_b.freed_bytes, bytes_b);
    assert_eq!(vram.stats().allocated_bytes, 0);
    assert_eq!(vram.stats().free_bytes, initial_free);
    assert_eq!(vram.free_extent_count(), 1);

    // Tiny VRAM heap: verify partial allocations roll back cleanly on OOM.
    let mut tiny_vram = VramAllocator::new(0x1000_0000, 16 * 1024).unwrap();
    let err = GpuWorkGraph::new_in_vram(&mut tiny_vram, 300, 1024, 4096);
    assert!(matches!(err, Err(WorkGraphError::Vram(_))));
    assert_eq!(tiny_vram.stats().allocated_bytes, 0);
    assert_eq!(tiny_vram.stats().active_allocations, 0);
    assert_eq!(tiny_vram.free_extent_count(), 1);
}
