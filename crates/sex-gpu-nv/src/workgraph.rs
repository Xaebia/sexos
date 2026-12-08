// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! GPU-Driven Persistent Indirect Dispatch & Work-Graph Ring (`GpuWorkGraph`)
//! and LLM Autoregressive Token Decode Graph Builder (`LlmDecodeGraphPlan`).
//!
//! Eliminates per-kernel CPU submission overhead during deep compute chains
//! (such as 32–80 layer autoregressive LLM token decode or conditional
//! Mixture-of-Experts routing) by staging the entire execution DAG in 8 GiB
//! GDDR6 VRAM via [`crate::vram_alloc::VramAllocator`]:
//!
//! - Every [`WorkNode`] (carrying [`DispatchIndirectArgs`] + router predicates)
//!   and [`QmdChainSlot`] (256-byte Ampere `0xC7C0` QMD v03_00) is `256`-byte
//!   aligned in GDDR6.
//! - Kernel `N` completes and atomically releases its GDDR6 semaphore via
//!   QMD `RELEASE0`, advancing the GDDR6 ring tail and satisfying the next
//!   node's `AMPERE_CHANNEL_GPFIFO_A` (`0xC56F`) `SEMAPHORE_ACQUIRE` before
//!   `AMPERE_COMPUTE_B` (`0xC7C0`) `SEND_PCAS_A` / `SEND_SIGNALING_PCAS2_B`
//!   dispatches kernel `N+1`.
//! - Inter-kernel chaining happens entirely on the GPU in `~100 ns` with
//!   **0 CPU syscalls** and **1 single `USERD` doorbell write per token**
//!   instead of 200–600+ POSIX `ioctl` (`25 µs`/submit) or Windows WDDM
//!   (`50 µs`/submit) kernel transitions.
//!
//! `no_std` + `alloc`.

extern crate alloc;

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;

use sex_satin::push::{
    self, AMPERE_CHANNEL_GPFIFO_A as SATIN_GPFIFO_A, AMPERE_COMPUTE_B as SATIN_COMPUTE_B,
    SUBC_COMPUTE,
};
use sex_satin::qmd::{
    self, Qmd, API_VISIBLE_CALL_LIMIT_NO_CHECK, MEMBAR_FE_SYSMEMBAR, QMD_BYTES,
    SAMPLER_INDEX_INDEPENDENTLY, STRUCTURE_SIZE_ONE_WORD,
};

use crate::msi_doorbell::{DirectDoorbellChannel, DoorbellError, SubmitReceipt};
use crate::userd_ring::{DoorbellTransport, GpEntry, RingError, GP_ENTRY_VA_LIMIT};
use crate::vram_alloc::{VramAlloc, VramAllocator, VramError, PAGE_4K};

/// NVIDIA Ampere Compute B class (`clc7c0.h`).
pub const AMPERE_COMPUTE_B: u32 = SATIN_COMPUTE_B;
/// NVIDIA Ampere GPFIFO Channel A class (`clc56f.h`).
pub const AMPERE_CHANNEL_GPFIFO_A: u32 = SATIN_GPFIFO_A;

/// Required byte alignment for GPU-resident [`WorkNode`] entries.
pub const WORK_NODE_ALIGN: u64 = 256;
/// Required byte alignment for Ampere QMD v03_00 (`SEND_PCAS_A` shifts VA right by 8).
pub const QMD_SLOT_ALIGN: u64 = 256;
/// Cacheline-aligned stride per node semaphore slot in GDDR6 (eliminates SM false sharing).
pub const SEMAPHORE_STRIDE: u64 = 64;
/// Byte size of the GPU-resident [`WorkGraphRingHeader`].
pub const RING_HEADER_BYTES: u64 = 256;
/// Magic identifier for [`WorkGraphRingHeader`] (`"SXWG"` in little-endian).
pub const WORKGRAPH_MAGIC: u32 = 0x5358_5747;
/// ABI version of the GPU-resident work-graph ring format.
pub const WORKGRAPH_VERSION: u32 = 1;

/// Estimated GPU-to-GPU inter-kernel chaining latency via `SEMAPHORE_ACQUIRE` +
/// `SEND_PCAS_A` in GDDR6 (`~100 ns`).
pub const SEXOS_WORKGRAPH_CHAIN_NS: u64 = 100;
/// Estimated single zero-syscall `USERD` doorbell submission latency (`~1 µs`).
pub const SEXOS_DOORBELL_SUBMIT_NS: u64 = 1_000;
/// Reference Linux `DRM_IOCTL` per-kernel submission overhead (`25 µs`).
pub const LINUX_IOCTL_US_PER_SUBMIT: u64 = 25;
/// Reference Windows WDDM `D3DKMTSubmitCommand` per-kernel submission overhead (`50 µs`).
pub const WDDM_US_PER_SUBMIT: u64 = 50;

/// Host GPFIFO (`0xC56F`, subchannel 0) method constants matching NVIDIA `clc56f.h`
/// and `crate::nvk_queue::push`.
pub mod c56f_methods {
    /// Subchannel 0 is bound to the host GPFIFO engine (`0xC56F`).
    pub const SUBC_HOST: u32 = 0;
    /// `NVC56F_NON_STALL_INTERRUPT` (triggers MSI `0x54` completion wakeup).
    pub const NON_STALL_INTERRUPT: u32 = 0x0020;
    /// `NVC56F_MEM_OP_A`..`D` (4-word memory barrier sequence).
    pub const MEM_OP_A: u32 = 0x0028;
    /// `NVC56F_SEM_ADDR_LO` (`+0x5C`), `HI` (`+0x60`), `PAYLOAD_LO` (`+0x64`).
    pub const SEM_ADDR_LO: u32 = 0x005C;
    /// `NVC56F_SEM_EXECUTE` (`+0x6C`).
    pub const SEM_EXECUTE: u32 = 0x006C;

    /// `OPERATION_ACQ_STRICT_EQ` (0) | `ACQUIRE_SWITCH_TSG_EN` (1 << 12) | 32-bit payload.
    /// Used for conditional MoE expert routing predicate gates.
    pub const EXECUTE_ACQUIRE_STRICT_EQ: u32 = 0 | (1 << 12);
    /// `OPERATION_RELEASE` (1) | `RELEASE_WFI_EN` (1 << 20) | 32-bit payload.
    pub const EXECUTE_RELEASE: u32 = 1 | (1 << 20);
    /// `OPERATION_ACQ_CIRC_GEQ` (3) | `ACQUIRE_SWITCH_TSG_EN` (1 << 12) | 32-bit payload.
    /// Used for DAG dependency semaphore waits.
    pub const EXECUTE_ACQUIRE_GEQ: u32 = 3 | (1 << 12);
    /// `MEM_OP_D.OPERATION = MEMBAR` (`5 << 27`), `SYS_MEMBAR`.
    pub const MEMBAR_SYS: u32 = 5 << 27;

    /// `DMA_SEC_OP_INC_METHOD` header word on subchannel 0.
    #[inline]
    pub const fn inc_host(method: u32, count: u32) -> u32 {
        (1 << 29) | (count << 16) | (method >> 2)
    }
}

/// Unique dense node index within a [`GpuWorkGraph`].
pub type NodeId = u32;

/// Errors returned by [`GpuWorkGraph`] and [`LlmDecodeGraphPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkGraphError {
    /// Underlying GDDR6 physical VRAM allocation or deallocation failed.
    Vram(VramError),
    /// GPFIFO entry encoding failed.
    Ring(RingError),
    /// QMD v03_00 bitfield encoding failed.
    Qmd(qmd::Error),
    /// Compute pushbuffer method encoding failed.
    Push(push::Error),
    /// Direct doorbell submission failed.
    Doorbell(DoorbellError),
    /// Cannot compile or simulate a graph with zero nodes.
    EmptyGraph,
    /// Graph exceeded its pre-allocated GDDR6 node or pushbuffer capacity.
    CapacityExceeded { capacity: u32, requested: u32 },
    /// Referenced [`NodeId`] does not exist in this graph.
    InvalidNodeId(NodeId),
    /// A node cannot depend on itself.
    SelfDependency(NodeId),
    /// Dependency edge `(from -> to)` was already added.
    DuplicateEdge { from: NodeId, to: NodeId },
    /// Graph contains a dependency cycle; cannot produce a valid topological order.
    CycleDetected { unresolved_nodes: usize },
    /// Dispatch grid/block dimensions or resource limits are invalid.
    InvalidDispatch(&'static str),
    /// GPU virtual/physical address violates hardware alignment or 40-bit VA bounds.
    InvalidAddress(&'static str),
    /// Graph must be compiled via [`GpuWorkGraph::compile`] before submit or simulate.
    NotCompiled,
    /// Invalid transformer / MoE model configuration.
    InvalidModelConfig(&'static str),
}

impl From<VramError> for WorkGraphError {
    fn from(err: VramError) -> Self {
        Self::Vram(err)
    }
}

impl From<RingError> for WorkGraphError {
    fn from(err: RingError) -> Self {
        Self::Ring(err)
    }
}

impl From<qmd::Error> for WorkGraphError {
    fn from(err: qmd::Error) -> Self {
        Self::Qmd(err)
    }
}

impl From<push::Error> for WorkGraphError {
    fn from(err: push::Error) -> Self {
        Self::Push(err)
    }
}

impl From<DoorbellError> for WorkGraphError {
    fn from(err: DoorbellError) -> Self {
        Self::Doorbell(err)
    }
}

/// Indirect compute dispatch arguments stored in GDDR6 (`vkCmdDispatchIndirect`
/// / Ampere CTA raster layout).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DispatchIndirectArgs {
    /// Grid dimension X (CTA raster width, `>= 1`).
    pub grid_x: u32,
    /// Grid dimension Y (CTA raster height, `1..=65535`).
    pub grid_y: u32,
    /// Grid dimension Z (CTA raster depth, `1..=65535`).
    pub grid_z: u32,
    /// Dispatch flags (bit 0: indirect grid override enabled; bit 1: conditional predicate).
    pub flags: u32,
}

impl DispatchIndirectArgs {
    /// Flag indicating the GPU may dynamically patch `grid_x/y/z` in GDDR6 prior to launch.
    pub const FLAG_INDIRECT_GRID: u32 = 1 << 0;
    /// Flag indicating execution is gated by a [`ConditionalPredicate`].
    pub const FLAG_CONDITIONAL: u32 = 1 << 1;

    /// Create standard compute dispatch dimensions.
    pub const fn new(grid_x: u32, grid_y: u32, grid_z: u32) -> Self {
        Self {
            grid_x,
            grid_y,
            grid_z,
            flags: 0,
        }
    }

    /// Validate Ampere QMD v03_00 CTA raster bounds.
    pub const fn validate(&self) -> Result<(), WorkGraphError> {
        if self.grid_x == 0 || self.grid_y == 0 || self.grid_z == 0 {
            return Err(WorkGraphError::InvalidDispatch(
                "grid dimensions must be non-zero",
            ));
        }
        if self.grid_y > u16::MAX as u32 || self.grid_z > u16::MAX as u32 {
            return Err(WorkGraphError::InvalidDispatch(
                "grid_y and grid_z must fit in 16 bits",
            ));
        }
        Ok(())
    }
}

/// Kind of node in a [`GpuWorkGraph`].
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkNodeKind {
    /// Standard unconditional Ampere `0xC7C0` compute kernel dispatch.
    Compute = 0,
    /// Pure GPU-side synchronization / ring-tail advance barrier (no QMD launch).
    Barrier = 1,
    /// Conditional Mixture-of-Experts branch node gated by a GDDR6 router predicate.
    ConditionalMoE = 2,
    /// Terminal completion signal node (releases final token fence + MSI `0x54`).
    TerminalSignal = 3,
}

/// Predicate comparison operation for [`ConditionalPredicate`].
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PredicateOp {
    /// Unconditional execution.
    Always = 0,
    /// Execute iff `*predicate_va == expected_value` (e.g. top-1 expert match).
    Equal = 1,
    /// Execute iff `*predicate_va >= expected_value`.
    GreaterOrEqual = 2,
    /// Execute iff `(*predicate_va & expected_value) != 0` (e.g. top-k expert bitmask).
    BitSet = 3,
}

/// GPU-evaluated predicate read from GDDR6 for conditional MoE expert routing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConditionalPredicate {
    /// 4-byte-aligned GDDR6 VA written by the MoE router kernel.
    pub predicate_va: u64,
    /// Expected value or expert bitmask compared against `*predicate_va`.
    pub expected_value: u32,
    /// Comparison operator.
    pub op: PredicateOp,
    /// Logical MoE expert index (`0..num_experts`).
    pub expert_id: u16,
    /// Transformer layer index owning this MoE router.
    pub layer_index: u16,
}

impl ConditionalPredicate {
    /// Create a bitmask predicate checking whether `expert_id` is selected in the
    /// router's 32-bit active-expert bitmask at `router_mask_va`.
    pub const fn moe_expert_bit(router_mask_va: u64, layer_index: u16, expert_id: u16) -> Self {
        Self {
            predicate_va: router_mask_va,
            expected_value: 1u32 << (expert_id & 31),
            op: PredicateOp::BitSet,
            expert_id,
            layer_index,
        }
    }

    /// Create an exact-match predicate (`*router_slot_va == expert_id`).
    pub const fn moe_expert_eq(router_slot_va: u64, layer_index: u16, expert_id: u16) -> Self {
        Self {
            predicate_va: router_slot_va,
            expected_value: expert_id as u32,
            op: PredicateOp::Equal,
            expert_id,
            layer_index,
        }
    }

    /// Evaluate the predicate against an observed 32-bit GDDR6 router word.
    pub const fn evaluate(&self, observed: u32) -> bool {
        match self.op {
            PredicateOp::Always => true,
            PredicateOp::Equal => observed == self.expected_value,
            PredicateOp::GreaterOrEqual => observed >= self.expected_value,
            PredicateOp::BitSet => (observed & self.expected_value) != 0,
        }
    }
}

/// GPU-resident 256-byte-aligned work-graph node descriptor stored in GDDR6.
#[repr(C, align(256))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkNode {
    /// Dense node identifier (`0..node_count`).
    pub node_id: NodeId,
    /// Node execution kind ([`WorkNodeKind`] discriminant).
    pub kind: u32,
    /// Indirect dispatch grid dimensions and flags.
    pub dispatch: DispatchIndirectArgs,
    /// Thread-block (CTA) dimensions `[x, y, z]`.
    pub block_dim: [u32; 3],
    /// Register count per thread (`REGISTER_COUNT_V`, `1..=255`).
    pub register_count: u32,
    /// Dynamic shared memory size in bytes.
    pub shared_mem_bytes: u32,
    /// Barrier count (`0..=16`).
    pub barrier_count: u32,
    /// Constant buffer 0 byte size (must be multiple of 16 if `param_cb_va != 0`).
    pub param_cb_bytes: u32,
    /// Value atomically released to `signal_sem_va` when this node completes.
    pub signal_value: u32,
    /// SASS kernel entry GPU VA (256-byte aligned for compute nodes; 0 for barriers).
    pub program_va: u64,
    /// Constant buffer 0 (root parameters) GPU VA.
    pub param_cb_va: u64,
    /// 256-byte-aligned GDDR6 VA of this node's [`QmdChainSlot`].
    pub qmd_slot_va: u64,
    /// 64-byte-aligned GDDR6 VA of this node's completion semaphore.
    pub signal_sem_va: u64,
    /// GDDR6 VA of the router predicate word (0 when unconditional).
    pub predicate_va: u64,
    /// Expected predicate value or bitmask.
    pub predicate_expected: u32,
    /// [`PredicateOp`] discriminant.
    pub predicate_op: u32,
    /// MoE expert ID (when `kind == ConditionalMoE`).
    pub moe_expert_id: u16,
    /// Transformer layer index (diagnostic metadata).
    pub layer_index: u16,
    /// Operation tag (e.g. [`LlmOpKind`] discriminant) for profiling/tracing.
    pub op_tag: u32,
    /// Number of incoming DAG dependencies.
    pub dep_count: u32,
    /// Topological execution order index (assigned during `compile()`).
    pub topo_index: u32,
    /// Reserved padding to maintain exact 256-byte hardware stride.
    pub _reserved: [u32; 31],
}

const _: () = assert!(core::mem::size_of::<WorkNode>() == 256);
const _: () = assert!(core::mem::align_of::<WorkNode>() == 256);

/// GPU-resident 256-byte-aligned Ampere QMD v03_00 chain slot stored in GDDR6.
#[repr(C, align(256))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QmdChainSlot {
    /// Raw 64-dword (256-byte) Ampere `0xC7C0` Queue Meta Data v03_00.
    pub words: [u32; qmd::QMD_WORDS],
}

const _: () = assert!(core::mem::size_of::<QmdChainSlot>() == QMD_BYTES);
const _: () = assert!(core::mem::align_of::<QmdChainSlot>() == 256);

impl QmdChainSlot {
    /// Build a zeroed slot (used for barrier/terminal nodes that do not launch a QMD).
    pub const fn empty() -> Self {
        Self {
            words: [0u32; qmd::QMD_WORDS],
        }
    }

    /// Encode an Ampere `0xC7C0` QMD v03_00 for `node`, configured to atomically
    /// release `node.signal_value` to `node.signal_sem_va` in GDDR6 upon grid
    /// completion (`RELEASE0_ENABLE = 1`, `FE_SYSMEMBAR`, `ONE_WORD`).
    pub fn encode_for_node(node: &WorkNode) -> Result<Self, WorkGraphError> {
        if node.kind == WorkNodeKind::Barrier as u32
            || node.kind == WorkNodeKind::TerminalSignal as u32
        {
            return Ok(Self::empty());
        }
        node.dispatch.validate()?;
        if node.program_va == 0 || node.program_va % 256 != 0 || node.program_va >= (1u64 << 49) {
            return Err(WorkGraphError::InvalidAddress(
                "program_va must be non-zero, 256-byte aligned, and < 2^49",
            ));
        }
        if node.signal_sem_va == 0
            || node.signal_sem_va % 4 != 0
            || node.signal_sem_va >= GP_ENTRY_VA_LIMIT
        {
            return Err(WorkGraphError::InvalidAddress(
                "signal_sem_va must be non-zero, 4-byte aligned, and < 2^40",
            ));
        }
        if node.block_dim[0] == 0
            || node.block_dim[1] == 0
            || node.block_dim[2] == 0
            || node.block_dim[0] > 1024
            || node.block_dim[1] > 1024
            || node.block_dim[2] > 64
        {
            return Err(WorkGraphError::InvalidDispatch(
                "block_dim exceeds Ampere CTA thread limits",
            ));
        }
        if node.register_count == 0 || node.register_count > 255 {
            return Err(WorkGraphError::InvalidDispatch(
                "register_count must be in 1..=255",
            ));
        }

        let mut q = Qmd::default();
        // QMD v03_00 header fields (GA10x / SM 8.6).
        q.set(qmd::QMD_MAJOR_VERSION, 3)?;
        q.set(qmd::QMD_VERSION, 0)?;
        q.set(qmd::SASS_VERSION, 0x86)?;
        q.set(qmd::API_VISIBLE_CALL_LIMIT, API_VISIBLE_CALL_LIMIT_NO_CHECK as u64)?;
        q.set(qmd::SAMPLER_INDEX, SAMPLER_INDEX_INDEPENDENTLY as u64)?;
        q.set(qmd::SM_GLOBAL_CACHING_ENABLE, 1)?;

        // Program address (49-bit).
        q.set(qmd::PROGRAM_ADDRESS_LOWER, node.program_va as u32 as u64)?;
        q.set(qmd::PROGRAM_ADDRESS_UPPER, (node.program_va >> 32) & 0x1_FFFF)?;

        // CTA raster (grid) & thread dimensions (block).
        q.set(qmd::CTA_RASTER_WIDTH, node.dispatch.grid_x as u64)?;
        q.set(qmd::CTA_RASTER_HEIGHT, node.dispatch.grid_y as u64)?;
        q.set(qmd::CTA_RASTER_DEPTH, node.dispatch.grid_z as u64)?;
        q.set(qmd::CTA_THREAD_DIMENSION0, node.block_dim[0] as u64)?;
        q.set(qmd::CTA_THREAD_DIMENSION1, node.block_dim[1] as u64)?;
        q.set(qmd::CTA_THREAD_DIMENSION2, node.block_dim[2] as u64)?;
        q.set(qmd::REGISTER_COUNT_V, node.register_count as u64)?;
        q.set(qmd::BARRIER_COUNT, (node.barrier_count.min(16)) as u64)?;
        if node.shared_mem_bytes > 0 {
            let smem = (node.shared_mem_bytes as u64).min((1 << 18) - 1);
            q.set(qmd::SHARED_MEMORY_SIZE, smem)?;
        }

        // Optional constant buffer 0 (root kernel parameters).
        if node.param_cb_va != 0 {
            if node.param_cb_va % 256 != 0 || node.param_cb_va >= (1u64 << 49) {
                return Err(WorkGraphError::InvalidAddress(
                    "param_cb_va must be 256-byte aligned and < 2^49",
                ));
            }
            if node.param_cb_bytes == 0 || node.param_cb_bytes % 16 != 0 {
                return Err(WorkGraphError::InvalidDispatch(
                    "param_cb_bytes must be non-zero and 16-byte aligned",
                ));
            }
            q.set(qmd::cb_valid(0), 1)?;
            q.set(qmd::cb_addr_lower(0), node.param_cb_va as u32 as u64)?;
            q.set(qmd::cb_addr_upper(0), (node.param_cb_va >> 32) & 0x1_FFFF)?;
            q.set(qmd::cb_size_shifted4(0), (node.param_cb_bytes >> 4) as u64)?;
        }

        // Hardware self-chaining release semaphore: when kernel N finishes all CTAs,
        // the GPU atomically writes `signal_value` to `signal_sem_va` in GDDR6,
        // unblocking dependent nodes' SEMAPHORE_ACQUIRE with zero CPU involvement.
        q.set(qmd::RELEASE0_ENABLE, 1)?;
        q.set(qmd::RELEASE0_ADDRESS_LOWER, node.signal_sem_va as u32 as u64)?;
        q.set(qmd::RELEASE0_ADDRESS_UPPER, (node.signal_sem_va >> 32) & 0xFF)?;
        q.set(qmd::RELEASE0_PAYLOAD_LOWER, node.signal_value as u64)?;
        q.set(qmd::RELEASE0_PAYLOAD_UPPER, 0)?;
        q.set(qmd::RELEASE0_STRUCTURE_SIZE, STRUCTURE_SIZE_ONE_WORD as u64)?;
        q.set(qmd::RELEASE0_MEMBAR_TYPE, MEMBAR_FE_SYSMEMBAR as u64)?;

        Ok(Self { words: q.0 })
    }

    /// View this slot as a [`sex_satin::qmd::Qmd`] for bitfield inspection.
    pub fn as_qmd(&self) -> Qmd {
        Qmd(self.words)
    }

    /// Reconstruct the 40-bit `RELEASE0` semaphore VA encoded in this QMD.
    pub fn release0_address(&self) -> u64 {
        let q = self.as_qmd();
        q.get(qmd::RELEASE0_ADDRESS_LOWER) | (q.get(qmd::RELEASE0_ADDRESS_UPPER) << 32)
    }

    /// Read the 32-bit `RELEASE0` payload encoded in this QMD.
    pub fn release0_payload(&self) -> u32 {
        self.as_qmd().get(qmd::RELEASE0_PAYLOAD_LOWER) as u32
    }

    /// Whether `RELEASE0_ENABLE` is set in this QMD.
    pub fn release0_enabled(&self) -> bool {
        self.as_qmd().get(qmd::RELEASE0_ENABLE) == 1
    }
}

/// GPU-resident 256-byte-aligned ring control header stored at the base of the
/// work-graph's GDDR6 allocation.
#[repr(C, align(256))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkGraphRingHeader {
    pub magic: u32,
    pub version: u32,
    pub owner_pd: u32,
    pub capacity: u32,
    pub node_count: u32,
    pub head: u32,
    pub tail: u32,
    pub epoch: u32,
    pub nodes_va: u64,
    pub qmds_va: u64,
    pub sems_va: u64,
    pub pushbuf_va: u64,
    pub ring_tail_sem_va: u64,
    pub completion_fence_va: u64,
    pub pushbuf_dwords: u32,
    pub max_pushbuf_dwords: u32,
    pub completion_fence_value: u32,
    pub conditional_node_count: u32,
    pub _reserved: [u32; 40],
}

const _: () = assert!(core::mem::size_of::<WorkGraphRingHeader>() == 256);
const _: () = assert!(core::mem::align_of::<WorkGraphRingHeader>() == 256);

/// Physical GDDR6 VRAM allocations backing a [`GpuWorkGraph`].
///
/// All allocations share the same `owner_pd`, so either [`VramBacking::free_all`]
/// or [`VramAllocator::free_owner`] cleanly reclaims 100% of GDDR6 memory with
/// zero leaks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramBacking {
    /// Owning client Protection Domain ID.
    pub owner_pd: u32,
    /// Header (256 B) + `max_nodes * 256 B` [`WorkNode`] ring buffer in GDDR6.
    pub header_and_nodes: VramAlloc,
    /// `max_nodes * 256 B` [`QmdChainSlot`] table in GDDR6.
    pub qmd_slots: VramAlloc,
    /// `(max_nodes + 2) * 64 B` cacheline-aligned semaphore + ring-tail + fence table in GDDR6.
    pub semaphores: VramAlloc,
    /// GPU-resident compiled pushbuffer stream (`0xC56F` + `0xC7C0`) in GDDR6.
    pub pushbuf: VramAlloc,
}

impl VramBacking {
    /// Total physical GDDR6 bytes allocated across all four regions.
    pub const fn total_vram_bytes(&self) -> u64 {
        self.header_and_nodes.size
            + self.qmd_slots.size
            + self.semaphores.size
            + self.pushbuf.size
    }

    /// Explicitly free all four GDDR6 regions back to `vram`.
    pub fn free_all(self, vram: &mut VramAllocator) -> Result<u64, WorkGraphError> {
        let mut freed = 0u64;
        for alloc in [
            self.header_and_nodes,
            self.qmd_slots,
            self.semaphores,
            self.pushbuf,
        ] {
            let r = vram.free(alloc.addr)?;
            freed += r.size;
        }
        Ok(freed)
    }
}

/// Builder specification for inserting a node into a [`GpuWorkGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkNodeSpec {
    pub kind: WorkNodeKind,
    pub dispatch: DispatchIndirectArgs,
    pub block_dim: [u32; 3],
    pub program_va: u64,
    pub param_cb_va: u64,
    pub param_cb_bytes: u32,
    pub shared_mem_bytes: u32,
    pub register_count: u32,
    pub barrier_count: u32,
    pub predicate: Option<ConditionalPredicate>,
    pub layer_index: u16,
    pub op_tag: u32,
}

impl WorkNodeSpec {
    /// Create a standard unconditional compute node specification.
    pub const fn compute(
        program_va: u64,
        dispatch: DispatchIndirectArgs,
        block_dim: [u32; 3],
    ) -> Self {
        Self {
            kind: WorkNodeKind::Compute,
            dispatch,
            block_dim,
            program_va,
            param_cb_va: 0,
            param_cb_bytes: 0,
            shared_mem_bytes: 0,
            register_count: 64,
            barrier_count: 0,
            predicate: None,
            layer_index: 0,
            op_tag: 0,
        }
    }

    /// Create a conditional Mixture-of-Experts branch node gated by `predicate`.
    pub const fn conditional_moe(
        program_va: u64,
        dispatch: DispatchIndirectArgs,
        block_dim: [u32; 3],
        predicate: ConditionalPredicate,
    ) -> Self {
        Self {
            kind: WorkNodeKind::ConditionalMoE,
            dispatch: DispatchIndirectArgs {
                grid_x: dispatch.grid_x,
                grid_y: dispatch.grid_y,
                grid_z: dispatch.grid_z,
                flags: dispatch.flags | DispatchIndirectArgs::FLAG_CONDITIONAL,
            },
            block_dim,
            program_va,
            param_cb_va: 0,
            param_cb_bytes: 0,
            shared_mem_bytes: 0,
            register_count: 64,
            barrier_count: 0,
            predicate: Some(predicate),
            layer_index: predicate.layer_index,
            op_tag: 0,
        }
    }

    /// Create a pure GPU synchronization barrier node (no QMD launch).
    pub const fn barrier(layer_index: u16) -> Self {
        Self {
            kind: WorkNodeKind::Barrier,
            dispatch: DispatchIndirectArgs::new(1, 1, 1),
            block_dim: [1, 1, 1],
            program_va: 0,
            param_cb_va: 0,
            param_cb_bytes: 0,
            shared_mem_bytes: 0,
            register_count: 1,
            barrier_count: 0,
            predicate: None,
            layer_index,
            op_tag: 0,
        }
    }

    /// Attach a 256-byte-aligned constant buffer 0 (root arguments).
    pub const fn with_param_cb(mut self, va: u64, bytes: u32) -> Self {
        self.param_cb_va = va;
        self.param_cb_bytes = bytes;
        self
    }

    /// Configure shared memory and register budget.
    pub const fn with_resources(
        mut self,
        shared_mem_bytes: u32,
        register_count: u32,
        barrier_count: u32,
    ) -> Self {
        self.shared_mem_bytes = shared_mem_bytes;
        self.register_count = register_count;
        self.barrier_count = barrier_count;
        self
    }

    /// Tag layer index and logical operation kind.
    pub const fn with_tag(mut self, layer_index: u16, op_tag: u32) -> Self {
        self.layer_index = layer_index;
        self.op_tag = op_tag;
        self
    }
}

/// Output of [`GpuWorkGraph::compile`]: topologically ordered execution plan,
/// compiled Ampere pushbuffer words, and single 8-byte [`GpEntry`] for
/// zero-CPU submission.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledWorkGraph {
    /// Deterministic topological execution order of all nodes.
    pub topo_order: Vec<NodeId>,
    /// Compiled `0xC56F` + `0xC7C0` GPU pushbuffer words staged into GDDR6.
    pub pushbuf_words: Vec<u32>,
    /// Single 8-byte `AMPERE_CHANNEL_GPFIFO_A` entry submitting the entire graph.
    pub gp_entry: GpEntry,
    /// GDDR6 VA of the terminal completion fence released after the final node.
    pub completion_fence_va: u64,
    /// Fence value written to `completion_fence_va` upon full graph completion.
    pub completion_fence_value: u32,
    /// GDDR6 VA of the ring-tail semaphore advanced by self-chaining kernels.
    pub ring_tail_sem_va: u64,
    /// Total CPU doorbell writes required to execute the entire graph (always `1`).
    pub doorbell_writes: u32,
    /// Total CPU kernel syscalls required to execute the entire graph (always `0`).
    pub cpu_syscalls: u32,
    /// Number of `0xC7C0` `SEND_PCAS_A` compute dispatches encoded in `pushbuf_words`.
    pub send_pcas_count: u32,
    /// Number of `0xC56F` `SEMAPHORE_ACQUIRE` dependency/predicate gates encoded.
    pub semaphore_acquire_count: u32,
    /// Number of conditional MoE branch nodes in this graph.
    pub conditional_moe_count: u32,
    /// Estimated total GPU-side dispatch + inter-kernel chaining overhead in nanoseconds.
    pub estimated_overhead_ns: u64,
}

/// Result of deterministic host-side GPU execution simulation via
/// [`GpuWorkGraph::simulate_execution`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionTrace {
    /// Nodes whose compute kernels actually executed in topological order.
    pub executed_nodes: Vec<NodeId>,
    /// Conditional MoE branch nodes skipped because their router predicate evaluated false.
    pub skipped_moe_nodes: Vec<NodeId>,
    /// Final GDDR6 ring-tail value after all nodes completed.
    pub final_ring_tail: u32,
    /// Final terminal completion fence value written to GDDR6.
    pub final_completion_fence: u32,
    /// Whether the terminal MSI `0x54` non-stall interrupt was signaled.
    pub msi_signaled: bool,
    /// Simulated total dispatch + inter-kernel chaining overhead in nanoseconds.
    pub simulated_overhead_ns: u64,
}

/// GPU-resident persistent indirect dispatch & work-graph ring in 8 GiB GDDR6.
pub struct GpuWorkGraph {
    backing: VramBacking,
    header: WorkGraphRingHeader,
    nodes: Vec<WorkNode>,
    qmd_slots: Vec<QmdChainSlot>,
    /// Outgoing adjacency list (`deps_out[u]` lists all `v` that depend on `u`).
    deps_out: Vec<Vec<NodeId>>,
    /// Incoming dependency list (`deps_in[v]` lists all `u` that `v` waits on).
    deps_in: Vec<Vec<NodeId>>,
    /// Compiled GPU pushbuffer and single GPFIFO entry (populated by `compile()`).
    compiled: Option<CompiledWorkGraph>,
}

impl GpuWorkGraph {
    /// Allocate a GPU-resident work-graph ring in GDDR6 via `vram`, tagged with
    /// `owner_pd`.
    ///
    /// If any allocation fails, all previously acquired extents are rolled back
    /// before returning the error.
    pub fn new_in_vram(
        vram: &mut VramAllocator,
        owner_pd: u32,
        max_nodes: u32,
        max_pushbuf_dwords: u32,
    ) -> Result<Self, WorkGraphError> {
        if max_nodes == 0 {
            return Err(WorkGraphError::InvalidDispatch(
                "max_nodes must be non-zero",
            ));
        }
        if max_pushbuf_dwords == 0 || max_pushbuf_dwords > crate::userd_ring::GP_ENTRY_MAX_DWORDS {
            return Err(WorkGraphError::InvalidDispatch(
                "max_pushbuf_dwords out of GPFIFO range",
            ));
        }

        let header_nodes_bytes = RING_HEADER_BYTES
            .checked_add((max_nodes as u64).checked_mul(WORK_NODE_ALIGN).ok_or(
                WorkGraphError::InvalidDispatch("node table size overflow"),
            )?)
            .ok_or(WorkGraphError::InvalidDispatch("header+nodes overflow"))?;
        let qmd_bytes = (max_nodes as u64)
            .checked_mul(QMD_SLOT_ALIGN)
            .ok_or(WorkGraphError::InvalidDispatch("QMD table size overflow"))?;
        // +2 semaphore slots: [max_nodes] = ring_tail_sem, [max_nodes + 1] = completion_fence.
        let sem_bytes = ((max_nodes as u64) + 2)
            .checked_mul(SEMAPHORE_STRIDE)
            .ok_or(WorkGraphError::InvalidDispatch("semaphore table overflow"))?;
        let pushbuf_bytes = (max_pushbuf_dwords as u64) * 4;

        let header_and_nodes = vram.alloc(header_nodes_bytes, PAGE_4K, owner_pd)?;
        let qmd_slots = match vram.alloc(qmd_bytes, PAGE_4K, owner_pd) {
            Ok(a) => a,
            Err(e) => {
                let _ = vram.free(header_and_nodes.addr);
                return Err(WorkGraphError::Vram(e));
            }
        };
        let semaphores = match vram.alloc(sem_bytes, PAGE_4K, owner_pd) {
            Ok(a) => a,
            Err(e) => {
                let _ = vram.free(qmd_slots.addr);
                let _ = vram.free(header_and_nodes.addr);
                return Err(WorkGraphError::Vram(e));
            }
        };
        let pushbuf = match vram.alloc(pushbuf_bytes, PAGE_4K, owner_pd) {
            Ok(a) => a,
            Err(e) => {
                let _ = vram.free(semaphores.addr);
                let _ = vram.free(qmd_slots.addr);
                let _ = vram.free(header_and_nodes.addr);
                return Err(WorkGraphError::Vram(e));
            }
        };

        // Ensure all GPU addresses fit within 40-bit GPFIFO / SEND_PCAS_A space.
        for alloc in [header_and_nodes, qmd_slots, semaphores, pushbuf] {
            if alloc.end() > GP_ENTRY_VA_LIMIT {
                let backing = VramBacking {
                    owner_pd,
                    header_and_nodes,
                    qmd_slots,
                    semaphores,
                    pushbuf,
                };
                let _ = backing.free_all(vram);
                return Err(WorkGraphError::InvalidAddress(
                    "VRAM allocation exceeds 40-bit GPFIFO/QMD VA ceiling",
                ));
            }
        }

        let backing = VramBacking {
            owner_pd,
            header_and_nodes,
            qmd_slots,
            semaphores,
            pushbuf,
        };

        let nodes_va = header_and_nodes.addr + RING_HEADER_BYTES;
        let qmds_va = qmd_slots.addr;
        let sems_va = semaphores.addr;
        let ring_tail_sem_va = sems_va + (max_nodes as u64) * SEMAPHORE_STRIDE;
        let completion_fence_va = sems_va + ((max_nodes as u64) + 1) * SEMAPHORE_STRIDE;

        let header = WorkGraphRingHeader {
            magic: WORKGRAPH_MAGIC,
            version: WORKGRAPH_VERSION,
            owner_pd,
            capacity: max_nodes,
            node_count: 0,
            head: 0,
            tail: 0,
            epoch: 1,
            nodes_va,
            qmds_va,
            sems_va,
            pushbuf_va: pushbuf.addr,
            ring_tail_sem_va,
            completion_fence_va,
            pushbuf_dwords: 0,
            max_pushbuf_dwords,
            completion_fence_value: 0,
            conditional_node_count: 0,
            _reserved: [0u32; 40],
        };

        Ok(Self {
            backing,
            header,
            nodes: Vec::with_capacity(max_nodes as usize),
            qmd_slots: Vec::with_capacity(max_nodes as usize),
            deps_out: Vec::with_capacity(max_nodes as usize),
            deps_in: Vec::with_capacity(max_nodes as usize),
            compiled: None,
        })
    }

    /// Owning Protection Domain ID.
    pub const fn owner_pd(&self) -> u32 {
        self.backing.owner_pd
    }

    /// Physical GDDR6 VRAM backing receipts.
    pub const fn vram_backing(&self) -> &VramBacking {
        &self.backing
    }

    /// GPU-resident ring control header.
    pub const fn header(&self) -> &WorkGraphRingHeader {
        &self.header
    }

    /// All 256-byte-aligned [`WorkNode`] entries currently in the graph.
    pub fn nodes(&self) -> &[WorkNode] {
        &self.nodes
    }

    /// All 256-byte-aligned Ampere [`QmdChainSlot`] entries currently in the graph.
    pub fn qmd_slots(&self) -> &[QmdChainSlot] {
        &self.qmd_slots
    }

    /// Number of nodes added so far.
    pub fn node_count(&self) -> u32 {
        self.nodes.len() as u32
    }

    /// Compiled work-graph state, if [`Self::compile`] has succeeded since the last edit.
    pub fn compiled(&self) -> Option<&CompiledWorkGraph> {
        self.compiled.as_ref()
    }

    /// 256-byte-aligned GDDR6 VA of `WorkNode[id]`.
    pub fn node_va(&self, id: NodeId) -> Option<u64> {
        if (id as usize) < self.nodes.len() {
            Some(self.header.nodes_va + (id as u64) * WORK_NODE_ALIGN)
        } else {
            None
        }
    }

    /// 256-byte-aligned GDDR6 VA of `QmdChainSlot[id]`.
    pub fn qmd_va(&self, id: NodeId) -> Option<u64> {
        if (id as usize) < self.nodes.len() {
            Some(self.header.qmds_va + (id as u64) * QMD_SLOT_ALIGN)
        } else {
            None
        }
    }

    /// 64-byte-aligned GDDR6 VA of `Semaphore[id]`.
    pub fn sem_va(&self, id: NodeId) -> Option<u64> {
        if (id as usize) < self.nodes.len() {
            Some(self.header.sems_va + (id as u64) * SEMAPHORE_STRIDE)
        } else {
            None
        }
    }

    /// Incoming dependencies of `id`.
    pub fn dependencies_of(&self, id: NodeId) -> Option<&[NodeId]> {
        self.deps_in.get(id as usize).map(Vec::as_slice)
    }

    /// Append a new node to the work-graph ring, encoding its 256-byte-aligned
    /// [`WorkNode`] and [`QmdChainSlot`].
    pub fn add_node(&mut self, spec: WorkNodeSpec) -> Result<NodeId, WorkGraphError> {
        let idx = self.nodes.len() as u32;
        if idx >= self.header.capacity {
            return Err(WorkGraphError::CapacityExceeded {
                capacity: self.header.capacity,
                requested: idx + 1,
            });
        }

        let (pred_va, pred_expected, pred_op, moe_expert_id) = match spec.predicate {
            Some(p) => {
                if p.predicate_va == 0
                    || p.predicate_va % 4 != 0
                    || p.predicate_va >= GP_ENTRY_VA_LIMIT
                {
                    return Err(WorkGraphError::InvalidAddress(
                        "predicate_va must be non-zero, 4-byte aligned, and < 2^40",
                    ));
                }
                (
                    p.predicate_va,
                    p.expected_value,
                    p.op as u32,
                    p.expert_id,
                )
            }
            None => {
                if spec.kind == WorkNodeKind::ConditionalMoE {
                    return Err(WorkGraphError::InvalidDispatch(
                        "ConditionalMoE node requires a ConditionalPredicate",
                    ));
                }
                (0, 0, PredicateOp::Always as u32, 0)
            }
        };

        let qmd_slot_va = self.header.qmds_va + (idx as u64) * QMD_SLOT_ALIGN;
        let signal_sem_va = self.header.sems_va + (idx as u64) * SEMAPHORE_STRIDE;
        let signal_value = idx + 1;

        let node = WorkNode {
            node_id: idx,
            kind: spec.kind as u32,
            dispatch: spec.dispatch,
            block_dim: spec.block_dim,
            register_count: spec.register_count,
            shared_mem_bytes: spec.shared_mem_bytes,
            barrier_count: spec.barrier_count,
            param_cb_bytes: spec.param_cb_bytes,
            signal_value,
            program_va: spec.program_va,
            param_cb_va: spec.param_cb_va,
            qmd_slot_va,
            signal_sem_va,
            predicate_va: pred_va,
            predicate_expected: pred_expected,
            predicate_op: pred_op,
            moe_expert_id,
            layer_index: spec.layer_index,
            op_tag: spec.op_tag,
            dep_count: 0,
            topo_index: 0,
            _reserved: [0u32; 31],
        };

        let qmd_slot = QmdChainSlot::encode_for_node(&node)?;

        self.nodes.push(node);
        self.qmd_slots.push(qmd_slot);
        self.deps_out.push(Vec::new());
        self.deps_in.push(Vec::new());
        self.header.node_count = self.nodes.len() as u32;
        if spec.kind == WorkNodeKind::ConditionalMoE {
            self.header.conditional_node_count += 1;
        }
        // Invalidate any stale compiled stream.
        self.compiled = None;

        Ok(idx)
    }

    /// Add a directed DAG dependency edge `from -> to` (`to` waits on `from`'s
    /// GDDR6 completion semaphore before launching).
    pub fn add_edge(&mut self, from: NodeId, to: NodeId) -> Result<(), WorkGraphError> {
        let count = self.nodes.len() as u32;
        if from >= count {
            return Err(WorkGraphError::InvalidNodeId(from));
        }
        if to >= count {
            return Err(WorkGraphError::InvalidNodeId(to));
        }
        if from == to {
            return Err(WorkGraphError::SelfDependency(from));
        }
        if self.deps_in[to as usize].contains(&from) {
            return Err(WorkGraphError::DuplicateEdge { from, to });
        }

        self.deps_out[from as usize].push(to);
        self.deps_in[to as usize].push(from);
        self.nodes[to as usize].dep_count = self.deps_in[to as usize].len() as u32;
        self.compiled = None;
        Ok(())
    }

    /// Topologically sort the DAG (rejecting any cycle), encode the self-chaining
    /// Ampere `0xC56F` `SEMAPHORE_ACQUIRE` + `0xC7C0` `SEND_PCAS_A` pushbuffer
    /// stream into GDDR6, and produce a single 8-byte [`GpEntry`].
    pub fn compile(&mut self) -> Result<&CompiledWorkGraph, WorkGraphError> {
        let n = self.nodes.len();
        if n == 0 {
            return Err(WorkGraphError::EmptyGraph);
        }

        // Kahn's topological sort with deterministic BTreeSet tie-breaking by NodeId.
        let mut in_degree: Vec<usize> = self.deps_in.iter().map(Vec::len).collect();
        let mut ready = BTreeSet::new();
        for (id, &deg) in in_degree.iter().enumerate() {
            if deg == 0 {
                ready.insert(id as NodeId);
            }
        }

        let mut topo_order = Vec::with_capacity(n);
        while let Some(u) = ready.pop_first() {
            topo_order.push(u);
            for &v in &self.deps_out[u as usize] {
                let d = &mut in_degree[v as usize];
                *d -= 1;
                if *d == 0 {
                    ready.insert(v);
                }
            }
        }

        if topo_order.len() != n {
            return Err(WorkGraphError::CycleDetected {
                unresolved_nodes: n - topo_order.len(),
            });
        }

        for (pos, &node_id) in topo_order.iter().enumerate() {
            self.nodes[node_id as usize].topo_index = pos as u32;
        }

        // Build the GPU-resident Ampere pushbuffer stream:
        //   1. Bind AMPERE_COMPUTE_B (0xC7C0) on SUBC_COMPUTE.
        //   2. For each node in topological order:
        //      a. Emit 0xC56F SEMAPHORE_ACQUIRE (GEQ) for every DAG dependency.
        //      b. If ConditionalMoE: emit conditional 0xC56F predicate acquire / gate.
        //      c. If Compute / ConditionalMoE: emit 0xC7C0 INVALIDATE_SHADER_CACHES_NO_WFI,
        //         SEND_PCAS_A(qmd_va >> 8), SEND_SIGNALING_PCAS2_B(INVALIDATE_COPY_SCHEDULE).
        //         (QMD RELEASE0 atomically writes signal_value to signal_sem_va on completion.)
        //      d. If Barrier: emit 0xC56F EXECUTE_RELEASE to signal_sem_va + ring_tail_sem_va.
        //   3. Terminal release: advance ring_tail_sem_va to n, release completion_fence_va,
        //      issue MEMBAR_SYS, and fire NON_STALL_INTERRUPT (MSI 0x54).
        let mut words: Vec<u32> = Vec::with_capacity(n * 16 + 32);

        // Bind compute class 0xC7C0 once at stream head.
        words.push(push::header(1, SUBC_COMPUTE, push::method::SET_OBJECT, 1));
        words.push(AMPERE_COMPUTE_B);

        let mut send_pcas_count = 0u32;
        let mut semaphore_acquire_count = 0u32;
        let mut conditional_moe_count = 0u32;

        for (step, &node_id) in topo_order.iter().enumerate() {
            let node = self.nodes[node_id as usize];

            // (a) Emit GPU-side SEMAPHORE_ACQUIRE for each incoming dependency.
            for &dep_id in &self.deps_in[node_id as usize] {
                let dep = self.nodes[dep_id as usize];
                emit_sem_acquire(
                    &mut words,
                    dep.signal_sem_va,
                    dep.signal_value,
                    c56f_methods::EXECUTE_ACQUIRE_GEQ,
                );
                semaphore_acquire_count += 1;
            }

            // (b) Conditional MoE router predicate gate.
            if node.kind == WorkNodeKind::ConditionalMoE as u32 {
                conditional_moe_count += 1;
                let op_word = match node.predicate_op {
                    x if x == PredicateOp::Equal as u32 => c56f_methods::EXECUTE_ACQUIRE_STRICT_EQ,
                    _ => c56f_methods::EXECUTE_ACQUIRE_GEQ,
                };
                emit_sem_acquire(&mut words, node.predicate_va, node.predicate_expected, op_word);
                semaphore_acquire_count += 1;
            }

            // (c) Dispatch QMD via Ampere 0xC7C0 SEND_PCAS_A or advance barrier semaphore.
            if node.kind == WorkNodeKind::Compute as u32
                || node.kind == WorkNodeKind::ConditionalMoE as u32
            {
                let mut dispatch_buf = [0u32; 6];
                let mut p = push::Push::new(&mut dispatch_buf);
                push::dispatch(&mut p, node.qmd_slot_va)?;
                words.extend_from_slice(p.words());
                send_pcas_count += 1;
            } else {
                // Barrier or TerminalSignal: release node semaphore in-stream.
                emit_sem_release(&mut words, node.signal_sem_va, node.signal_value);
            }

            // Advance GDDR6 ring tail after each node completes so GPU-side monitors
            // observe exact progress with zero CPU polling.
            emit_sem_release(&mut words, self.header.ring_tail_sem_va, (step + 1) as u32);
        }

        // Terminal token-complete fence + system membar + MSI 0x54 non-stall interrupt.
        let fence_value = self.header.epoch;
        emit_sem_release(&mut words, self.header.completion_fence_va, fence_value);
        words.push(c56f_methods::inc_host(c56f_methods::MEM_OP_A, 4));
        words.push(0);
        words.push(0);
        words.push(0);
        words.push(c56f_methods::MEMBAR_SYS);
        words.push(c56f_methods::inc_host(
            c56f_methods::NON_STALL_INTERRUPT,
            1,
        ));
        words.push(0);

        let dwords = words.len() as u32;
        if dwords > self.header.max_pushbuf_dwords {
            return Err(WorkGraphError::CapacityExceeded {
                capacity: self.header.max_pushbuf_dwords,
                requested: dwords,
            });
        }

        // Encode single GPFIFO entry covering the entire work-graph pushbuffer.
        let gp_entry = GpEntry::encode(self.header.pushbuf_va, dwords, true)?;

        self.header.pushbuf_dwords = dwords;
        self.header.tail = n as u32;
        self.header.completion_fence_value = fence_value;

        let estimated_overhead_ns = SEXOS_DOORBELL_SUBMIT_NS
            + (send_pcas_count.saturating_sub(1) as u64) * SEXOS_WORKGRAPH_CHAIN_NS;

        self.compiled = Some(CompiledWorkGraph {
            topo_order,
            pushbuf_words: words,
            gp_entry,
            completion_fence_va: self.header.completion_fence_va,
            completion_fence_value: fence_value,
            ring_tail_sem_va: self.header.ring_tail_sem_va,
            doorbell_writes: 1,
            cpu_syscalls: 0,
            send_pcas_count,
            semaphore_acquire_count,
            conditional_moe_count,
            estimated_overhead_ns,
        });

        Ok(self.compiled.as_ref().expect("just populated"))
    }

    /// Submit the entire compiled work-graph to a capability-isolated
    /// [`DirectDoorbellChannel`] in **1 zero-syscall `USERD` doorbell write**.
    pub fn submit_to_doorbell(
        &self,
        channel: &mut DirectDoorbellChannel,
        transport: &mut impl DoorbellTransport,
    ) -> Result<SubmitReceipt, WorkGraphError> {
        let compiled = self.compiled.as_ref().ok_or(WorkGraphError::NotCompiled)?;
        let receipt = channel.submit_zero_syscall(
            transport,
            self.header.pushbuf_va,
            compiled.pushbuf_words.len() as u32,
            true,
        )?;
        Ok(receipt)
    }

    /// Deterministically simulate GPU-side zero-CPU work-graph execution on the
    /// host, honoring `router_predicates` (mapping GDDR6 predicate VA -> 32-bit
    /// router output word) for conditional MoE branches.
    pub fn simulate_execution(
        &self,
        router_predicates: &BTreeMap<u64, u32>,
    ) -> Result<ExecutionTrace, WorkGraphError> {
        let compiled = self.compiled.as_ref().ok_or(WorkGraphError::NotCompiled)?;

        let mut sem_mem: BTreeMap<u64, u32> = BTreeMap::new();
        let mut executed_nodes = Vec::new();
        let mut skipped_moe_nodes = Vec::new();
        let mut ring_tail = 0u32;

        for (step, &node_id) in compiled.topo_order.iter().enumerate() {
            let node = self.nodes[node_id as usize];

            // Verify every incoming dependency semaphore has been released in GDDR6.
            for &dep_id in &self.deps_in[node_id as usize] {
                let dep = self.nodes[dep_id as usize];
                let observed = sem_mem.get(&dep.signal_sem_va).copied().unwrap_or(0);
                debug_assert!(
                    observed >= dep.signal_value,
                    "topological dependency semaphore not satisfied"
                );
            }

            // Evaluate conditional MoE router predicate if present.
            if node.kind == WorkNodeKind::ConditionalMoE as u32 {
                let pred = ConditionalPredicate {
                    predicate_va: node.predicate_va,
                    expected_value: node.predicate_expected,
                    op: match node.predicate_op {
                        1 => PredicateOp::Equal,
                        2 => PredicateOp::GreaterOrEqual,
                        3 => PredicateOp::BitSet,
                        _ => PredicateOp::Always,
                    },
                    expert_id: node.moe_expert_id,
                    layer_index: node.layer_index,
                };
                let router_word = router_predicates
                    .get(&node.predicate_va)
                    .copied()
                    .unwrap_or(0);
                if pred.evaluate(router_word) {
                    // Verify QMD slot is valid & self-chaining RELEASE0 matches node.
                    let qmd_slot = &self.qmd_slots[node_id as usize];
                    debug_assert!(qmd_slot.release0_enabled());
                    debug_assert_eq!(qmd_slot.release0_address(), node.signal_sem_va);
                    debug_assert_eq!(qmd_slot.release0_payload(), node.signal_value);
                    executed_nodes.push(node_id);
                } else {
                    skipped_moe_nodes.push(node_id);
                }
                // Release semaphore so downstream MoE Combine node can proceed.
                sem_mem.insert(node.signal_sem_va, node.signal_value);
            } else if node.kind == WorkNodeKind::Compute as u32 {
                let qmd_slot = &self.qmd_slots[node_id as usize];
                debug_assert!(qmd_slot.release0_enabled());
                debug_assert_eq!(qmd_slot.release0_address(), node.signal_sem_va);
                debug_assert_eq!(qmd_slot.release0_payload(), node.signal_value);
                executed_nodes.push(node_id);
                sem_mem.insert(node.signal_sem_va, node.signal_value);
            } else {
                // Barrier or TerminalSignal.
                sem_mem.insert(node.signal_sem_va, node.signal_value);
            }

            ring_tail = (step + 1) as u32;
            sem_mem.insert(self.header.ring_tail_sem_va, ring_tail);
        }

        sem_mem.insert(
            compiled.completion_fence_va,
            compiled.completion_fence_value,
        );

        let executed_kernels = executed_nodes.len() as u64;
        let simulated_overhead_ns = SEXOS_DOORBELL_SUBMIT_NS
            + executed_kernels.saturating_sub(1) * SEXOS_WORKGRAPH_CHAIN_NS;

        Ok(ExecutionTrace {
            executed_nodes,
            skipped_moe_nodes,
            final_ring_tail: ring_tail,
            final_completion_fence: compiled.completion_fence_value,
            msi_signaled: true,
            simulated_overhead_ns,
        })
    }

    /// Explicitly release all GDDR6 VRAM allocations owned by this work-graph.
    pub fn release_vram(self, vram: &mut VramAllocator) -> Result<u64, WorkGraphError> {
        self.backing.free_all(vram)
    }
}

#[inline]
fn emit_sem_acquire(words: &mut Vec<u32>, va: u64, payload: u32, execute_op: u32) {
    words.push(c56f_methods::inc_host(c56f_methods::SEM_ADDR_LO, 3));
    words.push(va as u32);
    words.push((va >> 32) as u32);
    words.push(payload);
    words.push(c56f_methods::inc_host(c56f_methods::SEM_EXECUTE, 1));
    words.push(execute_op);
}

#[inline]
fn emit_sem_release(words: &mut Vec<u32>, va: u64, payload: u32) {
    words.push(c56f_methods::inc_host(c56f_methods::SEM_ADDR_LO, 3));
    words.push(va as u32);
    words.push((va >> 32) as u32);
    words.push(payload);
    words.push(c56f_methods::inc_host(c56f_methods::SEM_EXECUTE, 1));
    words.push(c56f_methods::EXECUTE_RELEASE);
}

// ============================================================================
// LLM Autoregressive Token Decode Graph Builder (`LlmDecodeGraphPlan`)
// ============================================================================

/// Logical transformer operation tag stored in [`WorkNode::op_tag`].
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LlmOpKind {
    RmsNormAttn = 1,
    QkvGemm = 2,
    Rope = 3,
    FlashAttention = 4,
    OutProj = 5,
    RmsNormMlp = 6,
    SwiGluMlp = 7,
    MoERouter = 8,
    MoEExpert = 9,
    MoECombine = 10,
    FinalRmsNorm = 11,
    LogitsGemm = 12,
}

/// Optional Mixture-of-Experts configuration for sparse transformer layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoEConfig {
    /// Total number of routed experts per layer (e.g. `8` for Mixtral 8x7B).
    pub num_experts: u16,
    /// Active experts selected per token (e.g. `2` for top-2 routing).
    pub top_k: u16,
    /// Base GDDR6 VA where per-layer router bitmasks are written (`layer * 64`).
    pub router_mask_base_va: u64,
}

/// Transformer model dimensions and GPU VA layout for [`LlmDecodeGraphPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LlmModelConfig {
    /// Number of transformer layers (e.g. `32` for Llama-3 8B, `80` for Llama-3 70B).
    pub num_layers: u32,
    /// Model hidden dimension (`d_model`).
    pub hidden_dim: u32,
    /// Number of query attention heads.
    pub num_heads: u32,
    /// Number of key/value heads (GQA).
    pub num_kv_heads: u32,
    /// Feed-forward intermediate dimension.
    pub ffn_dim: u32,
    /// Output vocabulary size for the `lm_head` logits projection.
    pub vocab_size: u32,
    /// Optional Mixture-of-Experts routing configuration.
    pub moe: Option<MoEConfig>,
    /// Base 256-byte-aligned GPU VA of the compiled SASS kernel table.
    pub kernel_base_va: u64,
    /// Base 256-byte-aligned GPU VA of constant-buffer parameter blocks.
    pub param_cb_base_va: u64,
}

impl LlmModelConfig {
    /// Llama-3 8B-class 32-layer dense transformer preset.
    pub const fn llama_8b_32l() -> Self {
        Self {
            num_layers: 32,
            hidden_dim: 4096,
            num_heads: 32,
            num_kv_heads: 8,
            ffn_dim: 14336,
            vocab_size: 128_256,
            moe: None,
            kernel_base_va: 0x0000_0000_1000_0000,
            param_cb_base_va: 0x0000_0000_1100_0000,
        }
    }

    /// Llama-3 70B-class 80-layer dense transformer preset.
    pub const fn llama_70b_80l() -> Self {
        Self {
            num_layers: 80,
            hidden_dim: 8192,
            num_heads: 64,
            num_kv_heads: 8,
            ffn_dim: 28672,
            vocab_size: 128_256,
            moe: None,
            kernel_base_va: 0x0000_0000_1000_0000,
            param_cb_base_va: 0x0000_0000_1100_0000,
        }
    }

    /// Mixtral 8x7B-class 32-layer conditional MoE transformer preset (8 experts, top-2).
    pub const fn mixtral_8x7b_32l() -> Self {
        Self {
            num_layers: 32,
            hidden_dim: 4096,
            num_heads: 32,
            num_kv_heads: 8,
            ffn_dim: 14336,
            vocab_size: 32_000,
            moe: Some(MoEConfig {
                num_experts: 8,
                top_k: 2,
                router_mask_base_va: 0x0000_0000_1200_0000,
            }),
            kernel_base_va: 0x0000_0000_1000_0000,
            param_cb_base_va: 0x0000_0000_1100_0000,
        }
    }

    /// Validate model dimensions and GPU VA alignment.
    pub const fn validate(&self) -> Result<(), WorkGraphError> {
        if self.num_layers == 0 || self.num_layers > 256 {
            return Err(WorkGraphError::InvalidModelConfig(
                "num_layers must be in 1..=256",
            ));
        }
        if self.hidden_dim == 0 || self.num_heads == 0 || self.num_kv_heads == 0 {
            return Err(WorkGraphError::InvalidModelConfig(
                "hidden_dim, num_heads, and num_kv_heads must be non-zero",
            ));
        }
        if self.ffn_dim == 0 || self.vocab_size == 0 {
            return Err(WorkGraphError::InvalidModelConfig(
                "ffn_dim and vocab_size must be non-zero",
            ));
        }
        if self.kernel_base_va == 0
            || self.kernel_base_va % 256 != 0
            || self.param_cb_base_va == 0
            || self.param_cb_base_va % 256 != 0
        {
            return Err(WorkGraphError::InvalidModelConfig(
                "kernel_base_va and param_cb_base_va must be non-zero and 256-byte aligned",
            ));
        }
        if let Some(moe) = self.moe {
            if moe.num_experts == 0 || moe.num_experts > 32 {
                return Err(WorkGraphError::InvalidModelConfig(
                    "moe.num_experts must be in 1..=32",
                ));
            }
            if moe.top_k == 0 || moe.top_k > moe.num_experts {
                return Err(WorkGraphError::InvalidModelConfig(
                    "moe.top_k must be in 1..=num_experts",
                ));
            }
            if moe.router_mask_base_va == 0
                || moe.router_mask_base_va % 64 != 0
                || moe.router_mask_base_va >= GP_ENTRY_VA_LIMIT
            {
                return Err(WorkGraphError::InvalidModelConfig(
                    "moe.router_mask_base_va must be 64-byte aligned and < 2^40",
                ));
            }
        }
        Ok(())
    }

    /// GDDR6 VA of the router bitmask word for `layer` (when MoE is enabled).
    pub const fn router_mask_va(&self, layer: u32) -> Option<u64> {
        match self.moe {
            Some(moe) => Some(moe.router_mask_base_va + (layer as u64) * SEMAPHORE_STRIDE),
            None => None,
        }
    }

    const fn kernel_va(&self, op: LlmOpKind) -> u64 {
        self.kernel_base_va + (op as u64) * 0x1000
    }
}

/// Node IDs emitted for a single transformer layer inside [`LlmDecodeGraphPlan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerNodeMap {
    pub layer_index: u32,
    pub rms_norm_attn: NodeId,
    pub qkv_gemm: NodeId,
    pub rope: NodeId,
    pub flash_attention: NodeId,
    pub out_proj: NodeId,
    pub rms_norm_mlp: NodeId,
    /// Dense SwiGLU MLP node (present when `moe` is `None`).
    pub swiglu_mlp: Option<NodeId>,
    /// MoE router node (present when `moe` is `Some`).
    pub moe_router: Option<NodeId>,
    /// Conditional MoE expert branch nodes (present when `moe` is `Some`).
    pub moe_experts: Vec<NodeId>,
    /// MoE combine + residual add node (present when `moe` is `Some`).
    pub moe_combine: Option<NodeId>,
}

/// Exact CPU-overhead and dispatch-latency savings of a single zero-CPU
/// [`GpuWorkGraph`] submission vs traditional per-kernel OS submits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OverheadComparison {
    /// Total compute kernels chained in one autoregressive token decode step.
    pub total_kernels: u32,
    /// SexOS `USERD` doorbell writes per token (`1`).
    pub sexos_doorbell_writes: u32,
    /// SexOS CPU syscalls per token (`0`).
    pub sexos_cpu_syscalls: u32,
    /// Equivalent Linux `DRM_IOCTL` submits per token (`total_kernels`).
    pub linux_ioctl_submits: u32,
    /// Equivalent Windows WDDM `D3DKMTSubmitCommand` submits per token (`total_kernels`).
    pub wddm_submits: u32,
    /// SexOS total submission + GPU self-chaining overhead in nanoseconds.
    pub sexos_overhead_ns: u64,
    /// Linux `ioctl` (`25 µs`/submit) CPU submission overhead in nanoseconds.
    pub linux_ioctl_overhead_ns: u64,
    /// Windows WDDM (`50 µs`/submit) CPU submission overhead in nanoseconds.
    pub wddm_overhead_ns: u64,
    /// Nanoseconds saved per token vs Linux `ioctl`.
    pub saved_vs_linux_ns: u64,
    /// Nanoseconds saved per token vs Windows WDDM.
    pub saved_vs_wddm_ns: u64,
    /// Speedup factor vs Linux `ioctl`, scaled by `100` (e.g. `24042` = `240.42×`).
    pub speedup_vs_linux_x100: u64,
    /// Speedup factor vs Windows WDDM, scaled by `100` (e.g. `48085` = `480.85×`).
    pub speedup_vs_wddm_x100: u64,
}

impl OverheadComparison {
    /// Compute exact CPU-overhead & latency savings for `total_kernels` chained
    /// into a single zero-CPU GPU work-graph submission.
    pub const fn compute(total_kernels: u32) -> Self {
        let k = total_kernels as u64;
        let sexos_overhead_ns =
            SEXOS_DOORBELL_SUBMIT_NS + k.saturating_sub(1) * SEXOS_WORKGRAPH_CHAIN_NS;
        let linux_ioctl_overhead_ns = k * LINUX_IOCTL_US_PER_SUBMIT * 1_000;
        let wddm_overhead_ns = k * WDDM_US_PER_SUBMIT * 1_000;
        let saved_vs_linux_ns = linux_ioctl_overhead_ns.saturating_sub(sexos_overhead_ns);
        let saved_vs_wddm_ns = wddm_overhead_ns.saturating_sub(sexos_overhead_ns);
        let speedup_vs_linux_x100 = if sexos_overhead_ns > 0 {
            (linux_ioctl_overhead_ns * 100) / sexos_overhead_ns
        } else {
            0
        };
        let speedup_vs_wddm_x100 = if sexos_overhead_ns > 0 {
            (wddm_overhead_ns * 100) / sexos_overhead_ns
        } else {
            0
        };

        Self {
            total_kernels,
            sexos_doorbell_writes: 1,
            sexos_cpu_syscalls: 0,
            linux_ioctl_submits: total_kernels,
            wddm_submits: total_kernels,
            sexos_overhead_ns,
            linux_ioctl_overhead_ns,
            wddm_overhead_ns,
            saved_vs_linux_ns,
            saved_vs_wddm_ns,
            speedup_vs_linux_x100,
            speedup_vs_wddm_x100,
        }
    }
}

/// Complete autoregressive LLM token decode work-graph plan
/// (`RMSNorm -> QKV GEMM -> RoPE -> FlashAttention -> OutProj -> RMSNorm -> SwiGLU/MoE -> FinalRMSNorm -> Logits`)
/// compiled into a single zero-CPU GDDR6 [`GpuWorkGraph`].
pub struct LlmDecodeGraphPlan {
    config: LlmModelConfig,
    graph: GpuWorkGraph,
    layers: Vec<LayerNodeMap>,
    final_rms_norm: NodeId,
    logits_gemm: NodeId,
    overhead: OverheadComparison,
}

impl LlmDecodeGraphPlan {
    /// Build and compile a full 32–80+ layer autoregressive token decode
    /// work-graph in GDDR6 via `vram`, tagged with `owner_pd`.
    pub fn build(
        vram: &mut VramAllocator,
        owner_pd: u32,
        config: LlmModelConfig,
    ) -> Result<Self, WorkGraphError> {
        config.validate()?;

        let nodes_per_layer: u32 = match config.moe {
            None => 7, // RMSNorm, QKV, RoPE, FlashAttn, OutProj, RMSNorm, SwiGLU
            Some(m) => 6 + 1 + (m.num_experts as u32) + 1, // + Router + E experts + Combine
        };
        let total_nodes = config.num_layers * nodes_per_layer + 2; // + FinalRMSNorm + Logits
        // Conservative upper bound on pushbuffer dwords:
        // ~28 dwords/node (acquires + dispatch + ring tail) + fan-in acquires for MoE Combine + 32 header/footer.
        let extra_fanin_dwords = match config.moe {
            Some(m) => config.num_layers * (m.num_experts as u32) * 8,
            None => 0,
        };
        let max_pushbuf_dwords = total_nodes * 32 + extra_fanin_dwords + 64;

        let mut graph =
            GpuWorkGraph::new_in_vram(vram, owner_pd, total_nodes, max_pushbuf_dwords)?;
        let mut layers = Vec::with_capacity(config.num_layers as usize);

        let hidden_tiles = config.hidden_dim.div_ceil(128).max(1);
        let qkv_tiles = (config.hidden_dim * 3).div_ceil(128).max(1);
        let ffn_tiles = config.ffn_dim.div_ceil(128).max(1);
        let vocab_tiles = config.vocab_size.div_ceil(128).max(1);

        let mut prev_tail: Option<NodeId> = None;
        let mut cb_index: u64 = 0;

        let mut next_cb = |base: u64| -> u64 {
            let va = base + cb_index * 256;
            cb_index += 1;
            va
        };

        for layer in 0..config.num_layers {
            let l16 = layer as u16;

            // 1. Pre-Attention RMSNorm
            let rms_norm_attn = graph.add_node(
                WorkNodeSpec::compute(
                    config.kernel_va(LlmOpKind::RmsNormAttn),
                    DispatchIndirectArgs::new(1, 1, 1),
                    [256, 1, 1],
                )
                .with_param_cb(next_cb(config.param_cb_base_va), 256)
                .with_resources(4096, 48, 1)
                .with_tag(l16, LlmOpKind::RmsNormAttn as u32),
            )?;
            if let Some(prev) = prev_tail {
                graph.add_edge(prev, rms_norm_attn)?;
            }

            // 2. QKV GEMM
            let qkv_gemm = graph.add_node(
                WorkNodeSpec::compute(
                    config.kernel_va(LlmOpKind::QkvGemm),
                    DispatchIndirectArgs::new(qkv_tiles, 1, 1),
                    [128, 1, 1],
                )
                .with_param_cb(next_cb(config.param_cb_base_va), 256)
                .with_resources(16384, 96, 1)
                .with_tag(l16, LlmOpKind::QkvGemm as u32),
            )?;
            graph.add_edge(rms_norm_attn, qkv_gemm)?;

            // 3. RoPE + KV-cache append
            let rope = graph.add_node(
                WorkNodeSpec::compute(
                    config.kernel_va(LlmOpKind::Rope),
                    DispatchIndirectArgs::new(config.num_heads, 1, 1),
                    [128, 1, 1],
                )
                .with_param_cb(next_cb(config.param_cb_base_va), 256)
                .with_resources(0, 40, 0)
                .with_tag(l16, LlmOpKind::Rope as u32),
            )?;
            graph.add_edge(qkv_gemm, rope)?;

            // 4. FlashAttention (paged KV decode)
            let flash_attention = graph.add_node(
                WorkNodeSpec::compute(
                    config.kernel_va(LlmOpKind::FlashAttention),
                    DispatchIndirectArgs::new(config.num_heads, 1, 1),
                    [128, 1, 1],
                )
                .with_param_cb(next_cb(config.param_cb_base_va), 256)
                .with_resources(32768, 128, 2)
                .with_tag(l16, LlmOpKind::FlashAttention as u32),
            )?;
            graph.add_edge(rope, flash_attention)?;

            // 5. OutProj + residual add
            let out_proj = graph.add_node(
                WorkNodeSpec::compute(
                    config.kernel_va(LlmOpKind::OutProj),
                    DispatchIndirectArgs::new(hidden_tiles, 1, 1),
                    [128, 1, 1],
                )
                .with_param_cb(next_cb(config.param_cb_base_va), 256)
                .with_resources(16384, 96, 1)
                .with_tag(l16, LlmOpKind::OutProj as u32),
            )?;
            graph.add_edge(flash_attention, out_proj)?;

            // 6. Pre-MLP RMSNorm
            let rms_norm_mlp = graph.add_node(
                WorkNodeSpec::compute(
                    config.kernel_va(LlmOpKind::RmsNormMlp),
                    DispatchIndirectArgs::new(1, 1, 1),
                    [256, 1, 1],
                )
                .with_param_cb(next_cb(config.param_cb_base_va), 256)
                .with_resources(4096, 48, 1)
                .with_tag(l16, LlmOpKind::RmsNormMlp as u32),
            )?;
            graph.add_edge(out_proj, rms_norm_mlp)?;

            // 7. Dense SwiGLU MLP OR Conditional MoE Router -> Experts -> Combine
            let (swiglu_mlp, moe_router, moe_experts, moe_combine, layer_tail) =
                if let Some(moe) = config.moe {
                    let router = graph.add_node(
                        WorkNodeSpec::compute(
                            config.kernel_va(LlmOpKind::MoERouter),
                            DispatchIndirectArgs::new(1, 1, 1),
                            [128, 1, 1],
                        )
                        .with_param_cb(next_cb(config.param_cb_base_va), 256)
                        .with_resources(2048, 48, 1)
                        .with_tag(l16, LlmOpKind::MoERouter as u32),
                    )?;
                    graph.add_edge(rms_norm_mlp, router)?;

                    let router_mask_va = config
                        .router_mask_va(layer)
                        .expect("moe config present");
                    let mut experts = Vec::with_capacity(moe.num_experts as usize);
                    for expert_id in 0..moe.num_experts {
                        let pred =
                            ConditionalPredicate::moe_expert_bit(router_mask_va, l16, expert_id);
                        let expert_node = graph.add_node(
                            WorkNodeSpec::conditional_moe(
                                config.kernel_va(LlmOpKind::MoEExpert),
                                DispatchIndirectArgs::new(ffn_tiles, 1, 1),
                                [128, 1, 1],
                                pred,
                            )
                            .with_param_cb(next_cb(config.param_cb_base_va), 256)
                            .with_resources(16384, 96, 1)
                            .with_tag(l16, LlmOpKind::MoEExpert as u32),
                        )?;
                        graph.add_edge(router, expert_node)?;
                        experts.push(expert_node);
                    }

                    let combine = graph.add_node(
                        WorkNodeSpec::compute(
                            config.kernel_va(LlmOpKind::MoECombine),
                            DispatchIndirectArgs::new(hidden_tiles, 1, 1),
                            [128, 1, 1],
                        )
                        .with_param_cb(next_cb(config.param_cb_base_va), 256)
                        .with_resources(4096, 48, 1)
                        .with_tag(l16, LlmOpKind::MoECombine as u32),
                    )?;
                    for &expert_node in &experts {
                        graph.add_edge(expert_node, combine)?;
                    }

                    (None, Some(router), experts, Some(combine), combine)
                } else {
                    let mlp = graph.add_node(
                        WorkNodeSpec::compute(
                            config.kernel_va(LlmOpKind::SwiGluMlp),
                            DispatchIndirectArgs::new(ffn_tiles, 1, 1),
                            [128, 1, 1],
                        )
                        .with_param_cb(next_cb(config.param_cb_base_va), 256)
                        .with_resources(16384, 96, 1)
                        .with_tag(l16, LlmOpKind::SwiGluMlp as u32),
                    )?;
                    graph.add_edge(rms_norm_mlp, mlp)?;
                    (Some(mlp), None, Vec::new(), None, mlp)
                };

            layers.push(LayerNodeMap {
                layer_index: layer,
                rms_norm_attn,
                qkv_gemm,
                rope,
                flash_attention,
                out_proj,
                rms_norm_mlp,
                swiglu_mlp,
                moe_router,
                moe_experts,
                moe_combine,
            });
            prev_tail = Some(layer_tail);
        }

        // Final RMSNorm + Logits GEMM (lm_head).
        let final_rms_norm = graph.add_node(
            WorkNodeSpec::compute(
                config.kernel_va(LlmOpKind::FinalRmsNorm),
                DispatchIndirectArgs::new(1, 1, 1),
                [256, 1, 1],
            )
            .with_param_cb(next_cb(config.param_cb_base_va), 256)
            .with_resources(4096, 48, 1)
            .with_tag(config.num_layers as u16, LlmOpKind::FinalRmsNorm as u32),
        )?;
        if let Some(prev) = prev_tail {
            graph.add_edge(prev, final_rms_norm)?;
        }

        let logits_gemm = graph.add_node(
            WorkNodeSpec::compute(
                config.kernel_va(LlmOpKind::LogitsGemm),
                DispatchIndirectArgs::new(vocab_tiles, 1, 1),
                [128, 1, 1],
            )
            .with_param_cb(next_cb(config.param_cb_base_va), 256)
            .with_resources(16384, 96, 1)
            .with_tag(config.num_layers as u16, LlmOpKind::LogitsGemm as u32),
        )?;
        graph.add_edge(final_rms_norm, logits_gemm)?;

        // Compile the complete autoregressive decode step into one GPU pushbuffer + GpEntry.
        let compiled = graph.compile()?;
        let overhead = OverheadComparison::compute(compiled.send_pcas_count);

        Ok(Self {
            config,
            graph,
            layers,
            final_rms_norm,
            logits_gemm,
            overhead,
        })
    }

    /// Model configuration used to construct this decode plan.
    pub const fn config(&self) -> &LlmModelConfig {
        &self.config
    }

    /// Underlying compiled GDDR6 [`GpuWorkGraph`].
    pub const fn graph(&self) -> &GpuWorkGraph {
        &self.graph
    }

    /// Mutable access to the underlying [`GpuWorkGraph`].
    pub fn graph_mut(&mut self) -> &mut GpuWorkGraph {
        &mut self.graph
    }

    /// Per-layer node IDs for all transformer layers.
    pub fn layers(&self) -> &[LayerNodeMap] {
        &self.layers
    }

    /// Final RMSNorm node ID.
    pub const fn final_rms_norm(&self) -> NodeId {
        self.final_rms_norm
    }

    /// Logits GEMM (`lm_head`) node ID.
    pub const fn logits_gemm(&self) -> NodeId {
        self.logits_gemm
    }

    /// Exact CPU-overhead and latency comparison vs Linux `ioctl` and Windows WDDM.
    pub const fn overhead(&self) -> &OverheadComparison {
        &self.overhead
    }

    /// Release all GDDR6 VRAM allocations owned by this decode plan.
    pub fn release_vram(self, vram: &mut VramAllocator) -> Result<u64, WorkGraphError> {
        self.graph.release_vram(vram)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vram_alloc::RTX_3070_VRAM_BYTES;

    #[test]
    fn structs_are_256_byte_aligned_and_sized() {
        assert_eq!(core::mem::size_of::<WorkNode>(), 256);
        assert_eq!(core::mem::align_of::<WorkNode>(), 256);
        assert_eq!(core::mem::size_of::<QmdChainSlot>(), 256);
        assert_eq!(core::mem::align_of::<QmdChainSlot>(), 256);
        assert_eq!(core::mem::size_of::<WorkGraphRingHeader>(), 256);
        assert_eq!(core::mem::align_of::<WorkGraphRingHeader>(), 256);
    }

    #[test]
    fn overhead_comparison_matches_exact_constants() {
        // 32-layer dense transformer: 32 * 7 + 2 = 226 kernels.
        let cmp = OverheadComparison::compute(226);
        assert_eq!(cmp.sexos_doorbell_writes, 1);
        assert_eq!(cmp.sexos_cpu_syscalls, 0);
        assert_eq!(cmp.linux_ioctl_submits, 226);
        assert_eq!(cmp.wddm_submits, 226);
        assert_eq!(cmp.sexos_overhead_ns, 1_000 + 225 * 100); // 23,500 ns
        assert_eq!(cmp.linux_ioctl_overhead_ns, 226 * 25_000); // 5,650,000 ns
        assert_eq!(cmp.wddm_overhead_ns, 226 * 50_000); // 11,300,000 ns
        assert_eq!(cmp.saved_vs_linux_ns, 5_650_000 - 23_500);
        assert_eq!(cmp.saved_vs_wddm_ns, 11_300_000 - 23_500);
        assert!(cmp.speedup_vs_linux_x100 >= 240_00); // >= 240x faster
        assert!(cmp.speedup_vs_wddm_x100 >= 480_00); // >= 480x faster
    }

    #[test]
    fn cycle_rejection_detects_two_and_three_node_cycles() {
        let mut vram = VramAllocator::new(0x0100_0000, RTX_3070_VRAM_BYTES - 0x0100_0000).unwrap();
        let mut wg = GpuWorkGraph::new_in_vram(&mut vram, 7, 8, 512).unwrap();
        let a = wg
            .add_node(WorkNodeSpec::compute(
                0x1000_0000,
                DispatchIndirectArgs::new(4, 1, 1),
                [128, 1, 1],
            ))
            .unwrap();
        let b = wg
            .add_node(WorkNodeSpec::compute(
                0x1000_1000,
                DispatchIndirectArgs::new(4, 1, 1),
                [128, 1, 1],
            ))
            .unwrap();
        let c = wg
            .add_node(WorkNodeSpec::compute(
                0x1000_2000,
                DispatchIndirectArgs::new(4, 1, 1),
                [128, 1, 1],
            ))
            .unwrap();

        assert_eq!(wg.add_edge(a, a), Err(WorkGraphError::SelfDependency(a)));
        wg.add_edge(a, b).unwrap();
        wg.add_edge(b, c).unwrap();
        wg.add_edge(c, a).unwrap();

        assert_eq!(
            wg.compile(),
            Err(WorkGraphError::CycleDetected {
                unresolved_nodes: 3
            })
        );
    }
}
