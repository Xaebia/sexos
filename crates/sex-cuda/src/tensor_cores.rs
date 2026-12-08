// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! NVIDIA Ampere GA104 (SM 86) 3rd-Generation Tensor Core Descriptors & Planners (`no_std` + `alloc`).
//!
//! Models the RTX 3070 Laptop GPU's 46 Streaming Multiprocessors × 4 Tensor Cores
//! (`184` 3rd-gen Tensor Cores total), `HMMA` / `IMMA` warp-level matrix-multiply-accumulate
//! instructions, `VK_KHR_cooperative_matrix` supported subgroup shapes, warp-tiled
//! GEMM launch planning ([`GemmPlan`]), and FlashAttention-2 launch planning
//! ([`FlashAttentionPlan`]) with 256-byte aligned shared-memory layouts.

use crate::driver::{
    CuError, CuResult, Dim3, KernelLaunchConfig, GA104_MAX_SHARED_MEM_PER_BLOCK,
    GA104_MAX_SHARED_MEM_PER_BLOCK_OPTIN, GA104_SM_COUNT, GA104_WARP_SIZE,
};
use crate::tensor_pool::{TensorDType, TENSOR_CORE_ALIGN};

/// Number of 3rd-gen Tensor Cores per Streaming Multiprocessor on GA104 (SM 86).
pub const GA104_TENSOR_CORES_PER_SM: u32 = 4;

/// Total 3rd-gen Tensor Cores on RTX 3070 Laptop GPU (`46 SMs × 4 = 184`).
pub const GA104_TOTAL_TENSOR_CORES: u32 = (GA104_SM_COUNT as u32) * GA104_TENSOR_CORES_PER_SM;

/// Typical RTX 3070 Laptop (GA104, 115–140 W TGP) boost clock in MHz.
pub const GA104_DEFAULT_BOOST_CLOCK_MHZ: u32 = 1560;

/// 256-byte shared-memory alignment for bank-conflict-free `ldmatrix` / `cp.async` tiles.
pub const TENSOR_SMEM_ALIGN_BYTES: u32 = TENSOR_CORE_ALIGN as u32;

/// NVIDIA Ampere GA104 SM 86 3rd-gen Tensor Core warp-level MMA instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TensorCoreOp {
    /// `HMMA.16816.F32` / `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (FP16 inputs, FP32 accumulate).
    Hmma16816Fp16,
    /// `HMMA.16816.F32.BF16` / `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (BF16 inputs, FP32 accumulate).
    Hmma16816Bf16,
    /// `HMMA.1688.F32.TF32` / `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32` (TF32 inputs, FP32 accumulate).
    Hmma1688Tf32,
    /// `IMMA.16832.S8.S8` / `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (INT8 inputs, INT32 accumulate).
    Imma16832Int8,
    /// `IMMA.16864.S4.S4` / `mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32` (INT4 inputs, INT32 accumulate).
    Imma16864Int4,
}

impl TensorCoreOp {
    /// All 5 supported GA104 SM 86 Tensor Core instruction families.
    pub const ALL: [Self; 5] = [
        Self::Hmma16816Fp16,
        Self::Hmma16816Bf16,
        Self::Hmma1688Tf32,
        Self::Imma16832Int8,
        Self::Imma16864Int4,
    ];

    /// Warp-level MMA tile dimensions `(M, N, K)`.
    pub const fn shape(self) -> (u32, u32, u32) {
        match self {
            Self::Hmma16816Fp16 | Self::Hmma16816Bf16 => (16, 8, 16),
            Self::Hmma1688Tf32 => (16, 8, 8),
            Self::Imma16832Int8 => (16, 8, 32),
            Self::Imma16864Int4 => (16, 8, 64),
        }
    }

    /// Tile M dimension.
    pub const fn m(self) -> u32 {
        self.shape().0
    }

    /// Tile N dimension.
    pub const fn n(self) -> u32 {
        self.shape().1
    }

    /// Tile K dimension.
    pub const fn k(self) -> u32 {
        self.shape().2
    }

    /// Canonical PTX 7.x/8.x `mma.sync` instruction mnemonic for SM 86.
    pub const fn ptx_instruction(self) -> &'static str {
        match self {
            Self::Hmma16816Fp16 => "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32",
            Self::Hmma16816Bf16 => "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
            Self::Hmma1688Tf32 => "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32",
            Self::Imma16832Int8 => "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32",
            Self::Imma16864Int4 => "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32",
        }
    }

    /// Native GA104 SM 86 SASS opcode emitted by Mesa NAK / ptxas.
    pub const fn sass_opcode(self) -> &'static str {
        match self {
            Self::Hmma16816Fp16 => "HMMA.16816.F32",
            Self::Hmma16816Bf16 => "HMMA.16816.F32.BF16",
            Self::Hmma1688Tf32 => "HMMA.1688.F32.TF32",
            Self::Imma16832Int8 => "IMMA.16832.S8.S8",
            Self::Imma16864Int4 => "IMMA.16864.S4.S4",
        }
    }

    /// Input operand bit-width (A and B matrices).
    pub const fn input_bits(self) -> u32 {
        match self {
            Self::Hmma16816Fp16 | Self::Hmma16816Bf16 => 16,
            Self::Hmma1688Tf32 => 32, // stored in 32-bit float registers (19-bit TF32 precision)
            Self::Imma16832Int8 => 8,
            Self::Imma16864Int4 => 4,
        }
    }

    /// Accumulator operand bit-width (C and D matrices).
    pub const fn accumulator_bits(self) -> u32 {
        32
    }

    /// Input storage [`TensorDType`] in GDDR6 / shared memory.
    pub const fn input_dtype(self) -> TensorDType {
        match self {
            Self::Hmma16816Fp16 => TensorDType::Fp16,
            Self::Hmma16816Bf16 => TensorDType::Bf16,
            Self::Hmma1688Tf32 => TensorDType::Fp32,
            Self::Imma16832Int8 => TensorDType::Int8,
            Self::Imma16864Int4 => TensorDType::Int4,
        }
    }

    /// Total multiply-add arithmetic operations (`2 * M * N * K`) per warp instruction.
    pub const fn ops_per_instruction(self) -> u64 {
        let (m, n, k) = self.shape();
        2u64 * (m as u64) * (n as u64) * (k as u64)
    }

    /// Dense arithmetic operations (FLOPs or integer OPs, counting FMA as 2 ops)
    /// per clock cycle per single GA104 SM 86 Tensor Core (non-sparse).
    ///
    /// On GA104 (consumer Ampere SM 86):
    /// - FP16/BF16 (FP32 accum): 256 FMA/clk/SM = 512 FLOPs/clk/SM = 128 FLOPs/clk/TC
    /// - TF32 (FP32 accum): 128 FMA/clk/SM = 256 FLOPs/clk/SM = 64 FLOPs/clk/TC
    /// - INT8 (INT32 accum): 1024 MAC/clk/SM = 2048 OPs/clk/SM = 512 OPs/clk/TC
    /// - INT4 (INT32 accum): 2048 MAC/clk/SM = 4096 OPs/clk/SM = 1024 OPs/clk/TC
    pub const fn dense_ops_per_clock_per_tc(self) -> u64 {
        match self {
            Self::Hmma16816Fp16 | Self::Hmma16816Bf16 => 128,
            Self::Hmma1688Tf32 => 64,
            Self::Imma16832Int8 => 512,
            Self::Imma16864Int4 => 1024,
        }
    }

    /// 2:4 structured sparsity arithmetic operations per clock cycle per GA104 Tensor Core (`2×` dense).
    pub const fn sparse_ops_per_clock_per_tc(self) -> u64 {
        self.dense_ops_per_clock_per_tc() * 2
    }

    /// Peak dense throughput in TFLOPS / TOPS across all `184` Tensor Cores
    /// (`46 SMs × 4 Tensor Cores`) on RTX 3070 Laptop at `clock_mhz`.
    pub fn peak_dense_tops(self, clock_mhz: u32) -> f64 {
        let ops_per_clk_gpu =
            self.dense_ops_per_clock_per_tc() * (GA104_TOTAL_TENSOR_CORES as u64);
        // ops/clk * (clock_mhz * 1e6 clk/s) / 1e12 = ops/clk * clock_mhz / 1e6
        (ops_per_clk_gpu as f64) * (clock_mhz as f64) / 1_000_000.0
    }

    /// Peak 2:4 sparse throughput in TFLOPS / TOPS across all `184` Tensor Cores at `clock_mhz`.
    pub fn peak_sparse_tops(self, clock_mhz: u32) -> f64 {
        self.peak_dense_tops(clock_mhz) * 2.0
    }

    /// Whether this op uses floating-point arithmetic (eligible for FlashAttention).
    pub const fn is_floating_point(self) -> bool {
        matches!(
            self,
            Self::Hmma16816Fp16 | Self::Hmma16816Bf16 | Self::Hmma1688Tf32
        )
    }
}

/// Vulkan `VkScopeKHR` values for `VK_KHR_cooperative_matrix`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VkScopeKhr {
    Device = 1,
    Workgroup = 2,
    Subgroup = 3,
}

/// Vulkan `VkComponentTypeKHR` values for `VK_KHR_cooperative_matrix` / `SPV_KHR_cooperative_matrix`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VkComponentTypeKhr {
    Float16 = 0,
    Float32 = 1,
    Sint8 = 3,
    Sint32 = 5,
    Uint8 = 7,
    Uint32 = 9,
    BFloat16 = 1_000_141_000,
    TensorFloat32 = 1_000_491_000,
    Sint4 = 1_000_491_001,
}

/// `VkCooperativeMatrixPropertiesKHR` entry supported on NVIDIA GA104 (SM 86).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CooperativeMatrixProperties {
    pub m_size: u32,
    pub n_size: u32,
    pub k_size: u32,
    pub a_type: VkComponentTypeKhr,
    pub b_type: VkComponentTypeKhr,
    pub c_type: VkComponentTypeKhr,
    pub result_type: VkComponentTypeKhr,
    pub saturating_accumulation: bool,
    pub scope: VkScopeKhr,
    pub op: TensorCoreOp,
}

/// Complete `VK_KHR_cooperative_matrix` shape table exposed by GA104 SM 86 (Mesa NVK/NAK + SexOS).
pub const GA104_COOPERATIVE_MATRIX_SHAPES: &[CooperativeMatrixProperties] = &[
    // Native HMMA.16816 FP16 -> FP32
    CooperativeMatrixProperties {
        m_size: 16,
        n_size: 8,
        k_size: 16,
        a_type: VkComponentTypeKhr::Float16,
        b_type: VkComponentTypeKhr::Float16,
        c_type: VkComponentTypeKhr::Float32,
        result_type: VkComponentTypeKhr::Float32,
        saturating_accumulation: false,
        scope: VkScopeKhr::Subgroup,
        op: TensorCoreOp::Hmma16816Fp16,
    },
    // Native HMMA.16816 FP16 -> FP16 (2x paired or FP16 accumulator)
    CooperativeMatrixProperties {
        m_size: 16,
        n_size: 16,
        k_size: 16,
        a_type: VkComponentTypeKhr::Float16,
        b_type: VkComponentTypeKhr::Float16,
        c_type: VkComponentTypeKhr::Float16,
        result_type: VkComponentTypeKhr::Float16,
        saturating_accumulation: false,
        scope: VkScopeKhr::Subgroup,
        op: TensorCoreOp::Hmma16816Fp16,
    },
    // Paired 16x16x16 FP16 -> FP32 (standard VK_KHR_cooperative_matrix square tile)
    CooperativeMatrixProperties {
        m_size: 16,
        n_size: 16,
        k_size: 16,
        a_type: VkComponentTypeKhr::Float16,
        b_type: VkComponentTypeKhr::Float16,
        c_type: VkComponentTypeKhr::Float32,
        result_type: VkComponentTypeKhr::Float32,
        saturating_accumulation: false,
        scope: VkScopeKhr::Subgroup,
        op: TensorCoreOp::Hmma16816Fp16,
    },
    // Native HMMA.16816 BF16 -> FP32
    CooperativeMatrixProperties {
        m_size: 16,
        n_size: 8,
        k_size: 16,
        a_type: VkComponentTypeKhr::BFloat16,
        b_type: VkComponentTypeKhr::BFloat16,
        c_type: VkComponentTypeKhr::Float32,
        result_type: VkComponentTypeKhr::Float32,
        saturating_accumulation: false,
        scope: VkScopeKhr::Subgroup,
        op: TensorCoreOp::Hmma16816Bf16,
    },
    // Native HMMA.1688 TF32 -> FP32
    CooperativeMatrixProperties {
        m_size: 16,
        n_size: 8,
        k_size: 8,
        a_type: VkComponentTypeKhr::TensorFloat32,
        b_type: VkComponentTypeKhr::TensorFloat32,
        c_type: VkComponentTypeKhr::Float32,
        result_type: VkComponentTypeKhr::Float32,
        saturating_accumulation: false,
        scope: VkScopeKhr::Subgroup,
        op: TensorCoreOp::Hmma1688Tf32,
    },
    // Native IMMA.16832 INT8 -> INT32
    CooperativeMatrixProperties {
        m_size: 16,
        n_size: 8,
        k_size: 32,
        a_type: VkComponentTypeKhr::Sint8,
        b_type: VkComponentTypeKhr::Sint8,
        c_type: VkComponentTypeKhr::Sint32,
        result_type: VkComponentTypeKhr::Sint32,
        saturating_accumulation: false,
        scope: VkScopeKhr::Subgroup,
        op: TensorCoreOp::Imma16832Int8,
    },
    // Paired 16x16x32 INT8 -> INT32
    CooperativeMatrixProperties {
        m_size: 16,
        n_size: 16,
        k_size: 32,
        a_type: VkComponentTypeKhr::Sint8,
        b_type: VkComponentTypeKhr::Sint8,
        c_type: VkComponentTypeKhr::Sint32,
        result_type: VkComponentTypeKhr::Sint32,
        saturating_accumulation: false,
        scope: VkScopeKhr::Subgroup,
        op: TensorCoreOp::Imma16832Int8,
    },
    // Native IMMA.16864 INT4 -> INT32
    CooperativeMatrixProperties {
        m_size: 16,
        n_size: 8,
        k_size: 64,
        a_type: VkComponentTypeKhr::Sint4,
        b_type: VkComponentTypeKhr::Sint4,
        c_type: VkComponentTypeKhr::Sint32,
        result_type: VkComponentTypeKhr::Sint32,
        saturating_accumulation: false,
        scope: VkScopeKhr::Subgroup,
        op: TensorCoreOp::Imma16864Int4,
    },
];

/// Return the `VK_KHR_cooperative_matrix` properties supported on GA104 SM 86.
pub const fn vk_khr_cooperative_matrix_properties() -> &'static [CooperativeMatrixProperties] {
    GA104_COOPERATIVE_MATRIX_SHAPES
}

/// Align `value` up to a power-of-two `align` boundary.
const fn align_up_u32(value: u32, align: u32) -> u32 {
    let mask = align - 1;
    (value + mask) & !mask
}

/// Ceiling division for non-zero `d`.
const fn ceil_div_u32(n: u32, d: u32) -> u32 {
    n.div_ceil(d)
}

/// Compute tile storage bytes for `elements` elements of `bits` bits, rounded up to bytes.
const fn tile_bytes_for_bits(elements: u32, bits: u32) -> u32 {
    let total_bits = (elements as u64) * (bits as u64);
    total_bits.div_ceil(8) as u32
}

/// 256-byte aligned shared memory layout for a warp-tiled Tensor Core GEMM CTA.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemmSharedMemLayout {
    /// Required alignment in bytes (`256`).
    pub align_bytes: u32,
    /// Number of `cp.async` pipeline stages (double/triple buffering).
    pub stages: u32,
    /// Byte offset of staged A tiles inside CTA shared memory (always `0`).
    pub a_offset: u32,
    /// Total bytes reserved for all staged A tiles (256-byte aligned).
    pub a_bytes: u32,
    /// Byte offset of staged B tiles inside CTA shared memory (256-byte aligned).
    pub b_offset: u32,
    /// Total bytes reserved for all staged B tiles (256-byte aligned).
    pub b_bytes: u32,
    /// Total CTA shared memory footprint in bytes (256-byte aligned).
    pub total_bytes: u32,
    /// True if `total_bytes` exceeds the default 48 KiB SM 86 limit and requires
    /// opt-in extended shared memory (up to 100 KiB on GA104).
    pub requires_optin_smem: bool,
}

/// Warp-tiled Tensor Core GEMM execution plan for `D = A[M×K] * B[K×N] + C[M×N]` on GA104 SM 86.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GemmPlan {
    pub op: TensorCoreOp,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    /// CTA-level output tile dimensions `(BM, BN, BK)`.
    pub cta_tile_m: u32,
    pub cta_tile_n: u32,
    pub cta_tile_k: u32,
    /// Warp-level output tile dimensions `(WM, WN)`.
    pub warp_tile_m: u32,
    pub warp_tile_n: u32,
    /// Number of warps per CTA (`4` or `8`, matching GA104's 4 Tensor Cores/SM).
    pub warps_per_cta: u32,
    /// Number of K-loop tiles (`ceil(K / cta_tile_k)`).
    pub k_tiles: u32,
    /// Launch grid dimensions (`gridDim`).
    pub grid_dim: Dim3,
    /// Launch thread-block dimensions (`blockDim`).
    pub block_dim: Dim3,
    /// 256-byte aligned shared memory layout for `cp.async` A/B staging.
    pub shared_mem: GemmSharedMemLayout,
    /// Total arithmetic operations (`2 * M * N * K`).
    pub total_ops: u64,
    /// Peak dense Tensor Core throughput on RTX 3070 Laptop (184 TCs) in TOPS/TFLOPS.
    pub peak_dense_tops: f64,
    /// Peak 2:4 sparse Tensor Core throughput on RTX 3070 Laptop (184 TCs) in TOPS/TFLOPS.
    pub peak_sparse_tops: f64,
    /// Lower-bound compute latency in microseconds at peak dense Tensor Core rate.
    pub estimated_min_latency_us: f64,
}

impl GemmPlan {
    /// Compute an optimal warp-tiled GA104 SM 86 GEMM plan at the default RTX 3070 Laptop
    /// boost clock (`1560 MHz`).
    pub fn plan(op: TensorCoreOp, m: u32, n: u32, k: u32) -> CuResult<Self> {
        Self::plan_with_clock(op, m, n, k, GA104_DEFAULT_BOOST_CLOCK_MHZ)
    }

    /// Compute an optimal warp-tiled GA104 SM 86 GEMM plan at a custom `boost_clock_mhz`.
    pub fn plan_with_clock(
        op: TensorCoreOp,
        m: u32,
        n: u32,
        k: u32,
        boost_clock_mhz: u32,
    ) -> CuResult<Self> {
        if m == 0 || n == 0 || k == 0 {
            return Err(CuError::InvalidValue("GEMM dimensions M, N, K must be non-zero"));
        }
        if boost_clock_mhz == 0 {
            return Err(CuError::InvalidValue("boost_clock_mhz must be non-zero"));
        }

        let (_, _, op_k) = op.shape();

        // Select CTA tile shape tuned for GA104 SM 86 (4 Tensor Cores / SM, 100 KiB max smem).
        // Large problems use 128×128 with 8 warps (2×4 warp grid = 256 threads);
        // smaller problems step down to 64×64 with 4 warps (2×2 warp grid = 128 threads)
        // to preserve SM wave occupancy across all 46 SMs.
        let (cta_tile_m, cta_tile_n, warps_per_cta, warp_tile_m, warp_tile_n) =
            if m >= 128 && n >= 128 {
                (128u32, 128u32, 8u32, 64u32, 32u32)
            } else {
                (64u32, 64u32, 4u32, 32u32, 32u32)
            };

        // Pick K tile as a clean multiple of the Tensor Core's native K dimension.
        let cta_tile_k = match op {
            TensorCoreOp::Hmma16816Fp16 | TensorCoreOp::Hmma16816Bf16 => op_k * 2, // 32
            TensorCoreOp::Hmma1688Tf32 => op_k * 2,                               // 16
            TensorCoreOp::Imma16832Int8 => op_k * 2,                              // 64
            TensorCoreOp::Imma16864Int4 => op_k * 2,                              // 128
        };

        let bits = op.input_bits();
        let single_a_bytes = align_up_u32(
            tile_bytes_for_bits(cta_tile_m * cta_tile_k, bits),
            TENSOR_SMEM_ALIGN_BYTES,
        );
        let single_b_bytes = align_up_u32(
            tile_bytes_for_bits(cta_tile_k * cta_tile_n, bits),
            TENSOR_SMEM_ALIGN_BYTES,
        );

        // Prefer 3-stage `cp.async` pipeline if it fits within SM 86 opt-in shared memory (100 KiB),
        // otherwise fall back to 2-stage double buffering.
        let max_optin = GA104_MAX_SHARED_MEM_PER_BLOCK_OPTIN as u32;
        let stage_bytes = single_a_bytes + single_b_bytes;
        let stages = if stage_bytes * 3 <= max_optin {
            3
        } else if stage_bytes * 2 <= max_optin {
            2
        } else {
            1
        };

        let a_offset = 0u32;
        let a_bytes = align_up_u32(single_a_bytes * stages, TENSOR_SMEM_ALIGN_BYTES);
        let b_offset = a_bytes;
        let b_bytes = align_up_u32(single_b_bytes * stages, TENSOR_SMEM_ALIGN_BYTES);
        let total_bytes = align_up_u32(b_offset + b_bytes, TENSOR_SMEM_ALIGN_BYTES);

        if (total_bytes as u64) > GA104_MAX_SHARED_MEM_PER_BLOCK_OPTIN {
            return Err(CuError::LaunchOutOfResources(
                "GEMM shared memory exceeds GA104 100 KiB opt-in limit",
            ));
        }

        let shared_mem = GemmSharedMemLayout {
            align_bytes: TENSOR_SMEM_ALIGN_BYTES,
            stages,
            a_offset,
            a_bytes,
            b_offset,
            b_bytes,
            total_bytes,
            requires_optin_smem: (total_bytes as u64) > GA104_MAX_SHARED_MEM_PER_BLOCK,
        };

        let grid_dim = Dim3::new(
            ceil_div_u32(n, cta_tile_n),
            ceil_div_u32(m, cta_tile_m),
            1,
        );
        let block_dim = Dim3::linear(warps_per_cta * (GA104_WARP_SIZE as u32));
        let k_tiles = ceil_div_u32(k, cta_tile_k);

        let total_ops = 2u64
            .saturating_mul(m as u64)
            .saturating_mul(n as u64)
            .saturating_mul(k as u64);
        let peak_dense_tops = op.peak_dense_tops(boost_clock_mhz);
        let peak_sparse_tops = op.peak_sparse_tops(boost_clock_mhz);
        // latency_us = total_ops / (peak_tops * 1e12 ops/s) * 1e6 us/s = total_ops / (peak_tops * 1e6)
        let estimated_min_latency_us = (total_ops as f64) / (peak_dense_tops * 1_000_000.0);

        Ok(Self {
            op,
            m,
            n,
            k,
            cta_tile_m,
            cta_tile_n,
            cta_tile_k,
            warp_tile_m,
            warp_tile_n,
            warps_per_cta,
            k_tiles,
            grid_dim,
            block_dim,
            shared_mem,
            total_ops,
            peak_dense_tops,
            peak_sparse_tops,
            estimated_min_latency_us,
        })
    }

    /// Build a validated [`KernelLaunchConfig`] ready for [`crate::driver::CudaDriver::cu_launch_kernel`].
    pub const fn to_launch_config(&self, qmd_gpu_va: u64) -> KernelLaunchConfig {
        KernelLaunchConfig {
            qmd_gpu_va,
            grid_dim: self.grid_dim,
            block_dim: self.block_dim,
            shared_mem_bytes: self.shared_mem.total_bytes,
            optin_shared_mem: self.shared_mem.requires_optin_smem,
            emit_fence: true,
        }
    }
}

/// 256-byte aligned shared memory layout for a FlashAttention-2 CTA on GA104 SM 86.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlashAttentionSharedMem {
    /// Required alignment in bytes (`256`).
    pub align_bytes: u32,
    /// Query tile `Q[Br × D]` offset and 256-byte aligned size.
    pub q_offset: u32,
    pub q_bytes: u32,
    /// Key tile `K[Bc × D]` offset and 256-byte aligned size.
    pub k_offset: u32,
    pub k_bytes: u32,
    /// Value tile `V[Bc × D]` offset and 256-byte aligned size.
    pub v_offset: u32,
    pub v_bytes: u32,
    /// Attention score / softmax scratch `S[Br × Bc]` (FP32) offset and 256-byte aligned size.
    pub scores_offset: u32,
    pub scores_bytes: u32,
    /// Total CTA shared memory footprint in bytes (256-byte aligned).
    pub total_bytes: u32,
    /// True if opt-in extended shared memory (`> 48 KiB`, `<= 100 KiB`) is needed.
    pub requires_optin_smem: bool,
}

/// FlashAttention-2 warp-tiled Tensor Core execution plan for GA104 SM 86.
///
/// Computes `O = softmax(Q K^T / sqrt(d)) V` in fused SRAM tiles without
/// materializing the `O(N^2)` attention matrix in GDDR6 VRAM.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashAttentionPlan {
    pub op: TensorCoreOp,
    pub batch: u32,
    pub num_heads: u32,
    pub seq_len_q: u32,
    pub seq_len_kv: u32,
    pub head_dim: u32,
    pub causal: bool,
    /// Query rows processed per CTA (`Br`).
    pub block_r: u32,
    /// Key/Value columns processed per inner loop step (`Bc`).
    pub block_c: u32,
    /// Number of warps per CTA (`4` = 128 threads, 1 warp per Tensor Core on GA104).
    pub warps_per_cta: u32,
    /// Launch grid dimensions: `(ceil(seq_len_q / Br), num_heads, batch)`.
    pub grid_dim: Dim3,
    /// Launch thread-block dimensions (`blockDim`).
    pub block_dim: Dim3,
    /// 256-byte aligned shared memory layout for `Q`, `K`, `V`, and `S` tiles.
    pub shared_mem: FlashAttentionSharedMem,
    /// Total Tensor Core attention FLOPs (`4 * B * H * Sq * Skv * D`, halved for causal masking).
    pub total_flops: u64,
    /// Peak dense Tensor Core throughput on RTX 3070 Laptop (184 TCs) in TFLOPS.
    pub peak_dense_tops: f64,
    /// Lower-bound compute latency in microseconds at peak dense Tensor Core rate.
    pub estimated_min_latency_us: f64,
}

impl FlashAttentionPlan {
    /// Plan a FlashAttention-2 kernel on RTX 3070 Laptop at the default `1560 MHz` boost clock.
    pub fn plan(
        op: TensorCoreOp,
        batch: u32,
        num_heads: u32,
        seq_len_q: u32,
        seq_len_kv: u32,
        head_dim: u32,
        causal: bool,
    ) -> CuResult<Self> {
        Self::plan_with_clock(
            op,
            batch,
            num_heads,
            seq_len_q,
            seq_len_kv,
            head_dim,
            causal,
            GA104_DEFAULT_BOOST_CLOCK_MHZ,
        )
    }

    /// Plan a FlashAttention-2 kernel at a custom `boost_clock_mhz`.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_with_clock(
        op: TensorCoreOp,
        batch: u32,
        num_heads: u32,
        seq_len_q: u32,
        seq_len_kv: u32,
        head_dim: u32,
        causal: bool,
        boost_clock_mhz: u32,
    ) -> CuResult<Self> {
        if !op.is_floating_point() {
            return Err(CuError::InvalidValue(
                "FlashAttention requires a floating-point TensorCoreOp (FP16/BF16/TF32)",
            ));
        }
        if batch == 0 || num_heads == 0 || seq_len_q == 0 || seq_len_kv == 0 {
            return Err(CuError::InvalidValue(
                "FlashAttention batch, heads, and sequence lengths must be non-zero",
            ));
        }
        if head_dim == 0 || head_dim > 256 || !head_dim.is_multiple_of(16) {
            return Err(CuError::InvalidValue(
                "FlashAttention head_dim must be a non-zero multiple of 16 (<= 256)",
            ));
        }
        if boost_clock_mhz == 0 {
            return Err(CuError::InvalidValue("boost_clock_mhz must be non-zero"));
        }

        // Choose (Br, Bc) so Q, K, V, and FP32 S tiles fit comfortably inside GA104's
        // 100 KiB opt-in shared memory budget with 256-byte alignment.
        let (block_r, block_c, warps_per_cta) = if head_dim <= 64 {
            (64u32, 64u32, 4u32)
        } else if head_dim <= 128 {
            (64u32, 32u32, 4u32)
        } else {
            (32u32, 32u32, 4u32)
        };

        let elem_bits = op.input_bits();
        let q_offset = 0u32;
        let q_bytes = align_up_u32(
            tile_bytes_for_bits(block_r * head_dim, elem_bits),
            TENSOR_SMEM_ALIGN_BYTES,
        );
        let k_offset = q_offset + q_bytes;
        let k_bytes = align_up_u32(
            tile_bytes_for_bits(block_c * head_dim, elem_bits),
            TENSOR_SMEM_ALIGN_BYTES,
        );
        let v_offset = k_offset + k_bytes;
        let v_bytes = align_up_u32(
            tile_bytes_for_bits(block_c * head_dim, elem_bits),
            TENSOR_SMEM_ALIGN_BYTES,
        );
        let scores_offset = v_offset + v_bytes;
        // FP32 score tile S[Br × Bc] for numerically stable online softmax
        let scores_bytes = align_up_u32(block_r * block_c * 4, TENSOR_SMEM_ALIGN_BYTES);
        let total_bytes = align_up_u32(scores_offset + scores_bytes, TENSOR_SMEM_ALIGN_BYTES);

        if (total_bytes as u64) > GA104_MAX_SHARED_MEM_PER_BLOCK_OPTIN {
            return Err(CuError::LaunchOutOfResources(
                "FlashAttention shared memory exceeds GA104 100 KiB opt-in limit",
            ));
        }

        let shared_mem = FlashAttentionSharedMem {
            align_bytes: TENSOR_SMEM_ALIGN_BYTES,
            q_offset,
            q_bytes,
            k_offset,
            k_bytes,
            v_offset,
            v_bytes,
            scores_offset,
            scores_bytes,
            total_bytes,
            requires_optin_smem: (total_bytes as u64) > GA104_MAX_SHARED_MEM_PER_BLOCK,
        };

        let grid_dim = Dim3::new(ceil_div_u32(seq_len_q, block_r), num_heads, batch);
        let block_dim = Dim3::linear(warps_per_cta * (GA104_WARP_SIZE as u32));

        // 2 * B * H * Sq * Skv * D for QK^T + 2 * B * H * Sq * Skv * D for PV = 4 * B * H * Sq * Skv * D
        let full_flops = 4u64
            .saturating_mul(batch as u64)
            .saturating_mul(num_heads as u64)
            .saturating_mul(seq_len_q as u64)
            .saturating_mul(seq_len_kv as u64)
            .saturating_mul(head_dim as u64);
        let total_flops = if causal { full_flops / 2 } else { full_flops };

        let peak_dense_tops = op.peak_dense_tops(boost_clock_mhz);
        let estimated_min_latency_us = (total_flops as f64) / (peak_dense_tops * 1_000_000.0);

        Ok(Self {
            op,
            batch,
            num_heads,
            seq_len_q,
            seq_len_kv,
            head_dim,
            causal,
            block_r,
            block_c,
            warps_per_cta,
            grid_dim,
            block_dim,
            shared_mem,
            total_flops,
            peak_dense_tops,
            estimated_min_latency_us,
        })
    }

    /// Build a validated [`KernelLaunchConfig`] ready for [`crate::driver::CudaDriver::cu_launch_kernel`].
    pub const fn to_launch_config(&self, qmd_gpu_va: u64) -> KernelLaunchConfig {
        KernelLaunchConfig {
            qmd_gpu_va,
            grid_dim: self.grid_dim,
            block_dim: self.block_dim,
            shared_mem_bytes: self.shared_mem.total_bytes,
            optin_shared_mem: self.shared_mem.requires_optin_smem,
            emit_fence: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_sm86_tensor_core_shapes_and_throughput_math() {
        assert_eq!(GA104_TOTAL_TENSOR_CORES, 184);

        assert_eq!(TensorCoreOp::Hmma16816Fp16.shape(), (16, 8, 16));
        assert_eq!(TensorCoreOp::Hmma16816Bf16.shape(), (16, 8, 16));
        assert_eq!(TensorCoreOp::Hmma1688Tf32.shape(), (16, 8, 8));
        assert_eq!(TensorCoreOp::Imma16832Int8.shape(), (16, 8, 32));
        assert_eq!(TensorCoreOp::Imma16864Int4.shape(), (16, 8, 64));

        // Verify per-op FLOPs/OPs per instruction = 2 * M * N * K
        assert_eq!(TensorCoreOp::Hmma16816Fp16.ops_per_instruction(), 4096);
        assert_eq!(TensorCoreOp::Hmma1688Tf32.ops_per_instruction(), 2048);
        assert_eq!(TensorCoreOp::Imma16832Int8.ops_per_instruction(), 8192);
        assert_eq!(TensorCoreOp::Imma16864Int4.ops_per_instruction(), 16384);

        // Verify throughput scaling across precisions at 1560 MHz on 184 Tensor Cores
        let fp16_tflops = TensorCoreOp::Hmma16816Fp16.peak_dense_tops(1560);
        let tf32_tflops = TensorCoreOp::Hmma1688Tf32.peak_dense_tops(1560);
        let int8_tops = TensorCoreOp::Imma16832Int8.peak_dense_tops(1560);
        let int4_tops = TensorCoreOp::Imma16864Int4.peak_dense_tops(1560);

        // 184 * 128 * 1560 / 1e6 = 36.74112 TFLOPS dense FP16 (FP32 acc), 73.48224 sparse
        assert!((fp16_tflops - 36.74112).abs() < 1e-4);
        assert!((TensorCoreOp::Hmma16816Fp16.peak_sparse_tops(1560) - 73.48224).abs() < 1e-4);
        assert!((tf32_tflops * 2.0 - fp16_tflops).abs() < 1e-4);
        assert!((int8_tops - fp16_tflops * 4.0).abs() < 1e-4);
        assert!((int4_tops - int8_tops * 2.0).abs() < 1e-4);

        // VK_KHR_cooperative_matrix table covers every TensorCoreOp family
        let shapes = vk_khr_cooperative_matrix_properties();
        assert!(shapes.len() >= 8);
        for op in TensorCoreOp::ALL {
            assert!(
                shapes.iter().any(|p| p.op == op && p.scope == VkScopeKhr::Subgroup),
                "missing VK_KHR_cooperative_matrix entry for {:?}",
                op
            );
        }
    }

    #[test]
    fn gemm_plan_computes_256b_aligned_smem_and_warp_tiles() {
        let plan = GemmPlan::plan(TensorCoreOp::Hmma16816Fp16, 4096, 4096, 4096).unwrap();
        assert_eq!(plan.cta_tile_m, 128);
        assert_eq!(plan.cta_tile_n, 128);
        assert_eq!(plan.cta_tile_k, 32);
        assert_eq!(plan.warps_per_cta, 8);
        assert_eq!(plan.block_dim, Dim3::linear(256));
        assert_eq!(plan.grid_dim, Dim3::new(32, 32, 1));
        assert_eq!(plan.k_tiles, 128);
        assert_eq!(plan.shared_mem.align_bytes, 256);
        assert_eq!(plan.shared_mem.a_offset % 256, 0);
        assert_eq!(plan.shared_mem.b_offset % 256, 0);
        assert_eq!(plan.shared_mem.total_bytes % 256, 0);
        assert!(plan.shared_mem.stages >= 2);
        assert_eq!(plan.total_ops, 2u64 * 4096 * 4096 * 4096);
        assert!(plan.estimated_min_latency_us > 0.0);

        // Zero dimensions rejected
        assert!(GemmPlan::plan(TensorCoreOp::Imma16832Int8, 0, 128, 128).is_err());
    }

    #[test]
    fn flash_attention_plan_computes_fused_sram_tiles() {
        let plan = FlashAttentionPlan::plan(
            TensorCoreOp::Hmma16816Fp16,
            2,    // batch
            32,   // heads (e.g. Llama-3 8B)
            2048, // seq_len_q
            2048, // seq_len_kv
            128,  // head_dim
            true, // causal
        )
        .unwrap();

        assert_eq!(plan.block_r, 64);
        assert_eq!(plan.block_c, 32);
        assert_eq!(plan.grid_dim, Dim3::new(32, 32, 2));
        assert_eq!(plan.block_dim, Dim3::linear(128));
        assert_eq!(plan.shared_mem.q_offset % 256, 0);
        assert_eq!(plan.shared_mem.k_offset % 256, 0);
        assert_eq!(plan.shared_mem.v_offset % 256, 0);
        assert_eq!(plan.shared_mem.scores_offset % 256, 0);
        assert_eq!(plan.shared_mem.total_bytes % 256, 0);
        assert!(plan.shared_mem.total_bytes as u64 <= GA104_MAX_SHARED_MEM_PER_BLOCK_OPTIN);

        // Integer ops rejected for FlashAttention
        assert!(FlashAttentionPlan::plan(
            TensorCoreOp::Imma16832Int8,
            1,
            8,
            512,
            512,
            64,
            false
        )
        .is_err());
    }
}
