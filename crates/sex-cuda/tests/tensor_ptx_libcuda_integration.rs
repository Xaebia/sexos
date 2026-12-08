// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Integration tests for GA104 Tensor Cores (`HMMA`/`IMMA` + `VK_KHR_cooperative_matrix`),
//! PTX 7.x/8.x → SPIR-V 1.5 frontend, and the `libcuda_abi` C ABI compatibility shim.

use core::ffi::c_void;
use core::ptr;

use sex_cuda::{
    compile_ptx_to_spirv, libcuda_function_spirv, libcuda_reset_runtime, libcuda_stream_stats,
    parse_ptx, sex_cuCtxCreate_v2, sex_cuCtxDestroy_v2, sex_cuDeviceGet, sex_cuDeviceGetCount,
    sex_cuFunctionRegister, sex_cuInit, sex_cuLaunchKernel, sex_cuMemAlloc_v2, sex_cuMemFree_v2,
    sex_cuMemGetInfo_v2, sex_cuMemcpyDtoHAsync_v2, sex_cuMemcpyHtoDAsync_v2,
    sex_cuModuleLoadPtxFunction, sex_cuStreamCreate, sex_cuStreamDestroy_v2,
    sex_cuStreamSynchronize, spirv_enum, spirv_op, validate_spirv_words,
    vk_khr_cooperative_matrix_properties, CUcontext, CUdevice, CUdeviceptr, CUfunction, CUresult,
    CUstream, CuStreamFlags, CudaDriver, Dim3, FlashAttentionPlan, GemmPlan, PtxInstruction,
    SimulatedDoorbell, TensorCoreOp, VkScopeKhr, CU_STREAM_NON_BLOCKING,
    GA104_TOTAL_TENSOR_CORES, GA104_VRAM_BYTES, SPIRV_MAGIC, SPIRV_VERSION_1_5,
};
use sex_gpu_nv::layout::FbLayout;
use sex_gpu_nv::media_engines::{
    NV2080_ENGINE_TYPE_NVDEC0, NV2080_ENGINE_TYPE_NVENC0, NV2080_ENGINE_TYPE_OFA,
};
use sex_gpu_nv::runtime_stack::GpuRuntimeStack;

const GA104_ENGINES: &[u32] = &[
    1, // GR0
    9, // COPY0
    NV2080_ENGINE_TYPE_NVDEC0,
    NV2080_ENGINE_TYPE_NVENC0,
    NV2080_ENGINE_TYPE_OFA,
];

fn make_rtx3070_driver() -> CudaDriver {
    let layout = FbLayout::compute(GA104_VRAM_BYTES, None, 64 << 10, 32 << 20).unwrap();
    let stack =
        GpuRuntimeStack::from_fb_layout_d3cold(&layout, 64 << 20, GA104_ENGINES, 0).unwrap();
    CudaDriver::new(stack)
}

#[test]
fn tensor_core_gemm_and_flash_attention_plans_dispatch_on_ga104_userd_ring() {
    assert_eq!(GA104_TOTAL_TENSOR_CORES, 184);

    // Verify every SM 86 Tensor Core op produces a valid GemmPlan that passes CudaDriver launch validation.
    let mut drv = make_rtx3070_driver();
    drv.cu_init(0).unwrap();
    let dev = drv.cu_device_get(0).unwrap();
    let ctx = drv.cu_ctx_create(dev, 42, 100).unwrap();
    let stream = drv.cu_stream_create(ctx, CuStreamFlags::NonBlocking).unwrap();
    let mut doorbell = SimulatedDoorbell::new(true);

    for (idx, op) in TensorCoreOp::ALL.iter().copied().enumerate() {
        let plan = GemmPlan::plan(op, 2048, 2048, 2048).unwrap();
        assert_eq!(plan.shared_mem.a_offset % 256, 0);
        assert_eq!(plan.shared_mem.b_offset % 256, 0);
        assert_eq!(plan.shared_mem.total_bytes % 256, 0);
        assert!(plan.peak_dense_tops > 10.0);
        assert!(plan.peak_sparse_tops > plan.peak_dense_tops);

        let qmd_va = 0x0000_0010_0000_0000 + (idx as u64) * 256;
        let launch_cfg = plan.to_launch_config(qmd_va);
        let receipt = drv
            .cu_launch_kernel(stream, &launch_cfg, &mut doorbell)
            .unwrap();
        assert_eq!(receipt.qmd_gpu_va, qmd_va);
    }

    // FlashAttention-2 plans for head_dim 64, 128, and 256 all fit GA104 SRAM and launch cleanly.
    for (idx, head_dim) in [64u32, 128, 256].iter().copied().enumerate() {
        let fa_plan = FlashAttentionPlan::plan(
            TensorCoreOp::Hmma16816Bf16,
            1,
            32,
            4096,
            4096,
            head_dim,
            true,
        )
        .unwrap();
        assert_eq!(fa_plan.shared_mem.total_bytes % 256, 0);
        let qmd_va = 0x0000_0010_0001_0000 + (idx as u64) * 256;
        let receipt = drv
            .cu_launch_kernel(stream, &fa_plan.to_launch_config(qmd_va), &mut doorbell)
            .unwrap();
        assert_eq!(receipt.qmd_gpu_va, qmd_va);
    }

    let stats = drv.stream_stats(stream).unwrap();
    assert_eq!(stats.submitted_dispatches, 8);
    assert_eq!(stats.syscalls_issued, 0);

    // Check VK_KHR_cooperative_matrix table integrity
    let props = vk_khr_cooperative_matrix_properties();
    assert!(props.iter().all(|p| p.scope == VkScopeKhr::Subgroup));
    assert!(props
        .iter()
        .any(|p| p.m_size == 16 && p.n_size == 8 && p.k_size == 16));
    assert!(props
        .iter()
        .any(|p| p.m_size == 16 && p.n_size == 8 && p.k_size == 8));
    assert!(props
        .iter()
        .any(|p| p.m_size == 16 && p.n_size == 8 && p.k_size == 32));
    assert!(props
        .iter()
        .any(|p| p.m_size == 16 && p.n_size == 8 && p.k_size == 64));
}

#[test]
fn ptx_frontend_compiles_add_one_saxpy_and_mma_sync_to_valid_spirv_1_5() {
    // 1. add_one kernel
    let add_one_ptx = r#"
        .version 8.2
        .target sm_86
        .address_size 64

        .visible .entry add_one(
            .param .u64 in_buf,
            .param .u64 out_buf
        )
        .maxntid 256, 1, 1
        {
            .reg .f32 %f<4>;
            .reg .u64 %rd<4>;
            ld.param.u64 %rd0, [in_buf];
            ld.param.u64 %rd1, [out_buf];
            cvta.to.global.u64 %rd2, %rd0;
            cvta.to.global.u64 %rd3, %rd1;
            ld.global.f32 %f0, [%rd2];
            add.f32 %f1, %f0, 1.0;
            st.global.f32 [%rd3], %f1;
            ret;
        }
    "#;
    let spirv_add = compile_ptx_to_spirv(add_one_ptx).unwrap();
    let rep_add = validate_spirv_words(&spirv_add).unwrap();
    assert_eq!(rep_add.magic, SPIRV_MAGIC);
    assert_eq!(rep_add.version, SPIRV_VERSION_1_5);
    assert_eq!(rep_add.local_size, Some([256, 1, 1]));
    assert_eq!(rep_add.ssbo_binding_count, 2);
    assert!(rep_add.opcodes.contains(&spirv_op::OP_FADD));

    // 2. SAXPY with mul + fma + bar.sync
    let saxpy_ptx = r#"
        .version 7.8
        .target sm_86
        .address_size 64

        .visible .entry saxpy_fma(
            .param .u64 x_ptr,
            .param .u64 y_ptr,
            .param .u64 out_ptr
        )
        {
            .reg .f32 %f<6>;
            .reg .u64 %rd<4>;
            ld.param.u64 %rd0, [x_ptr];
            ld.param.u64 %rd1, [y_ptr];
            ld.param.u64 %rd2, [out_ptr];
            ld.global.f32 %f0, [%rd0];
            ld.global.f32 %f1, [%rd1];
            mul.f32 %f2, %f0, 2.0;
            fma.rn.f32 %f3, %f2, 0.5, %f1;
            bar.sync 0;
            st.global.f32 [%rd2], %f3;
            ret;
        }
    "#;
    let spirv_saxpy = compile_ptx_to_spirv(saxpy_ptx).unwrap();
    let rep_saxpy = validate_spirv_words(&spirv_saxpy).unwrap();
    assert_eq!(rep_saxpy.ssbo_binding_count, 3);
    assert!(rep_saxpy.opcodes.contains(&spirv_op::OP_FMUL));
    assert!(rep_saxpy.opcodes.contains(&spirv_op::OP_EXT_INST));
    assert!(rep_saxpy.opcodes.contains(&spirv_op::OP_CONTROL_BARRIER));

    // 3. Tensor Core mma.sync.aligned.m16n8k16 kernel
    let mma_ptx = r#"
        .version 8.0
        .target sm_86
        .address_size 64

        .visible .entry tensor_core_matmul(
            .param .u64 mat_a,
            .param .u64 mat_b,
            .param .u64 mat_c,
            .param .u64 mat_d
        )
        {
            .reg .b32 %a<4>;
            .reg .b32 %b<2>;
            .reg .f32 %c<4>;
            .reg .f32 %d<4>;
            mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
                {%d0, %d1, %d2, %d3},
                {%a0, %a1, %a2, %a3},
                {%b0, %b1},
                {%c0, %c1, %c2, %c3};
            ret;
        }
    "#;
    let parsed = parse_ptx(mma_ptx).unwrap();
    assert_eq!(parsed.target, "sm_86");
    assert!(parsed.kernel.instructions.iter().any(|i| matches!(
        i,
        PtxInstruction::MmaSync {
            op: TensorCoreOp::Hmma16816Fp16,
            ..
        }
    )));

    let spirv_mma = compile_ptx_to_spirv(mma_ptx).unwrap();
    let rep_mma = validate_spirv_words(&spirv_mma).unwrap();
    assert!(rep_mma.has_cooperative_matrix_mul_add);
    assert!(rep_mma
        .capabilities
        .contains(&spirv_enum::CAP_COOPERATIVE_MATRIX_KHR));
    assert_eq!(rep_mma.ssbo_binding_count, 4);
}

#[test]
fn full_libcuda_c_abi_lifecycle_backed_by_zero_syscall_userd_ring() {
    libcuda_reset_runtime();

    let add_one_ptx = b"\
        .version 8.0\n\
        .target sm_86\n\
        .address_size 64\n\
        .visible .entry add_one(.param .u64 in_p, .param .u64 out_p) {\n\
            ld.param.u64 %rd0, [in_p];\n\
            ld.param.u64 %rd1, [out_p];\n\
            ld.global.f32 %f0, [%rd0];\n\
            add.f32 %f1, %f0, 1.0;\n\
            st.global.f32 [%rd1], %f1;\n\
            ret;\n\
        }\n";

    let mma_ptx = b"\
        .version 8.0\n\
        .target sm_86\n\
        .address_size 64\n\
        .visible .entry gemm_tc(.param .u64 a, .param .u64 b, .param .u64 c, .param .u64 d) {\n\
            mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32\n\
                {%d0, %d1, %d2, %d3}, {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%c0, %c1, %c2, %c3};\n\
            ret;\n\
        }\n";

    unsafe {
        // 1. Initialize & enumerate RTX 3070 Laptop GPU
        assert_eq!(sex_cuInit(0), CUresult::CUDA_SUCCESS);

        let mut count: i32 = 0;
        assert_eq!(sex_cuDeviceGetCount(&mut count), CUresult::CUDA_SUCCESS);
        assert_eq!(count, 1);

        let mut dev: CUdevice = -1;
        assert_eq!(sex_cuDeviceGet(&mut dev, 0), CUresult::CUDA_SUCCESS);
        assert_eq!(dev, 0);
        assert_eq!(
            sex_cuDeviceGet(&mut dev, 1),
            CUresult::CUDA_ERROR_INVALID_DEVICE
        );

        // 2. Create CUDA context (wakes GA104 from D3Cold -> D0)
        let mut ctx: CUcontext = ptr::null_mut();
        assert_eq!(sex_cuCtxCreate_v2(&mut ctx, 0, 0), CUresult::CUDA_SUCCESS);
        assert!(!ctx.is_null());

        // 3. Query 8 GiB GDDR6 VRAM & allocate device buffers
        let mut free_before: usize = 0;
        let mut total: usize = 0;
        assert_eq!(
            sex_cuMemGetInfo_v2(&mut free_before, &mut total),
            CUresult::CUDA_SUCCESS
        );
        assert!(total > 7 * 1024 * 1024 * 1024);

        let mut d_in: CUdeviceptr = 0;
        let mut d_out: CUdeviceptr = 0;
        assert_eq!(sex_cuMemAlloc_v2(&mut d_in, 1 << 20), CUresult::CUDA_SUCCESS);
        assert_eq!(
            sex_cuMemAlloc_v2(&mut d_out, 1 << 20),
            CUresult::CUDA_SUCCESS
        );
        assert_ne!(d_in, 0);
        assert_ne!(d_out, 0);
        assert_ne!(d_in, d_out);

        // 4. Create dedicated non-blocking zero-syscall stream
        let mut stream: CUstream = ptr::null_mut();
        assert_eq!(
            sex_cuStreamCreate(&mut stream, CU_STREAM_NON_BLOCKING),
            CUresult::CUDA_SUCCESS
        );
        assert!(!stream.is_null());

        // 5. Async H2D copy onto stream
        let host_in = [1.0f32; 256];
        let mut host_out = [0.0f32; 256];
        assert_eq!(
            sex_cuMemcpyHtoDAsync_v2(
                d_in,
                host_in.as_ptr() as *const c_void,
                core::mem::size_of_val(&host_in),
                stream,
            ),
            CUresult::CUDA_SUCCESS
        );

        // 6. Compile PTX kernels to SPIR-V & register CUfunction handles
        let mut fn_add: CUfunction = ptr::null_mut();
        assert_eq!(
            sex_cuModuleLoadPtxFunction(&mut fn_add, add_one_ptx.as_ptr(), add_one_ptx.len()),
            CUresult::CUDA_SUCCESS
        );
        let spirv_add = libcuda_function_spirv(fn_add).unwrap().unwrap();
        assert_eq!(validate_spirv_words(&spirv_add).unwrap().magic, SPIRV_MAGIC);

        let mut fn_mma: CUfunction = ptr::null_mut();
        assert_eq!(
            sex_cuModuleLoadPtxFunction(&mut fn_mma, mma_ptx.as_ptr(), mma_ptx.len()),
            CUresult::CUDA_SUCCESS
        );
        let spirv_mma = libcuda_function_spirv(fn_mma).unwrap().unwrap();
        assert!(
            validate_spirv_words(&spirv_mma)
                .unwrap()
                .has_cooperative_matrix_mul_add
        );

        // Also test raw QMD registration
        let mut fn_raw: CUfunction = ptr::null_mut();
        assert_eq!(
            sex_cuFunctionRegister(&mut fn_raw, 0x0000_0020_0000_0000),
            CUresult::CUDA_SUCCESS
        );

        // 7. Launch kernels via C ABI (including a Tensor Core GemmPlan launch)
        assert_eq!(
            sex_cuLaunchKernel(
                fn_add,
                8,
                1,
                1,
                128,
                1,
                1,
                0,
                stream,
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            CUresult::CUDA_SUCCESS
        );

        let gemm = GemmPlan::plan(TensorCoreOp::Hmma16816Fp16, 1024, 1024, 1024).unwrap();
        assert_eq!(
            sex_cuLaunchKernel(
                fn_mma,
                gemm.grid_dim.x,
                gemm.grid_dim.y,
                gemm.grid_dim.z,
                gemm.block_dim.x,
                gemm.block_dim.y,
                gemm.block_dim.z,
                gemm.shared_mem.total_bytes,
                stream,
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            CUresult::CUDA_SUCCESS
        );

        // Launch on default stream (h_stream = null)
        assert_eq!(
            sex_cuLaunchKernel(
                fn_raw,
                1,
                1,
                1,
                32,
                1,
                1,
                0,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            CUresult::CUDA_SUCCESS
        );

        // Reject invalid block dim (> 1024 threads on SM 86)
        assert_eq!(
            sex_cuLaunchKernel(
                fn_add,
                1,
                1,
                1,
                2048,
                1,
                1,
                0,
                stream,
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            CUresult::CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES
        );

        // 8. Async D2H copy & zero-syscall stream synchronize
        assert_eq!(
            sex_cuMemcpyDtoHAsync_v2(
                host_out.as_mut_ptr() as *mut c_void,
                d_out,
                core::mem::size_of_val(&host_out),
                stream,
            ),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(sex_cuStreamSynchronize(stream), CUresult::CUDA_SUCCESS);
        assert_eq!(
            sex_cuStreamSynchronize(ptr::null_mut()),
            CUresult::CUDA_SUCCESS
        );

        // Verify zero-syscall UserdRing telemetry
        let stats = libcuda_stream_stats(stream).unwrap();
        assert_eq!(stats.submitted_copies, 2);
        assert_eq!(stats.submitted_dispatches, 2);
        assert_eq!(stats.doorbell_rings, 4);
        assert_eq!(stats.syscalls_issued, 0);

        let default_stats = libcuda_stream_stats(ptr::null_mut()).unwrap();
        assert_eq!(default_stats.submitted_dispatches, 1);
        assert_eq!(default_stats.syscalls_issued, 0);

        // 9. Tear down stream, VRAM, and context cleanly
        assert_eq!(sex_cuStreamDestroy_v2(stream), CUresult::CUDA_SUCCESS);
        assert_eq!(sex_cuMemFree_v2(d_in), CUresult::CUDA_SUCCESS);
        assert_eq!(sex_cuMemFree_v2(d_out), CUresult::CUDA_SUCCESS);

        let mut free_after: usize = 0;
        assert_eq!(
            sex_cuMemGetInfo_v2(&mut free_after, &mut total),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(free_after, free_before);

        assert_eq!(sex_cuCtxDestroy_v2(ctx), CUresult::CUDA_SUCCESS);
        // Double destroy returns invalid context
        assert_eq!(
            sex_cuCtxDestroy_v2(ctx),
            CUresult::CUDA_ERROR_INVALID_CONTEXT
        );
    }

    // Verify Dim3 re-export works cleanly
    assert_eq!(Dim3::linear(32).total(), Some(32));
}
