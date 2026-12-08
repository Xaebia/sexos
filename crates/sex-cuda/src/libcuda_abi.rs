// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! `libcuda.so.1` C ABI Compatibility Shim (`no_std` + `alloc`).
//!
//! Exposes NVIDIA CUDA Driver API (`cuda.h`) compatible types (`CUresult`,
//! `CUdevice`, `CUcontext`, `CUdeviceptr`, `CUstream`, `CUfunction`) and
//! `extern "C"` entry points (`sex_cuInit`, `sex_cuDeviceGet`,
//! `sex_cuDeviceGetCount`, `sex_cuCtxCreate_v2`, `sex_cuCtxDestroy_v2`,
//! `sex_cuMemAlloc_v2`, `sex_cuMemFree_v2`, `sex_cuMemcpyHtoDAsync_v2`,
//! `sex_cuMemcpyDtoHAsync_v2`, `sex_cuStreamCreate`, `sex_cuStreamSynchronize`,
//! `sex_cuLaunchKernel`) backed directly by [`crate::driver::CudaDriver`]'s
//! zero-syscall `UserdRing` doorbells and 8 GiB GDDR6 `VramAllocator`.
//!
//! Designed for SexOS `Tuxedo` Linux CUDA/AI binaries (`llama.cpp`, GGML,
//! PyTorch, vLLM) so unmodified CUDA workloads run over SexOS's native Ampere
//! GA104 compute channels without Linux `ioctl` overhead.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use core::cell::UnsafeCell;
use core::ffi::c_void;
use core::ptr;
use core::sync::atomic::{AtomicBool, Ordering};

use sex_gpu_nv::layout::FbLayout;
use sex_gpu_nv::media_engines::{
    NV2080_ENGINE_TYPE_NVDEC0, NV2080_ENGINE_TYPE_NVENC0, NV2080_ENGINE_TYPE_OFA,
};
use sex_gpu_nv::runtime_stack::GpuRuntimeStack;

use crate::driver::{
    CuContextHandle, CuDevice, CuDevicePtr, CuError, CuStreamFlags, CuStreamHandle, CudaDriver,
    Dim3, KernelLaunchConfig, SimulatedDoorbell, StreamStats, GA104_MAX_SHARED_MEM_PER_BLOCK,
    GA104_VRAM_BYTES,
};
use crate::ptx_frontend::compile_ptx_to_spirv;

/// GA104 RTX 3070 Laptop engine table exposed to `GpuRuntimeStack`.
const GA104_ENGINES: &[u32] = &[
    1, // GR0 (compute + graphics)
    9, // COPY0 (async DMA)
    NV2080_ENGINE_TYPE_NVDEC0,
    NV2080_ENGINE_TYPE_NVENC0,
    NV2080_ENGINE_TYPE_OFA,
];

/// CUDA Driver API result code (`cudaError_enum` / `CUresult` in `cuda.h`).
#[repr(i32)]
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CUresult {
    CUDA_SUCCESS = 0,
    CUDA_ERROR_INVALID_VALUE = 1,
    CUDA_ERROR_OUT_OF_MEMORY = 2,
    CUDA_ERROR_NOT_INITIALIZED = 3,
    CUDA_ERROR_INVALID_DEVICE = 101,
    CUDA_ERROR_INVALID_CONTEXT = 201,
    CUDA_ERROR_INVALID_PTX = 218,
    CUDA_ERROR_INVALID_HANDLE = 400,
    CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES = 701,
    CUDA_ERROR_UNKNOWN = 999,
}

impl From<CuError> for CUresult {
    fn from(err: CuError) -> Self {
        match err {
            CuError::NotInitialized => Self::CUDA_ERROR_NOT_INITIALIZED,
            CuError::InvalidDevice(_) => Self::CUDA_ERROR_INVALID_DEVICE,
            CuError::InvalidContext(_) => Self::CUDA_ERROR_INVALID_CONTEXT,
            CuError::InvalidStream(_) => Self::CUDA_ERROR_INVALID_HANDLE,
            CuError::InvalidValue(_) | CuError::InvalidPointer(_) => Self::CUDA_ERROR_INVALID_VALUE,
            CuError::OutOfMemory { .. } => Self::CUDA_ERROR_OUT_OF_MEMORY,
            CuError::LaunchOutOfResources(_) => Self::CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES,
            CuError::Runtime(_) | CuError::Ring(_) | CuError::Push(_) => Self::CUDA_ERROR_UNKNOWN,
        }
    }
}

/// CUDA device ordinal (`typedef int CUdevice`).
pub type CUdevice = i32;
/// Opaque CUDA context handle (`typedef struct CUctx_st *CUcontext`).
pub type CUcontext = *mut c_void;
/// 64-bit GPU device virtual address (`typedef unsigned long long CUdeviceptr`).
pub type CUdeviceptr = u64;
/// Opaque CUDA stream handle (`typedef struct CUstream_st *CUstream`).
pub type CUstream = *mut c_void;
/// Opaque CUDA kernel function handle (`typedef struct CUfunc_st *CUfunction`).
pub type CUfunction = *mut c_void;

/// Flag for `sex_cuStreamCreate`: non-blocking stream (`CU_STREAM_NON_BLOCKING`).
pub const CU_STREAM_NON_BLOCKING: u32 = 0x1;

/// Registered kernel function metadata backing a [`CUfunction`] handle.
#[derive(Clone, Debug)]
struct FunctionRecord {
    qmd_gpu_va: u64,
    spirv_words: Option<Vec<u32>>,
}

/// Global `libcuda` shim state backed by [`CudaDriver`] + zero-syscall `UserdRing`s.
struct LibCudaState {
    driver: CudaDriver,
    doorbell: SimulatedDoorbell,
    current_ctx: Option<CuContextHandle>,
    default_streams: BTreeMap<CuContextHandle, CuStreamHandle>,
    functions: BTreeMap<u32, FunctionRecord>,
    next_func_id: u32,
    next_owner_pd: u32,
    now_ms: u64,
    next_synthetic_qmd_va: u64,
}

impl LibCudaState {
    fn new() -> Result<Self, CUresult> {
        let layout = FbLayout::compute(GA104_VRAM_BYTES, None, 64 << 10, 32 << 20)
            .map_err(|_| CUresult::CUDA_ERROR_UNKNOWN)?;
        let stack = GpuRuntimeStack::from_fb_layout_d3cold(&layout, 64 << 20, GA104_ENGINES, 0)
            .map_err(|_| CUresult::CUDA_ERROR_UNKNOWN)?;
        Ok(Self {
            driver: CudaDriver::new(stack),
            doorbell: SimulatedDoorbell::new(true),
            current_ctx: None,
            default_streams: BTreeMap::new(),
            functions: BTreeMap::new(),
            next_func_id: 1,
            next_owner_pd: 100,
            now_ms: 1,
            // 256-byte aligned QMD VA region for PTX-compiled kernels
            next_synthetic_qmd_va: 0x0000_0008_0000_0000,
        })
    }

    fn active_ctx(&self) -> Result<CuContextHandle, CUresult> {
        self.current_ctx
            .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT)
    }

    fn resolve_stream(&self, h_stream: CUstream) -> Result<CuStreamHandle, CUresult> {
        if h_stream.is_null() {
            let ctx = self.active_ctx()?;
            return self
                .default_streams
                .get(&ctx)
                .copied()
                .ok_or(CUresult::CUDA_ERROR_INVALID_CONTEXT);
        }
        let raw = h_stream as usize;
        if raw == 0 || raw > u32::MAX as usize {
            return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
        }
        Ok(CuStreamHandle(raw as u32))
    }
}

/// Minimal `no_std` spinlock protecting the global `libcuda` state.
struct SpinLock<T> {
    locked: AtomicBool,
    value: UnsafeCell<T>,
}

unsafe impl<T: Send> Sync for SpinLock<T> {}

impl<T> SpinLock<T> {
    const fn new(value: T) -> Self {
        Self {
            locked: AtomicBool::new(false),
            value: UnsafeCell::new(value),
        }
    }

    fn with_lock<R>(&self, f: impl FnOnce(&mut T) -> R) -> R {
        while self
            .locked
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            core::hint::spin_loop();
        }
        // SAFETY: We hold the spinlock exclusively until `locked.store(false, Release)`.
        let result = f(unsafe { &mut *self.value.get() });
        self.locked.store(false, Ordering::Release);
        result
    }
}

static LIBCUDA_STATE: SpinLock<Option<LibCudaState>> = SpinLock::new(None);

fn encode_ctx(handle: CuContextHandle) -> CUcontext {
    (handle.0 as usize) as CUcontext
}

fn decode_ctx(ctx: CUcontext) -> Result<CuContextHandle, CUresult> {
    let raw = ctx as usize;
    if raw == 0 || raw > u32::MAX as usize {
        return Err(CUresult::CUDA_ERROR_INVALID_CONTEXT);
    }
    Ok(CuContextHandle(raw as u32))
}

fn encode_stream(handle: CuStreamHandle) -> CUstream {
    (handle.0 as usize) as CUstream
}

fn encode_func(id: u32) -> CUfunction {
    (id as usize) as CUfunction
}

fn decode_func(f: CUfunction) -> Result<u32, CUresult> {
    let raw = f as usize;
    if raw == 0 || raw > u32::MAX as usize {
        return Err(CUresult::CUDA_ERROR_INVALID_HANDLE);
    }
    Ok(raw as u32)
}

fn with_initialized_state<R>(
    f: impl FnOnce(&mut LibCudaState) -> Result<R, CUresult>,
) -> Result<R, CUresult> {
    LIBCUDA_STATE.with_lock(|slot| {
        let state = slot
            .as_mut()
            .ok_or(CUresult::CUDA_ERROR_NOT_INITIALIZED)?;
        f(state)
    })
}

/// Reset the global `libcuda` shim state (useful for deterministic test isolation).
pub fn libcuda_reset_runtime() {
    LIBCUDA_STATE.with_lock(|slot| {
        *slot = None;
    });
}

/// Inspect zero-syscall `UserdRing` telemetry for a [`CUstream`] handle.
pub fn libcuda_stream_stats(h_stream: CUstream) -> Result<StreamStats, CUresult> {
    with_initialized_state(|st| {
        let stream = st.resolve_stream(h_stream)?;
        st.driver.stream_stats(stream).map_err(CUresult::from)
    })
}

/// Inspect the compiled SPIR-V binary attached to a PTX-loaded [`CUfunction`].
pub fn libcuda_function_spirv(f: CUfunction) -> Result<Option<Vec<u32>>, CUresult> {
    let id = decode_func(f)?;
    with_initialized_state(|st| {
        let rec = st
            .functions
            .get(&id)
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?;
        Ok(rec.spirv_words.clone())
    })
}

/// `cuInit(unsigned int Flags)` — initialize the SexOS CUDA Driver API runtime.
#[no_mangle]
pub unsafe extern "C" fn sex_cuInit(flags: u32) -> CUresult {
    if flags != 0 {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    LIBCUDA_STATE.with_lock(|slot| {
        if slot.is_none() {
            match LibCudaState::new() {
                Ok(mut st) => {
                    if let Err(e) = st.driver.cu_init(0) {
                        return CUresult::from(e);
                    }
                    *slot = Some(st);
                }
                Err(code) => return code,
            }
        }
        CUresult::CUDA_SUCCESS
    })
}

/// `cuDeviceGet(CUdevice *device, int ordinal)` — resolve GA104 device handle.
#[no_mangle]
pub unsafe extern "C" fn sex_cuDeviceGet(device: *mut CUdevice, ordinal: i32) -> CUresult {
    if device.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    if ordinal < 0 {
        return CUresult::CUDA_ERROR_INVALID_DEVICE;
    }
    match with_initialized_state(|st| {
        let dev = st
            .driver
            .cu_device_get(ordinal as u32)
            .map_err(CUresult::from)?;
        Ok(dev.0 as CUdevice)
    }) {
        Ok(dev_id) => {
            // SAFETY: Caller provided a non-null writable `device` pointer.
            unsafe {
                ptr::write(device, dev_id);
            }
            CUresult::CUDA_SUCCESS
        }
        Err(e) => e,
    }
}

/// `cuDeviceGetCount(int *count)` — returns `1` for the discrete GA104 RTX 3070 Laptop GPU.
#[no_mangle]
pub unsafe extern "C" fn sex_cuDeviceGetCount(count: *mut i32) -> CUresult {
    if count.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    match with_initialized_state(|st| {
        // Verify driver is initialized by probing device 0.
        st.driver.cu_device_get(0).map_err(CUresult::from)?;
        Ok(1i32)
    }) {
        Ok(n) => {
            // SAFETY: Caller provided a non-null writable `count` pointer.
            unsafe {
                ptr::write(count, n);
            }
            CUresult::CUDA_SUCCESS
        }
        Err(e) => e,
    }
}

/// `cuCtxCreate_v2(CUcontext *pctx, unsigned int flags, CUdevice dev)` — create an isolated
/// GA104 compute TSG context + default zero-syscall `UserdRing` stream and wake from `D3Cold`.
#[no_mangle]
pub unsafe extern "C" fn sex_cuCtxCreate_v2(
    pctx: *mut CUcontext,
    _flags: u32,
    dev: CUdevice,
) -> CUresult {
    if pctx.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    if dev < 0 {
        return CUresult::CUDA_ERROR_INVALID_DEVICE;
    }
    match with_initialized_state(|st| {
        let owner_pd = st.next_owner_pd;
        st.next_owner_pd = st.next_owner_pd.saturating_add(1);
        let now_ms = st.now_ms;
        st.now_ms = st.now_ms.saturating_add(10);

        let ctx = st
            .driver
            .cu_ctx_create(CuDevice(dev as u32), owner_pd, now_ms)
            .map_err(CUresult::from)?;
        let default_stream = st
            .driver
            .cu_stream_create(ctx, CuStreamFlags::Default)
            .map_err(CUresult::from)?;
        st.default_streams.insert(ctx, default_stream);
        st.current_ctx = Some(ctx);
        Ok(encode_ctx(ctx))
    }) {
        Ok(handle) => {
            // SAFETY: Caller provided a non-null writable `pctx` pointer.
            unsafe {
                ptr::write(pctx, handle);
            }
            CUresult::CUDA_SUCCESS
        }
        Err(e) => e,
    }
}

/// `cuCtxDestroy_v2(CUcontext ctx)` — reclaim all GDDR6 VRAM and `UserdRing` streams owned by `ctx`.
#[no_mangle]
pub unsafe extern "C" fn sex_cuCtxDestroy_v2(ctx: CUcontext) -> CUresult {
    let handle = match decode_ctx(ctx) {
        Ok(h) => h,
        Err(e) => return e,
    };
    match with_initialized_state(|st| {
        let now_ms = st.now_ms;
        st.now_ms = st.now_ms.saturating_add(10);
        st.driver
            .cu_ctx_destroy(handle, now_ms)
            .map_err(CUresult::from)?;
        st.default_streams.remove(&handle);
        if st.current_ctx == Some(handle) {
            st.current_ctx = st.default_streams.keys().next().copied();
        }
        Ok(())
    }) {
        Ok(()) => CUresult::CUDA_SUCCESS,
        Err(e) => e,
    }
}

/// `cuMemAlloc_v2(CUdeviceptr *dptr, size_t bytesize)` — allocate GDDR6 VRAM in the active context.
#[no_mangle]
pub unsafe extern "C" fn sex_cuMemAlloc_v2(dptr: *mut CUdeviceptr, bytesize: usize) -> CUresult {
    if dptr.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    match with_initialized_state(|st| {
        let ctx = st.active_ctx()?;
        let ptr = st
            .driver
            .cu_mem_alloc(ctx, bytesize as u64)
            .map_err(CUresult::from)?;
        Ok(ptr.as_u64())
    }) {
        Ok(addr) => {
            // SAFETY: Caller provided a non-null writable `dptr` pointer.
            unsafe {
                ptr::write(dptr, addr);
            }
            CUresult::CUDA_SUCCESS
        }
        Err(e) => e,
    }
}

/// `cuMemFree_v2(CUdeviceptr dptr)` — free a GDDR6 VRAM allocation in the active context.
#[no_mangle]
pub unsafe extern "C" fn sex_cuMemFree_v2(dptr: CUdeviceptr) -> CUresult {
    match with_initialized_state(|st| {
        let ctx = st.active_ctx()?;
        st.driver
            .cu_mem_free(ctx, CuDevicePtr(dptr))
            .map_err(CUresult::from)?;
        Ok(())
    }) {
        Ok(()) => CUresult::CUDA_SUCCESS,
        Err(e) => e,
    }
}

/// `cuMemGetInfo_v2(size_t *free, size_t *total)` — query GDDR6 VRAM free/total capacity.
#[no_mangle]
pub unsafe extern "C" fn sex_cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> CUresult {
    if free.is_null() || total.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    match with_initialized_state(|st| {
        let ctx = st.active_ctx()?;
        let info = st.driver.cu_mem_get_info(ctx).map_err(CUresult::from)?;
        Ok((info.free_bytes as usize, info.total_bytes as usize))
    }) {
        Ok((f, t)) => {
            // SAFETY: Caller provided non-null writable pointers.
            unsafe {
                ptr::write(free, f);
                ptr::write(total, t);
            }
            CUresult::CUDA_SUCCESS
        }
        Err(e) => e,
    }
}

/// `cuStreamCreate(CUstream *phStream, unsigned int Flags)` — allocate a dedicated zero-syscall
/// `UserdRing` stream in the active context.
#[no_mangle]
pub unsafe extern "C" fn sex_cuStreamCreate(ph_stream: *mut CUstream, flags: u32) -> CUresult {
    if ph_stream.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    let stream_flags = if (flags & CU_STREAM_NON_BLOCKING) != 0 {
        CuStreamFlags::NonBlocking
    } else {
        CuStreamFlags::Default
    };
    match with_initialized_state(|st| {
        let ctx = st.active_ctx()?;
        let stream = st
            .driver
            .cu_stream_create(ctx, stream_flags)
            .map_err(CUresult::from)?;
        Ok(encode_stream(stream))
    }) {
        Ok(handle) => {
            // SAFETY: Caller provided a non-null writable `ph_stream` pointer.
            unsafe {
                ptr::write(ph_stream, handle);
            }
            CUresult::CUDA_SUCCESS
        }
        Err(e) => e,
    }
}

/// `cuStreamDestroy_v2(CUstream hStream)` — destroy a user-created stream.
#[no_mangle]
pub unsafe extern "C" fn sex_cuStreamDestroy_v2(h_stream: CUstream) -> CUresult {
    if h_stream.is_null() {
        return CUresult::CUDA_ERROR_INVALID_HANDLE;
    }
    match with_initialized_state(|st| {
        let stream = st.resolve_stream(h_stream)?;
        st.driver.cu_stream_destroy(stream).map_err(CUresult::from)
    }) {
        Ok(()) => CUresult::CUDA_SUCCESS,
        Err(e) => e,
    }
}

/// `cuStreamSynchronize(CUstream hStream)` — wait for all work on `hStream`'s zero-syscall
/// `UserdRing` to complete (`USERD.GP_GET == USERD.GP_PUT`).
#[no_mangle]
pub unsafe extern "C" fn sex_cuStreamSynchronize(h_stream: CUstream) -> CUresult {
    match with_initialized_state(|st| {
        let stream = st.resolve_stream(h_stream)?;
        st.driver
            .cu_stream_synchronize(stream, &mut st.doorbell)
            .map_err(CUresult::from)?;
        Ok(())
    }) {
        Ok(()) => CUresult::CUDA_SUCCESS,
        Err(e) => e,
    }
}

/// `cuMemcpyHtoDAsync_v2(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount, CUstream hStream)`
/// — submit an async `AMPERE_DMA_COPY_B` (`0xC7B5`) Host-to-Device transfer onto `hStream`.
#[no_mangle]
pub unsafe extern "C" fn sex_cuMemcpyHtoDAsync_v2(
    dst_device: CUdeviceptr,
    src_host: *const c_void,
    byte_count: usize,
    h_stream: CUstream,
) -> CUresult {
    if src_host.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    match with_initialized_state(|st| {
        let stream = st.resolve_stream(h_stream)?;
        st.driver
            .cu_memcpy_htod_async(
                stream,
                CuDevicePtr(dst_device),
                src_host as usize as u64,
                byte_count as u64,
                &mut st.doorbell,
            )
            .map_err(CUresult::from)?;
        Ok(())
    }) {
        Ok(()) => CUresult::CUDA_SUCCESS,
        Err(e) => e,
    }
}

/// `cuMemcpyDtoHAsync_v2(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream)`
/// — submit an async `AMPERE_DMA_COPY_B` (`0xC7B5`) Device-to-Host transfer onto `hStream`.
#[no_mangle]
pub unsafe extern "C" fn sex_cuMemcpyDtoHAsync_v2(
    dst_host: *mut c_void,
    src_device: CUdeviceptr,
    byte_count: usize,
    h_stream: CUstream,
) -> CUresult {
    if dst_host.is_null() {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    match with_initialized_state(|st| {
        let stream = st.resolve_stream(h_stream)?;
        st.driver
            .cu_memcpy_dtoh_async(
                stream,
                dst_host as usize as u64,
                CuDevicePtr(src_device),
                byte_count as u64,
                &mut st.doorbell,
            )
            .map_err(CUresult::from)?;
        Ok(())
    }) {
        Ok(()) => CUresult::CUDA_SUCCESS,
        Err(e) => e,
    }
}

/// Register a pre-built 256-byte-aligned QMD GPU virtual address as a [`CUfunction`] handle.
#[no_mangle]
pub unsafe extern "C" fn sex_cuFunctionRegister(
    pfunc: *mut CUfunction,
    qmd_gpu_va: u64,
) -> CUresult {
    if pfunc.is_null() || qmd_gpu_va == 0 || !qmd_gpu_va.is_multiple_of(256) {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    match with_initialized_state(|st| {
        let id = st.next_func_id;
        st.next_func_id = st.next_func_id.saturating_add(1);
        st.functions.insert(
            id,
            FunctionRecord {
                qmd_gpu_va,
                spirv_words: None,
            },
        );
        Ok(encode_func(id))
    }) {
        Ok(handle) => {
            // SAFETY: Caller provided a non-null writable `pfunc` pointer.
            unsafe {
                ptr::write(pfunc, handle);
            }
            CUresult::CUDA_SUCCESS
        }
        Err(e) => e,
    }
}

/// Compile a PTX 7.x/8.x kernel via [`crate::ptx_frontend::compile_ptx_to_spirv`] and
/// register it as a launchable [`CUfunction`] handle.
#[no_mangle]
pub unsafe extern "C" fn sex_cuModuleLoadPtxFunction(
    pfunc: *mut CUfunction,
    ptx_utf8: *const u8,
    ptx_len: usize,
) -> CUresult {
    if pfunc.is_null() || ptx_utf8.is_null() || ptx_len == 0 {
        return CUresult::CUDA_ERROR_INVALID_VALUE;
    }
    // SAFETY: Caller guarantees `ptx_utf8` points to `ptx_len` readable bytes.
    let bytes = unsafe { core::slice::from_raw_parts(ptx_utf8, ptx_len) };
    let Ok(ptx_str) = core::str::from_utf8(bytes) else {
        return CUresult::CUDA_ERROR_INVALID_PTX;
    };
    let Ok(spirv_words) = compile_ptx_to_spirv(ptx_str) else {
        return CUresult::CUDA_ERROR_INVALID_PTX;
    };

    match with_initialized_state(|st| {
        let id = st.next_func_id;
        st.next_func_id = st.next_func_id.saturating_add(1);
        let qmd_va = st.next_synthetic_qmd_va;
        st.next_synthetic_qmd_va = st.next_synthetic_qmd_va.saturating_add(256);
        st.functions.insert(
            id,
            FunctionRecord {
                qmd_gpu_va: qmd_va,
                spirv_words: Some(spirv_words),
            },
        );
        Ok(encode_func(id))
    }) {
        Ok(handle) => {
            // SAFETY: Caller provided a non-null writable `pfunc` pointer.
            unsafe {
                ptr::write(pfunc, handle);
            }
            CUresult::CUDA_SUCCESS
        }
        Err(e) => e,
    }
}

/// `cuLaunchKernel(...)` — validate SM 86 launch geometry and submit an `AMPERE_COMPUTE_B`
/// (`0xC7C0`) kernel dispatch onto `hStream`'s zero-syscall `UserdRing`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn sex_cuLaunchKernel(
    f: CUfunction,
    grid_dim_x: u32,
    grid_dim_y: u32,
    grid_dim_z: u32,
    block_dim_x: u32,
    block_dim_y: u32,
    block_dim_z: u32,
    shared_mem_bytes: u32,
    h_stream: CUstream,
    _kernel_params: *mut *mut c_void,
    _extra: *mut *mut c_void,
) -> CUresult {
    let func_id = match decode_func(f) {
        Ok(id) => id,
        Err(e) => return e,
    };
    match with_initialized_state(|st| {
        let stream = st.resolve_stream(h_stream)?;
        let qmd_gpu_va = st
            .functions
            .get(&func_id)
            .ok_or(CUresult::CUDA_ERROR_INVALID_HANDLE)?
            .qmd_gpu_va;
        let mut config = KernelLaunchConfig::new(
            qmd_gpu_va,
            Dim3::new(grid_dim_x, grid_dim_y, grid_dim_z),
            Dim3::new(block_dim_x, block_dim_y, block_dim_z),
            shared_mem_bytes,
        );
        if (shared_mem_bytes as u64) > GA104_MAX_SHARED_MEM_PER_BLOCK {
            config.optin_shared_mem = true;
        }
        st.driver
            .cu_launch_kernel(stream, &config, &mut st.doorbell)
            .map_err(CUresult::from)?;
        Ok(())
    }) {
        Ok(()) => CUresult::CUDA_SUCCESS,
        Err(e) => e,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn libcuda_c_abi_handles_null_pointers_and_uninitialized_state() {
        libcuda_reset_runtime();
        unsafe {
            let mut dev: CUdevice = -1;
            assert_eq!(
                sex_cuDeviceGet(&mut dev, 0),
                CUresult::CUDA_ERROR_NOT_INITIALIZED
            );
            assert_eq!(sex_cuInit(1), CUresult::CUDA_ERROR_INVALID_VALUE);
            assert_eq!(sex_cuDeviceGet(ptr::null_mut(), 0), CUresult::CUDA_ERROR_INVALID_VALUE);
            assert_eq!(sex_cuDeviceGetCount(ptr::null_mut()), CUresult::CUDA_ERROR_INVALID_VALUE);
            assert_eq!(
                sex_cuCtxCreate_v2(ptr::null_mut(), 0, 0),
                CUresult::CUDA_ERROR_INVALID_VALUE
            );
            assert_eq!(
                sex_cuMemAlloc_v2(ptr::null_mut(), 4096),
                CUresult::CUDA_ERROR_INVALID_VALUE
            );
            assert_eq!(
                sex_cuStreamCreate(ptr::null_mut(), 0),
                CUresult::CUDA_ERROR_INVALID_VALUE
            );
        }
    }
}
