// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Satin V4/V5 Vulkan 1.2 / 1.3 C-ABI compute ICD (`vk*` entry points).
//!
//! Streamlined compute, buffer, descriptor, pipeline, fence, timeline-semaphore,
//! copy/dispatch, and timestamp query surface wired to [`crate::v3_adapter::V3Backend`]
//! (`sex_pdx::nvidia_gpu::v3` on hardware or [`crate::v3_adapter::SimV3Backend`]
//! on the simulated GA104) and [`crate::heap::MultiSlabAllocator`].

#![allow(non_snake_case, clippy::missing_safety_doc)]

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::ffi::{c_char, c_void, CStr};
use core::ptr;
use core::sync::atomic::{AtomicBool, Ordering};

use sex_bobbin::{compile, spirv, Kernel};

use crate::heap::{Kind, MultiSlabAllocator, SYSMEM_TOTAL_BYTES, VRAM_TOTAL_BYTES};
use crate::push::{self, Push};
use crate::qmd::{self, Launch};
use crate::root::Root;

#[derive(Clone)]
struct CompiledKernel {
    bytes: Vec<u8>,
    regs: u32,
    local_size: [u32; 3],
    shared_bytes: u32,
    barriers: u32,
}

impl From<Kernel> for CompiledKernel {
    fn from(k: Kernel) -> Self {
        Self {
            bytes: k.bytes,
            regs: k.regs,
            local_size: k.local_size,
            shared_bytes: k.shared_bytes,
            barriers: k.barriers,
        }
    }
}

fn record_compiled_dispatch(
    p: &mut Push,
    k: &CompiledKernel,
    root: &mut Root,
    program: u64,
    root_va: u64,
    qmd_va: u64,
    groups: [u32; 3],
) -> Result<(), VkResult> {
    root.set_groups(groups);
    let q = qmd::build(&Launch {
        program,
        regs: k.regs,
        local_size: k.local_size,
        groups,
        shared_bytes: k.shared_bytes,
        barriers: k.barriers,
        root: root_va,
        root_bytes: sex_bobbin::abi::ROOT_SIZE,
        release: None,
    })
    .map_err(|_| VK_ERROR_INITIALIZATION_FAILED)?;
    push::upload_inline(p, root_va, &root.0).map_err(|_| VK_ERROR_INITIALIZATION_FAILED)?;
    push::upload_inline(p, qmd_va, &q.0).map_err(|_| VK_ERROR_INITIALIZATION_FAILED)?;
    push::dispatch(p, qmd_va).map_err(|_| VK_ERROR_INITIALIZATION_FAILED)?;
    Ok(())
}
use crate::v3_adapter::{SimV3Backend, V3Backend};

#[cfg(all(feature = "pdx", target_arch = "x86_64"))]
use crate::v3_adapter::PdxV3Backend;

pub use crate::vk_types::*;

const MAX_BOUND_SETS: usize = 4;
const SLOTS_PER_SET: usize = 8;

/// Control whether `vkEnumeratePhysicalDevices` uses the simulated GA104 backend.
///
/// On host targets (`target_os != "hermit"`), simulation is used by default unless
/// disabled. On SexOS (`target_os = "hermit"`), Satin opens real `sexgpu-nv` (`PD 53`)
/// via `sex_pdx::nvidia_gpu::v3`, falling back to simulation only when requested via
/// [`satin_set_force_sim`].
static FORCE_SIM: AtomicBool = AtomicBool::new(cfg!(not(target_os = "hermit")));

#[no_mangle]
pub unsafe extern "C" fn satin_set_force_sim(enable: u32) {
    FORCE_SIM.store(enable != 0, Ordering::Release);
}

fn cstr_write(dst: &mut [c_char], src: &[u8]) {
    let n = src.len().min(dst.len().saturating_sub(1));
    for (i, &b) in src[..n].iter().enumerate() {
        dst[i] = b as c_char;
    }
    if !dst.is_empty() {
        dst[n] = 0;
    }
}

unsafe fn read_cstr(p: *const c_char) -> Option<String> {
    if p.is_null() {
        return None;
    }
    CStr::from_ptr(p).to_str().ok().map(String::from)
}

fn fnv1a64(words: &[u32], extra: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &w in words {
        for b in w.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    for &b in extra {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

// ============================================================================
// Internal handle objects (dispatchable handles begin with loader_magic)
// ============================================================================

#[repr(C)]
pub(crate) struct InstanceObj {
    loader_magic: usize,
    api_version: u32,
    physical_devices: Vec<*mut PhysicalDeviceObj>,
}

#[repr(C)]
pub(crate) struct PhysicalDeviceObj {
    loader_magic: usize,
    instance: *mut InstanceObj,
    simulated: bool,
    vram_bytes: u64,
    sysmem_bytes: u64,
    device_name: [u8; 256],
    vendor_id: u32,
    device_id: u32,
    timestamp_period: f32,
}

#[repr(C)]
pub(crate) struct DeviceObj {
    loader_magic: usize,
    phys: *mut PhysicalDeviceObj,
    backend: Box<dyn V3Backend>,
    allocator: MultiSlabAllocator,
    queues: Vec<*mut QueueObj>,
    next_handle: u64,
    buffers: BTreeMap<u64, BufferObj>,
    shaders: BTreeMap<u64, ShaderObj>,
    set_layouts: BTreeMap<u64, DescriptorSetLayoutObj>,
    desc_pools: BTreeMap<u64, DescriptorPoolObj>,
    desc_sets: BTreeMap<u64, DescriptorSetObj>,
    pipe_layouts: BTreeMap<u64, PipelineLayoutObj>,
    pipe_caches: BTreeMap<u64, PipelineCacheObj>,
    pipelines: BTreeMap<u64, PipelineObj>,
    cmd_pools: BTreeMap<u64, CommandPoolObj>,
    fences: BTreeMap<u64, FenceObj>,
    semaphores: BTreeMap<u64, SemaphoreObj>,
    query_pools: BTreeMap<u64, QueryPoolObj>,
    fill_kernel: Option<(CompiledKernel, u64)>,
    last_submitted_point: u64,
}

#[repr(C)]
pub(crate) struct QueueObj {
    loader_magic: usize,
    device: *mut DeviceObj,
}

#[repr(C)]
pub(crate) struct CommandBufferObj {
    loader_magic: usize,
    device: *mut DeviceObj,
    pool: u64,
    recording: bool,
    executable: bool,
    cmds: Vec<Cmd>,
}

struct BufferObj {
    size: u64,
    bound_memory: u64,
    bound_offset: u64,
    gpu_va: u64,
}

struct ShaderObj {
    words: Vec<u32>,
}

struct DescriptorSetLayoutObj;

struct DescriptorPoolObj {
    sets: Vec<u64>,
}

#[derive(Clone, Default)]
struct DescriptorSetObj {
    /// binding -> (gpu_va, range_bytes)
    buffers: BTreeMap<u32, (u64, u32)>,
}

struct PipelineLayoutObj;

#[derive(Clone, Default)]
struct PipelineCacheObj {
    entries: BTreeMap<u64, CompiledKernel>,
}

struct PipelineObj {
    kernel: CompiledKernel,
    program_va: u64,
    program_bytes: u64,
}

struct CommandPoolObj {
    cbs: Vec<*mut CommandBufferObj>,
}

struct FenceObj {
    signaled: bool,
}

struct SemaphoreObj {
    timeline: bool,
    value: u64,
    signaled: bool,
}

struct QueryPoolObj {
    results: Vec<u64>,
    ready: Vec<bool>,
}

#[derive(Clone)]
enum Cmd {
    BindPipeline(u64),
    BindDescriptorSets {
        first_set: u32,
        sets: Vec<u64>,
    },
    PushConstants {
        offset: u32,
        words: Vec<u32>,
    },
    Dispatch([u32; 3]),
    CopyBuffer {
        src: u64,
        dst: u64,
        regions: Vec<VkBufferCopy>,
    },
    FillBuffer {
        dst: u64,
        offset: u64,
        size: u64,
        data: u32,
    },
    PipelineBarrier,
    ResetQueryPool {
        pool: u64,
        first: u32,
        count: u32,
    },
    WriteTimestamp {
        pool: u64,
        query: u32,
    },
}

impl DeviceObj {
    fn alloc_id(&mut self) -> u64 {
        let id = self.next_handle;
        self.next_handle += 1;
        id
    }

    fn upload_kernel(&mut self, k: &CompiledKernel) -> Result<(u64, u64), VkResult> {
        let bytes = k.bytes.len().max(256) as u64;
        let prog_va = self
            .backend
            .internal_alloc(bytes, 256)
            .map_err(|_| VK_ERROR_OUT_OF_DEVICE_MEMORY)?;
        const MAX_CHUNKS_PER_BATCH: usize = 4;
        let mut pb_words = [0u32; MAX_CHUNKS_PER_BATCH * 1032 + 16];
        let mut words = [0u32; 1024];
        let mut chunks_iter = k.bytes.chunks(4096).enumerate().peekable();
        while chunks_iter.peek().is_some() {
            let mut p = Push::new(&mut pb_words);
            for _ in 0..MAX_CHUNKS_PER_BATCH {
                let Some((n, chunk)) = chunks_iter.next() else {
                    break;
                };
                let full_words = chunk.len() / 4;
                for (i, c) in chunk.chunks_exact(4).enumerate() {
                    words[i] = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
                let rem = chunk.len() % 4;
                let w = if rem > 0 {
                    let mut tail = [0u8; 4];
                    tail[..rem].copy_from_slice(&chunk[full_words * 4..]);
                    words[full_words] = u32::from_le_bytes(tail);
                    full_words + 1
                } else {
                    full_words
                };
                if w > 0
                    && push::upload_inline(&mut p, prog_va + (n * 4096) as u64, &words[..w]).is_err()
                {
                    self.backend.internal_free(prog_va, bytes);
                    return Err(VK_ERROR_INITIALIZATION_FAILED);
                }
            }
            let len = p.len();
            if len == 0 {
                continue;
            }
            let pt = match self.backend.submit_push_words(&pb_words[..len]) {
                Ok(pt) => pt,
                Err(_) => {
                    self.backend.internal_free(prog_va, bytes);
                    return Err(VK_ERROR_DEVICE_LOST);
                }
            };
            self.last_submitted_point = self.last_submitted_point.max(pt);
            if !matches!(self.backend.wait_point(pt, u64::MAX), Ok(true)) {
                self.backend.internal_free(prog_va, bytes);
                return Err(VK_ERROR_DEVICE_LOST);
            }
        }
        Ok((prog_va, bytes))
    }

    fn ensure_fill_kernel(&mut self) -> Result<(CompiledKernel, u64), VkResult> {
        if let Some((ref k, va)) = self.fill_kernel {
            return Ok((k.clone(), va));
        }
        let spv = build_fill_u32_spv();
        let k = CompiledKernel::from(compile(&spv).map_err(|_| VK_ERROR_INITIALIZATION_FAILED)?);
        let (va, _) = self.upload_kernel(&k)?;
        self.fill_kernel = Some((k.clone(), va));
        Ok((k, va))
    }
}

/// Builds a tiny SPIR-V compute kernel `dst[i] = val` (for `vkCmdFillBuffer`).
fn build_fill_u32_spv() -> Vec<u32> {
    use spirv::{builtin, deco, op, storage, string_words, Builder, EXEC_MODE_LOCAL_SIZE, EXEC_MODEL_GL_COMPUTE};
    let mut b = Builder::new();
    let main = b.id();
    let gid = b.id();
    b.head(op::CAPABILITY, &[1]);
    b.head(op::MEMORY_MODEL, &[0, 1]);
    let mut ep = vec![EXEC_MODEL_GL_COMPUTE, main];
    ep.extend(string_words("main"));
    ep.push(gid);
    b.head(op::ENTRY_POINT, &ep);
    b.head(op::EXECUTION_MODE, &[main, EXEC_MODE_LOCAL_SIZE, 64, 1, 1]);
    b.deco(op::DECORATE, &[gid, deco::BUILT_IN, builtin::GLOBAL_INVOCATION_ID]);

    let void = b.ty(op::TYPE_VOID, &[]);
    let fnty = b.ty(op::TYPE_FUNCTION, &[void]);
    let uint = b.ty(op::TYPE_INT, &[32, 0]);
    let boolean = b.ty(op::TYPE_BOOL, &[]);
    let v3 = b.ty(op::TYPE_VECTOR, &[uint, 3]);
    let ptr_in_v3 = b.ty(op::TYPE_POINTER, &[storage::INPUT, v3]);
    let ptr_in_u = b.ty(op::TYPE_POINTER, &[storage::INPUT, uint]);
    b.global(op::VARIABLE, &[ptr_in_v3, gid, storage::INPUT]);

    let rta = b.ty(op::TYPE_RUNTIME_ARRAY, &[uint]);
    b.deco(op::DECORATE, &[rta, deco::ARRAY_STRIDE, 4]);
    let st_buf = b.ty(op::TYPE_STRUCT, &[rta]);
    b.deco(op::DECORATE, &[st_buf, deco::BLOCK]);
    b.deco(op::MEMBER_DECORATE, &[st_buf, 0, deco::OFFSET, 0]);
    let ptr_sb_st = b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, st_buf]);
    let ptr_sb_u = b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, uint]);
    let buf_var = b.id();
    b.global(op::VARIABLE, &[ptr_sb_st, buf_var, storage::STORAGE_BUFFER]);
    b.deco(op::DECORATE, &[buf_var, deco::DESCRIPTOR_SET, 0]);
    b.deco(op::DECORATE, &[buf_var, deco::BINDING, 0]);

    let st_pc = b.ty(op::TYPE_STRUCT, &[uint, uint, uint]);
    b.deco(op::DECORATE, &[st_pc, deco::BLOCK]);
    b.deco(op::MEMBER_DECORATE, &[st_pc, 0, deco::OFFSET, 0]);
    b.deco(op::MEMBER_DECORATE, &[st_pc, 1, deco::OFFSET, 4]);
    b.deco(op::MEMBER_DECORATE, &[st_pc, 2, deco::OFFSET, 8]);
    let ptr_pc_st = b.ty(op::TYPE_POINTER, &[storage::PUSH_CONSTANT, st_pc]);
    let ptr_pc_u = b.ty(op::TYPE_POINTER, &[storage::PUSH_CONSTANT, uint]);
    let pc = b.id();
    b.global(op::VARIABLE, &[ptr_pc_st, pc, storage::PUSH_CONSTANT]);

    let c0 = b.constant(uint, 0);
    let c1 = b.constant(uint, 1);
    let c2 = b.constant(uint, 2);

    b.code(op::FUNCTION, &[void, main, 0, fnty]);
    let entry = b.id();
    b.code(op::LABEL, &[entry]);

    let pg = b.val(op::ACCESS_CHAIN, ptr_in_u, &[gid, c0]);
    let i = b.val(op::LOAD, uint, &[pg]);
    let pn = b.val(op::ACCESS_CHAIN, ptr_pc_u, &[pc, c0]);
    let n = b.val(op::LOAD, uint, &[pn]);
    let oob = b.val(op::U_GREATER_THAN_EQUAL, boolean, &[i, n]);
    let l_ret = b.id();
    let l_body = b.id();
    b.code(op::SELECTION_MERGE, &[l_body, 0]);
    b.code(op::BRANCH_CONDITIONAL, &[oob, l_ret, l_body]);
    b.code(op::LABEL, &[l_ret]);
    b.code(op::RETURN, &[]);
    b.code(op::LABEL, &[l_body]);

    let p_off = b.val(op::ACCESS_CHAIN, ptr_pc_u, &[pc, c1]);
    let word_off = b.val(op::LOAD, uint, &[p_off]);
    let p_val = b.val(op::ACCESS_CHAIN, ptr_pc_u, &[pc, c2]);
    let val = b.val(op::LOAD, uint, &[p_val]);
    let idx = b.val(op::I_ADD, uint, &[word_off, i]);
    let dst_p = b.val(op::ACCESS_CHAIN, ptr_sb_u, &[buf_var, c0, idx]);
    b.code(op::STORE, &[dst_p, val]);
    b.code(op::RETURN, &[]);
    b.code(op::FUNCTION_END, &[]);
    b.finish()
}

/// Applies `VkSpecializationInfo` overrides to a SPIR-V module so Bobbin sees
/// plain `OpConstant` / `OpConstantTrue` / `OpConstantFalse`.
fn specialize_spirv(words: &[u32], spec: Option<&VkSpecializationInfo>) -> Vec<u32> {
    const OP_SPEC_CONST_TRUE: u16 = 48;
    const OP_SPEC_CONST_FALSE: u16 = 49;
    const OP_SPEC_CONST: u16 = 50;
    const DECO_SPEC_ID: u32 = 1;

    let mut out = words.to_vec();
    if out.len() < 5 {
        return out;
    }

    let mut spec_ids: BTreeMap<u32, u32> = BTreeMap::new();
    let mut pc = 5usize;
    while pc < out.len() {
        let len = (out[pc] >> 16) as usize;
        let op = (out[pc] & 0xffff) as u16;
        if len == 0 || pc + len > out.len() {
            break;
        }
        if op == spirv::op::DECORATE && len >= 4 && out[pc + 2] == DECO_SPEC_ID {
            spec_ids.insert(out[pc + 1], out[pc + 3]);
        }
        pc += len;
    }

    let mut overrides: BTreeMap<u32, Vec<u8>> = BTreeMap::new();
    if let Some(s) = spec {
        if s.mapEntryCount > 0 && !s.pMapEntries.is_null() && !s.pData.is_null() {
            let entries = unsafe { core::slice::from_raw_parts(s.pMapEntries, s.mapEntryCount as usize) };
            let data = unsafe { core::slice::from_raw_parts(s.pData as *const u8, s.dataSize) };
            for e in entries {
                let start = e.offset as usize;
                let end = start.saturating_add(e.size);
                if end <= data.len() {
                    overrides.insert(e.constantID, data[start..end].to_vec());
                }
            }
        }
    }

    pc = 5;
    while pc < out.len() {
        let len = (out[pc] >> 16) as usize;
        let op = (out[pc] & 0xffff) as u16;
        if len == 0 || pc + len > out.len() {
            break;
        }
        match op {
            OP_SPEC_CONST if len >= 4 => {
                let res_id = out[pc + 2];
                out[pc] = ((len as u32) << 16) | u32::from(spirv::op::CONSTANT);
                if let Some(bytes) = spec_ids.get(&res_id).and_then(|cid| overrides.get(cid)) {
                    for (w_idx, chunk) in bytes.chunks(4).enumerate() {
                        if pc + 3 + w_idx < pc + len {
                            let mut buf = [0u8; 4];
                            buf[..chunk.len()].copy_from_slice(chunk);
                            out[pc + 3 + w_idx] = u32::from_le_bytes(buf);
                        }
                    }
                }
            }
            OP_SPEC_CONST_TRUE | OP_SPEC_CONST_FALSE if len >= 3 => {
                let res_id = out[pc + 2];
                let mut val = op == OP_SPEC_CONST_TRUE;
                if let Some(bytes) = spec_ids.get(&res_id).and_then(|cid| overrides.get(cid)) {
                    let mut buf = [0u8; 4];
                    let take = bytes.len().min(4);
                    buf[..take].copy_from_slice(&bytes[..take]);
                    val = u32::from_le_bytes(buf) != 0;
                }
                let new_op = if val { spirv::op::CONSTANT_TRUE } else { spirv::op::CONSTANT_FALSE };
                out[pc] = ((len as u32) << 16) | u32::from(new_op);
            }
            _ => {}
        }
        pc += len;
    }
    out
}

// ============================================================================
// Extension & feature tables
// ============================================================================

const DEVICE_EXTENSIONS: &[(&[u8], u32)] = &[
    (b"VK_KHR_storage_buffer_storage_class", 1),
    (b"VK_KHR_16bit_storage", 1),
    (b"VK_KHR_8bit_storage", 1),
    (b"VK_KHR_shader_float16_int8", 1),
    (b"VK_KHR_buffer_device_address", 1),
    (b"VK_KHR_timeline_semaphore", 2),
    (b"VK_KHR_synchronization2", 1),
    (b"VK_KHR_maintenance4", 2),
    (b"VK_KHR_cooperative_matrix", 2),
    (b"VK_KHR_shader_integer_dot_product", 1),
    (b"VK_KHR_workgroup_memory_explicit_layout", 1),
    (b"VK_EXT_memory_budget", 1),
    (b"VK_EXT_scalar_block_layout", 1),
    (b"VK_EXT_subgroup_size_control", 2),
];

const INSTANCE_EXTENSIONS: &[(&[u8], u32)] = &[
    (b"VK_KHR_get_physical_device_properties2", 2),
    (b"VK_KHR_external_memory_capabilities", 1),
    (b"VK_KHR_external_semaphore_capabilities", 1),
];

// ============================================================================
// C-ABI Entry Points
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn vkEnumerateInstanceVersion(pApiVersion: *mut u32) -> VkResult {
    if pApiVersion.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    *pApiVersion = VK_API_VERSION_1_3;
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vkEnumerateInstanceExtensionProperties(
    pLayerName: *const c_char,
    pPropertyCount: *mut u32,
    pProperties: *mut VkExtensionProperties,
) -> VkResult {
    if !pLayerName.is_null() {
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    if pPropertyCount.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let total = INSTANCE_EXTENSIONS.len() as u32;
    if pProperties.is_null() {
        *pPropertyCount = total;
        return VK_SUCCESS;
    }
    let cap = *pPropertyCount;
    let count = cap.min(total);
    for i in 0..count as usize {
        let (name, ver) = INSTANCE_EXTENSIONS[i];
        let mut ext = VkExtensionProperties {
            extensionName: [0; VK_MAX_EXTENSION_NAME_SIZE],
            specVersion: ver,
        };
        cstr_write(&mut ext.extensionName, name);
        *pProperties.add(i) = ext;
    }
    *pPropertyCount = count;
    if count < total { VK_INCOMPLETE } else { VK_SUCCESS }
}

#[no_mangle]
pub unsafe extern "C" fn vkEnumerateInstanceLayerProperties(
    pPropertyCount: *mut u32,
    _pProperties: *mut VkLayerProperties,
) -> VkResult {
    if !pPropertyCount.is_null() {
        *pPropertyCount = 0;
    }
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vkCreateInstance(
    pCreateInfo: *const VkInstanceCreateInfo,
    _pAllocator: *const VkAllocationCallbacks,
    pInstance: *mut VkInstance,
) -> VkResult {
    if pInstance.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let mut api_version = VK_API_VERSION_1_3;
    if !pCreateInfo.is_null() && !(*pCreateInfo).pApplicationInfo.is_null() {
        let app = &*(*pCreateInfo).pApplicationInfo;
        if app.apiVersion != 0 {
            api_version = app.apiVersion;
        }
    }
    let inst = Box::new(InstanceObj {
        loader_magic: VK_ICD_LOADER_MAGIC,
        api_version,
        physical_devices: Vec::new(),
    });
    *pInstance = Box::into_raw(inst) as VkInstance;
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vkDestroyInstance(
    instance: VkInstance,
    _pAllocator: *const VkAllocationCallbacks,
) {
    if instance.is_null() {
        return;
    }
    let mut inst = Box::from_raw(instance as *mut InstanceObj);
    for pd in inst.physical_devices.drain(..) {
        drop(Box::from_raw(pd));
    }
}

fn probe_facts() -> Option<(crate::v3_adapter::DeviceFacts, bool)> {
    if FORCE_SIM.load(Ordering::Acquire) {
        return Some((crate::v3_adapter::DeviceFacts::rtx_3070_laptop(true), true));
    }
    #[cfg(all(feature = "pdx", target_arch = "x86_64"))]
    {
        if let Some(f) = PdxV3Backend::probe_facts() {
            return Some((f, false));
        }
    }
    None
}

#[no_mangle]
pub unsafe extern "C" fn vkEnumeratePhysicalDevices(
    instance: VkInstance,
    pPhysicalDeviceCount: *mut u32,
    pPhysicalDevices: *mut VkPhysicalDevice,
) -> VkResult {
    if instance.is_null() || pPhysicalDeviceCount.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let inst = &mut *(instance as *mut InstanceObj);
    if inst.physical_devices.is_empty() {
        if let Some((facts, simulated)) = probe_facts() {
            let pd = Box::new(PhysicalDeviceObj {
                loader_magic: VK_ICD_LOADER_MAGIC,
                instance: inst as *mut InstanceObj,
                simulated,
                vram_bytes: facts.vram_bytes,
                sysmem_bytes: facts.sysmem_bytes,
                device_name: facts.device_name,
                vendor_id: facts.vendor_id,
                device_id: facts.device_id,
                timestamp_period: facts.timestamp_period_ns,
            });
            inst.physical_devices.push(Box::into_raw(pd));
        }
    }
    let total = inst.physical_devices.len() as u32;
    if pPhysicalDevices.is_null() {
        *pPhysicalDeviceCount = total;
        return VK_SUCCESS;
    }
    let cap = *pPhysicalDeviceCount;
    let count = cap.min(total);
    for i in 0..count as usize {
        *pPhysicalDevices.add(i) = inst.physical_devices[i] as VkPhysicalDevice;
    }
    *pPhysicalDeviceCount = count;
    if count < total { VK_INCOMPLETE } else { VK_SUCCESS }
}

fn default_limits(pd: &PhysicalDeviceObj) -> VkPhysicalDeviceLimits {
    VkPhysicalDeviceLimits {
        maxImageDimension1D: 32768,
        maxImageDimension2D: 32768,
        maxImageDimension3D: 16384,
        maxImageDimensionCube: 32768,
        maxImageArrayLayers: 2048,
        maxTexelBufferElements: 128 * 1024 * 1024,
        maxUniformBufferRange: 65536,
        maxStorageBufferRange: u32::MAX,
        maxPushConstantsSize: sex_bobbin::abi::PUSH_MAX,
        maxMemoryAllocationCount: 4096,
        maxSamplerAllocationCount: 4000,
        bufferImageGranularity: 1024,
        sparseAddressSpaceSize: 1u64 << 38,
        maxBoundDescriptorSets: MAX_BOUND_SETS as u32,
        maxPerStageDescriptorSamplers: 1024,
        maxPerStageDescriptorUniformBuffers: 32,
        maxPerStageDescriptorStorageBuffers: sex_bobbin::abi::MAX_BINDINGS,
        maxPerStageDescriptorSampledImages: 1024,
        maxPerStageDescriptorStorageImages: 1024,
        maxPerStageDescriptorInputAttachments: 32,
        maxPerStageResources: 4096,
        maxDescriptorSetSamplers: 1024,
        maxDescriptorSetUniformBuffers: 32,
        maxDescriptorSetUniformBuffersDynamic: 16,
        maxDescriptorSetStorageBuffers: sex_bobbin::abi::MAX_BINDINGS,
        maxDescriptorSetStorageBuffersDynamic: 16,
        maxDescriptorSetSampledImages: 1024,
        maxDescriptorSetStorageImages: 1024,
        maxDescriptorSetInputAttachments: 32,
        maxComputeSharedMemorySize: crate::qmd::MAX_SHARED,
        maxComputeWorkGroupCount: [65535, 65535, 65535],
        maxComputeWorkGroupInvocations: 1024,
        maxComputeWorkGroupSize: [1024, 1024, 64],
        minMemoryMapAlignment: 4096,
        minTexelBufferOffsetAlignment: 16,
        minUniformBufferOffsetAlignment: 16,
        minStorageBufferOffsetAlignment: 16,
        timestampComputeAndGraphics: VK_TRUE,
        timestampPeriod: pd.timestamp_period,
        optimalBufferCopyOffsetAlignment: 16,
        optimalBufferCopyRowPitchAlignment: 16,
        nonCoherentAtomSize: 64,
        ..Default::default()
    }
}

#[no_mangle]
pub unsafe extern "C" fn vkGetPhysicalDeviceProperties(
    physicalDevice: VkPhysicalDevice,
    pProperties: *mut VkPhysicalDeviceProperties,
) {
    if physicalDevice.is_null() || pProperties.is_null() {
        return;
    }
    let pd = &*(physicalDevice as *const PhysicalDeviceObj);
    let mut name = [0 as c_char; VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
    for (i, &b) in pd.device_name.iter().enumerate() {
        name[i] = b as c_char;
    }
    *pProperties = VkPhysicalDeviceProperties {
        apiVersion: VK_API_VERSION_1_3,
        driverVersion: vk_make_api_version(0, 0, 5, 0),
        vendorID: pd.vendor_id,
        deviceID: pd.device_id,
        deviceType: VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
        deviceName: name,
        pipelineCacheUUID: *b"SATIN-GA104-V500",
        limits: default_limits(pd),
        sparseProperties: VkPhysicalDeviceSparseProperties::default(),
    };
}

#[no_mangle]
pub unsafe extern "C" fn vkGetPhysicalDeviceProperties2(
    physicalDevice: VkPhysicalDevice,
    pProperties: *mut VkPhysicalDeviceProperties2,
) {
    if physicalDevice.is_null() || pProperties.is_null() {
        return;
    }
    let pd = &*(physicalDevice as *const PhysicalDeviceObj);
    vkGetPhysicalDeviceProperties(physicalDevice, &mut (*pProperties).properties);

    let mut cur = (*pProperties).pNext as *mut VkBaseOutStructure;
    while !cur.is_null() {
        let stype = (*cur).sType;
        match stype {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES => {
                let p = &mut *(cur as *mut VkPhysicalDeviceVulkan11Properties);
                p.deviceUUID = *b"SATIN-RTX3070-01";
                p.driverUUID = *b"SEXOS-SATIN-V500";
                p.deviceNodeMask = 1;
                p.subgroupSize = 32;
                p.subgroupSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT;
                p.subgroupSupportedOperations = VK_SUBGROUP_FEATURE_BASIC_BIT
                    | VK_SUBGROUP_FEATURE_VOTE_BIT
                    | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT
                    | VK_SUBGROUP_FEATURE_BALLOT_BIT
                    | VK_SUBGROUP_FEATURE_SHUFFLE_BIT
                    | VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT
                    | VK_SUBGROUP_FEATURE_CLUSTERED_BIT
                    | VK_SUBGROUP_FEATURE_QUAD_BIT;
                p.subgroupQuadOperationsInAllStages = VK_TRUE;
                p.maxPerSetDescriptors = 32;
                p.maxMemoryAllocationSize = pd.vram_bytes;
            }
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES => {
                let p = &mut *(cur as *mut VkPhysicalDeviceVulkan12Properties);
                p.driverID = 25; // VK_DRIVER_ID_MESA_NVK
                cstr_write(&mut p.driverName, b"satin");
                cstr_write(&mut p.driverInfo, b"SexOS Satin V5 (GA104 + Bobbin)");
                p.conformanceVersion = VkConformanceVersion {
                    major: 1,
                    minor: 3,
                    subminor: 0,
                    patch: 0,
                };
                p.shaderSignedZeroInfNanPreserveFloat32 = VK_TRUE;
                p.shaderRoundingModeRTEFloat32 = VK_TRUE;
                p.maxTimelineSemaphoreValueDifference = u64::MAX / 2;
            }
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES => {
                let p = &mut *(cur as *mut VkPhysicalDeviceVulkan13Properties);
                p.minSubgroupSize = 32;
                p.maxSubgroupSize = 32;
                p.maxComputeWorkgroupSubgroups = 32;
                p.requiredSubgroupSizeStages = VK_SHADER_STAGE_COMPUTE_BIT;
                p.integerDotProduct8BitUnsignedAccelerated = VK_TRUE;
                p.integerDotProduct8BitSignedAccelerated = VK_TRUE;
                p.integerDotProduct8BitMixedSignednessAccelerated = VK_TRUE;
                p.integerDotProduct4x8BitPackedUnsignedAccelerated = VK_TRUE;
                p.integerDotProduct4x8BitPackedSignedAccelerated = VK_TRUE;
                p.integerDotProduct4x8BitPackedMixedSignednessAccelerated = VK_TRUE;
                p.maxBufferSize = pd.vram_bytes;
            }
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES => {
                let p = &mut *(cur as *mut VkPhysicalDeviceSubgroupProperties);
                p.subgroupSize = 32;
                p.supportedStages = VK_SHADER_STAGE_COMPUTE_BIT;
                p.supportedOperations = VK_SUBGROUP_FEATURE_BASIC_BIT
                    | VK_SUBGROUP_FEATURE_VOTE_BIT
                    | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT
                    | VK_SUBGROUP_FEATURE_BALLOT_BIT
                    | VK_SUBGROUP_FEATURE_SHUFFLE_BIT
                    | VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT
                    | VK_SUBGROUP_FEATURE_CLUSTERED_BIT
                    | VK_SUBGROUP_FEATURE_QUAD_BIT;
                p.quadOperationsInAllStages = VK_TRUE;
            }
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES => {
                let p = &mut *(cur as *mut VkPhysicalDeviceSubgroupSizeControlProperties);
                p.minSubgroupSize = 32;
                p.maxSubgroupSize = 32;
                p.maxComputeWorkgroupSubgroups = 32;
                p.requiredSubgroupSizeStages = VK_SHADER_STAGE_COMPUTE_BIT;
            }
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES => {
                let p = &mut *(cur as *mut VkPhysicalDeviceMaintenance4Properties);
                p.maxBufferSize = pd.vram_bytes;
            }
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR => {
                let p = &mut *(cur as *mut VkPhysicalDeviceCooperativeMatrixPropertiesKHR);
                p.cooperativeMatrixSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT;
            }
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES => {
                let p = &mut *(cur as *mut VkPhysicalDeviceDriverProperties);
                p.driverID = 25;
                cstr_write(&mut p.driverName, b"satin");
                cstr_write(&mut p.driverInfo, b"SexOS Satin V5 (GA104 + Bobbin)");
                p.conformanceVersion = VkConformanceVersion {
                    major: 1,
                    minor: 3,
                    subminor: 0,
                    patch: 0,
                };
            }
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES => {
                let p = &mut *(cur as *mut VkPhysicalDeviceIDProperties);
                p.deviceUUID = *b"SATIN-RTX3070-01";
                p.driverUUID = *b"SEXOS-SATIN-V500";
                p.deviceNodeMask = 1;
            }
            _ => {}
        }
        cur = (*cur).pNext;
    }
}

#[no_mangle]
pub unsafe extern "C" fn vkGetPhysicalDeviceFeatures(
    _physicalDevice: VkPhysicalDevice,
    pFeatures: *mut VkPhysicalDeviceFeatures,
) {
    if pFeatures.is_null() {
        return;
    }
    *pFeatures = VkPhysicalDeviceFeatures {
        robustBufferAccess: VK_TRUE,
        shaderInt16: VK_TRUE,
        shaderInt64: VK_TRUE,
        shaderFloat64: VK_FALSE,
        ..Default::default()
    };
}

#[no_mangle]
pub unsafe extern "C" fn vkGetPhysicalDeviceFeatures2(
    physicalDevice: VkPhysicalDevice,
    pFeatures: *mut VkPhysicalDeviceFeatures2,
) {
    if pFeatures.is_null() {
        return;
    }
    vkGetPhysicalDeviceFeatures(physicalDevice, &mut (*pFeatures).features);
    let mut cur = (*pFeatures).pNext as *mut VkBaseOutStructure;
    while !cur.is_null() {
        match (*cur).sType {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES => {
                let f = &mut *(cur as *mut VkPhysicalDeviceVulkan11Features);
                f.storageBuffer16BitAccess = VK_TRUE;
                f.uniformAndStorageBuffer16BitAccess = VK_TRUE;
                f.storagePushConstant16 = VK_TRUE;
                f.variablePointersStorageBuffer = VK_TRUE;
                f.variablePointers = VK_TRUE;
            }
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES => {
                let f = &mut *(cur as *mut VkPhysicalDeviceVulkan12Features);
                f.storageBuffer8BitAccess = VK_TRUE;
                f.uniformAndStorageBuffer8BitAccess = VK_TRUE;
                f.storagePushConstant8 = VK_TRUE;
                f.shaderFloat16 = VK_TRUE;
                f.shaderInt8 = VK_TRUE;
                f.scalarBlockLayout = VK_TRUE;
                f.uniformBufferStandardLayout = VK_TRUE;
                f.shaderSubgroupExtendedTypes = VK_TRUE;
                f.hostQueryReset = VK_TRUE;
                f.timelineSemaphore = VK_TRUE;
                f.bufferDeviceAddress = VK_TRUE;
                f.vulkanMemoryModel = VK_TRUE;
                f.vulkanMemoryModelDeviceScope = VK_TRUE;
                f.subgroupBroadcastDynamicId = VK_TRUE;
            }
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES => {
                let f = &mut *(cur as *mut VkPhysicalDeviceVulkan13Features);
                f.pipelineCreationCacheControl = VK_TRUE;
                f.subgroupSizeControl = VK_TRUE;
                f.computeFullSubgroups = VK_TRUE;
                f.synchronization2 = VK_TRUE;
                f.shaderIntegerDotProduct = VK_TRUE;
                f.maintenance4 = VK_TRUE;
            }
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES => {
                let f = &mut *(cur as *mut VkPhysicalDevice16BitStorageFeatures);
                f.storageBuffer16BitAccess = VK_TRUE;
                f.uniformAndStorageBuffer16BitAccess = VK_TRUE;
                f.storagePushConstant16 = VK_TRUE;
            }
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES => {
                let f = &mut *(cur as *mut VkPhysicalDevice8BitStorageFeatures);
                f.storageBuffer8BitAccess = VK_TRUE;
                f.uniformAndStorageBuffer8BitAccess = VK_TRUE;
                f.storagePushConstant8 = VK_TRUE;
            }
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES => {
                let f = &mut *(cur as *mut VkPhysicalDeviceShaderFloat16Int8Features);
                f.shaderFloat16 = VK_TRUE;
                f.shaderInt8 = VK_TRUE;
            }
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES => {
                let f = &mut *(cur as *mut VkPhysicalDeviceBufferDeviceAddressFeatures);
                f.bufferDeviceAddress = VK_TRUE;
            }
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES => {
                let f = &mut *(cur as *mut VkPhysicalDeviceTimelineSemaphoreFeatures);
                f.timelineSemaphore = VK_TRUE;
            }
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES => {
                let f = &mut *(cur as *mut VkPhysicalDeviceSynchronization2Features);
                f.synchronization2 = VK_TRUE;
            }
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES => {
                let f = &mut *(cur as *mut VkPhysicalDeviceSubgroupSizeControlFeatures);
                f.subgroupSizeControl = VK_TRUE;
                f.computeFullSubgroups = VK_TRUE;
            }
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES => {
                let f = &mut *(cur as *mut VkPhysicalDeviceShaderIntegerDotProductFeatures);
                f.shaderIntegerDotProduct = VK_TRUE;
            }
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES => {
                let f = &mut *(cur as *mut VkPhysicalDeviceMaintenance4Features);
                f.maintenance4 = VK_TRUE;
            }
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR => {
                let f = &mut *(cur as *mut VkPhysicalDeviceCooperativeMatrixFeaturesKHR);
                f.cooperativeMatrix = VK_TRUE;
            }
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES => {
                let f = &mut *(cur as *mut VkPhysicalDeviceScalarBlockLayoutFeatures);
                f.scalarBlockLayout = VK_TRUE;
            }
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR => {
                let f = &mut *(cur as *mut VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR);
                f.workgroupMemoryExplicitLayout = VK_TRUE;
                f.workgroupMemoryExplicitLayoutScalarBlockLayout = VK_TRUE;
                f.workgroupMemoryExplicitLayout8BitAccess = VK_TRUE;
                f.workgroupMemoryExplicitLayout16BitAccess = VK_TRUE;
            }
            _ => {}
        }
        cur = (*cur).pNext;
    }
}

#[no_mangle]
pub unsafe extern "C" fn vkGetPhysicalDeviceMemoryProperties(
    physicalDevice: VkPhysicalDevice,
    pMemoryProperties: *mut VkPhysicalDeviceMemoryProperties,
) {
    if physicalDevice.is_null() || pMemoryProperties.is_null() {
        return;
    }
    let pd = &*(physicalDevice as *const PhysicalDeviceObj);
    let mut mp = VkPhysicalDeviceMemoryProperties::default();
    mp.memoryHeapCount = 2;
    mp.memoryHeaps[0] = VkMemoryHeap {
        size: pd.vram_bytes,
        flags: VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
    };
    mp.memoryHeaps[1] = VkMemoryHeap {
        size: pd.sysmem_bytes,
        flags: 0,
    };
    // Type 0: VRAM (device local, unmapped on NVK v3)
    // Type 1: Sysmem (host visible + coherent + cached, IOMMU pinned)
    mp.memoryTypeCount = 2;
    mp.memoryTypes[0] = VkMemoryType {
        propertyFlags: Kind::Vram.vk_flags(),
        heapIndex: 0,
    };
    mp.memoryTypes[1] = VkMemoryType {
        propertyFlags: Kind::Sysmem.vk_flags(),
        heapIndex: 1,
    };
    *pMemoryProperties = mp;
}

#[no_mangle]
pub unsafe extern "C" fn vkGetPhysicalDeviceMemoryProperties2(
    physicalDevice: VkPhysicalDevice,
    pMemoryProperties: *mut VkPhysicalDeviceMemoryProperties2,
) {
    if physicalDevice.is_null() || pMemoryProperties.is_null() {
        return;
    }
    let pd = &*(physicalDevice as *const PhysicalDeviceObj);
    vkGetPhysicalDeviceMemoryProperties(physicalDevice, &mut (*pMemoryProperties).memoryProperties);
    let mut cur = (*pMemoryProperties).pNext as *mut VkBaseOutStructure;
    while !cur.is_null() {
        if (*cur).sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT {
            let b = &mut *(cur as *mut VkPhysicalDeviceMemoryBudgetPropertiesEXT);
            b.heapBudget = [0; VK_MAX_MEMORY_HEAPS];
            b.heapUsage = [0; VK_MAX_MEMORY_HEAPS];
            b.heapBudget[0] = pd.vram_bytes;
            b.heapBudget[1] = pd.sysmem_bytes;
        }
        cur = (*cur).pNext;
    }
}

#[no_mangle]
pub unsafe extern "C" fn vkGetPhysicalDeviceQueueFamilyProperties(
    _physicalDevice: VkPhysicalDevice,
    pQueueFamilyPropertyCount: *mut u32,
    pQueueFamilyProperties: *mut VkQueueFamilyProperties,
) {
    if pQueueFamilyPropertyCount.is_null() {
        return;
    }
    if pQueueFamilyProperties.is_null() {
        *pQueueFamilyPropertyCount = 1;
        return;
    }
    if *pQueueFamilyPropertyCount >= 1 {
        *pQueueFamilyProperties = VkQueueFamilyProperties {
            queueFlags: VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT,
            queueCount: 1,
            timestampValidBits: 64,
            minImageTransferGranularity: VkExtent3D {
                width: 1,
                height: 1,
                depth: 1,
            },
        };
        *pQueueFamilyPropertyCount = 1;
    }
}

#[no_mangle]
pub unsafe extern "C" fn vkGetPhysicalDeviceQueueFamilyProperties2(
    physicalDevice: VkPhysicalDevice,
    pQueueFamilyPropertyCount: *mut u32,
    pQueueFamilyProperties: *mut VkQueueFamilyProperties2,
) {
    if pQueueFamilyPropertyCount.is_null() {
        return;
    }
    if pQueueFamilyProperties.is_null() {
        *pQueueFamilyPropertyCount = 1;
        return;
    }
    if *pQueueFamilyPropertyCount >= 1 {
        let mut props = VkQueueFamilyProperties::default();
        let mut one = 1u32;
        vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &mut one, &mut props);
        (*pQueueFamilyProperties).queueFamilyProperties = props;
        *pQueueFamilyPropertyCount = 1;
    }
}

#[no_mangle]
pub unsafe extern "C" fn vkEnumerateDeviceExtensionProperties(
    _physicalDevice: VkPhysicalDevice,
    pLayerName: *const c_char,
    pPropertyCount: *mut u32,
    pProperties: *mut VkExtensionProperties,
) -> VkResult {
    if !pLayerName.is_null() {
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    if pPropertyCount.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let total = DEVICE_EXTENSIONS.len() as u32;
    if pProperties.is_null() {
        *pPropertyCount = total;
        return VK_SUCCESS;
    }
    let count = (*pPropertyCount).min(total);
    for i in 0..count as usize {
        let (name, ver) = DEVICE_EXTENSIONS[i];
        let mut ext = VkExtensionProperties {
            extensionName: [0; VK_MAX_EXTENSION_NAME_SIZE],
            specVersion: ver,
        };
        cstr_write(&mut ext.extensionName, name);
        *pProperties.add(i) = ext;
    }
    *pPropertyCount = count;
    if count < total { VK_INCOMPLETE } else { VK_SUCCESS }
}

#[no_mangle]
pub unsafe extern "C" fn vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(
    _physicalDevice: VkPhysicalDevice,
    pPropertyCount: *mut u32,
    pProperties: *mut VkCooperativeMatrixPropertiesKHR,
) -> VkResult {
    if pPropertyCount.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    // GA104 HMMA.16816 FP16->FP32 and FP16->FP16
    let modes = [
        (16, 8, 16, VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR),
        (16, 16, 16, VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR),
        (16, 8, 16, VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT16_KHR),
    ];
    let total = modes.len() as u32;
    if pProperties.is_null() {
        *pPropertyCount = total;
        return VK_SUCCESS;
    }
    let count = (*pPropertyCount).min(total);
    for i in 0..count as usize {
        let (m, n, k, ab, c) = modes[i];
        *pProperties.add(i) = VkCooperativeMatrixPropertiesKHR {
            sType: VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR,
            pNext: ptr::null_mut(),
            MSize: m,
            NSize: n,
            KSize: k,
            AType: ab,
            BType: ab,
            CType: c,
            ResultType: c,
            saturatingAccumulation: VK_FALSE,
            scope: VK_SCOPE_SUBGROUP_KHR,
        };
    }
    *pPropertyCount = count;
    if count < total { VK_INCOMPLETE } else { VK_SUCCESS }
}

#[no_mangle]
pub unsafe extern "C" fn vkCreateDevice(
    physicalDevice: VkPhysicalDevice,
    _pCreateInfo: *const VkDeviceCreateInfo,
    _pAllocator: *const VkAllocationCallbacks,
    pDevice: *mut VkDevice,
) -> VkResult {
    if physicalDevice.is_null() || pDevice.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let pd = &*(physicalDevice as *const PhysicalDeviceObj);
    let backend: Box<dyn V3Backend> = if pd.simulated {
        Box::new(SimV3Backend::new())
    } else {
        #[cfg(all(feature = "pdx", target_arch = "x86_64"))]
        {
            match PdxV3Backend::open() {
                Ok(b) => Box::new(b),
                Err(_) => return VK_ERROR_DEVICE_LOST,
            }
        }
        #[cfg(not(all(feature = "pdx", target_arch = "x86_64")))]
        {
            return VK_ERROR_INCOMPATIBLE_DRIVER;
        }
    };

    let mut dev = Box::new(DeviceObj {
        loader_magic: VK_ICD_LOADER_MAGIC,
        phys: physicalDevice as *mut PhysicalDeviceObj,
        backend,
        allocator: MultiSlabAllocator::new(VRAM_TOTAL_BYTES, SYSMEM_TOTAL_BYTES),
        queues: Vec::new(),
        next_handle: 1,
        buffers: BTreeMap::new(),
        shaders: BTreeMap::new(),
        set_layouts: BTreeMap::new(),
        desc_pools: BTreeMap::new(),
        desc_sets: BTreeMap::new(),
        pipe_layouts: BTreeMap::new(),
        pipe_caches: BTreeMap::new(),
        pipelines: BTreeMap::new(),
        cmd_pools: BTreeMap::new(),
        fences: BTreeMap::new(),
        semaphores: BTreeMap::new(),
        query_pools: BTreeMap::new(),
        fill_kernel: None,
        last_submitted_point: 0,
    });
    let dev_ptr: *mut DeviceObj = &mut *dev;
    let queue = Box::into_raw(Box::new(QueueObj {
        loader_magic: VK_ICD_LOADER_MAGIC,
        device: dev_ptr,
    }));
    dev.queues.push(queue);
    *pDevice = Box::into_raw(dev) as VkDevice;
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vkDestroyDevice(device: VkDevice, _pAllocator: *const VkAllocationCallbacks) {
    if device.is_null() {
        return;
    }
    let mut dev = Box::from_raw(device as *mut DeviceObj);
    for q in dev.queues.drain(..) {
        drop(Box::from_raw(q));
    }
    for (_, pool) in core::mem::take(&mut dev.cmd_pools) {
        for cb in pool.cbs {
            drop(Box::from_raw(cb));
        }
    }
    if let Some((k, va)) = dev.fill_kernel.take() {
        dev.backend.internal_free(va, k.bytes.len().max(256) as u64);
    }
    let allocator = &mut dev.allocator;
    let backend = &mut *dev.backend;
    allocator.release_all(backend);
}

#[no_mangle]
pub unsafe extern "C" fn vkDeviceWaitIdle(device: VkDevice) -> VkResult {
    if device.is_null() {
        return VK_ERROR_DEVICE_LOST;
    }
    let dev = &mut *(device as *mut DeviceObj);
    if dev.last_submitted_point == 0 {
        return VK_SUCCESS;
    }
    match dev.backend.wait_point(dev.last_submitted_point, u64::MAX) {
        Ok(true) => VK_SUCCESS,
        _ => VK_ERROR_DEVICE_LOST,
    }
}

#[no_mangle]
pub unsafe extern "C" fn vkGetDeviceQueue(
    device: VkDevice,
    _queueFamilyIndex: u32,
    queueIndex: u32,
    pQueue: *mut VkQueue,
) {
    if device.is_null() || pQueue.is_null() {
        return;
    }
    let dev = &*(device as *const DeviceObj);
    *pQueue = dev.queues.get(queueIndex as usize).copied().unwrap_or(ptr::null_mut()) as VkQueue;
}

#[no_mangle]
pub unsafe extern "C" fn vkGetDeviceQueue2(
    device: VkDevice,
    pQueueInfo: *const VkDeviceQueueInfo2,
    pQueue: *mut VkQueue,
) {
    if pQueueInfo.is_null() {
        return;
    }
    vkGetDeviceQueue(device, (*pQueueInfo).queueFamilyIndex, (*pQueueInfo).queueIndex, pQueue);
}

#[no_mangle]
pub unsafe extern "C" fn vkAllocateMemory(
    device: VkDevice,
    pAllocateInfo: *const VkMemoryAllocateInfo,
    _pAllocator: *const VkAllocationCallbacks,
    pMemory: *mut VkDeviceMemory,
) -> VkResult {
    if device.is_null() || pAllocateInfo.is_null() || pMemory.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let dev = &mut *(device as *mut DeviceObj);
    let info = &*pAllocateInfo;
    let kind = match info.memoryTypeIndex {
        0 => Kind::Vram,
        1 => Kind::Sysmem,
        _ => return VK_ERROR_INITIALIZATION_FAILED,
    };
    let mut bda = false;
    let mut cur = info.pNext as *const VkBaseInStructure;
    while !cur.is_null() {
        if (*cur).sType == VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO {
            let f = &*(cur as *const VkMemoryAllocateFlagsInfo);
            if (f.flags & VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT) != 0 {
                bda = true;
            }
        }
        cur = (*cur).pNext;
    }
    match dev.allocator.allocate(&mut *dev.backend, kind, info.allocationSize, 256, bda) {
        Ok(alloc) => {
            *pMemory = alloc.id;
            VK_SUCCESS
        }
        Err(_) => VK_ERROR_OUT_OF_DEVICE_MEMORY,
    }
}

#[no_mangle]
pub unsafe extern "C" fn vkFreeMemory(
    device: VkDevice,
    memory: VkDeviceMemory,
    _pAllocator: *const VkAllocationCallbacks,
) {
    if device.is_null() || memory == 0 {
        return;
    }
    let dev = &mut *(device as *mut DeviceObj);
    let _ = dev.allocator.free(&mut *dev.backend, memory);
}

#[no_mangle]
pub unsafe extern "C" fn vkMapMemory(
    device: VkDevice,
    memory: VkDeviceMemory,
    offset: VkDeviceSize,
    size: VkDeviceSize,
    _flags: VkFlags,
    ppData: *mut *mut c_void,
) -> VkResult {
    if device.is_null() || ppData.is_null() {
        return VK_ERROR_MEMORY_MAP_FAILED;
    }
    let dev = &mut *(device as *mut DeviceObj);
    match dev.allocator.map(memory, offset, size) {
        Ok(ptr) => {
            *ppData = ptr as *mut c_void;
            VK_SUCCESS
        }
        Err(_) => VK_ERROR_MEMORY_MAP_FAILED,
    }
}

#[no_mangle]
pub unsafe extern "C" fn vkUnmapMemory(device: VkDevice, memory: VkDeviceMemory) {
    if device.is_null() || memory == 0 {
        return;
    }
    let dev = &mut *(device as *mut DeviceObj);
    let _ = dev.allocator.unmap(memory);
}

#[no_mangle]
pub unsafe extern "C" fn vkFlushMappedMemoryRanges(
    _device: VkDevice,
    _memoryRangeCount: u32,
    _pMemoryRanges: *const c_void,
) -> VkResult {
    core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vkInvalidateMappedMemoryRanges(
    _device: VkDevice,
    _memoryRangeCount: u32,
    _pMemoryRanges: *const c_void,
) -> VkResult {
    core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vkCreateBuffer(
    device: VkDevice,
    pCreateInfo: *const VkBufferCreateInfo,
    _pAllocator: *const VkAllocationCallbacks,
    pBuffer: *mut VkBuffer,
) -> VkResult {
    if device.is_null() || pCreateInfo.is_null() || pBuffer.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let dev = &mut *(device as *mut DeviceObj);
    let info = &*pCreateInfo;
    let id = dev.alloc_id();
    dev.buffers.insert(
        id,
        BufferObj {
            size: info.size,
            bound_memory: 0,
            bound_offset: 0,
            gpu_va: 0,
        },
    );
    *pBuffer = id;
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vkDestroyBuffer(
    device: VkDevice,
    buffer: VkBuffer,
    _pAllocator: *const VkAllocationCallbacks,
) {
    if device.is_null() || buffer == 0 {
        return;
    }
    let dev = &mut *(device as *mut DeviceObj);
    dev.buffers.remove(&buffer);
}

#[no_mangle]
pub unsafe extern "C" fn vkGetBufferMemoryRequirements(
    device: VkDevice,
    buffer: VkBuffer,
    pMemoryRequirements: *mut VkMemoryRequirements,
) {
    if device.is_null() || pMemoryRequirements.is_null() {
        return;
    }
    let dev = &*(device as *const DeviceObj);
    let size = dev.buffers.get(&buffer).map_or(256, |b| b.size.max(1));
    *pMemoryRequirements = VkMemoryRequirements {
        size: (size + 255) & !255,
        alignment: 256,
        memoryTypeBits: 0b111,
    };
}

#[no_mangle]
pub unsafe extern "C" fn vkGetBufferMemoryRequirements2(
    device: VkDevice,
    pInfo: *const VkBufferMemoryRequirementsInfo2,
    pMemoryRequirements: *mut VkMemoryRequirements2,
) {
    if pInfo.is_null() || pMemoryRequirements.is_null() {
        return;
    }
    vkGetBufferMemoryRequirements(device, (*pInfo).buffer, &mut (*pMemoryRequirements).memoryRequirements);
}

#[no_mangle]
pub unsafe extern "C" fn vkBindBufferMemory(
    device: VkDevice,
    buffer: VkBuffer,
    memory: VkDeviceMemory,
    memoryOffset: VkDeviceSize,
) -> VkResult {
    if device.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let dev = &mut *(device as *mut DeviceObj);
    let Some(alloc) = dev.allocator.get(memory).cloned() else {
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    };
    let Some(buf) = dev.buffers.get_mut(&buffer) else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    if memoryOffset.checked_add(buf.size).is_none_or(|e| e > alloc.size) {
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    buf.bound_memory = memory;
    buf.bound_offset = memoryOffset;
    buf.gpu_va = alloc.gpu_va + memoryOffset;
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vkBindBufferMemory2(
    device: VkDevice,
    bindInfoCount: u32,
    pBindInfos: *const VkBindBufferMemoryInfo,
) -> VkResult {
    if pBindInfos.is_null() && bindInfoCount > 0 {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    for i in 0..bindInfoCount as usize {
        let info = &*pBindInfos.add(i);
        let r = vkBindBufferMemory(device, info.buffer, info.memory, info.memoryOffset);
        if r != VK_SUCCESS {
            return r;
        }
    }
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vkGetBufferDeviceAddress(
    device: VkDevice,
    pInfo: *const VkBufferDeviceAddressInfo,
) -> VkDeviceAddress {
    if device.is_null() || pInfo.is_null() {
        return 0;
    }
    let dev = &*(device as *const DeviceObj);
    dev.buffers.get(&(*pInfo).buffer).map_or(0, |b| b.gpu_va)
}

#[no_mangle]
pub unsafe extern "C" fn vkCreateShaderModule(
    device: VkDevice,
    pCreateInfo: *const VkShaderModuleCreateInfo,
    _pAllocator: *const VkAllocationCallbacks,
    pShaderModule: *mut VkShaderModule,
) -> VkResult {
    if device.is_null() || pCreateInfo.is_null() || pShaderModule.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let info = &*pCreateInfo;
    if info.codeSize == 0 || info.codeSize % 4 != 0 || info.pCode.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let words = core::slice::from_raw_parts(info.pCode, info.codeSize / 4).to_vec();
    let dev = &mut *(device as *mut DeviceObj);
    let id = dev.alloc_id();
    dev.shaders.insert(id, ShaderObj { words });
    *pShaderModule = id;
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vkDestroyShaderModule(
    device: VkDevice,
    shaderModule: VkShaderModule,
    _pAllocator: *const VkAllocationCallbacks,
) {
    if device.is_null() || shaderModule == 0 {
        return;
    }
    let dev = &mut *(device as *mut DeviceObj);
    dev.shaders.remove(&shaderModule);
}

#[no_mangle]
pub unsafe extern "C" fn vkCreateDescriptorSetLayout(
    device: VkDevice,
    pCreateInfo: *const VkDescriptorSetLayoutCreateInfo,
    _pAllocator: *const VkAllocationCallbacks,
    pSetLayout: *mut VkDescriptorSetLayout,
) -> VkResult {
    if device.is_null() || pCreateInfo.is_null() || pSetLayout.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let _ = &*pCreateInfo;
    let dev = &mut *(device as *mut DeviceObj);
    let id = dev.alloc_id();
    dev.set_layouts.insert(id, DescriptorSetLayoutObj);
    *pSetLayout = id;
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vkDestroyDescriptorSetLayout(
    device: VkDevice,
    descriptorSetLayout: VkDescriptorSetLayout,
    _pAllocator: *const VkAllocationCallbacks,
) {
    if device.is_null() || descriptorSetLayout == 0 {
        return;
    }
    let dev = &mut *(device as *mut DeviceObj);
    dev.set_layouts.remove(&descriptorSetLayout);
}

#[no_mangle]
pub unsafe extern "C" fn vkCreateDescriptorPool(
    device: VkDevice,
    _pCreateInfo: *const VkDescriptorPoolCreateInfo,
    _pAllocator: *const VkAllocationCallbacks,
    pDescriptorPool: *mut VkDescriptorPool,
) -> VkResult {
    if device.is_null() || pDescriptorPool.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let dev = &mut *(device as *mut DeviceObj);
    let id = dev.alloc_id();
    dev.desc_pools.insert(id, DescriptorPoolObj { sets: Vec::new() });
    *pDescriptorPool = id;
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vkDestroyDescriptorPool(
    device: VkDevice,
    descriptorPool: VkDescriptorPool,
    _pAllocator: *const VkAllocationCallbacks,
) {
    if device.is_null() || descriptorPool == 0 {
        return;
    }
    let dev = &mut *(device as *mut DeviceObj);
    if let Some(pool) = dev.desc_pools.remove(&descriptorPool) {
        for s in pool.sets {
            dev.desc_sets.remove(&s);
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn vkResetDescriptorPool(
    device: VkDevice,
    descriptorPool: VkDescriptorPool,
    _flags: VkFlags,
) -> VkResult {
    if device.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let dev = &mut *(device as *mut DeviceObj);
    if let Some(pool) = dev.desc_pools.get_mut(&descriptorPool) {
        for s in pool.sets.drain(..) {
            dev.desc_sets.remove(&s);
        }
    }
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vkAllocateDescriptorSets(
    device: VkDevice,
    pAllocateInfo: *const VkDescriptorSetAllocateInfo,
    pDescriptorSets: *mut VkDescriptorSet,
) -> VkResult {
    if device.is_null() || pAllocateInfo.is_null() || pDescriptorSets.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let info = &*pAllocateInfo;
    let dev = &mut *(device as *mut DeviceObj);
    if !dev.desc_pools.contains_key(&info.descriptorPool) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    for i in 0..info.descriptorSetCount as usize {
        let sid = dev.alloc_id();
        dev.desc_sets.insert(
            sid,
            DescriptorSetObj {
                buffers: BTreeMap::new(),
            },
        );
        if let Some(pool) = dev.desc_pools.get_mut(&info.descriptorPool) {
            pool.sets.push(sid);
        }
        *pDescriptorSets.add(i) = sid;
    }
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vkFreeDescriptorSets(
    device: VkDevice,
    descriptorPool: VkDescriptorPool,
    descriptorSetCount: u32,
    pDescriptorSets: *const VkDescriptorSet,
) -> VkResult {
    if device.is_null() || pDescriptorSets.is_null() {
        return VK_SUCCESS;
    }
    let dev = &mut *(device as *mut DeviceObj);
    for &s in core::slice::from_raw_parts(pDescriptorSets, descriptorSetCount as usize) {
        dev.desc_sets.remove(&s);
        if let Some(pool) = dev.desc_pools.get_mut(&descriptorPool) {
            pool.sets.retain(|&x| x != s);
        }
    }
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vkUpdateDescriptorSets(
    device: VkDevice,
    descriptorWriteCount: u32,
    pDescriptorWrites: *const VkWriteDescriptorSet,
    _descriptorCopyCount: u32,
    _pDescriptorCopies: *const c_void,
) {
    if device.is_null() || descriptorWriteCount == 0 || pDescriptorWrites.is_null() {
        return;
    }
    let dev = &mut *(device as *mut DeviceObj);
    for w in core::slice::from_raw_parts(pDescriptorWrites, descriptorWriteCount as usize) {
        if w.pBufferInfo.is_null() || w.descriptorCount == 0 {
            continue;
        }
        let infos = core::slice::from_raw_parts(w.pBufferInfo, w.descriptorCount as usize);
        let mut resolved = Vec::with_capacity(infos.len());
        for bi in infos {
            if let Some(buf) = dev.buffers.get(&bi.buffer) {
                let va = buf.gpu_va + bi.offset;
                let range = if bi.range == VK_WHOLE_SIZE {
                    buf.size.saturating_sub(bi.offset)
                } else {
                    bi.range
                };
                resolved.push((va, range.min(u32::MAX as u64) as u32));
            }
        }
        if let Some(set) = dev.desc_sets.get_mut(&w.dstSet) {
            for (idx, (va, range)) in resolved.into_iter().enumerate() {
                set.buffers.insert(w.dstBinding + idx as u32, (va, range));
            }
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn vkCreatePipelineLayout(
    device: VkDevice,
    pCreateInfo: *const VkPipelineLayoutCreateInfo,
    _pAllocator: *const VkAllocationCallbacks,
    pPipelineLayout: *mut VkPipelineLayout,
) -> VkResult {
    if device.is_null() || pCreateInfo.is_null() || pPipelineLayout.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let _ = &*pCreateInfo;
    let dev = &mut *(device as *mut DeviceObj);
    let id = dev.alloc_id();
    dev.pipe_layouts.insert(id, PipelineLayoutObj);
    *pPipelineLayout = id;
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vkDestroyPipelineLayout(
    device: VkDevice,
    pipelineLayout: VkPipelineLayout,
    _pAllocator: *const VkAllocationCallbacks,
) {
    if device.is_null() || pipelineLayout == 0 {
        return;
    }
    let dev = &mut *(device as *mut DeviceObj);
    dev.pipe_layouts.remove(&pipelineLayout);
}

#[no_mangle]
pub unsafe extern "C" fn vkCreatePipelineCache(
    device: VkDevice,
    _pCreateInfo: *const VkPipelineCacheCreateInfo,
    _pAllocator: *const VkAllocationCallbacks,
    pPipelineCache: *mut VkPipelineCache,
) -> VkResult {
    if device.is_null() || pPipelineCache.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let dev = &mut *(device as *mut DeviceObj);
    let id = dev.alloc_id();
    dev.pipe_caches.insert(id, PipelineCacheObj::default());
    *pPipelineCache = id;
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vkDestroyPipelineCache(
    device: VkDevice,
    pipelineCache: VkPipelineCache,
    _pAllocator: *const VkAllocationCallbacks,
) {
    if device.is_null() || pipelineCache == 0 {
        return;
    }
    let dev = &mut *(device as *mut DeviceObj);
    dev.pipe_caches.remove(&pipelineCache);
}

#[no_mangle]
pub unsafe extern "C" fn vkGetPipelineCacheData(
    device: VkDevice,
    pipelineCache: VkPipelineCache,
    pDataSize: *mut usize,
    pData: *mut c_void,
) -> VkResult {
    if device.is_null() || pDataSize.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let dev = &*(device as *const DeviceObj);
    let count = dev.pipe_caches.get(&pipelineCache).map_or(0, |c| c.entries.len());
    let header_bytes = 16 + count * 8;
    if pData.is_null() {
        *pDataSize = header_bytes;
        return VK_SUCCESS;
    }
    let write_bytes = (*pDataSize).min(header_bytes);
    ptr::write_bytes(pData as *mut u8, 0, write_bytes);
    if write_bytes >= 8 {
        ptr::copy_nonoverlapping(b"SATINPC1".as_ptr(), pData as *mut u8, 8);
    }
    *pDataSize = write_bytes;
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vkMergePipelineCaches(
    device: VkDevice,
    dstCache: VkPipelineCache,
    srcCacheCount: u32,
    pSrcCaches: *const VkPipelineCache,
) -> VkResult {
    if device.is_null() || pSrcCaches.is_null() {
        return VK_SUCCESS;
    }
    let dev = &mut *(device as *mut DeviceObj);
    let mut merged = Vec::new();
    for &src in core::slice::from_raw_parts(pSrcCaches, srcCacheCount as usize) {
        if let Some(c) = dev.pipe_caches.get(&src) {
            for (h, k) in &c.entries {
                merged.push((*h, k.clone()));
            }
        }
    }
    if let Some(dst) = dev.pipe_caches.get_mut(&dstCache) {
        for (h, k) in merged {
            dst.entries.insert(h, k);
        }
    }
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vkCreateComputePipelines(
    device: VkDevice,
    pipelineCache: VkPipelineCache,
    createInfoCount: u32,
    pCreateInfos: *const VkComputePipelineCreateInfo,
    _pAllocator: *const VkAllocationCallbacks,
    pPipelines: *mut VkPipeline,
) -> VkResult {
    if device.is_null() || pCreateInfos.is_null() || pPipelines.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let dev = &mut *(device as *mut DeviceObj);
    let infos = core::slice::from_raw_parts(pCreateInfos, createInfoCount as usize);
    for (idx, info) in infos.iter().enumerate() {
        let Some(shader) = dev.shaders.get(&info.stage.module) else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        let spec = if info.stage.pSpecializationInfo.is_null() {
            None
        } else {
            Some(&*info.stage.pSpecializationInfo)
        };
        let words = specialize_spirv(&shader.words, spec);
        let ep = read_cstr(info.stage.pName).unwrap_or_else(|| String::from("main"));
        let key = fnv1a64(&words, ep.as_bytes());
        let cached = if pipelineCache != 0 {
            dev.pipe_caches
                .get(&pipelineCache)
                .and_then(|c| c.entries.get(&key).cloned())
        } else {
            None
        };
        let kernel = match cached {
            Some(k) => k,
            None => {
                let Ok(compiled) = compile(&words) else {
                    return VK_ERROR_INITIALIZATION_FAILED;
                };
                let k = CompiledKernel::from(compiled);
                if pipelineCache != 0 {
                    if let Some(cache) = dev.pipe_caches.get_mut(&pipelineCache) {
                        cache.entries.insert(key, k.clone());
                    }
                }
                k
            }
        };
        let (program_va, program_bytes) = match dev.upload_kernel(&kernel) {
            Ok(v) => v,
            Err(e) => return e,
        };
        let pid = dev.alloc_id();
        dev.pipelines.insert(
            pid,
            PipelineObj {
                kernel,
                program_va,
                program_bytes,
            },
        );
        *pPipelines.add(idx) = pid;
    }
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vkDestroyPipeline(
    device: VkDevice,
    pipeline: VkPipeline,
    _pAllocator: *const VkAllocationCallbacks,
) {
    if device.is_null() || pipeline == 0 {
        return;
    }
    let dev = &mut *(device as *mut DeviceObj);
    if let Some(p) = dev.pipelines.remove(&pipeline) {
        dev.backend.internal_free(p.program_va, p.program_bytes);
    }
}

#[no_mangle]
pub unsafe extern "C" fn vkCreateCommandPool(
    device: VkDevice,
    _pCreateInfo: *const VkCommandPoolCreateInfo,
    _pAllocator: *const VkAllocationCallbacks,
    pCommandPool: *mut VkCommandPool,
) -> VkResult {
    if device.is_null() || pCommandPool.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let dev = &mut *(device as *mut DeviceObj);
    let id = dev.alloc_id();
    dev.cmd_pools.insert(id, CommandPoolObj { cbs: Vec::new() });
    *pCommandPool = id;
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vkDestroyCommandPool(
    device: VkDevice,
    commandPool: VkCommandPool,
    _pAllocator: *const VkAllocationCallbacks,
) {
    if device.is_null() || commandPool == 0 {
        return;
    }
    let dev = &mut *(device as *mut DeviceObj);
    if let Some(pool) = dev.cmd_pools.remove(&commandPool) {
        for cb in pool.cbs {
            drop(Box::from_raw(cb));
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn vkResetCommandPool(
    device: VkDevice,
    commandPool: VkCommandPool,
    _flags: VkFlags,
) -> VkResult {
    if device.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let dev = &mut *(device as *mut DeviceObj);
    if let Some(pool) = dev.cmd_pools.get(&commandPool) {
        for &cb in &pool.cbs {
            let c = &mut *cb;
            c.cmds.clear();
            c.recording = false;
            c.executable = false;
        }
    }
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vkAllocateCommandBuffers(
    device: VkDevice,
    pAllocateInfo: *const VkCommandBufferAllocateInfo,
    pCommandBuffers: *mut VkCommandBuffer,
) -> VkResult {
    if device.is_null() || pAllocateInfo.is_null() || pCommandBuffers.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let info = &*pAllocateInfo;
    let dev = &mut *(device as *mut DeviceObj);
    let dev_ptr: *mut DeviceObj = dev;
    let Some(pool) = dev.cmd_pools.get_mut(&info.commandPool) else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    for i in 0..info.commandBufferCount as usize {
        let cb = Box::into_raw(Box::new(CommandBufferObj {
            loader_magic: VK_ICD_LOADER_MAGIC,
            device: dev_ptr,
            pool: info.commandPool,
            recording: false,
            executable: false,
            cmds: Vec::new(),
        }));
        pool.cbs.push(cb);
        *pCommandBuffers.add(i) = cb as VkCommandBuffer;
    }
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vkFreeCommandBuffers(
    device: VkDevice,
    commandPool: VkCommandPool,
    commandBufferCount: u32,
    pCommandBuffers: *const VkCommandBuffer,
) {
    if device.is_null() || pCommandBuffers.is_null() {
        return;
    }
    let dev = &mut *(device as *mut DeviceObj);
    let Some(pool) = dev.cmd_pools.get_mut(&commandPool) else {
        return;
    };
    for &cb_raw in core::slice::from_raw_parts(pCommandBuffers, commandBufferCount as usize) {
        let cb = cb_raw as *mut CommandBufferObj;
        if let Some(pos) = pool.cbs.iter().position(|&x| x == cb) {
            pool.cbs.remove(pos);
            drop(Box::from_raw(cb));
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn vkBeginCommandBuffer(
    commandBuffer: VkCommandBuffer,
    _pBeginInfo: *const VkCommandBufferBeginInfo,
) -> VkResult {
    if commandBuffer.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let cb = &mut *(commandBuffer as *mut CommandBufferObj);
    cb.cmds.clear();
    cb.recording = true;
    cb.executable = false;
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vkEndCommandBuffer(commandBuffer: VkCommandBuffer) -> VkResult {
    if commandBuffer.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let cb = &mut *(commandBuffer as *mut CommandBufferObj);
    if !cb.recording {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    cb.recording = false;
    cb.executable = true;
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vkResetCommandBuffer(commandBuffer: VkCommandBuffer, _flags: VkFlags) -> VkResult {
    if commandBuffer.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let cb = &mut *(commandBuffer as *mut CommandBufferObj);
    cb.cmds.clear();
    cb.recording = false;
    cb.executable = false;
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vkCmdBindPipeline(
    commandBuffer: VkCommandBuffer,
    pipelineBindPoint: u32,
    pipeline: VkPipeline,
) {
    if commandBuffer.is_null() || pipelineBindPoint != VK_PIPELINE_BIND_POINT_COMPUTE {
        return;
    }
    let cb = &mut *(commandBuffer as *mut CommandBufferObj);
    cb.cmds.push(Cmd::BindPipeline(pipeline));
}

#[no_mangle]
pub unsafe extern "C" fn vkCmdBindDescriptorSets(
    commandBuffer: VkCommandBuffer,
    pipelineBindPoint: u32,
    _layout: VkPipelineLayout,
    firstSet: u32,
    descriptorSetCount: u32,
    pDescriptorSets: *const VkDescriptorSet,
    _dynamicOffsetCount: u32,
    _pDynamicOffsets: *const u32,
) {
    if commandBuffer.is_null() || pipelineBindPoint != VK_PIPELINE_BIND_POINT_COMPUTE || pDescriptorSets.is_null() {
        return;
    }
    let sets = core::slice::from_raw_parts(pDescriptorSets, descriptorSetCount as usize).to_vec();
    let cb = &mut *(commandBuffer as *mut CommandBufferObj);
    cb.cmds.push(Cmd::BindDescriptorSets {
        first_set: firstSet,
        sets,
    });
}

#[no_mangle]
pub unsafe extern "C" fn vkCmdPushConstants(
    commandBuffer: VkCommandBuffer,
    _layout: VkPipelineLayout,
    _stageFlags: VkFlags,
    offset: u32,
    size: u32,
    pValues: *const c_void,
) {
    if commandBuffer.is_null() || pValues.is_null() || size == 0 {
        return;
    }
    let bytes = core::slice::from_raw_parts(pValues as *const u8, size as usize);
    let mut words = Vec::with_capacity(bytes.len().div_ceil(4));
    for chunk in bytes.chunks(4) {
        let mut buf = [0u8; 4];
        buf[..chunk.len()].copy_from_slice(chunk);
        words.push(u32::from_le_bytes(buf));
    }
    let cb = &mut *(commandBuffer as *mut CommandBufferObj);
    cb.cmds.push(Cmd::PushConstants { offset, words });
}

#[no_mangle]
pub unsafe extern "C" fn vkCmdDispatch(
    commandBuffer: VkCommandBuffer,
    groupCountX: u32,
    groupCountY: u32,
    groupCountZ: u32,
) {
    if commandBuffer.is_null() {
        return;
    }
    let cb = &mut *(commandBuffer as *mut CommandBufferObj);
    cb.cmds.push(Cmd::Dispatch([groupCountX, groupCountY, groupCountZ]));
}

#[no_mangle]
pub unsafe extern "C" fn vkCmdCopyBuffer(
    commandBuffer: VkCommandBuffer,
    srcBuffer: VkBuffer,
    dstBuffer: VkBuffer,
    regionCount: u32,
    pRegions: *const VkBufferCopy,
) {
    if commandBuffer.is_null() || pRegions.is_null() || regionCount == 0 {
        return;
    }
    let regions = core::slice::from_raw_parts(pRegions, regionCount as usize).to_vec();
    let cb = &mut *(commandBuffer as *mut CommandBufferObj);
    cb.cmds.push(Cmd::CopyBuffer {
        src: srcBuffer,
        dst: dstBuffer,
        regions,
    });
}

#[no_mangle]
pub unsafe extern "C" fn vkCmdCopyBuffer2(
    commandBuffer: VkCommandBuffer,
    pCopyBufferInfo: *const VkCopyBufferInfo2,
) {
    if commandBuffer.is_null() || pCopyBufferInfo.is_null() {
        return;
    }
    let info = &*pCopyBufferInfo;
    if info.pRegions.is_null() || info.regionCount == 0 {
        return;
    }
    let regions: Vec<VkBufferCopy> = core::slice::from_raw_parts(info.pRegions, info.regionCount as usize)
        .iter()
        .map(|r| VkBufferCopy {
            srcOffset: r.srcOffset,
            dstOffset: r.dstOffset,
            size: r.size,
        })
        .collect();
    let cb = &mut *(commandBuffer as *mut CommandBufferObj);
    cb.cmds.push(Cmd::CopyBuffer {
        src: info.srcBuffer,
        dst: info.dstBuffer,
        regions,
    });
}

#[no_mangle]
pub unsafe extern "C" fn vkCmdFillBuffer(
    commandBuffer: VkCommandBuffer,
    dstBuffer: VkBuffer,
    dstOffset: VkDeviceSize,
    size: VkDeviceSize,
    data: u32,
) {
    if commandBuffer.is_null() {
        return;
    }
    let cb = &mut *(commandBuffer as *mut CommandBufferObj);
    cb.cmds.push(Cmd::FillBuffer {
        dst: dstBuffer,
        offset: dstOffset,
        size,
        data,
    });
}

#[no_mangle]
pub unsafe extern "C" fn vkCmdPipelineBarrier(
    commandBuffer: VkCommandBuffer,
    _srcStageMask: VkFlags,
    _dstStageMask: VkFlags,
    _dependencyFlags: VkFlags,
    _memoryBarrierCount: u32,
    _pMemoryBarriers: *const VkMemoryBarrier,
    _bufferMemoryBarrierCount: u32,
    _pBufferMemoryBarriers: *const VkBufferMemoryBarrier,
    _imageMemoryBarrierCount: u32,
    _pImageMemoryBarriers: *const c_void,
) {
    if commandBuffer.is_null() {
        return;
    }
    let cb = &mut *(commandBuffer as *mut CommandBufferObj);
    cb.cmds.push(Cmd::PipelineBarrier);
}

#[no_mangle]
pub unsafe extern "C" fn vkCmdPipelineBarrier2(
    commandBuffer: VkCommandBuffer,
    _pDependencyInfo: *const VkDependencyInfo,
) {
    if commandBuffer.is_null() {
        return;
    }
    let cb = &mut *(commandBuffer as *mut CommandBufferObj);
    cb.cmds.push(Cmd::PipelineBarrier);
}

#[no_mangle]
pub unsafe extern "C" fn vkCreateQueryPool(
    device: VkDevice,
    pCreateInfo: *const VkQueryPoolCreateInfo,
    _pAllocator: *const VkAllocationCallbacks,
    pQueryPool: *mut VkQueryPool,
) -> VkResult {
    if device.is_null() || pCreateInfo.is_null() || pQueryPool.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let info = &*pCreateInfo;
    let n = info.queryCount as usize;
    let dev = &mut *(device as *mut DeviceObj);
    let id = dev.alloc_id();
    dev.query_pools.insert(
        id,
        QueryPoolObj {
            results: vec![0; n],
            ready: vec![false; n],
        },
    );
    *pQueryPool = id;
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vkDestroyQueryPool(
    device: VkDevice,
    queryPool: VkQueryPool,
    _pAllocator: *const VkAllocationCallbacks,
) {
    if device.is_null() || queryPool == 0 {
        return;
    }
    let dev = &mut *(device as *mut DeviceObj);
    dev.query_pools.remove(&queryPool);
}

#[no_mangle]
pub unsafe extern "C" fn vkResetQueryPool(
    device: VkDevice,
    queryPool: VkQueryPool,
    firstQuery: u32,
    queryCount: u32,
) {
    if device.is_null() {
        return;
    }
    let dev = &mut *(device as *mut DeviceObj);
    if let Some(qp) = dev.query_pools.get_mut(&queryPool) {
        let start = firstQuery as usize;
        let end = (start + queryCount as usize).min(qp.results.len());
        for i in start..end {
            qp.results[i] = 0;
            qp.ready[i] = false;
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn vkCmdResetQueryPool(
    commandBuffer: VkCommandBuffer,
    queryPool: VkQueryPool,
    firstQuery: u32,
    queryCount: u32,
) {
    if commandBuffer.is_null() {
        return;
    }
    let cb = &mut *(commandBuffer as *mut CommandBufferObj);
    cb.cmds.push(Cmd::ResetQueryPool {
        pool: queryPool,
        first: firstQuery,
        count: queryCount,
    });
}

#[no_mangle]
pub unsafe extern "C" fn vkCmdWriteTimestamp(
    commandBuffer: VkCommandBuffer,
    _pipelineStage: VkFlags,
    queryPool: VkQueryPool,
    query: u32,
) {
    if commandBuffer.is_null() {
        return;
    }
    let cb = &mut *(commandBuffer as *mut CommandBufferObj);
    cb.cmds.push(Cmd::WriteTimestamp {
        pool: queryPool,
        query,
    });
}

#[no_mangle]
pub unsafe extern "C" fn vkCmdWriteTimestamp2(
    commandBuffer: VkCommandBuffer,
    _stage: VkFlags64,
    queryPool: VkQueryPool,
    query: u32,
) {
    vkCmdWriteTimestamp(commandBuffer, 0, queryPool, query);
}

#[no_mangle]
pub unsafe extern "C" fn vkGetQueryPoolResults(
    device: VkDevice,
    queryPool: VkQueryPool,
    firstQuery: u32,
    queryCount: u32,
    dataSize: usize,
    pData: *mut c_void,
    stride: VkDeviceSize,
    flags: VkFlags,
) -> VkResult {
    if device.is_null() || pData.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let dev = &*(device as *const DeviceObj);
    let Some(qp) = dev.query_pools.get(&queryPool) else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    let is_64 = (flags & VK_QUERY_RESULT_64_BIT) != 0;
    let with_avail = (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0;
    let elem_size = if is_64 { 8usize } else { 4usize };
    let step = if stride > 0 {
        stride as usize
    } else if with_avail {
        elem_size * 2
    } else {
        elem_size
    };
    let mut all_ready = true;
    for q in 0..queryCount as usize {
        let idx = firstQuery as usize + q;
        if idx >= qp.results.len() {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        let off = q * step;
        if off + elem_size > dataSize {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        let ready = qp.ready[idx];
        if !ready {
            all_ready = false;
        }
        let dst = (pData as *mut u8).add(off);
        if is_64 {
            ptr::write_unaligned(dst as *mut u64, qp.results[idx]);
            if with_avail && off + 16 <= dataSize {
                ptr::write_unaligned(dst.add(8) as *mut u64, u64::from(ready));
            }
        } else {
            ptr::write_unaligned(dst as *mut u32, qp.results[idx] as u32);
            if with_avail && off + 8 <= dataSize {
                ptr::write_unaligned(dst.add(4) as *mut u32, u32::from(ready));
            }
        }
    }
    if all_ready { VK_SUCCESS } else { VK_NOT_READY }
}

fn wait_point_strict(backend: &mut dyn V3Backend, point: u64) -> Result<(), VkResult> {
    if point == 0 {
        return Ok(());
    }
    match backend.wait_point(point, u64::MAX) {
        Ok(true) => Ok(()),
        _ => Err(VK_ERROR_DEVICE_LOST),
    }
}

unsafe fn execute_command_buffers(dev: &mut DeviceObj, cbs: &[VkCommandBuffer]) -> Result<(), VkResult> {
    let mut scratch_pbs: Vec<(u64, u64)> = Vec::new();
    let res = execute_command_buffers_inner(dev, cbs, &mut scratch_pbs);
    for (va, sz) in scratch_pbs {
        dev.backend.internal_free(va, sz);
    }
    res
}

unsafe fn execute_command_buffers_inner(
    dev: &mut DeviceObj,
    cbs: &[VkCommandBuffer],
    scratch_pbs: &mut Vec<(u64, u64)>,
) -> Result<(), VkResult> {
    let mut active_pipeline: Option<u64> = None;
    let mut root = Root::default();
    let mut last_point = dev.last_submitted_point;

    for &cb_raw in cbs {
        if cb_raw.is_null() {
            continue;
        }
        let cb = &*(cb_raw as *const CommandBufferObj);
        for cmd in &cb.cmds {
            match cmd {
                Cmd::BindPipeline(pid) => active_pipeline = Some(*pid),
                Cmd::BindDescriptorSets { first_set, sets } => {
                    for (idx, &set_id) in sets.iter().enumerate() {
                        let set_idx = (*first_set as usize) + idx;
                        if let Some(ds) = dev.desc_sets.get(&set_id) {
                            for (&binding, &(va, size)) in &ds.buffers {
                                let slot = if set_idx == 0 {
                                    binding
                                } else {
                                    (set_idx as u32) * (SLOTS_PER_SET as u32) + binding
                                };
                                if slot < sex_bobbin::abi::MAX_BINDINGS {
                                    root.set_buffer(slot, va, size).map_err(|_| VK_ERROR_INITIALIZATION_FAILED)?;
                                }
                            }
                        }
                    }
                }
                Cmd::PushConstants { offset, words } => {
                    root.set_push(*offset, words)
                        .map_err(|_| VK_ERROR_INITIALIZATION_FAILED)?;
                }
                Cmd::Dispatch(groups) => {
                    let Some(pid) = active_pipeline else {
                        return Err(VK_ERROR_INITIALIZATION_FAILED);
                    };
                    let Some(pipe) = dev.pipelines.get(&pid) else {
                        return Err(VK_ERROR_INITIALIZATION_FAILED);
                    };
                    let kernel = pipe.kernel.clone();
                    let prog_va = pipe.program_va;
                    if groups[0] == 0 || groups[1] == 0 || groups[2] == 0 {
                        continue;
                    }
                    let root_va = dev
                        .backend
                        .internal_alloc(sex_bobbin::abi::ROOT_SIZE as u64, 256)
                        .map_err(|_| VK_ERROR_OUT_OF_DEVICE_MEMORY)?;
                    let qmd_va = match dev.backend.internal_alloc(256, 256) {
                        Ok(v) => v,
                        Err(_) => {
                            dev.backend.internal_free(root_va, sex_bobbin::abi::ROOT_SIZE as u64);
                            return Err(VK_ERROR_OUT_OF_DEVICE_MEMORY);
                        }
                    };
                    scratch_pbs.push((root_va, sex_bobbin::abi::ROOT_SIZE as u64));
                    scratch_pbs.push((qmd_va, 256));
                    let mut pb = [0u32; 512];
                    let mut p = Push::new(&mut pb);
                    record_compiled_dispatch(&mut p, &kernel, &mut root, prog_va, root_va, qmd_va, *groups)?;
                    let plen = p.len();
                    last_point = dev
                        .backend
                        .submit_push_words(&pb[..plen])
                        .map_err(|_| VK_ERROR_DEVICE_LOST)?;
                    dev.last_submitted_point = dev.last_submitted_point.max(last_point);
                }
                Cmd::CopyBuffer { src, dst, regions } => {
                    let Some(sbuf) = dev.buffers.get(src) else {
                        return Err(VK_ERROR_INITIALIZATION_FAILED);
                    };
                    let Some(dbuf) = dev.buffers.get(dst) else {
                        return Err(VK_ERROR_INITIALIZATION_FAILED);
                    };
                    let (src_va, dst_va) = (sbuf.gpu_va, dbuf.gpu_va);
                    for r in regions {
                        last_point = dev
                            .backend
                            .copy_gpu_bytes(src_va + r.srcOffset, dst_va + r.dstOffset, r.size)
                            .map_err(|_| VK_ERROR_DEVICE_LOST)?;
                        dev.last_submitted_point = dev.last_submitted_point.max(last_point);
                    }
                }
                Cmd::FillBuffer { dst, offset, size, data } => {
                    let Some(dbuf) = dev.buffers.get(dst) else {
                        return Err(VK_ERROR_INITIALIZATION_FAILED);
                    };
                    let dbuf_size = dbuf.size;
                    let fill_bytes = if *size == VK_WHOLE_SIZE {
                        dbuf_size.saturating_sub(*offset)
                    } else {
                        *size
                    };
                    let dst_va = dbuf.gpu_va;
                    let total_words = (fill_bytes / 4) as u32;
                    if total_words > 0 {
                        let (fill_k, fill_prog_va) = dev.ensure_fill_kernel()?;
                        let root_va = dev
                            .backend
                            .internal_alloc(sex_bobbin::abi::ROOT_SIZE as u64, 256)
                            .map_err(|_| VK_ERROR_OUT_OF_DEVICE_MEMORY)?;
                        let qmd_va = match dev.backend.internal_alloc(256, 256) {
                            Ok(v) => v,
                            Err(_) => {
                                dev.backend.internal_free(root_va, sex_bobbin::abi::ROOT_SIZE as u64);
                                return Err(VK_ERROR_OUT_OF_DEVICE_MEMORY);
                            }
                        };
                        scratch_pbs.push((root_va, sex_bobbin::abi::ROOT_SIZE as u64));
                        scratch_pbs.push((qmd_va, 256));
                        let mut fill_root = Root::default();
                        fill_root
                            .set_buffer(0, dst_va, dbuf_size.min(u32::MAX as u64) as u32)
                            .map_err(|_| VK_ERROR_INITIALIZATION_FAILED)?;
                        let word_off = (*offset / 4) as u32;
                        fill_root
                            .set_push(0, &[total_words, word_off, *data])
                            .map_err(|_| VK_ERROR_INITIALIZATION_FAILED)?;
                        let groups = [total_words.div_ceil(fill_k.local_size[0]), 1, 1];
                        let mut pb = [0u32; 512];
                        let mut p = Push::new(&mut pb);
                        record_compiled_dispatch(&mut p, &fill_k, &mut fill_root, fill_prog_va, root_va, qmd_va, groups)?;
                        let plen = p.len();
                        last_point = dev
                            .backend
                            .submit_push_words(&pb[..plen])
                            .map_err(|_| VK_ERROR_DEVICE_LOST)?;
                        dev.last_submitted_point = dev.last_submitted_point.max(last_point);
                    }
                }
                Cmd::PipelineBarrier => {
                    wait_point_strict(&mut *dev.backend, last_point)?;
                }
                Cmd::ResetQueryPool { pool, first, count } => {
                    if let Some(qp) = dev.query_pools.get_mut(pool) {
                        let end = (*first as usize + *count as usize).min(qp.results.len());
                        for i in *first as usize..end {
                            qp.results[i] = 0;
                            qp.ready[i] = false;
                        }
                    }
                }
                Cmd::WriteTimestamp { pool, query } => {
                    wait_point_strict(&mut *dev.backend, last_point)?;
                    let ts = dev.backend.timestamp_ns().map_err(|_| VK_ERROR_DEVICE_LOST)?;
                    if let Some(qp) = dev.query_pools.get_mut(pool) {
                        if let Some(slot) = qp.results.get_mut(*query as usize) {
                            *slot = ts;
                            qp.ready[*query as usize] = true;
                        }
                    }
                }
            }
        }
    }

    wait_point_strict(&mut *dev.backend, last_point)
}

#[no_mangle]
pub unsafe extern "C" fn vkQueueSubmit(
    queue: VkQueue,
    submitCount: u32,
    pSubmits: *const VkSubmitInfo,
    fence: VkFence,
) -> VkResult {
    if queue.is_null() {
        return VK_ERROR_DEVICE_LOST;
    }
    let q = &*(queue as *const QueueObj);
    let dev = &mut *q.device;
    if submitCount > 0 && !pSubmits.is_null() {
        for s in core::slice::from_raw_parts(pSubmits, submitCount as usize) {
            if s.commandBufferCount > 0 && !s.pCommandBuffers.is_null() {
                let cbs = core::slice::from_raw_parts(s.pCommandBuffers, s.commandBufferCount as usize);
                if let Err(e) = execute_command_buffers(dev, cbs) {
                    return e;
                }
            }
            if s.signalSemaphoreCount > 0 && !s.pSignalSemaphores.is_null() {
                for &sem_id in core::slice::from_raw_parts(s.pSignalSemaphores, s.signalSemaphoreCount as usize) {
                    if let Some(sem) = dev.semaphores.get_mut(&sem_id) {
                        if sem.timeline {
                            sem.value = sem.value.saturating_add(1);
                        } else {
                            sem.signaled = true;
                        }
                    }
                }
            }
        }
    }
    if fence != 0 {
        if let Some(f) = dev.fences.get_mut(&fence) {
            f.signaled = true;
        }
    }
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vkQueueSubmit2(
    queue: VkQueue,
    submitCount: u32,
    pSubmits: *const VkSubmitInfo2,
    fence: VkFence,
) -> VkResult {
    if queue.is_null() {
        return VK_ERROR_DEVICE_LOST;
    }
    let q = &*(queue as *const QueueObj);
    let dev = &mut *q.device;
    if submitCount > 0 && !pSubmits.is_null() {
        for s in core::slice::from_raw_parts(pSubmits, submitCount as usize) {
            if s.waitSemaphoreInfoCount > 0 && !s.pWaitSemaphoreInfos.is_null() {
                for w in core::slice::from_raw_parts(s.pWaitSemaphoreInfos, s.waitSemaphoreInfoCount as usize) {
                    if let Some(sem) = dev.semaphores.get(&w.semaphore) {
                        if sem.timeline && sem.value < w.value {
                            return VK_TIMEOUT;
                        }
                    }
                }
            }
            if s.commandBufferInfoCount > 0 && !s.pCommandBufferInfos.is_null() {
                let cbs: Vec<VkCommandBuffer> =
                    core::slice::from_raw_parts(s.pCommandBufferInfos, s.commandBufferInfoCount as usize)
                        .iter()
                        .map(|c| c.commandBuffer)
                        .collect();
                if let Err(e) = execute_command_buffers(dev, &cbs) {
                    return e;
                }
            }
            if s.signalSemaphoreInfoCount > 0 && !s.pSignalSemaphoreInfos.is_null() {
                for sig in core::slice::from_raw_parts(s.pSignalSemaphoreInfos, s.signalSemaphoreInfoCount as usize) {
                    if let Some(sem) = dev.semaphores.get_mut(&sig.semaphore) {
                        if sem.timeline {
                            sem.value = sem.value.max(sig.value);
                        } else {
                            sem.signaled = true;
                        }
                    }
                }
            }
        }
    }
    if fence != 0 {
        if let Some(f) = dev.fences.get_mut(&fence) {
            f.signaled = true;
        }
    }
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vkQueueWaitIdle(queue: VkQueue) -> VkResult {
    if queue.is_null() {
        return VK_ERROR_DEVICE_LOST;
    }
    let q = &*(queue as *const QueueObj);
    vkDeviceWaitIdle(q.device as VkDevice)
}

#[no_mangle]
pub unsafe extern "C" fn vkCreateFence(
    device: VkDevice,
    pCreateInfo: *const VkFenceCreateInfo,
    _pAllocator: *const VkAllocationCallbacks,
    pFence: *mut VkFence,
) -> VkResult {
    if device.is_null() || pCreateInfo.is_null() || pFence.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let signaled = ((*pCreateInfo).flags & VK_FENCE_CREATE_SIGNALED_BIT) != 0;
    let dev = &mut *(device as *mut DeviceObj);
    let id = dev.alloc_id();
    dev.fences.insert(id, FenceObj { signaled });
    *pFence = id;
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vkDestroyFence(
    device: VkDevice,
    fence: VkFence,
    _pAllocator: *const VkAllocationCallbacks,
) {
    if device.is_null() || fence == 0 {
        return;
    }
    let dev = &mut *(device as *mut DeviceObj);
    dev.fences.remove(&fence);
}

#[no_mangle]
pub unsafe extern "C" fn vkWaitForFences(
    device: VkDevice,
    fenceCount: u32,
    pFences: *const VkFence,
    waitAll: VkBool32,
    _timeout: u64,
) -> VkResult {
    if device.is_null() || pFences.is_null() {
        return VK_ERROR_DEVICE_LOST;
    }
    let dev = &*(device as *const DeviceObj);
    let fences = core::slice::from_raw_parts(pFences, fenceCount as usize);
    if fences.is_empty() {
        return VK_SUCCESS;
    }
    let mut any = false;
    let mut all = true;
    for &fid in fences {
        let sig = dev.fences.get(&fid).is_some_and(|f| f.signaled);
        any |= sig;
        all &= sig;
    }
    if (waitAll != 0 && all) || (waitAll == 0 && any) {
        VK_SUCCESS
    } else {
        VK_TIMEOUT
    }
}

#[no_mangle]
pub unsafe extern "C" fn vkResetFences(
    device: VkDevice,
    fenceCount: u32,
    pFences: *const VkFence,
) -> VkResult {
    if device.is_null() || pFences.is_null() {
        return VK_SUCCESS;
    }
    let dev = &mut *(device as *mut DeviceObj);
    for &fid in core::slice::from_raw_parts(pFences, fenceCount as usize) {
        if let Some(f) = dev.fences.get_mut(&fid) {
            f.signaled = false;
        }
    }
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vkGetFenceStatus(device: VkDevice, fence: VkFence) -> VkResult {
    if device.is_null() {
        return VK_ERROR_DEVICE_LOST;
    }
    let dev = &*(device as *const DeviceObj);
    if dev.fences.get(&fence).is_some_and(|f| f.signaled) {
        VK_SUCCESS
    } else {
        VK_NOT_READY
    }
}

#[no_mangle]
pub unsafe extern "C" fn vkCreateSemaphore(
    device: VkDevice,
    pCreateInfo: *const VkSemaphoreCreateInfo,
    _pAllocator: *const VkAllocationCallbacks,
    pSemaphore: *mut VkSemaphore,
) -> VkResult {
    if device.is_null() || pCreateInfo.is_null() || pSemaphore.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let mut timeline = false;
    let mut initial = 0u64;
    let mut cur = (*pCreateInfo).pNext as *const VkBaseInStructure;
    while !cur.is_null() {
        if (*cur).sType == VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO {
            let st = &*(cur as *const VkSemaphoreTypeCreateInfo);
            if st.semaphoreType == VK_SEMAPHORE_TYPE_TIMELINE {
                timeline = true;
                initial = st.initialValue;
            }
        }
        cur = (*cur).pNext;
    }
    let dev = &mut *(device as *mut DeviceObj);
    let id = dev.alloc_id();
    dev.semaphores.insert(
        id,
        SemaphoreObj {
            timeline,
            value: initial,
            signaled: false,
        },
    );
    *pSemaphore = id;
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vkDestroySemaphore(
    device: VkDevice,
    semaphore: VkSemaphore,
    _pAllocator: *const VkAllocationCallbacks,
) {
    if device.is_null() || semaphore == 0 {
        return;
    }
    let dev = &mut *(device as *mut DeviceObj);
    dev.semaphores.remove(&semaphore);
}

#[no_mangle]
pub unsafe extern "C" fn vkGetSemaphoreCounterValue(
    device: VkDevice,
    semaphore: VkSemaphore,
    pValue: *mut u64,
) -> VkResult {
    if device.is_null() || pValue.is_null() {
        return VK_ERROR_DEVICE_LOST;
    }
    let dev = &*(device as *const DeviceObj);
    let Some(s) = dev.semaphores.get(&semaphore) else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    *pValue = s.value;
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vkWaitSemaphores(
    device: VkDevice,
    pWaitInfo: *const VkSemaphoreWaitInfo,
    _timeout: u64,
) -> VkResult {
    if device.is_null() || pWaitInfo.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let dev = &*(device as *const DeviceObj);
    let info = &*pWaitInfo;
    if info.semaphoreCount == 0 {
        return VK_SUCCESS;
    }
    let sems = core::slice::from_raw_parts(info.pSemaphores, info.semaphoreCount as usize);
    let vals = core::slice::from_raw_parts(info.pValues, info.semaphoreCount as usize);
    for (&sid, &want) in sems.iter().zip(vals.iter()) {
        if let Some(s) = dev.semaphores.get(&sid) {
            if s.value < want {
                return VK_TIMEOUT;
            }
        }
    }
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vkSignalSemaphore(
    device: VkDevice,
    pSignalInfo: *const VkSemaphoreSignalInfo,
) -> VkResult {
    if device.is_null() || pSignalInfo.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let dev = &mut *(device as *mut DeviceObj);
    let info = &*pSignalInfo;
    if let Some(s) = dev.semaphores.get_mut(&info.semaphore) {
        s.value = s.value.max(info.value);
        s.signaled = true;
    }
    VK_SUCCESS
}

/// Resolves device-level Vulkan entry points.
#[no_mangle]
pub unsafe extern "C" fn vkGetDeviceProcAddr(device: VkDevice, pName: *const c_char) -> PFN_vkVoidFunction {
    if device.is_null() {
        return None;
    }
    lookup_proc(pName, true)
}

/// Resolves instance- and device-level Vulkan entry points.
#[no_mangle]
pub unsafe extern "C" fn vkGetInstanceProcAddr(_instance: VkInstance, pName: *const c_char) -> PFN_vkVoidFunction {
    lookup_proc(pName, false)
}

unsafe fn lookup_proc(pName: *const c_char, device_only: bool) -> PFN_vkVoidFunction {
    let Some(name) = read_cstr(pName) else {
        return None;
    };
    macro_rules! entry {
        ($f:ident) => {
            Some(core::mem::transmute::<*const (), unsafe extern "C" fn()>($f as *const ()))
        };
    }
    if !device_only {
        match name.as_str() {
            "vkGetInstanceProcAddr" => return entry!(vkGetInstanceProcAddr),
            "vkEnumerateInstanceVersion" => return entry!(vkEnumerateInstanceVersion),
            "vkEnumerateInstanceExtensionProperties" => return entry!(vkEnumerateInstanceExtensionProperties),
            "vkEnumerateInstanceLayerProperties" => return entry!(vkEnumerateInstanceLayerProperties),
            "vkCreateInstance" => return entry!(vkCreateInstance),
            "vkDestroyInstance" => return entry!(vkDestroyInstance),
            "vkEnumeratePhysicalDevices" => return entry!(vkEnumeratePhysicalDevices),
            "vkGetPhysicalDeviceProperties" => return entry!(vkGetPhysicalDeviceProperties),
            "vkGetPhysicalDeviceProperties2" | "vkGetPhysicalDeviceProperties2KHR" => {
                return entry!(vkGetPhysicalDeviceProperties2)
            }
            "vkGetPhysicalDeviceFeatures" => return entry!(vkGetPhysicalDeviceFeatures),
            "vkGetPhysicalDeviceFeatures2" | "vkGetPhysicalDeviceFeatures2KHR" => {
                return entry!(vkGetPhysicalDeviceFeatures2)
            }
            "vkGetPhysicalDeviceMemoryProperties" => return entry!(vkGetPhysicalDeviceMemoryProperties),
            "vkGetPhysicalDeviceMemoryProperties2" | "vkGetPhysicalDeviceMemoryProperties2KHR" => {
                return entry!(vkGetPhysicalDeviceMemoryProperties2)
            }
            "vkGetPhysicalDeviceQueueFamilyProperties" => return entry!(vkGetPhysicalDeviceQueueFamilyProperties),
            "vkGetPhysicalDeviceQueueFamilyProperties2" | "vkGetPhysicalDeviceQueueFamilyProperties2KHR" => {
                return entry!(vkGetPhysicalDeviceQueueFamilyProperties2)
            }
            "vkEnumerateDeviceExtensionProperties" => return entry!(vkEnumerateDeviceExtensionProperties),
            "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR" => {
                return entry!(vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
            }
            "vkCreateDevice" => return entry!(vkCreateDevice),
            _ => {}
        }
    }

    match name.as_str() {
        "vkGetDeviceProcAddr" => entry!(vkGetDeviceProcAddr),
        "vkDestroyDevice" => entry!(vkDestroyDevice),
        "vkDeviceWaitIdle" => entry!(vkDeviceWaitIdle),
        "vkGetDeviceQueue" => entry!(vkGetDeviceQueue),
        "vkGetDeviceQueue2" => entry!(vkGetDeviceQueue2),
        "vkAllocateMemory" => entry!(vkAllocateMemory),
        "vkFreeMemory" => entry!(vkFreeMemory),
        "vkMapMemory" => entry!(vkMapMemory),
        "vkUnmapMemory" => entry!(vkUnmapMemory),
        "vkFlushMappedMemoryRanges" => entry!(vkFlushMappedMemoryRanges),
        "vkInvalidateMappedMemoryRanges" => entry!(vkInvalidateMappedMemoryRanges),
        "vkCreateBuffer" => entry!(vkCreateBuffer),
        "vkDestroyBuffer" => entry!(vkDestroyBuffer),
        "vkGetBufferMemoryRequirements" => entry!(vkGetBufferMemoryRequirements),
        "vkGetBufferMemoryRequirements2" | "vkGetBufferMemoryRequirements2KHR" => {
            entry!(vkGetBufferMemoryRequirements2)
        }
        "vkBindBufferMemory" => entry!(vkBindBufferMemory),
        "vkBindBufferMemory2" | "vkBindBufferMemory2KHR" => entry!(vkBindBufferMemory2),
        "vkGetBufferDeviceAddress" | "vkGetBufferDeviceAddressKHR" | "vkGetBufferDeviceAddressEXT" => {
            entry!(vkGetBufferDeviceAddress)
        }
        "vkCreateShaderModule" => entry!(vkCreateShaderModule),
        "vkDestroyShaderModule" => entry!(vkDestroyShaderModule),
        "vkCreateDescriptorSetLayout" => entry!(vkCreateDescriptorSetLayout),
        "vkDestroyDescriptorSetLayout" => entry!(vkDestroyDescriptorSetLayout),
        "vkCreateDescriptorPool" => entry!(vkCreateDescriptorPool),
        "vkDestroyDescriptorPool" => entry!(vkDestroyDescriptorPool),
        "vkResetDescriptorPool" => entry!(vkResetDescriptorPool),
        "vkAllocateDescriptorSets" => entry!(vkAllocateDescriptorSets),
        "vkFreeDescriptorSets" => entry!(vkFreeDescriptorSets),
        "vkUpdateDescriptorSets" => entry!(vkUpdateDescriptorSets),
        "vkCreatePipelineLayout" => entry!(vkCreatePipelineLayout),
        "vkDestroyPipelineLayout" => entry!(vkDestroyPipelineLayout),
        "vkCreatePipelineCache" => entry!(vkCreatePipelineCache),
        "vkDestroyPipelineCache" => entry!(vkDestroyPipelineCache),
        "vkGetPipelineCacheData" => entry!(vkGetPipelineCacheData),
        "vkMergePipelineCaches" => entry!(vkMergePipelineCaches),
        "vkCreateComputePipelines" => entry!(vkCreateComputePipelines),
        "vkDestroyPipeline" => entry!(vkDestroyPipeline),
        "vkCreateCommandPool" => entry!(vkCreateCommandPool),
        "vkDestroyCommandPool" => entry!(vkDestroyCommandPool),
        "vkResetCommandPool" => entry!(vkResetCommandPool),
        "vkAllocateCommandBuffers" => entry!(vkAllocateCommandBuffers),
        "vkFreeCommandBuffers" => entry!(vkFreeCommandBuffers),
        "vkBeginCommandBuffer" => entry!(vkBeginCommandBuffer),
        "vkEndCommandBuffer" => entry!(vkEndCommandBuffer),
        "vkResetCommandBuffer" => entry!(vkResetCommandBuffer),
        "vkCmdBindPipeline" => entry!(vkCmdBindPipeline),
        "vkCmdBindDescriptorSets" => entry!(vkCmdBindDescriptorSets),
        "vkCmdPushConstants" => entry!(vkCmdPushConstants),
        "vkCmdDispatch" => entry!(vkCmdDispatch),
        "vkCmdCopyBuffer" => entry!(vkCmdCopyBuffer),
        "vkCmdCopyBuffer2" | "vkCmdCopyBuffer2KHR" => entry!(vkCmdCopyBuffer2),
        "vkCmdFillBuffer" => entry!(vkCmdFillBuffer),
        "vkCmdPipelineBarrier" => entry!(vkCmdPipelineBarrier),
        "vkCmdPipelineBarrier2" | "vkCmdPipelineBarrier2KHR" => entry!(vkCmdPipelineBarrier2),
        "vkCreateQueryPool" => entry!(vkCreateQueryPool),
        "vkDestroyQueryPool" => entry!(vkDestroyQueryPool),
        "vkResetQueryPool" => entry!(vkResetQueryPool),
        "vkCmdResetQueryPool" => entry!(vkCmdResetQueryPool),
        "vkCmdWriteTimestamp" => entry!(vkCmdWriteTimestamp),
        "vkCmdWriteTimestamp2" | "vkCmdWriteTimestamp2KHR" => entry!(vkCmdWriteTimestamp2),
        "vkGetQueryPoolResults" => entry!(vkGetQueryPoolResults),
        "vkQueueSubmit" => entry!(vkQueueSubmit),
        "vkQueueSubmit2" | "vkQueueSubmit2KHR" => entry!(vkQueueSubmit2),
        "vkQueueWaitIdle" => entry!(vkQueueWaitIdle),
        "vkCreateFence" => entry!(vkCreateFence),
        "vkDestroyFence" => entry!(vkDestroyFence),
        "vkWaitForFences" => entry!(vkWaitForFences),
        "vkResetFences" => entry!(vkResetFences),
        "vkGetFenceStatus" => entry!(vkGetFenceStatus),
        "vkCreateSemaphore" => entry!(vkCreateSemaphore),
        "vkDestroySemaphore" => entry!(vkDestroySemaphore),
        "vkGetSemaphoreCounterValue" | "vkGetSemaphoreCounterValueKHR" => entry!(vkGetSemaphoreCounterValue),
        "vkWaitSemaphores" | "vkWaitSemaphoresKHR" => entry!(vkWaitSemaphores),
        "vkSignalSemaphore" | "vkSignalSemaphoreKHR" => entry!(vkSignalSemaphore),
        _ => None,
    }
}

/// Safe helper used by Rust callers (e.g. `apps/zebra`) to confirm whether Satin's
/// real PD53 RTX backend is active or whether simulation is enabled.
pub unsafe fn device_is_simulated(device: VkDevice) -> bool {
    if device.is_null() {
        return true;
    }
    (*(device as *const DeviceObj)).backend.facts().simulated
}

/// Safe helper returning live `VK_EXT_memory_budget` usage from an active `VkDevice`.
pub unsafe fn device_memory_budget(device: VkDevice) -> Option<crate::heap::MemoryBudget> {
    if device.is_null() {
        return None;
    }
    let dev = &*(device as *const DeviceObj);
    Some(dev.allocator.budget(Some(&*dev.backend)))
}

/// Safe helper exposing `SimV3Backend` execution counters for tests.
pub unsafe fn device_backend_stats(device: VkDevice) -> Option<(u32, u32, u64)> {
    if device.is_null() {
        return None;
    }
    let dev = &*(device as *const DeviceObj);
    Some((
        dev.backend.facts().sm_count,
        dev.allocator.slab_count() as u32,
        dev.backend.facts().vram_bytes,
    ))
}

/// Safe helper returning live bytes currently used in the device's 4 MiB internal staging heap.
pub unsafe fn device_internal_heap_used(device: VkDevice) -> Option<u64> {
    if device.is_null() {
        return None;
    }
    Some((*(device as *const DeviceObj)).backend.internal_heap_used())
}
