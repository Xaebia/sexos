// SPDX-License-Identifier: GPL-3.0-only
//! Kaleidoscope WebGL2/WebGPU SPIR-V -> Mesa NVK GPU Bridge (`#![no_std]` + `alloc`).
//!
//! Provides:
//! - **FNV-1a 64-bit shader source hashing** with stage/language domain separation.
//! - **[`NvkPipelineCache`]**: O(1) open-addressing hash cache storing compiled
//!   SPIR-V 1.3 [`GpuShaderPair`] (vertex + fragment) and [`GpuComputeShader`]
//!   payloads so repeated WebGL2/WebGPU draws avoid re-running `naga`.
//! - **[`GpuDispatchPacket`]**: Command representation ready for
//!   `vkCreateShaderModule` / `vkCmdDraw` / `vkCmdDrawIndexed` / `vkCmdDispatch`
//!   on SexOS's Mesa 25.0.3 NVK Vulkan driver (RTX 3070 GA104 / SM86).
//! - **[`GpuBackend`]**: Manages hardware GPU dispatch via [`GpuDriverBridge`]
//!   with transparent fallback to the CPU software rasterizer whenever no
//!   hardware GPU is offered.

use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use naga::ShaderStage;

use crate::spirv::{
    compile_glsl_to_spirv, compile_wgsl_to_spirv, words_to_bytes, SPIRV_MAGIC,
};

// ============================================================================
// 1. FNV-1a 64-bit Shader Source Hashing
// ============================================================================

const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Computes the 64-bit FNV-1a hash of `bytes`.
#[inline]
pub const fn fnv1a_64(bytes: &[u8]) -> u64 {
    fnv1a_64_extend(FNV1A_OFFSET_BASIS, bytes)
}

/// Extends an existing 64-bit FNV-1a hash state with additional `bytes`.
#[inline]
pub const fn fnv1a_64_extend(mut hash: u64, bytes: &[u8]) -> u64 {
    let mut i = 0;
    while i < bytes.len() {
        hash ^= bytes[i] as u64;
        hash = hash.wrapping_mul(FNV1A_PRIME);
        i += 1;
    }
    hash
}

/// Source shading language compiled through `naga` into SPIR-V 1.3.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShaderLanguage {
    /// WebGL2 GLSL ES 300+ / GLSL 450.
    Glsl,
    /// WebGPU WGSL.
    Wgsl,
}

impl ShaderLanguage {
    #[inline]
    const fn domain_tag(self) -> u8 {
        match self {
            Self::Glsl => 0x01,
            Self::Wgsl => 0x02,
        }
    }
}

/// Computes a deterministic 64-bit FNV-1a cache key for a `(vs, fs)` shader pair.
pub fn shader_pair_hash(
    language: ShaderLanguage,
    vs_src: &str,
    vs_entry: &str,
    fs_src: &str,
    fs_entry: &str,
) -> u64 {
    let mut h = FNV1A_OFFSET_BASIS;
    h = fnv1a_64_extend(h, &[0x47, language.domain_tag()]); // 'G' = graphics pair
    h = fnv1a_64_extend(h, vs_entry.as_bytes());
    h = fnv1a_64_extend(h, &[0xFF]);
    h = fnv1a_64_extend(h, vs_src.as_bytes());
    h = fnv1a_64_extend(h, &[0xFF]);
    h = fnv1a_64_extend(h, fs_entry.as_bytes());
    h = fnv1a_64_extend(h, &[0xFF]);
    fnv1a_64_extend(h, fs_src.as_bytes())
}

/// Computes a deterministic 64-bit FNV-1a cache key for a compute shader.
pub fn compute_shader_hash(language: ShaderLanguage, cs_src: &str, cs_entry: &str) -> u64 {
    let mut h = FNV1A_OFFSET_BASIS;
    h = fnv1a_64_extend(h, &[0x43, language.domain_tag()]); // 'C' = compute
    h = fnv1a_64_extend(h, cs_entry.as_bytes());
    h = fnv1a_64_extend(h, &[0xFF]);
    fnv1a_64_extend(h, cs_src.as_bytes())
}

// ============================================================================
// 2. O(1) `#![no_std]` Open-Addressing Hash Table
// ============================================================================

/// Zero-dependency `#![no_std]` open-addressing hash map keyed by `u64` FNV-1a hash.
///
/// Guarantees O(1) amortized lookup and insertion without pulling in `std::collections`.
#[derive(Clone, Debug)]
struct FnvTable<V> {
    slots: Vec<Option<(u64, V)>>,
    len: usize,
}

impl<V: Clone> FnvTable<V> {
    const INITIAL_CAPACITY: usize = 64;

    fn new() -> Self {
        Self {
            slots: vec![None; Self::INITIAL_CAPACITY],
            len: 0,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn get(&self, key: u64) -> Option<&V> {
        let mask = self.slots.len() - 1;
        let mut idx = (key as usize) & mask;
        loop {
            match &self.slots[idx] {
                Some((k, v)) if *k == key => return Some(v),
                Some(_) => idx = (idx + 1) & mask,
                None => return None,
            }
        }
    }

    fn insert(&mut self, key: u64, value: V) {
        // Maintain <= 70% load factor for O(1) probing.
        if (self.len + 1) * 10 >= self.slots.len() * 7 {
            self.grow();
        }
        self.insert_raw(key, value);
    }

    fn insert_raw(&mut self, key: u64, value: V) {
        let mask = self.slots.len() - 1;
        let mut idx = (key as usize) & mask;
        loop {
            match &mut self.slots[idx] {
                Some((k, v)) if *k == key => {
                    *v = value;
                    return;
                }
                Some(_) => idx = (idx + 1) & mask,
                slot @ None => {
                    *slot = Some((key, value));
                    self.len += 1;
                    return;
                }
            }
        }
    }

    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(Self::INITIAL_CAPACITY);
        let old_slots = core::mem::replace(&mut self.slots, vec![None; new_cap]);
        self.len = 0;
        for entry in old_slots.into_iter().flatten() {
            self.insert_raw(entry.0, entry.1);
        }
    }

    fn clear(&mut self) {
        for slot in &mut self.slots {
            *slot = None;
        }
        self.len = 0;
    }
}

// ============================================================================
// 3. SPIR-V Shader Payloads & Dispatch Packets (vkCreateShaderModule / vkCmd*)
// ============================================================================

/// Compiled SPIR-V 1.3 vertex + fragment shader pair ready for `vkCreateShaderModule`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuShaderPair {
    /// FNV-1a 64-bit cache key for this shader pair.
    pub cache_key: u64,
    /// Original shader source language.
    pub language: ShaderLanguage,
    /// Vertex shader entry point name.
    pub vs_entry: String,
    /// Fragment shader entry point name.
    pub fs_entry: String,
    /// SPIR-V 1.3 word stream for the vertex stage (`magic == 0x07230203`).
    pub vs_spirv: Vec<u32>,
    /// SPIR-V 1.3 word stream for the fragment stage (`magic == 0x07230203`).
    pub fs_spirv: Vec<u32>,
}

impl GpuShaderPair {
    /// Vertex SPIR-V bytes in little-endian layout for `VkShaderModuleCreateInfo::pCode`.
    pub fn vs_bytes(&self) -> Vec<u8> {
        words_to_bytes(&self.vs_spirv)
    }

    /// Fragment SPIR-V bytes in little-endian layout for `VkShaderModuleCreateInfo::pCode`.
    pub fn fs_bytes(&self) -> Vec<u8> {
        words_to_bytes(&self.fs_spirv)
    }

    /// Returns `true` if both vertex and fragment streams begin with the SPIR-V magic word.
    #[inline]
    pub fn is_valid_spirv(&self) -> bool {
        self.vs_spirv.first().copied() == Some(SPIRV_MAGIC)
            && self.fs_spirv.first().copied() == Some(SPIRV_MAGIC)
    }
}

/// Compiled SPIR-V 1.3 compute shader ready for `vkCreateShaderModule`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuComputeShader {
    /// FNV-1a 64-bit cache key for this compute shader.
    pub cache_key: u64,
    /// Original shader source language.
    pub language: ShaderLanguage,
    /// Compute shader entry point name.
    pub cs_entry: String,
    /// SPIR-V 1.3 word stream for the compute stage (`magic == 0x07230203`).
    pub cs_spirv: Vec<u32>,
}

impl GpuComputeShader {
    /// Compute SPIR-V bytes in little-endian layout for `VkShaderModuleCreateInfo::pCode`.
    pub fn cs_bytes(&self) -> Vec<u8> {
        words_to_bytes(&self.cs_spirv)
    }

    /// Returns `true` if the compute stream begins with the SPIR-V magic word.
    #[inline]
    pub fn is_valid_spirv(&self) -> bool {
        self.cs_spirv.first().copied() == Some(SPIRV_MAGIC)
    }
}

/// Vulkan command payload carried by [`GpuDispatchPacket`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuDispatchKind {
    /// Non-indexed graphics draw (`vkCmdDraw`).
    Draw {
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    /// Indexed graphics draw (`vkCmdDrawIndexed`).
    DrawIndexed {
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    },
    /// Compute workgroup dispatch (`vkCmdDispatch`).
    Compute {
        workgroups_x: u32,
        workgroups_y: u32,
        workgroups_z: u32,
    },
}

/// Self-contained GPU draw/compute packet targeting Mesa 25.0.3 NVK (`vkCmdDraw` / `vkCmdDispatch`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuDispatchPacket {
    /// FNV-1a cache key referencing a cached [`GpuShaderPair`] or [`GpuComputeShader`].
    pub pipeline_key: u64,
    /// Draw or compute command parameters.
    pub kind: GpuDispatchKind,
    /// Backing pixel viewport `[x, y, width, height]` (ignored for compute packets).
    pub viewport: [u32; 4],
    /// Optional push-constant byte payload (Vulkan 1.3 guarantees at least 128 bytes).
    pub push_constants: Vec<u8>,
    /// Optional RGBA8 clear color applied before the draw pass.
    pub clear_color: Option<[u8; 4]>,
    /// Whether depth testing is enabled for graphics draws.
    pub depth_test: bool,
}

impl GpuDispatchPacket {
    /// Constructs a `vkCmdDraw` packet.
    pub fn draw(
        pipeline_key: u64,
        vertex_count: u32,
        instance_count: u32,
        viewport: [u32; 4],
    ) -> Self {
        Self {
            pipeline_key,
            kind: GpuDispatchKind::Draw {
                vertex_count,
                instance_count,
                first_vertex: 0,
                first_instance: 0,
            },
            viewport,
            push_constants: Vec::new(),
            clear_color: None,
            depth_test: true,
        }
    }

    /// Constructs a `vkCmdDrawIndexed` packet.
    pub fn draw_indexed(
        pipeline_key: u64,
        index_count: u32,
        instance_count: u32,
        viewport: [u32; 4],
    ) -> Self {
        Self {
            pipeline_key,
            kind: GpuDispatchKind::DrawIndexed {
                index_count,
                instance_count,
                first_index: 0,
                vertex_offset: 0,
                first_instance: 0,
            },
            viewport,
            push_constants: Vec::new(),
            clear_color: None,
            depth_test: true,
        }
    }

    /// Constructs a `vkCmdDispatch` compute packet.
    pub fn compute(
        pipeline_key: u64,
        workgroups_x: u32,
        workgroups_y: u32,
        workgroups_z: u32,
    ) -> Self {
        Self {
            pipeline_key,
            kind: GpuDispatchKind::Compute {
                workgroups_x,
                workgroups_y,
                workgroups_z,
            },
            viewport: [0, 0, 0, 0],
            push_constants: Vec::new(),
            clear_color: None,
            depth_test: false,
        }
    }

    /// Returns `true` if this packet is a compute dispatch (`vkCmdDispatch`).
    #[inline]
    pub const fn is_compute(&self) -> bool {
        matches!(self.kind, GpuDispatchKind::Compute { .. })
    }
}

// ============================================================================
// 4. NvkPipelineCache (O(1) SPIR-V Cache)
// ============================================================================

/// O(1) FNV-1a-keyed SPIR-V pipeline cache for Kaleidoscope WebGL2 & WebGPU shaders.
///
/// Repeated draws with identical shader sources hit the cache in O(1) without
/// re-invoking `naga`'s parser, validator, or SPIR-V writer.
#[derive(Clone, Debug)]
pub struct NvkPipelineCache {
    graphics: FnvTable<Arc<GpuShaderPair>>,
    compute: FnvTable<Arc<GpuComputeShader>>,
    compiled_shaders: u64,
    cache_hits: u64,
    cache_misses: u64,
}

impl Default for NvkPipelineCache {
    fn default() -> Self {
        Self::new()
    }
}

impl NvkPipelineCache {
    /// Creates an empty SPIR-V pipeline cache.
    pub fn new() -> Self {
        Self {
            graphics: FnvTable::new(),
            compute: FnvTable::new(),
            compiled_shaders: 0,
            cache_hits: 0,
            cache_misses: 0,
        }
    }

    /// Compiles or fetches a cached GLSL vertex+fragment [`GpuShaderPair`].
    ///
    /// Returns `(pair, cache_hit)` where `cache_hit == true` means `naga` was skipped.
    pub fn get_or_compile_glsl_pair(
        &mut self,
        vs_src: &str,
        fs_src: &str,
    ) -> Result<(Arc<GpuShaderPair>, bool), String> {
        let key = shader_pair_hash(ShaderLanguage::Glsl, vs_src, "main", fs_src, "main");
        if let Some(cached) = self.graphics.get(key) {
            self.cache_hits += 1;
            return Ok((Arc::clone(cached), true));
        }

        let vs_spirv = compile_glsl_to_spirv(vs_src, ShaderStage::Vertex)?;
        let fs_spirv = compile_glsl_to_spirv(fs_src, ShaderStage::Fragment)?;
        let pair = Arc::new(GpuShaderPair {
            cache_key: key,
            language: ShaderLanguage::Glsl,
            vs_entry: String::from("main"),
            fs_entry: String::from("main"),
            vs_spirv,
            fs_spirv,
        });
        self.graphics.insert(key, Arc::clone(&pair));
        self.compiled_shaders += 2;
        self.cache_misses += 1;
        Ok((pair, false))
    }

    /// Compiles or fetches a cached WGSL vertex+fragment [`GpuShaderPair`].
    ///
    /// Returns `(pair, cache_hit)` where `cache_hit == true` means `naga` was skipped.
    pub fn get_or_compile_wgsl_pair(
        &mut self,
        vs_src: &str,
        vs_entry: &str,
        fs_src: &str,
        fs_entry: &str,
    ) -> Result<(Arc<GpuShaderPair>, bool), String> {
        let key = shader_pair_hash(ShaderLanguage::Wgsl, vs_src, vs_entry, fs_src, fs_entry);
        if let Some(cached) = self.graphics.get(key) {
            self.cache_hits += 1;
            return Ok((Arc::clone(cached), true));
        }

        let vs_spirv = compile_wgsl_to_spirv(vs_src, ShaderStage::Vertex, vs_entry)?;
        let fs_spirv = compile_wgsl_to_spirv(fs_src, ShaderStage::Fragment, fs_entry)?;
        let pair = Arc::new(GpuShaderPair {
            cache_key: key,
            language: ShaderLanguage::Wgsl,
            vs_entry: String::from(vs_entry),
            fs_entry: String::from(fs_entry),
            vs_spirv,
            fs_spirv,
        });
        self.graphics.insert(key, Arc::clone(&pair));
        self.compiled_shaders += 2;
        self.cache_misses += 1;
        Ok((pair, false))
    }

    /// Compiles or fetches a cached WGSL compute [`GpuComputeShader`].
    ///
    /// Returns `(shader, cache_hit)` where `cache_hit == true` means `naga` was skipped.
    pub fn get_or_compile_wgsl_compute(
        &mut self,
        cs_src: &str,
        cs_entry: &str,
    ) -> Result<(Arc<GpuComputeShader>, bool), String> {
        let key = compute_shader_hash(ShaderLanguage::Wgsl, cs_src, cs_entry);
        if let Some(cached) = self.compute.get(key) {
            self.cache_hits += 1;
            return Ok((Arc::clone(cached), true));
        }

        let cs_spirv = compile_wgsl_to_spirv(cs_src, ShaderStage::Compute, cs_entry)?;
        let shader = Arc::new(GpuComputeShader {
            cache_key: key,
            language: ShaderLanguage::Wgsl,
            cs_entry: String::from(cs_entry),
            cs_spirv,
        });
        self.compute.insert(key, Arc::clone(&shader));
        self.compiled_shaders += 1;
        self.cache_misses += 1;
        Ok((shader, false))
    }

    /// Compiles or fetches a cached GLSL compute [`GpuComputeShader`].
    ///
    /// Returns `(shader, cache_hit)` where `cache_hit == true` means `naga` was skipped.
    pub fn get_or_compile_glsl_compute(
        &mut self,
        cs_src: &str,
    ) -> Result<(Arc<GpuComputeShader>, bool), String> {
        let key = compute_shader_hash(ShaderLanguage::Glsl, cs_src, "main");
        if let Some(cached) = self.compute.get(key) {
            self.cache_hits += 1;
            return Ok((Arc::clone(cached), true));
        }

        let cs_spirv = compile_glsl_to_spirv(cs_src, ShaderStage::Compute)?;
        let shader = Arc::new(GpuComputeShader {
            cache_key: key,
            language: ShaderLanguage::Glsl,
            cs_entry: String::from("main"),
            cs_spirv,
        });
        self.compute.insert(key, Arc::clone(&shader));
        self.compiled_shaders += 1;
        self.cache_misses += 1;
        Ok((shader, false))
    }

    /// O(1) lookup of a cached graphics shader pair by FNV-1a key.
    #[inline]
    pub fn get_graphics_pair(&self, cache_key: u64) -> Option<Arc<GpuShaderPair>> {
        self.graphics.get(cache_key).map(Arc::clone)
    }

    /// O(1) lookup of a cached compute shader by FNV-1a key.
    #[inline]
    pub fn get_compute_shader(&self, cache_key: u64) -> Option<Arc<GpuComputeShader>> {
        self.compute.get(cache_key).map(Arc::clone)
    }

    /// Total number of individual SPIR-V shader stages compiled via `naga`.
    #[inline]
    pub const fn compiled_shaders(&self) -> u64 {
        self.compiled_shaders
    }

    /// Total number of O(1) SPIR-V cache hits.
    #[inline]
    pub const fn cache_hits(&self) -> u64 {
        self.cache_hits
    }

    /// Total number of SPIR-V cache misses (pipeline compilations).
    #[inline]
    pub const fn cache_misses(&self) -> u64 {
        self.cache_misses
    }

    /// Number of cached graphics `(vs, fs)` shader pairs.
    #[inline]
    pub fn graphics_len(&self) -> usize {
        self.graphics.len()
    }

    /// Number of cached compute shaders.
    #[inline]
    pub fn compute_len(&self) -> usize {
        self.compute.len()
    }

    /// Evicts all cached SPIR-V entries (e.g. on context loss / device reset).
    pub fn clear(&mut self) {
        self.graphics.clear();
        self.compute.clear();
    }
}

// ============================================================================
// 5. GpuBackend & Transparent CPU Fallback
// ============================================================================

/// Active execution backend for Kaleidoscope 3D rendering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuBackendKind {
    /// Pure-Rust CPU software rasterizer (default when no hardware GPU is offered).
    SoftwareCpu,
    /// SexOS Mesa 25.0.3 NVK Vulkan driver (`vkCreateShaderModule` / `vkCmdDraw` / `vkCmdDispatch`).
    MesaNvk,
}

/// Identifying metadata for an attached hardware GPU / driver.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuDeviceInfo {
    pub driver_name: String,
    pub device_name: String,
    pub spirv_version: (u8, u8),
}

impl GpuDeviceInfo {
    /// Preset metadata for SexOS's reference Mesa 25.0.3 NVK RTX 3070 (GA104) target.
    pub fn mesa_nvk_rtx3070() -> Self {
        Self {
            driver_name: String::from("Mesa 25.0.3 NVK"),
            device_name: String::from("NVIDIA GeForce RTX 3070 (GA104 / SM86)"),
            spirv_version: (1, 3),
        }
    }
}

/// Result of attempting to submit a [`GpuDispatchPacket`] to [`GpuBackend`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuSubmitOutcome {
    /// Executed on the hardware GPU driver (`vkCmdDraw` / `vkCmdDispatch`).
    ExecutedOnGpu { packet_count: usize },
    /// Transparently fell back to the CPU software rasterizer.
    FallbackToCpu { reason: &'static str },
}

/// Hardware Vulkan/NVK driver sink implemented by SexOS's GPU runtime.
pub trait GpuDriverBridge: core::fmt::Debug {
    /// Returns driver & device metadata.
    fn device_info(&self) -> GpuDeviceInfo;

    /// Uploads a compiled SPIR-V graphics pair (`vkCreateShaderModule` x2).
    fn upload_graphics_shaders(&mut self, pair: &GpuShaderPair) -> Result<(), String>;

    /// Uploads a compiled SPIR-V compute shader (`vkCreateShaderModule`).
    fn upload_compute_shader(&mut self, shader: &GpuComputeShader) -> Result<(), String>;

    /// Submits a validated draw or compute dispatch packet (`vkCmdDraw*` / `vkCmdDispatch`).
    fn submit_packet(&mut self, packet: &GpuDispatchPacket) -> Result<(), String>;
}

/// Unified GPU/CPU backend holding the O(1) [`NvkPipelineCache`] and pending
/// [`GpuDispatchPacket`] queue with transparent fallback to the CPU software rasterizer.
#[derive(Clone, Debug)]
pub struct GpuBackend {
    kind: GpuBackendKind,
    device_info: Option<GpuDeviceInfo>,
    cache: NvkPipelineCache,
    pending_packets: Vec<GpuDispatchPacket>,
    gpu_dispatches: u64,
    cpu_fallbacks: u64,
}

impl Default for GpuBackend {
    fn default() -> Self {
        Self::software_fallback()
    }
}

impl GpuBackend {
    /// Creates a backend in transparent CPU software-rasterizer fallback mode.
    pub fn software_fallback() -> Self {
        Self {
            kind: GpuBackendKind::SoftwareCpu,
            device_info: None,
            cache: NvkPipelineCache::new(),
            pending_packets: Vec::new(),
            gpu_dispatches: 0,
            cpu_fallbacks: 0,
        }
    }

    /// Creates a backend targeting SexOS's Mesa 25.0.3 NVK driver.
    pub fn mesa_nvk(device_info: GpuDeviceInfo) -> Self {
        Self {
            kind: GpuBackendKind::MesaNvk,
            device_info: Some(device_info),
            cache: NvkPipelineCache::new(),
            pending_packets: Vec::new(),
            gpu_dispatches: 0,
            cpu_fallbacks: 0,
        }
    }

    #[inline]
    pub const fn kind(&self) -> GpuBackendKind {
        self.kind
    }

    #[inline]
    pub fn is_hardware_gpu(&self) -> bool {
        self.kind == GpuBackendKind::MesaNvk
    }

    #[inline]
    pub fn device_info(&self) -> Option<&GpuDeviceInfo> {
        self.device_info.as_ref()
    }

    /// Switches to Mesa NVK hardware mode while preserving the existing SPIR-V cache.
    pub fn enable_mesa_nvk(&mut self, device_info: GpuDeviceInfo) {
        self.kind = GpuBackendKind::MesaNvk;
        self.device_info = Some(device_info);
    }

    /// Switches back to transparent CPU software fallback while preserving the SPIR-V cache.
    pub fn fallback_to_software(&mut self) {
        self.kind = GpuBackendKind::SoftwareCpu;
        self.device_info = None;
    }

    #[inline]
    pub const fn cache(&self) -> &NvkPipelineCache {
        &self.cache
    }

    #[inline]
    pub fn cache_mut(&mut self) -> &mut NvkPipelineCache {
        &mut self.cache
    }

    #[inline]
    pub fn pending_packets(&self) -> &[GpuDispatchPacket] {
        &self.pending_packets
    }

    #[inline]
    pub const fn gpu_dispatches(&self) -> u64 {
        self.gpu_dispatches
    }

    #[inline]
    pub const fn cpu_fallbacks(&self) -> u64 {
        self.cpu_fallbacks
    }

    /// Validates that `packet.pipeline_key` exists in the SPIR-V cache for the packet's stage.
    fn validate_packet_pipeline(&self, packet: &GpuDispatchPacket) -> Result<(), String> {
        if packet.is_compute() {
            if self.cache.get_compute_shader(packet.pipeline_key).is_none() {
                return Err(format!(
                    "compute pipeline key {:#018x} not found in NvkPipelineCache",
                    packet.pipeline_key
                ));
            }
        } else if self.cache.get_graphics_pair(packet.pipeline_key).is_none() {
            return Err(format!(
                "graphics pipeline key {:#018x} not found in NvkPipelineCache",
                packet.pipeline_key
            ));
        }
        Ok(())
    }

    /// Enqueues a validated [`GpuDispatchPacket`] for batched submission via [`Self::flush_to_driver`].
    pub fn enqueue_packet(&mut self, packet: GpuDispatchPacket) -> Result<(), String> {
        self.validate_packet_pipeline(&packet)?;
        self.pending_packets.push(packet);
        Ok(())
    }

    /// Submits a single [`GpuDispatchPacket`] immediately, uploading its cached SPIR-V
    /// module(s) if needed, or transparently falling back to CPU when no hardware GPU is offered.
    pub fn submit_packet(
        &mut self,
        packet: GpuDispatchPacket,
        driver: Option<&mut dyn GpuDriverBridge>,
    ) -> Result<GpuSubmitOutcome, String> {
        self.validate_packet_pipeline(&packet)?;
        if self.kind != GpuBackendKind::MesaNvk {
            self.cpu_fallbacks += 1;
            return Ok(GpuSubmitOutcome::FallbackToCpu {
                reason: "software CPU backend active",
            });
        }
        let Some(drv) = driver else {
            self.cpu_fallbacks += 1;
            return Ok(GpuSubmitOutcome::FallbackToCpu {
                reason: "no hardware GPU driver attached",
            });
        };

        if packet.is_compute() {
            if let Some(cs) = self.cache.get_compute_shader(packet.pipeline_key) {
                drv.upload_compute_shader(&cs)?;
            }
        } else if let Some(pair) = self.cache.get_graphics_pair(packet.pipeline_key) {
            drv.upload_graphics_shaders(&pair)?;
        }
        drv.submit_packet(&packet)?;
        self.gpu_dispatches += 1;
        Ok(GpuSubmitOutcome::ExecutedOnGpu { packet_count: 1 })
    }

    /// Flushes all enqueued [`GpuDispatchPacket`]s to `driver`, or transparently falls back
    /// to CPU when running in software mode or without an attached hardware GPU driver.
    pub fn flush_to_driver(
        &mut self,
        driver: Option<&mut dyn GpuDriverBridge>,
    ) -> Result<GpuSubmitOutcome, String> {
        let packets = core::mem::take(&mut self.pending_packets);
        if packets.is_empty() {
            return Ok(GpuSubmitOutcome::ExecutedOnGpu { packet_count: 0 });
        }
        if self.kind != GpuBackendKind::MesaNvk {
            self.cpu_fallbacks += packets.len() as u64;
            return Ok(GpuSubmitOutcome::FallbackToCpu {
                reason: "software CPU backend active",
            });
        }
        let Some(drv) = driver else {
            self.cpu_fallbacks += packets.len() as u64;
            return Ok(GpuSubmitOutcome::FallbackToCpu {
                reason: "no hardware GPU driver attached",
            });
        };

        for packet in &packets {
            if packet.is_compute() {
                if let Some(cs) = self.cache.get_compute_shader(packet.pipeline_key) {
                    drv.upload_compute_shader(&cs)?;
                }
            } else if let Some(pair) = self.cache.get_graphics_pair(packet.pipeline_key) {
                drv.upload_graphics_shaders(&pair)?;
            }
            drv.submit_packet(packet)?;
        }
        let count = packets.len();
        self.gpu_dispatches += count as u64;
        Ok(GpuSubmitOutcome::ExecutedOnGpu {
            packet_count: count,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_GLSL_VS: &str =
        "#version 450\nvoid main() { gl_Position = vec4(0.0, 0.0, 0.0, 1.0); }\n";
    const SAMPLE_GLSL_FS: &str =
        "#version 450\nlayout(location = 0) out vec4 o;\nvoid main() { o = vec4(1.0, 0.5, 0.25, 1.0); }\n";
    const SAMPLE_WGSL_GFX: &str = r#"
        @vertex
        fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
            return vec4<f32>(f32(vid), 0.0, 0.0, 1.0);
        }
        @fragment
        fn fs_main() -> @location(0) vec4<f32> {
            return vec4<f32>(0.2, 0.8, 1.0, 1.0);
        }
    "#;
    const SAMPLE_WGSL_COMPUTE: &str = r#"
        @group(0) @binding(0) var<storage, read_write> data: array<u32>;
        @compute @workgroup_size(64)
        fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
            data[gid.x] = data[gid.x] + 1u;
        }
    "#;

    #[derive(Debug, Default)]
    struct MockNvkDriver {
        uploaded_graphics: Vec<u64>,
        uploaded_compute: Vec<u64>,
        submitted_packets: Vec<GpuDispatchPacket>,
    }

    impl GpuDriverBridge for MockNvkDriver {
        fn device_info(&self) -> GpuDeviceInfo {
            GpuDeviceInfo::mesa_nvk_rtx3070()
        }

        fn upload_graphics_shaders(&mut self, pair: &GpuShaderPair) -> Result<(), String> {
            if !pair.is_valid_spirv() {
                return Err(String::from("invalid SPIR-V header"));
            }
            self.uploaded_graphics.push(pair.cache_key);
            Ok(())
        }

        fn upload_compute_shader(&mut self, shader: &GpuComputeShader) -> Result<(), String> {
            if !shader.is_valid_spirv() {
                return Err(String::from("invalid compute SPIR-V header"));
            }
            self.uploaded_compute.push(shader.cache_key);
            Ok(())
        }

        fn submit_packet(&mut self, packet: &GpuDispatchPacket) -> Result<(), String> {
            self.submitted_packets.push(packet.clone());
            Ok(())
        }
    }

    #[test]
    fn fnv1a_hash_is_deterministic_and_domain_separated() {
        let k_glsl = shader_pair_hash(
            ShaderLanguage::Glsl,
            SAMPLE_GLSL_VS,
            "main",
            SAMPLE_GLSL_FS,
            "main",
        );
        let k_glsl_repeat = shader_pair_hash(
            ShaderLanguage::Glsl,
            SAMPLE_GLSL_VS,
            "main",
            SAMPLE_GLSL_FS,
            "main",
        );
        let k_wgsl = shader_pair_hash(
            ShaderLanguage::Wgsl,
            SAMPLE_GLSL_VS,
            "main",
            SAMPLE_GLSL_FS,
            "main",
        );
        let k_cs = compute_shader_hash(ShaderLanguage::Wgsl, SAMPLE_WGSL_COMPUTE, "cs_main");

        assert_eq!(k_glsl, k_glsl_repeat);
        assert_ne!(k_glsl, k_wgsl, "GLSL and WGSL keys must be domain-separated");
        assert_ne!(k_glsl, k_cs);
    }

    #[test]
    fn pipeline_cache_hits_in_o1_for_repeated_glsl_wgsl_and_compute_draws() {
        let mut cache = NvkPipelineCache::new();

        // First GLSL compile -> miss, compiles 2 SPIR-V modules (VS + FS).
        let (glsl_pair_1, hit_1) = cache
            .get_or_compile_glsl_pair(SAMPLE_GLSL_VS, SAMPLE_GLSL_FS)
            .unwrap();
        assert!(!hit_1);
        assert!(glsl_pair_1.is_valid_spirv());
        assert_eq!(glsl_pair_1.vs_bytes().len(), glsl_pair_1.vs_spirv.len() * 4);
        assert_eq!(glsl_pair_1.fs_bytes().len(), glsl_pair_1.fs_spirv.len() * 4);
        assert_eq!(cache.compiled_shaders(), 2);
        assert_eq!(cache.cache_hits(), 0);
        assert_eq!(cache.cache_misses(), 1);

        // Repeated GLSL draw -> O(1) cache hit without re-running naga.
        let (glsl_pair_2, hit_2) = cache
            .get_or_compile_glsl_pair(SAMPLE_GLSL_VS, SAMPLE_GLSL_FS)
            .unwrap();
        assert!(hit_2);
        assert!(Arc::ptr_eq(&glsl_pair_1, &glsl_pair_2));
        assert_eq!(cache.compiled_shaders(), 2);
        assert_eq!(cache.cache_hits(), 1);

        // WGSL graphics pair: miss then hit.
        let (wgsl_pair, hit_w1) = cache
            .get_or_compile_wgsl_pair(SAMPLE_WGSL_GFX, "vs_main", SAMPLE_WGSL_GFX, "fs_main")
            .unwrap();
        assert!(!hit_w1);
        assert!(wgsl_pair.is_valid_spirv());
        assert_eq!(wgsl_pair.vs_spirv[1], 0x0001_0300, "SPIR-V 1.3");
        let (wgsl_pair_2, hit_w2) = cache
            .get_or_compile_wgsl_pair(SAMPLE_WGSL_GFX, "vs_main", SAMPLE_WGSL_GFX, "fs_main")
            .unwrap();
        assert!(hit_w2);
        assert!(Arc::ptr_eq(&wgsl_pair, &wgsl_pair_2));
        assert_eq!(cache.graphics_len(), 2);
        assert_eq!(cache.compiled_shaders(), 4);
        assert_eq!(cache.cache_hits(), 2);

        // WGSL compute shader: miss then hit.
        let (cs_1, hit_c1) = cache
            .get_or_compile_wgsl_compute(SAMPLE_WGSL_COMPUTE, "cs_main")
            .unwrap();
        assert!(!hit_c1);
        assert!(cs_1.is_valid_spirv());
        assert_eq!(cs_1.cs_bytes().len(), cs_1.cs_spirv.len() * 4);
        let (cs_2, hit_c2) = cache
            .get_or_compile_wgsl_compute(SAMPLE_WGSL_COMPUTE, "cs_main")
            .unwrap();
        assert!(hit_c2);
        assert!(Arc::ptr_eq(&cs_1, &cs_2));
        assert_eq!(cache.compute_len(), 1);
        assert_eq!(cache.compiled_shaders(), 5);
        assert_eq!(cache.cache_hits(), 3);
    }

    #[test]
    fn fnv_table_grows_cleanly_beyond_initial_capacity() {
        let mut table: FnvTable<u64> = FnvTable::new();
        for i in 0u64..200 {
            let key = fnv1a_64(&i.to_le_bytes());
            table.insert(key, i * 10);
        }
        assert_eq!(table.len(), 200);
        for i in 0u64..200 {
            let key = fnv1a_64(&i.to_le_bytes());
            assert_eq!(table.get(key), Some(&(i * 10)));
        }
    }

    #[test]
    fn gpu_backend_dispatches_to_nvk_and_falls_back_transparently_to_cpu() {
        let mut backend = GpuBackend::software_fallback();
        let (pair, _) = backend
            .cache_mut()
            .get_or_compile_glsl_pair(SAMPLE_GLSL_VS, SAMPLE_GLSL_FS)
            .unwrap();
        let (cs, _) = backend
            .cache_mut()
            .get_or_compile_wgsl_compute(SAMPLE_WGSL_COMPUTE, "cs_main")
            .unwrap();

        let draw_pkt = GpuDispatchPacket::draw(pair.cache_key, 3, 1, [0, 0, 1280, 720]);
        let compute_pkt = GpuDispatchPacket::compute(cs.cache_key, 8, 1, 1);

        // SoftwareCpu mode transparently falls back to CPU rasterizer.
        let outcome = backend.submit_packet(draw_pkt.clone(), None).unwrap();
        assert!(matches!(outcome, GpuSubmitOutcome::FallbackToCpu { .. }));
        assert_eq!(backend.cpu_fallbacks(), 1);
        assert_eq!(backend.gpu_dispatches(), 0);

        // Enable Mesa NVK, but with no driver offered -> still transparent CPU fallback.
        backend.enable_mesa_nvk(GpuDeviceInfo::mesa_nvk_rtx3070());
        assert!(backend.is_hardware_gpu());
        let outcome_no_drv = backend.submit_packet(draw_pkt.clone(), None).unwrap();
        assert!(matches!(
            outcome_no_drv,
            GpuSubmitOutcome::FallbackToCpu { .. }
        ));
        assert_eq!(backend.cpu_fallbacks(), 2);

        // Attach MockNvkDriver -> executes vkCreateShaderModule + vkCmdDraw + vkCmdDispatch.
        let mut driver = MockNvkDriver::default();
        backend.enqueue_packet(draw_pkt.clone()).unwrap();
        backend.enqueue_packet(compute_pkt.clone()).unwrap();
        let flushed = backend.flush_to_driver(Some(&mut driver)).unwrap();
        assert_eq!(flushed, GpuSubmitOutcome::ExecutedOnGpu { packet_count: 2 });
        assert_eq!(backend.gpu_dispatches(), 2);
        assert_eq!(driver.uploaded_graphics, vec![pair.cache_key]);
        assert_eq!(driver.uploaded_compute, vec![cs.cache_key]);
        assert_eq!(driver.submitted_packets.len(), 2);

        // Unknown pipeline key is rejected cleanly.
        let bad_pkt = GpuDispatchPacket::draw(0xDEAD_BEEF, 3, 1, [0, 0, 64, 64]);
        assert!(backend.submit_packet(bad_pkt, Some(&mut driver)).is_err());
    }
}
