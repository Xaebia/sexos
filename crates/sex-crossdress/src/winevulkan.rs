// SPDX-License-Identifier: GPL-3.0-only
//! WineVulkan (`winevulkan.dll` / `vulkan-1.dll`) guest->host Vulkan 1.3 + WSI thunking.
//!
//! Bridges DXVK (`dxgi.dll`, `d3d9.dll`, `d3d11.dll`), `vkd3d-proton` (`d3d12.dll`),
//! and native Win32 Vulkan callers running inside a Drag cell to host `libvulkan_sexos`
//! and `sex_app::Window`:
//! - Executable trampoline stubs (`VK_TRAMP_VA`, `Access::USER_RX`) executing
//!   `mov eax, VK_CALL | id; out 0xE0, eax; ret` (zero `WRPKRU` instructions);
//! - Bidirectional dispatchable (`VK_ICD_LOADER_MAGIC = 0x01CDC0DE`) &
//!   non-dispatchable handle translation via `HandleMap`;
//! - Extension translation (`VK_KHR_win32_surface` <-> `VK_SEXOS_surface`), full
//!   Vulkan 1.3 + DXVK 2.x + vkd3d-proton extension advertisement;
//! - `vkCreateWin32SurfaceKHR` -> `WindowManager::surface_for_hwnd` -> `VK_SEXOS_surface`;
//! - `vkCreateSwapchainKHR` / `vkAcquireNextImageKHR` / `vkQueuePresentKHR` forwarding
//!   to host `VulkanBackend` / `Host::present_surface`;
//! - `WINEVULKAN_UNIXLIB = 0x5E05_0002` `__wine_unix_call` dispatch + PE32+ stub DLL
//!   image builder (`build_trampoline_dll`).

use crate::cell::{self, Access, Cell, PAGE};
use crate::process::{Host, WinProcess};
use crate::window::win64_arg;
use alloc::collections::{BTreeMap, VecDeque};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use sex_pdx::vm::Regs;

pub const WINEVULKAN_UNIXLIB: u64 = 0x5E05_0002;

/// Guest RW page region holding dispatchable handle blocks (`[0x01CDC0DE, token]`).
pub const VK_HANDLE_VA: u64 = 0x0000_7FF7_FFD2_0000;
const VK_HANDLE_PAGES: u64 = 4;

/// Guest RX page region holding Vulkan thunk trampolines (`VK_CALL | entry_id`).
pub const VK_TRAMP_VA: u64 = 0x0000_7FF7_FFD0_0000;
const VK_TRAMP_STRIDE: u64 = 16;
const VK_TRAMP_PAGES: u64 = 4;

/// Standard Khronos / Wine ICD loader magic checked at `*(uintptr_t*)handle`.
pub const VK_ICD_LOADER_MAGIC: u64 = 0x01CD_C0DE;

/// Vulkan API version 1.3.290.
pub const VK_API_VERSION_1_3: u32 = (1 << 22) | (3 << 12) | 290;

pub const VK_SUCCESS: i32 = 0;
pub const VK_NOT_READY: i32 = 1;
pub const VK_SUBOPTIMAL_KHR: i32 = 1000001003;
pub const VK_ERROR_OUT_OF_HOST_MEMORY: i32 = -1;
pub const VK_ERROR_INITIALIZATION_FAILED: i32 = -3;
pub const VK_ERROR_DEVICE_LOST: i32 = -4;
pub const VK_ERROR_EXTENSION_NOT_PRESENT: i32 = -7;
pub const VK_ERROR_INCOMPATIBLE_DRIVER: i32 = -9;
pub const VK_ERROR_SURFACE_LOST_KHR: i32 = -1000000000;
pub const VK_ERROR_OUT_OF_DATE_KHR: i32 = -1000001004;

pub const VK_FORMAT_B8G8R8A8_UNORM: u32 = 44;
pub const VK_FORMAT_B8G8R8A8_SRGB: u32 = 50;
pub const VK_FORMAT_R8G8B8A8_UNORM: u32 = 37;
pub const VK_COLOR_SPACE_SRGB_NONLINEAR_KHR: u32 = 0;
pub const VK_PRESENT_MODE_IMMEDIATE_KHR: u32 = 0;
pub const VK_PRESENT_MODE_MAILBOX_KHR: u32 = 1;
pub const VK_PRESENT_MODE_FIFO_KHR: u32 = 2;
pub const VK_PRESENT_MODE_FIFO_RELAXED_KHR: u32 = 3;
pub const TARGET_FRAME_US: u64 = 16_667;

/// Zero-alloc swapchain frame-pacing telemetry for DXVK/vkd3d-proton workloads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DxvkFrameTelemetry {
    pub frames_presented: u64,
    pub on_budget_frames: u64,
    pub fifo_presents: u64,
    pub mailbox_presents: u64,
    pub mailbox_supersedes: u64,
    pub starved_acquires: u64,
    pub dropped_input_events: u64,
    pub last_frame_us: u64,
    pub avg_frame_us: u64,
    pub max_frame_us: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct DxvkPacer {
    pub telemetry: DxvkFrameTelemetry,
    pub target_frame_us: u64,
    last_present_us: u64,
    next_deadline_us: u64,
    total_frame_us: u64,
    last_mode: u32,
}

impl Default for DxvkPacer {
    fn default() -> Self {
        Self {
            telemetry: DxvkFrameTelemetry::default(),
            target_frame_us: TARGET_FRAME_US,
            last_present_us: 0,
            next_deadline_us: 0,
            total_frame_us: 0,
            last_mode: 0,
        }
    }
}

impl DxvkPacer {
    pub fn set_refresh_hz(&mut self, hz: u32) {
        if hz > 0 {
            self.target_frame_us = (1_000_000 / hz.clamp(1, 360)) as u64;
        }
    }

    pub fn record_present(&mut self, present_mode: u32, now_us: u64, superseded: bool) -> u64 {
        let budget_us = if self.target_frame_us == 0 {
            TARGET_FRAME_US
        } else {
            self.target_frame_us
        };
        self.last_mode = present_mode;
        let mut wait_us = 0u64;
        if self.telemetry.frames_presented > 0 {
            let effective_now = if present_mode == VK_PRESENT_MODE_FIFO_KHR {
                if now_us < self.next_deadline_us {
                    wait_us = self.next_deadline_us - now_us;
                }
                now_us.max(self.next_deadline_us)
            } else {
                now_us
            };
            let delta = effective_now.saturating_sub(self.last_present_us);
            self.telemetry.last_frame_us = delta;
            self.total_frame_us = self.total_frame_us.saturating_add(delta);
            self.telemetry.avg_frame_us = self.total_frame_us / self.telemetry.frames_presented;
            if delta > self.telemetry.max_frame_us {
                self.telemetry.max_frame_us = delta;
            }
            if delta <= budget_us {
                self.telemetry.on_budget_frames += 1;
            }
            self.last_present_us = effective_now;
            self.next_deadline_us = effective_now.saturating_add(budget_us);
        } else {
            self.last_present_us = now_us;
            self.next_deadline_us = now_us.saturating_add(budget_us);
        }
        self.telemetry.frames_presented += 1;
        if present_mode == VK_PRESENT_MODE_MAILBOX_KHR {
            self.telemetry.mailbox_presents += 1;
            if superseded {
                self.telemetry.mailbox_supersedes += 1;
            }
        } else if present_mode == VK_PRESENT_MODE_FIFO_KHR {
            self.telemetry.fifo_presents += 1;
        }
        wait_us
    }
}

/// Instance extensions exposed to Win32 / Wine / DXVK guests.
pub const INSTANCE_EXTENSIONS: &[(&str, u32)] = &[
    ("VK_KHR_surface", 25),
    ("VK_KHR_win32_surface", 6),
    ("VK_SEXOS_surface", 1),
    ("VK_KHR_get_physical_device_properties2", 2),
    ("VK_KHR_get_surface_capabilities2", 1),
    ("VK_EXT_debug_utils", 2),
];

/// Device extensions required by DXVK 2.x and vkd3d-proton.
pub const DEVICE_EXTENSIONS: &[(&str, u32)] = &[
    ("VK_KHR_swapchain", 70),
    ("VK_KHR_dynamic_rendering", 1),
    ("VK_KHR_synchronization2", 1),
    ("VK_KHR_timeline_semaphore", 2),
    ("VK_KHR_buffer_device_address", 1),
    ("VK_KHR_maintenance1", 2),
    ("VK_KHR_maintenance2", 1),
    ("VK_KHR_maintenance3", 1),
    ("VK_KHR_maintenance4", 2),
    ("VK_KHR_create_renderpass2", 1),
    ("VK_KHR_depth_stencil_resolve", 1),
    ("VK_KHR_descriptor_update_template", 1),
    ("VK_KHR_driver_properties", 1),
    ("VK_KHR_image_format_list", 1),
    ("VK_KHR_sampler_mirror_clamp_to_edge", 3),
    ("VK_KHR_shader_draw_parameters", 1),
    ("VK_EXT_extended_dynamic_state", 1),
    ("VK_EXT_extended_dynamic_state2", 1),
    ("VK_EXT_extended_dynamic_state3", 2),
    ("VK_EXT_robustness2", 1),
    ("VK_EXT_transform_feedback", 1),
    ("VK_EXT_custom_border_color", 12),
    ("VK_EXT_depth_clip_enable", 1),
    ("VK_EXT_descriptor_indexing", 2),
    ("VK_EXT_host_query_reset", 1),
    ("VK_EXT_shader_viewport_index_layer", 1),
    ("VK_EXT_vertex_attribute_divisor", 3),
];

/// Ordered list of all Vulkan 1.3 + WSI + DXVK + vkd3d-proton entrypoints thunked by Crossdress.
pub const VK_ENTRYPOINTS: &[&str] = &[
    // Global (0..5)
    "vkGetInstanceProcAddr",
    "vkEnumerateInstanceVersion",
    "vkEnumerateInstanceExtensionProperties",
    "vkEnumerateInstanceLayerProperties",
    "vkCreateInstance",
    // Instance & PhysicalDevice (5..26)
    "vkDestroyInstance",
    "vkGetDeviceProcAddr",
    "vkEnumeratePhysicalDevices",
    "vkGetPhysicalDeviceProperties",
    "vkGetPhysicalDeviceProperties2",
    "vkGetPhysicalDeviceProperties2KHR",
    "vkGetPhysicalDeviceFeatures",
    "vkGetPhysicalDeviceFeatures2",
    "vkGetPhysicalDeviceFeatures2KHR",
    "vkGetPhysicalDeviceQueueFamilyProperties",
    "vkGetPhysicalDeviceQueueFamilyProperties2",
    "vkGetPhysicalDeviceQueueFamilyProperties2KHR",
    "vkGetPhysicalDeviceMemoryProperties",
    "vkGetPhysicalDeviceMemoryProperties2",
    "vkGetPhysicalDeviceMemoryProperties2KHR",
    "vkGetPhysicalDeviceFormatProperties",
    "vkGetPhysicalDeviceFormatProperties2",
    "vkGetPhysicalDeviceImageFormatProperties2",
    "vkEnumerateDeviceExtensionProperties",
    "vkCreateDevice",
    "vkDestroyDevice",
    "vkGetDeviceQueue",
    "vkGetDeviceQueue2",
    // WSI / Win32 -> VK_SEXOS_surface & Swapchain (28..45)
    "vkCreateWin32SurfaceKHR",
    "vkGetPhysicalDeviceWin32PresentationSupportKHR",
    "vkCreateSexosSurfaceSEX",
    "vkGetPhysicalDeviceSexosPresentationSupportSEX",
    "vkDestroySurfaceKHR",
    "vkGetPhysicalDeviceSurfaceSupportKHR",
    "vkGetPhysicalDeviceSurfaceCapabilitiesKHR",
    "vkGetPhysicalDeviceSurfaceCapabilities2KHR",
    "vkGetPhysicalDeviceSurfaceFormatsKHR",
    "vkGetPhysicalDeviceSurfaceFormats2KHR",
    "vkGetPhysicalDeviceSurfacePresentModesKHR",
    "vkCreateSwapchainKHR",
    "vkDestroySwapchainKHR",
    "vkGetSwapchainImagesKHR",
    "vkAcquireNextImageKHR",
    "vkAcquireNextImage2KHR",
    "vkQueuePresentKHR",
    // Memory & Resources (45..67)
    "vkAllocateMemory",
    "vkFreeMemory",
    "vkMapMemory",
    "vkUnmapMemory",
    "vkFlushMappedMemoryRanges",
    "vkInvalidateMappedMemoryRanges",
    "vkGetBufferMemoryRequirements",
    "vkGetBufferMemoryRequirements2",
    "vkGetImageMemoryRequirements",
    "vkGetImageMemoryRequirements2",
    "vkCreateBuffer",
    "vkDestroyBuffer",
    "vkBindBufferMemory",
    "vkBindBufferMemory2",
    "vkBindBufferMemory2KHR",
    "vkGetBufferDeviceAddress",
    "vkGetBufferDeviceAddressKHR",
    "vkCreateImage",
    "vkDestroyImage",
    "vkBindImageMemory",
    "vkBindImageMemory2",
    "vkBindImageMemory2KHR",
    "vkCreateImageView",
    "vkDestroyImageView",
    "vkCreateSampler",
    "vkDestroySampler",
    // Sync & Queues (71..87)
    "vkCreateFence",
    "vkDestroyFence",
    "vkResetFences",
    "vkGetFenceStatus",
    "vkWaitForFences",
    "vkCreateSemaphore",
    "vkDestroySemaphore",
    "vkGetSemaphoreCounterValue",
    "vkGetSemaphoreCounterValueKHR",
    "vkWaitSemaphores",
    "vkWaitSemaphoresKHR",
    "vkSignalSemaphore",
    "vkSignalSemaphoreKHR",
    "vkQueueSubmit",
    "vkQueueSubmit2",
    "vkQueueSubmit2KHR",
    "vkQueueWaitIdle",
    "vkDeviceWaitIdle",
    // Command Pools / Buffers / Dynamic Rendering / EDS 1-3 / XFB (89..136)
    "vkCreateCommandPool",
    "vkDestroyCommandPool",
    "vkResetCommandPool",
    "vkAllocateCommandBuffers",
    "vkFreeCommandBuffers",
    "vkBeginCommandBuffer",
    "vkEndCommandBuffer",
    "vkResetCommandBuffer",
    "vkCmdBeginRendering",
    "vkCmdBeginRenderingKHR",
    "vkCmdEndRendering",
    "vkCmdEndRenderingKHR",
    "vkCmdPipelineBarrier",
    "vkCmdPipelineBarrier2",
    "vkCmdPipelineBarrier2KHR",
    "vkCmdBindPipeline",
    "vkCmdBindDescriptorSets",
    "vkCmdBindVertexBuffers",
    "vkCmdBindVertexBuffers2",
    "vkCmdBindVertexBuffers2EXT",
    "vkCmdBindIndexBuffer",
    "vkCmdPushConstants",
    "vkCmdSetViewport",
    "vkCmdSetViewportWithCount",
    "vkCmdSetViewportWithCountEXT",
    "vkCmdSetScissor",
    "vkCmdSetScissorWithCount",
    "vkCmdSetScissorWithCountEXT",
    "vkCmdDraw",
    "vkCmdDrawIndexed",
    "vkCmdDrawIndirect",
    "vkCmdDrawIndexedIndirect",
    "vkCmdDispatch",
    "vkCmdDispatchIndirect",
    "vkCmdCopyBuffer",
    "vkCmdCopyImage",
    "vkCmdCopyBufferToImage",
    "vkCmdCopyImageToBuffer",
    "vkCmdBlitImage",
    "vkCmdBeginTransformFeedbackEXT",
    "vkCmdEndTransformFeedbackEXT",
    "vkCmdBindTransformFeedbackBuffersEXT",
    "vkCmdSetCullMode",
    "vkCmdSetCullModeEXT",
    "vkCmdSetFrontFace",
    "vkCmdSetFrontFaceEXT",
    "vkCmdSetPrimitiveTopology",
    "vkCmdSetPrimitiveTopologyEXT",
    "vkCmdSetDepthTestEnable",
    "vkCmdSetDepthTestEnableEXT",
    "vkCmdSetDepthWriteEnable",
    "vkCmdSetDepthWriteEnableEXT",
    "vkCmdSetDepthCompareOp",
    "vkCmdSetDepthCompareOpEXT",
    "vkCmdSetStencilTestEnable",
    "vkCmdSetStencilTestEnableEXT",
    "vkCmdSetStencilOp",
    "vkCmdSetStencilOpEXT",
    "vkCmdSetPolygonModeEXT",
    "vkCmdSetRasterizationSamplesEXT",
    "vkCmdSetAlphaToCoverageEnableEXT",
    "vkCmdSetColorBlendEnableEXT",
    "vkCmdSetColorBlendEquationEXT",
    "vkCmdSetColorWriteMaskEXT",
    // Shaders, Descriptors, Pipelines, Queries (153..175)
    "vkCreateShaderModule",
    "vkDestroyShaderModule",
    "vkCreateDescriptorSetLayout",
    "vkDestroyDescriptorSetLayout",
    "vkCreatePipelineLayout",
    "vkDestroyPipelineLayout",
    "vkCreateDescriptorPool",
    "vkDestroyDescriptorPool",
    "vkResetDescriptorPool",
    "vkAllocateDescriptorSets",
    "vkFreeDescriptorSets",
    "vkUpdateDescriptorSets",
    "vkCreateGraphicsPipelines",
    "vkCreateComputePipelines",
    "vkDestroyPipeline",
    "vkCreatePipelineCache",
    "vkDestroyPipelineCache",
    "vkGetPipelineCacheData",
    "vkCreateQueryPool",
    "vkDestroyQueryPool",
    "vkGetQueryPoolResults",
    "vkCmdResetQueryPool",
    "vkCmdBeginQuery",
    "vkCmdEndQuery",
    "vkCmdWriteTimestamp",
    "vkCmdWriteTimestamp2",
    "vkCmdWriteTimestamp2KHR",
    // Wine ICD exports
    "wine_vk_init",
    "wine_vk_get_device_proc_addr",
];

const EP_TABLE_SIZE: usize = 512;
const EP_TABLE_MASK: usize = EP_TABLE_SIZE - 1;
const EP_EMPTY: u16 = u16::MAX;

const DEV_EXT_TABLE_SIZE: usize = 64;
const DEV_EXT_TABLE_MASK: usize = DEV_EXT_TABLE_SIZE - 1;

const fn fnv1a_bytes(b: &[u8]) -> u32 {
    let mut h: u32 = 0x811C_9DC5;
    let mut i = 0;
    while i < b.len() {
        h ^= b[i] as u32;
        h = h.wrapping_mul(0x0100_0193);
        i += 1;
    }
    h
}

const fn bytes_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

const fn starts_with_bytes(a: &[u8], prefix: &[u8]) -> bool {
    if a.len() < prefix.len() {
        return false;
    }
    let mut i = 0;
    while i < prefix.len() {
        if a[i] != prefix[i] {
            return false;
        }
        i += 1;
    }
    true
}

const EP_HASH_TABLE: [u16; EP_TABLE_SIZE] = {
    let mut tbl = [EP_EMPTY; EP_TABLE_SIZE];
    let mut i = 0;
    while i < VK_ENTRYPOINTS.len() {
        let mut slot = (fnv1a_bytes(VK_ENTRYPOINTS[i].as_bytes()) as usize) & EP_TABLE_MASK;
        while tbl[slot] != EP_EMPTY {
            slot = (slot + 1) & EP_TABLE_MASK;
        }
        tbl[slot] = i as u16;
        i += 1;
    }
    tbl
};

const DEV_EXT_HASH_TABLE: [u16; DEV_EXT_TABLE_SIZE] = {
    let mut tbl = [EP_EMPTY; DEV_EXT_TABLE_SIZE];
    let mut i = 0;
    while i < DEVICE_EXTENSIONS.len() {
        let mut slot = (fnv1a_bytes(DEVICE_EXTENSIONS[i].0.as_bytes()) as usize) & DEV_EXT_TABLE_MASK;
        while tbl[slot] != EP_EMPTY {
            slot = (slot + 1) & DEV_EXT_TABLE_MASK;
        }
        tbl[slot] = i as u16;
        i += 1;
    }
    tbl
};

#[inline]
fn is_device_ext_supported(name: &str) -> bool {
    let bytes = name.as_bytes();
    let mut slot = (fnv1a_bytes(bytes) as usize) & DEV_EXT_TABLE_MASK;
    loop {
        let idx = DEV_EXT_HASH_TABLE[slot];
        if idx == EP_EMPTY {
            return false;
        }
        if DEVICE_EXTENSIONS[idx as usize].0.as_bytes() == bytes {
            return true;
        }
        slot = (slot + 1) & DEV_EXT_TABLE_MASK;
    }
}

#[inline]
fn is_instance_ext_supported(name: &str) -> bool {
    INSTANCE_EXTENSIONS.iter().any(|&(ext, _)| ext == name)
}

#[inline]
pub fn entrypoint_id(name: &str) -> Option<u32> {
    let bytes = name.as_bytes();
    let mut slot = (fnv1a_bytes(bytes) as usize) & EP_TABLE_MASK;
    loop {
        let idx = EP_HASH_TABLE[slot];
        if idx == EP_EMPTY {
            return None;
        }
        if VK_ENTRYPOINTS[idx as usize].as_bytes() == bytes {
            return Some(idx as u32);
        }
        slot = (slot + 1) & EP_TABLE_MASK;
    }
}

#[inline]
pub fn entrypoint_va(name: &str) -> Option<u64> {
    entrypoint_id(name).map(|id| VK_TRAMP_VA + (id as u64) * VK_TRAMP_STRIDE)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum HandleKind {
    Instance,
    PhysicalDevice,
    Device,
    Queue,
    CommandBuffer,
    Surface,
    Swapchain,
    Semaphore,
    Fence,
    DeviceMemory,
    Buffer,
    Image,
    ImageView,
    Sampler,
    ShaderModule,
    DescriptorSetLayout,
    PipelineLayout,
    DescriptorPool,
    DescriptorSet,
    Pipeline,
    PipelineCache,
    CommandPool,
    QueryPool,
}

trait FlatKey: Copy + Eq {
    fn flat_hash(self) -> u64;
}

impl FlatKey for u64 {
    #[inline]
    fn flat_hash(self) -> u64 {
        let mut z = self.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        z ^= z >> 32;
        z
    }
}

impl FlatKey for (HandleKind, u64) {
    #[inline]
    fn flat_hash(self) -> u64 {
        let mixed = self.1 ^ ((self.0 as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
        let mut z = mixed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        z ^= z >> 32;
        z
    }
}

/// `#![no_std]` zero-unsafe open-addressed hash map with backward-shift deletion.
/// Allocates lazily on first insert and never accumulates tombstones under lifecycle churn.
struct FlatMap<K: FlatKey, V> {
    entries: Vec<Option<(K, V)>>,
    len: usize,
}

impl<K: FlatKey, V> Default for FlatMap<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: FlatKey, V> FlatMap<K, V> {
    const fn new() -> Self {
        Self {
            entries: Vec::new(),
            len: 0,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn clear(&mut self) {
        for slot in &mut self.entries {
            *slot = None;
        }
        self.len = 0;
    }

    fn grow(&mut self, new_cap: usize) {
        let mut new_entries: Vec<Option<(K, V)>> = Vec::with_capacity(new_cap);
        new_entries.resize_with(new_cap, || None);
        let mask = new_cap - 1;
        for slot in self.entries.drain(..) {
            if let Some((k, v)) = slot {
                let mut idx = (k.flat_hash() as usize) & mask;
                while new_entries[idx].is_some() {
                    idx = (idx + 1) & mask;
                }
                new_entries[idx] = Some((k, v));
            }
        }
        self.entries = new_entries;
    }

    #[inline]
    fn ensure_capacity_for_insert(&mut self) {
        let cap = self.entries.len();
        if cap == 0 {
            self.grow(16);
        } else if (self.len + 1) * 4 >= cap * 3 {
            self.grow(cap * 2);
        }
    }

    #[inline]
    fn get(&self, key: &K) -> Option<&V> {
        let cap = self.entries.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut idx = (key.flat_hash() as usize) & mask;
        loop {
            match &self.entries[idx] {
                Some((k, v)) if k == key => return Some(v),
                Some(_) => idx = (idx + 1) & mask,
                None => return None,
            }
        }
    }

    #[inline]
    fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        let cap = self.entries.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut idx = (key.flat_hash() as usize) & mask;
        loop {
            match &self.entries[idx] {
                Some((k, _)) if k == key => {
                    return self.entries[idx].as_mut().map(|(_, v)| v);
                }
                Some(_) => idx = (idx + 1) & mask,
                None => return None,
            }
        }
    }

    #[inline]
    fn contains_key(&self, key: &K) -> bool {
        self.get(key).is_some()
    }

    #[inline]
    fn insert(&mut self, key: K, val: V) -> Option<V> {
        self.ensure_capacity_for_insert();
        let mask = self.entries.len() - 1;
        let mut idx = (key.flat_hash() as usize) & mask;
        loop {
            match &mut self.entries[idx] {
                Some((k, v)) if *k == key => return Some(core::mem::replace(v, val)),
                Some(_) => idx = (idx + 1) & mask,
                slot @ None => {
                    *slot = Some((key, val));
                    self.len += 1;
                    return None;
                }
            }
        }
    }

    #[inline]
    fn remove(&mut self, key: &K) -> Option<V> {
        let cap = self.entries.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut idx = (key.flat_hash() as usize) & mask;
        loop {
            match &self.entries[idx] {
                Some((k, _)) if k == key => {
                    let removed = self.entries[idx].take().map(|(_, v)| v);
                    self.len -= 1;
                    // Backward-shift deletion preserves linear-probe invariants with zero tombstones.
                    let mut hole = idx;
                    let mut scan = (idx + 1) & mask;
                    while let Some((sk, _)) = &self.entries[scan] {
                        let home = (sk.flat_hash() as usize) & mask;
                        let dist_hole = hole.wrapping_sub(home) & mask;
                        let dist_scan = scan.wrapping_sub(home) & mask;
                        if dist_hole < dist_scan {
                            self.entries[hole] = self.entries[scan].take();
                            hole = scan;
                        }
                        scan = (scan + 1) & mask;
                    }
                    return removed;
                }
                Some(_) => idx = (idx + 1) & mask,
                None => return None,
            }
        }
    }

    fn keys(&self) -> impl Iterator<Item = K> + '_ {
        self.entries.iter().filter_map(|slot| slot.as_ref().map(|(k, _)| *k))
    }
}

const MAX_DISP_SLOTS: usize = ((VK_HANDLE_PAGES * PAGE) / 16) as usize;
const NON_DISP_MAGIC: u64 = 0x5E00_0000_0000_0000;
const NON_DISP_SLOT_MASK: u64 = 0x00FF_FFFF;
const NON_DISP_GEN_MASK: u32 = 0x00FF_FFFF;
const MAX_NON_DISP_SLOTS: usize = 0x0100_0000;

#[derive(Clone, Copy)]
struct NonDispSlot {
    host: u64,
    gen: u32,
    kind: HandleKind,
    alive: bool,
}

/// Bidirectional guest <-> host handle translator backed by O(1) dense generational slot tables.
#[derive(Default)]
pub struct HandleMap {
    disp_slots: Vec<Option<(HandleKind, u64)>>,
    free_disp_slots: VecDeque<u16>,
    disp_h2g: FlatMap<(HandleKind, u64), u64>,
    non_slots: Vec<NonDispSlot>,
    free_non_slots: Vec<u32>,
    non_h2g: FlatMap<(HandleKind, u64), u64>,
}

impl HandleMap {
    /// Allocates a guest dispatchable handle struct `[VK_ICD_LOADER_MAGIC, token]` in `VK_HANDLE_VA`.
    pub fn alloc_dispatchable(
        &mut self,
        cell: &mut Cell,
        kind: HandleKind,
        host_handle: u64,
        handles_mapped: &mut bool,
    ) -> Option<u64> {
        if host_handle == 0 {
            return Some(0);
        }
        if let Some(&existing) = self.disp_h2g.get(&(kind, host_handle)) {
            return Some(existing);
        }
        if !*handles_mapped {
            cell.map(VK_HANDLE_VA, VK_HANDLE_PAGES, Access::USER_RW).ok()?;
            *handles_mapped = true;
        }
        let (slot, recycled) = if self.disp_slots.len() < MAX_DISP_SLOTS {
            (self.disp_slots.len(), false)
        } else if let Some(free_slot) = self.free_disp_slots.pop_front() {
            (free_slot as usize, true)
        } else {
            return None;
        };
        let guest_va = VK_HANDLE_VA + (slot as u64) * 16;
        let mut block = [0u8; 16];
        block[0..8].copy_from_slice(&VK_ICD_LOADER_MAGIC.to_le_bytes());
        block[8..16].copy_from_slice(&host_handle.to_le_bytes());
        if cell.write_user(guest_va, &block).is_none() {
            if recycled {
                self.free_disp_slots.push_front(slot as u16);
            }
            return None;
        }
        if recycled {
            self.disp_slots[slot] = Some((kind, host_handle));
        } else {
            self.disp_slots.push(Some((kind, host_handle)));
        }
        self.disp_h2g.insert((kind, host_handle), guest_va);
        Some(guest_va)
    }

    #[inline]
    pub fn get_dispatchable(&self, guest: u64, expected: HandleKind) -> Option<u64> {
        let delta = guest.wrapping_sub(VK_HANDLE_VA);
        if delta >= VK_HANDLE_PAGES * PAGE || (delta & 15) != 0 {
            return None;
        }
        let (k, h) = (*self.disp_slots.get((delta >> 4) as usize)?)?;
        (k == expected).then_some(h)
    }

    pub fn remove_dispatchable(&mut self, guest: u64, expected: HandleKind) -> Option<u64> {
        let delta = guest.wrapping_sub(VK_HANDLE_VA);
        if delta >= VK_HANDLE_PAGES * PAGE || (delta & 15) != 0 {
            return None;
        }
        let slot = (delta >> 4) as usize;
        let (k, h) = (*self.disp_slots.get(slot)?)?;
        if k != expected {
            return None;
        }
        self.disp_slots[slot] = None;
        self.disp_h2g.remove(&(k, h));
        self.free_disp_slots.push_back(slot as u16);
        Some(h)
    }

    pub fn alloc_non_dispatchable(&mut self, kind: HandleKind, host_handle: u64) -> u64 {
        if host_handle == 0 {
            return 0;
        }
        if let Some(&existing) = self.non_h2g.get(&(kind, host_handle)) {
            return existing;
        }
        let (slot_idx, gen) = if let Some(idx) = self.free_non_slots.pop() {
            let slot = &mut self.non_slots[idx as usize];
            slot.host = host_handle;
            slot.kind = kind;
            slot.alive = true;
            (idx as u64, slot.gen)
        } else {
            if self.non_slots.len() >= MAX_NON_DISP_SLOTS {
                return 0;
            }
            let idx = self.non_slots.len() as u64;
            let gen = 1u32;
            self.non_slots.push(NonDispSlot {
                host: host_handle,
                gen,
                kind,
                alive: true,
            });
            (idx, gen)
        };
        let token = NON_DISP_MAGIC | (((kind as u64) + 1) << 48) | ((gen as u64) << 24) | slot_idx;
        self.non_h2g.insert((kind, host_handle), token);
        token
    }

    #[inline]
    pub fn get_non_dispatchable(&self, guest: u64, expected: HandleKind) -> Option<u64> {
        let expected_hi = NON_DISP_MAGIC | (((expected as u64) + 1) << 48);
        if (guest & 0xFFFF_0000_0000_0000) != expected_hi {
            return None;
        }
        let idx = (guest & NON_DISP_SLOT_MASK) as usize;
        let gen = ((guest >> 24) as u32) & NON_DISP_GEN_MASK;
        let slot = self.non_slots.get(idx)?;
        (slot.alive && slot.gen == gen && slot.kind == expected).then_some(slot.host)
    }

    pub fn remove_non_dispatchable(&mut self, guest: u64, expected: HandleKind) -> Option<u64> {
        let expected_hi = NON_DISP_MAGIC | (((expected as u64) + 1) << 48);
        if (guest & 0xFFFF_0000_0000_0000) != expected_hi {
            return None;
        }
        let idx = (guest & NON_DISP_SLOT_MASK) as usize;
        let gen = ((guest >> 24) as u32) & NON_DISP_GEN_MASK;
        let slot = self.non_slots.get_mut(idx)?;
        if !slot.alive || slot.gen != gen || slot.kind != expected {
            return None;
        }
        let h = slot.host;
        slot.alive = false;
        let next_gen = (slot.gen + 1) & NON_DISP_GEN_MASK;
        slot.gen = if next_gen == 0 { 1 } else { next_gen };
        self.non_h2g.remove(&(expected, h));
        self.free_non_slots.push(idx as u32);
        Some(h)
    }
}

#[derive(Clone, Debug)]
pub struct PhysDevInfo {
    pub api_version: u32,
    pub driver_version: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: u32,
    pub device_name: String,
    pub pipeline_cache_uuid: [u8; 16],
}

impl Default for PhysDevInfo {
    fn default() -> Self {
        Self {
            api_version: VK_API_VERSION_1_3,
            driver_version: 0x0010_0000,
            vendor_id: 0x10DE,
            device_id: 0x2684,
            device_type: 2, // DISCRETE_GPU
            device_name: String::from("SexOS NVK Vulkan 1.3 (Crossdress)"),
            pipeline_cache_uuid: *b"SEXOS_NVK_130000",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SurfaceCaps {
    pub min_image_count: u32,
    pub max_image_count: u32,
    pub width: u32,
    pub height: u32,
    pub supported_usage_flags: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct SwapchainCreateParams {
    pub surface: u64,
    pub min_image_count: u32,
    pub image_format: u32,
    pub image_color_space: u32,
    pub width: u32,
    pub height: u32,
    pub image_usage: u32,
    pub present_mode: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmdRecord {
    BeginRendering,
    EndRendering,
    Barrier,
    BindPipeline(u32, u64),
    Draw(u32, u32),
    DrawIndexed(u32, u32),
    Dispatch(u32, u32, u32),
    TransformFeedback(bool),
    DynamicState(&'static str),
    CopyOrBlit,
    Query,
}

/// Host Vulkan execution backend (wired to `libvulkan_sexos` or built-in SexOS tracker).
pub trait VulkanBackend {
    fn create_instance(&mut self, api_version: u32, exts: &[String]) -> Result<u64, i32>;
    fn destroy_instance(&mut self, inst: u64);
    fn enumerate_physical_devices(&mut self, inst: u64) -> Result<Vec<u64>, i32>;
    fn physical_device_info(&mut self, phys: u64) -> PhysDevInfo;
    fn create_device(&mut self, phys: u64, exts: &[String]) -> Result<u64, i32>;
    fn destroy_device(&mut self, dev: u64);
    fn get_device_queue(&mut self, dev: u64, family: u32, index: u32) -> u64;
    fn create_sexos_surface(&mut self, inst: u64, surface_id: u64) -> Result<u64, i32>;
    fn destroy_surface(&mut self, inst: u64, surface: u64);
    fn presentation_support(&mut self, phys: u64, family: u32) -> bool;
    fn surface_capabilities(&mut self, phys: u64, surface: u64) -> Result<SurfaceCaps, i32>;
    fn create_swapchain(&mut self, dev: u64, params: SwapchainCreateParams) -> Result<(u64, Vec<u64>), i32>;
    fn destroy_swapchain(&mut self, dev: u64, swapchain: u64);
    fn acquire_next_image(
        &mut self,
        dev: u64,
        swapchain: u64,
        semaphore: u64,
        fence: u64,
    ) -> Result<(i32, u32), i32>;
    fn queue_present(
        &mut self,
        queue: u64,
        swapchains: &[u64],
        image_indices: &[u32],
    ) -> Vec<(u64, u32, u32, u32, i32)>;
    fn queue_present_one(
        &mut self,
        queue: u64,
        swapchain: u64,
        image_index: u32,
    ) -> (u64, u32, u32, u32, i32) {
        let scs = [swapchain];
        let idxs = [image_index];
        self.queue_present(queue, &scs, &idxs)
            .into_iter()
            .next()
            .unwrap_or((0, 0, 0, image_index, VK_ERROR_OUT_OF_DATE_KHR))
    }
    fn swapchain_images(&self, dev: u64, swapchain: u64) -> Option<Vec<u64>>;
    fn alloc_object(&mut self, kind: HandleKind, dev: u64, size_hint: u64) -> Result<u64, i32>;
    fn destroy_object(&mut self, kind: HandleKind, handle: u64);
    fn signal_fence(&mut self, fence: u64, signaled: bool);
    fn fence_signaled(&mut self, fence: u64) -> bool;
    fn semaphore_counter(&mut self, sem: u64) -> u64;
    fn signal_semaphore(&mut self, sem: u64, value: u64);
    fn buffer_device_address(&mut self, buf: u64) -> u64;
    fn record_cmd(&mut self, cmd: u64, rec: CmdRecord);
    fn reset_cmd(&mut self, _cmd: u64) {}
    fn queue_submit(&mut self, queue: u64, cmds: &[u64], fence: u64, signal_sems: &[u64]) -> i32;
    fn pace_after_present(&mut self, _now_us: u64) -> u64 {
        0
    }
    fn telemetry(&self) -> DxvkFrameTelemetry {
        DxvkFrameTelemetry::default()
    }
    fn teardown(&mut self) {}
}

#[derive(Clone)]
struct SwapchainState {
    surface: u64,
    width: u32,
    height: u32,
    present_mode: u32,
    images: Vec<u64>,
    next_idx: u32,
    in_flight_mask: u8,
    pending_mailbox: bool,
}

/// Stateful default Vulkan 1.3 + WSI backend forwarding presents to `Host::present_surface`.
pub struct SexosVulkanBackend {
    next_id: u64,
    instances: FlatMap<u64, Vec<String>>,
    surfaces: FlatMap<u64, u64>, // host surface -> sex_app::Window surface_id
    swapchains: FlatMap<u64, SwapchainState>,
    fences: FlatMap<u64, bool>,
    semaphores: FlatMap<u64, u64>,
    bda_addrs: FlatMap<u64, u64>,
    pacer: DxvkPacer,
    last_present_mode: u32,
    last_superseded: bool,
    pub cmd_log: BTreeMap<u64, Vec<CmdRecord>>,
    pub submits: u64,
    pub presents: u64,
}

impl Default for SexosVulkanBackend {
    fn default() -> Self {
        Self {
            next_id: 1,
            instances: FlatMap::new(),
            surfaces: FlatMap::new(),
            swapchains: FlatMap::new(),
            fences: FlatMap::new(),
            semaphores: FlatMap::new(),
            bda_addrs: FlatMap::new(),
            pacer: DxvkPacer::default(),
            last_present_mode: VK_PRESENT_MODE_FIFO_KHR,
            last_superseded: false,
            cmd_log: BTreeMap::new(),
            submits: 0,
            presents: 0,
        }
    }
}

impl SexosVulkanBackend {
    #[inline]
    fn next_handle(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    #[inline]
    fn present_single(&mut self, sc_h: u64, img_idx: u32) -> (u64, u32, u32, u32, i32) {
        if let Some(sc) = self.swapchains.get_mut(&sc_h) {
            if (img_idx as usize) >= sc.images.len() {
                return (0, 0, 0, img_idx, VK_ERROR_OUT_OF_DATE_KHR);
            }
            sc.in_flight_mask &= !(1u8 << (img_idx & 7));
            self.last_present_mode = sc.present_mode;
            if sc.present_mode == VK_PRESENT_MODE_MAILBOX_KHR {
                if sc.pending_mailbox {
                    self.last_superseded = true;
                }
                sc.pending_mailbox = true;
            } else {
                sc.pending_mailbox = false;
            }
            let surf = sc.surface;
            let w = sc.width;
            let h = sc.height;
            if let Some(&sid) = self.surfaces.get(&surf) {
                self.presents += 1;
                return (sid, w, h, img_idx, VK_SUCCESS);
            }
        }
        (0, 0, 0, img_idx, VK_ERROR_OUT_OF_DATE_KHR)
    }
}

impl VulkanBackend for SexosVulkanBackend {
    fn create_instance(&mut self, _api_version: u32, exts: &[String]) -> Result<u64, i32> {
        let mut translated = Vec::with_capacity(exts.len());
        for ext in exts {
            if ext == "VK_KHR_win32_surface" {
                translated.push(String::from("VK_SEXOS_surface"));
            } else if is_instance_ext_supported(ext) {
                translated.push(ext.clone());
            } else {
                return Err(VK_ERROR_EXTENSION_NOT_PRESENT);
            }
        }
        let h = 0x1000_0000 + self.next_handle();
        self.instances.insert(h, translated);
        Ok(h)
    }

    fn destroy_instance(&mut self, inst: u64) {
        self.instances.remove(&inst);
    }

    fn enumerate_physical_devices(&mut self, inst: u64) -> Result<Vec<u64>, i32> {
        if !self.instances.contains_key(&inst) {
            return Err(VK_ERROR_INITIALIZATION_FAILED);
        }
        Ok(vec![0x2000_0001])
    }

    fn physical_device_info(&mut self, _phys: u64) -> PhysDevInfo {
        PhysDevInfo::default()
    }

    fn create_device(&mut self, _phys: u64, exts: &[String]) -> Result<u64, i32> {
        for ext in exts {
            if !is_device_ext_supported(ext) {
                return Err(VK_ERROR_EXTENSION_NOT_PRESENT);
            }
        }
        Ok(0x3000_0000 + self.next_handle())
    }

    fn destroy_device(&mut self, _dev: u64) {}

    fn get_device_queue(&mut self, dev: u64, family: u32, index: u32) -> u64 {
        0x4000_0000 | ((dev & 0xFFFF) << 16) | ((family as u64) << 8) | (index as u64)
    }

    fn create_sexos_surface(&mut self, inst: u64, surface_id: u64) -> Result<u64, i32> {
        if !self.instances.contains_key(&inst) || surface_id == 0 {
            return Err(VK_ERROR_SURFACE_LOST_KHR);
        }
        let h = 0x5000_0000 + self.next_handle();
        self.surfaces.insert(h, surface_id);
        Ok(h)
    }

    fn destroy_surface(&mut self, _inst: u64, surface: u64) {
        self.surfaces.remove(&surface);
    }

    fn presentation_support(&mut self, _phys: u64, family: u32) -> bool {
        family == 0
    }

    fn surface_capabilities(&mut self, _phys: u64, surface: u64) -> Result<SurfaceCaps, i32> {
        if !self.surfaces.contains_key(&surface) {
            return Err(VK_ERROR_SURFACE_LOST_KHR);
        }
        Ok(SurfaceCaps {
            min_image_count: 2,
            max_image_count: 8,
            width: 1920,
            height: 1080,
            supported_usage_flags: 0x1F, // COLOR_ATTACHMENT | TRANSFER_SRC/DST | SAMPLED
        })
    }

    fn create_swapchain(&mut self, _dev: u64, params: SwapchainCreateParams) -> Result<(u64, Vec<u64>), i32> {
        if !self.surfaces.contains_key(&params.surface) {
            return Err(VK_ERROR_SURFACE_LOST_KHR);
        }
        let count = params.min_image_count.clamp(2, 8);
        let mut imgs = Vec::with_capacity(count as usize);
        for _ in 0..count {
            imgs.push(0x6100_0000 + self.next_handle());
        }
        let sc = 0x6000_0000 + self.next_handle();
        self.swapchains.insert(
            sc,
            SwapchainState {
                surface: params.surface,
                width: params.width.max(1),
                height: params.height.max(1),
                present_mode: params.present_mode,
                images: imgs.clone(),
                next_idx: 0,
                in_flight_mask: 0,
                pending_mailbox: false,
            },
        );
        Ok((sc, imgs))
    }

    fn destroy_swapchain(&mut self, _dev: u64, swapchain: u64) {
        self.swapchains.remove(&swapchain);
    }

    fn acquire_next_image(
        &mut self,
        _dev: u64,
        swapchain: u64,
        semaphore: u64,
        fence: u64,
    ) -> Result<(i32, u32), i32> {
        let Some(sc) = self.swapchains.get_mut(&swapchain) else {
            return Err(VK_ERROR_OUT_OF_DATE_KHR);
        };
        let n = sc.images.len() as u32;
        if n == 0 {
            return Err(VK_ERROR_OUT_OF_DATE_KHR);
        }
        let mut chosen = None;
        for step in 0..n {
            let cand = (sc.next_idx + step) % n;
            if (sc.in_flight_mask & (1u8 << cand)) == 0 {
                chosen = Some(cand);
                break;
            }
        }
        let idx = match chosen {
            Some(c) => c,
            None => {
                // FIFO/Mailbox scanout completion retires oldest slot so acquire never starves.
                let c = sc.next_idx;
                sc.in_flight_mask &= !(1u8 << c);
                c
            }
        };
        sc.in_flight_mask |= 1u8 << idx;
        sc.next_idx = (idx + 1) % n;
        if fence != 0 {
            self.fences.insert(fence, true);
        }
        if semaphore != 0 {
            let v = self.semaphores.get(&semaphore).copied().unwrap_or(0);
            self.semaphores.insert(semaphore, v.saturating_add(1));
        }
        Ok((VK_SUCCESS, idx))
    }

    fn queue_present(
        &mut self,
        _queue: u64,
        swapchains: &[u64],
        image_indices: &[u32],
    ) -> Vec<(u64, u32, u32, u32, i32)> {
        let mut results = Vec::with_capacity(swapchains.len());
        self.last_superseded = false;
        for (i, &sc_h) in swapchains.iter().enumerate() {
            let img_idx = image_indices.get(i).copied().unwrap_or(0);
            results.push(self.present_single(sc_h, img_idx));
        }
        results
    }

    fn queue_present_one(
        &mut self,
        _queue: u64,
        swapchain: u64,
        image_index: u32,
    ) -> (u64, u32, u32, u32, i32) {
        self.last_superseded = false;
        self.present_single(swapchain, image_index)
    }

    fn swapchain_images(&self, _dev: u64, swapchain: u64) -> Option<Vec<u64>> {
        self.swapchains.get(&swapchain).map(|s| s.images.clone())
    }

    fn alloc_object(&mut self, kind: HandleKind, _dev: u64, size_hint: u64) -> Result<u64, i32> {
        let h = (((kind as u64) + 1) << 32) | self.next_handle();
        match kind {
            HandleKind::Fence => {
                self.fences.insert(h, size_hint != 0);
            }
            HandleKind::Semaphore => {
                self.semaphores.insert(h, size_hint);
            }
            HandleKind::Buffer => {
                let bda = 0x8000_0000_0000u64 + (self.next_id << 20);
                self.bda_addrs.insert(h, bda);
            }
            _ => {}
        }
        Ok(h)
    }

    fn destroy_object(&mut self, kind: HandleKind, handle: u64) {
        match kind {
            HandleKind::Fence => {
                self.fences.remove(&handle);
            }
            HandleKind::Semaphore => {
                self.semaphores.remove(&handle);
            }
            HandleKind::Buffer => {
                self.bda_addrs.remove(&handle);
            }
            HandleKind::CommandBuffer => {
                self.cmd_log.remove(&handle);
            }
            _ => {}
        }
    }

    fn signal_fence(&mut self, fence: u64, signaled: bool) {
        self.fences.insert(fence, signaled);
    }

    fn fence_signaled(&mut self, fence: u64) -> bool {
        self.fences.get(&fence).copied().unwrap_or(false)
    }

    fn semaphore_counter(&mut self, sem: u64) -> u64 {
        self.semaphores.get(&sem).copied().unwrap_or(0)
    }

    fn signal_semaphore(&mut self, sem: u64, value: u64) {
        self.semaphores.insert(sem, value);
    }

    fn buffer_device_address(&mut self, buf: u64) -> u64 {
        self.bda_addrs.get(&buf).copied().unwrap_or(0)
    }

    fn record_cmd(&mut self, cmd: u64, rec: CmdRecord) {
        if let Some(log) = self.cmd_log.get_mut(&cmd) {
            log.push(rec);
        } else {
            let mut log = Vec::with_capacity(64);
            log.push(rec);
            self.cmd_log.insert(cmd, log);
        }
    }

    fn reset_cmd(&mut self, cmd: u64) {
        if let Some(log) = self.cmd_log.get_mut(&cmd) {
            log.clear();
        }
    }

    fn queue_submit(&mut self, _queue: u64, _cmds: &[u64], fence: u64, signal_sems: &[u64]) -> i32 {
        self.submits += 1;
        if fence != 0 {
            self.fences.insert(fence, true);
        }
        for &s in signal_sems {
            let v = self.semaphores.get(&s).copied().unwrap_or(0);
            self.semaphores.insert(s, v.saturating_add(1));
        }
        VK_SUCCESS
    }

    fn pace_after_present(&mut self, now_us: u64) -> u64 {
        let superseded = self.last_superseded;
        self.last_superseded = false;
        self.pacer.record_present(self.last_present_mode, now_us, superseded)
    }

    fn telemetry(&self) -> DxvkFrameTelemetry {
        self.pacer.telemetry
    }

    fn teardown(&mut self) {
        self.swapchains.clear();
        self.surfaces.clear();
        self.fences.clear();
        self.semaphores.clear();
        self.bda_addrs.clear();
        self.cmd_log.clear();
        self.instances.clear();
    }
}

/// Guest memory allocation tracker for `vkMapMemory` / `vkUnmapMemory`.
#[derive(Clone, Copy)]
struct MappedMemory {
    size: u64,
    guest_va: u64,
}

#[derive(Clone, Copy)]
struct MemEntry {
    size: u64,
    mapped: Option<MappedMemory>,
}

/// Guest handle/trampoline/mapped-memory state decoupled from the concrete backend.
pub struct VkTranslator {
    pub handles: HandleMap,
    tramps_mapped: bool,
    handles_mapped: bool,
    next_map_va: u64,
    mem_table: FlatMap<u64, MemEntry>,
    pub calls: u64,
}

impl Default for VkTranslator {
    fn default() -> Self {
        Self {
            handles: HandleMap::default(),
            tramps_mapped: false,
            handles_mapped: false,
            next_map_va: 0x0000_7FF7_FD00_0000,
            mem_table: FlatMap::new(),
            calls: 0,
        }
    }
}

impl VkTranslator {
    /// Maps `VK_TRAMP_VA` (executable, read-only, zero `WRPKRU` bytes) if not yet mapped.
    pub fn ensure_trampolines(&mut self, cell: &mut Cell) -> bool {
        if self.tramps_mapped {
            return true;
        }
        const CODE_BYTES: usize = VK_ENTRYPOINTS.len() * (VK_TRAMP_STRIDE as usize);
        if (CODE_BYTES as u64) > VK_TRAMP_PAGES * PAGE {
            return false;
        }
        if cell.map(VK_TRAMP_VA, VK_TRAMP_PAGES, Access::USER_RX).is_err() {
            return false;
        }
        let mut code = [0xCCu8; CODE_BYTES];
        let mut id = 0usize;
        while id < VK_ENTRYPOINTS.len() {
            let off = id * (VK_TRAMP_STRIDE as usize);
            let tag = cell::VK_CALL | (id as u32);
            // mov eax, VK_CALL | id; out 0xE0, eax; ret
            code[off] = 0xB8;
            code[off + 1..off + 5].copy_from_slice(&tag.to_le_bytes());
            code[off + 5] = 0xE7;
            code[off + 6] = cell::HYPERCALL_PORT;
            code[off + 7] = 0xC3;
            id += 1;
        }
        if cell.write(VK_TRAMP_VA, &code).is_none() {
            return false;
        }
        self.tramps_mapped = true;
        true
    }

    pub fn proc_addr(&mut self, cell: &mut Cell, name: &str) -> u64 {
        let Some(va) = entrypoint_va(name) else {
            return 0;
        };
        if self.ensure_trampolines(cell) {
            va
        } else {
            0
        }
    }
}

/// Per-process Vulkan thunk state attached to `WinProcess`.
#[derive(Default)]
pub struct VulkanState {
    pub translator: VkTranslator,
    pub backend: SexosVulkanBackend,
}

impl VulkanState {
    pub fn ensure_trampolines(&mut self, cell: &mut Cell) -> bool {
        self.translator.ensure_trampolines(cell)
    }

    pub fn proc_addr(&mut self, cell: &mut Cell, name: &str) -> u64 {
        self.translator.proc_addr(cell, name)
    }
}

pub fn is_vulkan_dll(dll: &str) -> bool {
    dll.eq_ignore_ascii_case("vulkan-1.dll") || dll.eq_ignore_ascii_case("winevulkan.dll")
}

pub fn is_vulkan_api(dll: &str, name: &str) -> bool {
    is_vulkan_dll(dll) && entrypoint_id(name).is_some()
}

#[inline]
fn read_u32(cell: &Cell, va: u64) -> Option<u32> {
    let mut b = [0u8; 4];
    cell.read_user(va, &mut b)?;
    Some(u32::from_le_bytes(b))
}

#[inline]
fn read_u64(cell: &Cell, va: u64) -> Option<u64> {
    let mut b = [0u8; 8];
    cell.read_user(va, &mut b)?;
    Some(u64::from_le_bytes(b))
}

#[inline]
fn read_u32_at(cell: &Cell, base: u64, off: u64) -> Option<u32> {
    read_u32(cell, base.checked_add(off)?)
}

#[inline]
fn read_u64_at(cell: &Cell, base: u64, off: u64) -> Option<u64> {
    read_u64(cell, base.checked_add(off)?)
}

#[inline]
fn write_u32(cell: &mut Cell, va: u64, v: u32) -> bool {
    va != 0 && cell.write_user(va, &v.to_le_bytes()).is_some()
}

#[inline]
fn write_u64(cell: &mut Cell, va: u64, v: u64) -> bool {
    va != 0 && cell.write_user(va, &v.to_le_bytes()).is_some()
}

#[inline]
fn write_u32_at(cell: &mut Cell, base: u64, off: u64, v: u32) -> bool {
    base != 0 && base.checked_add(off).is_some_and(|va| write_u32(cell, va, v))
}

#[inline]
fn write_u64_at(cell: &mut Cell, base: u64, off: u64, v: u64) -> bool {
    base != 0 && base.checked_add(off).is_some_and(|va| write_u64(cell, va, v))
}

#[inline]
fn write_bytes_at(cell: &mut Cell, base: u64, off: u64, bytes: &[u8]) -> bool {
    base != 0 && base.checked_add(off).is_some_and(|va| cell.write_user(va, bytes).is_some())
}

/// Page-chunked zero-alloc C-string reader (1 `read_user` call per page instead of 1 per byte).
fn read_cstr_bytes<'a>(cell: &Cell, va: u64, buf: &'a mut [u8; 128]) -> Option<&'a [u8]> {
    if va == 0 {
        return None;
    }
    let page_rem = (PAGE - (va & (PAGE - 1))) as usize;
    let first = page_rem.min(buf.len());
    cell.read_user(va, &mut buf[..first])?;
    if let Some(pos) = buf[..first].iter().position(|&b| b == 0) {
        return Some(&buf[..pos]);
    }
    if first < buf.len() {
        let va2 = va.checked_add(first as u64)?;
        cell.read_user(va2, &mut buf[first..])?;
        if let Some(pos) = buf[first..].iter().position(|&b| b == 0) {
            return Some(&buf[..first + pos]);
        }
    }
    Some(&buf[..])
}

#[inline]
fn read_cstr_stack<'a>(cell: &Cell, va: u64, buf: &'a mut [u8; 128]) -> Option<&'a str> {
    core::str::from_utf8(read_cstr_bytes(cell, va, buf)?).ok()
}

fn read_string_array(cell: &Cell, ptr_array: u64, count: u32) -> Vec<String> {
    let n = count.min(128) as usize;
    if ptr_array == 0 || n == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(n);
    let mut ptr_buf = [0u8; 128 * 8];
    let mut str_buf = [0u8; 128];
    if cell.read_user(ptr_array, &mut ptr_buf[..n * 8]).is_some() {
        for chunk in ptr_buf[..n * 8].chunks_exact(8) {
            let s_va = u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            if let Some(bytes) = read_cstr_bytes(cell, s_va, &mut str_buf) {
                out.push(String::from_utf8_lossy(bytes).into_owned());
            }
        }
    } else {
        for i in 0..n as u64 {
            let Some(s_va) = read_u64_at(cell, ptr_array, i * 8) else {
                break;
            };
            if let Some(bytes) = read_cstr_bytes(cell, s_va, &mut str_buf) {
                out.push(String::from_utf8_lossy(bytes).into_owned());
            }
        }
    }
    out
}

fn write_ext_props(cell: &mut Cell, count_va: u64, props_va: u64, list: &[(&str, u32)]) -> i32 {
    if count_va == 0 {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if props_va == 0 {
        write_u32(cell, count_va, list.len() as u32);
        return VK_SUCCESS;
    }
    let req = read_u32(cell, count_va).unwrap_or(0) as usize;
    let n = req.min(list.len());
    // VkExtensionProperties: char extensionName[256] + uint32 specVersion = 260 bytes.
    // Batch up to 8 entries per guest write to amortize page-table lookup cost.
    const BATCH: usize = 8;
    let mut batch_buf = [0u8; 260 * BATCH];
    let mut written = 0usize;
    while written < n {
        let chunk = (n - written).min(BATCH);
        let byte_len = chunk * 260;
        batch_buf[..byte_len].fill(0);
        for j in 0..chunk {
            let (name, spec) = list[written + j];
            let nb = name.as_bytes();
            let copy_n = nb.len().min(255);
            let base = j * 260;
            batch_buf[base..base + copy_n].copy_from_slice(&nb[..copy_n]);
            batch_buf[base + 256..base + 260].copy_from_slice(&spec.to_le_bytes());
        }
        let Some(dst_va) = props_va.checked_add((written as u64) * 260) else {
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        if cell.write_user(dst_va, &batch_buf[..byte_len]).is_none() {
            // Fall back per-entry so partial-page error semantics remain exact.
            for j in 0..chunk {
                let Some(entry_va) = props_va.checked_add(((written + j) as u64) * 260) else {
                    return VK_ERROR_OUT_OF_HOST_MEMORY;
                };
                let base = j * 260;
                if cell.write_user(entry_va, &batch_buf[base..base + 260]).is_none() {
                    return VK_ERROR_OUT_OF_HOST_MEMORY;
                }
            }
        }
        written += chunk;
    }
    write_u32(cell, count_va, n as u32);
    if n < list.len() { 5 /* VK_INCOMPLETE */ } else { VK_SUCCESS }
}

fn write_phys_dev_props(cell: &mut Cell, va: u64, info: &PhysDevInfo) -> bool {
    if va == 0 {
        return false;
    }
    // VkPhysicalDeviceProperties (824 bytes on x64)
    let mut b = [0u8; 824];
    b[0..4].copy_from_slice(&info.api_version.to_le_bytes());
    b[4..8].copy_from_slice(&info.driver_version.to_le_bytes());
    b[8..12].copy_from_slice(&info.vendor_id.to_le_bytes());
    b[12..16].copy_from_slice(&info.device_id.to_le_bytes());
    b[16..20].copy_from_slice(&info.device_type.to_le_bytes());
    let nb = info.device_name.as_bytes();
    let cn = nb.len().min(255);
    b[20..20 + cn].copy_from_slice(&nb[..cn]);
    b[276..292].copy_from_slice(&info.pipeline_cache_uuid);
    // VkPhysicalDeviceLimits key fields starting at offset 296:
    b[296..300].copy_from_slice(&16384u32.to_le_bytes()); // maxImageDimension2D = 16384 (at +300)
    b[300..304].copy_from_slice(&16384u32.to_le_bytes());
    b[368..372].copy_from_slice(&16u32.to_le_bytes()); // maxPushConstantsSize/bound sets etc.
    b[464..468].copy_from_slice(&256u32.to_le_bytes()); // maxPushConstantsSize = 256
    cell.write_user(va, &b).is_some()
}

const ALL_FEATURES_TRUE: [u8; 220] = {
    let mut f = [0u8; 220];
    let mut off = 0;
    while off < 220 {
        f[off] = 1;
        off += 4;
    }
    f
};

const QUEUE_FAMILY_PROPS: [u8; 24] = [
    0x0F, 0, 0, 0, // queueFlags = 0xF
    4, 0, 0, 0, // queueCount = 4
    64, 0, 0, 0, // timestampValidBits = 64
    1, 0, 0, 0, // minImageTransferGranularity.width = 1
    1, 0, 0, 0, // height = 1
    1, 0, 0, 0, // depth = 1
];

const PHYS_DEV_MEMORY_PROPS: [u8; 520] = {
    let mut mp = [0u8; 520];
    mp[0] = 2; // memoryTypeCount = 2
    mp[4] = 1; // memoryTypes[0].propertyFlags = DEVICE_LOCAL (1)
    mp[12] = 6; // memoryTypes[1].propertyFlags = HOST_VISIBLE | HOST_COHERENT (6)
    mp[260] = 1; // memoryHeapCount = 1
    let heap_bytes = (8u64 << 30).to_le_bytes();
    let mut i = 0;
    while i < 8 {
        mp[264 + i] = heap_bytes[i];
        i += 1;
    }
    mp[272] = 1; // memoryHeaps[0].flags = DEVICE_LOCAL (1)
    mp
};

const FORMAT_PROPS: [u8; 12] = [
    0xFF, 0xFF, 0xFF, 0x1F,
    0xFF, 0xFF, 0xFF, 0x1F,
    0xFF, 0xFF, 0xFF, 0x00,
];

const IMAGE_FORMAT_PROPS2: [u8; 32] = {
    let mut props = [0u8; 32];
    let b16k = 16384u32.to_le_bytes();
    let b2k = 2048u32.to_le_bytes();
    let b15 = 15u32.to_le_bytes();
    let b4g = (1u64 << 32).to_le_bytes();
    let mut i = 0;
    while i < 4 {
        props[i] = b16k[i];
        props[4 + i] = b16k[i];
        props[8 + i] = b2k[i];
        props[12 + i] = b15[i];
        props[16 + i] = b2k[i];
        props[20 + i] = b15[i];
        i += 1;
    }
    let mut j = 0;
    while j < 8 {
        props[24 + j] = b4g[j];
        j += 1;
    }
    props
};

const BUFFER_MEM_REQS: [u8; 24] = {
    let mut req = [0u8; 24];
    let sz = 4096u64.to_le_bytes();
    let al = 256u64.to_le_bytes();
    let mut i = 0;
    while i < 8 {
        req[i] = sz[i];
        req[8 + i] = al[i];
        i += 1;
    }
    req[16] = 0b11;
    req
};

const IMAGE_MEM_REQS: [u8; 24] = {
    let mut req = [0u8; 24];
    let sz = (64u64 << 10).to_le_bytes();
    let al = 4096u64.to_le_bytes();
    let mut i = 0;
    while i < 8 {
        req[i] = sz[i];
        req[8 + i] = al[i];
        i += 1;
    }
    req[16] = 0b11;
    req
};

const SURFACE_FORMATS: [(u32, u32); 3] = [
    (VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR),
    (VK_FORMAT_B8G8R8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR),
    (VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR),
];

const SURFACE_FORMATS_V1_BYTES: [u8; 24] = {
    let mut b = [0u8; 24];
    let mut i = 0;
    while i < 3 {
        let f = SURFACE_FORMATS[i].0.to_le_bytes();
        let c = SURFACE_FORMATS[i].1.to_le_bytes();
        let mut j = 0;
        while j < 4 {
            b[i * 8 + j] = f[j];
            b[i * 8 + 4 + j] = c[j];
            j += 1;
        }
        i += 1;
    }
    b
};

const SURFACE_PRESENT_MODES_BYTES: [u8; 12] = {
    let modes = [
        VK_PRESENT_MODE_FIFO_KHR,
        VK_PRESENT_MODE_MAILBOX_KHR,
        VK_PRESENT_MODE_IMMEDIATE_KHR,
    ];
    let mut b = [0u8; 12];
    let mut i = 0;
    while i < 3 {
        let m = modes[i].to_le_bytes();
        let mut j = 0;
        while j < 4 {
            b[i * 4 + j] = m[j];
            j += 1;
        }
        i += 1;
    }
    b
};

#[derive(Clone, Copy)]
enum EntryOp {
    GetProcAddr,
    NoopSuccess,
    EnumerateInstanceVersion,
    EnumerateInstanceExtensionProperties,
    EnumerateInstanceLayerProperties,
    CreateInstance,
    DestroyInstance,
    EnumeratePhysicalDevices,
    GetPhysDevProps(bool),
    GetPhysDevFeatures(bool),
    GetPhysDevQueueFamilyProps(bool),
    GetPhysDevMemProps(bool),
    GetPhysDevFormatProps(bool),
    GetPhysDevImageFormatProps2,
    EnumerateDeviceExtensionProperties,
    CreateDevice,
    DestroyDevice,
    GetDeviceQueue,
    GetDeviceQueue2,
    CreateWin32Surface,
    CreateSexosSurface,
    PresentationSupport,
    DestroySurface,
    GetPhysDevSurfaceSupport,
    GetPhysDevSurfaceCaps(bool),
    GetPhysDevSurfaceFormats(bool),
    GetPhysDevSurfacePresentModes,
    CreateSwapchain,
    DestroySwapchain,
    GetSwapchainImages,
    AcquireNextImage(bool),
    QueuePresent,
    AllocateMemory,
    FreeMemory,
    MapMemory,
    GetBufferMemReqs(bool),
    GetImageMemReqs(bool),
    CreateSimple(HandleKind),
    DestroySimple(HandleKind),
    GetBufferDeviceAddress,
    CreateFence,
    ResetFences,
    GetFenceStatus,
    CreateSemaphore,
    GetSemaphoreCounterValue,
    SignalSemaphore,
    AllocateCommandBuffers,
    FreeCommandBuffers,
    ResetCommandBuffer,
    AllocateDescriptorSets,
    FreeDescriptorSets,
    CreatePipelines,
    GetPipelineCacheData,
    QueueSubmit,
    CmdSimple(CmdRecord),
    CmdBindPipeline,
    CmdDraw,
    CmdDrawIndexed,
    CmdDispatch,
    Unsupported,
}

const fn classify_entrypoint(name: &'static str) -> EntryOp {
    let b = name.as_bytes();
    if bytes_eq(b, b"vkGetInstanceProcAddr")
        || bytes_eq(b, b"vkGetDeviceProcAddr")
        || bytes_eq(b, b"wine_vk_get_device_proc_addr")
    {
        return EntryOp::GetProcAddr;
    }
    if bytes_eq(b, b"wine_vk_init")
        || bytes_eq(b, b"vkUnmapMemory")
        || bytes_eq(b, b"vkFlushMappedMemoryRanges")
        || bytes_eq(b, b"vkInvalidateMappedMemoryRanges")
        || bytes_eq(b, b"vkBindBufferMemory")
        || bytes_eq(b, b"vkBindBufferMemory2")
        || bytes_eq(b, b"vkBindBufferMemory2KHR")
        || bytes_eq(b, b"vkBindImageMemory")
        || bytes_eq(b, b"vkBindImageMemory2")
        || bytes_eq(b, b"vkBindImageMemory2KHR")
        || bytes_eq(b, b"vkQueueWaitIdle")
        || bytes_eq(b, b"vkDeviceWaitIdle")
        || bytes_eq(b, b"vkResetCommandPool")
        || bytes_eq(b, b"vkBeginCommandBuffer")
        || bytes_eq(b, b"vkEndCommandBuffer")
        || bytes_eq(b, b"vkUpdateDescriptorSets")
        || bytes_eq(b, b"vkResetDescriptorPool")
        || bytes_eq(b, b"vkWaitForFences")
        || bytes_eq(b, b"vkWaitSemaphores")
        || bytes_eq(b, b"vkWaitSemaphoresKHR")
        || bytes_eq(b, b"vkGetQueryPoolResults")
    {
        return EntryOp::NoopSuccess;
    }
    if starts_with_bytes(b, b"vkCmd") {
        if bytes_eq(b, b"vkCmdBeginRendering") || bytes_eq(b, b"vkCmdBeginRenderingKHR") {
            return EntryOp::CmdSimple(CmdRecord::BeginRendering);
        }
        if bytes_eq(b, b"vkCmdEndRendering") || bytes_eq(b, b"vkCmdEndRenderingKHR") {
            return EntryOp::CmdSimple(CmdRecord::EndRendering);
        }
        if bytes_eq(b, b"vkCmdPipelineBarrier")
            || bytes_eq(b, b"vkCmdPipelineBarrier2")
            || bytes_eq(b, b"vkCmdPipelineBarrier2KHR")
        {
            return EntryOp::CmdSimple(CmdRecord::Barrier);
        }
        if bytes_eq(b, b"vkCmdBindPipeline") {
            return EntryOp::CmdBindPipeline;
        }
        if bytes_eq(b, b"vkCmdDraw") {
            return EntryOp::CmdDraw;
        }
        if bytes_eq(b, b"vkCmdDrawIndexed") {
            return EntryOp::CmdDrawIndexed;
        }
        if bytes_eq(b, b"vkCmdDispatch") {
            return EntryOp::CmdDispatch;
        }
        if bytes_eq(b, b"vkCmdBeginTransformFeedbackEXT") {
            return EntryOp::CmdSimple(CmdRecord::TransformFeedback(true));
        }
        if bytes_eq(b, b"vkCmdEndTransformFeedbackEXT") {
            return EntryOp::CmdSimple(CmdRecord::TransformFeedback(false));
        }
        if bytes_eq(b, b"vkCmdCopyBuffer")
            || bytes_eq(b, b"vkCmdCopyImage")
            || bytes_eq(b, b"vkCmdCopyBufferToImage")
            || bytes_eq(b, b"vkCmdCopyImageToBuffer")
            || bytes_eq(b, b"vkCmdBlitImage")
        {
            return EntryOp::CmdSimple(CmdRecord::CopyOrBlit);
        }
        if bytes_eq(b, b"vkCmdResetQueryPool")
            || bytes_eq(b, b"vkCmdBeginQuery")
            || bytes_eq(b, b"vkCmdEndQuery")
            || bytes_eq(b, b"vkCmdWriteTimestamp")
            || bytes_eq(b, b"vkCmdWriteTimestamp2")
            || bytes_eq(b, b"vkCmdWriteTimestamp2KHR")
        {
            return EntryOp::CmdSimple(CmdRecord::Query);
        }
        return EntryOp::CmdSimple(CmdRecord::DynamicState(name));
    }
    if bytes_eq(b, b"vkEnumerateInstanceVersion") { return EntryOp::EnumerateInstanceVersion; }
    if bytes_eq(b, b"vkEnumerateInstanceExtensionProperties") { return EntryOp::EnumerateInstanceExtensionProperties; }
    if bytes_eq(b, b"vkEnumerateInstanceLayerProperties") { return EntryOp::EnumerateInstanceLayerProperties; }
    if bytes_eq(b, b"vkCreateInstance") { return EntryOp::CreateInstance; }
    if bytes_eq(b, b"vkDestroyInstance") { return EntryOp::DestroyInstance; }
    if bytes_eq(b, b"vkEnumeratePhysicalDevices") { return EntryOp::EnumeratePhysicalDevices; }
    if bytes_eq(b, b"vkGetPhysicalDeviceProperties") { return EntryOp::GetPhysDevProps(false); }
    if bytes_eq(b, b"vkGetPhysicalDeviceProperties2") || bytes_eq(b, b"vkGetPhysicalDeviceProperties2KHR") {
        return EntryOp::GetPhysDevProps(true);
    }
    if bytes_eq(b, b"vkGetPhysicalDeviceFeatures") { return EntryOp::GetPhysDevFeatures(false); }
    if bytes_eq(b, b"vkGetPhysicalDeviceFeatures2") || bytes_eq(b, b"vkGetPhysicalDeviceFeatures2KHR") {
        return EntryOp::GetPhysDevFeatures(true);
    }
    if bytes_eq(b, b"vkGetPhysicalDeviceQueueFamilyProperties") { return EntryOp::GetPhysDevQueueFamilyProps(false); }
    if bytes_eq(b, b"vkGetPhysicalDeviceQueueFamilyProperties2")
        || bytes_eq(b, b"vkGetPhysicalDeviceQueueFamilyProperties2KHR")
    {
        return EntryOp::GetPhysDevQueueFamilyProps(true);
    }
    if bytes_eq(b, b"vkGetPhysicalDeviceMemoryProperties") { return EntryOp::GetPhysDevMemProps(false); }
    if bytes_eq(b, b"vkGetPhysicalDeviceMemoryProperties2")
        || bytes_eq(b, b"vkGetPhysicalDeviceMemoryProperties2KHR")
    {
        return EntryOp::GetPhysDevMemProps(true);
    }
    if bytes_eq(b, b"vkGetPhysicalDeviceFormatProperties") { return EntryOp::GetPhysDevFormatProps(false); }
    if bytes_eq(b, b"vkGetPhysicalDeviceFormatProperties2") { return EntryOp::GetPhysDevFormatProps(true); }
    if bytes_eq(b, b"vkGetPhysicalDeviceImageFormatProperties2") { return EntryOp::GetPhysDevImageFormatProps2; }
    if bytes_eq(b, b"vkEnumerateDeviceExtensionProperties") { return EntryOp::EnumerateDeviceExtensionProperties; }
    if bytes_eq(b, b"vkCreateDevice") { return EntryOp::CreateDevice; }
    if bytes_eq(b, b"vkDestroyDevice") { return EntryOp::DestroyDevice; }
    if bytes_eq(b, b"vkGetDeviceQueue") { return EntryOp::GetDeviceQueue; }
    if bytes_eq(b, b"vkGetDeviceQueue2") { return EntryOp::GetDeviceQueue2; }
    if bytes_eq(b, b"vkCreateWin32SurfaceKHR") { return EntryOp::CreateWin32Surface; }
    if bytes_eq(b, b"vkCreateSexosSurfaceSEX") { return EntryOp::CreateSexosSurface; }
    if bytes_eq(b, b"vkGetPhysicalDeviceWin32PresentationSupportKHR")
        || bytes_eq(b, b"vkGetPhysicalDeviceSexosPresentationSupportSEX")
    {
        return EntryOp::PresentationSupport;
    }
    if bytes_eq(b, b"vkDestroySurfaceKHR") { return EntryOp::DestroySurface; }
    if bytes_eq(b, b"vkGetPhysicalDeviceSurfaceSupportKHR") { return EntryOp::GetPhysDevSurfaceSupport; }
    if bytes_eq(b, b"vkGetPhysicalDeviceSurfaceCapabilitiesKHR") { return EntryOp::GetPhysDevSurfaceCaps(false); }
    if bytes_eq(b, b"vkGetPhysicalDeviceSurfaceCapabilities2KHR") { return EntryOp::GetPhysDevSurfaceCaps(true); }
    if bytes_eq(b, b"vkGetPhysicalDeviceSurfaceFormatsKHR") { return EntryOp::GetPhysDevSurfaceFormats(false); }
    if bytes_eq(b, b"vkGetPhysicalDeviceSurfaceFormats2KHR") { return EntryOp::GetPhysDevSurfaceFormats(true); }
    if bytes_eq(b, b"vkGetPhysicalDeviceSurfacePresentModesKHR") { return EntryOp::GetPhysDevSurfacePresentModes; }
    if bytes_eq(b, b"vkCreateSwapchainKHR") { return EntryOp::CreateSwapchain; }
    if bytes_eq(b, b"vkDestroySwapchainKHR") { return EntryOp::DestroySwapchain; }
    if bytes_eq(b, b"vkGetSwapchainImagesKHR") { return EntryOp::GetSwapchainImages; }
    if bytes_eq(b, b"vkAcquireNextImageKHR") { return EntryOp::AcquireNextImage(false); }
    if bytes_eq(b, b"vkAcquireNextImage2KHR") { return EntryOp::AcquireNextImage(true); }
    if bytes_eq(b, b"vkQueuePresentKHR") { return EntryOp::QueuePresent; }
    if bytes_eq(b, b"vkAllocateMemory") { return EntryOp::AllocateMemory; }
    if bytes_eq(b, b"vkFreeMemory") { return EntryOp::FreeMemory; }
    if bytes_eq(b, b"vkMapMemory") { return EntryOp::MapMemory; }
    if bytes_eq(b, b"vkGetBufferMemoryRequirements") { return EntryOp::GetBufferMemReqs(false); }
    if bytes_eq(b, b"vkGetBufferMemoryRequirements2") { return EntryOp::GetBufferMemReqs(true); }
    if bytes_eq(b, b"vkGetImageMemoryRequirements") { return EntryOp::GetImageMemReqs(false); }
    if bytes_eq(b, b"vkGetImageMemoryRequirements2") { return EntryOp::GetImageMemReqs(true); }
    if bytes_eq(b, b"vkCreateBuffer") { return EntryOp::CreateSimple(HandleKind::Buffer); }
    if bytes_eq(b, b"vkCreateImage") { return EntryOp::CreateSimple(HandleKind::Image); }
    if bytes_eq(b, b"vkCreateImageView") { return EntryOp::CreateSimple(HandleKind::ImageView); }
    if bytes_eq(b, b"vkCreateSampler") { return EntryOp::CreateSimple(HandleKind::Sampler); }
    if bytes_eq(b, b"vkCreateShaderModule") { return EntryOp::CreateSimple(HandleKind::ShaderModule); }
    if bytes_eq(b, b"vkCreateDescriptorSetLayout") { return EntryOp::CreateSimple(HandleKind::DescriptorSetLayout); }
    if bytes_eq(b, b"vkCreatePipelineLayout") { return EntryOp::CreateSimple(HandleKind::PipelineLayout); }
    if bytes_eq(b, b"vkCreateDescriptorPool") { return EntryOp::CreateSimple(HandleKind::DescriptorPool); }
    if bytes_eq(b, b"vkCreatePipelineCache") { return EntryOp::CreateSimple(HandleKind::PipelineCache); }
    if bytes_eq(b, b"vkCreateCommandPool") { return EntryOp::CreateSimple(HandleKind::CommandPool); }
    if bytes_eq(b, b"vkCreateQueryPool") { return EntryOp::CreateSimple(HandleKind::QueryPool); }
    if bytes_eq(b, b"vkDestroyBuffer") { return EntryOp::DestroySimple(HandleKind::Buffer); }
    if bytes_eq(b, b"vkDestroyImage") { return EntryOp::DestroySimple(HandleKind::Image); }
    if bytes_eq(b, b"vkDestroyImageView") { return EntryOp::DestroySimple(HandleKind::ImageView); }
    if bytes_eq(b, b"vkDestroySampler") { return EntryOp::DestroySimple(HandleKind::Sampler); }
    if bytes_eq(b, b"vkDestroyShaderModule") { return EntryOp::DestroySimple(HandleKind::ShaderModule); }
    if bytes_eq(b, b"vkDestroyDescriptorSetLayout") { return EntryOp::DestroySimple(HandleKind::DescriptorSetLayout); }
    if bytes_eq(b, b"vkDestroyPipelineLayout") { return EntryOp::DestroySimple(HandleKind::PipelineLayout); }
    if bytes_eq(b, b"vkDestroyDescriptorPool") { return EntryOp::DestroySimple(HandleKind::DescriptorPool); }
    if bytes_eq(b, b"vkDestroyPipelineCache") { return EntryOp::DestroySimple(HandleKind::PipelineCache); }
    if bytes_eq(b, b"vkDestroyCommandPool") { return EntryOp::DestroySimple(HandleKind::CommandPool); }
    if bytes_eq(b, b"vkDestroyQueryPool") { return EntryOp::DestroySimple(HandleKind::QueryPool); }
    if bytes_eq(b, b"vkDestroyPipeline") { return EntryOp::DestroySimple(HandleKind::Pipeline); }
    if bytes_eq(b, b"vkDestroyFence") { return EntryOp::DestroySimple(HandleKind::Fence); }
    if bytes_eq(b, b"vkDestroySemaphore") { return EntryOp::DestroySimple(HandleKind::Semaphore); }
    if bytes_eq(b, b"vkGetBufferDeviceAddress") || bytes_eq(b, b"vkGetBufferDeviceAddressKHR") {
        return EntryOp::GetBufferDeviceAddress;
    }
    if bytes_eq(b, b"vkCreateFence") { return EntryOp::CreateFence; }
    if bytes_eq(b, b"vkResetFences") { return EntryOp::ResetFences; }
    if bytes_eq(b, b"vkGetFenceStatus") { return EntryOp::GetFenceStatus; }
    if bytes_eq(b, b"vkCreateSemaphore") { return EntryOp::CreateSemaphore; }
    if bytes_eq(b, b"vkGetSemaphoreCounterValue") || bytes_eq(b, b"vkGetSemaphoreCounterValueKHR") {
        return EntryOp::GetSemaphoreCounterValue;
    }
    if bytes_eq(b, b"vkSignalSemaphore") || bytes_eq(b, b"vkSignalSemaphoreKHR") {
        return EntryOp::SignalSemaphore;
    }
    if bytes_eq(b, b"vkAllocateCommandBuffers") { return EntryOp::AllocateCommandBuffers; }
    if bytes_eq(b, b"vkFreeCommandBuffers") { return EntryOp::FreeCommandBuffers; }
    if bytes_eq(b, b"vkResetCommandBuffer") { return EntryOp::ResetCommandBuffer; }
    if bytes_eq(b, b"vkAllocateDescriptorSets") { return EntryOp::AllocateDescriptorSets; }
    if bytes_eq(b, b"vkFreeDescriptorSets") { return EntryOp::FreeDescriptorSets; }
    if bytes_eq(b, b"vkCreateGraphicsPipelines") || bytes_eq(b, b"vkCreateComputePipelines") {
        return EntryOp::CreatePipelines;
    }
    if bytes_eq(b, b"vkGetPipelineCacheData") { return EntryOp::GetPipelineCacheData; }
    if bytes_eq(b, b"vkQueueSubmit") || bytes_eq(b, b"vkQueueSubmit2") || bytes_eq(b, b"vkQueueSubmit2KHR") {
        return EntryOp::QueueSubmit;
    }
    EntryOp::Unsupported
}

const ENTRY_OPS: [EntryOp; VK_ENTRYPOINTS.len()] = {
    let mut ops = [EntryOp::Unsupported; VK_ENTRYPOINTS.len()];
    let mut i = 0;
    while i < VK_ENTRYPOINTS.len() {
        ops[i] = classify_entrypoint(VK_ENTRYPOINTS[i]);
        i += 1;
    }
    ops
};

const _: () = {
    let mut i = 0;
    while i < ENTRY_OPS.len() {
        if matches!(ENTRY_OPS[i], EntryOp::Unsupported) {
            panic!("unclassified Vulkan entrypoint in VK_ENTRYPOINTS");
        }
        i += 1;
    }
};

struct PendingPresents {
    items: [(u64, u32, u32, u32); 16],
    len: usize,
}

impl PendingPresents {
    #[inline]
    const fn new() -> Self {
        Self {
            items: [(0, 0, 0, 0); 16],
            len: 0,
        }
    }

    #[inline]
    fn push(&mut self, item: (u64, u32, u32, u32)) {
        if self.len < self.items.len() {
            self.items[self.len] = item;
            self.len += 1;
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn as_slice(&self) -> &[(u64, u32, u32, u32)] {
        &self.items[..self.len]
    }
}

/// Executes Vulkan entrypoint `entry_id` against `WinProcess` + `Host`.
pub fn dispatch(p: &mut WinProcess, entry_id: u32, regs: &Regs, host: &mut impl Host) -> u64 {
    p.vk.translator.calls += 1;
    let Some(&op) = ENTRY_OPS.get(entry_id as usize) else {
        return VK_ERROR_INITIALIZATION_FAILED as i64 as u64;
    };
    let is_present = matches!(op, EntryOp::QueuePresent);
    let mut pending_presents = PendingPresents::new();
    let now_us = if is_present {
        host.now_ms().saturating_mul(1000)
    } else {
        0
    };
    let (res, wait_us) = if let Some(ext) = host.vulkan_backend() {
        let r = dispatch_with_backend(
            &mut p.cell,
            &p.windows,
            &mut p.vk.translator,
            ext,
            op,
            regs,
            &mut pending_presents,
        );
        let wait = if !pending_presents.is_empty() {
            ext.pace_after_present(now_us)
        } else {
            0
        };
        (r, wait)
    } else {
        let r = dispatch_with_backend(
            &mut p.cell,
            &p.windows,
            &mut p.vk.translator,
            &mut p.vk.backend,
            op,
            regs,
            &mut pending_presents,
        );
        let wait = if !pending_presents.is_empty() {
            p.vk.backend.pace_after_present(now_us)
        } else {
            0
        };
        (r, wait)
    };
    for &(sid, w, h, idx) in pending_presents.as_slice() {
        host.present_surface(sid, w, h, idx);
    }
    if wait_us >= 1000 {
        host.sleep((wait_us / 1000).min(16) as u32);
    }
    res
}

fn write_u64_slice_user(cell: &mut Cell, out_va: u64, vals: &[u64]) {
    if out_va == 0 || vals.is_empty() {
        return;
    }
    let mut buf = [0u8; 64 * 8];
    let n = vals.len().min(64);
    for (i, &v) in vals[..n].iter().enumerate() {
        buf[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
    }
    if cell.write_user(out_va, &buf[..n * 8]).is_none() {
        for (i, &v) in vals[..n].iter().enumerate() {
            write_u64_at(cell, out_va, (i as u64) * 8, v);
        }
    }
}

fn dispatch_with_backend(
    cell: &mut Cell,
    windows: &crate::window::WindowManager,
    vk: &mut VkTranslator,
    backend: &mut dyn VulkanBackend,
    op: EntryOp,
    regs: &Regs,
    pending_presents: &mut PendingPresents,
) -> u64 {
    // Fast-path Win64 register args (zero guest memory reads for args 0..3; stack args 4..5
    // are loaded lazily ONLY in the three entrypoints that use them).
    let (a0, a1, a2, a3) = (
        regs.rcx,
        regs.rdx,
        regs.r8,
        win64_arg(cell, regs, 3).unwrap_or(0),
    );

    let res: i64 = match op {
        EntryOp::CmdSimple(rec) => {
            if let Some(hcmd) = vk.handles.get_dispatchable(a0, HandleKind::CommandBuffer) {
                backend.record_cmd(hcmd, rec);
            }
            0
        }
        EntryOp::CmdBindPipeline => {
            if let Some(hcmd) = vk.handles.get_dispatchable(a0, HandleKind::CommandBuffer) {
                backend.record_cmd(hcmd, CmdRecord::BindPipeline(a1 as u32, a2));
            }
            0
        }
        EntryOp::CmdDraw => {
            if let Some(hcmd) = vk.handles.get_dispatchable(a0, HandleKind::CommandBuffer) {
                backend.record_cmd(hcmd, CmdRecord::Draw(a1 as u32, a2 as u32));
            }
            0
        }
        EntryOp::CmdDrawIndexed => {
            if let Some(hcmd) = vk.handles.get_dispatchable(a0, HandleKind::CommandBuffer) {
                backend.record_cmd(hcmd, CmdRecord::DrawIndexed(a1 as u32, a2 as u32));
            }
            0
        }
        EntryOp::CmdDispatch => {
            if let Some(hcmd) = vk.handles.get_dispatchable(a0, HandleKind::CommandBuffer) {
                backend.record_cmd(hcmd, CmdRecord::Dispatch(a1 as u32, a2 as u32, a3 as u32));
            }
            0
        }
        EntryOp::NoopSuccess => VK_SUCCESS as i64,
        EntryOp::GetProcAddr => {
            let mut name_buf = [0u8; 128];
            let Some(fn_name) = read_cstr_stack(cell, a1, &mut name_buf) else {
                return 0;
            };
            return vk.proc_addr(cell, fn_name);
        }
        EntryOp::EnumerateInstanceVersion => {
            write_u32(cell, a0, VK_API_VERSION_1_3);
            VK_SUCCESS as i64
        }
        EntryOp::EnumerateInstanceExtensionProperties => {
            write_ext_props(cell, a1, a2, INSTANCE_EXTENSIONS) as i64
        }
        EntryOp::EnumerateInstanceLayerProperties => {
            write_u32(cell, a0, 0);
            VK_SUCCESS as i64
        }
        EntryOp::CreateInstance => {
            let ci_va = a0;
            let inst_out = a2;
            let ext_count = read_u32_at(cell, ci_va, 48).unwrap_or(0);
            let ext_pp = read_u64_at(cell, ci_va, 56).unwrap_or(0);
            let exts = read_string_array(cell, ext_pp, ext_count);
            match backend.create_instance(VK_API_VERSION_1_3, &exts) {
                Ok(h) => {
                    let g = vk
                        .handles
                        .alloc_dispatchable(cell, HandleKind::Instance, h, &mut vk.handles_mapped)
                        .unwrap_or(0);
                    if g != 0 && write_u64(cell, inst_out, g) {
                        VK_SUCCESS as i64
                    } else {
                        if g != 0 {
                            vk.handles.remove_dispatchable(g, HandleKind::Instance);
                        }
                        backend.destroy_instance(h);
                        VK_ERROR_OUT_OF_HOST_MEMORY as i64
                    }
                }
                Err(e) => e as i64,
            }
        }
        EntryOp::DestroyInstance => {
            if let Some(h) = vk.handles.remove_dispatchable(a0, HandleKind::Instance) {
                backend.destroy_instance(h);
            }
            0
        }
        EntryOp::EnumeratePhysicalDevices => {
            let Some(inst) = vk.handles.get_dispatchable(a0, HandleKind::Instance) else {
                return VK_ERROR_INITIALIZATION_FAILED as i64 as u64;
            };
            let (count_va, devs_va) = (a1, a2);
            let Ok(phys) = backend.enumerate_physical_devices(inst) else {
                return VK_ERROR_INITIALIZATION_FAILED as i64 as u64;
            };
            if devs_va == 0 {
                write_u32(cell, count_va, phys.len() as u32);
                VK_SUCCESS as i64
            } else {
                let req = read_u32(cell, count_va).unwrap_or(0) as usize;
                let n = req.min(phys.len());
                for (i, &ph) in phys.iter().take(n).enumerate() {
                    let g = vk
                        .handles
                        .alloc_dispatchable(cell, HandleKind::PhysicalDevice, ph, &mut vk.handles_mapped)
                        .unwrap_or(0);
                    write_u64_at(cell, devs_va, (i as u64) * 8, g);
                }
                write_u32(cell, count_va, n as u32);
                if n < phys.len() { 5 /* VK_INCOMPLETE */ } else { VK_SUCCESS as i64 }
            }
        }
        EntryOp::GetPhysDevProps(is_v2) => {
            if let Some(ph) = vk.handles.get_dispatchable(a0, HandleKind::PhysicalDevice) {
                let info = backend.physical_device_info(ph);
                let out_va = if is_v2 { a1.checked_add(16).unwrap_or(0) } else { a1 };
                write_phys_dev_props(cell, out_va, &info);
            }
            0
        }
        EntryOp::GetPhysDevFeatures(is_v2) => {
            let off = if is_v2 { 16 } else { 0 };
            let _ = write_bytes_at(cell, a1, off, &ALL_FEATURES_TRUE);
            0
        }
        EntryOp::GetPhysDevQueueFamilyProps(is_v2) => {
            let (count_va, out_va) = (a1, a2);
            if out_va == 0 {
                write_u32(cell, count_va, 1);
            } else {
                let off = if is_v2 { 16 } else { 0 };
                let _ = write_bytes_at(cell, out_va, off, &QUEUE_FAMILY_PROPS);
                write_u32(cell, count_va, 1);
            }
            0
        }
        EntryOp::GetPhysDevMemProps(is_v2) => {
            let off = if is_v2 { 16 } else { 0 };
            let _ = write_bytes_at(cell, a1, off, &PHYS_DEV_MEMORY_PROPS);
            0
        }
        EntryOp::GetPhysDevFormatProps(is_v2) => {
            let off = if is_v2 { 16 } else { 0 };
            let _ = write_bytes_at(cell, a2, off, &FORMAT_PROPS);
            0
        }
        EntryOp::GetPhysDevImageFormatProps2 => {
            let _ = write_bytes_at(cell, a2, 16, &IMAGE_FORMAT_PROPS2);
            VK_SUCCESS as i64
        }
        EntryOp::EnumerateDeviceExtensionProperties => {
            write_ext_props(cell, a2, a3, DEVICE_EXTENSIONS) as i64
        }
        EntryOp::CreateDevice => {
            let Some(phys) = vk.handles.get_dispatchable(a0, HandleKind::PhysicalDevice) else {
                return VK_ERROR_INITIALIZATION_FAILED as i64 as u64;
            };
            let ci_va = a1;
            let dev_out = a3;
            let ext_count = read_u32_at(cell, ci_va, 40).unwrap_or(0);
            let ext_pp = read_u64_at(cell, ci_va, 48).unwrap_or(0);
            let exts = read_string_array(cell, ext_pp, ext_count);
            match backend.create_device(phys, &exts) {
                Ok(h) => {
                    let g = vk
                        .handles
                        .alloc_dispatchable(cell, HandleKind::Device, h, &mut vk.handles_mapped)
                        .unwrap_or(0);
                    if g != 0 && write_u64(cell, dev_out, g) {
                        VK_SUCCESS as i64
                    } else {
                        if g != 0 {
                            vk.handles.remove_dispatchable(g, HandleKind::Device);
                        }
                        backend.destroy_device(h);
                        VK_ERROR_OUT_OF_HOST_MEMORY as i64
                    }
                }
                Err(e) => e as i64,
            }
        }
        EntryOp::DestroyDevice => {
            if let Some(h) = vk.handles.remove_dispatchable(a0, HandleKind::Device) {
                backend.destroy_device(h);
            }
            0
        }
        EntryOp::GetDeviceQueue => {
            if let Some(dev) = vk.handles.get_dispatchable(a0, HandleKind::Device) {
                let h = backend.get_device_queue(dev, a1 as u32, a2 as u32);
                let g = vk
                    .handles
                    .alloc_dispatchable(cell, HandleKind::Queue, h, &mut vk.handles_mapped)
                    .unwrap_or(0);
                write_u64(cell, a3, g);
            }
            0
        }
        EntryOp::GetDeviceQueue2 => {
            if let Some(dev) = vk.handles.get_dispatchable(a0, HandleKind::Device) {
                let mut pair = [0u8; 8];
                let (fam, idx) = if a1.checked_add(20).is_some_and(|va| cell.read_user(va, &mut pair).is_some()) {
                    (
                        u32::from_le_bytes([pair[0], pair[1], pair[2], pair[3]]),
                        u32::from_le_bytes([pair[4], pair[5], pair[6], pair[7]]),
                    )
                } else {
                    (
                        read_u32_at(cell, a1, 20).unwrap_or(0),
                        read_u32_at(cell, a1, 24).unwrap_or(0),
                    )
                };
                let h = backend.get_device_queue(dev, fam, idx);
                let g = vk
                    .handles
                    .alloc_dispatchable(cell, HandleKind::Queue, h, &mut vk.handles_mapped)
                    .unwrap_or(0);
                write_u64(cell, a2, g);
            }
            0
        }
        EntryOp::CreateWin32Surface => {
            let Some(inst) = vk.handles.get_dispatchable(a0, HandleKind::Instance) else {
                return VK_ERROR_INITIALIZATION_FAILED as i64 as u64;
            };
            let hwnd = read_u64_at(cell, a1, 32).unwrap_or(0);
            let Some(surface_id) = windows.surface_for_hwnd(hwnd) else {
                return VK_ERROR_SURFACE_LOST_KHR as i64 as u64;
            };
            match backend.create_sexos_surface(inst, surface_id) {
                Ok(hs) => {
                    let gs = vk.handles.alloc_non_dispatchable(HandleKind::Surface, hs);
                    write_u64(cell, a3, gs);
                    VK_SUCCESS as i64
                }
                Err(e) => e as i64,
            }
        }
        EntryOp::CreateSexosSurface => {
            let Some(inst) = vk.handles.get_dispatchable(a0, HandleKind::Instance) else {
                return VK_ERROR_INITIALIZATION_FAILED as i64 as u64;
            };
            let sid = read_u64_at(cell, a1, 24).unwrap_or(0);
            match backend.create_sexos_surface(inst, sid) {
                Ok(hs) => {
                    let gs = vk.handles.alloc_non_dispatchable(HandleKind::Surface, hs);
                    write_u64(cell, a3, gs);
                    VK_SUCCESS as i64
                }
                Err(e) => e as i64,
            }
        }
        EntryOp::PresentationSupport => {
            let Some(ph) = vk.handles.get_dispatchable(a0, HandleKind::PhysicalDevice) else {
                return 0;
            };
            backend.presentation_support(ph, a1 as u32) as u64 as i64
        }
        EntryOp::DestroySurface => {
            if let (Some(inst), Some(surf)) = (
                vk.handles.get_dispatchable(a0, HandleKind::Instance),
                vk.handles.remove_non_dispatchable(a1, HandleKind::Surface),
            ) {
                backend.destroy_surface(inst, surf);
            }
            0
        }
        EntryOp::GetPhysDevSurfaceSupport => {
            let ok = vk
                .handles
                .get_dispatchable(a0, HandleKind::PhysicalDevice)
                .is_some_and(|ph| backend.presentation_support(ph, a1 as u32));
            write_u32(cell, a3, ok as u32);
            VK_SUCCESS as i64
        }
        EntryOp::GetPhysDevSurfaceCaps(is_v2) => {
            let (surf_arg, out_off) = if is_v2 {
                (read_u64_at(cell, a1, 16).unwrap_or(0), 16u64)
            } else {
                (a1, 0u64)
            };
            let (Some(ph), Some(surf)) = (
                vk.handles.get_dispatchable(a0, HandleKind::PhysicalDevice),
                vk.handles.get_non_dispatchable(surf_arg, HandleKind::Surface),
            ) else {
                return VK_ERROR_SURFACE_LOST_KHR as i64 as u64;
            };
            match backend.surface_capabilities(ph, surf) {
                Ok(c) => {
                    let mut b = [0u8; 52];
                    b[0..4].copy_from_slice(&c.min_image_count.to_le_bytes());
                    b[4..8].copy_from_slice(&c.max_image_count.to_le_bytes());
                    b[8..12].copy_from_slice(&c.width.to_le_bytes());
                    b[12..16].copy_from_slice(&c.height.to_le_bytes());
                    b[16..20].copy_from_slice(&c.width.to_le_bytes());
                    b[20..24].copy_from_slice(&c.height.to_le_bytes());
                    b[24..28].copy_from_slice(&c.width.to_le_bytes());
                    b[28..32].copy_from_slice(&c.height.to_le_bytes());
                    b[32..36].copy_from_slice(&1u32.to_le_bytes());
                    b[36..40].copy_from_slice(&1u32.to_le_bytes());
                    b[40..44].copy_from_slice(&1u32.to_le_bytes());
                    b[44..48].copy_from_slice(&1u32.to_le_bytes());
                    b[48..52].copy_from_slice(&c.supported_usage_flags.to_le_bytes());
                    let _ = write_bytes_at(cell, a2, out_off, &b);
                    VK_SUCCESS as i64
                }
                Err(e) => e as i64,
            }
        }
        EntryOp::GetPhysDevSurfaceFormats(is_v2) => {
            let (count_va, out_va) = (a2, a3);
            if out_va == 0 {
                write_u32(cell, count_va, SURFACE_FORMATS.len() as u32);
            } else {
                let req = read_u32(cell, count_va).unwrap_or(0) as usize;
                let n = req.min(SURFACE_FORMATS.len());
                if is_v2 {
                    for i in 0..n {
                        let _ = write_bytes_at(
                            cell,
                            out_va,
                            (i as u64) * 24 + 16,
                            &SURFACE_FORMATS_V1_BYTES[i * 8..i * 8 + 8],
                        );
                    }
                } else if n > 0 {
                    let _ = cell.write_user(out_va, &SURFACE_FORMATS_V1_BYTES[..n * 8]);
                }
                write_u32(cell, count_va, n as u32);
            }
            VK_SUCCESS as i64
        }
        EntryOp::GetPhysDevSurfacePresentModes => {
            let (count_va, out_va) = (a2, a3);
            if out_va == 0 {
                write_u32(cell, count_va, 3);
            } else {
                let req = read_u32(cell, count_va).unwrap_or(0) as usize;
                let n = req.min(3);
                if n > 0 {
                    let _ = cell.write_user(out_va, &SURFACE_PRESENT_MODES_BYTES[..n * 4]);
                }
                write_u32(cell, count_va, n as u32);
            }
            VK_SUCCESS as i64
        }
        EntryOp::CreateSwapchain => {
            let Some(dev) = vk.handles.get_dispatchable(a0, HandleKind::Device) else {
                return VK_ERROR_DEVICE_LOST as i64 as u64;
            };
            let ci = a1;
            let mut raw = [0u8; 76];
            let (g_surf, min_ic, img_fmt, color_sp, width, height, usage, present_mode) =
                if ci.checked_add(24).is_some_and(|va| cell.read_user(va, &mut raw).is_some()) {
                    (
                        u64::from_le_bytes([raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7]]),
                        u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
                        u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]),
                        u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]),
                        u32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]]),
                        u32::from_le_bytes([raw[24], raw[25], raw[26], raw[27]]),
                        u32::from_le_bytes([raw[32], raw[33], raw[34], raw[35]]),
                        u32::from_le_bytes([raw[72], raw[73], raw[74], raw[75]]),
                    )
                } else {
                    (
                        read_u64_at(cell, ci, 24).unwrap_or(0),
                        read_u32_at(cell, ci, 32).unwrap_or(2),
                        read_u32_at(cell, ci, 36).unwrap_or(VK_FORMAT_B8G8R8A8_UNORM),
                        read_u32_at(cell, ci, 40).unwrap_or(0),
                        read_u32_at(cell, ci, 44).unwrap_or(1920),
                        read_u32_at(cell, ci, 48).unwrap_or(1080),
                        read_u32_at(cell, ci, 56).unwrap_or(0x10),
                        read_u32_at(cell, ci, 96).unwrap_or(VK_PRESENT_MODE_FIFO_KHR),
                    )
                };
            let Some(h_surf) = vk.handles.get_non_dispatchable(g_surf, HandleKind::Surface) else {
                return VK_ERROR_SURFACE_LOST_KHR as i64 as u64;
            };
            let params = SwapchainCreateParams {
                surface: h_surf,
                min_image_count: min_ic,
                image_format: img_fmt,
                image_color_space: color_sp,
                width,
                height,
                image_usage: usage,
                present_mode,
            };
            match backend.create_swapchain(dev, params) {
                Ok((hsc, _)) => {
                    let gsc = vk.handles.alloc_non_dispatchable(HandleKind::Swapchain, hsc);
                    write_u64(cell, a3, gsc);
                    VK_SUCCESS as i64
                }
                Err(e) => e as i64,
            }
        }
        EntryOp::DestroySwapchain => {
            if let (Some(dev), Some(sc)) = (
                vk.handles.get_dispatchable(a0, HandleKind::Device),
                vk.handles.remove_non_dispatchable(a1, HandleKind::Swapchain),
            ) {
                backend.destroy_swapchain(dev, sc);
            }
            0
        }
        EntryOp::GetSwapchainImages => {
            let Some(dev) = vk.handles.get_dispatchable(a0, HandleKind::Device) else {
                return VK_ERROR_DEVICE_LOST as i64 as u64;
            };
            let Some(sc) = vk.handles.get_non_dispatchable(a1, HandleKind::Swapchain) else {
                return VK_ERROR_OUT_OF_DATE_KHR as i64 as u64;
            };
            let (count_va, imgs_va) = (a2, a3);
            let Some(imgs) = backend.swapchain_images(dev, sc) else {
                return VK_ERROR_OUT_OF_DATE_KHR as i64 as u64;
            };
            if imgs_va == 0 {
                write_u32(cell, count_va, imgs.len() as u32);
            } else {
                let req = read_u32(cell, count_va).unwrap_or(0) as usize;
                let n = req.min(imgs.len());
                if n <= 64 {
                    let mut g_imgs = [0u64; 64];
                    for (i, &hi) in imgs.iter().take(n).enumerate() {
                        g_imgs[i] = vk.handles.alloc_non_dispatchable(HandleKind::Image, hi);
                    }
                    write_u64_slice_user(cell, imgs_va, &g_imgs[..n]);
                } else {
                    for (i, &hi) in imgs.iter().take(n).enumerate() {
                        let gi = vk.handles.alloc_non_dispatchable(HandleKind::Image, hi);
                        write_u64_at(cell, imgs_va, (i as u64) * 8, gi);
                    }
                }
                write_u32(cell, count_va, n as u32);
            }
            VK_SUCCESS as i64
        }
        EntryOp::AcquireNextImage(is_v2) => {
            let Some(dev) = vk.handles.get_dispatchable(a0, HandleKind::Device) else {
                return VK_ERROR_DEVICE_LOST as i64 as u64;
            };
            let (g_sc, g_sem, g_fence, idx_va) = if is_v2 {
                let info = a1;
                let mut raw = [0u8; 32];
                if info.checked_add(16).is_some_and(|va| cell.read_user(va, &mut raw).is_some()) {
                    (
                        u64::from_le_bytes([raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7]]),
                        u64::from_le_bytes([raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23]]),
                        u64::from_le_bytes([raw[24], raw[25], raw[26], raw[27], raw[28], raw[29], raw[30], raw[31]]),
                        a2,
                    )
                } else {
                    (
                        read_u64_at(cell, info, 16).unwrap_or(0),
                        read_u64_at(cell, info, 32).unwrap_or(0),
                        read_u64_at(cell, info, 40).unwrap_or(0),
                        a2,
                    )
                }
            } else {
                let a4 = win64_arg(cell, regs, 4).unwrap_or(0);
                let a5 = win64_arg(cell, regs, 5).unwrap_or(0);
                (a1, a3, a4, a5)
            };
            let Some(h_sc) = vk.handles.get_non_dispatchable(g_sc, HandleKind::Swapchain) else {
                return VK_ERROR_OUT_OF_DATE_KHR as i64 as u64;
            };
            let h_sem = vk.handles.get_non_dispatchable(g_sem, HandleKind::Semaphore).unwrap_or(0);
            let h_fence = vk.handles.get_non_dispatchable(g_fence, HandleKind::Fence).unwrap_or(0);
            match backend.acquire_next_image(dev, h_sc, h_sem, h_fence) {
                Ok((status, idx)) => {
                    write_u32(cell, idx_va, idx);
                    status as i64
                }
                Err(e) => e as i64,
            }
        }
        EntryOp::QueuePresent => {
            let Some(hq) = vk.handles.get_dispatchable(a0, HandleKind::Queue) else {
                return VK_ERROR_DEVICE_LOST as i64 as u64;
            };
            let pi = a1;
            let mut hdr = [0u8; 32];
            let (sc_count, sc_pp, idx_pp, res_pp) =
                if pi.checked_add(32).is_some_and(|va| cell.read_user(va, &mut hdr).is_some()) {
                    (
                        u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]).min(16),
                        u64::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11], hdr[12], hdr[13], hdr[14], hdr[15]]),
                        u64::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19], hdr[20], hdr[21], hdr[22], hdr[23]]),
                        u64::from_le_bytes([hdr[24], hdr[25], hdr[26], hdr[27], hdr[28], hdr[29], hdr[30], hdr[31]]),
                    )
                } else {
                    (
                        read_u32_at(cell, pi, 32).unwrap_or(0).min(16),
                        read_u64_at(cell, pi, 40).unwrap_or(0),
                        read_u64_at(cell, pi, 48).unwrap_or(0),
                        read_u64_at(cell, pi, 56).unwrap_or(0),
                    )
                };
            let count = sc_count as usize;
            if count == 0 {
                return VK_SUCCESS as i64 as u64;
            }
            if count == 1 {
                let g_sc = read_u64(cell, sc_pp).unwrap_or(0);
                let h_sc = vk.handles.get_non_dispatchable(g_sc, HandleKind::Swapchain).unwrap_or(0);
                let img_idx = read_u32(cell, idx_pp).unwrap_or(0);
                let (sid, w, h, img_idx, r) = backend.queue_present_one(hq, h_sc, img_idx);
                if res_pp != 0 {
                    write_u32(cell, res_pp, r as u32);
                }
                if sid != 0 && r >= 0 {
                    pending_presents.push((sid, w, h, img_idx));
                }
                return r as i64 as u64;
            }
            let mut h_scs = [0u64; 16];
            let mut idxs = [0u32; 16];
            let mut sc_raw = [0u8; 16 * 8];
            let mut idx_raw = [0u8; 16 * 4];
            let bulk_sc = sc_pp != 0 && cell.read_user(sc_pp, &mut sc_raw[..count * 8]).is_some();
            let bulk_idx = idx_pp != 0 && cell.read_user(idx_pp, &mut idx_raw[..count * 4]).is_some();
            for i in 0..count {
                let g_sc = if bulk_sc {
                    let o = i * 8;
                    u64::from_le_bytes([
                        sc_raw[o], sc_raw[o + 1], sc_raw[o + 2], sc_raw[o + 3],
                        sc_raw[o + 4], sc_raw[o + 5], sc_raw[o + 6], sc_raw[o + 7],
                    ])
                } else {
                    read_u64_at(cell, sc_pp, (i as u64) * 8).unwrap_or(0)
                };
                h_scs[i] = vk.handles.get_non_dispatchable(g_sc, HandleKind::Swapchain).unwrap_or(0);
                idxs[i] = if bulk_idx {
                    let o = i * 4;
                    u32::from_le_bytes([idx_raw[o], idx_raw[o + 1], idx_raw[o + 2], idx_raw[o + 3]])
                } else {
                    read_u32_at(cell, idx_pp, (i as u64) * 4).unwrap_or(0)
                };
            }
            let results = backend.queue_present(hq, &h_scs[..count], &idxs[..count]);
            let mut overall = VK_SUCCESS;
            for (i, &(sid, w, h, img_idx, r)) in results.iter().enumerate() {
                if res_pp != 0 {
                    write_u32_at(cell, res_pp, (i as u64) * 4, r as u32);
                }
                if sid != 0 && r >= 0 {
                    pending_presents.push((sid, w, h, img_idx));
                }
                if r < 0 && overall >= 0 {
                    overall = r;
                }
            }
            overall as i64
        }
        EntryOp::AllocateMemory => {
            let Some(dev) = vk.handles.get_dispatchable(a0, HandleKind::Device) else {
                return VK_ERROR_DEVICE_LOST as i64 as u64;
            };
            let size = read_u64_at(cell, a1, 16).unwrap_or(4096);
            let h = match backend.alloc_object(HandleKind::DeviceMemory, dev, size) {
                Ok(h) => h,
                Err(e) => return e as i64 as u64,
            };
            vk.mem_table.insert(h, MemEntry { size, mapped: None });
            let g = vk.handles.alloc_non_dispatchable(HandleKind::DeviceMemory, h);
            write_u64(cell, a3, g);
            VK_SUCCESS as i64
        }
        EntryOp::FreeMemory => {
            if let Some(h) = vk.handles.remove_non_dispatchable(a1, HandleKind::DeviceMemory) {
                vk.mem_table.remove(&h);
                backend.destroy_object(HandleKind::DeviceMemory, h);
            }
            0
        }
        EntryOp::MapMemory => {
            let Some(h) = vk.handles.get_non_dispatchable(a1, HandleKind::DeviceMemory) else {
                return VK_ERROR_OUT_OF_HOST_MEMORY as i64 as u64;
            };
            let offset = a2;
            let pp_data = win64_arg(cell, regs, 5).unwrap_or(0);
            let mapped = if let Some(entry) = vk.mem_table.get_mut(&h) {
                if let Some(m) = entry.mapped {
                    m
                } else {
                    let size = entry.size.min(16 << 20);
                    let pages = size.div_ceil(PAGE).max(1);
                    let Some(next_va) = pages
                        .checked_add(1)
                        .and_then(|p| p.checked_mul(PAGE))
                        .and_then(|bytes| vk.next_map_va.checked_add(bytes))
                    else {
                        return VK_ERROR_OUT_OF_HOST_MEMORY as i64 as u64;
                    };
                    let va = vk.next_map_va;
                    if cell.map(va, pages, Access::USER_RW).is_err() {
                        return VK_ERROR_OUT_OF_HOST_MEMORY as i64 as u64;
                    }
                    vk.next_map_va = next_va;
                    let m = MappedMemory { size, guest_va: va };
                    entry.mapped = Some(m);
                    m
                }
            } else {
                let size = 4096u64;
                let Some(next_va) = vk.next_map_va.checked_add(2 * PAGE) else {
                    return VK_ERROR_OUT_OF_HOST_MEMORY as i64 as u64;
                };
                let va = vk.next_map_va;
                if cell.map(va, 1, Access::USER_RW).is_err() {
                    return VK_ERROR_OUT_OF_HOST_MEMORY as i64 as u64;
                }
                vk.next_map_va = next_va;
                let m = MappedMemory { size, guest_va: va };
                vk.mem_table.insert(h, MemEntry { size, mapped: Some(m) });
                m
            };
            if let Some(ptr) = mapped.guest_va.checked_add(offset.min(mapped.size)) {
                write_u64(cell, pp_data, ptr);
                VK_SUCCESS as i64
            } else {
                VK_ERROR_OUT_OF_HOST_MEMORY as i64
            }
        }
        EntryOp::GetBufferMemReqs(is_v2) => {
            let off = if is_v2 { 16 } else { 0 };
            let _ = write_bytes_at(cell, a2, off, &BUFFER_MEM_REQS);
            0
        }
        EntryOp::GetImageMemReqs(is_v2) => {
            let off = if is_v2 { 16 } else { 0 };
            let _ = write_bytes_at(cell, a2, off, &IMAGE_MEM_REQS);
            0
        }
        EntryOp::CreateSimple(kind) => {
            let Some(dev) = vk.handles.get_dispatchable(a0, HandleKind::Device) else {
                return VK_ERROR_DEVICE_LOST as i64 as u64;
            };
            let h = match backend.alloc_object(kind, dev, 0) {
                Ok(h) => h,
                Err(e) => return e as i64 as u64,
            };
            let g = vk.handles.alloc_non_dispatchable(kind, h);
            write_u64(cell, a3, g);
            VK_SUCCESS as i64
        }
        EntryOp::DestroySimple(kind) => {
            if let Some(h) = vk.handles.remove_non_dispatchable(a1, kind) {
                backend.destroy_object(kind, h);
            }
            0
        }
        EntryOp::GetBufferDeviceAddress => {
            let g_buf = read_u64_at(cell, a1, 16).unwrap_or(0);
            let Some(hb) = vk.handles.get_non_dispatchable(g_buf, HandleKind::Buffer) else {
                return 0;
            };
            return backend.buffer_device_address(hb);
        }
        EntryOp::CreateFence => {
            let Some(dev) = vk.handles.get_dispatchable(a0, HandleKind::Device) else {
                return VK_ERROR_DEVICE_LOST as i64 as u64;
            };
            let flags = read_u32_at(cell, a1, 16).unwrap_or(0);
            let h = match backend.alloc_object(HandleKind::Fence, dev, (flags & 1) as u64) {
                Ok(h) => h,
                Err(e) => return e as i64 as u64,
            };
            let g = vk.handles.alloc_non_dispatchable(HandleKind::Fence, h);
            write_u64(cell, a3, g);
            VK_SUCCESS as i64
        }
        EntryOp::ResetFences => {
            let count = (a1 as u32).min(64) as usize;
            let ptr = a2;
            if count > 0 && ptr != 0 {
                let mut raw = [0u8; 64 * 8];
                if cell.read_user(ptr, &mut raw[..count * 8]).is_some() {
                    for chunk in raw[..count * 8].chunks_exact(8) {
                        let g = u64::from_le_bytes([
                            chunk[0], chunk[1], chunk[2], chunk[3],
                            chunk[4], chunk[5], chunk[6], chunk[7],
                        ]);
                        if let Some(h) = vk.handles.get_non_dispatchable(g, HandleKind::Fence) {
                            backend.signal_fence(h, false);
                        }
                    }
                } else {
                    for i in 0..count as u64 {
                        if let Some(g) = read_u64_at(cell, ptr, i * 8) {
                            if let Some(h) = vk.handles.get_non_dispatchable(g, HandleKind::Fence) {
                                backend.signal_fence(h, false);
                            }
                        }
                    }
                }
            }
            VK_SUCCESS as i64
        }
        EntryOp::GetFenceStatus => {
            let Some(h) = vk.handles.get_non_dispatchable(a1, HandleKind::Fence) else {
                return VK_ERROR_DEVICE_LOST as i64 as u64;
            };
            if backend.fence_signaled(h) { VK_SUCCESS as i64 } else { VK_NOT_READY as i64 }
        }
        EntryOp::CreateSemaphore => {
            let Some(dev) = vk.handles.get_dispatchable(a0, HandleKind::Device) else {
                return VK_ERROR_DEVICE_LOST as i64 as u64;
            };
            let h = match backend.alloc_object(HandleKind::Semaphore, dev, 0) {
                Ok(h) => h,
                Err(e) => return e as i64 as u64,
            };
            let g = vk.handles.alloc_non_dispatchable(HandleKind::Semaphore, h);
            write_u64(cell, a3, g);
            VK_SUCCESS as i64
        }
        EntryOp::GetSemaphoreCounterValue => {
            let Some(h) = vk.handles.get_non_dispatchable(a1, HandleKind::Semaphore) else {
                return VK_ERROR_DEVICE_LOST as i64 as u64;
            };
            let v = backend.semaphore_counter(h);
            write_u64(cell, a2, v);
            VK_SUCCESS as i64
        }
        EntryOp::SignalSemaphore => {
            let info = a1;
            let mut raw = [0u8; 16];
            let (g_sem, val) = if info.checked_add(16).is_some_and(|va| cell.read_user(va, &mut raw).is_some()) {
                (
                    u64::from_le_bytes([raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7]]),
                    u64::from_le_bytes([raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15]]),
                )
            } else {
                (
                    read_u64_at(cell, info, 16).unwrap_or(0),
                    read_u64_at(cell, info, 24).unwrap_or(0),
                )
            };
            if let Some(h) = vk.handles.get_non_dispatchable(g_sem, HandleKind::Semaphore) {
                backend.signal_semaphore(h, val);
            }
            VK_SUCCESS as i64
        }
        EntryOp::AllocateCommandBuffers => {
            let Some(dev) = vk.handles.get_dispatchable(a0, HandleKind::Device) else {
                return VK_ERROR_DEVICE_LOST as i64 as u64;
            };
            let count = read_u32_at(cell, a1, 28).unwrap_or(1).min(64) as usize;
            let out_va = a2;
            let mut host_handles = [0u64; 64];
            for i in 0..count {
                match backend.alloc_object(HandleKind::CommandBuffer, dev, 0) {
                    Ok(h) => host_handles[i] = h,
                    Err(e) => {
                        for &old in &host_handles[..i] {
                            backend.destroy_object(HandleKind::CommandBuffer, old);
                        }
                        return e as i64 as u64;
                    }
                }
            }
            let mut guest_handles = [0u64; 64];
            for i in 0..count {
                let Some(g) = vk.handles.alloc_dispatchable(
                    cell,
                    HandleKind::CommandBuffer,
                    host_handles[i],
                    &mut vk.handles_mapped,
                ) else {
                    for &old_g in &guest_handles[..i] {
                        vk.handles.remove_dispatchable(old_g, HandleKind::CommandBuffer);
                    }
                    for &old_h in &host_handles[..count] {
                        backend.destroy_object(HandleKind::CommandBuffer, old_h);
                    }
                    return VK_ERROR_OUT_OF_HOST_MEMORY as i64 as u64;
                };
                guest_handles[i] = g;
            }
            write_u64_slice_user(cell, out_va, &guest_handles[..count]);
            VK_SUCCESS as i64
        }
        EntryOp::FreeCommandBuffers => {
            let count = (a2 as u32).min(64) as usize;
            let ptr = a3;
            if count > 0 && ptr != 0 && vk.handles.get_dispatchable(a0, HandleKind::Device).is_some() {
                let mut raw = [0u8; 64 * 8];
                if cell.read_user(ptr, &mut raw[..count * 8]).is_some() {
                    for chunk in raw[..count * 8].chunks_exact(8) {
                        let g = u64::from_le_bytes([
                            chunk[0], chunk[1], chunk[2], chunk[3],
                            chunk[4], chunk[5], chunk[6], chunk[7],
                        ]);
                        if let Some(h) = vk.handles.remove_dispatchable(g, HandleKind::CommandBuffer) {
                            backend.destroy_object(HandleKind::CommandBuffer, h);
                        }
                    }
                } else {
                    for i in 0..count as u64 {
                        if let Some(g) = read_u64_at(cell, ptr, i * 8) {
                            if let Some(h) = vk.handles.remove_dispatchable(g, HandleKind::CommandBuffer) {
                                backend.destroy_object(HandleKind::CommandBuffer, h);
                            }
                        }
                    }
                }
            }
            VK_SUCCESS as i64
        }
        EntryOp::ResetCommandBuffer => {
            if let Some(hcmd) = vk.handles.get_dispatchable(a0, HandleKind::CommandBuffer) {
                backend.reset_cmd(hcmd);
            }
            VK_SUCCESS as i64
        }
        EntryOp::AllocateDescriptorSets => {
            let Some(dev) = vk.handles.get_dispatchable(a0, HandleKind::Device) else {
                return VK_ERROR_DEVICE_LOST as i64 as u64;
            };
            let count = read_u32_at(cell, a1, 24).unwrap_or(1).min(64) as usize;
            let out_va = a2;
            let mut host_handles = [0u64; 64];
            for i in 0..count {
                match backend.alloc_object(HandleKind::DescriptorSet, dev, 0) {
                    Ok(h) => host_handles[i] = h,
                    Err(e) => {
                        for &old in &host_handles[..i] {
                            backend.destroy_object(HandleKind::DescriptorSet, old);
                        }
                        return e as i64 as u64;
                    }
                }
            }
            let mut guest_handles = [0u64; 64];
            for i in 0..count {
                guest_handles[i] = vk.handles.alloc_non_dispatchable(HandleKind::DescriptorSet, host_handles[i]);
            }
            write_u64_slice_user(cell, out_va, &guest_handles[..count]);
            VK_SUCCESS as i64
        }
        EntryOp::FreeDescriptorSets => {
            let count = (a2 as u32).min(64) as usize;
            let ptr = a3;
            if count > 0 && ptr != 0 && vk.handles.get_dispatchable(a0, HandleKind::Device).is_some() {
                let mut raw = [0u8; 64 * 8];
                if cell.read_user(ptr, &mut raw[..count * 8]).is_some() {
                    for chunk in raw[..count * 8].chunks_exact(8) {
                        let g = u64::from_le_bytes([
                            chunk[0], chunk[1], chunk[2], chunk[3],
                            chunk[4], chunk[5], chunk[6], chunk[7],
                        ]);
                        if let Some(h) = vk.handles.remove_non_dispatchable(g, HandleKind::DescriptorSet) {
                            backend.destroy_object(HandleKind::DescriptorSet, h);
                        }
                    }
                } else {
                    for i in 0..count as u64 {
                        if let Some(g) = read_u64_at(cell, ptr, i * 8) {
                            if let Some(h) = vk.handles.remove_non_dispatchable(g, HandleKind::DescriptorSet) {
                                backend.destroy_object(HandleKind::DescriptorSet, h);
                            }
                        }
                    }
                }
            }
            VK_SUCCESS as i64
        }
        EntryOp::CreatePipelines => {
            let Some(dev) = vk.handles.get_dispatchable(a0, HandleKind::Device) else {
                return VK_ERROR_DEVICE_LOST as i64 as u64;
            };
            let count = (a2 as u32).min(64) as usize;
            let out_va = win64_arg(cell, regs, 5).unwrap_or(0);
            let mut host_handles = [0u64; 64];
            for i in 0..count {
                match backend.alloc_object(HandleKind::Pipeline, dev, 0) {
                    Ok(h) => host_handles[i] = h,
                    Err(e) => {
                        for &old in &host_handles[..i] {
                            backend.destroy_object(HandleKind::Pipeline, old);
                        }
                        return e as i64 as u64;
                    }
                }
            }
            let mut guest_handles = [0u64; 64];
            for i in 0..count {
                guest_handles[i] = vk.handles.alloc_non_dispatchable(HandleKind::Pipeline, host_handles[i]);
            }
            write_u64_slice_user(cell, out_va, &guest_handles[..count]);
            VK_SUCCESS as i64
        }
        EntryOp::GetPipelineCacheData => {
            write_u64(cell, a2, 0);
            VK_SUCCESS as i64
        }
        EntryOp::QueueSubmit => {
            let Some(hq) = vk.handles.get_dispatchable(a0, HandleKind::Queue) else {
                return VK_ERROR_DEVICE_LOST as i64 as u64;
            };
            let h_fence = vk.handles.get_non_dispatchable(a3, HandleKind::Fence).unwrap_or(0);
            backend.queue_submit(hq, &[], h_fence, &[]) as i64
        }
        EntryOp::Unsupported => VK_ERROR_EXTENSION_NOT_PRESENT as i64,
    };
    res as u64
}

/// Wine `winevulkan` `__wine_unix_call` bridge (`WINEVULKAN_UNIXLIB`).
pub fn unix_call(p: &mut WinProcess, code: u32, args: u64, host: &mut impl Host) -> crate::win32::Outcome {
    // code == 0: winevulkan unix init; code > 0: direct entrypoint dispatch (id = code - 1)
    if code == 0 {
        return crate::win32::Outcome::Return(crate::nt::STATUS_SUCCESS);
    }
    let entry_id = code - 1;
    let mut g = Regs::default();
    let mut raw = [0u8; 32];
    if args != 0 && p.cell.read_user(args, &mut raw).is_some() {
        g.rcx = u64::from_le_bytes([raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7]]);
        g.rdx = u64::from_le_bytes([raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15]]);
        g.r8 = u64::from_le_bytes([raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23]]);
        g.r9 = u64::from_le_bytes([raw[24], raw[25], raw[26], raw[27], raw[28], raw[29], raw[30], raw[31]]);
    } else {
        g.rcx = read_u64_at(&p.cell, args, 0).unwrap_or(0);
        g.rdx = read_u64_at(&p.cell, args, 8).unwrap_or(0);
        g.r8 = read_u64_at(&p.cell, args, 16).unwrap_or(0);
        g.r9 = read_u64_at(&p.cell, args, 24).unwrap_or(0);
    }
    let ret = dispatch(p, entry_id, &g, host);
    let _ = write_u64_at(&mut p.cell, args, 32, ret);
    crate::win32::Outcome::Return(ret)
}

/// Builds a minimal valid 64-bit PE32+ DLL image containing `.text` hypercall stubs
/// (`mov eax, tag|id; out 0xE0, eax; ret`) and `.edata` export directory for `exports`.
pub fn build_trampoline_dll(image_base: u64, dll_name: &str, magic_tag: u32, exports: &[(&str, u32)]) -> Vec<u8> {
    // Layout: 0x1000 headers, 0x1000.. code (.text), aligned .edata after .text.
    let code_rva: u32 = 0x1000;
    let code_len = (exports.len() * 16).max(16) as u32;
    let edata_rva: u32 = code_rva + ((code_len + 0xFFF) & !0xFFF);

    // Encode .edata
    let n = exports.len() as u32;
    let dir_size = 40u32;
    let eat_off = dir_size;
    let npt_off = eat_off + n * 4;
    let ord_off = npt_off + n * 4;
    let strings_base_off = ord_off + n * 2;

    // Precompute exact total string-table byte size to avoid reallocations.
    let mut total_str_bytes = dll_name.len() + 1;
    for &(name, _) in exports {
        total_str_bytes += name.len() + 1;
    }

    // PE Export Name Pointer Table must be lexicographically sorted for binary search.
    let mut sorted: Vec<(usize, &str)> = Vec::with_capacity(exports.len());
    for (i, &(name, _)) in exports.iter().enumerate() {
        sorted.push((i, name));
    }
    sorted.sort_unstable_by(|a, b| a.1.cmp(b.1));

    let edata_len = strings_base_off + total_str_bytes as u32;
    let image_size = edata_rva + ((edata_len + 0xFFF) & !0xFFF);
    let mut pe = vec![0u8; image_size as usize];

    // DOS header + PE signature
    pe[0..2].copy_from_slice(b"MZ");
    pe[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
    let p = 0x80usize;
    pe[p..p + 4].copy_from_slice(b"PE\0\0");
    // COFF FileHeader
    pe[p + 4..p + 6].copy_from_slice(&0x8664u16.to_le_bytes()); // AMD64
    pe[p + 6..p + 8].copy_from_slice(&2u16.to_le_bytes()); // NumberOfSections
    pe[p + 20..p + 22].copy_from_slice(&240u16.to_le_bytes()); // SizeOfOptionalHeader
    pe[p + 22..p + 24].copy_from_slice(&0x2022u16.to_le_bytes()); // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE | DLL
    // OptionalHeader (PE32+)
    let opt = p + 24;
    pe[opt..opt + 2].copy_from_slice(&0x020Bu16.to_le_bytes());
    pe[opt + 16..opt + 20].copy_from_slice(&0u32.to_le_bytes()); // AddressOfEntryPoint = 0
    pe[opt + 24..opt + 32].copy_from_slice(&image_base.to_le_bytes());
    pe[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes()); // SectionAlignment
    pe[opt + 36..opt + 40].copy_from_slice(&0x1000u32.to_le_bytes()); // FileAlignment
    pe[opt + 56..opt + 60].copy_from_slice(&image_size.to_le_bytes());
    pe[opt + 60..opt + 64].copy_from_slice(&0x1000u32.to_le_bytes()); // SizeOfHeaders
    pe[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes()); // Windows CUI
    pe[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes
    // DataDirectory[0]: Export Table
    pe[opt + 112..opt + 116].copy_from_slice(&edata_rva.to_le_bytes());
    pe[opt + 116..opt + 120].copy_from_slice(&edata_len.to_le_bytes());

    // Section 0: .text (RX)
    let sh0 = opt + 240;
    pe[sh0..sh0 + 8].copy_from_slice(b".text\0\0\0");
    pe[sh0 + 8..sh0 + 12].copy_from_slice(&code_len.to_le_bytes());
    pe[sh0 + 12..sh0 + 16].copy_from_slice(&code_rva.to_le_bytes());
    pe[sh0 + 16..sh0 + 20].copy_from_slice(&code_len.to_le_bytes());
    pe[sh0 + 20..sh0 + 24].copy_from_slice(&code_rva.to_le_bytes());
    pe[sh0 + 36..sh0 + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes());

    // Section 1: .edata (R)
    let sh1 = sh0 + 40;
    pe[sh1..sh1 + 8].copy_from_slice(b".edata\0\0");
    pe[sh1 + 8..sh1 + 12].copy_from_slice(&edata_len.to_le_bytes());
    pe[sh1 + 12..sh1 + 16].copy_from_slice(&edata_rva.to_le_bytes());
    pe[sh1 + 16..sh1 + 20].copy_from_slice(&edata_len.to_le_bytes());
    pe[sh1 + 20..sh1 + 24].copy_from_slice(&edata_rva.to_le_bytes());
    pe[sh1 + 36..sh1 + 40].copy_from_slice(&0x4000_0040u32.to_le_bytes());

    // Emit .text hypercall stubs + EAT
    for (i, &(_name, id)) in exports.iter().enumerate() {
        let at = code_rva as usize + i * 16;
        let tag = magic_tag | id;
        pe[at] = 0xB8;
        pe[at + 1..at + 5].copy_from_slice(&tag.to_le_bytes());
        pe[at + 5] = 0xE7;
        pe[at + 6] = cell::HYPERCALL_PORT;
        pe[at + 7] = 0xC3;
        let eat = (edata_rva + eat_off) as usize + i * 4;
        pe[eat..eat + 4].copy_from_slice(&(code_rva + (i as u32) * 16).to_le_bytes());
    }

    // Emit .edata header + NPT + ordinals + strings directly in one pass.
    let ed = edata_rva as usize;
    let str_base_rva = edata_rva + strings_base_off;
    pe[ed + 12..ed + 16].copy_from_slice(&str_base_rva.to_le_bytes());
    pe[ed + 16..ed + 20].copy_from_slice(&1u32.to_le_bytes()); // Base = 1
    pe[ed + 20..ed + 24].copy_from_slice(&n.to_le_bytes());
    pe[ed + 24..ed + 28].copy_from_slice(&n.to_le_bytes());
    pe[ed + 28..ed + 32].copy_from_slice(&(edata_rva + eat_off).to_le_bytes());
    pe[ed + 32..ed + 36].copy_from_slice(&(edata_rva + npt_off).to_le_bytes());
    pe[ed + 36..ed + 40].copy_from_slice(&(edata_rva + ord_off).to_le_bytes());

    let str_base = str_base_rva as usize;
    let dll_bytes = dll_name.as_bytes();
    pe[str_base..str_base + dll_bytes.len()].copy_from_slice(dll_bytes);
    let mut str_cursor = dll_bytes.len() + 1;
    let npt_base = (edata_rva + npt_off) as usize;
    let ord_base = (edata_rva + ord_off) as usize;
    for (pos, &(orig_idx, name)) in sorted.iter().enumerate() {
        let rva = str_base_rva + str_cursor as u32;
        pe[npt_base + pos * 4..npt_base + pos * 4 + 4].copy_from_slice(&rva.to_le_bytes());
        pe[ord_base + pos * 2..ord_base + pos * 2 + 2].copy_from_slice(&(orig_idx as u16).to_le_bytes());
        let nb = name.as_bytes();
        pe[str_base + str_cursor..str_base + str_cursor + nb.len()].copy_from_slice(nb);
        str_cursor += nb.len() + 1;
    }
    pe
}

/// Builds a synthetic `winevulkan.dll` PE32+ DLL suitable for `WineSetup::system32`.
pub fn build_winevulkan_dll() -> Vec<u8> {
    let mut exports = [("", 0u32); VK_ENTRYPOINTS.len()];
    let mut i = 0;
    while i < VK_ENTRYPOINTS.len() {
        exports[i] = (VK_ENTRYPOINTS[i], i as u32);
        i += 1;
    }
    build_trampoline_dll(0x0000_0001_8000_0000, "winevulkan.dll", cell::VK_CALL, &exports)
}

/// Live SexOS PDX transport for [`SexosLiveVulkanBackend`] (`sexgpu-nv` v3 + `sexdisplay` WSI).
pub trait PdxVulkanTransport {
    fn gpu_identity(&mut self) -> Option<u64>;
    fn gpu_v3_call(&mut self, wire: sex_pdx::nvidia_gpu::v3::Wire) -> Result<u64, u64>;
    fn gpu_offer(&mut self, va: u64, bytes: u64) -> Result<(), u64>;
    fn display_call(&mut self, opcode: u64, a0: u64, a1: u64, a2: u64) -> Result<u64, u64>;
    fn display_offer(&mut self, va: u64, bytes: u64) -> Result<(), u64>;
}

#[cfg(all(target_arch = "x86_64", any(target_os = "none", target_os = "hermit")))]
fn dma_offer_to_pd(lender: u32, va: u64, bytes: u64, access: u64) -> Result<(), u64> {
    let status: u64;
    unsafe {
        core::arch::asm!(
            "syscall",
            inlateout("rax") sex_pdx::dma_lend::SYS_DMA => status,
            in("rdi") sex_pdx::dma_lend::OP_OFFER,
            inlateout("rsi") va => _,
            inlateout("rdx") bytes => _,
            inlateout("r10") u64::from(lender) => _,
            inlateout("r8") access => _,
            out("rcx") _,
            out("r11") _,
            options(nostack),
        );
    }
    if status != 0 { Err(status) } else { Ok(()) }
}

/// Kernel PDX implementation talking directly to `sexgpu-nv` (PD53) and `sexdisplay` (`SLOT_DISPLAY`).
#[cfg(all(target_arch = "x86_64", any(target_os = "none", target_os = "hermit")))]
#[derive(Default)]
pub struct SexosKernelPdx;

#[cfg(all(target_arch = "x86_64", any(target_os = "none", target_os = "hermit")))]
impl PdxVulkanTransport for SexosKernelPdx {
    fn gpu_identity(&mut self) -> Option<u64> {
        use sex_pdx::nvidia_gpu;
        sex_pdx::pdx_call_checked(nvidia_gpu::SWEEP_SLOT, nvidia_gpu::NVK_IDENTITY_OP, 1, 0, 0).ok()
    }

    fn gpu_v3_call(&mut self, wire: sex_pdx::nvidia_gpu::v3::Wire) -> Result<u64, u64> {
        let reply = sex_pdx::pdx_call_checked(
            sex_pdx::nvidia_gpu::SWEEP_SLOT,
            wire.opcode,
            wire.args[0],
            wire.args[1],
            wire.args[2],
        )?;
        if sex_pdx::nvidia_gpu::v3::is_error(reply) {
            Err(reply)
        } else {
            Ok(reply)
        }
    }

    fn gpu_offer(&mut self, va: u64, bytes: u64) -> Result<(), u64> {
        let access = sex_pdx::dma_lend::DEVICE_READ | sex_pdx::dma_lend::DEVICE_WRITE;
        dma_offer_to_pd(sex_pdx::nvidia_gpu::GPU_PD, va, bytes, access)
    }

    fn display_call(&mut self, opcode: u64, a0: u64, a1: u64, a2: u64) -> Result<u64, u64> {
        sex_pdx::pdx_call_checked(sex_pdx::SLOT_DISPLAY, opcode, a0, a1, a2)
    }

    fn display_offer(&mut self, va: u64, bytes: u64) -> Result<(), u64> {
        let access = sex_pdx::dma_lend::DEVICE_READ | sex_pdx::dma_lend::DEVICE_WRITE;
        dma_offer_to_pd(sex_pdx::SLOT_DISPLAY as u32, va, bytes, access)
    }
}

struct LiveSwapchain {
    surface: u64,
    surface_id: u32,
    width: u32,
    height: u32,
    present_mode: sex_pdx::gpu_direct::PresentMode,
    images: Vec<u64>,
    backings: Vec<Vec<u8>>,
    next_idx: u32,
    in_flight_mask: u8,
    pending_mailbox: bool,
}

struct LiveDevice {
    context: u64,
    ring_va: u64,
    status_va: u64,
    ring_tail: u32,
    next_point: u64,
}

struct PinnedMemory {
    backing: Vec<u8>,
    obj_handle: u64,
    gpu_va: u64,
}

/// Live SexOS Vulkan backend bridging Crossdress directly to `sexgpu-nv` (`v3` + `nvk_ring`)
/// and `sexdisplay` (`OP_SWAPCHAIN_*`).
pub struct SexosLiveVulkanBackend<T: PdxVulkanTransport> {
    pub transport: T,
    epoch: u64,
    next_id: u64,
    primary_device: u64,
    instances: FlatMap<u64, Vec<String>>,
    devices: FlatMap<u64, LiveDevice>,
    surfaces: FlatMap<u64, (u64, Option<sex_pdx::gpu_direct::SexosSurfaceCaps>)>,
    swapchains: FlatMap<u64, LiveSwapchain>,
    pinned_mem: FlatMap<u64, PinnedMemory>,
    fences: FlatMap<u64, bool>,
    semaphores: FlatMap<u64, u64>,
    bda_addrs: FlatMap<u64, u64>,
    timeline_seq: u64,
    pacer: DxvkPacer,
    last_present_mode: u32,
    last_superseded: bool,
    pub v3_kicks: u64,
    pub display_presents: u64,
}

impl<T: PdxVulkanTransport> SexosLiveVulkanBackend<T> {
    pub fn new(transport: T) -> Self {
        Self {
            transport,
            epoch: 0,
            next_id: 1,
            primary_device: 0,
            instances: FlatMap::new(),
            devices: FlatMap::new(),
            surfaces: FlatMap::new(),
            swapchains: FlatMap::new(),
            pinned_mem: FlatMap::new(),
            fences: FlatMap::new(),
            semaphores: FlatMap::new(),
            bda_addrs: FlatMap::new(),
            timeline_seq: 1,
            pacer: DxvkPacer::default(),
            last_present_mode: VK_PRESENT_MODE_FIFO_KHR,
            last_superseded: false,
            v3_kicks: 0,
            display_presents: 0,
        }
    }

    #[inline]
    fn next_handle(&mut self) -> u64 {
        let h = self.next_id;
        self.next_id += 1;
        h
    }

    fn present_single(&mut self, sc_h: u64, img_idx: u32) -> (u64, u32, u32, u32, i32) {
        use sex_pdx::gpu_direct::{
            PresentMode, PresentToken, OP_SWAPCHAIN_PRESENT, PRESENT_FLAG_DIRECT_SCANOUT,
        };
        if let Some(sc) = self.swapchains.get_mut(&sc_h) {
            if (img_idx as usize) >= sc.images.len() {
                return (0, 0, 0, img_idx, VK_ERROR_OUT_OF_DATE_KHR);
            }
            sc.in_flight_mask &= !(1u8 << (img_idx & 7));
            self.last_present_mode = match sc.present_mode {
                PresentMode::Immediate => VK_PRESENT_MODE_IMMEDIATE_KHR,
                PresentMode::Mailbox => VK_PRESENT_MODE_MAILBOX_KHR,
                PresentMode::Vrr => VK_PRESENT_MODE_FIFO_RELAXED_KHR,
                PresentMode::Fifo => VK_PRESENT_MODE_FIFO_KHR,
            };
            if sc.present_mode == PresentMode::Mailbox {
                if sc.pending_mailbox {
                    self.last_superseded = true;
                }
                sc.pending_mailbox = true;
            } else {
                sc.pending_mailbox = false;
            }
            let acq = self.timeline_seq;
            let rel = acq.saturating_add(1);
            self.timeline_seq = self.timeline_seq.saturating_add(2);
            let sid = sc.surface_id as u64;
            let surface_id = sc.surface_id;
            let present_mode = sc.present_mode;
            let w = sc.width;
            let h = sc.height;
            let _ = (&sc.surface, &sc.backings);
            if let Ok(words) = (PresentToken {
                surface_id,
                image_index: img_idx as u8,
                present_mode,
                flags: PRESENT_FLAG_DIRECT_SCANOUT,
                acquire_timeline_point: acq,
                release_timeline_point: rel,
            })
            .encode_words()
            {
                let _ = self.transport.display_call(
                    OP_SWAPCHAIN_PRESENT,
                    words[0],
                    words[1],
                    words[2],
                );
                self.display_presents += 1;
            }
            return (sid, w, h, img_idx, VK_SUCCESS);
        }
        (0, 0, 0, img_idx, VK_ERROR_OUT_OF_DATE_KHR)
    }

    fn push_ring_record(&mut self, dev_h: u64, rec: sex_pdx::nvidia_gpu::ring_v3::Record) -> bool {
        let Some(dev) = self.devices.get_mut(&dev_h) else {
            return false;
        };
        if dev.ring_va == 0
            || dev.ring_va % (core::mem::align_of::<sex_pdx::nvidia_gpu::ring_v3::Ring>() as u64) != 0
        {
            return false;
        }
        let slot = (dev.ring_tail as usize) % sex_pdx::nvidia_gpu::ring_v3::RECORDS;
        unsafe {
            let ring = &mut *(dev.ring_va as *mut sex_pdx::nvidia_gpu::ring_v3::Ring);
            ring.records[slot] = rec;
            dev.ring_tail = dev.ring_tail.wrapping_add(1);
            core::ptr::write_volatile(&mut ring.tail, dev.ring_tail);
        }
        true
    }
}

impl<T: PdxVulkanTransport> VulkanBackend for SexosLiveVulkanBackend<T> {
    fn create_instance(&mut self, _api_version: u32, exts: &[String]) -> Result<u64, i32> {
        let mut translated = Vec::with_capacity(exts.len());
        for ext in exts {
            if ext == "VK_KHR_win32_surface" {
                translated.push(String::from("VK_SEXOS_surface"));
            } else if is_instance_ext_supported(ext) {
                translated.push(ext.clone());
            } else {
                return Err(VK_ERROR_EXTENSION_NOT_PRESENT);
            }
        }
        if self.epoch == 0 {
            if let Ok(ep) = self
                .transport
                .gpu_v3_call(sex_pdx::nvidia_gpu::v3::Call::Open.wire())
            {
                self.epoch = ep;
            }
        }
        let h = 0x1100_0000 + self.next_handle();
        self.instances.insert(h, translated);
        Ok(h)
    }

    fn destroy_instance(&mut self, inst: u64) {
        self.instances.remove(&inst);
        if self.instances.is_empty() && self.epoch != 0 {
            let _ = self
                .transport
                .gpu_v3_call(sex_pdx::nvidia_gpu::v3::Call::Close { epoch: self.epoch }.wire());
            self.epoch = 0;
        }
    }

    fn enumerate_physical_devices(&mut self, inst: u64) -> Result<Vec<u64>, i32> {
        if !self.instances.contains_key(&inst) {
            return Err(VK_ERROR_INITIALIZATION_FAILED);
        }
        Ok(vec![0x2100_0001])
    }

    fn physical_device_info(&mut self, _phys: u64) -> PhysDevInfo {
        let mut info = PhysDevInfo::default();
        if let Some(word) = self.transport.gpu_identity() {
            if word != 0 && (word >> 57) == 0x4e {
                info.vendor_id = ((word >> 16) & 0xffff) as u32;
                info.device_id = (word & 0xffff) as u32;
                info.device_name = String::from("SexOS Live NVK (PD53 + sexdisplay)");
            }
        }
        info
    }

    fn create_device(&mut self, _phys: u64, exts: &[String]) -> Result<u64, i32> {
        for ext in exts {
            if !is_device_ext_supported(ext) {
                return Err(VK_ERROR_EXTENSION_NOT_PRESENT);
            }
        }
        use sex_pdx::nvidia_gpu::v3::{self, Call};
        let mut live = LiveDevice {
            context: 0,
            ring_va: 0,
            status_va: 0,
            ring_tail: 0,
            next_point: 1,
        };
        if self.epoch != 0 {
            if let Ok(ctx) = self.transport.gpu_v3_call(
                Call::CtxCreate {
                    epoch: self.epoch,
                    engines: v3::ENGINES,
                }
                .wire(),
            ) {
                live.context = ctx;
                live.ring_va = self
                    .transport
                    .gpu_v3_call(
                        Call::CtxPage {
                            context: ctx,
                            which: v3::PAGE_RING,
                        }
                        .wire(),
                    )
                    .unwrap_or(0);
                live.status_va = self
                    .transport
                    .gpu_v3_call(
                        Call::CtxPage {
                            context: ctx,
                            which: v3::PAGE_STATUS,
                        }
                        .wire(),
                    )
                    .unwrap_or(0);
            }
        }
        let h = 0x3100_0000 + self.next_handle();
        self.devices.insert(h, live);
        if self.primary_device == 0 || h < self.primary_device {
            self.primary_device = h;
        }
        Ok(h)
    }

    fn destroy_device(&mut self, dev: u64) {
        if let Some(live) = self.devices.remove(&dev) {
            if self.primary_device == dev {
                self.primary_device = self.devices.keys().min().unwrap_or(0);
            }
            if live.context != 0 {
                let _ = self.transport.gpu_v3_call(
                    sex_pdx::nvidia_gpu::v3::Call::CtxDestroy {
                        context: live.context,
                    }
                    .wire(),
                );
            }
        }
    }

    fn get_device_queue(&mut self, dev: u64, family: u32, index: u32) -> u64 {
        0x4100_0000 | ((dev & 0xFFFF) << 16) | ((family as u64) << 8) | (index as u64)
    }

    fn create_sexos_surface(&mut self, inst: u64, surface_id: u64) -> Result<u64, i32> {
        if !self.instances.contains_key(&inst) || surface_id == 0 {
            return Err(VK_ERROR_SURFACE_LOST_KHR);
        }
        let caps = self
            .transport
            .display_call(sex_pdx::gpu_direct::OP_SWAPCHAIN_QUERY_CAPS, surface_id, 0, 0)
            .ok()
            .and_then(|packed| {
                if (packed & (1u64 << 63)) != 0 || packed == 0 {
                    None
                } else {
                    let max_refresh_hz = ((packed >> 48) & 0xFFFF) as u16;
                    if max_refresh_hz > 0 {
                        self.pacer.set_refresh_hz(max_refresh_hz as u32);
                    }
                    Some(sex_pdx::gpu_direct::SexosSurfaceCaps {
                        surface_id: surface_id as u32,
                        max_width: 3840,
                        max_height: 2160,
                        min_image_count: ((packed >> 40) & 0xFF) as u8,
                        max_image_count: ((packed >> 32) & 0xFF) as u8,
                        supported_formats_mask: ((packed >> 24) & 0xFF) as u8,
                        supported_present_modes_mask: ((packed >> 16) & 0xFF) as u8,
                        max_refresh_hz: if max_refresh_hz > 0 { max_refresh_hz } else { 60 },
                        supports_direct_scanout: true,
                        supports_vram_scanout: false,
                    })
                }
            });
        let h = 0x5100_0000 + self.next_handle();
        self.surfaces.insert(h, (surface_id, caps));
        Ok(h)
    }

    fn destroy_surface(&mut self, _inst: u64, surface: u64) {
        self.surfaces.remove(&surface);
    }

    fn presentation_support(&mut self, _phys: u64, family: u32) -> bool {
        family == 0
    }

    fn surface_capabilities(&mut self, _phys: u64, surface: u64) -> Result<SurfaceCaps, i32> {
        let Some(&(_sid, caps)) = self.surfaces.get(&surface) else {
            return Err(VK_ERROR_SURFACE_LOST_KHR);
        };
        if let Some(c) = caps {
            Ok(SurfaceCaps {
                min_image_count: c.min_image_count.max(2) as u32,
                max_image_count: c.max_image_count.max(2) as u32,
                width: (c.max_width as u32).min(1920).max(1),
                height: (c.max_height as u32).min(1080).max(1),
                supported_usage_flags: 0x1F,
            })
        } else {
            Ok(SurfaceCaps {
                min_image_count: 2,
                max_image_count: 8,
                width: 1920,
                height: 1080,
                supported_usage_flags: 0x1F,
            })
        }
    }

    fn create_swapchain(&mut self, _dev: u64, params: SwapchainCreateParams) -> Result<(u64, Vec<u64>), i32> {
        use sex_pdx::gpu_direct::{
            ImageBacking, PresentMode, SwapchainFormat, SwapchainImageDesc, OP_SWAPCHAIN_REGISTER_IMAGE,
            PAGE_BYTES, SCANOUT_STRIDE_ALIGN,
        };
        let Some(&(surface_id, _)) = self.surfaces.get(&params.surface) else {
            return Err(VK_ERROR_SURFACE_LOST_KHR);
        };
        let count = params.min_image_count.clamp(2, 8);
        let w = params.width.clamp(1, 8192);
        let h = params.height.clamp(1, 4320);
        let fmt = match params.image_format {
            VK_FORMAT_B8G8R8A8_SRGB | VK_FORMAT_R8G8B8A8_UNORM => SwapchainFormat::Argb8888,
            _ => SwapchainFormat::Xrgb8888,
        };
        let present_mode = match params.present_mode {
            VK_PRESENT_MODE_IMMEDIATE_KHR => PresentMode::Immediate,
            1 => PresentMode::Mailbox,
            3 => PresentMode::Vrr,
            _ => PresentMode::Fifo,
        };
        let stride = (w * fmt.bytes_per_pixel()).next_multiple_of(SCANOUT_STRIDE_ALIGN);
        let img_bytes = ((stride as u64) * (h as u64)).next_multiple_of(PAGE_BYTES);

        let mut imgs = Vec::with_capacity(count as usize);
        let mut backings = Vec::with_capacity(count as usize);
        for idx in 0..count {
            let buf = vec![0u8; (img_bytes as usize) + (PAGE_BYTES as usize)];
            let raw_va = buf.as_ptr() as u64;
            let aligned_va = (raw_va + PAGE_BYTES - 1) & !(PAGE_BYTES - 1);
            let _ = self.transport.display_offer(aligned_va, img_bytes);
            if let Ok(words) = (SwapchainImageDesc {
                surface_id: surface_id as u32,
                image_index: idx as u8,
                backing: ImageBacking::DmaLend,
                format: fmt,
                width: w as u16,
                height: h as u16,
                stride_bytes: stride,
                backing_handle: aligned_va,
                byte_len: img_bytes,
            })
            .encode_words()
            {
                let _ = self.transport.display_call(
                    OP_SWAPCHAIN_REGISTER_IMAGE,
                    words[0],
                    words[1],
                    words[2],
                );
            }
            imgs.push(0x6200_0000 + self.next_handle());
            backings.push(buf);
        }
        let sc = 0x6100_0000 + self.next_handle();
        self.swapchains.insert(
            sc,
            LiveSwapchain {
                surface: params.surface,
                surface_id: surface_id as u32,
                width: w,
                height: h,
                present_mode,
                images: imgs.clone(),
                backings,
                next_idx: 0,
                in_flight_mask: 0,
                pending_mailbox: false,
            },
        );
        Ok((sc, imgs))
    }

    fn destroy_swapchain(&mut self, _dev: u64, swapchain: u64) {
        if let Some(sc) = self.swapchains.remove(&swapchain) {
            let _ = self.transport.display_call(
                sex_pdx::gpu_direct::OP_SWAPCHAIN_DESTROY,
                sc.surface_id as u64,
                0,
                0,
            );
        }
    }

    fn acquire_next_image(
        &mut self,
        _dev: u64,
        swapchain: u64,
        semaphore: u64,
        fence: u64,
    ) -> Result<(i32, u32), i32> {
        let Some(sc) = self.swapchains.get_mut(&swapchain) else {
            return Err(VK_ERROR_OUT_OF_DATE_KHR);
        };
        let n = sc.images.len() as u32;
        if n == 0 {
            return Err(VK_ERROR_OUT_OF_DATE_KHR);
        }
        let mut chosen = None;
        for step in 0..n {
            let cand = (sc.next_idx + step) % n;
            if (sc.in_flight_mask & (1u8 << cand)) == 0 {
                chosen = Some(cand);
                break;
            }
        }
        let idx = match chosen {
            Some(c) => c,
            None => {
                let c = sc.next_idx;
                sc.in_flight_mask &= !(1u8 << c);
                c
            }
        };
        sc.in_flight_mask |= 1u8 << idx;
        sc.next_idx = (idx + 1) % n;
        if fence != 0 {
            self.fences.insert(fence, true);
        }
        if semaphore != 0 {
            let v = self.semaphores.get(&semaphore).copied().unwrap_or(0);
            self.semaphores.insert(semaphore, v.saturating_add(1));
        }
        Ok((VK_SUCCESS, idx))
    }

    fn queue_present(
        &mut self,
        _queue: u64,
        swapchains: &[u64],
        image_indices: &[u32],
    ) -> Vec<(u64, u32, u32, u32, i32)> {
        let mut results = Vec::with_capacity(swapchains.len());
        self.last_superseded = false;
        for (i, &sc_h) in swapchains.iter().enumerate() {
            let img_idx = image_indices.get(i).copied().unwrap_or(0);
            results.push(self.present_single(sc_h, img_idx));
        }
        results
    }

    fn queue_present_one(
        &mut self,
        _queue: u64,
        swapchain: u64,
        image_index: u32,
    ) -> (u64, u32, u32, u32, i32) {
        self.last_superseded = false;
        self.present_single(swapchain, image_index)
    }

    fn swapchain_images(&self, _dev: u64, swapchain: u64) -> Option<Vec<u64>> {
        self.swapchains.get(&swapchain).map(|s| s.images.clone())
    }

    fn alloc_object(&mut self, kind: HandleKind, dev: u64, size_hint: u64) -> Result<u64, i32> {
        let h = (((kind as u64) + 1) << 32) | self.next_handle();
        match kind {
            HandleKind::DeviceMemory => {
                let bytes = size_hint.clamp(4096, 1 << 20).next_multiple_of(4096);
                let buf = vec![0u8; (bytes as usize) + 4096];
                let aligned = ((buf.as_ptr() as u64) + 4095) & !4095;
                let pages = bytes / 4096;
                let mut obj_handle = 0;
                if self.epoch != 0 && self.transport.gpu_offer(aligned, bytes).is_ok() {
                    if let Ok(obj) = self.transport.gpu_v3_call(
                        sex_pdx::nvidia_gpu::v3::Call::MemPin {
                            epoch: self.epoch,
                            address: aligned,
                            pages,
                        }
                        .wire(),
                    ) {
                        obj_handle = obj;
                        let gpu_va = 0x0002_0000_0000u64 + (self.next_id << 20);
                        let _ = self.push_ring_record(
                            dev,
                            sex_pdx::nvidia_gpu::ring_v3::Record {
                                op: sex_pdx::nvidia_gpu::ring_v3::OP_BIND,
                                flags: 0,
                                w: [gpu_va, obj, 0, bytes, 0, 0, 0],
                            },
                        );
                        self.pinned_mem.insert(
                            h,
                            PinnedMemory {
                                backing: buf,
                                obj_handle,
                                gpu_va,
                            },
                        );
                        return Ok(h);
                    }
                }
                self.pinned_mem.insert(
                    h,
                    PinnedMemory {
                        backing: buf,
                        obj_handle,
                        gpu_va: aligned,
                    },
                );
            }
            HandleKind::Fence => {
                self.fences.insert(h, size_hint != 0);
            }
            HandleKind::Semaphore => {
                self.semaphores.insert(h, size_hint);
            }
            HandleKind::Buffer => {
                let bda = 0x8100_0000_0000u64 + (self.next_id << 20);
                self.bda_addrs.insert(h, bda);
            }
            _ => {}
        }
        Ok(h)
    }

    fn destroy_object(&mut self, kind: HandleKind, handle: u64) {
        match kind {
            HandleKind::DeviceMemory => {
                if let Some(pin) = self.pinned_mem.remove(&handle) {
                    if pin.obj_handle != 0 && self.epoch != 0 {
                        let _ = self.transport.gpu_v3_call(
                            sex_pdx::nvidia_gpu::v3::Call::MemUnpin {
                                epoch: self.epoch,
                                object: pin.obj_handle,
                            }
                            .wire(),
                        );
                    }
                    let _ = (pin.backing.len(), pin.gpu_va);
                }
            }
            HandleKind::Fence => {
                self.fences.remove(&handle);
            }
            HandleKind::Semaphore => {
                self.semaphores.remove(&handle);
            }
            HandleKind::Buffer => {
                self.bda_addrs.remove(&handle);
            }
            _ => {}
        }
    }

    fn signal_fence(&mut self, fence: u64, signaled: bool) {
        self.fences.insert(fence, signaled);
    }

    fn fence_signaled(&mut self, fence: u64) -> bool {
        self.fences.get(&fence).copied().unwrap_or(false)
    }

    fn semaphore_counter(&mut self, sem: u64) -> u64 {
        self.semaphores.get(&sem).copied().unwrap_or(0)
    }

    fn signal_semaphore(&mut self, sem: u64, value: u64) {
        self.semaphores.insert(sem, value);
    }

    fn buffer_device_address(&mut self, buf: u64) -> u64 {
        self.bda_addrs.get(&buf).copied().unwrap_or(0)
    }

    fn record_cmd(&mut self, _cmd: u64, _rec: CmdRecord) {}

    fn queue_submit(&mut self, queue: u64, _cmds: &[u64], fence: u64, signal_sems: &[u64]) -> i32 {
        let dev_hint = self.primary_device;
        if let Some((ctx, pt)) = self.devices.get_mut(&dev_hint).map(|d| {
            let p = d.next_point;
            d.next_point = d.next_point.saturating_add(1);
            (d.context, p)
        }) {
            let _ = self.push_ring_record(
                dev_hint,
                sex_pdx::nvidia_gpu::ring_v3::Record {
                    op: sex_pdx::nvidia_gpu::ring_v3::OP_EXEC,
                    flags: 0,
                    w: [(queue & 0xFFFF_FFF0).max(0x1000), 64, 0, 0, 0, 0, 0],
                },
            );
            let _ = self.push_ring_record(
                dev_hint,
                sex_pdx::nvidia_gpu::ring_v3::Record {
                    op: sex_pdx::nvidia_gpu::ring_v3::OP_SEAL,
                    flags: 0,
                    w: [pt, 0, 0, 0, 0, 0, 0],
                },
            );
            if ctx != 0 {
                let _ = self
                    .transport
                    .gpu_v3_call(sex_pdx::nvidia_gpu::v3::Call::Kick { context: ctx }.wire());
                self.v3_kicks += 1;
                let _ = self.transport.gpu_v3_call(
                    sex_pdx::nvidia_gpu::v3::Call::WaitPoint {
                        context: ctx,
                        point: pt,
                    }
                    .wire(),
                );
            }
        }
        if fence != 0 {
            self.fences.insert(fence, true);
        }
        for &s in signal_sems {
            let v = self.semaphores.get(&s).copied().unwrap_or(0);
            self.semaphores.insert(s, v.saturating_add(1));
        }
        VK_SUCCESS
    }

    fn pace_after_present(&mut self, now_us: u64) -> u64 {
        let superseded = self.last_superseded;
        self.last_superseded = false;
        self.pacer.record_present(self.last_present_mode, now_us, superseded)
    }

    fn telemetry(&self) -> DxvkFrameTelemetry {
        self.pacer.telemetry
    }

    fn teardown(&mut self) {
        let sc_keys: Vec<u64> = self.swapchains.keys().collect();
        for sc_h in sc_keys {
            self.destroy_swapchain(0, sc_h);
        }
        let pin_keys: Vec<u64> = self.pinned_mem.keys().collect();
        for pin_h in pin_keys {
            self.destroy_object(HandleKind::DeviceMemory, pin_h);
        }
        let dev_keys: Vec<u64> = self.devices.keys().collect();
        for dev_h in dev_keys {
            self.destroy_device(dev_h);
        }
        self.surfaces.clear();
        self.fences.clear();
        self.semaphores.clear();
        self.bda_addrs.clear();
        let inst_keys: Vec<u64> = self.instances.keys().collect();
        for inst_h in inst_keys {
            self.destroy_instance(inst_h);
        }
    }
}

impl<T: PdxVulkanTransport> Drop for SexosLiveVulkanBackend<T> {
    fn drop(&mut self) {
        self.teardown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pe::Image;
    use crate::process::{self, Host, Stop, WinProcess};
    use crate::win32;
    use alloc::collections::VecDeque;
    use drag_vmm::memory::Ram;
    use drag_vmm::vmm::Vcpu;
    use sex_pdx::vm::{exit, Exit, State};

    struct ScriptedCpu {
        steps: VecDeque<alloc::boxed::Box<dyn FnMut(&Regs) -> Exit>>,
        regs: Regs,
        state: State,
    }
    impl Vcpu for ScriptedCpu {
        fn run(&mut self, exit_ev: &mut Exit, load: bool) -> Result<(), u64> {
            if load {
                self.regs = exit_ev.regs;
            }
            let mut step = self.steps.pop_front().ok_or(99u64)?;
            *exit_ev = step(&self.regs);
            self.regs = exit_ev.regs;
            Ok(())
        }
        fn get_state(&mut self, st: &mut State) -> Result<(), u64> {
            *st = self.state;
            st.regs = self.regs;
            Ok(())
        }
        fn set_state(&mut self, st: &State) -> Result<(), u64> {
            self.state = *st;
            self.regs = st.regs;
            Ok(())
        }
        fn inject(&mut self, _: u8, _: u32, _: Option<u32>) -> Result<(), u64> {
            Ok(())
        }
    }

    #[derive(Default)]
    struct VkTestHost {
        windows: Vec<(String, u32, u32)>,
        presents: Vec<(u64, u32, u32, u32)>,
    }
    impl Host for VkTestHost {
        fn output(&mut self, _: u32, _: &[u8]) {}
        fn now_ms(&mut self) -> u64 {
            1000
        }
        fn sleep(&mut self, _: u32) {}
        fn create_window(&mut self, title: &str, w: u32, h: u32, _style: u32) -> u64 {
            self.windows.push((String::from(title), w, h));
            0x5EC5_1000 + self.windows.len() as u64
        }
        fn present_surface(&mut self, surface_id: u64, width: u32, height: u32, image_index: u32) {
            self.presents.push((surface_id, width, height, image_index));
        }
    }

    fn vk_exit(regs: &Regs, name: &str) -> Exit {
        let id = entrypoint_id(name).unwrap();
        let mut e = Exit {
            reason: exit::IO,
            instruction_len: 2,
            port: cell::HYPERCALL_PORT as u16,
            io_size: 4,
            io_flags: 0,
            regs: *regs,
            ..Exit::default()
        };
        e.regs.rax = (cell::VK_CALL | id) as u64;
        e
    }

    #[test]
    fn winevulkan_pe_dll_parses_and_has_zero_wrpkru() {
        let dll = build_winevulkan_dll();
        let img = Image::parse(&dll).unwrap();
        assert!(img.is_dll());
        let mem = img.lay_out(&dll, img.preferred_base).unwrap();
        let exps = img.exports(&mem).unwrap();
        assert_eq!(exps.len(), VK_ENTRYPOINTS.len());
        assert!(exps.iter().any(|(n, _)| n == "vkQueuePresentKHR"));
        assert!(exps.iter().any(|(n, _)| n == "vkCreateWin32SurfaceKHR"));
        // Verify zero WRPKRU (0F 01 EF) opcodes in emitted .text stubs
        let text = &img.sections[0];
        let slice = &dll[text.raw_offset as usize..(text.raw_offset + text.raw_size) as usize];
        assert!(!slice.windows(3).any(|w| w == [0x0F, 0x01, 0xEF]));
    }

    #[test]
    fn dxvk_end_to_end_win32_surface_swapchain_dynamic_rendering_present() {
        let mut p = WinProcess::load(Ram::new(16 << 20).unwrap(), crate::TEST_EXE).unwrap();
        let mut host = VkTestHost::default();
        let scratch = process::STACK_TOP - 0x2000;

        // 1. Create HWND mapped to sex_app::Window surface_id = 0x5EC5_1001
        let hwnd = p.windows.create_window(
            0,
            "DXVK_Class",
            "DXVK Vulkan Game",
            0x10CF_0000,
            0,
            0,
            1280,
            720,
            p.base,
            &mut host,
        );
        assert_eq!(p.windows.surface_for_hwnd(hwnd), Some(0x5EC5_1001));

        // 2. Write guest structs for vkCreateInstance, vkCreateDevice, vkCreateWin32SurfaceKHR, vkCreateSwapchainKHR, vkQueuePresentKHR
        // Guest strings
        let ext_surf = scratch;
        let ext_win32 = scratch + 0x40;
        let ext_swap = scratch + 0x80;
        let ext_dyn = scratch + 0xC0;
        let ext_eds3 = scratch + 0x100;
        let fn_present = scratch + 0x140;
        p.cell.write_user(ext_surf, b"VK_KHR_surface\0").unwrap();
        p.cell.write_user(ext_win32, b"VK_KHR_win32_surface\0").unwrap();
        p.cell.write_user(ext_swap, b"VK_KHR_swapchain\0").unwrap();
        p.cell.write_user(ext_dyn, b"VK_KHR_dynamic_rendering\0").unwrap();
        p.cell.write_user(ext_eds3, b"VK_EXT_extended_dynamic_state3\0").unwrap();
        p.cell.write_user(fn_present, b"vkQueuePresentKHR\0").unwrap();

        let inst_exts = scratch + 0x200;
        p.cell.write_user(inst_exts, &ext_surf.to_le_bytes()).unwrap();
        p.cell.write_user(inst_exts + 8, &ext_win32.to_le_bytes()).unwrap();
        let inst_ci = scratch + 0x240;
        p.cell.write_user(inst_ci + 48, &2u32.to_le_bytes()).unwrap();
        p.cell.write_user(inst_ci + 56, &inst_exts.to_le_bytes()).unwrap();
        let inst_out = scratch + 0x2A0;

        let phys_cnt = scratch + 0x2B0;
        let phys_out = scratch + 0x2C0;

        let dev_exts = scratch + 0x300;
        p.cell.write_user(dev_exts, &ext_swap.to_le_bytes()).unwrap();
        p.cell.write_user(dev_exts + 8, &ext_dyn.to_le_bytes()).unwrap();
        p.cell.write_user(dev_exts + 16, &ext_eds3.to_le_bytes()).unwrap();
        let dev_ci = scratch + 0x340;
        p.cell.write_user(dev_ci + 40, &3u32.to_le_bytes()).unwrap();
        p.cell.write_user(dev_ci + 48, &dev_exts.to_le_bytes()).unwrap();
        let dev_out = scratch + 0x3A0;
        let queue_out = scratch + 0x3B0;

        let win32_ci = scratch + 0x400;
        p.cell.write_user(win32_ci + 32, &hwnd.to_le_bytes()).unwrap();
        let surf_out = scratch + 0x440;

        // Script a guest execution loop via WinProcess::run
        let mut cpu = ScriptedCpu {
            steps: VecDeque::new(),
            regs: p.initial_state().regs,
            state: p.initial_state(),
        };
        let exit_gipa = {
            let mut r0 = p.initial_state().regs;
            r0.rcx = 0;
            r0.rdx = fn_present;
            vk_exit(&r0, "vkGetInstanceProcAddr")
        };
        cpu.steps.push_back(alloc::boxed::Box::new(move |_| exit_gipa));
        cpu.steps.push_back(alloc::boxed::Box::new(|regs| {
            // Confirm vkGetInstanceProcAddr returned valid trampoline VA inside VK_TRAMP_VA
            let expected = entrypoint_va("vkQueuePresentKHR").unwrap();
            assert_eq!(regs.rax, expected);
            let mut e = Exit {
                reason: exit::IO,
                instruction_len: 2,
                port: cell::HYPERCALL_PORT as u16,
                io_size: 4,
                io_flags: 0,
                regs: *regs,
                ..Exit::default()
            };
            e.regs.rax = cell::ENTRY_RETURN as u64;
            e.regs.rcx = 0;
            e
        }));
        assert_eq!(p.run(&mut cpu, &mut host), Stop::Exited(0));

        // Verify the trampoline stub written in guest memory is executable & WRPKRU-free
        let va = entrypoint_va("vkQueuePresentKHR").unwrap();
        let mut stub = [0u8; 8];
        p.cell.read_user(va, &mut stub).unwrap();
        assert_eq!(stub[0], 0xB8);
        assert_eq!(stub[5..8], [0xE7, cell::HYPERCALL_PORT, 0xC3]);

        // Now drive full Vulkan 1.3 + WSI + Present lifecycle through dispatch()
        let call = |p: &mut WinProcess, host: &mut VkTestHost, name: &str, a: [u64; 4]| -> u64 {
            let mut g = p.initial_state().regs;
            g.rcx = a[0];
            g.rdx = a[1];
            g.r8 = a[2];
            g.r9 = a[3];
            dispatch(p, entrypoint_id(name).unwrap(), &g, host)
        };

        assert_eq!(call(&mut p, &mut host, "vkCreateInstance", [inst_ci, 0, inst_out, 0]), 0);
        let g_inst = read_u64(&p.cell, inst_out).unwrap();
        assert_eq!(read_u64(&p.cell, g_inst).unwrap(), VK_ICD_LOADER_MAGIC);

        assert_eq!(call(&mut p, &mut host, "vkEnumeratePhysicalDevices", [g_inst, phys_cnt, 0, 0]), 0);
        assert_eq!(read_u32(&p.cell, phys_cnt).unwrap(), 1);
        assert_eq!(call(&mut p, &mut host, "vkEnumeratePhysicalDevices", [g_inst, phys_cnt, phys_out, 0]), 0);
        assert_eq!(read_u32(&p.cell, phys_cnt).unwrap(), 1);
        let g_phys = read_u64(&p.cell, phys_out).unwrap();
        assert_eq!(read_u64(&p.cell, g_phys).unwrap(), VK_ICD_LOADER_MAGIC);

        // Verify Win32 presentation support returns VK_TRUE
        assert_eq!(call(&mut p, &mut host, "vkGetPhysicalDeviceWin32PresentationSupportKHR", [g_phys, 0, 0, 0]), 1);

        // Create Win32Surface -> maps to sex_app::Window surface_id
        assert_eq!(call(&mut p, &mut host, "vkCreateWin32SurfaceKHR", [g_inst, win32_ci, 0, surf_out]), 0);
        let g_surf = read_u64(&p.cell, surf_out).unwrap();

        // Create Device + Queue
        assert_eq!(call(&mut p, &mut host, "vkCreateDevice", [g_phys, dev_ci, 0, dev_out]), 0);
        let g_dev = read_u64(&p.cell, dev_out).unwrap();
        call(&mut p, &mut host, "vkGetDeviceQueue", [g_dev, 0, 0, queue_out]);
        let g_queue = read_u64(&p.cell, queue_out).unwrap();

        // Create Swapchain (3 images, 1280x720)
        let sc_ci = scratch + 0x500;
        p.cell.write_user(sc_ci + 24, &g_surf.to_le_bytes()).unwrap();
        p.cell.write_user(sc_ci + 32, &3u32.to_le_bytes()).unwrap();
        p.cell.write_user(sc_ci + 36, &VK_FORMAT_B8G8R8A8_UNORM.to_le_bytes()).unwrap();
        p.cell.write_user(sc_ci + 44, &1280u32.to_le_bytes()).unwrap();
        p.cell.write_user(sc_ci + 48, &720u32.to_le_bytes()).unwrap();
        let sc_out = scratch + 0x580;
        assert_eq!(call(&mut p, &mut host, "vkCreateSwapchainKHR", [g_dev, sc_ci, 0, sc_out]), 0);
        let g_sc = read_u64(&p.cell, sc_out).unwrap();

        // Allocate CommandBuffer, record BeginRendering + EDS3 + DrawIndexed + EndRendering, submit, Present
        let cmd_out = scratch + 0x600;
        let cmd_ai = scratch + 0x620;
        p.cell.write_user(cmd_ai + 28, &1u32.to_le_bytes()).unwrap();
        assert_eq!(call(&mut p, &mut host, "vkAllocateCommandBuffers", [g_dev, cmd_ai, cmd_out, 0]), 0);
        let g_cmd = read_u64(&p.cell, cmd_out).unwrap();
        assert_eq!(read_u64(&p.cell, g_cmd).unwrap(), VK_ICD_LOADER_MAGIC);

        call(&mut p, &mut host, "vkCmdBeginRendering", [g_cmd, 0, 0, 0]);
        call(&mut p, &mut host, "vkCmdSetPolygonModeEXT", [g_cmd, 0, 0, 0]);
        call(&mut p, &mut host, "vkCmdDrawIndexed", [g_cmd, 36, 1, 0]);
        call(&mut p, &mut host, "vkCmdEndRendering", [g_cmd, 0, 0, 0]);
        assert_eq!(call(&mut p, &mut host, "vkQueueSubmit", [g_queue, 1, 0, 0]), 0);

        // Acquire + QueuePresentKHR -> Host::present_surface
        let img_idx_va = scratch + 0x700;
        let acq_info = scratch + 0x720;
        p.cell.write_user(acq_info + 16, &g_sc.to_le_bytes()).unwrap();
        assert_eq!(call(&mut p, &mut host, "vkAcquireNextImage2KHR", [g_dev, acq_info, img_idx_va, 0]), 0);
        let idx = read_u32(&p.cell, img_idx_va).unwrap();

        let sc_arr = scratch + 0x780;
        let idx_arr = scratch + 0x790;
        let res_arr = scratch + 0x7A0;
        p.cell.write_user(sc_arr, &g_sc.to_le_bytes()).unwrap();
        p.cell.write_user(idx_arr, &idx.to_le_bytes()).unwrap();
        let present_info = scratch + 0x7B0;
        p.cell.write_user(present_info + 32, &1u32.to_le_bytes()).unwrap();
        p.cell.write_user(present_info + 40, &sc_arr.to_le_bytes()).unwrap();
        p.cell.write_user(present_info + 48, &idx_arr.to_le_bytes()).unwrap();
        p.cell.write_user(present_info + 56, &res_arr.to_le_bytes()).unwrap();

        assert_eq!(call(&mut p, &mut host, "vkQueuePresentKHR", [g_queue, present_info, 0, 0]), 0);
        assert_eq!(read_u32(&p.cell, res_arr).unwrap(), 0);
        assert_eq!(host.presents, vec![(0x5EC5_1001, 1280, 720, idx)]);
        assert_eq!(win32::lookup("winevulkan.dll", "vkQueuePresentKHR"), Some(win32::Api::Vulkan(entrypoint_id("vkQueuePresentKHR").unwrap())));
    }

    #[test]
    fn sexos_live_vulkan_backend_drives_nvk_v3_ring_and_display_swapchain_pdx() {
        use sex_pdx::gpu_direct::{
            OP_SWAPCHAIN_PRESENT, OP_SWAPCHAIN_QUERY_CAPS, OP_SWAPCHAIN_REGISTER_IMAGE,
        };
        use sex_pdx::nvidia_gpu::{ring_v3, v3};

        #[repr(align(4096))]
        struct AlignedPage([u8; 4096]);

        struct SimPdxTransport {
            ring: alloc::boxed::Box<AlignedPage>,
            status: alloc::boxed::Box<AlignedPage>,
            v3_calls: Vec<u32>,
            display_ops: Vec<u64>,
            offered_gpu: usize,
            offered_disp: usize,
        }
        impl Default for SimPdxTransport {
            fn default() -> Self {
                Self {
                    ring: alloc::boxed::Box::new(AlignedPage([0; 4096])),
                    status: alloc::boxed::Box::new(AlignedPage([0; 4096])),
                    v3_calls: Vec::new(),
                    display_ops: Vec::new(),
                    offered_gpu: 0,
                    offered_disp: 0,
                }
            }
        }
        impl PdxVulkanTransport for SimPdxTransport {
            fn gpu_identity(&mut self) -> Option<u64> {
                Some(sex_pdx::nvidia_gpu::nvk_identity_word(0x10DE, 0x24DD, 1, 0, 0x174))
            }
            fn gpu_v3_call(&mut self, wire: v3::Wire) -> Result<u64, u64> {
                let method = wire.args[0] as u32;
                self.v3_calls.push(method);
                Ok(match method {
                    v3::OPEN => 7,
                    v3::CTX_CREATE => 0xC001,
                    v3::CTX_PAGE => {
                        if wire.args[2] == v3::PAGE_RING {
                            self.ring.0.as_mut_ptr() as u64
                        } else {
                            self.status.0.as_ptr() as u64
                        }
                    }
                    v3::MEM_PIN => 0xB001,
                    v3::WAIT_POINT => v3::WAIT_DONE,
                    _ => 0,
                })
            }
            fn gpu_offer(&mut self, _va: u64, _bytes: u64) -> Result<(), u64> {
                self.offered_gpu += 1;
                Ok(())
            }
            fn display_call(&mut self, opcode: u64, _a0: u64, _a1: u64, _a2: u64) -> Result<u64, u64> {
                self.display_ops.push(opcode);
                if opcode == OP_SWAPCHAIN_QUERY_CAPS {
                    // max_w=1920, max_h=1080, min=2, max=4, fmt=0xf, modes=0xf
                    Ok((1920u64 << 48) | (1080u64 << 32) | (2u64 << 24) | (4u64 << 16) | (0xFu64 << 8) | 0xFu64)
                } else {
                    Ok(0)
                }
            }
            fn display_offer(&mut self, _va: u64, _bytes: u64) -> Result<(), u64> {
                self.offered_disp += 1;
                Ok(())
            }
        }

        struct LiveHost {
            live: SexosLiveVulkanBackend<SimPdxTransport>,
            presents: Vec<(u64, u32, u32, u32)>,
        }
        impl Host for LiveHost {
            fn output(&mut self, _: u32, _: &[u8]) {}
            fn now_ms(&mut self) -> u64 { 42 }
            fn sleep(&mut self, _: u32) {}
            fn create_window(&mut self, _t: &str, _w: u32, _h: u32, _s: u32) -> u64 { 99 }
            fn present_surface(&mut self, sid: u64, w: u32, h: u32, idx: u32) {
                self.presents.push((sid, w, h, idx));
            }
            fn vulkan_backend(&mut self) -> Option<&mut dyn VulkanBackend> {
                Some(&mut self.live)
            }
        }

        let mut p = WinProcess::load(Ram::new(16 << 20).unwrap(), crate::TEST_EXE).unwrap();
        let mut host = LiveHost {
            live: SexosLiveVulkanBackend::new(SimPdxTransport::default()),
            presents: Vec::new(),
        };
        let scratch = process::STACK_TOP - 0x2000;
        let hwnd = p.windows.create_window(0, "LiveDXVK", "LiveDXVK", 0x10CF_0000, 0, 0, 1280, 720, p.base, &mut host);

        let call = |p: &mut WinProcess, host: &mut LiveHost, name: &str, a: [u64; 4]| -> u64 {
            let mut g = p.initial_state().regs;
            g.rcx = a[0];
            g.rdx = a[1];
            g.r8 = a[2];
            g.r9 = a[3];
            dispatch(p, entrypoint_id(name).unwrap(), &g, host)
        };

        let inst_out = scratch + 0x10;
        assert_eq!(call(&mut p, &mut host, "vkCreateInstance", [scratch + 0x20, 0, inst_out, 0]), 0);
        let g_inst = read_u64(&p.cell, inst_out).unwrap();
        let phys_cnt = scratch + 0x30;
        let phys_out = scratch + 0x38;
        assert_eq!(call(&mut p, &mut host, "vkEnumeratePhysicalDevices", [g_inst, phys_cnt, 0, 0]), 0);
        assert_eq!(call(&mut p, &mut host, "vkEnumeratePhysicalDevices", [g_inst, phys_cnt, phys_out, 0]), 0);
        let g_phys = read_u64(&p.cell, phys_out).unwrap();
        let dev_out = scratch + 0x40;
        assert_eq!(call(&mut p, &mut host, "vkCreateDevice", [g_phys, scratch + 0x50, 0, dev_out]), 0);
        let g_dev = read_u64(&p.cell, dev_out).unwrap();
        let q_out = scratch + 0x60;
        call(&mut p, &mut host, "vkGetDeviceQueue", [g_dev, 0, 0, q_out]);
        let g_q = read_u64(&p.cell, q_out).unwrap();

        // Allocate pinned DeviceMemory -> OP_BIND written into ring_v3
        let mem_ci = scratch + 0x100;
        p.cell.write_user(mem_ci + 16, &8192u64.to_le_bytes()).unwrap();
        let mem_out = scratch + 0x120;
        assert_eq!(call(&mut p, &mut host, "vkAllocateMemory", [g_dev, mem_ci, 0, mem_out]), 0);

        // Win32 surface -> OP_SWAPCHAIN_QUERY_CAPS; Swapchain -> OP_SWAPCHAIN_REGISTER_IMAGE
        let win32_ci = scratch + 0x140;
        p.cell.write_user(win32_ci + 32, &hwnd.to_le_bytes()).unwrap();
        let surf_out = scratch + 0x180;
        assert_eq!(call(&mut p, &mut host, "vkCreateWin32SurfaceKHR", [g_inst, win32_ci, 0, surf_out]), 0);
        let g_surf = read_u64(&p.cell, surf_out).unwrap();

        let sc_ci = scratch + 0x200;
        p.cell.write_user(sc_ci + 24, &g_surf.to_le_bytes()).unwrap();
        p.cell.write_user(sc_ci + 32, &2u32.to_le_bytes()).unwrap();
        p.cell.write_user(sc_ci + 44, &1280u32.to_le_bytes()).unwrap();
        p.cell.write_user(sc_ci + 48, &720u32.to_le_bytes()).unwrap();
        let sc_out = scratch + 0x280;
        assert_eq!(call(&mut p, &mut host, "vkCreateSwapchainKHR", [g_dev, sc_ci, 0, sc_out]), 0);
        let g_sc = read_u64(&p.cell, sc_out).unwrap();

        assert_eq!(call(&mut p, &mut host, "vkQueueSubmit", [g_q, 1, 0, 0]), 0);

        let sc_arr = scratch + 0x300;
        let idx_arr = scratch + 0x310;
        let pi = scratch + 0x320;
        p.cell.write_user(sc_arr, &g_sc.to_le_bytes()).unwrap();
        p.cell.write_user(idx_arr, &1u32.to_le_bytes()).unwrap();
        p.cell.write_user(pi + 32, &1u32.to_le_bytes()).unwrap();
        p.cell.write_user(pi + 40, &sc_arr.to_le_bytes()).unwrap();
        p.cell.write_user(pi + 48, &idx_arr.to_le_bytes()).unwrap();
        assert_eq!(call(&mut p, &mut host, "vkQueuePresentKHR", [g_q, pi, 0, 0]), 0);

        assert!(host.live.transport.v3_calls.contains(&v3::OPEN));
        assert!(host.live.transport.v3_calls.contains(&v3::CTX_CREATE));
        assert!(host.live.transport.v3_calls.contains(&v3::MEM_PIN));
        assert!(host.live.transport.v3_calls.contains(&v3::KICK));
        assert!(host.live.transport.v3_calls.contains(&v3::WAIT_POINT));
        assert_eq!(host.live.v3_kicks, 1);
        assert!(host.live.transport.display_ops.contains(&OP_SWAPCHAIN_QUERY_CAPS));
        assert!(host.live.transport.display_ops.contains(&OP_SWAPCHAIN_REGISTER_IMAGE));
        assert!(host.live.transport.display_ops.contains(&OP_SWAPCHAIN_PRESENT));
        assert_eq!(host.presents, vec![(99, 1280, 720, 1)]);
        let ring = unsafe { &*(host.live.transport.ring.0.as_ptr() as *const ring_v3::Ring) };
        assert_eq!(ring.tail, 3); // OP_BIND + OP_EXEC + OP_SEAL
        assert_eq!(ring.records[0].op, ring_v3::OP_BIND);
        assert_eq!(ring.records[1].op, ring_v3::OP_EXEC);
        assert_eq!(ring.records[2].op, ring_v3::OP_SEAL);
        call(&mut p, &mut host, "vkDestroySwapchainKHR", [g_dev, g_sc, 0, 0]);
        assert!(host.live.transport.display_ops.contains(&sex_pdx::gpu_direct::OP_SWAPCHAIN_DESTROY));
        host.live.teardown();
        assert_eq!(host.live.epoch, 0);
        assert!(host.live.swapchains.is_empty());
        assert!(host.live.pinned_mem.is_empty());
        assert!(host.live.devices.is_empty());
    }

    #[test]
    fn dxvk_fifo_and_mailbox_sustain_60fps_no_starvation_and_clean_teardown() {
        #[derive(Default)]
        struct PacedHost {
            now_ms: u64,
            presents: usize,
            sleeps: usize,
            backend: SexosVulkanBackend,
        }
        impl Host for PacedHost {
            fn output(&mut self, _: u32, _: &[u8]) {}
            fn now_ms(&mut self) -> u64 { self.now_ms }
            fn sleep(&mut self, ms: u32) {
                self.sleeps += 1;
                self.now_ms += ms as u64;
            }
            fn create_window(&mut self, _: &str, _: u32, _: u32, _: u32) -> u64 { 77 }
            fn present_surface(&mut self, _: u64, _: u32, _: u32, _: u32) {
                self.presents += 1;
            }
            fn vulkan_backend(&mut self) -> Option<&mut dyn VulkanBackend> {
                Some(&mut self.backend)
            }
        }

        for mode in [VK_PRESENT_MODE_FIFO_KHR, VK_PRESENT_MODE_MAILBOX_KHR] {
            let mut p = WinProcess::load(Ram::new(16 << 20).unwrap(), crate::TEST_EXE).unwrap();
            let mut host = PacedHost { now_ms: 1000, ..Default::default() };
            let call = |proc: &mut WinProcess, h: &mut PacedHost, name: &str, args: [u64; 4]| -> u64 {
                let id = entrypoint_id(name).unwrap();
                let regs = Regs { rcx: args[0], rdx: args[1], r8: args[2], r9: args[3], ..Regs::default() };
                dispatch(proc, id, &regs, h)
            };
            // Writable guest memory below the stack top (0x40_0000 is the read-only image).
            let scratch = process::STACK_TOP - 0x2000;
            let inst_out = scratch;
            let inst_ci = scratch + 0x200;
            p.cell.write_user(inst_ci, &[0u8; 64]).unwrap();
            assert_eq!(call(&mut p, &mut host, "vkCreateInstance", [inst_ci, 0, inst_out, 0]), 0);
            let g_inst = read_u64(&p.cell, inst_out).unwrap();
            let pd_cnt = scratch + 0x10;
            let pd_arr = scratch + 0x20;
            p.cell.write_user(pd_cnt, &1u32.to_le_bytes()).unwrap();
            assert_eq!(call(&mut p, &mut host, "vkEnumeratePhysicalDevices", [g_inst, pd_cnt, pd_arr, 0]), 0);
            let g_phys = read_u64(&p.cell, pd_arr).unwrap();

            let pm_cnt = scratch + 0x30;
            assert_eq!(call(&mut p, &mut host, "vkGetPhysicalDeviceSurfacePresentModesKHR", [g_phys, 0, pm_cnt, 0]), 0);
            let mut pm_bytes = [0u8; 4];
            p.cell.read_user(pm_cnt, &mut pm_bytes).unwrap();
            assert_eq!(u32::from_le_bytes(pm_bytes), 3);

            let dev_out = scratch + 0x40;
            assert_eq!(call(&mut p, &mut host, "vkCreateDevice", [g_phys, 0, 0, dev_out]), 0);
            let g_dev = read_u64(&p.cell, dev_out).unwrap();
            let q_out = scratch + 0x50;
            call(&mut p, &mut host, "vkGetDeviceQueue", [g_dev, 0, 0, q_out]);
            let g_q = read_u64(&p.cell, q_out).unwrap();
            let surf_out = scratch + 0x60;
            // No Win32 window exists in this test, so name the SexOS surface directly.
            let sex_ci = scratch + 0x70;
            p.cell.write_user(sex_ci + 24, &77u64.to_le_bytes()).unwrap();
            assert_eq!(call(&mut p, &mut host, "vkCreateSexosSurfaceSEX", [g_inst, sex_ci, 0, surf_out]), 0);
            let g_surf = read_u64(&p.cell, surf_out).unwrap();

            let sc_ci = scratch + 0x100;
            p.cell.write_user(sc_ci + 24, &g_surf.to_le_bytes()).unwrap();
            p.cell.write_user(sc_ci + 32, &3u32.to_le_bytes()).unwrap();
            p.cell.write_user(sc_ci + 44, &1280u32.to_le_bytes()).unwrap();
            p.cell.write_user(sc_ci + 48, &720u32.to_le_bytes()).unwrap();
            p.cell.write_user(sc_ci + 96, &mode.to_le_bytes()).unwrap();
            let sc_out = scratch + 0x180;
            assert_eq!(call(&mut p, &mut host, "vkCreateSwapchainKHR", [g_dev, sc_ci, 0, sc_out]), 0);
            let g_sc = read_u64(&p.cell, sc_out).unwrap();

            let idx_out = scratch + 0x200;
            let sc_arr = scratch + 0x210;
            let pi = scratch + 0x220;
            p.cell.write_user(sc_arr, &g_sc.to_le_bytes()).unwrap();
            p.cell.write_user(pi + 32, &1u32.to_le_bytes()).unwrap();
            p.cell.write_user(pi + 40, &sc_arr.to_le_bytes()).unwrap();
            p.cell.write_user(pi + 48, &idx_out.to_le_bytes()).unwrap();

            for _ in 0..120 {
                host.now_ms += 8;
                let regs = Regs { rcx: g_dev, rdx: g_sc, r8: u64::MAX, r9: 0, rsp: scratch + 0x800, ..Regs::default() };
                p.cell.write_user(regs.rsp + 40, &0u64.to_le_bytes()).unwrap();
                p.cell.write_user(regs.rsp + 48, &idx_out.to_le_bytes()).unwrap();
                assert_eq!(dispatch(&mut p, entrypoint_id("vkAcquireNextImageKHR").unwrap(), &regs, &mut host), 0);
                assert_eq!(call(&mut p, &mut host, "vkQueueSubmit", [g_q, 1, 0, 0]), 0);
                assert_eq!(call(&mut p, &mut host, "vkQueuePresentKHR", [g_q, pi, 0, 0]), 0);
            }
            let tel = host.backend.telemetry();
            assert_eq!(tel.frames_presented, 120);
            assert_eq!(tel.starved_acquires, 0);
            assert_eq!(tel.dropped_input_events, 0);
            assert!(tel.avg_frame_us <= TARGET_FRAME_US, "mode={} avg_us={}", mode, tel.avg_frame_us);
            if mode == VK_PRESENT_MODE_MAILBOX_KHR {
                assert!(tel.mailbox_supersedes > 0);
                assert_eq!(host.sleeps, 0);
            } else {
                assert!(host.sleeps >= 100);
            }
            host.backend.teardown();
        }
    }
}
