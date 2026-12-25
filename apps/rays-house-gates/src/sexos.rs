// SPDX-License-Identifier: GPL-3.0-only
//! SexOS glue: the NVK driver archive (libvulkan_nouveau.a) is linked into this program, so
//! there is no Vulkan loader to open. The vendored ash (shims/ash) asks for its entry point
//! through `sexos_vk_get_instance_proc_addr`, defined here over the driver's ICD entry.
use std::ffi::{c_char, CStr};

use ash::vk;

/// What the NVK GPU service client asks of the system (one copy per program).
#[path = "../../../ports/mesa/service/nvk_platform.rs"]
#[allow(dead_code, unsafe_op_in_unsafe_fn)]
mod nvk_platform;

use sex_libc as _;
use sex_std as _;

extern "system" {
    fn vk_icdGetInstanceProcAddr(instance: vk::Instance, name: *const c_char) -> vk::PFN_vkVoidFunction;
}

unsafe extern "system" fn no_layers(count: *mut u32, _props: *mut vk::LayerProperties) -> vk::Result {
    unsafe { *count = 0 };
    vk::Result::SUCCESS
}

/// The program's `vkGetInstanceProcAddr`: the driver's, plus an empty layer list (no loader,
/// so no layers; ash and wgpu ask before creating an instance).
#[no_mangle]
pub unsafe extern "system" fn sexos_vk_get_instance_proc_addr(
    instance: vk::Instance,
    name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    let n = unsafe { CStr::from_ptr(name) }.to_bytes();
    if n == b"vkGetInstanceProcAddr" {
        return unsafe { std::mem::transmute::<vk::PFN_vkGetInstanceProcAddr, vk::PFN_vkVoidFunction>(sexos_vk_get_instance_proc_addr) };
    }
    let f = unsafe { vk_icdGetInstanceProcAddr(instance, name) };
    if f.is_none() && n == b"vkEnumerateInstanceLayerProperties" {
        type Layers = unsafe extern "system" fn(*mut u32, *mut vk::LayerProperties) -> vk::Result;
        return unsafe { std::mem::transmute::<Layers, vk::PFN_vkVoidFunction>(no_layers) };
    }
    f
}

#[allow(dead_code)]
pub fn instance() -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN, ..wgpu::InstanceDescriptor::new_without_display_handle() })
}
