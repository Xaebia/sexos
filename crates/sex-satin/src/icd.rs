// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Khronos Vulkan ICD entry points for Satin (`libvulkan_sexos.a` / `libsex_satin_vk.a`).
//!
//! SexOS programs link statically against Satin (`vk*` symbols are exported
//! directly from `vk_api`), while standard Vulkan loaders and C/C++ ports (such
//! as DXVK or Vulkan-Loader) also probe `vk_icdGetInstanceProcAddr` and
//! `vk_icdNegotiateLoaderICDInterfaceVersion`.

#![allow(non_snake_case, clippy::missing_safety_doc)]

use core::ffi::c_char;

use crate::vk_api::{
    vkGetInstanceProcAddr, PFN_vkVoidFunction, VkInstance, VkResult, VK_ERROR_INCOMPATIBLE_DRIVER,
    VK_ERROR_INITIALIZATION_FAILED, VK_SUCCESS,
};

pub const SATIN_ICD_INTERFACE_VERSION: u32 = 7;

#[no_mangle]
pub unsafe extern "C" fn vk_icdGetInstanceProcAddr(
    instance: VkInstance,
    pName: *const c_char,
) -> PFN_vkVoidFunction {
    vkGetInstanceProcAddr(instance, pName)
}

#[no_mangle]
pub unsafe extern "C" fn vk_icdNegotiateLoaderICDInterfaceVersion(pSupportedVersion: *mut u32) -> VkResult {
    if pSupportedVersion.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    let requested = *pSupportedVersion;
    if requested < 1 {
        return VK_ERROR_INCOMPATIBLE_DRIVER;
    }
    *pSupportedVersion = requested.min(SATIN_ICD_INTERFACE_VERSION);
    VK_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn vk_icdGetPhysicalDeviceProcAddr(
    instance: VkInstance,
    pName: *const c_char,
) -> PFN_vkVoidFunction {
    vkGetInstanceProcAddr(instance, pName)
}
