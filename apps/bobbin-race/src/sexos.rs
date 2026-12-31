// SPDX-License-Identifier: GPL-3.0-only
//! The NVK driver is linked into this program, so there is no Vulkan loader to open.
use std::ffi::{c_char, c_int, CStr};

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
extern "C" {
    fn setenv(name: *const c_char, value: *const c_char, overwrite: c_int) -> c_int;
}

pub fn entry() -> Result<ash::Entry, String> {
    // SAFETY: the driver's own entry, there for as long as the program.
    Ok(unsafe { ash::Entry::from_static_fn(ash::StaticFn { get_instance_proc_addr: vk_icdGetInstanceProcAddr }) })
}

/// For the driver, which is C: std's own variables do not reach it.
pub fn tell(name: &CStr, value: &CStr) {
    // SAFETY: two C strings, copied; no other thread runs yet.
    unsafe { setenv(name.as_ptr(), value.as_ptr(), 1) };
}
