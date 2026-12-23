// SPDX-License-Identifier: GPL-3.0-only
//! Shared by the bridge's host tests: the test host's Vulkan loader as the bridge's
//! `Platform`, with VK_EXT_headless_surface standing in for Windows window surfaces.
#![allow(dead_code)]
use sex_crossdress_vk::Platform;
use std::ffi::{c_char, CStr};

pub type GetProc = unsafe extern "C" fn(u64, *const c_char) -> usize;

/// `window`: the Windows handles the last surface was made for.
pub struct Host { pub get: GetProc, pub surface: Option<&'static CStr>, pub surfaces: u32, pub window: (u64, u64) }

impl Platform for Host {
    fn proc_addr(&mut self, instance: u64, name: &CStr) -> usize { unsafe { (self.get)(instance, name.as_ptr()) } }
    fn surface_extension(&self) -> Option<&'static CStr> { self.surface }
    // The headless surface has no size: the size of the test's display.
    // CROSSDRESS_TEST_SURFACE=WxH: a surface of another size than the first display size
    // (a host window that was resized after the program started).
    fn surface_extent(&mut self) -> Option<(u32, u32)> {
        let e = std::env::var("CROSSDRESS_TEST_SURFACE").ok().and_then(|v| { let (w, h) = v.split_once('x')?; Some((w.parse().ok()?, h.parse().ok()?)) });
        Some(e.unwrap_or((1280, 720)))
    }
    fn create_surface(&mut self, instance: u64, hinstance: u64, hwnd: u64) -> Result<u64, i32> {
        self.window = (hinstance, hwnd);
        // VkHeadlessSurfaceCreateInfoEXT { sType = 1000256000, pNext, flags }.
        let info: [u64; 3] = [1000256000, 0, 0];
        let mut surface = 0u64;
        let f = self.proc_addr(instance, c"vkCreateHeadlessSurfaceEXT");
        if f == 0 { return Err(-7); }
        let f: unsafe extern "C" fn(u64, *const u64, u64, *mut u64) -> i32 = unsafe { std::mem::transmute(f) };
        let r = unsafe { f(instance, info.as_ptr(), 0, &mut surface) };
        self.surfaces += 1;
        if r == 0 { Ok(surface) } else { Err(r) }
    }
}


/// Says why a test cannot run here; with CROSSDRESS_VK_REQUIRE=1 (CI) that is a failure.
pub fn skip(what: &str, why: &str) {
    println!("SKIP {what}: {why}");
    assert!(std::env::var("CROSSDRESS_VK_REQUIRE").as_deref() != Ok("1"), "CROSSDRESS_VK_REQUIRE=1 and the test cannot run: {why}");
}

/// The host's Vulkan loader (Mesa lavapipe where its ICD file is installed).
pub fn host() -> Result<Host, String> {
    if std::env::var_os("VK_DRIVER_FILES").is_none() && std::path::Path::new("/usr/share/vulkan/icd.d/lvp_icd.json").exists() {
        std::env::set_var("VK_DRIVER_FILES", "/usr/share/vulkan/icd.d/lvp_icd.json");
    }
    unsafe {
        let vulkan = libc::dlopen(c"libvulkan.so.1".as_ptr(), libc::RTLD_NOW);
        if vulkan.is_null() { return Err("no Vulkan loader (libvulkan.so.1)".into()); }
        let get: GetProc = std::mem::transmute(libc::dlsym(vulkan, c"vkGetInstanceProcAddr".as_ptr()));
        // Does this host have a surface kind that needs no window system?
        let enumerate: unsafe extern "C" fn(*const c_char, *mut u32, *mut u8) -> i32 = std::mem::transmute(get(0, c"vkEnumerateInstanceExtensionProperties".as_ptr()));
        let mut n = 0u32;
        enumerate(std::ptr::null(), &mut n, std::ptr::null_mut());
        let mut list = vec![0u8; n as usize * 260];
        enumerate(std::ptr::null(), &mut n, list.as_mut_ptr());
        let headless = list.chunks(260).take(n as usize).any(|e| CStr::from_ptr(e.as_ptr() as *const c_char).to_bytes() == b"VK_EXT_headless_surface");
        Ok(Host { get, surface: headless.then_some(c"VK_EXT_headless_surface"), surfaces: 0, window: (0, 0) })
    }
}
