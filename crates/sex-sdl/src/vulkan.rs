// SPDX-License-Identifier: GPL-3.0-only
//! SDL2 Vulkan WSI integration for SexOS (`VK_KHR_surface` + `VK_SEXOS_surface`).
//!
//! Static SexOS programs link `libvulkan_sexos.a` directly (no `dlopen`), so
//! `SDL_Vulkan_LoadLibrary` binds the linked `vkGetInstanceProcAddr` (or an
//! injected test resolver) and `SDL_Vulkan_CreateSurface` constructs a
//! `VkSexosSurfaceCreateInfoSEX` carrying `sex_app::Window::surface()`.
use core::ffi::{c_char, c_void, CStr};
use std::sync::Mutex;

pub const VK_KHR_SURFACE_EXTENSION_NAME: &str = "VK_KHR_surface";
pub const VK_SEXOS_SURFACE_EXTENSION_NAME: &str = "VK_SEXOS_surface";
pub const VK_STRUCTURE_TYPE_SEXOS_SURFACE_CREATE_INFO_SEX: i32 = 1_000_999_000;
pub const VK_SUCCESS: i32 = 0;
pub const VK_ERROR_INITIALIZATION_FAILED: i32 = -3;
pub const VK_ERROR_EXTENSION_NOT_PRESENT: i32 = -7;

pub type VkInstance = *mut c_void;
pub type VkSurfaceKHR = u64;
pub type PfnVkVoidFunction = Option<unsafe extern "C" fn()>;
pub type PfnVkGetInstanceProcAddr =
    unsafe extern "C" fn(instance: VkInstance, name: *const c_char) -> PfnVkVoidFunction;
pub type PfnVkCreateSexosSurfaceSex = unsafe extern "C" fn(
    instance: VkInstance,
    create_info: *const VkSexosSurfaceCreateInfoSEX,
    allocator: *const c_void,
    surface: *mut VkSurfaceKHR,
) -> i32;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VkSexosSurfaceCreateInfoSEX {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub surface_id: u64,
}

#[derive(Debug, Default)]
pub struct VulkanLoaderState {
    pub loaded_count: u32,
    pub loader_path: Option<String>,
    pub get_instance_proc_addr: Option<usize>,
    pub surfaces_created: u64,
    pub last_surface_id: u64,
    pub drawable_size: (i32, i32),
}

static VULKAN_STATE: Mutex<VulkanLoaderState> = Mutex::new(VulkanLoaderState {
    loaded_count: 0,
    loader_path: None,
    get_instance_proc_addr: None,
    surfaces_created: 0,
    last_surface_id: 0,
    drawable_size: (640, 400),
});

pub fn required_instance_extensions() -> [&'static str; 2] {
    [VK_KHR_SURFACE_EXTENSION_NAME, VK_SEXOS_SURFACE_EXTENSION_NAME]
}

fn is_supported_loader_path(path: Option<&str>) -> bool {
    match path {
        None | Some("") => true,
        Some(p) => matches!(
            p,
            "vulkan" | "libvulkan" | "libvulkan.so" | "libvulkan.so.1" | "libvulkan_sexos.a"
        ),
    }
}

impl VulkanLoaderState {
    pub fn load(&mut self, path: Option<&str>, proc_addr: usize) -> Result<(), &'static str> {
        if proc_addr == 0 {
            return Err("No Vulkan driver linked (vkGetInstanceProcAddr is NULL)");
        }
        if !is_supported_loader_path(path) {
            return Err("Unsupported Vulkan loader path on static SexOS");
        }
        if self.loaded_count > 0 {
            if let Some(req) = path.filter(|s| !s.is_empty()) {
                if self.loader_path.as_deref() != Some(req) {
                    return Err("Vulkan loader library already loaded with a different path");
                }
            }
            self.loaded_count += 1;
            return Ok(());
        }
        self.loaded_count = 1;
        self.loader_path = path.filter(|s| !s.is_empty()).map(String::from);
        self.get_instance_proc_addr = Some(proc_addr);
        Ok(())
    }

    pub fn unload(&mut self) {
        if self.loaded_count == 0 {
            return;
        }
        self.loaded_count -= 1;
        if self.loaded_count == 0 {
            self.loader_path = None;
            self.get_instance_proc_addr = None;
        }
    }

    /// Resolve `vkCreateSexosSurfaceSEX` and create a `VkSurfaceKHR` bound to `surface_id`.
    ///
    /// # Safety
    /// `instance` must be a valid `VkInstance` (or test sentinel) accepted by the stored
    /// `vkGetInstanceProcAddr`.
    pub unsafe fn create_surface(
        &mut self,
        instance: VkInstance,
        surface_id: u64,
    ) -> Result<VkSurfaceKHR, &'static str> {
        if self.loaded_count == 0 {
            return Err("Vulkan loader is not loaded");
        }
        if instance.is_null() {
            return Err("VkInstance is NULL");
        }
        if surface_id == 0 {
            return Err("SexOS window surface_id is zero");
        }
        let gipa_addr = self
            .get_instance_proc_addr
            .ok_or("vkGetInstanceProcAddr missing")?;
        let gipa: PfnVkGetInstanceProcAddr = core::mem::transmute(gipa_addr);
        let proc_name = b"vkCreateSexosSurfaceSEX\0";
        let fn_ptr = gipa(instance, proc_name.as_ptr().cast())
            .ok_or("vkCreateSexosSurfaceSEX not exposed by Vulkan instance")?;
        let create_fn: PfnVkCreateSexosSurfaceSex = core::mem::transmute(fn_ptr);
        let info = VkSexosSurfaceCreateInfoSEX {
            s_type: VK_STRUCTURE_TYPE_SEXOS_SURFACE_CREATE_INFO_SEX,
            p_next: core::ptr::null(),
            flags: 0,
            surface_id,
        };
        let mut surface: VkSurfaceKHR = 0;
        let res = create_fn(instance, &info, core::ptr::null(), &mut surface);
        if res != VK_SUCCESS || surface == 0 {
            return Err("vkCreateSexosSurfaceSEX failed");
        }
        self.surfaces_created += 1;
        self.last_surface_id = surface_id;
        Ok(surface)
    }
}

pub fn set_drawable_size(w: i32, h: i32) {
    if let Ok(mut st) = VULKAN_STATE.lock() {
        st.drawable_size = (w.max(1), h.max(1));
    }
}

pub fn get_drawable_size() -> (i32, i32) {
    VULKAN_STATE
        .lock()
        .map(|st| st.drawable_size)
        .unwrap_or((640, 400))
}

#[no_mangle]
pub unsafe extern "C" fn sex_sdl_vulkan_load(path: *const c_char, proc_addr: *mut c_void) -> i32 {
    let path_str = if path.is_null() {
        None
    } else {
        CStr::from_ptr(path).to_str().ok()
    };
    let Ok(mut st) = VULKAN_STATE.lock() else {
        return -1;
    };
    match st.load(path_str, proc_addr as usize) {
        Ok(()) => 0,
        Err(_) => -1,
    }
}

#[no_mangle]
pub extern "C" fn sex_sdl_vulkan_unload() {
    if let Ok(mut st) = VULKAN_STATE.lock() {
        st.unload();
    }
}

#[no_mangle]
pub extern "C" fn sex_sdl_vulkan_get_proc_addr() -> *mut c_void {
    VULKAN_STATE
        .lock()
        .ok()
        .and_then(|st| {
            if st.loaded_count > 0 {
                st.get_instance_proc_addr
            } else {
                None
            }
        })
        .unwrap_or(0) as *mut c_void
}

#[no_mangle]
pub unsafe extern "C" fn sex_sdl_vulkan_create_surface(
    instance: VkInstance,
    surface_id: u64,
    out_surface: *mut VkSurfaceKHR,
) -> i32 {
    if out_surface.is_null() {
        return -1;
    }
    let Ok(mut st) = VULKAN_STATE.lock() else {
        return -1;
    };
    match st.create_surface(instance, surface_id) {
        Ok(surf) => {
            *out_surface = surf;
            0
        }
        Err(_) => -1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static mut LAST_INFO: Option<VkSexosSurfaceCreateInfoSEX> = None;

    unsafe extern "C" fn fake_create_surface(
        instance: VkInstance,
        create_info: *const VkSexosSurfaceCreateInfoSEX,
        _allocator: *const c_void,
        surface: *mut VkSurfaceKHR,
    ) -> i32 {
        if instance.is_null() || create_info.is_null() || surface.is_null() {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        let ci = *create_info;
        LAST_INFO = Some(ci);
        if ci.s_type != VK_STRUCTURE_TYPE_SEXOS_SURFACE_CREATE_INFO_SEX || ci.surface_id == 0 {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        *surface = 0x5EC5_0000_0000_0000 | ci.surface_id;
        VK_SUCCESS
    }

    unsafe extern "C" fn fake_gipa(instance: VkInstance, name: *const c_char) -> PfnVkVoidFunction {
        if instance.is_null() || name.is_null() {
            return None;
        }
        let s = CStr::from_ptr(name).to_str().ok()?;
        if s == "vkCreateSexosSurfaceSEX" {
            let f: unsafe extern "C" fn() = core::mem::transmute(
                fake_create_surface
                    as unsafe extern "C" fn(
                        VkInstance,
                        *const VkSexosSurfaceCreateInfoSEX,
                        *const c_void,
                        *mut VkSurfaceKHR,
                    ) -> i32,
            );
            Some(f)
        } else {
            None
        }
    }

    #[test]
    fn vulkan_loader_refcounts_and_rejects_mismatched_path() {
        let mut st = VulkanLoaderState::default();
        assert!(st.load(None, 0).is_err());
        assert!(st.load(Some("/tmp/nonexistent.so"), fake_gipa as *const () as usize).is_err());
        st.load(Some("libvulkan_sexos.a"), fake_gipa as *const () as usize).unwrap();
        assert_eq!(st.loaded_count, 1);
        st.load(None, fake_gipa as *const () as usize).unwrap();
        assert_eq!(st.loaded_count, 2);
        assert!(st.load(Some("libvulkan.so.1"), fake_gipa as *const () as usize).is_err());
        st.unload();
        assert_eq!(st.loaded_count, 1);
        st.unload();
        assert_eq!(st.loaded_count, 0);
        assert!(st.get_instance_proc_addr.is_none());
    }

    #[test]
    fn vulkan_extensions_and_create_surface_wire_to_sexos_surface() {
        assert_eq!(
            required_instance_extensions(),
            ["VK_KHR_surface", "VK_SEXOS_surface"]
        );
        let mut st = VulkanLoaderState::default();
        st.load(None, fake_gipa as *const () as usize).unwrap();
        let fake_instance = 0x1234usize as VkInstance;
        let surf = unsafe { st.create_surface(fake_instance, 42) }.unwrap();
        assert_eq!(surf, 0x5EC5_0000_0000_002A);
        assert_eq!(st.surfaces_created, 1);
        assert_eq!(st.last_surface_id, 42);
        let seen = unsafe { LAST_INFO.expect("VkSexosSurfaceCreateInfoSEX passed") };
        assert_eq!(seen.s_type, VK_STRUCTURE_TYPE_SEXOS_SURFACE_CREATE_INFO_SEX);
        assert_eq!(seen.surface_id, 42);
        assert!(unsafe { st.create_surface(fake_instance, 0) }.is_err());
    }
}
