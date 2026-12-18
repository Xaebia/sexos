// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Self-contained C-ABI Vulkan 1.3 ICD `staticlib` (`libsex_satin_vk.a`) for
//! SexOS C/C++ programs linking against `libc.a` (`libsex_crt.a`).
//!
//! Built with `-Z build-std=core,alloc` on `x86_64-sex-std.json`; delegates Rust
//! heap allocations and panics to `sex-libc`'s `posix_memalign`/`free`/`realloc`/
//! `abort` so there are zero duplicate `std`, `alloc` SVH, or `mem*` symbols when
//! linking alongside `libsex_crt.a`.
#![cfg_attr(target_os = "hermit", no_std)]

#[cfg(target_os = "hermit")]
mod sysroot_icd {
    use core::alloc::{GlobalAlloc, Layout};
    use core::ffi::c_void;
    use core::ptr;

    unsafe extern "C" {
        fn posix_memalign(memptr: *mut *mut c_void, alignment: usize, size: usize) -> i32;
        fn malloc(size: usize) -> *mut c_void;
        fn free(ptr: *mut c_void);
        fn realloc(ptr: *mut c_void, size: usize) -> *mut c_void;
        fn abort() -> !;
    }

    struct LibcAlloc;

    unsafe impl GlobalAlloc for LibcAlloc {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let size = layout.size().max(1);
            let align = layout.align().max(core::mem::size_of::<usize>());
            if align <= core::mem::size_of::<usize>() * 2 {
                return malloc(size) as *mut u8;
            }
            let mut out: *mut c_void = ptr::null_mut();
            if posix_memalign(&mut out, align, size) == 0 {
                out as *mut u8
            } else {
                ptr::null_mut()
            }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, _layout: Layout) {
            if !ptr.is_null() {
                free(ptr as *mut c_void);
            }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            if layout.align() <= core::mem::size_of::<usize>() * 2 {
                return realloc(ptr as *mut c_void, new_size.max(1)) as *mut u8;
            }
            let new_layout = match Layout::from_size_align(new_size.max(1), layout.align()) {
                Ok(l) => l,
                Err(_) => return ptr::null_mut(),
            };
            let dst = self.alloc(new_layout);
            if !dst.is_null() && !ptr.is_null() {
                ptr::copy_nonoverlapping(ptr, dst, layout.size().min(new_size));
                self.dealloc(ptr, layout);
            }
            dst
        }
    }

    #[global_allocator]
    static ALLOCATOR: LibcAlloc = LibcAlloc;

    #[panic_handler]
    fn panic(_info: &core::panic::PanicInfo<'_>) -> ! {
        unsafe { abort() }
    }

    use sex_satin::icd::{vk_icdGetInstanceProcAddr, vk_icdNegotiateLoaderICDInterfaceVersion};
    use sex_satin::vk_api::*;

    #[repr(transparent)]
    struct SyncFn(*const ());
    unsafe impl Sync for SyncFn {}

    #[used]
    static SATIN_VK_EXPORTS: &[SyncFn] = &[
        SyncFn(vk_icdGetInstanceProcAddr as *const ()),
        SyncFn(vk_icdNegotiateLoaderICDInterfaceVersion as *const ()),
        SyncFn(vkGetInstanceProcAddr as *const ()),
        SyncFn(vkGetDeviceProcAddr as *const ()),
        SyncFn(vkEnumerateInstanceVersion as *const ()),
        SyncFn(vkEnumerateInstanceExtensionProperties as *const ()),
        SyncFn(vkEnumerateInstanceLayerProperties as *const ()),
        SyncFn(vkCreateInstance as *const ()),
        SyncFn(vkDestroyInstance as *const ()),
        SyncFn(vkEnumeratePhysicalDevices as *const ()),
        SyncFn(vkGetPhysicalDeviceProperties as *const ()),
        SyncFn(vkGetPhysicalDeviceProperties2 as *const ()),
        SyncFn(vkGetPhysicalDeviceFeatures as *const ()),
        SyncFn(vkGetPhysicalDeviceFeatures2 as *const ()),
        SyncFn(vkGetPhysicalDeviceMemoryProperties as *const ()),
        SyncFn(vkGetPhysicalDeviceMemoryProperties2 as *const ()),
        SyncFn(vkGetPhysicalDeviceQueueFamilyProperties as *const ()),
        SyncFn(vkGetPhysicalDeviceQueueFamilyProperties2 as *const ()),
        SyncFn(vkEnumerateDeviceExtensionProperties as *const ()),
        SyncFn(vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR as *const ()),
        SyncFn(vkCreateDevice as *const ()),
        SyncFn(vkDestroyDevice as *const ()),
        SyncFn(vkDeviceWaitIdle as *const ()),
        SyncFn(vkGetDeviceQueue as *const ()),
        SyncFn(vkGetDeviceQueue2 as *const ()),
        SyncFn(vkAllocateMemory as *const ()),
        SyncFn(vkFreeMemory as *const ()),
        SyncFn(vkMapMemory as *const ()),
        SyncFn(vkUnmapMemory as *const ()),
        SyncFn(vkFlushMappedMemoryRanges as *const ()),
        SyncFn(vkInvalidateMappedMemoryRanges as *const ()),
        SyncFn(vkCreateBuffer as *const ()),
        SyncFn(vkDestroyBuffer as *const ()),
        SyncFn(vkGetBufferMemoryRequirements as *const ()),
        SyncFn(vkGetBufferMemoryRequirements2 as *const ()),
        SyncFn(vkBindBufferMemory as *const ()),
        SyncFn(vkBindBufferMemory2 as *const ()),
        SyncFn(vkGetBufferDeviceAddress as *const ()),
        SyncFn(vkCreateShaderModule as *const ()),
        SyncFn(vkDestroyShaderModule as *const ()),
        SyncFn(vkCreateDescriptorSetLayout as *const ()),
        SyncFn(vkDestroyDescriptorSetLayout as *const ()),
        SyncFn(vkCreateDescriptorPool as *const ()),
        SyncFn(vkDestroyDescriptorPool as *const ()),
        SyncFn(vkResetDescriptorPool as *const ()),
        SyncFn(vkAllocateDescriptorSets as *const ()),
        SyncFn(vkFreeDescriptorSets as *const ()),
        SyncFn(vkUpdateDescriptorSets as *const ()),
        SyncFn(vkCreatePipelineLayout as *const ()),
        SyncFn(vkDestroyPipelineLayout as *const ()),
        SyncFn(vkCreatePipelineCache as *const ()),
        SyncFn(vkDestroyPipelineCache as *const ()),
        SyncFn(vkGetPipelineCacheData as *const ()),
        SyncFn(vkMergePipelineCaches as *const ()),
        SyncFn(vkCreateComputePipelines as *const ()),
        SyncFn(vkDestroyPipeline as *const ()),
        SyncFn(vkCreateCommandPool as *const ()),
        SyncFn(vkDestroyCommandPool as *const ()),
        SyncFn(vkResetCommandPool as *const ()),
        SyncFn(vkAllocateCommandBuffers as *const ()),
        SyncFn(vkFreeCommandBuffers as *const ()),
        SyncFn(vkBeginCommandBuffer as *const ()),
        SyncFn(vkEndCommandBuffer as *const ()),
        SyncFn(vkResetCommandBuffer as *const ()),
        SyncFn(vkCmdBindPipeline as *const ()),
        SyncFn(vkCmdBindDescriptorSets as *const ()),
        SyncFn(vkCmdPushConstants as *const ()),
        SyncFn(vkCmdDispatch as *const ()),
        SyncFn(vkCmdCopyBuffer as *const ()),
        SyncFn(vkCmdCopyBuffer2 as *const ()),
        SyncFn(vkCmdFillBuffer as *const ()),
        SyncFn(vkCmdPipelineBarrier as *const ()),
        SyncFn(vkCmdPipelineBarrier2 as *const ()),
        SyncFn(vkCreateQueryPool as *const ()),
        SyncFn(vkDestroyQueryPool as *const ()),
        SyncFn(vkResetQueryPool as *const ()),
        SyncFn(vkCmdResetQueryPool as *const ()),
        SyncFn(vkCmdWriteTimestamp as *const ()),
        SyncFn(vkCmdWriteTimestamp2 as *const ()),
        SyncFn(vkGetQueryPoolResults as *const ()),
        SyncFn(vkQueueSubmit as *const ()),
        SyncFn(vkQueueSubmit2 as *const ()),
        SyncFn(vkQueueWaitIdle as *const ()),
        SyncFn(vkCreateFence as *const ()),
        SyncFn(vkDestroyFence as *const ()),
        SyncFn(vkWaitForFences as *const ()),
        SyncFn(vkResetFences as *const ()),
        SyncFn(vkGetFenceStatus as *const ()),
        SyncFn(vkCreateSemaphore as *const ()),
        SyncFn(vkDestroySemaphore as *const ()),
        SyncFn(vkGetSemaphoreCounterValue as *const ()),
        SyncFn(vkWaitSemaphores as *const ()),
        SyncFn(vkSignalSemaphore as *const ()),
        SyncFn(satin_set_force_sim as *const ()),
    ];
}
