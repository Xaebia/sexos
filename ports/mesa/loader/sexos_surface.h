/* SPDX-License-Identifier: MIT */
#ifndef SEXOS_SURFACE_H_
#define SEXOS_SURFACE_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * VK_SEXOS_surface — Native SexOS Window System Integration extension.
 *
 * Connects a SexOS program's Shell window surface (`sex_app::Window::surface()`)
 * to Mesa NVK / Vulkan 1.3 WSI (`VK_KHR_surface` + `VK_KHR_swapchain`), matching
 * the `crates/sex-pdx/src/gpu_direct.rs` wire contract (`OP_SWAPCHAIN_*`).
 */
#ifndef VK_SEXOS_SURFACE_SPEC_VERSION
#define VK_SEXOS_surface 1
#define VK_SEXOS_SURFACE_SPEC_VERSION 1
#define VK_SEXOS_SURFACE_EXTENSION_NAME "VK_SEXOS_surface"
#define VK_STRUCTURE_TYPE_SEXOS_SURFACE_CREATE_INFO_SEX ((VkStructureType)1000999000)

typedef VkFlags VkSexosSurfaceCreateFlagsSEX;

typedef struct VkSexosSurfaceCreateInfoSEX {
    VkStructureType sType;
    const void *pNext;
    VkSexosSurfaceCreateFlagsSEX flags;
    uint64_t surfaceId;
} VkSexosSurfaceCreateInfoSEX;

typedef VkResult (VKAPI_PTR *PFN_vkCreateSexosSurfaceSEX)(
    VkInstance instance,
    const VkSexosSurfaceCreateInfoSEX *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkSurfaceKHR *pSurface);

typedef VkBool32 (VKAPI_PTR *PFN_vkGetPhysicalDeviceSexosPresentationSupportSEX)(
    VkPhysicalDevice physicalDevice,
    uint32_t queueFamilyIndex);
#endif

#ifndef VK_NO_PROTOTYPES
VKAPI_ATTR VkResult VKAPI_CALL vkCreateSexosSurfaceSEX(
    VkInstance instance,
    const VkSexosSurfaceCreateInfoSEX *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkSurfaceKHR *pSurface);

VKAPI_ATTR VkBool32 VKAPI_CALL vkGetPhysicalDeviceSexosPresentationSupportSEX(
    VkPhysicalDevice physicalDevice,
    uint32_t queueFamilyIndex);
#endif

#ifdef __cplusplus
}
#endif

#endif /* SEXOS_SURFACE_H_ */
