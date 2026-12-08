// SPDX-License-Identifier: MIT
#ifndef SEXOS_SWAPCHAIN_H
#define SEXOS_SWAPCHAIN_H

#include "sexos-device.h"
#include "vk_object.h"

#include <stdbool.h>
#include <stdint.h>

#define VK_SEXOS_SURFACE_EXTENSION_NAME               "VK_SEXOS_surface"
#define VK_SEXOS_SURFACE_SPEC_VERSION                 1u
#define VK_STRUCTURE_TYPE_SEXOS_SURFACE_CREATE_INFO_SEX ((VkStructureType)1000999000)

#define SEXOS_SWAPCHAIN_MIN_IMAGES                    3u
#define SEXOS_SWAPCHAIN_MAX_IMAGES                    4u
#define SEXOS_SWAPCHAIN_DEFAULT_WIDTH                 1920u
#define SEXOS_SWAPCHAIN_DEFAULT_HEIGHT                1080u
#define SEXOS_SWAPCHAIN_DEFAULT_REFRESH_MHZ           60000u
#define SEXOS_SWAPCHAIN_MAX_REFRESH_MHZ               360000u /* 360 Hz */

typedef VkFlags VkSexosSurfaceCreateFlagsSEX;

typedef struct VkSexosSurfaceCreateInfoSEX {
   VkStructureType              sType;
   const void                  *pNext;
   VkSexosSurfaceCreateFlagsSEX flags;
   uint64_t                     display_endpoint;
   uint32_t                     width;
   uint32_t                     height;
   uint32_t                     refresh_mhz;
} VkSexosSurfaceCreateInfoSEX;

struct vk_sexos_surface {
   struct vk_object_base base;
   uint64_t display_endpoint;
   uint32_t width;
   uint32_t height;
   uint32_t refresh_mhz;
};

struct vk_sexos_swapchain_image {
   struct nvk_sexos_image *image;
   struct nvkmd_mem *mem;
   struct nvkmd_va *va;
   uint64_t addr;
   uint32_t stride_bytes;
   uint64_t size_bytes;
   bool acquired;
   bool bound;
};

struct vk_sexos_swapchain {
   struct vk_object_base base;
   struct nvk_sexos_device *dev;
   struct vk_sexos_surface *surface;
   VkFormat format;
   VkColorSpaceKHR color_space;
   VkExtent2D extent;
   VkPresentModeKHR present_mode;
   VkImageUsageFlags image_usage;
   uint32_t image_count;
   uint32_t next_acquire_index;
   uint32_t last_presented_index;
   uint64_t present_count;
   struct vk_sexos_swapchain_image images[SEXOS_SWAPCHAIN_MAX_IMAGES];
};

VK_DEFINE_NONDISP_HANDLE_CASTS(vk_sexos_surface, base, VkSurfaceKHR,
                               VK_OBJECT_TYPE_SURFACE_KHR)
VK_DEFINE_NONDISP_HANDLE_CASTS(vk_sexos_swapchain, base, VkSwapchainKHR,
                               VK_OBJECT_TYPE_SWAPCHAIN_KHR)

VKAPI_ATTR VkResult VKAPI_CALL
nvk_CreateSexosSurfaceSEX(VkInstance _instance,
                          const VkSexosSurfaceCreateInfoSEX *pCreateInfo,
                          const VkAllocationCallbacks *pAllocator,
                          VkSurfaceKHR *pSurface);

#endif
