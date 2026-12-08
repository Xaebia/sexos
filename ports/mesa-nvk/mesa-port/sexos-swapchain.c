// SPDX-License-Identifier: MIT
#include "sexos-swapchain.h"

#include "nvk_entrypoints.h"
#include "sexos-physical-device.h"

#include "util/macros.h"
#include "util/u_math.h"
#include "vk_alloc.h"
#include "vk_fence.h"
#include "vk_instance.h"
#include "vk_log.h"
#include "vk_semaphore.h"
#include "vk_sync.h"
#include "vk_util.h"

#include <string.h>

static uint32_t
sexos_swapchain_format_bpp(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_B8G8R8A8_UNORM:
   case VK_FORMAT_R8G8B8A8_UNORM:
   case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
      return 4u;
   default:
      return 4u;
   }
}

static void
sexos_swapchain_destroy_image(struct nvk_sexos_device *dev,
                              const VkAllocationCallbacks *pAllocator,
                              struct vk_sexos_swapchain_image *slot)
{
   if (slot->image != NULL) {
      vk_image_destroy(&dev->vk, pAllocator, &slot->image->vk);
      slot->image = NULL;
   }
   if (slot->va != NULL && slot->bound && slot->mem != NULL) {
      (void)slot->va->ops->unbind(slot->va, &dev->vk.base, 0, slot->mem->size_B);
      slot->bound = false;
   }
   if (slot->va != NULL) {
      slot->va->ops->free(slot->va);
      slot->va = NULL;
   }
   if (slot->mem != NULL) {
      slot->mem->ops->free(slot->mem);
      slot->mem = NULL;
   }
   slot->addr = 0;
   slot->stride_bytes = 0;
   slot->size_bytes = 0;
   slot->acquired = false;
}

/* -------------------------------------------------------------------------
 * VK_SEXOS_surface + VK_KHR_surface entrypoints
 * ------------------------------------------------------------------------- */

VKAPI_ATTR VkResult VKAPI_CALL
nvk_CreateSexosSurfaceSEX(VkInstance _instance,
                          const VkSexosSurfaceCreateInfoSEX *pCreateInfo,
                          const VkAllocationCallbacks *pAllocator,
                          VkSurfaceKHR *pSurface)
{
   VK_FROM_HANDLE(vk_instance, instance, _instance);
   *pSurface = VK_NULL_HANDLE;

   if (pCreateInfo == NULL ||
       pCreateInfo->sType != VK_STRUCTURE_TYPE_SEXOS_SURFACE_CREATE_INFO_SEX) {
      return vk_error(instance, VK_ERROR_INITIALIZATION_FAILED);
   }

   struct vk_sexos_surface *surface =
      vk_zalloc2(&instance->alloc, pAllocator, sizeof(*surface), 8,
                 VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (surface == NULL)
      return vk_error(instance, VK_ERROR_OUT_OF_HOST_MEMORY);

   vk_object_base_init(NULL, &surface->base, VK_OBJECT_TYPE_SURFACE_KHR);

   surface->display_endpoint = pCreateInfo->display_endpoint;
   surface->width = pCreateInfo->width ? pCreateInfo->width
                                       : SEXOS_SWAPCHAIN_DEFAULT_WIDTH;
   surface->height = pCreateInfo->height ? pCreateInfo->height
                                         : SEXOS_SWAPCHAIN_DEFAULT_HEIGHT;
   uint32_t refresh = pCreateInfo->refresh_mhz
                         ? pCreateInfo->refresh_mhz
                         : SEXOS_SWAPCHAIN_DEFAULT_REFRESH_MHZ;
   if (refresh > SEXOS_SWAPCHAIN_MAX_REFRESH_MHZ)
      refresh = SEXOS_SWAPCHAIN_MAX_REFRESH_MHZ;
   surface->refresh_mhz = refresh;

   *pSurface = vk_sexos_surface_to_handle(surface);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
nvk_DestroySurfaceKHR(VkInstance _instance,
                      VkSurfaceKHR _surface,
                      const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(vk_instance, instance, _instance);
   VK_FROM_HANDLE(vk_sexos_surface, surface, _surface);

   if (surface == NULL)
      return;

   vk_object_base_finish(&surface->base);
   vk_free2(&instance->alloc, pAllocator, surface);
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_GetPhysicalDeviceSurfaceSupportKHR(VkPhysicalDevice physicalDevice,
                                       uint32_t queueFamilyIndex,
                                       VkSurfaceKHR _surface,
                                       VkBool32 *pSupported)
{
   VK_FROM_HANDLE(nvk_sexos_physical_device, pdev, physicalDevice);
   (void)_surface;

   *pSupported = (queueFamilyIndex < pdev->queue_family_count)
                    ? VK_TRUE
                    : VK_FALSE;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_GetPhysicalDeviceSurfaceCapabilitiesKHR(
   VkPhysicalDevice physicalDevice,
   VkSurfaceKHR _surface,
   VkSurfaceCapabilitiesKHR *pSurfaceCapabilities)
{
   (void)physicalDevice;
   VK_FROM_HANDLE(vk_sexos_surface, surface, _surface);

   const uint32_t width = (surface && surface->width)
                             ? surface->width
                             : SEXOS_SWAPCHAIN_DEFAULT_WIDTH;
   const uint32_t height = (surface && surface->height)
                              ? surface->height
                              : SEXOS_SWAPCHAIN_DEFAULT_HEIGHT;

   *pSurfaceCapabilities = (VkSurfaceCapabilitiesKHR) {
      .minImageCount = SEXOS_SWAPCHAIN_MIN_IMAGES,
      .maxImageCount = SEXOS_SWAPCHAIN_MAX_IMAGES,
      .currentExtent = { .width = width, .height = height },
      .minImageExtent = { .width = 1u, .height = 1u },
      .maxImageExtent = { .width = 16384u, .height = 16384u },
      .maxImageArrayLayers = 1u,
      .supportedTransforms = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
      .currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
      .supportedCompositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR |
                                 VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
      .supportedUsageFlags = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                             VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                             VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                             VK_IMAGE_USAGE_SAMPLED_BIT |
                             VK_IMAGE_USAGE_STORAGE_BIT,
   };
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_GetPhysicalDeviceSurfaceFormatsKHR(VkPhysicalDevice physicalDevice,
                                       VkSurfaceKHR _surface,
                                       uint32_t *pSurfaceFormatCount,
                                       VkSurfaceFormatKHR *pSurfaceFormats)
{
   (void)physicalDevice;
   (void)_surface;

   static const VkSurfaceFormatKHR formats[] = {
      {
         .format = VK_FORMAT_B8G8R8A8_UNORM,
         .colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
      },
      {
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
      },
      {
         .format = VK_FORMAT_A2B10G10R10_UNORM_PACK32,
         .colorSpace = VK_COLOR_SPACE_HDR10_ST2084_EXT,
      },
      {
         .format = VK_FORMAT_A2B10G10R10_UNORM_PACK32,
         .colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
      },
   };

   VK_OUTARRAY_MAKE_TYPED(VkSurfaceFormatKHR, out, pSurfaceFormats,
                          pSurfaceFormatCount);

   for (unsigned i = 0; i < ARRAY_SIZE(formats); i++) {
      vk_outarray_append_typed(VkSurfaceFormatKHR, &out, f) {
         *f = formats[i];
      }
   }

   return vk_outarray_status(&out);
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_GetPhysicalDeviceSurfacePresentModesKHR(VkPhysicalDevice physicalDevice,
                                            VkSurfaceKHR _surface,
                                            uint32_t *pPresentModeCount,
                                            VkPresentModeKHR *pPresentModes)
{
   (void)physicalDevice;
   (void)_surface;

   /* Supports tear-free FIFO, low-latency MAILBOX, and uncapped IMMEDIATE
    * refresh rates up to 360 Hz (SEXOS_SWAPCHAIN_MAX_REFRESH_MHZ). */
   static const VkPresentModeKHR modes[] = {
      VK_PRESENT_MODE_IMMEDIATE_KHR,
      VK_PRESENT_MODE_MAILBOX_KHR,
      VK_PRESENT_MODE_FIFO_KHR,
   };

   VK_OUTARRAY_MAKE_TYPED(VkPresentModeKHR, out, pPresentModes,
                          pPresentModeCount);

   for (unsigned i = 0; i < ARRAY_SIZE(modes); i++) {
      vk_outarray_append_typed(VkPresentModeKHR, &out, m) {
         *m = modes[i];
      }
   }

   return vk_outarray_status(&out);
}

/* -------------------------------------------------------------------------
 * VK_KHR_swapchain entrypoints (triple-buffered nvkmd_mem / dma_lend images)
 * ------------------------------------------------------------------------- */

VKAPI_ATTR VkResult VKAPI_CALL
nvk_CreateSwapchainKHR(VkDevice _device,
                       const VkSwapchainCreateInfoKHR *pCreateInfo,
                       const VkAllocationCallbacks *pAllocator,
                       VkSwapchainKHR *pSwapchain)
{
   VK_FROM_HANDLE(nvk_sexos_device, dev, _device);
   VK_FROM_HANDLE(vk_sexos_surface, surface, pCreateInfo->surface);
   *pSwapchain = VK_NULL_HANDLE;

   uint32_t width = pCreateInfo->imageExtent.width;
   uint32_t height = pCreateInfo->imageExtent.height;
   if (width == 0)
      width = surface ? surface->width : SEXOS_SWAPCHAIN_DEFAULT_WIDTH;
   if (height == 0)
      height = surface ? surface->height : SEXOS_SWAPCHAIN_DEFAULT_HEIGHT;

   uint32_t image_count = pCreateInfo->minImageCount;
   if (image_count < SEXOS_SWAPCHAIN_MIN_IMAGES)
      image_count = SEXOS_SWAPCHAIN_MIN_IMAGES;
   if (image_count > SEXOS_SWAPCHAIN_MAX_IMAGES)
      image_count = SEXOS_SWAPCHAIN_MAX_IMAGES;

   struct vk_sexos_swapchain *sc =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*sc),
                       VK_OBJECT_TYPE_SWAPCHAIN_KHR);
   if (sc == NULL)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   sc->dev = dev;
   sc->surface = surface;
   sc->format = pCreateInfo->imageFormat;
   sc->color_space = pCreateInfo->imageColorSpace;
   sc->extent = (VkExtent2D) { .width = width, .height = height };
   sc->present_mode = pCreateInfo->presentMode;
   sc->image_usage = pCreateInfo->imageUsage;
   sc->image_count = image_count;

   const uint32_t bpp = sexos_swapchain_format_bpp(sc->format);
   const uint32_t stride_bytes = align(width * bpp, 256u);
   const uint64_t size_bytes = align64((uint64_t)stride_bytes * height, 4096u);

   const VkImageCreateInfo img_ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = sc->format,
      .extent = { .width = width, .height = height, .depth = 1u },
      .mipLevels = 1u,
      .arrayLayers = pCreateInfo->imageArrayLayers ? pCreateInfo->imageArrayLayers : 1u,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_LINEAR,
      .usage = sc->image_usage,
      .sharingMode = pCreateInfo->imageSharingMode,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };

   VkResult result = VK_SUCCESS;
   for (uint32_t i = 0; i < image_count; i++) {
      struct vk_sexos_swapchain_image *slot = &sc->images[i];

      result = dev->nvkmd->ops->alloc_mem(dev->nvkmd, &dev->vk.base,
                                          size_bytes, 4096u,
                                          NVKMD_MEM_LOCAL | NVKMD_MEM_CAN_MAP,
                                          &slot->mem);
      if (result != VK_SUCCESS || slot->mem == NULL) {
         if (result == VK_SUCCESS)
            result = vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         goto fail_images;
      }

      result = dev->nvkmd->ops->alloc_va(dev->nvkmd, &dev->vk.base, 0, 0,
                                         slot->mem->size_B, 4096u, 0,
                                         &slot->va);
      if (result != VK_SUCCESS || slot->va == NULL) {
         if (result == VK_SUCCESS)
            result = vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         goto fail_images;
      }

      result = slot->va->ops->bind_mem(slot->va, &dev->vk.base, 0,
                                       slot->mem, 0, slot->mem->size_B);
      if (result != VK_SUCCESS)
         goto fail_images;

      slot->bound = true;
      slot->addr = slot->va->addr;
      slot->stride_bytes = stride_bytes;
      slot->size_bytes = slot->mem->size_B;

      struct nvk_sexos_image *img =
         vk_image_create(&dev->vk, &img_ci, pAllocator, sizeof(*img));
      if (img == NULL) {
         result = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto fail_images;
      }

      img->owned_mem = slot->mem;
      img->owned_va = slot->va;
      img->addr = slot->addr;
      img->stride_bytes = stride_bytes;
      img->size_bytes = slot->size_bytes;
      img->is_swapchain = true;
      slot->image = img;
   }

   *pSwapchain = vk_sexos_swapchain_to_handle(sc);
   return VK_SUCCESS;

fail_images:
   for (uint32_t i = 0; i < image_count; i++)
      sexos_swapchain_destroy_image(dev, pAllocator, &sc->images[i]);
   vk_object_free(&dev->vk, pAllocator, sc);
   return result;
}

VKAPI_ATTR void VKAPI_CALL
nvk_DestroySwapchainKHR(VkDevice _device,
                        VkSwapchainKHR _swapchain,
                        const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(nvk_sexos_device, dev, _device);
   VK_FROM_HANDLE(vk_sexos_swapchain, sc, _swapchain);

   if (sc == NULL)
      return;

   for (uint32_t i = 0; i < sc->image_count; i++)
      sexos_swapchain_destroy_image(dev, pAllocator, &sc->images[i]);

   vk_object_free(&dev->vk, pAllocator, sc);
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_GetSwapchainImagesKHR(VkDevice _device,
                          VkSwapchainKHR _swapchain,
                          uint32_t *pSwapchainImageCount,
                          VkImage *pSwapchainImages)
{
   (void)_device;
   VK_FROM_HANDLE(vk_sexos_swapchain, sc, _swapchain);

   VK_OUTARRAY_MAKE_TYPED(VkImage, out, pSwapchainImages,
                          pSwapchainImageCount);

   for (uint32_t i = 0; i < sc->image_count; i++) {
      vk_outarray_append_typed(VkImage, &out, img) {
         *img = nvk_sexos_image_to_handle(sc->images[i].image);
      }
   }

   return vk_outarray_status(&out);
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_AcquireNextImage2KHR(VkDevice _device,
                         const VkAcquireNextImageInfoKHR *pAcquireInfo,
                         uint32_t *pImageIndex)
{
   VK_FROM_HANDLE(nvk_sexos_device, dev, _device);
   VK_FROM_HANDLE(vk_sexos_swapchain, sc, pAcquireInfo->swapchain);

   if (sc == NULL || sc->image_count == 0)
      return vk_error(dev, VK_ERROR_OUT_OF_DATE_KHR);

   uint32_t chosen = sc->next_acquire_index % sc->image_count;
   for (uint32_t n = 0; n < sc->image_count; n++) {
      uint32_t idx = (sc->next_acquire_index + n) % sc->image_count;
      if (!sc->images[idx].acquired) {
         chosen = idx;
         break;
      }
   }

   sc->images[chosen].acquired = true;
   sc->next_acquire_index = (chosen + 1u) % sc->image_count;
   *pImageIndex = chosen;

   if (pAcquireInfo->semaphore != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(vk_semaphore, sem, pAcquireInfo->semaphore);
      VkResult res = vk_sync_signal(&dev->vk,
                                    vk_semaphore_get_active_sync(sem), 1);
      if (res != VK_SUCCESS)
         return res;
   }

   if (pAcquireInfo->fence != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(vk_fence, fence, pAcquireInfo->fence);
      VkResult res = vk_sync_signal(&dev->vk,
                                    vk_fence_get_active_sync(fence), 1);
      if (res != VK_SUCCESS)
         return res;
   }

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_QueuePresentKHR(VkQueue _queue,
                    const VkPresentInfoKHR *pPresentInfo)
{
   VK_FROM_HANDLE(nvk_sexos_queue, queue, _queue);
   struct nvk_sexos_device *dev =
      container_of(queue->vk.base.device, struct nvk_sexos_device, vk);
   struct nvkmd_ctx *ctx = dev->compute_ctx;

   if (pPresentInfo->waitSemaphoreCount > 0 && ctx != NULL) {
      for (uint32_t i = 0; i < pPresentInfo->waitSemaphoreCount; i++) {
         VK_FROM_HANDLE(vk_semaphore, sem, pPresentInfo->pWaitSemaphores[i]);
         struct vk_sync_wait wait = {
            .sync = vk_semaphore_get_active_sync(sem),
            .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            .wait_value = 0,
         };
         VkResult wres = ctx->ops->wait(ctx, &queue->vk.base, 1, &wait);
         if (wres != VK_SUCCESS)
            return vk_queue_set_lost(&queue->vk, "present wait failed");
      }
   }

   if (ctx != NULL) {
      VkResult fres = ctx->ops->flush(ctx, &queue->vk.base);
      if (fres != VK_SUCCESS)
         return vk_queue_set_lost(&queue->vk, "present flush failed");
   }

   VkResult overall = VK_SUCCESS;
   for (uint32_t i = 0; i < pPresentInfo->swapchainCount; i++) {
      VK_FROM_HANDLE(vk_sexos_swapchain, sc, pPresentInfo->pSwapchains[i]);
      uint32_t idx = pPresentInfo->pImageIndices[i];
      VkResult res = VK_SUCCESS;

      if (sc == NULL || idx >= sc->image_count) {
         res = VK_ERROR_OUT_OF_DATE_KHR;
      } else {
         sc->images[idx].acquired = false;
         sc->last_presented_index = idx;
         sc->present_count++;
      }

      if (pPresentInfo->pResults != NULL)
         pPresentInfo->pResults[i] = res;
      if (res != VK_SUCCESS && overall == VK_SUCCESS)
         overall = res;
   }

   return overall;
}
