// SPDX-License-Identifier: MIT
/*
 * Window through the standard Vulkan path for Mesa NVK on SexOS: a surface
 * from vkCreateSexosSurfaceSEX, a VkSwapchainKHR on it, and 240 frames that
 * are acquired, cleared to a moving colour on the GPU and presented. This is
 * the path SDL, DXVK and games use, so every answer a program normally asks
 * for (support, capabilities, formats, present modes, images) is asked here
 * and checked.
 * Exit: 0 pass, 10 no GPU offered, other values name the failing step.
 */
#include "sexos_nvk_pdx.h"
#include "sexos_nvk_swapchain.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>

const struct sexos_nvk_service *sexos_nvk_service_get(void)
{
    return sexos_nvk_pdx_service();
}

VKAPI_ATTR VkResult VKAPI_CALL
vkCreateSexosSurfaceSEX(VkInstance instance,
                        const VkSexosSurfaceCreateInfo *pCreateInfo,
                        const VkAllocationCallbacks *pAllocator,
                        VkSurfaceKHR *pSurface);

#define FRAMES 240u
#define MAX_IMAGES 8u

static uint64_t now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000u + (uint64_t)ts.tv_nsec / 1000000u;
}

static int stop(const char *step, VkResult r, int code)
{
    printf("[nvk.swapchain] stopped step=%s result=%d\n", step, r);
    return code;
}

int main(void)
{
    static const char *const inst_ext[] = {
        VK_KHR_SURFACE_EXTENSION_NAME,
        VK_SEXOS_SURFACE_EXTENSION_NAME,
    };
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "nvk-swapchain-check",
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo iinfo = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
        .enabledExtensionCount = 2,
        .ppEnabledExtensionNames = inst_ext,
    };
    VkInstance instance = VK_NULL_HANDLE;
    VkResult r = vkCreateInstance(&iinfo, NULL, &instance);
    if (r != VK_SUCCESS)
        return stop("instance", r, 1);

    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    uint32_t count = 1;
    r = vkEnumeratePhysicalDevices(instance, &count, &gpu);
    if (r != VK_SUCCESS && r != VK_INCOMPLETE)
        return stop("enumerate", r, 2);
    if (count == 0) {
        printf("[nvk.swapchain] no GPU offered to this program\n");
        vkDestroyInstance(instance, NULL);
        return 10;
    }

    VkSexosSurfaceCreateInfo sinfo = {
        .sType = VK_STRUCTURE_TYPE_SEXOS_SURFACE_CREATE_INFO,
    };
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    r = vkCreateSexosSurfaceSEX(instance, &sinfo, NULL, &surface);
    if (r != VK_SUCCESS)
        return stop("surface", r, 3);

    VkBool32 supported = VK_FALSE;
    r = vkGetPhysicalDeviceSurfaceSupportKHR(gpu, 0, surface, &supported);
    if (r != VK_SUCCESS || !supported)
        return stop("support", r, 4);

    VkSurfaceCapabilitiesKHR caps;
    r = vkGetPhysicalDeviceSurfaceCapabilitiesKHR(gpu, surface, &caps);
    if (r != VK_SUCCESS)
        return stop("capabilities", r, 5);

    VkSurfaceFormatKHR formats[8];
    uint32_t format_count = 8;
    r = vkGetPhysicalDeviceSurfaceFormatsKHR(gpu, surface, &format_count, formats);
    if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || format_count == 0)
        return stop("formats", r, 6);
    VkSurfaceFormatKHR format = formats[0];
    for (uint32_t i = 0; i < format_count; i++) {
        if (formats[i].format == VK_FORMAT_B8G8R8A8_UNORM)
            format = formats[i];
    }
    if (format.format != VK_FORMAT_B8G8R8A8_UNORM)
        return stop("format-bgra8", VK_ERROR_FORMAT_NOT_SUPPORTED, 7);

    VkPresentModeKHR modes[8];
    uint32_t mode_count = 8;
    r = vkGetPhysicalDeviceSurfacePresentModesKHR(gpu, surface, &mode_count, modes);
    if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || mode_count == 0)
        return stop("present-modes", r, 8);
    int has_fifo = 0;
    for (uint32_t i = 0; i < mode_count; i++)
        has_fifo |= modes[i] == VK_PRESENT_MODE_FIFO_KHR;
    if (!has_fifo)
        return stop("fifo", VK_ERROR_FEATURE_NOT_PRESENT, 9);

    VkExtent2D extent = caps.currentExtent;
    if (extent.width == UINT32_MAX || extent.width == 0 || extent.height == 0)
        extent = (VkExtent2D){ 640, 360 };
    uint32_t want_images = caps.minImageCount < 3 ? 3 : caps.minImageCount;
    if (caps.maxImageCount != 0 && want_images > caps.maxImageCount)
        want_images = caps.maxImageCount;
    printf("[nvk.swapchain] surface size=%ux%u images=%u..%u formats=%u modes=%u usage=0x%x\n",
           extent.width, extent.height, caps.minImageCount, caps.maxImageCount,
           format_count, mode_count, caps.supportedUsageFlags);

    static const char *const dev_ext[] = { VK_KHR_SWAPCHAIN_EXTENSION_NAME };
    float priority = 1.0f;
    VkDeviceQueueCreateInfo qinfo = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = 0,
        .queueCount = 1,
        .pQueuePriorities = &priority,
    };
    VkDeviceCreateInfo dinfo = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qinfo,
        .enabledExtensionCount = 1,
        .ppEnabledExtensionNames = dev_ext,
    };
    VkDevice device = VK_NULL_HANDLE;
    r = vkCreateDevice(gpu, &dinfo, NULL, &device);
    if (r != VK_SUCCESS)
        return stop("device", r, 11);
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, 0, 0, &queue);

    VkSwapchainCreateInfoKHR scinfo = {
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
        .surface = surface,
        .minImageCount = want_images,
        .imageFormat = format.format,
        .imageColorSpace = format.colorSpace,
        .imageExtent = extent,
        .imageArrayLayers = 1,
        .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
        .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
        .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
        .presentMode = VK_PRESENT_MODE_FIFO_KHR,
        .clipped = VK_TRUE,
    };
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    r = vkCreateSwapchainKHR(device, &scinfo, NULL, &swapchain);
    if (r != VK_SUCCESS)
        return stop("swapchain", r, 12);

    VkImage images[MAX_IMAGES];
    uint32_t image_count = 0;
    r = vkGetSwapchainImagesKHR(device, swapchain, &image_count, NULL);
    if (r != VK_SUCCESS || image_count < 2 || image_count > MAX_IMAGES)
        return stop("image-count", r, 13);
    r = vkGetSwapchainImagesKHR(device, swapchain, &image_count, images);
    if (r != VK_SUCCESS)
        return stop("images", r, 14);

    VkAttachmentDescription att = {
        .format = format.format,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
        .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
    };
    VkAttachmentReference ref = { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
    VkSubpassDescription subpass = {
        .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .colorAttachmentCount = 1,
        .pColorAttachments = &ref,
    };
    VkRenderPassCreateInfo rpinfo = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &att,
        .subpassCount = 1,
        .pSubpasses = &subpass,
    };
    VkRenderPass pass = VK_NULL_HANDLE;
    r = vkCreateRenderPass(device, &rpinfo, NULL, &pass);
    if (r != VK_SUCCESS)
        return stop("render-pass", r, 15);

    VkImageView views[MAX_IMAGES];
    VkFramebuffer fbs[MAX_IMAGES];
    for (uint32_t i = 0; i < image_count; i++) {
        VkImageViewCreateInfo vinfo = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = images[i],
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = format.format,
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
        };
        r = vkCreateImageView(device, &vinfo, NULL, &views[i]);
        if (r != VK_SUCCESS)
            return stop("view", r, 16);
        VkFramebufferCreateInfo finfo = {
            .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            .renderPass = pass,
            .attachmentCount = 1,
            .pAttachments = &views[i],
            .width = extent.width,
            .height = extent.height,
            .layers = 1,
        };
        r = vkCreateFramebuffer(device, &finfo, NULL, &fbs[i]);
        if (r != VK_SUCCESS)
            return stop("framebuffer", r, 17);
    }

    VkCommandPoolCreateInfo pinfo = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = 0,
    };
    VkCommandPool pool = VK_NULL_HANDLE;
    r = vkCreateCommandPool(device, &pinfo, NULL, &pool);
    if (r != VK_SUCCESS)
        return stop("pool", r, 18);
    VkCommandBufferAllocateInfo ainfo = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    r = vkAllocateCommandBuffers(device, &ainfo, &cmd);
    if (r != VK_SUCCESS)
        return stop("command-buffer", r, 19);

    VkFenceCreateInfo fence_info = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkFence fence = VK_NULL_HANDLE;
    r = vkCreateFence(device, &fence_info, NULL, &fence);
    if (r != VK_SUCCESS)
        return stop("fence", r, 20);

    printf("[nvk.swapchain] ready images=%u format=%d size=%ux%u frames=%u\n",
           image_count, format.format, extent.width, extent.height, FRAMES);

    uint32_t seen = 0;
    uint64_t start = now_ms();
    for (uint32_t frame = 0; frame < FRAMES; frame++) {
        uint32_t index = UINT32_MAX;
        r = vkAcquireNextImageKHR(device, swapchain, UINT64_MAX, VK_NULL_HANDLE,
                                  VK_NULL_HANDLE, &index);
        if ((r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) || index >= image_count) {
            printf("[nvk.swapchain] stopped step=acquire frame=%u result=%d index=%u\n",
                   frame, r, index);
            return 21;
        }
        seen |= 1u << index;

        /* A colour wheel, so a stuck or torn window is visible by eye. */
        float t = (float)frame / (float)FRAMES;
        VkClearValue clear = { .color = { .float32 = {
            t, 1.0f - t, (float)(frame % 60u) / 60.0f, 1.0f } } };
        VkCommandBufferBeginInfo binfo = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        vkBeginCommandBuffer(cmd, &binfo);
        VkRenderPassBeginInfo rbinfo = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = pass,
            .framebuffer = fbs[index],
            .renderArea = { { 0, 0 }, extent },
            .clearValueCount = 1,
            .pClearValues = &clear,
        };
        vkCmdBeginRenderPass(cmd, &rbinfo, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdEndRenderPass(cmd);
        r = vkEndCommandBuffer(cmd);
        if (r != VK_SUCCESS)
            return stop("record", r, 22);

        VkSubmitInfo submit = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cmd,
        };
        r = vkQueueSubmit(queue, 1, &submit, fence);
        if (r != VK_SUCCESS)
            return stop("submit", r, 23);
        r = vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_C(5000000000));
        if (r != VK_SUCCESS)
            return stop("wait", r, 24);
        vkResetFences(device, 1, &fence);

        VkPresentInfoKHR present = {
            .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
            .swapchainCount = 1,
            .pSwapchains = &swapchain,
            .pImageIndices = &index,
        };
        r = vkQueuePresentKHR(queue, &present);
        if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) {
            printf("[nvk.swapchain] stopped step=present frame=%u result=%d\n", frame, r);
            return 25;
        }
    }
    uint64_t ms = now_ms() - start;
    if (ms == 0)
        ms = 1;

    /* Every image of the chain must have come round: a chain that hands out
     * one image for ever is not a swapchain. */
    uint32_t all = (1u << image_count) - 1u;
    int rotated = seen == all;
    printf("[nvk.swapchain] frames=%u ms=%" PRIu64 " fps=%" PRIu64 " images_seen=0x%x rotated=%d\n",
           FRAMES, ms, (uint64_t)FRAMES * 1000u / ms, seen, rotated);

    vkDeviceWaitIdle(device);
    vkDestroyFence(device, fence, NULL);
    vkDestroyCommandPool(device, pool, NULL);
    for (uint32_t i = 0; i < image_count; i++) {
        vkDestroyFramebuffer(device, fbs[i], NULL);
        vkDestroyImageView(device, views[i], NULL);
    }
    vkDestroyRenderPass(device, pass, NULL);
    vkDestroySwapchainKHR(device, swapchain, NULL);
    vkDestroyDevice(device, NULL);
    vkDestroySurfaceKHR(instance, surface, NULL);
    vkDestroyInstance(instance, NULL);

    if (!rotated) {
        printf("[nvk.swapchain] stopped step=rotation\n");
        return 26;
    }
    printf("[nvk.swapchain] complete\n");
    return 0;
}
