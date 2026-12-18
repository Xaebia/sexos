// SPDX-License-Identifier: MIT
/*
 * Stage N4 live Vulkan 1.3 3D Silk Shell window demo for Mesa NVK on SexOS:
 * renders an animated spinning RGB triangle on the RTX 3070 (C797 3D engine via
 * unmodified Mesa 25.0.3 NVK + NAK SM86) and presents each frame into a real
 * Silk Shell desktop window via sexos_nvk_window_* (sex_app::Window).
 * Exit: 0 pass, 10 no GPU offered, other values name the failing step.
 */
#include "sexos_nvk_cache.h"
#include "sexos_nvk_pdx.h"
#include "sexos_nvk_platform.h"
#include "sexos_nvk_wsi.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

const struct sexos_nvk_service *sexos_nvk_service_get(void)
{
    return sexos_nvk_pdx_service();
}

static const uint32_t win_vert_spv[] = {
    0x07230203u, 0x00010000u, 0x000d000bu, 0x00000069u, 0x00000000u, 0x00020011u,
    0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
    0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0008000fu, 0x00000000u,
    0x00000004u, 0x6e69616du, 0x00000000u, 0x00000037u, 0x0000005cu, 0x00000064u,
    0x00030047u, 0x00000027u, 0x00000002u, 0x00050048u, 0x00000027u, 0x00000000u,
    0x00000023u, 0x00000000u, 0x00050048u, 0x00000027u, 0x00000001u, 0x00000023u,
    0x00000004u, 0x00040047u, 0x00000037u, 0x0000000bu, 0x0000002au, 0x00030047u,
    0x0000005au, 0x00000002u, 0x00050048u, 0x0000005au, 0x00000000u, 0x0000000bu,
    0x00000000u, 0x00050048u, 0x0000005au, 0x00000001u, 0x0000000bu, 0x00000001u,
    0x00050048u, 0x0000005au, 0x00000002u, 0x0000000bu, 0x00000003u, 0x00050048u,
    0x0000005au, 0x00000003u, 0x0000000bu, 0x00000004u, 0x00040047u, 0x00000064u,
    0x0000001eu, 0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u,
    0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u,
    0x00000006u, 0x00000002u, 0x00040015u, 0x00000008u, 0x00000020u, 0x00000000u,
    0x0004002bu, 0x00000008u, 0x00000009u, 0x00000003u, 0x0004001cu, 0x0000000au,
    0x00000007u, 0x00000009u, 0x00040020u, 0x0000000bu, 0x00000007u, 0x0000000au,
    0x0004002bu, 0x00000006u, 0x0000000du, 0x00000000u, 0x0004002bu, 0x00000006u,
    0x0000000eu, 0xbf2e147bu, 0x0005002cu, 0x00000007u, 0x0000000fu, 0x0000000du,
    0x0000000eu, 0x0004002bu, 0x00000006u, 0x00000010u, 0x3f1eb852u, 0x0004002bu,
    0x00000006u, 0x00000011u, 0x3ef5c28fu, 0x0005002cu, 0x00000007u, 0x00000012u,
    0x00000010u, 0x00000011u, 0x0004002bu, 0x00000006u, 0x00000013u, 0xbf1eb852u,
    0x0005002cu, 0x00000007u, 0x00000014u, 0x00000013u, 0x00000011u, 0x0006002cu,
    0x0000000au, 0x00000015u, 0x0000000fu, 0x00000012u, 0x00000014u, 0x00040017u,
    0x00000016u, 0x00000006u, 0x00000003u, 0x0004001cu, 0x00000017u, 0x00000016u,
    0x00000009u, 0x00040020u, 0x00000018u, 0x00000007u, 0x00000017u, 0x0004002bu,
    0x00000006u, 0x0000001au, 0x3f800000u, 0x0004002bu, 0x00000006u, 0x0000001bu,
    0x3e6147aeu, 0x0004002bu, 0x00000006u, 0x0000001cu, 0x3ed70a3du, 0x0006002cu,
    0x00000016u, 0x0000001du, 0x0000001au, 0x0000001bu, 0x0000001cu, 0x0004002bu,
    0x00000006u, 0x0000001eu, 0x3e4ccccdu, 0x0004002bu, 0x00000006u, 0x0000001fu,
    0x3f6b851fu, 0x0004002bu, 0x00000006u, 0x00000020u, 0x3f0f5c29u, 0x0006002cu,
    0x00000016u, 0x00000021u, 0x0000001eu, 0x0000001fu, 0x00000020u, 0x0004002bu,
    0x00000006u, 0x00000022u, 0x3f147ae1u, 0x0006002cu, 0x00000016u, 0x00000023u,
    0x0000001bu, 0x00000022u, 0x0000001au, 0x0006002cu, 0x00000017u, 0x00000024u,
    0x0000001du, 0x00000021u, 0x00000023u, 0x0004001eu, 0x00000027u, 0x00000006u,
    0x00000006u, 0x00040020u, 0x00000028u, 0x00000009u, 0x00000027u, 0x0004003bu,
    0x00000028u, 0x00000029u, 0x00000009u, 0x00040015u, 0x0000002au, 0x00000020u,
    0x00000001u, 0x0004002bu, 0x0000002au, 0x0000002bu, 0x00000000u, 0x00040020u,
    0x0000002cu, 0x00000009u, 0x00000006u, 0x00040020u, 0x00000034u, 0x00000007u,
    0x00000007u, 0x00040020u, 0x00000036u, 0x00000001u, 0x0000002au, 0x0004003bu,
    0x00000036u, 0x00000037u, 0x00000001u, 0x0004002bu, 0x00000008u, 0x00000041u,
    0x00000001u, 0x0004002bu, 0x0000002au, 0x00000051u, 0x00000001u, 0x00040017u,
    0x00000058u, 0x00000006u, 0x00000004u, 0x0004001cu, 0x00000059u, 0x00000006u,
    0x00000041u, 0x0006001eu, 0x0000005au, 0x00000058u, 0x00000006u, 0x00000059u,
    0x00000059u, 0x00040020u, 0x0000005bu, 0x00000003u, 0x0000005au, 0x0004003bu,
    0x0000005bu, 0x0000005cu, 0x00000003u, 0x00040020u, 0x00000061u, 0x00000003u,
    0x00000058u, 0x00040020u, 0x00000063u, 0x00000003u, 0x00000016u, 0x0004003bu,
    0x00000063u, 0x00000064u, 0x00000003u, 0x00040020u, 0x00000066u, 0x00000007u,
    0x00000016u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u,
    0x000200f8u, 0x00000005u, 0x0004003bu, 0x0000000bu, 0x0000000cu, 0x00000007u,
    0x0004003bu, 0x00000018u, 0x00000019u, 0x00000007u, 0x0003003eu, 0x0000000cu,
    0x00000015u, 0x0003003eu, 0x00000019u, 0x00000024u, 0x00050041u, 0x0000002cu,
    0x0000002du, 0x00000029u, 0x0000002bu, 0x0004003du, 0x00000006u, 0x0000002eu,
    0x0000002du, 0x0006000cu, 0x00000006u, 0x0000002fu, 0x00000001u, 0x0000000eu,
    0x0000002eu, 0x0006000cu, 0x00000006u, 0x00000033u, 0x00000001u, 0x0000000du,
    0x0000002eu, 0x0004003du, 0x0000002au, 0x00000038u, 0x00000037u, 0x00050041u,
    0x00000034u, 0x00000039u, 0x0000000cu, 0x00000038u, 0x0004003du, 0x00000007u,
    0x0000003au, 0x00000039u, 0x00050051u, 0x00000006u, 0x0000003eu, 0x0000003au,
    0x00000000u, 0x00050085u, 0x00000006u, 0x00000040u, 0x0000003eu, 0x0000002fu,
    0x00050051u, 0x00000006u, 0x00000043u, 0x0000003au, 0x00000001u, 0x00050085u,
    0x00000006u, 0x00000045u, 0x00000043u, 0x00000033u, 0x00050083u, 0x00000006u,
    0x00000046u, 0x00000040u, 0x00000045u, 0x00050085u, 0x00000006u, 0x0000004au,
    0x0000003eu, 0x00000033u, 0x00050085u, 0x00000006u, 0x0000004eu, 0x00000043u,
    0x0000002fu, 0x00050081u, 0x00000006u, 0x0000004fu, 0x0000004au, 0x0000004eu,
    0x00050041u, 0x0000002cu, 0x00000052u, 0x00000029u, 0x00000051u, 0x0004003du,
    0x00000006u, 0x00000053u, 0x00000052u, 0x00050088u, 0x00000006u, 0x00000056u,
    0x00000046u, 0x00000053u, 0x00070050u, 0x00000058u, 0x00000060u, 0x00000056u,
    0x0000004fu, 0x0000000du, 0x0000001au, 0x00050041u, 0x00000061u, 0x00000062u,
    0x0000005cu, 0x0000002bu, 0x0003003eu, 0x00000062u, 0x00000060u, 0x00050041u,
    0x00000066u, 0x00000067u, 0x00000019u, 0x00000038u, 0x0004003du, 0x00000016u,
    0x00000068u, 0x00000067u, 0x0003003eu, 0x00000064u, 0x00000068u, 0x000100fdu,
    0x00010038u,
};

static const uint32_t win_frag_spv[] = {
    0x07230203u, 0x00010000u, 0x000d000bu, 0x00000013u, 0x00000000u, 0x00020011u,
    0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
    0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0007000fu, 0x00000004u,
    0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x0000000cu, 0x00030010u,
    0x00000004u, 0x00000007u, 0x00040047u, 0x00000009u, 0x0000001eu, 0x00000000u,
    0x00040047u, 0x0000000cu, 0x0000001eu, 0x00000000u, 0x00020013u, 0x00000002u,
    0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u,
    0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u, 0x00000008u,
    0x00000003u, 0x00000007u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000003u,
    0x00040017u, 0x0000000au, 0x00000006u, 0x00000003u, 0x00040020u, 0x0000000bu,
    0x00000001u, 0x0000000au, 0x0004003bu, 0x0000000bu, 0x0000000cu, 0x00000001u,
    0x0004002bu, 0x00000006u, 0x0000000eu, 0x3f800000u, 0x00050036u, 0x00000002u,
    0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003du,
    0x0000000au, 0x0000000du, 0x0000000cu, 0x00050051u, 0x00000006u, 0x0000000fu,
    0x0000000du, 0x00000000u, 0x00050051u, 0x00000006u, 0x00000010u, 0x0000000du,
    0x00000001u, 0x00050051u, 0x00000006u, 0x00000011u, 0x0000000du, 0x00000002u,
    0x00070050u, 0x00000007u, 0x00000012u, 0x0000000fu, 0x00000010u, 0x00000011u,
    0x0000000eu, 0x0003003eu, 0x00000009u, 0x00000012u, 0x000100fdu, 0x00010038u,
};

static uint32_t find_memory_type(const VkPhysicalDeviceMemoryProperties *mem,
                                 uint32_t type_bits, VkMemoryPropertyFlags want)
{
    for (uint32_t i = 0; i < mem->memoryTypeCount; i++) {
        if ((type_bits & (1u << i)) &&
            (mem->memoryTypes[i].propertyFlags & want) == want)
            return i;
    }
    return UINT32_MAX;
}

int main(void)
{
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "nvk-window-triangle",
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo iinfo = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance instance = VK_NULL_HANDLE;
    VkResult r = vkCreateInstance(&iinfo, NULL, &instance);
    if (r != VK_SUCCESS) {
        printf("[nvk.window] stopped step=instance result=%d\n", r);
        return 1;
    }

    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    uint32_t count = 1;
    r = vkEnumeratePhysicalDevices(instance, &count, &gpu);
    if (r != VK_SUCCESS && r != VK_INCOMPLETE) {
        printf("[nvk.window] stopped step=enumerate result=%d\n", r);
        vkDestroyInstance(instance, NULL);
        return 2;
    }
    if (count == 0) {
        printf("[nvk.window] no GPU offered to this program\n");
        vkDestroyInstance(instance, NULL);
        return 10;
    }

    VkPhysicalDeviceProperties gpu_props;
    vkGetPhysicalDeviceProperties(gpu, &gpu_props);
    struct sexos_nvk_cache_identity cache_id = {
        .vendor_id = gpu_props.vendorID,
        .device_id = gpu_props.deviceID,
    };
    memcpy(cache_id.pipeline_cache_uuid, gpu_props.pipelineCacheUUID, SEXOS_NVK_CACHE_UUID_SIZE);

    VkPhysicalDeviceMemoryProperties mem_props;
    vkGetPhysicalDeviceMemoryProperties(gpu, &mem_props);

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
    };
    VkDevice device = VK_NULL_HANDLE;
    r = vkCreateDevice(gpu, &dinfo, NULL, &device);
    if (r != VK_SUCCESS) {
        printf("[nvk.window] stopped step=device result=%d\n", r);
        vkDestroyInstance(instance, NULL);
        return 3;
    }

    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, 0, 0, &queue);

    struct sexos_wsi_surface wsi_surface;
    if (sexos_nvk_wsi_open_surface("NVK Vulkan 3D", NULL, &wsi_surface) != SEXOS_SWAPCHAIN_OK) {
        printf("[nvk.window] stopped step=wsi_open_surface\n");
        vkDestroyDevice(device, NULL);
        vkDestroyInstance(instance, NULL);
        return 4;
    }
    if (wsi_surface.width > 640u) wsi_surface.width = 640u;
    if (wsi_surface.height > 400u) wsi_surface.height = 400u;
    uint32_t W = wsi_surface.width, H = wsi_surface.height;

    struct sexos_wsi_swapchain wsi_sc;
    if (sexos_nvk_wsi_create_swapchain(
            &wsi_surface,
            SEXOS_PRESENT_MODE_MAILBOX,
            SEXOS_SWAPCHAIN_FORMAT_XRGB8888,
            2u,
            &wsi_sc) != SEXOS_SWAPCHAIN_OK) {
        printf("[nvk.window] stopped step=wsi_create_swapchain\n");
        sexos_nvk_wsi_close_surface(&wsi_surface);
        vkDestroyDevice(device, NULL);
        vkDestroyInstance(instance, NULL);
        return 4;
    }

    VkImageCreateInfo img_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_B8G8R8A8_UNORM,
        .extent = { W, H, 1 },
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VkImage image = VK_NULL_HANDLE;
    if (vkCreateImage(device, &img_info, NULL, &image) != VK_SUCCESS)
        return 5;

    VkMemoryRequirements img_req;
    vkGetImageMemoryRequirements(device, image, &img_req);
    uint32_t img_mt = find_memory_type(&mem_props, img_req.memoryTypeBits, 0);
    VkMemoryAllocateInfo img_alloc = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = img_req.size,
        .memoryTypeIndex = img_mt,
    };
    VkDeviceMemory img_mem = VK_NULL_HANDLE;
    if (vkAllocateMemory(device, &img_alloc, NULL, &img_mem) != VK_SUCCESS ||
        vkBindImageMemory(device, image, img_mem, 0) != VK_SUCCESS)
        return 6;

    VkImageViewCreateInfo iv_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = VK_FORMAT_B8G8R8A8_UNORM,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
    };
    VkImageView view = VK_NULL_HANDLE;
    if (vkCreateImageView(device, &iv_info, NULL, &view) != VK_SUCCESS)
        return 7;

    VkBufferCreateInfo buf_info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = (VkDeviceSize)W * H * 4u,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer staging = VK_NULL_HANDLE;
    if (vkCreateBuffer(device, &buf_info, NULL, &staging) != VK_SUCCESS)
        return 8;

    VkMemoryRequirements buf_req;
    vkGetBufferMemoryRequirements(device, staging, &buf_req);
    uint32_t buf_mt = find_memory_type(
        &mem_props, buf_req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkMemoryAllocateInfo buf_alloc = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = buf_req.size,
        .memoryTypeIndex = buf_mt,
    };
    VkDeviceMemory buf_mem = VK_NULL_HANDLE;
    void *mapped = NULL;
    if (vkAllocateMemory(device, &buf_alloc, NULL, &buf_mem) != VK_SUCCESS ||
        vkBindBufferMemory(device, staging, buf_mem, 0) != VK_SUCCESS ||
        vkMapMemory(device, buf_mem, 0, buf_req.size, 0, &mapped) != VK_SUCCESS)
        return 9;

    VkAttachmentDescription color_att = {
        .format = VK_FORMAT_B8G8R8A8_UNORM,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
        .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
    };
    VkAttachmentReference color_ref = { .attachment = 0, .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
    VkSubpassDescription subpass = {
        .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .colorAttachmentCount = 1,
        .pColorAttachments = &color_ref,
    };
    VkRenderPassCreateInfo rp_info = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &color_att,
        .subpassCount = 1,
        .pSubpasses = &subpass,
    };
    VkRenderPass rp = VK_NULL_HANDLE;
    if (vkCreateRenderPass(device, &rp_info, NULL, &rp) != VK_SUCCESS)
        return 11;

    VkFramebufferCreateInfo fb_info = {
        .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        .renderPass = rp,
        .attachmentCount = 1,
        .pAttachments = &view,
        .width = W,
        .height = H,
        .layers = 1,
    };
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (vkCreateFramebuffer(device, &fb_info, NULL, &fb) != VK_SUCCESS)
        return 12;

    VkShaderModuleCreateInfo vs_info = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof(win_vert_spv),
        .pCode = win_vert_spv,
    };
    VkShaderModuleCreateInfo fs_info = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof(win_frag_spv),
        .pCode = win_frag_spv,
    };
    VkShaderModule vs = VK_NULL_HANDLE, fs = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device, &vs_info, NULL, &vs) != VK_SUCCESS ||
        vkCreateShaderModule(device, &fs_info, NULL, &fs) != VK_SUCCESS)
        return 13;

    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
        .offset = 0,
        .size = 8,
    };
    VkPipelineLayoutCreateInfo pl_info = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr,
    };
    VkPipelineLayout pl = VK_NULL_HANDLE;
    if (vkCreatePipelineLayout(device, &pl_info, NULL, &pl) != VK_SUCCESS)
        return 14;

    VkPipelineShaderStageCreateInfo stages[2] = {
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = vs,
            .pName = "main",
        },
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
            .module = fs,
            .pName = "main",
        },
    };
    VkPipelineVertexInputStateCreateInfo vi = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
    VkPipelineInputAssemblyStateCreateInfo ia = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };
    VkViewport vp = { 0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f };
    VkRect2D sc = { {0, 0}, {W, H} };
    VkPipelineViewportStateCreateInfo vps = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .pViewports = &vp,
        .scissorCount = 1,
        .pScissors = &sc,
    };
    VkPipelineRasterizationStateCreateInfo rast = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .lineWidth = 1.0f,
    };
    VkPipelineMultisampleStateCreateInfo ms = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    VkPipelineColorBlendAttachmentState cba = {
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
    };
    VkPipelineColorBlendStateCreateInfo cb = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &cba,
    };
    VkGraphicsPipelineCreateInfo gp_info = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2,
        .pStages = stages,
        .pVertexInputState = &vi,
        .pInputAssemblyState = &ia,
        .pViewportState = &vps,
        .pRasterizationState = &rast,
        .pMultisampleState = &ms,
        .pColorBlendState = &cb,
        .layout = pl,
        .renderPass = rp,
        .subpass = 0,
    };
    void *cache_blob = NULL;
    size_t cache_blob_size = 0;
    const bool cache_hit = sexos_nvk_cache_load(
        SEXOS_NVK_CACHE_DEFAULT_PATH, &cache_id, &cache_blob, &cache_blob_size);
    VkPipelineCacheCreateInfo pc_info = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
        .initialDataSize = cache_blob_size,
        .pInitialData = cache_blob,
    };
    VkPipelineCache pipeline_cache = VK_NULL_HANDLE;
    if (vkCreatePipelineCache(device, &pc_info, NULL, &pipeline_cache) != VK_SUCCESS)
        pipeline_cache = VK_NULL_HANDLE;
    free(cache_blob);

    const uint64_t compile_t0 = sexos_nvk_platform_now_ms();
    VkPipeline pipeline = VK_NULL_HANDLE;
    if (vkCreateGraphicsPipelines(device, pipeline_cache, 1, &gp_info, NULL, &pipeline) != VK_SUCCESS)
        return 15;
    const uint64_t compile_ms = sexos_nvk_platform_now_ms() - compile_t0;

    size_t saved_bytes = 0;
    if (pipeline_cache != VK_NULL_HANDLE) {
        size_t out_size = 0;
        if (vkGetPipelineCacheData(device, pipeline_cache, &out_size, NULL) == VK_SUCCESS &&
            out_size > 0 && (!cache_hit || out_size != cache_blob_size)) {
            void *out_buf = malloc(out_size);
            if (out_buf) {
                if (vkGetPipelineCacheData(device, pipeline_cache, &out_size, out_buf) == VK_SUCCESS &&
                    sexos_nvk_cache_save(SEXOS_NVK_CACHE_DEFAULT_PATH, &cache_id, out_buf, out_size)) {
                    saved_bytes = out_size;
                }
                free(out_buf);
            }
        }
    }
    printf("[nvk.window] pipeline_cache=%s loaded=%zu saved=%zu compile_ms=%" PRIu64 "\n",
           cache_hit ? "hit" : "miss", cache_blob_size, saved_bytes, compile_ms);

    VkCommandPoolCreateInfo cp_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = 0,
    };
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer cmds[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    VkFence fences[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    if (vkCreateCommandPool(device, &cp_info, NULL, &cmd_pool) != VK_SUCCESS)
        return 16;
    VkCommandBufferAllocateInfo cb_alloc = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 2,
    };
    if (vkAllocateCommandBuffers(device, &cb_alloc, cmds) != VK_SUCCESS)
        return 17;
    VkFenceCreateInfo fence_info = {
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        .flags = VK_FENCE_CREATE_SIGNALED_BIT,
    };
    if (vkCreateFence(device, &fence_info, NULL, &fences[0]) != VK_SUCCESS ||
        vkCreateFence(device, &fence_info, NULL, &fences[1]) != VK_SUCCESS)
        return 18;

    const uint32_t total_frames = 360u;
    uint32_t rendered = 0u;
    uint32_t last_center = 0u;
    const uint64_t t0 = sexos_nvk_platform_now_ms();
    const float aspect = (float)W / (float)H;

    for (uint32_t f = 0; f < total_frames; f++) {
        const uint32_t slot = f & 1u;
        VkCommandBuffer cmd = cmds[slot];
        VkFence fence = fences[slot];
        if (vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS ||
            vkResetFences(device, 1, &fence) != VK_SUCCESS) {
            printf("[nvk.window] stopped step=fence f=%u\n", f);
            break;
        }
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo begin = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        vkBeginCommandBuffer(cmd, &begin);

        VkClearValue clear = { .color = { .float32 = { 0.06f, 0.07f, 0.11f, 1.0f } } };
        VkRenderPassBeginInfo rpb = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = rp,
            .framebuffer = fb,
            .renderArea = { {0, 0}, {W, H} },
            .clearValueCount = 1,
            .pClearValues = &clear,
        };
        vkCmdBeginRenderPass(cmd, &rpb, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        float pc[2] = { (float)f * 0.04f, aspect };
        vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, 8, pc);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRenderPass(cmd);

        VkBufferImageCopy region = {
            .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .imageExtent = { W, H, 1 },
        };
        vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging, 1, &region);
        vkEndCommandBuffer(cmd);

        VkSubmitInfo submit = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cmd,
        };
        if (vkQueueSubmit(queue, 1, &submit, fence) != VK_SUCCESS) {
            printf("[nvk.window] stopped step=submit f=%u\n", f);
            break;
        }

        const uint32_t *px = (const uint32_t *)mapped;
        last_center = px[(H / 2u) * W + (W / 2u)];

        uint8_t img_idx = 0u;
        uint32_t *dst_px = NULL;
        uint32_t dst_stride = 0u;
        if (sexos_nvk_wsi_acquire(&wsi_sc, &img_idx, &dst_px, &dst_stride) == SEXOS_SWAPCHAIN_OK &&
            dst_px != NULL) {
            const uint32_t dst_pitch_px = dst_stride / 4u;
            for (uint32_t y = 0u; y < H; y++) {
                memcpy(dst_px + (size_t)y * dst_pitch_px, px + (size_t)y * W, (size_t)W * 4u);
            }
            struct sexos_present_token tok;
            if (sexos_nvk_wsi_present(&wsi_sc, img_idx, SEXOS_PRESENT_FLAG_DIRECT_SCANOUT, &tok) !=
                SEXOS_SWAPCHAIN_OK) {
                printf("[nvk.window] stopped step=wsi_present f=%u\n", f);
                break;
            }
        }
        rendered++;
        if (!sexos_nvk_wsi_poll_events(&wsi_surface))
            break;
    }
    vkQueueWaitIdle(queue);
    {
        const uint32_t *px = (const uint32_t *)mapped;
        last_center = px[(H / 2u) * W + (W / 2u)];
    }

    const uint64_t elapsed_ms = sexos_nvk_platform_now_ms() - t0;
    const uint64_t fps = elapsed_ms ? ((uint64_t)rendered * 1000u) / elapsed_ms : 0u;
    const uint64_t retired = sexos_nvk_wsi_query_timeline(&wsi_sc);
    printf("[nvk.window] frames=%u size=%ux%u ms=%" PRIu64 " fps=%" PRIu64 " retired=%" PRIu64 " center=0x%08" PRIx32 "\n",
           rendered, W, H, elapsed_ms, fps, retired, last_center);

    sexos_nvk_wsi_destroy_swapchain(&wsi_sc);
    sexos_nvk_wsi_close_surface(&wsi_surface);
    vkDestroyFence(device, fences[1], NULL);
    vkDestroyFence(device, fences[0], NULL);
    vkUnmapMemory(device, buf_mem);
    vkDestroyCommandPool(device, cmd_pool, NULL);
    vkDestroyPipeline(device, pipeline, NULL);
    if (pipeline_cache != VK_NULL_HANDLE)
        vkDestroyPipelineCache(device, pipeline_cache, NULL);
    vkDestroyPipelineLayout(device, pl, NULL);
    vkDestroyShaderModule(device, fs, NULL);
    vkDestroyShaderModule(device, vs, NULL);
    vkDestroyFramebuffer(device, fb, NULL);
    vkDestroyRenderPass(device, rp, NULL);
    vkDestroyBuffer(device, staging, NULL);
    vkFreeMemory(device, buf_mem, NULL);
    vkDestroyImageView(device, view, NULL);
    vkDestroyImage(device, image, NULL);
    vkFreeMemory(device, img_mem, NULL);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);

    if (rendered == 0 || last_center == 0xff0f121cu) {
        printf("[nvk.window] stopped step=verify rendered=%u center=0x%08" PRIx32 "\n", rendered, last_center);
        return 21;
    }
    printf("[nvk.window] complete\n");
    return 0;
}
