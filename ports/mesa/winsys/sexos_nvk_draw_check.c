// SPDX-License-Identifier: MIT
/*
 * Stage N3 end-to-end Vulkan 1.3 3D graphics pipeline check for Mesa NVK on SexOS:
 * public Vulkan API -> unmodified Mesa 25.0.3 NVK + NAK SM86 compiler ->
 * SexOS nvkmd winsys -> PDX v3 GPU service (PD 53) -> RTX 3070 C797 3D engine.
 *
 * Clears a 64x64 B8G8R8A8_UNORM render target to 0xff112233, draws a centered
 * triangle with flat fragment color 0xff2288ff, copies the image to a host-visible
 * staging buffer, and verifies both corner (0,0) and center (32,32) pixels.
 * Exit: 0 pass, 10 no GPU offered, other values name the failing step.
 */
#include "sexos_nvk_pdx.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>
#include <vulkan/vulkan.h>

const struct sexos_nvk_service *sexos_nvk_service_get(void)
{
    return sexos_nvk_pdx_service();
}

static const uint32_t draw_vert_spv[] = {
    0x07230203u, 0x00010000u, 0x000d000bu, 0x00000028u, 0x00000000u, 0x00020011u,
    0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
    0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0007000fu, 0x00000000u,
    0x00000004u, 0x6e69616du, 0x00000000u, 0x00000019u, 0x0000001du, 0x00030047u,
    0x00000017u, 0x00000002u, 0x00050048u, 0x00000017u, 0x00000000u, 0x0000000bu,
    0x00000000u, 0x00050048u, 0x00000017u, 0x00000001u, 0x0000000bu, 0x00000001u,
    0x00050048u, 0x00000017u, 0x00000002u, 0x0000000bu, 0x00000003u, 0x00050048u,
    0x00000017u, 0x00000003u, 0x0000000bu, 0x00000004u, 0x00040047u, 0x0000001du,
    0x0000000bu, 0x0000002au, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u,
    0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u,
    0x00000006u, 0x00000002u, 0x00040015u, 0x00000008u, 0x00000020u, 0x00000000u,
    0x0004002bu, 0x00000008u, 0x00000009u, 0x00000003u, 0x0004001cu, 0x0000000au,
    0x00000007u, 0x00000009u, 0x00040020u, 0x0000000bu, 0x00000007u, 0x0000000au,
    0x0004002bu, 0x00000006u, 0x0000000du, 0xbf19999au, 0x0005002cu, 0x00000007u,
    0x0000000eu, 0x0000000du, 0x0000000du, 0x0004002bu, 0x00000006u, 0x0000000fu,
    0x3f19999au, 0x0005002cu, 0x00000007u, 0x00000010u, 0x0000000fu, 0x0000000du,
    0x0004002bu, 0x00000006u, 0x00000011u, 0x00000000u, 0x0005002cu, 0x00000007u,
    0x00000012u, 0x00000011u, 0x0000000fu, 0x0006002cu, 0x0000000au, 0x00000013u,
    0x0000000eu, 0x00000010u, 0x00000012u, 0x00040017u, 0x00000014u, 0x00000006u,
    0x00000004u, 0x0004002bu, 0x00000008u, 0x00000015u, 0x00000001u, 0x0004001cu,
    0x00000016u, 0x00000006u, 0x00000015u, 0x0006001eu, 0x00000017u, 0x00000014u,
    0x00000006u, 0x00000016u, 0x00000016u, 0x00040020u, 0x00000018u, 0x00000003u,
    0x00000017u, 0x0004003bu, 0x00000018u, 0x00000019u, 0x00000003u, 0x00040015u,
    0x0000001au, 0x00000020u, 0x00000001u, 0x0004002bu, 0x0000001au, 0x0000001bu,
    0x00000000u, 0x00040020u, 0x0000001cu, 0x00000001u, 0x0000001au, 0x0004003bu,
    0x0000001cu, 0x0000001du, 0x00000001u, 0x00040020u, 0x0000001fu, 0x00000007u,
    0x00000007u, 0x0004002bu, 0x00000006u, 0x00000022u, 0x3f800000u, 0x00040020u,
    0x00000026u, 0x00000003u, 0x00000014u, 0x00050036u, 0x00000002u, 0x00000004u,
    0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003bu, 0x0000000bu,
    0x0000000cu, 0x00000007u, 0x0003003eu, 0x0000000cu, 0x00000013u, 0x0004003du,
    0x0000001au, 0x0000001eu, 0x0000001du, 0x00050041u, 0x0000001fu, 0x00000020u,
    0x0000000cu, 0x0000001eu, 0x0004003du, 0x00000007u, 0x00000021u, 0x00000020u,
    0x00050051u, 0x00000006u, 0x00000023u, 0x00000021u, 0x00000000u, 0x00050051u,
    0x00000006u, 0x00000024u, 0x00000021u, 0x00000001u, 0x00070050u, 0x00000014u,
    0x00000025u, 0x00000023u, 0x00000024u, 0x00000011u, 0x00000022u, 0x00050041u,
    0x00000026u, 0x00000027u, 0x00000019u, 0x0000001bu, 0x0003003eu, 0x00000027u,
    0x00000025u, 0x000100fdu, 0x00010038u,
};

static const uint32_t draw_frag_spv[] = {
    0x07230203u, 0x00010000u, 0x000d000bu, 0x0000000eu, 0x00000000u, 0x00020011u,
    0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
    0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0006000fu, 0x00000004u,
    0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x00030010u, 0x00000004u,
    0x00000007u, 0x00040047u, 0x00000009u, 0x0000001eu, 0x00000000u, 0x00020013u,
    0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u,
    0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u,
    0x00000008u, 0x00000003u, 0x00000007u, 0x0004003bu, 0x00000008u, 0x00000009u,
    0x00000003u, 0x0004002bu, 0x00000006u, 0x0000000au, 0x3e088889u, 0x0004002bu,
    0x00000006u, 0x0000000bu, 0x3f088889u, 0x0004002bu, 0x00000006u, 0x0000000cu,
    0x3f800000u, 0x0007002cu, 0x00000007u, 0x0000000du, 0x0000000au, 0x0000000bu,
    0x0000000cu, 0x0000000cu, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u,
    0x00000003u, 0x000200f8u, 0x00000005u, 0x0003003eu, 0x00000009u, 0x0000000du,
    0x000100fdu, 0x00010038u,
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

static int channel_close(uint32_t a, uint32_t b)
{
    for (int shift = 0; shift < 32; shift += 8) {
        int ca = (int)((a >> shift) & 0xffu);
        int cb = (int)((b >> shift) & 0xffu);
        int d = ca - cb;
        if (d < -1 || d > 1)
            return 0;
    }
    return 1;
}

int main(void)
{
    const uint32_t W = 64u, H = 64u;
    const uint32_t expected_corner = 0xff112233u;
    const uint32_t expected_center = 0xff2288ffu;

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "nvk-draw-check",
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo iinfo = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance instance = VK_NULL_HANDLE;
    VkResult r = vkCreateInstance(&iinfo, NULL, &instance);
    if (r != VK_SUCCESS) {
        printf("[nvk.draw] stopped step=instance result=%d\n", r);
        return 1;
    }

    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    uint32_t count = 1;
    r = vkEnumeratePhysicalDevices(instance, &count, &gpu);
    if (r != VK_SUCCESS && r != VK_INCOMPLETE) {
        printf("[nvk.draw] stopped step=enumerate result=%d\n", r);
        vkDestroyInstance(instance, NULL);
        return 2;
    }
    if (count == 0) {
        printf("[nvk.draw] no GPU offered to this program\n");
        vkDestroyInstance(instance, NULL);
        return 10;
    }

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
        printf("[nvk.draw] stopped step=device result=%d\n", r);
        vkDestroyInstance(instance, NULL);
        return 3;
    }

    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, 0, 0, &queue);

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
    r = vkCreateImage(device, &img_info, NULL, &image);
    if (r != VK_SUCCESS) {
        printf("[nvk.draw] stopped step=image result=%d\n", r);
        return 4;
    }

    VkMemoryRequirements img_req;
    vkGetImageMemoryRequirements(device, image, &img_req);
    uint32_t img_mt = find_memory_type(&mem_props, img_req.memoryTypeBits, 0);
    VkMemoryAllocateInfo img_alloc = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = img_req.size,
        .memoryTypeIndex = img_mt,
    };
    VkDeviceMemory img_mem = VK_NULL_HANDLE;
    r = vkAllocateMemory(device, &img_alloc, NULL, &img_mem);
    if (r != VK_SUCCESS || vkBindImageMemory(device, image, img_mem, 0) != VK_SUCCESS) {
        printf("[nvk.draw] stopped step=img_mem result=%d\n", r);
        return 5;
    }

    VkImageViewCreateInfo iv_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = VK_FORMAT_B8G8R8A8_UNORM,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
    };
    VkImageView view = VK_NULL_HANDLE;
    r = vkCreateImageView(device, &iv_info, NULL, &view);
    if (r != VK_SUCCESS) {
        printf("[nvk.draw] stopped step=view result=%d\n", r);
        return 6;
    }

    VkBufferCreateInfo buf_info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = (VkDeviceSize)W * H * 4u,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer staging = VK_NULL_HANDLE;
    r = vkCreateBuffer(device, &buf_info, NULL, &staging);
    if (r != VK_SUCCESS) {
        printf("[nvk.draw] stopped step=buffer result=%d\n", r);
        return 7;
    }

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
    r = vkAllocateMemory(device, &buf_alloc, NULL, &buf_mem);
    if (r != VK_SUCCESS || vkBindBufferMemory(device, staging, buf_mem, 0) != VK_SUCCESS) {
        printf("[nvk.draw] stopped step=buf_mem result=%d\n", r);
        return 8;
    }

    void *mapped = NULL;
    r = vkMapMemory(device, buf_mem, 0, buf_req.size, 0, &mapped);
    if (r != VK_SUCCESS) {
        printf("[nvk.draw] stopped step=map result=%d\n", r);
        return 9;
    }
    memset(mapped, 0xaa, (size_t)W * H * 4u);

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
    r = vkCreateRenderPass(device, &rp_info, NULL, &rp);
    if (r != VK_SUCCESS) {
        printf("[nvk.draw] stopped step=renderpass result=%d\n", r);
        return 11;
    }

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
    r = vkCreateFramebuffer(device, &fb_info, NULL, &fb);
    if (r != VK_SUCCESS) {
        printf("[nvk.draw] stopped step=framebuffer result=%d\n", r);
        return 12;
    }

    VkShaderModuleCreateInfo vs_info = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof(draw_vert_spv),
        .pCode = draw_vert_spv,
    };
    VkShaderModuleCreateInfo fs_info = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof(draw_frag_spv),
        .pCode = draw_frag_spv,
    };
    VkShaderModule vs = VK_NULL_HANDLE, fs = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device, &vs_info, NULL, &vs) != VK_SUCCESS ||
        vkCreateShaderModule(device, &fs_info, NULL, &fs) != VK_SUCCESS) {
        printf("[nvk.draw] stopped step=shader\n");
        return 13;
    }

    VkPipelineLayoutCreateInfo pl_info = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    VkPipelineLayout pl = VK_NULL_HANDLE;
    r = vkCreatePipelineLayout(device, &pl_info, NULL, &pl);
    if (r != VK_SUCCESS) {
        printf("[nvk.draw] stopped step=pipeline_layout result=%d\n", r);
        return 14;
    }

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
    VkPipeline pipeline = VK_NULL_HANDLE;
    r = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gp_info, NULL, &pipeline);
    if (r != VK_SUCCESS) {
        printf("[nvk.draw] stopped step=pipeline result=%d\n", r);
        return 15;
    }

    VkCommandPoolCreateInfo cp_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = 0,
    };
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    r = vkCreateCommandPool(device, &cp_info, NULL, &cmd_pool);
    if (r != VK_SUCCESS) {
        printf("[nvk.draw] stopped step=cmd_pool result=%d\n", r);
        return 16;
    }

    VkCommandBufferAllocateInfo cb_alloc = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    r = vkAllocateCommandBuffers(device, &cb_alloc, &cmd);
    if (r != VK_SUCCESS) {
        printf("[nvk.draw] stopped step=cmd_alloc result=%d\n", r);
        return 17;
    }

    VkCommandBufferBeginInfo begin = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    vkBeginCommandBuffer(cmd, &begin);

    VkClearValue clear = { .color = { .float32 = { 17.0f/255.0f, 34.0f/255.0f, 51.0f/255.0f, 1.0f } } };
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
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRenderPass(cmd);

    VkBufferImageCopy region = {
        .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .imageExtent = { W, H, 1 },
    };
    vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging, 1, &region);

    r = vkEndCommandBuffer(cmd);
    if (r != VK_SUCCESS) {
        printf("[nvk.draw] stopped step=end result=%d\n", r);
        return 18;
    }

    VkSubmitInfo submit = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmd,
    };
    r = vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE);
    if (r != VK_SUCCESS) {
        printf("[nvk.draw] stopped step=submit result=%d\n", r);
        return 19;
    }
    r = vkQueueWaitIdle(queue);
    if (r != VK_SUCCESS) {
        printf("[nvk.draw] stopped step=wait_idle result=%d\n", r);
        return 20;
    }

    const uint32_t *px = (const uint32_t *)mapped;
    uint32_t corner = px[0];
    uint32_t center = px[(H / 2u) * W + (W / 2u)];
    printf("[nvk.draw] corner=0x%08" PRIx32 " center=0x%08" PRIx32
           " expected_corner=0x%08" PRIx32 " expected_center=0x%08" PRIx32 "\n",
           corner, center, expected_corner, expected_center);

    vkUnmapMemory(device, buf_mem);
    vkDestroyCommandPool(device, cmd_pool, NULL);
    vkDestroyPipeline(device, pipeline, NULL);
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

    if (!channel_close(corner, expected_corner) || !channel_close(center, expected_center)) {
        printf("[nvk.draw] stopped step=verify mismatch\n");
        return 21;
    }
    printf("[nvk.draw] complete\n");
    return 0;
}
