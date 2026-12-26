// SPDX-License-Identifier: MIT
/*
 * Stage N2 end-to-end Vulkan 1.3 compute check for Mesa NVK on SexOS:
 * public Vulkan API -> unmodified Mesa 26.3.3 NVK + NAK SM86 compiler ->
 * SexOS nvkmd winsys -> PDX v3 GPU service (PD 53) -> RTX 3070 Laptop.
 *
 * Compiles an embedded GLSL-450/SPIR-V 1.0 compute shader
 * (`buf.output_val = buf.input_val + 1u`) on device, dispatches (1, 1, 1),
 * waits for completion and verifies `output_val == input_val + 1`.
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

/* Compiled with: glslc -O -fshader-stage=compute
 *   #version 450
 *   layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
 *   layout(set = 0, binding = 0, std430) buffer Data { uint input_val; uint output_val; } buf;
 *   void main() { buf.output_val = buf.input_val + 1u; }
 */
static const uint32_t add_one_spv[] = {
   0x07230203u, 0x00010000u, 0x000d000bu, 0x00000015u, 0x00000000u, 0x00020011u,
   0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
   0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0005000fu, 0x00000005u,
   0x00000004u, 0x6e69616du, 0x00000000u, 0x00060010u, 0x00000004u, 0x00000011u,
   0x00000001u, 0x00000001u, 0x00000001u, 0x00030047u, 0x00000007u, 0x00000003u,
   0x00050048u, 0x00000007u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00050048u,
   0x00000007u, 0x00000001u, 0x00000023u, 0x00000004u, 0x00040047u, 0x00000009u,
   0x00000021u, 0x00000000u, 0x00040047u, 0x00000009u, 0x00000022u, 0x00000000u,
   0x00040047u, 0x00000014u, 0x0000000bu, 0x00000019u, 0x00020013u, 0x00000002u,
   0x00030021u, 0x00000003u, 0x00000002u, 0x00040015u, 0x00000006u, 0x00000020u,
   0x00000000u, 0x0004001eu, 0x00000007u, 0x00000006u, 0x00000006u, 0x00040020u,
   0x00000008u, 0x00000002u, 0x00000007u, 0x0004003bu, 0x00000008u, 0x00000009u,
   0x00000002u, 0x00040015u, 0x0000000au, 0x00000020u, 0x00000001u, 0x0004002bu,
   0x0000000au, 0x0000000bu, 0x00000001u, 0x0004002bu, 0x0000000au, 0x0000000cu,
   0x00000000u, 0x00040020u, 0x0000000du, 0x00000002u, 0x00000006u, 0x0004002bu,
   0x00000006u, 0x00000010u, 0x00000001u, 0x00040017u, 0x00000013u, 0x00000006u,
   0x00000003u, 0x0006002cu, 0x00000013u, 0x00000014u, 0x00000010u, 0x00000010u,
   0x00000010u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u,
   0x000200f8u, 0x00000005u, 0x00050041u, 0x0000000du, 0x0000000eu, 0x00000009u,
   0x0000000cu, 0x0004003du, 0x00000006u, 0x0000000fu, 0x0000000eu, 0x00050080u,
   0x00000006u, 0x00000011u, 0x0000000fu, 0x00000010u, 0x00050041u, 0x0000000du,
   0x00000012u, 0x00000009u, 0x0000000bu, 0x0003003eu, 0x00000012u, 0x00000011u,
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

int main(void)
{
    const uint32_t input_word = 0x5ec00000u;
    const uint32_t expected_word = input_word + 1u;

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "nvk-compute-check",
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo iinfo = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance instance = VK_NULL_HANDLE;
    VkResult r = vkCreateInstance(&iinfo, NULL, &instance);
    if (r != VK_SUCCESS) {
        printf("[nvk.compute] stopped step=instance result=%d\n", r);
        return 1;
    }

    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    uint32_t count = 1;
    r = vkEnumeratePhysicalDevices(instance, &count, &gpu);
    if (r != VK_SUCCESS && r != VK_INCOMPLETE) {
        printf("[nvk.compute] stopped step=enumerate result=%d\n", r);
        vkDestroyInstance(instance, NULL);
        return 2;
    }
    if (count == 0) {
        printf("[nvk.compute] no GPU offered to this program\n");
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
        printf("[nvk.compute] stopped step=device result=%d\n", r);
        vkDestroyInstance(instance, NULL);
        return 3;
    }

    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, 0, 0, &queue);

    VkBufferCreateInfo binfo = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = 4096,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer buffer = VK_NULL_HANDLE;
    r = vkCreateBuffer(device, &binfo, NULL, &buffer);
    if (r != VK_SUCCESS) {
        printf("[nvk.compute] stopped step=buffer result=%d\n", r);
        vkDestroyDevice(device, NULL);
        vkDestroyInstance(instance, NULL);
        return 4;
    }

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device, buffer, &req);
    uint32_t mem_type = find_memory_type(
        &mem_props, req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mem_type == UINT32_MAX) {
        printf("[nvk.compute] stopped step=mem_type bits=%#x\n", req.memoryTypeBits);
        vkDestroyBuffer(device, buffer, NULL);
        vkDestroyDevice(device, NULL);
        vkDestroyInstance(instance, NULL);
        return 5;
    }

    VkMemoryAllocateInfo ainfo = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = mem_type,
    };
    VkDeviceMemory memory = VK_NULL_HANDLE;
    r = vkAllocateMemory(device, &ainfo, NULL, &memory);
    if (r != VK_SUCCESS) {
        printf("[nvk.compute] stopped step=alloc result=%d\n", r);
        vkDestroyBuffer(device, buffer, NULL);
        vkDestroyDevice(device, NULL);
        vkDestroyInstance(instance, NULL);
        return 6;
    }

    r = vkBindBufferMemory(device, buffer, memory, 0);
    if (r != VK_SUCCESS) {
        printf("[nvk.compute] stopped step=bind_buffer result=%d\n", r);
        vkFreeMemory(device, memory, NULL);
        vkDestroyBuffer(device, buffer, NULL);
        vkDestroyDevice(device, NULL);
        vkDestroyInstance(instance, NULL);
        return 7;
    }

    void *mapped = NULL;
    r = vkMapMemory(device, memory, 0, 4096, 0, &mapped);
    if (r != VK_SUCCESS || !mapped) {
        printf("[nvk.compute] stopped step=map result=%d\n", r);
        vkFreeMemory(device, memory, NULL);
        vkDestroyBuffer(device, buffer, NULL);
        vkDestroyDevice(device, NULL);
        vkDestroyInstance(instance, NULL);
        return 8;
    }
    uint32_t *words = (uint32_t *)mapped;
    memset(words, 0, 4096);
    words[0] = input_word;
    words[1] = 0xdeadbeefu;

    VkShaderModuleCreateInfo sinfo = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof(add_one_spv),
        .pCode = add_one_spv,
    };
    VkShaderModule shader = VK_NULL_HANDLE;
    r = vkCreateShaderModule(device, &sinfo, NULL, &shader);
    if (r != VK_SUCCESS) {
        printf("[nvk.compute] stopped step=shader result=%d\n", r);
        return 9;
    }

    VkDescriptorSetLayoutBinding binding = {
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
    };
    VkDescriptorSetLayoutCreateInfo dsl_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = &binding,
    };
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    r = vkCreateDescriptorSetLayout(device, &dsl_info, NULL, &dsl);
    if (r != VK_SUCCESS) {
        printf("[nvk.compute] stopped step=dsl result=%d\n", r);
        return 11;
    }

    VkPipelineLayoutCreateInfo pl_info = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl,
    };
    VkPipelineLayout pl = VK_NULL_HANDLE;
    r = vkCreatePipelineLayout(device, &pl_info, NULL, &pl);
    if (r != VK_SUCCESS) {
        printf("[nvk.compute] stopped step=pipeline_layout result=%d\n", r);
        return 12;
    }

    VkComputePipelineCreateInfo cp_info = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = shader,
            .pName = "main",
        },
        .layout = pl,
    };
    VkPipeline pipeline = VK_NULL_HANDLE;
    r = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cp_info, NULL, &pipeline);
    if (r != VK_SUCCESS) {
        printf("[nvk.compute] stopped step=pipeline result=%d\n", r);
        return 13;
    }

    VkDescriptorPoolSize pool_size = {
        .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1,
    };
    VkDescriptorPoolCreateInfo dp_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &pool_size,
    };
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    r = vkCreateDescriptorPool(device, &dp_info, NULL, &dpool);
    if (r != VK_SUCCESS) {
        printf("[nvk.compute] stopped step=dpool result=%d\n", r);
        return 14;
    }

    VkDescriptorSetAllocateInfo ds_ai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dpool,
        .descriptorSetCount = 1,
        .pSetLayouts = &dsl,
    };
    VkDescriptorSet dset = VK_NULL_HANDLE;
    r = vkAllocateDescriptorSets(device, &ds_ai, &dset);
    if (r != VK_SUCCESS) {
        printf("[nvk.compute] stopped step=dset result=%d\n", r);
        return 15;
    }

    VkDescriptorBufferInfo dbi = {
        .buffer = buffer,
        .offset = 0,
        .range = 4096,
    };
    VkWriteDescriptorSet wds = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = dset,
        .dstBinding = 0,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pBufferInfo = &dbi,
    };
    vkUpdateDescriptorSets(device, 1, &wds, 0, NULL);

    VkCommandPoolCreateInfo cp_pool_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = 0,
    };
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    r = vkCreateCommandPool(device, &cp_pool_info, NULL, &cmd_pool);
    if (r != VK_SUCCESS) {
        printf("[nvk.compute] stopped step=cmd_pool result=%d\n", r);
        return 16;
    }

    VkCommandBufferAllocateInfo cb_ai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    r = vkAllocateCommandBuffers(device, &cb_ai, &cmd);
    if (r != VK_SUCCESS) {
        printf("[nvk.compute] stopped step=cmd_alloc result=%d\n", r);
        return 17;
    }

    VkCommandBufferBeginInfo begin = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    r = vkBeginCommandBuffer(cmd, &begin);
    if (r != VK_SUCCESS) {
        printf("[nvk.compute] stopped step=begin result=%d\n", r);
        return 18;
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dset, 0, NULL);
    vkCmdDispatch(cmd, 1, 1, 1);
    r = vkEndCommandBuffer(cmd);
    if (r != VK_SUCCESS) {
        printf("[nvk.compute] stopped step=end result=%d\n", r);
        return 19;
    }

    VkSubmitInfo submit = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmd,
    };
    r = vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE);
    if (r != VK_SUCCESS) {
        printf("[nvk.compute] stopped step=submit result=%d\n", r);
        return 20;
    }
    r = vkQueueWaitIdle(queue);
    if (r != VK_SUCCESS) {
        printf("[nvk.compute] stopped step=wait_idle result=%d\n", r);
        return 21;
    }

    uint32_t out_word = words[1];
    printf("[nvk.compute] input=0x%08" PRIx32 " output=0x%08" PRIx32 " expected=0x%08" PRIx32 "\n",
           input_word, out_word, expected_word);

    vkUnmapMemory(device, memory);
    vkDestroyCommandPool(device, cmd_pool, NULL);
    vkDestroyDescriptorPool(device, dpool, NULL);
    vkDestroyPipeline(device, pipeline, NULL);
    vkDestroyPipelineLayout(device, pl, NULL);
    vkDestroyDescriptorSetLayout(device, dsl, NULL);
    vkDestroyShaderModule(device, shader, NULL);
    vkFreeMemory(device, memory, NULL);
    vkDestroyBuffer(device, buffer, NULL);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);

    if (out_word != expected_word) {
        printf("[nvk.compute] stopped step=verify mismatch\n");
        return 22;
    }
    printf("[nvk.compute] complete\n");
    return 0;
}
