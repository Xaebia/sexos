// SPDX-License-Identifier: MIT
/*
 * Scratch memory check for Mesa NVK on SexOS: may the driver's scratch area grow
 * while the GPU still works in the old one?
 *
 * Every round opens a new device and hands over five jobs without waiting. Each
 * job's shader needs twice the scratch memory of the one before, so the driver
 * must replace its area while the earlier job runs. If it frees the old area too
 * early, the job loses its memory: a GPU fault (device lost) or wrong numbers.
 *
 *   run nvk_sexos_scratch_check [rounds] [job_ms]      (default 3 150)
 *
 * `earlier=` on each line says whether the job before was still running just before
 * and just after this one was handed over. busy/idle means that the driver waited for
 * it, busy/busy that it did not; a run without any busy before proves nothing.
 *
 * Receipts: `[nvk.scratch] ...`. Exit: 0 pass, 10 no GPU, 20 wrong numbers, 21 no job
 * was in flight, others = failing step.
 * Host build (lavapipe): make -C ports/mesa check-scratch-host.
 */
#ifndef SEXOS_NVK_SCRATCH_HOST
#include "sexos_nvk_pdx.h"
#endif

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>
#include "sexos_nvk_scratch_check_spv.h"

#ifndef SEXOS_NVK_SCRATCH_HOST
const struct sexos_nvk_service *sexos_nvk_service_get(void)
{
    return sexos_nvk_pdx_service();
}
#endif

#define TAG "[nvk.scratch]"
#define JOBS 5u
#define FIRST_WORDS 64u /* 256 bytes a thread, then 512 ... 4,096 */
#define LOCAL_SIZE 64u
#ifdef SEXOS_NVK_SCRATCH_HOST
#define GROUPS 64u
#else
#define GROUPS 8192u
#endif
#define THREADS (GROUPS * LOCAL_SIZE)
#define LOOPS 256u
#define MAX_DISPATCHES 20000u

#define CHECK(call, step, code)                                        \
    do {                                                               \
        VkResult r_ = (call);                                          \
        if (r_ != VK_SUCCESS) {                                        \
            printf(TAG " stopped step=%s result=%d\n", step, (int)r_); \
            return code;                                               \
        }                                                              \
    } while (0)

struct push { uint32_t loops, base; };

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

/* The shader's sum, on the CPU. */
static uint32_t expected(uint32_t id, uint32_t words)
{
    uint32_t own[FIRST_WORDS << (JOBS - 1)];
    for (uint32_t i = 0; i < words; i++)
        own[i] = id * 7u + i;
    uint32_t x = id;
    for (uint32_t l = 0; l < LOOPS; l++) {
        const uint32_t k = (x + l) % words;
        own[k] = own[k] * 1664525u + x + l;
        x ^= own[(k * 5u + 3u) % words] >> 3;
    }
    return x;
}

static uint32_t memory_type(VkPhysicalDevice gpu, uint32_t bits, VkMemoryPropertyFlags want)
{
    VkPhysicalDeviceMemoryProperties p;
    vkGetPhysicalDeviceMemoryProperties(gpu, &p);
    for (uint32_t i = 0; i < p.memoryTypeCount; i++)
        if ((bits & (1u << i)) && (p.memoryTypes[i].propertyFlags & want) == want)
            return i;
    return UINT32_MAX;
}

/* One device's life. *in_flight counts jobs handed over while the earlier one ran. */
static int round_trip(VkPhysicalDevice gpu, uint32_t round, double job_ms, uint32_t *in_flight)
{
    const float priority = 1.0f;
    const VkDeviceQueueCreateInfo qi = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueCount = 1, .pQueuePriorities = &priority,
    };
    const VkDeviceCreateInfo di = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1, .pQueueCreateInfos = &qi,
    };
    VkDevice dev;
    CHECK(vkCreateDevice(gpu, &di, NULL, &dev), "device", 3);
    VkQueue queue;
    vkGetDeviceQueue(dev, 0, 0, &queue);

    const VkBufferCreateInfo bi = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = (VkDeviceSize)THREADS * 4u * JOBS,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    };
    VkBuffer buffer;
    CHECK(vkCreateBuffer(dev, &bi, NULL, &buffer), "buffer", 4);
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, buffer, &req);
    const VkMemoryAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = memory_type(gpu, req.memoryTypeBits,
                                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
    };
    VkDeviceMemory memory;
    CHECK(vkAllocateMemory(dev, &ai, NULL, &memory), "memory", 5);
    CHECK(vkBindBufferMemory(dev, buffer, memory, 0), "bind", 5);
    uint32_t *out;
    CHECK(vkMapMemory(dev, memory, 0, VK_WHOLE_SIZE, 0, (void **)&out), "map", 5);
    memset(out, 0, (size_t)bi.size);

    const VkDescriptorSetLayoutBinding slot = {
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
    };
    const VkDescriptorSetLayoutCreateInfo sli = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1, .pBindings = &slot,
    };
    VkDescriptorSetLayout set_layout;
    CHECK(vkCreateDescriptorSetLayout(dev, &sli, NULL, &set_layout), "set_layout", 6);
    const VkPushConstantRange range = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = sizeof(struct push),
    };
    const VkPipelineLayoutCreateInfo pli = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &set_layout,
        .pushConstantRangeCount = 1, .pPushConstantRanges = &range,
    };
    VkPipelineLayout layout;
    CHECK(vkCreatePipelineLayout(dev, &pli, NULL, &layout), "layout", 6);
    const VkDescriptorPoolSize size = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1 };
    const VkDescriptorPoolCreateInfo dpi = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &size,
    };
    VkDescriptorPool pool;
    CHECK(vkCreateDescriptorPool(dev, &dpi, NULL, &pool), "pool", 6);
    const VkDescriptorSetAllocateInfo dsi = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &set_layout,
    };
    VkDescriptorSet set;
    CHECK(vkAllocateDescriptorSets(dev, &dsi, &set), "set", 6);
    const VkDescriptorBufferInfo whole = { buffer, 0, VK_WHOLE_SIZE };
    const VkWriteDescriptorSet write = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
        .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pBufferInfo = &whole,
    };
    vkUpdateDescriptorSets(dev, 1, &write, 0, NULL);

    const VkShaderModuleCreateInfo smi = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof(scratch_comp_spv), .pCode = scratch_comp_spv,
    };
    VkShaderModule module;
    CHECK(vkCreateShaderModule(dev, &smi, NULL, &module), "module", 7);
    VkPipeline pipe[JOBS];
    for (uint32_t j = 0; j < JOBS; j++) {
        const uint32_t words = FIRST_WORDS << j;
        const VkSpecializationMapEntry entry = { 0, 0, sizeof(words) };
        const VkSpecializationInfo spec = { 1, &entry, sizeof(words), &words };
        const VkComputePipelineCreateInfo ci = {
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module,
                .pName = "main", .pSpecializationInfo = &spec,
            },
            .layout = layout,
        };
        CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &pipe[j]), "pipeline", 7);
    }

    const VkCommandPoolCreateInfo cpi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
    };
    VkCommandPool commands;
    CHECK(vkCreateCommandPool(dev, &cpi, NULL, &commands), "commands", 8);
    VkCommandBuffer cmd[JOBS];
    const VkCommandBufferAllocateInfo cai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = commands, .commandBufferCount = JOBS,
    };
    CHECK(vkAllocateCommandBuffers(dev, &cai, cmd), "commands", 8);
    VkFence fence[JOBS];
    const VkFenceCreateInfo fi = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    for (uint32_t j = 0; j < JOBS; j++)
        CHECK(vkCreateFence(dev, &fi, NULL, &fence[j]), "fence", 8);

    /* Job 0 runs once by itself, to learn how many dispatches fill job_ms. It is
     * the smallest one, so this grows nothing afterwards. */
    uint32_t dispatches = 16;
    double probe = 0.0;
    for (int32_t j = -1; j < (int32_t)JOBS; j++) {
        const uint32_t n = j < 0 ? 0u : (uint32_t)j;
        const VkCommandBufferBeginInfo begin = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        };
        /* Recording is where the driver makes the larger area, handing over is
         * where it drops the old one, so record while the earlier job runs. */
        CHECK(vkBeginCommandBuffer(cmd[n], &begin), "begin", 9);
        vkCmdBindPipeline(cmd[n], VK_PIPELINE_BIND_POINT_COMPUTE, pipe[n]);
        vkCmdBindDescriptorSets(cmd[n], VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, NULL);
        const struct push push = { LOOPS, n * THREADS };
        vkCmdPushConstants(cmd[n], layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        const VkMemoryBarrier again = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT,
        };
        for (uint32_t d = 0; d < dispatches; d++) {
            vkCmdDispatch(cmd[n], GROUPS, 1, 1);
            vkCmdPipelineBarrier(cmd[n], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                                 0, 1, &again, 0, NULL, 0, NULL);
        }
        CHECK(vkEndCommandBuffer(cmd[n]), "end", 9);
        const VkSubmitInfo si = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1, .pCommandBuffers = &cmd[n],
        };
        const bool busy_before = j > 0 && vkGetFenceStatus(dev, fence[n - 1]) == VK_NOT_READY;
        const double t0 = now_ms();
        CHECK(vkQueueSubmit(queue, 1, &si, fence[n]), "submit", 9);
        const double t1 = now_ms();
        const bool busy_after = j > 0 && vkGetFenceStatus(dev, fence[n - 1]) == VK_NOT_READY;
        if (j < 0) {
            CHECK(vkWaitForFences(dev, 1, &fence[0], VK_TRUE, UINT64_MAX), "wait", 9);
            CHECK(vkResetFences(dev, 1, &fence[0]), "wait", 9);
            probe = now_ms() - t0;
            const double want = job_ms / (probe > 0.01 ? probe : 0.01) * dispatches;
            dispatches = want < 1.0 ? 1u : want > MAX_DISPATCHES ? MAX_DISPATCHES : (uint32_t)want;
            continue;
        }
        *in_flight += busy_before;
        printf(TAG " round=%u job=%u scratch_bytes=%u dispatches=%u submit_ms=%.2f earlier=%s/%s\n",
               round, n, 4u * (FIRST_WORDS << n), dispatches, t1 - t0,
               j == 0 ? "none" : busy_before ? "busy" : "idle",
               j == 0 ? "none" : busy_after ? "busy" : "idle");
    }

    CHECK(vkWaitForFences(dev, JOBS, fence, VK_TRUE, UINT64_MAX), "wait", 9);
    uint32_t wrong = 0, looked = 0;
    for (uint32_t j = 0; j < JOBS; j++) {
        for (uint32_t id = 0; id < THREADS; id += 61u, looked++) {
            const uint32_t want = expected(id, FIRST_WORDS << j), got = out[j * THREADS + id];
            if (want != got && wrong++ < 4)
                printf(TAG " wrong job=%u thread=%u want=%#x got=%#x\n", j, id, want, got);
        }
    }
    printf(TAG " round=%u checked=%u wrong=%u\n", round, looked, wrong);

    for (uint32_t j = 0; j < JOBS; j++) {
        vkDestroyFence(dev, fence[j], NULL);
        vkDestroyPipeline(dev, pipe[j], NULL);
    }
    vkDestroyCommandPool(dev, commands, NULL);
    vkDestroyShaderModule(dev, module, NULL);
    vkDestroyDescriptorPool(dev, pool, NULL);
    vkDestroyPipelineLayout(dev, layout, NULL);
    vkDestroyDescriptorSetLayout(dev, set_layout, NULL);
    vkDestroyBuffer(dev, buffer, NULL);
    vkFreeMemory(dev, memory, NULL);
    vkDestroyDevice(dev, NULL);
    return wrong ? 20 : 0;
}

int main(int argc, char **argv)
{
    const int rounds = argc > 1 ? atoi(argv[1]) : 3;
    const double job_ms = argc > 2 ? atof(argv[2]) : 150.0;
    const VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "nvk-scratch-check", .apiVersion = VK_API_VERSION_1_1,
    };
    const VkInstanceCreateInfo ii = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app,
    };
    VkInstance instance;
    CHECK(vkCreateInstance(&ii, NULL, &instance), "instance", 1);
    VkPhysicalDevice gpu;
    uint32_t count = 1;
    const VkResult r = vkEnumeratePhysicalDevices(instance, &count, &gpu);
    if (r != VK_SUCCESS && r != VK_INCOMPLETE) {
        printf(TAG " stopped step=enumerate result=%d\n", (int)r);
        return 2;
    }
    if (count == 0) {
        printf(TAG " no GPU offered to this program\n");
        return 10;
    }

    uint32_t in_flight = 0;
    int code = 0;
    for (int i = 0; i < rounds && code == 0; i++)
        code = round_trip(gpu, (uint32_t)i, job_ms, &in_flight);
    if (code == 0 && in_flight == 0)
        code = 21;
    printf(TAG " result=%s jobs_in_flight=%u code=%d\n",
           code == 0 ? "pass" : code == 21 ? "proves_nothing" : "FAIL", in_flight, code);
    if (code == 0 || code == 21)
        vkDestroyInstance(instance, NULL);
    return code;
}
