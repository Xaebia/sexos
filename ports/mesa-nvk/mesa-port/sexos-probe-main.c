// SPDX-License-Identifier: MIT
#include "compute_add_one_spv.h"
#include "nvkmd_sexos.h"
#include "runtime.h"
#include "sexos-device.h"
#include "sexos-enumerate.h"
#include <vulkan/vulkan.h>

#include <errno.h>
#include <inttypes.h>
#include <sched.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern PFN_vkVoidFunction vk_icdGetInstanceProcAddr(VkInstance, const char *);

/* Live SexOS PDX v3 & serial receipt helpers provided by crt.rs. */
extern void sexos_nvk_probe_log(const char *msg);
extern uint32_t sexos_nvk_probe_self_owner(void);
extern uint64_t sexos_nvk_probe_gpu_slot(void);
extern uint64_t sexos_nvk_probe_v3_call(uint64_t opcode, uint64_t arg0,
                                        uint64_t arg1, uint64_t arg2);
extern void *sexos_nvk_probe_alloc_pages(size_t pages);
extern void sexos_nvk_probe_yield(void);
extern uint64_t sexos_nvk_probe_ticks_ms(void);

static void probe_logf(const char *fmt, ...)
{
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    sexos_nvk_probe_log(buf);
}

static int parse_argument(const char *text, uint64_t *value)
{
    if (*text < '0' || *text > '9')
        return 0;
    char *end;
    errno = 0;
    *value = strtoull(text, &end, 10);
    return !errno && !*end;
}

static int pump(void *context)
{
    struct sexos_nvk_dispatcher *d = context;
    struct sexos_nvk_message message;
    switch (sexos_nvk_runtime_poll(d, d->owner, &message)) {
    case SEXOS_NVK_PUMP_HANDLED: return 1;
    case SEXOS_NVK_PUMP_EMPTY:
        sexos_nvk_probe_yield();
        return sched_yield() == 0;
    default: return 0; /* This dedicated probe has no other consumers. */
    }
}

static uint64_t live_v3_call(void *ctx, uint64_t opcode,
                             uint64_t arg0, uint64_t arg1, uint64_t arg2)
{
    (void)ctx;
    return sexos_nvk_probe_v3_call(opcode, arg0, arg1, arg2);
}

static int live_alloc_pages(void *ctx, size_t pages, void **addr_out)
{
    (void)ctx;
    void *p = sexos_nvk_probe_alloc_pages(pages);
    if (!p)
        return 0;
    *addr_out = p;
    return 1;
}

static void live_free_pages(void *ctx, void *addr, size_t pages)
{
    (void)ctx;
    (void)addr;
    (void)pages;
}

/* Supports both `nvk_sexos_probe <owner> <slot>` CLI mode and zero-arg
 * `run nvk_sexos_probe` on SexOS (auto-discovering owner & GPU slot). */
int main(int argc, char **argv)
{
    uint64_t owner = 0, slot = 0;
    if (argc == 3) {
        if (!parse_argument(argv[1], &owner) || !owner ||
            owner > UINT32_MAX || !parse_argument(argv[2], &slot)) {
            probe_logf("step=args res=invalid argc=%d", argc);
            return 2;
        }
    } else if (argc < 3) {
        owner = sexos_nvk_probe_self_owner();
        slot = sexos_nvk_probe_gpu_slot();
    } else {
        probe_logf("step=args res=too_many argc=%d", argc);
        return 2;
    }

    probe_logf("step=start owner=%" PRIu64 " slot=%" PRIu64, owner, slot);

    struct sexos_nvk_dispatcher dispatcher = {0};
    struct nvk_sexos_inbox inbox = {&dispatcher, (uint32_t)owner, pump, &dispatcher};
    if (owner && sexos_nvk_dispatcher_init(&dispatcher, (uint32_t)owner, slot))
        nvk_sexos_set_inbox(&inbox);

    struct nvk_sexos_v3_transport transport = {
        .call = live_v3_call,
        .alloc_pages = live_alloc_pages,
        .free_pages = live_free_pages,
        .ctx = NULL,
    };
    nvk_sexos_set_v3_transport(&transport);

    int ok = 0;
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys_dev = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void *mapped = NULL;
    VkShaderModule shader_mod = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd_buf = VK_NULL_HANDLE;

    PFN_vkGetDeviceProcAddr get_dev_proc = NULL;
    PFN_vkDestroyDevice pfn_DestroyDevice = NULL;
    PFN_vkFreeMemory pfn_FreeMemory = NULL;
    PFN_vkUnmapMemory pfn_UnmapMemory = NULL;
    PFN_vkDestroyShaderModule pfn_DestroyShaderModule = NULL;
    PFN_vkDestroyPipelineLayout pfn_DestroyPipelineLayout = NULL;
    PFN_vkDestroyPipeline pfn_DestroyPipeline = NULL;
    PFN_vkFreeCommandBuffers pfn_FreeCommandBuffers = NULL;
    PFN_vkDestroyCommandPool pfn_DestroyCommandPool = NULL;

    /* Step 1: Standard Vulkan 1.3 vkCreateInstance via ICD entrypoint. */
    PFN_vkCreateInstance pfn_CreateInstance = (PFN_vkCreateInstance)
        vk_icdGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
    VkApplicationInfo app_info = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "nvk_sexos_probe",
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo inst_ci = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app_info,
    };
    VkResult res = pfn_CreateInstance ? pfn_CreateInstance(&inst_ci, NULL, &instance)
                                      : VK_ERROR_INITIALIZATION_FAILED;
    probe_logf("step=vkCreateInstance res=%d", (int)res);
    if (res != VK_SUCCESS || instance == VK_NULL_HANDLE)
        goto cleanup;

    /* Step 2: vkEnumeratePhysicalDevices + properties/memory/queue queries. */
    PFN_vkEnumeratePhysicalDevices pfn_EnumDevs = (PFN_vkEnumeratePhysicalDevices)
        vk_icdGetInstanceProcAddr(instance, "vkEnumeratePhysicalDevices");
    PFN_vkGetPhysicalDeviceProperties pfn_GetProps = (PFN_vkGetPhysicalDeviceProperties)
        vk_icdGetInstanceProcAddr(instance, "vkGetPhysicalDeviceProperties");
    PFN_vkGetPhysicalDeviceMemoryProperties pfn_GetMemProps = (PFN_vkGetPhysicalDeviceMemoryProperties)
        vk_icdGetInstanceProcAddr(instance, "vkGetPhysicalDeviceMemoryProperties");
    PFN_vkGetPhysicalDeviceQueueFamilyProperties pfn_GetQProps = (PFN_vkGetPhysicalDeviceQueueFamilyProperties)
        vk_icdGetInstanceProcAddr(instance, "vkGetPhysicalDeviceQueueFamilyProperties");
    PFN_vkCreateDevice pfn_CreateDevice = (PFN_vkCreateDevice)
        vk_icdGetInstanceProcAddr(instance, "vkCreateDevice");
    get_dev_proc = (PFN_vkGetDeviceProcAddr)
        vk_icdGetInstanceProcAddr(instance, "vkGetDeviceProcAddr");

    uint32_t phys_count = 0;
    VkPhysicalDeviceProperties props = {0};
    VkPhysicalDeviceMemoryProperties mem_props = {0};
    uint32_t qf_count = 0;
    uint64_t vram_heap = 0;

    res = pfn_EnumDevs ? pfn_EnumDevs(instance, &phys_count, NULL)
                       : VK_ERROR_INITIALIZATION_FAILED;
    if (res == VK_SUCCESS && phys_count >= 1) {
        uint32_t one = 1;
        res = pfn_EnumDevs(instance, &one, &phys_dev);
        if ((res == VK_SUCCESS || res == VK_INCOMPLETE) &&
            phys_dev != VK_NULL_HANDLE && pfn_GetProps && pfn_GetMemProps) {
            pfn_GetProps(phys_dev, &props);
            pfn_GetMemProps(phys_dev, &mem_props);
            for (uint32_t i = 0; i < mem_props.memoryHeapCount; i++) {
                if (mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                    vram_heap = mem_props.memoryHeaps[i].size;
                    break;
                }
            }
            if (pfn_GetQProps)
                pfn_GetQProps(phys_dev, &qf_count, NULL);
        }
    }
    probe_logf("step=vkEnumeratePhysicalDevices count=%u vendor=0x%04x device=0x%04x api=0x%x vram_heap=%" PRIu64 " name=%s",
               phys_count, props.vendorID, props.deviceID, props.apiVersion,
               vram_heap, props.deviceName);
    if (phys_count < 1 || phys_dev == VK_NULL_HANDLE || props.vendorID != 0x10de ||
        props.deviceID == 0 || vram_heap == 0 || qf_count < 1 ||
        !pfn_CreateDevice || !get_dev_proc) {
        goto cleanup;
    }

    /* Step 3: vkCreateDevice + vkGetDeviceQueue. */
    float queue_prio = 1.0f;
    VkDeviceQueueCreateInfo queue_ci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = 0,
        .queueCount = 1,
        .pQueuePriorities = &queue_prio,
    };
    VkDeviceCreateInfo dev_ci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &queue_ci,
    };
    res = pfn_CreateDevice(phys_dev, &dev_ci, NULL, &device);
    probe_logf("step=vkCreateDevice res=%d", (int)res);
    if (res != VK_SUCCESS || device == VK_NULL_HANDLE)
        goto cleanup;

    PFN_vkGetDeviceQueue pfn_GetDeviceQueue = (PFN_vkGetDeviceQueue)
        get_dev_proc(device, "vkGetDeviceQueue");
    PFN_vkAllocateMemory pfn_AllocateMemory = (PFN_vkAllocateMemory)
        get_dev_proc(device, "vkAllocateMemory");
    PFN_vkMapMemory pfn_MapMemory = (PFN_vkMapMemory)
        get_dev_proc(device, "vkMapMemory");
    PFN_vkCreateShaderModule pfn_CreateShaderModule = (PFN_vkCreateShaderModule)
        get_dev_proc(device, "vkCreateShaderModule");
    PFN_vkCreatePipelineLayout pfn_CreatePipelineLayout = (PFN_vkCreatePipelineLayout)
        get_dev_proc(device, "vkCreatePipelineLayout");
    PFN_vkCreateComputePipelines pfn_CreateComputePipelines = (PFN_vkCreateComputePipelines)
        get_dev_proc(device, "vkCreateComputePipelines");
    PFN_vkCreateCommandPool pfn_CreateCommandPool = (PFN_vkCreateCommandPool)
        get_dev_proc(device, "vkCreateCommandPool");
    PFN_vkAllocateCommandBuffers pfn_AllocateCommandBuffers = (PFN_vkAllocateCommandBuffers)
        get_dev_proc(device, "vkAllocateCommandBuffers");
    PFN_vkBeginCommandBuffer pfn_BeginCommandBuffer = (PFN_vkBeginCommandBuffer)
        get_dev_proc(device, "vkBeginCommandBuffer");
    PFN_vkCmdBindPipeline pfn_CmdBindPipeline = (PFN_vkCmdBindPipeline)
        get_dev_proc(device, "vkCmdBindPipeline");
    PFN_vkCmdDispatch pfn_CmdDispatch = (PFN_vkCmdDispatch)
        get_dev_proc(device, "vkCmdDispatch");
    PFN_vkEndCommandBuffer pfn_EndCommandBuffer = (PFN_vkEndCommandBuffer)
        get_dev_proc(device, "vkEndCommandBuffer");
    PFN_vkQueueSubmit pfn_QueueSubmit = (PFN_vkQueueSubmit)
        get_dev_proc(device, "vkQueueSubmit");
    PFN_vkQueueWaitIdle pfn_QueueWaitIdle = (PFN_vkQueueWaitIdle)
        get_dev_proc(device, "vkQueueWaitIdle");

    pfn_DestroyDevice = (PFN_vkDestroyDevice)get_dev_proc(device, "vkDestroyDevice");
    pfn_FreeMemory = (PFN_vkFreeMemory)get_dev_proc(device, "vkFreeMemory");
    pfn_UnmapMemory = (PFN_vkUnmapMemory)get_dev_proc(device, "vkUnmapMemory");
    pfn_DestroyShaderModule = (PFN_vkDestroyShaderModule)get_dev_proc(device, "vkDestroyShaderModule");
    pfn_DestroyPipelineLayout = (PFN_vkDestroyPipelineLayout)get_dev_proc(device, "vkDestroyPipelineLayout");
    pfn_DestroyPipeline = (PFN_vkDestroyPipeline)get_dev_proc(device, "vkDestroyPipeline");
    pfn_FreeCommandBuffers = (PFN_vkFreeCommandBuffers)get_dev_proc(device, "vkFreeCommandBuffers");
    pfn_DestroyCommandPool = (PFN_vkDestroyCommandPool)get_dev_proc(device, "vkDestroyCommandPool");

    if (!pfn_GetDeviceQueue || !pfn_AllocateMemory || !pfn_MapMemory ||
        !pfn_CreateShaderModule || !pfn_CreatePipelineLayout ||
        !pfn_CreateComputePipelines || !pfn_CreateCommandPool ||
        !pfn_AllocateCommandBuffers || !pfn_BeginCommandBuffer ||
        !pfn_CmdBindPipeline || !pfn_CmdDispatch || !pfn_EndCommandBuffer ||
        !pfn_QueueSubmit || !pfn_QueueWaitIdle) {
        probe_logf("step=get_dev_proc res=missing");
        goto cleanup;
    }

    pfn_GetDeviceQueue(device, 0, 0, &queue);
    if (queue == VK_NULL_HANDLE) {
        probe_logf("step=vkGetDeviceQueue res=null");
        goto cleanup;
    }

    /* Step 4: vkAllocateMemory (4 KiB host-visible) + vkMapMemory. */
    uint32_t mem_type_idx = 0;
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; i++) {
        VkMemoryPropertyFlags flags = mem_props.memoryTypes[i].propertyFlags;
        if ((flags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
            (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
            mem_type_idx = i;
            break;
        }
    }

    VkMemoryAllocateInfo alloc_info = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = 4096,
        .memoryTypeIndex = mem_type_idx,
    };
    res = pfn_AllocateMemory(device, &alloc_info, NULL, &memory);
    if (res != VK_SUCCESS || memory == VK_NULL_HANDLE) {
        probe_logf("step=vkAllocateMemory res=%d", (int)res);
        goto cleanup;
    }

    res = pfn_MapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, &mapped);
    if (res != VK_SUCCESS || mapped == NULL) {
        probe_logf("step=vkMapMemory res=%d", (int)res);
        goto cleanup;
    }

    /* Step 5: vkCreateShaderModule + vkCreatePipelineLayout + vkCreateComputePipelines
     * (runs real SPIR-V -> NIR -> NAK SM 86 SASS + Ampere Qmd3_0 compilation). */
    VkShaderModuleCreateInfo shader_ci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof(compute_add_one_spv),
        .pCode = compute_add_one_spv,
    };
    res = pfn_CreateShaderModule(device, &shader_ci, NULL, &shader_mod);
    if (res != VK_SUCCESS || shader_mod == VK_NULL_HANDLE) {
        probe_logf("step=vkCreateShaderModule res=%d", (int)res);
        goto cleanup;
    }

    VkPipelineLayoutCreateInfo layout_ci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
    };
    res = pfn_CreatePipelineLayout(device, &layout_ci, NULL, &pipe_layout);
    if (res != VK_SUCCESS || pipe_layout == VK_NULL_HANDLE) {
        probe_logf("step=vkCreatePipelineLayout res=%d", (int)res);
        goto cleanup;
    }

    uint64_t t_pipe = sexos_nvk_probe_ticks_ms();
    VkComputePipelineCreateInfo pipe_ci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = shader_mod,
            .pName = "main",
        },
        .layout = pipe_layout,
    };
    res = pfn_CreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipe_ci,
                                     NULL, &pipeline);
    struct nvk_sexos_pipeline_stats stats = {0};
    (void)nvk_sexos_pipeline_get_stats(pipeline, &stats);
    probe_logf("step=vkCreateComputePipelines res=%d sm=%u code_size=%u instrs=%u gprs=%u first_qword=0x%016" PRIx64 " qmd_dw0=0x%08" PRIx32 " ms=%" PRIu64,
               (int)res, (unsigned)stats.sm, stats.code_size, stats.num_instrs,
               (unsigned)stats.num_gprs, stats.first_qword, stats.qmd_dw0,
               sexos_nvk_probe_ticks_ms() - t_pipe);
    if (res != VK_SUCCESS || pipeline == VK_NULL_HANDLE || stats.code_size == 0)
        goto cleanup;

    /* Step 6: vkCreateCommandPool -> vkAllocateCommandBuffers -> vkBeginCommandBuffer ->
     * vkCmdBindPipeline -> vkCmdDispatch(1, 1, 1) -> vkEndCommandBuffer ->
     * vkQueueSubmit -> vkQueueWaitIdle -> readback SSBO output_value (0xa5a55a5a)
     * and C7C0 semaphore release (0x5ec00001). */
    VkCommandPoolCreateInfo pool_ci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = 0,
    };
    res = pfn_CreateCommandPool(device, &pool_ci, NULL, &cmd_pool);
    if (res != VK_SUCCESS || cmd_pool == VK_NULL_HANDLE) {
        probe_logf("step=vkCreateCommandPool res=%d", (int)res);
        goto cleanup;
    }

    VkCommandBufferAllocateInfo cmd_ai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    res = pfn_AllocateCommandBuffers(device, &cmd_ai, &cmd_buf);
    if (res != VK_SUCCESS || cmd_buf == VK_NULL_HANDLE) {
        probe_logf("step=vkAllocateCommandBuffers res=%d", (int)res);
        goto cleanup;
    }

    VkCommandBufferBeginInfo begin_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    res = pfn_BeginCommandBuffer(cmd_buf, &begin_info);
    if (res != VK_SUCCESS) {
        probe_logf("step=vkBeginCommandBuffer res=%d", (int)res);
        goto cleanup;
    }

    pfn_CmdBindPipeline(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    pfn_CmdDispatch(cmd_buf, 1, 1, 1);

    res = pfn_EndCommandBuffer(cmd_buf);
    if (res != VK_SUCCESS) {
        probe_logf("step=vkEndCommandBuffer res=%d", (int)res);
        goto cleanup;
    }

    volatile uint32_t *ssbo =
        (volatile uint32_t *)((uint8_t *)mapped + NVK_SEXOS_FIXTURE_SSBO_OFF);
    volatile uint32_t *sem_ptr =
        (volatile uint32_t *)((uint8_t *)mapped + NVK_SEXOS_FIXTURE_SEM_OFF);
    ssbo[0] = NVK_SEXOS_FIXTURE_INPUT_WORD;
    ssbo[1] = UINT32_C(0xdecafbad);
    *sem_ptr = 0;
    __atomic_thread_fence(__ATOMIC_SEQ_CST);

    uint64_t t_submit = sexos_nvk_probe_ticks_ms();
    VkSubmitInfo submit_info = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmd_buf,
    };
    res = pfn_QueueSubmit(queue, 1, &submit_info, VK_NULL_HANDLE);
    if (res == VK_SUCCESS)
        res = pfn_QueueWaitIdle(queue);
    uint64_t submit_ms = sexos_nvk_probe_ticks_ms() - t_submit;

    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    uint32_t out = ssbo[1];
    uint32_t sem = *sem_ptr;
    probe_logf("step=vkCmdDispatch res=%d input=0x%08" PRIx32 " output=0x%08" PRIx32
               " expected=0x%08" PRIx32 " sem=0x%08" PRIx32 " ms=%" PRIu64,
               (int)res, NVK_SEXOS_FIXTURE_INPUT_WORD, out,
               NVK_SEXOS_FIXTURE_OUTPUT_WORD, sem, submit_ms);

    if (res == VK_SUCCESS && out == NVK_SEXOS_FIXTURE_OUTPUT_WORD &&
        sem == NVK_SEXOS_FIXTURE_EXPECTED_WORD) {
        ok = 1;
    }

cleanup:
    if (device != VK_NULL_HANDLE) {
        if (mapped != NULL && pfn_UnmapMemory)
            pfn_UnmapMemory(device, memory);
        if (cmd_buf != VK_NULL_HANDLE && cmd_pool != VK_NULL_HANDLE && pfn_FreeCommandBuffers)
            pfn_FreeCommandBuffers(device, cmd_pool, 1, &cmd_buf);
        if (cmd_pool != VK_NULL_HANDLE && pfn_DestroyCommandPool)
            pfn_DestroyCommandPool(device, cmd_pool, NULL);
        if (pipeline != VK_NULL_HANDLE && pfn_DestroyPipeline)
            pfn_DestroyPipeline(device, pipeline, NULL);
        if (pipe_layout != VK_NULL_HANDLE && pfn_DestroyPipelineLayout)
            pfn_DestroyPipelineLayout(device, pipe_layout, NULL);
        if (shader_mod != VK_NULL_HANDLE && pfn_DestroyShaderModule)
            pfn_DestroyShaderModule(device, shader_mod, NULL);
        if (memory != VK_NULL_HANDLE && pfn_FreeMemory)
            pfn_FreeMemory(device, memory, NULL);
        if (pfn_DestroyDevice)
            pfn_DestroyDevice(device, NULL);
    }
    if (instance != VK_NULL_HANDLE) {
        PFN_vkDestroyInstance pfn_DestroyInstance = (PFN_vkDestroyInstance)
            vk_icdGetInstanceProcAddr(instance, "vkDestroyInstance");
        if (pfn_DestroyInstance)
            pfn_DestroyInstance(instance, NULL);
    }
    nvk_sexos_set_v3_transport(NULL);
    nvk_sexos_set_inbox(NULL);
    probe_logf("step=done ok=%d", ok);
    return ok ? 0 : 1;
}
