// SPDX-License-Identifier: MIT
/*
 * RTX speed check for Mesa NVK on SexOS: does the GPU run at full clocks?
 *
 * Measured from the outside, round after round (the service also logs the
 * firmware's own clock readout as [nvidia.clock]):
 *  - alu: 8 independent fma() chains per thread (32 FMAs per loop pass). The
 *    FP32 rate gives a lower bound for the SM clock: GA104 SM = 128 FP32
 *    lanes/clock, RTX 3070 Laptop = 40 SMs, so MHz = FMA per second /
 *    (40 * 128) / 1e6 if every lane worked on every clock.
 *  - clock: with VK_KHR_shader_clock and VK_NV_shader_sm_builtins, every
 *    workgroup records the SM's cycle counter around its loop and which SM ran
 *    it. sm_mhz = one SM's cycles from its first group to its last over the GPU
 *    time of the dispatch (a little low: the dispatch also starts and drains),
 *    and fma_per_sm_clk (128 = every lane busy) follows. Dividing the two
 *    shader clocks does NOT work: NVK reads the same counter for both.
 *  - mem: a grid-stride 16-byte copy between two device-local buffers; bytes
 *    read + written per second = VRAM bandwidth (peak 448 GB/s at 14 Gbps).
 *  - shapes: after the rounds, the same work in other shapes (one register
 *    read per fma, a longer loop, 1 to 48 warps per SM, other group sizes),
 *    to tell register, loop and warp limits apart.
 * Each phase is timed with GPU timestamps (on SexOS: the service's PTIMER).
 * Rounds run back to back, so the log shows the clock ramp after idle and any
 * drop from heat or power limits as the card warms up.
 *
 *   run nvk_sexos_speed_check [rounds] [alu_iters] [alu_groups]   (default 60 2048 2560)
 *
 * alu_groups below the default runs a light load (e.g. 40 = one 256-thread group
 * per SM): a power or heat limit lets the clock rise there, a fixed clock cap does not.
 *
 * Receipts: `[nvk.speed] ...`. Exit: 0 done, 10 no GPU, others = failing step.
 * Host build (lavapipe): make -C ports/mesa check-speed-host.
 */
#ifndef SEXOS_NVK_SPEED_HOST
#include "sexos_nvk_pdx.h"
#endif
#include "sexos_nvk_speed_check_spv.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>

#ifndef SEXOS_NVK_SPEED_HOST
const struct sexos_nvk_service *sexos_nvk_service_get(void)
{
    return sexos_nvk_pdx_service();
}
#endif

#define TAG "[nvk.speed]"
/* RTX 3070 Laptop (GA104): 20 TPCs x 2 SMs, 128 FP32 lanes per SM. */
#define SM_COUNT 40u
#define FP32_LANES_PER_SM 128u
#define LOCAL_SIZE 256u
#define ALU_GROUPS (SM_COUNT * 64u)          /* 16 resident warps x 4 waves per SM */
#define ALU_FMA_PER_PASS 32u
#define MEM_BYTES (64u << 20)                /* per buffer, well above the 4 MiB L2 */
#define MEM_GROUPS (SM_COUNT * 32u)
#define MEM_REPEATS 8u
#define MAX_ROUNDS 1000u
#define REC_MAX (SM_COUNT * 512u)            /* most workgroups in one dispatch */
#define REC_BYTES (REC_MAX * 16u)           /* per workgroup: cycles start/end, SM, warp */
#define SMS_MAX 256u

#define CHECK(call, step, code)                                          \
    do {                                                                 \
        VkResult r_ = (call);                                            \
        if (r_ != VK_SUCCESS) {                                          \
            printf(TAG " stopped step=%s result=%d\n", step, (int)r_);   \
            return code;                                                 \
        }                                                                \
    } while (0)

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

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

struct buf {
    VkBuffer buffer;
    VkDeviceMemory memory;
    VkMemoryPropertyFlags flags;
};

/* Device-local first; host-visible as a fallback (then mem measures system
 * memory over PCIe, and the receipt says so). */
static VkResult make_buffer(VkDevice dev, const VkPhysicalDeviceMemoryProperties *props,
                            VkDeviceSize size, VkMemoryPropertyFlags first, struct buf *out)
{
    VkBufferCreateInfo bi = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkResult r = vkCreateBuffer(dev, &bi, NULL, &out->buffer);
    if (r != VK_SUCCESS)
        return r;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, out->buffer, &req);
    const VkMemoryPropertyFlags tries[2] = {
        first,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    };
    r = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    for (int t = 0; t < 2 && r != VK_SUCCESS; t++) {
        uint32_t type = find_memory_type(props, req.memoryTypeBits, tries[t]);
        if (type == UINT32_MAX)
            continue;
        VkMemoryAllocateInfo ai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = req.size,
            .memoryTypeIndex = type,
        };
        r = vkAllocateMemory(dev, &ai, NULL, &out->memory);
        if (r == VK_SUCCESS)
            out->flags = props->memoryTypes[type].propertyFlags;
        else
            printf(TAG " alloc_refused bytes=%" PRIu64 " type=%u flags=%#x result=%d\n",
                   (uint64_t)req.size, type, props->memoryTypes[type].propertyFlags, (int)r);
    }
    if (r != VK_SUCCESS)
        return r;
    return vkBindBufferMemory(dev, out->buffer, out->memory, 0);
}

struct pipe {
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkPipeline pipeline;
};

static VkResult make_pipe(VkDevice dev, const uint32_t *spv, size_t spv_bytes,
                          uint32_t bindings, uint32_t push_bytes, uint32_t local_size,
                          struct pipe *out)
{
    VkDescriptorSetLayoutBinding b[2];
    for (uint32_t i = 0; i < bindings; i++) {
        b[i] = (VkDescriptorSetLayoutBinding){
            .binding = i,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        };
    }
    VkDescriptorSetLayoutCreateInfo dsli = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = bindings,
        .pBindings = b,
    };
    VkResult r = vkCreateDescriptorSetLayout(dev, &dsli, NULL, &out->dsl);
    if (r != VK_SUCCESS)
        return r;
    VkPushConstantRange pc = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .size = push_bytes,
    };
    VkPipelineLayoutCreateInfo pli = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &out->dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pc,
    };
    r = vkCreatePipelineLayout(dev, &pli, NULL, &out->layout);
    if (r != VK_SUCCESS)
        return r;
    VkShaderModuleCreateInfo si = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spv_bytes,
        .pCode = spv,
    };
    VkShaderModule module;
    r = vkCreateShaderModule(dev, &si, NULL, &module);
    if (r != VK_SUCCESS)
        return r;
    /* Constant 0 is the group size in the shape shader; the others have none. */
    const VkSpecializationMapEntry entry = { .constantID = 0, .offset = 0, .size = 4 };
    const VkSpecializationInfo spec = {
        .mapEntryCount = 1, .pMapEntries = &entry, .dataSize = 4, .pData = &local_size,
    };
    VkComputePipelineCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = module,
            .pName = "main",
            .pSpecializationInfo = local_size ? &spec : NULL,
        },
        .layout = out->layout,
    };
    r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &out->pipeline);
    vkDestroyShaderModule(dev, module, NULL);
    return r;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median(double *v, uint32_t n)
{
    qsort(v, n, sizeof(double), cmp_double);
    return n ? v[n / 2] : 0.0;
}

static uint32_t arg_u32(int argc, char **argv, int i, uint32_t dflt, uint32_t lo, uint32_t hi)
{
    if (argc <= i)
        return dflt;
    unsigned long v = strtoul(argv[i], NULL, 10);
    return v < lo ? lo : v > hi ? hi : (uint32_t)v;
}

static uint32_t alu_groups = ALU_GROUPS;

static double alu_gflops_of(double ns, uint32_t iters)
{
    double fma = (double)alu_groups * LOCAL_SIZE * iters * ALU_FMA_PER_PASS;
    return ns > 0 ? 2.0 * fma / ns : 0.0;
}

struct sm_use {
    uint32_t sms;            /* SMs that ran a group */
    uint32_t groups_min, groups_max; /* groups per such SM */
    double cycles;           /* median over SMs: first start to last end */
    double busy;             /* mean groups resident at once per SM */
};

/* What the dispatch's records say about the SMs. */
static struct sm_use read_records(const uint32_t *rec, uint32_t groups)
{
    static uint32_t count[SMS_MAX], base[SMS_MAX];
    static int32_t first[SMS_MAX], last[SMS_MAX];
    static double held[SMS_MAX], span[SMS_MAX];
    struct sm_use u = { .groups_min = UINT32_MAX };
    memset(count, 0, sizeof(count));
    memset(held, 0, sizeof(held));
    for (uint32_t g = 0; g < groups; g++) {
        const uint32_t *r = rec + g * 4u;
        const uint32_t sm = r[2] < SMS_MAX ? r[2] : SMS_MAX - 1u;
        if (!count[sm]++) {
            base[sm] = r[0];
            first[sm] = INT32_MAX;
            last[sm] = INT32_MIN;
        }
        /* The low counter words wrap; within one dispatch the distance does not. */
        const int32_t a = (int32_t)(r[0] - base[sm]), b = (int32_t)(r[1] - base[sm]);
        first[sm] = a < first[sm] ? a : first[sm];
        last[sm] = b > last[sm] ? b : last[sm];
        held[sm] += (double)(r[1] - r[0]);
    }
    for (uint32_t sm = 0; sm < SMS_MAX; sm++) {
        if (!count[sm])
            continue;
        const double cycles = (double)last[sm] - (double)first[sm];
        u.groups_min = count[sm] < u.groups_min ? count[sm] : u.groups_min;
        u.groups_max = count[sm] > u.groups_max ? count[sm] : u.groups_max;
        u.busy += cycles > 0 ? held[sm] / cycles : 0.0;
        span[u.sms++] = cycles;
    }
    u.busy = u.sms ? u.busy / u.sms : 0.0;
    u.cycles = median(span, u.sms);
    return u;
}

struct alu_push {
    uint32_t iters;
    float seed;
};

/* One alu dispatch between two timestamps. */
static VkResult record_alu(VkCommandBuffer cmd, VkQueryPool qp, const struct pipe *pipe,
                           VkDescriptorSet set, uint32_t groups, uint32_t iters)
{
    const struct alu_push push = { iters, 0.5f };
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    VkResult r = vkBeginCommandBuffer(cmd, &bi);
    if (r != VK_SUCCESS)
        return r;
    if (qp) {
        vkCmdResetQueryPool(cmd, qp, 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout, 0, 1, &set, 0, NULL);
    vkCmdPushConstants(cmd, pipe->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    vkCmdDispatch(cmd, groups, 1, 1);
    if (qp)
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
    return vkEndCommandBuffer(cmd);
}

static void destroy_pipe(VkDevice dev, struct pipe *p)
{
    vkDestroyPipeline(dev, p->pipeline, NULL);
    vkDestroyPipelineLayout(dev, p->layout, NULL);
    vkDestroyDescriptorSetLayout(dev, p->dsl, NULL);
}

static VkResult submit_wait(VkQueue queue, const VkCommandBuffer *cmd, double *cpu_ms)
{
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = cmd,
    };
    const double t0 = now_ms();
    VkResult r = vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
    if (r == VK_SUCCESS)
        r = vkQueueWaitIdle(queue);
    *cpu_ms = now_ms() - t0;
    return r;
}

/* The same fma work in other shapes. `short_div` shortens the host proof. */
static VkResult run_shapes(VkDevice dev, VkQueue queue, VkCommandBuffer cmd, VkQueryPool qp, double ts_period,
                           VkDescriptorSet set, const uint32_t *rec, uint32_t max_local, uint32_t short_div)
{
    enum { TWO, ONE, LONG };
    static const struct {
        const char *name;
        uint32_t body, local, groups, iters;
    } shapes[] = {
        { "base", TWO, 256, SM_COUNT * 64u, 2800 },
        { "one_reg", ONE, 256, SM_COUNT * 64u, 2800 },
        { "long_loop", LONG, 256, SM_COUNT * 64u, 700 },
        { "group32", TWO, 32, SM_COUNT * 512u, 2800 },
        { "group1024", TWO, 1024, SM_COUNT * 16u, 2800 },
        { "warps1", TWO, 32, SM_COUNT, 400000 },
        { "warps4", TWO, 32, SM_COUNT * 4u, 400000 },
        { "warps16", TWO, 32, SM_COUNT * 16u, 130000 },
        { "warps48", TWO, 32, SM_COUNT * 48u, 44000 },
        { "warps48_one_reg", ONE, 32, SM_COUNT * 48u, 44000 },
    };
    for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); i++) {
        if (shapes[i].local > max_local) {
            printf(TAG " shape=%s skipped max_group=%u\n", shapes[i].name, max_local);
            continue;
        }
        const uint32_t *spv = shapes[i].body == TWO ? speed_two_spv
                              : shapes[i].body == ONE ? speed_one_spv : speed_long_spv;
        const size_t bytes = shapes[i].body == TWO ? sizeof(speed_two_spv)
                             : shapes[i].body == ONE ? sizeof(speed_one_spv) : sizeof(speed_long_spv);
        const uint32_t iters = shapes[i].iters / short_div;
        struct pipe pipe;
        VkResult r = make_pipe(dev, spv, bytes, 2, sizeof(struct alu_push), shapes[i].local, &pipe);
        if (r != VK_SUCCESS)
            return r;
        r = record_alu(cmd, qp, &pipe, set, shapes[i].groups, iters);
        /* Three runs, the fastest counts: the first also loads the shader. */
        double ns = 0, cpu_ms = 0;
        struct sm_use u = { 0 };
        for (int run = 0; run < 3 && r == VK_SUCCESS; run++) {
            r = submit_wait(queue, &cmd, &cpu_ms);
            uint64_t ts[2] = { 0, 0 };
            int gpu = 0;
            if (r != VK_SUCCESS)
                break;
            if (qp)
                gpu = vkGetQueryPoolResults(dev, qp, 0, 2, sizeof(ts), ts, 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS;
            const double t = gpu && ts[1] > ts[0] ? (double)(ts[1] - ts[0]) * ts_period : cpu_ms * 1e6;
            if (run == 0 || t < ns) {
                ns = t;
                u = read_records(rec, shapes[i].groups);
            }
        }
        destroy_pipe(dev, &pipe);
        if (r != VK_SUCCESS)
            return r;
        const double fma = (double)shapes[i].groups * shapes[i].local * iters
                           * ALU_FMA_PER_PASS * (shapes[i].body == LONG ? 4.0 : 1.0);
        const double warps = shapes[i].local / 32.0;
        printf(TAG " shape=%s group=%u groups=%u iters=%u gpu_us=%.0f alu_gflops=%.0f sm_mhz=%.0f"
               " fma_per_sm_clk=%.1f sms=%u groups_per_sm=%u..%u warps_at_once=%.1f\n",
               shapes[i].name, shapes[i].local, shapes[i].groups, iters, ns / 1e3, ns > 0 ? 2.0 * fma / ns : 0.0,
               ns > 0 ? u.cycles * 1e3 / ns : 0.0,
               u.cycles > 0 && u.sms ? fma / u.sms / u.cycles : 0.0,
               u.sms, u.groups_min, u.groups_max, u.busy * warps);
    }
    return VK_SUCCESS;
}

int main(int argc, char **argv)
{
    const uint32_t rounds = arg_u32(argc, argv, 1, 60, 1, MAX_ROUNDS);
    const uint32_t iters = arg_u32(argc, argv, 2, 2048, 16, 1u << 20);
    alu_groups = arg_u32(argc, argv, 3, ALU_GROUPS, 1, ALU_GROUPS);

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "nvk-speed-check",
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ii = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance instance;
    CHECK(vkCreateInstance(&ii, NULL, &instance), "instance", 1);

    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    uint32_t count = 1;
    VkResult er = vkEnumeratePhysicalDevices(instance, &count, &gpu);
    if (er != VK_SUCCESS && er != VK_INCOMPLETE) {
        printf(TAG " stopped step=enumerate result=%d\n", (int)er);
        return 2;
    }
    if (count == 0) {
        printf(TAG " no GPU offered to this program\n");
        return 10;
    }

    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(gpu, &props);
    VkPhysicalDeviceMemoryProperties mem_props;
    vkGetPhysicalDeviceMemoryProperties(gpu, &mem_props);
    VkQueueFamilyProperties qf[8];
    uint32_t qf_count = 8;
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &qf_count, qf);
    uint32_t family = UINT32_MAX;
    for (uint32_t i = 0; i < qf_count && family == UINT32_MAX; i++)
        if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT)
            family = i;
    if (family == UINT32_MAX) {
        printf(TAG " stopped step=queue_family families=%u\n", qf_count);
        return 3;
    }
    const uint32_t ts_bits = qf[family].timestampValidBits;
    const double ts_period = props.limits.timestampPeriod;
    printf(TAG " device name=\"%s\" vendor=%#x id=%#x ts_period_ns=%.3f ts_bits=%u rounds=%u alu_iters=%u"
           " alu_groups=%u sms_assumed=%u\n",
           props.deviceName, props.vendorID, props.deviceID, ts_period, ts_bits, rounds, iters,
           alu_groups, SM_COUNT);

    VkPhysicalDeviceShaderSMBuiltinsFeaturesNV sm_features = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_FEATURES_NV,
    };
    VkPhysicalDeviceShaderClockFeaturesKHR clock_features = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR,
        .pNext = &sm_features,
    };
    VkPhysicalDeviceFeatures2 features2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &clock_features,
    };
    vkGetPhysicalDeviceFeatures2(gpu, &features2);
    const int have_clock = clock_features.shaderSubgroupClock && sm_features.shaderSMBuiltins;
    clock_features.shaderDeviceClock = VK_FALSE;
    printf(TAG " records subgroup_clock=%u sm_builtins=%u -> %s\n", clock_features.shaderSubgroupClock,
           sm_features.shaderSMBuiltins, have_clock ? "sm_mhz and shapes" : "estimate only");
    const char *const device_exts[2] = { VK_KHR_SHADER_CLOCK_EXTENSION_NAME, VK_NV_SHADER_SM_BUILTINS_EXTENSION_NAME };

    float priority = 1.0f;
    VkDeviceQueueCreateInfo qi = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = family,
        .queueCount = 1,
        .pQueuePriorities = &priority,
    };
    VkDeviceCreateInfo di = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = have_clock ? &clock_features : NULL,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qi,
        .enabledExtensionCount = have_clock ? 2 : 0,
        .ppEnabledExtensionNames = device_exts,
    };
    VkDevice dev;
    CHECK(vkCreateDevice(gpu, &di, NULL, &dev), "device", 4);
    VkQueue queue;
    vkGetDeviceQueue(dev, family, 0, &queue);

    struct buf alu_out, src, dst;
    const VkMemoryPropertyFlags local = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    struct buf clk = { 0 };
    CHECK(make_buffer(dev, &mem_props, (VkDeviceSize)ALU_GROUPS * LOCAL_SIZE * 4u, local, &alu_out),
          "alu_buffer", 5);
    CHECK(make_buffer(dev, &mem_props, MEM_BYTES, local, &src), "src_buffer", 6);
    CHECK(make_buffer(dev, &mem_props, MEM_BYTES, local, &dst), "dst_buffer", 7);
    const uint32_t *rec_words = NULL;
    if (have_clock) {
        CHECK(make_buffer(dev, &mem_props, REC_BYTES, host, &clk), "clock_buffer", 21);
        if (!(clk.flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
            printf(TAG " stopped step=clock_buffer_not_host_visible flags=%#x\n", clk.flags);
            return 22;
        }
        void *mapped = NULL;
        CHECK(vkMapMemory(dev, clk.memory, 0, REC_BYTES, 0, &mapped), "clock_map", 23);
        rec_words = mapped;
    }
    const int vram = (src.flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
                     (dst.flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    printf(TAG " buffers mem_mib=%u each src_flags=%#x dst_flags=%#x mem=%s\n",
           MEM_BYTES >> 20, src.flags, dst.flags, vram ? "vram" : "host");

    struct pipe alu, mem;
    if (have_clock)
        CHECK(make_pipe(dev, speed_two_spv, sizeof(speed_two_spv), 2, 8, LOCAL_SIZE, &alu), "alu_pipeline", 8);
    else
        CHECK(make_pipe(dev, speed_alu_spv, sizeof(speed_alu_spv), 1, 8, 0, &alu), "alu_pipeline", 8);
    CHECK(make_pipe(dev, speed_mem_spv, sizeof(speed_mem_spv), 2, 4, 0, &mem), "mem_pipeline", 9);

    VkDescriptorPoolSize ps = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 4 };
    VkDescriptorPoolCreateInfo dpi = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 2,
        .poolSizeCount = 1,
        .pPoolSizes = &ps,
    };
    VkDescriptorPool dpool;
    CHECK(vkCreateDescriptorPool(dev, &dpi, NULL, &dpool), "descriptor_pool", 11);
    VkDescriptorSetLayout layouts[2] = { alu.dsl, mem.dsl };
    VkDescriptorSet sets[2];
    VkDescriptorSetAllocateInfo dsa = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dpool,
        .descriptorSetCount = 2,
        .pSetLayouts = layouts,
    };
    CHECK(vkAllocateDescriptorSets(dev, &dsa, sets), "descriptor_sets", 12);
    /* set 0: alu out (+ clock record), set 1: src, dst */
    VkDescriptorBufferInfo dbi[4] = {
        { .buffer = alu_out.buffer, .range = VK_WHOLE_SIZE },
        { .buffer = src.buffer, .range = VK_WHOLE_SIZE },
        { .buffer = dst.buffer, .range = VK_WHOLE_SIZE },
        { .buffer = clk.buffer, .range = VK_WHOLE_SIZE },
    };
    const uint32_t set_of[4] = { 0, 1, 1, 0 }, binding_of[4] = { 0, 0, 1, 1 };
    VkWriteDescriptorSet w[4];
    for (int i = 0; i < 4; i++) {
        w[i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = sets[set_of[i]],
            .dstBinding = binding_of[i],
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &dbi[i],
        };
    }
    vkUpdateDescriptorSets(dev, have_clock ? 4 : 3, w, 0, NULL);

    /* 4 timestamps: alu begin/end, mem begin/end. */
    VkQueryPool qp = VK_NULL_HANDLE;
    if (ts_bits) {
        VkQueryPoolCreateInfo qpi = {
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = 4,
        };
        CHECK(vkCreateQueryPool(dev, &qpi, NULL, &qp), "query_pool", 13);
    }

    VkCommandPoolCreateInfo cpi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = family,
    };
    VkCommandPool cpool;
    CHECK(vkCreateCommandPool(dev, &cpi, NULL, &cpool), "command_pool", 14);
    VkCommandBuffer cmd[2];
    VkCommandBufferAllocateInfo cba = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cpool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 2,
    };
    CHECK(vkAllocateCommandBuffers(dev, &cba, cmd), "command_buffers", 15);

    const VkMemoryBarrier barrier = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    const uint32_t vec4s = MEM_BYTES / 16u;
    const struct { uint32_t iters; float seed; } alu_push = { iters, 0.5f };

    /* cmd[0] = alu phase, cmd[1] = mem phase: separate submissions so the
     * CPU-side time of each phase is also known when timestamps are missing. */
    for (int phase = 0; phase < 2; phase++) {
        VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        CHECK(vkBeginCommandBuffer(cmd[phase], &bi), "begin", 16);
        if (qp)
            vkCmdResetQueryPool(cmd[phase], qp, (uint32_t)phase * 2u, 2);
        if (qp)
            vkCmdWriteTimestamp(cmd[phase], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, (uint32_t)phase * 2u);
        if (phase == 0) {
            vkCmdBindPipeline(cmd[0], VK_PIPELINE_BIND_POINT_COMPUTE, alu.pipeline);
            vkCmdBindDescriptorSets(cmd[0], VK_PIPELINE_BIND_POINT_COMPUTE, alu.layout, 0, 1, &sets[0], 0, NULL);
            vkCmdPushConstants(cmd[0], alu.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(alu_push), &alu_push);
            vkCmdDispatch(cmd[0], alu_groups, 1, 1);
        } else {
            vkCmdBindPipeline(cmd[1], VK_PIPELINE_BIND_POINT_COMPUTE, mem.pipeline);
            vkCmdBindDescriptorSets(cmd[1], VK_PIPELINE_BIND_POINT_COMPUTE, mem.layout, 0, 1, &sets[1], 0, NULL);
            vkCmdPushConstants(cmd[1], mem.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &vec4s);
            for (uint32_t k = 0; k < MEM_REPEATS; k++) {
                if (k)
                    vkCmdPipelineBarrier(cmd[1], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, NULL, 0, NULL);
                vkCmdDispatch(cmd[1], MEM_GROUPS, 1, 1);
            }
        }
        if (qp)
            vkCmdWriteTimestamp(cmd[phase], VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, (uint32_t)phase * 2u + 1u);
        CHECK(vkEndCommandBuffer(cmd[phase]), "end", 17);
    }

    double *gflops = calloc(rounds, sizeof(double));
    double *gbps = calloc(rounds, sizeof(double));
    double *real_mhz = calloc(rounds, sizeof(double));
    if (!gflops || !gbps || !real_mhz) {
        printf(TAG " stopped step=calloc\n");
        return 18;
    }
    const double start = now_ms();
    for (uint32_t round = 0; round < rounds; round++) {
        double cpu_ms[2];
        for (int phase = 0; phase < 2; phase++) {
            VkSubmitInfo si = {
                .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                .commandBufferCount = 1,
                .pCommandBuffers = &cmd[phase],
            };
            double t0 = now_ms();
            CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE), "submit", 19);
            CHECK(vkQueueWaitIdle(queue), "wait_idle", 20);
            cpu_ms[phase] = now_ms() - t0;
        }
        uint64_t ts[4] = { 0, 0, 0, 0 };
        int have_ts = 0;
        if (qp) {
            VkResult qr = vkGetQueryPoolResults(dev, qp, 0, 4, sizeof(ts), ts, sizeof(uint64_t),
                                                VK_QUERY_RESULT_64_BIT);
            have_ts = qr == VK_SUCCESS && ts[1] > ts[0] && ts[3] > ts[2];
        }
        double alu_ns = have_ts ? (double)(ts[1] - ts[0]) * ts_period : cpu_ms[0] * 1e6;
        double mem_ns = have_ts ? (double)(ts[3] - ts[2]) * ts_period : cpu_ms[1] * 1e6;
        gflops[round] = alu_gflops_of(alu_ns, iters);
        double bytes = 2.0 * (double)MEM_BYTES * MEM_REPEATS;
        gbps[round] = mem_ns > 0 ? bytes / mem_ns : 0.0;
        double mhz = gflops[round] * 1e3 / (2.0 * SM_COUNT * FP32_LANES_PER_SM);
        real_mhz[round] = rec_words && alu_ns > 0 ? read_records(rec_words, alu_groups).cycles * 1e3 / alu_ns : 0.0;
        double per_clk = real_mhz[round] > 0 ? gflops[round] * 1e3 / (2.0 * SM_COUNT * real_mhz[round]) : 0.0;
        printf(TAG " round=%u t_ms=%.0f clock=%s alu_gpu_us=%.0f alu_gflops=%.0f sm_mhz_est=%.0f"
               " sm_mhz=%.0f fma_per_sm_clk=%.1f mem_gpu_us=%.0f mem_gbps=%.1f alu_cpu_ms=%.2f mem_cpu_ms=%.2f\n",
               round, now_ms() - start, have_ts ? "gpu" : "cpu", alu_ns / 1e3, gflops[round], mhz,
               real_mhz[round], per_clk, mem_ns / 1e3, gbps[round], cpu_ms[0], cpu_ms[1]);
    }

    /* The values must be used, or a future compiler could drop the FMAs. */
    double gmax = 0, bmax = 0;
    for (uint32_t i = 0; i < rounds; i++) {
        gmax = gflops[i] > gmax ? gflops[i] : gmax;
        bmax = gbps[i] > bmax ? gbps[i] : bmax;
    }
    double cmax = 0;
    for (uint32_t i = 0; i < rounds; i++)
        cmax = real_mhz[i] > cmax ? real_mhz[i] : cmax;
    double cmed = median(real_mhz, rounds), cmin = real_mhz[0];
    printf(TAG " clock rounds=%u sm_mhz_min=%.0f med=%.0f max=%.0f%s\n", rounds, cmin, cmed, cmax,
           rec_words ? "" : " (no SM records)");
    double gmed = median(gflops, rounds), bmed = median(gbps, rounds);
    double gmin = gflops[0], bmin = gbps[0]; /* median() sorted both arrays */
    printf(TAG " summary rounds=%u secs=%.1f alu_gflops_min=%.0f med=%.0f max=%.0f sm_mhz_est_med=%.0f max=%.0f"
           " mem_gbps_min=%.1f med=%.1f max=%.1f mem=%s\n",
           rounds, (now_ms() - start) / 1e3, gmin, gmed, gmax,
           gmed * 1e3 / (2.0 * SM_COUNT * FP32_LANES_PER_SM), gmax * 1e3 / (2.0 * SM_COUNT * FP32_LANES_PER_SM),
           bmin, bmed, bmax, vram ? "vram" : "host");
    printf(TAG " reference rtx3070_laptop boost_mhz=1290..1620 (by laptop power) fp32_tflops_at_1620=16.6"
           " mem_peak_gbps=448 (14 Gbps x 256 bit)\n");

    if (rec_words && ts_bits)
        CHECK(run_shapes(dev, queue, cmd[0], qp, ts_period, sets[0], rec_words,
                         props.limits.maxComputeWorkGroupInvocations < props.limits.maxComputeWorkGroupSize[0]
                             ? props.limits.maxComputeWorkGroupInvocations
                             : props.limits.maxComputeWorkGroupSize[0],
                         props.vendorID == 0x10de ? 1 : 100), "shapes", 24);

    free(gflops);
    free(gbps);
    free(real_mhz);
    if (rec_words)
        vkUnmapMemory(dev, clk.memory);
    vkDestroyCommandPool(dev, cpool, NULL);
    if (qp)
        vkDestroyQueryPool(dev, qp, NULL);
    vkDestroyDescriptorPool(dev, dpool, NULL);
    struct pipe *pipes[2] = { &alu, &mem };
    for (int i = 0; i < 2; i++) {
        vkDestroyPipeline(dev, pipes[i]->pipeline, NULL);
        vkDestroyPipelineLayout(dev, pipes[i]->layout, NULL);
        vkDestroyDescriptorSetLayout(dev, pipes[i]->dsl, NULL);
    }
    struct buf *bufs[4] = { &alu_out, &src, &dst, &clk };
    for (int i = 0; i < (rec_words ? 4 : 3); i++) {
        vkDestroyBuffer(dev, bufs[i]->buffer, NULL);
        vkFreeMemory(dev, bufs[i]->memory, NULL);
    }
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(instance, NULL);
    printf(TAG " complete\n");
    return 0;
}
