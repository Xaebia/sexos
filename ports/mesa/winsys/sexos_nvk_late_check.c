// SPDX-License-Identifier: MIT
/*
 * Late steering, measured: how old is the mouse movement in a picture when Display
 * starts to draw it, with the camera taken when the frame is recorded (as games do)
 * and with it taken by the GPU when it starts on the frame (sexos_nvk_late.h).
 *
 * Up to QUEUED frames are recorded and submitted ahead, as in a game that keeps the
 * GPU full. In a latched frame both samples are known: the one the CPU had when it
 * recorded the frame ("early") and the one the GPU took ("late"). Both ages end at
 * the same moment of the same picture, so the comparison is paired. Phases:
 *   latch=0          the camera is the early sample; no latch in the frame
 *   latch=1          the camera is the late sample
 * each with light frames and with frames of about 10 ms of GPU work, then latched
 * frames on Shell's own page for 15 s, for real mouse movement over the window.
 *
 * source=synthetic: a helper thread makes a sample every millisecond with the time it
 * was made, so mouse, USB and Shell are not in those numbers. source=shell: the stamp
 * is Shell's, when it took the event; the mouse's own report interval and USB are not
 * in it. No number holds the panel: "shown" is Display's answer that it draws this
 * picture from now on, before the scan-out and the pixels' own response.
 *
 * Every finished picture is checked: the bar must stand where the frame's own sample
 * puts it (bar_err, in pixels), and after_submit counts the frames whose sample did
 * not exist yet when vkQueueSubmit returned: those were steered after being queued.
 *
 * Exit: 0 pass, 10 no GPU offered, other values name the failing step. The shaders are
 * next to this file (gen_late_check_spv.sh). With -DSEXOS_NVK_LATE_HOST it builds
 * against any Vulkan loader with a model of the window; the host's times mean nothing.
 */
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>

#include "sexos_nvk_late.h"
#include "sexos_nvk_late_check_spv.h"
#include "sexos_nvk_platform.h"

#ifdef SEXOS_NVK_LATE_HOST
#define PHASE_MS 1500u
#define SHELL_MS 0u
uint64_t sexos_nvk_platform_now_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000u + (uint64_t)t.tv_nsec / 1000000u;
}
void sexos_nvk_platform_yield(void) { nanosleep(&(struct timespec){ .tv_nsec = 50000 }, NULL); }
const void *sexos_nvk_platform_late_page(void) { return NULL; }
static uint64_t host_shown_at;
bool sexos_nvk_window_open(const char *title, uint32_t *w, uint32_t *h)
{
    (void)title;
    *w = 480;
    *h = 270;
    return true;
}
bool sexos_nvk_window_shown(void) { return sexos_nvk_platform_now_ms() >= host_shown_at; }
int32_t sexos_nvk_window_show_bgra(const uint32_t *p, uint32_t w, uint32_t h)
{
    (void)p, (void)w, (void)h;
    if (!sexos_nvk_window_shown())
        return 0;
    host_shown_at = sexos_nvk_platform_now_ms() + 8;
    return 1;
}
void sexos_nvk_window_close(void) { }
#else
#define PHASE_MS 4000u
#define SHELL_MS 15000u
#include "sexos_nvk_pdx.h"
const struct sexos_nvk_service *sexos_nvk_service_get(void)
{
    return sexos_nvk_pdx_service();
}
#endif

#define QUEUED 3u
#define INSTANCES (2u + 64u * 48u)
#define MAX_W 1920u
#define MAX_H 1080u
#define MAX_SHOWN 8192u
#define BAR UINT32_C(0xffff00ff)

struct push {
    uint32_t slot;
    float aspect;
    uint32_t work;
};

/* What the frame was steered by: the shaders' struct Frame. */
struct steer {
    int32_t dx;
    uint32_t seq;
    uint32_t tsc[2];
};

struct buffer {
    VkBuffer buffer;
    VkDeviceMemory memory;
    void *map;
};

struct slot {
    VkCommandBuffer cmd;
    VkFence fence;
    struct buffer picture;
    struct buffer result; /* one struct steer, copied out by the GPU */
    struct sexos_nvk_late_sample early;
    uint32_t head_submitted; /* the mirror's head after vkQueueSubmit returned */
    bool latched;
};

static VkDevice device;
static VkQueue queue;
static VkPhysicalDeviceMemoryProperties mem_props;
static VkImage color, depth;
static VkImageView color_view, depth_view;
static struct buffer mirror_buf, frames_buf;
static struct sexos_nvk_late_page *mirror;
static VkDescriptorSet set;
static VkPipelineLayout layout;
static VkPipeline latch_pipe, draw_pipe;
static struct slot slots[QUEUED];
static uint32_t W, H;

#define STOP(code, step, result)                                                  \
    do {                                                                          \
        printf("[nvk.late] stopped step=%s result=%d\n", step, (int)(result));    \
        exit(code);                                                               \
    } while (0)
#define NEED(code, step, call)                                                    \
    do {                                                                          \
        VkResult need_result = (call);                                            \
        if (need_result != VK_SUCCESS)                                            \
            STOP(code, step, need_result);                                        \
    } while (0)

/* ── The synthetic mouse and the copier ─────────────────────────────────── */

static struct sexos_nvk_late_page synthetic;
static atomic_bool synthetic_on, helper_stop;

/* Copies samples while the main thread is busy; games would start one too. */
static void *helper(void *arg)
{
    struct sexos_nvk_late_sample s = {0};
    while (!atomic_load(&helper_stop)) {
        if (atomic_load(&synthetic_on)) {
            s.seq++;
            s.dx += 4;
            s.tsc = __builtin_ia32_rdtsc();
            sexos_nvk_late_put(&synthetic, &s);
        }
        sexos_nvk_late_pump();
        nanosleep(&(struct timespec){ .tv_nsec = 1000000 }, NULL);
    }
    return arg;
}

/* ── Vulkan set-up ──────────────────────────────────────────────────────── */

static uint32_t memory_type(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid)
{
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; i++) {
        VkMemoryPropertyFlags have = mem_props.memoryTypes[i].propertyFlags;
        if ((bits & (1u << i)) && (have & want) == want && !(have & avoid))
            return i;
    }
    return UINT32_MAX;
}

static uint32_t local_type(uint32_t bits)
{
    uint32_t t = memory_type(bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    return t != UINT32_MAX ? t : memory_type(bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
}

static struct buffer make_buffer(VkDeviceSize size, VkBufferUsageFlags usage, bool host)
{
    struct buffer b = {0};
    VkBufferCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size, .usage = usage,
    };
    NEED(20, "buffer", vkCreateBuffer(device, &info, NULL, &b.buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device, b.buffer, &req);
    VkMemoryAllocateInfo alloc = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = host ? memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0)
                                : local_type(req.memoryTypeBits),
    };
    NEED(21, "buffer_memory", vkAllocateMemory(device, &alloc, NULL, &b.memory));
    NEED(22, "buffer_bind", vkBindBufferMemory(device, b.buffer, b.memory, 0));
    if (host) {
        NEED(23, "buffer_map", vkMapMemory(device, b.memory, 0, VK_WHOLE_SIZE, 0, &b.map));
        memset(b.map, 0, size);
    }
    return b;
}

static VkImageView make_target(VkFormat format, VkImageUsageFlags usage, VkImageAspectFlags aspect, VkImage *image)
{
    VkImageCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = format,
        .extent = { W, H, 1 },
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .usage = usage,
    };
    NEED(24, "image", vkCreateImage(device, &info, NULL, image));
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(device, *image, &req);
    VkMemoryAllocateInfo alloc = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = local_type(req.memoryTypeBits),
    };
    VkDeviceMemory memory;
    NEED(25, "image_memory", vkAllocateMemory(device, &alloc, NULL, &memory));
    NEED(26, "image_bind", vkBindImageMemory(device, *image, memory, 0));
    VkImageViewCreateInfo view = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = *image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = format,
        .subresourceRange = { aspect, 0, 1, 0, 1 },
    };
    VkImageView out;
    NEED(27, "image_view", vkCreateImageView(device, &view, NULL, &out));
    return out;
}

static VkPipelineShaderStageCreateInfo stage(VkShaderStageFlagBits bit, const uint32_t *code, size_t bytes)
{
    VkShaderModuleCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = bytes, .pCode = code,
    };
    VkShaderModule module;
    NEED(28, "shader", vkCreateShaderModule(device, &info, NULL, &module));
    return (VkPipelineShaderStageCreateInfo){
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = bit, .module = module, .pName = "main",
    };
}

static void make_pipelines(void)
{
    const VkShaderStageFlags all = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    VkDescriptorSetLayoutBinding binds[2] = {
        { 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, all, NULL },
        { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, all, NULL },
    };
    VkDescriptorSetLayoutCreateInfo set_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 2, .pBindings = binds,
    };
    VkDescriptorSetLayout set_layout;
    NEED(30, "set_layout", vkCreateDescriptorSetLayout(device, &set_info, NULL, &set_layout));
    VkPushConstantRange range = { all, 0, sizeof(struct push) };
    VkPipelineLayoutCreateInfo layout_info = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &set_layout,
        .pushConstantRangeCount = 1, .pPushConstantRanges = &range,
    };
    NEED(31, "layout", vkCreatePipelineLayout(device, &layout_info, NULL, &layout));
    VkDescriptorPoolSize pool_size = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 };
    VkDescriptorPoolCreateInfo pool_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &pool_size,
    };
    VkDescriptorPool pool;
    NEED(32, "pool", vkCreateDescriptorPool(device, &pool_info, NULL, &pool));
    VkDescriptorSetAllocateInfo set_alloc = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &set_layout,
    };
    NEED(33, "set", vkAllocateDescriptorSets(device, &set_alloc, &set));
    VkDescriptorBufferInfo infos[2] = {
        { mirror_buf.buffer, 0, VK_WHOLE_SIZE }, { frames_buf.buffer, 0, VK_WHOLE_SIZE },
    };
    VkWriteDescriptorSet writes[2];
    for (uint32_t i = 0; i < 2; i++)
        writes[i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = i,
            .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &infos[i],
        };
    vkUpdateDescriptorSets(device, 2, writes, 0, NULL);

    VkComputePipelineCreateInfo latch = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = stage(VK_SHADER_STAGE_COMPUTE_BIT, late_comp_spv, sizeof late_comp_spv),
        .layout = layout,
    };
    NEED(34, "latch_pipeline", vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &latch, NULL, &latch_pipe));

    VkPipelineShaderStageCreateInfo stages[2] = {
        stage(VK_SHADER_STAGE_VERTEX_BIT, late_vert_spv, sizeof late_vert_spv),
        stage(VK_SHADER_STAGE_FRAGMENT_BIT, late_frag_spv, sizeof late_frag_spv),
    };
    VkPipelineVertexInputStateCreateInfo vertex = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
    VkPipelineInputAssemblyStateCreateInfo assembly = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };
    VkViewport viewport = { 0, 0, (float)W, (float)H, 0, 1 };
    VkRect2D scissor = { { 0, 0 }, { W, H } };
    VkPipelineViewportStateCreateInfo view = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1, .pViewports = &viewport, .scissorCount = 1, .pScissors = &scissor,
    };
    VkPipelineRasterizationStateCreateInfo raster = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE, .lineWidth = 1,
    };
    VkPipelineMultisampleStateCreateInfo samples = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    VkPipelineDepthStencilStateCreateInfo ds = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_TRUE, .depthWriteEnable = VK_TRUE, .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
    };
    VkPipelineColorBlendAttachmentState blend_att = { .colorWriteMask = 0xf };
    VkPipelineColorBlendStateCreateInfo blend = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1, .pAttachments = &blend_att,
    };
    VkFormat color_format = VK_FORMAT_B8G8R8A8_UNORM;
    VkPipelineRenderingCreateInfo rendering = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = 1, .pColorAttachmentFormats = &color_format,
        .depthAttachmentFormat = VK_FORMAT_D32_SFLOAT,
    };
    VkGraphicsPipelineCreateInfo draw = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &rendering,
        .stageCount = 2, .pStages = stages,
        .pVertexInputState = &vertex, .pInputAssemblyState = &assembly, .pViewportState = &view,
        .pRasterizationState = &raster, .pMultisampleState = &samples, .pDepthStencilState = &ds,
        .pColorBlendState = &blend, .layout = layout,
    };
    NEED(35, "draw_pipeline", vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &draw, NULL, &draw_pipe));
}

/* ── One frame ──────────────────────────────────────────────────────────── */

static void image_barrier(VkCommandBuffer cmd, VkImage image, VkImageAspectFlags aspect,
                          VkImageLayout from, VkImageLayout to, VkAccessFlags src, VkAccessFlags dst,
                          VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage)
{
    VkImageMemoryBarrier b = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = src, .dstAccessMask = dst, .oldLayout = from, .newLayout = to,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = image, .subresourceRange = { aspect, 0, 1, 0, 1 },
    };
    vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, NULL, 0, NULL, 1, &b);
}

static void memory_barrier(VkCommandBuffer cmd, VkAccessFlags src, VkAccessFlags dst,
                           VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage)
{
    VkMemoryBarrier b = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = src, .dstAccessMask = dst };
    vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 1, &b, 0, NULL, 0, NULL);
}

static void record(uint32_t index, bool latch, uint32_t work)
{
    struct slot *s = &slots[index];
    VkCommandBuffer cmd = s->cmd;
    VkCommandBufferBeginInfo begin = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    NEED(40, "begin", vkBeginCommandBuffer(cmd, &begin));
    struct push push = { index, (float)W / (float)H, work };
    vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                       0, sizeof push, &push);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, NULL);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &set, 0, NULL);

    /* What the CPU knows now. A latched frame replaces it when the GPU gets here;
     * waiting for the frame before (its picture shares the targets) keeps the latch
     * from running while that one still draws. */
    struct steer early = { s->early.dx, s->early.seq, { (uint32_t)s->early.tsc, (uint32_t)(s->early.tsc >> 32) } };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0, NULL, 0, NULL);
    vkCmdUpdateBuffer(cmd, frames_buf.buffer, index * sizeof early, sizeof early, &early);
    memory_barrier(cmd, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT);
    if (latch) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, latch_pipe);
        vkCmdDispatch(cmd, 1, 1, 1);
        memory_barrier(cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT);
    }

    image_barrier(cmd, color, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                  0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                  VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
    image_barrier(cmd, depth, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                  0, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                  VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT);
    VkRenderingAttachmentInfo color_att = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = color_view,
        .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
    };
    VkRenderingAttachmentInfo depth_att = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = depth_view,
        .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .clearValue = { .depthStencil = { 1.0f, 0 } },
    };
    VkRenderingInfo rendering = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = { { 0, 0 }, { W, H } }, .layerCount = 1,
        .colorAttachmentCount = 1, .pColorAttachments = &color_att, .pDepthAttachment = &depth_att,
    };
    vkCmdBeginRendering(cmd, &rendering);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, draw_pipe);
    vkCmdDraw(cmd, 36, INSTANCES, 0, 0);
    vkCmdEndRendering(cmd);

    image_barrier(cmd, color, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                  VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                  VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkBufferImageCopy copy = { .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, .imageExtent = { W, H, 1 } };
    vkCmdCopyImageToBuffer(cmd, color, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, s->picture.buffer, 1, &copy);
    VkBufferCopy steer = { index * sizeof(struct steer), 0, sizeof(struct steer) };
    vkCmdCopyBuffer(cmd, frames_buf.buffer, s->result.buffer, 1, &steer);
    memory_barrier(cmd, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT);
    NEED(41, "end", vkEndCommandBuffer(cmd));
}

/* Where the bar's middle must be, in pixels, for a camera steered by `dx`. */
static double bar_column(int32_t dx)
{
    double yaw = 0.35 * sin((double)(float)dx / 400.0);
    return (tan(yaw) * 1.5 * (double)H / (double)W * 0.5 + 0.5) * (double)W;
}

/* How far the bar in the finished picture is from there; W when it is not there. */
static double bar_error(const uint32_t *px, int32_t dx)
{
    const uint32_t *row = px + (size_t)(H / 2u) * W;
    double sum = 0, n = 0;
    for (uint32_t x = 0; x < W; x++)
        if (row[x] == BAR) {
            sum += x + 0.5;
            n++;
        }
    return n ? fabs(sum / n - bar_column(dx)) : (double)W;
}

/* ── A phase: frames for a while, ages of what was shown ────────────────── */

struct ages {
    uint64_t early[MAX_SHOWN], late[MAX_SHOWN];
    uint32_t count;
};
static struct ages ages;
static double tsc_per_ms;

/* The picture Display was last given and has not taken yet. */
static struct { bool on; uint64_t early, late; bool moved; } pending;

static void watch_display(void)
{
    if (!pending.on || !sexos_nvk_window_shown())
        return;
    uint64_t now = __builtin_ia32_rdtsc();
    pending.on = false;
    if (pending.moved && ages.count < MAX_SHOWN) {
        ages.early[ages.count] = now - pending.early;
        ages.late[ages.count++] = now - pending.late;
    }
}

static int by_size(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static double rank_ms(const uint64_t *sorted, uint32_t percent)
{
    return ages.count ? (double)sorted[(uint64_t)(ages.count - 1u) * percent / 100u] / tsc_per_ms : 0.0;
}

struct outcome {
    double fps, early_ms, late_ms, bar_err;
    uint32_t shown, after_submit, frames;
    bool closed;
};

static void wait_slot(struct slot *s)
{
    VkResult r;
    while ((r = vkGetFenceStatus(device, s->fence)) == VK_NOT_READY) {
        sexos_nvk_late_pump();
        watch_display();
        sexos_nvk_platform_yield();
    }
    if (r != VK_SUCCESS)
        STOP(42, "frame", r);
}

static struct outcome phase(const char *load, const char *source, bool latch, uint32_t work, uint64_t ms, bool show)
{
    struct outcome o = {0};
    ages.count = 0;
    pending.on = false;
    uint32_t last_seq = mirror->head;
    const uint64_t start = sexos_nvk_platform_now_ms();
    uint32_t begun = 0, done = 0;
    for (;;) {
        bool more = !o.closed && sexos_nvk_platform_now_ms() - start < ms;
        if (!more && done == begun)
            break;
        if (begun - done == QUEUED || !more) {
            struct slot *s = &slots[done++ % QUEUED];
            wait_slot(s);
            struct steer used;
            memcpy(&used, s->result.map, sizeof used);
            double err = bar_error(s->picture.map, used.dx);
            if (err > o.bar_err)
                o.bar_err = err;
            /* Sequence numbers only grow, so this is "newer than at submit". */
            if (s->latched && used.seq != s->early.seq && (int32_t)(used.seq - s->head_submitted) > 0)
                o.after_submit++;
            if (show) {
                watch_display();
                int32_t rc = sexos_nvk_window_show_bgra(s->picture.map, W, H);
                if (rc < 0)
                    o.closed = true;
                if (rc > 0) {
                    pending.on = true;
                    pending.early = s->early.tsc;
                    pending.late = (uint64_t)used.tsc[1] << 32 | used.tsc[0];
                    /* An age means something only while the mouse moves. */
                    pending.moved = s->early.seq && used.seq != last_seq;
                    last_seq = used.seq;
                }
            }
            continue;
        }
        struct slot *s = &slots[begun % QUEUED];
        s->latched = latch;
        if (!sexos_nvk_late_newest(mirror, &s->early))
            memset(&s->early, 0, sizeof s->early);
        record(begun % QUEUED, latch, work);
        NEED(43, "fence", vkResetFences(device, 1, &s->fence));
        VkSubmitInfo submit = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &s->cmd };
        NEED(44, "submit", vkQueueSubmit(queue, 1, &submit, s->fence));
        s->head_submitted = __atomic_load_n(&mirror->head, __ATOMIC_RELAXED);
        begun++;
    }
    uint64_t took = sexos_nvk_platform_now_ms() - start;
    o.frames = done;
    o.fps = took ? (double)done * 1000.0 / (double)took : 0;
    if (!load)
        return o;
    qsort(ages.early, ages.count, sizeof ages.early[0], by_size);
    qsort(ages.late, ages.count, sizeof ages.late[0], by_size);
    o.shown = ages.count;
    o.early_ms = rank_ms(ages.early, 50);
    o.late_ms = rank_ms(ages.late, 50);
    printf("[nvk.late] load=%s source=%s latch=%d frames=%u fps=%.1f measured=%u recorded_ms=%.2f recorded_p95=%.2f "
           "used_ms=%.2f used_p95=%.2f after_submit=%u bar_err=%.2f\n",
           load, source, latch, o.frames, o.fps, o.shown, o.early_ms, rank_ms(ages.early, 95),
           o.late_ms, rank_ms(ages.late, 95), o.after_submit, o.bar_err);
    fflush(stdout);
    return o;
}

int main(void)
{
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "nvk-late-check", .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo iinfo = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
    VkInstance instance;
    NEED(1, "instance", vkCreateInstance(&iinfo, NULL, &instance));
    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    uint32_t count = 1;
    VkResult r = vkEnumeratePhysicalDevices(instance, &count, &gpu);
    if (r != VK_SUCCESS && r != VK_INCOMPLETE)
        STOP(2, "enumerate", r);
    if (!count) {
        printf("[nvk.late] no GPU offered to this program\n");
        return 10;
    }
    vkGetPhysicalDeviceMemoryProperties(gpu, &mem_props);
    float priority = 1.0f;
    VkDeviceQueueCreateInfo qinfo = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1, .pQueuePriorities = &priority,
    };
    VkPhysicalDeviceVulkan13Features features = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .dynamicRendering = VK_TRUE,
    };
    VkDeviceCreateInfo dinfo = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &features, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qinfo,
    };
    NEED(3, "device", vkCreateDevice(gpu, &dinfo, NULL, &device));
    vkGetDeviceQueue(device, 0, 0, &queue);

    if (!sexos_nvk_window_open("Late steering", &W, &H) || !W || !H)
        STOP(4, "window_open", 0);
    W = W > MAX_W ? MAX_W : W;
    H = H > MAX_H ? MAX_H : H;

    color_view = make_target(VK_FORMAT_B8G8R8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                             VK_IMAGE_ASPECT_COLOR_BIT, &color);
    depth_view = make_target(VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, &depth);
    mirror_buf = make_buffer(SEXOS_NVK_LATE_BYTES, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
    mirror = mirror_buf.map;
    frames_buf = make_buffer(QUEUED * sizeof(struct steer), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                             VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false);
    make_pipelines();
    VkCommandPoolCreateInfo pinfo = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
    };
    VkCommandPool pool;
    NEED(5, "command_pool", vkCreateCommandPool(device, &pinfo, NULL, &pool));
    for (uint32_t i = 0; i < QUEUED; i++) {
        VkCommandBufferAllocateInfo cinfo = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool, .commandBufferCount = 1,
        };
        VkFenceCreateInfo finfo = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        NEED(6, "command_buffer", vkAllocateCommandBuffers(device, &cinfo, &slots[i].cmd));
        NEED(7, "fence", vkCreateFence(device, &finfo, NULL, &slots[i].fence));
        slots[i].picture = make_buffer((VkDeviceSize)W * H * 4u, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
        slots[i].result = make_buffer(sizeof(struct steer), VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
    }

    pthread_t copier;
    sexos_nvk_late_attach_from(&synthetic, mirror);
    atomic_store(&synthetic_on, true);
    if (pthread_create(&copier, NULL, helper, NULL))
        STOP(8, "helper_thread", 0);

    /* The clock's rate, and the work that makes a frame take about 10 ms. */
    uint64_t t0 = __builtin_ia32_rdtsc(), m0 = sexos_nvk_platform_now_ms();
    uint32_t work = 1;
    while (work < 1u << 20) {
        struct outcome o = phase(NULL, NULL, false, work, 100, false);
        if (o.fps < 100.0)
            break;
        work *= o.fps > 400.0 ? 4u : 2u;
    }
    while (sexos_nvk_platform_now_ms() - m0 < 500)
        sexos_nvk_platform_yield();
    tsc_per_ms = (double)(__builtin_ia32_rdtsc() - t0) / (double)(sexos_nvk_platform_now_ms() - m0);
    printf("[nvk.late] size=%ux%u queued=%u heavy_work=%u tsc_per_ms=%.0f\n", W, H, QUEUED, work, tsc_per_ms);

    struct outcome o[4];
    bool closed = false, ok = true;
    for (int i = 0; i < 4 && !closed; i++) {
        o[i] = phase(i < 2 ? "light" : "heavy", "synthetic", i & 1, i < 2 ? 0 : work, PHASE_MS, true);
        closed = o[i].closed;
        ok = ok && o[i].bar_err < 1.5 && o[i].shown > 0;
    }
    /* The latch must have given queued frames newer samples than they were made with. */
    ok = ok && !closed && o[3].after_submit > o[3].frames / 2u && o[3].late_ms < o[3].early_ms;

    /* Shell's page. Its times are zero and measured=0 when no mouse moved here. */
    atomic_store(&synthetic_on, false);
    sexos_nvk_late_attach(NULL);
    memset(mirror, 0, SEXOS_NVK_LATE_BYTES);
    bool page = sexos_nvk_late_attach(mirror);
    if (page && !closed && SHELL_MS) {
        struct outcome s = phase("heavy", "shell", true, work, SHELL_MS, true);
        ok = ok && s.bar_err < 1.5;
    }
    atomic_store(&helper_stop, true);
    pthread_join(copier, NULL);
    sexos_nvk_late_attach(NULL);
    if (!closed)
        printf("[nvk.late] complete ok=%d page=%d light_ms=%.2f->%.2f heavy_ms=%.2f->%.2f heavy_fps=%.1f->%.1f\n", ok, page,
               o[0].late_ms, o[1].late_ms, o[2].late_ms, o[3].late_ms, o[2].fps, o[3].fps);
    fflush(stdout);
    sexos_nvk_window_close();
    vkDeviceWaitIdle(device);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    return closed ? 45 : ok ? 0 : 46;
}
