// SPDX-License-Identifier: MIT
/*
 * TTU probe for Mesa NVK on SexOS (R2: learn the RTX 3070's BVH format).
 *
 * The RT cores' tree traversal unit (TTU) is driven by five instructions
 * (TTUOPEN, TTUST, TTUGO, TTULD, TTUMACROFUSE; upstream Mesa 45929).  What
 * nobody has published is the BVH node format the Ampere TTU reads.  This
 * program asks the hardware directly: a plain compute shader (no ray-query
 * extension needed) declares `shared uvec4 nvk_ttu[64]`, and NVK's probe pass
 * (nvk_nir_lower_ttu_probe.c) turns its stores into TTU input slots and its
 * loads into TTU output slots.  Every invocation runs one TTU transaction
 * with its own inputs and writes back the raw outputs.
 *
 * Cases, safest first:
 *   noroot   Upstream's protocol test: no root node (slot 0x20 never
 *            written).  Every lane must read 0xffffffff x4 at slot 0x30
 *            ("no hit").  PASS here means the TTU protocol works on SM86.
 *   blas     Root = the triangle BLAS root node of the Blackwell image from
 *            upstream MR 43624, rays on a grid over the triangle.
 *   tlas     Root = the Blackwell TLAS (one identity instance of that BLAS).
 *   aabb     Root = the Blackwell TLAS pointing at the AABB BLAS.
 * Per lane the program prints the event class (slot 0x30 word 1 & 0xfe000000)
 * and t, and the first lanes in full (24 words).  If Ampere reads the
 * Blackwell format, lanes inside the triangle report a hit class and
 * t = 1.0.  Otherwise the error words (0xe00000XX) and the continuation
 * words say where the TTU stopped, which is the next step's input.
 *
 * Output lines start "[nvk.ttu]".  "[nvk.ttu] complete" at the end.
 * Exit: 0 done (the data is the result), 10 no GPU, 12 noroot failed (the
 * protocol differs on this GPU; later cases still run), other values name
 * the failing step.
 *
 * With -DSEXOS_NVK_TTU_HOST it builds against any Vulkan loader.  On a
 * driver without the probe pass (lavapipe) the shader only uses shared
 * memory, so every output is 0: that checks the plumbing, nothing else.
 */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "sexos_nvk_ttu_check_data.h"

#ifndef SEXOS_NVK_TTU_HOST
#include "sexos_nvk_pdx.h"

const struct sexos_nvk_service *sexos_nvk_service_get(void)
{
    return sexos_nvk_pdx_service();
}
#endif

#define STOP(code, step, result)                                               \
    do {                                                                       \
        printf("[nvk.ttu] stopped step=%s result=%d\n", step, (int)(result));  \
        return code;                                                           \
    } while (0)

#define CHECK(code, step, expr)                                                \
    do {                                                                       \
        VkResult r_ = (expr);                                                  \
        if (r_ != VK_SUCCESS)                                                  \
            STOP(code, step, r_);                                              \
    } while (0)

#define LANES 32u

/* Must match struct Lane in sexos_nvk_ttu_check.comp (std430). */
struct lane {
    uint32_t in[5][4];  /* slots 0x00, 0x04, 0x05, 0x08, 0x20 */
    uint32_t out[6][4]; /* slots 0x30, 0x31, 0x32, 0x38, 0x3c, 0x3d */
};
static const char *const out_names[6] = { "30", "31", "32", "38", "3c", "3d" };

struct buffer {
    VkBuffer buffer;
    VkDeviceMemory memory;
    void *map;
    VkDeviceAddress address;
};

static uint32_t find_memory_type(const VkPhysicalDeviceMemoryProperties *mem,
                                 uint32_t type_bits, VkMemoryPropertyFlags want)
{
    for (uint32_t i = 0; i < mem->memoryTypeCount; i++) {
        if ((type_bits & (1u << i)) && (mem->memoryTypes[i].propertyFlags & want) == want)
            return i;
    }
    return UINT32_MAX;
}

static VkResult make_buffer(VkDevice device, const VkPhysicalDeviceMemoryProperties *mem_props,
                            VkDeviceSize size, VkBufferUsageFlags usage, struct buffer *out)
{
    VkBufferCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkResult r = vkCreateBuffer(device, &info, NULL, &out->buffer);
    if (r != VK_SUCCESS)
        return r;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device, out->buffer, &req);
    VkMemoryAllocateFlagsInfo flags = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
        .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
    };
    VkMemoryAllocateInfo alloc = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &flags,
        .allocationSize = req.size,
        .memoryTypeIndex = find_memory_type(mem_props, req.memoryTypeBits,
                                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
    };
    if (alloc.memoryTypeIndex == UINT32_MAX)
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    r = vkAllocateMemory(device, &alloc, NULL, &out->memory);
    if (r != VK_SUCCESS)
        return r;
    r = vkBindBufferMemory(device, out->buffer, out->memory, 0);
    if (r != VK_SUCCESS)
        return r;
    r = vkMapMemory(device, out->memory, 0, VK_WHOLE_SIZE, 0, &out->map);
    if (r != VK_SUCCESS)
        return r;
    memset(out->map, 0, size);
    VkBufferDeviceAddressInfo ainfo = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
        .buffer = out->buffer,
    };
    out->address = vkGetBufferDeviceAddress(device, &ainfo);
    return VK_SUCCESS;
}

static uint32_t fbits(float f)
{
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

static float bitsf(uint32_t u)
{
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* The BVH buffer, laid out as upstream's SM120 test: BLAS at 0 (0xa00 bytes),
 * TLAS at 0x1000 (0x800 bytes). */
#define BVH_SIZE 0x2000u
#define TLAS_OFFSET 0x1000u

static void fill(uint32_t *base, const struct ttu_word *w, size_t n)
{
    for (size_t i = 0; i < n; i++)
        base[w[i].index] = w[i].value;
}

/* Writes the Blackwell images with addresses fixed up for this buffer, the
 * way upstream's test does, and returns the BLAS root offset. */
static uint32_t write_bvh(uint32_t *words, uint64_t addr, int aabb)
{
    memset(words, 0, BVH_SIZE);
    uint32_t root_off;
    if (aabb) {
        fill(words, ttu_bw_aabb_blas, sizeof(ttu_bw_aabb_blas) / sizeof(ttu_bw_aabb_blas[0]));
        uint64_t a = addr + 0x180;
        words[0xd0 / 4] = (uint32_t)addr;
        words[0xd4 / 4] = (uint32_t)(addr >> 32);
        words[0x410 / 4] = (uint32_t)(a >> 3);
        words[0x414 / 4] = (words[0x414 / 4] & ~0x1ffffu) | ((uint32_t)(a >> 35) & 0x1ffffu);
        root_off = 0x400;
    } else {
        fill(words, ttu_bw_tri_blas, sizeof(ttu_bw_tri_blas) / sizeof(ttu_bw_tri_blas[0]));
        root_off = 0x380;
    }
    uint32_t *tlas = words + TLAS_OFFSET / 4;
    fill(tlas, ttu_bw_tlas, sizeof(ttu_bw_tlas) / sizeof(ttu_bw_tlas[0]));
    tlas[0x80] = (uint32_t)addr;
    tlas[0x81] = (uint32_t)(addr >> 32);
    uint64_t blas_ref = addr + root_off;
    tlas[0x182] = (uint32_t)blas_ref;
    tlas[0x183] = (uint32_t)(blas_ref >> 32);
    return root_off;
}

/* Control words for ray flags 0 and mask 0xff (upstream MR 43624
 * build_control_words). */
static void control_words(uint32_t s00[4], uint32_t s08[4])
{
    const uint32_t mask = 0xff;
    s00[0] = mask << 24 | 0x00030207u;
    s00[1] = 0x50455400u;
    s00[2] = mask << 16;
    s00[3] = 0;
    s08[0] = mask << 24 | 0x00030407u;
    s08[1] = 0x50400400u;
    s08[2] = mask << 16;
    s08[3] = 0;
}

/* Upstream's noroot test inputs (hw_tests.rs test_op_ttu_simple). */
static void noroot_lane(struct lane *l)
{
    const uint32_t mask = 0xff, ctl = 0x50400400u;
    uint32_t s00[4] = { 0x00030207u | mask << 24, 0x00055000u | (ctl & 0x5FF00FFFu),
                        mask << 16, mask << 16 };
    uint32_t s04[4] = { fbits(0.0f), fbits(-1000.0f), fbits(0.0f), fbits(0.01f) };
    uint32_t s05[4] = { fbits(0.0f), fbits(1.0f), fbits(0.0f), fbits(1000.0f) };
    uint32_t s08[4] = { 0x00030407u | mask << 24, ctl, mask << 16, 0 };
    memcpy(l->in[0], s00, 16);
    memcpy(l->in[1], s04, 16);
    memcpy(l->in[2], s05, 16);
    memcpy(l->in[3], s08, 16);
}

/* A 4x8 grid of rays along +z from z=-1 over x,y in [-0.25, 1.5). */
static void ray_lane(struct lane *l, uint32_t i, uint64_t root)
{
    float x = -0.25f + 0.25f * (float)(i % 8), y = -0.25f + 0.5f * (float)(i / 8);
    uint32_t s00[4], s08[4];
    control_words(s00, s08);
    uint32_t s04[4] = { fbits(x), fbits(y), fbits(-1.0f), fbits(0.0f) };
    uint32_t s05[4] = { fbits(0.0f), fbits(0.0f), fbits(1.0f), fbits(10.0f) };
    uint32_t s20[4] = { (uint32_t)root, (uint32_t)(root >> 32) | 0x10000000u, 0, 0 };
    memcpy(l->in[0], s00, 16);
    memcpy(l->in[1], s04, 16);
    memcpy(l->in[2], s05, 16);
    memcpy(l->in[3], s08, 16);
    memcpy(l->in[4], s20, 16);
}

static int inside_triangle(uint32_t i)
{
    float x = -0.25f + 0.25f * (float)(i % 8), y = -0.25f + 0.5f * (float)(i / 8);
    return x >= 0.0f && y >= 0.0f && x + y <= 1.0f;
}

static int inside_box(uint32_t i)
{
    float x = -0.25f + 0.25f * (float)(i % 8), y = -0.25f + 0.5f * (float)(i / 8);
    return x >= 0.0f && y >= 0.0f && x <= 1.0f && y <= 1.0f;
}

static void dump_lane(const char *name, uint32_t i, const struct lane *l)
{
    for (int s = 0; s < 6; s++) {
        printf("[nvk.ttu] case=%s lane=%u slot=%s %08x %08x %08x %08x\n", name, i,
               out_names[s], l->out[s][0], l->out[s][1], l->out[s][2], l->out[s][3]);
    }
}

/* Summary: per lane the slot 0x30 class and t, then counts. */
static void report(const char *name, const struct lane *lanes, int (*inside)(uint32_t))
{
    uint32_t classes[8] = { 0 };
    uint32_t nclass = 0, counts[8] = { 0 };
    for (uint32_t i = 0; i < LANES; i++) {
        uint32_t cls = lanes[i].out[0][1] & 0xfe000000u;
        printf("[nvk.ttu] case=%s lane=%u in=%d class=%08x w0=%08x t=%g\n", name, i,
               inside ? inside(i) : -1, cls, lanes[i].out[0][0],
               (double)bitsf(lanes[i].out[0][3] & 0x7fffffffu));
        uint32_t k;
        for (k = 0; k < nclass && classes[k] != cls; k++)
            ;
        if (k == nclass && nclass < 8)
            classes[nclass++] = cls;
        if (k < 8)
            counts[k]++;
    }
    printf("[nvk.ttu] case=%s classes=", name);
    for (uint32_t k = 0; k < nclass; k++)
        printf("%s%08x:%u", k ? "," : "", classes[k], counts[k]);
    printf("\n");
    dump_lane(name, 0, &lanes[0]);
    for (uint32_t i = 1; i < LANES; i++) {
        if (inside && inside(i)) {
            dump_lane(name, i, &lanes[i]);
            break;
        }
    }
}


/* Records and runs one 32-lane dispatch of pipe; 0 or a step code. */
static int dispatch_once(VkDevice device, VkQueue queue, VkCommandBuffer cmd, VkFence fence,
                         VkPipeline pipe, VkPipelineLayout layout, VkDescriptorSet set)
{
    VkCommandBufferBeginInfo cbbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (vkResetCommandBuffer(cmd, 0) != VK_SUCCESS || vkBeginCommandBuffer(cmd, &cbbi) != VK_SUCCESS)
        return 20;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, NULL);
    vkCmdDispatch(cmd, 1, 1, 1);
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
    };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                         1, &mb, 0, NULL, 0, NULL);
    if (vkEndCommandBuffer(cmd) != VK_SUCCESS)
        return 20;
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmd,
    };
    if (vkResetFences(device, 1, &fence) != VK_SUCCESS ||
        vkQueueSubmit(queue, 1, &si, fence) != VK_SUCCESS ||
        vkWaitForFences(device, 1, &fence, VK_TRUE, 5000000000ull) != VK_SUCCESS)
        return 21;
    return 0;
}

/* Probe v2: one known-good scene (AABB BLAS or triangle BLAS behind the
 * TLAS), one field changed, 32 rays swept along one axis at 0.125 steps.
 * The hit mask per variant shows how the change moved or broke the box. */
enum { SCENE_AABB = 1, SCENE_TRI = 0 };
struct patch { uint16_t off; uint8_t width; uint32_t value; };
struct variant {
    const char *name;
    uint8_t scene;
    uint8_t axes; /* bit 0 x sweep, bit 1 y sweep, bit 2 z sweep */
    uint8_t npatch;
    struct patch p[2];
};

static const struct variant variants[] = {
    { "base", SCENE_AABB, 7, 0, { { 0 } } },
    { "base", SCENE_TRI, 3, 0, { { 0 } } },
    /* AABB BLAS root node (0x400) header bytes, each +1. */
    { "aabb.n00+1", SCENE_AABB, 7, 1, { { 0x400, 1, 0x01 } } },
    { "aabb.n01+1", SCENE_AABB, 7, 1, { { 0x401, 1, 0x80 } } },
    { "aabb.n02+1", SCENE_AABB, 7, 1, { { 0x402, 1, 0x80 } } },
    { "aabb.n03+1", SCENE_AABB, 7, 1, { { 0x403, 1, 0x80 } } },
    { "aabb.n01-1", SCENE_AABB, 7, 1, { { 0x401, 1, 0x7e } } },
    { "aabb.n02-1", SCENE_AABB, 7, 1, { { 0x402, 1, 0x7e } } },
    { "aabb.n03-1", SCENE_AABB, 7, 1, { { 0x403, 1, 0x7e } } },
    /* AABB root node words 0x404..0x40c (origin?) = 0.5f, 0x418/0x41c. */
    { "aabb.n04=.5", SCENE_AABB, 7, 1, { { 0x404, 4, 0x3f000000 } } },
    { "aabb.n08=.5", SCENE_AABB, 7, 1, { { 0x408, 4, 0x3f000000 } } },
    { "aabb.n0c=.5", SCENE_AABB, 7, 1, { { 0x40c, 4, 0x3f000000 } } },
    { "aabb.n18=1", SCENE_AABB, 7, 1, { { 0x418, 4, 0x00000001 } } },
    /* Child 0 quantized bytes (0x420: 00 ff 00 ff 00 ff 00 41). */
    { "aabb.c0=40", SCENE_AABB, 7, 1, { { 0x420, 1, 0x40 } } },
    { "aabb.c1=80", SCENE_AABB, 7, 1, { { 0x421, 1, 0x80 } } },
    { "aabb.c2=40", SCENE_AABB, 7, 1, { { 0x422, 1, 0x40 } } },
    { "aabb.c3=80", SCENE_AABB, 7, 1, { { 0x423, 1, 0x80 } } },
    { "aabb.c4=40", SCENE_AABB, 7, 1, { { 0x424, 1, 0x40 } } },
    { "aabb.c5=80", SCENE_AABB, 7, 1, { { 0x425, 1, 0x80 } } },
    { "aabb.c6=ff", SCENE_AABB, 7, 1, { { 0x426, 1, 0xff } } },
    /* Second child slot (0x428) copied from the first: two children. */
    { "aabb.child1", SCENE_AABB, 7, 2, { { 0x428, 4, 0xff00ff00 }, { 0x42c, 4, 0x4100ff00 } } },
    /* AABB primitive block (0x200..0x21c) words. */
    { "aabb.p08=0", SCENE_AABB, 7, 1, { { 0x208, 4, 0x00000000 } } },
    { "aabb.p08=2", SCENE_AABB, 7, 1, { { 0x208, 4, 0x40000000 } } },
    { "aabb.p0c=0", SCENE_AABB, 7, 1, { { 0x20c, 4, 0x00000000 } } },
    { "aabb.p0c=-2", SCENE_AABB, 7, 1, { { 0x20c, 4, 0xc0000000 } } },
    { "aabb.p10=2", SCENE_AABB, 7, 1, { { 0x210, 4, 0x40000000 } } },
    { "aabb.p18=2", SCENE_AABB, 7, 1, { { 0x218, 4, 0x40000000 } } },
    /* TLAS root node (0x1700: a0 80 80 00) and its child (0x1720). */
    { "tlas.n00+1", SCENE_AABB, 7, 1, { { 0x1700, 1, 0xa1 } } },
    { "tlas.n01+1", SCENE_AABB, 7, 1, { { 0x1701, 1, 0x81 } } },
    { "tlas.n02+1", SCENE_AABB, 7, 1, { { 0x1702, 1, 0x81 } } },
    { "tlas.n03=7f", SCENE_AABB, 7, 1, { { 0x1703, 1, 0x7f } } },
    { "tlas.c1=3f", SCENE_AABB, 7, 1, { { 0x1721, 1, 0x3f } } },
    { "tlas.c3=3f", SCENE_AABB, 7, 1, { { 0x1723, 1, 0x3f } } },
    { "tlas.c5=7f", SCENE_AABB, 7, 1, { { 0x1725, 1, 0x7f } } },
    { "tlas.c0=40", SCENE_AABB, 7, 1, { { 0x1720, 1, 0x40 } } },
    /* Instance transforms: leaf (0x1600 + 0x10) and page (0x1180 + 0x100)
     * x translation = 0.5. */
    { "tlas.leafT.x=.5", SCENE_AABB, 7, 1, { { 0x161c, 4, 0x3f000000 } } },
    { "tlas.pageT.x=.5", SCENE_AABB, 7, 1, { { 0x128c, 4, 0x3f000000 } } },
    { "tlas.leafT.sx=2", SCENE_AABB, 7, 1, { { 0x1610, 4, 0x40000000 } } },
    { "tlas.pageT.sx=2", SCENE_AABB, 7, 1, { { 0x1280, 4, 0x40000000 } } },
    /* Instance leaf flags/mask byte (0x160f = top byte of root word). */
    /* Triangle block (0x180: 5, then 4b3fffff bf800003 x2, 4b3fffff b4c00000). */
    { "tri.p08+1", SCENE_TRI, 3, 1, { { 0x188, 4, 0x4b400000 } } },
    { "tri.p0c=-.5", SCENE_TRI, 3, 1, { { 0x18c, 4, 0xbf000003 } } },
    { "tri.p0c=-2", SCENE_TRI, 3, 1, { { 0x18c, 4, 0xc0000003 } } },
    { "tri.p10+1", SCENE_TRI, 3, 1, { { 0x190, 4, 0x4b400000 } } },
    { "tri.p14=-2", SCENE_TRI, 3, 1, { { 0x194, 4, 0xc0000003 } } },
    { "tri.p18+1", SCENE_TRI, 3, 1, { { 0x198, 4, 0x4b400000 } } },
    { "tri.p1c=-.5", SCENE_TRI, 3, 1, { { 0x19c, 4, 0xbf000000 } } },
    { "tri.p1c=0", SCENE_TRI, 3, 1, { { 0x19c, 4, 0x00000000 } } },
    /* Triangle BLAS root node (0x380: 60 7f 7f 00) and child (0x3a0). */
    { "tri.n00=61", SCENE_TRI, 3, 1, { { 0x380, 1, 0x61 } } },
    { "tri.n01=80", SCENE_TRI, 3, 1, { { 0x381, 1, 0x80 } } },
    { "tri.c1=80", SCENE_TRI, 3, 1, { { 0x3a1, 1, 0x80 } } },
    { "tri.c3=80", SCENE_TRI, 3, 1, { { 0x3a3, 1, 0x80 } } },
    { "tri.c6=00", SCENE_TRI, 3, 1, { { 0x3a6, 1, 0x00 } } },
    /* Last: changes that may make the TTU reject or fault. */
    { "aabb.n1c=0", SCENE_AABB, 7, 1, { { 0x41c, 4, 0x00000000 } } },
    { "aabb.n1c=3", SCENE_AABB, 7, 1, { { 0x41c, 4, 0x00000003 } } },
    { "aabb.p00=4", SCENE_AABB, 7, 1, { { 0x200, 4, 0x00000004 } } },
    { "tlas.leaf04=0", SCENE_AABB, 7, 1, { { 0x1604, 4, 0x00000000 } } },
    { "tri.p00=4", SCENE_TRI, 3, 1, { { 0x180, 4, 0x00000004 } } },
    { "tri.p00=1", SCENE_TRI, 3, 1, { { 0x180, 4, 0x00000001 } } },
    { "tri.c7=02", SCENE_TRI, 3, 1, { { 0x3a7, 1, 0x02 } } },
};

static void sweep_lane(struct lane *l, uint32_t i, uint64_t root, int axis, int tri)
{
    float s = -1.0f + 0.125f * (float)i;
    float o[3] = { 0.5f, 0.5f, -1.0f }, d[3] = { 0.0f, 0.0f, 1.0f };
    if (tri)
        o[0] = o[1] = 0.25f;
    if (axis == 0) {
        o[0] = s;
    } else if (axis == 1) {
        o[1] = s;
    } else {
        o[0] = -5.0f;
        o[2] = s;
        d[0] = 1.0f;
        d[2] = 0.0f;
    }
    uint32_t s00[4], s08[4];
    control_words(s00, s08);
    uint32_t s04[4] = { fbits(o[0]), fbits(o[1]), fbits(o[2]), fbits(0.0f) };
    uint32_t s05[4] = { fbits(d[0]), fbits(d[1]), fbits(d[2]), fbits(20.0f) };
    uint32_t s20[4] = { (uint32_t)root, (uint32_t)(root >> 32) | 0x10000000u, 0, 0 };
    memcpy(l->in[0], s00, 16);
    memcpy(l->in[1], s04, 16);
    memcpy(l->in[2], s05, 16);
    memcpy(l->in[3], s08, 16);
    memcpy(l->in[4], s20, 16);
}

static int run_variants(VkDevice device, VkQueue queue, VkCommandBuffer cmd, VkFence fence,
                        VkPipeline pipe, VkPipelineLayout layout, VkDescriptorSet set,
                        struct buffer *bvh, struct lane *lanes)
{
    static const char axis_name[3] = { 'x', 'y', 'z' };
    for (size_t v = 0; v < sizeof(variants) / sizeof(variants[0]); v++) {
        const struct variant *var = &variants[v];
        for (int axis = 0; axis < 3; axis++) {
            if (!(var->axes & (1u << axis)))
                continue;
            write_bvh(bvh->map, bvh->address, var->scene == SCENE_AABB);
            uint8_t *bytes = bvh->map;
            for (int k = 0; k < var->npatch; k++) {
                const struct patch *p = &var->p[k];
                if (p->width == 1)
                    bytes[p->off] = (uint8_t)p->value;
                else
                    memcpy(bytes + p->off, &p->value, 4);
            }
            uint64_t root =
                bvh->address + TLAS_OFFSET + ((uint32_t *)bvh->map)[TLAS_OFFSET / 4 + 8];
            memset(lanes, 0, sizeof(struct lane) * LANES);
            for (uint32_t i = 0; i < LANES; i++)
                sweep_lane(&lanes[i], i, root, axis, var->scene == SCENE_TRI);
            printf("[nvk.ttu] submit v=%s ax=%c\n", var->name, axis_name[axis]);
            fflush(stdout);
            int r = dispatch_once(device, queue, cmd, fence, pipe, layout, set);
            if (r)
                return r;
            uint32_t mask = 0, first = LANES, errs = 0;
            for (uint32_t i = 0; i < LANES; i++) {
                const uint32_t *o = lanes[i].out[0];
                int miss = o[0] == UINT32_MAX && o[1] == UINT32_MAX && o[2] == UINT32_MAX &&
                           o[3] == UINT32_MAX;
                errs += (o[3] & 0xf0000000u) == 0xe0000000u;
                if (!miss) {
                    mask |= 1u << i;
                    if (first == LANES)
                        first = i;
                }
            }
            /* Lane i is at -1 + 0.125 i along the axis. */
            printf("[nvk.ttu] v=%s ax=%c mask=%08x errs=%u", var->name, axis_name[axis], mask,
                   errs);
            if (first < LANES) {
                const struct lane *l = &lanes[first];
                printf(" first=%u s30=%08x,%08x,%08x,%08x s31=%08x,%08x s38=%08x,%08x", first,
                       l->out[0][0], l->out[0][1], l->out[0][2], l->out[0][3], l->out[1][0],
                       l->out[1][3], l->out[3][0], l->out[3][1]);
            }
            printf("\n");
            fflush(stdout);
        }
    }
    return 0;
}

int main(void)
{
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "nvk_ttu_probe",
        .apiVersion = VK_API_VERSION_1_2,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance instance;
    CHECK(10, "instance", vkCreateInstance(&ici, NULL, &instance));
    uint32_t count = 1;
    VkPhysicalDevice pdev;
    VkResult er = vkEnumeratePhysicalDevices(instance, &count, &pdev);
    if ((er != VK_SUCCESS && er != VK_INCOMPLETE) || count == 0)
        STOP(10, "no_gpu", er);
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(pdev, &props);
    printf("[nvk.ttu] device=%s vendor=%04x id=%04x\n", props.deviceName, props.vendorID,
           props.deviceID);
    VkPhysicalDeviceMemoryProperties mem_props;
    vkGetPhysicalDeviceMemoryProperties(pdev, &mem_props);

    uint32_t qf_count = 8;
    VkQueueFamilyProperties qf[8];
    vkGetPhysicalDeviceQueueFamilyProperties(pdev, &qf_count, qf);
    uint32_t family = UINT32_MAX;
    for (uint32_t i = 0; i < qf_count; i++) {
        if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            family = i;
            break;
        }
    }
    if (family == UINT32_MAX)
        STOP(13, "no_compute_queue", 0);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = family,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkPhysicalDeviceVulkan12Features f12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .bufferDeviceAddress = VK_TRUE,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &f12,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
    };
    VkDevice device;
    CHECK(14, "device", vkCreateDevice(pdev, &dci, NULL, &device));
    VkQueue queue;
    vkGetDeviceQueue(device, family, 0, &queue);

    struct buffer lanes_buf = {0}, bvh = {0};
    CHECK(15, "lanes_buffer", make_buffer(device, &mem_props, sizeof(struct lane) * LANES,
                                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &lanes_buf));
    CHECK(15, "bvh_buffer", make_buffer(device, &mem_props, BVH_SIZE,
                                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &bvh));
    printf("[nvk.ttu] bvh addr=0x%" PRIx64 "\n", (uint64_t)bvh.address);

    VkDescriptorSetLayoutBinding binding = {
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
    };
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = &binding,
    };
    VkDescriptorSetLayout dsl;
    CHECK(16, "set_layout", vkCreateDescriptorSetLayout(device, &dslci, NULL, &dsl));
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl,
    };
    VkPipelineLayout layout;
    CHECK(16, "pipeline_layout", vkCreatePipelineLayout(device, &plci, NULL, &layout));

    VkPipeline pipes[2];
    const uint32_t *spv[2] = { ttu_probe_noroot_spv, ttu_probe_root_spv };
    const size_t spv_size[2] = { sizeof(ttu_probe_noroot_spv), sizeof(ttu_probe_root_spv) };
    for (int p = 0; p < 2; p++) {
        VkShaderModuleCreateInfo smci = {
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = spv_size[p],
            .pCode = spv[p],
        };
        VkShaderModule module;
        CHECK(17, "shader_module", vkCreateShaderModule(device, &smci, NULL, &module));
        VkComputePipelineCreateInfo cpci = {
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = module,
                .pName = "main",
            },
            .layout = layout,
        };
        printf("[nvk.ttu] compile pipeline=%s\n", p ? "root" : "noroot");
        fflush(stdout);
        CHECK(17, "pipeline", vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, NULL,
                                                       &pipes[p]));
        vkDestroyShaderModule(device, module, NULL);
    }

    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1 };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &ps,
    };
    VkDescriptorPool pool;
    CHECK(18, "descriptor_pool", vkCreateDescriptorPool(device, &dpci, NULL, &pool));
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &dsl,
    };
    VkDescriptorSet set;
    CHECK(18, "descriptor_set", vkAllocateDescriptorSets(device, &dsai, &set));
    VkDescriptorBufferInfo dbi = { lanes_buf.buffer, 0, VK_WHOLE_SIZE };
    VkWriteDescriptorSet wds = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = set,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pBufferInfo = &dbi,
    };
    vkUpdateDescriptorSets(device, 1, &wds, 0, NULL);

    VkCommandPoolCreateInfo cpi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = family,
    };
    VkCommandPool cmd_pool;
    CHECK(19, "command_pool", vkCreateCommandPool(device, &cpi, NULL, &cmd_pool));
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cmd;
    CHECK(19, "command_buffer", vkAllocateCommandBuffers(device, &cbai, &cmd));
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkFence fence;
    CHECK(19, "fence", vkCreateFence(device, &fci, NULL, &fence));

    struct lane *lanes = lanes_buf.map;
    int exit_code = 0;
    static const char *const cases[4] = { "noroot", "blas", "tlas", "aabb" };
    for (int c = 0; c < 4; c++) {
        memset(lanes, 0, sizeof(struct lane) * LANES);
        uint64_t root = 0;
        if (c == 1 || c == 2) {
            uint32_t off = write_bvh(bvh.map, bvh.address, 0);
            root = c == 1 ? bvh.address + off
                          : bvh.address + TLAS_OFFSET +
                                ((uint32_t *)bvh.map)[TLAS_OFFSET / 4 + 8];
        } else if (c == 3) {
            write_bvh(bvh.map, bvh.address, 1);
            root = bvh.address + TLAS_OFFSET + ((uint32_t *)bvh.map)[TLAS_OFFSET / 4 + 8];
        }
        for (uint32_t i = 0; i < LANES; i++) {
            if (c == 0)
                noroot_lane(&lanes[i]);
            else
                ray_lane(&lanes[i], i, root);
        }
        printf("[nvk.ttu] case=%s root=0x%" PRIx64 "\n", cases[c], root);

        CHECK(20, "reset", vkResetCommandBuffer(cmd, 0));
        VkCommandBufferBeginInfo cbbi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        CHECK(20, "begin", vkBeginCommandBuffer(cmd, &cbbi));
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes[c == 0 ? 0 : 1]);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0,
                                NULL);
        vkCmdDispatch(cmd, 1, 1, 1);
        VkMemoryBarrier mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
        };
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
        CHECK(20, "end", vkEndCommandBuffer(cmd));

        /* Said before the submit: a TTU fault can hang it, and then this
         * line is the last one. */
        printf("[nvk.ttu] submit case=%s\n", cases[c]);
        fflush(stdout);
        VkSubmitInfo si = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cmd,
        };
        CHECK(21, "reset_fence", vkResetFences(device, 1, &fence));
        CHECK(21, "submit", vkQueueSubmit(queue, 1, &si, fence));
        CHECK(21, "wait", vkWaitForFences(device, 1, &fence, VK_TRUE, 5000000000ull));

        if (c == 0) {
            uint32_t ok = 0, zero = 0;
            for (uint32_t i = 0; i < LANES; i++) {
                const uint32_t *o = lanes[i].out[0];
                ok += o[0] == UINT32_MAX && o[1] == UINT32_MAX && o[2] == UINT32_MAX &&
                      o[3] == UINT32_MAX;
                zero += !o[0] && !o[1] && !o[2] && !o[3];
            }
            dump_lane("noroot", 0, &lanes[0]);
            printf("[nvk.ttu] case=noroot nohit_lanes=%u/%u zero_lanes=%u %s\n", ok, LANES,
                   zero,
                   ok == LANES ? "PASS" : zero == LANES ? "NO_TTU (probe pass not run?)" : "FAIL");
#ifdef SEXOS_NVK_TTU_HOST
            /* Host drivers have no probe pass: all zeros is the plumbing
             * working. */
            if (zero != LANES)
                exit_code = 12;
#else
            if (ok != LANES)
                exit_code = 12;
#endif
        } else {
            report(cases[c], lanes, c == 3 ? inside_box : inside_triangle);
        }
        fflush(stdout);
    }

    /* Probe v2 sweeps (R2b): only if the TTU answered the base cases. */
    if (exit_code == 0) {
        int r = run_variants(device, queue, cmd, fence, pipes[1], layout, set, &bvh, lanes);
        if (r) {
            printf("[nvk.ttu] stopped step=variants result=%d\n", r);
            exit_code = r;
        }
    }

    printf("[nvk.ttu] complete exit=%d\n", exit_code);
    vkDeviceWaitIdle(device);
    return exit_code;
}
