// SPDX-License-Identifier: MIT
/*
 * Ray tracing pipeline check for Mesa NVK on SexOS
 * (VK_KHR_ray_tracing_pipeline, nvk_rt_pipeline.c), through the public
 * Vulkan API only.
 *
 * Scene: the Rays House ray-query check scene (sexos_nvk_rayquery_check_data.h:
 * a floor and two plates, 192 rays straight down) plus a fourth instance, a
 * BLAS of two AABBs holding procedural spheres (custom index 7, SBT record
 * offset 1). The pipeline has every stage kind:
 *   raygen   traces the ray, then calls a callable shader, writes the answer
 *   miss 0   no hit; miss 1 = shadow ray missed
 *   hit 0    triangles: closest hit (pass 2 adds an any-hit that cuts out
 *            odd triangles)
 *   hit 1    spheres: intersection shader + the same closest hit
 *   callable value * 3 + 1
 * The closest hit traces a second ray straight up (recursion depth 2) with
 * TerminateOnFirstHit | SkipClosestHit and miss shader 1.
 *   pass 1 opaque triangles
 *   pass 2 non-opaque triangles with the any-hit
 * Every ray must match the expected answer (t, custom index, primitive, u,
 * shadow, callable); TerminateOnFirstHit rays only hit/miss and callable.
 * The expected answers come from lavapipe: `make -C ports/mesa
 * check-rtpipe-host` runs this program there and compares with
 * sexos_nvk_rtpipe_check_expect.h; RTPIPE_WRITE_EXPECT=<file> writes a new one.
 *
 * Output: "[nvk.rtpipe] ..." lines, then "[nvk.rtpipe] complete". Exit: 0
 * pass, 10 no GPU, 11 no ray tracing pipelines, other values name the step.
 * RTPIPE_COMPILE_ONLY=1 stops after the pipelines are made (compiler test,
 * e.g. NVK on the nouveau noop drm-shim).
 *
 * Shaders: GLSL in the rtpipe folder, SPIR-V in sexos_nvk_rtpipe_check_data.h made
 * by gen_rtpipe_check_data.py.
 */
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "sexos_nvk_rayquery_check_data.h"
#include "sexos_nvk_rtpipe_check_data.h"
#include "sexos_nvk_rtpipe_check_expect.h"

#if !defined(SEXOS_NVK_RQ_HOST) || defined(SEXOS_NVK_RTPIPE_CACHE)
#define RTPIPE_USE_CACHE 1
#include "sexos_nvk_cache.h"
#define RTPIPE_CACHE_PATH "/data/cache/nvk_rtpipe_pipeline.bin"
#endif

#ifdef SEXOS_NVK_RQ_HOST
#include <time.h>
static uint64_t now_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000u + (uint64_t)t.tv_nsec / 1000000u;
}
static const char *env(const char *name)
{
    return getenv(name);
}
#else
#include "sexos_nvk_pdx.h"
#include "sexos_nvk_platform.h"

const struct sexos_nvk_service *sexos_nvk_service_get(void)
{
    return sexos_nvk_pdx_service();
}

static uint64_t now_ms(void)
{
    return sexos_nvk_platform_now_ms();
}
static const char *env(const char *name)
{
    (void)name;
    return NULL;
}
#endif

#define STOP(code, step, result)                                               \
    do {                                                                       \
        printf("[nvk.rtpipe] stopped step=%s result=%d\n", step, (int)(result)); \
        return code;                                                           \
    } while (0)

#define CHECK(code, step, expr)                                                \
    do {                                                                       \
        VkResult r_ = (expr);                                                  \
        if (r_ != VK_SUCCESS)                                                  \
            STOP(code, step, r_);                                              \
    } while (0)

struct gpu_ray {
    float origin_tmin[4];
    float dir_tmax[4];
    uint32_t flags;
    uint32_t pad[3];
};

struct gpu_hit {
    float t;
    int32_t instance;
    uint32_t primitive;
    float u;
    uint32_t shadow;
    uint32_t callable;
    uint32_t pad[2];
};

struct buffer {
    VkBuffer buffer;
    VkDeviceMemory memory;
    void *map;
    VkDeviceAddress address;
    VkDeviceSize size;
};

static PFN_vkGetAccelerationStructureBuildSizesKHR get_build_sizes;
static PFN_vkCreateAccelerationStructureKHR create_as;
static PFN_vkDestroyAccelerationStructureKHR destroy_as;
static PFN_vkCmdBuildAccelerationStructuresKHR cmd_build_as;
static PFN_vkGetAccelerationStructureDeviceAddressKHR get_as_address;

static uint32_t find_memory_type(const VkPhysicalDeviceMemoryProperties *mem,
                                 uint32_t type_bits, VkMemoryPropertyFlags want)
{
    for (uint32_t i = 0; i < mem->memoryTypeCount; i++) {
        VkMemoryPropertyFlags have = mem->memoryTypes[i].propertyFlags;
        if ((type_bits & (1u << i)) && (have & want) == want)
            return i;
    }
    return UINT32_MAX;
}

/* Every buffer is host-visible and coherent, with a device address: the
 * check reads the answers back without copies, and the AS build inputs
 * are written by the CPU. */
static VkResult make_buffer(VkDevice device, const VkPhysicalDeviceMemoryProperties *mem_props,
                            VkDeviceSize size, VkBufferUsageFlags usage, struct buffer *out)
{
    usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VkBufferCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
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
    out->size = size;
    return VK_SUCCESS;
}

static void free_buffer(VkDevice device, struct buffer *b)
{
    if (b->buffer == VK_NULL_HANDLE)
        return;
    vkUnmapMemory(device, b->memory);
    vkDestroyBuffer(device, b->buffer, NULL);
    vkFreeMemory(device, b->memory, NULL);
    memset(b, 0, sizeof(*b));
}

static VkDeviceSize align_up(VkDeviceSize v, VkDeviceSize a)
{
    return (v + a - 1) / a * a;
}

/* One acceleration structure with its storage buffer. */
struct accel {
    struct buffer storage;
    VkAccelerationStructureKHR handle;
    VkDeviceAddress address;
};

static VkResult make_accel(VkDevice device, const VkPhysicalDeviceMemoryProperties *mem_props,
                           VkAccelerationStructureTypeKHR type, VkDeviceSize size,
                           struct accel *out)
{
    VkResult r = make_buffer(device, mem_props, size,
                             VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, &out->storage);
    if (r != VK_SUCCESS)
        return r;
    VkAccelerationStructureCreateInfoKHR info = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
        .buffer = out->storage.buffer,
        .size = size,
        .type = type,
    };
    r = create_as(device, &info, NULL, &out->handle);
    if (r != VK_SUCCESS)
        return r;
    VkAccelerationStructureDeviceAddressInfoKHR ainfo = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
        .accelerationStructure = out->handle,
    };
    out->address = get_as_address(device, &ainfo);
    return VK_SUCCESS;
}

static void free_accel(VkDevice device, struct accel *a)
{
    if (a->handle != VK_NULL_HANDLE)
        destroy_as(device, a->handle, NULL);
    free_buffer(device, &a->storage);
    a->handle = VK_NULL_HANDLE;
}

static void as_barrier(VkCommandBuffer cmd)
{
    VkMemoryBarrier b = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
        .dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                         VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
    };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                         VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                         VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
                         0, 1, &b, 0, NULL, 0, NULL);
}

/* Which submit is on the GPU, said before it goes (a hung submit never
 * returns, so its STOP line never comes). */
static const char *submit_step = "none";

static VkResult submit_wait(VkDevice device, VkQueue queue, VkCommandBuffer cmd, VkFence fence)
{
    printf("[nvk.rtpipe] submit step=%s\n", submit_step);
    fflush(stdout);
    VkSubmitInfo submit = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmd,
    };
    VkResult r = vkResetFences(device, 1, &fence);
    if (r != VK_SUCCESS)
        return r;
    r = vkQueueSubmit(queue, 1, &submit, fence);
    if (r != VK_SUCCESS)
        return r;
    return vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
}

static VkResult begin(VkCommandBuffer cmd)
{
    VkResult r = vkResetCommandBuffer(cmd, 0);
    if (r != VK_SUCCESS)
        return r;
    VkCommandBufferBeginInfo info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    return vkBeginCommandBuffer(cmd, &info);
}


static void blas_geometry(uint32_t b, VkDeviceAddress vertices, int opaque,
                          VkAccelerationStructureGeometryKHR *geom)
{
    *geom = (VkAccelerationStructureGeometryKHR){
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
        .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
        .geometry.triangles = {
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
            .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
            .vertexData.deviceAddress = vertices,
            .vertexStride = 3 * sizeof(float),
            .maxVertex = rq_blases[b].triangle_count * 3 - 1,
            .indexType = VK_INDEX_TYPE_NONE_KHR,
        },
        .flags = opaque ? VK_GEOMETRY_OPAQUE_BIT_KHR : 0,
    };
}

static void tlas_geometry(VkDeviceAddress instances, VkAccelerationStructureGeometryKHR *geom)
{
    *geom = (VkAccelerationStructureGeometryKHR){
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
        .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
        .geometry.instances = {
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
            .arrayOfPointers = VK_FALSE,
            .data.deviceAddress = instances,
        },
    };
}


static PFN_vkCreateRayTracingPipelinesKHR create_rt_pipelines;
static PFN_vkGetRayTracingShaderGroupHandlesKHR get_group_handles;
static PFN_vkCmdTraceRaysKHR cmd_trace_rays;

#define SPHERE_CUSTOM_INDEX 7
#define BLAS_SPHERES RQ_BLAS_COUNT
#define BLAS_TOTAL (RQ_BLAS_COUNT + 1)
#define INSTANCE_TOTAL (RQ_INSTANCE_COUNT + 1)

/* Two spheres under ray columns of the scene (centre xyz, radius). */
static const float spheres[2][4] = {
    { 0.375f, 1.2f, -1.875f, 0.35f },
    { 1.875f, 1.2f, 0.375f, 0.35f },
};

static void aabb_geometry(VkDeviceAddress aabbs, VkAccelerationStructureGeometryKHR *geom)
{
    *geom = (VkAccelerationStructureGeometryKHR){
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
        .geometryType = VK_GEOMETRY_TYPE_AABBS_KHR,
        .geometry.aabbs = {
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR,
            .data.deviceAddress = aabbs,
            .stride = sizeof(VkAabbPositionsKHR),
        },
        .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
    };
}

static void write_instances(struct buffer *ib, const struct accel blas[BLAS_TOTAL])
{
    VkAccelerationStructureInstanceKHR *inst = ib->map;
    for (uint32_t i = 0; i < RQ_INSTANCE_COUNT; i++) {
        memcpy(inst[i].transform.matrix, rq_instances[i].transform, 12 * sizeof(float));
        inst[i].instanceCustomIndex = rq_instances[i].custom_index;
        inst[i].mask = 0xff;
        inst[i].instanceShaderBindingTableRecordOffset = 0;
        inst[i].flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
        inst[i].accelerationStructureReference = blas[rq_instances[i].blas].address;
    }
    VkAccelerationStructureInstanceKHR *s = &inst[RQ_INSTANCE_COUNT];
    static const float identity[12] = { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0 };
    memcpy(s->transform.matrix, identity, sizeof(identity));
    s->instanceCustomIndex = SPHERE_CUSTOM_INDEX;
    s->mask = 0xff;
    s->instanceShaderBindingTableRecordOffset = 1;
    s->flags = 0;
    s->accelerationStructureReference = blas[BLAS_SPHERES].address;
}

/* Builds the three BLASes (triangles opaque or not) and the TLAS. */
static VkResult build_scene(VkDevice device, VkQueue queue, VkCommandBuffer cmd, VkFence fence,
                            const VkPhysicalDeviceMemoryProperties *mem_props,
                            const struct buffer vertices[RQ_BLAS_COUNT],
                            const struct buffer *aabbs, struct buffer *instances,
                            int opaque, struct accel blas[BLAS_TOTAL], struct accel *tlas)
{
    VkAccelerationStructureGeometryKHR geom[BLAS_TOTAL];
    VkAccelerationStructureBuildGeometryInfoKHR info[BLAS_TOTAL];
    VkAccelerationStructureBuildRangeInfoKHR range[BLAS_TOTAL];
    VkDeviceSize scratch_size = 0;
    VkResult r;

    for (uint32_t b = 0; b < BLAS_TOTAL; b++) {
        uint32_t prims;
        if (b < RQ_BLAS_COUNT) {
            blas_geometry(b, vertices[b].address, opaque, &geom[b]);
            prims = rq_blases[b].triangle_count;
        } else {
            aabb_geometry(aabbs->address, &geom[b]);
            prims = 2;
        }
        info[b] = (VkAccelerationStructureBuildGeometryInfoKHR){
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
            .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
            .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
            .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
            .geometryCount = 1,
            .pGeometries = &geom[b],
        };
        VkAccelerationStructureBuildSizesInfoKHR size = {
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
        };
        get_build_sizes(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                        &info[b], &prims, &size);
        if (size.buildScratchSize > scratch_size)
            scratch_size = size.buildScratchSize;
        r = make_accel(device, mem_props, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                       size.accelerationStructureSize, &blas[b]);
        if (r != VK_SUCCESS)
            return r;
        info[b].dstAccelerationStructure = blas[b].handle;
        range[b] = (VkAccelerationStructureBuildRangeInfoKHR){ .primitiveCount = prims };
    }

    write_instances(instances, blas);
    VkAccelerationStructureGeometryKHR tgeom;
    tlas_geometry(instances->address, &tgeom);
    VkAccelerationStructureBuildGeometryInfoKHR tinfo = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
        .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
        .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        .geometryCount = 1,
        .pGeometries = &tgeom,
    };
    uint32_t inst_count = INSTANCE_TOTAL;
    VkAccelerationStructureBuildSizesInfoKHR tsize = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
    };
    get_build_sizes(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &tinfo,
                    &inst_count, &tsize);
    if (tsize.buildScratchSize > scratch_size)
        scratch_size = tsize.buildScratchSize;
    r = make_accel(device, mem_props, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
                   tsize.accelerationStructureSize, tlas);
    if (r != VK_SUCCESS)
        return r;
    tinfo.dstAccelerationStructure = tlas->handle;

    /* One scratch per BLAS so the BLAS builds can go in one call. */
    struct buffer scratch = {0};
    VkDeviceSize slot = align_up(scratch_size, 256);
    r = make_buffer(device, mem_props, slot * BLAS_TOTAL,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &scratch);
    if (r != VK_SUCCESS)
        return r;
    const VkAccelerationStructureBuildRangeInfoKHR *ranges[BLAS_TOTAL];
    for (uint32_t b = 0; b < BLAS_TOTAL; b++) {
        info[b].scratchData.deviceAddress = scratch.address + slot * b;
        ranges[b] = &range[b];
    }
    tinfo.scratchData.deviceAddress = scratch.address;

    r = begin(cmd);
    if (r != VK_SUCCESS)
        return r;
    cmd_build_as(cmd, BLAS_TOTAL, info, ranges);
    as_barrier(cmd);
    VkAccelerationStructureBuildRangeInfoKHR trange = { .primitiveCount = INSTANCE_TOTAL };
    const VkAccelerationStructureBuildRangeInfoKHR *tranges = &trange;
    cmd_build_as(cmd, 1, &tinfo, &tranges);
    as_barrier(cmd);
    r = vkEndCommandBuffer(cmd);
    if (r != VK_SUCCESS)
        return r;
    submit_step = opaque ? "build_opaque" : "build_alpha";
    r = submit_wait(device, queue, cmd, fence);
    free_buffer(device, &scratch);
    return r;
}

enum { SH_RAYGEN, SH_MISS, SH_SHADOW_MISS, SH_HIT, SH_ALPHA, SH_SPHERE, SH_TAG, SH_COUNT };

static VkResult make_pipeline(VkDevice device, VkPipelineLayout pl,
                              VkPipelineCache pipeline_cache,
                              const VkShaderModule modules[SH_COUNT], int alpha,
                              VkPipeline *out)
{
    static const VkShaderStageFlagBits stage_bits[SH_COUNT] = {
        VK_SHADER_STAGE_RAYGEN_BIT_KHR, VK_SHADER_STAGE_MISS_BIT_KHR,
        VK_SHADER_STAGE_MISS_BIT_KHR, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR,
        VK_SHADER_STAGE_ANY_HIT_BIT_KHR, VK_SHADER_STAGE_INTERSECTION_BIT_KHR,
        VK_SHADER_STAGE_CALLABLE_BIT_KHR,
    };
    VkPipelineShaderStageCreateInfo stages[SH_COUNT];
    for (uint32_t i = 0; i < SH_COUNT; i++) {
        stages[i] = (VkPipelineShaderStageCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = stage_bits[i],
            .module = modules[i],
            .pName = "main",
        };
    }
#define GENERAL(s) { .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR, \
    .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR, .generalShader = (s),          \
    .closestHitShader = VK_SHADER_UNUSED_KHR, .anyHitShader = VK_SHADER_UNUSED_KHR,      \
    .intersectionShader = VK_SHADER_UNUSED_KHR }
    VkRayTracingShaderGroupCreateInfoKHR groups[RTP_GROUP_COUNT] = {
        [RTP_GROUP_RAYGEN] = GENERAL(SH_RAYGEN),
        [RTP_GROUP_MISS] = GENERAL(SH_MISS),
        [RTP_GROUP_SHADOW_MISS] = GENERAL(SH_SHADOW_MISS),
        [RTP_GROUP_HIT_TRIANGLES] = {
            .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
            .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR,
            .generalShader = VK_SHADER_UNUSED_KHR,
            .closestHitShader = SH_HIT,
            .anyHitShader = alpha ? SH_ALPHA : VK_SHADER_UNUSED_KHR,
            .intersectionShader = VK_SHADER_UNUSED_KHR,
        },
        [RTP_GROUP_HIT_SPHERES] = {
            .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
            .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR,
            .generalShader = VK_SHADER_UNUSED_KHR,
            .closestHitShader = SH_HIT,
            .anyHitShader = VK_SHADER_UNUSED_KHR,
            .intersectionShader = SH_SPHERE,
        },
        [RTP_GROUP_CALLABLE] = GENERAL(SH_TAG),
    };
#undef GENERAL
    VkRayTracingPipelineCreateInfoKHR info = {
        .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
        .stageCount = SH_COUNT,
        .pStages = stages,
        .groupCount = RTP_GROUP_COUNT,
        .pGroups = groups,
        .maxPipelineRayRecursionDepth = 2,
        .layout = pl,
    };
    return create_rt_pipelines(device, VK_NULL_HANDLE, pipeline_cache, 1, &info, NULL, out);
}

#ifdef RTPIPE_USE_CACHE
static void save_pipeline_cache(VkDevice device, VkPipelineCache pipeline_cache,
                                const char *cache_path,
                                const struct sexos_nvk_cache_identity *cache_id,
                                bool cache_hit, size_t cache_blob_size,
                                uint64_t load_ms, bool allow_save)
{
    size_t saved_bytes = 0;
    uint64_t save_ms = 0;
    if (allow_save && pipeline_cache != VK_NULL_HANDLE) {
        size_t out_size = 0;
        if (vkGetPipelineCacheData(device, pipeline_cache, &out_size, NULL) == VK_SUCCESS &&
            out_size > 0 && out_size <= SEXOS_NVK_CACHE_MAX_BYTES &&
            (!cache_hit || out_size != cache_blob_size)) {
            uint64_t t0 = now_ms();
            void *out_buf = malloc(out_size);
            if (out_buf != NULL) {
                if (vkGetPipelineCacheData(device, pipeline_cache, &out_size, out_buf) == VK_SUCCESS &&
                    out_size > 0 && out_size <= SEXOS_NVK_CACHE_MAX_BYTES &&
                    sexos_nvk_cache_save(cache_path, cache_id, out_buf, out_size)) {
                    saved_bytes = out_size;
                }
                free(out_buf);
            }
            save_ms = now_ms() - t0;
        }
    }
    const size_t report_bytes = saved_bytes != 0 ? saved_bytes : cache_blob_size;
    printf("[nvk.rtpipe] cache hit=%d bytes=%zu load_ms=%" PRIu64 " save_ms=%" PRIu64 "\n",
           cache_hit ? 1 : 0, report_bytes, load_ms, save_ms);
}
#endif

/* Shader binding table: raygen | miss x2 | hit x2 | callable, each region
 * starting on shaderGroupBaseAlignment. */
struct sbt {
    struct buffer buffer;
    VkStridedDeviceAddressRegionKHR raygen, miss, hit, callable;
};

static VkResult make_sbt(VkDevice device, const VkPhysicalDeviceMemoryProperties *mem_props,
                         const VkPhysicalDeviceRayTracingPipelinePropertiesKHR *rt,
                         VkPipeline pipeline, struct sbt *out)
{
    const uint32_t hsize = rt->shaderGroupHandleSize;
    const VkDeviceSize stride = align_up(hsize, rt->shaderGroupHandleAlignment);
    const VkDeviceSize base = rt->shaderGroupBaseAlignment;
    const VkDeviceSize region = align_up(stride * 2, base);
    uint8_t handles[RTP_GROUP_COUNT * 64];
    if (hsize > 64)
        return VK_ERROR_FEATURE_NOT_PRESENT;
    VkResult r = get_group_handles(device, pipeline, 0, RTP_GROUP_COUNT,
                                   RTP_GROUP_COUNT * hsize, handles);
    if (r != VK_SUCCESS)
        return r;
    r = make_buffer(device, mem_props, region * 4 + base,
                    VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR, &out->buffer);
    if (r != VK_SUCCESS)
        return r;
    VkDeviceAddress start = align_up(out->buffer.address, base);
    uint8_t *map = (uint8_t *)out->buffer.map + (start - out->buffer.address);
    memset(map, 0, region * 4);
    const uint32_t order[6] = { RTP_GROUP_RAYGEN, RTP_GROUP_MISS, RTP_GROUP_SHADOW_MISS,
                                RTP_GROUP_HIT_TRIANGLES, RTP_GROUP_HIT_SPHERES,
                                RTP_GROUP_CALLABLE };
    const VkDeviceSize where[6] = { 0, region, region + stride, region * 2,
                                    region * 2 + stride, region * 3 };
    for (uint32_t i = 0; i < 6; i++)
        memcpy(map + where[i], handles + order[i] * hsize, hsize);
    out->raygen = (VkStridedDeviceAddressRegionKHR){ start, stride, stride };
    out->miss = (VkStridedDeviceAddressRegionKHR){ start + region, stride, stride * 2 };
    out->hit = (VkStridedDeviceAddressRegionKHR){ start + region * 2, stride, stride * 2 };
    out->callable = (VkStridedDeviceAddressRegionKHR){ start + region * 3, stride, stride };
    return VK_SUCCESS;
}

static VkResult trace(VkDevice device, VkQueue queue, VkCommandBuffer cmd, VkFence fence,
                      VkPipeline pipeline, VkPipelineLayout pl, VkDescriptorSet set,
                      const struct sbt *sbt)
{
    VkResult r = begin(cmd);
    if (r != VK_SUCCESS)
        return r;
    const uint32_t push[2] = { RQ_RAY_COUNT, 0 };
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pl, 0, 1, &set, 0, NULL);
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_RAYGEN_BIT_KHR, 0, sizeof(push), push);
    /* 16 x 12 launch: exercises 2D launch ids and a partial workgroup. */
    cmd_trace_rays(cmd, &sbt->raygen, &sbt->miss, &sbt->hit, &sbt->callable, 16,
                   (RQ_RAY_COUNT + 15) / 16, 1);
    VkMemoryBarrier host = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
    };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
                         VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host, 0, NULL, 0, NULL);
    r = vkEndCommandBuffer(cmd);
    if (r != VK_SUCCESS)
        return r;
    return submit_wait(device, queue, cmd, fence);
}

static uint32_t compare(const struct gpu_hit *got, const struct rtp_expect *want, int pass,
                        uint32_t *hits, float *max_dt)
{
    uint32_t wrong = 0, shown = 0;
    *hits = 0;
    *max_dt = 0;
    for (uint32_t i = 0; i < RQ_RAY_COUNT; i++) {
        int got_hit = got[i].instance >= 0;
        int want_hit = want[i].instance >= 0;
        int ok = got_hit == want_hit && got[i].callable == want[i].callable;
        *hits += got_hit;
        if (ok && got_hit && !rq_rays[i].terminate_on_first_hit) {
            float dt = fabsf(got[i].t - want[i].t);
            if (dt > *max_dt)
                *max_dt = dt;
            ok = dt < 1e-3f && got[i].instance == want[i].instance &&
                 got[i].primitive == want[i].primitive &&
                 fabsf(got[i].u - want[i].u) < 1e-3f && got[i].shadow == want[i].shadow;
        }
        if (!ok) {
            wrong++;
            if (shown++ < 8)
                printf("[nvk.rtpipe] pass=%d ray=%" PRIu32 " got t=%.4f inst=%" PRId32
                       " prim=%" PRIu32 " u=%.3f shadow=%" PRIu32 " call=%" PRIu32
                       " want t=%.4f inst=%" PRId32 " prim=%" PRIu32 " u=%.3f shadow=%" PRIu32
                       " call=%" PRIu32 " first_hit=%" PRIu32 "\n",
                       pass, i, (double)got[i].t, got[i].instance, got[i].primitive,
                       (double)got[i].u, got[i].shadow, got[i].callable, (double)want[i].t,
                       want[i].instance, want[i].primitive, (double)want[i].u,
                       want[i].shadow, want[i].callable, rq_rays[i].terminate_on_first_hit);
        }
    }
    return wrong;
}

static void write_expect(FILE *f, const char *name, const struct gpu_hit *h)
{
    fprintf(f, "static const struct rtp_expect %s[RQ_RAY_COUNT] = {\n", name);
    for (uint32_t i = 0; i < RQ_RAY_COUNT; i++)
        fprintf(f, "    { %.6ff, %" PRId32 ", %" PRIu32 "u, %.6ff, %" PRIu32 "u, %" PRIu32 "u },\n",
                (double)h[i].t, h[i].instance, h[i].primitive, (double)h[i].u, h[i].shadow,
                h[i].callable);
    fprintf(f, "};\n");
}

int main(void)
{
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "nvk-rtpipe-check",
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo iinfo = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance instance = VK_NULL_HANDLE;
    CHECK(1, "instance", vkCreateInstance(&iinfo, NULL, &instance));

    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    uint32_t count = 1;
    VkResult r = vkEnumeratePhysicalDevices(instance, &count, &gpu);
    if (r != VK_SUCCESS && r != VK_INCOMPLETE)
        STOP(2, "enumerate", r);
    if (count == 0) {
        printf("[nvk.rtpipe] no GPU offered to this program\n");
        vkDestroyInstance(instance, NULL);
        return 10;
    }

    VkPhysicalDeviceRayTracingPipelineFeaturesKHR rtp_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR,
    };
    VkPhysicalDeviceAccelerationStructureFeaturesKHR as_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
        .pNext = &rtp_feat,
    };
    VkPhysicalDeviceVulkan12Features v12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &as_feat,
    };
    VkPhysicalDeviceFeatures2 feat2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &v12,
    };
    vkGetPhysicalDeviceFeatures2(gpu, &feat2);

    VkPhysicalDeviceRayTracingPipelinePropertiesKHR rt_props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR,
    };
    VkPhysicalDeviceProperties2 props2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &rt_props,
    };
    vkGetPhysicalDeviceProperties2(gpu, &props2);
    printf("[nvk.rtpipe] device=%s api=%u.%u.%u as=%u rtp=%u bda=%u handle=%u align=%u base=%u"
           " recursion=%u\n",
           props2.properties.deviceName, VK_API_VERSION_MAJOR(props2.properties.apiVersion),
           VK_API_VERSION_MINOR(props2.properties.apiVersion),
           VK_API_VERSION_PATCH(props2.properties.apiVersion),
           as_feat.accelerationStructure, rtp_feat.rayTracingPipeline, v12.bufferDeviceAddress,
           rt_props.shaderGroupHandleSize, rt_props.shaderGroupHandleAlignment,
           rt_props.shaderGroupBaseAlignment, rt_props.maxRayRecursionDepth);
    if (!as_feat.accelerationStructure || !rtp_feat.rayTracingPipeline ||
        !v12.bufferDeviceAddress || rt_props.maxRayRecursionDepth < 2) {
        printf("[nvk.rtpipe] stopped step=features (no ray tracing pipelines)\n");
        vkDestroyInstance(instance, NULL);
        return 11;
    }

    VkPhysicalDeviceMemoryProperties mem_props;
    vkGetPhysicalDeviceMemoryProperties(gpu, &mem_props);

    VkPhysicalDeviceRayTracingPipelineFeaturesKHR rtp_on = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR,
        .rayTracingPipeline = VK_TRUE,
    };
    VkPhysicalDeviceAccelerationStructureFeaturesKHR as_on = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
        .pNext = &rtp_on,
        .accelerationStructure = VK_TRUE,
    };
    VkPhysicalDeviceVulkan12Features v12_on = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &as_on,
        .bufferDeviceAddress = VK_TRUE,
    };
    const char *exts[] = {
        VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
        VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
        VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
    };
    float priority = 1.0f;
    VkDeviceQueueCreateInfo qinfo = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = 0,
        .queueCount = 1,
        .pQueuePriorities = &priority,
    };
    VkDeviceCreateInfo dinfo = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &v12_on,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qinfo,
        .enabledExtensionCount = 3,
        .ppEnabledExtensionNames = exts,
    };
    VkDevice device = VK_NULL_HANDLE;
    CHECK(3, "device", vkCreateDevice(gpu, &dinfo, NULL, &device));
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, 0, 0, &queue);

#define PROC(var, type, name) var = (type)vkGetDeviceProcAddr(device, name)
    PROC(get_build_sizes, PFN_vkGetAccelerationStructureBuildSizesKHR,
         "vkGetAccelerationStructureBuildSizesKHR");
    PROC(create_as, PFN_vkCreateAccelerationStructureKHR, "vkCreateAccelerationStructureKHR");
    PROC(destroy_as, PFN_vkDestroyAccelerationStructureKHR, "vkDestroyAccelerationStructureKHR");
    PROC(cmd_build_as, PFN_vkCmdBuildAccelerationStructuresKHR,
         "vkCmdBuildAccelerationStructuresKHR");
    PROC(get_as_address, PFN_vkGetAccelerationStructureDeviceAddressKHR,
         "vkGetAccelerationStructureDeviceAddressKHR");
    PROC(create_rt_pipelines, PFN_vkCreateRayTracingPipelinesKHR,
         "vkCreateRayTracingPipelinesKHR");
    PROC(get_group_handles, PFN_vkGetRayTracingShaderGroupHandlesKHR,
         "vkGetRayTracingShaderGroupHandlesKHR");
    PROC(cmd_trace_rays, PFN_vkCmdTraceRaysKHR, "vkCmdTraceRaysKHR");
#undef PROC
    if (!get_build_sizes || !create_as || !destroy_as || !cmd_build_as || !get_as_address ||
        !create_rt_pipelines || !get_group_handles || !cmd_trace_rays)
        STOP(4, "entrypoints", 0);

    /* Layout: TLAS, rays, hits, spheres. */
    const VkShaderStageFlags rt_stages =
        VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR |
        VK_SHADER_STAGE_INTERSECTION_BIT_KHR;
    VkDescriptorSetLayoutBinding bindings[4] = {
        { 0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, rt_stages, NULL },
        { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, rt_stages, NULL },
        { 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, rt_stages, NULL },
        { 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, rt_stages, NULL },
    };
    VkDescriptorSetLayoutCreateInfo dslinfo = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 4,
        .pBindings = bindings,
    };
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    CHECK(5, "set_layout", vkCreateDescriptorSetLayout(device, &dslinfo, NULL, &dsl));
    VkPushConstantRange push = { VK_SHADER_STAGE_RAYGEN_BIT_KHR, 0, 2 * sizeof(uint32_t) };
    VkPipelineLayoutCreateInfo plinfo = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &push,
    };
    VkPipelineLayout pl = VK_NULL_HANDLE;
    CHECK(6, "pipeline_layout", vkCreatePipelineLayout(device, &plinfo, NULL, &pl));

    const uint32_t *spv[SH_COUNT] = { rtp_raygen_spv, rtp_miss_spv, rtp_shadow_spv, rtp_hit_spv,
                                      rtp_alpha_spv, rtp_sphere_spv, rtp_tag_spv };
    const size_t spv_size[SH_COUNT] = { sizeof(rtp_raygen_spv), sizeof(rtp_miss_spv),
                                        sizeof(rtp_shadow_spv), sizeof(rtp_hit_spv),
                                        sizeof(rtp_alpha_spv), sizeof(rtp_sphere_spv),
                                        sizeof(rtp_tag_spv) };
    VkShaderModule modules[SH_COUNT];
    for (uint32_t i = 0; i < SH_COUNT; i++) {
        VkShaderModuleCreateInfo sminfo = {
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = spv_size[i],
            .pCode = spv[i],
        };
        CHECK(7, "shader", vkCreateShaderModule(device, &sminfo, NULL, &modules[i]));
    }

    VkPipelineCache pipeline_cache = VK_NULL_HANDLE;
#ifdef RTPIPE_USE_CACHE
    struct sexos_nvk_cache_identity cache_id = {
        .vendor_id = props2.properties.vendorID,
        .device_id = props2.properties.deviceID,
    };
    memcpy(cache_id.pipeline_cache_uuid, props2.properties.pipelineCacheUUID,
           SEXOS_NVK_CACHE_UUID_SIZE);
    const char *env_cache = env("RTPIPE_CACHE_PATH");
    const char *cache_path = (env_cache != NULL && env_cache[0] != '\0') ? env_cache
                                                                         : RTPIPE_CACHE_PATH;
    void *cache_blob = NULL;
    size_t cache_blob_size = 0;
    uint64_t cache_load_t0 = now_ms();
    bool cache_hit = sexos_nvk_cache_load(cache_path, &cache_id, &cache_blob, &cache_blob_size);
    VkPipelineCacheCreateInfo pc_info = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
        .initialDataSize = cache_blob_size,
        .pInitialData = cache_blob,
    };
    if (vkCreatePipelineCache(device, &pc_info, NULL, &pipeline_cache) != VK_SUCCESS) {
        if (cache_hit) {
            /* Driver rejected cached payload; fall back cleanly to a cold cache. */
            cache_hit = false;
            cache_blob_size = 0;
            pc_info.initialDataSize = 0;
            pc_info.pInitialData = NULL;
            if (vkCreatePipelineCache(device, &pc_info, NULL, &pipeline_cache) != VK_SUCCESS)
                pipeline_cache = VK_NULL_HANDLE;
        } else {
            pipeline_cache = VK_NULL_HANDLE;
        }
    }
    free(cache_blob);
    uint64_t cache_load_ms = now_ms() - cache_load_t0;
#endif

    VkPipeline pipelines[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    for (int p = 0; p < 2; p++) {
        uint64_t t0 = now_ms();
        CHECK(8, p == 0 ? "pipeline_opaque" : "pipeline_alpha",
              make_pipeline(device, pl, pipeline_cache, modules, p == 1, &pipelines[p]));
        printf("[nvk.rtpipe] pipeline=%d ms=%" PRIu64 "\n", p + 1, now_ms() - t0);
    }
    if (env("RTPIPE_COMPILE_ONLY") != NULL) {
#ifdef RTPIPE_USE_CACHE
        save_pipeline_cache(device, pipeline_cache, cache_path, &cache_id,
                            cache_hit, cache_blob_size, cache_load_ms, true);
#endif
        if (pipeline_cache != VK_NULL_HANDLE)
            vkDestroyPipelineCache(device, pipeline_cache, NULL);
        printf("[nvk.rtpipe] compile only: pipelines made, nothing traced\n");
        return 0;
    }

    /* Inputs. */
    struct buffer vertices[RQ_BLAS_COUNT] = {0};
    for (uint32_t b = 0; b < RQ_BLAS_COUNT; b++) {
        VkDeviceSize size = rq_blases[b].triangle_count * 9 * sizeof(float);
        CHECK(9, "vertex_buffer",
              make_buffer(device, &mem_props, size,
                          VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                          &vertices[b]));
        memcpy(vertices[b].map, rq_blases[b].vertices, size);
    }
    struct buffer aabbs = {0}, sphere_buf = {0}, instances = {0}, rays = {0}, hits = {0};
    CHECK(9, "aabb_buffer",
          make_buffer(device, &mem_props, 2 * sizeof(VkAabbPositionsKHR),
                      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                      &aabbs));
    VkAabbPositionsKHR *box = aabbs.map;
    for (int s = 0; s < 2; s++) {
        box[s] = (VkAabbPositionsKHR){
            spheres[s][0] - spheres[s][3], spheres[s][1] - spheres[s][3],
            spheres[s][2] - spheres[s][3], spheres[s][0] + spheres[s][3],
            spheres[s][1] + spheres[s][3], spheres[s][2] + spheres[s][3],
        };
    }
    CHECK(9, "sphere_buffer",
          make_buffer(device, &mem_props, sizeof(spheres), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                      &sphere_buf));
    memcpy(sphere_buf.map, spheres, sizeof(spheres));
    CHECK(9, "instance_buffer",
          make_buffer(device, &mem_props, INSTANCE_TOTAL * sizeof(VkAccelerationStructureInstanceKHR),
                      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                      &instances));
    CHECK(9, "ray_buffer",
          make_buffer(device, &mem_props, RQ_RAY_COUNT * sizeof(struct gpu_ray),
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &rays));
    struct gpu_ray *gr = rays.map;
    for (uint32_t i = 0; i < RQ_RAY_COUNT; i++) {
        gr[i] = (struct gpu_ray){
            { rq_rays[i].o[0], rq_rays[i].o[1], rq_rays[i].o[2], rq_rays[i].tmin },
            { rq_rays[i].d[0], rq_rays[i].d[1], rq_rays[i].d[2], rq_rays[i].tmax },
            rq_rays[i].terminate_on_first_hit ? 0x4u : 0u, { 0, 0, 0 },
        };
    }
    CHECK(9, "hit_buffer",
          make_buffer(device, &mem_props, RQ_RAY_COUNT * sizeof(struct gpu_hit),
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &hits));

    VkCommandPoolCreateInfo cpool_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = 0,
    };
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    CHECK(10, "command_pool", vkCreateCommandPool(device, &cpool_info, NULL, &cmd_pool));
    VkCommandBufferAllocateInfo cbinfo = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    CHECK(10, "command_buffer", vkAllocateCommandBuffers(device, &cbinfo, &cmd));
    VkFenceCreateInfo finfo = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkFence fence = VK_NULL_HANDLE;
    CHECK(10, "fence", vkCreateFence(device, &finfo, NULL, &fence));

    VkDescriptorPoolSize pool_sizes[2] = {
        { VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 2 },
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6 },
    };
    VkDescriptorPoolCreateInfo dpinfo = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 2,
        .poolSizeCount = 2,
        .pPoolSizes = pool_sizes,
    };
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    CHECK(11, "descriptor_pool", vkCreateDescriptorPool(device, &dpinfo, NULL, &dpool));

    FILE *expect_out = NULL;
    const char *expect_path = env("RTPIPE_WRITE_EXPECT");
    if (expect_path != NULL) {
        expect_out = fopen(expect_path, "w");
        if (expect_out == NULL)
            STOP(12, "expect_file", 0);
        fprintf(expect_out, "// SPDX-License-Identifier: MIT\n"
                "// Expected answers of sexos_nvk_rtpipe_check.c, written by it on\n"
                "// lavapipe (RTPIPE_WRITE_EXPECT). Do not edit by hand.\n#pragma once\n"
                "#include <stdint.h>\n\n#define RTP_HAVE_EXPECT 1\n"
                "struct rtp_expect { float t; int32_t instance; uint32_t primitive; float u;"
                " uint32_t shadow; uint32_t callable; };\n");
    }

    int failed = 0;
    for (int p = 0; p < 2; p++) {
        struct accel blas[BLAS_TOTAL] = {0}, tlas = {0};
        uint64_t t0 = now_ms();
        CHECK(20 + p, p == 0 ? "build_opaque" : "build_alpha",
              build_scene(device, queue, cmd, fence, &mem_props, vertices, &aabbs, &instances,
                          p == 0, blas, &tlas));
        uint64_t build_ms = now_ms() - t0;

        struct sbt sbt = {0};
        CHECK(22, "sbt", make_sbt(device, &mem_props, &rt_props, pipelines[p], &sbt));

        VkDescriptorSetAllocateInfo dsinfo = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = dpool,
            .descriptorSetCount = 1,
            .pSetLayouts = &dsl,
        };
        VkDescriptorSet set = VK_NULL_HANDLE;
        CHECK(23, "descriptor_set", vkAllocateDescriptorSets(device, &dsinfo, &set));
        VkWriteDescriptorSetAccelerationStructureKHR as_write = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
            .accelerationStructureCount = 1,
            .pAccelerationStructures = &tlas.handle,
        };
        VkDescriptorBufferInfo ray_info = { rays.buffer, 0, VK_WHOLE_SIZE };
        VkDescriptorBufferInfo hit_info = { hits.buffer, 0, VK_WHOLE_SIZE };
        VkDescriptorBufferInfo sphere_info = { sphere_buf.buffer, 0, VK_WHOLE_SIZE };
        VkWriteDescriptorSet writes[4] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .pNext = &as_write, .dstSet = set,
              .dstBinding = 0, .descriptorCount = 1,
              .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = 1,
              .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
              .pBufferInfo = &ray_info },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = 2,
              .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
              .pBufferInfo = &hit_info },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = 3,
              .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
              .pBufferInfo = &sphere_info },
        };
        vkUpdateDescriptorSets(device, 4, writes, 0, NULL);

        memset(hits.map, 0xee, RQ_RAY_COUNT * sizeof(struct gpu_hit));
        submit_step = p == 0 ? "trace_opaque" : "trace_alpha";
        t0 = now_ms();
        CHECK(24 + p, submit_step,
              trace(device, queue, cmd, fence, pipelines[p], pl, set, &sbt));
        uint64_t trace_ms = now_ms() - t0;

        const struct gpu_hit *got = hits.map;
        printf("[nvk.rtpipe] pass=%d traced build_ms=%" PRIu64 " trace_ms=%" PRIu64 "\n", p + 1,
               build_ms, trace_ms);
        if (expect_out != NULL) {
            write_expect(expect_out, p == 0 ? "rtp_expected_opaque" : "rtp_expected_alpha", got);
        } else {
#ifdef RTP_HAVE_EXPECT
            uint32_t nhits;
            float max_dt;
            uint32_t wrong = compare(got, p == 0 ? rtp_expected_opaque : rtp_expected_alpha,
                                     p + 1, &nhits, &max_dt);
            printf("[nvk.rtpipe] pass=%d %s hits=%" PRIu32 " wrong=%" PRIu32 " max_dt=%.6f"
                   " build_ms=%" PRIu64 " trace_ms=%" PRIu64 "\n",
                   p + 1, p == 0 ? "opaque" : "alpha", nhits, wrong, (double)max_dt,
                   build_ms, trace_ms);
            failed |= wrong != 0;
#else
            printf("[nvk.rtpipe] no expected answers compiled in\n");
            failed = 1;
#endif
        }

        free_buffer(device, &sbt.buffer);
        for (uint32_t b = 0; b < BLAS_TOTAL; b++)
            free_accel(device, &blas[b]);
        free_accel(device, &tlas);
    }
    if (expect_out != NULL)
        fclose(expect_out);

#ifdef RTPIPE_USE_CACHE
    save_pipeline_cache(device, pipeline_cache, cache_path, &cache_id,
                        cache_hit, cache_blob_size, cache_load_ms, failed == 0);
#endif
    if (pipeline_cache != VK_NULL_HANDLE)
        vkDestroyPipelineCache(device, pipeline_cache, NULL);

    printf("[nvk.rtpipe] %s\n", failed ? "FAILED" : "complete");
    return failed ? 30 : 0;
}
