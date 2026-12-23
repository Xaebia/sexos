/*
 * bvh_dump: build a set of tiny, known acceleration structures on a
 * Vulkan driver and save, for each one:
 *   - <name>.raw : the raw bytes of the AS backing VkBuffer (vkCmdCopyBuffer)
 *   - <name>.ser : vkCmdCopyAccelerationStructureToMemoryKHR output
 * plus manifest.json, which describes the scenes, sizes and device
 * addresses, so pointers inside the dumps can be relocated.
 *
 * It is meant for the NVIDIA proprietary Linux driver. The dumps are for
 * studying the BVH format only. Keep them private and never commit them.
 * Lavapipe (VK_DRIVER_FILES=.../lvp_icd.json) is used for smoke tests.
 *
 * Build: cc -std=c11 -O1 -Wall -Wextra -o bvh_dump bvh_dump.c -lvulkan
 * Run:   ./bvh_dump [outdir]      (BVH_DUMP_DEVICE=<n> picks a GPU)
 */
#define _POSIX_C_SOURCE 200809L
#include <vulkan/vulkan.h>
#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#define CHECK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { \
    fprintf(stderr, "bvh_dump: %s failed: %d (line %d)\n", #x, r_, __LINE__); exit(2); } } while (0)

static VkInstance inst;
static VkPhysicalDevice pdev;
static VkDevice dev;
static VkQueue queue;
static uint32_t qfam;
static VkCommandPool pool;
static VkPhysicalDeviceMemoryProperties memprops;

static PFN_vkGetAccelerationStructureBuildSizesKHR pGetSizes;
static PFN_vkCreateAccelerationStructureKHR pCreateAS;
static PFN_vkDestroyAccelerationStructureKHR pDestroyAS;
static PFN_vkCmdBuildAccelerationStructuresKHR pCmdBuild;
static PFN_vkCmdCopyAccelerationStructureToMemoryKHR pCmdSerialize;
static PFN_vkCmdWriteAccelerationStructuresPropertiesKHR pCmdWriteProps;
static PFN_vkGetAccelerationStructureDeviceAddressKHR pGetASAddr;

/* ---------- buffers ---------- */
struct buf { VkBuffer b; VkDeviceMemory m; VkDeviceSize size; VkDeviceAddress addr; void *map; };

static uint32_t find_mem(uint32_t bits, VkMemoryPropertyFlags want)
{
    for (uint32_t i = 0; i < memprops.memoryTypeCount; i++)
        if ((bits & (1u << i)) && (memprops.memoryTypes[i].propertyFlags & want) == want)
            return i;
    return UINT32_MAX;
}

static struct buf buf_new(VkDeviceSize size, VkBufferUsageFlags usage, int host)
{
    struct buf r = { .size = size };
    usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size ? size : 4,
                              .usage = usage, .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
    CHECK(vkCreateBuffer(dev, &bi, NULL, &r.b));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, r.b, &mr);
    VkMemoryPropertyFlags want = host ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                                      : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    uint32_t mt = find_mem(mr.memoryTypeBits, want);
    if (mt == UINT32_MAX) mt = find_mem(mr.memoryTypeBits, 0);
    VkMemoryAllocateFlagsInfo fi = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
                                     .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT };
    VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &fi, mr.size, mt };
    CHECK(vkAllocateMemory(dev, &ai, NULL, &r.m));
    CHECK(vkBindBufferMemory(dev, r.b, r.m, 0));
    VkBufferDeviceAddressInfo da = { VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = r.b };
    r.addr = vkGetBufferDeviceAddress(dev, &da);
    if (host) CHECK(vkMapMemory(dev, r.m, 0, VK_WHOLE_SIZE, 0, &r.map));
    return r;
}

static struct buf buf_with(const void *data, VkDeviceSize size, VkBufferUsageFlags usage)
{
    struct buf r = buf_new(size, usage, 1);
    memcpy(r.map, data, size);
    return r;
}

static void buf_free(struct buf *b)
{
    if (!b->b) return;
    vkDestroyBuffer(dev, b->b, NULL);
    vkFreeMemory(dev, b->m, NULL);
    memset(b, 0, sizeof(*b));
}

static VkCommandBuffer cmd_begin(void)
{
    VkCommandBufferAllocateInfo ai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool,
                                       .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    VkCommandBuffer cb;
    CHECK(vkAllocateCommandBuffers(dev, &ai, &cb));
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                    .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    CHECK(vkBeginCommandBuffer(cb, &bi));
    return cb;
}

static void cmd_submit(VkCommandBuffer cb)
{
    CHECK(vkEndCommandBuffer(cb));
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb };
    CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    CHECK(vkQueueWaitIdle(queue));
    vkFreeCommandBuffers(dev, pool, 1, &cb);
}

static void barrier(VkCommandBuffer cb)
{
    VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_TRANSFER_READ_BIT |
                         VK_ACCESS_HOST_READ_BIT };
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_TRANSFER_BIT |
                         VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
}

/* ---------- JSON manifest ---------- */
static FILE *mf;
static int mf_first_as = 1;
static void J(const char *fmt, ...)
{
    va_list ap; va_start(ap, fmt); vfprintf(mf, fmt, ap); va_end(ap);
}
static void jstr(const char *s)
{
    fputc('"', mf);
    for (; *s; s++) {
        if (*s == '"' || *s == '\\') fprintf(mf, "\\%c", *s);
        else if ((unsigned char)*s < 0x20) fprintf(mf, "\\u%04x", *s);
        else fputc(*s, mf);
    }
    fputc('"', mf);
}

static const char *outdir;
static void write_file(const char *name, const char *ext, const void *data, size_t size)
{
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s.%s", outdir, name, ext);
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(data, 1, size, f) != size) { fprintf(stderr, "bvh_dump: write %s: %s\n", path, strerror(errno)); exit(3); }
    fclose(f);
}

/* ---------- scenes ---------- */
#define MAXG 4
#define MAXP 16
struct geom {
    int aabb;                      /* 0 triangles, 1 AABBs */
    int count;                     /* triangles or AABBs */
    float v[MAXP * 3][3];          /* triangle vertices, 3 per triangle (non-indexed) */
    int indexed;                   /* use uint16 indices into v */
    int nverts;
    uint16_t idx[MAXP * 3];
    VkAabbPositionsKHR box[MAXP];
    VkGeometryFlagsKHR flags;
};
struct blas_desc { const char *name; int ngeom; struct geom g[MAXG]; VkBuildAccelerationStructureFlagsKHR bflags; };

struct inst_desc { int blas; float tx, ty, tz; float scale; uint32_t custom, mask, sbt, flags; };
struct tlas_desc { const char *name; int ninst; struct inst_desc i[8]; };

struct built {
    const char *name;
    VkAccelerationStructureKHR as;
    struct buf storage;
    VkDeviceAddress as_addr;
};

static uint64_t query_prop(VkAccelerationStructureKHR as, VkQueryType type)
{
    VkQueryPoolCreateInfo qi = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = type, .queryCount = 1 };
    VkQueryPool qp;
    CHECK(vkCreateQueryPool(dev, &qi, NULL, &qp));
    VkCommandBuffer cb = cmd_begin();
    vkCmdResetQueryPool(cb, qp, 0, 1);
    pCmdWriteProps(cb, 1, &as, type, qp, 0);
    cmd_submit(cb);
    uint64_t v = 0;
    CHECK(vkGetQueryPoolResults(dev, qp, 0, 1, sizeof(v), &v, sizeof(v),
                                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    vkDestroyQueryPool(dev, qp, NULL);
    return v;
}

/* Build one AS from geometry infos, dump it, describe it in the manifest. */
static struct built build_and_dump(const char *name, VkAccelerationStructureTypeKHR type,
                                   const VkAccelerationStructureGeometryKHR *geoms,
                                   const uint32_t *prims, uint32_t ngeom,
                                   VkBuildAccelerationStructureFlagsKHR bflags,
                                   void (*describe)(const void *), const void *ctx,
                                   const VkDeviceAddress *in_addrs, uint32_t n_in_addrs)
{
    struct built out = { .name = name };
    VkAccelerationStructureBuildGeometryInfoKHR bi = {
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
        .type = type, .flags = bflags, .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        .geometryCount = ngeom, .pGeometries = geoms };
    VkAccelerationStructureBuildSizesInfoKHR sz = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR };
    pGetSizes(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bi, prims, &sz);

    out.storage = buf_new(sz.accelerationStructureSize,
                          VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                          VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0);
    VkAccelerationStructureCreateInfoKHR ci = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
        .buffer = out.storage.b, .offset = 0, .size = sz.accelerationStructureSize, .type = type };
    CHECK(pCreateAS(dev, &ci, NULL, &out.as));
    VkAccelerationStructureDeviceAddressInfoKHR dai = {
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, .accelerationStructure = out.as };
    out.as_addr = pGetASAddr(dev, &dai);

    struct buf scratch = buf_new(sz.buildScratchSize + 256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
    bi.dstAccelerationStructure = out.as;
    bi.scratchData.deviceAddress = (scratch.addr + 255) & ~(VkDeviceAddress)255;

    VkAccelerationStructureBuildRangeInfoKHR ranges[MAXG];
    const VkAccelerationStructureBuildRangeInfoKHR *pr = ranges;
    for (uint32_t i = 0; i < ngeom; i++)
        ranges[i] = (VkAccelerationStructureBuildRangeInfoKHR){ .primitiveCount = prims[i] };

    /* Zero the storage first so untouched bytes read as 0 in the dump. */
    VkCommandBuffer cb = cmd_begin();
    vkCmdFillBuffer(cb, out.storage.b, 0, VK_WHOLE_SIZE, 0);
    barrier(cb);
    pCmdBuild(cb, 1, &bi, &pr);
    barrier(cb);
    cmd_submit(cb);
    buf_free(&scratch);

    /* Raw backing buffer. */
    struct buf rb = buf_new(sz.accelerationStructureSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 1);
    cb = cmd_begin();
    VkBufferCopy cp = { 0, 0, sz.accelerationStructureSize };
    vkCmdCopyBuffer(cb, out.storage.b, rb.b, 1, &cp);
    barrier(cb);
    cmd_submit(cb);
    write_file(name, "raw", rb.map, sz.accelerationStructureSize);
    buf_free(&rb);

    /* Serialized form. */
    uint64_t ser_size = query_prop(out.as, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR);
    uint64_t compact = (bflags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR)
                       ? query_prop(out.as, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR) : 0;
    struct buf sb = buf_new(ser_size + 256, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 1);
    memset(sb.map, 0, ser_size + 256);
    cb = cmd_begin();
    VkCopyAccelerationStructureToMemoryInfoKHR ti = {
        VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_TO_MEMORY_INFO_KHR, .src = out.as,
        .dst.deviceAddress = (sb.addr + 255) & ~(VkDeviceAddress)255,
        .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_SERIALIZE_KHR };
    pCmdSerialize(cb, &ti);
    barrier(cb);
    cmd_submit(cb);
    write_file(name, "ser", (char *)sb.map + (ti.dst.deviceAddress - sb.addr), ser_size);
    buf_free(&sb);

    J("%s\n    {\"name\": ", mf_first_as ? "" : ","); mf_first_as = 0;
    jstr(name);
    J(", \"type\": \"%s\", \"build_flags\": %u,\n", type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR ? "tlas" : "blas", bflags);
    J("     \"as_size\": %llu, \"build_scratch_size\": %llu, \"update_scratch_size\": %llu,\n",
      (unsigned long long)sz.accelerationStructureSize, (unsigned long long)sz.buildScratchSize,
      (unsigned long long)sz.updateScratchSize);
    J("     \"serialized_size\": %llu, \"compacted_size\": %llu,\n", (unsigned long long)ser_size, (unsigned long long)compact);
    J("     \"buffer_address\": \"0x%llx\", \"as_address\": \"0x%llx\",\n",
      (unsigned long long)out.storage.addr, (unsigned long long)out.as_addr);
    J("     \"input_addresses\": [");
    for (uint32_t i = 0; i < n_in_addrs; i++) J("%s\"0x%llx\"", i ? ", " : "", (unsigned long long)in_addrs[i]);
    J("],\n     \"raw_file\": \"%s.raw\", \"serialized_file\": \"%s.ser\",\n     \"scene\": ", name, name);
    describe(ctx);
    J("}");
    printf("[bvh_dump] %-18s %s size=%llu ser=%llu as=0x%llx\n", name,
           type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR ? "tlas" : "blas",
           (unsigned long long)sz.accelerationStructureSize, (unsigned long long)ser_size,
           (unsigned long long)out.as_addr);
    return out;
}

static void describe_blas(const void *p)
{
    const struct blas_desc *d = p;
    J("{\"geometries\": [");
    for (int gi = 0; gi < d->ngeom; gi++) {
        const struct geom *g = &d->g[gi];
        J("%s\n       {\"kind\": \"%s\", \"flags\": %u, \"count\": %d", gi ? "," : "",
          g->aabb ? "aabbs" : "triangles", g->flags, g->count);
        if (g->aabb) {
            J(", \"aabbs\": [");
            for (int i = 0; i < g->count; i++)
                J("%s[%g,%g,%g,%g,%g,%g]", i ? "," : "", g->box[i].minX, g->box[i].minY, g->box[i].minZ,
                  g->box[i].maxX, g->box[i].maxY, g->box[i].maxZ);
        } else {
            int nv = g->indexed ? g->nverts : g->count * 3;
            J(", \"vertex_format\": \"R32G32B32_SFLOAT\", \"vertex_stride\": 12, \"indexed\": %s, \"vertices\": [",
              g->indexed ? "\"uint16\"" : "false");
            for (int i = 0; i < nv; i++) J("%s[%g,%g,%g]", i ? "," : "", g->v[i][0], g->v[i][1], g->v[i][2]);
            if (g->indexed) {
                J("], \"indices\": [");
                for (int i = 0; i < g->count * 3; i++) J("%s%u", i ? "," : "", g->idx[i]);
            }
        }
        J("]}");
    }
    J("]}");
}

static struct blas_desc blases[16];
static struct built blas_built[16];
static int nblas;

static void describe_tlas(const void *p)
{
    const struct tlas_desc *d = p;
    J("{\"instances\": [");
    for (int i = 0; i < d->ninst; i++) {
        const struct inst_desc *s = &d->i[i];
        J("%s\n       {\"blas\": \"%s\", \"blas_address\": \"0x%llx\", \"transform_row_major_3x4\": "
          "[[%g,0,0,%g],[0,%g,0,%g],[0,0,%g,%g]], \"custom_index\": %u, \"mask\": %u, \"sbt_offset\": %u, \"flags\": %u}",
          i ? "," : "", blases[s->blas].name, (unsigned long long)blas_built[s->blas].as_addr,
          s->scale, s->tx, s->scale, s->ty, s->scale, s->tz, s->custom, s->mask, s->sbt, s->flags);
    }
    J("]}");
}

static int find_blas(const char *n)
{
    for (int i = 0; i < nblas; i++) if (!strcmp(blases[i].name, n)) return i;
    fprintf(stderr, "bvh_dump: no blas %s\n", n); exit(4);
}

static struct geom tri(float ax, float ay, float az, float bx, float by, float bz,
                       float cx, float cy, float cz, VkGeometryFlagsKHR flags)
{
    struct geom g = { .count = 1, .flags = flags };
    float v[3][3] = { { ax, ay, az }, { bx, by, bz }, { cx, cy, cz } };
    memcpy(g.v, v, sizeof(v));
    return g;
}

static void define_scenes(void)
{
    const VkGeometryFlagsKHR OP = VK_GEOMETRY_OPAQUE_BIT_KHR;
    const VkBuildAccelerationStructureFlagsKHR FT = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    struct blas_desc *b;

    /* 1 triangle, unit right triangle in z=0 */
    b = &blases[nblas++]; *b = (struct blas_desc){ "tri1", 1, .bflags = FT };
    b->g[0] = tri(0, 0, 0, 1, 0, 0, 0, 1, 0, OP);
    /* Same, non-opaque. */
    b = &blases[nblas++]; *b = (struct blas_desc){ "tri1_noopaque", 1, .bflags = FT };
    b->g[0] = tri(0, 0, 0, 1, 0, 0, 0, 1, 0, 0);
    /* Same, NO_DUPLICATE_ANY_HIT */
    b = &blases[nblas++]; *b = (struct blas_desc){ "tri1_nodupah", 1, .bflags = FT };
    b->g[0] = tri(0, 0, 0, 1, 0, 0, 0, 1, 0, VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR);
    /* Distinctive coordinates, to find vertex encoding. */
    b = &blases[nblas++]; *b = (struct blas_desc){ "tri1_distinct", 1, .bflags = FT };
    b->g[0] = tri(0.5f, 0.25f, 0.125f, 2.0f, 0.25f, 0.125f, 0.5f, 3.0f, 0.125f, OP);
    /* tri1 shifted by +0.5 x: diff against tri1. */
    b = &blases[nblas++]; *b = (struct blas_desc){ "tri1_shift_x", 1, .bflags = FT };
    b->g[0] = tri(0.5f, 0, 0, 1.5f, 0, 0, 0.5f, 1, 0, OP);
    /* tri1 with fast-build and compaction flags. */
    b = &blases[nblas++]; *b = (struct blas_desc){ "tri1_fastbuild_compact", 1,
        .bflags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR |
                  VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR };
    b->g[0] = tri(0, 0, 0, 1, 0, 0, 0, 1, 0, OP);
    /* 2 triangles: unit quad, indexed. */
    b = &blases[nblas++]; *b = (struct blas_desc){ "tri2_quad", 1, .bflags = FT };
    {
        struct geom g = { .count = 2, .flags = OP, .indexed = 1, .nverts = 4,
                          .v = { { 0, 0, 0 }, { 1, 0, 0 }, { 1, 1, 0 }, { 0, 1, 0 } },
                          .idx = { 0, 1, 2, 0, 2, 3 } };
        b->g[0] = g;
    }
    /* N=8 triangles in a line along +x, spaced 2 apart. */
    b = &blases[nblas++]; *b = (struct blas_desc){ "tri8_line", 1, .bflags = FT };
    b->g[0].count = 8; b->g[0].flags = OP;
    for (int i = 0; i < 8; i++) {
        float x = 2.0f * i;
        float v[3][3] = { { x, 0, 0 }, { x + 1, 0, 0 }, { x, 1, 0 } };
        memcpy(b->g[0].v[i * 3], v, sizeof(v));
    }
    /* 2 geometries: opaque tri + non-opaque tri. */
    b = &blases[nblas++]; *b = (struct blas_desc){ "tri_2geom", 2, .bflags = FT };
    b->g[0] = tri(0, 0, 0, 1, 0, 0, 0, 1, 0, OP);
    b->g[1] = tri(2, 0, 0, 3, 0, 0, 2, 1, 0, 0);
    /* 1 AABB. */
    b = &blases[nblas++]; *b = (struct blas_desc){ "aabb1", 1, .bflags = FT };
    b->g[0].aabb = 1; b->g[0].count = 1; b->g[0].flags = OP;
    b->g[0].box[0] = (VkAabbPositionsKHR){ 0, 0, 0, 1, 1, 1 };
    /* 1 AABB, non-opaque, distinctive. */
    b = &blases[nblas++]; *b = (struct blas_desc){ "aabb1_distinct_noopaque", 1, .bflags = FT };
    b->g[0].aabb = 1; b->g[0].count = 1;
    b->g[0].box[0] = (VkAabbPositionsKHR){ 0.5f, 0.25f, 0.125f, 2.0f, 3.0f, 4.0f };
    /* 4 AABBs in a line. */
    b = &blases[nblas++]; *b = (struct blas_desc){ "aabb4_line", 1, .bflags = FT };
    b->g[0].aabb = 1; b->g[0].count = 4; b->g[0].flags = OP;
    for (int i = 0; i < 4; i++)
        b->g[0].box[i] = (VkAabbPositionsKHR){ 2.0f * i, 0, 0, 2.0f * i + 1, 1, 1 };
}

static const struct tlas_desc tlases[] = {
    { "tlas_tri1_identity", 1, { { .blas = 0, .scale = 1, .mask = 0xff } } },
    { "tlas_tri1_xform", 1, { { .blas = 0, .tx = 10, .ty = 20, .tz = 30, .scale = 2,
                                .custom = 0x123456, .mask = 0xa5, .sbt = 7 } } },
    { "tlas_tri1_flags", 4, {
        { .blas = 0, .tx = 0, .scale = 1, .custom = 1, .mask = 0x01,
          .flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR },
        { .blas = 0, .tx = 2, .scale = 1, .custom = 2, .mask = 0x02,
          .flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FLIP_FACING_BIT_KHR },
        { .blas = 0, .tx = 4, .scale = 1, .custom = 3, .mask = 0x04,
          .flags = VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR },
        { .blas = 0, .tx = 6, .scale = 1, .custom = 4, .mask = 0x08,
          .flags = VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR } } },
    { "tlas_mixed", 2, { { .blas = 0, .scale = 1, .mask = 0xff },
                         { .blas = 9, .tx = 3, .scale = 1, .custom = 9, .mask = 0xff, .sbt = 1 } } },
    { "tlas_17inst", 0, { { 0 } } }, /* filled in main: crosses a 16-instance page */
};

int main(int argc, char **argv)
{
    outdir = argc > 1 ? argv[1] : "bvh_dump_out";
    if (mkdir(outdir, 0755) && errno != EEXIST) { perror(outdir); return 3; }

    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "bvh_dump",
                              .apiVersion = VK_API_VERSION_1_2 };
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
    CHECK(vkCreateInstance(&ici, NULL, &inst));
    uint32_t n = 0;
    CHECK(vkEnumeratePhysicalDevices(inst, &n, NULL));
    if (!n) { fprintf(stderr, "bvh_dump: no Vulkan device\n"); return 10; }
    VkPhysicalDevice pds[16];
    if (n > 16) n = 16;
    CHECK(vkEnumeratePhysicalDevices(inst, &n, pds));
    const char *sel = getenv("BVH_DUMP_DEVICE");
    uint32_t di = sel ? (uint32_t)atoi(sel) : 0;
    if (di >= n) di = 0;
    pdev = pds[di];
    vkGetPhysicalDeviceMemoryProperties(pdev, &memprops);

    VkPhysicalDeviceDriverProperties drv = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES };
    VkPhysicalDeviceAccelerationStructurePropertiesKHR asp = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR, &drv };
    VkPhysicalDeviceProperties2 p2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &asp };
    vkGetPhysicalDeviceProperties2(pdev, &p2);
    printf("[bvh_dump] device %u: %s (%s %s)\n", di, p2.properties.deviceName, drv.driverName, drv.driverInfo);

    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pdev, &nq, NULL);
    VkQueueFamilyProperties qf[16];
    if (nq > 16) nq = 16;
    vkGetPhysicalDeviceQueueFamilyProperties(pdev, &nq, qf);
    qfam = UINT32_MAX;
    for (uint32_t i = 0; i < nq; i++)
        if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }
    if (qfam == UINT32_MAX) { fprintf(stderr, "bvh_dump: no compute queue\n"); return 10; }

    VkPhysicalDeviceAccelerationStructureFeaturesKHR asf = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, .accelerationStructure = VK_TRUE };
    VkPhysicalDeviceBufferDeviceAddressFeatures bda = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES, &asf, .bufferDeviceAddress = VK_TRUE };
    const char *exts[] = { VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
                           VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME };
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = qfam,
                                    .queueCount = 1, .pQueuePriorities = &prio };
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &bda, .queueCreateInfoCount = 1,
                               .pQueueCreateInfos = &qci, .enabledExtensionCount = 2, .ppEnabledExtensionNames = exts };
    VkResult dr = vkCreateDevice(pdev, &dci, NULL, &dev);
    if (dr != VK_SUCCESS) { fprintf(stderr, "bvh_dump: vkCreateDevice: %d (no AS support?)\n", dr); return 11; }
    vkGetDeviceQueue(dev, qfam, 0, &queue);
    VkCommandPoolCreateInfo pci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                    .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = qfam };
    CHECK(vkCreateCommandPool(dev, &pci, NULL, &pool));

#define LOAD(var, nm) var = (void *)vkGetDeviceProcAddr(dev, nm); if (!var) { fprintf(stderr, "missing %s\n", nm); return 11; }
    LOAD(pGetSizes, "vkGetAccelerationStructureBuildSizesKHR");
    LOAD(pCreateAS, "vkCreateAccelerationStructureKHR");
    LOAD(pDestroyAS, "vkDestroyAccelerationStructureKHR");
    LOAD(pCmdBuild, "vkCmdBuildAccelerationStructuresKHR");
    LOAD(pCmdSerialize, "vkCmdCopyAccelerationStructureToMemoryKHR");
    LOAD(pCmdWriteProps, "vkCmdWriteAccelerationStructuresPropertiesKHR");
    LOAD(pGetASAddr, "vkGetAccelerationStructureDeviceAddressKHR");

    char mpath[1024];
    snprintf(mpath, sizeof(mpath), "%s/manifest.json", outdir);
    mf = fopen(mpath, "w");
    if (!mf) { perror(mpath); return 3; }
    J("{\n  \"tool\": \"bvh_dump\", \"note\": \"study only; private, never commit\",\n  \"device\": {\"name\": ");
    jstr(p2.properties.deviceName);
    J(", \"vendor_id\": \"0x%04x\", \"device_id\": \"0x%04x\", \"driver_version\": \"0x%08x\", \"api_version\": \"0x%08x\",\n"
      "    \"driver_id\": %d, \"driver_name\": ", p2.properties.vendorID, p2.properties.deviceID,
      p2.properties.driverVersion, p2.properties.apiVersion, drv.driverID);
    jstr(drv.driverName); J(", \"driver_info\": "); jstr(drv.driverInfo);
    J(", \"pipeline_cache_uuid\": \"");
    for (unsigned i = 0; i < VK_UUID_SIZE; i++) J("%02x", p2.properties.pipelineCacheUUID[i]);
    J("\",\n    \"min_as_scratch_offset_alignment\": %u, \"max_instance_count\": %llu},\n  \"structures\": [",
      asp.minAccelerationStructureScratchOffsetAlignment, (unsigned long long)asp.maxInstanceCount);

    define_scenes();

    /* BLASes */
    for (int bi = 0; bi < nblas; bi++) {
        struct blas_desc *d = &blases[bi];
        VkAccelerationStructureGeometryKHR g[MAXG];
        uint32_t prims[MAXG];
        struct buf inputs[MAXG * 2];
        VkDeviceAddress addrs[MAXG * 2];
        int nin = 0;
        for (int gi = 0; gi < d->ngeom; gi++) {
            struct geom *s = &d->g[gi];
            g[gi] = (VkAccelerationStructureGeometryKHR){ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
                                                          .flags = s->flags };
            prims[gi] = s->count;
            VkBufferUsageFlags u = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
            if (s->aabb) {
                inputs[nin] = buf_with(s->box, sizeof(VkAabbPositionsKHR) * s->count, u);
                g[gi].geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
                g[gi].geometry.aabbs = (VkAccelerationStructureGeometryAabbsDataKHR){
                    VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR,
                    .data.deviceAddress = inputs[nin].addr, .stride = sizeof(VkAabbPositionsKHR) };
                addrs[nin] = inputs[nin].addr; nin++;
            } else {
                int nv = s->indexed ? s->nverts : s->count * 3;
                inputs[nin] = buf_with(s->v, sizeof(float) * 3 * nv, u);
                g[gi].geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
                g[gi].geometry.triangles = (VkAccelerationStructureGeometryTrianglesDataKHR){
                    VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
                    .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT, .vertexData.deviceAddress = inputs[nin].addr,
                    .vertexStride = 12, .maxVertex = nv - 1, .indexType = VK_INDEX_TYPE_NONE_KHR };
                addrs[nin] = inputs[nin].addr; nin++;
                if (s->indexed) {
                    inputs[nin] = buf_with(s->idx, sizeof(uint16_t) * 3 * s->count, u);
                    g[gi].geometry.triangles.indexType = VK_INDEX_TYPE_UINT16;
                    g[gi].geometry.triangles.indexData.deviceAddress = inputs[nin].addr;
                    addrs[nin] = inputs[nin].addr; nin++;
                }
            }
        }
        blas_built[bi] = build_and_dump(d->name, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, g, prims,
                                        d->ngeom, d->bflags, describe_blas, d, addrs, nin);
        for (int i = 0; i < nin; i++) buf_free(&inputs[i]);
    }

    /* TLASes */
    int aabb1 = find_blas("aabb1");
    for (size_t ti = 0; ti < sizeof(tlases) / sizeof(tlases[0]); ti++) {
        struct tlas_desc d = tlases[ti];
        if (!strcmp(d.name, "tlas_17inst")) {
            /* only 8 descriptors fit in the struct: describe the pattern */
            d.ninst = 8;
            for (int i = 0; i < 8; i++)
                d.i[i] = (struct inst_desc){ .blas = 0, .tx = 2.0f * i, .scale = 1, .custom = (uint32_t)i, .mask = 0xff };
        }
        for (int i = 0; i < d.ninst; i++)
            if (d.i[i].blas == 9) d.i[i].blas = aabb1;
        int count = !strcmp(d.name, "tlas_17inst") ? 17 : d.ninst;
        VkAccelerationStructureInstanceKHR ins[17];
        for (int i = 0; i < count; i++) {
            const struct inst_desc *s = &d.i[i < d.ninst ? i : d.ninst - 1];
            float tx = i < d.ninst ? s->tx : 2.0f * i;
            ins[i] = (VkAccelerationStructureInstanceKHR){
                .transform = { { { s->scale, 0, 0, tx }, { 0, s->scale, 0, s->ty }, { 0, 0, s->scale, s->tz } } },
                .instanceCustomIndex = i < d.ninst ? s->custom : (uint32_t)i, .mask = s->mask,
                .instanceShaderBindingTableRecordOffset = s->sbt, .flags = s->flags,
                .accelerationStructureReference = blas_built[s->blas].as_addr };
        }
        struct buf ib = buf_with(ins, sizeof(ins[0]) * count,
                                 VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR);
        VkAccelerationStructureGeometryKHR g = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
            .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
            .geometry.instances = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
                                    .arrayOfPointers = VK_FALSE, .data.deviceAddress = ib.addr } };
        uint32_t prims = (uint32_t)count;
        struct built t = build_and_dump(d.name, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, &g, &prims, 1,
                                        VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
                                        describe_tlas, &d, &ib.addr, 1);
        if (count != d.ninst)
            J(",\n    {\"name\": \"%s_note\", \"type\": \"note\", \"text\": \"%d instances of tri1, instance i at x=2i, custom_index=i, mask=0xff\"}",
              d.name, count);
        pDestroyAS(dev, t.as, NULL);
        buf_free(&t.storage);
        buf_free(&ib);
    }
    J("\n  ]\n}\n");
    fclose(mf);

    for (int i = 0; i < nblas; i++) { pDestroyAS(dev, blas_built[i].as, NULL); buf_free(&blas_built[i].storage); }
    vkDestroyCommandPool(dev, pool, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    printf("[bvh_dump] done: %s\n", mpath);
    return 0;
}
