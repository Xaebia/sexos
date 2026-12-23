/* SPDX-License-Identifier: MIT */
/*
 * Persistent VkPipelineCache envelope for Mesa NVK on SexOS.
 *
 * Mesa 26.3.3 requires zlib or zstd to enable its internal on-disk shader
 * cache (-Dshader-cache=enabled fails Meson configure with "Shader Cache
 * requires compression" when -Dzlib=disabled -Dzstd=disabled). Because the
 * SexOS LLVM SDK does not ship zlib/zstd, SexOS Vulkan programs persist
 * compiled NAK SM86 pipelines via Vulkan's standard VkPipelineCache API
 * (vkCreatePipelineCache / vkGetPipelineCacheData) wrapped in this small,
 * checksummed, GPU-identity-pinned file envelope.
 */
#ifndef SEXOS_NVK_CACHE_H
#define SEXOS_NVK_CACHE_H 1

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define SEXOS_NVK_CACHE_DEFAULT_PATH "/data/cache/nvk_pipeline.bin"
#define SEXOS_NVK_CACHE_MAGIC        UINT32_C(0x53585043) /* "SXPC" */
#define SEXOS_NVK_CACHE_VERSION      UINT32_C(1)
#define SEXOS_NVK_CACHE_UUID_SIZE    16u
/* Cap single-file cache load at 16 MiB so corrupt lengths cannot OOM. */
#define SEXOS_NVK_CACHE_MAX_BYTES    (16u * 1024u * 1024u)

struct sexos_nvk_cache_identity {
   uint32_t vendor_id;
   uint32_t device_id;
   uint8_t pipeline_cache_uuid[SEXOS_NVK_CACHE_UUID_SIZE];
};

/* Fixed 40-byte little-endian on-disk header preceding the raw VkPipelineCache
 * blob returned by vkGetPipelineCacheData(). */
struct sexos_nvk_cache_header {
   uint32_t magic;
   uint32_t version;
   uint32_t vendor_id;
   uint32_t device_id;
   uint8_t uuid[SEXOS_NVK_CACHE_UUID_SIZE];
   uint32_t payload_bytes;
   uint32_t payload_crc32;
};

_Static_assert(sizeof(struct sexos_nvk_cache_header) == 40,
               "sexos_nvk_cache_header size");

/* IEEE 802.3 CRC-32 over arbitrary bytes. */
uint32_t sexos_nvk_cache_crc32(const void *data, size_t len);

/* Load and validate a persisted VkPipelineCache payload from `path`.
 * On hit, allocates `*out_data` via malloc() (caller must free()), sets
 * `*out_size` to the raw VkPipelineCache blob length, and returns true.
 * On miss, identity mismatch, or corruption, leaves `*out_data = NULL`,
 * `*out_size = 0`, and returns false. */
bool sexos_nvk_cache_load(const char *path,
                          const struct sexos_nvk_cache_identity *id,
                          void **out_data,
                          size_t *out_size);

/* Persist a raw VkPipelineCache blob to `path`, creating parent directories
 * as needed and writing via a sibling `.tmp` file + rename() when possible.
 * Returns true if the cache file was written cleanly. */
bool sexos_nvk_cache_save(const char *path,
                          const struct sexos_nvk_cache_identity *id,
                          const void *data,
                          size_t size);

#endif
