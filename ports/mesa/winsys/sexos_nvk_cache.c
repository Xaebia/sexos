/* SPDX-License-Identifier: MIT */
/* Persistent VkPipelineCache envelope for Mesa NVK on SexOS. */
#include "sexos_nvk_cache.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

uint32_t
sexos_nvk_cache_crc32(const void *data, size_t len)
{
   const uint8_t *p = (const uint8_t *)data;
   uint32_t crc = UINT32_C(0xffffffff);
   for (size_t i = 0; i < len; i++) {
      crc ^= p[i];
      for (unsigned b = 0; b < 8u; b++) {
         uint32_t mask = -(crc & 1u);
         crc = (crc >> 1) ^ (UINT32_C(0xedb88320) & mask);
      }
   }
   return ~crc;
}

static void
ensure_parent_dirs(const char *path)
{
   size_t len = strlen(path);
   if (len == 0 || len >= 512u)
      return;
   char buf[512];
   memcpy(buf, path, len + 1u);
   for (size_t i = 1; i < len; i++) {
      if (buf[i] == '/') {
         buf[i] = '\0';
         (void)mkdir(buf, 0755);
         buf[i] = '/';
      }
   }
}

bool
sexos_nvk_cache_load(const char *path,
                     const struct sexos_nvk_cache_identity *id,
                     void **out_data,
                     size_t *out_size)
{
   if (out_data)
      *out_data = NULL;
   if (out_size)
      *out_size = 0;
   if (!path || !id || !out_data || !out_size)
      return false;

   FILE *f = fopen(path, "rb");
   if (!f)
      return false;

   struct sexos_nvk_cache_header hdr;
   if (fread(&hdr, sizeof(hdr), 1, f) != 1) {
      fclose(f);
      return false;
   }

   if (hdr.magic != SEXOS_NVK_CACHE_MAGIC ||
       hdr.version != SEXOS_NVK_CACHE_VERSION ||
       hdr.vendor_id != id->vendor_id ||
       hdr.device_id != id->device_id ||
       memcmp(hdr.uuid, id->pipeline_cache_uuid, SEXOS_NVK_CACHE_UUID_SIZE) != 0 ||
       hdr.payload_bytes == 0 ||
       hdr.payload_bytes > SEXOS_NVK_CACHE_MAX_BYTES) {
      fclose(f);
      return false;
   }

   void *buf = malloc(hdr.payload_bytes);
   if (!buf) {
      fclose(f);
      return false;
   }

   if (fread(buf, 1, hdr.payload_bytes, f) != hdr.payload_bytes) {
      free(buf);
      fclose(f);
      return false;
   }

   /* Reject trailing garbage so partial overwrites cannot slip past. */
   uint8_t extra = 0;
   if (fread(&extra, 1, 1, f) != 0) {
      free(buf);
      fclose(f);
      return false;
   }
   fclose(f);

   if (sexos_nvk_cache_crc32(buf, hdr.payload_bytes) != hdr.payload_crc32) {
      free(buf);
      return false;
   }

   *out_data = buf;
   *out_size = hdr.payload_bytes;
   return true;
}

static bool
write_envelope(const char *target,
               const struct sexos_nvk_cache_header *hdr,
               const void *data,
               size_t size)
{
   FILE *f = fopen(target, "wb");
   if (!f)
      return false;
   bool ok = fwrite(hdr, sizeof(*hdr), 1, f) == 1 &&
             fwrite(data, 1, size, f) == size;
   if (fclose(f) != 0)
      ok = false;
   return ok;
}

bool
sexos_nvk_cache_save(const char *path,
                     const struct sexos_nvk_cache_identity *id,
                     const void *data,
                     size_t size)
{
   if (!path || !id || !data || size == 0 || size > SEXOS_NVK_CACHE_MAX_BYTES)
      return false;

   ensure_parent_dirs(path);

   struct sexos_nvk_cache_header hdr = {
      .magic = SEXOS_NVK_CACHE_MAGIC,
      .version = SEXOS_NVK_CACHE_VERSION,
      .vendor_id = id->vendor_id,
      .device_id = id->device_id,
      .payload_bytes = (uint32_t)size,
      .payload_crc32 = sexos_nvk_cache_crc32(data, size),
   };
   memcpy(hdr.uuid, id->pipeline_cache_uuid, SEXOS_NVK_CACHE_UUID_SIZE);

   size_t plen = strlen(path);
   if (plen + 5u < 512u) {
      char tmp[512];
      memcpy(tmp, path, plen);
      memcpy(tmp + plen, ".tmp", 5u);
      if (write_envelope(tmp, &hdr, data, size)) {
         if (rename(tmp, path) == 0)
            return true;
         (void)remove(tmp);
      }
   }

   /* Fallback for filesystems where rename-over-existing is unsupported. */
   return write_envelope(path, &hdr, data, size);
}
