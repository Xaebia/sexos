/* SPDX-License-Identifier: MIT */
/* Host test: persistent VkPipelineCache envelope (save, load, CRC, identity). */
#include "sexos_nvk_cache.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t crc32_ref(const void *data, size_t len)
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

int main(void)
{
   const char *path = "/tmp/sexos-nvk-cache-test/sub/nvk_pipeline.bin";
   const char *tmp_path = "/tmp/sexos-nvk-cache-test/sub/nvk_pipeline.bin.tmp";
   (void)remove(path);
   (void)remove(tmp_path);

   struct sexos_nvk_cache_identity rtx3070 = {
      .vendor_id = 0x10deu,
      .device_id = 0x24ddu,
      .pipeline_cache_uuid = {
         0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef,
         0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe,
      },
   };

   /* Standard IEEE 802.3 CRC-32 check vector: "123456789" -> 0xCBF43926. */
   assert(sexos_nvk_cache_crc32("123456789", 9) == UINT32_C(0xCBF43926));
   assert(sexos_nvk_cache_crc32("", 0) == UINT32_C(0x00000000));
   assert(sexos_nvk_cache_crc32(NULL, 0) == UINT32_C(0x00000000));
   assert(sexos_nvk_cache_crc32(NULL, 16) == UINT32_C(0x00000000));

   /* Verify slicing-by-8 matches bit-by-bit reference across all tail lengths
    * and a 64 KiB pseudo-random buffer exercising every table entry. */
   uint8_t *rand_buf = malloc(65536u);
   assert(rand_buf != NULL);
   uint32_t lcg = UINT32_C(0x12345678);
   for (size_t i = 0; i < 65536u; i++) {
      lcg = lcg * UINT32_C(1664525) + UINT32_C(1013904223);
      rand_buf[i] = (uint8_t)(lcg >> 24);
   }
   for (size_t n = 0; n <= 65u; n++)
      assert(sexos_nvk_cache_crc32(rand_buf, n) == crc32_ref(rand_buf, n));
   assert(sexos_nvk_cache_crc32(rand_buf + 1, 65535u) == crc32_ref(rand_buf + 1, 65535u));
   assert(sexos_nvk_cache_crc32(rand_buf, 65536u) == crc32_ref(rand_buf, 65536u));
   free(rand_buf);

   /* Cold miss when cache file does not exist. */
   void *loaded = (void *)0x1;
   size_t loaded_len = 99;
   assert(!sexos_nvk_cache_load(path, &rtx3070, &loaded, &loaded_len));
   assert(loaded == NULL && loaded_len == 0);

   /* Save + warm hit round-trip (creates parent dirs automatically, no .tmp left). */
   uint8_t blob[256];
   for (size_t i = 0; i < sizeof(blob); i++)
      blob[i] = (uint8_t)(i * 3u + 7u);
   assert(sexos_nvk_cache_save(path, &rtx3070, blob, sizeof(blob)));
   FILE *tmpf = fopen(tmp_path, "rb");
   assert(tmpf == NULL);

   assert(sexos_nvk_cache_load(path, &rtx3070, &loaded, &loaded_len));
   assert(loaded != NULL && loaded_len == sizeof(blob));
   assert(memcmp(loaded, blob, sizeof(blob)) == 0);
   free(loaded);

   /* Wrong device ID or UUID must be rejected cleanly (cache miss, no crash). */
   struct sexos_nvk_cache_identity other_dev = rtx3070;
   other_dev.device_id = 0x2484u;
   assert(!sexos_nvk_cache_load(path, &other_dev, &loaded, &loaded_len));
   assert(loaded == NULL && loaded_len == 0);

   struct sexos_nvk_cache_identity other_uuid = rtx3070;
   other_uuid.pipeline_cache_uuid[15] ^= 0x01u;
   assert(!sexos_nvk_cache_load(path, &other_uuid, &loaded, &loaded_len));
   assert(loaded == NULL && loaded_len == 0);

   /* Overwrite with a larger blob and verify atomic replacement works. */
   uint8_t blob2[512];
   for (size_t i = 0; i < sizeof(blob2); i++)
      blob2[i] = (uint8_t)(i ^ 0xa5u);
   assert(sexos_nvk_cache_save(path, &rtx3070, blob2, sizeof(blob2)));
   assert(sexos_nvk_cache_load(path, &rtx3070, &loaded, &loaded_len));
   assert(loaded_len == sizeof(blob2) && memcmp(loaded, blob2, sizeof(blob2)) == 0);
   free(loaded);

   /* Single-bit corruption in payload must fail CRC-32 check. */
   FILE *f = fopen(path, "r+b");
   assert(f != NULL);
   assert(fseek(f, (long)sizeof(struct sexos_nvk_cache_header) + 17, SEEK_SET) == 0);
   uint8_t byte = 0;
   assert(fread(&byte, 1, 1, f) == 1);
   byte ^= 0x80u;
   assert(fseek(f, (long)sizeof(struct sexos_nvk_cache_header) + 17, SEEK_SET) == 0);
   assert(fwrite(&byte, 1, 1, f) == 1);
   assert(fclose(f) == 0);
   assert(!sexos_nvk_cache_load(path, &rtx3070, &loaded, &loaded_len));
   assert(loaded == NULL && loaded_len == 0);

   /* Trailing garbage after valid payload must be rejected. */
   assert(sexos_nvk_cache_save(path, &rtx3070, blob, sizeof(blob)));
   f = fopen(path, "ab");
   assert(f != NULL);
   uint8_t junk = 0x55u;
   assert(fwrite(&junk, 1, 1, f) == 1);
   assert(fclose(f) == 0);
   assert(!sexos_nvk_cache_load(path, &rtx3070, &loaded, &loaded_len));

   /* Wrong magic, wrong version, and truncated oversized length must be rejected. */
   struct sexos_nvk_cache_header bad_hdr = {
      .magic = SEXOS_NVK_CACHE_MAGIC ^ 1u,
      .version = SEXOS_NVK_CACHE_VERSION,
      .vendor_id = rtx3070.vendor_id,
      .device_id = rtx3070.device_id,
      .payload_bytes = sizeof(blob),
      .payload_crc32 = sexos_nvk_cache_crc32(blob, sizeof(blob)),
   };
   memcpy(bad_hdr.uuid, rtx3070.pipeline_cache_uuid, SEXOS_NVK_CACHE_UUID_SIZE);
   f = fopen(path, "wb");
   assert(f != NULL);
   assert(fwrite(&bad_hdr, sizeof(bad_hdr), 1, f) == 1);
   assert(fwrite(blob, 1, sizeof(blob), f) == sizeof(blob));
   assert(fclose(f) == 0);
   assert(!sexos_nvk_cache_load(path, &rtx3070, &loaded, &loaded_len));

   bad_hdr.magic = SEXOS_NVK_CACHE_MAGIC;
   bad_hdr.version = SEXOS_NVK_CACHE_VERSION + 1u;
   f = fopen(path, "wb");
   assert(f != NULL);
   assert(fwrite(&bad_hdr, sizeof(bad_hdr), 1, f) == 1);
   assert(fwrite(blob, 1, sizeof(blob), f) == sizeof(blob));
   assert(fclose(f) == 0);
   assert(!sexos_nvk_cache_load(path, &rtx3070, &loaded, &loaded_len));

   bad_hdr.version = SEXOS_NVK_CACHE_VERSION;
   bad_hdr.payload_bytes = SEXOS_NVK_CACHE_MAX_BYTES;
   f = fopen(path, "wb");
   assert(f != NULL);
   assert(fwrite(&bad_hdr, sizeof(bad_hdr), 1, f) == 1);
   assert(fwrite(blob, 1, 8, f) == 8);
   assert(fclose(f) == 0);
   assert(!sexos_nvk_cache_load(path, &rtx3070, &loaded, &loaded_len));

   /* Invalid inputs refused (parent-is-regular-file fails even as root). */
   assert(!sexos_nvk_cache_save(path, &rtx3070, blob, 0));
   assert(!sexos_nvk_cache_save(path, &rtx3070, blob, SEXOS_NVK_CACHE_MAX_BYTES + 1u));
   assert(!sexos_nvk_cache_save(path, &rtx3070, NULL, 16));
   assert(!sexos_nvk_cache_save(NULL, &rtx3070, blob, 16));
   assert(!sexos_nvk_cache_save("", &rtx3070, blob, 16));
   assert(!sexos_nvk_cache_load("", &rtx3070, &loaded, &loaded_len));
   char bad_child[512];
   assert(snprintf(bad_child, sizeof(bad_child), "%s/child.bin", path) < (int)sizeof(bad_child));
   assert(!sexos_nvk_cache_save(bad_child, &rtx3070, blob, 16));
   char bad_child_tmp[520];
   assert(snprintf(bad_child_tmp, sizeof(bad_child_tmp), "%s.tmp", bad_child) < (int)sizeof(bad_child_tmp));
   assert(fopen(bad_child_tmp, "rb") == NULL);

   /* Verify exact 16 MiB max-size boundary round-trips cleanly. */
   uint8_t *big = calloc(1, SEXOS_NVK_CACHE_MAX_BYTES);
   assert(big != NULL);
   big[0] = 0x42u;
   big[SEXOS_NVK_CACHE_MAX_BYTES - 1u] = 0x99u;
   assert(sexos_nvk_cache_save(path, &rtx3070, big, SEXOS_NVK_CACHE_MAX_BYTES));
   assert(sexos_nvk_cache_load(path, &rtx3070, &loaded, &loaded_len));
   assert(loaded_len == SEXOS_NVK_CACHE_MAX_BYTES && memcmp(loaded, big, SEXOS_NVK_CACHE_MAX_BYTES) == 0);
   free(loaded);
   free(big);

   (void)remove(path);
   (void)remove(tmp_path);
   puts("cache ok");
   return 0;
}
