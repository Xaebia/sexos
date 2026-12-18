/* SPDX-License-Identifier: MIT */
/* Host test: persistent VkPipelineCache envelope (save, load, CRC, identity). */
#include "sexos_nvk_cache.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void)
{
   const char *path = "/tmp/sexos-nvk-cache-test/sub/nvk_pipeline.bin";
   (void)remove(path);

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

   /* Cold miss when cache file does not exist. */
   void *loaded = (void *)0x1;
   size_t loaded_len = 99;
   assert(!sexos_nvk_cache_load(path, &rtx3070, &loaded, &loaded_len));
   assert(loaded == NULL && loaded_len == 0);

   /* Save + warm hit round-trip (creates parent dirs automatically). */
   uint8_t blob[256];
   for (size_t i = 0; i < sizeof(blob); i++)
      blob[i] = (uint8_t)(i * 3u + 7u);
   assert(sexos_nvk_cache_save(path, &rtx3070, blob, sizeof(blob)));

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

   /* Invalid inputs refused. */
   assert(!sexos_nvk_cache_save(path, &rtx3070, blob, 0));
   assert(!sexos_nvk_cache_save(path, &rtx3070, NULL, 16));
   assert(!sexos_nvk_cache_save(NULL, &rtx3070, blob, 16));

   (void)remove(path);
   puts("cache ok");
   return 0;
}
