/* SPDX-License-Identifier: MIT */
/* Host test: persistent VkPipelineCache envelope (save, load, CRC, identity). */
#include "sexos_nvk_cache.h"

#include <assert.h>
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static bool has_tmp_file(const char *dir)
{
   DIR *d = opendir(dir);
   assert(d != NULL);
   bool found = false;
   struct dirent *ent;
   while ((ent = readdir(d)) != NULL) {
      size_t n = strlen(ent->d_name);
      if (n >= 4u && strcmp(ent->d_name + n - 4u, ".tmp") == 0)
         found = true;
   }
   closedir(d);
   return found;
}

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
   const char *dir = "/tmp/sexos-nvk-cache-test/sub";
   const char *path = "/tmp/sexos-nvk-cache-test/sub/nvk_pipeline.bin";
   (void)chmod(dir, 0755);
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
   assert(!has_tmp_file(dir));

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

   /* Failed save must preserve the existing valid cache intact (no destructive
    * overwrite or remove fallback) and leave no .tmp files behind. */
   assert(sexos_nvk_cache_save(path, &rtx3070, blob, sizeof(blob)));
   if (geteuid() != 0) {
      assert(chmod(dir, 0555) == 0);
      assert(!sexos_nvk_cache_save(path, &rtx3070, blob2, sizeof(blob2)));
      assert(chmod(dir, 0755) == 0);
      assert(!has_tmp_file(dir));
      assert(sexos_nvk_cache_load(path, &rtx3070, &loaded, &loaded_len));
      assert(loaded_len == sizeof(blob) && memcmp(loaded, blob, sizeof(blob)) == 0);
      free(loaded);
   }

   /* Long path (>= 512 bytes, each component <= 220 bytes for NAME_MAX) still
    * uses atomic temp + rename and replaces cleanly without clobbering. */
   char seg_a[221], seg_b[221], seg_c[61];
   memset(seg_a, 'a', 220); seg_a[220] = '\0';
   memset(seg_b, 'b', 220); seg_b[220] = '\0';
   memset(seg_c, 'c', 60);  seg_c[60] = '\0';
   char d1[280], d2[520], d3[600], long_name[640];
   assert(snprintf(d1, sizeof(d1), "/tmp/sexos-nvk-cache-test/%s", seg_a) < (int)sizeof(d1));
   assert(snprintf(d2, sizeof(d2), "%s/%s", d1, seg_b) < (int)sizeof(d2));
   assert(snprintf(d3, sizeof(d3), "%s/%s", d2, seg_c) < (int)sizeof(d3));
   assert(snprintf(long_name, sizeof(long_name), "%s/nvk_long.bin", d3) < (int)sizeof(long_name));
   assert(strlen(long_name) >= 512u);
   (void)mkdir(d1, 0755);
   (void)mkdir(d2, 0755);
   (void)mkdir(d3, 0755);
   (void)remove(long_name);
   assert(sexos_nvk_cache_save(long_name, &rtx3070, blob, sizeof(blob)));
   assert(sexos_nvk_cache_save(long_name, &rtx3070, blob2, sizeof(blob2)));
   assert(!has_tmp_file(d3));
   assert(sexos_nvk_cache_load(long_name, &rtx3070, &loaded, &loaded_len));
   assert(loaded_len == sizeof(blob2) && memcmp(loaded, blob2, sizeof(blob2)) == 0);
   free(loaded);
   (void)remove(long_name);
   (void)rmdir(d3);
   (void)rmdir(d2);
   (void)rmdir(d1);

   /* Verify exact 16 MiB max-size boundary round-trips cleanly and measure throughput. */
   uint8_t *big = calloc(1, SEXOS_NVK_CACHE_MAX_BYTES);
   assert(big != NULL);
   big[0] = 0x42u;
   big[SEXOS_NVK_CACHE_MAX_BYTES - 1u] = 0x99u;
   assert(sexos_nvk_cache_save(path, &rtx3070, big, SEXOS_NVK_CACHE_MAX_BYTES));
   assert(sexos_nvk_cache_load(path, &rtx3070, &loaded, &loaded_len));
   assert(loaded_len == SEXOS_NVK_CACHE_MAX_BYTES && memcmp(loaded, big, SEXOS_NVK_CACHE_MAX_BYTES) == 0);
   /* Measure slicing-by-8 CRC-32 and full load/verify speed on 16 MiB. */
   struct timespec t0, t1;
   uint32_t expected_crc = sexos_nvk_cache_crc32(big, SEXOS_NVK_CACHE_MAX_BYTES);
   assert(expected_crc != 0u);
   clock_gettime(CLOCK_MONOTONIC, &t0);
   volatile uint32_t sink = 0;
   for (int r = 0; r < 10; r++) {
      uint32_t c = sexos_nvk_cache_crc32(big, SEXOS_NVK_CACHE_MAX_BYTES);
      assert(c == expected_crc);
      sink = sink + c;
   }
   clock_gettime(CLOCK_MONOTONIC, &t1);
   double crc_ms = ((double)(t1.tv_sec - t0.tv_sec) * 1000.0 + (double)(t1.tv_nsec - t0.tv_nsec) / 1e6) / 10.0;
   double crc_gbs = crc_ms > 0.0 ? (16.0 / 1024.0) / (crc_ms / 1000.0) : 0.0;
   clock_gettime(CLOCK_MONOTONIC, &t0);
   void *l2 = NULL; size_t n2 = 0;
   assert(sexos_nvk_cache_load(path, &rtx3070, &l2, &n2));
   clock_gettime(CLOCK_MONOTONIC, &t1);
   double load_ms = (double)(t1.tv_sec - t0.tv_sec) * 1000.0 + (double)(t1.tv_nsec - t0.tv_nsec) / 1e6;
   free(l2);
   printf("[nvk_cache.bench] size_mib=16 crc32_ms=%.2f crc32_gbs=%.2f full_load_ms=%.2f crc=%08x sink=%08x\n",
          crc_ms, crc_gbs, load_ms, (unsigned)expected_crc, (unsigned)sink);
   free(loaded);
   loaded = NULL;
   loaded_len = 0;
   /* Reject unseekable special files cleanly instead of bypassing size checks. */
   const char *fifo_path = "/tmp/sexos-nvk-cache-test/sub/nvk_fifo";
   (void)remove(fifo_path);
   if (mkfifo(fifo_path, 0600) == 0) {
      pid_t pid = fork();
      if (pid == 0) {
         FILE *wf = fopen(fifo_path, "wb");
         if (wf) {
            struct sexos_nvk_cache_header fh = {
               .magic = SEXOS_NVK_CACHE_MAGIC,
               .version = SEXOS_NVK_CACHE_VERSION,
               .vendor_id = rtx3070.vendor_id,
               .device_id = rtx3070.device_id,
               .payload_bytes = 4u,
               .payload_crc32 = sexos_nvk_cache_crc32("test", 4u),
            };
            memcpy(fh.uuid, rtx3070.pipeline_cache_uuid, SEXOS_NVK_CACHE_UUID_SIZE);
            (void)fwrite(&fh, sizeof(fh), 1, wf);
            (void)fwrite("test", 1, 4u, wf);
            fclose(wf);
         }
         _exit(0);
      }
      assert(pid > 0);
      assert(!sexos_nvk_cache_load(fifo_path, &rtx3070, &loaded, &loaded_len));
      assert(loaded == NULL && loaded_len == 0);
      waitpid(pid, NULL, 0);
      (void)remove(fifo_path);
   }
   free(loaded);
   free(big);

   (void)remove(path);
   assert(!has_tmp_file(dir));
   puts("cache ok");
   return 0;
}
