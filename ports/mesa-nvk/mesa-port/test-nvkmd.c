// SPDX-License-Identifier: MIT
#include "nvkmd_sexos.h"
#include "vk_log.h"
#include <assert.h>

static struct sexos_nvk_device_info_v2 reply;
static bool authenticated;

int nvk_sexos_read_device_info_v2(struct sexos_nvk_device_info_v2 *out)
{
   *out = reply;
   return authenticated;
}

const struct nvk_sexos_v3_transport *nvk_sexos_get_v3_transport(void)
{
   return NULL;
}

void nvkmd_mem_init(struct nvkmd_dev *dev, struct nvkmd_mem *mem,
                    const struct nvkmd_mem_ops *ops,
                    enum nvkmd_mem_flags flags, uint64_t size_B,
                    uint32_t bind_align_B)
{
   mem->ops = ops;
   mem->dev = dev;
   mem->refcnt = 1;
   mem->flags = flags;
   mem->size_B = size_B;
   mem->bind_align_B = bind_align_B;
}

VkResult
__vk_errorf(const void *obj, VkResult error, const char *file, int line,
            const char *format, ...)
{
   (void)obj; (void)file; (void)line; (void)format;
   return error;
}

static void reject(VkResult expected)
{
   struct nvkmd_pdev sentinel;
   struct nvkmd_pdev *pdev = &sentinel;
   assert(nvkmd_sexos_try_create_pdev(NULL, &pdev) == expected);
   assert(pdev == NULL);
}

int main(void)
{
   struct nvkmd_sexos_candidate candidate;
   reply = (struct sexos_nvk_device_info_v2){
      .epoch = 7, .vendor = 0x10de, .device = 0x24dd, .chipset = 0x174,
      .bus = 1, .slot = 0, .function = 0, .revision = 0xa1,
      .pci_type = SEXOS_NVK_INFO_DISCRETE,
      .sm = 86, .gpc_count = 6, .tpc_count = 20,
      .sm_per_tpc = 2, .max_warps_per_sm = 48,
      .bind_alignment = 4096
   };
   candidate.epoch = UINT64_MAX;
   assert(nvkmd_sexos_query_candidate_v2(&candidate) == VK_ERROR_INITIALIZATION_FAILED);
   assert(!candidate.epoch && !candidate.info.chipset);
   reject(VK_ERROR_INITIALIZATION_FAILED);

   authenticated = true;
   reject(VK_ERROR_INCOMPATIBLE_DRIVER);

   reply.engines = SEXOS_NVK_ENGINE_COPY;
   reply.cls_copy = 0xc7b5;
   assert(nvkmd_sexos_query_candidate_v2(&candidate) == VK_SUCCESS);
   assert(candidate.missing & NVK_SEXOS_ENGINES);
   assert(candidate.missing & NVK_SEXOS_ENGINE_CLASSES);
   assert(candidate.missing & NVK_SEXOS_MEMORY);
   assert(candidate.missing & NVK_SEXOS_TIMELINE);
   reject(VK_ERROR_INITIALIZATION_FAILED);

   reply.engines = SEXOS_NVK_ENGINE_COPY | SEXOS_NVK_ENGINE_2D |
                   SEXOS_NVK_ENGINE_GRAPHICS | SEXOS_NVK_ENGINE_M2MF |
                   SEXOS_NVK_ENGINE_COMPUTE | SEXOS_NVK_ENGINE_BIND;
   reply.cls_copy = 0xc7b5;
   reply.cls_2d = 0x902d;
   reply.cls_3d = 0xc797;
   reply.cls_m2mf = 0xa140;
   reply.cls_compute = 0xc7c0;
   reply.vram_bytes = UINT64_C(8) << 30;
   reply.va_usable_start = UINT64_C(0x120000000);
   reply.va_usable_end = UINT64_C(1) << 38;
   reply.va_replay_start = UINT64_C(1) << 38;
   reply.va_replay_end = UINT64_C(1) << 39;
   reply.va_bytes = reply.va_usable_end - reply.va_usable_start;
   reply.sync = SEXOS_NVK_INFO_SYNC_TIMELINE;

   assert(nvkmd_sexos_query_candidate_v2(&candidate) == VK_SUCCESS);
   assert(candidate.missing == 0);
   assert(candidate.info.chipset == 0x174 && candidate.info.device_id == 0x24dd);
   assert(candidate.info.cls_copy == 0xc7b5 && candidate.info.cls_eng3d == 0xc797);
   assert(candidate.info.cls_compute == 0xc7c0 && candidate.info.sm == 86);
   assert(candidate.info.gpc_count == 6 && candidate.info.tpc_count == 20);
   assert(candidate.info.mp_per_tpc == 2 && candidate.info.max_warps_per_mp == 48);

   struct nvkmd_pdev *pdev = NULL;
   assert(nvkmd_sexos_try_create_pdev(NULL, &pdev) == VK_SUCCESS);
   assert(pdev != NULL && pdev->ops == &nvkmd_sexos_pdev_ops);
   assert(pdev->bind_align_B == 4096);
   assert(pdev->sync_types && pdev->sync_types[0] == &vk_sync_sexos_type);
   nvkmd_pdev_destroy(pdev);

   reply.chipset = 0;
   reject(VK_ERROR_INITIALIZATION_FAILED);
   return 0;
}
