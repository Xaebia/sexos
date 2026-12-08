// SPDX-License-Identifier: MIT
#ifndef NVKMD_SEXOS_H
#define NVKMD_SEXOS_H

#include "nvkmd/nvkmd.h"
#include "vk_sync.h"
#include "sexos-enumerate.h"

enum nvk_sexos_missing {
    NVK_SEXOS_IDENTITY = 1u << 0,
    NVK_SEXOS_ENGINES = 1u << 1,
    NVK_SEXOS_MEMORY = 1u << 2,
    NVK_SEXOS_TIMELINE = 1u << 3,
    NVK_SEXOS_ENGINE_CLASSES = 1u << 4,
    NVK_SEXOS_GPC_TPC_SM = 1u << 5,
    NVK_SEXOS_MEMORY_LAYOUT = 1u << 6,
    NVK_SEXOS_SYNC_TYPE = 1u << 7,
    NVK_SEXOS_DEVICE_OPS = 1u << 8
};

struct nvkmd_sexos_candidate {
   struct nv_device_info info;
   uint64_t epoch, engines, gart_bytes, va_bytes, sync;
   uint64_t va_usable_start, va_usable_end;
   uint64_t va_replay_start, va_replay_end;
   uint32_t bind_align_B;
   unsigned missing;
};

extern const struct nvkmd_pdev_ops nvkmd_sexos_pdev_ops;
extern const struct nvkmd_dev_ops nvkmd_sexos_dev_ops;
extern const struct nvkmd_mem_ops nvkmd_sexos_mem_ops;
extern const struct nvkmd_va_ops nvkmd_sexos_va_ops;
extern const struct nvkmd_ctx_ops nvkmd_sexos_ctx_ops;
extern const struct vk_sync_type vk_sync_sexos_type;

/* Query an authenticated device_info_v2 snapshot (selectors 0..=16) and
 * populate candidate hardware info and missing-capability bitmask. */
VkResult nvkmd_sexos_query_candidate_v2(struct nvkmd_sexos_candidate *candidate);

/* Compatibility alias for nvkmd_sexos_query_candidate_v2. */
VkResult nvkmd_sexos_query_candidate(struct nvkmd_sexos_candidate *candidate);

VkResult nvkmd_sexos_try_create_pdev(struct vk_object_base *log_obj,
                                     struct nvkmd_pdev **pdev_out);

uint64_t nvkmd_sexos_pdev_gart_bytes(struct nvkmd_pdev *pdev);
#endif
