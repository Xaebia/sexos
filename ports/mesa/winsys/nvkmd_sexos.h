/* SPDX-License-Identifier: MIT */
/* Mesa NVKMD back end for SexOS (replaces nvkmd/nouveau one for one). */
#ifndef NVKMD_SEXOS_H
#define NVKMD_SEXOS_H 1

#include "nvkmd/nvkmd.h"
#include "util/u_queue.h"
#include "util/vma.h"
#include "vk_sync.h"

#include "sexos_nvk_ctx.h"
#include "sexos_nvk_service.h"

struct nvkmd_sexos_pdev {
   struct nvkmd_pdev base;
   const struct sexos_nvk_service *service;
   struct sexos_nvk_device_facts facts;
   const struct vk_sync_type *sync_types[2];
};
NVKMD_DECL_SUBCLASS(pdev, sexos);

struct nvkmd_sexos_ctx {
   struct nvkmd_ctx base;
   simple_mtx_t mutex;
   struct sexos_nvk_ctx ctx;
   const struct sexos_nvk3_status *status;
   struct nvkmd_mem *done; /* the done word and its pushes, may be NULL */
   bool is_bind;
};

struct nvkmd_sexos_mem;
/* Memory objects kept for the next allocation, counted for the program's log. */
struct sexos_nvk_memory_trace {
   uint64_t washes, wash_bytes, wash_ns; /* cleared on the washer's thread */
   uint64_t reused;                      /* allocations served by a kept object */
   uint64_t cleared_bytes;               /* of those, cleared by the caller itself */
   uint64_t fresh;                       /* allocations that asked for new memory */
};
void sexos_nvk_memory_trace_take(struct sexos_nvk_memory_trace *out);
/* Longest single wait asked of the service; a longer wait is asked again. */
#define NVKMD_SEXOS_WAIT_STEP_NS 1000000ull
#define NVKMD_SEXOS_IDLE_MEMS 8
#define NVKMD_SEXOS_IDLE_MAX_B (UINT64_C(16) << 20)
/* Smaller objects are cleared on the spot: waking a thread costs more. */
#define NVKMD_SEXOS_WASH_MIN_B (UINT64_C(256) << 10)

struct nvkmd_sexos_dev {
   struct nvkmd_dev base;
   const struct sexos_nvk_service *service;

   simple_mtx_t va_mutex;
   struct util_vma_heap va_heap;
   struct util_vma_heap replay_heap;
   uint64_t replay_start, replay_end;

   simple_mtx_t mem_mutex;
   struct sexos_nvk_heap mem_heap;

   /* Freed system-memory objects kept whole, with their GPU address still
    * bound, for the next allocation of the same size and kind: binding and
    * unbinding are calls to the service, and a Direct3D layer allocates and
    * frees an upload buffer every frame. Under mem_mutex. */
   struct nvkmd_sexos_mem *idle[NVKMD_SEXOS_IDLE_MEMS];
   uint32_t idle_next;

   /* Clears freed objects on another core, so the next allocation finds them
    * ready. Started by the first large enough free. */
   struct util_queue washer;
   enum { NVKMD_SEXOS_WASHER_NEW, NVKMD_SEXOS_WASHER_ON, NVKMD_SEXOS_WASHER_NONE } washer_state;

   /* Address-space changes Mesa expects to be complete on return
    * (nvkmd_va_bind_mem, sparse ranges) go through this private context. */
   struct nvkmd_sexos_ctx *bind;
};
NVKMD_DECL_SUBCLASS(dev, sexos);

struct nvkmd_sexos_mem {
   struct nvkmd_mem base;
   struct sexos_nvk_mem mem;
   /* VRAM objects: one service allocation per 16 MiB piece, in order. */
   struct sexos_nvk_chunk *vram_chunk;
   struct sexos_nvk_chunk **vram_chunks;
   uint32_t vram_count;
   bool is_vram;
   /* While idle: `clean` once the washer has cleared it. Read it only after
    * util_queue_drop_job on `washed`. */
   struct util_queue_fence washed;
   bool washing;
   /* Its last owner needed zeros: it is washed when freed. */
   bool wanted_zero;
   bool clean;
};
NVKMD_DECL_SUBCLASS(mem, sexos);

/* The NVK object (a pin or a VRAM allocation) that holds `bytes` of `mem`
 * from `offset` in one piece, and where in it they start: what the desktop
 * compositor maps to read a swapchain image straight from GPU memory. False
 * when the range spans pieces or `mem` is not SexOS memory. */
bool nvkmd_sexos_mem_object(struct nvkmd_mem *mem, uint64_t offset, uint64_t bytes,
                            uint64_t *object, uint64_t *object_offset);

struct nvkmd_sexos_va {
   struct nvkmd_va base;
};
NVKMD_DECL_SUBCLASS(va, sexos);

extern const struct nvkmd_ctx_ops nvkmd_sexos_exec_ctx_ops;
extern const struct nvkmd_ctx_ops nvkmd_sexos_bind_ctx_ops;

struct nvkmd_sexos_sync {
   struct vk_sync base;
   simple_mtx_t mutex;
   struct sexos_nvk_sync sync;
};
extern const struct vk_sync_type nvkmd_sexos_sync_type;

/* The one entry point NVK's physical-device code calls on SexOS.
 * VK_ERROR_INCOMPATIBLE_DRIVER = no usable GPU for this program right now. */
VkResult nvkmd_sexos_try_create_pdev(struct vk_object_base *log_obj,
                                     enum nvk_debug debug_flags,
                                     struct nvkmd_pdev **pdev_out);

#endif
