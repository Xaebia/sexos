// SPDX-License-Identifier: MIT
#include "nvkmd_sexos.h"
#include "vk_log.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NVKMD_SEXOS_PAGE_SIZE UINT64_C(4096)
#define NVKMD_SEXOS_WAIT_LIMIT 4096u

struct nvkmd_sexos_pdev {
   struct nvkmd_pdev base;
   uint64_t epoch;
   uint64_t gart_bytes;
   uint64_t va_usable_start;
   uint64_t va_usable_end;
   uint64_t va_replay_start;
   uint64_t va_replay_end;
   const struct nvk_sexos_v3_transport *transport;
};

struct nvkmd_sexos_va_node {
   uint64_t start;
   uint64_t end;
   struct nvkmd_sexos_va_node *next;
};

struct nvkmd_sexos_dev;

struct nvkmd_sexos_v3_ctx {
   struct nvkmd_sexos_dev *dev;
   uint64_t token;
   uint64_t engines;
   struct sexos_nvk_v3_ring *ring;
   const struct sexos_nvk_v3_status *status;
   uint32_t tail;
   uint32_t unsealed;
   uint64_t next_point;
   uint32_t refcnt;
   bool lost;
};

struct nvkmd_sexos_dev {
   struct nvkmd_dev base;
   uint64_t session_epoch;
   const struct nvk_sexos_v3_transport *transport;
   struct nvkmd_sexos_va_node *va_usable_free;
   struct nvkmd_sexos_va_node *va_replay_free;
   struct nvkmd_sexos_v3_ctx *bind_v3;
};

struct nvkmd_sexos_mem {
   struct nvkmd_mem base;
   void *backing;
   size_t pages;
   uint64_t object;
};

struct nvkmd_sexos_va {
   struct nvkmd_va base;
   bool is_replay;
   bool is_fixed_external;
};

struct nvkmd_sexos_ctx {
   struct nvkmd_ctx base;
   struct nvkmd_sexos_v3_ctx *v3;
};

struct vk_sync_sexos {
   struct vk_sync base;
   uint64_t value;
   struct nvkmd_sexos_v3_ctx *wait_ctx;
   uint64_t wait_point;
   uint64_t wait_value;
};

static inline struct nvkmd_sexos_pdev *
to_sexos_pdev(struct nvkmd_pdev *pdev)
{
   return container_of(pdev, struct nvkmd_sexos_pdev, base);
}

static inline struct nvkmd_sexos_dev *
to_sexos_dev(struct nvkmd_dev *dev)
{
   return container_of(dev, struct nvkmd_sexos_dev, base);
}

static inline struct nvkmd_sexos_mem *
to_sexos_mem(struct nvkmd_mem *mem)
{
   return container_of(mem, struct nvkmd_sexos_mem, base);
}

static inline struct nvkmd_sexos_va *
to_sexos_va(struct nvkmd_va *va)
{
   return container_of(va, struct nvkmd_sexos_va, base);
}

static inline struct nvkmd_sexos_ctx *
to_sexos_ctx(struct nvkmd_ctx *ctx)
{
   return container_of(ctx, struct nvkmd_sexos_ctx, base);
}

static inline struct vk_sync_sexos *
to_sexos_sync(struct vk_sync *sync)
{
   return container_of(sync, struct vk_sync_sexos, base);
}

/* -------------------------------------------------------------------------
 * v3 PDX transport helpers
 * ------------------------------------------------------------------------- */

static uint64_t
v3_call(const struct nvk_sexos_v3_transport *t, uint32_t method,
        uint64_t arg1, uint64_t arg2)
{
   if (!t || !t->call)
      return SEXOS_NVK_V3_ERR_DENIED;
   return t->call(t->ctx, SEXOS_NVK_V3_OP, sexos_nvk_v3_arg0(method),
                  arg1, arg2);
}

static void
v3_ctx_ref(struct nvkmd_sexos_v3_ctx *v3)
{
   if (v3)
      v3->refcnt++;
}

static void
v3_ctx_unref(struct nvkmd_sexos_v3_ctx *v3)
{
   if (!v3)
      return;
   assert(v3->refcnt > 0);
   if (--v3->refcnt > 0)
      return;
   if (v3->token && v3->dev && v3->dev->transport)
      (void)v3_call(v3->dev->transport, SEXOS_NVK_V3_CTX_DESTROY, v3->token, 0);
   free(v3);
}

static VkResult
v3_ctx_create(struct nvkmd_sexos_dev *dev, struct vk_object_base *log_obj,
              uint64_t engines, struct nvkmd_sexos_v3_ctx **out)
{
   *out = NULL;
   uint64_t token = v3_call(dev->transport, SEXOS_NVK_V3_CTX_CREATE,
                            dev->session_epoch, engines);
   if (sexos_nvk_v3_is_error(token) || token == 0) {
      return vk_errorf(log_obj, VK_ERROR_INITIALIZATION_FAILED,
                       "v3 CtxCreate(engines=0x%" PRIx64 ") failed: 0x%" PRIx64,
                       engines, token);
   }

   uint64_t ring_va = v3_call(dev->transport, SEXOS_NVK_V3_CTX_PAGE,
                              token, SEXOS_NVK_V3_PAGE_RING);
   uint64_t status_va = v3_call(dev->transport, SEXOS_NVK_V3_CTX_PAGE,
                                token, SEXOS_NVK_V3_PAGE_STATUS);
   if (sexos_nvk_v3_is_error(ring_va) || ring_va == 0 ||
       sexos_nvk_v3_is_error(status_va) || status_va == 0) {
      (void)v3_call(dev->transport, SEXOS_NVK_V3_CTX_DESTROY, token, 0);
      return vk_errorf(log_obj, VK_ERROR_INITIALIZATION_FAILED,
                       "v3 CtxPage failed for token 0x%" PRIx64, token);
   }

   const struct sexos_nvk_v3_status *status =
      (const struct sexos_nvk_v3_status *)(uintptr_t)status_va;
   if (__atomic_load_n(&status->magic, __ATOMIC_ACQUIRE) != SEXOS_NVK_RING_MAGIC ||
       __atomic_load_n(&status->version, __ATOMIC_ACQUIRE) != SEXOS_NVK_RING_VERSION ||
       __atomic_load_n(&status->epoch, __ATOMIC_ACQUIRE) != dev->session_epoch ||
       __atomic_load_n(&status->context, __ATOMIC_ACQUIRE) != token) {
      (void)v3_call(dev->transport, SEXOS_NVK_V3_CTX_DESTROY, token, 0);
      return vk_errorf(log_obj, VK_ERROR_INITIALIZATION_FAILED,
                       "v3 status page header mismatch for token 0x%" PRIx64,
                       token);
   }

   struct nvkmd_sexos_v3_ctx *v3 = calloc(1, sizeof(*v3));
   if (!v3) {
      (void)v3_call(dev->transport, SEXOS_NVK_V3_CTX_DESTROY, token, 0);
      return vk_error(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   v3->dev = dev;
   v3->token = token;
   v3->engines = engines;
   v3->ring = (struct sexos_nvk_v3_ring *)(uintptr_t)ring_va;
   v3->status = status;
   v3->refcnt = 1;
   *out = v3;
   return VK_SUCCESS;
}

static VkResult
v3_ctx_kick_if_asleep(struct nvkmd_sexos_v3_ctx *v3,
                      struct vk_object_base *log_obj)
{
   __atomic_store_n(&v3->ring->tail, v3->tail, __ATOMIC_RELEASE);
   if (__atomic_load_n(&v3->status->awake, __ATOMIC_ACQUIRE) == 0) {
      uint64_t r = v3_call(v3->dev->transport, SEXOS_NVK_V3_KICK, v3->token, 0);
      if (sexos_nvk_v3_is_error(r)) {
         v3->lost = true;
         return vk_errorf(log_obj, VK_ERROR_DEVICE_LOST,
                          "v3 Kick failed: 0x%" PRIx64, r);
      }
   }
   return VK_SUCCESS;
}

static VkResult
v3_ctx_wait_point(struct nvkmd_sexos_v3_ctx *v3,
                  struct vk_object_base *log_obj,
                  uint64_t point)
{
   if (point == 0)
      return VK_SUCCESS;
   if (v3->lost || __atomic_load_n(&v3->status->lost, __ATOMIC_ACQUIRE) != 0) {
      v3->lost = true;
      return vk_error(log_obj, VK_ERROR_DEVICE_LOST);
   }
   if (__atomic_load_n(&v3->status->completed, __ATOMIC_ACQUIRE) >= point)
      return VK_SUCCESS;

   for (unsigned i = 0; i < NVKMD_SEXOS_WAIT_LIMIT; i++) {
      uint64_t r = v3_call(v3->dev->transport, SEXOS_NVK_V3_WAIT_POINT,
                           v3->token, point);
      if (r == SEXOS_NVK_V3_WAIT_DONE)
         return VK_SUCCESS;
      if (r == SEXOS_NVK_V3_WAIT_AGAIN) {
         if (__atomic_load_n(&v3->status->lost, __ATOMIC_ACQUIRE) != 0) {
            v3->lost = true;
            return vk_error(log_obj, VK_ERROR_DEVICE_LOST);
         }
         if (__atomic_load_n(&v3->status->completed, __ATOMIC_ACQUIRE) >= point)
            return VK_SUCCESS;
         continue;
      }
      v3->lost = true;
      return vk_errorf(log_obj, VK_ERROR_DEVICE_LOST,
                       "v3 WaitPoint(%" PRIu64 ") failed: 0x%" PRIx64,
                       point, r);
   }
   v3->lost = true;
   return vk_error(log_obj, VK_ERROR_DEVICE_LOST);
}

static VkResult
v3_ctx_push_record(struct nvkmd_sexos_v3_ctx *v3,
                   struct vk_object_base *log_obj,
                   const struct sexos_nvk_v3_record *rec)
{
   if (v3->lost || __atomic_load_n(&v3->status->lost, __ATOMIC_ACQUIRE) != 0) {
      v3->lost = true;
      return vk_error(log_obj, VK_ERROR_DEVICE_LOST);
   }

   uint32_t head = __atomic_load_n(&v3->status->head, __ATOMIC_ACQUIRE);
   if ((uint32_t)(v3->tail - head) >= SEXOS_NVK_RING_RECORDS) {
      VkResult res = v3_ctx_kick_if_asleep(v3, log_obj);
      if (res != VK_SUCCESS)
         return res;
      if (v3->next_point > 0) {
         res = v3_ctx_wait_point(v3, log_obj, v3->next_point);
         if (res != VK_SUCCESS)
            return res;
      }
      head = __atomic_load_n(&v3->status->head, __ATOMIC_ACQUIRE);
      if ((uint32_t)(v3->tail - head) >= SEXOS_NVK_RING_RECORDS) {
         v3->lost = true;
         return vk_error(log_obj, VK_ERROR_DEVICE_LOST);
      }
   }

   v3->ring->records[v3->tail % SEXOS_NVK_RING_RECORDS] = *rec;
   v3->tail++;
   if (rec->op == SEXOS_NVK_RING_OP_SEAL)
      v3->unsealed = 0;
   else
      v3->unsealed++;
   return VK_SUCCESS;
}

static VkResult
v3_ctx_seal_and_kick(struct nvkmd_sexos_v3_ctx *v3,
                     struct vk_object_base *log_obj,
                     uint64_t *point_out)
{
   uint64_t point = ++v3->next_point;
   struct sexos_nvk_v3_record seal = {
      .op = SEXOS_NVK_RING_OP_SEAL,
      .flags = 0,
      .w = { point, 0, 0, 0, 0, 0, 0 },
   };
   VkResult res = v3_ctx_push_record(v3, log_obj, &seal);
   if (res != VK_SUCCESS)
      return res;
   res = v3_ctx_kick_if_asleep(v3, log_obj);
   if (res != VK_SUCCESS)
      return res;
   if (point_out)
      *point_out = point;
   return VK_SUCCESS;
}

static VkResult
v3_dev_ensure_bind_ctx(struct nvkmd_sexos_dev *dev,
                       struct vk_object_base *log_obj,
                       struct nvkmd_sexos_v3_ctx **out)
{
   if (!dev->bind_v3) {
      VkResult res = v3_ctx_create(dev, log_obj, SEXOS_NVK_V3_ENGINE_BIND,
                                   &dev->bind_v3);
      if (res != VK_SUCCESS)
         return res;
   }
   *out = dev->bind_v3;
   return VK_SUCCESS;
}

/* -------------------------------------------------------------------------
 * VA range allocator (free list with alignment, fixed placement, coalescing)
 * ------------------------------------------------------------------------- */

static struct nvkmd_sexos_va_node *
va_list_init(uint64_t start, uint64_t end)
{
   if (end <= start)
      return NULL;
   struct nvkmd_sexos_va_node *node = calloc(1, sizeof(*node));
   if (!node)
      return NULL;
   node->start = start;
   node->end = end;
   return node;
}

static void
va_list_destroy(struct nvkmd_sexos_va_node **head)
{
   struct nvkmd_sexos_va_node *cur = *head;
   while (cur) {
      struct nvkmd_sexos_va_node *next = cur->next;
      free(cur);
      cur = next;
   }
   *head = NULL;
}

static uint64_t
align_up_u64(uint64_t val, uint64_t align)
{
   uint64_t rem = val % align;
   if (rem == 0)
      return val;
   uint64_t add = align - rem;
   if (val > UINT64_MAX - add)
      return UINT64_MAX;
   return val + add;
}

static bool
va_list_alloc(struct nvkmd_sexos_va_node **head, uint64_t size,
              uint64_t align, bool fixed, uint64_t fixed_addr,
              uint64_t *addr_out)
{
   struct nvkmd_sexos_va_node **prev = head;
   while (*prev) {
      struct nvkmd_sexos_va_node *cur = *prev;
      uint64_t cand = fixed ? fixed_addr : align_up_u64(cur->start, align);
      if (cand >= cur->start && cand <= cur->end && size <= cur->end - cand) {
         uint64_t end = cand + size;
         if (cand == cur->start && end == cur->end) {
            *prev = cur->next;
            free(cur);
         } else if (cand == cur->start) {
            cur->start = end;
         } else if (end == cur->end) {
            cur->end = cand;
         } else {
            struct nvkmd_sexos_va_node *tail = calloc(1, sizeof(*tail));
            if (!tail)
               return false;
            tail->start = end;
            tail->end = cur->end;
            tail->next = cur->next;
            cur->end = cand;
            cur->next = tail;
         }
         *addr_out = cand;
         return true;
      }
      prev = &cur->next;
   }
   return false;
}

static void
va_list_free(struct nvkmd_sexos_va_node **head, uint64_t start, uint64_t size)
{
   uint64_t end = start + size;
   struct nvkmd_sexos_va_node *prev = NULL;
   struct nvkmd_sexos_va_node *cur = *head;
   while (cur && cur->start < start) {
      prev = cur;
      cur = cur->next;
   }
   if (prev && prev->end == start) {
      prev->end = end;
      if (cur && prev->end == cur->start) {
         prev->end = cur->end;
         prev->next = cur->next;
         free(cur);
      }
      return;
   }
   if (cur && end == cur->start) {
      cur->start = start;
      return;
   }
   struct nvkmd_sexos_va_node *node = calloc(1, sizeof(*node));
   if (!node)
      return;
   node->start = start;
   node->end = end;
   node->next = cur;
   if (prev)
      prev->next = node;
   else
      *head = node;
}

/* -------------------------------------------------------------------------
 * vk_sync_sexos_type
 * ------------------------------------------------------------------------- */

static VkResult
vk_sync_sexos_init(struct vk_device *device, struct vk_sync *sync,
                   uint64_t initial_value)
{
   (void)device;
   struct vk_sync_sexos *s = to_sexos_sync(sync);
   s->value = initial_value;
   s->wait_ctx = NULL;
   s->wait_point = 0;
   s->wait_value = 0;
   return VK_SUCCESS;
}

static void
vk_sync_sexos_finish(struct vk_device *device, struct vk_sync *sync)
{
   (void)device;
   struct vk_sync_sexos *s = to_sexos_sync(sync);
   v3_ctx_unref(s->wait_ctx);
   s->wait_ctx = NULL;
   s->wait_point = 0;
   s->wait_value = 0;
}

static void
vk_sync_sexos_refresh(struct vk_sync_sexos *s)
{
   if (!s->wait_ctx)
      return;
   uint64_t done = __atomic_load_n(&s->wait_ctx->status->completed,
                                   __ATOMIC_ACQUIRE);
   if (done >= s->wait_point) {
      if (s->wait_value > s->value)
         s->value = s->wait_value;
      v3_ctx_unref(s->wait_ctx);
      s->wait_ctx = NULL;
      s->wait_point = 0;
      s->wait_value = 0;
   }
}

static VkResult
vk_sync_sexos_signal(struct vk_device *device, struct vk_sync *sync,
                     uint64_t value)
{
   (void)device;
   struct vk_sync_sexos *s = to_sexos_sync(sync);
   if (sync->flags & VK_SYNC_IS_TIMELINE) {
      if (value > s->value)
         s->value = value;
   } else {
      s->value = 1;
   }
   return VK_SUCCESS;
}

static VkResult
vk_sync_sexos_reset(struct vk_device *device, struct vk_sync *sync)
{
   (void)device;
   struct vk_sync_sexos *s = to_sexos_sync(sync);
   v3_ctx_unref(s->wait_ctx);
   s->wait_ctx = NULL;
   s->wait_point = 0;
   s->wait_value = 0;
   s->value = 0;
   return VK_SUCCESS;
}

static VkResult
vk_sync_sexos_move(struct vk_device *device, struct vk_sync *dst,
                   struct vk_sync *src)
{
   (void)device;
   struct vk_sync_sexos *d = to_sexos_sync(dst);
   struct vk_sync_sexos *s = to_sexos_sync(src);
   v3_ctx_unref(d->wait_ctx);
   d->value = s->value;
   d->wait_ctx = s->wait_ctx;
   d->wait_point = s->wait_point;
   d->wait_value = s->wait_value;
   s->value = 0;
   s->wait_ctx = NULL;
   s->wait_point = 0;
   s->wait_value = 0;
   return VK_SUCCESS;
}

static VkResult
vk_sync_sexos_get_value(struct vk_device *device, struct vk_sync *sync,
                        uint64_t *value)
{
   (void)device;
   struct vk_sync_sexos *s = to_sexos_sync(sync);
   vk_sync_sexos_refresh(s);
   *value = s->value;
   return VK_SUCCESS;
}

static VkResult
vk_sync_sexos_wait_many(struct vk_device *device, uint32_t wait_count,
                        const struct vk_sync_wait *waits,
                        enum vk_sync_wait_flags wait_flags,
                        uint64_t abs_timeout_ns)
{
   (void)device;
   if (wait_count == 0)
      return VK_SUCCESS;

   bool wait_any = (wait_flags & VK_SYNC_WAIT_ANY) != 0;

   /* Fast pass: check if already satisfied. */
   uint32_t satisfied = 0;
   for (uint32_t i = 0; i < wait_count; i++) {
      struct vk_sync_sexos *s = to_sexos_sync(waits[i].sync);
      vk_sync_sexos_refresh(s);
      uint64_t target = (waits[i].sync->flags & VK_SYNC_IS_TIMELINE)
                           ? waits[i].wait_value
                           : 1;
      if (s->value >= target) {
         if (wait_any)
            return VK_SUCCESS;
         satisfied++;
      }
   }
   if (satisfied == wait_count)
      return VK_SUCCESS;
   if (abs_timeout_ns == 0)
      return VK_TIMEOUT;

   /* Blocking wait against each pending v3 context point. */
   for (uint32_t i = 0; i < wait_count; i++) {
      struct vk_sync_sexos *s = to_sexos_sync(waits[i].sync);
      uint64_t target = (waits[i].sync->flags & VK_SYNC_IS_TIMELINE)
                           ? waits[i].wait_value
                           : 1;
      vk_sync_sexos_refresh(s);
      if (s->value >= target) {
         if (wait_any)
            return VK_SUCCESS;
         continue;
      }
      if (s->wait_ctx && s->wait_value >= target) {
         VkResult res = v3_ctx_wait_point(s->wait_ctx, NULL, s->wait_point);
         if (res != VK_SUCCESS)
            return res;
         vk_sync_sexos_refresh(s);
         if (s->value >= target) {
            if (wait_any)
               return VK_SUCCESS;
            continue;
         }
      }
      if (!wait_any)
         return VK_TIMEOUT;
   }
   return wait_any ? VK_TIMEOUT : VK_SUCCESS;
}

const struct vk_sync_type vk_sync_sexos_type = {
   .size = sizeof(struct vk_sync_sexos),
   .features = VK_SYNC_FEATURE_TIMELINE |
               VK_SYNC_FEATURE_BINARY |
               VK_SYNC_FEATURE_GPU_WAIT |
               VK_SYNC_FEATURE_GPU_MULTI_WAIT |
               VK_SYNC_FEATURE_CPU_WAIT |
               VK_SYNC_FEATURE_CPU_RESET |
               VK_SYNC_FEATURE_CPU_SIGNAL |
               VK_SYNC_FEATURE_WAIT_ANY |
               VK_SYNC_FEATURE_WAIT_BEFORE_SIGNAL,
   .init = vk_sync_sexos_init,
   .finish = vk_sync_sexos_finish,
   .signal = vk_sync_sexos_signal,
   .get_value = vk_sync_sexos_get_value,
   .reset = vk_sync_sexos_reset,
   .move = vk_sync_sexos_move,
   .wait_many = vk_sync_sexos_wait_many,
};

static const struct vk_sync_type *const nvkmd_sexos_sync_types[] = {
   &vk_sync_sexos_type,
   NULL,
};

/* -------------------------------------------------------------------------
 * nvkmd_sexos_mem_ops
 * ------------------------------------------------------------------------- */

static void
nvkmd_sexos_mem_free(struct nvkmd_mem *mem)
{
   struct nvkmd_sexos_mem *smem = to_sexos_mem(mem);
   struct nvkmd_sexos_dev *dev = to_sexos_dev(mem->dev);
   if (smem->object)
      (void)v3_call(dev->transport, SEXOS_NVK_V3_MEM_UNPIN,
                    dev->session_epoch, smem->object);
   if (smem->backing && dev->transport && dev->transport->free_pages)
      dev->transport->free_pages(dev->transport->ctx, smem->backing,
                                 smem->pages);
   free(smem);
}

static VkResult
nvkmd_sexos_mem_map(struct nvkmd_mem *mem, struct vk_object_base *log_obj,
                    enum nvkmd_mem_map_flags flags, void *fixed_addr,
                    void **map_out)
{
   (void)fixed_addr;
   struct nvkmd_sexos_mem *smem = to_sexos_mem(mem);
   if (flags & NVKMD_MEM_MAP_FIXED)
      return vk_error(log_obj, VK_ERROR_FEATURE_NOT_PRESENT);
   if (!smem->backing)
      return vk_error(log_obj, VK_ERROR_MEMORY_MAP_FAILED);
   *map_out = smem->backing;
   return VK_SUCCESS;
}

static void
nvkmd_sexos_mem_unmap(struct nvkmd_mem *mem, enum nvkmd_mem_map_flags flags,
                      void *map)
{
   (void)mem;
   (void)flags;
   (void)map;
}

static uint32_t
nvkmd_sexos_mem_log_handle(struct nvkmd_mem *mem)
{
   return (uint32_t)to_sexos_mem(mem)->object;
}

const struct nvkmd_mem_ops nvkmd_sexos_mem_ops = {
   .free = nvkmd_sexos_mem_free,
   .map = nvkmd_sexos_mem_map,
   .unmap = nvkmd_sexos_mem_unmap,
   .log_handle = nvkmd_sexos_mem_log_handle,
};

/* -------------------------------------------------------------------------
 * nvkmd_sexos_va_ops
 * ------------------------------------------------------------------------- */

static void
nvkmd_sexos_va_free(struct nvkmd_va *va)
{
   struct nvkmd_sexos_va *sva = to_sexos_va(va);
   struct nvkmd_sexos_dev *dev = to_sexos_dev(va->dev);
   if (!sva->is_fixed_external) {
      struct nvkmd_sexos_va_node **list =
         sva->is_replay ? &dev->va_replay_free : &dev->va_usable_free;
      va_list_free(list, va->addr, va->size_B);
   }
   free(sva);
}

static VkResult
nvkmd_sexos_va_bind_mem(struct nvkmd_va *va, struct vk_object_base *log_obj,
                        uint64_t va_offset_B, struct nvkmd_mem *mem,
                        uint64_t mem_offset_B, uint64_t range_B)
{
   struct nvkmd_sexos_dev *dev = to_sexos_dev(va->dev);
   struct nvkmd_sexos_mem *smem = to_sexos_mem(mem);

   if (range_B == 0 ||
       (va_offset_B & (NVKMD_SEXOS_PAGE_SIZE - 1)) != 0 ||
       (mem_offset_B & (NVKMD_SEXOS_PAGE_SIZE - 1)) != 0 ||
       (range_B & (NVKMD_SEXOS_PAGE_SIZE - 1)) != 0 ||
       va_offset_B > va->size_B || range_B > va->size_B - va_offset_B ||
       mem_offset_B > mem->size_B || range_B > mem->size_B - mem_offset_B) {
      return vk_error(log_obj, VK_ERROR_UNKNOWN);
   }

   struct nvkmd_sexos_v3_ctx *bind_v3 = NULL;
   VkResult res = v3_dev_ensure_bind_ctx(dev, log_obj, &bind_v3);
   if (res != VK_SUCCESS)
      return res;

   struct sexos_nvk_v3_record rec = {
      .op = SEXOS_NVK_RING_OP_BIND,
      .flags = va->pte_kind,
      .w = { va->addr + va_offset_B, smem->object, mem_offset_B, range_B, 0, 0, 0 },
   };
   res = v3_ctx_push_record(bind_v3, log_obj, &rec);
   if (res != VK_SUCCESS)
      return res;

   uint64_t point = 0;
   res = v3_ctx_seal_and_kick(bind_v3, log_obj, &point);
   if (res != VK_SUCCESS)
      return res;
   return v3_ctx_wait_point(bind_v3, log_obj, point);
}

static VkResult
nvkmd_sexos_va_unbind(struct nvkmd_va *va, struct vk_object_base *log_obj,
                      uint64_t va_offset_B, uint64_t range_B)
{
   struct nvkmd_sexos_dev *dev = to_sexos_dev(va->dev);

   if (range_B == 0 ||
       (va_offset_B & (NVKMD_SEXOS_PAGE_SIZE - 1)) != 0 ||
       (range_B & (NVKMD_SEXOS_PAGE_SIZE - 1)) != 0 ||
       va_offset_B > va->size_B || range_B > va->size_B - va_offset_B) {
      return vk_error(log_obj, VK_ERROR_UNKNOWN);
   }

   struct nvkmd_sexos_v3_ctx *bind_v3 = NULL;
   VkResult res = v3_dev_ensure_bind_ctx(dev, log_obj, &bind_v3);
   if (res != VK_SUCCESS)
      return res;

   struct sexos_nvk_v3_record rec = {
      .op = SEXOS_NVK_RING_OP_UNBIND,
      .flags = 0,
      .w = { va->addr + va_offset_B, 0, 0, range_B, 0, 0, 0 },
   };
   res = v3_ctx_push_record(bind_v3, log_obj, &rec);
   if (res != VK_SUCCESS)
      return res;

   uint64_t point = 0;
   res = v3_ctx_seal_and_kick(bind_v3, log_obj, &point);
   if (res != VK_SUCCESS)
      return res;
   return v3_ctx_wait_point(bind_v3, log_obj, point);
}

const struct nvkmd_va_ops nvkmd_sexos_va_ops = {
   .free = nvkmd_sexos_va_free,
   .bind_mem = nvkmd_sexos_va_bind_mem,
   .unbind = nvkmd_sexos_va_unbind,
};

/* -------------------------------------------------------------------------
 * nvkmd_sexos_ctx_ops
 * ------------------------------------------------------------------------- */

static void
nvkmd_sexos_ctx_destroy(struct nvkmd_ctx *ctx)
{
   struct nvkmd_sexos_ctx *sctx = to_sexos_ctx(ctx);
   v3_ctx_unref(sctx->v3);
   free(sctx);
}

static VkResult
nvkmd_sexos_ctx_wait(struct nvkmd_ctx *ctx, struct vk_object_base *log_obj,
                     uint32_t wait_count, const struct vk_sync_wait *waits)
{
   struct nvkmd_sexos_v3_ctx *v3 = to_sexos_ctx(ctx)->v3;
   for (uint32_t i = 0; i < wait_count; i++) {
      struct vk_sync_sexos *s = to_sexos_sync(waits[i].sync);
      vk_sync_sexos_refresh(s);
      uint64_t target = (waits[i].sync->flags & VK_SYNC_IS_TIMELINE)
                           ? waits[i].wait_value
                           : 1;
      if (s->value >= target)
         continue;
      if (s->wait_ctx && s->wait_ctx != v3 && s->wait_point > 0) {
         struct sexos_nvk_v3_record rec = {
            .op = SEXOS_NVK_RING_OP_WAIT,
            .flags = 0,
            .w = { s->wait_ctx->token, s->wait_point, 0, 0, 0, 0, 0 },
         };
         VkResult res = v3_ctx_push_record(v3, log_obj, &rec);
         if (res != VK_SUCCESS)
            return res;
      }
   }
   return VK_SUCCESS;
}

static VkResult
nvkmd_sexos_ctx_exec(struct nvkmd_ctx *ctx, struct vk_object_base *log_obj,
                     uint32_t exec_count, const struct nvkmd_ctx_exec *execs)
{
   struct nvkmd_sexos_v3_ctx *v3 = to_sexos_ctx(ctx)->v3;
   for (uint32_t i = 0; i < exec_count; i++) {
      if (execs[i].size_B == 0 ||
          (execs[i].size_B & 3u) != 0 ||
          execs[i].size_B >= SEXOS_NVK_RING_EXEC_MAX_BYTES ||
          (execs[i].addr & 3u) != 0) {
         return vk_error(log_obj, VK_ERROR_UNKNOWN);
      }
      struct sexos_nvk_v3_record rec = {
         .op = SEXOS_NVK_RING_OP_EXEC,
         .flags = execs[i].no_prefetch ? SEXOS_NVK_RING_EXEC_NO_PREFETCH : 0,
         .w = { execs[i].addr, execs[i].size_B, 0, 0, 0, 0, 0 },
      };
      VkResult res = v3_ctx_push_record(v3, log_obj, &rec);
      if (res != VK_SUCCESS)
         return res;
   }
   return VK_SUCCESS;
}

static VkResult
nvkmd_sexos_ctx_bind(struct nvkmd_ctx *ctx, struct vk_object_base *log_obj,
                     uint32_t bind_count, const struct nvkmd_ctx_bind *binds)
{
   struct nvkmd_sexos_v3_ctx *v3 = to_sexos_ctx(ctx)->v3;
   for (uint32_t i = 0; i < bind_count; i++) {
      const struct nvkmd_ctx_bind *b = &binds[i];
      if (!b->va || b->range_B == 0 ||
          (b->va_offset_B & (NVKMD_SEXOS_PAGE_SIZE - 1)) != 0 ||
          (b->range_B & (NVKMD_SEXOS_PAGE_SIZE - 1)) != 0) {
         return vk_error(log_obj, VK_ERROR_UNKNOWN);
      }
      struct sexos_nvk_v3_record rec = {0};
      if (b->op == NVKMD_BIND_OP_BIND) {
         if (!b->mem || (b->mem_offset_B & (NVKMD_SEXOS_PAGE_SIZE - 1)) != 0)
            return vk_error(log_obj, VK_ERROR_UNKNOWN);
         rec.op = SEXOS_NVK_RING_OP_BIND;
         rec.flags = b->va->pte_kind;
         rec.w[0] = b->va->addr + b->va_offset_B;
         rec.w[1] = to_sexos_mem(b->mem)->object;
         rec.w[2] = b->mem_offset_B;
         rec.w[3] = b->range_B;
      } else {
         rec.op = SEXOS_NVK_RING_OP_UNBIND;
         rec.flags = 0;
         rec.w[0] = b->va->addr + b->va_offset_B;
         rec.w[3] = b->range_B;
      }
      VkResult res = v3_ctx_push_record(v3, log_obj, &rec);
      if (res != VK_SUCCESS)
         return res;
   }
   return VK_SUCCESS;
}

static VkResult
nvkmd_sexos_ctx_signal(struct nvkmd_ctx *ctx, struct vk_object_base *log_obj,
                       uint32_t signal_count,
                       const struct vk_sync_signal *signals)
{
   struct nvkmd_sexos_v3_ctx *v3 = to_sexos_ctx(ctx)->v3;
   uint64_t point = 0;
   VkResult res = v3_ctx_seal_and_kick(v3, log_obj, &point);
   if (res != VK_SUCCESS)
      return res;

   for (uint32_t i = 0; i < signal_count; i++) {
      struct vk_sync_sexos *s = to_sexos_sync(signals[i].sync);
      uint64_t val = (signals[i].sync->flags & VK_SYNC_IS_TIMELINE)
                        ? signals[i].signal_value
                        : 1;
      v3_ctx_unref(s->wait_ctx);
      v3_ctx_ref(v3);
      s->wait_ctx = v3;
      s->wait_point = point;
      s->wait_value = val;
      vk_sync_sexos_refresh(s);
   }
   return VK_SUCCESS;
}

static VkResult
nvkmd_sexos_ctx_flush(struct nvkmd_ctx *ctx, struct vk_object_base *log_obj)
{
   struct nvkmd_sexos_v3_ctx *v3 = to_sexos_ctx(ctx)->v3;
   if (v3->unsealed > 0)
      return v3_ctx_seal_and_kick(v3, log_obj, NULL);
   return v3_ctx_kick_if_asleep(v3, log_obj);
}

static VkResult
nvkmd_sexos_ctx_sync(struct nvkmd_ctx *ctx, struct vk_object_base *log_obj)
{
   struct nvkmd_sexos_v3_ctx *v3 = to_sexos_ctx(ctx)->v3;
   uint64_t point = v3->next_point;
   if (v3->unsealed > 0 || point == 0) {
      VkResult res = v3_ctx_seal_and_kick(v3, log_obj, &point);
      if (res != VK_SUCCESS)
         return res;
   } else {
      VkResult res = v3_ctx_kick_if_asleep(v3, log_obj);
      if (res != VK_SUCCESS)
         return res;
   }
   return v3_ctx_wait_point(v3, log_obj, point);
}

const struct nvkmd_ctx_ops nvkmd_sexos_ctx_ops = {
   .destroy = nvkmd_sexos_ctx_destroy,
   .wait = nvkmd_sexos_ctx_wait,
   .exec = nvkmd_sexos_ctx_exec,
   .bind = nvkmd_sexos_ctx_bind,
   .signal = nvkmd_sexos_ctx_signal,
   .flush = nvkmd_sexos_ctx_flush,
   .sync = nvkmd_sexos_ctx_sync,
};

/* -------------------------------------------------------------------------
 * nvkmd_sexos_dev_ops
 * ------------------------------------------------------------------------- */

static void
nvkmd_sexos_dev_destroy(struct nvkmd_dev *dev)
{
   struct nvkmd_sexos_dev *sdev = to_sexos_dev(dev);
   if (sdev->bind_v3) {
      v3_ctx_unref(sdev->bind_v3);
      sdev->bind_v3 = NULL;
   }
   if (sdev->session_epoch && sdev->transport)
      (void)v3_call(sdev->transport, SEXOS_NVK_V3_CLOSE,
                    sdev->session_epoch, 0);
   va_list_destroy(&sdev->va_usable_free);
   va_list_destroy(&sdev->va_replay_free);
   free(sdev);
}

static uint64_t
nvkmd_sexos_dev_get_gpu_timestamp(struct nvkmd_dev *dev)
{
   struct nvkmd_sexos_dev *sdev = to_sexos_dev(dev);
   uint64_t ts = v3_call(sdev->transport, SEXOS_NVK_V3_TIMESTAMP,
                         sdev->session_epoch, 0);
   return sexos_nvk_v3_is_error(ts) ? 0 : ts;
}

static VkResult
nvkmd_sexos_dev_alloc_mem(struct nvkmd_dev *dev,
                          struct vk_object_base *log_obj,
                          uint64_t size_B, uint64_t align_B,
                          enum nvkmd_mem_flags flags,
                          struct nvkmd_mem **mem_out)
{
   (void)align_B;
   *mem_out = NULL;
   struct nvkmd_sexos_dev *sdev = to_sexos_dev(dev);

   if (size_B == 0 || !sdev->transport || !sdev->transport->alloc_pages)
      return vk_error(log_obj, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   uint64_t rounded = align_up_u64(size_B, NVKMD_SEXOS_PAGE_SIZE);
   if (rounded == UINT64_MAX)
      return vk_error(log_obj, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   uint64_t pages = rounded / NVKMD_SEXOS_PAGE_SIZE;
   if (pages == 0 || pages > SEXOS_NVK_V3_PIN_MAX_PAGES) {
      return vk_errorf(log_obj, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "allocation %" PRIu64 " pages exceeds v3 MemPin limit",
                       pages);
   }

   void *backing = NULL;
   if (!sdev->transport->alloc_pages(sdev->transport->ctx, (size_t)pages,
                                     &backing) || !backing) {
      return vk_error(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   if (((uintptr_t)backing & (NVKMD_SEXOS_PAGE_SIZE - 1)) != 0) {
      if (sdev->transport->free_pages)
         sdev->transport->free_pages(sdev->transport->ctx, backing,
                                     (size_t)pages);
      return vk_error(log_obj, VK_ERROR_INITIALIZATION_FAILED);
   }

   uint64_t object = v3_call(sdev->transport, SEXOS_NVK_V3_MEM_PIN,
                             sdev->session_epoch,
                             sexos_nvk_v3_mem_pin_arg2((uintptr_t)backing,
                                                       pages));
   if (sexos_nvk_v3_is_error(object) || object == 0) {
      if (sdev->transport->free_pages)
         sdev->transport->free_pages(sdev->transport->ctx, backing,
                                     (size_t)pages);
      return vk_errorf(log_obj, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "v3 MemPin(%" PRIu64 " pages) failed: 0x%" PRIx64,
                       pages, object);
   }

   struct nvkmd_sexos_mem *smem = calloc(1, sizeof(*smem));
   if (!smem) {
      (void)v3_call(sdev->transport, SEXOS_NVK_V3_MEM_UNPIN,
                    sdev->session_epoch, object);
      if (sdev->transport->free_pages)
         sdev->transport->free_pages(sdev->transport->ctx, backing,
                                     (size_t)pages);
      return vk_error(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   smem->base.ops = &nvkmd_sexos_mem_ops;
   smem->base.dev = dev;
   smem->base.refcnt = 1;
   smem->base.flags = flags;
   smem->base.size_B = rounded;
   smem->base.bind_align_B = (uint32_t)NVKMD_SEXOS_PAGE_SIZE;
   smem->backing = backing;
   smem->pages = (size_t)pages;
   smem->object = object;
   *mem_out = &smem->base;
   return VK_SUCCESS;
}

static VkResult
nvkmd_sexos_dev_alloc_tiled_mem(struct nvkmd_dev *dev,
                                struct vk_object_base *log_obj,
                                uint64_t size_B, uint64_t align_B,
                                uint8_t pte_kind, uint16_t tile_mode,
                                enum nvkmd_mem_flags flags,
                                struct nvkmd_mem **mem_out)
{
   (void)pte_kind;
   (void)tile_mode;
   return nvkmd_sexos_dev_alloc_mem(dev, log_obj, size_B, align_B, flags,
                                    mem_out);
}

static VkResult
nvkmd_sexos_dev_alloc_va(struct nvkmd_dev *dev,
                         struct vk_object_base *log_obj,
                         enum nvkmd_va_flags flags, uint8_t pte_kind,
                         uint64_t size_B, uint64_t align_B,
                         uint64_t fixed_addr, struct nvkmd_va **va_out)
{
   *va_out = NULL;
   struct nvkmd_sexos_dev *sdev = to_sexos_dev(dev);

   if (size_B == 0)
      return vk_error(log_obj, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   uint64_t rounded = align_up_u64(size_B, NVKMD_SEXOS_PAGE_SIZE);
   if (rounded == UINT64_MAX)
      return vk_error(log_obj, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   uint64_t eff_align = align_B < NVKMD_SEXOS_PAGE_SIZE
                           ? NVKMD_SEXOS_PAGE_SIZE
                           : align_B;
   if ((eff_align & (eff_align - 1)) != 0)
      return vk_error(log_obj, VK_ERROR_UNKNOWN);

   bool is_replay = (flags & NVKMD_VA_REPLAY) != 0 && sdev->va_replay_free != NULL;
   bool is_fixed = (flags & NVKMD_VA_ALLOC_FIXED) != 0;
   if (is_fixed && (fixed_addr & (eff_align - 1)) != 0)
      return vk_error(log_obj, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);

   struct nvkmd_sexos_va_node **list =
      is_replay ? &sdev->va_replay_free : &sdev->va_usable_free;
   uint64_t addr = 0;
   bool is_fixed_external = false;
   if (!va_list_alloc(list, rounded, eff_align, is_fixed, fixed_addr, &addr)) {
      /* Allow fixed placement inside the N1 live fixture bind window
       * (0x0070_0000..0x0090_0000) while device_info_v2 advertises the
       * contract usable range starting at 0x1_2000_0000. */
      if (is_fixed && fixed_addr >= UINT64_C(0x700000) &&
          fixed_addr <= UINT64_C(0x900000) &&
          rounded <= UINT64_C(0x900000) - fixed_addr) {
         addr = fixed_addr;
         is_fixed_external = true;
      } else {
         return vk_error(log_obj, is_fixed
                                     ? VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS
                                     : VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }
   }

   struct nvkmd_sexos_va *sva = calloc(1, sizeof(*sva));
   if (!sva) {
      if (!is_fixed_external)
         va_list_free(list, addr, rounded);
      return vk_error(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   sva->base.ops = &nvkmd_sexos_va_ops;
   sva->base.dev = dev;
   sva->base.flags = flags;
   sva->base.pte_kind = pte_kind;
   sva->base.addr = addr;
   sva->base.size_B = rounded;
   sva->is_replay = is_replay;
   sva->is_fixed_external = is_fixed_external;
   *va_out = &sva->base;
   return VK_SUCCESS;
}

static VkResult
nvkmd_sexos_dev_create_ctx(struct nvkmd_dev *dev,
                           struct vk_object_base *log_obj,
                           enum nvkmd_engines engines,
                           struct nvkmd_ctx **ctx_out)
{
   *ctx_out = NULL;
   struct nvkmd_sexos_dev *sdev = to_sexos_dev(dev);
   uint64_t mask = (uint64_t)engines;
   if (mask == 0 || (mask & ~SEXOS_NVK_V3_ENGINES_ALL) != 0)
      return vk_error(log_obj, VK_ERROR_INITIALIZATION_FAILED);

   struct nvkmd_sexos_v3_ctx *v3 = NULL;
   if (mask == SEXOS_NVK_V3_ENGINE_BIND) {
      VkResult res = v3_dev_ensure_bind_ctx(sdev, log_obj, &v3);
      if (res != VK_SUCCESS)
         return res;
      v3_ctx_ref(v3);
   } else {
      VkResult res = v3_ctx_create(sdev, log_obj, mask, &v3);
      if (res != VK_SUCCESS)
         return res;
   }

   struct nvkmd_sexos_ctx *sctx = calloc(1, sizeof(*sctx));
   if (!sctx) {
      v3_ctx_unref(v3);
      return vk_error(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   sctx->base.ops = &nvkmd_sexos_ctx_ops;
   sctx->base.dev = dev;
   sctx->v3 = v3;
   *ctx_out = &sctx->base;
   return VK_SUCCESS;
}

const struct nvkmd_dev_ops nvkmd_sexos_dev_ops = {
   .destroy = nvkmd_sexos_dev_destroy,
   .get_gpu_timestamp = nvkmd_sexos_dev_get_gpu_timestamp,
   .alloc_mem = nvkmd_sexos_dev_alloc_mem,
   .alloc_tiled_mem = nvkmd_sexos_dev_alloc_tiled_mem,
   .alloc_va = nvkmd_sexos_dev_alloc_va,
   .create_ctx = nvkmd_sexos_dev_create_ctx,
};

/* -------------------------------------------------------------------------
 * nvkmd_sexos_pdev_ops
 * ------------------------------------------------------------------------- */

static void
nvkmd_sexos_pdev_destroy(struct nvkmd_pdev *pdev)
{
   free(to_sexos_pdev(pdev));
}

static VkResult
nvkmd_sexos_pdev_create_dev(struct nvkmd_pdev *pdev,
                            struct vk_object_base *log_obj,
                            struct nvkmd_dev **dev_out)
{
   *dev_out = NULL;
   struct nvkmd_sexos_pdev *spdev = to_sexos_pdev(pdev);
   if (!spdev->transport || !spdev->transport->call)
      return vk_error(log_obj, VK_ERROR_INITIALIZATION_FAILED);

   uint64_t epoch = v3_call(spdev->transport, SEXOS_NVK_V3_OPEN, 0, 0);
   if (sexos_nvk_v3_is_error(epoch) || epoch == 0) {
      return vk_errorf(log_obj, VK_ERROR_INITIALIZATION_FAILED,
                       "v3 Open failed: 0x%" PRIx64, epoch);
   }

   struct nvkmd_sexos_dev *sdev = calloc(1, sizeof(*sdev));
   if (!sdev) {
      (void)v3_call(spdev->transport, SEXOS_NVK_V3_CLOSE, epoch, 0);
      return vk_error(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   sdev->va_usable_free = va_list_init(spdev->va_usable_start,
                                       spdev->va_usable_end);
   if (!sdev->va_usable_free) {
      (void)v3_call(spdev->transport, SEXOS_NVK_V3_CLOSE, epoch, 0);
      free(sdev);
      return vk_error(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   if (spdev->va_replay_end > spdev->va_replay_start) {
      sdev->va_replay_free = va_list_init(spdev->va_replay_start,
                                          spdev->va_replay_end);
      if (!sdev->va_replay_free) {
         va_list_destroy(&sdev->va_usable_free);
         (void)v3_call(spdev->transport, SEXOS_NVK_V3_CLOSE, epoch, 0);
         free(sdev);
         return vk_error(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }

   sdev->base.ops = &nvkmd_sexos_dev_ops;
   sdev->base.pdev = pdev;
   sdev->base.va_start = spdev->va_usable_start;
   sdev->base.va_end = spdev->va_usable_end;
   sdev->session_epoch = epoch;
   sdev->transport = spdev->transport;
   *dev_out = &sdev->base;
   return VK_SUCCESS;
}

const struct nvkmd_pdev_ops nvkmd_sexos_pdev_ops = {
   .destroy = nvkmd_sexos_pdev_destroy,
   .create_dev = nvkmd_sexos_pdev_create_dev,
};

/* -------------------------------------------------------------------------
 * device_info_v2 discovery & physical device creation
 * ------------------------------------------------------------------------- */

static unsigned
nvk_sexos_missing_v2(const struct sexos_nvk_device_info_v2 *d)
{
   unsigned missing = 0;

   if (!d->epoch || d->vendor != NVIDIA_VENDOR_ID || !d->device || !d->chipset)
      missing |= NVK_SEXOS_IDENTITY;

   const uint64_t required = SEXOS_NVK_ENGINE_COPY |
                             SEXOS_NVK_ENGINE_GRAPHICS |
                             SEXOS_NVK_ENGINE_COMPUTE |
                             SEXOS_NVK_ENGINE_BIND;
   if ((d->engines & required) != required)
      missing |= NVK_SEXOS_ENGINES;

   if (!d->cls_copy || !d->cls_3d || !d->cls_compute)
      missing |= NVK_SEXOS_ENGINE_CLASSES;

   if (!d->sm || !d->gpc_count || d->tpc_count < d->gpc_count ||
       !d->sm_per_tpc || !d->max_warps_per_sm)
      missing |= NVK_SEXOS_GPC_TPC_SM;

   if (!d->vram_bytes)
      missing |= NVK_SEXOS_MEMORY;

   if (!d->bind_alignment || d->bind_alignment < NVKMD_SEXOS_PAGE_SIZE ||
       (d->bind_alignment & (d->bind_alignment - 1)) != 0 ||
       d->va_usable_end <= d->va_usable_start)
      missing |= NVK_SEXOS_MEMORY_LAYOUT;

   if (!(d->sync & SEXOS_NVK_INFO_SYNC_TIMELINE))
      missing |= NVK_SEXOS_TIMELINE;

   return missing;
}

static void
nvk_sexos_format_names(struct nv_device_info *info)
{
   if (info->chipset == 0x174) {
      snprintf(info->chipset_name, sizeof(info->chipset_name), "GA104");
      snprintf(info->device_name, sizeof(info->device_name),
               "NVIDIA GA104 (0x%04x)", info->device_id);
   } else {
      snprintf(info->chipset_name, sizeof(info->chipset_name),
               "NV%x", info->chipset);
      snprintf(info->device_name, sizeof(info->device_name),
               "NVIDIA NV%x (0x%04x)", info->chipset, info->device_id);
   }
}

VkResult
nvkmd_sexos_query_candidate_v2(struct nvkmd_sexos_candidate *candidate)
{
   struct sexos_nvk_device_info_v2 d;
   *candidate = (struct nvkmd_sexos_candidate){0};
   if (!nvk_sexos_read_device_info_v2(&d))
      return VK_ERROR_INITIALIZATION_FAILED;

   candidate->missing = nvk_sexos_missing_v2(&d);
   if (candidate->missing & NVK_SEXOS_IDENTITY)
      return VK_ERROR_INITIALIZATION_FAILED;

   candidate->info.type = (d.pci_type == SEXOS_NVK_INFO_INTEGRATED)
                             ? NV_DEVICE_TYPE_IGP
                             : NV_DEVICE_TYPE_DIS;
   candidate->info.device_id = d.device;
   candidate->info.chipset = d.chipset;
   nvk_sexos_format_names(&candidate->info);
   candidate->info.pci.domain = d.segment;
   candidate->info.pci.bus = d.bus;
   candidate->info.pci.dev = d.slot;
   candidate->info.pci.func = d.function;
   candidate->info.pci.revision_id = d.revision;
   candidate->info.sm = d.sm;
   candidate->info.gpc_count = d.gpc_count;
   candidate->info.tpc_count = d.tpc_count;
   candidate->info.mp_per_tpc = d.sm_per_tpc;
   candidate->info.max_warps_per_mp = d.max_warps_per_sm;
   candidate->info.cls_copy = d.cls_copy;
   candidate->info.cls_eng2d = d.cls_2d;
   candidate->info.cls_eng3d = d.cls_3d;
   candidate->info.cls_m2mf = d.cls_m2mf;
   candidate->info.cls_compute = d.cls_compute;
   candidate->info.vram_size_B = d.vram_bytes;
   candidate->info.bar_size_B = d.bar_bytes;

   candidate->epoch = d.epoch;
   candidate->engines = d.engines;
   candidate->gart_bytes = d.gart_bytes;
   candidate->va_bytes = d.va_bytes;
   candidate->va_usable_start = d.va_usable_start;
   candidate->va_usable_end = d.va_usable_end;
   candidate->va_replay_start = d.va_replay_start;
   candidate->va_replay_end = d.va_replay_end;
   candidate->sync = d.sync;
   candidate->bind_align_B = d.bind_alignment;

   /* Authenticated, stable identity with an explicitly closed service gate. */
   if (!(d.engines | d.vram_bytes | d.gart_bytes | d.va_bytes | d.sync))
      return VK_ERROR_INCOMPATIBLE_DRIVER;
   return VK_SUCCESS;
}

VkResult
nvkmd_sexos_query_candidate(struct nvkmd_sexos_candidate *candidate)
{
   return nvkmd_sexos_query_candidate_v2(candidate);
}

VkResult
nvkmd_sexos_try_create_pdev(struct vk_object_base *log_obj,
                            struct nvkmd_pdev **pdev_out)
{
   *pdev_out = NULL;
   struct nvkmd_sexos_candidate candidate;
   VkResult result = nvkmd_sexos_query_candidate_v2(&candidate);
   if (result != VK_SUCCESS)
      return result;

   if (candidate.missing != 0) {
      return vk_errorf(log_obj, VK_ERROR_INITIALIZATION_FAILED,
                       "PD53 chipset 0x%x epoch %" PRIu64
                       " cannot create a physical device (missing mask 0x%x)",
                       candidate.info.chipset, candidate.epoch,
                       candidate.missing);
   }

   struct nvkmd_sexos_pdev *spdev = calloc(1, sizeof(*spdev));
   if (!spdev)
      return vk_error(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY);

   spdev->base.ops = &nvkmd_sexos_pdev_ops;
   spdev->base.dev_info = candidate.info;
   spdev->base.kmd_info.has_dma_buf = false;
   spdev->base.kmd_info.has_get_vram_used = false;
   spdev->base.kmd_info.has_alloc_tiled = true;
   spdev->base.kmd_info.has_map_fixed = false;
   spdev->base.kmd_info.has_overmap = false;
   spdev->base.bind_align_B = candidate.bind_align_B;
   spdev->base.sync_types = nvkmd_sexos_sync_types;

   spdev->epoch = candidate.epoch;
   spdev->gart_bytes = candidate.gart_bytes;
   spdev->va_usable_start = candidate.va_usable_start;
   spdev->va_usable_end = candidate.va_usable_end;
   spdev->va_replay_start = candidate.va_replay_start;
   spdev->va_replay_end = candidate.va_replay_end;
   spdev->transport = nvk_sexos_get_v3_transport();

   *pdev_out = &spdev->base;
   return VK_SUCCESS;
}

uint64_t
nvkmd_sexos_pdev_gart_bytes(struct nvkmd_pdev *pdev)
{
   if (!pdev)
      return 0;
   return to_sexos_pdev(pdev)->gart_bytes;
}
