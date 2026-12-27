/* SPDX-License-Identifier: MIT */
/* Mesa NVKMD back end for SexOS.
 *
 * Mirrors src/nouveau/vulkan/nvkmd/nouveau/ (Mesa 26.3.3) operation by
 * operation; where Nouveau issues an ioctl this writes ring records for the
 * GPU service (ports/mesa/NVK_SERVICE_DESIGN.md). */
#include "nvkmd_sexos.h"

#include "util/os_time.h"
#include "util/u_memory.h"
#include "vk_device.h"
#include "vk_log.h"

#include <inttypes.h>
#include <string.h>

static VkResult
status_result(struct vk_object_base *log_obj, enum sexos_nvk_status s, const char *what)
{
   switch (s) {
   case SEXOS_NVK_OK:        return VK_SUCCESS;
   case SEXOS_NVK_NO_MEMORY: return vk_errorf(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY, "%s", what);
   case SEXOS_NVK_NO_QUOTA:  return vk_errorf(log_obj, VK_ERROR_OUT_OF_DEVICE_MEMORY, "%s: GPU memory quota", what);
   case SEXOS_NVK_LOST:      return vk_errorf(log_obj, VK_ERROR_DEVICE_LOST, "%s: GPU context lost", what);
   case SEXOS_NVK_BUSY:      return vk_errorf(log_obj, VK_ERROR_UNKNOWN, "%s: waits on work nobody submitted", what);
   case SEXOS_NVK_INVALID:   break;
   }
   return vk_errorf(log_obj, VK_ERROR_UNKNOWN, "%s: refused request", what);
}

/*
 * Contexts
 */

static void
ctx_kick(void *user)
{
   struct nvkmd_sexos_ctx *ctx = user;
   const struct nvkmd_sexos_dev *dev = nvkmd_sexos_dev(ctx->base.dev);
   dev->service->kick(dev->service->user, ctx->status);
}

static void
ctx_yield(void *user)
{
   struct nvkmd_sexos_ctx *ctx = user;
   const struct nvkmd_sexos_dev *dev = nvkmd_sexos_dev(ctx->base.dev);
   dev->service->yield(dev->service->user);
}

static VkResult
create_ctx(struct nvkmd_sexos_dev *dev, struct vk_object_base *log_obj,
           enum nvkmd_engines engines, struct nvkmd_sexos_ctx **ctx_out)
{
   struct nvkmd_sexos_ctx *ctx = CALLOC_STRUCT(nvkmd_sexos_ctx);
   if (ctx == NULL)
      return vk_error(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY);

   ctx->is_bind = engines == NVKMD_ENGINE_BIND;
   ctx->base.ops = ctx->is_bind ? &nvkmd_sexos_bind_ctx_ops : &nvkmd_sexos_exec_ctx_ops;
   ctx->base.dev = &dev->base;

   struct sexos_nvk3_ring *ring;
   enum sexos_nvk_status s =
      dev->service->ctx_create(dev->service->user, (uint32_t)engines, &ring, &ctx->status);
   if (s != SEXOS_NVK_OK) {
      FREE(ctx);
      if (s == SEXOS_NVK_NO_QUOTA)
         return vk_error(log_obj, VK_ERROR_TOO_MANY_OBJECTS);
      return status_result(log_obj, s, "context create");
   }

   const struct sexos_nvk3_port port = { ctx_kick, ctx_yield, ctx };
   if (!sexos_nvk_ctx_init(&ctx->ctx, ring, ctx->status, &port)) {
      dev->service->ctx_destroy(dev->service->user, ctx->status);
      FREE(ctx);
      return vk_errorf(log_obj, VK_ERROR_INITIALIZATION_FAILED,
                       "GPU service lent pages that are not a v3 context");
   }
   simple_mtx_init(&ctx->mutex, mtx_plain);
   *ctx_out = ctx;
   return VK_SUCCESS;
}

/* Blocks until the context has completed `point` or is lost. */
static VkResult
ctx_wait_point(struct nvkmd_sexos_ctx *ctx, struct vk_object_base *log_obj, uint64_t point)
{
   const struct nvkmd_sexos_dev *dev = nvkmd_sexos_dev(ctx->base.dev);
   const uint64_t context = ctx->status->context;
   while (sexos_nvk_progress_completed(ctx->ctx.progress) < point) {
      if (sexos_nvk3_lost(&ctx->ctx.writer))
         return vk_errorf(log_obj, VK_ERROR_DEVICE_LOST, "GPU context lost");
      if (dev->service->wait_point(dev->service->user, context, point, NVKMD_SEXOS_WAIT_STEP_NS) ==
          SEXOS_NVK_WAIT_LOST)
         return vk_errorf(log_obj, VK_ERROR_DEVICE_LOST, "GPU context lost");
   }
   return VK_SUCCESS;
}

static void
nvkmd_sexos_ctx_destroy(struct nvkmd_ctx *_ctx)
{
   struct nvkmd_sexos_ctx *ctx = container_of(_ctx, struct nvkmd_sexos_ctx, base);
   const struct nvkmd_sexos_dev *dev = nvkmd_sexos_dev(_ctx->dev);

   /* Everything written must be sealed and passed before the pages go back,
    * so sync objects that still name this context read a final value. */
   uint64_t point;
   if (sexos_nvk_ctx_seal(&ctx->ctx, &point) == SEXOS_NVK_OK && point != 0)
      (void)ctx_wait_point(ctx, NULL, point);

   const struct sexos_nvk3_status *status = ctx->status;
   if (ctx->done && dev->service->ctx_done)
      dev->service->ctx_done(dev->service->user, status, NULL);
   sexos_nvk_ctx_finish(&ctx->ctx);
   if (ctx->done)
      nvkmd_mem_unref(ctx->done);
   if (ctx->trace)
      nvkmd_mem_unref(ctx->trace);
   dev->service->ctx_destroy(dev->service->user, status);
   simple_mtx_destroy(&ctx->mutex);
   FREE(ctx);
}

static struct nvkmd_sexos_sync *
to_sexos_sync(struct vk_sync *sync)
{
   assert(sync->type == &nvkmd_sexos_sync_type);
   return container_of(sync, struct nvkmd_sexos_sync, base);
}

/* A binary object is a timeline that only ever reaches 1. */
static uint64_t
sync_value_of(const struct vk_sync *sync, uint64_t value)
{
   return (sync->flags & VK_SYNC_IS_TIMELINE) ? value : 1;
}

static VkResult
nvkmd_sexos_ctx_wait(struct nvkmd_ctx *_ctx, struct vk_object_base *log_obj,
                     uint32_t wait_count, const struct vk_sync_wait *waits)
{
   struct nvkmd_sexos_ctx *ctx = container_of(_ctx, struct nvkmd_sexos_ctx, base);
   VkResult result = VK_SUCCESS;

   simple_mtx_lock(&ctx->mutex);
   for (uint32_t i = 0; i < wait_count && result == VK_SUCCESS; i++) {
      struct nvkmd_sexos_sync *sync = to_sexos_sync(waits[i].sync);
      simple_mtx_lock(&sync->mutex);
      enum sexos_nvk_status s =
         sexos_nvk_ctx_wait(&ctx->ctx, &sync->sync,
                            sync_value_of(waits[i].sync, waits[i].wait_value));
      simple_mtx_unlock(&sync->mutex);
      result = status_result(log_obj, s, "wait");
   }
   simple_mtx_unlock(&ctx->mutex);
   return result;
}

static VkResult
nvkmd_sexos_ctx_exec(struct nvkmd_ctx *_ctx, struct vk_object_base *log_obj,
                     uint32_t exec_count, const struct nvkmd_ctx_exec *execs)
{
   struct nvkmd_sexos_ctx *ctx = container_of(_ctx, struct nvkmd_sexos_ctx, base);
   enum sexos_nvk_status s = SEXOS_NVK_OK;

   simple_mtx_lock(&ctx->mutex);
   for (uint32_t i = 0; i < exec_count && s == SEXOS_NVK_OK; i++)
      s = sexos_nvk_ctx_exec(&ctx->ctx, execs[i].addr, execs[i].size_B, execs[i].no_prefetch);
   simple_mtx_unlock(&ctx->mutex);
   return status_result(log_obj, s, "exec");
}

static VkResult
nvkmd_sexos_ctx_bind(struct nvkmd_ctx *_ctx, struct vk_object_base *log_obj,
                     uint32_t bind_count, const struct nvkmd_ctx_bind *binds)
{
   struct nvkmd_sexos_ctx *ctx = container_of(_ctx, struct nvkmd_sexos_ctx, base);
   enum sexos_nvk_status s = SEXOS_NVK_OK;

   simple_mtx_lock(&ctx->mutex);
   for (uint32_t i = 0; i < bind_count && s == SEXOS_NVK_OK; i++) {
      const uint64_t addr = binds[i].va->addr + binds[i].va_offset_B;
      if (binds[i].op == NVKMD_BIND_OP_BIND) {
         s = sexos_nvk_ctx_bind(&ctx->ctx, addr, &nvkmd_sexos_mem(binds[i].mem)->mem,
                                binds[i].mem_offset_B, binds[i].range_B,
                                binds[i].va->pte_kind,
                                binds[i].mem->flags & NVKMD_MEM_CLIENT);
      } else {
         s = sexos_nvk_ctx_unbind(&ctx->ctx, addr, binds[i].range_B);
      }
   }
   simple_mtx_unlock(&ctx->mutex);
   return status_result(log_obj, s, "bind");
}

static VkResult
nvkmd_sexos_ctx_flush(struct nvkmd_ctx *_ctx, struct vk_object_base *log_obj)
{
   struct nvkmd_sexos_ctx *ctx = container_of(_ctx, struct nvkmd_sexos_ctx, base);
   uint64_t point;

   simple_mtx_lock(&ctx->mutex);
   enum sexos_nvk_status s = sexos_nvk_ctx_seal(&ctx->ctx, &point);
   simple_mtx_unlock(&ctx->mutex);
   return status_result(log_obj, s, "flush");
}

static VkResult
nvkmd_sexos_ctx_signal(struct nvkmd_ctx *_ctx, struct vk_object_base *log_obj,
                       uint32_t signal_count, const struct vk_sync_signal *signals)
{
   struct nvkmd_sexos_ctx *ctx = container_of(_ctx, struct nvkmd_sexos_ctx, base);
   enum sexos_nvk_status s = SEXOS_NVK_OK;

   simple_mtx_lock(&ctx->mutex);
   if (signal_count == 0) {
      uint64_t point;
      s = sexos_nvk_ctx_seal(&ctx->ctx, &point);
   }
   /* The first signal seals the batch; the rest name the same point. */
   for (uint32_t i = 0; i < signal_count && s == SEXOS_NVK_OK; i++) {
      struct nvkmd_sexos_sync *sync = to_sexos_sync(signals[i].sync);
      simple_mtx_lock(&sync->mutex);
      s = sexos_nvk_ctx_signal(&ctx->ctx, &sync->sync,
                               sync_value_of(signals[i].sync, signals[i].signal_value));
      simple_mtx_unlock(&sync->mutex);
   }
   simple_mtx_unlock(&ctx->mutex);
   return status_result(log_obj, s, "signal");
}

static VkResult
nvkmd_sexos_ctx_sync(struct nvkmd_ctx *_ctx, struct vk_object_base *log_obj)
{
   struct nvkmd_sexos_ctx *ctx = container_of(_ctx, struct nvkmd_sexos_ctx, base);
   uint64_t point;

   simple_mtx_lock(&ctx->mutex);
   enum sexos_nvk_status s = sexos_nvk_ctx_seal(&ctx->ctx, &point);
   simple_mtx_unlock(&ctx->mutex);
   if (s != SEXOS_NVK_OK)
      return status_result(log_obj, s, "sync");
   return ctx_wait_point(ctx, log_obj, point);
}

const struct nvkmd_ctx_ops nvkmd_sexos_exec_ctx_ops = {
   .destroy = nvkmd_sexos_ctx_destroy,
   .wait = nvkmd_sexos_ctx_wait,
   .exec = nvkmd_sexos_ctx_exec,
   .signal = nvkmd_sexos_ctx_signal,
   .flush = nvkmd_sexos_ctx_flush,
   .sync = nvkmd_sexos_ctx_sync,
};

const struct nvkmd_ctx_ops nvkmd_sexos_bind_ctx_ops = {
   .destroy = nvkmd_sexos_ctx_destroy,
   .wait = nvkmd_sexos_ctx_wait,
   .bind = nvkmd_sexos_ctx_bind,
   .signal = nvkmd_sexos_ctx_signal,
   .flush = nvkmd_sexos_ctx_flush,
};

/* For a program that wants to know where its GPU time goes: `on` before the
 * device is made; then `sexos_nvk_gpu_trace_take` about once a second. */
static bool sexos_nvk_trace_wanted;

void sexos_nvk_gpu_trace_on(void);
void
sexos_nvk_gpu_trace_on(void)
{
   sexos_nvk_trace_wanted = true;
}

static VkResult
nvkmd_sexos_create_ctx(struct nvkmd_dev *_dev, struct vk_object_base *log_obj,
                       enum nvkmd_engines engines, struct nvkmd_ctx **ctx_out)
{
   struct nvkmd_sexos_dev *dev = nvkmd_sexos_dev(_dev);
   assert(engines == NVKMD_ENGINE_BIND || !(engines & NVKMD_ENGINE_BIND));

   struct nvkmd_sexos_ctx *ctx;
   VkResult result = create_ctx(dev, log_obj, engines, &ctx);
   if (result != VK_SUCCESS)
      return result;

   /* Without this memory waits go by the service's status page alone. */
   if (!ctx->is_bind &&
       nvkmd_dev_alloc_mapped_mem(_dev, log_obj, SEXOS_NVK_DONE_BYTES, 0,
                                  NVKMD_MEM_GART | NVKMD_MEM_COHERENT, NVKMD_MEM_MAP_RDWR,
                                  &ctx->done) == VK_SUCCESS) {
      void *map = ctx->done->map;
      memset(map, 0, SEXOS_NVK_DONE_BYTES);
      sexos_nvk_ctx_use_done(&ctx->ctx, map, ctx->done->va->addr);
      if (dev->service->ctx_done)
         dev->service->ctx_done(dev->service->user, ctx->status, map);
   }
   if (sexos_nvk_trace_wanted && !ctx->is_bind &&
       nvkmd_dev_alloc_mapped_mem(_dev, log_obj, SEXOS_NVK_TRACE_BYTES, 0,
                                  NVKMD_MEM_GART | NVKMD_MEM_COHERENT, NVKMD_MEM_MAP_RDWR,
                                  &ctx->trace) == VK_SUCCESS) {
      void *map = ctx->trace->map;
      memset(map, 0, SEXOS_NVK_TRACE_BYTES);
      sexos_nvk_ctx_use_trace(&ctx->ctx, map, ctx->trace->va->addr);
   }
   *ctx_out = &ctx->base;
   return VK_SUCCESS;
}

/*
 * GPU addresses
 */

/* Runs `records` on the device's private bind context and returns when the
 * service has applied them, as Nouveau's synchronous VM_BIND does. */
static VkResult
dev_bind_now(struct nvkmd_sexos_dev *dev, struct vk_object_base *log_obj,
             enum sexos_nvk_status s)
{
   struct nvkmd_sexos_ctx *ctx = dev->bind;
   uint64_t point = 0;
   /* Called with ctx->mutex held and the records already written. */
   if (s == SEXOS_NVK_OK)
      s = sexos_nvk_ctx_seal(&ctx->ctx, &point);
   simple_mtx_unlock(&ctx->mutex);
   if (s != SEXOS_NVK_OK)
      return status_result(log_obj, s, "address space change");
   return ctx_wait_point(ctx, log_obj, point);
}

static struct util_vma_heap *
va_heap_for(struct nvkmd_sexos_dev *dev, enum nvkmd_va_flags flags)
{
   return (flags & NVKMD_VA_REPLAY) ? &dev->replay_heap : &dev->va_heap;
}

static VkResult
nvkmd_sexos_alloc_va(struct nvkmd_dev *_dev, struct vk_object_base *log_obj,
                     enum nvkmd_va_flags flags, uint8_t pte_kind,
                     uint64_t size_B, uint64_t align_B, uint64_t fixed_addr,
                     struct nvkmd_va **va_out)
{
   struct nvkmd_sexos_dev *dev = nvkmd_sexos_dev(_dev);
   struct nvkmd_sexos_va *va = CALLOC_STRUCT(nvkmd_sexos_va);
   if (va == NULL)
      return vk_error(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY);

   const uint32_t min_align_B = _dev->pdev->bind_align_B;
   size_B = align64(size_B, min_align_B);
   assert(util_is_power_of_two_or_zero64(align_B));
   align_B = MAX2(align_B, min_align_B);
   assert((fixed_addr == 0) == !(flags & NVKMD_VA_ALLOC_FIXED));

   VkResult result = VK_SUCCESS;
   simple_mtx_lock(&dev->va_mutex);
   if (flags & NVKMD_VA_ALLOC_FIXED) {
      assert(flags & NVKMD_VA_REPLAY);
      if (fixed_addr < dev->replay_start || fixed_addr >= dev->replay_end ||
          (fixed_addr & (align_B - 1)) ||
          !util_vma_heap_alloc_addr(&dev->replay_heap, fixed_addr, size_B)) {
         result = vk_errorf(log_obj, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS,
                            "Capture address 0x%" PRIx64 " is not usable", fixed_addr);
      }
      va->base.addr = fixed_addr;
   } else {
      va->base.addr = util_vma_heap_alloc(va_heap_for(dev, flags), size_B, align_B);
      if (va->base.addr == 0)
         result = vk_errorf(log_obj, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                            "Failed to allocate virtual address range");
   }
   simple_mtx_unlock(&dev->va_mutex);
   if (result != VK_SUCCESS) {
      FREE(va);
      return result;
   }

   if (flags & NVKMD_VA_SPARSE) {
      simple_mtx_lock(&dev->bind->mutex);
      result = dev_bind_now(dev, log_obj,
                            sexos_nvk_ctx_sparse(&dev->bind->ctx, va->base.addr, size_B, true));
      if (result != VK_SUCCESS) {
         simple_mtx_lock(&dev->va_mutex);
         util_vma_heap_free(va_heap_for(dev, flags), va->base.addr, size_B);
         simple_mtx_unlock(&dev->va_mutex);
         FREE(va);
         return result;
      }
   }

   va->base.ops = &nvkmd_sexos_va_ops;
   va->base.dev = &dev->base;
   va->base.flags = flags;
   va->base.pte_kind = pte_kind;
   va->base.size_B = size_B;
   *va_out = &va->base;
   return VK_SUCCESS;
}

static void
nvkmd_sexos_va_free(struct nvkmd_va *_va)
{
   struct nvkmd_sexos_dev *dev = nvkmd_sexos_dev(_va->dev);
   struct nvkmd_sexos_va *va = nvkmd_sexos_va(_va);

   simple_mtx_lock(&dev->bind->mutex);
   enum sexos_nvk_status s =
      sexos_nvk_ctx_unbind(&dev->bind->ctx, va->base.addr, va->base.size_B);
   if (s == SEXOS_NVK_OK && (va->base.flags & NVKMD_VA_SPARSE))
      s = sexos_nvk_ctx_sparse(&dev->bind->ctx, va->base.addr, va->base.size_B, false);
   VkResult result = dev_bind_now(dev, NULL, s);

   /* If unbinding fails, we leak the VA range (as Nouveau's back end does). */
   if (result == VK_SUCCESS) {
      simple_mtx_lock(&dev->va_mutex);
      util_vma_heap_free(va_heap_for(dev, va->base.flags), va->base.addr, va->base.size_B);
      simple_mtx_unlock(&dev->va_mutex);
   }
   FREE(va);
}

static VkResult
nvkmd_sexos_va_bind_mem(struct nvkmd_va *_va, struct vk_object_base *log_obj,
                        uint64_t va_offset_B, struct nvkmd_mem *_mem,
                        uint64_t mem_offset_B, uint64_t range_B)
{
   struct nvkmd_sexos_dev *dev = nvkmd_sexos_dev(_va->dev);
   assert(_mem->dev == _va->dev);

   simple_mtx_lock(&dev->bind->mutex);
   return dev_bind_now(dev, log_obj,
                       sexos_nvk_ctx_bind(&dev->bind->ctx, _va->addr + va_offset_B,
                                          &nvkmd_sexos_mem(_mem)->mem, mem_offset_B,
                                          range_B, _va->pte_kind,
                                          _mem->flags & NVKMD_MEM_CLIENT));
}

static VkResult
nvkmd_sexos_va_unbind(struct nvkmd_va *_va, struct vk_object_base *log_obj,
                      uint64_t va_offset_B, uint64_t range_B)
{
   struct nvkmd_sexos_dev *dev = nvkmd_sexos_dev(_va->dev);

   simple_mtx_lock(&dev->bind->mutex);
   return dev_bind_now(dev, log_obj,
                       sexos_nvk_ctx_unbind(&dev->bind->ctx, _va->addr + va_offset_B, range_B));
}

const struct nvkmd_va_ops nvkmd_sexos_va_ops = {
   .free = nvkmd_sexos_va_free,
   .bind_mem = nvkmd_sexos_va_bind_mem,
   .unbind = nvkmd_sexos_va_unbind,
};

/*
 * Memory
 */

static void
sexos_vram_free(struct nvkmd_sexos_dev *dev, struct nvkmd_sexos_mem *mem)
{
   for (uint32_t i = 0; i < mem->vram_count; i++)
      dev->service->vram_free(dev->service->user, mem->vram_chunk[i].handle);
   FREE(mem->vram_chunk);
   FREE(mem->vram_chunks);
   mem->vram_chunk = NULL;
   mem->vram_chunks = NULL;
   mem->vram_count = 0;
   mem->is_vram = false;
}

/* Backs `size_B` with VRAM pieces of at most SEXOS_NVK_CHUNK_BYTES, laid out
 * like a large heap object (piece i at i * SEXOS_NVK_CHUNK_BYTES). All or
 * nothing: on any refusal the pieces taken so far go back. */
static enum sexos_nvk_status
sexos_vram_alloc(struct nvkmd_sexos_dev *dev, struct nvkmd_sexos_mem *mem, uint64_t size_B)
{
   const uint64_t count = (size_B + SEXOS_NVK_CHUNK_BYTES - 1) / SEXOS_NVK_CHUNK_BYTES;
   if (count == 0 || count > UINT32_MAX)
      return SEXOS_NVK_INVALID;
   mem->vram_chunk = CALLOC(count, sizeof(*mem->vram_chunk));
   mem->vram_chunks = CALLOC(count, sizeof(*mem->vram_chunks));
   if (mem->vram_chunk == NULL || mem->vram_chunks == NULL) {
      sexos_vram_free(dev, mem);
      return SEXOS_NVK_NO_MEMORY;
   }
   for (uint64_t i = 0; i < count; i++) {
      const uint64_t bytes = i + 1 < count ? SEXOS_NVK_CHUNK_BYTES : size_B - i * SEXOS_NVK_CHUNK_BYTES;
      uint64_t handle = 0;
      enum sexos_nvk_status s = dev->service->vram_alloc(dev->service->user, bytes, &handle);
      if (s != SEXOS_NVK_OK) {
         sexos_vram_free(dev, mem);
         return s;
      }
      mem->vram_chunk[i].bytes = bytes;
      mem->vram_chunk[i].handle = handle;
      mem->vram_chunks[i] = &mem->vram_chunk[i];
      mem->vram_count = (uint32_t)(i + 1);
   }
   mem->is_vram = true;
   mem->mem.map = NULL;
   mem->mem.size = size_B;
   mem->mem.chunks = mem->vram_chunks;
   mem->mem.count = (uint32_t)count;
   mem->mem.offset = 0;
   return SEXOS_NVK_OK;
}

/* What keeping freed memory costs, for the program's log: `sexos_nvk_memory_trace_take`
 * gives the numbers since its last call. */
static struct sexos_nvk_memory_trace mem_trace;

void
sexos_nvk_memory_trace_take(struct sexos_nvk_memory_trace *out)
{
   out->washes = p_atomic_xchg(&mem_trace.washes, 0);
   out->wash_bytes = p_atomic_xchg(&mem_trace.wash_bytes, 0);
   out->wash_ns = p_atomic_xchg(&mem_trace.wash_ns, 0);
   out->reused = p_atomic_xchg(&mem_trace.reused, 0);
   out->cleared_bytes = p_atomic_xchg(&mem_trace.cleared_bytes, 0);
   out->fresh = p_atomic_xchg(&mem_trace.fresh, 0);
}

static void
wash_mem(void *job, void *global_data, int thread_index)
{
   struct nvkmd_sexos_mem *mem = job;
   const int64_t began = os_time_get_nano();
   memset(mem->mem.map, 0, mem->base.size_B);
   mem->clean = true;
   p_atomic_inc(&mem_trace.washes);
   p_atomic_add(&mem_trace.wash_bytes, mem->base.size_B);
   p_atomic_add(&mem_trace.wash_ns, (uint64_t)(os_time_get_nano() - began));
}

/* Hands a freed object to the washer. Called with mem_mutex held. */
static void
mem_start_washing(struct nvkmd_sexos_dev *dev, struct nvkmd_sexos_mem *mem)
{
   mem->clean = false;
   if (mem->base.size_B < NVKMD_SEXOS_WASH_MIN_B)
      return;
   if (dev->washer_state == NVKMD_SEXOS_WASHER_NEW)
      dev->washer_state = util_queue_init(&dev->washer, "nvkwash", NVKMD_SEXOS_IDLE_MEMS, 1,
                                          UTIL_QUEUE_INIT_RESIZE_IF_FULL, NULL)
                             ? NVKMD_SEXOS_WASHER_ON : NVKMD_SEXOS_WASHER_NONE;
   if (dev->washer_state != NVKMD_SEXOS_WASHER_ON)
      return;
   util_queue_fence_init(&mem->washed);
   mem->washing = true;
   util_queue_add_job(&dev->washer, mem, &mem->washed, wash_mem, NULL, 0);
}

/* On return the washer no longer touches the object, and `clean` is final.
 * A job that has not begun is dropped; one that has is waited for. */
static void
mem_stop_washing(struct nvkmd_sexos_dev *dev, struct nvkmd_sexos_mem *mem)
{
   if (!mem->washing)
      return;
   util_queue_drop_job(&dev->washer, &mem->washed);
   util_queue_fence_destroy(&mem->washed);
   mem->washing = false;
}

static VkResult
nvkmd_sexos_alloc_mem(struct nvkmd_dev *_dev, struct vk_object_base *log_obj,
                      uint64_t size_B, uint64_t align_B, enum nvkmd_mem_flags flags,
                      struct nvkmd_mem **mem_out)
{
   struct nvkmd_sexos_dev *dev = nvkmd_sexos_dev(_dev);

   /* Only one placement flag may be specified. Every placement is the
    * program's own pinned memory for now: "local" allows system memory, and
    * a VRAM-only request is still correct there, only slower. */
   assert(util_bitcount(flags & (NVKMD_MEM_LOCAL | NVKMD_MEM_GART | NVKMD_MEM_VRAM)) == 1);
   if (flags & NVKMD_MEM_SHARED)
      return vk_errorf(log_obj, VK_ERROR_FEATURE_NOT_PRESENT,
                       "Shared GPU memory is not available on SexOS yet");

   const uint32_t mem_align_B = _dev->pdev->bind_align_B;
   size_B = align64(size_B, mem_align_B);
   assert(util_is_power_of_two_or_zero64(align_B));
   uint64_t va_align_B = MAX2(mem_align_B, align_B);

   /* Every map is the program's own memory, and the GPU snoops the CPU's
    * caches: NVK must not flush cache lines around it. */
   flags |= NVKMD_MEM_COHERENT;

   /* An idle object of this size and kind: zeroed like new memory, its GPU
    * address already bound. */
   struct nvkmd_sexos_mem *idle = NULL;
   uint32_t slot = 0;
   simple_mtx_lock(&dev->mem_mutex);
   for (uint32_t i = 0; i < NVKMD_SEXOS_IDLE_MEMS; i++) {
      struct nvkmd_sexos_mem *m = dev->idle[i];
      if (m && m->base.size_B == size_B && m->base.flags == flags &&
          m->base.va->addr % va_align_B == 0) {
         idle = m;
         slot = i;
         /* Best is one the washer is done with. */
         if (!m->washing || util_queue_fence_is_signalled(&m->washed))
            break;
      }
   }
   if (idle)
      dev->idle[slot] = NULL;
   simple_mtx_unlock(&dev->mem_mutex);
   if (idle) {
      mem_stop_washing(dev, idle);
      struct nvkmd_va *va = idle->base.va;
      simple_mtx_destroy(&idle->base.map_mutex);
      nvkmd_mem_init(&dev->base, &idle->base, &nvkmd_sexos_mem_ops, flags, size_B, mem_align_B);
      idle->base.va = va;
      p_atomic_inc(&mem_trace.reused);
      if (!idle->clean) {
         memset(idle->mem.map, 0, size_B);
         p_atomic_add(&mem_trace.cleared_bytes, size_B);
      }
      /* NVK need not clear it again for a program that asks for zeroed memory
       * (VK_EXT_zero_initialize_device_memory). */
      idle->base.zeroed = true;
      *mem_out = &idle->base;
      return VK_SUCCESS;
   }

   struct nvkmd_sexos_mem *mem = CALLOC_STRUCT(nvkmd_sexos_mem);
   if (mem == NULL)
      return vk_error(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY);
   p_atomic_inc(&mem_trace.fresh);

   /* Device-local memory nobody maps comes from VRAM, in 16 MiB pieces (the
    * service's limit per allocation), so large heaps such as wgpu's 64-256 MiB
    * blocks stay on the GPU too. Short of VRAM, it is system memory. */
   const bool want_vram =
      (flags & (NVKMD_MEM_LOCAL | NVKMD_MEM_VRAM)) != 0 &&
      (flags & NVKMD_MEM_CAN_MAP) == 0 &&
      dev->service->vram_alloc != NULL &&
      dev->service->vram_free != NULL;

   enum sexos_nvk_status s = SEXOS_NVK_INVALID;
   if (want_vram && sexos_vram_alloc(dev, mem, size_B) == SEXOS_NVK_OK)
      s = SEXOS_NVK_OK;

   /* Tells NVK that this is certainly VRAM: only that can be compressed. */
   if (mem->is_vram)
      flags = (flags & ~NVKMD_MEM_PLACEMENT_FLAGS) | NVKMD_MEM_VRAM;
   else
      flags = (flags & ~NVKMD_MEM_PLACEMENT_FLAGS) | (flags & NVKMD_MEM_GART ? NVKMD_MEM_GART : NVKMD_MEM_LOCAL);

   if (!mem->is_vram) {
      simple_mtx_lock(&dev->mem_mutex);
      sexos_nvk_heap_collect(&dev->mem_heap);
      s = sexos_nvk_mem_alloc(&dev->mem_heap, size_B, mem_align_B, &mem->mem);
      simple_mtx_unlock(&dev->mem_mutex);
      if (s != SEXOS_NVK_OK) {
         FREE(mem);
         return status_result(log_obj, s, "memory allocation");
      }
   }

   nvkmd_mem_init(&dev->base, &mem->base, &nvkmd_sexos_mem_ops, flags, size_B, mem_align_B);

   /* The service's VRAM pieces start at a 64 KiB page, and from 2 MiB on at a
    * 2 MiB one where it can. The GPU uses those page sizes only if the address
    * is aligned like the memory. System memory stays in 4 KiB pages. */
   if (mem->is_vram && size_B >= SEXOS_NVK_BIG_PAGE)
      va_align_B = MAX2(va_align_B, size_B >= SEXOS_NVK_HUGE_PAGE ? SEXOS_NVK_HUGE_PAGE
                                                                  : SEXOS_NVK_BIG_PAGE);

   VkResult result = nvkmd_dev_alloc_va(&dev->base, log_obj, NVKMD_VA_GART, 0 /* pte_kind */,
                                        size_B, va_align_B, 0 /* fixed_addr */, &mem->base.va);
   if (result == VK_SUCCESS) {
      result = nvkmd_va_bind_mem(mem->base.va, log_obj, 0, &mem->base, 0, size_B);
      if (result != VK_SUCCESS)
         nvkmd_va_free(mem->base.va);
   }
   if (result != VK_SUCCESS) {
      if (mem->is_vram) {
         sexos_vram_free(dev, mem);
      } else {
         simple_mtx_lock(&dev->mem_mutex);
         sexos_nvk_mem_free(&dev->mem_heap, &mem->mem);
         simple_mtx_unlock(&dev->mem_mutex);
      }
      FREE(mem);
      return result;
   }

   *mem_out = &mem->base;
   return VK_SUCCESS;
}

static VkResult
nvkmd_sexos_alloc_tiled_mem(struct nvkmd_dev *dev, struct vk_object_base *log_obj,
                            uint64_t size_B, uint64_t align_B, uint8_t pte_kind,
                            uint16_t tile_mode, enum nvkmd_mem_flags flags,
                            struct nvkmd_mem **mem_out)
{
   /* kmd_info.has_alloc_tiled is false, so NVK does not ask. */
   return vk_errorf(log_obj, VK_ERROR_FEATURE_NOT_PRESENT, "Tiled GPU memory");
}

static VkResult
nvkmd_sexos_import_dma_buf(struct nvkmd_dev *dev, struct vk_object_base *log_obj,
                           int fd, struct nvkmd_mem **mem_out)
{
   /* kmd_info.has_dma_buf is false, so NVK does not ask. */
   return vk_errorf(log_obj, VK_ERROR_FEATURE_NOT_PRESENT, "dma-buf import");
}

static void
mem_destroy(struct nvkmd_sexos_dev *dev, struct nvkmd_sexos_mem *mem);

static void
nvkmd_sexos_mem_free(struct nvkmd_mem *_mem)
{
   struct nvkmd_sexos_dev *dev = nvkmd_sexos_dev(_mem->dev);
   struct nvkmd_sexos_mem *mem = nvkmd_sexos_mem(_mem);

   /* Mappable system memory of a modest size is kept for the next allocation
    * like it; the oldest idle one makes room. (Memory nobody maps is not kept:
    * its next allocation should try VRAM again.) */
   if (!mem->is_vram && mem->mem.map && (mem->base.flags & NVKMD_MEM_CAN_MAP) &&
       mem->base.size_B <= NVKMD_SEXOS_IDLE_MAX_B) {
      simple_mtx_lock(&dev->mem_mutex);
      struct nvkmd_sexos_mem *old = dev->idle[dev->idle_next];
      dev->idle[dev->idle_next] = mem;
      dev->idle_next = (dev->idle_next + 1) % NVKMD_SEXOS_IDLE_MEMS;
      mem_start_washing(dev, mem);
      simple_mtx_unlock(&dev->mem_mutex);
      if (old)
         mem_destroy(dev, old);
      return;
   }
   mem_destroy(dev, mem);
}

static void
mem_destroy(struct nvkmd_sexos_dev *dev, struct nvkmd_sexos_mem *mem)
{
   mem_stop_washing(dev, mem);
   /* Unbinds first, so the service is free to let the pages go. */
   nvkmd_va_free(mem->base.va);

   if (mem->is_vram) {
      sexos_vram_free(dev, mem);
   } else {
      simple_mtx_lock(&dev->mem_mutex);
      sexos_nvk_mem_free(&dev->mem_heap, &mem->mem);
      simple_mtx_unlock(&dev->mem_mutex);
   }
   FREE(mem);
}

static VkResult
nvkmd_sexos_mem_map(struct nvkmd_mem *_mem, struct vk_object_base *log_obj,
                    enum nvkmd_mem_map_flags flags, void *fixed_addr, void **map_out)
{
   /* The object is the program's own memory: its address is the mapping. */
   if (flags & NVKMD_MEM_MAP_FIXED)
      return vk_errorf(log_obj, VK_ERROR_FEATURE_NOT_PRESENT, "Fixed-address maps");
   if (nvkmd_sexos_mem(_mem)->is_vram)
      return vk_errorf(log_obj, VK_ERROR_MEMORY_MAP_FAILED, "DEVICE_LOCAL VRAM is not CPU-mappable");
   *map_out = nvkmd_sexos_mem(_mem)->mem.map;
   return VK_SUCCESS;
}

static void
nvkmd_sexos_mem_unmap(struct nvkmd_mem *mem, enum nvkmd_mem_map_flags flags, void *map)
{
}

static VkResult
nvkmd_sexos_mem_overmap(struct nvkmd_mem *mem, struct vk_object_base *log_obj,
                        enum nvkmd_mem_map_flags flags, void *map)
{
   return vk_errorf(log_obj, VK_ERROR_FEATURE_NOT_PRESENT, "Map placeholders");
}

static VkResult
nvkmd_sexos_mem_export_dma_buf(struct nvkmd_mem *mem, struct vk_object_base *log_obj,
                               int *fd_out)
{
   return vk_errorf(log_obj, VK_ERROR_FEATURE_NOT_PRESENT, "dma-buf export");
}

static uint32_t
nvkmd_sexos_mem_log_handle(struct nvkmd_mem *_mem)
{
   const struct sexos_nvk_mem *mem = &nvkmd_sexos_mem(_mem)->mem;
   return (uint32_t)mem->chunks[0]->handle;
}

extern const struct nvkmd_mem_ops nvkmd_sexos_mem_ops;

bool
nvkmd_sexos_mem_object(struct nvkmd_mem *_mem, uint64_t offset, uint64_t bytes,
                       uint64_t *object, uint64_t *object_offset)
{
   if (_mem == NULL || _mem->ops != &nvkmd_sexos_mem_ops || bytes == 0)
      return false;
   const struct sexos_nvk_mem *mem = &nvkmd_sexos_mem(_mem)->mem;
   return sexos_nvk_mem_piece(mem, offset, bytes, object, object_offset) >= bytes;
}

const struct nvkmd_mem_ops nvkmd_sexos_mem_ops = {
   .free = nvkmd_sexos_mem_free,
   .map = nvkmd_sexos_mem_map,
   .unmap = nvkmd_sexos_mem_unmap,
   .overmap = nvkmd_sexos_mem_overmap,
   .export_dma_buf = nvkmd_sexos_mem_export_dma_buf,
   .log_handle = nvkmd_sexos_mem_log_handle,
};

/*
 * Device
 */

static void
nvkmd_sexos_dev_destroy(struct nvkmd_dev *_dev)
{
   struct nvkmd_sexos_dev *dev = nvkmd_sexos_dev(_dev);

   for (uint32_t i = 0; i < NVKMD_SEXOS_IDLE_MEMS; i++) {
      if (dev->idle[i])
         mem_destroy(dev, dev->idle[i]);
      dev->idle[i] = NULL;
   }
   if (dev->washer_state == NVKMD_SEXOS_WASHER_ON)
      util_queue_destroy(&dev->washer);
   if (dev->bind)
      nvkmd_sexos_ctx_destroy(&dev->bind->base);
   simple_mtx_lock(&dev->mem_mutex);
   sexos_nvk_heap_finish(&dev->mem_heap);
   simple_mtx_unlock(&dev->mem_mutex);
   util_vma_heap_finish(&dev->va_heap);
   util_vma_heap_finish(&dev->replay_heap);
   simple_mtx_destroy(&dev->mem_mutex);
   simple_mtx_destroy(&dev->va_mutex);
   simple_mtx_destroy(&dev->base.mems_mutex);
   FREE(dev);
}

static uint64_t
nvkmd_sexos_dev_get_gpu_timestamp(struct nvkmd_dev *_dev)
{
   struct nvkmd_sexos_dev *dev = nvkmd_sexos_dev(_dev);
   return dev->service->gpu_timestamp(dev->service->user);
}

const struct nvkmd_dev_ops nvkmd_sexos_dev_ops = {
   .destroy = nvkmd_sexos_dev_destroy,
   .get_gpu_timestamp = nvkmd_sexos_dev_get_gpu_timestamp,
   .alloc_mem = nvkmd_sexos_alloc_mem,
   .alloc_tiled_mem = nvkmd_sexos_alloc_tiled_mem,
   .import_dma_buf = nvkmd_sexos_import_dma_buf,
   .alloc_va = nvkmd_sexos_alloc_va,
   .create_ctx = nvkmd_sexos_create_ctx,
};

static VkResult
nvkmd_sexos_create_dev(struct nvkmd_pdev *_pdev, struct vk_object_base *log_obj,
                       struct nvkmd_dev **dev_out)
{
   struct nvkmd_sexos_pdev *pdev = nvkmd_sexos_pdev(_pdev);
   const struct sexos_nvk_device_facts *f = &pdev->facts;

   struct nvkmd_sexos_dev *dev = CALLOC_STRUCT(nvkmd_sexos_dev);
   if (dev == NULL)
      return vk_error(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY);

   dev->base.ops = &nvkmd_sexos_dev_ops;
   dev->base.pdev = &pdev->base;
   dev->base.va_start = f->va_start;
   dev->base.va_end = f->replay_end > f->va_end ? f->replay_end : f->va_end;
   list_inithead(&dev->base.mems);
   simple_mtx_init(&dev->base.mems_mutex, mtx_plain);
   dev->service = pdev->service;

   simple_mtx_init(&dev->va_mutex, mtx_plain);
   util_vma_heap_init(&dev->va_heap, f->va_start, f->va_end - f->va_start);
   dev->replay_start = f->replay_start;
   dev->replay_end = f->replay_end;
   util_vma_heap_init(&dev->replay_heap, f->replay_start, f->replay_end - f->replay_start);

   simple_mtx_init(&dev->mem_mutex, mtx_plain);
   sexos_nvk_heap_init(&dev->mem_heap, &pdev->service->mem);

   VkResult result = create_ctx(dev, log_obj, NVKMD_ENGINE_BIND, &dev->bind);
   if (result != VK_SUCCESS) {
      nvkmd_sexos_dev_destroy(&dev->base);
      return result;
   }

   *dev_out = &dev->base;
   return VK_SUCCESS;
}

/*
 * Physical device
 */

static void
nvkmd_sexos_pdev_destroy(struct nvkmd_pdev *_pdev)
{
   struct nvkmd_sexos_pdev *pdev = nvkmd_sexos_pdev(_pdev);
   pdev->service->close(pdev->service->user);
   FREE(pdev);
}

static uint64_t
nvkmd_sexos_pdev_get_vram_used(struct nvkmd_pdev *_pdev)
{
   struct nvkmd_sexos_pdev *pdev = nvkmd_sexos_pdev(_pdev);
   return pdev->service->vram_used ? pdev->service->vram_used(pdev->service->user) : 0;
}

const struct nvkmd_pdev_ops nvkmd_sexos_pdev_ops = {
   .destroy = nvkmd_sexos_pdev_destroy,
   .get_vram_used = nvkmd_sexos_pdev_get_vram_used,
   .create_dev = nvkmd_sexos_create_dev,
};

VkResult
nvkmd_sexos_try_create_pdev(struct vk_object_base *log_obj, enum nvk_debug debug_flags,
                            struct nvkmd_pdev **pdev_out)
{
   *pdev_out = NULL;
   const struct sexos_nvk_service *service = sexos_nvk_service_get();
   if (service == NULL)
      return VK_ERROR_INCOMPATIBLE_DRIVER;

   struct nvkmd_sexos_pdev *pdev = CALLOC_STRUCT(nvkmd_sexos_pdev);
   if (pdev == NULL)
      return vk_error(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct sexos_nvk_device_facts *f = &pdev->facts;
   enum sexos_nvk_status s = service->open(service->user, f);
   if (s != SEXOS_NVK_OK) {
      FREE(pdev);
      /* Asleep, given to another program, or no session: not an error, the
       * program simply has no NVIDIA device right now. */
      return VK_ERROR_INCOMPATIBLE_DRIVER;
   }

   /* Refuse facts NVK cannot run on rather than guess: Mesa wants at least
    * 4 GiB of GPU addresses and real engine classes. */
   const bool usable =
      f->epoch != 0 && f->chipset != 0 && f->cls_copy != 0 && f->cls_eng3d != 0 &&
      f->cls_compute != 0 && f->sm == 86 /* the limits below */ && f->gpc_count != 0 && f->tpc_count != 0 &&
      f->va_start >= SEXOS_NVK_PAGE && f->va_end > f->va_start &&
      f->va_end - f->va_start >= (UINT64_C(4) << 30) &&
      f->replay_end >= f->replay_start &&
      (f->replay_start >= f->va_end || f->replay_end <= f->va_start);
   if (!usable) {
      service->close(service->user);
      FREE(pdev);
      return vk_errorf(log_obj, VK_ERROR_INITIALIZATION_FAILED,
                       "GPU service reported incomplete device facts");
   }

   pdev->service = service;
   pdev->base.ops = &nvkmd_sexos_pdev_ops;
   pdev->base.debug_flags = debug_flags;
   pdev->base.dev_info = (struct nv_device_info) {
      .type = NV_DEVICE_TYPE_DIS,
      .device_id = f->device_id,
      .chipset = f->chipset,
      .pci = {
         .domain = f->pci_domain,
         .bus = f->pci_bus,
         .dev = f->pci_dev,
         .func = f->pci_func,
         .revision_id = f->pci_revision,
      },
      .sm = f->sm,
      .gpc_count = f->gpc_count,
      .tpc_count = f->tpc_count,
      .mp_per_tpc = f->mp_per_tpc,
      .max_warps_per_mp = f->max_warps_per_mp,
      /* SM86 (GA10x), as nouveau_device.c has it: 16 workgroups on one SM and
       * these shared-memory splits. NAK sizes compute work from the list. */
      .max_blocks_per_mp = 16,
      .sm_smem_sizes_kB = { 0, 8, 16, 32, 64, 100 },
      .sm_smem_size_count = 6,
      .max_smem_per_wg_kB = 100,
      .nc_atom_size_B = 64,
      .cls_copy = f->cls_copy,
      .cls_eng2d = f->cls_eng2d,
      .cls_eng3d = f->cls_eng3d,
      .cls_m2mf = f->cls_m2mf,
      .cls_compute = f->cls_compute,
      .vram_size_B = f->vram_bytes,
      .bar_size_B = f->bar_bytes,
      .has_zcull_info = f->has_zcull,
      .zcull_info = {
         .width_align_pixels = f->zcull.width_align,
         .height_align_pixels = f->zcull.height_align,
         .pixel_squares_by_aliquots = f->zcull.pixel_squares_by_aliquots,
         .aliquot_total = f->zcull.aliquot_total,
         .zcull_region_byte_multiplier = f->zcull.region_byte_multiplier,
         .zcull_region_header_size = f->zcull.region_header_size,
         .zcull_subregion_header_size = f->zcull.subregion_header_size,
         .subregion_count = f->zcull.subregion_count,
         .subregion_width_align_pixels = f->zcull.subregion_width_align,
         .subregion_height_align_pixels = f->zcull.subregion_height_align,
      },
   };
   STATIC_ASSERT(sizeof(pdev->base.dev_info.device_name) == sizeof(f->device_name));
   memcpy(pdev->base.dev_info.device_name, f->device_name, sizeof(f->device_name));
   pdev->base.dev_info.device_name[sizeof(f->device_name) - 1] = 0;
   snprintf(pdev->base.dev_info.chipset_name, sizeof(pdev->base.dev_info.chipset_name),
            "NV%02X", f->chipset);

   pdev->base.kmd_info = (struct nvkmd_info) {
      .has_dma_buf = false,
      .has_get_vram_used = service->vram_used != NULL,
      .has_alloc_tiled = false,
      .has_map_fixed = false,
      .has_overmap = false,
      /* Needs compressible page kinds on 64 KiB pages from the service. */
      .has_compression = true,
   };
   pdev->base.bind_align_B = SEXOS_NVK_PAGE;

   pdev->sync_types[0] = &nvkmd_sexos_sync_type;
   pdev->sync_types[1] = NULL;
   pdev->base.sync_types = pdev->sync_types;

   *pdev_out = &pdev->base;
   return VK_SUCCESS;
}

/*
 * Sync objects
 */

static VkResult
nvkmd_sexos_sync_init(struct vk_device *device, struct vk_sync *_sync, uint64_t initial_value)
{
   struct nvkmd_sexos_sync *sync = to_sexos_sync(_sync);
   simple_mtx_init(&sync->mutex, mtx_plain);
   sexos_nvk_sync_init(&sync->sync, initial_value);
   return VK_SUCCESS;
}

static void
nvkmd_sexos_sync_finish(struct vk_device *device, struct vk_sync *_sync)
{
   struct nvkmd_sexos_sync *sync = to_sexos_sync(_sync);
   sexos_nvk_sync_finish(&sync->sync);
   simple_mtx_destroy(&sync->mutex);
}

static VkResult
nvkmd_sexos_sync_signal(struct vk_device *device, struct vk_sync *_sync, uint64_t value)
{
   struct nvkmd_sexos_sync *sync = to_sexos_sync(_sync);
   simple_mtx_lock(&sync->mutex);
   sexos_nvk_sync_signal(&sync->sync, sync_value_of(_sync, value));
   simple_mtx_unlock(&sync->mutex);
   return VK_SUCCESS;
}

static VkResult
nvkmd_sexos_sync_get_value(struct vk_device *device, struct vk_sync *_sync, uint64_t *value)
{
   struct nvkmd_sexos_sync *sync = to_sexos_sync(_sync);
   simple_mtx_lock(&sync->mutex);
   *value = sexos_nvk_sync_value(&sync->sync);
   simple_mtx_unlock(&sync->mutex);
   return VK_SUCCESS;
}

static VkResult
nvkmd_sexos_sync_reset(struct vk_device *device, struct vk_sync *_sync)
{
   struct nvkmd_sexos_sync *sync = to_sexos_sync(_sync);
   simple_mtx_lock(&sync->mutex);
   sexos_nvk_sync_reset(&sync->sync);
   simple_mtx_unlock(&sync->mutex);
   return VK_SUCCESS;
}

static VkResult
nvkmd_sexos_sync_move(struct vk_device *device, struct vk_sync *_dst, struct vk_sync *_src)
{
   struct nvkmd_sexos_sync *dst = to_sexos_sync(_dst), *src = to_sexos_sync(_src);
   /* The runtime moves between distinct objects it owns; lock in address
    * order all the same. */
   struct nvkmd_sexos_sync *first = dst < src ? dst : src, *second = dst < src ? src : dst;
   simple_mtx_lock(&first->mutex);
   simple_mtx_lock(&second->mutex);
   sexos_nvk_sync_move(&dst->sync, &src->sync);
   simple_mtx_unlock(&second->mutex);
   simple_mtx_unlock(&first->mutex);
   return VK_SUCCESS;
}

/* One look at one object. Returns VK_SUCCESS when the wait is satisfied,
 * VK_TIMEOUT when it is not yet; for a point pending on a GPU context gives
 * a reference to that context's progress so the caller can block on it. */
static VkResult
sync_poll(struct vk_device *device, struct vk_sync *_sync, uint64_t wait_value,
          enum vk_sync_wait_flags wait_flags, struct sexos_nvk_progress **progress,
          uint64_t *point)
{
   struct nvkmd_sexos_sync *sync = to_sexos_sync(_sync);
   struct sexos_nvk_progress *p = NULL;
   VkResult result = VK_TIMEOUT;

   *progress = NULL;
   simple_mtx_lock(&sync->mutex);
   switch (sexos_nvk_sync_query(&sync->sync, sync_value_of(_sync, wait_value), &p, point)) {
   case SEXOS_NVK_SYNC_REACHED:
      result = VK_SUCCESS;
      break;
   case SEXOS_NVK_SYNC_PENDING:
      if (wait_flags & VK_SYNC_WAIT_PENDING)
         result = VK_SUCCESS;
      else
         *progress = sexos_nvk_progress_ref(p);
      break;
   case SEXOS_NVK_SYNC_UNSUBMITTED:
      break;
   case SEXOS_NVK_SYNC_LOST:
      result = vk_device_set_lost(device, "A GPU context this wait depends on was lost");
      break;
   }
   simple_mtx_unlock(&sync->mutex);
   return result;
}

static VkResult
nvkmd_sexos_sync_wait_many(struct vk_device *device, uint32_t wait_count,
                           const struct vk_sync_wait *waits,
                           enum vk_sync_wait_flags wait_flags, uint64_t abs_timeout_ns)
{
   const struct sexos_nvk_service *service = sexos_nvk_service_get();
   const bool any = wait_flags & VK_SYNC_WAIT_ANY;

   for (;;) {
      struct sexos_nvk_progress *block_on = NULL;
      uint64_t block_point = 0;
      uint32_t done = 0, blockable = 0;

      for (uint32_t i = 0; i < wait_count; i++) {
         struct sexos_nvk_progress *progress;
         uint64_t point;
         VkResult result = sync_poll(device, waits[i].sync, waits[i].wait_value,
                                     wait_flags, &progress, &point);
         if (result == VK_SUCCESS) {
            done++;
         } else if (result != VK_TIMEOUT) {
            sexos_nvk_progress_unref(block_on);
            return result;
         } else if (progress) {
            blockable++;
            if (block_on == NULL) {
               block_on = progress;
               block_point = point;
            } else {
               sexos_nvk_progress_unref(progress);
            }
         }
      }
      if (done == wait_count || (any && done > 0)) {
         sexos_nvk_progress_unref(block_on);
         return VK_SUCCESS;
      }

      const uint64_t now = os_time_get_nano();
      if (now >= abs_timeout_ns) {
         sexos_nvk_progress_unref(block_on);
         return VK_TIMEOUT;
      }

      /* Sleep in the service only when one known context point decides the
       * outcome: every unfinished wait is pending on the GPU and, for "any",
       * there is just one. Otherwise another thread's submit or signal may
       * be what ends the wait, so look again shortly. */
      const uint32_t open = wait_count - done;
      if (block_on != NULL && blockable == open && (!any || open == 1)) {
         /* Ask in short steps and look again: on the x17 a long wait in the
          * service ended up to 20 ms after the work did (the present path's
          * fence wait, about 30 times a second in a game), while 1 ms asks
          * came back at once. The loop above ends the wait either way. */
         const uint64_t left = abs_timeout_ns == UINT64_MAX ? UINT64_MAX : abs_timeout_ns - now;
         service->wait_point(service->user, block_on->context, block_point,
                             left < NVKMD_SEXOS_WAIT_STEP_NS ? left : NVKMD_SEXOS_WAIT_STEP_NS);
      } else {
         service->yield(service->user);
      }
      sexos_nvk_progress_unref(block_on);
   }
}

static VkResult
nvkmd_sexos_sync_wait(struct vk_device *device, struct vk_sync *sync, uint64_t wait_value,
                      enum vk_sync_wait_flags wait_flags, uint64_t abs_timeout_ns)
{
   const struct vk_sync_wait wait = { .sync = sync, .wait_value = wait_value };
   return nvkmd_sexos_sync_wait_many(device, 1, &wait, wait_flags, abs_timeout_ns);
}

const struct vk_sync_type nvkmd_sexos_sync_type = {
   .size = sizeof(struct nvkmd_sexos_sync),
   .features = VK_SYNC_FEATURE_BINARY |
               VK_SYNC_FEATURE_TIMELINE |
               VK_SYNC_FEATURE_GPU_WAIT |
               VK_SYNC_FEATURE_GPU_MULTI_WAIT |
               VK_SYNC_FEATURE_CPU_WAIT |
               VK_SYNC_FEATURE_CPU_RESET |
               VK_SYNC_FEATURE_CPU_SIGNAL |
               VK_SYNC_FEATURE_WAIT_ANY |
               VK_SYNC_FEATURE_WAIT_PENDING,
   .init = nvkmd_sexos_sync_init,
   .finish = nvkmd_sexos_sync_finish,
   .signal = nvkmd_sexos_sync_signal,
   .get_value = nvkmd_sexos_sync_get_value,
   .reset = nvkmd_sexos_sync_reset,
   .move = nvkmd_sexos_sync_move,
   .wait = nvkmd_sexos_sync_wait,
   .wait_many = nvkmd_sexos_sync_wait_many,
};
