/* SPDX-License-Identifier: MIT */
/* Host test: the SexOS NVKMD back end, compiled against Mesa's real headers
 * and run against a model of the GPU service. Drives it the way NVK does
 * at device start-up: physical device, device, memory, address space,
 * contexts, pushes, sync objects. */
#include "nvkmd_sexos.h"
#include "nv_push.h"
#include "util/os_time.h"
#include "vk_device.h"
#include "vk_log.h"
#include "vk_physical_device.h"

#include <assert.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* nvkmd.c prints command buffers under NVK_DEBUG=push only. */
void
vk_push_print(FILE *fp, const struct nv_push *push, const struct nv_device_info *devinfo)
{
}

/* ---- what the test needs of Mesa's runtime, without linking all of it ---- */
VkResult
__vk_errorf(const void *obj, VkResult error, const char *file, int line, const char *format, ...)
{
   (void)obj; (void)file; (void)line; (void)format;
   return error;
}
/* What Mesa's job queue wants from the parts of util this test leaves out. */
#include "util/u_cpu_detect.h"
#include "util/u_process.h"
struct _util_cpu_caps_state_t _util_cpu_caps_state = { .detect_done = 1 };
void _util_cpu_detect_once(void);
void _util_cpu_detect_once(void) {}
const char *util_get_process_name(void) { return "test"; }

static unsigned device_lost;
VkResult
_vk_device_set_lost(struct vk_device *device, const char *file, int line, const char *msg, ...)
{
   (void)device; (void)file; (void)line; (void)msg;
   device_lost++;
   return VK_ERROR_DEVICE_LOST;
}

/* nvkmd.c names the Nouveau back end, which the SexOS build leaves out. */
VkResult
nvkmd_nouveau_try_create_pdev(struct _drmDevice *drm_device, struct vk_object_base *log_obj,
                              enum nvk_debug debug_flags, struct nvkmd_pdev **pdev_out)
{
   (void)drm_device; (void)log_obj; (void)debug_flags; (void)pdev_out;
   return VK_ERROR_INCOMPATIBLE_DRIVER;
}
long
debug_get_num_option(const char *name, long dfault)
{
   (void)name;
   return dfault;
}

/* ---- model service ---- */
#define CTXS 8
struct model_ctx {
   bool live;
   uint32_t engines;
   struct sexos_nvk3_ring *ring;
   struct sexos_nvk3_status *status;
   uint64_t sealed, blocked_ctx, blocked_point;
   bool hold;             /* the "GPU" does not finish this context's work */
   bool silent;           /* the service does not notice that it finished */
   uint64_t *done, done_value;
};
static struct model_ctx ctxs[CTXS];
static uint64_t next_ctx = 1;
static unsigned opens, execs, kicks, dones;

struct map { uint64_t va, bytes, handle, offset; };
static struct map maps[256];
static unsigned map_count;
static struct { uint64_t va, bytes; } sparse[16];
static unsigned sparse_count;

#define PINS 64
static struct { void *pages; uint64_t bytes; bool live; } pins[PINS];

static struct model_ctx *ctx_by_id(uint64_t id)
{
   for (int i = 0; i < CTXS; i++)
      if (ctxs[i].live && ctxs[i].status->context == id) return &ctxs[i];
   return NULL;
}
static bool handle_bound(uint64_t handle)
{
   for (unsigned i = 0; i < map_count; i++) if (maps[i].handle == handle) return true;
   return false;
}
static void unmap_range(uint64_t va, uint64_t bytes)
{
   /* Page-granular: an entry that straddles the range keeps its outer parts. */
   static struct map out[256];
   unsigned n = 0;
   for (unsigned i = 0; i < map_count; i++) {
      const struct map m = maps[i];
      if (m.va + m.bytes <= va || m.va >= va + bytes) { out[n++] = m; continue; }
      if (m.va < va)
         out[n++] = (struct map){ m.va, va - m.va, m.handle, m.offset };
      if (m.va + m.bytes > va + bytes)
         out[n++] = (struct map){ va + bytes, m.va + m.bytes - (va + bytes), m.handle,
                                  m.offset + (va + bytes - m.va) };
   }
   assert(n <= 256);
   memcpy(maps, out, n * sizeof(out[0]));
   map_count = n;
}
/* Model VRAM: 16 MiB per allocation at most, a budget the test sets. */
#define VRAMS 64
static struct { bool live; uint64_t bytes; } vrams[VRAMS];
static uint64_t vram_budget = 0, vram_taken = 0;
static void serve(struct model_ctx *m);
static void serve_all(void) { for (int i = 0; i < CTXS; i++) if (ctxs[i].live) serve(&ctxs[i]); }

/* The program memory behind a GPU address, or NULL. */
static void *gpu_ptr(uint64_t va)
{
   for (unsigned i = 0; i < map_count; i++)
      if (va >= maps[i].va && va < maps[i].va + maps[i].bytes && maps[i].handle >= 100 &&
          maps[i].handle < 100 + PINS)
         return (char *)pins[maps[i].handle - 100].pages + maps[i].offset + (va - maps[i].va);
   return NULL;
}

static void serve(struct model_ctx *m)
{
   uint32_t tail = __atomic_load_n(&m->ring->tail, __ATOMIC_SEQ_CST);
   while (m->status->head != tail && !m->status->lost) {
      struct sexos_nvk3_record r;
      memcpy(&r, &m->ring->records[m->status->head % SEXOS_NVK3_RECORDS], sizeof(r));
      switch (r.op) {
      case SEXOS_NVK3_EXEC: {
         /* A push must lie in mapped GPU addresses. */
         bool mapped = false;
         for (unsigned i = 0; i < map_count; i++)
            mapped |= r.w[0] >= maps[i].va && r.w[0] + r.w[1] <= maps[i].va + maps[i].bytes;
         if (!mapped || (m->engines & 32)) { m->status->lost = SEXOS_NVK3_LOST_RECORD; return; }
         const uint32_t *words = gpu_ptr(r.w[0]);
         if (words && r.w[1] == 24 && words[0] == 0x20050017) {
            assert(words[5] == 0x01100001);
            m->done = gpu_ptr(words[1] | (uint64_t)words[2] << 32);
            m->done_value = words[3] | (uint64_t)words[4] << 32;
            break;
         }
         execs++;
         break;
      }
      case SEXOS_NVK3_BIND: {
         unsigned i = (unsigned)r.w[1] - 100;
         const bool vram = r.w[1] >= 500 && r.w[1] < 500 + VRAMS && vrams[r.w[1] - 500].live;
         const uint64_t size = vram ? vrams[r.w[1] - 500].bytes : i < PINS && pins[i].live ? pins[i].bytes : 0;
         if (size == 0 || r.w[2] + r.w[3] > size || map_count == 256) {
            m->status->lost = SEXOS_NVK3_LOST_RECORD; return;
         }
         unmap_range(r.w[0], r.w[3]);
         maps[map_count++] = (struct map){ r.w[0], r.w[3], r.w[1], r.w[2] };
         break;
      }
      case SEXOS_NVK3_UNBIND: unmap_range(r.w[0], r.w[3]); break;
      case SEXOS_NVK3_SPARSE:
         if (r.flags & SEXOS_NVK3_SPARSE_ON) {
            sparse[sparse_count].va = r.w[0]; sparse[sparse_count++].bytes = r.w[3];
         } else {
            for (unsigned i = 0; i < sparse_count; i++)
               if (sparse[i].va == r.w[0]) sparse[i] = sparse[--sparse_count];
         }
         break;
      case SEXOS_NVK3_WAIT: {
         struct model_ctx *o = ctx_by_id(r.w[0]);
         if (o && r.w[1] > o->sealed) serve(o); /* the agreed drain-first rule */
         if (!o || r.w[1] > o->sealed) { m->status->lost = SEXOS_NVK3_LOST_RECORD; return; }
         m->blocked_ctx = r.w[0]; m->blocked_point = r.w[1];
         break;
      }
      case SEXOS_NVK3_SEAL: {
         /* Sealed as soon as it is read; completed when the "GPU" gets
          * there. Until then the record stays at the head and is looked at
          * again on the next pass. */
         if (r.w[0] != m->sealed + 1 && r.w[0] != m->sealed) { m->status->lost = SEXOS_NVK3_LOST_RECORD; return; }
         m->sealed = r.w[0];
         if (m->hold) return;
         struct model_ctx *o = m->blocked_ctx ? ctx_by_id(m->blocked_ctx) : NULL;
         if (o && o->status->completed < m->blocked_point) return;
         if (m->done) {
            assert(m->done_value == r.w[0]);
            __atomic_store_n(m->done, m->done_value, __ATOMIC_RELEASE);
            m->done = NULL;
            dones++;
         }
         if (!m->silent) m->status->completed = r.w[0];
         m->blocked_ctx = 0;
         break;
      }
      default: m->status->lost = SEXOS_NVK3_LOST_RECORD; return;
      }
      m->status->head++;
   }
}

static enum sexos_nvk_status svc_open(void *u, struct sexos_nvk_device_facts *f)
{
   (void)u;
   opens++;
   *f = (struct sexos_nvk_device_facts){
      .epoch = 3, .device_id = 0x24dd, .chipset = 0x174,
      .pci_bus = 1, .sm = 86, .gpc_count = 5, .tpc_count = 20, .mp_per_tpc = 2,
      .max_warps_per_mp = 64,
      .cls_copy = 0xc7b5, .cls_eng2d = 0x902d, .cls_eng3d = 0xc797, .cls_m2mf = 0xa140,
      .cls_compute = 0xc7c0,
      .vram_bytes = 8ull << 30, .bar_bytes = 256ull << 20,
      .va_start = 0x120000000ull, .va_end = 1ull << 38,
      .replay_start = 1ull << 38, .replay_end = 1ull << 39,
      .device_name = "Model GA104",
   };
   return SEXOS_NVK_OK;
}
static void svc_close(void *u) { (void)u; opens--; }
static enum sexos_nvk_status svc_ctx_create(void *u, uint32_t engines, struct sexos_nvk3_ring **ring,
                                            const struct sexos_nvk3_status **status)
{
   (void)u;
   for (int i = 0; i < CTXS; i++) {
      if (ctxs[i].live) continue;
      ctxs[i] = (struct model_ctx){ .live = true, .engines = engines,
         .ring = calloc(1, sizeof(struct sexos_nvk3_ring)),
         .status = calloc(1, SEXOS_NVK3_PAGE) };
      *ctxs[i].status = (struct sexos_nvk3_status){ .magic = SEXOS_NVK3_MAGIC,
         .version = SEXOS_NVK3_VERSION, .epoch = 3, .context = next_ctx++ };
      *ring = ctxs[i].ring; *status = ctxs[i].status;
      return SEXOS_NVK_OK;
   }
   return SEXOS_NVK_NO_QUOTA;
}
static void svc_ctx_destroy(void *u, const struct sexos_nvk3_status *status)
{
   (void)u;
   for (int i = 0; i < CTXS; i++)
      if (ctxs[i].live && ctxs[i].status == status) {
         /* The back end must have made it idle. */
         assert(ctxs[i].status->lost || ctxs[i].status->head == ctxs[i].ring->tail);
         memset(ctxs[i].status, 0xee, SEXOS_NVK3_PAGE);
         free(ctxs[i].ring); free(ctxs[i].status);
         ctxs[i].live = false;
         return;
      }
   assert(!"destroy of an unknown context");
}
static enum sexos_nvk_wait svc_wait_point(void *u, uint64_t context, uint64_t point, uint64_t timeout)
{
   (void)u; (void)timeout;
   serve_all();
   struct model_ctx *m = ctx_by_id(context);
   if (!m || m->status->lost) return SEXOS_NVK_WAIT_LOST;
   return m->status->completed >= point ? SEXOS_NVK_WAIT_DONE : SEXOS_NVK_WAIT_TIMEOUT;
}
static void svc_kick(void *u, const struct sexos_nvk3_status *status)
{
   (void)u; (void)status; kicks++; serve_all();
}
static void svc_yield(void *u) { (void)u; serve_all(); }
static uint64_t svc_timestamp(void *u) { (void)u; return 42; }
static void *svc_pages_alloc(void *u, uint64_t n) { (void)u; void *p = aligned_alloc(4096, n); if (p) memset(p, 0, n); return p; }
static void svc_pages_free(void *u, void *p, uint64_t n) { (void)u; (void)n; free(p); }
static enum sexos_nvk_status svc_pin(void *u, void *pages, uint64_t bytes, uint64_t *handle)
{
   (void)u;
   for (unsigned i = 0; i < PINS; i++)
      if (!pins[i].live) { pins[i].pages = pages; pins[i].bytes = bytes; pins[i].live = true; *handle = 100 + i; return SEXOS_NVK_OK; }
   return SEXOS_NVK_NO_QUOTA;
}
static enum sexos_nvk_status svc_unpin(void *u, uint64_t handle)
{
   (void)u;
   /* The service never lets go of memory the GPU can still reach. */
   if (handle_bound(handle)) return SEXOS_NVK_BUSY;
   pins[handle - 100].live = false;
   return SEXOS_NVK_OK;
}
static enum sexos_nvk_status svc_vram_alloc(void *u, uint64_t bytes, uint64_t *handle)
{
   (void)u;
   assert(bytes && bytes <= (16ull << 20) && bytes % 4096 == 0);
   if (vram_taken + bytes > vram_budget) return SEXOS_NVK_NO_QUOTA;
   for (unsigned i = 0; i < VRAMS; i++)
      if (!vrams[i].live) {
         vrams[i].live = true; vrams[i].bytes = bytes; vram_taken += bytes;
         *handle = 500 + i;
         return SEXOS_NVK_OK;
      }
   return SEXOS_NVK_NO_QUOTA;
}
static enum sexos_nvk_status svc_vram_free(void *u, uint64_t handle)
{
   (void)u;
   assert(handle >= 500 && handle < 500 + VRAMS && vrams[handle - 500].live);
   if (handle_bound(handle)) return SEXOS_NVK_BUSY;
   vrams[handle - 500].live = false; vram_taken -= vrams[handle - 500].bytes;
   return SEXOS_NVK_OK;
}
static uint64_t svc_vram_used(void *u) { (void)u; return vram_taken; }
static unsigned live_vrams(void) { unsigned n = 0; for (unsigned i = 0; i < VRAMS; i++) n += vrams[i].live; return n; }
static const struct sexos_nvk_service model = {
   svc_open, svc_close, svc_ctx_create, svc_ctx_destroy, svc_wait_point, svc_kick, svc_yield,
   svc_timestamp, { svc_pages_alloc, svc_pages_free, svc_pin, svc_unpin, NULL }, NULL,
   svc_vram_alloc, svc_vram_free, svc_vram_used,
};
static bool have_service = false;
const struct sexos_nvk_service *sexos_nvk_service_get(void) { return have_service ? &model : NULL; }

static unsigned live_pins(void) { unsigned n = 0; for (unsigned i = 0; i < PINS; i++) n += pins[i].live; return n; }

static struct vk_sync *new_sync(bool timeline, uint64_t initial)
{
   struct vk_sync *s = calloc(1, nvkmd_sexos_sync_type.size);
   s->type = &nvkmd_sexos_sync_type;
   s->flags = timeline ? VK_SYNC_IS_TIMELINE : 0;
   assert(s->type->init(NULL, s, initial) == VK_SUCCESS);
   return s;
}
static void free_sync(struct vk_sync *s) { s->type->finish(NULL, s); free(s); }

int main(void)
{
   struct nvkmd_pdev *pdev;
   /* No service on this system: no NVIDIA device, and no error. */
   assert(nvkmd_sexos_try_create_pdev(NULL, 0, &pdev) == VK_ERROR_INCOMPATIBLE_DRIVER && !pdev);
   have_service = true;
   assert(nvkmd_sexos_try_create_pdev(NULL, 0, &pdev) == VK_SUCCESS);
   assert(pdev->dev_info.chipset == 0x174 && pdev->dev_info.cls_compute == 0xc7c0 &&
          pdev->dev_info.tpc_count == 20 && pdev->bind_align_B == 4096 &&
          pdev->sync_types[0] == &nvkmd_sexos_sync_type && !pdev->kmd_info.has_dma_buf);
   assert(strcmp(pdev->dev_info.chipset_name, "NV174") == 0);

   struct nvkmd_dev *dev;
   assert(nvkmd_pdev_create_dev(pdev, NULL, &dev) == VK_SUCCESS);
   assert(dev->va_start == 0x120000000ull && dev->va_end == 1ull << 39);
   assert(nvkmd_dev_get_gpu_timestamp(dev) == 42);

   /* NVK's start-up objects (ports/mesa-nvk/DEVICE_ADMISSION.md): all live
    * together, mapped, bound at addresses inside the offered range. */
   const uint64_t sizes[6] = { 4096, 32768, 131072, 4096, 65536, 16384 };
   struct nvkmd_mem *mem[6];
   for (int i = 0; i < 6; i++) {
      void *map;
      assert(nvkmd_dev_alloc_mapped_mem(dev, NULL, sizes[i], i == 1 || i == 2 ? 256 : 0,
                                        i < 4 ? NVKMD_MEM_LOCAL : NVKMD_MEM_GART,
                                        NVKMD_MEM_MAP_WR, &mem[i]) == VK_SUCCESS);
      map = mem[i]->map;
      assert(map && mem[i]->size_B == sizes[i]);
      memset(map, 0x10 + i, sizes[i]);
      assert(mem[i]->va->addr >= 0x120000000ull && mem[i]->va->addr + sizes[i] <= 1ull << 38);
   }
   assert(map_count == 6 && live_pins() == 1);

   /* Stock device: upload (COPY), queue (COPY|3D|COMPUTE), sparse (BIND). */
   struct nvkmd_ctx *upload, *queue, *bind;
   assert(nvkmd_dev_create_ctx(dev, NULL, NVKMD_ENGINE_COPY, &upload) == VK_SUCCESS);
   assert(nvkmd_dev_create_ctx(dev, NULL, NVKMD_ENGINE_COPY | NVKMD_ENGINE_3D | NVKMD_ENGINE_COMPUTE, &queue) == VK_SUCCESS);
   assert(nvkmd_dev_create_ctx(dev, NULL, NVKMD_ENGINE_BIND, &bind) == VK_SUCCESS);

   /* The upload queue's timeline: push, signal 1, wait. */
   struct vk_sync *timeline = new_sync(true, 0);
   const struct nvkmd_ctx_exec push = { .addr = mem[4]->va->addr, .size_B = 56 };
   assert(nvkmd_ctx_exec(upload, NULL, 1, &push) == VK_SUCCESS);
   struct vk_sync_signal sig = { .sync = timeline, .signal_value = 1 };
   assert(nvkmd_ctx_signal(upload, NULL, 1, &sig) == VK_SUCCESS);
   assert(vk_sync_wait(NULL, timeline, 1, VK_SYNC_WAIT_COMPLETE, UINT64_MAX) == VK_SUCCESS);
   uint64_t value;
   assert(timeline->type->get_value(NULL, timeline, &value) == VK_SUCCESS && value == 1 && execs == 1);

   /* The queue's init push waits for the upload, then syncs (queue idle). */
   struct vk_sync_wait wait = { .sync = timeline, .wait_value = 1 };
   const struct nvkmd_ctx_exec init = { .addr = mem[5]->va->addr, .size_B = 16384 - 4 };
   assert(nvkmd_ctx_wait(queue, NULL, 1, &wait) == VK_SUCCESS);
   assert(nvkmd_ctx_exec(queue, NULL, 1, &init) == VK_SUCCESS);
   assert(nvkmd_ctx_sync(queue, NULL) == VK_SUCCESS && execs == 2);

   /* Each batch wrote its point into the program's own memory, and a wait goes
    * by that even when the service has not noticed yet. */
   struct model_ctx *mq = ctx_by_id(((struct nvkmd_sexos_ctx *)queue)->status->context);
   assert(dones == 2);
   const uint64_t seen = mq->status->completed;
   mq->silent = true;
   assert(nvkmd_ctx_exec(queue, NULL, 1, &init) == VK_SUCCESS);
   assert(nvkmd_ctx_sync(queue, NULL) == VK_SUCCESS && mq->status->completed == seen);
   mq->silent = false;
   assert(nvkmd_ctx_exec(queue, NULL, 1, &init) == VK_SUCCESS);
   assert(nvkmd_ctx_sync(queue, NULL) == VK_SUCCESS && mq->status->completed == seen + 2);

   /* A fence on work the GPU has not finished: pending, not complete; a
    * timed wait gives up; a second context waiting on it is held behind it. */
   struct model_ctx *mu = ctx_by_id(((struct nvkmd_sexos_ctx *)upload)->status->context);
   mu->hold = true;
   struct vk_sync *fence = new_sync(false, 0), *after = new_sync(false, 0);
   assert(vk_sync_wait(NULL, fence, 0, VK_SYNC_WAIT_PENDING, 0) == VK_TIMEOUT);
   assert(nvkmd_ctx_exec(upload, NULL, 1, &push) == VK_SUCCESS);
   sig = (struct vk_sync_signal){ .sync = fence };
   assert(nvkmd_ctx_signal(upload, NULL, 1, &sig) == VK_SUCCESS);
   assert(vk_sync_wait(NULL, fence, 0, VK_SYNC_WAIT_PENDING, 0) == VK_SUCCESS);
   assert(vk_sync_wait(NULL, fence, 0, VK_SYNC_WAIT_COMPLETE, os_time_get_nano() + 2000000) == VK_TIMEOUT);
   wait = (struct vk_sync_wait){ .sync = fence };
   assert(nvkmd_ctx_wait(queue, NULL, 1, &wait) == VK_SUCCESS);
   assert(nvkmd_ctx_exec(queue, NULL, 1, &init) == VK_SUCCESS);
   sig = (struct vk_sync_signal){ .sync = after };
   assert(nvkmd_ctx_signal(queue, NULL, 1, &sig) == VK_SUCCESS);
   assert(vk_sync_wait(NULL, after, 0, VK_SYNC_WAIT_COMPLETE, 0) == VK_TIMEOUT);
   /* Wait-any over both returns as soon as the first is done. */
   const struct vk_sync_type *const sync_types[] = { &nvkmd_sexos_sync_type, NULL };
   struct vk_physical_device physical = { .supported_sync_types = sync_types };
   struct vk_device device = { .physical = &physical };
   const struct vk_sync_wait both[2] = { { .sync = after }, { .sync = fence } };
   mu->hold = false;
   assert(vk_sync_wait_many(&device, 2, both, VK_SYNC_WAIT_ANY, UINT64_MAX) == VK_SUCCESS);
   assert(vk_sync_wait_many(&device, 2, both, VK_SYNC_WAIT_COMPLETE, UINT64_MAX) == VK_SUCCESS);
   assert(vk_sync_reset(NULL, fence) == VK_SUCCESS);
   assert(vk_sync_wait(NULL, fence, 0, VK_SYNC_WAIT_COMPLETE, 0) == VK_TIMEOUT);
   assert(vk_sync_signal(NULL, fence, 0) == VK_SUCCESS);
   assert(vk_sync_wait(NULL, fence, 0, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS);

   /* Sparse buffer: a sparse range, then pages of one object bound into it
    * through the sparse context, signalled and waited like the queue does. */
   struct nvkmd_va *va;
   assert(nvkmd_dev_alloc_va(dev, NULL, NVKMD_VA_SPARSE, 0, 1 << 20, 1 << 16, 0, &va) == VK_SUCCESS);
   assert(sparse_count == 1 && sparse[0].va == va->addr && va->addr % (1 << 16) == 0);
   const struct nvkmd_ctx_bind b[2] = {
      { .op = NVKMD_BIND_OP_BIND, .va = va, .va_offset_B = 8192, .mem = mem[2], .mem_offset_B = 4096, .range_B = 8192 },
      { .op = NVKMD_BIND_OP_UNBIND, .va = va, .va_offset_B = 8192, .range_B = 4096 },
   };
   assert(nvkmd_ctx_bind(bind, NULL, 2, b) == VK_SUCCESS);
   sig = (struct vk_sync_signal){ .sync = after };
   assert(vk_sync_reset(NULL, after) == VK_SUCCESS);
   assert(nvkmd_ctx_signal(bind, NULL, 1, &sig) == VK_SUCCESS);
   assert(vk_sync_wait(NULL, after, 0, VK_SYNC_WAIT_COMPLETE, UINT64_MAX) == VK_SUCCESS);
   assert(map_count == 9 && maps[8].va == va->addr + 12288 && maps[8].bytes == 4096 &&
          maps[8].offset == nvkmd_sexos_mem(mem[2])->mem.offset + 8192);
   nvkmd_va_free(va);
   assert(sparse_count == 0 && map_count == 8);

   /* A capture/replay address is honoured or refused, never moved. */
   assert(nvkmd_dev_alloc_va(dev, NULL, NVKMD_VA_REPLAY | NVKMD_VA_ALLOC_FIXED, 0, 65536, 4096,
                             (1ull << 38) + 0x10000, &va) == VK_SUCCESS && va->addr == (1ull << 38) + 0x10000);
   struct nvkmd_va *clash;
   assert(nvkmd_dev_alloc_va(dev, NULL, NVKMD_VA_REPLAY | NVKMD_VA_ALLOC_FIXED, 0, 65536, 4096,
                             (1ull << 38) + 0x10000, &clash) == VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);
   nvkmd_va_free(va);

   /* A large object: several loans, one pointer, bound whole. */
   struct nvkmd_mem *big;
   assert(nvkmd_dev_alloc_mem(dev, NULL, 40u << 20, 0, NVKMD_MEM_LOCAL | NVKMD_MEM_CAN_MAP, &big) == VK_SUCCESS);
   assert(live_pins() == 4 && map_count == 11);
   nvkmd_mem_unref(big);
   assert(live_pins() == 1 && map_count == 8);

   /* A freed object comes back for an allocation of the same size and kind,
    * zeroed, at the same GPU address, without a call to the service. */
   struct nvkmd_mem *again;
   assert(nvkmd_dev_alloc_mem(dev, NULL, 1u << 20, 0, NVKMD_MEM_LOCAL | NVKMD_MEM_CAN_MAP, &again) == VK_SUCCESS);
   void *again_map;
   assert(nvkmd_mem_map(again, NULL, NVKMD_MEM_MAP_RDWR, NULL, &again_map) == VK_SUCCESS);
   memset(again_map, 0x5a, 1u << 20);
   const uint64_t again_addr = again->va->addr;
   const unsigned maps_with = map_count;
   nvkmd_mem_unref(again);
   assert(map_count == maps_with);
   assert(nvkmd_dev_alloc_mem(dev, NULL, 1u << 20, 0, NVKMD_MEM_LOCAL | NVKMD_MEM_CAN_MAP, &again) == VK_SUCCESS);
   assert(again->va->addr == again_addr && map_count == maps_with && again->zeroed);
   assert(nvkmd_mem_map(again, NULL, NVKMD_MEM_MAP_RDWR, NULL, &again_map) == VK_SUCCESS);
   assert(((const uint8_t *)again_map)[0] == 0 && ((const uint8_t *)again_map)[(1u << 20) - 1] == 0);
   nvkmd_mem_unref(again);

   /* The same every frame, as a Direct3D layer does it, with the washer at any
    * stage: not begun, busy, done. The memory is always zero. */
   for (unsigned round = 0; round < 200; round++) {
      struct nvkmd_mem *m[2];
      const uint64_t bytes = round % 3 == 2 ? 512u << 10 : 4u << 20;
      for (unsigned k = 0; k < 2; k++) {
         assert(nvkmd_dev_alloc_mem(dev, NULL, bytes, 0, NVKMD_MEM_LOCAL | NVKMD_MEM_CAN_MAP, &m[k]) == VK_SUCCESS);
         void *map;
         assert(nvkmd_mem_map(m[k], NULL, NVKMD_MEM_MAP_RDWR, NULL, &map) == VK_SUCCESS);
         const uint64_t *w = map;
         uint64_t any = 0;
         for (uint64_t i = 0; i < bytes / 8; i++) any |= w[i];
         assert(any == 0);
         memset(map, 0x5a, bytes);
      }
      nvkmd_mem_unref(m[0]);
      nvkmd_mem_unref(m[1]);
      if (round % 4)
         usleep(round % 4 * 200);
   }

   /* An application's block that nobody asked to be zero comes back as it was left,
    * and is never cleared; asked for, it is zero. */
   const enum nvkmd_mem_flags theirs = NVKMD_MEM_GART | NVKMD_MEM_CAN_MAP | NVKMD_MEM_CLIENT;
   struct sexos_nvk_memory_trace cost;
   sexos_nvk_memory_trace_take(&cost);
   assert(cost.washes != 0 && cost.reused != 0);
   for (unsigned round = 0; round < 50; round++) {
      struct nvkmd_mem *m;
      void *map;
      assert(nvkmd_dev_alloc_mem(dev, NULL, 2u << 20, 0, theirs, &m) == VK_SUCCESS);
      assert(m->flags == (theirs | NVKMD_MEM_COHERENT) && !m->zeroed);
      assert(nvkmd_mem_map(m, NULL, NVKMD_MEM_MAP_RDWR, NULL, &map) == VK_SUCCESS);
      assert(((const uint8_t *)map)[(2u << 20) - 1] == (round ? 0x5a : 0));
      memset((uint8_t *)map + (2u << 20) - 64, 0x5a, 64);
      nvkmd_mem_unref(m);
   }
   sexos_nvk_memory_trace_take(&cost);
   assert(cost.washes == 0 && cost.cleared_bytes == 0 && cost.fresh == 1 && cost.reused == 49);
   for (unsigned round = 0; round < 8; round++) {
      struct nvkmd_mem *m;
      void *map;
      assert(nvkmd_dev_alloc_mem(dev, NULL, 2u << 20, 0, theirs | NVKMD_MEM_ZERO, &m) == VK_SUCCESS);
      assert(m->flags == (theirs | NVKMD_MEM_COHERENT) && m->zeroed);
      assert(nvkmd_mem_map(m, NULL, NVKMD_MEM_MAP_RDWR, NULL, &map) == VK_SUCCESS);
      assert(((const uint8_t *)map)[(2u << 20) - 1] == 0 && ((const uint8_t *)map)[0] == 0);
      memset(map, 0x5a, 2u << 20);
      nvkmd_mem_unref(m);
      if (round % 2)
         usleep(20000);
   }
   sexos_nvk_memory_trace_take(&cost);
   assert(cost.cleared_bytes >= 2u << 20 && cost.fresh == 0);

   /* Large device-local memory nobody maps lives in VRAM, 16 MiB a piece;
    * short of VRAM it falls back to system memory, giving every piece back. */
   vram_budget = 64ull << 20;
   struct nvkmd_mem *vbig;
   assert(nvkmd_dev_alloc_mem(dev, NULL, 40u << 20, 0, NVKMD_MEM_LOCAL, &vbig) == VK_SUCCESS);
   assert(live_vrams() == 3 && vram_taken == (40ull << 20) && live_pins() == 1);
   assert(handle_bound(500) && handle_bound(502));
   assert(vbig->va->addr % SEXOS_NVK_HUGE_PAGE == 0);
   struct nvkmd_mem *vsmall[2];
   for (unsigned i = 0; i < 2; i++) {
      assert(nvkmd_dev_alloc_mem(dev, NULL, 0x11000, 0, NVKMD_MEM_LOCAL, &vsmall[i]) == VK_SUCCESS);
      assert(vsmall[i]->va->addr % SEXOS_NVK_BIG_PAGE == 0);
   }
   nvkmd_mem_unref(vsmall[0]);
   nvkmd_mem_unref(vsmall[1]);
   struct nvkmd_mem *vtoo;
   assert(nvkmd_dev_alloc_mem(dev, NULL, 40u << 20, 0, NVKMD_MEM_LOCAL, &vtoo) == VK_SUCCESS);
   assert(live_vrams() == 3 && live_pins() == 4);
   nvkmd_mem_unref(vtoo);
   nvkmd_mem_unref(vbig);
   assert(live_vrams() == 0 && vram_taken == 0 && live_pins() == 1);
   vram_budget = 0;

   /* A push outside mapped addresses loses that context only, and every
    * later use reports it. */
   const struct nvkmd_ctx_exec wild = { .addr = 0x130000000ull, .size_B = 64 };
   assert(nvkmd_ctx_exec(queue, NULL, 1, &wild) == VK_SUCCESS);
   assert(nvkmd_ctx_sync(queue, NULL) == VK_ERROR_DEVICE_LOST);
   assert(nvkmd_ctx_exec(queue, NULL, 1, &init) == VK_ERROR_DEVICE_LOST);
   struct vk_sync *dead = new_sync(false, 0);
   sig = (struct vk_sync_signal){ .sync = dead };
   assert(nvkmd_ctx_signal(queue, NULL, 1, &sig) == VK_ERROR_DEVICE_LOST);
   assert(nvkmd_ctx_exec(upload, NULL, 1, &push) == VK_SUCCESS && nvkmd_ctx_sync(upload, NULL) == VK_SUCCESS);

   /* Tear down in NVK's order; nothing stays pinned, mapped or open. */
   free_sync(dead); free_sync(after); free_sync(fence); free_sync(timeline);
   nvkmd_ctx_destroy(bind); nvkmd_ctx_destroy(queue); nvkmd_ctx_destroy(upload);
   for (int i = 0; i < 6; i++) nvkmd_mem_unref(mem[i]);
   /* Freed objects may wait, still bound, for an allocation like them; the
    * device lets them go. */
   nvkmd_dev_destroy(dev);
   assert(map_count == 0 && live_pins() == 0);
   for (int i = 0; i < CTXS; i++) assert(!ctxs[i].live);
   nvkmd_pdev_destroy(pdev);
   assert(opens == 0 && device_lost == 0);
   puts("nvkmd ok");
   return 0;
}
