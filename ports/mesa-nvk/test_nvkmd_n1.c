// SPDX-License-Identifier: MIT
#include "mesa-port/nvkmd_sexos.h"

#include <assert.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* -------------------------------------------------------------------------
 * Minimal Mesa runtime stubs for host testing
 * ------------------------------------------------------------------------- */

void
nvkmd_mem_init(struct nvkmd_dev *dev, struct nvkmd_mem *mem,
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
   (void)obj;
   (void)file;
   (void)line;
   (void)format;
   return error;
}

/* Unused v1 discovery symbols referenced by sexos-enumerate.c legacy path */
enum sexos_nvk_send_result
sexos_nvk_dispatcher_send(struct sexos_nvk_dispatcher *d, uint32_t task,
                          enum sexos_nvk_route route)
{
   (void)d; (void)task; (void)route;
   return SEXOS_NVK_DENIED;
}

int
sexos_nvk_query_snapshot(const struct sexos_nvk_query *q,
                         struct sexos_nvk_discovery *out)
{
   (void)q; (void)out;
   return 0;
}

int
sexos_nvk_discovery_ready(const struct sexos_nvk_discovery *d)
{
   (void)d;
   return 0;
}

/* -------------------------------------------------------------------------
 * Mock v3 PDX server matching servers/sexgpu-nv/src/nvk_v3_fixture.rs
 * and servers/sexgpu-nv/src/nvk_device_info.rs (GA104 x17 profile)
 * ------------------------------------------------------------------------- */

#define MOCK_EPOCH UINT64_C(3)
#define MOCK_MAX_CTX 3
#define MOCK_MAX_PINS 16
#define MOCK_MAX_BINDS 32

struct mock_ctx {
   bool active;
   uint64_t token;
   uint64_t engines;
   struct sexos_nvk_v3_ring ring;
   struct sexos_nvk_v3_status status;
   uint32_t head;
   uint64_t sealed_point;
   unsigned wait_again_budget;
   unsigned exec_count;
   unsigned bind_count;
   unsigned unbind_count;
   unsigned wait_count;
   unsigned seal_count;
};

struct mock_pin {
   bool active;
   uint64_t object;
   uint64_t addr;
   uint64_t pages;
};

struct mock_bind {
   bool active;
   uint64_t va;
   uint64_t object;
   uint64_t offset;
   uint64_t bytes;
   uint32_t kind;
};

struct mock_v3_server {
   bool session_open;
   uint64_t next_ctx_id;
   uint64_t next_object;
   uint64_t timestamp_ns;
   struct mock_ctx ctx[MOCK_MAX_CTX];
   struct mock_pin pins[MOCK_MAX_PINS];
   struct mock_bind binds[MOCK_MAX_BINDS];
   unsigned info_calls;
   unsigned open_calls;
   unsigned close_calls;
   unsigned ctx_create_calls;
   unsigned ctx_destroy_calls;
   unsigned kick_calls;
   unsigned wait_calls;
   unsigned pin_calls;
   unsigned unpin_calls;
   unsigned timestamp_calls;
   size_t live_alloc_pages;
};

/* Exact GA104 x17 words from servers/sexgpu-nv/src/nvk_device_info.rs tests */
static const uint64_t mock_ga104_info[SEXOS_NVK_INFO_FIELD_COUNT] = {
   UINT64_C(0xd200000000000003), /* 0: epoch = 3 */
   UINT64_C(0xd201017424dd10de), /* 1: vendor=10de dev=24dd chipset=174 */
   UINT64_C(0xd20201a100010000), /* 2: seg=0 bus=1 dev=0 fn=0 rev=a1 DIS */
   UINT64_C(0xd20300000000003f), /* 3: COPY|2D|3D|M2MF|COMPUTE|BIND */
   UINT64_C(0xd204c797902dc7b5), /* 4: copy=c7b5 2d=902d 3d=c797 */
   UINT64_C(0xd2050000c7c0a140), /* 5: m2mf=a140 compute=c7c0 */
   UINT64_C(0xd206300200140656), /* 6: sm=86 gpc=6 tpc=20 sm/tpc=2 warps=48 */
   UINT64_C(0xd207000000200000), /* 7: vram = 8 GiB */
   UINT64_C(0xd208000000000000), /* 8: gart = 0 (MemPin) */
   UINT64_C(0xd209000000000000), /* 9: bar = 0 */
   UINT64_C(0xd20a000003ee0000), /* 10: va span = usable_end - usable_start */
   UINT64_C(0xd20b000000001000), /* 11: bind_align = 4096 */
   UINT64_C(0xd20c000000000001), /* 12: sync = TIMELINE */
   UINT64_C(0xd20d000000120000), /* 13: va_usable_start = 0x1_2000_0000 */
   UINT64_C(0xd20e000004000000), /* 14: va_usable_end   = 1 << 38 */
   UINT64_C(0xd20f000004000000), /* 15: va_replay_start = 1 << 38 */
   UINT64_C(0xd210000008000000), /* 16: va_replay_end   = 1 << 39 */
};

static int
mock_ctx_slot(uint64_t engines)
{
   if (engines == SEXOS_NVK_V3_ENGINE_COMPUTE ||
       engines == (SEXOS_NVK_V3_ENGINE_COPY | SEXOS_NVK_V3_ENGINE_3D |
                   SEXOS_NVK_V3_ENGINE_COMPUTE))
      return 0;
   if (engines == SEXOS_NVK_V3_ENGINE_COPY)
      return 1;
   if (engines == SEXOS_NVK_V3_ENGINE_BIND)
      return 2;
   return -1;
}

static struct mock_ctx *
mock_find_ctx(struct mock_v3_server *s, uint64_t token)
{
   for (int i = 0; i < MOCK_MAX_CTX; i++) {
      if (s->ctx[i].active && s->ctx[i].token == token)
         return &s->ctx[i];
   }
   return NULL;
}

static struct mock_pin *
mock_find_pin(struct mock_v3_server *s, uint64_t object)
{
   for (int i = 0; i < MOCK_MAX_PINS; i++) {
      if (s->pins[i].active && s->pins[i].object == object)
         return &s->pins[i];
   }
   return NULL;
}

static bool
mock_record_bind(struct mock_v3_server *s, uint64_t va, uint64_t object,
                 uint64_t offset, uint64_t bytes, uint32_t kind)
{
   struct mock_pin *p = mock_find_pin(s, object);
   if (!p || offset + bytes > p->pages * 4096)
      return false;
   for (int i = 0; i < MOCK_MAX_BINDS; i++) {
      if (!s->binds[i].active) {
         s->binds[i] = (struct mock_bind){
            .active = true, .va = va, .object = object,
            .offset = offset, .bytes = bytes, .kind = kind,
         };
         return true;
      }
   }
   return false;
}

static bool
mock_record_unbind(struct mock_v3_server *s, uint64_t va, uint64_t bytes)
{
   for (int i = 0; i < MOCK_MAX_BINDS; i++) {
      if (s->binds[i].active && s->binds[i].va == va &&
          s->binds[i].bytes == bytes) {
         s->binds[i].active = false;
         return true;
      }
   }
   return false;
}

static void
mock_drain_ctx(struct mock_v3_server *s, struct mock_ctx *c)
{
   uint32_t tail = __atomic_load_n(&c->ring.tail, __ATOMIC_ACQUIRE);
   while (c->head != tail) {
      struct sexos_nvk_v3_record rec =
         c->ring.records[c->head % SEXOS_NVK_RING_RECORDS];
      c->head++;
      switch (rec.op) {
      case SEXOS_NVK_RING_OP_EXEC:
         assert(c->engines != SEXOS_NVK_V3_ENGINE_BIND);
         assert(rec.w[1] > 0 && (rec.w[1] & 3) == 0);
         c->exec_count++;
         break;
      case SEXOS_NVK_RING_OP_BIND:
         assert(c->engines == SEXOS_NVK_V3_ENGINE_BIND);
         assert(mock_record_bind(s, rec.w[0], rec.w[1], rec.w[2], rec.w[3],
                                 rec.flags));
         c->bind_count++;
         break;
      case SEXOS_NVK_RING_OP_UNBIND:
         assert(c->engines == SEXOS_NVK_V3_ENGINE_BIND);
         assert(mock_record_unbind(s, rec.w[0], rec.w[3]));
         c->unbind_count++;
         break;
      case SEXOS_NVK_RING_OP_WAIT: {
         struct mock_ctx *other = mock_find_ctx(s, rec.w[0]);
         assert(other != NULL && rec.w[1] > 0);
         c->wait_count++;
         break;
      }
      case SEXOS_NVK_RING_OP_SEAL:
         assert(rec.w[0] > c->sealed_point);
         c->sealed_point = rec.w[0];
         c->seal_count++;
         if (c->engines == SEXOS_NVK_V3_ENGINE_BIND) {
            /* Bind contexts complete immediately on seal (nvk_v3_fixture.rs). */
            __atomic_store_n(&c->status.completed, c->sealed_point,
                             __ATOMIC_RELEASE);
         }
         break;
      default:
         __atomic_store_n(&c->status.lost, SEXOS_NVK_RING_LOST_RECORD,
                          __ATOMIC_RELEASE);
         break;
      }
   }
   __atomic_store_n(&c->status.head, c->head, __ATOMIC_RELEASE);
   __atomic_store_n(&c->status.awake, 0, __ATOMIC_RELEASE);
}

static uint64_t
mock_call(void *ctx, uint64_t opcode, uint64_t arg0, uint64_t arg1,
          uint64_t arg2)
{
   struct mock_v3_server *s = ctx;

   if (opcode == SEXOS_NVK_INFO_OPCODE) {
      s->info_calls++;
      if (arg0 != SEXOS_NVK_INFO_VERSION || arg1 >= SEXOS_NVK_INFO_FIELD_COUNT)
         return 0;
      if (arg1 != 0 && arg2 != MOCK_EPOCH)
         return 0;
      if (arg1 == 0 && arg2 != 0 && arg2 != MOCK_EPOCH)
         return 0;
      return mock_ga104_info[arg1];
   }

   if (opcode != SEXOS_NVK_V3_OP || (arg0 >> 32) != SEXOS_NVK_V3_VERSION)
      return SEXOS_NVK_V3_ERR_UNSUPPORTED;

   uint32_t method = (uint32_t)arg0;
   switch (method) {
   case SEXOS_NVK_V3_OPEN:
      s->open_calls++;
      if (arg1 != 0 || arg2 != 0)
         return SEXOS_NVK_V3_ERR_INVALID;
      s->session_open = true;
      return MOCK_EPOCH;

   case SEXOS_NVK_V3_CLOSE:
      s->close_calls++;
      if (!s->session_open || arg1 != MOCK_EPOCH || arg2 != 0)
         return SEXOS_NVK_V3_ERR_STALE;
      s->session_open = false;
      return 0;

   case SEXOS_NVK_V3_CTX_CREATE: {
      s->ctx_create_calls++;
      if (!s->session_open || arg1 != MOCK_EPOCH)
         return SEXOS_NVK_V3_ERR_STALE;
      int slot = mock_ctx_slot(arg2);
      if (slot < 0)
         return SEXOS_NVK_V3_ERR_UNSUPPORTED;
      if (s->ctx[slot].active)
         return SEXOS_NVK_V3_ERR_BUSY;
      struct mock_ctx *c = &s->ctx[slot];
      memset(c, 0, sizeof(*c));
      uint64_t id = ++s->next_ctx_id;
      c->active = true;
      c->engines = arg2;
      c->token = (MOCK_EPOCH << 32) | (id << 4) | (uint64_t)(slot + 1);
      c->wait_again_budget = (arg2 == SEXOS_NVK_V3_ENGINE_BIND) ? 0 : 1;
      c->status.magic = SEXOS_NVK_RING_MAGIC;
      c->status.version = SEXOS_NVK_RING_VERSION;
      c->status.epoch = MOCK_EPOCH;
      c->status.context = c->token;
      c->status.release_va = (arg2 == SEXOS_NVK_V3_ENGINE_BIND)
                                ? 0
                                : UINT64_C(0x00600000);
      return c->token;
   }

   case SEXOS_NVK_V3_CTX_PAGE: {
      struct mock_ctx *c = mock_find_ctx(s, arg1);
      if (!c)
         return SEXOS_NVK_V3_ERR_STALE;
      if (arg2 == SEXOS_NVK_V3_PAGE_RING)
         return (uint64_t)(uintptr_t)&c->ring;
      if (arg2 == SEXOS_NVK_V3_PAGE_STATUS)
         return (uint64_t)(uintptr_t)&c->status;
      return SEXOS_NVK_V3_ERR_INVALID;
   }

   case SEXOS_NVK_V3_CTX_DESTROY: {
      s->ctx_destroy_calls++;
      struct mock_ctx *c = mock_find_ctx(s, arg1);
      if (!c)
         return SEXOS_NVK_V3_ERR_STALE;
      c->active = false;
      return 0;
   }

   case SEXOS_NVK_V3_KICK: {
      s->kick_calls++;
      struct mock_ctx *c = mock_find_ctx(s, arg1);
      if (!c)
         return SEXOS_NVK_V3_ERR_STALE;
      mock_drain_ctx(s, c);
      return 0;
   }

   case SEXOS_NVK_V3_WAIT_POINT: {
      s->wait_calls++;
      struct mock_ctx *c = mock_find_ctx(s, arg1);
      if (!c || arg2 == 0)
         return SEXOS_NVK_V3_ERR_STALE;
      mock_drain_ctx(s, c);
      if (c->wait_again_budget > 0) {
         c->wait_again_budget--;
         return SEXOS_NVK_V3_WAIT_AGAIN;
      }
      if (c->sealed_point >= arg2) {
         __atomic_store_n(&c->status.completed, c->sealed_point,
                          __ATOMIC_RELEASE);
         return SEXOS_NVK_V3_WAIT_DONE;
      }
      return SEXOS_NVK_V3_ERR_LOST;
   }

   case SEXOS_NVK_V3_MEM_PIN: {
      s->pin_calls++;
      if (!s->session_open || arg1 != MOCK_EPOCH)
         return SEXOS_NVK_V3_ERR_STALE;
      uint64_t pages = arg2 & ((UINT64_C(1) << SEXOS_NVK_V3_PIN_PAGES_BITS) - 1);
      uint64_t addr = (arg2 >> SEXOS_NVK_V3_PIN_PAGES_BITS) << 12;
      if (pages == 0 || pages > SEXOS_NVK_V3_PIN_MAX_PAGES || addr == 0)
         return SEXOS_NVK_V3_ERR_INVALID;
      for (int i = 0; i < MOCK_MAX_PINS; i++) {
         if (!s->pins[i].active) {
            uint64_t obj = ++s->next_object;
            s->pins[i] = (struct mock_pin){
               .active = true, .object = obj, .addr = addr, .pages = pages,
            };
            return obj;
         }
      }
      return SEXOS_NVK_V3_ERR_BUSY;
   }

   case SEXOS_NVK_V3_MEM_UNPIN: {
      s->unpin_calls++;
      if (!s->session_open || arg1 != MOCK_EPOCH)
         return SEXOS_NVK_V3_ERR_STALE;
      struct mock_pin *p = mock_find_pin(s, arg2);
      if (!p)
         return SEXOS_NVK_V3_ERR_INVALID;
      p->active = false;
      return 0;
   }

   case SEXOS_NVK_V3_TIMESTAMP:
      s->timestamp_calls++;
      if (!s->session_open || arg1 != MOCK_EPOCH)
         return SEXOS_NVK_V3_ERR_STALE;
      s->timestamp_ns += 1000000;
      return s->timestamp_ns;

   default:
      return SEXOS_NVK_V3_ERR_UNSUPPORTED;
   }
}

static int
mock_alloc_pages(void *ctx, size_t pages, void **addr_out)
{
   struct mock_v3_server *s = ctx;
   void *p = NULL;
   if (posix_memalign(&p, 4096, pages * 4096) != 0 || !p)
      return 0;
   memset(p, 0, pages * 4096);
   s->live_alloc_pages += pages;
   *addr_out = p;
   return 1;
}

static void
mock_free_pages(void *ctx, void *addr, size_t pages)
{
   struct mock_v3_server *s = ctx;
   assert(s->live_alloc_pages >= pages);
   s->live_alloc_pages -= pages;
   free(addr);
}

/* -------------------------------------------------------------------------
 * Full Milestone N1 lifecycle test
 * ------------------------------------------------------------------------- */

int
main(void)
{
   struct mock_v3_server srv = {0};
   struct nvk_sexos_v3_transport transport = {
      .call = mock_call,
      .alloc_pages = mock_alloc_pages,
      .free_pages = mock_free_pages,
      .ctx = &srv,
   };

   /* Without transport bound, discovery must fail cleanly. */
   struct nvkmd_sexos_candidate cand;
   nvk_sexos_set_v3_transport(NULL);
   assert(nvkmd_sexos_query_candidate_v2(&cand) == VK_ERROR_INITIALIZATION_FAILED);

   /* Bind mock v3 transport and query all 17 device_info_v2 selectors. */
   nvk_sexos_set_v3_transport(&transport);
   assert(nvkmd_sexos_query_candidate_v2(&cand) == VK_SUCCESS);
   assert(srv.info_calls == SEXOS_NVK_INFO_FIELD_COUNT + 1);
   assert(cand.missing == 0);
   assert(cand.epoch == MOCK_EPOCH);
   assert(cand.info.type == NV_DEVICE_TYPE_DIS);
   assert(cand.info.device_id == 0x24dd && cand.info.chipset == 0x174);
   assert(strcmp(cand.info.chipset_name, "GA104") == 0);
   assert(cand.info.pci.domain == 0 && cand.info.pci.bus == 1 &&
          cand.info.pci.dev == 0 && cand.info.pci.func == 0 &&
          cand.info.pci.revision_id == 0xa1);
   assert(cand.info.cls_copy == 0xc7b5 && cand.info.cls_eng2d == 0x902d &&
          cand.info.cls_eng3d == 0xc797 && cand.info.cls_m2mf == 0xa140 &&
          cand.info.cls_compute == 0xc7c0);
   assert(cand.info.sm == 86 && cand.info.gpc_count == 6 &&
          cand.info.tpc_count == 20 && cand.info.mp_per_tpc == 2 &&
          cand.info.max_warps_per_mp == 48);
   assert(cand.info.vram_size_B == (UINT64_C(8) << 30));
   assert(cand.info.bar_size_B == 0);
   assert(cand.bind_align_B == 4096);
   assert(cand.va_usable_start == UINT64_C(0x120000000));
   assert(cand.va_usable_end == (UINT64_C(1) << 38));
   assert(cand.va_replay_start == (UINT64_C(1) << 38));
   assert(cand.va_replay_end == (UINT64_C(1) << 39));

   /* 1. Create physical device */
   struct nvkmd_pdev *pdev = NULL;
   assert(nvkmd_sexos_try_create_pdev(NULL, &pdev) == VK_SUCCESS);
   assert(pdev != NULL && pdev->ops == &nvkmd_sexos_pdev_ops);
   assert(pdev->bind_align_B == 4096);
   assert(pdev->sync_types != NULL && pdev->sync_types[0] == &vk_sync_sexos_type &&
          pdev->sync_types[1] == NULL);

   /* 2. Create logical device (v3 Open) */
   struct nvkmd_dev *dev = NULL;
   assert(nvkmd_pdev_create_dev(pdev, NULL, &dev) == VK_SUCCESS);
   assert(dev != NULL && dev->ops == &nvkmd_sexos_dev_ops);
   assert(srv.session_open && srv.open_calls == 1);
   assert(dev->va_start == UINT64_C(0x120000000));
   assert(dev->va_end == (UINT64_C(1) << 38));

   uint64_t ts1 = nvkmd_dev_get_gpu_timestamp(dev);
   uint64_t ts2 = nvkmd_dev_get_gpu_timestamp(dev);
   assert(ts1 > 0 && ts2 > ts1 && srv.timestamp_calls == 2);

   /* 3. Allocate, map, and bind the 6 eager BOs from DEVICE_ADMISSION.md */
   const struct {
      uint64_t size_B;
      enum nvkmd_mem_flags flags;
      bool map_write;
   } eager_bos[6] = {
      { 4096,   NVKMD_MEM_LOCAL | NVKMD_MEM_CAN_MAP, true  }, /* Zero page */
      { 32768,  NVKMD_MEM_LOCAL | NVKMD_MEM_CAN_MAP, true  }, /* Image desc table */
      { 131072, NVKMD_MEM_LOCAL | NVKMD_MEM_CAN_MAP, true  }, /* Sampler desc table */
      { 4096,   NVKMD_MEM_LOCAL,                     false }, /* Queue draw CB0 */
      { 65536,  NVKMD_MEM_GART  | NVKMD_MEM_CAN_MAP, true  }, /* Upload BO */
      { 16384,  NVKMD_MEM_GART  | NVKMD_MEM_CAN_MAP, true  }, /* Initial ctx-state push */
   };
   struct nvkmd_mem *mems[6] = {0};
   struct nvkmd_va *vas[6] = {0};

   for (int i = 0; i < 6; i++) {
      assert(nvkmd_dev_alloc_mem(dev, NULL, eager_bos[i].size_B, 4096,
                                 eager_bos[i].flags, &mems[i]) == VK_SUCCESS);
      assert(mems[i] != NULL && mems[i]->size_B == eager_bos[i].size_B);
      assert(mems[i]->ops->log_handle(mems[i]) != 0);
      if (eager_bos[i].map_write) {
         void *ptr = NULL;
         assert(mems[i]->ops->map(mems[i], NULL, NVKMD_MEM_MAP_WR, NULL, &ptr) == VK_SUCCESS);
         assert(ptr != NULL);
         ((uint32_t *)ptr)[0] = 0x20010000u + (uint32_t)i;
         mems[i]->ops->unmap(mems[i], NVKMD_MEM_MAP_WR, ptr);
      }
      assert(nvkmd_dev_alloc_va(dev, NULL, 0, 0, eager_bos[i].size_B, 4096,
                                0, &vas[i]) == VK_SUCCESS);
      assert(vas[i] != NULL && vas[i]->addr >= dev->va_start &&
             vas[i]->addr + vas[i]->size_B <= dev->va_end);
      assert(vas[i]->ops->bind_mem(vas[i], NULL, 0, mems[i], 0,
                                   eager_bos[i].size_B) == VK_SUCCESS);
   }
   assert(srv.pin_calls == 6);
   assert(srv.live_alloc_pages == (4096 + 32768 + 131072 + 4096 + 65536 + 16384) / 4096);

   /* Also verify alloc_tiled_mem and capture/replay VA range */
   struct nvkmd_mem *tiled_mem = NULL;
   struct nvkmd_va *replay_va = NULL;
   assert(nvkmd_dev_alloc_tiled_mem(dev, NULL, 4096, 4096, 0x06, 0,
                                    NVKMD_MEM_LOCAL, &tiled_mem) == VK_SUCCESS);
   assert(nvkmd_dev_alloc_va(dev, NULL, NVKMD_VA_REPLAY, 0x06, 4096, 4096,
                             0, &replay_va) == VK_SUCCESS);
   assert(replay_va->addr >= cand.va_replay_start &&
          replay_va->addr + 4096 <= cand.va_replay_end);
   assert(replay_va->ops->bind_mem(replay_va, NULL, 0, tiled_mem, 0, 4096) == VK_SUCCESS);
   assert(replay_va->ops->unbind(replay_va, NULL, 0, 4096) == VK_SUCCESS);
   replay_va->ops->free(replay_va);
   tiled_mem->ops->free(tiled_mem);

   /* 4. Create the 3 simultaneous logical contexts: COPY, COPY|3D|COMPUTE, BIND */
   struct nvkmd_ctx *copy_ctx = NULL;
   struct nvkmd_ctx *main_ctx = NULL;
   struct nvkmd_ctx *bind_ctx = NULL;
   assert(nvkmd_dev_create_ctx(dev, NULL, NVKMD_ENGINE_COPY, &copy_ctx) == VK_SUCCESS);
   assert(nvkmd_dev_create_ctx(dev, NULL,
                               NVKMD_ENGINE_COPY | NVKMD_ENGINE_3D | NVKMD_ENGINE_COMPUTE,
                               &main_ctx) == VK_SUCCESS);
   assert(nvkmd_dev_create_ctx(dev, NULL, NVKMD_ENGINE_BIND, &bind_ctx) == VK_SUCCESS);
   assert(srv.ctx_create_calls == 3); /* Shared BIND slot created only once! */

   /* 5. Exercise timeline sync + cross-context exec/wait/signal + sync */
   struct vk_sync *upload_sync = calloc(1, vk_sync_sexos_type.size);
   assert(upload_sync != NULL);
   upload_sync->type = &vk_sync_sexos_type;
   upload_sync->flags = VK_SYNC_IS_TIMELINE;
   assert(vk_sync_sexos_type.init(NULL, upload_sync, 0) == VK_SUCCESS);

   uint64_t val = 99;
   assert(vk_sync_sexos_type.get_value(NULL, upload_sync, &val) == VK_SUCCESS);
   assert(val == 0);

   /* Upload queue CB0 fill (56 B push in upload BO) + timeline signal(1) */
   struct nvkmd_ctx_exec copy_exec = { .addr = vas[4]->addr, .size_B = 56, .no_prefetch = false };
   struct vk_sync_signal sig1 = { .sync = upload_sync, .signal_value = 1 };
   assert(copy_ctx->ops->exec(copy_ctx, NULL, 1, &copy_exec) == VK_SUCCESS);
   assert(copy_ctx->ops->signal(copy_ctx, NULL, 1, &sig1) == VK_SUCCESS);

   /* Main context waits on upload_sync(1), submits initial state push, and syncs */
   struct vk_sync_wait wait1 = { .sync = upload_sync, .wait_value = 1 };
   struct nvkmd_ctx_exec init_exec = { .addr = vas[5]->addr, .size_B = 256, .no_prefetch = true };
   assert(main_ctx->ops->wait(main_ctx, NULL, 1, &wait1) == VK_SUCCESS);
   assert(main_ctx->ops->exec(main_ctx, NULL, 1, &init_exec) == VK_SUCCESS);
   assert(main_ctx->ops->sync(main_ctx, NULL) == VK_SUCCESS);

   /* CPU wait on upload_sync(1) via vk_sync_sexos_type.wait_many */
   assert(vk_sync_sexos_type.wait_many(NULL, 1, &wait1, VK_SYNC_WAIT_COMPLETE,
                                       UINT64_MAX) == VK_SUCCESS);
   assert(vk_sync_sexos_type.get_value(NULL, upload_sync, &val) == VK_SUCCESS);
   assert(val == 1);
   assert(vk_sync_sexos_type.signal(NULL, upload_sync, 2) == VK_SUCCESS);
   assert(vk_sync_sexos_type.get_value(NULL, upload_sync, &val) == VK_SUCCESS);
   assert(val == 2);

   /* Sparse BIND context batch: unbind + rebind initial push BO, then sync */
   struct nvkmd_ctx_bind rebind[2] = {
      { .op = NVKMD_BIND_OP_UNBIND, .va = vas[5], .va_offset_B = 0, .range_B = 16384 },
      { .op = NVKMD_BIND_OP_BIND, .va = vas[5], .va_offset_B = 0,
        .mem = mems[5], .mem_offset_B = 0, .range_B = 16384 },
   };
   assert(bind_ctx->ops->bind(bind_ctx, NULL, 2, rebind) == VK_SUCCESS);
   assert(bind_ctx->ops->sync(bind_ctx, NULL) == VK_SUCCESS);

   assert(srv.ctx[1].exec_count == 1 && srv.ctx[1].seal_count == 1);
   assert(srv.ctx[0].wait_count == 1 && srv.ctx[0].exec_count == 1 && srv.ctx[0].seal_count == 1);
   assert(srv.ctx[2].bind_count == 8 && srv.ctx[2].unbind_count == 2);

   /* 6. Clean teardown */
   vk_sync_sexos_type.finish(NULL, upload_sync);
   free(upload_sync);

   for (int i = 0; i < 6; i++) {
      assert(vas[i]->ops->unbind(vas[i], NULL, 0, eager_bos[i].size_B) == VK_SUCCESS);
      vas[i]->ops->free(vas[i]);
      mems[i]->ops->free(mems[i]);
   }

   nvkmd_ctx_destroy(copy_ctx);
   nvkmd_ctx_destroy(main_ctx);
   nvkmd_ctx_destroy(bind_ctx);
   nvkmd_dev_destroy(dev);
   nvkmd_pdev_destroy(pdev);
   nvk_sexos_set_v3_transport(NULL);

   assert(!srv.session_open && srv.close_calls == 1);
   assert(srv.ctx_destroy_calls == 3);
   assert(srv.unpin_calls == srv.pin_calls);
   assert(srv.live_alloc_pages == 0);
   for (int i = 0; i < MOCK_MAX_CTX; i++)
      assert(!srv.ctx[i].active);
   for (int i = 0; i < MOCK_MAX_PINS; i++)
      assert(!srv.pins[i].active);
   for (int i = 0; i < MOCK_MAX_BINDS; i++)
      assert(!srv.binds[i].active);

   puts("nvkmd N1 lifecycle: ok");
   return 0;
}
