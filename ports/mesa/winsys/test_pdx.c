// SPDX-License-Identifier: MIT
/* The GPU service client against a model of the service behind the platform
 * calls: wire words, device facts, page handover, consent before pin. */
#include "sexos_nvk_pdx.h"
#include "sexos_nvk_late.h"
#include "sexos_nvk_platform.h"
#include "sexos_nvk_wire.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define EPOCH UINT64_C(7)

/* The x17's real device facts (see ports/mesa-nvk/test_device_info_v2.c), with
 * the bind engine on as it will be when the service has its bind context. */
static uint64_t facts_words[21] = {
   UINT64_C(0xd200000000000007), UINT64_C(0xd201017424dd10de),
   UINT64_C(0xd20201a100010000), UINT64_C(0xd20300000000003f),
   UINT64_C(0xd204c797902dc7b5), UINT64_C(0xd2050000c7c0a140),
   UINT64_C(0xd206300200140656), UINT64_C(0xd207000000200000),
   UINT64_C(0xd208000000000000), UINT64_C(0xd209000000000000),
   UINT64_C(0xd20a000003ee0000), UINT64_C(0xd20b000000001000),
   UINT64_C(0xd20c000000000001),
   UINT64_C(0xd20d000000120000), UINT64_C(0xd20e000004000000),
   UINT64_C(0xd20f000004000000), UINT64_C(0xd210000008000000),
};

struct model_ctx {
   bool live;
   struct sexos_nvk3_ring *ring;
   struct sexos_nvk3_status *status;
   uint64_t token;
};

static struct {
   bool open, route, asleep;
   struct model_ctx ctx[4];
   uint64_t offer_va, offer_bytes;
   uint64_t pins[8][2];
   unsigned calls, kicks;
   unsigned posts;
   bool inbox_full, slow; /* slow: a quiet kick is taken later */
   bool pin_busy;
} m = { .route = true };

static struct model_ctx *
model_ctx(uint64_t token)
{
   for (unsigned i = 0; i < 4; i++)
      if (m.ctx[i].live && m.ctx[i].token == token)
         return &m.ctx[i];
   return NULL;
}

static void
model_drain(struct model_ctx *c)
{
   uint32_t tail = c->ring->tail;
   while (c->status->head != tail) {
      struct sexos_nvk3_record r = c->ring->records[c->status->head % SEXOS_NVK3_RECORDS];
      c->status->head++;
      if (r.op == SEXOS_NVK3_SEAL)
         c->status->completed = r.w[0];
   }
}

static uint64_t
model_v3(uint32_t method, uint64_t a, uint64_t b)
{
   switch (method) {
   case SEXOS_NVK3_OPEN:
      if (a || b) return SEXOS_NVK3_INVALID;
      if (m.asleep) return SEXOS_NVK3_BUSY;
      m.open = true;
      return EPOCH;
   case SEXOS_NVK3_CLOSE:
      if (a != EPOCH) return SEXOS_NVK3_STALE;
      m.open = false;
      return 0;
   case SEXOS_NVK3_CTX_CREATE: {
      if (a != EPOCH) return SEXOS_NVK3_STALE;
      if (!b || b & ~SEXOS_NVK3_ENGINES) return SEXOS_NVK3_INVALID;
      for (unsigned i = 0; i < 4; i++) {
         if (m.ctx[i].live) continue;
         struct model_ctx *c = &m.ctx[i];
         c->ring = aligned_alloc(4096, 4096);
         c->status = aligned_alloc(4096, 4096);
         memset(c->ring, 0, 4096);
         memset(c->status, 0, 4096);
         c->token = EPOCH << 32 | (uint64_t)(i + 1) << 20;
         *c->status = (struct sexos_nvk3_status){
            .magic = SEXOS_NVK3_MAGIC, .version = SEXOS_NVK3_VERSION, .epoch = EPOCH,
            .context = 100 + i, .release_va = 0x10000 + i * 4096 };
         c->live = true;
         return c->token;
      }
      return SEXOS_NVK3_BUSY;
   }
   case SEXOS_NVK3_CTX_PAGE: {
      struct model_ctx *c = model_ctx(a);
      if (!c) return SEXOS_NVK3_STALE;
      return b == SEXOS_NVK3_PAGE_RING ? (uintptr_t)c->ring : (uintptr_t)c->status;
   }
   case SEXOS_NVK3_CTX_DESTROY: {
      struct model_ctx *c = model_ctx(a);
      if (!c) return SEXOS_NVK3_STALE;
      free(c->ring);
      free(c->status);
      *c = (struct model_ctx){0};
      return 0;
   }
   case SEXOS_NVK3_KICK_QUIET:
   case SEXOS_NVK3_KICK: {
      struct model_ctx *c = model_ctx(a);
      if (!c) return SEXOS_NVK3_STALE;
      m.kicks++;
      model_drain(c);
      return 0;
   }
   case SEXOS_NVK3_WAIT_POINT: {
      struct model_ctx *c = model_ctx(a);
      if (!c) return SEXOS_NVK3_STALE;
      model_drain(c);
      return c->status->completed >= b ? SEXOS_NVK3_WAIT_DONE : SEXOS_NVK3_WAIT_AGAIN;
   }
   case SEXOS_NVK3_MEM_PIN: {
      uint64_t va = (b >> 16) << 12, bytes = (b & 0xffff) * 4096;
      if (a != EPOCH) return SEXOS_NVK3_STALE;
      if (m.pin_busy) return SEXOS_NVK3_BUSY;
      /* The kernel's rule: the loan starts where the offer starts and fits. */
      if (va != m.offer_va || !bytes || bytes > m.offer_bytes) return SEXOS_NVK3_DENIED;
      m.offer_va += bytes;
      m.offer_bytes -= bytes;
      for (unsigned i = 0; i < 8; i++) {
         if (!m.pins[i][1]) {
            m.pins[i][0] = va;
            m.pins[i][1] = bytes;
            return i + 1;
         }
      }
      return SEXOS_NVK3_BUSY;
   }
   case SEXOS_NVK3_MEM_UNPIN:
      if (a != EPOCH) return SEXOS_NVK3_STALE;
      if (!b || b > 8 || !m.pins[b - 1][1]) return SEXOS_NVK3_INVALID;
      m.pins[b - 1][1] = 0;
      return 0;
   case SEXOS_NVK3_TIMESTAMP:
      return a == EPOCH ? 123456789 : SEXOS_NVK3_STALE;
   default:
      return SEXOS_NVK3_UNSUPPORTED;
   }
}

enum sexos_nvk_platform_result
sexos_nvk_platform_call(uint64_t opcode, uint64_t a0, uint64_t a1, uint64_t a2,
                        uint64_t timeout_ms, uint64_t *reply)
{
   assert(timeout_ms);
   if (!m.route)
      return SEXOS_NVK_PLATFORM_NO_ROUTE;
   m.calls++;
   if (opcode == UINT64_C(0x4e564402)) { /* device facts: version, selector, epoch */
      assert(a0 == 2);
      *reply = a1 < 21 && (a1 == 0 ? a2 == 0 || a2 == EPOCH : a2 == EPOCH) ? facts_words[a1] : 0;
      return SEXOS_NVK_PLATFORM_OK;
   }
   assert(opcode == SEXOS_NVK3_CALL_OP && a0 >> 32 == SEXOS_NVK3_CALL_VERSION);
   *reply = model_v3((uint32_t)a0, a1, a2);
   return SEXOS_NVK_PLATFORM_OK;
}

bool
sexos_nvk_platform_post(uint64_t opcode, uint64_t a0, uint64_t a1, uint64_t a2)
{
   assert(opcode == SEXOS_NVK3_CALL_OP && (uint32_t)a0 == SEXOS_NVK3_KICK_QUIET && !a2);
   if (m.inbox_full)
      return false;
   m.posts++;
   if (!m.slow)
      model_v3((uint32_t)a0, a1, a2);
   return true;
}

uint64_t
sexos_nvk_platform_offer(void *pages, uint64_t bytes)
{
   m.offer_va = bytes ? (uintptr_t)pages : 0;
   m.offer_bytes = bytes;
   return 0;
}

/* Yields let the model's clock run and, when asked, its GPU finish. */
static uint64_t now_ms;
static unsigned finish_after;
static struct sexos_nvk3_status *finishing;
void
sexos_nvk_platform_yield(void)
{
   now_ms++;
   if (finish_after && --finish_after == 0)
      finishing->completed++;
}
const void *sexos_nvk_platform_late_page(void) { return NULL; }
uint64_t sexos_nvk_platform_now_ms(void) { return now_ms; }

int
main(void)
{
   const struct sexos_nvk_service *s = sexos_nvk_pdx_service();
   struct sexos_nvk_device_facts f;

   /* No route, or a sleeping GPU: no device, not an error. */
   m.route = false;
   assert(s->open(s->user, &f) == SEXOS_NVK_BUSY);
   m.route = true;
   m.asleep = true;
   assert(s->open(s->user, &f) == SEXOS_NVK_BUSY);
   m.asleep = false;

   /* A service without its bind context yet is not a usable device. */
   facts_words[3] = UINT64_C(0xd20300000000001f);
   assert(s->open(s->user, &f) == SEXOS_NVK_INVALID && !m.open);
   facts_words[3] = UINT64_C(0xd20300000000003f);

   assert(s->open(s->user, &f) == SEXOS_NVK_OK && m.open);
   assert(f.epoch == EPOCH && f.device_id == 0x24dd && f.chipset == 0x174);
   assert(f.pci_bus == 1 && f.pci_revision == 0xa1 && f.sm == 86);
   assert(f.gpc_count == 6 && f.tpc_count == 20 && f.mp_per_tpc == 2 && f.max_warps_per_mp == 48);
   assert(!f.has_zcull); /* a service that does not say */
   /* The words the service's own test expects (nvk_device_info.rs). */
   s->close(s->user);
   facts_words[17] = UINT64_C(0xd211001000200140);
   facts_words[18] = UINT64_C(0xd212003000001400);
   facts_words[19] = UINT64_C(0xd21300c000600040);
   facts_words[20] = UINT64_C(0xd214000000400140);
   assert(s->open(s->user, &f) == SEXOS_NVK_OK && f.has_zcull);
   assert(f.zcull.width_align == 0x140 && f.zcull.height_align == 0x20 && f.zcull.subregion_count == 16);
   assert(f.zcull.pixel_squares_by_aliquots == 0x1400 && f.zcull.aliquot_total == 0x3000);
   assert(f.zcull.region_byte_multiplier == 0x40 && f.zcull.region_header_size == 0x60 &&
          f.zcull.subregion_header_size == 0xc0);
   assert(f.zcull.subregion_width_align == 0x140 && f.zcull.subregion_height_align == 0x40);
   assert(f.cls_copy == 0xc7b5 && f.cls_eng2d == 0x902d && f.cls_eng3d == 0xc797);
   assert(f.cls_m2mf == 0xa140 && f.cls_compute == 0xc7c0);
   assert(f.vram_bytes == UINT64_C(8) << 30 && f.bar_bytes == 0);
   assert(f.va_start == UINT64_C(0x120000000) && f.va_end == UINT64_C(1) << 38);
   assert(f.replay_start == UINT64_C(1) << 38 && f.replay_end == UINT64_C(1) << 39);
   assert(!strcmp(f.device_name, "NVIDIA GeForce RTX 3070 Laptop GPU"));
   /* A second Vulkan instance of the program shares the session. */
   struct sexos_nvk_device_facts f2;
   assert(s->open(s->user, &f2) == SEXOS_NVK_OK && f2.epoch == EPOCH && f2.device_id == 0x24dd);
   s->close(s->user);
   assert(m.open); /* the first holder still has it */

   /* Two contexts; the ring writer runs on the lent pages. */
   struct sexos_nvk3_ring *ring[2];
   const struct sexos_nvk3_status *status[2];
   assert(s->ctx_create(s->user, SEXOS_NVK3_ENGINES_QUEUE, &ring[0], &status[0]) == SEXOS_NVK_OK);
   assert(s->ctx_create(s->user, SEXOS_NVK3_ENGINE_BIND, &ring[1], &status[1]) == SEXOS_NVK_OK);
   assert(status[0]->context == 100 && status[1]->context == 101 && ring[0] != ring[1]);
   assert(s->ctx_create(s->user, 64, &ring[0], &status[0]) == SEXOS_NVK_INVALID);

   ring[1]->records[0] = (struct sexos_nvk3_record){ .op = SEXOS_NVK3_SEAL, .w = { 1 } };
   __atomic_store_n(&ring[1]->tail, 1, __ATOMIC_SEQ_CST);
   assert(s->wait_point(s->user, 101, 1, 0) == SEXOS_NVK_WAIT_TIMEOUT); /* poll only */
   s->kick(s->user, status[1]);
   assert(m.kicks == 1 && status[1]->completed == 1);
   assert(s->wait_point(s->user, 101, 1, UINT64_MAX) == SEXOS_NVK_WAIT_DONE);
   unsigned before = m.calls;
   assert(s->wait_point(s->user, 101, 1, UINT64_MAX) == SEXOS_NVK_WAIT_DONE && m.calls == before);
   assert(s->wait_point(s->user, 101, 2, UINT64_MAX) == SEXOS_NVK_WAIT_TIMEOUT); /* ask again */
   assert(s->wait_point(s->user, 555, 1, UINT64_MAX) == SEXOS_NVK_WAIT_LOST);
   /* A service that knows quiet kicks: a queue goes on without an answer, a bind
    * context still waits for its own. */
   m.ctx[0].status->flags = m.ctx[1].status->flags = SEXOS_NVK3_STATUS_QUIET_KICK;
   struct sexos_nvk3_ring *const queue_ring = m.ctx[0].ring;
   for (unsigned i = 0; i < SEXOS_NVK3_RECORDS; i++)
      queue_ring->records[i] =
         (struct sexos_nvk3_record){ .op = SEXOS_NVK3_SEAL, .w = { i + 1 } };
   before = m.calls;
   s->kick(s->user, status[1]);
   assert(m.posts == 0 && m.calls == before + 1);
   for (unsigned i = 1; i <= 20; i++) {
      __atomic_store_n(&queue_ring->tail, i, __ATOMIC_SEQ_CST);
      s->kick(s->user, m.ctx[0].status);
      assert(m.posts == i && m.ctx[0].status->completed == i);
   }
   assert(m.calls == before + 1);
   /* The service falls behind: the ninth kick waits for it, then quiet ones go on. */
   m.slow = true;
   for (unsigned i = 21; i <= 29; i++) {
      __atomic_store_n(&queue_ring->tail, i, __ATOMIC_SEQ_CST);
      s->kick(s->user, m.ctx[0].status);
   }
   assert(m.posts == 28 && m.calls == before + 2 && m.ctx[0].status->completed == 29);
   m.slow = false;
   __atomic_store_n(&queue_ring->tail, 30, __ATOMIC_SEQ_CST);
   s->kick(s->user, m.ctx[0].status);
   assert(m.posts == 29 && m.calls == before + 2 && m.ctx[0].status->completed == 30);
   /* No room in its inbox: an ordinary kick. */
   m.inbox_full = true;
   __atomic_store_n(&queue_ring->tail, 31, __ATOMIC_SEQ_CST);
   s->kick(s->user, m.ctx[0].status);
   assert(m.posts == 29 && m.calls == before + 3 && m.ctx[0].status->completed == 31);
   m.inbox_full = false;
   /* A live status page that shows the point answers without a call. */
   m.ctx[1].status->flags = SEXOS_NVK3_STATUS_LIVE;
   m.ctx[1].status->completed = 2;
   before = m.calls;
   assert(s->wait_point(s->user, 101, 2, UINT64_MAX) == SEXOS_NVK_WAIT_DONE && m.calls == before);
   /* A longer wait asks the service soon and gives the core to nobody by hand. */
   uint64_t began = now_ms;
   assert(s->wait_point(s->user, 101, 3, UINT64_MAX) == SEXOS_NVK_WAIT_TIMEOUT && m.calls == before + 1);
   assert(now_ms == began);
   /* With late input the wait keeps watching, which copies the samples. */
   static struct sexos_nvk_late_page late_from, late_to;
   sexos_nvk_late_attach_from(&late_from, &late_to);
   sexos_nvk_late_put(&late_from, &(struct sexos_nvk_late_sample){ .seq = 1, .dx = 7 });
   finishing = m.ctx[1].status;
   finish_after = 5;
   before = m.calls;
   assert(s->wait_point(s->user, 101, 3, UINT64_MAX) == SEXOS_NVK_WAIT_DONE && m.calls == before);
   struct sexos_nvk_late_sample late;
   assert(sexos_nvk_late_newest(&late_to, &late) && late.dx == 7);
   /* Its own deadline ends it, also without a call. */
   assert(s->wait_point(s->user, 101, 4, 3000000) == SEXOS_NVK_WAIT_TIMEOUT && m.calls == before);
   /* No progress for long: the service is asked, which is how a fault shows. */
   assert(s->wait_point(s->user, 101, 4, UINT64_MAX) == SEXOS_NVK_WAIT_TIMEOUT && m.calls == before + 1);
   sexos_nvk_late_attach_from(NULL, NULL);
   /* A context that dies while watched is lost. */
   m.ctx[1].status->lost = SEXOS_NVK3_LOST_FAULT;
   assert(s->wait_point(s->user, 101, 4, UINT64_MAX) == SEXOS_NVK_WAIT_LOST);
   m.ctx[1].status->lost = 0;
   assert(s->gpu_timestamp(s->user) == 123456789);

   /* Memory: consent, then pin; a refused pin leaves nothing offered. */
   void *a = s->mem.pages_alloc(s->mem.user, 16 * 4096);
   uint64_t h = 0;
   assert(a && s->mem.pin(s->mem.user, a, 16 * 4096, &h) == SEXOS_NVK_OK && h == 1);
   assert(m.offer_bytes == 0 && m.pins[0][0] == (uintptr_t)a && m.pins[0][1] == 16 * 4096);
   void *b = s->mem.pages_alloc(s->mem.user, 4096);
   m.pin_busy = true;
   assert(s->mem.pin(s->mem.user, b, 4096, &h) == SEXOS_NVK_NO_QUOTA && m.offer_bytes == 0);
   m.pin_busy = false;
   assert(s->mem.pin(s->mem.user, (char *)b + 1, 4096, &h) == SEXOS_NVK_INVALID);
   assert(s->mem.pin(s->mem.user, b, 4097 * 4096ull, &h) == SEXOS_NVK_INVALID);
   assert(s->mem.unpin(s->mem.user, 1) == SEXOS_NVK_OK && s->mem.unpin(s->mem.user, 1) == SEXOS_NVK_INVALID);
   s->mem.pages_free(s->mem.user, a, 16 * 4096);
   s->mem.pages_free(s->mem.user, b, 4096);
   assert(!s->mem.pages_alloc(s->mem.user, 100));

   s->ctx_destroy(s->user, status[0]);
   s->ctx_destroy(s->user, status[1]);
   assert(!m.ctx[0].live && !m.ctx[1].live);
   s->close(s->user);
   assert(!m.open);
   /* And again from the start: a closed session can be reopened. */
   assert(s->open(s->user, &f) == SEXOS_NVK_OK);
   s->close(s->user);
   puts("pdx ok");
   return 0;
}
