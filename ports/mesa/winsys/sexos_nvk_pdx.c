// SPDX-License-Identifier: MIT
/* The GPU service client: struct sexos_nvk_service over contract v3
 * (crates/sex-pdx/NVK_V3.md) and the device facts protocol
 * (ports/mesa-nvk/DEVICE_INFO_V2.md). */
#include "sexos_nvk_pdx.h"
#include "sexos_nvk_ctx.h"

#include "device_info_v2.h"
#include "sexos_nvk_late.h"
#include "sexos_nvk_platform.h"
#include "sexos_nvk_wire.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CALL_TIMEOUT_MS 4000u
/* A held WaitPoint may legitimately take the service's own bound to answer. */
#define WAIT_TIMEOUT_MS 10000u
/* How long a wait with late input watches a live status page before it asks the
 * service. */
#define WATCH_MS 1000u
/* Rounds of 64 looks before the service is asked, about 25 us: a short batch is
 * done by then. A longer watch takes the core from the program's other threads. */
#define WATCH_ROUNDS 8u
/* With late input the watch goes on, because it also copies the input samples.
 * It keeps the core for about 0.2 ms, then yields between rounds. */
#define KEEP_CORE_ROUNDS 64u
#define MAX_CONTEXTS 16u
/* Quiet kicks the service may still owe a look before one waits for it, so a fast
 * program cannot fill the service's inbox. */
#define QUIET_KICKS 8u

struct context_row {
   const struct sexos_nvk3_status *status;
   const uint64_t *done; /* the program's own done word, or NULL */
   uint64_t token, id;
   const struct sexos_nvk3_ring *ring;
   bool waits; /* a bind context: its caller waits for the result anyway */
   uint32_t quiet, quiet_tail; /* quiet kicks not seen taken, the last one's tail */
};

struct client {
   uint64_t epoch;
   uint32_t opens; /* Vulkan instances that hold the session */
   struct context_row contexts[MAX_CONTEXTS];
};

static struct client client;

static enum sexos_nvk_status
status_of(uint64_t reply)
{
   switch (reply) {
   case SEXOS_NVK3_BUSY: return SEXOS_NVK_BUSY;
   case SEXOS_NVK3_LOST:
   case SEXOS_NVK3_STALE: return SEXOS_NVK_LOST;
   case SEXOS_NVK3_DENIED: return SEXOS_NVK_NO_QUOTA;
   default: return SEXOS_NVK_INVALID;
   }
}

/* SEXOS_NVK_OK with the reply word, or why not. No answer counts as lost. */
static enum sexos_nvk_status
call(uint32_t method, uint64_t a, uint64_t b, uint64_t timeout_ms, uint64_t *reply)
{
   struct sexos_nvk3_call c = sexos_nvk3_call(method, a, b);
   uint64_t word = 0;
   if (sexos_nvk_platform_call(c.opcode, c.args[0], c.args[1], c.args[2], timeout_ms, &word) !=
       SEXOS_NVK_PLATFORM_OK)
      return SEXOS_NVK_LOST;
   if (sexos_nvk3_is_error(word))
      return status_of(word);
   if (reply)
      *reply = word;
   return SEXOS_NVK_OK;
}

static const char *
device_name(uint16_t device)
{
   /* PCI ids of the machines SexOS runs on; others get a generic name. */
   switch (device) {
   case 0x24dd: return "NVIDIA GeForce RTX 3070 Laptop GPU";
   default: return NULL;
   }
}

/* Device facts 17-20 (servers/sexgpu-nv/src/nvk_device_info.rs, zcull_words). A
 * service without them answers 0. It answers all four or none, and it has
 * checked them against what Mesa's nil_zcull_new divides by. */
static void
read_zcull(uint64_t epoch, struct sexos_nvk_device_facts *facts)
{
   uint64_t w[4];
   for (unsigned i = 0; i < 4; i++) {
      const uint64_t selector = 17 + i;
      if (sexos_nvk_platform_call(SEXOS_NVK_INFO_OPCODE, SEXOS_NVK_INFO_VERSION, selector, epoch,
                                  CALL_TIMEOUT_MS, &w[i]) != SEXOS_NVK_PLATFORM_OK ||
          w[i] >> 48 != (SEXOS_NVK_INFO_TAG | selector))
         return;
   }
   facts->zcull.width_align = (uint16_t)w[0];
   facts->zcull.height_align = (uint16_t)(w[0] >> 16);
   facts->zcull.subregion_count = (uint16_t)(w[0] >> 32);
   facts->zcull.pixel_squares_by_aliquots = w[1] & 0xffffff;
   facts->zcull.aliquot_total = (w[1] >> 24) & 0xffffff;
   facts->zcull.region_byte_multiplier = (uint16_t)w[2];
   facts->zcull.region_header_size = (uint16_t)(w[2] >> 16);
   facts->zcull.subregion_header_size = (uint16_t)(w[2] >> 32);
   facts->zcull.subregion_width_align = (uint16_t)w[3];
   facts->zcull.subregion_height_align = (uint16_t)(w[3] >> 16);
   facts->has_zcull = true;
}

static bool
read_facts(uint64_t epoch, struct sexos_nvk_device_facts *facts)
{
   struct sexos_nvk_info_reader reader = {0};
   struct sexos_nvk_info_request q;
   while (reader.status == SEXOS_NVK_INFO_MORE) {
      uint64_t word = 0;
      if (!sexos_nvk_info_next(&reader, &q) ||
          sexos_nvk_platform_call(q.opcode, q.version, q.selector, q.expected_epoch,
                                  CALL_TIMEOUT_MS, &word) != SEXOS_NVK_PLATFORM_OK)
         return false;
      sexos_nvk_info_receive(&reader, 1, 53, word);
   }
   struct sexos_nvk_device_info_v2 d;
   if (!sexos_nvk_info_snapshot(&reader, &d) || d.epoch != epoch)
      return false;
   /* NVK needs every queue engine and the bind context. */
   const uint64_t need = SEXOS_NVK3_ENGINES_QUEUE | SEXOS_NVK3_ENGINE_BIND;
   if ((d.engines & need) != need || !(d.sync & SEXOS_NVK_INFO_SYNC_TIMELINE) ||
       d.bind_alignment != 4096 || d.pci_type != SEXOS_NVK_INFO_DISCRETE)
      return false;

   *facts = (struct sexos_nvk_device_facts){
      .epoch = d.epoch, .device_id = d.device, .chipset = d.chipset,
      .pci_domain = d.segment, .pci_bus = d.bus, .pci_dev = d.slot,
      .pci_func = d.function, .pci_revision = d.revision,
      .sm = d.sm, .gpc_count = d.gpc_count, .mp_per_tpc = d.sm_per_tpc,
      .max_warps_per_mp = d.max_warps_per_sm, .tpc_count = d.tpc_count,
      .cls_copy = d.cls_copy, .cls_eng2d = d.cls_2d, .cls_eng3d = d.cls_3d,
      .cls_m2mf = d.cls_m2mf, .cls_compute = d.cls_compute,
      .vram_bytes = d.vram_bytes, .bar_bytes = d.bar_bytes,
      .va_start = d.va_start, .va_end = d.va_end,
      .replay_start = d.replay_start, .replay_end = d.replay_end,
   };
   const char *name = device_name(d.device);
   if (name)
      snprintf(facts->device_name, sizeof(facts->device_name), "%s", name);
   else
      snprintf(facts->device_name, sizeof(facts->device_name), "NVIDIA GPU (%04x)", d.device);
   read_zcull(epoch, facts);
   return true;
}

static enum sexos_nvk_status
pdx_open(void *user, struct sexos_nvk_device_facts *facts)
{
   struct client *c = user;
   /* One session per program, shared by all its Vulkan instances: a program
    * with Direct3D layers has one for DXGI and one for the device at once. */
   if (c->epoch) {
      if (!read_facts(c->epoch, facts))
         return SEXOS_NVK_INVALID;
      c->opens++;
      return SEXOS_NVK_OK;
   }
   uint64_t epoch;
   enum sexos_nvk_status s = call(SEXOS_NVK3_OPEN, 0, 0, CALL_TIMEOUT_MS, &epoch);
   if (s != SEXOS_NVK_OK)
      return s == SEXOS_NVK_LOST ? SEXOS_NVK_BUSY : s; /* no service: no device */
   if (!read_facts(epoch, facts)) {
      call(SEXOS_NVK3_CLOSE, epoch, 0, CALL_TIMEOUT_MS, NULL);
      return SEXOS_NVK_INVALID;
   }
   c->epoch = epoch;
   c->opens = 1;
   return SEXOS_NVK_OK;
}

static void
pdx_close(void *user)
{
   struct client *c = user;
   /* Each holder destroys its own contexts before it closes. */
   if (c->opens > 1) {
      c->opens--;
      return;
   }
   c->opens = 0;
   if (c->epoch)
      call(SEXOS_NVK3_CLOSE, c->epoch, 0, CALL_TIMEOUT_MS, NULL);
   c->epoch = 0;
   memset(c->contexts, 0, sizeof(c->contexts));
}

static enum sexos_nvk_status
pdx_ctx_create(void *user, uint32_t engines, struct sexos_nvk3_ring **ring,
               const struct sexos_nvk3_status **status)
{
   struct client *c = user;
   struct context_row *row = NULL;
   for (unsigned i = 0; i < MAX_CONTEXTS && !row; i++)
      if (!c->contexts[i].status)
         row = &c->contexts[i];
   if (!row)
      return SEXOS_NVK_NO_QUOTA;

   uint64_t token, ring_va = 0, status_va = 0;
   enum sexos_nvk_status s = call(SEXOS_NVK3_CTX_CREATE, c->epoch, engines, CALL_TIMEOUT_MS, &token);
   if (s != SEXOS_NVK_OK)
      return s;
   s = call(SEXOS_NVK3_CTX_PAGE, token, SEXOS_NVK3_PAGE_RING, CALL_TIMEOUT_MS, &ring_va);
   if (s == SEXOS_NVK_OK)
      s = call(SEXOS_NVK3_CTX_PAGE, token, SEXOS_NVK3_PAGE_STATUS, CALL_TIMEOUT_MS, &status_va);
   const struct sexos_nvk3_status *st = (const void *)(uintptr_t)status_va;
   /* Both pages are whole, distinct pages, and the status page says whose it is. */
   if (s == SEXOS_NVK_OK &&
       (!ring_va || !status_va || ring_va % SEXOS_NVK3_PAGE || status_va % SEXOS_NVK3_PAGE ||
        ring_va == status_va || st->magic != SEXOS_NVK3_MAGIC || st->epoch != c->epoch))
      s = SEXOS_NVK_INVALID;
   if (s != SEXOS_NVK_OK) {
      call(SEXOS_NVK3_CTX_DESTROY, token, 0, CALL_TIMEOUT_MS, NULL);
      return s;
   }
   *row = (struct context_row){ .status = st, .token = token, .id = st->context,
                                  .ring = (const void *)(uintptr_t)ring_va,
                                  .waits = engines & SEXOS_NVK3_ENGINE_BIND };
   *ring = (void *)(uintptr_t)ring_va;
   *status = st;
   return SEXOS_NVK_OK;
}

static struct context_row *
row_of_status(struct client *c, const struct sexos_nvk3_status *status)
{
   for (unsigned i = 0; i < MAX_CONTEXTS; i++)
      if (c->contexts[i].status == status)
         return &c->contexts[i];
   return NULL;
}

static void
pdx_ctx_destroy(void *user, const struct sexos_nvk3_status *status)
{
   struct context_row *row = row_of_status(user, status);
   if (!row)
      return;
   call(SEXOS_NVK3_CTX_DESTROY, row->token, 0, CALL_TIMEOUT_MS, NULL);
   *row = (struct context_row){0};
}

static void
pdx_ctx_done(void *user, const struct sexos_nvk3_status *status, const uint64_t *done)
{
   struct context_row *row = row_of_status(user, status);
   if (row)
      row->done = done;
}

static bool
passed(const struct context_row *row, uint64_t point)
{
   return sexos_nvk3_load64(&row->status->completed) >= point ||
          (row->done && sexos_nvk3_load64(row->done) >= point);
}

static void
pdx_kick(void *user, const struct sexos_nvk3_status *status)
{
   struct context_row *row = row_of_status(user, status);
   if (!row)
      return;
   if (!row->waits && (sexos_nvk3_load32(&status->flags) & SEXOS_NVK3_STATUS_QUIET_KICK)) {
      if ((int32_t)(sexos_nvk3_load32(&status->head) - row->quiet_tail) >= 0)
         row->quiet = 0;
      if (row->quiet < QUIET_KICKS) {
         const struct sexos_nvk3_call c = sexos_nvk3_call(SEXOS_NVK3_KICK_QUIET, row->token, 0);
         const uint32_t tail = sexos_nvk3_load32(&row->ring->tail);
         if (sexos_nvk_platform_post(c.opcode, c.args[0], c.args[1], c.args[2])) {
            row->quiet++;
            row->quiet_tail = tail;
            return;
         }
      }
      row->quiet = 0;
   }
   call(SEXOS_NVK3_KICK, row->token, 0, CALL_TIMEOUT_MS, NULL);
}

static enum sexos_nvk_wait
pdx_wait_point(void *user, uint64_t context, uint64_t point, uint64_t timeout_ns)
{
   struct client *c = user;
   struct context_row *row = NULL;
   for (unsigned i = 0; i < MAX_CONTEXTS && !row; i++)
      if (c->contexts[i].status && c->contexts[i].id == context)
         row = &c->contexts[i];
   /* A context that is gone cannot complete anything more. */
   if (!row)
      return SEXOS_NVK_WAIT_LOST;
   if (sexos_nvk3_load32(&row->status->lost))
      return SEXOS_NVK_WAIT_LOST;
   if (passed(row, point))
      return SEXOS_NVK_WAIT_DONE;
   if (timeout_ns == 0)
      return SEXOS_NVK_WAIT_TIMEOUT;
   /* A live status page shows the point by itself, so a short batch costs no call.
    * After that a held call sleeps until the point is done. */
   if (sexos_nvk3_load32(&row->status->flags) & SEXOS_NVK3_STATUS_LIVE) {
      const uint64_t start = sexos_nvk_platform_now_ms();
      uint64_t waited;
      uint32_t rounds = 0;
      while ((waited = sexos_nvk_platform_now_ms() - start) < WATCH_MS) {
         for (unsigned i = 0; i < 64; i++) {
            if (passed(row, point))
               return SEXOS_NVK_WAIT_DONE;
            if (sexos_nvk3_load32(&row->status->lost))
               return SEXOS_NVK_WAIT_LOST;
            __builtin_ia32_pause();
         }
         if (waited * UINT64_C(1000000) >= timeout_ns)
            return SEXOS_NVK_WAIT_TIMEOUT;
         sexos_nvk_late_pump();
         rounds++;
         if (!row->done && rounds >= WATCH_ROUNDS && !sexos_nvk_late_attached())
            break;
         if (rounds > (row->done ? WATCH_ROUNDS : KEEP_CORE_ROUNDS))
            sexos_nvk_platform_yield();
      }
   }
   /* One held call; the back end re-checks its own deadline and asks again. */
   uint64_t answer;
   enum sexos_nvk_status s = call(SEXOS_NVK3_WAIT_POINT, row->token, point, WAIT_TIMEOUT_MS, &answer);
   if (s != SEXOS_NVK_OK)
      return SEXOS_NVK_WAIT_LOST;
   return answer == SEXOS_NVK3_WAIT_DONE ? SEXOS_NVK_WAIT_DONE : SEXOS_NVK_WAIT_TIMEOUT;
}

static void
pdx_yield(void *user)
{
   (void)user;
   sexos_nvk_platform_yield();
}

static uint64_t
pdx_gpu_timestamp(void *user)
{
   struct client *c = user;
   uint64_t ns = 0;
   call(SEXOS_NVK3_TIMESTAMP, c->epoch, 0, CALL_TIMEOUT_MS, &ns);
   return ns;
}

/* For the program (see `sexos_nvk_gpu_trace_on`): the counts since the last call. */
void sexos_nvk_gpu_trace_take(struct sexos_nvk_gpu_trace *out);
void
sexos_nvk_gpu_trace_take(struct sexos_nvk_gpu_trace *out)
{
   /* The two clocks are read together only as well as the call is quick, so
    * the quickest of a few calls counts. What they take is worth knowing too. */
   enum { CALLS = 9 };
   uint64_t took[CALLS], gpu = 0, tsc = 0;
   for (unsigned i = 0; i < CALLS; i++) {
      const uint64_t before = __builtin_ia32_rdtsc();
      const uint64_t now = pdx_gpu_timestamp(&client);
      const uint64_t t = __builtin_ia32_rdtsc() - before;
      if (now && (!gpu || t < took[0])) {
         gpu = now;
         tsc = before + t / 2;
      }
      unsigned at = i;
      for (; at > 0 && took[at - 1] > t; at--)
         took[at] = took[at - 1];
      took[at] = t;
   }
   sexos_nvk_trace_clocks(gpu, tsc);
   sexos_nvk_trace_take(out);
   out->call_tsc[0] = took[0];
   out->call_tsc[1] = took[CALLS / 2];
   out->call_tsc[2] = took[CALLS - 1];
}

/* Program memory comes from the program's own allocator: the run's heap is
 * one arena the allocator owns, so pages must not be taken behind its back.
 * Whole pages, page-aligned, zeroed. */
static void *
pdx_pages_alloc(void *user, uint64_t bytes)
{
   (void)user;
   void *pages = NULL;
   if (!bytes || bytes % SEXOS_NVK3_PAGE || posix_memalign(&pages, SEXOS_NVK3_PAGE, bytes))
      return NULL;
   memset(pages, 0, bytes);
   return pages;
}

/* Only called for memory the service no longer holds. */
static void
pdx_pages_free(void *user, void *pages, uint64_t bytes)
{
   (void)user;
   (void)bytes;
   free(pages);
}

static enum sexos_nvk_status
pdx_pin(void *user, void *pages, uint64_t bytes, uint64_t *handle)
{
   struct client *c = user;
   uint64_t count = bytes / SEXOS_NVK3_PAGE;
   if (!bytes || bytes % SEXOS_NVK3_PAGE || count > SEXOS_NVK3_PIN_MAX_PAGES ||
       (uintptr_t)pages % SEXOS_NVK3_PAGE)
      return SEXOS_NVK_INVALID;
   /* Consent first: exactly this range, which the service then takes whole. */
   if (sexos_nvk_platform_offer(pages, bytes))
      return SEXOS_NVK_NO_QUOTA;
   enum sexos_nvk_status s = call(SEXOS_NVK3_MEM_PIN, c->epoch,
                                  sexos_nvk3_pin_word((uintptr_t)pages, count),
                                  CALL_TIMEOUT_MS, handle);
   if (s != SEXOS_NVK_OK)
      sexos_nvk_platform_offer(pages, 0); /* nothing stays offered */
   return s == SEXOS_NVK_BUSY ? SEXOS_NVK_NO_QUOTA : s;
}

static enum sexos_nvk_status
pdx_unpin(void *user, uint64_t handle)
{
   struct client *c = user;
   return call(SEXOS_NVK3_MEM_UNPIN, c->epoch, handle, CALL_TIMEOUT_MS, NULL);
}

static enum sexos_nvk_status
pdx_vram_alloc(void *user, uint64_t bytes, uint64_t *handle)
{
   struct client *c = user;
   uint64_t count = bytes / SEXOS_NVK3_PAGE;
   if (!bytes || bytes % SEXOS_NVK3_PAGE || count > SEXOS_NVK3_PIN_MAX_PAGES)
      return SEXOS_NVK_INVALID;
   enum sexos_nvk_status s = call(SEXOS_NVK3_VRAM_ALLOC, c->epoch, count,
                                  CALL_TIMEOUT_MS, handle);
   return s == SEXOS_NVK_BUSY ? SEXOS_NVK_NO_QUOTA : s;
}

static enum sexos_nvk_status
pdx_vram_free(void *user, uint64_t handle)
{
   struct client *c = user;
   return call(SEXOS_NVK3_VRAM_FREE, c->epoch, handle, CALL_TIMEOUT_MS, NULL);
}

static uint64_t
pdx_vram_used(void *user)
{
   struct client *c = user;
   uint64_t used = 0;
   call(SEXOS_NVK3_VRAM_USED, c->epoch, 0, CALL_TIMEOUT_MS, &used);
   return used;
}

static const struct sexos_nvk_service pdx_service = {
   .open = pdx_open,
   .close = pdx_close,
   .ctx_create = pdx_ctx_create,
   .ctx_destroy = pdx_ctx_destroy,
   .wait_point = pdx_wait_point,
   .kick = pdx_kick,
   .yield = pdx_yield,
   .ctx_done = pdx_ctx_done,
   .gpu_timestamp = pdx_gpu_timestamp,
   .vram_alloc = pdx_vram_alloc,
   .vram_free = pdx_vram_free,
   .vram_used = pdx_vram_used,
   .mem = {
      .pages_alloc = pdx_pages_alloc,
      .pages_free = pdx_pages_free,
      .pin = pdx_pin,
      .unpin = pdx_unpin,
      .user = &client,
   },
   .user = &client,
};

const struct sexos_nvk_service *
sexos_nvk_pdx_service(void)
{
   return &pdx_service;
}
