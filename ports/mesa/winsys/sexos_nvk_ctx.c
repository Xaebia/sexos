/* SPDX-License-Identifier: MIT */
#include "sexos_nvk_ctx.h"

bool
sexos_nvk_ctx_init(struct sexos_nvk_ctx *ctx, struct sexos_nvk3_ring *ring,
                   const struct sexos_nvk3_status *status,
                   const struct sexos_nvk3_port *port)
{
   *ctx = (struct sexos_nvk_ctx){0};
   if (!sexos_nvk3_writer_init(&ctx->writer, ring, status, port))
      return false;
   ctx->progress = sexos_nvk_progress_new(status);
   return ctx->progress != NULL;
}

void
sexos_nvk_ctx_finish(struct sexos_nvk_ctx *ctx)
{
   if (ctx->progress) {
      sexos_nvk_progress_close(ctx->progress);
      sexos_nvk_progress_unref(ctx->progress);
   }
   *ctx = (struct sexos_nvk_ctx){0};
}

void
sexos_nvk_ctx_use_done(struct sexos_nvk_ctx *ctx, void *map, uint64_t gpu_va)
{
   /* The first slot's place holds the word itself. */
   ctx->done_slots = (uint32_t *)map + SEXOS_NVK_DONE_SLOT_DW;
   ctx->done_va = gpu_va;
   ctx->done_count = SEXOS_NVK_DONE_BYTES / (4 * SEXOS_NVK_DONE_SLOT_DW) - 1;
   ctx->progress->done = map;
}

/*
 * GPU time per batch: a slot holds a push that writes the time before the
 * batch's first commands, one that waits for them and writes the time after,
 * both stamps (payload, then nanoseconds) and the CPU's time of the seal.
 */
#define TRACE_BEGIN 0
#define TRACE_END 8
#define TRACE_BEGIN_STAMP 16
#define TRACE_END_STAMP 20
#define TRACE_SEALED 24

static struct sexos_nvk_gpu_trace trace_sum;
/* GPU time = trace_gpu + (tsc - trace_tsc) * trace_rate; rate 0: not known yet. */
static uint64_t trace_gpu0, trace_tsc0, trace_gpu, trace_tsc;
static double trace_rate;

void
sexos_nvk_ctx_use_trace(struct sexos_nvk_ctx *ctx, void *map, uint64_t gpu_va)
{
   ctx->trace_slots = map;
   ctx->trace_va = gpu_va;
   ctx->trace_read = ctx->trace_begun = ctx->writer.point;
}

void
sexos_nvk_trace_clocks(uint64_t gpu_ns, uint64_t tsc)
{
   if (!gpu_ns)
      return;
   if (!trace_gpu0) {
      trace_gpu0 = gpu_ns;
      trace_tsc0 = tsc;
   } else if (gpu_ns > trace_gpu0 && tsc > trace_tsc0) {
      trace_rate = (double)(gpu_ns - trace_gpu0) / (double)(tsc - trace_tsc0);
   }
   trace_gpu = gpu_ns;
   trace_tsc = tsc;
}

void
sexos_nvk_trace_take(struct sexos_nvk_gpu_trace *out)
{
   *out = trace_sum;
   trace_sum = (struct sexos_nvk_gpu_trace){0};
}

static uint32_t *
trace_slot(const struct sexos_nvk_ctx *ctx, uint64_t point)
{
   return ctx->trace_slots + (point % SEXOS_NVK_TRACE_SLOTS) * SEXOS_NVK_TRACE_SLOT_DW;
}

static enum sexos_nvk_status
put_stamp(struct sexos_nvk_ctx *ctx, uint64_t point, uint32_t at, uint32_t stamp, bool wfi)
{
   uint32_t *const slot = trace_slot(ctx, point), *p = slot + at;
   const uint64_t base = ctx->trace_va + 4 * (uint64_t)(slot - ctx->trace_slots);
   const uint64_t to = base + 4 * stamp;
   *p++ = UINT32_C(1) << 29 | 5 << 16 | 0x5c >> 2; /* SEM_ADDR_LO..SEM_EXECUTE */
   *p++ = (uint32_t)to;
   *p++ = (uint32_t)(to >> 32);
   *p++ = (uint32_t)point;
   *p++ = 0;
   *p++ = 1 | (wfi ? 1 << 20 : 0) | 1 << 25; /* RELEASE, WFI, TIMESTAMP */
   return sexos_nvk_ctx_exec(ctx, base + 4 * at, 24, false);
}

/* Adds up the batches the GPU has finished. */
static void
trace_count(struct sexos_nvk_ctx *ctx)
{
   const uint64_t completed = sexos_nvk_progress_completed(ctx->progress);
   while (ctx->trace_read < completed && ctx->trace_read < ctx->writer.point) {
      const uint64_t point = ++ctx->trace_read;
      const uint32_t *s = trace_slot(ctx, point);
      if (s[TRACE_BEGIN_STAMP] != (uint32_t)point || s[TRACE_END_STAMP] != (uint32_t)point)
         continue;
      const uint64_t begin = *(const uint64_t *)(s + TRACE_BEGIN_STAMP + 2);
      const uint64_t end = *(const uint64_t *)(s + TRACE_END_STAMP + 2);
      const uint64_t before = ctx->trace_end;
      if (end < begin)
         continue;
      ctx->trace_end = end;
      if (!before || trace_rate == 0)
         continue;
      const uint64_t from = begin > before ? begin : before;
      trace_sum.batches++;
      trace_sum.busy_ns += end > from ? end - from : 0;
      if (begin <= before)
         continue;
      const double tsc = (double)(int64_t)(*(const uint64_t *)(s + TRACE_SEALED) - trace_tsc);
      uint64_t sealed = trace_gpu + (int64_t)(tsc * trace_rate);
      sealed = sealed < before ? before : sealed > begin ? begin : sealed;
      trace_sum.cpu_ns += sealed - before;
      trace_sum.start_ns += begin - sealed;
   }
}

static enum sexos_nvk_status
put(struct sexos_nvk_ctx *ctx, const struct sexos_nvk3_record *r)
{
   if (!sexos_nvk3_put(&ctx->writer, r))
      return SEXOS_NVK_LOST;
   ctx->open_batch = true;
   return SEXOS_NVK_OK;
}

enum sexos_nvk_status
sexos_nvk_ctx_exec(struct sexos_nvk_ctx *ctx, uint64_t gpu_va, uint32_t bytes, bool no_prefetch)
{
   if ((gpu_va | bytes) & 3 || bytes >= (UINT32_C(1) << 23))
      return SEXOS_NVK_INVALID;
   if (ctx->trace_slots && ctx->trace_begun <= ctx->writer.point) {
      const uint64_t point = ctx->writer.point + 1;
      ctx->trace_begun = point;
      trace_count(ctx);
      /* A slot the GPU may still read stays as it is: that batch isn't counted. */
      if (point - ctx->trace_read < SEXOS_NVK_TRACE_SLOTS) {
         const enum sexos_nvk_status s = put_stamp(ctx, point, TRACE_BEGIN, TRACE_BEGIN_STAMP, false);
         if (s != SEXOS_NVK_OK)
            return s;
      }
   }
   const struct sexos_nvk3_record r = { .op = SEXOS_NVK3_EXEC,
      .flags = no_prefetch ? SEXOS_NVK3_EXEC_NO_PREFETCH : 0, .w = { gpu_va, bytes } };
   return put(ctx, &r);
}

static bool
paged(uint64_t a, uint64_t b)
{
   return ((a | b) & (SEXOS_NVK_PAGE - 1)) == 0 && b != 0 && a + b > a;
}

enum sexos_nvk_status
sexos_nvk_ctx_bind(struct sexos_nvk_ctx *ctx, uint64_t gpu_va, const struct sexos_nvk_mem *mem,
                   uint64_t mem_offset, uint64_t bytes, uint32_t pte_kind, bool cached)
{
   if (cached &&
       (sexos_nvk3_load32(&ctx->writer.status->flags) & SEXOS_NVK3_STATUS_CACHED_BINDS))
      pte_kind |= SEXOS_NVK3_BIND_CACHED;
   if (!paged(gpu_va, bytes) || (mem_offset & (SEXOS_NVK_PAGE - 1)) ||
       mem_offset > mem->size || bytes > mem->size - mem_offset)
      return SEXOS_NVK_INVALID;
   while (bytes) {
      uint64_t handle, handle_offset;
      const uint64_t n = sexos_nvk_mem_piece(mem, mem_offset, bytes, &handle, &handle_offset);
      if (n == 0)
         return SEXOS_NVK_INVALID;
      const struct sexos_nvk3_record r = { .op = SEXOS_NVK3_BIND, .flags = pte_kind,
         .w = { gpu_va, handle, handle_offset, n } };
      enum sexos_nvk_status s = put(ctx, &r);
      if (s != SEXOS_NVK_OK)
         return s;
      gpu_va += n; mem_offset += n; bytes -= n;
   }
   return SEXOS_NVK_OK;
}

enum sexos_nvk_status
sexos_nvk_ctx_unbind(struct sexos_nvk_ctx *ctx, uint64_t gpu_va, uint64_t bytes)
{
   if (!paged(gpu_va, bytes))
      return SEXOS_NVK_INVALID;
   const struct sexos_nvk3_record r = { .op = SEXOS_NVK3_UNBIND, .w = { gpu_va, 0, 0, bytes } };
   return put(ctx, &r);
}

enum sexos_nvk_status
sexos_nvk_ctx_sparse(struct sexos_nvk_ctx *ctx, uint64_t gpu_va, uint64_t bytes, bool on)
{
   if (!paged(gpu_va, bytes))
      return SEXOS_NVK_INVALID;
   const struct sexos_nvk3_record r = { .op = SEXOS_NVK3_SPARSE,
      .flags = on ? SEXOS_NVK3_SPARSE_ON : 0, .w = { gpu_va, 0, 0, bytes } };
   return put(ctx, &r);
}

enum sexos_nvk_status
sexos_nvk_ctx_wait(struct sexos_nvk_ctx *ctx, struct sexos_nvk_sync *sync, uint64_t value)
{
   struct sexos_nvk_progress *progress;
   uint64_t point;
   switch (sexos_nvk_sync_query(sync, value, &progress, &point)) {
   case SEXOS_NVK_SYNC_REACHED:     return SEXOS_NVK_OK;
   case SEXOS_NVK_SYNC_LOST:        return SEXOS_NVK_LOST;
   case SEXOS_NVK_SYNC_UNSUBMITTED: return SEXOS_NVK_BUSY;
   case SEXOS_NVK_SYNC_PENDING:     break;
   }
   /* Work on this same context already runs in order. */
   if (progress == ctx->progress)
      return SEXOS_NVK_OK;
   /* A point attached to a sync object is always sealed already (attach
    * happens in signal, after the seal), which is what the service requires. */
   const struct sexos_nvk3_record r = { .op = SEXOS_NVK3_WAIT, .w = { progress->context, point } };
   return put(ctx, &r);
}

/* Host methods (clc56f.h), incrementing, subchannel 0. */
#define HOST_INC(method, count) (UINT32_C(1) << 29 | (count) << 16 | (method) >> 2)

/* Ends the open batch with a write of its point to the done word. */
static enum sexos_nvk_status
put_done(struct sexos_nvk_ctx *ctx)
{
   const uint64_t point = ctx->writer.point + 1;
   if (!ctx->done_slots)
      return SEXOS_NVK_OK;
   /* The GPU may not have read the slot's last push yet: write nothing then. */
   if (point > ctx->done_count &&
       sexos_nvk_progress_completed(ctx->progress) < point - ctx->done_count)
      return SEXOS_NVK_OK;

   const uint32_t slot = (uint32_t)(point % ctx->done_count);
   uint32_t *const push = ctx->done_slots + slot * SEXOS_NVK_DONE_SLOT_DW, *p = push;
   if (sexos_nvk3_load32(&ctx->writer.status->flags) & SEXOS_NVK3_STATUS_CACHED_BINDS) {
      /* What the batch wrote to cached system memory has to be out before the
       * word says so: WFI everything, then L2_FLUSH_DIRTY. */
      *p++ = HOST_INC(0x78, 1);
      *p++ = 1;
      *p++ = HOST_INC(0x28, 4);
      *p++ = 0;
      *p++ = 0;
      *p++ = 0;
      *p++ = UINT32_C(0x10) << 27;
   }
   *p++ = HOST_INC(0x5c, 5); /* SEM_ADDR_LO..SEM_EXECUTE */
   *p++ = (uint32_t)ctx->done_va;
   *p++ = (uint32_t)(ctx->done_va >> 32);
   *p++ = (uint32_t)point;
   *p++ = (uint32_t)(point >> 32);
   *p++ = 1 | 1 << 20 | 1 << 24; /* RELEASE, WFI, 64-bit payload */
   return sexos_nvk_ctx_exec(ctx, ctx->done_va + 4 * (uint64_t)((slot + 1) * SEXOS_NVK_DONE_SLOT_DW),
                             (uint32_t)(p - push) * 4, false);
}

enum sexos_nvk_status
sexos_nvk_ctx_seal(struct sexos_nvk_ctx *ctx, uint64_t *point)
{
   if (!ctx->open_batch) {
      *point = ctx->writer.point;
      return sexos_nvk3_lost(&ctx->writer) ? SEXOS_NVK_LOST : SEXOS_NVK_OK;
   }
   if (ctx->trace_slots && ctx->trace_begun == ctx->writer.point + 1 &&
       ctx->trace_begun - ctx->trace_read < SEXOS_NVK_TRACE_SLOTS) {
      *(uint64_t *)(trace_slot(ctx, ctx->trace_begun) + TRACE_SEALED) = __builtin_ia32_rdtsc();
      if (put_stamp(ctx, ctx->trace_begun, TRACE_END, TRACE_END_STAMP, true) != SEXOS_NVK_OK)
         return SEXOS_NVK_LOST;
   }
   if (put_done(ctx) != SEXOS_NVK_OK)
      return SEXOS_NVK_LOST;
   *point = sexos_nvk3_seal(&ctx->writer);
   if (*point == 0)
      return SEXOS_NVK_LOST;
   ctx->open_batch = false;
   return SEXOS_NVK_OK;
}

enum sexos_nvk_status
sexos_nvk_ctx_signal(struct sexos_nvk_ctx *ctx, struct sexos_nvk_sync *sync, uint64_t value)
{
   uint64_t point;
   enum sexos_nvk_status s = sexos_nvk_ctx_seal(ctx, &point);
   if (s != SEXOS_NVK_OK)
      return s;
   /* Point 0 means this context never ran anything: reached at once. */
   if (point == 0) {
      sexos_nvk_sync_signal(sync, value);
      return SEXOS_NVK_OK;
   }
   return sexos_nvk_sync_attach(sync, value, ctx->progress, point) ? SEXOS_NVK_OK
                                                                  : SEXOS_NVK_NO_MEMORY;
}
