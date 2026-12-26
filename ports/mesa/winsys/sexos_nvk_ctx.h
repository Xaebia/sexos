/* SPDX-License-Identifier: MIT */
/* One NVK context on SexOS: a ring writer plus the context's completion
 * state, with the operations Mesa's nvkmd context needs. The caller holds
 * the context's lock around every call. No Mesa types here. */
#ifndef SEXOS_NVK_CTX_H
#define SEXOS_NVK_CTX_H 1

#include "sexos_nvk_mem.h"
#include "sexos_nvk_ring.h"
#include "sexos_nvk_sync.h"

struct sexos_nvk_ctx {
   struct sexos_nvk3_writer writer;
   struct sexos_nvk_progress *progress;
   bool open_batch;      /* records written since the last seal */
   uint32_t *done_slots; /* pushes that write the done word, or NULL */
   uint64_t done_va;
   uint32_t done_count;
   uint32_t *trace_slots; /* see sexos_nvk_ctx_use_trace, or NULL */
   uint64_t trace_va;
   uint64_t trace_read;   /* the batches up to this point are counted */
   uint64_t trace_begun;  /* the point whose begin stamp is written */
   uint64_t trace_end;    /* GPU time at which the last counted batch ended */
};

/* Words of one such push, and the memory all of them take with the word. */
#define SEXOS_NVK_DONE_SLOT_DW 16u
#define SEXOS_NVK_DONE_BYTES 16384u

bool sexos_nvk_ctx_init(struct sexos_nvk_ctx *ctx, struct sexos_nvk3_ring *ring,
                        const struct sexos_nvk3_status *status,
                        const struct sexos_nvk3_port *port);
/* From here on each batch ends by writing its point into `map`, zeroed memory
 * of SEXOS_NVK_DONE_BYTES that the GPU reaches at `gpu_va` past its caches. A
 * wait then reads the program's own memory: no call, and no service in between.
 * The status page still counts, also for the few batches that write nothing. */
void sexos_nvk_ctx_use_done(struct sexos_nvk_ctx *ctx, void *map, uint64_t gpu_va);
/* When the GPU began and ended each batch, for finding lost time. */
#define SEXOS_NVK_TRACE_SLOT_DW 32u
#define SEXOS_NVK_TRACE_SLOTS 256u
#define SEXOS_NVK_TRACE_BYTES (4u * SEXOS_NVK_TRACE_SLOT_DW * SEXOS_NVK_TRACE_SLOTS)
struct sexos_nvk_gpu_trace {
   uint64_t batches;  /* batches counted */
   uint64_t busy_ns;  /* the GPU worked on one */
   uint64_t cpu_ns;   /* the GPU had none, and the program had not handed one over */
   uint64_t start_ns; /* one was handed over and the GPU had not begun it */
   uint64_t call_tsc[3]; /* a service call that does nothing: shortest, median, longest */
};
/* `map` and `gpu_va` as for the done word, SEXOS_NVK_TRACE_BYTES. */
void sexos_nvk_ctx_use_trace(struct sexos_nvk_ctx *ctx, void *map, uint64_t gpu_va);
/* Two clocks read at the same moment; call about once a second. */
void sexos_nvk_trace_clocks(uint64_t gpu_ns, uint64_t tsc);
/* What was counted since the last call. */
void sexos_nvk_trace_take(struct sexos_nvk_gpu_trace *out);
/* Call after the context is idle or lost, before the pages are returned. */
void sexos_nvk_ctx_finish(struct sexos_nvk_ctx *ctx);

enum sexos_nvk_status sexos_nvk_ctx_exec(struct sexos_nvk_ctx *ctx, uint64_t gpu_va,
                                         uint32_t bytes, bool no_prefetch);
/* Maps `bytes` of `mem` from `mem_offset` at `gpu_va`; split into one record
 * per pinned chunk. `cached`: the GPU may keep it in its L2 cache
 * (SEXOS_NVK3_BIND_CACHED), where the service can do that. All three are multiples of the page size. */
enum sexos_nvk_status sexos_nvk_ctx_bind(struct sexos_nvk_ctx *ctx, uint64_t gpu_va,
                                         const struct sexos_nvk_mem *mem, uint64_t mem_offset,
                                         uint64_t bytes, uint32_t pte_kind, bool cached);
enum sexos_nvk_status sexos_nvk_ctx_unbind(struct sexos_nvk_ctx *ctx, uint64_t gpu_va, uint64_t bytes);
enum sexos_nvk_status sexos_nvk_ctx_sparse(struct sexos_nvk_ctx *ctx, uint64_t gpu_va,
                                           uint64_t bytes, bool on);
/* The rest of this batch runs after `sync` has reached `value`.
 * SEXOS_NVK_OK also when nothing needs waiting for. SEXOS_NVK_BUSY: nothing
 * submitted reaches that value yet, so the caller must submit later. */
enum sexos_nvk_status sexos_nvk_ctx_wait(struct sexos_nvk_ctx *ctx, struct sexos_nvk_sync *sync,
                                         uint64_t value);
/* Ends the batch. `*point` is the context point that completes it; with
 * nothing written since the last seal it is the last sealed point (0 if the
 * context never ran anything, which every reader treats as reached). */
enum sexos_nvk_status sexos_nvk_ctx_seal(struct sexos_nvk_ctx *ctx, uint64_t *point);
/* Ends the batch and makes `sync` reach `value` when it completes. */
enum sexos_nvk_status sexos_nvk_ctx_signal(struct sexos_nvk_ctx *ctx, struct sexos_nvk_sync *sync,
                                           uint64_t value);

#endif
