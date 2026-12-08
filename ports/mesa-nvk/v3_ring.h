// SPDX-License-Identifier: MIT
#ifndef SEXOS_NVK_V3_RING_H
#define SEXOS_NVK_V3_RING_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* C mirror of crates/sex-pdx/src/nvk_v3.rs and crates/sex-pdx/src/nvk_ring.rs. */

#define SEXOS_NVK_V3_OP          UINT64_C(0x4e565303)
#define SEXOS_NVK_V3_VERSION     UINT64_C(3)

#define SEXOS_NVK_V3_OPEN        UINT32_C(1)
#define SEXOS_NVK_V3_CLOSE       UINT32_C(2)
#define SEXOS_NVK_V3_CTX_CREATE  UINT32_C(3)
#define SEXOS_NVK_V3_CTX_PAGE    UINT32_C(4)
#define SEXOS_NVK_V3_CTX_DESTROY UINT32_C(5)
#define SEXOS_NVK_V3_KICK        UINT32_C(6)
#define SEXOS_NVK_V3_WAIT_POINT  UINT32_C(7)
#define SEXOS_NVK_V3_MEM_PIN     UINT32_C(8)
#define SEXOS_NVK_V3_MEM_UNPIN   UINT32_C(9)
#define SEXOS_NVK_V3_TIMESTAMP   UINT32_C(10)

#define SEXOS_NVK_V3_PAGE_RING   UINT64_C(0)
#define SEXOS_NVK_V3_PAGE_STATUS UINT64_C(1)

#define SEXOS_NVK_V3_WAIT_DONE   UINT64_C(0)
#define SEXOS_NVK_V3_WAIT_AGAIN  UINT64_C(1)

#define SEXOS_NVK_V3_ENGINE_COPY    UINT64_C(1)
#define SEXOS_NVK_V3_ENGINE_2D      UINT64_C(2)
#define SEXOS_NVK_V3_ENGINE_3D      UINT64_C(4)
#define SEXOS_NVK_V3_ENGINE_M2MF    UINT64_C(8)
#define SEXOS_NVK_V3_ENGINE_COMPUTE UINT64_C(16)
#define SEXOS_NVK_V3_ENGINE_BIND    UINT64_C(32)
#define SEXOS_NVK_V3_ENGINES_ALL    UINT64_C(63)

#define SEXOS_NVK_V3_PIN_MAX_PAGES  UINT64_C(4096)
#define SEXOS_NVK_V3_PIN_PAGES_BITS 16u

#define SEXOS_NVK_V3_ERROR_FLOOR     (UINT64_MAX - UINT64_C(15))
#define SEXOS_NVK_V3_ERR_INVALID     (UINT64_MAX - UINT64_C(1))
#define SEXOS_NVK_V3_ERR_UNSUPPORTED (UINT64_MAX - UINT64_C(2))
#define SEXOS_NVK_V3_ERR_BUSY        (UINT64_MAX - UINT64_C(3))
#define SEXOS_NVK_V3_ERR_LOST        (UINT64_MAX - UINT64_C(4))
#define SEXOS_NVK_V3_ERR_STALE       (UINT64_MAX - UINT64_C(5))
#define SEXOS_NVK_V3_ERR_DENIED      (UINT64_MAX - UINT64_C(6))

static inline bool
sexos_nvk_v3_is_error(uint64_t reply)
{
    return reply >= SEXOS_NVK_V3_ERROR_FLOOR;
}

static inline uint64_t
sexos_nvk_v3_arg0(uint32_t method)
{
    return (SEXOS_NVK_V3_VERSION << 32) | (uint64_t)method;
}

static inline uint64_t
sexos_nvk_v3_mem_pin_arg2(uint64_t address, uint64_t pages)
{
    return ((address >> 12) << SEXOS_NVK_V3_PIN_PAGES_BITS) | pages;
}

/* Per-context request ring and status page (nvk_ring.rs). */

#define SEXOS_NVK_RING_MAGIC          UINT32_C(0x334b564e) /* "NVK3" */
#define SEXOS_NVK_RING_VERSION        UINT32_C(3)
#define SEXOS_NVK_RING_PAGE_BYTES     4096u
#define SEXOS_NVK_RING_RECORDS        63u

#define SEXOS_NVK_RING_OP_EXEC        UINT32_C(1)
#define SEXOS_NVK_RING_OP_BIND        UINT32_C(2)
#define SEXOS_NVK_RING_OP_UNBIND      UINT32_C(3)
#define SEXOS_NVK_RING_OP_SPARSE      UINT32_C(4)
#define SEXOS_NVK_RING_OP_WAIT        UINT32_C(5)
#define SEXOS_NVK_RING_OP_SEAL        UINT32_C(6)

#define SEXOS_NVK_RING_EXEC_NO_PREFETCH UINT32_C(1)
#define SEXOS_NVK_RING_SPARSE_ON        UINT32_C(1)
#define SEXOS_NVK_RING_EXEC_MAX_BYTES   (UINT64_C(1) << 23)

#define SEXOS_NVK_RING_LOST_EPOCH     UINT32_C(1)
#define SEXOS_NVK_RING_LOST_FAULT     UINT32_C(2)
#define SEXOS_NVK_RING_LOST_RECORD    UINT32_C(3)
#define SEXOS_NVK_RING_LOST_TIMEOUT   UINT32_C(4)

struct sexos_nvk_v3_record {
    uint32_t op;
    uint32_t flags;
    uint64_t w[7];
};

struct sexos_nvk_v3_ring {
    uint32_t tail;
    uint32_t reserved[15];
    struct sexos_nvk_v3_record records[SEXOS_NVK_RING_RECORDS];
};

struct sexos_nvk_v3_status {
    uint32_t magic;
    uint32_t version;
    uint64_t epoch;
    uint64_t context;
    uint32_t head;
    uint32_t awake;
    uint64_t completed;
    uint32_t lost;
    uint32_t reserved;
    uint64_t release_va;
};

_Static_assert(sizeof(struct sexos_nvk_v3_record) == 64, "record size");
_Static_assert(sizeof(struct sexos_nvk_v3_ring) == SEXOS_NVK_RING_PAGE_BYTES, "ring size");
_Static_assert(offsetof(struct sexos_nvk_v3_ring, records) == 64, "ring records offset");
_Static_assert(sizeof(struct sexos_nvk_v3_status) == 56, "status size");
_Static_assert(offsetof(struct sexos_nvk_v3_status, epoch) == 8, "status epoch offset");
_Static_assert(offsetof(struct sexos_nvk_v3_status, context) == 16, "status context offset");
_Static_assert(offsetof(struct sexos_nvk_v3_status, head) == 24, "status head offset");
_Static_assert(offsetof(struct sexos_nvk_v3_status, awake) == 28, "status awake offset");
_Static_assert(offsetof(struct sexos_nvk_v3_status, completed) == 32, "status completed offset");
_Static_assert(offsetof(struct sexos_nvk_v3_status, lost) == 40, "status lost offset");
_Static_assert(offsetof(struct sexos_nvk_v3_status, release_va) == 48, "status release_va offset");

/* Synchronous PDX transport hooks used by nvkmd_sexos and host tests.
 * `call` sends either DEVICE_INFO_V2 (0x4e564402) or NVK_V3 (0x4e565303)
 * and returns the single 64-bit PD53 reply word.
 * `alloc_pages` allocates `pages` 4 KiB-aligned zeroed pages and prepares
 * the kernel DMA loan offer to PD53; `free_pages` releases them after unpin. */
struct nvk_sexos_v3_transport {
    uint64_t (*call)(void *ctx, uint64_t opcode,
                     uint64_t arg0, uint64_t arg1, uint64_t arg2);
    int (*alloc_pages)(void *ctx, size_t pages, void **addr_out);
    void (*free_pages)(void *ctx, void *addr, size_t pages);
    void *ctx;
};

#endif
