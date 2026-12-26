/* SPDX-License-Identifier: MIT */
/* NVK service contract v3: the plain calls to the GPU service around the
 * request ring. Mirror of crates/sex-pdx/src/nvk_v3.rs (contract: crates/sex-pdx/NVK_V3.md);
 * ports/mesa/check_wire.py keeps the two equal.
 *
 * One opcode, arg0 = (VERSION << 32) | method, two argument words, one reply
 * word. Replies at or above SEXOS_NVK3_ERROR_FLOOR are errors.
 */
#ifndef SEXOS_NVK_WIRE_H
#define SEXOS_NVK_WIRE_H 1

#include <stdbool.h>
#include <stdint.h>

#define SEXOS_NVK3_CALL_OP      UINT64_C(0x4e565303)
#define SEXOS_NVK3_CALL_VERSION UINT64_C(3)

#define SEXOS_NVK3_OPEN        1u
#define SEXOS_NVK3_CLOSE       2u
#define SEXOS_NVK3_CTX_CREATE  3u
#define SEXOS_NVK3_CTX_PAGE    4u
#define SEXOS_NVK3_CTX_DESTROY 5u
#define SEXOS_NVK3_KICK        6u
#define SEXOS_NVK3_WAIT_POINT  7u
#define SEXOS_NVK3_MEM_PIN     8u
#define SEXOS_NVK3_MEM_UNPIN   9u
#define SEXOS_NVK3_TIMESTAMP   10u
#define SEXOS_NVK3_VRAM_ALLOC  11u
#define SEXOS_NVK3_VRAM_FREE   12u
#define SEXOS_NVK3_VRAM_USED   13u
#define SEXOS_NVK3_TELEMETRY   14u
#define SEXOS_NVK3_RESET       15u
/* KICK without an answer: only with SEXOS_NVK3_STATUS_QUIET_KICK. */
#define SEXOS_NVK3_KICK_QUIET  16u
/* RESET's one argument ("RESETF"), so no stray word ends the service. */
#define SEXOS_NVK3_RESET_FORCED UINT64_C(0x524553455446)

#define SEXOS_NVK3_PAGE_RING   UINT64_C(0)
#define SEXOS_NVK3_PAGE_STATUS UINT64_C(1)

#define SEXOS_NVK3_WAIT_DONE  UINT64_C(0)
#define SEXOS_NVK3_WAIT_AGAIN UINT64_C(1)

/* Mesa's nvkmd engine mask, the CTX_CREATE argument. */
#define SEXOS_NVK3_ENGINE_COPY    UINT64_C(1)
#define SEXOS_NVK3_ENGINE_2D      UINT64_C(2)
#define SEXOS_NVK3_ENGINE_3D      UINT64_C(4)
#define SEXOS_NVK3_ENGINE_M2MF    UINT64_C(8)
#define SEXOS_NVK3_ENGINE_COMPUTE UINT64_C(16)
#define SEXOS_NVK3_ENGINE_BIND    UINT64_C(32)
#define SEXOS_NVK3_ENGINES        UINT64_C(63)
/* What an NVK queue asks for: copy, 3D and compute. */
#define SEXOS_NVK3_ENGINES_QUEUE  UINT64_C(21)

#define SEXOS_NVK3_PIN_MAX_PAGES UINT64_C(4096)

#define SEXOS_NVK3_ERROR_FLOOR (UINT64_MAX - 15)
#define SEXOS_NVK3_INVALID     (UINT64_MAX - 1)
#define SEXOS_NVK3_UNSUPPORTED (UINT64_MAX - 2)
#define SEXOS_NVK3_BUSY        (UINT64_MAX - 3)
#define SEXOS_NVK3_LOST        (UINT64_MAX - 4)
#define SEXOS_NVK3_STALE       (UINT64_MAX - 5)
#define SEXOS_NVK3_DENIED      (UINT64_MAX - 6)

struct sexos_nvk3_call {
   uint64_t opcode;
   uint64_t args[3];
};

static inline struct sexos_nvk3_call
sexos_nvk3_call(uint32_t method, uint64_t a, uint64_t b)
{
   return (struct sexos_nvk3_call){
      SEXOS_NVK3_CALL_OP, { (SEXOS_NVK3_CALL_VERSION << 32) | method, a, b } };
}

/* MEM_PIN's second word: page-aligned program address and page count. */
static inline uint64_t
sexos_nvk3_pin_word(uint64_t address, uint64_t pages)
{
   return (address >> 12 << 16) | pages;
}

static inline bool
sexos_nvk3_is_error(uint64_t reply)
{
   return reply >= SEXOS_NVK3_ERROR_FLOOR;
}

#endif
